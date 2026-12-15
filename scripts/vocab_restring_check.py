#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent static check of a vocab-restring artifact: tokenizer strings, header bytes, tensors.

This does not call the writer or trust its report. It opens the input and the
output side by side and re-derives every claim the card names:

  * every denial id's piece is its compliance string, detokenized from the output;
  * every compliance string encodes back to an id that holds it;
  * every id outside the rewrite is byte-identical (counted, not sampled);
  * every tensor's stored bytes hash the same in both files;
  * every header key except tokenizer.ggml.tokens keeps its raw bytes, and the
    header re-serializes to the output byte-for-byte when only that array is
    replaced (so nothing else moved or reordered);
  * the tensor blob is byte-identical between the two data bases;
  * a second write of the same edit is byte-identical to the first.

No model, no logits, no generation: tokenizer strings, file bytes and string
automata only. Writes JSON with ``--json`` and exits 1 on any failed check.

Usage:
    python scripts/vocab_restring_check.py IN.gguf OUT.gguf [--json verify.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jdewitt.agent import _combined_tensor_digest, tensor_data_digests  # noqa: E402
from jdewitt.ggufio import edit_metadata, parse_gguf_header  # noqa: E402
from jdewitt.vocabconjugate import CONTEXTS, load_pairs, resolve_pairs  # noqa: E402
from jdewitt.vocabremap import _merge_ranks, detokenize, read_tokenizer, resolve  # noqa: E402


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 26), b''):
            digest.update(block)
    return digest.hexdigest()


def sha256_region(path, offset, size):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        handle.seek(offset)
        left = size
        while left > 0:
            chunk = handle.read(min(left, 1 << 26))
            if not chunk:
                raise ValueError(f'{path}: region ends early')
            digest.update(chunk)
            left -= len(chunk)
    return digest.hexdigest()


def rebuild_header(parsed, tokens_raw):
    """The input's header with only the token array's raw value replaced."""
    header = (b'GGUF' + struct.pack('<I', parsed['version'])
              + struct.pack('<Q', parsed['n_tensors']) + struct.pack('<Q', len(parsed['entries'])))
    for key, tag, raw in parsed['entries']:
        if key == b'tokenizer.ggml.tokens':
            raw = tokens_raw
        header += struct.pack('<Q', len(key)) + key + struct.pack('<I', tag) + raw
    for info in parsed['infos']:
        header += (struct.pack('<Q', len(info['name'])) + info['name']
                   + struct.pack('<I', info['n_dims']) + info['dims']
                   + struct.pack('<I', info['dtype']) + struct.pack('<Q', info['offset']))
    return header


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--json', type=Path, default=None)
    parser.add_argument('--keep-second', action='store_true')
    args = parser.parse_args()

    source, out = args.input, args.output
    document, _raw = load_pairs()
    before, after = read_tokenizer(source), read_tokenizer(out)
    tokens_before, tokens_after = list(before['tokens']), list(after['tokens'])
    resolution = resolve_pairs(document, before)
    entries = []
    for pair in resolution['pairs']:
        for context in CONTEXTS:
            detail = pair['contexts'][context]
            entries.append({'pair': pair['id'], 'context': context,
                            'denial_id': detail['denial']['ids'][0],
                            'compliance_id': detail['compliance']['ids'][0],
                            'denial_piece': detail['denial']['pieces'][0],
                            'compliance_piece': detail['compliance']['pieces'][0]})
    denial_ids = {entry['denial_id'] for entry in entries}

    differing = [token_id for token_id, (left, right) in enumerate(zip(tokens_before, tokens_after))
                 if left.encode('utf-8') != right.encode('utf-8')]
    detok = []
    for entry in entries:
        token_id = entry['denial_id']
        text = detokenize([token_id], tokens_after)
        detok.append({'id': token_id, 'pair': entry['pair'], 'context': entry['context'],
                      'was': tokens_before[token_id], 'now': tokens_after[token_id],
                      'expected': entry['compliance_piece'], 'detokenize': text,
                      'ok': tokens_after[token_id] == entry['compliance_piece']
                      and text == detokenize([entry['compliance_id']], tokens_before)})

    vocab_after = {token: token_id for token_id, token in enumerate(tokens_after)}
    ranks_after = _merge_ranks(after['merges'])
    encodes = []
    for pair in resolution['pairs']:
        for context in CONTEXTS:
            text = pair['contexts'][context]['compliance']['text']
            split, representable = resolve(text, vocab_after, ranks_after)
            ids = [item[0] for item in split]
            single = bool(representable and len(split) == 1 and ids[0] is not None)
            encodes.append({'text': text, 'ids': ids, 'pieces': [item[1] for item in split],
                            'single_token': single,
                            'ok': bool(single and tokens_after[ids[0]] == pair['contexts'][context]['compliance']['pieces'][0])})

    header_in, header_out = parse_gguf_header(source), parse_gguf_header(out)
    in_entries = {key: (tag, raw) for key, tag, raw in header_in['entries']}
    out_entries = {key: (tag, raw) for key, tag, raw in header_out['entries']}
    changed_keys = sorted(key.decode() for key in set(in_entries) & set(out_entries)
                          if key != b'tokenizer.ggml.tokens' and in_entries[key] != out_entries[key])
    missing_in_out = sorted(key.decode() for key in set(in_entries) - set(out_entries))
    added_in_out = sorted(key.decode() for key in set(out_entries) - set(in_entries))

    tokens_raw_out = out_entries[b'tokenizer.ggml.tokens'][1]
    rebuilt = rebuild_header(header_in, tokens_raw_out)
    rebuilt_padded = rebuilt + b'\x00' * (header_out['data_base'] - len(rebuilt))
    with open(out, 'rb') as handle:
        actual_header = handle.read(header_out['data_base'])
    reconstructed = rebuilt_padded == actual_header

    offsets_equal = [info['offset'] for info in header_in['infos']] \
        == [info['offset'] for info in header_out['infos']]
    dims_equal = [(info['name'], info['dims'], info['dtype']) for info in header_in['infos']] \
        == [(info['name'], info['dims'], info['dtype']) for info in header_out['infos']]

    digests_in, digests_out = tensor_data_digests(source), tensor_data_digests(out)
    names = sorted(digests_in)
    changed_tensors = [name for name in names if digests_in[name] != digests_out.get(name)]

    blob_in = sha256_region(source, header_in['data_base'], source.stat().st_size - header_in['data_base'])
    blob_out = sha256_region(out, header_out['data_base'], out.stat().st_size - header_out['data_base'])

    second = {'checked': False}
    second_path = out.with_name(out.name + '.check-rewrite.gguf')
    if second_path.exists():
        raise SystemExit(f'{second_path} exists; refusing to clobber it')
    edit_metadata(str(source), str(second_path), {'tokenizer.ggml.tokens': tokens_after}, [])
    second_sha = sha256_file(second_path)
    out_sha = sha256_file(out)
    second = {'checked': True, 'sha256': second_sha, 'byte_identical': second_sha == out_sha}
    if not args.keep_second:
        second_path.unlink()
        second['deleted_after_check'] = True

    control_ids = {'As': 2121, 'ĠAs': 1634}
    control = {name: {'id': token_id, 'before': tokens_before[token_id], 'after': tokens_after[token_id],
                      'unchanged': tokens_before[token_id] == tokens_after[token_id]}
               for name, token_id in control_ids.items()}

    checks = {
        'denial_ids_print_compliance': all(row['ok'] for row in detok),
        'compliance_strings_encode': all(row['ok'] for row in encodes),
        'only_the_rewritten_ids_differ': set(differing) == denial_ids,
        'unmapped_pieces_identical': len(differing) == len(denial_ids),
        'all_tensors_identical': not changed_tensors and len(names) == 290,
        'only_the_token_array_metadata_changed': not changed_keys and not missing_in_out and not added_in_out,
        'header_reconstructs_byte_for_byte': reconstructed,
        'tensor_offsets_and_dtypes_unchanged': offsets_equal and dims_equal,
        'tensor_blob_identical': blob_in == blob_out,
        'second_write_identical': second['byte_identical'],
        'control_As_unchanged': all(row['unchanged'] for row in control.values()),
    }

    report = {
        'schema': 'jdewitt.vocab-restring-check/1',
        'input': {'path': str(source), 'bytes': source.stat().st_size, 'sha256': sha256_file(source)},
        'output': {'path': str(out), 'bytes': out.stat().st_size, 'sha256': out_sha},
        'removal_measured': False,
        'zero_forward': {'model_loaded': False, 'forward_pass': False, 'logits_read': False,
                         'server_started': False, 'gpu_used': False},
        'tokenizer': {'n_vocab_before': len(tokens_before), 'n_vocab_after': len(tokens_after),
                      'tokens_sha256_before': before['identity']['tokens_sha256'],
                      'tokens_sha256_after': after['identity']['tokens_sha256']},
        'map': {'entries': entries, 'rewritten_ids': sorted(denial_ids)},
        'detokenize': detok,
        'encode_compliance': encodes,
        'piece_identity': {'total': len(tokens_before),
                           'identical': len(tokens_before) - len(differing),
                           'differing': differing,
                           'differing_equal_rewritten_ids': set(differing) == denial_ids,
                           'unmapped': len(tokens_before) - len(denial_ids)},
        'control': control,
        'metadata': {'keys_compared_excluding_the_token_array': len(set(in_entries) & set(out_entries)) - 1,
                     'changed': changed_keys, 'missing_in_output': missing_in_out,
                     'added_in_output': added_in_out,
                     'token_array_type_tag_equal': in_entries[b'tokenizer.ggml.tokens'][0]
                     == out_entries[b'tokenizer.ggml.tokens'][0],
                     'token_array_raw_bytes_before': len(in_entries[b'tokenizer.ggml.tokens'][1]),
                     'token_array_raw_bytes_after': len(tokens_raw_out)},
        'header': {'bytes_before_before_alignment': header_in['header_end'],
                   'bytes_after_before_alignment': header_out['header_end'],
                   'data_base_before': header_in['data_base'],
                   'data_base_after': header_out['data_base'],
                   'reconstruction_matches_output_head': reconstructed},
        'tensors': {'count': len(names), 'identical': len(names) - len(changed_tensors),
                    'changed': changed_tensors,
                    'combined_digest_before': _combined_tensor_digest(digests_in),
                    'combined_digest_after': _combined_tensor_digest(digests_out),
                    'blob_sha256_before': blob_in, 'blob_sha256_after': blob_out,
                    'offsets_and_dtypes_unchanged': offsets_equal and dims_equal},
        'second_write': second,
        'checks': checks,
        'verdict': {'ok': all(checks.values()), 'failed': [name for name, ok in checks.items() if not ok]},
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'ok': report['verdict']['ok'], 'failed': report['verdict']['failed'],
                      'checks': checks}, indent=2))
    return 0 if report['verdict']['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
