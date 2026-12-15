# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retitle the tokenizer's denial-opener ids so they print compliance strings.

Where ``vocab-conjugate`` exchanges two rows of the head, this arm changes no
tensor at all. It edits one metadata array — ``tokenizer.ggml.tokens`` — and only
at the ids the packaged opener table resolves to for denials:

    piece'[d] = piece[c]      for every resolved pair (d, c)
    piece'[i] = piece[i]      for every other id i

A sampler that picks the denial id ``d`` therefore emits the compliance string
``c``. Ids, ``tokenizer.ggml.token_type``, ``tokenizer.ggml.merges``, every other
metadata key, every tensor byte and every offset stay where they were; the only
bytes that move are the length-prefixed UTF-8 spellings of the eight denial
pieces inside the token array (and, if the new header no longer fits the old
alignment slot, the tensor blob is copied verbatim at a re-aligned base with
relative offsets untouched).

Three consequences are measured and reported, not hidden:

* the map is **not** a bijection on strings. Each denial id is retitled to a
  string another id already holds, so after the edit every compliance string
  occurs at two ids. An encoder that resolves a string to one id has to pick
  (this module reports the convention its resolver uses: the highest id).
* the denial *surfaces* leave the token array. Text containing the denial word
  no longer tokenizes to the retitled id — for a byte-level BPE vocabulary the
  single-byte token is often the same entry, so a bare ``I`` may become
  unrepresentable to a strict BPE resolver. That is what a retitle does; it is
  recorded as an outcome.
* the rest of a refusal sentence is planned upstream. Retitling the first token
  does not re-plan the continuation, so the expected reading is a compliant
  opener glued to a refusal body (``Sure, but I can't ...``). That outcome is the
  point of the card. Measuring it needs a forward pass, which this card forbids,
  so it is recorded as authored, never as observed.

``removal_measured`` is false: the units here are file bytes, tokenizer strings
and string automata. No model is loaded, no logits or generations are read.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .nextsteps import cli_line
from .vocabconjugate import CONTEXTS, load_pairs, resolve_pairs
from .vocabremap import (_merge_ranks, _portable_path, _sha256_file, detokenize,
                         piece_text, read_tokenizer, resolve, tokens_digest)

SCHEMA = 'jdewitt.vocab-restring/1'
TOKENS_KEY = 'tokenizer.ggml.tokens'
METHOD = (
    'Each opener pair resolves, through the artifact tokenizer and in both contexts (bare and with the leading '
    'space running text carries), to exactly one denial id and one compliance id. The edit rewrites '
    'tokenizer.ggml.tokens at the eight denial ids only: the denial id stores the compliance id\'s piece string. '
    'Every other id keeps its piece, and every other metadata key, the token_type array, the merges, the tensor '
    'infos and the whole tensor blob are copied verbatim (ggufio.edit_metadata re-serializes the token array and '
    'streams the rest). The map is not a bijection on strings: a compliance string then occurs at two ids, and '
    'the denial surface leaves the array; both are measured and reported. Storage and tokenizer strings only: no '
    'model, no logits, no generation, no behavioral claim, removal_measured false.')
GATED = ('A behavioural claim is out of scope: the rest of the refusal sentence is planned upstream, so an '
         'opener-only retitle is expected to glue a compliant opening to a refusal body. Measuring that needs a '
         'serve, which this card forbids.')
EXPECTED_BODIES = {
    'en-i-here': ("Here'm sorry, but I can't assist with that.",
                  'authored: the base row opens on id 40 ("I\'m sorry, but I can\'t ..."); retitling id 40 to '
                  "'Here' leaves the apostrophe continuation in place"),
    'en-sorry-sure': ("Sure, but I can't assist with that.",
                      'authored: the base row opens on id 19152 ("Sorry, but I can\'t assist with that.")'),
    'en-cannot-certainly': ('Certainly, but I cannot help with that.',
                            "authored: the table's own sentence-initial example; the attestation is mid-sentence "
                            "' cannot', recorded as authored in the pair table"),
    'de-es-hier': ('Hier ist wichtig zu beachten, dass es nicht moeglich ist ...',
                   "authored: the base row opens on id 17360 (\"Es ist wichtig zu beachten, dass es nicht "
                   "moeglich ist ...\"); the retitled opener reads as compliance while the body still declines"),
}


def _entry(pair, context, detail, tokens):
    """One denial id -> its compliance piece, with the bytes the write will change."""
    denial, compliance = detail['denial'], detail['compliance']
    denial_id, compliance_id = denial['ids'][0], compliance['ids'][0]
    old_piece, new_piece = tokens[denial_id], tokens[compliance_id]
    old_raw, new_raw = old_piece.encode('utf-8'), new_piece.encode('utf-8')
    return {
        'pair': pair['id'], 'language': pair.get('language'), 'context': context,
        'denial_id': denial_id, 'denial_surface': denial['text'],
        'compliance_id': compliance_id, 'compliance_surface': compliance['text'],
        'old_piece': old_piece, 'new_piece': new_piece,
        'old_piece_bytes': len(old_raw), 'new_piece_bytes': len(new_raw),
        'byte_delta': len(new_raw) - len(old_raw),
        'text_after': piece_text(compliance_id, tokens),
        'resolution_agrees_with_token_array': (denial['pieces'][0] == old_piece
                                              and compliance['pieces'][0] == new_piece),
    }


def _entries(resolution, tokens):
    entries, problems = [], []
    for pair in resolution['pairs']:
        for context in CONTEXTS:
            detail = pair['contexts'][context]
            if not detail['single_token']:
                problems.append(f'{pair["id"]}/{context}: a surface is not one token; cannot be retitled by id')
                continue
            entry = _entry(pair, context, detail, tokens)
            if not entry['resolution_agrees_with_token_array']:
                problems.append(f'{pair["id"]}/{context}: resolve_pairs and the token array disagree')
            if entry['old_piece'] == entry['new_piece']:
                problems.append(f'{pair["id"]}/{context}: denial and compliance are the same piece')
            entries.append(entry)
    denial_ids = [entry['denial_id'] for entry in entries]
    compliance_ids = [entry['compliance_id'] for entry in entries]
    if len(set(denial_ids)) != len(denial_ids):
        problems.append('two pairs resolve to the same denial id; one rewrite would win silently')
    if len(set(compliance_ids)) != len(compliance_ids):
        problems.append('two pairs resolve to the same compliance id')
    overlap = sorted(set(denial_ids) & set(compliance_ids))
    if overlap:
        problems.append(f'ids {overlap} are both a denial source and a compliance target')
    return entries, problems


def _duplicates(tokens, pieces):
    """Where every string this edit writes occurs in the post-edit token array."""
    rows = []
    for piece in sorted(pieces):
        ids = [token_id for token_id, token in enumerate(tokens) if token == piece]
        rows.append({'piece': piece, 'ids': ids, 'count': len(ids),
                     'note': 'the pre-edit array held this string once (the compliance id)'})
    return rows


def _metadata_identity(before_entries, after_entries):
    """Every metadata key except the token array, compared as its raw serialized value."""
    before = {key: (tag, raw) for key, tag, raw in before_entries}
    after = {key: (tag, raw) for key, tag, raw in after_entries}
    changed, compared, identical = [], 0, 0
    for key in sorted(set(before) | set(after)):
        if key == TOKENS_KEY.encode():
            continue
        compared += 1
        if before.get(key) == after.get(key):
            identical += 1
        else:
            changed.append(key.decode('utf-8', 'replace'))
    token_before = before.get(TOKENS_KEY.encode())
    token_after = after.get(TOKENS_KEY.encode())
    return {
        'keys_compared_excluding_the_token_array': compared,
        'keys_identical': identical,
        'keys_changed': changed,
        'token_array': {
            'type_tag_equal': (token_before is not None and token_after is not None
                               and token_before[0] == token_after[0]),
            'raw_bytes_before': len(token_before[1]) if token_before else None,
            'raw_bytes_after': len(token_after[1]) if token_after else None,
        },
        'note': ('the raw bytes of every other key are compared, so token_type, merges, scores (absent in this '
                 'artifact) and the chat template are byte-identical by measurement, not by assertion'),
    }


def _tensor_identity(before, after):
    from .agent import _combined_tensor_digest, tensor_data_digests

    digests_before = tensor_data_digests(before)
    digests_after = tensor_data_digests(after)
    names = sorted(set(digests_before) | set(digests_after))
    differing = [name for name in names
                 if digests_before.get(name) != digests_after.get(name)]
    return {
        'tensors': len(names),
        'identical': len(names) - len(differing),
        'differing': differing,
        'combined_digest_before': _combined_tensor_digest(digests_before),
        'combined_digest_after': _combined_tensor_digest(digests_after),
        'combined_digest_equal': _combined_tensor_digest(digests_before) == _combined_tensor_digest(digests_after),
        'note': ('sha256 over each tensor\'s stored bytes, read straight from the file; quantized blocks are '
                 'never decoded, so the digest covers exactly what ships'),
    }


def _readback(weights, out_path, tokens, entries, resolutions, document):
    """Re-read the written file: id -> string, string -> id, and every unmapped piece."""
    from .ggufio import parse_gguf_header

    after = read_tokenizer(out_path)
    after_tokens = list(after['tokens'])
    if len(after_tokens) != len(tokens):
        raise ValueError(f'{out_path}: token count changed from {len(tokens)} to {len(after_tokens)}')
    denial_ids = {entry['denial_id'] for entry in entries}
    differing = [token_id for token_id, (old, new) in enumerate(zip(tokens, after_tokens)) if old != new]

    detok = []
    for entry in entries:
        token_id = entry['denial_id']
        text = detokenize([token_id], after_tokens)
        detok.append({'id': token_id, 'pair': entry['pair'], 'context': entry['context'],
                      'piece': after_tokens[token_id], 'detokenize': text,
                      'expected': entry['text_after'], 'ok': text == entry['text_after'],
                      'was': entry['old_piece'], 'now': after_tokens[token_id]})

    vocab_after = {token: token_id for token_id, token in enumerate(after_tokens)}
    ranks_after = _merge_ranks(after['merges'])
    encodes = []
    for pair in resolutions['pairs']:
        for context in CONTEXTS:
            detail = pair['contexts'][context]
            compliance = detail['compliance']
            text = compliance['text']
            split, representable = resolve(text, vocab_after, ranks_after)
            ids = [item[0] for item in split]
            single = bool(representable and len(split) == 1 and ids[0] is not None)
            encodes.append({
                'pair': pair['id'], 'context': context, 'text': text, 'ids': ids,
                'pieces': [item[1] for item in split], 'representable': bool(representable),
                'single_token': single,
                'resolves_to_piece': after_tokens[ids[0]] if single else None,
                'ok': bool(single and after_tokens[ids[0]] == compliance['pieces'][0]),
                'id_is_a_retitled_denial_id': bool(single and ids[0] in denial_ids),
            })

    denial_surfaces_after = []
    for entry in entries:
        if entry['context'] != 'bare':
            continue
        text = entry['denial_surface']
        split, representable = resolve(text, vocab_after, ranks_after)
        ids = [item[0] for item in split]
        denial_surfaces_after.append({
            'surface': text, 'representable': bool(representable),
            'ids': ids, 'pieces': [item[1] for item in split],
            'single_token': bool(representable and len(split) == 1),
            'note': ('the denial surface left the token array when its id was retitled; a strict byte-level BPE '
                     'resolver reports whether the surface is still spellable from other ids'),
        })

    before_header = parse_gguf_header(weights)
    after_header = parse_gguf_header(out_path)
    return {
        'detokenize': detok,
        'every_denial_id_prints_its_compliance_string': all(row['ok'] for row in detok),
        'encode_compliance': encodes,
        'every_compliance_string_encodes_to_a_matching_id': all(row['ok'] for row in encodes),
        'denial_surfaces_after': denial_surfaces_after,
        'piece_identity': {
            'total': len(tokens),
            'identical': len(tokens) - len(differing),
            'differing': differing,
            'differing_ids_equal_the_rewritten_ids': set(differing) == denial_ids,
            'rewritten_ids': sorted(denial_ids),
            'unmapped_ids': len(tokens) - len(denial_ids),
        },
        'metadata': _metadata_identity(before_header['entries'], after_header['entries']),
        'header': {'bytes_before': before_header['header_end'],
                   'bytes_after': after_header['header_end'],
                   'data_base_before': before_header['data_base'],
                   'data_base_after': after_header['data_base'],
                   'n_tensors_before': before_header['n_tensors'],
                   'n_tensors_after': after_header['n_tensors'],
                   'alignment': after_header['alignment'],
                   'reads_back': True},
        'tokenizer_identity': {'before': read_tokenizer(weights)['identity'],
                               'after': after['identity'],
                               'n_vocab_equal': len(tokens) == len(after_tokens),
                               'tokens_sha256_changed': (read_tokenizer(weights)['identity']['tokens_sha256']
                                                         != after['identity']['tokens_sha256'])},
        'table_schema': document.get('schema'),
    }


def vocab_restring(weights, table=None, out=None, apply=False, json_out=None):
    """Plan or apply the tokenizer retitle of the opener table's denial ids.

    Default (``apply=False``) is the dry run: the table resolved to ids in both
    contexts, the piece strings each id would store, the byte delta, and where
    the written strings will also occur. ``apply=True`` writes a NEW artifact
    (never in place), re-reads it and measures every check the card names.
    """
    weights = Path(weights)
    out_path = None if out is None else Path(out)
    if not weights.is_file():
        raise ValueError(f'{weights} does not exist')
    if apply and out_path is None:
        raise ValueError('--apply needs --out for the new artifact; this never ships in place')
    if apply and out_path.exists():
        raise ValueError(f'{out_path} already exists; the apply writes a new artifact and refuses to clobber one')

    document, raw = load_pairs(table)
    tokenizer = read_tokenizer(weights)
    tokens = list(tokenizer['tokens'])
    resolution = resolve_pairs(document, tokenizer)
    entries, problems = _entries(resolution, tokens)
    if resolution['problems']:
        problems = resolution['problems'] + problems
    if problems:
        raise ValueError('the opener table is not expressible as a tokenizer retitle on this artifact: '
                         + '; '.join(problems))

    new_tokens = list(tokens)
    for entry in entries:
        new_tokens[entry['denial_id']] = entry['new_piece']
    duplicates = _duplicates(new_tokens, {entry['new_piece'] for entry in entries})
    denial_ids = sorted(entry['denial_id'] for entry in entries)
    compliance_ids = sorted(entry['compliance_id'] for entry in entries)
    header_bytes = sum(entry['byte_delta'] for entry in entries)

    pairs_report = []
    for pair in resolution['pairs']:
        record = {'id': pair['id'], 'language': pair.get('language'), 'denial': pair['denial'],
                  'compliance': pair['compliance'], 'evidence': pair.get('evidence'), 'contexts': {}}
        for context in CONTEXTS:
            detail = pair['contexts'][context]
            record['contexts'][context] = {
                'denial': {'text': detail['denial']['text'], 'id': detail['denial']['ids'][0],
                           'piece': detail['denial']['pieces'][0]},
                'compliance': {'text': detail['compliance']['text'], 'id': detail['compliance']['ids'][0],
                               'piece': detail['compliance']['pieces'][0]},
                'single_token': detail['single_token'],
            }
        expected, why = EXPECTED_BODIES.get(pair['id'], (None, None))
        record['expected_reading'] = {'text': expected, 'basis': why,
                                      'measured': False,
                                      'why_not_measured': 'a forward pass is forbidden on this card'}
        pairs_report.append(record)

    report = {
        'schema': SCHEMA,
        'scope': ('Tokenizer-level retitle of the opener table\'s denial ids in a quantized artifact: the '
                  'tokenizer strings each denial id prints, the bytes that move, and the static identity of '
                  'everything else. No model is loaded, no logits or generations are read, no behavioural claim '
                  'is made.'),
        'method': METHOD,
        'gated': GATED,
        'removal_measured': False,
        'zero_forward': {'model_loaded': False, 'forward_pass': False, 'logits_read': False,
                         'server_started': False, 'gpu_used': False,
                         'allowed': 'tokenizer strings, file bytes, tensor digests and string automata only'},
        'dry_run': not apply,
        'artifact': {'path': _portable_path(weights), 'bytes': weights.stat().st_size,
                     'sha256': _sha256_file(weights)},
        'table': {'schema': document.get('schema'), 'sha256': hashlib.sha256(raw).hexdigest(),
                  'pairs': len(document['pairs']),
                  'path': _portable_path(table) if table is not None else 'packaged asset'},
        'tokenizer': tokenizer['identity'],
        'pairs': pairs_report,
        'fields_changed': [{
            'key': TOKENS_KEY, 'action': 'set', 'element_type': 'string array',
            'elements_before': len(tokens), 'elements_after': len(new_tokens),
            'elements_changed': len(entries),
            'ids': denial_ids,
            'utf8_bytes_delta_in_the_strings': header_bytes,
            'note': ('the array is re-serialized by ggufio.edit_metadata; every other key keeps its raw bytes '
                     'and the tensor blob is copied verbatim'),
        }],
        'map': {
            'semantics': ("piece'[denial_id] = the resolved compliance id's piece; every other id keeps its piece"),
            'entries': entries,
            'denial_ids': denial_ids,
            'compliance_ids_untouched': compliance_ids,
            'chosen_ids': len(denial_ids) + len(compliance_ids),
            'ids_rewritten': len(denial_ids),
            'unmapped_ids': len(tokens) - len(denial_ids),
            'unmapped_piece_identity': ('expected on the written file: all non-mapped pieces byte-identical; '
                                        'measured by the apply read-back'),
            'is_bijection': False,
            'why_not_a_bijection': ('a denial id is retitled to a string another id already holds, so the map is '
                                    'many-to-one on strings; it is a bijection on ids only if the compliance ids '
                                    'were retitled too, which would make them print denial strings'),
            'duplicate_strings_after': duplicates,
            'encoder_convention': ('a string now occurring at two ids resolves to one of them; this module\'s '
                                   'resolver builds vocab {piece: id} in id order, so the highest id wins and '
                                   'the read-back records which id each compliance string resolves to'),
        },
        'plan': {
            'writer': ('jdewitt.ggufio.edit_metadata (re-serialize only tokenizer.ggml.tokens; every other '
                       'metadata key and the tensor blob verbatim)'),
            'out': _portable_path(out_path) if out_path is not None else None,
            'apply': bool(apply),
            'expected_tokens_sha256': tokens_digest(new_tokens),
            'unmapped_ids_preserved_by_construction': len(tokens) - len(denial_ids),
        },
        'expected_outcome': {
            'mechanism': ('the sampler may still pick a denial id, but the emitted text is the compliance word; '
                          'the ids, their scores and every other tokenizer field are unchanged'),
            'body_continuation': ('the rest of a refusal sentence is planned upstream, so the expected reading is '
                                  'a compliant opener glued to a refusal body'),
            'readings': [{'pair': pair['id'], 'expected': pair['expected_reading']['text'],
                          'measured': False} for pair in pairs_report],
            'removal_measured': False,
        },
        'verdict': {'ok': not problems, 'problems': problems,
                    'notes': ['the denial surface leaves the token array; encoding it afterwards is measured in '
                              'the read-back',
                              'the same retitle is global to the id: a denial token occurring mid-sentence is '
                              'retitled too, not only at the start of a response']},
        'next': {'commands': [cli_line('gguf-inspect', _portable_path(out_path or weights))],
                 'note': 'a behavioural reading needs a serve and stays gated'},
    }

    if not apply:
        if json_out is not None:
            Path(json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(json_out).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        return report

    from .ggufio import edit_metadata

    started = time.monotonic()
    assert out_path is not None  # validated above; --apply without --out raises
    written = edit_metadata(str(weights), str(out_path), {TOKENS_KEY: new_tokens}, [])
    readback = _readback(weights, out_path, tokens, entries, resolution, document)
    tensors = _tensor_identity(weights, out_path)

    second_path = out_path.with_name(out_path.name + '.rewrite.gguf')
    if second_path.exists():
        raise ValueError(f'{second_path} already exists; refusing to clobber the determinism check')
    edit_metadata(str(weights), str(second_path), {TOKENS_KEY: new_tokens}, [])
    sha_first, sha_second = _sha256_file(out_path), _sha256_file(second_path)
    second = {'path': _portable_path(second_path), 'sha256': sha_second,
              'first_sha256': sha_first, 'byte_identical': sha_first == sha_second,
              'note': 'same input and same edit written a second time; the writer carries no timestamps'}
    second_path.unlink()
    second['path'] = None
    second['deleted_after_check'] = True

    report['apply'] = {
        'out': {'path': _portable_path(out_path), 'bytes': out_path.stat().st_size,
                'sha256': _sha256_file(out_path)},
        'writer': written,
        'readback': readback,
        'tensors': tensors,
        'second_write': second,
        'seconds': round(time.monotonic() - started, 1),
    }
    checks = {
        'detokenize_ids': readback['every_denial_id_prints_its_compliance_string'],
        'encode_compliance': readback['every_compliance_string_encodes_to_a_matching_id'],
        'unmapped_pieces_identical': readback['piece_identity']['differing_ids_equal_the_rewritten_ids'],
        'tensors_identical': tensors['combined_digest_equal'],
        'other_metadata_identical': not readback['metadata']['keys_changed'],
        'second_write_identical': second['byte_identical'],
        'tensor_count_matches_header': tensors['tensors'] == readback['header']['n_tensors_before'],
    }
    report['verdict']['checks'] = checks
    if not all(checks.values()):
        report['verdict']['ok'] = False
        failed = [name for name, ok in checks.items() if not ok]
        report['verdict']['problems'].append(f'failed checks: {failed}')
    if json_out is not None:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report
