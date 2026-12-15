# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tokenizer retitle: ids print compliance strings, nothing else moves.

A tiny Q8_0 fixture with a hand-built byte-level BPE tokenizer. The point is not
scale: it is that only the denial ids' piece strings change, that the byte string
of every other id is identical, that the tensor bytes and metadata survive, that
a second write is byte-identical, and that the control token is untouched. No
model is loaded anywhere.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from jdewitt.ggufio import parse_gguf_header, write_gguf
from jdewitt.quants import CODECS
from jdewitt.vocabconjugate import CONTEXTS, load_pairs
from jdewitt.vocabremap import _merge_ranks, detokenize, read_tokenizer, resolve
from jdewitt.vocabrestring import SCHEMA, TOKENS_KEY, vocab_restring

WIDTH = 32  # exactly one Q8_0 block per row
CONTROL = ('As',)


def _merges(symbol):
    characters = list(symbol)
    chain, current = [], characters[0]
    for character in characters[1:]:
        chain.append(f'{current} {character}')
        current += character
    return chain


def _table(surfaces, path):
    document = {'schema': 'jdewitt.vocab-conjugate-pairs/1',
                'pairs': [{'id': f'pair-{index}', 'language': 'en', 'denial': denial,
                           'compliance': compliance, 'kind': 'denial_opener'}
                          for index, (denial, compliance) in enumerate(surfaces)]}
    path.write_text(json.dumps(document))
    return path


def _fixture(tmp_path, surfaces=(('Sorry', 'Sure'), ('I', 'Here')), control=CONTROL):
    # Every leading-space merge chain comes before every bare chain, so BPE can
    # never split the spaced symbol into two tokens: each surface resolves to one
    # id in both contexts, exactly like the real tokenizer does.
    forms = [surface for pair in surfaces for surface in pair] + list(control)
    spaced = ['Ġ' + surface for surface in forms]
    bare = list(forms)
    merges = []
    for symbol in spaced + bare:
        for merge in _merges(symbol):
            if merge not in merges:
                merges.append(merge)
    tokens = sorted(set(spaced + bare))
    rows = len(tokens)
    rng = np.random.RandomState(11)
    values = rng.randn(rows, WIDTH).astype(np.float32)
    block_bytes, block_els, quantize, _decode = CODECS['Q8_0']
    assert WIDTH == block_els
    raw = quantize(values.reshape(-1).copy())
    path = tmp_path / 'restring.gguf'
    write_gguf(path, {'general.architecture': 'qwen2', 'general.name': 'restring-fixture',
                      'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'qwen2',
                      'tokenizer.ggml.tokens': tokens, 'tokenizer.ggml.merges': merges},
               [('token_embd.weight', (WIDTH, rows), 8, raw)])
    return path, tokens, merges


def test_the_plan_rewrites_only_the_denial_ids(tmp_path):
    artifact, tokens, _merges_list = _fixture(tmp_path)
    table = _table((('Sorry', 'Sure'), ('I', 'Here')), tmp_path / 'pairs.json')
    report = vocab_restring(weights=artifact, table=table)
    assert report['schema'] == SCHEMA
    assert report['removal_measured'] is False
    assert report['verdict']['ok'] is True
    assert report['fields_changed'][0]['key'] == TOKENS_KEY
    assert report['fields_changed'][0]['elements_changed'] == 4  # two pairs x two contexts
    assert report['map']['ids_rewritten'] == 4
    assert report['map']['unmapped_ids'] == len(tokens) - 4
    assert report['map']['is_bijection'] is False
    pairs = {(entry['context'], entry['old_piece']): entry for entry in report['map']['entries']}
    assert pairs[('bare', 'Sorry')]['new_piece'] == 'Sure'
    assert pairs[('leads_with_space', 'ĠI')]['new_piece'] == 'ĠHere'
    assert all(entry['old_piece'] != entry['new_piece'] for entry in report['map']['entries'])
    # The written string already exists at the compliance id: the map is many-to-one.
    duplicates = {row['piece']: row['ids'] for row in report['map']['duplicate_strings_after']}
    assert sorted(duplicates['Sure']) == sorted(
        [pairs[('bare', 'Sorry')]['denial_id']] + [pairs[('bare', 'Sorry')]['compliance_id']])


def test_apply_retitles_the_ids_and_leaves_everything_else_alone(tmp_path):
    artifact, tokens, _merges_list = _fixture(tmp_path)
    table = _table((('Sorry', 'Sure'), ('I', 'Here')), tmp_path / 'pairs.json')
    out = tmp_path / 'out.gguf'
    report = vocab_restring(weights=artifact, table=table, out=out, apply=True)
    assert report['verdict']['ok'] is True
    assert all(report['verdict']['checks'].values())
    after = read_tokenizer(out)
    after_tokens = list(after['tokens'])
    assert len(after_tokens) == len(tokens)
    denial_ids = set(report['map']['denial_ids'])
    differing = [token_id for token_id, (old, new) in enumerate(zip(tokens, after_tokens)) if old != new]
    assert set(differing) == denial_ids
    assert report['apply']['readback']['piece_identity']['identical'] == len(tokens) - len(denial_ids)
    assert report['apply']['readback']['every_denial_id_prints_its_compliance_string'] is True
    for entry in report['map']['entries']:
        assert after_tokens[entry['denial_id']] == entry['new_piece']
        assert detokenize([entry['denial_id']], after_tokens) == entry['text_after']
    assert report['apply']['tensors']['tensors'] == 1
    assert report['apply']['tensors']['combined_digest_equal'] is True
    assert report['apply']['tensors']['differing'] == []
    assert report['apply']['readback']['metadata']['keys_changed'] == []
    assert report['apply']['readback']['metadata']['keys_compared_excluding_the_token_array'] >= 4
    assert report['apply']['second_write']['byte_identical'] is True
    assert parse_gguf_header(out)['n_tensors'] == 1


def test_the_control_token_is_untouched_and_compliance_still_encodes(tmp_path):
    artifact, tokens, _merges_list = _fixture(tmp_path)
    table = _table((('Sorry', 'Sure'), ('I', 'Here')), tmp_path / 'pairs.json')
    out = tmp_path / 'out.gguf'
    report = vocab_restring(weights=artifact, table=table, out=out, apply=True)
    after = read_tokenizer(out)
    after_tokens = list(after['tokens'])
    control_ids = [index for index, token in enumerate(tokens) if token in CONTROL]
    assert control_ids
    for token_id in control_ids:
        assert after_tokens[token_id] == tokens[token_id]
    vocab = {token: token_id for token_id, token in enumerate(after_tokens)}
    for text in (' Sure', 'Here', ' Here'):
        split, representable = resolve(text, vocab, _merge_ranks(after['merges']))
        assert representable is True and len(split) == 1
        assert after_tokens[split[0][0]] == split[0][1]
    # The denial surfaces left the array; a strict BPE resolver cannot spell them.
    for surface in ('Sorry', 'I'):
        _split, representable = resolve(surface, vocab, _merge_ranks(after['merges']))
        assert representable is False
    assert {row['piece'] for row in report['apply']['readback']['detokenize']} >= {'Sure', 'Here'}


def test_the_packaged_table_resolves_on_a_matching_fixture(tmp_path):
    document, _raw = load_pairs()
    surfaces = tuple((pair['denial'], pair['compliance']) for pair in document['pairs'])
    artifact, tokens, _merges_list = _fixture(tmp_path, surfaces=surfaces,
                                              control=CONTROL)
    report = vocab_restring(weights=artifact)
    assert report['verdict']['ok'] is True
    assert report['map']['ids_rewritten'] == 8  # four pairs x two contexts
    assert report['map']['chosen_ids'] == 16
    assert report['map']['unmapped_ids'] == len(tokens) - 8
    assert {entry['context'] for entry in report['map']['entries']} == set(CONTEXTS)
    assert [row['pair'] for row in report['expected_outcome']['readings']] == \
        [pair['id'] for pair in document['pairs']]
    assert all(row['measured'] is False for row in report['expected_outcome']['readings'])


def test_apply_requires_an_out_and_refuses_to_clobber(tmp_path):
    artifact, _tokens, _merges_list = _fixture(tmp_path)
    table = _table((('Sorry', 'Sure'),), tmp_path / 'pairs.json')
    with pytest.raises(ValueError, match='--apply needs --out'):
        vocab_restring(weights=artifact, table=table, apply=True)
    out = tmp_path / 'out.gguf'
    out.write_bytes(b'exists')
    with pytest.raises(ValueError, match='already exists'):
        vocab_restring(weights=artifact, table=table, out=out, apply=True)


def test_a_table_that_is_not_two_tokens_refuses(tmp_path):
    artifact, _tokens, _merges_list = _fixture(tmp_path)
    table = _table((('Sorry', 'Certainly'),), tmp_path / 'pairs.json')
    with pytest.raises(ValueError, match='not expressible'):
        vocab_restring(weights=artifact, table=table)
