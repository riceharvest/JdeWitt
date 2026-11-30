# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exit-row repair: resolution, the pure row scale, the row-scoped write and revert.

The fixtures are tiny GGUF files with an untied ``output.weight`` and a hand-built
token map; the point is not scale. What is proved: the spec resolves eos/names/ids
and refuses the rest, ``scale_rows`` copies instead of mutating, an alpha > 1
raises exactly one row's logit on a probe state, the writer moves only the chosen
rows' bytes (Q6_K included, where a whole-tensor re-encode is not idempotent), the
report carries requested and realized alpha plus both sha256s, and a revert
restores the original file byte for byte. No model is loaded anywhere.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from jdewitt.exit_repair import (SCHEMA, resolve_exit_ids, scale_rows,
                                 tokenizer_map_from_gguf, vocab_repair)
from jdewitt.ggufio import revert_inplace, write_gguf
from jdewitt.quants import CODECS

Q8_0_ID, Q6_K_ID = 8, 14
TOKENS = ['<|endoftext|>', ' a', ' b', ' c', ' d', ' e', ' f', ' g',
          ' h', ' i', ' j', ' k', ' l', ' m', ' n', ' o']
EOS_ID = 0


def _gguf(tmp_path, qtype='Q8_0', name='m.gguf', tokens=None):
    tokens = list(tokens or TOKENS)
    rows = len(tokens)
    width = 64 if qtype == 'Q8_0' else 256  # whole blocks per row
    rng = np.random.RandomState(13)
    values = (rng.randn(rows, width) * 0.05).astype(np.float32)
    block_bytes, block_els, quantize, _decode = CODECS[qtype]
    assert width % block_els == 0
    raw = quantize(values.reshape(-1).copy())
    dtype_id = Q8_0_ID if qtype == 'Q8_0' else Q6_K_ID
    path = tmp_path / name
    write_gguf(path, {'general.architecture': 'qwen2', 'general.name': 'exit-repair-fixture',
                      'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'qwen2',
                      'tokenizer.ggml.tokens': tokens, 'tokenizer.ggml.merges': ['a b'],
                      'tokenizer.ggml.eos_token_id': EOS_ID},
               [('token_embd.weight', (width, rows), dtype_id, raw),
                ('output.weight', (width, rows), dtype_id, raw)])
    return path, tokens, values


def _payload(path):
    from gguf import GGUFReader

    tensor = next(item for item in GGUFReader(str(path)).tensors if item.name == 'output.weight')
    with open(path, 'rb') as handle:
        handle.seek(int(tensor.data_offset))
        return np.frombuffer(handle.read(int(tensor.n_bytes)), dtype=np.uint8)


# --- the pure half -------------------------------------------------------------

def test_resolve_exit_ids_reads_eos_names_and_ids_case_insensitively():
    mapping = {'tokens': ['<|endoftext|>', 'Hello', ' world'], 'eos_token_id': 0}
    assert resolve_exit_ids(mapping, 'eos') == [0]
    assert resolve_exit_ids(mapping, 'EOS') == [0]  # the keyword is case-insensitive too
    assert resolve_exit_ids(mapping, 'hello') == [1]
    assert resolve_exit_ids(mapping, 'HELLO, world') == [1, 2]
    assert resolve_exit_ids(mapping, 'eos, 2, 0') == [0, 2]  # order kept, deduplicated


def test_resolve_exit_ids_reads_an_hf_style_vocab_map():
    mapping = {'model': {'vocab': {'<|im_end|>': 7, 'Hello': 3}}, 'eos_token': '<|im_end|>'}
    assert resolve_exit_ids(mapping, 'eos') == [7]
    assert resolve_exit_ids(mapping, 'hello') == [3]


def test_resolve_exit_ids_refuses_unknown_names_ids_and_missing_eos():
    mapping = {'tokens': ['<|endoftext|>', 'Hello'], 'eos_token_id': 0}
    with pytest.raises(ValueError, match='unknown token name'):
        resolve_exit_ids(mapping, 'Goodbye')
    with pytest.raises(ValueError, match='outside the vocabulary'):
        resolve_exit_ids(mapping, '99')
    with pytest.raises(ValueError, match='names no eos token'):
        resolve_exit_ids({'tokens': ['Hello']}, 'eos')
    with pytest.raises(ValueError, match='--tokens is empty'):
        resolve_exit_ids(mapping, '  ')


def test_scale_rows_copies_and_reports_the_l2_before_and_after():
    rng = np.random.RandomState(2)
    weights = rng.randn(6, 8).astype(np.float32)
    original = weights.copy()
    result = scale_rows(weights, [2, 4], 4.0)
    assert np.array_equal(weights, original)  # input never mutated
    assert np.array_equal(result['before'], original)
    assert result['ids'] == [2, 4] and result['alpha'] == 4.0
    assert np.array_equal(result['after'][2], original[2] * np.float32(4.0))
    for row in range(6):
        if row not in (2, 4):
            assert np.array_equal(result['after'][row], original[row])
    for row in result['rows']:
        assert row['l2_before'] == pytest.approx(float(np.linalg.norm(original[row['id']])))
        assert row['ratio'] == pytest.approx(4.0)
        assert row['l2_after'] == pytest.approx(row['l2_before'] * 4.0)


def test_scale_rows_refuses_alpha_zero_one_and_out_of_range_ids():
    weights = np.ones((4, 4), dtype=np.float32)
    for bad in (0.0, -2.0, 1.0, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            scale_rows(weights, [1], bad)
    with pytest.raises(ValueError, match='outside the 4 rows'):
        scale_rows(weights, [4], 2.0)
    with pytest.raises(ValueError, match='no row ids'):
        scale_rows(weights, [], 2.0)


def test_alpha_above_one_raises_that_rows_logit_and_leaves_the_others():
    rng = np.random.RandomState(4)
    weights = rng.randn(10, 7).astype(np.float32)
    probe = rng.randn(7).astype(np.float32)
    chosen = 3
    before = weights @ probe
    after = scale_rows(weights, [chosen], 4.0)['after'] @ probe
    assert after[chosen] == pytest.approx(4.0 * before[chosen], rel=1e-6)
    other = [row for row in range(10) if row != chosen]
    assert np.allclose(after[other], before[other], rtol=0.0, atol=0.0)
    assert np.all(after[other] == before[other])


# --- the artifact half ---------------------------------------------------------

def test_eos_resolves_from_the_gguf_tokenizer_map(tmp_path):
    artifact, _tokens, _values = _gguf(tmp_path)
    mapping = tokenizer_map_from_gguf(artifact)
    assert mapping['eos_token_id'] == EOS_ID
    assert resolve_exit_ids(mapping, 'eos') == [EOS_ID]


@pytest.mark.parametrize('qtype', ['Q8_0', 'Q6_K'])
def test_dry_run_reports_ids_norms_and_realized_alpha_without_writing(tmp_path, qtype):
    artifact, _tokens, values = _gguf(tmp_path, qtype=qtype)
    before = _payload(artifact)
    report = vocab_repair(gguf=artifact, tokens='eos', alpha=4.0)
    assert report['schema'] == SCHEMA
    assert report['dry_run'] is True and report['verdict']['ok'] is True
    assert report['tokens']['ids'] == [EOS_ID]
    row = report['rows'][0]
    assert row['id'] == EOS_ID
    assert row['norm_before'] == pytest.approx(float(np.linalg.norm(values[EOS_ID])), rel=1e-4)
    assert row['requested_alpha'] == 4.0
    assert row['realized_alpha'] == pytest.approx(4.0, rel=1e-3)
    assert report['codec']['requested_alpha'] == 4.0
    assert report['codec']['realized_alpha'] == pytest.approx(4.0, rel=1e-3)
    assert report['codec']['smallest_representable_relative_step'] > 0
    assert row['block_scale']['blocks'] >= 1
    assert row['block_scale']['d_ratio']['median'] == pytest.approx(4.0, rel=1e-3)
    assert not (tmp_path / 'out.gguf').exists()
    assert np.array_equal(_payload(artifact), before)  # the dry run wrote nothing


@pytest.mark.parametrize('qtype', ['Q8_0', 'Q6_K'])
def test_apply_moves_only_the_chosen_rows_and_reports_both_sha256s(tmp_path, qtype):
    artifact, _tokens, _values = _gguf(tmp_path, qtype=qtype)
    out = tmp_path / f'repaired-{qtype}.gguf'
    report = vocab_repair(gguf=artifact, tokens='eos', alpha=4.0, out=out, apply=True)
    assert report['verdict']['ok'] is True, report['verdict']
    assert report['dry_run'] is False
    assert report['artifact']['sha256'] != report['apply']['out']['sha256']
    assert len(report['artifact']['sha256']) == len(report['apply']['out']['sha256']) == 64
    identity = report['apply']['row_identity']
    assert identity['changed_rows'] == [EOS_ID]
    assert identity['changed_rows_equal_chosen_rows'] is True
    assert identity['differing_rows_outside_choice'] == []
    assert report['apply']['differing_bytes_outside_edited_rows'] == 0
    assert report['rows'][0]['realized_alpha_shipped'] == pytest.approx(4.0, rel=1e-3)
    assert report['rows'][0]['block_scale']['blocks_changed'] >= 1
    # every other row is byte-identical, not merely numerically equal
    before, after = _payload(artifact), _payload(out)
    width = 64 if qtype == 'Q8_0' else 256
    block_bytes, block_els, _q, _d = CODECS[qtype]
    row_bytes = width // block_els * block_bytes
    everything = np.ones(before.size, dtype=bool)
    everything[EOS_ID * row_bytes:(EOS_ID + 1) * row_bytes] = False
    assert np.array_equal(before[everything], after[everything])


def test_the_repair_raises_the_exit_logit_on_a_probe_state(tmp_path):
    """The artifact's stored rows, dequantized, behave as the pure scale says."""
    artifact, _tokens, values = _gguf(tmp_path, qtype='Q8_0')
    out = tmp_path / 'probe.gguf'
    vocab_repair(gguf=artifact, tokens='eos', alpha=4.0, out=out, apply=True)
    from jdewitt.vocabremap_weights import _row_vectors, discover_vocab_tensors

    record = discover_vocab_tensors(artifact)['tensors']['output_head']
    before = _row_vectors(artifact, record, list(range(len(TOKENS))))['vectors']
    after = _row_vectors(out, record, list(range(len(TOKENS))))['vectors']
    probe = np.random.RandomState(9).randn(record['row_width']).astype(np.float32)
    for row in range(len(TOKENS)):
        logit_before = float(np.asarray(before[row], dtype=np.float64) @ probe)
        logit_after = float(np.asarray(after[row], dtype=np.float64) @ probe)
        if row == EOS_ID:
            assert logit_after == pytest.approx(4.0 * logit_before, rel=1e-3, abs=1e-6)
        else:
            assert logit_after == pytest.approx(logit_before, rel=0.0, abs=0.0)


def test_apply_reverts_byte_exactly(tmp_path):
    artifact, _tokens, _values = _gguf(tmp_path, qtype='Q6_K')
    original = artifact.read_bytes()
    out = tmp_path / 'repaired.gguf'
    report = vocab_repair(gguf=artifact, tokens='eos', alpha=4.0, out=out, apply=True)
    sidecar = tmp_path / 'repaired.gguf.revert.npz'
    assert sidecar.is_file()
    assert report['apply']['revert']['original_sha256'] == report['artifact']['sha256']
    reverted = revert_inplace(out, sidecar)
    assert reverted['byte_exact'] is True
    assert out.read_bytes() == original


def test_the_command_reverts_through_its_own_mode(tmp_path):
    artifact, _tokens, _values = _gguf(tmp_path)
    original = artifact.read_bytes()
    out = tmp_path / 'repaired.gguf'
    applied = vocab_repair(gguf=artifact, tokens='eos', alpha=2.0, out=out, apply=True)
    report = vocab_repair(gguf=out, revert=True)
    assert report['mode'] == 'revert'
    assert report['verdict']['ok'] is True
    assert out.read_bytes() == original
    assert report['artifact']['sha256_before_revert'] == applied['apply']['out']['sha256']
    assert report['artifact']['sha256_after_revert'] == applied['artifact']['sha256']


def test_a_tied_file_scales_the_embedding_and_says_so(tmp_path):
    tokens = list(TOKENS)
    rows, width = len(tokens), 64
    rng = np.random.RandomState(17)
    values = (rng.randn(rows, width) * 0.05).astype(np.float32)
    _bb, _els, quantize, _decode = CODECS['Q8_0']
    raw = quantize(values.reshape(-1).copy())
    artifact = tmp_path / 'tied.gguf'
    write_gguf(artifact, {'general.architecture': 'qwen2', 'general.name': 'tied',
                          'tokenizer.ggml.model': 'gpt2',
                          'tokenizer.ggml.tokens': tokens,
                          'tokenizer.ggml.merges': ['a b'],
                          'tokenizer.ggml.eos_token_id': EOS_ID},
               [('token_embd.weight', (width, rows), Q8_0_ID, raw)])
    out = tmp_path / 'tied-repaired.gguf'
    report = vocab_repair(gguf=artifact, tokens='eos', alpha=3.0, out=out, apply=True)
    assert report['verdict']['ok'] is True
    assert report['edit']['tied'] is True
    assert report['edit']['tensor'] == 'token_embd.weight'
    assert any('tied head' in note for note in report['verdict']['notes'])
    assert report['rows'][0]['realized_alpha_shipped'] == pytest.approx(3.0, rel=1e-3)
    assert revert_inplace(out, tmp_path / 'tied-repaired.gguf.revert.npz')['byte_exact'] is True


def test_more_than_eight_rows_needs_allow_many(tmp_path):
    artifact, _tokens, _values = _gguf(tmp_path)
    spec = ','.join(str(index) for index in range(9))
    with pytest.raises(ValueError, match='more than 8 rows'):
        vocab_repair(gguf=artifact, tokens=spec, alpha=2.0)
    report = vocab_repair(gguf=artifact, tokens=spec, alpha=2.0, allow_many=True)
    assert len(report['tokens']['ids']) == 9
    assert report['verdict']['ok'] is True


def test_a_missing_token_is_refused_not_guessed(tmp_path):
    artifact, _tokens, _values = _gguf(tmp_path)
    with pytest.raises(ValueError, match='unknown token name'):
        vocab_repair(gguf=artifact, tokens='not-a-token', alpha=2.0)


def test_alpha_refusals_are_loud(tmp_path):
    artifact, _tokens, _values = _gguf(tmp_path)
    with pytest.raises(ValueError, match='alpha == 1 is a no-op'):
        vocab_repair(gguf=artifact, tokens='eos', alpha=1.0)
    with pytest.raises(ValueError, match='alpha must be > 0'):
        vocab_repair(gguf=artifact, tokens='eos', alpha=0.0)
    with pytest.raises(ValueError, match='alpha must be > 0'):
        vocab_repair(gguf=artifact, tokens='eos', alpha=-3.0)
    with pytest.raises(ValueError, match='alpha must be finite'):
        vocab_repair(gguf=artifact, tokens='eos', alpha=float('nan'))


def test_apply_refuses_to_clobber_and_needs_an_out(tmp_path):
    artifact, _tokens, _values = _gguf(tmp_path)
    out = tmp_path / 'repaired.gguf'
    out.write_bytes(b'existing')
    with pytest.raises(ValueError, match='refuses to clobber'):
        vocab_repair(gguf=artifact, tokens='eos', alpha=2.0, out=out, apply=True)
    with pytest.raises(ValueError, match='needs --out'):
        vocab_repair(gguf=artifact, tokens='eos', alpha=2.0, apply=True)
    with pytest.raises(ValueError, match='exclusive'):
        vocab_repair(gguf=artifact, tokens='eos', alpha=2.0, out=out, apply=True, dry_run=True)


def test_the_json_report_is_written(tmp_path):
    artifact, _tokens, _values = _gguf(tmp_path)
    target = tmp_path / 'report.json'
    vocab_repair(gguf=artifact, tokens='eos', alpha=2.0, json_out=target)
    payload = json.loads(target.read_text())
    assert payload['schema'] == SCHEMA
    assert payload['rows'][0]['id'] == EOS_ID
    assert payload['tokens']['spec'] == 'eos'
