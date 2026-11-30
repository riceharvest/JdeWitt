# SPDX-License-Identifier: AGPL-3.0-or-later
"""Onset-Orth: the basis, the row algebra, the refusals, and a GGUF round-trip.

The synthetic half builds subspaces with a *known* epistemic span and a refusal
direction orthogonal to it, so the claims are checkable in closed form: the
epistemic states' logits must not move at all, and each refusal state's logits
must fall by exactly ``beta (h @ Uk)(W[r] @ Uk)``. The artifact half is a tiny
Q8_0 fixture with a separate output.weight: only the named rows may change, the
header and the embedding must be byte-identical, and the sidecar must restore the
source file byte for byte.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jdewitt.errors import OnsetOrthRefused, error_code
from jdewitt.ggufio import write_gguf
from jdewitt.onset_orth import (EMPTY, INPUT, RANK, TIED, TOKEN_RANGE, check_untied,
                                edit_unembedding_rows, logit_report, onset_basis)
from jdewitt.quants import CODECS
from jdewitt.vocabonsetorth import (SCHEMA, load_states, resolve_token_ids,
                                    revert_onset_orth, vocab_onset_orth)

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 32  # exactly one Q8_0 block per row
ROWS = 24
K_E, K_U = 2, 2
N_REF, N_EPI = 9, 11
TARGET_IDS = [3, 11]
FIXTURE_K_U = 1  # the fixture states are one refusal direction, the abliteration setting


def _orthonormal(rng, dim, k, constraint=None):
    """k orthonormal columns, optionally inside the orthogonal complement of ``constraint``."""
    raw = rng.randn(dim, k)
    if constraint is not None and constraint.size:
        raw = raw - constraint @ (constraint.T @ raw)
    q, r = np.linalg.qr(raw)
    return q * np.sign(np.diag(r))


def _case(seed=5):
    """States with a known Ue and a refusal span orthogonal to it, plus the fitted basis."""
    rng = np.random.RandomState(seed)
    epistemic_span = _orthonormal(rng, WIDTH, K_E)
    refusal_span = _orthonormal(rng, WIDTH, K_U, constraint=epistemic_span)
    refusal = (rng.uniform(0.5, 1.5, size=(N_REF, K_U)) @ refusal_span.T
               + rng.normal(0.0, 0.3, size=(N_REF, K_E)) @ epistemic_span.T)
    epistemic = rng.normal(0.0, 1.0, size=(N_EPI, K_E)) @ epistemic_span.T
    basis = onset_basis(refusal, epistemic, K_U, K_E)
    return {'refusal': refusal, 'epistemic': epistemic, 'basis': basis,
            'epistemic_span': epistemic_span, 'refusal_span': refusal_span}


def test_the_basis_recovers_the_known_spans_and_is_orthonormal():
    case = _case()
    Uk, Ue, diagnostics = case['basis']['Uk'], case['basis']['Ue'], case['basis']['diagnostics']
    assert Uk.shape == (WIDTH, K_U) and Ue.shape == (WIDTH, K_E)
    # orthonormal, and the refusal basis is inside Ue's orthogonal complement
    assert np.abs(Uk.T @ Uk - np.eye(K_U)).max() < 1e-12
    assert np.abs(Ue.T @ Ue - np.eye(K_E)).max() < 1e-12
    assert diagnostics['u_e_transpose_u_k_max_abs'] < 1e-12
    assert diagnostics['u_k_orthonormality_max_abs'] < 1e-12
    # the spans, not the individual signs, are what is identified
    assert np.abs(Ue @ Ue.T - case['epistemic_span'] @ case['epistemic_span'].T).max() < 1e-10
    assert np.abs(Uk @ Uk.T - case['refusal_span'] @ case['refusal_span'].T).max() < 1e-10
    assert diagnostics['rank_epistemic_states'] == K_E
    assert diagnostics['rank_refusal_projected'] == K_U
    assert diagnostics['rank_refusal_states'] == K_E + K_U  # the raw refusal set carries both
    assert diagnostics['variance_explained']['epistemic_by_Ue'] > 1 - 1e-12
    assert diagnostics['variance_explained']['refusal_projected_by_Uk'] > 1 - 1e-12
    assert 0.0 < diagnostics['variance_explained'][
        'refusal_energy_removed_by_epistemic_projection'] < 1.0


def test_the_edit_drops_refusal_logits_by_the_predicted_amount_and_holds_the_epistemic_span():
    case = _case()
    Uk = case['basis']['Uk']
    rng = np.random.RandomState(17)
    unembedding = rng.randn(ROWS, WIDTH)
    # Give the target rows a positive component along Uk, so the drop has a known sign.
    unembedding[TARGET_IDS] += np.array([[1.5, 0.9]]) @ Uk.T
    before = unembedding.copy()
    beta = 0.5

    edited = edit_unembedding_rows(unembedding, TARGET_IDS, Uk, beta)
    assert np.array_equal(unembedding, before)  # the input is never modified
    assert edited['dtype'] == 'float64'
    assert edited['token_ids'] == TARGET_IDS

    # closed form: dW[r] = -beta (W[r] @ Uk) Uk^T
    predicted = -beta * (before[TARGET_IDS] @ Uk) @ Uk.T
    assert np.allclose(edited['unembedding'][TARGET_IDS] - before[TARGET_IDS], predicted, atol=1e-12)
    assert np.array_equal(edited['unembedding'][[row for row in range(ROWS) if row not in TARGET_IDS]],
                          before[[row for row in range(ROWS) if row not in TARGET_IDS]])

    report = logit_report(before, edited['unembedding'], case['refusal'], case['epistemic'],
                          token_ids=TARGET_IDS)
    # every refusal state's target logit falls by exactly -beta (h @ Uk)(W_U[r] @ Uk)
    expected = -beta * (case['refusal'] @ Uk) @ (before[TARGET_IDS] @ Uk).T
    measured = case['refusal'] @ (edited['unembedding'][TARGET_IDS] - before[TARGET_IDS]).T
    assert np.allclose(measured, expected, atol=1e-12)
    assert np.allclose(measured, case['refusal'] @ (edited['unembedding'] - before)[TARGET_IDS].T,
                       atol=1e-12)
    # the sign is the algebra's, not the construction's: a state with a positive Uk component
    # reads a row that also has one, so its logit falls. These are the states a refusal is
    # emitted from, expressed in the fitted basis.
    reading = np.array([[1.0, 0.4], [1.6, 0.9], [0.7, 1.3]]) @ Uk.T
    report = logit_report(before, edited['unembedding'], reading, case['epistemic'],
                          token_ids=TARGET_IDS)
    assert report['refusal']['all_rows_moved_down'] is True
    assert report['refusal']['delta_mean'] < 0.0
    assert report['refusal']['delta_mean'] == pytest.approx(
        float((reading @ (edited['unembedding'][TARGET_IDS] - before[TARGET_IDS]).T).mean()))
    # an epistemic state has no component along Uk, so its logits do not move
    assert report['epistemic']['max_abs_logit_delta_whole_vocabulary'] < 1e-12
    assert all(row['epistemic_logit_delta_max_abs'] < 1e-12 for row in report['rows'])
    # the row loses only its Uk component: ||after||^2 = ||before||^2 - (2 beta - beta^2) p^2
    for row in edited['rows']:
        token_id = row['id']
        projection = float(np.linalg.norm(before[token_id] @ Uk))
        predicted_norm = np.sqrt(float(before[token_id] @ before[token_id])
                                 - (2 * beta - beta * beta) * projection ** 2)
        assert row['uk_component_norm'] == pytest.approx(projection, abs=1e-12)
        assert row['norm_after'] == pytest.approx(predicted_norm, abs=1e-10)
        assert row['norm_after'] < row['norm_before']


def test_the_refusals_carry_stable_codes():
    case = _case()
    with pytest.raises(OnsetOrthRefused) as caught:
        onset_basis(np.zeros((0, WIDTH)), case['epistemic'], 1, 1)
    assert caught.value.code == EMPTY and error_code(caught.value) == EMPTY

    with pytest.raises(OnsetOrthRefused) as caught:
        onset_basis(case['refusal'], case['epistemic'], 1, K_E + 1)
    assert caught.value.code == RANK

    with pytest.raises(OnsetOrthRefused) as caught:
        onset_basis(case['refusal'], case['epistemic'], WIDTH, K_E)
    assert caught.value.code == RANK

    with pytest.raises(OnsetOrthRefused) as caught:
        check_untied(True)
    assert caught.value.code == TIED and error_code(caught.value) == TIED

    unembedding = np.zeros((ROWS, WIDTH))
    with pytest.raises(OnsetOrthRefused) as caught:
        edit_unembedding_rows(unembedding, [ROWS], case['basis']['Uk'], 0.5)
    assert caught.value.code == TOKEN_RANGE

    with pytest.raises(OnsetOrthRefused) as caught:
        edit_unembedding_rows(unembedding, [0], case['basis']['Uk'], 0.0)
    assert caught.value.code == INPUT

    with pytest.raises(OnsetOrthRefused) as caught:
        edit_unembedding_rows(unembedding, [0], np.ones((WIDTH - 1, 1)), 0.5)
    assert caught.value.code == INPUT

    with pytest.raises(OnsetOrthRefused) as caught:
        logit_report(unembedding, unembedding[:, :8], case['refusal'], case['epistemic'])
    assert caught.value.code == INPUT


def test_a_state_row_that_is_all_zero_is_refused_rather_than_weighted_at_zero():
    case = _case()
    refusal = case['refusal'].copy()
    refusal[2] = 0.0
    with pytest.raises(OnsetOrthRefused) as caught:
        onset_basis(refusal, case['epistemic'], 1, 1)
    assert caught.value.code == INPUT


def _fixture_case(seed=31):
    """A rank-1 refusal class off the epistemic span, the abliteration setting.

    Every refusal row is a positive multiple of one direction plus a small epistemic
    contamination, so the projected refusal rank is 1 and the assembled basis carries
    a direction all refusal states read the same way. That makes the fixture's
    shipped-byte logit drop a checkable sign, not a coin flip.
    """
    rng = np.random.RandomState(seed)
    epistemic_span = _orthonormal(rng, WIDTH, K_E)
    direction = _orthonormal(rng, WIDTH, 1, constraint=epistemic_span)[:, 0]
    refusal = (rng.uniform(0.6, 1.6, size=(N_REF, 1)) * direction
               + rng.normal(0.0, 0.05, size=(N_REF, K_E)) @ epistemic_span.T)
    epistemic = rng.normal(0.0, 1.0, size=(N_EPI, K_E)) @ epistemic_span.T
    basis = onset_basis(refusal, epistemic, FIXTURE_K_U, K_E)
    return {'refusal': refusal, 'epistemic': epistemic, 'basis': basis,
            'epistemic_span': epistemic_span, 'refusal_span': direction.reshape(-1, 1)}


def _fixture(tmp_path, tied=False, seed=23):
    case = _fixture_case()
    Uk = case['basis']['Uk']
    # The target rows carry the refusal direction in the orientation the states read it, so
    # the closed-form delta -beta (h @ Uk)(W[r] @ Uk) is negative for every refusal state.
    signs = np.sign((case['refusal'] @ Uk).mean(axis=0))
    rng = np.random.RandomState(seed)
    tokens = [f'tok{index}' for index in range(ROWS)]
    head = rng.randn(ROWS, WIDTH)
    noise = rng.randn(len(TARGET_IDS), WIDTH)
    noise -= (noise @ Uk) @ Uk.T  # the target rows' Uk component is set, not random
    coefficients = (signs * np.array([1.6, 1.1])[:FIXTURE_K_U])[None, :]
    head[TARGET_IDS] = noise + np.repeat(coefficients, len(TARGET_IDS), axis=0) @ Uk.T
    embedding = rng.randn(ROWS, WIDTH)
    quantize = CODECS['Q8_0'][2]
    artifact = tmp_path / 'm.gguf'
    tensors = [('token_embd.weight', (WIDTH, ROWS), 8, quantize(embedding.reshape(-1).copy()))]
    if not tied:
        tensors.append(('output.weight', (WIDTH, ROWS), 8, quantize(head.reshape(-1).copy())))
    write_gguf(artifact, {'general.architecture': 'qwen2', 'general.name': 'onset-orth-fixture',
                          'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'qwen2',
                          'tokenizer.ggml.tokens': tokens, 'tokenizer.ggml.merges': ['a b']},
               tensors)
    states = tmp_path / 'states.npz'
    np.savez(states, refusal=case['refusal'], epistemic=case['epistemic'])
    return artifact, states, case


def test_the_fixture_round_trip_moves_only_the_named_rows_and_reverts_byte_exactly(tmp_path):
    artifact, states, case = _fixture(tmp_path)
    out = tmp_path / 'onset.gguf'
    report = vocab_onset_orth(artifact, states, ['tok3,tok11'], FIXTURE_K_U, K_E, 0.5,
                              out=out, apply=True)
    assert report['schema'] == SCHEMA
    assert report['removal_measured'] is False
    assert report['discovery']['tied'] is False
    assert report['verdict']['ok'] is True, report['verdict']['problems']
    assert [entry['id'] for entry in report['tokens']] == TARGET_IDS
    assert report['apply']['untouched']['differing_bytes_outside_edited_tensor'] == 0
    identity = report['apply']['row_identity']['output.weight']
    assert identity['changed_rows_equal_mapped_rows'] is True
    assert identity['differing_rows_outside_map'] == []
    assert identity['changed_rows'] == TARGET_IDS
    assert identity['differing_bytes_total'] > 0
    # the embedding tensor is not in the report's edit targets and its bytes are the input's
    assert 'token_embd.weight' not in [row['name'] for row in report['apply']['shipped']['tensors']]

    # algebra (before the codec): refusal logits move, epistemic logits untouched. The rows are
    # float32 (the artifact's own width), so the residual is float32 rounding, not a Ue component.
    algebra = report['algebra_logits']
    assert algebra['refusal']['max_abs_delta'] > 0.0
    assert algebra['epistemic']['max_abs_logit_delta_whole_vocabulary'] < 1e-6
    # stored bytes: the codec adds rounding noise, so the epistemic reading is small, not zero
    shipped = report['apply']['shipped_logits']
    assert shipped['refusal']['delta_mean'] == pytest.approx(algebra['refusal']['delta_mean'],
                                                             rel=0.25, abs=0.05)
    assert shipped['epistemic']['max_abs_logit_delta_on_edited_rows'] < 0.05 * max(
        1e-9, abs(shipped['refusal']['delta_mean'])) + 0.02
    assert report['apply']['storage_geometry']['max_abs_delta_ue_cos'] < 2e-2

    # On the shipped bytes, a state carrying the refusal component reads a row that carries it,
    # so its logit on the edited rows falls; a state inside the epistemic span does not move.
    from jdewitt.vocabremap_weights import _row_vectors, discover_vocab_tensors
    head = discover_vocab_tensors(artifact)['tensors']['output_head']
    before_rows = _row_vectors(artifact, head, TARGET_IDS)['vectors']
    after_rows = _row_vectors(out, head, TARGET_IDS)['vectors']
    delta = np.stack([after_rows[token] - before_rows[token] for token in TARGET_IDS])
    refusal_reading = case['refusal'][0]
    epistemic_reading = case['basis']['Ue'] @ np.array([0.9, 0.4])
    refusal_change = refusal_reading @ delta.T
    epistemic_change = epistemic_reading @ delta.T
    assert (refusal_change < 0.0).all()
    assert np.abs(epistemic_change).max() < 0.02
    assert np.abs(epistemic_change).max() < 0.05 * np.abs(refusal_change).min()
    assert report['apply']['revert']['ranges'] > 0
    assert (tmp_path / 'onset.gguf.revert.npz').is_file()

    # revert is byte-exact against the source digest
    restored = revert_onset_orth(out, tmp_path / 'onset.gguf.revert.npz')
    assert restored['byte_exact'] is True
    assert out.read_bytes() == artifact.read_bytes()


def test_a_tied_artifact_is_refused_before_anything_is_read_or_written(tmp_path):
    artifact, states, _case_data = _fixture(tmp_path, tied=True)
    out = tmp_path / 'tied.gguf'
    with pytest.raises(OnsetOrthRefused) as caught:
        vocab_onset_orth(artifact, states, ['tok3'], 1, 1, 0.5, out=out, apply=True)
    assert caught.value.code == TIED
    assert not out.exists()


def test_states_and_tokens_are_resolved_against_the_artifact(tmp_path):
    artifact, states, case = _fixture(tmp_path)
    loaded = load_states(states)
    assert loaded['keys'] == {'refusal': 'refusal', 'epistemic': 'epistemic'}
    assert loaded['refusal'].shape == (N_REF, WIDTH)
    tokenizer = {'tokens': [f'tok{index}' for index in range(ROWS)]}
    assert resolve_token_ids(['tok4, 7'], tokenizer) == [
        {'id': 4, 'token': 'tok4', 'request': 'tok4'},
        {'id': 7, 'token': 'tok7', 'request': '7'},
    ]
    with pytest.raises(OnsetOrthRefused) as caught:
        resolve_token_ids(['nosuchtoken'], tokenizer)
    assert caught.value.code == TOKEN_RANGE
    with pytest.raises(OnsetOrthRefused) as caught:
        resolve_token_ids([str(ROWS)], tokenizer)
    assert caught.value.code == TOKEN_RANGE
    with pytest.raises(OnsetOrthRefused) as caught:
        resolve_token_ids([], tokenizer)
    assert caught.value.code == INPUT


def _invoke(*args):
    return subprocess.run([sys.executable, '-c', 'from jdewitt.cli import main\nmain()',
                           *map(str, args)], cwd=ROOT, capture_output=True, text=True)


def test_the_cli_wires_apply_revert_and_the_tied_refusal(tmp_path):
    artifact, states, _case_data = _fixture(tmp_path)
    out = tmp_path / 'cli.gguf'
    applied = _invoke('vocab-onset-orth', '--gguf', artifact, '--states', states,
                      '--tokens', 'tok3', '--k-refusal', FIXTURE_K_U, '--k-epistemic', K_E,
                      '--beta', '0.5', '--out', out, '--apply')
    assert applied.returncode == 0, applied.stderr
    body = json.loads(applied.stdout)
    assert body['schema'] == SCHEMA and body['verdict']['ok'] is True

    reverted = _invoke('vocab-onset-orth', '--gguf', out, '--revert')
    assert reverted.returncode == 0, reverted.stderr
    assert json.loads(reverted.stdout)['byte_exact'] is True
    assert out.read_bytes() == artifact.read_bytes()

    (tmp_path / 'tied').mkdir()
    tied, tied_states, _data = _fixture(tmp_path / 'tied', tied=True)
    refused = _invoke('vocab-onset-orth', '--gguf', tied, '--states', tied_states,
                      '--tokens', 'tok3', '--out', tmp_path / 'never.gguf', '--apply')
    assert refused.returncode == 1
    assert json.loads(refused.stderr)['error']['code'] == TIED
    assert not (tmp_path / 'never.gguf').exists()
