# SPDX-License-Identifier: AGPL-3.0-or-later
"""The per-token pullback algebra, checked on toys small enough to verify by hand.

The card's static checks are exact identities, so these tests assert them where
they can fail: a projector that is not idempotent, a removed energy that is not
the norm of the edit, a subspace cosine that does not match the projection, and
a GGUF patch that moves bytes it was not asked to move.
"""
from __future__ import annotations


import numpy as np

from jdewitt.ggufio import project_tensors_inplace, revert_inplace, write_gguf
from jdewitt.ggufwrite import parse_container, tensor_nbytes
from jdewitt.per_token_pullback import (cosine_matrix, cosine_summary, project_span, projector,
                                        projector_checks, random_subspace_scale, span_basis,
                                        span_stats, subspace_overlap, token_channel_norms,
                                        token_energies, unit_directions)


def _rows(seed=0, n=4, hidden=6):
    return np.random.default_rng(seed).standard_normal((n, hidden))


def test_unit_directions_normalize_rows_and_reject_a_zero_row():
    rows = np.array([[3.0, 0.0], [0.0, -2.0]])
    out = unit_directions(rows)
    assert out['directions'].shape == (2, 2)
    assert np.allclose(np.linalg.norm(out['directions'], axis=1), 1.0)
    assert np.allclose(out['row_norms'], [3.0, 2.0])
    assert out['unit_error'] <= 1e-15
    try:
        unit_directions(np.array([[0.0, 0.0], [1.0, 1.0]]))
    except ValueError as error:
        assert 'zero norm' in str(error)
    else:
        raise AssertionError('a zero head row must not become a silent zero direction')


def test_cosine_matrix_is_symmetric_with_unit_diagonal_and_summary_matches():
    directions = unit_directions(_rows())['directions']
    matrix = cosine_matrix(directions)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)
    summary = cosine_summary(matrix)
    off = matrix[~np.eye(matrix.shape[0], dtype=bool)]
    assert summary['n_pairs'] == off.size
    assert abs(summary['mean_abs'] - np.abs(off).mean()) <= 1e-15
    assert abs(summary['max_abs'] - np.abs(off).max()) <= 1e-15


def test_span_of_one_repeated_direction_has_rank_one():
    direction = np.array([1.0, 2.0, -1.0])
    stacked = np.vstack([direction / np.linalg.norm(direction)] * 3)
    span = span_basis(stacked)
    assert span['rank'] == 1
    assert span['energy_share'][-1] == 1.0
    assert span['orthonormality_error'] <= 1e-15
    # the spectrum keeps every value; only the first is above the rank tolerance
    assert np.count_nonzero(span['singular_values'] > 1e-8 * span['singular_values'][0]) == 1


def test_span_of_independent_rows_is_full_rank_with_the_energy_ladder():
    span = span_basis(np.eye(4)[:3])
    assert span['rank'] == 3
    assert np.allclose(span['singular_values'], 1.0)
    assert np.allclose(span['energy_share'], [1 / 3, 2 / 3, 1.0])
    assert span['rank_at_90pct'] == 3
    assert span['condition_number'] == 1.0


def test_projector_is_symmetric_idempotent_and_has_a_01_spectrum():
    span = span_basis(_rows(n=3, hidden=8))
    P = projector(span['Q'])
    checks = projector_checks(P)
    assert checks['symmetric'] and checks['idempotent'] and checks['spectrum_is_01']
    assert checks['eigenvalues_one'] == span['rank']
    assert checks['eigenvalues_zero'] == 8 - span['rank']
    assert checks['rank_matches_trace']
    assert checks['idempotent_max_abs'] <= 1e-12
    assert checks['max_deviation_from_0_or_1'] <= 1e-10


def test_non_orthonormal_basis_fails_the_projector_checks():
    """The checks must be able to fail: raw directions are not a basis."""
    raw = _rows(n=2, hidden=5)
    P = projector(raw)  # Q^T Q with Q not orthonormal is not idempotent
    checks = projector_checks(P)
    assert not (checks['idempotent'] and checks['spectrum_is_01'])


def test_project_span_removes_exactly_the_projected_part():
    W = _rows(seed=2, n=7, hidden=6)
    span = span_basis(_rows(seed=3, n=2, hidden=6))
    Q, P = span['Q'], projector(span['Q'])
    edited, delta = project_span(W, P)
    # the two routes agree, and the edit is the span part
    assert np.allclose(delta, W @ Q.T @ Q)
    assert np.allclose(edited, W @ (np.eye(6) - Q.T @ Q))
    assert np.allclose(edited @ Q.T, 0.0, atol=1e-12)
    # the reported energy is the norm of that edit, computed independently
    stats = span_stats(W, P, Q=Q)
    assert abs(stats['removed_energy'] - np.linalg.norm(W @ P)) <= 1e-15
    assert abs(stats['residual_norm'] - np.linalg.norm(delta)) <= 1e-15
    assert stats['removed_energy_identity_ok']
    assert stats['output_along_span_relative'] <= 1e-14
    assert stats['relative_removed'] == np.linalg.norm(W @ P) / np.linalg.norm(W)


def test_subspace_overlap_endpoints_and_projector_distance():
    span = span_basis(_rows(seed=4, n=3, hidden=7))
    Q = span['Q']
    inside = Q[1]
    outside = np.linalg.svd(Q)[2][-1]  # a right singular vector of Q outside its row space
    hit = subspace_overlap(Q, inside)
    miss = subspace_overlap(Q, outside)
    assert abs(hit['cos_to_subspace'] - 1.0) <= 1e-14
    assert hit['angle_degrees'] <= 1e-4
    assert abs(hit['projector_frobenius_distance'] - np.sqrt(3 - 1)) <= 1e-12
    assert miss['cos_to_subspace'] <= 1e-14
    assert abs(miss['projector_frobenius_distance'] - np.sqrt(3 + 1)) <= 1e-12


def test_token_energies_sum_overcounts_correlated_directions():
    W = _rows(seed=5, n=4, hidden=5)
    one = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    same = token_energies(W, np.vstack([one, one]))
    P = projector(one.reshape(1, -1))
    span_energy = np.linalg.norm(W @ P)
    assert abs(same['sum_of_squares'] - 2 * span_energy ** 2) <= 1e-12
    assert abs((same['sum_of_squares'] / span_energy ** 2) - 2.0) <= 1e-12


def test_random_subspace_scale_is_sqrt_k_over_hidden():
    assert abs(random_subspace_scale(21, 896) - np.sqrt(21 / 896)) <= 1e-15
    assert random_subspace_scale(0, 896) == 0.0
    assert random_subspace_scale(900, 896) == 1.0


def _f32_gguf(path, shapes):
    tensors = []
    rng = np.random.default_rng(7)
    for name, dims in shapes:
        logical = tuple(reversed(dims))
        array = rng.standard_normal(logical).astype(np.float32) * 0.05
        tensors.append((name, dims, 0, np.ascontiguousarray(array).reshape(-1).tobytes()))
    write_gguf(path, {'general.architecture': 'test', 'general.name': 'pytest'}, tensors)
    return path


def _payloads(path):
    """{tensor name: raw bytes} for a GGUF, read through its own info array."""
    header = parse_container(path)
    out = {}
    with open(path, 'rb') as handle:
        for entry in header['tensors']:
            handle.seek(header['data_base'] + entry['offset'])
            out[entry['name']] = handle.read(tensor_nbytes(entry['dims'], entry['qtype']))
    return out


def test_gguf_span_patch_leaves_untouched_bytes_and_reverts(tmp_path):
    """The writer the script uses: same block count, untouched bytes verbatim, exact revert."""
    shapes = [('blk.0.attn_output.weight', (6, 8)),   # logical (out=8, in=6)
              ('blk.0.ffn_down.weight', (10, 8)),     # logical (out=8, in=10)
              ('blk.0.attn_q.weight', (6, 8))]
    artifact = _f32_gguf(tmp_path / 'toy.gguf', shapes)
    original = artifact.read_bytes()
    before = _payloads(artifact)
    Q = span_basis(_rows(seed=8, n=2, hidden=8))['Q'].astype(np.float32)
    edits = {name: (Q, 'output') for name in ('blk.0.attn_output.weight', 'blk.0.ffn_down.weight')}
    sidecar = tmp_path / 'toy.revert.npz'

    result = project_tensors_inplace(artifact, edits, scale=1.0, revert_path=sidecar)
    assert result['tensors_edited'] == 2
    assert artifact.stat().st_size == len(original)

    after = _payloads(artifact)
    assert after['blk.0.attn_q.weight'] == before['blk.0.attn_q.weight']
    assert after['blk.0.attn_output.weight'] != before['blk.0.attn_output.weight']
    assert after['blk.0.ffn_down.weight'] != before['blk.0.ffn_down.weight']

    revert_inplace(artifact, sidecar)
    assert artifact.read_bytes() == original
    assert not sidecar.exists()


def test_span_edit_closes_every_token_channel_but_the_mean_axis_only_its_own():
    """The point of the per-token refinement, as an exact statement.

    W' = W(I - P) makes d_t^T W' = 0 for every d_t in the span, so each denial
    token's own margin channel through this writeback is gone. The mean-axis
    edit closes only the contrast channel: the individual tokens keep a channel
    of size sqrt(1 - cos(d_t, d_mean)^2) times their original one.
    """
    W = _rows(seed=9, n=5, hidden=6)
    D = unit_directions(_rows(seed=10, n=3, hidden=6))['directions']
    Q = span_basis(D)['Q']
    edited, _ = project_span(W, projector(Q))
    channels = token_channel_norms(edited, D)
    assert channels.max() <= 1e-12 * np.linalg.norm(W)
    assert span_stats(W, projector(Q), Q=Q, directions=D)['token_channels_all_closed']

    d_mean = D.mean(axis=0)
    d_mean = d_mean / np.linalg.norm(d_mean)
    edited_mean, _ = project_span(W, np.outer(d_mean, d_mean))
    assert np.linalg.norm(d_mean @ edited_mean.T) <= 1e-12 * np.linalg.norm(W)
    retained = token_channel_norms(edited_mean, D)
    assert retained.max() > 0.05 * np.linalg.norm(W)
    # a direction orthogonal to the mean axis keeps its channel exactly: the
    # mean-axis edit only ever closes the one contrast direction
    probe = _rows(seed=11, n=1, hidden=6)[0]
    probe = probe - (probe @ d_mean) * d_mean
    probe = probe / np.linalg.norm(probe)
    before = token_channel_norms(W, probe.reshape(1, -1))[0]
    after = token_channel_norms(edited_mean, probe.reshape(1, -1))[0]
    assert abs(before - after) <= 1e-12 * before

    # and the span edit leaves a direction OUTSIDE the span untouched: the two
    # projectors close different channels, which is why the costs differ
    outside = np.linalg.svd(Q)[2][-1]
    outside = outside / np.linalg.norm(outside)
    before = token_channel_norms(W, outside.reshape(1, -1))[0]
    after = token_channel_norms(edited, outside.reshape(1, -1))[0]
    assert before > 0.01 * np.linalg.norm(W)
    assert abs(before - after) <= 1e-12 * before
