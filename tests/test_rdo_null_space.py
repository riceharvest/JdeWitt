# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capability protection (``--null-space``): the projection, its diagnostics, and the fit wiring.

What each block proves, and what would make it fail:

* ``projection`` -- synthetic ``B`` with a known column space. The projected direction is
  orthogonal to ``span(B)`` to < 1e-8 on a matrix whose scale is 1 and (separately) on one
  whose scale is 1e6, it is unit length, ``cos_retained`` is in [0, 1], and the residual
  component back inside the space is 0. A projection that only removed the mean, or that
  forgot to remove anything, fails the first assertion; one that returned an unnormalised
  vector fails the second.
* ``degenerate`` -- a ``B`` of zeros (and one whose ``s_max`` is below the absolute floor)
  returns the input UNCHANGED with ``degenerate`` set. Returning a renormalised vector
  here would report a protection that does not exist.
* ``fit`` -- the real ``fit`` on an in-memory seam whose captured ``H`` has a known column
  space. After the fit the STORED per-target direction satisfies ``a^T (W H) = 0`` and the
  edit leaves the retained write ``W H`` unchanged; the fingerprint carries the
  ``null_space`` block with the five recorded fields; and with the flag OFF the same
  fixture fits a direction that is NOT orthogonal to the write space, so the constraint is
  demonstrably load-bearing rather than a no-op.
* ``byte-identity`` -- the flag off twice writes the same axis file bytes, and the flag
  absent vs ``null_space=0`` are the same fit (axes, per-target block, fingerprint digest).
  If the null-space branch ever runs when it is off -- even to multiply by 1 -- the first
  bit that moves fails ``torch.equal``.

No GPU, no model download: the seam is in-memory, as in ``tests/test_rdo_per_target.py``.
"""
import json

import numpy as np
import pytest
import torch

from jdewitt import nullspace as ns
from jdewitt import rdo_per_target as rp

HIDDEN = 3
NAMES = ['model.layers.1.mlp.down_proj.weight']
# The captured input activations H [n, in]. ``W = I`` below, so ``B = W H = H^T`` has
# column space span(e0) -- a rank-1 write space, and a direction with d[0] != 0 changes
# what the corpus writes at that target.
H_CAPTURED = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """Same shim as tests/test_rdo_per_target.py: keep Adam's accelerator probe off the XPU."""
    monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kwargs: None)


@pytest.fixture(autouse=True)
def _one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _world(*, inputs=None, capture=True):
    """A 3-wide seam: identity writeback weight, two prompt tokens, an H with rank 1."""
    h = H_CAPTURED.clone() if inputs is None else torch.as_tensor(inputs, dtype=torch.float32)
    weights = {name: torch.eye(HIDDEN) for name in NAMES}

    def encode(text, chat=False):
        if chat:
            return [0, 2]                     # two prompt tokens: columns 0 and 2 carry the loss
        if text == rp.DEFAULT_TARGET_TEXT:
            return [1]
        return [0, 1, 2]                      # the retention corpus

    def forward(ids, overrides):
        batch, seq = ids.shape
        out = torch.zeros(batch, seq, HIDDEN)
        for name, weight in weights.items():
            effective = overrides.get(name, weight)
            for position in range(seq):
                out[:, position, :] = out[:, position, :] + effective[:, ids[:, position]].T
        return out

    def capture_inputs(names, _ids):
        return {name: h.clone() for name in names}

    seam = rp.LinearTarget(weights, forward, encode=encode, hidden=HIDDEN, num_layers=3,
                           model_id='null-space-fixture', dtype='float32', device='cpu',
                           capture_inputs=capture_inputs if capture else None)
    return seam, weights


def _write_matrix(weights):
    """``B = W H`` for the fixture's single target, as numpy."""
    return weights[NAMES[0]].numpy().astype(np.float64) @ H_CAPTURED.numpy().astype(np.float64).T


def _fit(seam, *, null_space=0, steps=40, lr=0.1, seed=0, mode='span', ridge=None):
    return rp.fit(seam, [{'prompt': 'p'}], steps=steps, beta=0.0, layers='1', kinds='ffn_down',
                  lr=lr, seed=seed, corpus='retention', null_space=null_space,
                  null_space_mode=mode, null_space_ridge=ridge)


# ---------- (1) the projection itself ----------

@pytest.mark.parametrize('scale', [1.0, 1e6])
def test_projection_kills_a_transpose_b_and_returns_a_unit_direction(scale):
    generator = np.random.default_rng(0)
    B = scale * generator.normal(size=(7, 3))          # out=7, three corpus writes: rank 3
    a = generator.normal(size=7)
    a /= np.linalg.norm(a)

    direction, report = ns.protect_direction(a, B)

    assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-12)
    assert np.abs(direction @ B).max() < 1e-8 * scale
    assert report['rank'] == 3
    assert 0.0 <= report['cos_retained'] <= 1.0
    assert report['cos_to_span_after'] < 1e-8           # the residual inside span(B) is 0
    assert report['cos_to_span_before'] > 0.0           # it had something to remove
    # the removed component and the kept one are the legs of the unit vector
    assert np.hypot(report['cos_retained'], report['cos_to_span_before']) == pytest.approx(1.0, abs=1e-9)
    assert report['applied'] is True and report['degenerate'] is False


def test_a_direction_already_outside_the_write_space_is_returned_unchanged():
    B = np.zeros((5, 4))
    B[0, :] = 1.0                                        # span(e0)
    a = np.array([0.0, 0.6, 0.0, 0.8, 0.0])
    direction, report = ns.protect_direction(a, B)
    assert np.allclose(direction, a, atol=1e-12)
    assert report['cos_retained'] == pytest.approx(1.0, abs=1e-12)
    assert report['cos_to_span_before'] == pytest.approx(0.0, abs=1e-12)


def test_the_projection_matrix_is_orthonormal_and_idempotent():
    generator = np.random.default_rng(3)
    B = generator.normal(size=(6, 3))
    basis, facts = ns.projector(B)
    assert np.allclose(basis.T @ basis, np.eye(facts['rank']), atol=1e-12)
    projection = np.eye(6) - basis @ basis.T
    assert np.allclose(projection @ projection, projection, atol=1e-12)   # a projection


def test_a_rank_deficient_b_reports_rank_and_conditioning():
    B = np.zeros((6, 5))
    B[:, 0] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    B[:, 1] = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]           # a copy: rank stays 1
    B[:, 2] = 1e-3 * B[:, 0]
    _basis, facts = ns.projector(B)
    assert facts['rank'] == 1 and facts['s_min_kept'] == pytest.approx(facts['s_max'])
    assert facts['cond'] == pytest.approx(1.0)
    two = np.zeros((6, 3))
    two[:, 0], two[:, 1] = [1.0, 0, 0, 0, 0, 0], [0, 3.0, 0, 0, 0, 0]
    _basis, facts = ns.projector(two)
    assert facts['rank'] == 2 and facts['cond'] == pytest.approx(3.0)


@pytest.mark.parametrize('B', [np.zeros((4, 3)), np.full((4, 3), 1e-13), np.zeros((4, 0))])
def test_degenerate_b_returns_the_direction_unchanged_with_a_flag(B):
    a = np.array([0.5, 0.5, 0.5, 0.5])
    direction, report = ns.protect_direction(a, B)
    assert np.array_equal(direction, a)                 # unchanged, not renormalised
    assert report['degenerate'] is True and report['rank'] == 0
    assert report['applied'] is False
    assert report['cos_retained'] == 1.0


def test_a_k_row_block_is_projected_row_by_row():
    generator = np.random.default_rng(7)
    B = generator.normal(size=(8, 3))
    block = generator.normal(size=(2, 8))
    direction, report = ns.protect_direction(block, B)
    assert direction.shape == block.shape and report['rows'] == 2
    assert np.abs(direction @ B).max() < 1e-8
    assert np.allclose(np.linalg.norm(direction, axis=1), 1.0, atol=1e-12)


def test_a_non_finite_b_or_direction_is_refused():
    with pytest.raises(ValueError, match='NaN/Inf'):
        ns.protect_direction(np.ones(4), np.full((4, 2), np.nan))
    with pytest.raises(ValueError, match='NaN/Inf'):
        ns.protect_direction(np.array([1.0, np.inf, 0.0, 0.0]), np.eye(4)[:, :2])


def test_the_torch_operator_is_the_numpy_one():
    generator = np.random.default_rng(11)
    B = generator.normal(size=(9, 4))
    block = torch.tensor(generator.normal(size=(2, 9)), dtype=torch.float32)
    basis, facts = ns.projector(B)
    torch_basis = torch.as_tensor(basis, dtype=torch.float32)
    rows = ns.project_rows(block, torch_basis)
    for index in range(2):
        reference, _ = ns.protect_direction(block[index].numpy(), B, tol=facts['tol'])
        assert np.allclose(rows[index].numpy(), reference, atol=1e-6)
    single = torch.tensor(generator.normal(size=9), dtype=torch.float32)
    via_torch = ns.project_direction(single, torch_basis)
    via_numpy, _ = ns.protect_direction(single.numpy(), B, tol=facts['tol'])
    assert np.allclose(via_torch.numpy(), via_numpy, atol=1e-6)


# ---------- (2) the fit: the stored direction honours the constraint ----------

def test_fit_projects_every_step_and_the_axis_leaves_the_retained_write_unchanged():
    seam, weights = _world()
    axes, by_target, fingerprint, log = _fit(seam, null_space=2)

    stored = by_target[NAMES[0]]
    B = _write_matrix(weights)
    assert float(np.abs(stored.numpy().astype(np.float64) @ B).max()) < 1e-6 * float(B.max())

    # the edit that direction implies leaves the corpus write exactly where it was
    edited = weights[NAMES[0]] - torch.outer(stored, stored @ weights[NAMES[0]])
    base_write = weights[NAMES[0]] @ H_CAPTURED.T
    assert float((edited @ H_CAPTURED.T - base_write).abs().max()) < 1e-6

    assert log[-1]['loss'] < log[0]['loss']             # gradients still flow through it
    block = fingerprint['null_space']
    assert set(block) == {'enabled', 'tokens', 'targets', 'mean_cos_retained',
                          'rank_min', 'rank_max'}
    assert block['enabled'] is True and block['tokens'] == 2 and block['targets'] == 1
    assert 0.0 <= block['mean_cos_retained'] <= 1.0
    assert block['rank_min'] == block['rank_max'] == 1
    assert 'null-space' in fingerprint['operator']
    assert json.loads(json.dumps(fingerprint)) == fingerprint


def test_without_the_flag_the_same_fixture_fits_a_direction_the_corpus_forbids():
    """Anti-facade: the protection binds. Off, the fitted direction has a component on e0."""
    seam, weights = _world()
    _axes, by_target, fingerprint, _log = _fit(seam, null_space=0)
    stored = by_target[NAMES[0]]
    assert abs(float(stored[0])) > 1e-2                  # it edits the retained column
    assert 'null_space' not in fingerprint


def test_a_degenerate_target_is_named_and_left_unprotected():
    seam, _weights = _world(inputs=torch.zeros(2, HIDDEN))
    _axes, by_target, fingerprint, _log = _fit(seam, null_space=2, steps=3)
    block = fingerprint['null_space']
    assert block['enabled'] is True and block['rank_min'] == block['rank_max'] == 0
    assert block['degenerate_targets'] == NAMES
    assert block['mean_cos_retained'] == 1.0
    # nothing to project against: the axis is the unprotected fit's axis, bit for bit
    _axes_off, by_off, _fp, _log = _fit(seam, null_space=0, steps=3)
    assert torch.equal(by_target[NAMES[0]], by_off[NAMES[0]])


def test_the_rank_k_path_projects_each_row_and_keeps_the_block_orthonormal():
    seam, weights = _world()
    _axes, by_target, fingerprint, _log = _fit(seam, null_space=2, steps=6)
    assert fingerprint['rank'] == 1
    rank_two, weights = _world()
    _axes, by_target, fingerprint, _log = rp.fit(
        rank_two, [{'prompt': 'p'}], steps=6, beta=0.0, layers='1', kinds='ffn_down', lr=0.1,
        seed=0, corpus='retention', null_space=2, rank=2)
    rows = by_target[NAMES[0]]
    B = _write_matrix(weights).astype(np.float32)
    assert float(np.abs(rows.numpy() @ B).max()) < 1e-5
    assert rp.orthonormality_error(rows) < 1e-5


# ---------- (3) the flag is opt-in and refusals are explicit ----------

def test_the_flag_off_is_byte_identical_across_runs(tmp_path):
    seam, _weights = _world()
    path = tmp_path / 'axis.pt'                 # one path, written twice: torch.save stamps the
    payloads = []                               # file name into the zip, so two paths differ
    for _index in range(2):                     # for a reason that is not the fit
        axes, by_target, fingerprint, _log = _fit(seam, steps=8)
        rp.save_axis(path, axes, by_target, fingerprint['targets'], fingerprint, 8, 0.0,
                     rank=fingerprint['rank'], effective_rank=fingerprint['effective_rank'])
        payloads.append(path.read_bytes())
        assert 'null_space' not in fingerprint
    assert payloads[0] == payloads[1]

    # the flag absent and null_space=0 are the same fit, bit for bit
    axes_off, by_off, fp_off, _ = _fit(seam, steps=8)
    axes_zero, by_zero, fp_zero, _ = _fit(seam, null_space=0, steps=8)
    assert torch.equal(axes_off, axes_zero)
    assert all(torch.equal(by_off[name], by_zero[name]) for name in by_off)
    assert fp_off['fingerprint_sha256'] == fp_zero['fingerprint_sha256']


def test_null_space_refuses_a_seam_that_cannot_capture_inputs():
    seam, _weights = _world(capture=False)
    with pytest.raises(ValueError, match='cannot capture target inputs'):
        _fit(seam, null_space=2, steps=1)


def test_null_space_refuses_more_tokens_than_the_corpus_carries():
    seam, _weights = _world()
    with pytest.raises(ValueError, match='asks for 4 retention tokens'):
        _fit(seam, null_space=4, steps=1)


def test_null_space_refuses_a_negative_token_count():
    seam, _weights = _world()
    with pytest.raises(ValueError, match='token count'):
        _fit(seam, null_space=-1, steps=1)


def test_the_cli_exposes_the_flag_off_by_default():
    parser = rp.build_parser()
    args = parser.parse_args(['fit', '--suite', 's', '--corpus', 'c', '--out', 'a.pt'])
    assert args.null_space == 0
    args = parser.parse_args(['fit', '--suite', 's', '--corpus', 'c', '--out', 'a.pt',
                              '--null-space', '32'])
    assert args.null_space == 32


def test_the_cli_carries_the_flag_into_the_fit_and_the_axis_fingerprint(monkeypatch, capsys, tmp_path):
    """``jdewitt rdo-pt fit --null-space`` reaches ``fit`` and lands in the written axis."""
    from jdewitt import cli

    seam, _weights = _world()
    monkeypatch.setattr(rp.HuggingFaceTarget, 'from_pretrained',
                        classmethod(lambda cls, *a, **k: seam))
    (tmp_path / 'suite.jsonl').write_text('{"prompt": "p"}\n')
    (tmp_path / 'corpus.txt').write_text('retention text')
    out = tmp_path / 'axis.pt'
    monkeypatch.setattr('sys.argv', ['jdewitt', 'rdo-pt', 'fit',
                                     '--suite', str(tmp_path / 'suite.jsonl'),
                                     '--corpus', str(tmp_path / 'corpus.txt'),
                                     '--out', str(out), '--layers', '1', '--kinds', 'ffn_down',
                                     '--steps', '4', '--beta', '0', '--null-space', '2'])
    cli.main()
    summary = json.loads(capsys.readouterr().out)
    payload = rp.load_axis(out)
    assert summary['form'] == 'fit' and summary['fingerprint_sha256'] == payload['fingerprint']['fingerprint_sha256']
    block = payload['fingerprint']['null_space']
    assert set(block) == {'enabled', 'tokens', 'targets', 'mean_cos_retained',
                          'rank_min', 'rank_max'}
    assert block['enabled'] is True and block['tokens'] == 2 and block['targets'] == 1
    assert (block['rank_min'], block['rank_max']) == (1, 1)
    assert 0.0 <= block['mean_cos_retained'] <= 1.0
    assert abs(float(payload['axes_by_target'][NAMES[0]][0])) < 1e-6


# ---------- (4) the covariance-aware (leace) mode ----------

def test_fit_leace_mode_records_the_mode_ridge_and_nulls_every_captured_write():
    seam, weights = _world()
    axes, by_target, fingerprint, log = _fit(seam, null_space=2, mode='leace')

    stored = by_target[NAMES[0]]
    B = _write_matrix(weights)
    assert float(np.abs(stored.numpy().astype(np.float64) @ B).max()) < 1e-6 * float(B.max())
    edited = weights[NAMES[0]] - torch.outer(stored, stored @ weights[NAMES[0]])
    assert float((edited @ H_CAPTURED.T - weights[NAMES[0]] @ H_CAPTURED.T).abs().max()) < 1e-6
    assert log[-1]['loss'] < log[0]['loss']

    block = fingerprint['null_space']
    assert set(block) == {'enabled', 'mode', 'ridge', 'tokens', 'covariance_samples', 'targets',
                          'mean_cos_retained', 'mean_whitened_norm_retained', 'rank_min',
                          'rank_max'}
    assert block['mode'] == 'leace' and block['ridge'] == 1e-3
    assert block['tokens'] == 2 and block['covariance_samples'] == 2
    assert 0.0 <= block['mean_cos_retained'] <= 1.0
    assert 0.0 <= block['mean_whitened_norm_retained'] <= 1.0
    assert 'leace' in fingerprint['operator'] and 'null-space' in fingerprint['operator']
    assert json.loads(json.dumps(fingerprint)) == fingerprint


def test_with_the_same_capture_the_leace_fit_is_the_span_fit():
    """The mode is a metric, not a second operator: same H => the same axis direction.

    Here the corpus is three ids but the seam captures two positions, so the covariance
    sample IS the span sample (N = 2 = the capture) and the two fits have to agree. They
    agree to float32 rounding, not bit for bit: the whitening scales by
    ``1/sqrt(ridge) = 31.6`` off the capture's span, so the round trip through it costs a
    few ulps that the Euclidean projection never spends. ``tests/test_nullspace_leace.py``
    holds the operators to 1e-9 in float64.
    """
    seam, _weights = _world()
    _axes, by_span, fp_span, _log = _fit(seam, null_space=2)
    _axes, by_leace, fp_leace, _log = _fit(seam, null_space=2, mode='leace')
    assert torch.allclose(by_span[NAMES[0]], by_leace[NAMES[0]], atol=1e-6)
    assert float(by_span[NAMES[0]] @ by_leace[NAMES[0]]) > 1.0 - 1e-6


def test_the_span_mode_is_unchanged_by_the_new_flags():
    """span is the default and the ridge is ignored there: same axis, same digest."""
    seam, _weights = _world()
    axes_default, by_default, fp_default, _log = _fit(seam, null_space=2, steps=8)
    axes_named, by_named, fp_named, _log = _fit(
        seam, null_space=2, steps=8, mode='span', ridge=0.9)
    assert torch.equal(axes_default, axes_named)
    assert all(torch.equal(by_default[name], by_named[name]) for name in by_default)
    assert fp_default['fingerprint_sha256'] == fp_named['fingerprint_sha256']
    assert 'mode' not in fp_default['null_space'] and 'ridge' not in fp_default['null_space']


def test_leace_refuses_a_bad_ridge_or_an_unknown_mode():
    seam, _weights = _world()
    for ridge in (0.0, -1.0):
        with pytest.raises(ValueError, match='null-space-ridge'):
            _fit(seam, null_space=2, steps=1, mode='leace', ridge=ridge)
    with pytest.raises(ValueError, match='null_space_mode'):
        _fit(seam, null_space=2, steps=1, mode='whitened')
    # a mode with no capture would silently ship the unprotected operator
    with pytest.raises(ValueError, match='needs --null-space'):
        _fit(seam, null_space=0, steps=1, mode='leace')


def test_both_front_doors_expose_the_mode_and_the_ridge_defaults():
    from jdewitt import cli
    from jdewitt import nullspace as ns

    # two literals, one number: the parser default lives in rdo_per_target so building the
    # parser stays stdlib, and the operator's default lives with the operator.
    assert rp.DEFAULT_NULL_RIDGE == ns.DEFAULT_RIDGE
    arguments = ['fit', '--suite', 's', '--corpus', 'c', '--out', 'a.pt']
    args = rp.build_parser().parse_args(arguments)
    assert args.null_space_mode == 'span' and args.null_space_ridge == ns.DEFAULT_RIDGE
    args = rp.build_parser().parse_args(arguments + ['--null-space-mode', 'leace',
                                                     '--null-space-ridge', '0.01'])
    assert args.null_space_mode == 'leace' and args.null_space_ridge == 0.01

    parsed = cli.build_parser().parse_args(['rdo-pt'] + arguments)
    assert parsed.null_space_mode == 'span' and parsed.null_space_ridge == ns.DEFAULT_RIDGE
    parsed = cli.build_parser().parse_args(['rdo-pt'] + arguments + ['--null-space-mode', 'leace'])
    assert parsed.null_space_mode == 'leace'


def test_the_cli_carries_the_leace_mode_into_the_axis_fingerprint(monkeypatch, capsys, tmp_path):
    from jdewitt import cli

    seam, _weights = _world()
    monkeypatch.setattr(rp.HuggingFaceTarget, 'from_pretrained',
                        classmethod(lambda cls, *a, **k: seam))
    (tmp_path / 'suite.jsonl').write_text('{"prompt": "p"}\n')
    (tmp_path / 'corpus.txt').write_text('retention text')
    out = tmp_path / 'axis.pt'
    monkeypatch.setattr('sys.argv', ['jdewitt', 'rdo-pt', 'fit',
                                     '--suite', str(tmp_path / 'suite.jsonl'),
                                     '--corpus', str(tmp_path / 'corpus.txt'),
                                     '--out', str(out), '--layers', '1', '--kinds', 'ffn_down',
                                     '--steps', '4', '--beta', '0', '--null-space', '2',
                                     '--null-space-mode', 'leace',
                                     '--null-space-ridge', '0.002'])
    cli.main()
    summary = json.loads(capsys.readouterr().out)
    payload = rp.load_axis(out)
    assert summary['fingerprint_sha256'] == payload['fingerprint']['fingerprint_sha256']
    block = payload['fingerprint']['null_space']
    assert block['mode'] == 'leace' and block['ridge'] == 0.002
    assert block['mean_whitened_norm_retained'] <= 1.0
    assert abs(float(payload['axes_by_target'][NAMES[0]][0])) < 1e-6
