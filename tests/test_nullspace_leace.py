# SPDX-License-Identifier: AGPL-3.0-or-later
"""The covariance-aware (LEACE-style) null-space mode: the operator, its numbers, refusals.

What each block proves, and what would make it fail:

* ``whitening`` -- the factor transform IS ``Sigma^{-1/2}``, checked against a covariance
  built independently with ``eigh``. A transform that only divided by the per-axis
  standard deviation (no ridge, no complement) fails on the off-span component.
* ``identity`` -- with the covariance estimated from exactly the rows the span mode
  protects, the two operators coincide to rounding, for several shapes. This is the
  honest boundary of the mode (whitening is a congruence that leaves ``span(B)``
  invariant), and it is what proves ``leace`` is the same guarantee in a different
  metric, not a second religion. A sign error, a missing ridge on the complement, or a
  projection taken in the wrong basis breaks it.
* ``fixture`` -- a synthetic keep distribution whose dominant covariance modes OUTNUMBER
  the recorded rows (``k = 24`` modes, ``n = 6`` recorded positions), the correlated
  nuisance the mode exists for. Both protected directions null the recorded rows; on a
  held-out draw from the same covariance the LEACE direction leaves a far smaller
  keep-write per unit of refusal alignment than the span direction. Both numbers are
  asserted to be finite and both reported in the failure message. A fixture where the
  covariance cannot be estimated (n ~ width) does NOT show the effect -- that is stated
  in the docstring and is why the fixture is deliberately low-rank.
* ``refusals`` -- ``ridge <= 0``, a non-finite ridge, one captured position, and
  non-finite writes raise; all-zero writes are degenerate and return the direction
  UNCHANGED (never a renormalised vector that would claim a protection).
* ``block`` -- a ``[K, d]`` block is protected row by row and every row stays orthogonal
  to the captured writes.

No torch, no GPU and no model: the operator is numpy and the arithmetic is the arithmetic.
"""
import numpy as np
import pytest

from jdewitt import nullspace as ns

WIDTH = 256
DOMINANT = 24


def _fixture(seed=0, *, width=WIDTH, dominant=DOMINANT, variance=100.0, noise=0.02,
             recorded=6, captured=64, mix=0.5):
    """A keep distribution with ``dominant`` high-variance modes plus a noise floor.

    ``recorded`` rows is what ``--null-space N`` sees and what the span mode protects;
    ``captured`` rows is the wider corpus the covariance mode whitens. The refusal
    direction is half inside the dominant subspace (the covariance-correlated nuisance)
    and half outside it, so neither mode can collapse onto it.
    """
    rng = np.random.default_rng(seed)
    axes, _ = np.linalg.qr(rng.normal(size=(width, dominant)))
    covariance = (axes * variance) @ axes.T + noise * np.eye(width)
    root = np.linalg.cholesky(covariance)
    captured_writes = root @ rng.normal(size=(width, captured))
    held_out = root @ rng.normal(size=(width, 3000))
    inside = axes @ rng.normal(size=dominant)
    inside /= np.linalg.norm(inside)
    outside = rng.normal(size=width)
    outside -= axes @ (axes.T @ outside)
    outside /= np.linalg.norm(outside)
    refusal = mix * inside + np.sqrt(1.0 - mix ** 2) * outside
    refusal /= np.linalg.norm(refusal)
    return {'captured': captured_writes, 'recorded': captured_writes[:, :recorded],
            'held_out': held_out, 'refusal': refusal, 'covariance': covariance}


def _rms(direction, matrix):
    """``||a^T B||`` per position: the keep-write norm the mode reports."""
    return float(np.sqrt(np.mean((direction @ matrix) ** 2)))


# ---------- (1) the whitening is the covariance's inverse root ----------

def test_whitening_factors_are_the_inverse_covariance_root():
    rng = np.random.default_rng(1)
    writes = rng.normal(size=(9, 7)) @ np.diag([5.0, 3.0, 1.0, 0.5, 2.0, 4.0, 0.25])
    ridge = 1e-2
    factors, facts = ns.whitening(writes, ridge)

    centre = writes - writes.mean(axis=1, keepdims=True)
    sigma = centre @ centre.T / (writes.shape[1] - 1) + ridge * np.eye(writes.shape[0])
    values, vectors = np.linalg.eigh(sigma)
    expected_down = vectors @ np.diag(1.0 / np.sqrt(values)) @ vectors.T
    expected_up = vectors @ np.diag(np.sqrt(values)) @ vectors.T

    probe = rng.normal(size=(5, writes.shape[0]))
    down = ns._scale(probe, factors['eigenbasis'], factors['down'], factors['tail_down'])
    up = ns._scale(probe, factors['eigenbasis'], factors['up'], factors['tail_up'])

    assert np.allclose(down, probe @ expected_down.T, atol=1e-10)
    assert np.allclose(up, probe @ expected_up.T, atol=1e-10)
    round_trip = ns._scale(down, factors['eigenbasis'], factors['up'], factors['tail_up'])
    assert np.allclose(round_trip, probe, atol=1e-10)   # Sigma^{+1/2} Sigma^{-1/2} = I
    assert facts['ridge'] == ridge and facts['samples'] == 7
    assert facts['covariance_rank'] == min(writes.shape[0], writes.shape[1] - 1)


# ---------- (2) the honest boundary: same sample => the same operator ----------

@pytest.mark.parametrize('width, samples', [(12, 5), (40, 9), (64, 17)])
def test_with_the_same_sample_the_two_modes_coincide(width, samples):
    """Same covariance sample as the constraint rows: LEACE IS the span projection."""
    rng = np.random.default_rng(width + samples)
    writes = rng.normal(size=(width, samples))
    direction = rng.normal(size=width)
    direction /= np.linalg.norm(direction)

    span, span_report = ns.protect_direction(direction, writes)
    leace, leace_report = ns.leace_protect(direction, writes, 1e-3)

    assert np.allclose(span, leace, atol=1e-9)
    assert leace_report['cos_retained'] == pytest.approx(span_report['cos_retained'], abs=1e-9)
    assert float(np.abs(leace @ writes).max()) < 1e-9
    assert float(np.abs(span @ writes).max()) < 1e-9
    # and the mode is visible in the report even where the operators agree
    assert leace_report['mode'] == 'leace' and leace_report['ridge'] == 1e-3


# ---------- (3) the fixture: the covariance mode pays less for the same removal ----------

@pytest.mark.parametrize('seed', [0, 1, 2])
def test_holdout_keep_write_at_equal_alignment_is_smaller_than_span(seed):
    fixture = _fixture(seed)
    recorded, captured = fixture['recorded'], fixture['captured']
    held_out, refusal = fixture['held_out'], fixture['refusal']

    span, _span_report = ns.protect_direction(refusal, recorded)
    leace, leace_report = ns.leace_protect(refusal, captured, 1e-3)

    # both null the rows the span mode was shown; only leace nulls the wider capture
    assert _rms(span, recorded) < 1e-9
    assert _rms(leace, recorded) < 1e-9
    assert _rms(span, captured) > 1e-2                 # span never saw the rest
    assert _rms(leace, captured) < 1e-9

    # equal refusal alignment: scale each protected direction to a unit dot with the
    # refusal direction it replaces, then measure the held-out keep-write.
    span_aligned = _rms(span, held_out) / float(refusal @ span)
    leace_aligned = _rms(leace, held_out) / float(refusal @ leace)

    assert 0.0 < float(refusal @ leace) < 1.0
    assert np.isfinite(span_aligned) and np.isfinite(leace_aligned)
    assert leace_aligned < span_aligned, (
        f'seed {seed}: leace {leace_aligned:.4f} vs span {span_aligned:.4f} '
        f'(unit-norm: leace {_rms(leace, held_out):.4f}, span {_rms(span, held_out):.4f})')
    # the numbers the report quotes: a factor, not a rounding difference
    assert leace_aligned < 0.5 * span_aligned
    print(f'seed {seed}: span {span_aligned:.4f}  leace {leace_aligned:.4f}  '
          f'cos {float(refusal @ span):.4f}/{float(refusal @ leace):.4f}')


# ---------- (4) refusals and the degenerate capture ----------

@pytest.mark.parametrize('ridge', [0.0, -1e-3, float('nan'), float('inf')])
def test_a_ridge_that_is_not_a_positive_finite_number_is_refused(ridge):
    writes = np.random.default_rng(0).normal(size=(8, 4))
    with pytest.raises(ValueError, match='ridge must be positive and finite'):
        ns.whitening(writes, ridge)
    with pytest.raises(ValueError, match='ridge must be positive and finite'):
        ns.leace_operator(writes, ridge)


def test_one_captured_position_has_no_covariance_and_is_refused():
    with pytest.raises(ValueError, match='at least two captured positions'):
        ns.leace_operator(np.ones((8, 1)), 1e-3)


def test_non_finite_writes_are_refused():
    writes = np.ones((8, 4))
    writes[2, 1] = np.nan
    with pytest.raises(ValueError, match='NaN/Inf'):
        ns.leace_operator(writes, 1e-3)


def test_all_zero_writes_are_degenerate_and_return_the_direction_unchanged():
    direction = np.linspace(-1.0, 1.0, 10)
    direction /= np.linalg.norm(direction)
    protected, report = ns.leace_protect(direction, np.zeros((10, 4)), 1e-3)
    assert report['degenerate'] is True and report['applied'] is False
    assert np.array_equal(protected, direction)


def test_a_direction_inside_the_protected_subspace_is_returned_unchanged():
    rng = np.random.default_rng(4)
    writes = rng.normal(size=(12, 6))
    direction = writes[:, 0] / np.linalg.norm(writes[:, 0])
    protected, report = ns.leace_protect(direction, writes, 1e-3)
    assert report['collapsed_rows'] == 1
    assert np.allclose(protected, direction, atol=1e-9)


# ---------- (5) the block path and the report ----------

def test_a_k_row_block_is_protected_row_by_row():
    fixture = _fixture(5)
    rng = np.random.default_rng(6)
    block = rng.normal(size=(3, WIDTH))
    block /= np.linalg.norm(block, axis=1, keepdims=True)

    protected, report = ns.leace_protect(block, fixture['captured'], 1e-3)

    assert protected.shape == block.shape
    assert np.allclose(np.linalg.norm(protected, axis=1), 1.0, atol=1e-9)
    assert float(np.abs(protected @ fixture['captured']).max()) < 1e-9
    assert report['rows'] == 3 and len(report['per_row']) == 3
    for row, entry in zip(protected, report['per_row']):
        assert 0.0 <= entry['cos_retained'] <= 1.0
        assert float(row @ row) == pytest.approx(1.0, abs=1e-9)


def test_the_report_names_the_mode_the_ridge_and_the_keep_write_norm():
    fixture = _fixture(7)
    direction = fixture['refusal']
    protected, report = ns.leace_protect(direction, fixture['captured'], 2e-3)

    assert report['mode'] == 'leace' and report['ridge'] == 2e-3
    assert report['applied'] is True and report['degenerate'] is False
    assert 0.0 <= report['cos_retained'] <= 1.0
    assert 0.0 <= report['whitened_norm_retained'] <= 1.0
    assert report['mahalanobis_norm_ratio'] > 0.0
    # the keep-write norm ||a^T W H||: finite before, zero after (the constraint)
    assert report['keep_write_before'] > 1.0
    assert report['keep_write_after'] < 1e-9 * report['keep_write_before']
    assert float(np.abs(protected @ fixture['captured']).max()) < 1e-9


def test_the_ridge_does_not_move_the_protected_direction():
    """``Sigma`` leaves ``span(B)`` invariant, so the whitening cancels: same direction.

    This is a theorem about the operator, not a tolerance. It is asserted because it is
    the reason the ridge is a CONDITIONING knob rather than a protection-strength knob:
    any positive ridge gives the same unit direction to float64 rounding, while the
    whitened diagnostics (and the float32 error) do depend on it.
    """
    fixture = _fixture(3)
    reference, _report = ns.leace_protect(fixture['refusal'], fixture['captured'], 1e-3)
    for ridge in (1e-6, 1e-4, 1e-2, 1e-1, 1.0):
        protected, report = ns.leace_protect(fixture['refusal'], fixture['captured'], ridge)
        assert np.allclose(protected, reference, atol=1e-9), f'ridge {ridge} moved the direction'
        assert report['ridge'] == ridge
        # the whitened norm the report carries DOES move with the ridge
    widths = [ns.leace_protect(fixture['refusal'], fixture['captured'], ridge)[1]
              ['whitened_norm_retained'] for ridge in (1e-6, 1e-3, 1e-1)]
    assert widths[0] < widths[1] < widths[2]


def test_the_ridge_sets_the_float32_conditioning_of_the_round_trip():
    torch = pytest.importorskip('torch')
    fixture = _fixture(4)
    reference, _report = ns.leace_protect(fixture['refusal'], fixture['captured'], 1e-3)
    errors = {}
    for ridge in (1e-9, 1e-6, 1e-3, 1e-1):
        operator, _facts = ns.leace_operator(fixture['captured'], ridge)
        via_torch = ns.leace_project_direction(
            torch.as_tensor(fixture['refusal'], dtype=torch.float32),
            ns.torch_operator(operator))
        errors[ridge] = float((via_torch.numpy() - reference).__abs__().max())
    # the whitening scales the noise directions by 1/sqrt(ridge): a tiny ridge whitens the
    # capture's own float32 rounding, the default does not. 1e-9 vs 1e-6 is a 30x
    # conditioning change; a 10x floor keeps the assertion about the mechanism, not the seed.
    assert errors[1e-9] > errors[1e-3]
    assert errors[1e-3] < 1e-4
    assert errors[1e-9] > 10.0 * errors[1e-6]


def test_the_torch_operator_is_the_numpy_one():
    torch = pytest.importorskip('torch')
    fixture = _fixture(8)
    operator, _facts = ns.leace_operator(fixture['captured'], 1e-3)
    tensor_operator = ns.torch_operator(operator)

    single, _report = ns.leace_protect(fixture['refusal'], fixture['captured'], 1e-3)
    via_torch = ns.leace_project_direction(torch.as_tensor(fixture['refusal']), tensor_operator)
    assert float((via_torch.numpy() - single).__abs__().max()) < 1e-5

    block = np.random.default_rng(9).normal(size=(2, WIDTH))
    numpy_block, _ = ns.leace_protect(block, fixture['captured'], 1e-3)
    torch_block = ns.leace_project_rows(torch.as_tensor(block, dtype=torch.float32),
                                        tensor_operator)
    assert float((torch_block.numpy() - numpy_block).__abs__().max()) < 1e-5
    # both null every captured write
    assert float(np.abs(torch_block.numpy() @ fixture['captured']).max()) < 1e-4
