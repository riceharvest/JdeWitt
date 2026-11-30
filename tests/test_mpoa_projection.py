# SPDX-License-Identifier: AGPL-3.0-or-later
"""MPOA and biprojection modes on synthetic tensors (no model, no GPU, no fixture)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from jdewitt.ggufio import axis_delta
from jdewitt.projections import (ProjectionModes, modes_from_args, mpoa_biprojected_weight,
                                 project_with_modes, roundtrip_by_codec)

OUT, IN = 48, 32


def _block(seed, rows, width):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((width, width)))
    return q[:rows]


@pytest.fixture(scope='module')
def w():
    return np.random.default_rng(7).standard_normal((OUT, IN)).astype(np.float32)


def _edited(w, delta):
    return w.astype(np.float64) + delta.astype(np.float64)


def _row_dev(w, e):
    a, b = np.linalg.norm(w.astype(np.float64), axis=1), np.linalg.norm(e, axis=1)
    return float(np.max(np.abs(a - b) / a))


def test_flags_off_is_the_old_path_bit_for_bit(w):
    axes = _block(1, 3, OUT)
    old = axis_delta(axes, w, 1.0, 'output')
    for modes in (None, ProjectionModes()):
        delta, info = project_with_modes(w, axes, 1.0, 'output', modes)
        assert np.array_equal(delta, old) and delta.dtype == old.dtype
        assert modes is None or info['default_path'] is True
    flags = SimpleNamespace(norm_preserve=None, winsor_quantile=None, protect_basis=None,
                            mpoa=None, biproject_basis=None, biproject_derive=None)
    assert modes_from_args(flags) is None
    assert modes_from_args(SimpleNamespace()) is None
    assert ProjectionModes().is_default()
    assert not ProjectionModes(mpoa='row').is_default()
    assert not ProjectionModes(biproject='readout').is_default()


def test_old_modes_serialise_without_the_new_keys():
    block = ProjectionModes(norm_preserve='row', winsor_quantile=0.9).to_json()
    assert set(block) == {'norm_preserve', 'norm_tolerance', 'winsor_quantile', 'protect'}


@pytest.mark.parametrize('space,axes_seed,rows', [('output', 2, 1), ('output', 3, 3),
                                                  ('input', 4, 2)])
def test_mpoa_row_restores_every_row_norm(w, space, axes_seed, rows):
    width = OUT if space == 'output' else IN
    axes = _block(axes_seed, rows, width)
    plain = _edited(w, axis_delta(axes, w, 1.0, space))
    delta, info = project_with_modes(w, axes, 1.0, space, ProjectionModes(mpoa='row'))
    assert _row_dev(w, plain) > 1e-3            # the instrument can fail
    assert _row_dev(w, _edited(w, delta)) < 1e-6
    assert info['norm']['met'] and info['mpoa']['degenerate_rows'] == 0


def test_mpoa_tensor_is_the_frobenius_mode(w):
    axes = _block(5, 3, OUT)
    a, _ = project_with_modes(w, axes, 1.0, 'output', ProjectionModes(mpoa='tensor'))
    b, _ = project_with_modes(w, axes, 1.0, 'output', ProjectionModes(norm_preserve='frobenius'))
    assert np.max(np.abs(a - b)) < 1e-5
    assert abs(np.linalg.norm(_edited(w, a)) - np.linalg.norm(w.astype(np.float64))) < 1e-5


def test_mpoa_row_is_not_renorm_in_output_space_but_is_in_input_space(w):
    out_axes, in_axes = _block(6, 3, OUT), _block(7, 2, IN)
    m, _ = project_with_modes(w, out_axes, 1.0, 'output', ProjectionModes(mpoa='row'))
    n, _ = project_with_modes(w, out_axes, 1.0, 'output', ProjectionModes(norm_preserve='row'))
    assert np.linalg.norm(m - n) / np.linalg.norm(n) > 1e-2
    m, _ = project_with_modes(w, in_axes, 1.0, 'input', ProjectionModes(mpoa='row'))
    n, _ = project_with_modes(w, in_axes, 1.0, 'input', ProjectionModes(norm_preserve='row'))
    assert np.max(np.abs(m - n)) < 1e-5


def test_mpoa_orthogonality_holds_before_the_rescale_and_where_it_is_exact(w):
    axes = _block(8, 3, OUT)
    w64 = w.astype(np.float64)
    unit = w64 / np.linalg.norm(w64, axis=1, keepdims=True)
    projected, _ = mpoa_biprojected_weight(unit, axes, None, 1.0, None)
    assert np.max(np.abs(axes @ projected)) < 1e-12
    tensor, _ = project_with_modes(w, axes, 1.0, 'output', ProjectionModes(mpoa='tensor'))
    assert np.linalg.norm(axes @ _edited(w, tensor)) < 1e-6
    in_axes = _block(9, 2, IN)
    row, _ = project_with_modes(w, in_axes, 1.0, 'input', ProjectionModes(mpoa='row'))
    assert np.linalg.norm(_edited(w, row) @ in_axes.T) < 1e-6
    # output-space row MPOA: the residual is real, reported, and < 1
    _delta, info = project_with_modes(w, axes, 1.0, 'output', ProjectionModes(mpoa='row'))
    residual = info['leakage']['shipped']['left_residual']
    assert 1e-4 < residual < 1.0


def test_biprojection_equals_the_four_term_formula_and_clears_both_sides(w):
    a, b = _block(10, 3, OUT), _block(11, 2, IN)
    delta, info = project_with_modes(w, a, 1.0, 'output', ProjectionModes(biproject=b))
    w64, pa, pb = w.astype(np.float64), a.T @ a, b.T @ b
    formula = w64 - pa @ w64 - w64 @ pb + pa @ w64 @ pb
    assert np.max(np.abs(_edited(w, delta) - formula)) < 1e-5
    shipped = info['leakage']['shipped']
    assert shipped['left_residual'] < 1e-6 and shipped['right_residual'] < 1e-6
    # the one-sided edit leaves the b side almost untouched: the metric is not a rubber stamp
    one = _edited(w, axis_delta(a, w, 1.0, 'output'))
    assert np.linalg.norm(one @ b.T) / np.linalg.norm(w64 @ b.T) > 0.5


def test_biprojection_input_space(w):
    c, d = _block(12, 2, IN), _block(13, 2, OUT)
    delta, info = project_with_modes(w, c, 1.0, 'input', ProjectionModes(biproject=d))
    shipped = info['leakage']['shipped']
    assert shipped['left_residual'] < 1e-6 and shipped['right_residual'] < 1e-6
    assert np.linalg.norm(d @ _edited(w, delta)) < 1e-6


def test_biproject_readout_collapses_to_removing_the_readout(w):
    a = _block(14, 3, OUT)
    delta, info = project_with_modes(w, a, 1.0, 'output', ProjectionModes(biproject='readout'))
    w64 = w.astype(np.float64)
    rows = np.linalg.svd(a @ w64, full_matrices=False)[2]
    assert np.max(np.abs(_edited(w, delta) - w64 @ (np.eye(IN) - rows.T @ rows))) < 1e-5
    assert info['biproject']['source'] == 'readout'


def test_strength_zero_is_a_noop_and_half_strength_matches_the_form(w):
    a, b = _block(15, 3, OUT), _block(16, 2, IN)
    zero, _ = project_with_modes(w, a, 0.0, 'output', ProjectionModes(biproject=b))
    assert np.max(np.abs(zero)) == 0.0
    half, _ = project_with_modes(w, a, 0.5, 'output', ProjectionModes(biproject=b))
    w64 = w.astype(np.float64)
    want = (np.eye(OUT) - 0.5 * a.T @ a) @ w64 @ (np.eye(IN) - 0.5 * b.T @ b) - w64
    assert np.max(np.abs(half - want)) < 1e-5


def test_width_keyed_second_basis_and_missing_width(w):
    a = _block(17, 2, OUT)
    modes = ProjectionModes(biproject={IN: _block(18, 2, IN), 999: _block(19, 2, 999)})
    _delta, info = project_with_modes(w, a, 1.0, 'output', modes)
    assert info['biproject']['source'] == 'supplied'
    with pytest.raises(ValueError, match='no biproject basis'):
        project_with_modes(w, a, 1.0, 'output', ProjectionModes(biproject={7: _block(20, 2, 7)}))


def test_degenerate_row_is_counted_not_hidden(w):
    c = _block(21, 2, IN)[:1]
    ww = w.copy()
    ww[5] = 3.0 * c[0].astype(np.float32)
    _delta, info = project_with_modes(ww, c, 1.0, 'input', ProjectionModes(mpoa='row'))
    assert info['mpoa']['degenerate_rows'] == 1 and info['norm']['met']


@pytest.mark.parametrize('build', [
    lambda: ProjectionModes(mpoa='row', norm_preserve='row'),
    lambda: ProjectionModes(mpoa='row', protect=_block(1, 2, OUT)),
    lambda: ProjectionModes(biproject='readout', winsor_quantile=0.9),
])
def test_incompatible_combinations_are_refused(build):
    with pytest.raises(ValueError, match='INPUT_ERROR'):
        build()


def test_bad_inputs_refuse(w):
    with pytest.raises(ValueError):
        ProjectionModes(mpoa='block')
    with pytest.raises(ValueError):
        ProjectionModes(biproject='nonsense')
    a = _block(22, 2, OUT)
    with pytest.raises(ValueError, match='NORM_TOLERANCE'):
        project_with_modes(w, a, 1.0, 'output', ProjectionModes(mpoa='row', norm_tolerance=1e-12))
    with pytest.raises(ValueError, match='zero readout'):
        project_with_modes(np.zeros_like(w), a, 1.0, 'output',
                           ProjectionModes(biproject='readout'))
    with pytest.raises(ValueError, match='wide'):
        project_with_modes(w, a, 1.0, 'output', ProjectionModes(biproject=_block(23, 2, 17)))


def test_roundtrip_cos_is_reported_per_codec():
    big = np.random.default_rng(3).standard_normal((64, 64)).astype(np.float32)
    a = _block(24, 2, 64)
    report = roundtrip_by_codec(big, a, 1.0, 'output', ProjectionModes(mpoa='row'),
                                codecs=('Q8_0', 'Q4_K'))
    by = {row['codec']: row for row in report['codecs']}
    assert by['Q8_0']['cos'] > 0.99 and by['Q8_0']['cos'] > by['Q4_K']['cos']
    assert report['modes']['mpoa'] == 'row'


def test_inputs_are_not_mutated(w):
    before = w.copy()
    a = _block(25, 2, OUT)
    project_with_modes(w, a, 1.0, 'output', ProjectionModes(mpoa='row', biproject='readout'))
    assert np.array_equal(w, before)


def test_grimjim_direction_biprojection_is_the_existing_protect_mode(w):
    """Lai's biprojected DIRECTION step, r <- unit(r - (r.mu) mu), is `protect=[mu]` (rank 1).

    That step lives in direction space; the two-sided weight projection added here is a
    different operation. This pins the claim made in MPOA.md so it cannot rot.
    """
    rng = np.random.default_rng(31)
    r, mu = rng.standard_normal(OUT), rng.standard_normal(OUT)
    mu /= np.linalg.norm(mu)
    r_hat = r / np.linalg.norm(r)
    r_proj = r_hat - (r_hat @ mu) * mu
    r_proj /= np.linalg.norm(r_proj)
    want = axis_delta(r_proj.astype(np.float32), w, 1.0, 'output')
    got, _ = project_with_modes(w, r_hat, 1.0, 'output', ProjectionModes(protect=mu[None, :]))
    assert np.max(np.abs(got - want)) < 1e-5
