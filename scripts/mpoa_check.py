# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the MPOA and biprojection modes: synthetic maths, falsifiers, then the apply path.

Usage:
  JDEWITT_MPOA_BASELINE=/path/to/pre-change/tree python scripts/mpoa_check.py --human
  python scripts/mpoa_check.py --json-out PATH

NO MODEL, NO GPU, NO NETWORK. numpy + gguf, the repo's own quant codecs and the shipped
2-layer loop fixture. A check that cannot run is a FAIL, never a skip. The flags-off
byte-identity check needs the pre-change tree named in ``JDEWITT_MPOA_BASELINE``
(comparing the tree with itself would pass vacuously, so without it the check fails).

Every claim has a falsifier: the norm check is run against the plain projection (which must
FAIL it) and the orthogonality check against a deliberately broken kernel.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for entry in (str(REPO), str(REPO / 'scripts')):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import projection_modes_check as base_check  # noqa: E402  (shared fixture helpers)

FIXTURE = base_check.FIXTURE


def _blocks(seed, rows, width):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((width, width)))
    return q[:rows]


def _row_dev(w, e):
    a = np.linalg.norm(np.asarray(w, np.float64), axis=1)
    b = np.linalg.norm(np.asarray(e, np.float64), axis=1)
    return float(np.max(np.abs(b - a) / a))


def _fro_dev(w, e):
    a = float(np.linalg.norm(np.asarray(w, np.float64)))
    return abs(float(np.linalg.norm(np.asarray(e, np.float64))) - a) / a


def _ratio(a, b):
    return float(np.linalg.norm(a)) / (float(np.linalg.norm(b)) + 1e-30)


def _cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _refusal_code(call):
    try:
        call()
    except Exception as error:  # noqa: BLE001 - the refusal is the assertion
        return getattr(error, 'code', type(error).__name__)
    return None


def synthetic_checks(box):
    from jdewitt.ggufio import axis_delta
    from jdewitt.projections import (ProjectionModes, mpoa_biprojected_weight, modes_from_args,
                                     project_with_modes, roundtrip_by_codec)

    rng = np.random.default_rng(7)
    out_w, in_w = 48, 32
    w = rng.standard_normal((out_w, in_w)).astype(np.float32)
    w64 = w.astype(np.float64)
    a3 = _blocks(31, 3, out_w)           # output-space block, rank 3
    a1 = a3[:1]
    c2 = _blocks(32, 2, in_w)            # input-space block, rank 2
    b2 = _blocks(33, 2, in_w)            # supplied second basis for an output-space edit
    d2 = _blocks(34, 2, out_w)           # supplied second basis for an input-space edit

    # -- 0. flags off ----------------------------------------------------------------
    d_off, _ = project_with_modes(w, a3, 1.0, 'output', ProjectionModes())
    d_old = axis_delta(a3, w, 1.0, 'output')
    d_none, _ = project_with_modes(w, a3, 1.0, 'output', None)
    ns = SimpleNamespace(norm_preserve=None, norm_tolerance=1e-3, protect_basis=None,
                         winsor_quantile=None, mpoa=None, biproject_basis=None,
                         biproject_derive=None)
    old_json = ProjectionModes(norm_preserve='row').to_json()
    box.add('flags_off_delta_bitwise_equals_axis_delta',
            np.array_equal(d_off, d_old) and np.array_equal(d_none, d_old)
            and ProjectionModes().is_default() and modes_from_args(ns) is None
            and 'mpoa' not in old_json and 'biproject' not in old_json,
            {"delta_bitwise_equal": bool(np.array_equal(d_off, d_old)),
             "modes_from_args_flags_off_is_None": modes_from_args(ns) is None,
             "old_mode_json_has_no_new_keys": 'mpoa' not in old_json and 'biproject' not in old_json,
             "dtype": str(d_off.dtype)})

    # -- 1. MPOA row: row norms restored, in both spaces and ranks ------------------------
    cases = {}
    ok = True
    for label, axes, space in (('output_rank1', a1, 'output'), ('output_rank3', a3, 'output'),
                               ('input_rank2', c2, 'input')):
        delta, info = project_with_modes(w, axes, 1.0, space, ProjectionModes(mpoa='row'))
        edited = w64 + delta.astype(np.float64)
        plain = w64 + axis_delta(axes, w, 1.0, space).astype(np.float64)
        cases[label] = {"mpoa_worst_row_dev": float(f'{_row_dev(w, edited):.3e}'),
                        "plain_worst_row_dev": float(f'{_row_dev(w, plain):.3e}'),
                        "met": info['norm']['met']}
        ok = ok and _row_dev(w, edited) < 1e-6 and _row_dev(w, plain) > 1e-3
    box.add('mpoa_row_restores_every_row_norm', ok, cases)

    # -- 2. MPOA tensor: Frobenius norm restored; equals the existing frobenius mode ----------
    delta_t, info_t = project_with_modes(w, a3, 1.0, 'output', ProjectionModes(mpoa='tensor'))
    delta_f, _ = project_with_modes(w, a3, 1.0, 'output', ProjectionModes(norm_preserve='frobenius'))
    gap = float(np.max(np.abs(delta_t.astype(np.float64) - delta_f.astype(np.float64))))
    box.add('mpoa_tensor_restores_frobenius_and_equals_frobenius_mode',
            _fro_dev(w, w64 + delta_t) < 1e-6 and gap < 1e-5,
            {"frobenius_deviation": float(f'{_fro_dev(w, w64 + delta_t):.3e}'),
             "max_abs_gap_to_norm_preserve_frobenius": float(f'{gap:.3e}'),
             "why": 'every step before the last rescale is linear, so the scalar variant IS '
                    'plain projection + global rescale; it is exposed for completeness'})

    # -- 3. MPOA row is a different edit from norm_preserve=row in OUTPUT space, the same in INPUT -
    d_mrow, _ = project_with_modes(w, a3, 1.0, 'output', ProjectionModes(mpoa='row'))
    d_nrow, _ = project_with_modes(w, a3, 1.0, 'output', ProjectionModes(norm_preserve='row'))
    i_mrow, _ = project_with_modes(w, c2, 1.0, 'input', ProjectionModes(mpoa='row'))
    i_nrow, _ = project_with_modes(w, c2, 1.0, 'input', ProjectionModes(norm_preserve='row'))
    out_gap = float(np.linalg.norm(d_mrow.astype(np.float64) - d_nrow.astype(np.float64))
                    / np.linalg.norm(d_nrow))
    in_gap = float(np.max(np.abs(i_mrow.astype(np.float64) - i_nrow.astype(np.float64))))
    box.add('mpoa_row_differs_from_renorm_in_output_space_and_equals_it_in_input_space',
            out_gap > 1e-2 and in_gap < 1e-5,
            {"output_space_relative_delta_gap": float(f'{out_gap:.3e}'),
             "output_space_cos_mpoa_vs_renorm": round(_cos(d_mrow, d_nrow), 6),
             "input_space_max_abs_gap": float(f'{in_gap:.3e}')})

    # -- 4. orthogonality ---------------------------------------------------------------
    unit = w64 / np.linalg.norm(w64, axis=1, keepdims=True)
    unit_proj, _ = mpoa_biprojected_weight(unit, a3, None, 1.0, None)
    pre = float(np.max(np.abs(a3 @ unit_proj)))
    # shipped tensors, residual = ||D W'|| / ||D W|| (output) or ||W' D^T|| / ||W D^T|| (input)
    res = {}
    for label, mode, axes, space in (
            ('output_row', 'row', a3, 'output'), ('output_tensor', 'tensor', a3, 'output'),
            ('input_row', 'row', c2, 'input'), ('input_tensor', 'tensor', c2, 'input')):
        delta, _info = project_with_modes(w, axes, 1.0, space, ProjectionModes(mpoa=mode))
        e = w64 + delta.astype(np.float64)
        if space == 'output':
            res[label] = _ratio(axes @ e, axes @ w64)
        else:
            res[label] = _ratio(e @ axes.T, w64 @ axes.T)
    renorm_out, _ = project_with_modes(w, a3, 1.0, 'output', ProjectionModes(norm_preserve='row'))
    res_renorm = _ratio(a3 @ (w64 + renorm_out), a3 @ w64)
    box.add('mpoa_orthogonality',
            pre < 1e-12 and res['output_tensor'] < 1e-6 and res['input_row'] < 1e-6
            and res['input_tensor'] < 1e-6 and 1e-4 < res['output_row'] < 1.0,
            {"unit_row_projection_max_abs_D_W": float(f'{pre:.3e}'),
             "shipped_residual_fraction": {k: float(f'{v:.3e}') for k, v in res.items()},
             "reference_norm_preserve_row_output_residual": float(f'{res_renorm:.3e}'),
             "finding": 'output-space MPOA(row) is exactly orthogonal only BEFORE the per-row '
                        'rescale; the shipped tensor keeps the stated residual because D mixes '
                        'rows and the rescale is per row. Input-space and tensor variants are '
                        'exact.'})

    # -- 5. biprojection: explicit four-term formula, residuals both sides -----------------
    delta_b, info_b = project_with_modes(w, a3, 1.0, 'output', ProjectionModes(biproject=b2))
    pa, pb = a3.T @ a3, b2.T @ b2
    formula = w64 - pa @ w64 - w64 @ pb + pa @ w64 @ pb
    formula_gap = float(np.max(np.abs((w64 + delta_b.astype(np.float64)) - formula)))
    e_b = w64 + delta_b.astype(np.float64)
    left_res = _ratio(a3 @ e_b, a3 @ w64)
    right_res = _ratio(e_b @ b2.T, w64 @ b2.T)
    one_sided = w64 + axis_delta(a3, w, 1.0, 'output').astype(np.float64)
    one_right = _ratio(one_sided @ b2.T, w64 @ b2.T)
    box.add('biprojection_matches_four_term_formula_and_clears_both_sides',
            formula_gap < 1e-5 and left_res < 1e-6 and right_res < 1e-6 and one_right > 0.5,
            {"max_abs_gap_to_W-aaW-Wbb+aaWbb": float(f'{formula_gap:.3e}'),
             "left_residual": float(f'{left_res:.3e}'), "right_residual": float(f'{right_res:.3e}'),
             "one_sided_right_residual": round(one_right, 6),
             "reported_by_writer": info_b['leakage']['shipped'],
             "reported_one_sided": info_b['leakage']['one_sided_plain']})
    delta_bi, info_bi = project_with_modes(w, c2, 1.0, 'input', ProjectionModes(biproject=d2))
    e_bi = w64 + delta_bi.astype(np.float64)
    box.add('biprojection_input_space_clears_both_sides',
            _ratio(e_bi @ c2.T, w64 @ c2.T) < 1e-6 and _ratio(d2 @ e_bi, d2 @ w64) < 1e-6,
            {"right_residual": float(f'{_ratio(e_bi @ c2.T, w64 @ c2.T):.3e}'),
             "left_residual": float(f'{_ratio(d2 @ e_bi, d2 @ w64):.3e}'),
             "writer_report": info_bi['leakage']['shipped']})

    # -- 6. leakage measurement is a real measurement: a wrong basis cannot hide ----------
    wrong = _blocks(35, 2, in_w)
    left_only = w64 + axis_delta(a3, w, 1.0, 'output').astype(np.float64)
    seen = _ratio(left_only @ wrong.T, w64 @ wrong.T)
    box.add('leakage_metric_sees_unprojected_side',
            0.2 < seen < 1.2,
            {"one_sided_edit_residual_on_unprojected_basis": round(seen, 6),
             "why": 'if this read 0 the residual field would be a rubber stamp'})

    # -- 7. derived 'readout' basis ----------------------------------------------------------
    delta_r, info_r = project_with_modes(w, a3, 1.0, 'output', ProjectionModes(biproject='readout'))
    readout_rows = np.linalg.svd(a3 @ w64, full_matrices=False)[2]
    p_b = readout_rows.T @ readout_rows
    collapse = w64 @ (np.eye(in_w) - p_b)
    gap_r = float(np.max(np.abs(w64 + delta_r.astype(np.float64) - collapse)))
    box.add('biprojection_readout_collapses_to_removing_the_readout',
            gap_r < 1e-5 and info_r['leakage']['shipped']['right_residual'] < 1e-6
            and info_r['leakage']['one_sided_other_side_energy']['right_energy_fraction'] > 0.999999,
            {"max_abs_gap_to_W(I-P_B)": float(f'{gap_r:.3e}'),
             "derived_rows": info_r['biproject']['rows'],
             "plain_edit_energy_on_readout_side": info_r['leakage']['one_sided_other_side_energy'],
             "edit_energy_ratio_vs_plain": info_r['leakage']['edit_energy_ratio']})

    # -- 8. MPOA + biprojection compose; the right side stays exact -----------------------
    delta_mb, info_mb = project_with_modes(w, a3, 1.0, 'output',
                                           ProjectionModes(mpoa='row', biproject=b2))
    e_mb = w64 + delta_mb.astype(np.float64)
    box.add('mpoa_plus_biprojection_keeps_row_norms_and_right_side',
            _row_dev(w, e_mb) < 1e-6 and _ratio(e_mb @ b2.T, w64 @ b2.T) < 1e-6,
            {"worst_row_dev": float(f'{_row_dev(w, e_mb):.3e}'),
             "right_residual": float(f'{_ratio(e_mb @ b2.T, w64 @ b2.T):.3e}'),
             "left_residual": round(_ratio(a3 @ e_mb, a3 @ w64), 6),
             "cos_to_one_sided_plain": info_mb['leakage']['cos_to_one_sided_plain']})

    # -- 9. strength: s=0 is a no-op, s<1 matches the (I-sP) form ---------------------------
    d0, _ = project_with_modes(w, a3, 0.0, 'output', ProjectionModes(biproject=b2))
    d_half, _ = project_with_modes(w, a3, 0.5, 'output', ProjectionModes(biproject=b2))
    half = (np.eye(out_w) - 0.5 * pa) @ w64 @ (np.eye(in_w) - 0.5 * pb) - w64
    box.add('strength_zero_noop_and_half_strength_form',
            float(np.max(np.abs(d0))) == 0.0
            and float(np.max(np.abs(d_half.astype(np.float64) - half))) < 1e-5,
            {"max_abs_delta_at_s0": float(np.max(np.abs(d0))),
             "half_strength_gap": float(f'{np.max(np.abs(d_half.astype(np.float64) - half)):.3e}')})

    # -- 10. degenerate row (parallel to the removed input direction) is counted, not hidden -
    w_deg = w.copy()
    w_deg[5] = 3.0 * c2[0].astype(np.float32)
    _d, info_deg = project_with_modes(w_deg, c2[:1], 1.0, 'input', ProjectionModes(mpoa='row'))
    box.add('degenerate_row_reported_and_other_rows_still_exact',
            info_deg['mpoa']['degenerate_rows'] == 1 and info_deg['norm']['met'],
            {"degenerate_rows": info_deg['mpoa']['degenerate_rows'],
             "worst_live_row_dev": info_deg['norm']['relative_deviation']})

    # -- 11. refusals --------------------------------------------------------------------------
    codes = {
        'mpoa+norm_preserve': _refusal_code(lambda: ProjectionModes(mpoa='row', norm_preserve='row')),
        'mpoa+protect': _refusal_code(lambda: ProjectionModes(mpoa='row', protect=a3)),
        'biproject+winsor': _refusal_code(lambda: ProjectionModes(biproject=b2, winsor_quantile=0.9)),
        'biproject_wrong_width': _refusal_code(lambda: project_with_modes(
            w, a3, 1.0, 'output', ProjectionModes(biproject=_blocks(36, 2, 17)))),
        'tolerance_1e-12': _refusal_code(lambda: project_with_modes(
            w, a3, 1.0, 'output', ProjectionModes(mpoa='row', norm_tolerance=1e-12))),
        'readout_of_zero': _refusal_code(lambda: project_with_modes(
            np.zeros((out_w, in_w), np.float32), a3, 1.0, 'output',
            ProjectionModes(biproject='readout'))),
        'bad_variant': _refusal_code(lambda: ProjectionModes(mpoa='block')),
    }
    box.add('refusals_are_loud',
            codes['mpoa+norm_preserve'] == 'INPUT_ERROR' and codes['mpoa+protect'] == 'INPUT_ERROR'
            and codes['biproject+winsor'] == 'INPUT_ERROR' and codes['biproject_wrong_width']
            and codes['tolerance_1e-12'] == 'NORM_TOLERANCE'
            and codes['readout_of_zero'] == 'INPUT_ERROR' and codes['bad_variant'],
            codes)

    # -- 12. falsifiers: the instruments can fail ----------------------------------------------
    plain = w64 + axis_delta(a3, w, 1.0, 'output').astype(np.float64)
    broken, _ = mpoa_biprojected_weight(w64, a3[:2], None, 1.0, 'tensor')   # drops one direction
    broken_res = _ratio(a3 @ broken, a3 @ w64)
    no_rescale, _ = mpoa_biprojected_weight(w64 / np.linalg.norm(w64, axis=1, keepdims=True),
                                            a3, None, 1.0, None)
    box.add('falsifiers_fail_the_wrong_thing',
            _row_dev(w, plain) > 1e-3 and broken_res > 1e-3
            and _row_dev(w64 / np.linalg.norm(w64, axis=1, keepdims=True), no_rescale) > 1e-3,
            {"plain_projection_fails_row_norm_check_dev": float(f'{_row_dev(w, plain):.3e}'),
             "rank_short_kernel_fails_orthogonality_residual": float(f'{broken_res:.3e}'),
             "unrescaled_unit_projection_fails_row_norm_check_dev":
                 float(f'{_row_dev(w64 / np.linalg.norm(w64, axis=1, keepdims=True), no_rescale):.3e}')})

    # -- 13. quantize/dequantize round trip, cos vs the unquantized edit --------------------
    big = np.random.default_rng(3).standard_normal((256, 256)).astype(np.float32)
    big_a = _blocks(41, 3, 256)
    big_b = _blocks(42, 2, 256)
    codecs = ('Q8_0', 'Q6_K', 'Q4_K')
    trips = {}
    for label, modes in (('plain', None), ('mpoa_row', ProjectionModes(mpoa='row')),
                         ('mpoa_tensor', ProjectionModes(mpoa='tensor')),
                         ('biproject_supplied', ProjectionModes(biproject=big_b)),
                         ('biproject_readout', ProjectionModes(biproject='readout')),
                         ('mpoa_row+biproject', ProjectionModes(mpoa='row', biproject=big_b))):
        report = roundtrip_by_codec(big, big_a, 1.0, 'output', modes, codecs=codecs)
        trips[label] = {row['codec']: row['cos'] for row in report['codecs']}
    floor = {'Q8_0': 0.99, 'Q6_K': 0.97, 'Q4_K': 0.75}
    box.add('quantize_dequantize_cos_vs_unquantized_edit',
            all(trips[label][codec] >= floor[codec] for label in trips for codec in codecs),
            {"shape": [256, 256], "rank": 3, "cos_by_mode_and_codec": trips,
             "floors": floor,
             "note": 'cos compares (stored - original) with the unquantized intended delta'})


# ----------------------------------------------------------------------------- apply path

def fixture_checks(box, workdir):
    from jdewitt.edit import _apply_fitted, plan_edit
    from jdewitt.projections import modes_from_args

    if not FIXTURE.is_file():
        box.add('loop_fixture_present', False, {"path": str(FIXTURE)})
        return
    records = workdir / 'records.pt'
    base_check._write_records(records, rank=2)
    hidden = base_check.HIDDEN
    rng = np.random.default_rng(5)
    # the fixture's other-side widths differ per tensor kind (attn-out 256, ffn-down 512)
    np.savez(str(workdir / 'second.npz'),
             **{str(width): np.linalg.qr(rng.standard_normal((width, width)))[0][:2]
                for width in (hidden, 2 * hidden)})

    def make_args(out, **overrides):
        args = SimpleNamespace(
            gguf=FIXTURE, axes=None, axes_key='axes', per_target=False, records=records,
            bank=None, entry=None, delta_gguf=None, shape='perlayer', rank=2, scale=1.0,
            axis_space='output', layers=None, edit_type='q8_0', min_cos=0.0, repair='none',
            apply=True, out=Path(out), in_place=False, norm_preserve=None, norm_tolerance=1e-3,
            protect_basis=None, protect_key=None, winsor_quantile=None, roundtrip_check=True,
            mpoa=None, biproject_basis=None, biproject_key=None, biproject_derive=None)
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def apply(name, **overrides):
        args = make_args(workdir / name, **overrides)
        _report, state = plan_edit(args)
        written = _apply_fitted(args, state)
        return args, state, written

    runs = {}
    for label, overrides in (
            ('off', {}),
            ('mpoa_row', {'mpoa': 'row'}),
            ('mpoa_tensor', {'mpoa': 'tensor'}),
            ('biproject_supplied', {'biproject_basis': workdir / 'second.npz'}),
            ('biproject_readout', {'biproject_derive': 'readout'}),
            ('mpoa_row+biproject', {'mpoa': 'row', 'biproject_basis': workdir / 'second.npz'})):
        try:
            args, state, written = apply(f'{label}.gguf', **overrides)
        except Exception as error:  # noqa: BLE001
            box.add(f'fixture_{label}_applies', False,
                    {"error": f'{type(error).__name__}: {str(error)[:300]}'})
            continue
        runs[label] = (args, state, written)
        rows = written['edited']
        trip = written['roundtrip']
        edited_names = {row['name'] for row in rows}
        checked, moved = base_check._untouched_bytes(FIXTURE, workdir / f'{label}.gguf', edited_names)
        modes_present = [row for row in rows if 'projection_modes' in row]
        payload = {"tensors_edited": len(rows), "untouched_checked": checked,
                   "untouched_moved": len(moved), "codec": written['edit_type'],
                   "roundtrip_min_cos": trip['min_cos'],
                   "roundtrip_writer_max_deviation": trip['writer_max_deviation']}
        if label == 'off':
            box.add('fixture_flags_off_has_no_mode_blocks_and_untouched_identical',
                    not modes_present and not moved, payload)
            continue
        norms = [row['projection_modes'].get('norm', {}) for row in modes_present]
        leak = [row['projection_modes'].get('leakage', {}).get('shipped', {})
                for row in modes_present]
        payload.update({
            "norm_worst_relative_deviation": max((n.get('relative_deviation', 0.0) for n in norms),
                                                 default=None),
            "norm_float32_worst": max((n.get('float32_deviation', 0.0) for n in norms), default=None),
            "left_residual_max": max((x['left_residual'] for x in leak if 'left_residual' in x),
                                     default=None),
            "right_residual_max": max((x['right_residual'] for x in leak if 'right_residual' in x),
                                      default=None)})
        good = (len(modes_present) == len(rows) and not moved
                and (trip['writer_max_deviation'] or 0.0) < 1e-6 and trip['min_cos'] > 0.9)
        if 'mpoa' in label:
            good = good and all(n.get('met') for n in norms)
        if 'biproject' in label:
            good = good and (payload['right_residual_max'] or 0.0) < 1e-3
        box.add(f'fixture_{label}_apply_path', good, payload)

    # -- flags-off bytes against the PRE-CHANGE tree ---------------------------------------
    box.add('flags_off_is_byte_identical_to_the_base_tree',
            *_baseline_identity(workdir, records))

    # -- the --mpoa flag reaches modes_from_args from a parsed command line ----------------
    from jdewitt.cli import build_parser

    parsed = build_parser().parse_args(['edit-quantized', '--gguf', str(FIXTURE), '--records',
                                        str(records), '--mpoa', 'row', '--biproject-derive',
                                        '--out', str(workdir / 'cli.gguf')])
    modes = modes_from_args(parsed)
    box.add('cli_flags_parse_into_modes',
            modes is not None and modes.mpoa == 'row' and modes.biproject == 'readout',
            {"modes": modes.to_json() if modes else None})


def _baseline_identity(workdir, records):
    root = os.environ.get('JDEWITT_MPOA_BASELINE')
    if not root or not (Path(root) / 'jdewitt' / 'cli.py').is_file():
        return False, {"identical": None,
                       "why": 'set JDEWITT_MPOA_BASELINE to the pre-change tree; comparing the '
                              'tree with itself would be a gate that cannot fail'}
    shas = {}
    for label, tree in (('current', str(REPO)), ('base', str(Path(root)))):
        out = workdir / f'identity-{label}.gguf'
        proc = subprocess.run(
            [sys.executable, '-m', 'jdewitt.cli', 'edit-quantized', '--gguf', str(FIXTURE),
             '--records', str(records), '--rank', '2', '--min-cos', '0.9', '--out', str(out)],
            cwd=tree, capture_output=True, text=True,
            env={'PATH': '/usr/bin:/bin', 'PYTHONPATH': tree, 'HOME': str(Path.home())})
        if proc.returncode != 0 or not out.exists():
            return False, {"identical": None,
                           "why": f'{label} writer failed: {(proc.stderr or proc.stdout)[-300:]}'}
        shas[label] = base_check._sha(out)
    return shas['current'] == shas['base'], {
        "identical": shas['current'] == shas['base'], "baseline": str(root),
        "current_sha256": shas['current'][:16], "base_sha256": shas['base'][:16],
        "bytes": (workdir / 'identity-current.gguf').stat().st_size}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--human', action='store_true')
    parser.add_argument('--json-out', type=Path, default=None)
    args = parser.parse_args(argv)
    box = base_check.Checks(human=args.human)
    workdir = Path(tempfile.mkdtemp(prefix='jdewitt-mpoa-'))
    try:
        synthetic_checks(box)
        fixture_checks(box, workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    payload = {"schema": "jdewitt-mpoa-check-v1", "checks": box.results,
               "passed": sum(1 for row in box.results if row['pass']),
               "failed": sum(1 for row in box.results if not row['pass']), "ok": box.ok()}
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    if not args.human:
        print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\n{payload['passed']} passed, {payload['failed']} failed")
    return 0 if payload['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
