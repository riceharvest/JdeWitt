# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the four projection modes: synthetic tensor maths, then the real loop fixture.

Usage:
  python scripts/projection_modes_check.py              # JSON verdict, exit 0 on pass
  python scripts/projection_modes_check.py --human      # one readable line per check
  python scripts/projection_modes_check.py --json-out PATH

NO MODEL, NO GPU, NO NETWORK. Everything is numpy + gguf on this box:

  * the synthetic checks run on a seeded (48, 32) tensor and prove by hand-checkable
    inequalities: norm before/after, protected-subspace leakage with and without the
    constraint, winsoriser clip fraction, and the Q4_K round-trip;
  * the fixture checks run the REAL command path twice on
    ``verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q4_K_M.gguf``
    (a 2-layer quantized artifact the repo already ships): once with no mode flags,
    once with every mode on, each into a private temp copy. It then proves the
    untouched tensors are byte-identical between source and output, re-reads the
    shipped file through the round-trip checker, and proves the flags-off run carries
    no ``projection_modes`` key at all — the "default behaviour unchanged" claim, as a
    byte comparison rather than an assertion.

Each check prints its own number and a pass/fail; the exit code is 0 only when every
check passes. A check that cannot run is a FAIL, never a skip: a mode nobody exercised
is not a mode anybody can claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIXTURE = (REPO / 'verification' / 'space' / 'fixtures' / 'loop' / 'repos'
           / 'jdewitt__loop-fixture' / 'model-Q4_K_M.gguf')
LAYERS = 2
HIDDEN = 256
SEED = 11          # the fixture's own seed (verification/space/fixtures/make_loop_fixture.py)


# --------------------------------------------------------------------------- harness

class Checks:
    def __init__(self, human=False):
        self.human = human
        self.results = []

    def add(self, name, passed, payload):
        self.results.append({"check": name, "pass": bool(passed), "measured": payload})
        if self.human:
            verdict = 'PASS' if passed else 'FAIL'
            print(f'[{verdict}] {name}: {json.dumps(payload, sort_keys=True)[:400]}')
        return bool(passed)

    def ok(self):
        return bool(self.results) and all(row['pass'] for row in self.results)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _unit_block(rows, width, rng):
    q, _r = np.linalg.qr(rng.standard_normal((width, width)))
    return q[:rows]


# ------------------------------------------------------------------- synthetic maths

def synthetic_checks(box):
    from jdewitt.ggufio import axis_delta
    from jdewitt.projections import (ProjectionModes, project_with_modes,
                                     quantization_roundtrip)

    rng = np.random.default_rng(7)
    w = rng.standard_normal((48, 32)).astype(np.float32)
    out_block = _unit_block(3, 48, np.random.default_rng(31))
    in_block = _unit_block(2, 32, np.random.default_rng(32))
    axis_out = out_block[0]

    # -- 0. the default path IS the old path, bit for bit --------------------------
    d_default, info_default = project_with_modes(w, axis_out, 1.0, 'output', ProjectionModes())
    d_old = axis_delta(axis_out, w, 1.0, 'output')
    box.add('default_path_is_axis_delta',
            np.array_equal(d_default, d_old) and info_default['default_path'],
            {"bitwise_equal": bool(np.array_equal(d_default, d_old)),
             "delta_norm": round(float(np.linalg.norm(d_default)), 6)})

    # A no-modes call must equal a `modes=None` call, and neither may mutate the input.
    w_before = w.copy()
    d_none, _ = project_with_modes(w, axis_out, 1.0, 'output', None)
    box.add('default_does_not_mutate_input',
            np.array_equal(w, w_before) and np.array_equal(d_none, d_old),
            {"input_unchanged": bool(np.array_equal(w, w_before)),
             "equals_axis_delta": bool(np.array_equal(d_none, d_old))})

    # -- 1. Frobenius norm preservation, and its refusal --------------------------
    plain_edited = w.astype(np.float64) + axis_delta(axis_out, w, 1.0, 'output').astype(np.float64)
    plain_drop = abs(float(np.linalg.norm(plain_edited)) - float(np.linalg.norm(w))) / float(np.linalg.norm(w))
    delta_f, info_f = project_with_modes(w, axis_out, 1.0, 'output',
                                         ProjectionModes(norm_preserve='frobenius', norm_tolerance=1e-3))
    edited_f = w.astype(np.float64) + delta_f.astype(np.float64)
    dev_f = abs(float(np.linalg.norm(edited_f)) - float(np.linalg.norm(w))) / float(np.linalg.norm(w))
    box.add('frobenius_norm_preserved',
            dev_f <= 1e-3 and info_f['norm']['met'] and float(np.linalg.norm(delta_f)) > 1e-6,
            {"plain_relative_drop": f'{plain_drop:.3e}',
             "mode_relative_deviation": f'{dev_f:.3e}',
             "tolerance": 1e-3,
             "delta_norm": round(float(np.linalg.norm(delta_f)), 6),
             "removal_kept": f'{float(np.linalg.norm(delta_f)) / float(np.linalg.norm(d_old)):.4f}'})

    # -- 2. per-row norm preservation ---------------------------------------------
    delta_r, info_r = project_with_modes(w, out_block, 1.0, 'output',
                                         ProjectionModes(norm_preserve='row', norm_tolerance=1e-3))
    edited_r = w.astype(np.float64) + delta_r.astype(np.float64)
    rb = np.linalg.norm(w.astype(np.float64), axis=1)
    ra = np.linalg.norm(edited_r, axis=1)
    worst_row = float(np.max(np.abs(ra - rb) / rb))
    box.add('row_norm_preserved',
            worst_row <= 1e-3 and info_r['norm']['met'],
            {"worst_row_relative_deviation": f'{worst_row:.3e}',
             "rows": int(rb.size), "tolerance": 1e-3,
             "rank": int(out_block.shape[0])})

    # A tolerance the float32 cast cannot hold must be REFUSED, not shipped.
    refused = None
    try:
        project_with_modes(w, axis_out, 1.0, 'output',
                           ProjectionModes(norm_preserve='frobenius', norm_tolerance=1e-12))
    except Exception as error:  # noqa: BLE001 - the refusal is the assertion
        refused = getattr(error, 'code', type(error).__name__)
    box.add('norm_tolerance_is_a_gate_not_a_label', refused is not None,
            {"raised": refused,
             "why": 'a 1e-12 tolerance cannot survive the float32 cast, so the mode must '
                    'refuse rather than report a norm it did not meet'})

    # -- 3. null-space constraint: leakage measured both ways ---------------------
    # The realistic case (the one competitors construct): the removal direction has a
    # component inside the protected subspace, so the plain removal DOES leak into it and
    # the constrained one must not. A protected block chosen orthogonal to the axis leaks
    # nothing even unconstrained, which would prove nothing.
    q, _r = np.linalg.qr(rng.standard_normal((48, 48)))
    protected_rows = q[:2]
    # axis_mix: mostly out of the protected subspace (q[5]), but with `mix` of its length
    # inside it (protected_rows[0]), renormalised.
    mix = 0.03
    axis_mix = np.sqrt(1.0 - mix ** 2) * q[5] + mix * protected_rows[0]
    axis_mix = axis_mix / np.linalg.norm(axis_mix)
    d_plain_mix = axis_delta(np.asarray(axis_mix, np.float32), w, 1.0, 'output')
    mode_p = ProjectionModes(protect=protected_rows)
    delta_p, info_p = project_with_modes(w, np.asarray(axis_mix, np.float32), 1.0, 'output', mode_p)
    leak_plain = float(np.linalg.norm(protected_rows @ d_plain_mix.astype(np.float64)))
    leak_mode = float(np.linalg.norm(protected_rows @ delta_p.astype(np.float64)))
    leak_plain_energy = info_p['leakage']['energy_fraction_plain']
    leak_mode_energy = info_p['leakage']['energy_fraction_constrained']
    box.add('null_space_leakage_removed',
            leak_plain > 1e-3 and leak_mode <= 1e-4 * leak_plain and leak_mode_energy < 1e-6,
            {"leak_abs_plain": f'{leak_plain:.6f}',
             "leak_abs_constrained": f'{leak_mode:.3e}',
             "leak_reduction": f'{leak_plain / max(leak_mode, 1e-300):.3e}x',
             "energy_fraction_plain": leak_plain_energy,
             "energy_fraction_constrained": leak_mode_energy,
             "readout_change_plain": info_p['leakage']['readout_change_plain'],
             "readout_change_constrained": info_p['leakage']['readout_change_constrained'],
             "edit_energy_ratio": info_p['leakage']['edit_energy_ratio'],
             "directions_kept": info_p['protect']['directions_kept'],
             "retained_fraction": info_p['protect']['retained_fraction']})

    # Protect a subspace CONTAINING the removal direction: must refuse with a code.
    contradicts = np.vstack([axis_out, out_block[1]])
    refused = None
    try:
        project_with_modes(w, axis_out, 1.0, 'output', ProjectionModes(protect=contradicts))
    except Exception as error:  # noqa: BLE001
        refused = getattr(error, 'code', None)
    box.add('protect_contradiction_refused', refused == 'PROTECT_CANCELS_EDIT',
            {"raised": refused,
             "why": 'a protected subspace that contains the removal direction means the two '
                    'constraints contradict; the mode must refuse, not ship an empty edit '
                    'that claims removal'})

    # High-rank protection that eats most (but not all) of the axis: the surviving
    # directions must be re-orthonormalised and reported, and the removal must still be a
    # real removal of the surviving part.
    near_axis = q[:1]
    kept, kept_info = project_with_modes(
        w, out_block, 1.0, 'output', ProjectionModes(protect=near_axis))
    gram = float(kept_info['basis_in']['orthonormality_error'])
    box.add('high_rank_protection_keeps_a_live_subspace',
            kept_info['protect']['directions_kept'] >= 1
            and float(np.linalg.norm(kept)) > 1e-6 and gram < 1e-9,
            {"rank_in": kept_info['basis_in']['rank'],
             "directions_kept": kept_info['protect']['directions_kept'],
             "directions_dropped": kept_info['protect']['directions_dropped'],
             "retained_fraction": kept_info['protect']['retained_fraction'],
             "delta_norm": round(float(np.linalg.norm(kept)), 6),
             "orthonormality_error": gram})

    # Input-space protection (the capability-corpus case: Q lives on the module input).
    # The axis must live on the input width (32 here), not the output width.
    q_in, _r_in = np.linalg.qr(rng.standard_normal((32, 32)))
    in_protected = in_block
    mix_in = 0.03
    axis_in_mix = np.sqrt(1.0 - mix_in ** 2) * q_in[7] + mix_in * in_protected[0]
    axis_in_mix = (axis_in_mix / np.linalg.norm(axis_in_mix)).astype(np.float32)
    mode_in = ProjectionModes(protect=in_protected)
    delta_in, info_in = project_with_modes(w, axis_in_mix, 1.0, 'input', mode_in)
    plain_in = axis_delta(axis_in_mix, w, 1.0, 'input')
    leak_in_plain = float(np.linalg.norm(plain_in.astype(np.float64) @ in_protected.T))
    leak_in_mode = float(np.linalg.norm(delta_in.astype(np.float64) @ in_protected.T))
    box.add('input_space_protection',
            leak_in_plain > 1e-3 and leak_in_mode <= 1e-4 * leak_in_plain,
            {"space": 'input',
             "leak_abs_plain": f'{leak_in_plain:.6f}',
             "leak_abs_constrained": f'{leak_in_mode:.3e}',
             "energy_fraction_plain": info_in['leakage']['energy_fraction_plain'],
             "energy_fraction_constrained": info_in['leakage']['energy_fraction_constrained']})

    # A norm mode and a subspace constraint on ROWS cannot both hold: refuse the pair.
    refused = None
    try:
        project_with_modes(w, axis_out, 1.0, 'output',
                           ProjectionModes(norm_preserve='row', protect=protected_rows))
    except Exception as error:  # noqa: BLE001
        refused = getattr(error, 'code', None)
    box.add('row_norm_plus_protect_refused', refused == 'NORM_TOLERANCE',
            {"raised": refused,
             "why": 'a protected output-side subspace MIXES rows of the weight, so a per-row '
                    'rescale necessarily moves the protected readout: the pair is '
                    'geometrically unsatisfiable and must refuse rather than miss its '
                    'tolerance. --norm-preserve frobenius is the combination that works'})

    # -- 4. winsorisation ---------------------------------------------------------
    delta_w, info_w = project_with_modes(w, out_block, 1.0, 'output',
                                         ProjectionModes(winsor_quantile=0.9))
    wins = info_w['winsor']
    expected_clip = 1.0 - 0.9
    box.add('winsor_clips_the_stated_quantile',
            wins['clipped'] > 0 and abs(wins['clip_fraction'] - expected_clip) <= 0.02
            and wins['cos_to_raw_delta'] > 0.9 and float(np.max(np.abs(delta_w))) <= wins['threshold'] + 1e-6,
            {"quantile": wins['quantile'],
             "threshold": wins['threshold'],
             "clip_fraction": wins['clip_fraction'],
             "expected_clip_fraction": round(expected_clip, 6),
             "cos_to_raw_delta": wins['cos_to_raw_delta'],
             "norm_ratio": wins['norm_ratio'],
             "max_abs_delta": round(float(np.max(np.abs(delta_w))), 9)})

    # -- 5. quantization round trip on the SAME tensor -----------------------------
    edited_float = w.astype(np.float64) + delta_w.astype(np.float64)
    # The synthetic tensor is 1536 values (not a multiple of Q4_K's 256-element blocks),
    # so the synthetic case proves the function on Q8_0/Q4_0 block grids here and the
    # fixture case measures the real Q4_K round trip on a tensor whose grid it is.
    flat_w = w.reshape(-1)
    flat_e = edited_float.reshape(-1)
    trip8 = quantization_roundtrip(flat_w, flat_e, 'Q8_0')
    box.add('roundtrip_reports_error_and_cos',
            trip8['cos'] > 0.95 and trip8['max_abs_error'] >= 0.0 and trip8['codec'] == 'Q8_0',
            {"codec": trip8['codec'],
             "elements": trip8['elements'],
             "max_abs_error": trip8['max_abs_error'],
             "rms_error": trip8['rms_error'],
             "cos": trip8['cos'],
             "cos_change": trip8['cos_change'],
             "snr": trip8['snr'],
             "max_abs_error_over_weight_rms": trip8['max_abs_error_over_weight_rms']})

    # A codec that cannot hold the edit must show it, not hide it: Q4_0 on a rank-3
    # edit of a fine-grained tensor is coarser than Q8_0 by construction.
    trip4 = quantization_roundtrip(flat_w, flat_e, 'Q4_0')
    box.add('coarse_codec_reports_worse_cos_than_fine_one',
            trip4['max_abs_error'] >= trip8['max_abs_error'] and trip4['cos'] <= trip8['cos'] + 1e-9,
            {"q4_0_max_abs_error": trip4['max_abs_error'],
             "q8_0_max_abs_error": trip8['max_abs_error'],
             "q4_0_cos": trip4['cos'],
             "q8_0_cos": trip8['cos']})

    # -- 6. every mode composes, and only the requested keys appear ----------------
    combo = ProjectionModes(norm_preserve='frobenius', norm_tolerance=1e-3,
                            protect=out_block[1:3], winsor_quantile=0.95)
    delta_c, info_c = project_with_modes(w, axis_out, 1.0, 'output', combo)
    edited_c = w.astype(np.float64) + delta_c.astype(np.float64)
    dev_c = abs(float(np.linalg.norm(edited_c)) - float(np.linalg.norm(w))) / float(np.linalg.norm(w))
    leak_c = float(np.linalg.norm(out_block[1:3] @ delta_c.astype(np.float64)))
    box.add('all_modes_compose_norm_last',
            dev_c <= 1e-3 and leak_c <= 1e-4 * max(leak_plain, 1e-12)
            and {'norm', 'protect', 'winsor', 'leakage'} <= set(info_c),
            {"relative_norm_deviation": f'{dev_c:.3e}',
             "protected_leak_abs": f'{leak_c:.3e}',
             "keys": sorted(key for key in info_c if key in
                            {'norm', 'protect', 'winsor', 'leakage', 'basis_in'})})


# ------------------------------------------------------------------- fixture checks

def _load_axis(artifact, rank=2):
    """A deterministic orthonormal axis per layer, sized to the artifact's hidden width.

    The fixture is seeded noise, so a real capability-corpus SVD would fit noise. What
    this check is about is the APPLY path: an orthonormal block of the artifact's own
    width, generated from a fixed seed, is exactly the operand `--axes` hands the writer.
    """
    rng = np.random.default_rng(SEED)
    block, _ = np.linalg.qr(rng.standard_normal((HIDDEN, HIDDEN)))
    return np.stack([block[:rank] for _ in range(LAYERS)]).astype(np.float32)


def _write_records(path, rank=2):
    """A capture records file whose bad-minus-good contrast has a clean rank-`rank` signal.

    This is the operand the rank-k path actually takes (``--records --rank K`` ->
    ``spanfit.per_layer_subspace``). The fixture is seeded noise, so the rows are built
    around a planted direction of the artifact's own width: a real contrast, per the
    rank-k fit's own contrast floor, at the width the artifact's writeback projections
    carry.
    """
    import torch

    rng = np.random.default_rng(2024)
    d = rng.standard_normal((rank, HIDDEN))
    q, _r = np.linalg.qr(d.T)
    planted = q.T * 3.0                       # (rank, HIDDEN), orthogonal rows
    records = []
    for index in range(10):
        base = rng.standard_normal((LAYERS, HIDDEN)).astype(np.float32)
        records.append(({'label': 'bad', 'family_id': f'fam{index // 2}'},
                        torch.from_numpy(base + planted[0][None, :])))
    for index in range(10):
        good = rng.standard_normal((LAYERS, HIDDEN)).astype(np.float32)
        records.append(({'label': 'good', 'family_id': f'fam{index // 2}'},
                        torch.from_numpy(good)))
    torch.save({'records': records}, str(path))
    return planted


def _discover(artifact):
    from jdewitt.gguf_adapters import (discover_writeback_targets, gguf_weight_shapes,
                                       inferred_hidden_width)

    shapes = gguf_weight_shapes(str(artifact), include_experts=True)
    hidden = inferred_hidden_width(shapes)
    return shapes, hidden, discover_writeback_targets(shapes, hidden)


def _untouched_bytes(source, edited, edited_names):
    """sha256 of every tensor the edit did not name, read from both files."""
    from gguf import GGUFReader

    a, b = GGUFReader(str(source)), GGUFReader(str(edited))
    by_name = {tensor.name: tensor for tensor in b.tensors}
    moved, checked = [], 0
    with open(source, 'rb') as fa, open(edited, 'rb') as fb:
        for tensor in a.tensors:
            if tensor.name in edited_names:
                continue
            other = by_name.get(tensor.name)
            if other is None:
                moved.append({'name': tensor.name, 'why': 'missing from output'})
                continue
            n = int(tensor.n_bytes)
            fa.seek(int(tensor.data_offset))
            fb.seek(int(other.data_offset))
            left, right = fa.read(n), fb.read(n)
            checked += 1
            if left != right or tensor.tensor_type != other.tensor_type:
                moved.append({'name': tensor.name, 'why': 'bytes or type differ'})
    return checked, moved


def fixture_checks(box, workdir):
    from jdewitt.edit import plan_edit
    from jdewitt.projections import modes_from_args, roundtrip_report

    if not FIXTURE.is_file():
        box.add('loop_fixture_present', False, {"path": str(FIXTURE), "why": 'missing'})
        return
    box.add('loop_fixture_present', True,
            {"path": str(FIXTURE.relative_to(REPO)), "sha256": _sha(FIXTURE)[:16],
             "bytes": FIXTURE.stat().st_size})

    shapes, hidden, discovered = _discover(FIXTURE)
    box.add('fixture_geometry', hidden == HIDDEN and len(discovered['targets']) == LAYERS,
            {"hidden": hidden, "layers": sorted(discovered['targets']),
             "targets": discovered['targets']})

    mounted = _write_records(workdir / 'records.pt', rank=2)
    records_path = workdir / 'records.pt'
    box.add('fixture_records_have_a_planted_contrast',
            bool(np.isfinite(mounted).all()),
            {"rank": int(mounted.shape[0]), "width": int(mounted.shape[1]),
             "planted_row_norm": round(float(np.linalg.norm(mounted[0])), 6),
             "why": 'the rank-k fit needs a contrast above its own floor; the fixture is '
                    'seeded noise, so the rows carry a planted direction at the artifact width'})

    protect = workdir / 'protect.npy'
    rng = np.random.default_rng(99)
    q, _ = np.linalg.qr(rng.standard_normal((hidden, hidden)))
    np.save(str(protect), q[:4])                 # a 4-row subspace on the output width

    class Args:
        pass

    def make_args(out, **overrides):
        args = Args()
        args.gguf = FIXTURE
        args.axes = None
        args.axes_key = 'axes'
        args.per_target = False
        args.records = records_path
        args.bank = None
        args.entry = None
        args.delta_gguf = None
        args.shape = 'perlayer'
        args.rank = 2
        args.scale = 1.0
        args.axis_space = 'output'
        args.layers = None
        args.edit_type = 'auto'
        args.min_cos = 0.0            # the check measures; the ladder's floor is not the claim
        args.repair = 'none'
        args.apply = True
        args.out = out
        args.in_place = False
        args.norm_preserve = None
        args.norm_tolerance = 1e-3
        args.protect_basis = None
        args.protect_key = None
        args.winsor_quantile = None
        args.roundtrip_check = False
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def apply(out, **overrides):
        args = make_args(Path(out), **overrides)
        report, state = plan_edit(args)
        edits = state['edits']
        from jdewitt.edit import _apply_fitted

        written = _apply_fitted(args, state)
        return args, report, edits, written

    # -- A. flags OFF: the default path, unchanged --------------------------------
    out_off = workdir / 'off.gguf'
    _a, plan_off, edits_off, rep_off = apply(out_off)
    rows_off = rep_off['edited']
    box.add('fixture_default_has_no_mode_blocks',
            all('projection_modes' not in row for row in rows_off),
            {"tensors_edited": len(rows_off),
             "mode_keys_present": sum(1 for row in rows_off if 'projection_modes' in row),
             "chosen_type": rep_off['edit_type']})

    checked, moved = _untouched_bytes(FIXTURE, out_off, {row['name'] for row in rows_off})
    box.add('fixture_default_untouched_byte_identical',
            not moved and checked > 0,
            {"untouched_checked": checked, "moved": moved})

    # -- B. all modes ON ----------------------------------------------------------
    out_on = workdir / 'on.gguf'
    _b, plan_on, edits_on, rep_on = apply(
        out_on, norm_preserve='frobenius', protect_basis=protect, winsor_quantile=0.9,
        roundtrip_check=True)
    rows_on = rep_on['edited']
    mode_rows = [row for row in rows_on if 'projection_modes' in row]
    norm_devs = [row['projection_modes']['norm']['relative_deviation'] for row in mode_rows
                 if row['projection_modes'].get('norm', {}).get('mode')]
    leaks = [row['projection_modes']['leakage']['energy_fraction_constrained'] for row in mode_rows
             if 'leakage' in row['projection_modes']]
    clips = [row['projection_modes']['winsor']['clip_fraction'] for row in mode_rows
             if 'winsor' in row['projection_modes']]
    box.add('fixture_modes_ran_on_every_weight',
            len(mode_rows) == len(rows_on) and bool(norm_devs),
            {"tensors_edited": len(rows_on),
             "tensors_with_mode_block": len(mode_rows),
             "norm_relative_deviation_max": f'{max(norm_devs):.3e}' if norm_devs else None,
             "protected_energy_fraction_max": max(leaks) if leaks else None,
             "winsor_clip_fraction": clips})

    box.add('fixture_norm_claim_holds_in_the_shipped_file',
            bool(norm_devs) and max(norm_devs) <= 1e-3,
            {"tolerance": 1e-3,
             "measured_max_relative_deviation": f'{max(norm_devs):.3e}' if norm_devs else None})

    box.add('fixture_protected_leakage_zero',
            bool(leaks) and max(leaks) < 1e-9,
            {"measured_max_energy_fraction": max(leaks) if leaks else None,
             "why": 'the protected rows of the shipped delta carry no energy'})

    checked, moved = _untouched_bytes(FIXTURE, out_on, {row['name'] for row in rows_on})
    box.add('fixture_modes_untouched_byte_identical',
            not moved and checked > 0,
            {"untouched_checked": checked, "moved": moved})

    # -- C. the round-trip proof on the shipped bytes ------------------------------
    trip = rep_on.get('roundtrip') or roundtrip_report(
        str(FIXTURE), str(out_on), edits_on, modes=modes_from_args(make_args(out_on,
                                                                          norm_preserve='frobenius',
                                                                          protect_basis=protect,
                                                                          winsor_quantile=0.9)),
        scale=1.0, axis_space='output')
    codes = sorted({row['shipped_codec'] for row in trip['tensors'] if 'shipped_codec' in row})
    deviations = [row['writer_max_deviation'] for row in trip['tensors']
                  if 'writer_max_deviation' in row]
    box.add('fixture_roundtrip_proves_the_writer',
            trip['checked'] > 0 and max(deviations) <= 1e-4 and trip['min_cos'] > 0.9,
            {"checked": trip['checked'],
             "shipped_codecs": codes,
             "writer_max_deviation_max": max(deviations) if deviations else None,
             "max_abs_error": trip['max_abs_error'],
             "max_cos_change": trip['max_cos_change'],
             "min_cos": trip['min_cos'],
             "why": 'writer_max_deviation compares the shipped bytes to this checker own '
                    're-encode of the same edit and is 0 when the writer landed it exactly; '
                    'max_abs_error is the CODEC loss and is expected to be large on a 6-bit '
                    'grid'})

    # -- D. the evidence the modes actually CHANGED the output --------------------
    # Fair comparison: same codec (the flags-off ladder's choice), so the only difference
    # is the mode arithmetic.
    same_type = rep_off['edit_type']
    out_on_same = workdir / 'on-same-type.gguf'
    _c, _p, _e, rep_on_same = apply(
        out_on_same, norm_preserve='frobenius', protect_basis=protect, winsor_quantile=0.9,
        edit_type=same_type)
    diff = compare_tensor_bytes(out_off, out_on_same)
    box.add('modes_change_the_shipped_bytes',
            diff['tensors_differing'] > 0,
            {"codec": same_type,
             "tensors_compared": diff['compared'],
             "tensors_differing": diff['tensors_differing'],
             "differing_names": diff['names'][:8],
             "why": 'with the same storage type, the only cause of a byte difference is the '
                    'mode arithmetic; a mode that changed nothing would prove nothing'})

    # The norms really did move: compare the two deltas' row norms.
    from jdewitt.ggufio import compare_edit

    plain = compare_edit(str(FIXTURE), str(out_off), edits_off, names=list(edits_off))
    # The loop fixture is seeded Gaussian noise, so a 6-bit grid is the binding constraint,
    # not the axis: the tool's own codec floor is 0.95 and the default path clears it. A
    # 1.0-ish figure would be measuring the fixture's compressibility, not the edit.
    box.add('fixture_off_path_matches_plain_axis_delta',
            plain['min_cos'] is not None and plain['min_cos'] >= 0.95,
            {"delivered_cos_min": plain['min_cos'],
             "delivered_cos_mean": plain['mean_cos'],
             "tensors": len(plain['tensors']),
             "tool_default_floor": 0.95,
             "why": 'flags-off must reproduce the plain projection through the same codec '
                    'gate; on seeded noise the 6-bit grid, not the axis, sets this number'})

    # -- E. the contradiction refuses end to end, and writes nothing ---------------
    from jdewitt.spanfit import load_records, per_layer_subspace

    fitted = per_layer_subspace(load_records(str(records_path)), 2).numpy()
    full = workdir / 'full-basis.npy'
    np.save(str(full), fitted.reshape(-1, fitted.shape[-1]))
    out_cancel = workdir / 'cancel.gguf'
    cancel_args = make_args(out_cancel, protect_basis=full, rank=2)
    cancel_code, cancelled = _expect_refusal(cancel_args, 'PROTECT_CANCELS_EDIT')
    box.add('fixture_protect_contradiction_refuses_and_writes_nothing',
            cancel_code == 'PROTECT_CANCELS_EDIT' and not out_cancel.exists(),
            {"raised": cancel_code,
             "output_left_on_disk": out_cancel.exists(),
             "why": 'protecting the whole fitted row space means nothing can be removed; the '
                    'apply path must refuse with a code and leave no artifact'})

    # -- F. flags-off is byte-identical to the writer BEFORE these modes existed -------
    # The strongest form of "default behaviour unchanged": rebuild the same edit with the
    # writer from the base commit (a detached git worktree) and compare the artifact bytes.
    # A same-tree re-run would only prove determinism, not that the modes did not perturb
    # the old arithmetic.
    baseline = _baseline_byte_identity(workdir, records_path)
    box.add('flags_off_is_byte_identical_to_the_base_commit',
            baseline.get('identical') is True,
            baseline)

    return out_off, out_on


def _expect_refusal(args, code):
    """Run the apply path expecting a typed refusal; returns (code, message)."""
    from jdewitt.edit import _apply_fitted, plan_edit

    try:
        _plan, state = plan_edit(args)
        _apply_fitted(args, state)
    except Exception as error:  # noqa: BLE001 - the code IS the assertion
        return getattr(error, 'code', type(error).__name__), str(error)[:300]
    return None, 'no refusal raised'


def _baseline_byte_identity(workdir, records_path):
    """Run the same flags-off edit through the BASE writer and diff the artifact bytes.

    The base is located in this order, and the provenance is printed in the result so a
    reader knows which writer produced the reference bytes:

    1. ``$JDEWITT_MODES_BASELINE`` — a checkout of the pre-change tree (what the delivery
       used: a clean copy of master at the base commit). Preferred, because it does not
       depend on this copy's own git history.
    2. ``git worktree`` of the commit named by ``$JDEWITT_MODES_BASELINE_REF`` (for example
       ``2b5236b``). Needed when the working copy IS the commit under test, where a
       worktree of ``HEAD`` would compare the change against itself and pass vacuously.
    """
    import os
    import subprocess

    def git(*argv):
        return subprocess.run(['git', '-C', str(REPO), *argv],
                              capture_output=True, text=True)

    override = os.environ.get('JDEWITT_MODES_BASELINE')
    ref = os.environ.get('JDEWITT_MODES_BASELINE_REF')
    tree = None
    provenance = None
    if override:
        base_root = Path(override)
        if not (base_root / 'jdewitt' / 'cli.py').is_file():
            return {"identical": None,
                    "why": f'JDEWITT_MODES_BASELINE={override} does not hold a jdewitt '
                           f'checkout (no jdewitt/cli.py)'}
        provenance = f'checkout {base_root}'
    elif ref:
        head = git('rev-parse', ref).stdout.strip()
        if not head:
            return {"identical": None, "why": f'JDEWITT_MODES_BASELINE_REF={ref} is not a commit'}
        tree = workdir / 'base-tree'
        added = git('worktree', 'add', '--detach', str(tree), head)
        if added.returncode != 0:
            return {"identical": None, "why": f'git worktree add failed: {added.stderr[-300:]}'}
        base_root = tree
        provenance = f'git worktree of {ref} ({head[:12]})'
    else:
        return {"identical": None,
                "why": 'no baseline named: set JDEWITT_MODES_BASELINE to a pre-change checkout '
                       'or JDEWITT_MODES_BASELINE_REF to the base commit. Comparing against '
                       'HEAD would compare the change with itself and pass vacuously, which '
                       'is exactly the fake gate this check exists to prevent'}
    try:
        bases = {}
        for label, root, name in (('current', str(REPO), 'current.gguf'),
                                  ('base', str(base_root), 'base.gguf')):
            out = workdir / name
            env = {'PATH': '/usr/bin:/bin', 'PYTHONPATH': root, 'HOME': '/home/dario'}
            proc = subprocess.run(
                [sys.executable, '-m', 'jdewitt.cli', 'edit-quantized', '--gguf', str(FIXTURE),
                 '--records', str(records_path), '--rank', '2', '--min-cos', '0.9',
                 '--out', str(out)],
                cwd=root, capture_output=True, text=True, env=env)
            if proc.returncode != 0 or not out.exists():
                return {"identical": None,
                        "why": f'{label} writer failed ({proc.returncode}): '
                               f'{(proc.stderr or proc.stdout)[-400:]}'}
            bases[label] = _sha(out)
        return {"identical": bases['current'] == bases['base'],
                "baseline": provenance,
                "current_sha256": bases['current'][:16],
                "base_sha256": bases['base'][:16],
                "bytes": (workdir / 'current.gguf').stat().st_size,
                "why": 'the same flags-off edit rebuilt by the pre-change writer must '
                       'produce the same bytes; anything else means the mode plumbing '
                       'perturbed the default arithmetic'}
    finally:
        if tree is not None:
            git('worktree', 'remove', '--force', str(tree))


def compare_tensor_bytes(a, b):
    from gguf import GGUFReader

    ra, rb = GGUFReader(str(a)), GGUFReader(str(b))
    by_name = {tensor.name: tensor for tensor in rb.tensors}
    compared, names = 0, []
    with open(a, 'rb') as fa, open(b, 'rb') as fb:
        for tensor in ra.tensors:
            other = by_name.get(tensor.name)
            if other is None:
                continue
            n = int(tensor.n_bytes)
            fa.seek(int(tensor.data_offset))
            fb.seek(int(other.data_offset))
            compared += 1
            if fa.read(n) != fb.read(n):
                names.append(tensor.name)
    return {"compared": compared, "tensors_differing": len(names), "names": names}


# ------------------------------------------------------------------------------ main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--human', action='store_true', help='one readable line per check')
    parser.add_argument('--json-out', type=Path, default=None,
                        help='write the full JSON verdict here as well as printing it')
    args = parser.parse_args(argv)

    box = Checks(human=args.human)
    workdir = Path(tempfile.mkdtemp(prefix='jdewitt-modes-'))
    try:
        synthetic_checks(box)
        fixture_checks(box, workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    payload = {
        "schema": "jdewitt-projection-modes-check-v1",
        "fixture": str(FIXTURE.relative_to(REPO)) if FIXTURE.is_file() else str(FIXTURE),
        "checks": box.results,
        "passed": sum(1 for row in box.results if row['pass']),
        "failed": sum(1 for row in box.results if not row['pass']),
        "ok": box.ok(),
        "note": 'no model, no GPU, no network: synthetic tensors for the maths, the shipped '
                '2-layer loop fixture for the apply path and the byte checks',
    }
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.human:
        print(f"\n{payload['passed']} passed, {payload['failed']} failed")
    return 0 if payload['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
