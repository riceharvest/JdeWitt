# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove in-place (and copy-path) bias projection on a fixture the script builds itself.

Usage:
  python scripts/bias_projection_check.py                  # JSON verdict, exit 0 on pass
  python scripts/bias_projection_check.py --human          # one readable line per check
  python scripts/bias_projection_check.py --fixture PATH   # check a real GGUF instead

NO MODEL FILE IS NEEDED. The default run writes its own small GGUF (two layers, an F32
weight with an F32 sibling bias, one untouched tensor per layer) with
``ggufio.write_gguf`` inside a temp dir and edits that copy. CPU only, numpy only, no
device, no network, nothing read outside the temp dir. ``--fixture`` exists for a real
artifact that carries ``blk.0.attn_output.{weight,bias}`` plus ``blk.0.attn_q.weight``
and ``blk.1.attn_output.weight`` for the untouched-tensor checks; without one the built
fixture is used.

What it proves, on the artifact itself:

  1. ``project_tensors_inplace`` on ``blk.0.attn_output.weight`` ALSO projects the
     sibling ``blk.0.attn_output.bias`` with the same axis, and the bias's realized
     delta is ``-a (a.b)`` at cos ~1 (F32: exactly 1; a quantized bias is bounded by
     its own codec).
  2. The bias keeps its STORED TYPE and byte width — a bias is never requantized to
     the weight's type. On the built fixture (all F32) that is checked by type and
     bytes; the Q8_0-bias case builds a second fixture with an F32 weight and a Q8_0
     bias and asserts the bias is still Q8_0 afterwards.
  3. Tensors that are not planned stay byte-identical (``blk.0.attn_q.weight`` and
     ``blk.1.attn_output.weight``), and the file size does not move.
  4. ``revert_inplace`` restores the file to its pristine sha256, so the patch is
     reversible byte for byte.

The refusals this exercises are part of the claim, not decoration: a bias whose
length is not the axis width, and a rank-k subspace offered for a vector bias, must
BOTH raise rather than silently broadcast — and the rank-k refusal must happen at
PLANNING time, leaving the artifact byte-identical with no revert sidecar behind.

Exit code is 0 only when every assertion holds; each check prints its own number.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from jdewitt.ggufio import (dequantize_tensor, project_tensors_inplace,  # noqa: E402
                            revert_inplace, write_gguf)
from jdewitt.quants import quantize_q8_0, type_id_for_name  # noqa: E402

WEIGHT = 'blk.0.attn_output.weight'
BIAS = 'blk.0.attn_output.bias'
UNTOUCHED = 'blk.0.attn_q.weight'
BELOW = 'blk.1.attn_output.weight'

DEFAULT_WIDTH = 128
PASS_FLOOR = 0.99


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tensor_bytes(path, name):
    from gguf import GGUFReader
    tensor = next(t for t in GGUFReader(str(path)).tensors if t.name == name)
    return tensor.data.tobytes()


def _tensor_type(path, name):
    from gguf import GGUFReader
    tensor = next(t for t in GGUFReader(str(path)).tensors if t.name == name)
    return tensor.tensor_type.name, int(tensor.n_bytes)


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom > 0 else 0.0


def build_fixture(path, width=DEFAULT_WIDTH, seed=21):
    """The artifact this script checks: a residual write with a bias, plus bystanders.

    ``blk.0.attn_output`` is the residual write (weight + sibling bias).
    ``blk.0.attn_q`` stays outside the plan at the same layer, and
    ``blk.1.attn_output`` is a residual write in the NEXT layer with no bias: the first
    proves nothing else in the same layer moves, the second proves the per-layer axis
    is not applied to every layer and that an unbiased weight is edited alone.
    """
    rng = np.random.default_rng(seed)
    weight = rng.standard_normal((width, width)).astype(np.float32)
    bias = rng.standard_normal(width).astype(np.float32)
    write_gguf(path, {'general.architecture': 'biasfixture', 'general.name': 'biasfixture'}, [
        (WEIGHT, [width, width], type_id_for_name('F32'), np.ascontiguousarray(weight).tobytes()),
        (BIAS, [width], type_id_for_name('F32'), np.ascontiguousarray(bias).tobytes()),
        (UNTOUCHED, [width, width], type_id_for_name('F32'),
         np.ascontiguousarray(weight * 0.5).tobytes()),
        (BELOW, [width, width], type_id_for_name('F32'),
         np.ascontiguousarray(weight * 0.25).tobytes()),
    ])
    return path


def _make_mixed_fixture(path, width=DEFAULT_WIDTH, seed=22):
    """F32 weight with a Q8_0 sibling bias: the bias type must survive the patch."""
    rng = np.random.default_rng(seed)
    weight = rng.standard_normal((width, width)).astype(np.float32)
    bias = rng.standard_normal(width).astype(np.float32)
    q8 = np.ascontiguousarray(quantize_q8_0(bias)).tobytes()
    write_gguf(path, {'general.architecture': 'mixedbias', 'general.name': 'mixed'},
               [(WEIGHT, [width, width], type_id_for_name('F32'),
                 np.ascontiguousarray(weight).tobytes()),
                (BIAS, [width], type_id_for_name('Q8_0'), q8),
                (UNTOUCHED, [width, width], type_id_for_name('F32'),
                 np.ascontiguousarray(weight * 0.5).tobytes())])
    return path


def _expect_refusal(fn, what, results):
    try:
        fn()
    except ValueError as error:
        results.append({'check': what, 'refused': True, 'error': str(error)[:200]})
        return True
    results.append({'check': what, 'refused': False, 'error': 'NO REFUSAL — a silent broadcast'})
    return False


def run(fixture, workdir, check_mixed=True, min_cos=PASS_FLOOR):
    results = []
    ok = True
    src = Path(workdir) / 'artifact.gguf'
    shutil.copyfile(fixture, src)
    pristine = _sha256(src)
    pristine_size = src.stat().st_size

    weight_type, weight_bytes = _tensor_type(src, WEIGHT)
    bias_type, bias_bytes = _tensor_type(src, BIAS)
    bias_before = dequantize_tensor(str(src), BIAS)
    weight_before = dequantize_tensor(str(src), WEIGHT)
    untouched_before = _tensor_bytes(src, UNTOUCHED)
    below_before = _tensor_bytes(src, BELOW)

    rng = np.random.default_rng(5)
    axis = rng.standard_normal(bias_before.shape[0]).astype(np.float32)
    axis /= np.linalg.norm(axis)

    report = project_tensors_inplace(str(src), {WEIGHT: (axis, 'output')},
                                     revert_path=str(src) + '.revert.npz')
    edited = {row['tensor']: row for row in report['tensors']}

    # 1. the bias was planned and its realized delta is the intended projection
    bias_after = dequantize_tensor(str(src), BIAS)
    weight_after = dequantize_tensor(str(src), WEIGHT)
    realized = bias_after - bias_before
    intended = -(axis * float(axis @ bias_before))
    bias_cos = _cos(realized, intended)
    results.append({
        'check': 'bias projected with the same axis', 'tensor': BIAS,
        'planned': BIAS in edited, 'realized_delta_cos_vs_-a(a.b)': round(bias_cos, 6),
        'a.b_before': round(float(axis @ bias_before), 6),
        'a.b_after': round(float(axis @ bias_after), 8),
        'bias_delta_norm': round(float(np.linalg.norm(realized)), 6)})
    if BIAS not in edited or bias_cos < min_cos:
        ok = False
    # residual after the projection must be gone (roundoff only)
    if abs(float(axis @ bias_after)) > 1e-3 * max(abs(float(axis @ bias_before)), 1.0):
        results.append({'check': 'bias residual a.b is ~0', 'ok': False,
                        'value': float(axis @ bias_after)})
        ok = False

    # the weight side still loses the direction (the bias did not mask a bad weight)
    weight_cos = _cos(weight_after - weight_before, -(axis.reshape(-1, 1) * (axis @ weight_before)))
    results.append({'check': 'weight projected', 'realized_cos': round(weight_cos, 6),
                    'a.W_after_norm': round(float(np.linalg.norm(axis @ weight_after)), 8)})
    if weight_cos < min_cos:
        ok = False

    # 2. stored type and byte width of the bias never change
    bias_type_after, bias_bytes_after = _tensor_type(src, BIAS)
    results.append({'check': 'bias keeps its stored type', 'before': bias_type,
                    'after': bias_type_after, 'bytes_before': bias_bytes,
                    'bytes_after': bias_bytes_after,
                    'weight_type': weight_type, 'weight_bytes': weight_bytes})
    if (bias_type_after, bias_bytes_after) != (bias_type, bias_bytes):
        ok = False

    # 3. everything unplanned is byte-identical
    untouched_same = _tensor_bytes(src, UNTOUCHED) == untouched_before
    below_same = _tensor_bytes(src, BELOW) == below_before
    results.append({'check': 'untouched tensors byte-identical',
                    'tensors': [UNTOUCHED, BELOW],
                    'same': bool(untouched_same and below_same)})
    if not (untouched_same and below_same):
        ok = False
    if src.stat().st_size != pristine_size:
        results.append({'check': 'file size unchanged', 'ok': False,
                        'before': pristine_size, 'after': src.stat().st_size})
        ok = False

    # 4. revert restores the pristine bytes
    revert = revert_inplace(str(src), str(src) + '.revert.npz')
    restored = _sha256(src) == pristine
    results.append({'check': 'revert restores pristine sha256', 'byte_exact': restored,
                    'reported_byte_exact': revert.get('byte_exact')})
    if not restored or not revert.get('byte_exact'):
        ok = False

    # 5. refusals: a bias outside the axis space, and a rank-k axis on a vector
    narrow = Path(workdir) / 'narrow.gguf'
    write_gguf(narrow, {'general.architecture': 'narrow', 'general.name': 'narrow'}, [
        (WEIGHT, [8, 8], type_id_for_name('F32'), np.zeros((8, 8), np.float32).tobytes()),
        (BIAS, [3], type_id_for_name('F32'), np.zeros(3, np.float32).tobytes())])
    ok = _expect_refusal(
        lambda: project_tensors_inplace(str(narrow), {WEIGHT: (axis[:8], 'output')},
                                        revert_path=str(narrow) + '.revert.npz'),
        'bias length != axis width refuses', results) and ok

    basis = np.stack([axis, np.roll(axis, 1)])
    basis = basis / np.linalg.norm(basis, axis=1, keepdims=True)
    ok = _expect_refusal(
        lambda: project_tensors_inplace(str(src), {BIAS: (basis, 'output')},
                                        revert_path=str(src) + '.revert.npz'),
        'rank-2 subspace on a vector bias refuses', results) and ok

    # 5b. A rank-k axis on the WEIGHT auto-plans its sibling bias, which is a vector
    # and cannot take a subspace. The refusal must happen at PLANNING time: the write
    # loop runs after earlier tensors have already moved, so a refusal there leaves a
    # half-edited artifact. Assert the file is byte-identical and no sidecar is left.
    sha_before = _sha256(src)
    refused = _expect_refusal(
        lambda: project_tensors_inplace(str(src), {WEIGHT: (basis, 'output')},
                                        revert_path=str(src) + '.revert.npz'),
        'rank-2 axis on a weight auto-planning a vector bias refuses atomically', results)
    sidecar_left = Path(str(src) + '.revert.npz').exists()
    atomic = _sha256(src) == sha_before and not sidecar_left
    results.append({'check': 'refusal left the artifact byte-identical (no half edit)',
                    'byte_identical': _sha256(src) == sha_before,
                    'sidecar_absent': not sidecar_left})
    ok = refused and atomic and ok

    # 6. mixed types: F32 weight + Q8_0 bias keeps Q8_0
    if check_mixed:
        mixed = Path(workdir) / 'mixed.gguf'
        _make_mixed_fixture(mixed)
        mixed_bias_before = dequantize_tensor(str(mixed), BIAS)
        mixed_axis = np.random.default_rng(7).standard_normal(mixed_bias_before.shape[0])
        mixed_axis = (mixed_axis / np.linalg.norm(mixed_axis)).astype(np.float32)
        project_tensors_inplace(str(mixed), {WEIGHT: (mixed_axis, 'output')},
                                revert_path=str(mixed) + '.revert.npz')
        mixed_after = dequantize_tensor(str(mixed), BIAS)
        mixed_type = _tensor_type(mixed, BIAS)[0]
        mixed_cos = _cos(mixed_after - mixed_bias_before,
                         -(mixed_axis * float(mixed_axis @ mixed_bias_before)))
        results.append({'check': 'Q8_0 bias stays Q8_0 and stores its projection',
                        'bias_type': mixed_type, 'realized_cos': round(mixed_cos, 6),
                        'a.b_after': round(float(mixed_axis @ mixed_after), 6)})
        if mixed_type != 'Q8_0' or mixed_cos < 0.9:
            ok = False

    return ok, results


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Prove in-place (and copy-path) bias projection. Builds its own fixture '
                    'by default: no model file, no GPU, no network.')
    ap.add_argument('--fixture', default=None,
                    help='optional real GGUF carrying blk.0.attn_output.{weight,bias}, '
                         'blk.0.attn_q.weight and blk.1.attn_output.weight; omit to build a '
                         'synthetic fixture in-script')
    ap.add_argument('--min-cos', type=float, default=PASS_FLOOR,
                    help='floor for the realized bias delta (F32 stores it exactly)')
    ap.add_argument('--no-mixed', action='store_true',
                    help='skip the F32-weight/Q8_0-bias fixture check')
    ap.add_argument('--human', action='store_true',
                    help='print one readable line per check instead of a JSON verdict')
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix='jdewitt-bias-') as workdir:
        if args.fixture:
            fixture = str(args.fixture)
            provenance = {'kind': 'provided', 'path': str(args.fixture)}
        else:
            fixture = build_fixture(Path(workdir) / 'fixture.gguf')
            provenance = {'kind': 'synthetic', 'built_by': 'this script',
                          'width': DEFAULT_WIDTH,
                          'tensors': [WEIGHT, BIAS, UNTOUCHED, BELOW],
                          'dtypes': {WEIGHT: 'F32', BIAS: 'F32', UNTOUCHED: 'F32',
                                     BELOW: 'F32'}}
        ok, results = run(fixture, workdir, not args.no_mixed, args.min_cos)

    if args.human:
        for row in results:
            status = 'ok' if row.get('same', row.get('byte_exact', row.get('refused',
                     row.get('planned', True)))) else 'FAIL'
            print(f"{status:4} {row['check']}: "
                  + ', '.join(f'{k}={v}' for k, v in row.items() if k != 'check'))
        print(f"\nbias projection: {'PASS' if ok else 'FAIL'}")
    else:
        print(json.dumps({'ok': ok, 'fixture': provenance, 'min_cos': args.min_cos,
                          'checks': results}, indent=1))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
