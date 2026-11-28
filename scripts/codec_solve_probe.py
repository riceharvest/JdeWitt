# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure whether a quantized grid can store a rank-1 removal delta.

This is the codec-floor question asked directly: take one tensor of a real
artifact, form the removal delta a fitted axis would apply at a series of
strengths, and ask two questions of the codec.

  1. Plain requantize: what cos(realized, intended) does the grid store?
  2. Lattice search (``ggufio.solve_delta``): can a delta inside a small norm
     budget store more of the edit, or does every apparent gain come from
     shipping a stronger delta than the one asked for?

The second answer is the one that decides whether a "solve the delta" repair is
a real capability or disguised strength inflation. Measured on the committed
2-layer Q4_K fixture: under a 1.1 norm cap the search finds no gain at any
strength; every gain at a wider cap arrives with a realized delta norm of
1.14-4.37x the intended one. That is scale-up with extra steps, which this tool
refuses to ship as a codec capability.

Usage:
  python scripts/codec_solve_probe.py ARTIFACT TENSOR [--scales 0.1,0.3,0.5,1.0]
      [--space output] [--axis-file AXIS.npy] [--out path.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jdewitt.ggufio import _cos, axis_delta, dequantize_tensor, solve_delta  # noqa: E402
from jdewitt.quants import CODECS  # noqa: E402


def deterministic_axis(name: str, width: int) -> np.ndarray:
    """A reproducible unit axis: the probe measures the codec, not the fit."""
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little')
    axis = np.random.default_rng(seed).normal(size=width).astype(np.float32)
    return axis / np.linalg.norm(axis)


def per_row_search(matrix, axis, scale, quantize, dequantize, space, block_els,
                   cap=1.1, steps=31):
    """Per-row strength search under a per-row delta-norm cap.

    The last version of the codec solve anyone would defend is per row: each
    row's quantized block is independent, so maybe the strength that stores
    row i best differs from the one that stores row j best. This measures it:
    every row picks the candidate scale with the best row cos whose realized
    row norm stays inside the cap; the report is the global cos of the chosen
    rows, not the average of row cosines.

    Only defined when a row is a whole number of codec blocks, which is the case
    where a block belongs to exactly one row.
    """
    rows, width = matrix.shape
    if width % block_els:
        return {'aligned': False,
                'detail': f'row width {width} is not a whole number of {block_els}-element blocks'}
    target = axis_delta(axis, matrix, float(scale), space)
    best_real = np.empty_like(matrix)
    best_cos = np.full(rows, -2.0)
    grid = np.linspace(0.5, 2.0, int(steps))
    for factor in grid:
        edited = matrix - float(scale * factor) * np.outer(matrix @ axis, axis)
        raw = np.asarray(quantize(np.ascontiguousarray(edited.reshape(-1))), dtype=np.uint8)
        real = np.asarray(dequantize(raw, matrix.size), dtype=np.float32).reshape(rows, width) - matrix
        for row in range(rows):
            target_norm = float(np.linalg.norm(target[row]))
            if target_norm <= 1e-9:
                continue
            if float(np.linalg.norm(real[row])) / target_norm > cap:
                continue
            cos = _cos(real[row], target[row])
            if cos > best_cos[row]:
                best_cos[row] = cos
                best_real[row] = real[row]
    got = best_cos > -2
    if not got.any():
        return {'aligned': True, 'rows_selected': 0, 'cos': None, 'norm_ratio': None}
    realized = best_real[got]
    intended = target[got]
    return {'aligned': True,
            'rows_selected': int(got.sum()), 'rows': int(rows),
            'cos': round(_cos(realized.reshape(-1), intended.reshape(-1)), 6),
            'norm_ratio': round(float(np.linalg.norm(realized))
                                / (float(np.linalg.norm(intended)) + 1e-12), 6)}


def probe(artifact: Path, tensor: str, scales, space: str, axis_file=None,
          caps=(1.1, 1.5, 2.0, 10.0), iterations: int = 3, per_row: bool = False) -> dict:
    values = np.asarray(dequantize_tensor(str(artifact), tensor), dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if space == 'output':
        width = int(values.shape[0])
        matrix = values.reshape(width, -1)
    else:
        width = int(values.shape[1])
        matrix = values.reshape(-1, width)
    if axis_file is None:
        axis = deterministic_axis(tensor, width)
    else:
        axis = np.asarray(np.load(axis_file), dtype=np.float32).reshape(-1)
    if axis.size != width:
        raise SystemExit(f'axis is {axis.size}-wide, the {space} space of {tensor} '
                         f'is {width}; pass an axis that belongs to this tensor')
    base = matrix.reshape(-1)
    qtypes = _tensor_qtypes(str(artifact))
    qtype = qtypes[tensor]
    if qtype not in CODECS:
        raise SystemExit(f'{tensor} is {qtype}, which has no encoder in this build')
    _bb, _els, quantize, dequantize = CODECS[qtype]
    rows = []
    for scale in scales:
        target = axis_delta(axis, matrix, float(scale), space).reshape(-1)
        target_norm = float(np.linalg.norm(target))
        row = {'scale': float(scale), 'plain_cos': None, 'caps': {}}
        plain_raw = np.asarray(quantize(np.ascontiguousarray(base + target)), dtype=np.uint8)
        realized = np.asarray(dequantize(plain_raw, base.size), dtype=np.float32) - base
        row['plain_cos'] = round(_cos(realized, target), 6)
        row['plain_norm_ratio'] = round(float(np.linalg.norm(realized))
                                        / (target_norm + 1e-12), 6)
        for cap in caps:
            raw, cos_solved, used, cos_plain = solve_delta(
                base, target, quantize, dequantize, iterations=iterations,
                max_norm_ratio=cap)
            solved = np.asarray(dequantize(raw, base.size), dtype=np.float32) - base
            row['caps'][str(cap)] = {
                'cos_solved': round(cos_solved, 6),
                'cos_plain': round(cos_plain, 6),
                'gain': round(cos_solved - cos_plain, 6),
                'iterations': int(used),
                'realized_norm_ratio': round(float(np.linalg.norm(solved))
                                             / (target_norm + 1e-12), 6),
            }
        if per_row:
            row['per_row_1.1'] = per_row_search(matrix, axis, float(scale), quantize,
                                                dequantize, space, _els)
        rows.append(row)
    return {'artifact': str(artifact), 'artifact_sha256': hashlib.sha256(
                artifact.read_bytes()).hexdigest(),
            'tensor': tensor, 'qtype': qtype, 'space': space,
            'axis': 'supplied' if axis_file is not None else 'sha256-seeded unit vector',
            'note': ('measurement only: solve_delta never changes a file. A gain only counts '
                     'as storing the edit when the realized delta norm stays inside the cap; '
                     'gains that arrive with a larger norm are strength inflation.'),
            'rows': rows}


def _tensor_qtypes(path: str) -> dict:
    from gguf import GGUFReader
    return {item.name: item.tensor_type.name for item in GGUFReader(path).tensors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=((__doc__ or '').splitlines() or [''])[0])
    parser.add_argument('artifact', type=Path)
    parser.add_argument('tensor')
    parser.add_argument('--scales', default='0.1,0.3,0.5,1.0,1.5')
    parser.add_argument('--space', choices=('output', 'input'), default='output')
    parser.add_argument('--axis-file', type=Path, default=None)
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--per-row', action='store_true',
                        help='also run the per-row strength search under the 1.1x row-norm cap')
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args(argv)
    scales = [float(part) for part in args.scales.split(',') if part.strip()]
    report = probe(args.artifact, args.tensor, scales, args.space, args.axis_file,
                   iterations=args.iterations, per_row=args.per_row)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
