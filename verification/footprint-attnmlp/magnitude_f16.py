#!/usr/bin/env python3
"""Realised magnitude on the SHIPPED bytes, across a codec change.

WHY THIS EXISTS: `jdewitt gguf-tensor-diff` reports rel_rms only when the two tensors have the same
block grid (`els_a != els_b` short-circuits to codec_unsupported), and an `--edit-type f16` arm
stores 32-element Q8_0 blocks as single-element F16, so the shipped arm comes back as
`value_differs 0 / codec_unsupported 27 / rel_rms {"n": 0}` with no rel_rms at all. The magnitude is
still measurable from the same two files, with the same definition gguf-tensor-diff uses

    rel_rms = sqrt( sum((base - edited)^2) / sum(base^2) )

if each side is dequantised with the repo's own decoder (`jdewitt.ggufio.decode_values`, which spans
every type this build can read). This file does exactly that and nothing else, so the row it prints
is a measurement of the shipped bytes rather than of a plan.

    python3 magnitude_f16.py BASE.gguf EDITED.gguf [--json OUT.json]

Prints: shared tensors, bit-identical count, differing count, target count and layer span, and
rel_rms min/median/max over the differing tensors. Exit 0 whenever it measured something.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('base', type=Path)
    parser.add_argument('edited', type=Path)
    parser.add_argument('--json', type=Path, default=None)
    args = parser.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from jdewitt.gguf_header import open_reader
    from jdewitt.ggufio import decode_values

    base_reader, edited_reader = open_reader(args.base), open_reader(args.edited)
    base = {t.name: t for t in base_reader.tensors}
    edited = {t.name: t for t in edited_reader.tensors}
    shared = sorted(set(base) & set(edited))
    rows, identical = [], 0

    def raw(path, tensor):
        with open(path, 'rb') as handle:
            handle.seek(int(tensor.data_offset))
            return np.frombuffer(handle.read(int(tensor.n_bytes)), dtype=np.uint8)

    with open(args.base, 'rb') as fa, open(args.edited, 'rb') as fb:
        for name in shared:
            ta, tb = base[name], edited[name]
            fa.seek(int(ta.data_offset)); ra = fa.read(int(ta.n_bytes))
            fb.seek(int(tb.data_offset)); rb = fb.read(int(tb.n_bytes))
            if ra == rb and ta.tensor_type.name == tb.tensor_type.name:
                identical += 1
                continue
            shape = [int(x) for x in np.asarray(ta.shape).ravel()][::-1]
            count = int(np.prod(shape)) if shape else 0
            va = decode_values(np.frombuffer(ra, dtype=np.uint8), ta.tensor_type.name, n_values=count)
            vb = decode_values(np.frombuffer(rb, dtype=np.uint8), tb.tensor_type.name, n_values=count)
            diff = np.asarray(va, dtype=np.float64) - np.asarray(vb, dtype=np.float64)
            denom = float(np.einsum('i,i->', va.astype(np.float64), va.astype(np.float64)))
            rel = float(np.sqrt(float(np.einsum('i,i->', diff, diff)) / denom)) if denom > 0 else float('nan')
            rows.append({'name': name, 'dtype_before': ta.tensor_type.name,
                         'dtype_after': tb.tensor_type.name, 'shape': shape,
                         'rel_rms': round(rel, 6) if np.isfinite(rel) else None})

    layers = {}
    for row in rows:
        n = row['name']
        if n.startswith('blk.'):
            layers.setdefault(n.split('.')[2], set()).add(int(n.split('.')[1]))
    values = [r['rel_rms'] for r in rows if r['rel_rms'] is not None]
    report = {
        'base': str(args.base), 'edited': str(args.edited),
        'shared': len(shared), 'bit_identical': identical, 'differing': len(rows),
        'targets': {kind: {'n': len(v), 'layers': [min(v), max(v)]} for kind, v in layers.items()},
        'rel_rms': ({'n': len(values), 'min': min(values), 'median': statistics.median(values),
                     'max': max(values)} if values else {'n': 0}),
        'rows': rows,
        'definition': 'rel_rms = sqrt(sum((base-edited)^2)/sum(base^2)) per tensor, decoded with '
                      'jdewitt.ggufio.decode_values on both sides; needed because gguf-tensor-diff '
                      'refuses a Q8_0 -> F16 block-grid change',
    }
    print(json.dumps({k: report[k] for k in ('shared', 'bit_identical', 'differing', 'targets',
                                             'rel_rms')}, indent=1, sort_keys=True))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
