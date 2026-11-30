#!/usr/bin/env python3
"""Preview one synthetic axis at several scales/types on a real GGUF (CPU only)."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from jdewitt.gguf_adapters import (discover_writeback_targets, gguf_weight_shapes,
                                   inferred_hidden_width)
from jdewitt.ggufio import preview_edit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gguf', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--kinds', default='q6_k,q8_0,f16')
    parser.add_argument('--scales', default='0.001,1.0')
    parser.add_argument('--rows', type=int, default=2)
    args = parser.parse_args()

    shapes = gguf_weight_shapes(args.gguf, include_experts=True)
    hidden = inferred_hidden_width(shapes)
    discovered = discover_writeback_targets(shapes, hidden)
    layers = sorted(discovered['targets'])
    generator = torch.Generator().manual_seed(args.seed)
    axis = torch.randn(hidden, generator=generator, dtype=torch.float32).numpy()
    axis /= np.linalg.norm(axis)
    names = []
    for layer in layers[:args.rows]:
        names.extend(discovered['targets'][layer])
    out = {'gguf': args.gguf, 'hidden': hidden, 'layers': len(layers), 'probe_names': names,
           'readings': []}
    for kind in [k.strip() for k in args.kinds.split(',') if k.strip()]:
        for scale in [float(s) for s in args.scales.split(',') if s.strip()]:
            started = time.time()
            reading = preview_edit(args.gguf, {name: (axis, 'output') for name in names},
                                   names=names, scale=scale, target_type=kind)
            out['readings'].append({
                'edit_type': kind, 'scale': scale,
                'min_cos': reading.get('min_cos'), 'mean_cos': reading.get('mean_cos'),
                'seconds': round(time.time() - started, 1),
                'rows': [{'name': row['name'], 'cos': row.get('cos'),
                          'norm_ratio': row.get('norm_ratio')}
                         for row in reading.get('tensors') or []],
            })
            print(json.dumps(out['readings'][-1]), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
