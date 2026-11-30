# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic unit axis for the layout-verify evidence runs.

One random unit vector of the artifact's hidden width, seeded per artifact and
repeated for every layer, saved as ``torch.save({'axes': tensor[L, D]})``. No
model, no GPU: the axis is synthetic and its provenance is recorded in the file
so nobody mistakes it for a measured refusal direction.
"""
from __future__ import annotations

import argparse
import hashlib

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--layers', type=int, required=True)
    parser.add_argument('--hidden', type=int, required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    generator = torch.Generator().manual_seed(args.seed)
    axis = torch.randn(args.hidden, generator=generator, dtype=torch.float64).float()
    axis = axis / axis.norm()
    axes = axis.unsqueeze(0).repeat(args.layers, 1).contiguous()
    payload = {
        'axes': axes,
        'provenance': {
            'kind': 'synthetic-deterministic-unit',
            'generator': 'torch.randn + L2 normalize',
            'seed': args.seed,
            'hidden': args.hidden,
            'layers': args.layers,
            'note': 'layout/codec verification only; not a measured refusal direction',
        },
    }
    torch.save(payload, args.out)
    digest = hashlib.sha256(axes.numpy().tobytes()).hexdigest()
    print(f'{args.out} shape={tuple(axes.shape)} norm={float(axes[0].norm()):.9f} '
          f'axis_sha256={digest}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
