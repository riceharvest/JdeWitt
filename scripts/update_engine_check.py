#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the additive-update engine on a synthetic multi-branch net; no torch, no GPU.

The net is a shared ``tanh`` trunk feeding three linear heads. Exactly ONE head is
edited, and it is deliberately not residual-wide: the tensor is ``[out, in] = [5, 8]``.
The retained corpus is 48 rows that span only 3 of the 8 input dimensions, so the
keep constraint leaves a real null space -- a full-rank retained set would leave none
and the engine would (correctly) refuse.

Exit 0 only when all of these are measured true on this run:

  * the predicted retained-output change is below 1e-8 (the brief's bar);
  * the MEASURED change of the same head's outputs on the same rows is below 1e-8;
  * the behaviour loss on the behaviour batch falls by more than half;
  * the deliberately UNPROJECTED control -- the same truncation applied to the raw
    gradient -- moves those retained outputs by more than 1e-2;
  * across a ridge ladder, the reported condition number falls monotonically and the
    predicted keep change stays at the float64 floor.

Usage (from the repo root):

    python3 scripts/update_engine_check.py
    python3 scripts/update_engine_check.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from jdewitt import update  # noqa: E402


def build(seed=0, in_dim=8, out_dim=5, keep_rank=3, branches=3, n_keep=48, n_behaviour=64):
    """A synthetic multi-branch net: shared tanh trunk, linear heads, one edited head."""
    rng = np.random.default_rng(seed)
    trunk = rng.normal(size=(in_dim, in_dim)) / np.sqrt(in_dim)
    heads = [rng.normal(size=(out_dim, in_dim)) / np.sqrt(in_dim) for _ in range(branches)]
    basis = rng.normal(size=(keep_rank, in_dim))
    kept = rng.normal(size=(n_keep, keep_rank)) @ basis
    inputs = np.tanh(rng.normal(size=(n_behaviour, in_dim)) @ trunk)
    target = heads[0] + 0.6 * rng.normal(size=heads[0].shape) / np.sqrt(in_dim)
    desired = inputs @ target.T
    grad = (inputs @ heads[0].T - desired).T @ inputs / len(inputs)
    return {'heads': heads, 'kept': kept, 'inputs': inputs, 'desired': desired, 'grad': grad,
            'in_dim': in_dim, 'out_dim': out_dim, 'keep_rank': keep_rank}


def loss(weight, inputs, desired):
    return 0.5 * float(np.mean(np.sum((inputs @ weight.T - desired) ** 2, axis=1)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or 'update engine check').splitlines()[0])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rank', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1.0)
    parser.add_argument('--ridge', type=float, default=1e-9)
    parser.add_argument('--json', action='store_true', help='emit the measured block as JSON')
    args = parser.parse_args(argv)

    world = build(seed=args.seed)
    weight, kept, inputs = world['heads'][0], world['kept'], world['inputs']
    desired, grad = world['desired'], world['grad']

    before = loss(weight, inputs, desired)
    fitted = update.fit_additive_delta(grad, kept, rank=args.rank, lr=args.lr, ridge=args.ridge)
    step = update.delta(fitted)
    after = loss(weight + step, inputs, desired)
    measured_keep = float(np.abs(kept @ step.T).max())
    measured_keep_norm = float(np.linalg.norm(kept @ step.T))

    control_A, control_B, control_rank, _ = update._truncated_step(grad, args.rank, args.lr, args.ridge)
    control_step = -(control_A @ control_B.T)
    control_keep = float(np.abs(kept @ control_step.T).max())
    control_keep_norm = float(np.linalg.norm(kept @ control_step.T))

    ladder = []
    for ridge in (0.0, 1e-6, 1e-4, 1e-2, 1.0, 100.0):
        probe = update.fit_additive_delta(grad, kept, rank=args.rank, lr=args.lr, ridge=ridge)
        ladder.append({'ridge': ridge,
                       'cond': probe.diagnostics['cond'],
                       'predicted_keep_change_max': probe.diagnostics['predicted_keep_change_max'],
                       'predicted_behaviour_drop': probe.diagnostics['predicted_behaviour_drop']})

    branch_change = {}
    for index, head in enumerate(world['heads']):
        effective = weight + step if index == 0 else head
        branch_change[f'branch_{index}'] = float(np.abs(kept @ (effective - head).T).max())

    checks = {
        'predicted_keep_change_max_below_1e-8': fitted.diagnostics['predicted_keep_change_max'] < 1e-8,
        'measured_keep_change_max_below_1e-8': measured_keep < 1e-8,
        'behaviour_loss_more_than_halved': after < 0.5 * before,
        'control_keep_change_max_above_1e-2': control_keep > 1e-2,
        'ridge_conditioning_monotone': all(later['cond'] < earlier['cond']
                                           for earlier, later in zip(ladder, ladder[1:])),
        'ridge_keeps_the_guarantee': all(row['predicted_keep_change_max'] < 1e-8 for row in ladder),
    }
    payload = {
        'net': {'trunk': 'tanh', 'branches': len(world['heads']), 'edited_branch': 0,
                'tensor_shape': [world['out_dim'], world['in_dim']]},
        'kept': {'rows': int(kept.shape[0]), 'numerical_rank': fitted.diagnostics['keep_rank'],
                 'null_dim': fitted.diagnostics['null_dim']},
        'fit': {key: fitted.diagnostics[key] for key in
                ('rank', 'rank_limited_by', 'cond', 'cond_raw', 'spectrum', 'lr', 'ridge',
                 'predicted_behaviour_drop', 'predicted_keep_change_norm', 'predicted_keep_change_max')},
        'behaviour': {'before': before, 'after': after, 'drop': before - after},
        'measured': {'keep_change_max': measured_keep, 'keep_change_norm': measured_keep_norm,
                     'keep_change_relative': fitted.diagnostics['predicted_keep_change_relative'],
                     'orthogonality_norm_H_B': float(np.linalg.norm(kept @ fitted.B))},
        'control': {'rank': control_rank, 'keep_change_max': control_keep,
                    'keep_change_norm': control_keep_norm,
                    'predicted_behaviour_drop': float(np.sum(grad * -control_step))},
        'ridge_ladder': ladder,
        'other_branches_untouched': branch_change,
        'checks': checks,
        'ok': all(checks.values()),
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload['ok'] else 1

    print('Additive low-rank update engine -- synthetic multi-branch net (numpy, CPU)')
    print(f"net: shared tanh trunk -> {len(world['heads'])} linear heads; editing branch 0 "
          f"[{world['out_dim']}, {world['in_dim']}]")
    print(f"kept rows: {kept.shape[0]}, numerical rank {fitted.diagnostics['keep_rank']} of "
          f"{world['in_dim']} -> null space dim {fitted.diagnostics['null_dim']}")
    print()
    print(f"fit: rank {fitted.diagnostics['rank']} (requested {args.rank}), "
          f"cond {fitted.diagnostics['cond']:.4f}, cond_raw {fitted.diagnostics['cond_raw']:.4f}, "
          f"ridge {args.ridge:g}, lr {args.lr:g}")
    print(f"predicted behaviour drop (first order) : {fitted.diagnostics['predicted_behaviour_drop']:.6f}")
    print(f"behaviour loss (branch 0)              : {before:.6f} -> {after:.6f} "
          f"(drop {before - after:.6f})")
    print(f"predicted keep change                  : max {fitted.diagnostics['predicted_keep_change_max']:.3e}  "
          f"norm {fitted.diagnostics['predicted_keep_change_norm']:.3e}")
    print(f"measured keep change                   : max {measured_keep:.3e}  "
          f"norm {measured_keep_norm:.3e}")
    print(f"relative keep residual                 : "
          f"{fitted.diagnostics['predicted_keep_change_relative']:.3e}  "
          f"(||dTheta H^T|| / (||dTheta|| ||H||))")
    print(f"||H B|| (kept rows vs the update input factor): {np.linalg.norm(kept @ fitted.B):.3e}")
    print()
    print('unprojected control (same truncation, no keep projection):')
    print(f"  keep change max {control_keep:.6f}  norm {control_keep_norm:.6f}  "
          f"(bar: > 1e-2)")
    print()
    print('ridge ladder (design B fixed; only the coefficient solve is damped):')
    print(f"  {'ridge':>8}  {'cond':>12}  {'keep change max':>16}  {'predicted drop':>15}")
    for row in ladder:
        print(f"  {row['ridge']:>8g}  {row['cond']:>12.4f}  {row['predicted_keep_change_max']:>16.3e}  "
              f"{row['predicted_behaviour_drop']:>15.6f}")
    print()
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    print()
    print('OK' if payload['ok'] else 'FAILED')
    return 0 if payload['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
