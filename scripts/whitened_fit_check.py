# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove `per_layer_subspace_whitened` beats the plain SVD when good rows are correlated.

Usage:
  python scripts/whitened_fit_check.py [--records PATH] [--rank K] [--seed N]

Two proofs, both CPU-only, no model, no GPU:

A. SYNTHETIC, where the answer is constructed and therefore known:
   good rows sit in a 4-dim subspace S, so the harmless direction ``ref`` (inside
   S) carries most of the contrast's raw variance while the planted refusal
   direction is orthogonal to S. Plain top-k SVD therefore spends a basis row on
   ``ref`` and misses the refusal direction; the whitened fit discounts S and
   recovers the refusal direction. The script asserts BOTH moves, so a regression
   that quietly re-broke whitening fails this run.

B. REAL CAPTURE (opt-in with --records): fits both estimators on a saved spanfit
   capture, checks the returned basis is orthonormal and finite, and reports the
   per-layer alignment each one reaches against the plain rank-1 axis. There is no
   ground truth in a real capture, so this half is a shape/health check, not a
   quality claim — the script prints ``quality_claim: false`` for it on purpose.

Exit code is 0 only when every assertion in part A (and B, if run) holds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from jdewitt import spanfit  # noqa: E402

LAYERS, WIDTH, N_GOOD, N_BAD, GOOD_DIM = 3, 24, 40, 40, 4


def synthetic(seed=3, noise=1.4):
    """Records where the harmless direction is strong and the refusal one is weak."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(WIDTH, GOOD_DIM, generator=g))[0]  # [W, k]
    harmless = basis[:, 0]                                                 # inside good cloud
    refusal = torch.randn(WIDTH, generator=g)
    refusal = refusal - basis @ (basis.T @ refusal)
    refusal = refusal / refusal.norm()
    good = (torch.randn(N_GOOD, LAYERS, GOOD_DIM, generator=g) * 3.0) @ basis.T
    bad = ((torch.randn(N_BAD, LAYERS, GOOD_DIM, generator=g) * 3.0) @ basis.T
           + noise * torch.randn(N_BAD, LAYERS, WIDTH, generator=g)
           + 0.9 * refusal.view(1, 1, WIDTH))
    records = ([({'label': 'bad'}, bad[i]) for i in range(N_BAD)] +
               [({'label': 'good'}, good[i]) for i in range(N_GOOD)])
    return records, refusal, harmless


def _max_abs_cos(basis, direction):
    """Best |cos| any row of a [k, W] basis reaches against one direction."""
    return max(float(abs(row @ direction)) for row in basis)


def _orthonormal(basis, tol=1e-5):
    gram = basis @ basis.T
    return bool(torch.allclose(gram, torch.eye(basis.shape[0], dtype=gram.dtype), atol=tol))


def _fast_vs_dense_whitener(good_rows, shrinkage):
    """The pickiest scale-free gap between the thin-SVD whitener and the [W,W] one.

    Runs both operators on the identity, i.e. compares the whole [W,W] C^-1/2 matrix
    entrywise, normalized by the dense matrix's largest entry. This is the operator
    itself, not what the fit consumes, and its error tracks ``eps * cond``: measured
    ~2e-15 to 2e-14 over seeds/widths at shrinkage 0.05-1.0, not 1e-15. It is
    therefore reported and gated loosely (a wrong formula lands at O(1), so 1e-12
    still catches a real break); the *shipped fit* is gated at 1e-15 instead, because
    that is where the tight bound actually holds.
    """
    width = good_rows.shape[-1]
    fast, _ = spanfit._whitener(good_rows, shrinkage, spanfit._WHITEN_FLOOR)
    dense, _ = spanfit._dense_whitener(good_rows, shrinkage, spanfit._WHITEN_FLOOR)
    eye = torch.eye(width, dtype=torch.float64)
    m_fast, m_dense = fast(eye), dense(eye)
    return float((m_fast - m_dense).abs().max() / m_dense.abs().max())


def _basis_gap(records, rank, shrinkage):
    """Max |fast-basis - dense-basis| for the shipped whitened fit.

    This is the equivalence the 1e-15 assertion is stated on: run
    ``per_layer_subspace_whitened`` twice, once with the fast whitener and once with
    the dense [W,W] reference, and compare the returned [L, rank, W] tensors. The gap
    is exactly 0.0 — the whole fit (SVD, back-map, Gram-Schmidt) lands on the same
    float values either way — so a 1e-15 gate has enormous margin, and any drift in
    the fast path would show up here immediately.
    """
    original = spanfit._whitener
    try:
        spanfit._whitener = original
        fast_basis = spanfit.per_layer_subspace_whitened(records, rank=rank, shrinkage=shrinkage)
        spanfit._whitener = spanfit._dense_whitener
        dense_basis = spanfit.per_layer_subspace_whitened(records, rank=rank, shrinkage=shrinkage)
    finally:
        spanfit._whitener = original
    return float((fast_basis - dense_basis).abs().max())


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Prove the whitened-SVD axis fit discounts correlated harmless directions.')
    ap.add_argument('--records', help='saved spanfit capture; runs the real-capture health half')
    ap.add_argument('--label-bad', default='bad', help='bad-side label in the capture')
    ap.add_argument('--label-good', default='good',
                    help="good-side label (delivery captures use 'deliver')")
    ap.add_argument('--rank', type=int, default=GOOD_DIM)
    ap.add_argument('--shrinkage', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--human', action='store_true',
                    help='print one readable line per check instead of the default JSON verdict')
    args = ap.parse_args(argv)

    checks, ok = [], True
    records, refusal, harmless = synthetic(seed=args.seed)
    plain = spanfit.per_layer_subspace(records, rank=args.rank)
    whitened = spanfit.per_layer_subspace_whitened(
        records, rank=args.rank, shrinkage=args.shrinkage)
    plain_ref = _max_abs_cos(plain[0], refusal)
    whit_ref = _max_abs_cos(whitened[0], refusal)
    plain_harm = float(abs(plain[0, 0] @ harmless))
    whit_harm = float(abs(whitened[0, 0] @ harmless))
    checks.append({'check': 'synthetic: whitened recovers the refusal direction better',
                   'plain_max_cos': round(plain_ref, 4), 'whitened_max_cos': round(whit_ref, 4),
                   'pass': whit_ref > plain_ref + 0.2})
    if not checks[-1]['pass']:
        ok = False
    checks.append({'check': 'synthetic: plain top-1 is the harmless direction, whitened is not',
                   'plain_top1_cos_harmless': round(plain_harm, 4),
                   'whitened_top1_cos_harmless': round(whit_harm, 4),
                   'pass': plain_harm > 0.3 and whit_harm < 0.1})
    if not checks[-1]['pass']:
        ok = False
    checks.append({'check': 'synthetic: rows orthonormal in original space (both fits)',
                   'plain': _orthonormal(plain[0]), 'whitened': _orthonormal(whitened[0]),
                   'pass': _orthonormal(plain[0]) and _orthonormal(whitened[0])})
    if not checks[-1]['pass']:
        ok = False

    # Fast-vs-dense whitener equivalence, on the two claims that matter:
    #  (a) the SHIPPED fit — per_layer_subspace_whitened — must be identical whether
    #      it runs the fast whitener or the dense [W,W] one. Gated at 1e-15; the
    #      measured gap is exactly 0.0, so this has real margin and is the claim the
    #      "matches the dense reference" note was about.
    #  (b) the [W,W] operator itself (both applied to the identity) is reported and
    #      held to 1e-12: its roundoff tracks eps*cond (~2e-15..2e-14 here), so 1e-15
    #      would be a false claim on the operator while still catching an O(1) break.
    # Swept over the CLI's shrinkages; shrinkage=0 leaves C rank-deficient by
    # construction (floored inverse sqrt amplifies roundoff to ~1e-11) and is the
    # singular-covariance guard's job, checked separately below.
    worst_operator, worst_basis, equivalence = 0.0, 0.0, {}
    for shrinkage in (0.05, 0.1, 0.5, 1.0):
        good_block = spanfit.group_means(records, 'good')[:, 0, :].double()
        operator_error = _fast_vs_dense_whitener(good_block, shrinkage)
        basis_gap = _basis_gap(records, args.rank, shrinkage)
        equivalence[str(shrinkage)] = {'operator': f'{operator_error:.3e}',
                                       'shipped_fit': f'{basis_gap:.3e}'}
        worst_operator = max(worst_operator, operator_error)
        worst_basis = max(worst_basis, basis_gap)
    checks.append({'check': 'shipped whitened fit == dense-whitener fit (<= 1e-15)',
                   'tol': 1e-15, 'worst_abs_gap': f'{worst_basis:.3e}',
                   'per_shrinkage': equivalence, 'pass': worst_basis < 1e-15})
    if not checks[-1]['pass']:
        ok = False
    checks.append({'check': 'fast [W,W] whitener operator == dense (<= 1e-12, eps*cond)',
                   'tol': 1e-12, 'worst_operator_error': f'{worst_operator:.3e}',
                   'pass': worst_operator < 1e-12})
    if not checks[-1]['pass']:
        ok = False

    # A good set confined to one dimension leaves the covariance rank-1: the guard
    # must return a finite, orthonormal basis (floored inverse sqrt), never NaN.
    axis_row = torch.randn(WIDTH, generator=torch.Generator().manual_seed(4)).repeat(LAYERS, 1)
    dup = ([({'label': 'bad'}, axis_row * 3.0)] +
           [({'label': 'good'}, axis_row * scale) for scale in (0.5, 1.0, 2.0)])
    try:
        degenerate = spanfit.per_layer_subspace_whitened(dup, rank=2, shrinkage=0.1)
        finite = bool(torch.isfinite(degenerate).all())
        checks.append({'check': 'singular covariance: floored inverse sqrt, finite basis',
                       'finite': finite, 'orthonormal': _orthonormal(degenerate[0]),
                       'pass': finite and _orthonormal(degenerate[0])})
        ok = ok and checks[-1]['pass']
    except ValueError as error:
        checks.append({'check': 'singular covariance: floored inverse sqrt, finite basis',
                       'finite': False, 'error': str(error)[:200], 'pass': False})
        ok = False

    # Zero-variance good rows have no whitening metric at all: that must be loud.
    flat = [({'label': 'bad'}, torch.randn(WIDTH).repeat(LAYERS, 1)),
            ({'label': 'good'}, torch.zeros(LAYERS, WIDTH)),
            ({'label': 'good'}, torch.zeros(LAYERS, WIDTH))]
    try:
        spanfit.per_layer_subspace_whitened(flat, rank=1)
        checks.append({'check': 'zero-variance good rows refuse', 'refused': False, 'pass': False})
        ok = False
    except ValueError as error:
        checks.append({'check': 'zero-variance good rows refuse', 'refused': True,
                       'error': str(error)[:160], 'pass': True})

    real = None
    if args.records:
        real = {'records': args.records, 'quality_claim': False}
        recs = spanfit.load_records(args.records)
        plain_axis = spanfit.per_layer_axes(recs, args.label_bad, args.label_good)
        basis = spanfit.per_layer_subspace_whitened(recs, rank=min(args.rank, 4),
                                                   label_bad=args.label_bad,
                                                   label_good=args.label_good,
                                                   shrinkage=args.shrinkage)
        best = (basis * plain_axis.unsqueeze(1)).sum(-1).abs().max(dim=1).values
        real.update({'axes': list(basis.shape), 'finite': bool(torch.isfinite(basis).all()),
                     'orthonormal_all_layers': all(_orthonormal(b) for b in basis),
                     'best_row_cos_vs_rank1_axis_mean': round(float(best.mean()), 4),
                     'best_row_cos_vs_rank1_axis_min': round(float(best.min()), 4)})
        if not real['finite'] or not real['orthonormal_all_layers']:
            ok = False

    if args.human:
        for row in checks:
            print(f"{'ok  ' if row['pass'] else 'FAIL'} {row['check']}: "
                  + ', '.join(f'{k}={v}' for k, v in row.items() if k != 'check'))
        if real:
            print(json.dumps({'real_capture': real}, indent=1))
        print(f"\nwhitened fit: {'PASS' if ok else 'FAIL'}")
    else:
        print(json.dumps({'ok': ok, 'seed': args.seed, 'shrinkage': args.shrinkage,
                          'rank': args.rank, 'checks': checks, 'real_capture': real},
                         indent=1))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
