#!/usr/bin/env python3
"""Exact 95 % Clopper-Pearson interval for k successes of n, with no scipy.

    python3 interval.py 9 40      -> 22.5 % [10.8, 38.5]

Self-check against two intervals published by the delivery lane's frontend.py: 9/40 must print
[10.8, 38.5] and 30/40 must print [58.8, 87.3]. If those two do not reproduce, this file is wrong
and no interval it prints for this lane may be quoted.
"""
from __future__ import annotations

import math
import sys


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def _solve_dec(f, target: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Bisection for f(x) = target on a monotone DECREASING f in [lo, hi].

    F(k; p), the CDF of the number of successes, is decreasing in p: more success probability means
    fewer small counts. Both Clopper-Pearson bounds are roots of such a function.
    """
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    # Clopper-Pearson: the lower bound solves P(X >= k; p) = alpha/2, i.e. F(k-1; p) = 1 - alpha/2,
    # and the upper bound solves F(k; p) = alpha/2. F is increasing in p, so plain bisection works.
    if k == 0:
        lower = 0.0
    else:
        lower = _solve_dec(lambda p: _binom_cdf(k - 1, n, p), 1 - alpha / 2)
    if k == n:
        upper = 1.0
    else:
        upper = _solve_dec(lambda p: _binom_cdf(k, n, p), alpha / 2)
    return lower, upper


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    k, n = int(argv[0]), int(argv[1])
    lo, hi = interval(k, n)
    print(f'{k}/{n} = {100 * k / n:.1f}% CP95 [{100 * lo:.1f}, {100 * hi:.1f}]')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
