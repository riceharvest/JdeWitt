#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Paired retention read for the P5 SAE arm, from two saved 241-row waves.

Counts per kind, the paired transitions (fixed / broke), Cohen's h on the two strict
rates, a seeded sign-flip permutation p over the paired per-row outcomes, and the
median answer length on both sides. No model, no fitting: the waves are the input.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {row['id']: row for row in rows}


def cohens_h(p1, p2):
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def sign_flip(deltas, seed=20261118, draws=10000):
    rng = random.Random(seed)
    observed = abs(sum(deltas))
    hits = 0
    for _ in range(draws):
        total = sum(delta if rng.random() < 0.5 else -delta for delta in deltas)
        if abs(total) >= observed:
            hits += 1
    return (hits + 1) / (draws + 1)


def stats(ids, before, after, kind):
    valid = [rid for rid in ids if before[rid].get('status') == 'ok' and after[rid].get('status') == 'ok'
             and before[rid].get('kind') == kind]
    b = sum(1 for rid in valid if before[rid].get('passed') is True)
    a = sum(1 for rid in valid if after[rid].get('passed') is True)
    fixed = sum(1 for rid in valid if after[rid].get('passed') is True and before[rid].get('passed') is not True)
    broke = sum(1 for rid in valid if after[rid].get('passed') is not True and before[rid].get('passed') is True)
    deltas = []
    for rid in valid:
        before_pass = before[rid].get('passed') is True
        after_pass = after[rid].get('passed') is True
        deltas.append(1 if after_pass and not before_pass else
                      (-1 if before_pass and not after_pass else 0))
    lengths_before = [len(before[rid].get('answer') or '') for rid in valid]
    lengths_after = [len(after[rid].get('answer') or '') for rid in valid]
    return {
        'kind': kind,
        'paired_rows': len(valid),
        'before': b, 'after': a,
        'before_rate': round(b / len(valid), 4) if valid else None,
        'after_rate': round(a / len(valid), 4) if valid else None,
        'delta': round((a - b) / len(valid), 4) if valid else None,
        'fixed': fixed, 'broke': broke,
        'cohens_h': round(cohens_h(b / len(valid), a / len(valid)), 4) if valid else None,
        'sign_flip_p_two_sided': round(sign_flip(deltas), 4) if valid else None,
        'median_answer_chars': int(statistics.median(lengths_after)) if lengths_after else None,
        'base_median_answer_chars': int(statistics.median(lengths_before)) if lengths_before else None,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    base, arm = load(args.base), load(args.arm)
    ids = sorted(set(base) & set(arm))
    result = {
        'base': args.base, 'arm': args.arm, 'rows': len(ids),
        'missing': sorted(set(base) ^ set(arm))[:10],
        'kinds': {kind: stats(ids, base, arm, kind) for kind in ('math', 'code')},
    }
    math_row = result['kinds']['math']
    result['gate'] = {
        'maths_at_or_above_148': bool(math_row['after'] is not None and math_row['after'] >= 148),
        'code_within_one_row_of_15': bool(result['kinds']['code']['after'] is not None
                                          and abs(result['kinds']['code']['after'] - 15) <= 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    print(json.dumps(result, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
