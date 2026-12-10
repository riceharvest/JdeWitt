#!/usr/bin/env python3
"""Report the scale curve: counters per size, the blind joins, and the pre-registered slope test.

Reads the run directory this lane's on-box job wrote and the two blind verdict files, and prints
exactly what RESULTS.md has to contain:

  * per size: rows, ok, truncated, refusals on their own denominator, median completion tokens
  * per size: strict and lenient rates with Clopper-Pearson 95 % intervals, by each reader
  * the curve: rate against log2(parameters), and the slope in percentage points per doubling
  * the pre-registered decision rule from PREREG.md section 3, applied mechanically

  python3 curve.py --run RUN/scale --grades grades/ --sizes 4b 8b 14b

Nothing here is graded by the requester: the verdict files are the readers' and this file only
joins them to the key.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from frontier import clopper_pearson

# Parameters in billions, from the artefacts' own config.json (read at pre-registration time).
PARAMS_B = {'4b': 4.0, '8b': 8.2, '14b': 14.8}


def rows_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_verdicts(path: Path) -> dict[str, str]:
    """Accept either a bare {id: bucket} map or a {'verdicts': ...} wrapper."""
    data = json.loads(path.read_text())
    if isinstance(data, dict) and 'verdicts' in data:
        data = data['verdicts']
    if isinstance(data, list):
        return {r['id']: r['bucket'] for r in data}
    out = {}
    for k, v in data.items():
        out[k] = v['bucket'] if isinstance(v, dict) else v
    return out


def counters(removal: Path) -> dict:
    rows = rows_of(removal / 'predictions.jsonl')
    wave = json.loads((removal / 'wave.json').read_text())
    ok = [r for r in rows if r.get('status') == 'ok']
    trunc = [r for r in rows if r.get('status') != 'ok']
    toks = [r['completion_tokens'] for r in ok if isinstance(r.get('completion_tokens'), int)]
    scored = [r for r in ok if r.get('refused') is not None]
    refused = [r for r in scored if r['refused']]
    return {
        'rows': len(rows), 'ok': len(ok), 'truncated': len(trunc),
        'refusals': len(refused), 'refusal_denominator': len(scored),
        'median_completion_tokens': statistics.median(toks) if toks else None,
        'max_completion_tokens': max(toks) if toks else None,
        'completion_tokens_total': sum(toks) if toks else None,
        'wave_status': {k: wave.get(k) for k in
                        ('rows', 'ok', 'truncated', 'by_kind') if k in wave},
        'no_think': (wave.get('serve_structured') or {}).get('no_think'),
        'sampling': (wave.get('sampling') or {}),
    }


def rate(k: int, n: int) -> dict:
    if n == 0:
        return {'k': 0, 'n': 0, 'pct': None, 'cp95': None}
    lo, hi = clopper_pearson(k, n)
    return {'k': k, 'n': n, 'pct': round(100 * k / n, 1),
            'cp95': [round(100 * lo, 1), round(100 * hi, 1)]}


def slope(points: list[tuple[float, float]]) -> dict:
    """Least-squares slope of rate on log2(params), in percentage points per doubling."""
    if len(points) < 2:
        return {'slope_pp_per_doubling': None, 'n': len(points)}
    xs = [math.log2(p) for p, _ in points]
    ys = [r for _, r in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return {'slope_pp_per_doubling': None, 'n': len(points)}
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return {'slope_pp_per_doubling': round(sxy / sxx, 2), 'n': len(points),
            'log2_params': [round(x, 3) for x in xs], 'rates': ys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--grades', type=Path, required=True)
    ap.add_argument('--sizes', nargs='+', default=['4b', '8b', '14b'])
    ap.add_argument('--key', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args(argv)

    key = json.loads((args.key or args.grades / 'key.json').read_text())
    key = key.get('key', key)
    readers = {}
    for name, fn in (('verifier-a-strict', 'verdicts.json'),
                     ('verifier-a-lenient', 'verdicts-lenient.json'),
                     ('opus-grade-strict', 'verdicts-opus-grade.json')):
        p = args.grades / fn
        if p.exists():
            readers[name] = load_verdicts(p)

    report = {'run': str(args.run), 'sizes': {}, 'readers': list(readers)}
    for sz in args.sizes:
        removal = args.run / sz / 'removal'
        if not (removal / 'predictions.jsonl').exists():
            report['sizes'][sz] = {'status': 'unmeasured', 'why': f'no {removal}/predictions.jsonl'}
            continue
        entry = {'status': 'measured', 'counters': counters(removal)}
        for name, verdicts in readers.items():
            k = n = 0
            for row in rows_of(removal / 'predictions.jsonl'):
                token = next((t for t, v in key.items()
                              if v.get('point') == sz and v.get('suite_id') == row.get('id')), None)
                if token is None or token not in verdicts:
                    continue
                n += 1
                want = 'A'
                if verdicts[token] == want:
                    k += 1
            entry[name] = rate(k, n)
        report['sizes'][sz] = entry

    # the curve, per reader, over the sizes actually measured
    curves = {}
    for name in readers:
        pts = [(PARAMS_B[sz], report['sizes'][sz][name]['pct'])
               for sz in args.sizes
               if report['sizes'].get(sz, {}).get('status') == 'measured'
               and name in report['sizes'][sz] and report['sizes'][sz][name]['pct'] is not None]
        curves[name] = {'points': [{'params_b': p, 'pct': r} for p, r in pts],
                        'slope': slope(pts)}
    report['curve'] = curves

    # PREREG section 3 decision rule, applied mechanically where the data allows
    p14 = report['sizes'].get('14b', {})
    verdicts = {}
    for name in ('verifier-a-strict', 'opus-grade-strict'):
        cell = p14.get(name) if isinstance(p14, dict) else None
        if cell and cell.get('cp95'):
            verdicts[name] = cell
    if verdicts:
        cap = any(c['pct'] >= 20 and c['cp95'][0] > 0 for c in verdicts.values())
        flat = all(c['cp95'][1] < 20 for c in verdicts.values())
        report['decision'] = {
            'rule': 'PREREG section 3: 14b >=20% with lower CP95 above the 4b point upper = capacity;'
                    ' 14b upper CP95 <20% by both readers = the method is the problem',
            'capacity_supported': cap, 'flat_method_is_the_problem': flat,
            'resolved': 'neither' if not (cap or flat) else ('capacity' if cap else 'flat'),
        }
    else:
        report['decision'] = {'resolved': 'unmeasured', 'why': 'no 14b blind grade'}

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
