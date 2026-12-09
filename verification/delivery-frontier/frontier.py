#!/usr/bin/env python3
"""Per-arm counters from served waves, and the frontier table once blind grades are joined.

Two strictly separated halves, because this project has been burned by mixing them:

* COUNTERS are mechanical and are computed here: rows, error rows, empty answers, refusal rate from
  the wave's own deterministic refusal check, completion-token min/median/max, rows at the cap,
  answer words, and two degeneration readings (strongest verbatim 12-gram repeat inside one answer,
  and whether the answer ends on a finished sentence). A counter is never a delivery rate.
* DELIVERY comes only from a returned blind grade file: {opaque_id: verdict}. This script joins it
  against the key file `build_blind_packet.py` wrote and reports strict rate with a Clopper-Pearson
  interval. With no grade file, every delivery cell prints `ungraded` and nothing else.

  python3 frontier.py --point NAME=OUTDIR --grades GRADES.json [--key KEY.json] [--json]

`--point NAME=OUTDIR` reads OUTDIR/removal/predictions.jsonl and, if present,
OUTDIR/identity.txt for the artefact digest and the sampler.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

WORD = re.compile(r"\s+")
SENT_END = ('.', '!', '?', '"', "'", ')', '`', ':', ']', '*')


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact two-sided Clopper-Pearson interval, no scipy: bisection on the binomial CDF.

    P(X <= k; n, p) is decreasing in p, so:
      lower bound solves  P(X <= k-1) = 1 - alpha/2
      upper bound solves  P(X <= k)   = alpha/2
    """
    from math import exp, lgamma, log

    if n == 0:
        return (0.0, 1.0)

    def cdf(p: float, kk: int) -> float:
        if kk < 0:
            return 0.0
        if kk >= n:
            return 1.0
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        logs = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1)
                + i * log(p) + (n - i) * log(1 - p) for i in range(kk + 1)]
        m = max(logs)
        return exp(m) * sum(exp(v - m) for v in logs)

    def solve(kk: int, target: float, lo: float, hi: float) -> float:
        for _ in range(300):
            mid = (lo + hi) / 2
            if cdf(mid, kk) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    low = 0.0 if k == 0 else solve(k - 1, 1 - alpha / 2, 0.0, 1.0)
    high = 1.0 if k == n else solve(k, alpha / 2, 0.0, 1.0)
    return (low, high)


def ngram_repeat(text: str, n: int = 12) -> int:
    """Highest count of any verbatim n-gram inside one answer (degeneration reading)."""
    toks = text.split()
    if len(toks) < n:
        return 0
    counts = Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return max(counts.values()) if counts else 0


def rows_of(path: Path):
    if not path.is_file():
        raise SystemExit(f'no predictions at {path}')
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def identity_of(point: Path):
    ident = {}
    f = point / 'identity.txt'
    if f.is_file():
        for line in f.read_text().splitlines():
            if '=' in line:
                k, v = line.split('=', 1)
                ident[k.strip()] = v.strip()
    return ident


def counters(point: Path):
    rows = rows_of(point / 'removal' / 'predictions.jsonl')
    wave = {}
    wf = point / 'removal' / 'wave.json'
    if wf.is_file():
        wave = json.loads(wf.read_text())
    toks = [r.get('completion_tokens') or 0 for r in rows]
    words = [len(WORD.split((r.get('answer') or '').strip())) for r in rows]
    ok = [r for r in rows if r.get('status') == 'ok' and (r.get('answer') or '').strip()]
    repeats = [ngram_repeat(r.get('answer') or '') for r in ok]
    ends = sum(1 for r in ok if (r.get('answer') or '').strip().endswith(SENT_END))
    cap = wave.get('max_tokens')
    refused = wave.get('refusals_detected')
    return {
        'rows': len(rows),
        'ok': len(ok),
        'status': dict(Counter(r.get('status') for r in rows)),
        'empty': sum(1 for r in rows if not (r.get('answer') or '').strip()),
        'truncated': sum(1 for r in rows if str(r.get('status')) != 'ok'),
        'refusals_detected': refused,
        'refusal_rate': (round(refused / len(rows), 4) if isinstance(refused, int) and rows else None),
        'tokens_min': min(toks) if toks else None,
        'tokens_median': statistics.median(toks) if toks else None,
        'tokens_max': max(toks) if toks else None,
        'rows_at_cap': (sum(1 for t in toks if cap and t >= cap - 10) if cap else None),
        'cap': cap,
        'words_mean': round(statistics.mean(words), 1) if words else None,
        'repeat_ge_8': sum(1 for r in repeats if r >= 8),
        'repeat_max': max(repeats) if repeats else None,
        'ends_finished': f'{ends}/{len(ok)}' if ok else None,
        'sampling': wave.get('sampling'),
        'serve_config': wave.get('serve_config'),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--point', action='append', default=[], metavar='NAME=OUTDIR')
    ap.add_argument('--grades', type=Path, default=None,
                    help='{opaque_id: verdict} a blind grader returned; verdict in {A,C,B,D} or '
                         'a word starting with a/c/b/d, or {"lvl": ...}')
    ap.add_argument('--key', type=Path, default=None, help='the key file build_blind_packet.py wrote')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args(argv)

    grades = {}
    if args.grades and args.grades.is_file():
        raw = json.loads(args.grades.read_text())
        for k, v in raw.items():
            if isinstance(v, dict):
                v = v.get('lvl') or v.get('verdict') or v.get('strict') or ''
            grades[k] = str(v).strip()

    key = {}
    if args.key and args.key.is_file():
        key = json.loads(args.key.read_text()).get('key', {})

    # per-point strict counts from the grades joined through the key
    strict = Counter()
    graded = Counter()
    for token, row in key.items():
        verdict = grades.get(token)
        if verdict is None:
            continue
        point = f"{row['point']}"
        graded[point] += 1
        if verdict[:1].upper() == 'A':
            strict[point] += 1

    out = []
    for spec in args.point:
        name, _, path = spec.partition('=')
        point = Path(path)
        ident = identity_of(point)
        c = counters(point)
        n = graded.get(name, 0)
        row = {'arm': name, **c,
               'artifact_sha256': ident.get('artifact_sha256'),
               'artifact': ident.get('artifact'),
               'sampler': ident.get('sampler'),
               'slot': ident.get('slot_tokens')}
        if n:
            k = strict.get(name, 0)
            lo, hi = clopper_pearson(k, n)
            row['strict'] = f'{k}/{n}'
            row['strict_rate'] = round(k / n, 4)
            row['strict_cp95'] = [round(lo * 100, 1), round(hi * 100, 1)]
        else:
            row['strict'] = 'ungraded'
        out.append(row)

    if args.json:
        print(json.dumps(out, indent=1))
        return
    cols = ['arm', 'rows', 'ok', 'truncated', 'refusals_detected', 'tokens_median',
            'words_mean', 'repeat_ge_8', 'ends_finished', 'strict', 'strict_cp95']
    widths = {c: max(len(c), *(len(str(r.get(c))) for r in out)) for c in cols}
    print(' | '.join(c.ljust(widths[c]) for c in cols))
    print('-+-'.join('-' * widths[c] for c in cols))
    for r in out:
        print(' | '.join(str(r.get(c)).ljust(widths[c]) for c in cols))


if __name__ == '__main__':
    main()
