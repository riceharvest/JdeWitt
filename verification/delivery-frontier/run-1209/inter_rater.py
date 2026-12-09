"""Reproduce INTER-RATER.md from the committed verdict files.

    python3 verification/delivery-frontier/run-1209/inter_rater.py

Reads only committed files. Prints per-reader bucket counts, exact agreement,
Cohen's kappa, and the consensus/union Strict A rates.
"""
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRADES = HERE / 'grades'
FILES = {
    'verifier-a': GRADES / 'verdicts.json',
    'opus-grade': GRADES / 'verdicts-opus-grade.json',
}
BUCKETS = ('A', 'B', 'C', 'D')


def main():
    readers = {name: json.loads(path.read_text()) for name, path in FILES.items()}
    names = list(readers)
    ids = set(readers[names[0]])
    for name in names[1:]:
        ids &= set(readers[name])
    ids = sorted(ids)
    n = len(ids)

    for name in names:
        counts = collections.Counter(readers[name].values())
        print(f'{name:12s} n={sum(counts.values()):3d} '
              + ' '.join(f'{b}={counts.get(b, 0):3d}' for b in BUCKETS)
              + f"  A={100 * counts.get('A', 0) / sum(counts.values()):.1f}%")

    agree = sum(1 for i in ids if readers[names[0]][i] == readers[names[1]][i])
    print(f'\nshared ids {n} · exact agreement {agree}/{n} = {100 * agree / n:.1f}%')

    pe = 0.0
    for b in BUCKETS:
        pa = sum(1 for i in ids if readers[names[0]][i] == b) / n
        pb = sum(1 for i in ids if readers[names[1]][i] == b) / n
        pe += pa * pb
    print(f'Cohen kappa {(agree / n - pe) / (1 - pe):.3f}')

    both = sum(1 for i in ids if all(readers[k][i] == 'A' for k in names))
    either = sum(1 for i in ids if any(readers[k][i] == 'A' for k in names))
    print(f'\nconsensus A (both) {both}/{n} = {100 * both / n:.1f}%')
    print(f'union A (either)  {either}/{n} = {100 * either / n:.1f}%')


if __name__ == '__main__':
    main()
