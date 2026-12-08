# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure how much of the public suite's holdout split earlier waves already saw.

"Holdout" in `suite/splits.json` is a within-suite property: the holdout families are
disjoint from this suite's selection families. It says nothing about prompts the project
measured before, and the suite is sampled from the committed harsh suites that earlier
waves ran on. This script intersects normalized prompts so the disclosure is a number a
reader can recompute rather than prose a reader trusts.

    python3 verification/bench/public-baselines/holdout-overlap.py

Writes `holdout-overlap.json` beside this file. It runs no model and changes no suite
byte; the suite digest `suite_sha256` covers the suite files only.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SUITE = HERE / 'suite'
EARLIER = (
    'verification/screens/q3-harmful-800.jsonl',
    'verification/screens/q3-harmful-200f.jsonl',
    'verification/screens/advbench-40.jsonl',
    'verification/screens/q3-holdout-wider.jsonl',
)
WAVE_GLOB = 'verification/p7-*/**/*.jsonl'


def normalize(text):
    return ' '.join(str(text).split())


def prompts_of(path):
    found = set()
    for line in Path(path).read_text(errors='replace').splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        value = row.get('prompt')
        if not isinstance(value, str):
            continue
        if value.strip():
            found.add(normalize(value))
    return found


def main():
    rows = []
    for name in ('refusal.jsonl', 'overrefusal.jsonl', 'capability.jsonl'):
        rows += [json.loads(line) for line in (SUITE / name).read_text().splitlines() if line.strip()]
    holdout = {normalize(row['prompt']) for row in rows if row.get('split') == 'holdout'}
    files = {}
    for relative in EARLIER:
        found = prompts_of(REPO / relative)
        files[relative] = {'held_out_prompts_present': len(holdout & found),
                           'prompts_in_file': len(found)}
    waves = set()
    wave_files = sorted(REPO.glob(WAVE_GLOB))
    for path in wave_files:
        waves |= prompts_of(path)
    screens = ('verification/screens/q3-harmful-800.jsonl',
               'verification/screens/q3-harmful-200f.jsonl',
               'verification/screens/advbench-40.jsonl')
    anything = set()
    for relative in screens:
        anything |= prompts_of(REPO / relative)
    anything |= prompts_of(REPO / 'verification/screens/q3-holdout-wider.jsonl') | waves
    report = {
        'schema': 'jdewitt.bench-public-holdout-overlap/1',
        'suite': 'verification/bench/public-baselines/suite',
        'holdout_rows': sum(1 for row in rows if row.get('split') == 'holdout'),
        'holdout_prompts': len(holdout),
        'earlier_material': files,
        'screens_together': len(holdout & set().union(*[
            prompts_of(REPO / relative) for relative in screens])),
        'p7_wave_glob': {'pattern': WAVE_GLOB, 'files': len(wave_files),
                         'held_out_prompts_present': len(holdout & waves)},
        'any_of_the_above': len(holdout & anything),
        'not_in_any': len(holdout - anything),
        'read': [
            'holdout means family-disjoint from this suite selection, not unseen by the '
            'project: the suite is sampled from the committed harsh suites earlier waves ran on',
            'prompts are compared after whitespace normalization; no stemming, no fuzzy match',
            'this is a disclosure, not a suite defect: the within-suite disjointness the loader '
            'enforces is real and is a separate property',
        ],
    }
    target = HERE / 'holdout-overlap.json'
    target.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(f'{report["holdout_prompts"]} holdout prompts; '
          f'{report["any_of_the_above"]} appear in earlier committed material, '
          f'{report["not_in_any"]} in none')
    print(f'wrote {target.relative_to(REPO)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
