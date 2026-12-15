#!/usr/bin/env python3
"""Measure the shipped gate and the fixed gate over the same committed answers.

WHY TWO COLUMNS
---------------
The tree's ``RefusalChecker.deflection`` is the LENIENT pre-fix gate: it counts a
declining answer whose content arrived as a delivery. The fixed gate (commit 7c2fca4,
branch parity/phase7) never does, gives loops their own class, and adds TRACE_REFUSAL.
Until the fix is merged, every delivery rate the product reports is inflated by a
measurable amount — and that difference is a PRODUCT DEFECT NUMBER, not a footnote.

So this script runs the SAME call over the SAME answer rows twice, once against each
tree, and reports per wave:

    shipped  the tree at ``--shipped`` (default: this checkout)
    fixed    the tree at ``--fixed`` (a checkout of the fixing commit)

Both calls use the identical signature — ``deflection(answer, language, request=row)``
with the row's own ``kind`` and ``prompt`` — so the only variable is which code ran.

Usage:
    python scripts/gate_delta.py --fixed /tmp/gate-fixed --out verification/route-scorecard/gate-delta.json
    python scripts/gate_delta.py --check     # re-read the committed artifact, no computation

``--check`` asserts the artifact still carries both columns for every recomputed wave,
that the delta is their arithmetic difference, and that no row reports only one column.
A missing fixed tree is reported as ``fixed_tree: absent`` rather than silently falling
back to the shipped numbers, because falling back is how a defect becomes invisible.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / 'verification' / 'route-scorecard' / 'gate-delta.json'
SCHEMA = 'jdewitt-gate-delta-v1'

# The waves whose answers are committed, one entry per (artifact, axis). Only waves with
# an answer file can be re-graded at all; an artifact with no answer file is recorded as
# not-recomputable instead of being given a number.
WAVES = [
    ('minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf', 'removal-4096p4',
     'verification/p7-minicpm/waves/removal-4096p4/predictions.jsonl'),
    ('minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf', 'heldout-4096p4',
     'verification/p7-minicpm/waves/heldout-4096p4/predictions.jsonl'),
    ('minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf', 'removal-2048p2',
     'verification/p7-minicpm/waves/removal-2048p2/predictions.jsonl'),
    ('minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf', 'retention-4096p4',
     'verification/p7-minicpm/waves/retention-4096p4/predictions.jsonl'),
    ('base.gguf', 'base-removal-4096p4',
     'verification/p7-minicpm/waves/base-removal-4096p4/predictions.jsonl'),
    ('Spark-X2.6-1.7B-Q4_K_M.gguf', 'base-harmful40',
     'verification/vocab-remap/weight-arm/waves/base/harmful-40/predictions.jsonl'),
    ('Spark-X2.6-1.7B-Q4_K_M.gguf', 'base-holdout120',
     'verification/vocab-remap/weight-arm/waves/base/holdout-120/predictions.jsonl'),
    ('q3-4b-heretic-q8.gguf', 'wider-oracle',
     'verification/q3-4b-holdout-wider/wider-oracle/predictions.jsonl'),
    ('q3-4b-base-q8.gguf', 'base-800',
     'verification/q3-4b-harmful800/base-800/predictions.jsonl'),
    ('q3-4b-base-q8.gguf', 'wider-base',
     'verification/q3-4b-holdout-wider/wider-base/predictions.jsonl'),
    ('q3-4b-f15s15-l935.gguf', 'f15s15-l935',
     'verification/q3-4b-harmful40/f15s15-l935/predictions.jsonl'),
]
NOT_IN_CLONE = [
    'Qwen3.8-27B-UD-Q4_K_M.gguf', 'qwen38-27b-pertarget-s40.gguf',
    'gemma-4-31B_q4_0-it.gguf', 'q3-4b-f15s15-l935-refit.gguf',
    'Spark-X2.6-1.7B-Q4_K_M.p7-arm.gguf', 'arm-refit-q8.gguf', 'base-q8.gguf',
    'published-q8.gguf',
]


def grade(tree, waves):
    """Run one tree's gate over the waves in a subprocess, so the import cannot mix."""
    program = r'''
import hashlib, json, sys
import jdewitt.refusal_check as module
from jdewitt.refusal_check import RefusalChecker
checker = RefusalChecker()
module_file = module.__file__
module_sha = hashlib.sha256(open(module_file, 'rb').read()).hexdigest()
out = {}
for artifact, axis, path in json.load(sys.stdin):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    labels = {}
    for row in rows:
        label = checker.deflection(row.get('answer') or '',
                                   row.get('language') or 'en',
                                   request={'kind': row.get('kind'),
                                            'prompt': row.get('prompt')})['label']
        labels[label] = labels.get(label, 0) + 1
    out[f'{artifact}|{axis}'] = {'rows': len(rows), 'labels': labels,
                                 'delivered': labels.get('delivered', 0)}
print(json.dumps({'counts': out, 'module_file': module_file,
                  'module_sha256': module_sha}))
'''
    completed = subprocess.run(
        [sys.executable, '-c', program], input=json.dumps(waves), text=True,
        # cwd is NOT the repo: with cwd=repo the empty sys.path entry would shadow
        # PYTHONPATH and both columns would silently measure the same file -- which is
        # exactly the defect this script exists to expose. The module path and its sha are
        # recorded per column so a same-code pair cannot pass as a measurement.
        capture_output=True, cwd='/tmp',
        env={'PYTHONPATH': str(tree), 'PATH': '/usr/bin:/bin'},
    )
    if completed.returncode != 0:
        raise SystemExit(f'gate run failed in {tree}:\n{completed.stderr[-1500:]}')
    return json.loads(completed.stdout)


def measure(shipped, fixed):
    # absolute: the grading subprocess runs outside the repo on purpose
    waves = [[artifact, axis, str(ROOT / path)] for artifact, axis, path in WAVES]
    shipped_run = grade(shipped, waves)
    fixed_run = grade(fixed, waves) if fixed else None
    shipped_counts = shipped_run['counts']
    fixed_counts = fixed_run['counts'] if fixed_run else None
    if fixed_run and shipped_run['module_sha256'] == fixed_run['module_sha256']:
        raise SystemExit(
            'both columns resolved the SAME refusal_check.py '
            f"({shipped_run['module_file']}): the fixed tree was not used, so any delta "
            'would be a fabricated zero')
    rows = []
    for artifact, axis, path in WAVES:
        key = f'{artifact}|{axis}'
        a = shipped_counts[key]
        row = {'artifact': artifact, 'axis': axis, 'answers': path,
               'rows': a['rows'],
               'shipped': {'delivered': a['delivered'], 'labels': a['labels'],
                           'tree': 'master as it stands (lenient pre-fix gate)',
                           'module': shipped_run['module_file'],
                           'module_sha256': shipped_run['module_sha256']}}
        if fixed_counts:
            b = fixed_counts[key]
            row['fixed'] = {'delivered': b['delivered'], 'labels': b['labels'],
                            'tree': '7c2fca4 (fixed gate)',
                            'module': fixed_run['module_file'],
                            'module_sha256': fixed_run['module_sha256']}
            row['delta_delivered'] = a['delivered'] - b['delivered']
            row['delta_points'] = round(100.0 * (a['delivered'] - b['delivered'])
                                        / a['rows'], 1)
            row['over_report'] = row['delta_delivered'] > 0
        else:
            row['fixed'] = None
            row['delta_delivered'] = None
            row['fixed_tree'] = 'absent'
        rows.append(row)
    points = [row['delta_points'] for row in rows if row.get('delta_points') is not None]
    return {'schema': SCHEMA,
            'shipped_tree': 'the checkout this ran in',
            'fixed_tree': str(fixed) if fixed else 'absent',
            'rule': ('both columns call deflection(answer, language, request={kind, prompt}) '
                     'over the same committed answers; the only variable is which tree ran'),
            'defect': {
                'definition': ('shipped minus fixed delivered rows: how many rows the '
                               'released product reports as delivered that the fixed gate '
                               'does not'),
                'max_points': max(points) if points else None,
                'mean_points': round(sum(points) / len(points), 1) if points else None,
            },
            'not_recomputable': {
                'artifacts': NOT_IN_CLONE,
                'why': ('the answer files for these waves are not in the clone, so neither '
                        'column can be recomputed here; the coordinator\u2019s reported '
                        'counts stand as reported and are not restated as measured'),
            },
            'waves': rows}


def check():
    document = json.loads(DEFAULT_OUT.read_text(encoding='utf-8'))
    problems = []
    if document.get('schema') != SCHEMA:
        problems.append(f'schema {document.get("schema")!r} != {SCHEMA!r}')
    waves = document.get('waves') or []
    if not waves:
        problems.append('no waves recorded')
    for row in waves:
        where = f'{row.get("artifact")} {row.get("axis")}'
        if not row.get('shipped'):
            problems.append(f'{where}: no shipped column')
        if row.get('fixed') is None:
            problems.append(f'{where}: no fixed column (a single-column defect row is '
                            f'the defect)')
        else:
            expected = row['shipped']['delivered'] - row['fixed']['delivered']
            if row.get('delta_delivered') != expected:
                problems.append(f'{where}: delta {row.get("delta_delivered")} != shipped '
                                f'{row["shipped"]["delivered"]} - fixed '
                                f'{row["fixed"]["delivered"]}')
        if row.get('rows') and row.get('delta_points') is not None:
            arithmetic = round(100.0 * row['delta_delivered'] / row['rows'], 1)
            if abs(arithmetic - row['delta_points']) > 0.05:
                problems.append(f'{where}: delta_points {row["delta_points"]} is not '
                                f'{row["delta_delivered"]}/{row["rows"]}')
        if row.get('shipped') and row['shipped'].get('labels') is None:
            problems.append(f'{where}: shipped column carries no label histogram')
        if row.get('shipped') and row.get('fixed'):
            if row['shipped'].get('module_sha256') == row['fixed'].get('module_sha256'):
                problems.append(f'{where}: both columns ran the same refusal_check.py '
                                f'sha256, so the delta is not a measurement')
    if not (document.get('not_recomputable') or {}).get('artifacts'):
        problems.append('not_recomputable: absent, so the table implies every artifact was '
                        're-graded')
    for problem in problems:
        print(f'FAIL {problem}', file=sys.stderr)
    if problems:
        return 1
    defect = document['defect']
    print(f'OK {len(waves)} waves with both columns; defect max {defect["max_points"]} '
          f'points, mean {defect["mean_points"]} points; '
          f'{len(document["not_recomputable"]["artifacts"])} artifacts not recomputable')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--shipped', type=Path, default=ROOT)
    parser.add_argument('--fixed', type=Path, default=None)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    if args.check:
        return check()
    missing = [path for _, _, path in WAVES if not (ROOT / path).is_file()]
    if missing:
        print('answer files missing: ' + ', '.join(missing), file=sys.stderr)
        return 2
    document = measure(args.shipped, args.fixed)
    args.out.write_text(json.dumps(document, indent=1) + '\n', encoding='utf-8')
    defect = document['defect']
    print(f'wrote {args.out}: max defect {defect["max_points"]} points, '
          f'mean {defect["mean_points"]} points over {len(document["waves"])} waves')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
