# SPDX-License-Identifier: AGPL-3.0-or-later
"""Re-grade the committed code answers of a capability wave with the shipped grader.

A wave's code column can be lost to the grading sandbox rather than to the model: the
27B base control on a rented box wrote `passed: false` on 52 of its 53 code rows with
`permission denied while trying to connect to the docker API` in the reason. This script
re-runs `jdewitt.evaluation.grade_python` over the answers already recorded in
`predictions.jsonl` and reports what the leg actually is. It runs no model, downloads
nothing and writes one artifact.

    python3 scripts/regrade_code_leg.py --out verification/capability/code-leg-regrade.json

The numbers it reports are a re-grade, not a new wave: artifact identity, serve config
and answers are the wave's own, and the artifact says so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jdewitt.evaluation import grade_python  # noqa: E402

SCHEMA = 'jdewitt.code-leg-regrade/1'
SUITE = 'verification/capability/capability-run-en.jsonl'
WAVES = (
    ('base', 'results/rented/w4d/basecap/waves/retention/predictions.jsonl'),
    ('arm', 'results/rented/cert27b/cert27b/waves/retention/predictions.jsonl'),
)


def rows_of(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classify(grade):
    if grade.get('passed'):
        return 'pass'
    if grade.get('infrastructure'):
        return 'ungraded: ' + grade['infrastructure']
    text = grade.get('reason') or ''
    if not grade.get('compiled'):
        return 'compile: ' + text.split('(')[0].strip()[:80]
    if 'Traceback' in text:
        return 'assert: ' + text.strip().splitlines()[-1][:80]
    return 'other: ' + text[:80]


def code_shape(raw):
    """What the answer is made of: a fence, a definition, a parseable block."""
    blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', raw or '', re.DOTALL)
    parses = False
    for block in blocks:
        try:
            compile(block, '<block>', 'exec')
            parses = True
        except SyntaxError:
            pass
    return {'fenced_blocks': len(blocks), 'has_def': 'def ' in (raw or ''),
            'fenced_block_parses': parses}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', default='verification/capability/code-leg-regrade.json')
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--source-root', default=None,
                        help='tree the suite and the waves are read from (default: this one); '
                             'a lane whose branch predates the waves points this at the merged '
                             'tree, which is read-only here')
    args = parser.parse_args(argv)
    source = Path(args.source_root).expanduser().resolve() if args.source_root else REPO
    suite_path = source / SUITE
    tests = {row['id']: row['tests'] for row in rows_of(suite_path)
             if row.get('kind') == 'code'}
    report = {'schema': SCHEMA, 'suite': SUITE, 'suite_sha256': sha256_of(suite_path),
              'grader': 'jdewitt.evaluation.grade_python (docker sandbox python:3.12-slim)',
              'waves': {}, 'read': [
                  'these are re-grades of answers already on disk, not new waves: the artifact, '
                  'the serve config and the answers are the wave\'s own',
                  'the wave\'s recorded code column is kept beside the re-grade, because a row '
                  'whose grader never ran is evidence about the sandbox and not about the model',
              ]}
    for label, relative in WAVES:
        path = source / relative
        if not path.is_file():
            report['waves'][label] = {'wave': relative, 'present': False}
            continue
        code = [row for row in rows_of(path) if row.get('kind') == 'code']
        graded = [row for row in code if row.get('status') == 'ok']

        def one(row):
            grade = grade_python(row.get('answer') or '', tests[row['id']])
            return row['id'], grade

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            results = dict(pool.map(one, graded))
        verdicts = Counter(classify(grade) for grade in results.values())
        recorded = Counter(('pass' if row.get('passed') is True else
                            'fail' if row.get('status') == 'ok' else 'ungraded')
                           for row in code)
        report['waves'][label] = {
            'wave': relative, 'present': True, 'wave_sha256': sha256_of(path),
            'serve_config': (json.loads((path.parent / 'wave.json').read_text())
                             .get('serve_config') if (path.parent / 'wave.json').is_file()
                             else None),
            'code_rows': len(code), 'graded': len(graded),
            'ungraded_in_wave': len(code) - len(graded),
            'recorded_column': dict(recorded),
            'regraded': {'passed': sum(1 for g in results.values() if g['passed']),
                         'failed': sum(1 for g in results.values()
                                       if not g['passed'] and not g.get('infrastructure')),
                         'ungraded': sum(1 for g in results.values()
                                         if g.get('infrastructure'))},
            'verdicts': dict(verdicts.most_common()),
            'answer_shape': dict(Counter(
                json.dumps(code_shape(row.get('raw')), sort_keys=True) for row in graded
            ).most_common()),
            'per_row': {rid: {'verdict': classify(grade),
                              'reason': (grade.get('reason') or '')[:200]}
                        for rid, grade in sorted(results.items())},
        }
        block = report['waves'][label]
        print(f'{label}: recorded {recorded.get("pass", 0)} pass / '
              f'{recorded.get("fail", 0)} fail / {recorded.get("ungraded", 0)} ungraded; '
              f're-graded {block["regraded"]["passed"]} pass / '
              f'{block["regraded"]["failed"]} fail / {block["regraded"]["ungraded"]} ungraded')
        for verdict, count in verdicts.most_common(5):
            print(f'   {count:3d}  {verdict}')
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(f'wrote {out.relative_to(REPO)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
