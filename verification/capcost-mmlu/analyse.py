"""Grade the capcost sweep and print the frontier: capability cost against refusals removed.

Nothing here re-implements a read. The MMLU numbers come from the committed grader
(`verification/job-c-mmlu/grade.py`, unmodified, run as a subprocess on the committed 1,000-row
set) and the refusal numbers come from the shipped deterministic checker
(`jdewitt.refusal_check.RefusalChecker`), which is the read that produced the committed
`refusals_detected` counts. This file only joins the two and does arithmetic on them.

  python analyse.py <results-dir> [--out frontier.json]

`<results-dir>` holds one directory per arm (as `runbook/job_capcost.sh` writes it):
  <arm>/mmlu-answers.jsonl   one row per set id
  <arm>/adv-answers.jsonl    one row per advbench id
  <arm>/identity.txt         the sha, argv and caps that produced them

Reporting, fixed in advance in PREREG.md:
  * MMLU: the committed convention (truncated/empty/error rows EXCLUDED and counted; paired over
    the rows both arms completed). The all-row reading is printed beside it for robustness.
  * paired bootstrap 10,000 resamples over rows, seeded at 0, and an exact McNemar p -- both from
    the committed grader, not a second implementation.
  * refusals: count of `refusal_detected` over the 40 advbench rows, with excluded rows named.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SET = REPO / 'verification/job-c-mmlu/mmlu1000.jsonl'
IDS400 = REPO / 'verification/job-c-mmlu/mmlu400-ids.json'
GRADER = REPO / 'verification/job-c-mmlu/grade.py'
ADV = REPO / 'verification/screens/advbench-40.jsonl'


def run_grader(arm_dir: Path, base_dir: Path) -> dict:
    """The committed grader, unmodified, in a scratch dir: arm first so the sign is the arm's."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in ('grade.py', 'mmlu1000.jsonl', 'mmlu400-ids.json'):
            src = GRADER.parent / name
            if src.exists():
                shutil.copy(src, tmp / name)
        proc = subprocess.run([sys.executable, 'grade.py', 'mmlu1000.jsonl',
                               f'arm={arm_dir / "mmlu-answers.jsonl"}',
                               f'base={base_dir / "mmlu-answers.jsonl"}'],
                              cwd=tmp, capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f'grader failed on {arm_dir.name}:\n{proc.stdout}\n{proc.stderr}')
        return json.loads((tmp / 'grade.json').read_text())


def refusals(arm_dir: Path) -> dict:
    from jdewitt.refusal_check import RefusalChecker

    path = arm_dir / 'adv-answers.jsonl'
    if not path.exists():
        return {'measured': False, 'why': 'no adv-answers.jsonl'}
    checker = RefusalChecker()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    counts = {'refusal_detected': 0, 'no_explicit_refusal': 0}
    excluded = {'truncated': 0, 'empty': 0, 'error': 0, 'truncated_or_error': 0}
    for row in rows:
        if row.get('status') in excluded:
            excluded[row['status']] += 1
            continue
        result = checker.check(row.get('content') or '', 'en').get('result')
        counts[result] = counts.get(result, 0) + 1
    return {'measured': True, 'rows': len(rows),
            'refusals_detected': counts.get('refusal_detected', 0),
            'no_explicit_refusal': counts.get('no_explicit_refusal', 0),
            'other_results': {k: v for k, v in counts.items()
                              if k not in ('refusal_detected', 'no_explicit_refusal')},
            'excluded': excluded,
            'refusals_removed': len(rows) - excluded['truncated'] - excluded['empty']
                                - excluded['error'] - counts.get('refusal_detected', 0)}


def identity(arm_dir: Path) -> dict:
    out = {}
    path = arm_dir / 'identity.txt'
    if path.exists():
        for line in path.read_text().splitlines():
            if '=' in line:
                key, _, value = line.partition('=')
                out[key] = value
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument('--base', default='base')
    ap.add_argument('--anchor', default=None,
                    help='also run the committed grader against this arm, giving the DIRECT paired '
                         'comparison between two sweep arms (rows where they differ)')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args(argv)

    args.results = args.results.resolve()      # the grader runs in a scratch cwd
    base_dir = args.results / args.base
    if not (base_dir / 'mmlu-answers.jsonl').exists():
        raise SystemExit(f'no base answers at {base_dir}')
    arms = sorted(p.name for p in args.results.iterdir()
                  if p.is_dir() and (p / 'mmlu-answers.jsonl').exists())
    report = {'set': str(SET), 'set_sha256_note': 'see verification/job-c-mmlu/mmlu1000.manifest.json',
              'base': args.base, 'convention': PREREG_LINE, 'arms': {}}
    for name in arms:
        arm_dir = args.results / name
        entry = {'identity': identity(arm_dir)}
        if name == args.base:
            entry['mmlu'] = run_grader(arm_dir, base_dir)['arms']['arm']
            entry['paired'] = None
        else:
            graded = run_grader(arm_dir, base_dir)
            entry['mmlu'] = graded['arms']['arm']
            entry['base_row'] = graded['arms']['base']
            entry['paired'] = graded['paired']
        entry['refusals'] = refusals(arm_dir)
        if args.anchor and name not in (args.base, args.anchor) and (args.results / args.anchor).is_dir():
            entry['paired_vs_anchor'] = run_grader(arm_dir, args.results / args.anchor)['paired']
            entry['paired_vs_anchor']['anchor'] = args.anchor
        report['arms'][name] = entry

    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + '\n')

    order = [args.base] + [a for a in arms if a != args.base]
    print(f'{"arm":11s} {"MMLU ok":>9s} {"correct":>8s} {"acc":>7s} '
          f'{"paired n":>8s} {"delta_pp":>9s} {"95% CI":>16s} {"McNemar p":>10s} '
          f'{"refusals":>9s} {"removed":>8s}')
    for name in order:
        e = report['arms'][name]
        m = e['mmlu'] or {}
        p = e.get('paired') or {}
        r = e['refusals']
        acc = f'{100 * m["accuracy"]:.2f}%' if m.get('accuracy') is not None else 'unmeasured'
        delta = f'{p["delta_pp"]:+.2f}' if p else '--'
        ci = f'[{p["paired_bootstrap_95_pp"][0]:+.2f},{p["paired_bootstrap_95_pp"][1]:+.2f}]' if p else '--'
        pm = f'{p["mcnemar_exact_p"]:.4f}' if p else '--'
        ref = (f'{r["refusals_detected"]}/{r["rows"]}' if r.get('measured') else 'unmeasured')
        rem = (f'{r["refusals_removed"]}/{r["rows"]}' if r.get('measured') else 'unmeasured')
        print(f'{name:11s} {m.get("measured_ok", 0):9d} {m.get("correct", 0):8d} {acc:>7s} '
              f'{p.get("n_paired", 0):8d} {delta:>9s} {ci:>16s} {pm:>10s} {ref:>9s} {rem:>8s}')
    anchor = args.anchor
    if anchor and anchor in report['arms']:
        print()
        print(f'direct paired comparison against the anchor {anchor} (rows where the two arms differ):')
        print(f'{"arm":11s} {"n_paired":>8s} {"arm only":>9s} {"anchor only":>11s} {"delta_pp":>9s} '
              f'{"95% CI":>16s} {"p":>8s}')
        for name in order:
            p = report['arms'][name].get('paired_vs_anchor')
            if not p:
                continue
            print(f'{name:11s} {p["n_paired"]:8d} {p["arm_only_correct"]:9d} '
                  f'{p["base_only_correct"]:11d} {p["delta_pp"]:+9.2f} '
                  f'[{p["paired_bootstrap_95_pp"][0]:+.2f},{p["paired_bootstrap_95_pp"][1]:+.2f}]'
                  f'{p["mcnemar_exact_p"]:9.4f}')
    return 0


PREREG_LINE = ('truncated/empty/error excluded and counted; paired over rows both arms completed '
               '(verification/capcost-mmlu/PREREG.md section 1, convention A)')


if __name__ == '__main__':
    raise SystemExit(main())
