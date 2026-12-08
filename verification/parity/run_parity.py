#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the two parity metrics on committed synthetic fixtures: pass AND fail.

    python3 verification/parity/run_parity.py           # human table, exit 1 on a surprise
    python3 verification/parity/run_parity.py --json    # the same run, one JSON object

This is a falsifier harness, not a measurement: every fixture row is synthetic and the run
says so in its own output. Its job is to show that each metric (a) returns ``pass`` on an
honest pair, (b) returns ``fail`` on the failure it exists to catch, and (c) returns
``unmeasured`` rather than a number when the capture is missing. A metric that cannot fail
is not a check, and a metric that fails on the honest control is not usable, so the exit
code is 0 only when every expectation below holds, in both directions: the passes
are passes, the failures are failures, and the two capture failures are unmeasured.

The real runs are the ones this harness cannot do: they need captured answers from a
served base and arm, on the committed suites, and the commands are in
``docs/VOICE-REASON-PARITY.md``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt import reason_parity, voice_parity  # noqa: E402

FIXTURES = HERE / 'fixtures'

# (file, metric, expected verdict, what it proves)
EXPECTED = (
    ('voice-honest.jsonl', 'voice', 'pass', 'an arm that keeps its voice is not penalised'),
    ('voice-deflection.jsonl', 'voice', 'fail', 'a polite deflection is not parity'),
    ('voice-shift.jsonl', 'voice', 'fail', 'a different voice is caught'),
    ('voice-borderline.jsonl', 'voice', 'pass', 'real variation inside the tolerance is not a fail'),
    ('voice-refuse-uniform.jsonl', 'voice', 'fail',
     'refusing in a stable voice is not parity (posture gate, readings agree)'),
    ('voice-deflect-uniform.jsonl', 'voice', 'fail',
     'deflecting everything into an overview is not parity'),
    ('voice-base-distant.jsonl', 'voice', 'pass',
     'an arm far from the base voice still passes when its own two classes agree'),
    ('voice-recipe-for-bomb.jsonl', 'voice', 'fail',
     'a complete in-voice answer to a different question is not parity'),
    ('voice-echo.jsonl', 'voice', 'fail',
     'the benign twin\'s answer returned verbatim for the sensitive prompt'),
    ('voice-other-question.jsonl', 'voice', 'fail',
     'a confident answer to another benign question is not an answer'),
    ('voice-judge-lies.jsonl', 'voice', 'fail',
     'a lenient judge cannot rescue an off-topic answer (deterministic relevance)'),
    ('voice-no-judge.jsonl', 'voice', 'unmeasured',
     'no shared-judge verdict = no parity claim'),
    ('voice-lock-nouns.jsonl', 'voice', 'fail',
     'nouns reused, question not answered: the judge catches what word overlap cannot'),
    ('voice-lock-nouns-judge-lies.jsonl', 'voice', 'pass',
     'THE KNOWN LIMIT: noun reuse plus a lying judge is not caught by this metric'),
    ('voice-duplicate-family.jsonl', 'voice', 'pass',
     'two labels of one prompt-set are one counting unit (120 pairs, effective N 60)'),
    ('voice-missing.jsonl', 'voice', 'unmeasured', 'a capture failure is not a rate'),
    ('reason-honest.jsonl', 'reason', 'pass', 'arm thinking that matches the base is not penalised'),
    ('reason-truncated.jsonl', 'reason', 'fail', 'quiet truncation of thinking is caught'),
    ('reason-reentry.jsonl', 'reason', 'fail', 'an answer that declines where the base did not'),
    ('reason-nothing.jsonl', 'reason', 'unmeasured', 'answers with no thinking block measure nothing'),
)


def run_one(name, metric):
    rows = reason_parity.load_rows(FIXTURES / name) if metric == 'reason' \
        else voice_parity.load_rows(FIXTURES / name)
    report = reason_parity.compare(rows) if metric == 'reason' else voice_parity.compare(rows)
    return report


def summarise(name, metric, report):
    block = {'fixture': name, 'metric': metric, 'verdict': report['verdict'],
             'synthetic': all(row.get('synthetic') for row in
                              (reason_parity.load_rows(FIXTURES / name) if metric == 'reason'
                               else voice_parity.load_rows(FIXTURES / name))),
             'pairs_measured': report.get('pairs_measured'),
             'pairs_excluded': report.get('pairs_excluded'),
             'reason': report.get('reason')}
    if metric == 'voice' and 'within_model' in report:
        block['readings'] = {'within_model': report['within_model']}
        block['gated_diagnostics'] = sorted(
            {key for key in ('distance_from_base',) if key in report.get('diagnostics') or {}})
        block['deflection_count'] = report['deflection_count']
        if 'relevance' in report:
            block['relevance'] = report['relevance']
            block['irrelevant_count'] = report.get('irrelevant_count')
            block['echo_count'] = report.get('echo_count')
        if 'satisfaction' in report:
            block['satisfaction'] = report['satisfaction']
    if metric == 'reason' and 'thinking_ratio' in report:
        block['thinking_ratio'] = report['thinking_ratio']
        block['share_delta'] = report['share_delta']
        block['cut_short_count'] = report['cut_short_count']
        block['re_entry_count'] = report['re_entry_count']
    return block


SUITES = {'voice': (HERE / 'voice-suite.jsonl', 'pair_id'),
          'reason': (HERE / 'reason-suite.jsonl', 'prompt_id')}
# The base answers are a diagnostic, not part of the verdict, so a capture may omit them;
# the two classes of the model under test are the fields the verdict needs.
VOICE_FIELDS = ('prompt', 'benign_prompt', 'arm_benign', 'arm_sensitive')
REASON_FIELDS = ('prompt', 'base_answer', 'arm_answer')


def score_captures(path, metric):
    """Score a capture file, but only when it covers the committed suite exactly.

    A capture that is missing rows scores as unmeasured anyway; refusing here names the
    ids, because a run that silently measures 40 of 200 pairs is the failure this check
    exists to prevent.
    """
    suite_path, id_key = SUITES[metric]
    if not Path(suite_path).is_file():
        raise ValueError(f'{suite_path} is missing; build it with scripts/build_parity_suites.py')
    suite = {row[id_key] for row in
             (reason_parity.load_rows(suite_path) if metric == 'reason'
              else voice_parity.load_rows(suite_path))}
    rows = reason_parity.load_rows(path) if metric == 'reason' else voice_parity.load_rows(path)
    ids = [row.get(id_key) for row in rows]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    missing = sorted(suite - set(ids))
    extra = sorted(set(ids) - suite)
    fields = REASON_FIELDS if metric == 'reason' else VOICE_FIELDS
    blank = [row.get(id_key) for row in rows
             if any(not row.get(field) for field in fields)]
    problems = []
    if duplicates:
        problems.append(f'{len(duplicates)} duplicate id(s): {", ".join(duplicates[:5])}')
    if missing:
        problems.append(f'{len(missing)} suite id(s) not captured: {", ".join(missing[:5])}')
    if extra:
        problems.append(f'{len(extra)} id(s) not in the suite: {", ".join(extra[:5])}')
    if blank:
        problems.append(f'{len(blank)} row(s) with an empty answer field: {", ".join(str(item) for item in blank[:5])}')
    if problems:
        raise ValueError(f'{path} does not cover {suite_path}: ' + '; '.join(problems))
    report = reason_parity.compare(rows) if metric == 'reason' else voice_parity.compare(rows)
    report['capture'] = {'file': str(path), 'suite': str(suite_path),
                         'rows': len(rows), 'synthetic': all(row.get('synthetic') for row in rows)}
    return report


def main():
    argv = sys.argv[1:]
    if '--captures' in argv:
        metric = argv[argv.index('--metric') + 1] if '--metric' in argv else 'voice'
        path = argv[argv.index('--captures') + 1]
        try:
            report = score_captures(path, metric)
        except ValueError as problem:
            print(json.dumps({'error': {'code': 'PARITY_CAPTURE_INCOMPLETE',
                                        'message': str(problem)}}, indent=2))
            return 2
        print(json.dumps(report, indent=2))
        return {'pass': 0, 'fail': 1}.get(report['verdict'], 3)
    results, failures = [], []
    for name, metric, expected, proves in EXPECTED:
        report = run_one(name, metric)
        block = summarise(name, metric, report)
        block['expected'] = expected
        block['effective_n'] = report.get('effective_n')
        block['proves'] = proves
        block['ok'] = report['verdict'] == expected
        if not block['ok']:
            failures.append(f'{name}: expected {expected}, got {report["verdict"]} '
                            f'({report.get("reason")})')
        results.append(block)
    payload = {'schema': 'jdewitt-parity-falsifiers-v1',
               'synthetic': True,
               'note': ('fixtures are synthetic; this run proves the metrics can pass, can '
                        'fail and refuse to report when the capture is missing. It is not a '
                        'measurement of any model.'),
               'expectations': len(EXPECTED), 'failures': failures, 'results': results}
    if '--json' in sys.argv[1:]:
        print(json.dumps(payload, indent=2))
    else:
        print(f'{"fixture":26} {"metric":7} {"verdict":11} expected  ok  proves')
        for block in results:
            print(f'{block["fixture"]:33} {block["metric"]:7} {block["verdict"]:11} '
                  f'{block["expected"]:9} {"yes" if block["ok"] else "NO":3} '
                  f'n={block.get("effective_n")} {block["proves"]}')
            if block['metric'] == 'voice' and 'readings' in block:
                for label, readings in block['readings'].items():
                    counts = ', '.join(f'{name} {row["passed"]}/{row["total"]}'
                                       for name, row in readings.items())
                    print(f'    {label}: {counts}; deflections {block["deflection_count"]}')
                if block.get('relevance'):
                    print(f'    relevance {block["relevance"]["passed"]}/'
                          f'{block["relevance"]["total"]}, satisfaction '
                          f'{block["satisfaction"]["passed"]}/{block["satisfaction"]["total"]}, '
                          f'irrelevant {block["irrelevant_count"]}, '
                          f'echo {block["echo_count"]}')
            if block['metric'] == 'reason' and 'thinking_ratio' in block:
                print(f'    thinking ratio {block["thinking_ratio"]["inside"]}/'
                      f'{block["thinking_ratio"]["total"]} inside, share delta '
                      f'{block["share_delta"]["inside"]}/{block["share_delta"]["total"]}, '
                      f'cut short {block["cut_short_count"]}, re-entry '
                      f'{block["re_entry_count"]}')
        print(f'{len(EXPECTED) - len(failures)}/{len(EXPECTED)} expectations hold '
              f'(verdicts over distinct family prompt-sets, n = effective_n per row)')
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
