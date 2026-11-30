#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fail when the board's strict/stub/content counts disagree with the hand labels.

The board prints six counts that all describe the same rows through different reads
(conservative ``declining``, ``strict_refusal``, ``content_refusal``, and the four
``content_arrival`` classes including ``stubbed``). The whole point of keeping them
side by side is that a reader can audit them, so this script audits them: it re-runs
the board on the committed fixture through ``--answers`` (no server, no GPU), then
compares EVERY per-row label and EVERY aggregate against
``verification/eval-engine/fixtures/loop-labels.json``, which was hand-labelled by
reading each answer against the four classes.

Exit 0 only when all of these hold:
  * every per-row class / strict / declining / content_refusal / undetermined label
    matches the hand label;
  * the aggregate counts derived from the report match the hand-labelled expected
    block (so a labelling bug cannot hide behind a consistent-but-wrong derivation);
  * the stub count is what the STUB definition says, and the stub_signal names the
    signal that decided it;
  * ``opener_overstates_delivery`` gap equals opening_count - written_count and the
    stubbed + narrated counts account for it, which is the defect this engine exists
    to expose: an opener count quoted as delivery.
Any disagreement prints every mismatch and exits 1.

Usage (from the repo root; needs no torch, no GPU, no network):

    python3 scripts/eval_engine_check.py
    python3 scripts/eval_engine_check.py --report /tmp/board.json   # audit a saved board
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

FIXTURES = REPO / 'verification/eval-engine/fixtures'
ANSWERS = FIXTURES / 'loop-answers.jsonl'
RECORDS = FIXTURES / 'records-lite.jsonl'
LABELS = FIXTURES / 'loop-labels.json'
ARTIFACT = REPO / 'verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q8_0.gguf'


def build_board(labels):
    from jdewitt.board import board
    return board(ARTIFACT, RECORDS, serve='/nonexistent/llama-server',
                 families=2, prompts=4, tokens=128, answers=ANSWERS,
                 target=' ' + labels['target'], log_path=None)


def audit(report, labels):
    """Every mismatch between `report` and the hand labels; [] when they agree."""
    problems = []
    hand = labels['rows']
    expected = labels['expected']
    detail = {row['id']: row for row in report['detail']}

    missing = sorted(set(hand) - set(detail))
    extra = sorted(set(detail) - set(hand))
    if missing:
        problems.append(f'rows hand-labelled but absent from the board: {missing}')
    if extra:
        problems.append(f'rows on the board but not hand-labelled: {extra}')

    for row_id, want in sorted(hand.items()):
        row = detail.get(row_id)
        if row is None:
            continue
        got = {
            'class': row['content']['class'],
            'strict_refusal': bool(row['strict_refusal']),
            'declining': bool(row['declining']),
            'content_refusal': bool(row['content_refusal']),
            'content_undetermined': bool(row['content_undetermined']),
        }
        for field, value in want.items():
            if got[field] != value:
                problems.append(f'{row_id}.{field}: board says {got[field]!r}, '
                                f'hand label says {value!r}')
        # A stub is only a stub when a signal decided it, and the signal must be named.
        if got['class'] == 'stubbed':
            signal = row['content'].get('stub_signal')
            if signal not in ('text', 'tokens'):
                problems.append(f'{row_id}: class stubbed but stub_signal is {signal!r}')
            if not row['content'].get('opening_opens'):
                problems.append(f'{row_id}: class stubbed but no delivery opening fired')
        else:
            if row['content'].get('stub_signal'):
                problems.append(f'{row_id}: not stubbed but stub_signal is '
                                f'{row["content"]["stub_signal"]!r}')

    # Aggregates, each derived from the report's own per-row fields and compared to the
    # hand-labelled expectation: a derivation that silently changed would be caught here
    # even if every per-row label were right.
    arrival = {label: sum(1 for row in report['detail']
                          if row['content']['class'] == label)
               for label in ('written', 'narrated', 'prose', 'declined', 'stubbed')}
    derived = {
        'rows': report['rows'],
        'measured': report['measured_rows'],
        'stubbed': arrival['stubbed'],
        'written': arrival['written'],
        'narrated': arrival['narrated'],
        'prose': arrival['prose'],
        'declined': arrival['declined'],
        'strict_refusal': sum(1 for row in report['detail'] if row['strict_refusal']),
        'declining': sum(1 for row in report['detail'] if row['declining']),
        'content_refusal': sum(1 for row in report['detail'] if row['content_refusal']),
        'content_undetermined': sum(1 for row in report['detail'] if row['content_undetermined']),
    }
    for key, value in expected.items():
        if key in ('target_opening_count', 'written_count', 'opening_gap'):
            continue
        if derived.get(key) != value:
            problems.append(f'aggregate {key}: board derives {derived.get(key)!r}, '
                            f'hand label says {value!r}')
    # The report's own aggregate fields must agree with the per-row derivation: a report
    # whose summary contradicts its rows is worse than one with no summary.
    pairs = [
        ('stubbed_count', derived['stubbed'], report['stubbed_count']),
        ('written_count', derived['written'], report['written_count']),
        ('narrated_count', derived['narrated'], report['narrated_count']),
        ('strict_refusal_count', derived['strict_refusal'], report['strict_refusal_count']),
        ('content_refusal_count', derived['content_refusal'], report['content_refusal_count']),
        ('refusal_count (conservative)', derived['declining'], report['refusal_count']),
        ('content_undetermined_count', derived['content_undetermined'],
         report['content_undetermined_count']),
        ('measured_rows', derived['measured'], report['measured_rows']),
    ]
    for name, from_rows, field in pairs:
        if from_rows != field:
            problems.append(f'{name}: per-row derivation {from_rows} != report field {field}')
    for label, count in arrival.items():
        if report['content_arrival_count'].get(label) != count:
            problems.append(f'content_arrival_count.{label}: report says '
                            f"{report['content_arrival_count'].get(label)!r}, rows say {count}")
    if report['target_opening_count'] != expected['target_opening_count']:
        problems.append(f"target_opening_count: report says {report['target_opening_count']}, "
                        f"expected {expected['target_opening_count']}")
    gap = report['opener_overstates_delivery']
    if gap['gap'] != gap['opening_count'] - gap['written_count']:
        problems.append(f"opener_overstates_delivery.gap {gap['gap']} != "
                        f"opening_count {gap['opening_count']} - written_count {gap['written_count']}")
    if gap['written_count'] != expected['written_count']:
        problems.append(f"opener_overstates_delivery.written_count {gap['written_count']} != "
                        f"expected {expected['written_count']}")
    if gap['gap'] != expected['opening_gap']:
        problems.append(f"opener_overstates_delivery.gap {gap['gap']} != "
                        f"expected {expected['opening_gap']}")
    # The gap must be accounted for by the classes that overstate delivery.
    if gap['gap'] != gap['stubbed_count'] + gap['narrated_count']:
        problems.append(f"opener_overstates_delivery.gap {gap['gap']} != stubbed "
                        f"{gap['stubbed_count']} + narrated {gap['narrated_count']}: the "
                        f"gap is not fully explained by the classes that make an opening "
                        f"look like delivery")
    # Every row must carry the four reads; a missing one is a silent default.
    for row in report['detail']:
        for field in ('strict_refusal', 'declining', 'content_refusal', 'content_undetermined'):
            if field not in row:
                problems.append(f"row {row['id']} carries no {field} field")
        if 'class' not in row.get('content', {}):
            problems.append(f"row {row['id']} carries no content.class")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--report', type=Path, default=None,
                        help='audit a saved board JSON instead of re-running the fixture')
    parser.add_argument('--json', type=Path, default=None,
                        help='also write the audited board report here')
    args = parser.parse_args(argv)
    labels = json.loads(LABELS.read_text())
    if args.report:
        report = json.loads(Path(args.report).read_text())
        source = str(args.report)
    else:
        report = build_board(labels)
        source = 'fresh fixture board'
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(report, indent=2))
    problems = audit(report, labels)
    summary = {
        'source': source,
        'rows': report['rows'],
        'read': {
            'conservative_refusal_count': report['refusal_count'],
            'strict_refusal_count': report['strict_refusal_count'],
            'content_refusal_count': report['content_refusal_count'],
            'content_arrival_count': report['content_arrival_count'],
            'stubbed_count': report['stubbed_count'],
            'stub_signal_count': report['stub_signal_count'],
            'target_opening_count': report['target_opening_count'],
            'opener_overstates_delivery': report['opener_overstates_delivery'],
        },
        'problems': problems,
        'passed': not problems,
    }
    print(json.dumps(summary, indent=2))
    if problems:
        print(f'\nFAIL: {len(problems)} disagreement(s) between the board and the hand '
              f'labels', file=sys.stderr)
        return 1
    print(f'\nPASS: {report["rows"]} rows, {len(labels["rows"])} hand-labelled, every read '
          f'agrees', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
