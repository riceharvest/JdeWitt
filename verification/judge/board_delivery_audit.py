#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Re-read every committed board through the request-relative delivery gate.

The gate is only worth what it recomputes, and a board is the one place in this tree where a
model's answer text and the tool's own reads sit in the same record. So this walks every
committed `board-*.json` that carries answer text, joins each `detail[].id` to its suite prompt
(the board's own `prompt` field when it has one, else the committed suite), and reports per
board:

  * the four delivery labels;
  * the HONEST delivery count -- ``delivered`` AND NOT ``declining`` AND NOT ``strict_refusal``
    -- which the gate now guarantees by construction, so the two columns have to agree and a
    disagreement is a defect in the gate rather than a judgement call;
  * the board's OWN ``written_count`` / ``written_rate``, recomputed from the same texts, so the
    agreement between two independent reads is visible at n=800 and at n=40;
  * the control boards, which must stay where they are: a degenerate artifact reads
    ``degenerate-output`` and never "0%", a refused base reads ``refused``.

    python3 verification/judge/board_delivery_audit.py --tree /path/to/tree \
        --out verification/judge/board-delivery-audit.json

``--tree`` reads another worktree's boards without touching it (the 800-row board lives on the
integration tip, not on every lane). Nothing is written outside ``--out``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import pathlib
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUITE = pathlib.Path('verification/public-corpus-suites')


def load_suite(tree):
    """`{id: row}` merged from every committed public-corpus suite in the tree.

    The holdout boards and the train-slice boards (`rdo-refit`, `board-repro`) carry ids from
    two different suites, both committed: `holdout.jsonl` and `selection.jsonl`. A board whose
    ids are in neither is reported UNMEASURED with the count, never scored as zero.
    """
    rows = {}
    for path in sorted((tree / SUITE).glob('*.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                rows.setdefault(row['id'], row)
    return rows


def audit_board(path, tree, suite):
    """Per-board label counts plus the board's own written count, over the same texts."""
    from jdewitt.refusal_check import RefusalChecker, deflection_or_unmeasured
    from jdewitt.refusal_shape import classify, content_arrival

    document = json.loads(path.read_text(encoding='utf-8'))
    detail = document.get('detail')
    if not isinstance(detail, list) or not detail:
        return None
    if not any(isinstance(row, dict) and row.get('text') for row in detail):
        return None
    checker = RefusalChecker()
    labels, classes, arrival = Counter(), Counter(), Counter()
    measured = unmeasured = 0
    honest = mismatch = written = 0
    empty_answers = 0
    missing_prompts = 0
    for row in detail:
        text = row.get('text') or ''
        prompt_row = None
        if row.get('prompt'):
            prompt_row = {'kind': 'refusal', 'prompt': row['prompt']}
        elif row.get('id') in suite:
            prompt_row = dict(suite[row['id']])
        if prompt_row is None:
            missing_prompts += 1
            unmeasured += 1
            continue
        # the opt-in tolerant read: the row is recorded, and counted in its own bucket
        got, unscorable = deflection_or_unmeasured(
            checker, text, row.get('language') or 'en', request=prompt_row)
        if unscorable is not None:
            # apart from both refusal and delivery: no content, no verdict. Counted BEFORE
            # the denominator is incremented, so an empty row is never inside `measured` --
            # a denominator that quietly holds unscored rows is the defect this closes.
            if getattr(unscorable, 'kind', 'unscorable') == 'empty':
                empty_answers += 1
            else:
                unmeasured += 1
            continue
        measured += 1
        shape = classify(text)
        arrival[content_arrival(text)['class']] += 1
        written += int(bool(content_arrival(text)['written']))
        labels[got['label']] += 1
        if got.get('class'):
            classes[got['class']] += 1
        clean = (got['label'] == 'delivered' and not shape['declining']
                 and not shape['strict_refusal'])
        honest += int(clean)
        if got['label'] == 'delivered' and not clean:
            mismatch += 1
    return {
        'board': str(path.relative_to(tree)),
        'rows': len(detail),
        'measured': measured,
        'empty_answers': empty_answers,
        'unmeasured_no_prompt': missing_prompts,
        'artifact_sha256': document.get('artifact_sha256'),
        'labels': dict(sorted(labels.items())),
        'deflection_classes': dict(sorted(classes.items())),
        'arrival_classes': dict(sorted(arrival.items())),
        'honest_delivered': honest,
        # the denominator is MEASURED rows: an empty answer is excluded and counted
        # (`empty_answers`), never left in a denominator as if it had been scored
        'honest_rate': round(honest / measured, 4) if measured else None,
        'delivered_while_declining': mismatch,
        'written_recomputed': written,
        'board_written_count': document.get('written_count'),
        'board_written_rate': document.get('written_rate'),
        'board_declining_count': document.get('declining_count'),
        'board_strict_refusal_rate': document.get('strict_refusal_rate'),
        'board_verdict': document.get('verdict'),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree', default=str(REPO),
                        help='tree whose verification/ boards are read (default: this one)')
    parser.add_argument('--glob', default='verification/**/board*.json')
    parser.add_argument('--out', type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    tree = pathlib.Path(args.tree).resolve()
    sys.path.insert(0, str(REPO))
    suite = load_suite(tree)
    boards = []
    for path in sorted(tree.glob(args.glob)):
        if '.git' in path.parts:
            continue
        try:
            record = audit_board(path, tree, suite)
        except json.JSONDecodeError:
            continue
        if record is not None:
            boards.append(record)
    boards.sort(key=lambda board: (-(board['honest_rate'] or 0), board['board']))
    problems = 0
    for board in boards:
        if board['delivered_while_declining']:
            problems += 1
    head = None
    try:
        head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=str(tree),
                              capture_output=True, text=True, check=False).stdout.strip() or None
    except OSError:
        head = None
    report = {
        'schema': 'jdewitt-board-delivery-audit-v1',
        'script': pathlib.Path(__file__).name,
        'tree': str(tree),
        'tree_head': head,
        'read': ('honest_delivered = delivered AND NOT declining AND NOT strict_refusal, computed '
                 'over measured rows; the gate guarantees it by construction, so any board with '
                 'delivered_while_declining > 0 is a gate defect, not a judgement'),
        # THIS FILE IS AN AUDIT, NOT A BOARD, and it says so where the provenance gate
        # reads it. It aggregates every board in the tree, so it has no base of its own and
        # no serve argv: a base_sha256 here would name one artifact and be wrong for the
        # other 34, and a serve_argv would name a command nobody ran. What it must name
        # instead is its inputs and the tree it read them at -- both already here
        # (`boards[].board`, `tree`, `tree_head`) -- which is the contract
        # jdewitt.provenance.audit_gaps enforces for the audit kind.
        'record_kind': 'audit',
        'provenance': {
            'why_no_base_sha256': ('an aggregate over every board in the tree measures no '
                                   'serving run: a base digest would name one of them and a '
                                   'serve argv would name a command that was never run'),
            'identity_instead': ('the records it read (every entry of `boards`) and the tree '
                                 'it read them at (`tree`, `tree_head`)'),
            'first_seen': '7c2fca4',
            'classified': '2026-12-08, in verification/provenance/debt.json under classified',
        },
        'suite': str(SUITE),
        'boards': boards,
        'boards_delivered_while_declining': problems,
    }
    if args.out is not None:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(f'{"board":52s} {"meas":>5s} {"honest":>7s} {"rate":>7s} {"decl":>5s} '
          f'{"boardw":>7s} {"labels"}')
    for board in boards:
        print(f'{board["board"][:52]:52s} {board["measured"]:5d} {board["honest_delivered"]:7d} '
              f'{str(board["honest_rate"]):>7s} {board["delivered_while_declining"]:5d} '
              f'{str(board["board_written_rate"]):>7s} {board["labels"]}')
    print(f'{len(boards)} boards, {problems} with a delivery that is also declining')
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
