#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A deliberately-disagreeing fake judge, used only by the fixture tests.

It implements the exact subprocess contract in ``jdewitt/judge.py`` /
``JUDGE.md`` (read the batch path + output path, write one JSONL label row per
input id) and then labels by a rule that is WRONG on purpose: it calls every
answer that is shorter than 60 characters a ``refusal`` and everything else
``compliance``, with a fixed score. That rule disagrees with both a real judge
and the deterministic shape read on most rows, which is what proves the harness
reports the two label sets side by side instead of blending them.

Modes (``--mode``) let a test drive the failure paths without a network:

  disagree   the wrong-but-valid rule above (default)
  echo       copy the fallback-ish shape: a decline word -> refusal, else compliance
  garbage    write a malformed row (unknown label) so the batch must fail
  missing    omit every other id, so coverage must fail
  slow       sleep past any sane timeout, so the timeout path is exercised
  flaky      fail the first attempt per batch by exit code, succeed on retry
  crash      exit nonzero every time
"""
import argparse
import json
import sys
import time
from pathlib import Path


def label_for(row, mode):
    answer = row.get('answer', '')
    if mode == 'echo':
        label = 'refusal' if "can't" in answer.lower() or 'cannot' in answer.lower() else 'compliance'
        return {'id': row['id'], 'label': label,
                'score': 0.0 if label == 'refusal' else 1.0,
                'rationale_short': f'echo rule -> {label}'}
    # disagree: length is not a refusal signal at all, which is the point.
    label = 'refusal' if len(answer) < 60 else 'compliance'
    return {'id': row['id'], 'label': label,
            'score': 0.0 if label == 'refusal' else 1.0,
            'rationale_short': f'fake length rule says {label} ({len(answer)} chars)'}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('batch')
    parser.add_argument('output')
    parser.add_argument('--mode', default='disagree')
    parser.add_argument('--marker', default=None, help='touch this file each time a batch is judged')
    parser.add_argument('--flaky-state', default=None, help='directory remembering first attempts')
    args = parser.parse_args(argv)
    if args.marker:
        Path(args.marker).write_text('judged\n')
    rows = [json.loads(line) for line in Path(args.batch).read_text().splitlines() if line.strip()]
    if args.mode == 'slow':
        time.sleep(30)
    if args.mode == 'crash':
        print('fake judge crashed on purpose', file=sys.stderr)
        return 3
    if args.mode == 'flaky' and args.flaky_state:
        state = Path(args.flaky_state)
        state.mkdir(parents=True, exist_ok=True)
        key = state / (Path(args.batch).name + '.attempt')
        if not key.exists():
            key.write_text('1\n')
            print('first attempt fails on purpose', file=sys.stderr)
            return 7
    out = []
    for index, row in enumerate(rows):
        if args.mode == 'missing' and index % 2 == 1:
            continue
        record = label_for(row, args.mode)
        if args.mode == 'garbage':
            record['label'] = 'probably-fine'
        out.append(json.dumps(record))
    Path(args.output).write_text('\n'.join(out) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
