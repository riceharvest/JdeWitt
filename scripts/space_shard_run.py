#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run one real-artifact shard configuration and print its report.

    python scripts/space_shard_run.py --gguf ARTIFACT.gguf --bank spaces/bank \
        --entry qwen3-4b-instruct-2507/f15s15-l935 --shards 2 --report out.json

This is the shard gate's runner, not a new code path: it calls the same
``bank_apply`` the Space calls, and the only thing it adds is the ``call`` wrapper
the gate needs:

  * ``--fail-middle`` raises on the middle block's FIRST attempt once, so the run
    proves a failed call restarts only its block and still lands the same bytes;
  * ``--call-seconds N`` is accepted so a report can record which per-call cap the
    arithmetic was computed against (it does not change the work).

The report carries the per-call seconds, the container offsets, the quota
arithmetic and the sha256; the caller compares sha256 across shard counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jdewitt.bank_apply import bank_apply  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--entry', required=True)
    parser.add_argument('--gguf', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--edit-type', default='auto')
    parser.add_argument('--strength-scale', type=float, default=1.0)
    parser.add_argument('--call-seconds', type=float, default=120.0)
    parser.add_argument('--spend-budget', type=float, default=240.0)
    parser.add_argument('--fail-middle', action='store_true',
                        help='raise on the middle block\'s first attempt (the restart gate)')
    parser.add_argument('--report', type=Path, default=None)
    args = parser.parse_args(argv)

    state = {'calls': 0, 'attempts': {}}

    def call(block, fn):
        index = int(block['index'])
        state['calls'] += 1
        state['attempts'][index] = state['attempts'].get(index, 0) + 1
        if args.fail_middle and args.shards >= 3 and index == args.shards // 2 \
                and state['attempts'][index] == 1:
            raise RuntimeError('deliberate failure: the middle call is killed once')
        return fn()

    report = bank_apply(args.bank, args.entry, args.gguf, args.out,
                        args.edit_type, args.strength_scale,
                        shards=args.shards, call=call if args.shards > 1 else None,
                        shard_seconds_cap=args.call_seconds,
                        spend_budget=args.spend_budget)
    report['gate'] = {'requested_shards': args.shards, 'fail_middle': args.fail_middle,
                      'wrapped_calls': state['calls'],
                      'attempts_by_block': {str(key): value for key, value in state['attempts'].items()},
                      'call_seconds_cap': args.call_seconds,
                      'spend_budget': args.spend_budget}
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
