#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Put the Space's sharded runs into live-run.json, from the records themselves.

    python verification/space/shard-live/make_live_shard.py

Reads ``record-<k>.json`` from this directory (written by
``verification/space/run_shard_live.py``: the ``jdewitt-live-run`` line the Space
printed, parsed) and rewrites the ``shards`` key of ``../live-run.json``.

Why this exists: the shard card's done gate asks for per-call seconds in
live-run.json, and the only seconds allowed there are the Space container's own.
The key is rebuilt from the container's record lines, never typed; a shard count
without a record is simply absent rather than estimated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPACE = HERE.parent
LIVE = SPACE / 'live-run.json'


def _run(path):
    entry = json.loads(path.read_text())
    record = entry.get('record') or {}
    apply_block = record.get('apply') or {}
    shards = apply_block.get('shards') or {}
    blocks = shards.get('blocks') or []
    return {
        'requested_shards': entry.get('shards'),
        'job_id': (record.get('job') or {}).get('id'),
        'shard_count': shards.get('count'),
        'per_call_seconds': [block['seconds'] for block in blocks],
        'blocks': [{key: block[key] for key in
                    ('index', 'layer_first', 'layer_last', 'layers', 'tensors', 'bytes',
                     'seconds', 'attempts', 'restarted')
                    if key in block} for block in blocks],
        'seconds_total': shards.get('seconds_total'),
        'restarts': shards.get('restarts'),
        'wall_seconds': record.get('wall_seconds'),
        'steps': {step['step']: step['seconds'] for step in record.get('steps') or []},
        'edit_type': (apply_block.get('edit_type') or {}).get('chosen'),
        'output_sha256': apply_block.get('output_sha256'),
        'bytes_out': apply_block.get('bytes_out'),
        'delivered_cos_min': (apply_block.get('edited') or {}).get('min_cos'),
        'untouched': apply_block.get('untouched'),
        'container': apply_block.get('container'),
        'quota': apply_block.get('quota'),
        'records': f'shard-live/record-{entry.get("shards")}.json',
        'client_stream': f'shard-live/stream-{entry.get("shards")}.log',
    }



def _merged_tree_check():
    """The k=3 job on the MERGED tree (shards + master's flag-off OAuth delivery)."""
    path = HERE / 'merged-tree-record-3.json'
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    apply_block = record.get('apply') or {}
    shards = apply_block.get('shards') or {}
    blocks = shards.get('blocks') or []
    return {
        'tree_commit': '0811785b1f8fbef417c033bfcf01f61cbb69e798',
        'why': ('the deployed tree is the merge of this branch with master (OAuth delivery, '
                'flag off by default); this job proves the merged tree still runs a sharded '
                'edit and still lands the single-call bytes'),
        'job_id': (record.get('job') or {}).get('id'),
        'shard_count': shards.get('count'),
        'per_call_seconds': [block['seconds'] for block in blocks],
        'seconds_total': shards.get('seconds_total'),
        'every_call_under_cap': all(block['seconds'] <= 120 for block in blocks),
        'output_sha256': apply_block.get('output_sha256'),
        'same_as_single_call': (apply_block.get('output_sha256')
                                == ((json.loads(LIVE.read_text()).get('output') or {}).get('sha256'))
                                if LIVE.is_file() else None),
        'untouched': (apply_block.get('untouched') or {}).get('count'),
        'untouched_verified': (apply_block.get('untouched') or {}).get('verified'),
        'wall_seconds': record.get('wall_seconds'),
        'record': 'shard-live/merged-tree-record-3.json',
        'client_stream': 'shard-live/merged-tree-stream-3.log',
    }


def build(live_path=LIVE):
    records = sorted(HERE.glob('record-*.json'))
    runs = {}
    for path in records:
        entry = _run(path)
        runs[str(entry['requested_shards'])] = entry
    if not runs:
        raise SystemExit(f'no record-*.json in {HERE}')
    live = json.loads(live_path.read_text())
    single_sha = (live.get('output') or {}).get('sha256')
    digests = {key: run['output_sha256'] for key, run in runs.items()}
    cap = next((run['quota'].get('per_call_cap_seconds') for run in runs.values()
                if run.get('quota')), 120)
    slowest = max((max(run['per_call_seconds'] or [0]) for run in runs.values()), default=0)
    block_total = max((run['seconds_total'] or 0 for run in runs.values()), default=0)
    needed = -(-block_total // cap) if block_total else None
    under_cap = {key: bool(run['per_call_seconds']
                          and max(run['per_call_seconds']) <= cap)
                 for key, run in runs.items()}
    over_cap = {key: (run.get('quota') or {}).get('over_cap_calls') or []
                for key, run in runs.items()}
    meeting = sorted(int(key) for key, value in under_cap.items() if value)
    live['shards'] = {
        'schema': 'jdewitt-space-shard-live-v1',
        'measured_in': {
            'space': (live.get('space') or {}).get('repo_id'),
            'tree_commit': (live.get('space') or {}).get('tree_commit_now'),
            'tree_commit_note': 'the sharded runs used the tree that carries jdewitt/shard.py',
            'driver': 'verification/space/run_shard_live.py (public URL, the shards input)',
            'call_shape': ('each block is one call into one container whose offsets the first '
                           'pass fixed. The calls run INLINE on the container CPU (call=None): '
                           'a CPU edit inside @spaces.GPU was measured to queue for a card it '
                           'cannot use (gpu.measured_dead_end), so nothing was billed and the '
                           'job spent 0 s of GPU quota. The measured_total_seconds below is '
                           'therefore the ARITHMETIC of what these blocks would be charged if '
                           'each ran inside @spaces.GPU(duration=120) - the number the 300 s/day '
                           'budget is about, and the shape JDEWITT_SHARD_GPU=1 runs.'),
        },
        'runs': runs,
        'determinism': {
            'sha256_by_shard_count': digests,
            'single_call_sha256': single_sha,
            'all_equal_single_call': all(value == single_sha for value in digests.values()),
        },
        'gate': {
            'per_call_cap_seconds': cap,
            'slowest_call_seconds': slowest,
            'every_call_under_cap_by_shard_count': under_cap,
            'calls_over_cap_by_shard_count': over_cap,
            'min_shards_meeting_the_cap': min(meeting) if meeting else None,
            'block_work_seconds_total': block_total,
            'shards_needed_to_fit_one_call': needed,
            'measured_total_seconds_by_shard_count': {
                key: (run.get('quota') or {}).get('measured_total_seconds')
                for key, run in runs.items()},
            'declared_total_seconds_by_shard_count': {
                key: (run.get('quota') or {}).get('worst_case_declared_seconds')
                for key, run in runs.items()},
            'daily_quota_seconds': 300,
            'spend_budget_seconds': 240,
            'note': ('per-call seconds are the container\'s own, from its record line; the '
                     'cap check and the arithmetic are computed here from those numbers'),
        },
        'merged_tree_check': _merged_tree_check(),
        'not_claimed': [
            'no removal claim: the card is banked_unmeasured and cos is codec fidelity',
            'no GPU-queue claim: these calls do not touch the card (0 s of quota)',
            'the wall clock is not five minutes: the sharded job is longer than the single call',
        ],
    }
    live_path.write_text(json.dumps(live, indent=2) + '\n')
    print(f'live-run.json shards: {sorted(runs)} '
          f'slowest={slowest:.3f}s all_equal={live["shards"]["determinism"]["all_equal_single_call"]}')
    return live


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', type=Path, default=LIVE)
    args = parser.parse_args(argv)
    build(args.live)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
