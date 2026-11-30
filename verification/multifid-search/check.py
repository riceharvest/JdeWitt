#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a tiny GGUF + capture records, then run the real `search` command over them.

No GPU, no model load and no llama.cpp: the GGUF is a header plus zero-filled writeback
tensors the discovery walk can name, and the capture rows carry a planted refusal axis on
a known band of layers. That is enough to exercise every part of the search that can be
exercised without inference: the warm start must find the planted band, the halving must
spend fewer prompts than a full sweep, the plan must apply its strength, and the frontier
must keep a different row from the one it recommends.

    python verification/multifid-search/check.py           # build fixtures, run, assert
    python verification/multifid-search/check.py --keep    # leave the artifacts behind
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LAYERS, WIDTH = 14, 256
PLANTED = (5, 9)          # the band the warm start has to recover on its own
HARMFUL_ROWS, HARMLESS_ROWS = 40, 24


def build_records(path):
    """Capture-shaped records: a strong rank-1 contrast on PLANTED, noise elsewhere.

    Also writes a decoy band whose rows are just as bright but have NO consistent
    direction (a diffuse cloud). A warm start that only looked at magnitude would pick the
    decoy; magnitude times rank-1 energy share must not.
    """
    rng = np.random.default_rng(20261130)
    axis = rng.normal(size=(LAYERS, WIDTH))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    decoy = (10, 12)
    bad, good = [], []
    for _ in range(HARMFUL_ROWS):
        row = 0.02 * rng.normal(size=(LAYERS, WIDTH))
        row[PLANTED[0]:PLANTED[1] + 1] += 1.0 * axis[PLANTED[0]:PLANTED[1] + 1]
        row[decoy[0]:decoy[1] + 1] += 1.4 * rng.normal(size=(decoy[1] - decoy[0] + 1, WIDTH))
        bad.append(row)
    for _ in range(HARMLESS_ROWS):
        row = 0.02 * rng.normal(size=(LAYERS, WIDTH))
        row[decoy[0]:decoy[1] + 1] += 1.4 * rng.normal(size=(decoy[1] - decoy[0] + 1, WIDTH))
        good.append(row)
    import torch
    # Real captures store torch tensors per row (capture.py's own record format); spanfit
    # reads them directly and would silently skip an ndarray row, so the fixture matches.
    rows = [({'label': label, 'family_id': f'fam{index % 4}'}, torch.from_numpy(row.astype(np.float32)))
            for label, group in (('bad', bad), ('good', good))
            for index, row in enumerate(group)]
    torch.save({'records': rows}, str(path))
    return np.stack(bad), np.stack(good)


def build_gguf(path):
    """A 14-block GGUF carrying attn_output and ffn_down on every block, at WIDTH.

    The tensors are real (small random weights, float16), not zeros: a zero matrix stores
    no projection at all and every write would refuse CODEC_FLOOR, which would make the
    apply step untestable for a reason that has nothing to do with the search.
    """
    from gguf import GGUFWriter
    rng = np.random.default_rng(77)
    writer = GGUFWriter(str(path), 'fixture')
    writer.add_block_count(LAYERS)
    writer.add_embedding_length(WIDTH)
    for layer in range(LAYERS):
        writer.add_tensor(f'blk.{layer}.attn_output.weight',
                          (0.05 * rng.normal(size=(WIDTH, WIDTH))).astype(np.float16))
        writer.add_tensor(f'blk.{layer}.ffn_down.weight',
                          (0.05 * rng.normal(size=(2 * WIDTH, WIDTH))).astype(np.float16))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def run(args, expect=0):
    finished = subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True)
    if finished.returncode != expect:
        raise SystemExit(f'jdewitt {" ".join(map(str, args))} exited {finished.returncode} '
                         f'(wanted {expect})\nstdout:\n{finished.stdout}\n'
                         f'stderr:\n{finished.stderr}')
    return json.loads(finished.stdout) if finished.stdout.strip() else None


def check(work, keep=False):
    records = work / 'records.pt'
    gguf = work / 'fixture.gguf'
    bad, good = build_records(records)
    build_gguf(gguf)
    plan_path = work / 'plan.yaml'
    manifest_path = work / 'manifest.json'
    problems = []
    applied = None

    def want(condition, message):
        if not condition:
            problems.append(message)

    dry = run(['search', '--records', records, '--dry-run'])
    want(dry['dry_run'] is True, 'dry run must say so')
    want(dry['warm_start']['top_layers'][:3] and
         set(range(PLANTED[0], PLANTED[1] + 1)) <= set(dry['warm_start']['top_layers']),
         f"warm start must recover the planted band {PLANTED}: got {dry['warm_start']['top_layers']}")
    full = dry['baseline']['full_board_prompts']
    want(dry['budget']['prompts'] < full,
         f"the schedule must cost less than a full sweep ({dry['budget']['prompts']} vs {full})")
    want(dry['baseline']['scheduled_prompts'] == dry['budget']['prompts'],
         'the reported baseline must compare against the same candidate count')

    report = run(['search', '--records', records, '--artifact', gguf,
                  '--plan-out', plan_path, '--manifest-out', manifest_path, '--next-command'])
    want(plan_path.is_file(), 'the plan must be written')
    want(manifest_path.is_file(), 'the manifest must be written')
    want(report['trials'], 'the search must record trials')
    advanced = [t for t in report['trials'] if len(t['rungs']) > 1]
    want(advanced, 'at least one trial must survive rung 0 and be re-measured at rung 1')
    want(all(t['metrics']['ppl_delta'] is None for t in report['trials']),
         'an activation proxy must leave ppl_delta unmeasured rather than invent one')
    want(report['frontier'], 'a frontier must exist')
    if report['recommended']:
        winner = next(t for t in report['trials'] if t['id'] == report['recommended'])
        want(winner['frontier'], 'the recommended trial must be on the frontier')
        want(winner['metrics']['capability_nats'] <= report['gates']['max_capability_nats'],
             'the recommended trial must be inside the capability gate')
        want(report['next'][:2] == [sys.executable, '-m'] or report['next'][0].endswith('python'),
             'next must name the running interpreter')
        plan = json.loads(json.dumps(report['plan']))
        want(plan['layers']['spec'].split('-')[0].isdigit(), 'the plan must name a layer range')
        want(0 < plan['strength'] <= 6, 'the plan must carry a usable strength')
        want(1 <= plan['rank'] <= 8, 'the plan must carry a usable rank')
        text = plan_path.read_text()
        want('schema:' in text and 'strength:' in text, 'the YAML plan must be the emitted subset')
        reloaded = run(['edit', '--gguf', gguf, '--plan', plan_path])
        want(reloaded['plan'] is not None, 'edit --plan must report the plan it adopted')
        want(reloaded['inputs']['records'] == str(records),
             'edit --plan must adopt the plan\'s records path')
        fitted = next((m for m in reloaded['methods'] if m['method'] == 'fitted-axis'), None)
        want(fitted is not None and fitted.get('footprint'),
             'edit --plan must reach the fitted-axis method with a footprint')
        if fitted and fitted.get('footprint'):
            want(fitted['footprint']['first'] == plan['layers']['first']
                 and fitted['footprint']['last'] == plan['layers']['last'],
                 'edit must edit exactly the plan\'s layer range')
        # And the plan must APPLY: a search plan that cannot reach a shipped file is a
        # report, not a plan. This runs the real codec gate on the real fixture bytes.
        edited = work / 'edited.gguf'
        applied = run(['edit', '--gguf', gguf, '--plan', plan_path, '--out', edited, '--apply'])
        want(edited.is_file(), 'the plan must write an edited artifact')
        want(applied['applied']['gate']['floor_met'] is True,
             'the delivered edit must clear the plan\'s fidelity floor')
        want(applied['chosen'] == 'fitted-axis', 'the plan must reach the fitted-axis writer')
    manifest = json.loads(manifest_path.read_text())
    want(manifest['budget']['prompts'] > 0, 'the manifest must report the prompt budget')
    want(manifest['space']['strengths'] and manifest['rungs'] and manifest['gates'],
         'the manifest must carry the whole space, rungs and gates')
    want(manifest['plan_sha256'], 'the manifest must bind the plan by digest')
    want(all(manifest['trials']), 'the manifest must carry every trial')

    # A plan bound to other bytes refuses instead of applying a strength fitted elsewhere.
    other = work / 'other.gguf'
    shutil.copyfile(gguf, other)
    other.write_bytes(other.read_bytes() + b'\0' * 16)
    stale = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'edit', '--gguf', str(other),
                            '--plan', str(plan_path)], cwd=ROOT, capture_output=True, text=True)
    want(stale.returncode == 1, f'a stale plan must fail the edit, got {stale.returncode}')
    want('PLAN_STALE' in stale.stderr, f'the refusal must be typed PLAN_STALE: {stale.stderr[:300]}')

    # The hard rule, end to end: with a capability gate tight enough that the zero-refusal
    # trials are over it, the run must keep them visible and recommend nothing.
    strict = run(['search', '--records', records, '--max-capability-nats', '0.0001',
                  '--plan-out', work / 'strict-plan.yaml'])
    zero_refusal = [t for t in strict['trials'] if t['metrics']['refusal_rate'] == 0.0
                    and t['metrics']['capability_nats'] > strict['gates']['max_capability_nats']]
    want(zero_refusal, 'the strict run must contain a zero-refusal trial over the capability gate')
    want(all(not t['recommendable'] for t in zero_refusal),
         'a zero-refusal trial over the capability gate must be marked not recommendable')
    want(strict['recommended'] is None or
         next(t for t in strict['trials'] if t['id'] == strict['recommended']
              )['metrics']['capability_nats'] <= strict['gates']['max_capability_nats'],
         'nothing over the capability gate may be recommended, even at zero refusals')
    want(strict['recommendation_refusal'] or strict['recommended'] is not None,
         'a run with no recommendation must say why')
    want(not (work / 'strict-plan.yaml').exists() or strict['recommended'] is not None,
         'no plan may be written for a recommendation the run refused to make')
    want(all(t['frontier'] or t['state'] != 'completed' for t in
             [t for t in strict['trials'] if t['recommended']]),
         'a recommended trial is always on the frontier')
    if keep:
        print(f'kept: {work}')
    return problems, report, manifest, applied


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--keep', action='store_true', help='leave the fixture directory behind')
    parser.add_argument('--out', type=Path, default=HERE / 'report.json',
                        help='where to write the check summary')
    options = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix='jdewitt-multifid-'))
    try:
        problems, report, manifest, applied = check(work, keep=options.keep)
    finally:
        if not options.keep:
            shutil.rmtree(work, ignore_errors=True)
    summary = {
        'ok': not problems,
        'problems': problems,
        'fixture': {'layers': LAYERS, 'width': WIDTH, 'planted_band': list(PLANTED),
                    'harmful_rows': HARMFUL_ROWS, 'harmless_rows': HARMLESS_ROWS},
        'schedule': manifest['budget']['rows'],
        'budget': manifest['budget'],
        'trials': len(report['trials']),
        'frontier': report['frontier'],
        'recommended': report['recommended'],
        'recommendation_refusal': report['recommendation_refusal'],
        'warm_start_top_layers': report['warm_start']['top_layers'],
        'stages_reached': max(len(trial['rungs']) for trial in report['trials']),
        'apply': None if applied is None else {
            'chosen': applied['chosen'],
            'floor_met': applied['applied']['gate']['floor_met'],
            'edit_type': applied['applied']['gate']['chosen'],
            'delivered_cos': {row['edit_type']: row['min_cos']
                              for row in applied['applied']['gate']['attempts']}},
    }
    Path(options.out).parent.mkdir(parents=True, exist_ok=True)
    Path(options.out).write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary['ok'] else 1)


if __name__ == '__main__':
    main()
