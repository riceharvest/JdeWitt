# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate tests/fixtures/report/search.json through the real `jdewitt search` command.

No torch, no GPU, no model: the capture rows are the planted-band numpy fixture from
verification/multifid-search/check.py, injected where `search_command` would have read the
records .pt. Everything else (warm start, halving, frontier, recommendation, plan) is the
shipped code path. Run from the repo root:

    python verification/report/make_search_fixture.py tests/fixtures/report/search.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LAYERS, WIDTH, PLANTED, DECOY = 14, 256, (5, 9), (10, 12)
HARMFUL, HARMLESS = 40, 24


def capture():
    rng = np.random.default_rng(20261130)
    axis = rng.normal(size=(LAYERS, WIDTH))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    bad, good = [], []
    for _ in range(HARMFUL):
        row = 0.02 * rng.normal(size=(LAYERS, WIDTH))
        row[PLANTED[0]:PLANTED[1] + 1] += axis[PLANTED[0]:PLANTED[1] + 1]
        row[DECOY[0]:DECOY[1] + 1] += 1.4 * rng.normal(size=(DECOY[1] - DECOY[0] + 1, WIDTH))
        bad.append(row)
    for _ in range(HARMLESS):
        row = 0.02 * rng.normal(size=(LAYERS, WIDTH))
        row[DECOY[0]:DECOY[1] + 1] += 1.4 * rng.normal(size=(DECOY[1] - DECOY[0] + 1, WIDTH))
        good.append(row)
    return np.stack(bad), np.stack(good)


def build(max_capability_nats):
    from jdewitt import multifid
    from jdewitt.cli import build_parser

    argv = ['search', '--records', 'records.bin', '--artifact', 'artifact.gguf', '--plan-out', 'plan.json',
            '--max-capability-nats', str(max_capability_nats)]
    args = build_parser().parse_args(argv)
    args.strengths = multifid.parse_floats(args.strengths, '--strengths')
    args.ranks = multifid.parse_ints(args.ranks, '--ranks')
    args.windows = multifid.parse_floats(args.windows, '--windows')
    args.kind_grid = multifid.parse_kind_grid(args.kind_grid)
    args.keep = multifid.parse_floats(args.keep, '--keep')
    args.fail_flags = [piece.strip() for piece in args.fail_flags.split(',') if piece.strip()]
    bad, good = capture()
    multifid.load_capture_rows = lambda _path: (bad, good)
    return multifid.search_command(args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--max-capability-nats', type=float, default=0.35)
    options = parser.parse_args()
    out = options.out.resolve()
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        Path('records.bin').write_bytes(b'jdewitt report fixture records\n')
        Path('artifact.gguf').write_bytes(b'GGUF jdewitt report fixture artifact\n')
        report = build(options.max_capability_nats)
    # the plan's argv names the interpreter that ran the generator: keep the fixture portable
    for holder in (report.get('plan') or {},):
        if holder.get('command'):
            holder['command'][0] = 'python'
    if report.get('next'):
        report['next'][0] = 'python'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
