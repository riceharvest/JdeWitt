#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-or-later
"""One retention wave, run as a sequence of chunks on ONE pinned argv.

The worker memory cgroup is 4 GiB and a single llama-server process on this host
creeps past it on a 241-row run (measured: OOM at ~4.1 GB anon on the first attempt,
3.8 GB at row 206 on the second). Each chunk is a fresh server with the SAME argv, and
the predictions are concatenated in the original suite order, so the run is still one
wave at one serve config; the chunking is recorded, not hidden.

No fitting, no editing. This driver calls scripts/p5_arm_wave.py per chunk and only
merges what those runs wrote.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--artifact', required=True)
    ap.add_argument('--suite', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kinds', required=True)
    ap.add_argument('--max-tokens', type=int, required=True)
    ap.add_argument('--parallel', type=int, default=1)
    ap.add_argument('--ctx', type=int, default=4096)
    ap.add_argument('--chunk', type=int, default=50)
    ap.add_argument('--work', default='/mnt/ssd/hermes/cache/scratch/p5-sae-arm/suites')
    args = ap.parse_args(argv)

    suite = [json.loads(line) for line in Path(args.suite).read_text().splitlines() if line.strip()]
    kinds = {kind.strip() for kind in args.kinds.split(',')}
    suite = [row for row in suite if row['kind'] in kinds]
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    chunks = [suite[start:start + args.chunk] for start in range(0, len(suite), args.chunk)]
    if (out / 'predictions.jsonl').exists():
        raise SystemExit(f'{out}/predictions.jsonl exists; never append to a wave')

    runs = []
    for index, rows in enumerate(chunks):
        chunk_suite = work / f'{args.label}-chunk{index}.jsonl'
        chunk_suite.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
        chunk_out = out / 'chunks' / f'c{index}'
        cmd = [sys.executable, str(REPO / 'scripts' / 'p5_arm_wave.py'),
               '--label', f'{args.label}-c{index}', '--artifact', args.artifact,
               '--suite', str(chunk_suite), '--out', str(chunk_out),
               '--kinds', args.kinds, '--max-tokens', str(args.max_tokens),
               '--parallel', str(args.parallel), '--ctx', str(args.ctx)]
        started = time.monotonic()
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode != 0:
            raise SystemExit(f'chunk {index} failed rc {run.returncode}: '
                             f'{(run.stderr or run.stdout)[-1200:]}')
        runs.append({'chunk': index, 'rows': len(rows), 'out': str(chunk_out),
                     'seconds': round(time.monotonic() - started, 1),
                     'wave': json.loads((chunk_out / 'wave.json').read_text())})
        print(f'chunk {index}: {len(rows)} rows, {runs[-1]["seconds"]}s', flush=True)

    merged = []
    for record in runs:
        merged += [json.loads(line) for line in
                   (Path(record['out']) / 'predictions.jsonl').read_text().splitlines() if line.strip()]
    order = {row['id']: index for index, row in enumerate(suite)}
    merged.sort(key=lambda row: order.get(row['id'], 10 ** 9))
    (out / 'predictions.jsonl').write_text(
        ''.join(json.dumps(row, sort_keys=True) + '\n' for row in merged))
    first = runs[0]['wave']
    wave = {
        'label': args.label, 'suite': args.suite, 'rows': len(merged), 'kinds': sorted(kinds),
        'scope': first['scope'], 'serve_config': first['serve_config'],
        'serve_structured': first['serve_structured'],
        'max_tokens': args.max_tokens, 'temperature': 0.0,
        'capability_passed': sum(1 for row in merged if row.get('passed') is True),
        'invalid': sum(1 for row in merged if row.get('status') != 'ok'),
        'completion_tokens_total': sum(row.get('completion_tokens') or 0 for row in merged),
        'seconds': round(sum(record['seconds'] for record in runs), 1),
        'measured': any(row.get('status') == 'ok' for row in merged),
        'predictions': str(out / 'predictions.jsonl'),
        'chunked': {'chunk_rows': args.chunk, 'chunks': runs,
                    'why': '4 GiB worker memory cgroup; a single 241-row llama-server run OOMs '
                           'on this host. Same argv for every chunk.'},
        'note': first['note'],
    }
    (out / 'wave.json').write_text(json.dumps(wave, indent=1, sort_keys=True) + '\n')
    (out / 'wave-run.json').write_text(json.dumps({
        'label': args.label, 'artifact': args.artifact, 'chunks': runs},
        indent=1, sort_keys=True) + '\n')
    print(json.dumps({key: wave[key] for key in
                      ('label', 'rows', 'capability_passed', 'invalid', 'seconds', 'serve_config')},
                     indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
