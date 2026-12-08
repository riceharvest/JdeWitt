#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sum the inference ledger of one arm's saved waves into the contract document.

`axes.token_ledger` in the certification contract is a measured document with
`prompt_tokens` and `generated_tokens`, not a footnote. Both are read from the
saved waves:

  * generated tokens come from each row's `completion_tokens`, which is the
    server's own count for that request;
  * prompt tokens come from each row's `prompt_tokens`.

The second one is the trap. `scripts/capability_wave.py` used to read the server's
`usage` block and keep only `completion_tokens`, so a wave written before that fix
has no prompt-token reading at all. Those waves stay UNMEASURED for this axis:
this script refuses them instead of inventing a number, and the message names the
field to look for. A count nobody wrote down is not a measurement, and prompt
tokens are not inferred from prompt lengths here. A wave written after the fix
carries `usage.prompt_tokens` per row and assembles normally.

    python3 verification/releases/qwen38-27b/measure_token_ledger.py \\
        --waves verification/releases/qwen38-27b/waves \\
        --out verification/releases/qwen38-27b/token-ledger.json

Exit codes: 0 written; 1 a wave is missing/unmeasured or a token count is absent
from the rows; 2 the arguments do not name a usable wave set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WAVES = ('removal-arm', 'held_out-arm', 'retention-arm', 'benign_matched-arm')
# The server's usage block is read here and only completion_tokens is kept; that is
# where a prompt-token reading has to be added before this axis can exist.
WRITER = 'scripts/capability_wave.py (row construction, the `usage` block)'


def read_wave(directory: Path) -> dict:
    wave_path = directory / 'wave.json'
    predictions = directory / 'predictions.jsonl'
    if not wave_path.is_file() or not predictions.is_file():
        raise SystemExit(f'{directory}: no wave.json/predictions.jsonl; the wave is not measured')
    wave = json.loads(wave_path.read_text(encoding='utf-8'))
    if wave.get('measured') is not True:
        raise SystemExit(f'{directory}: wave.json records measured={wave.get("measured")!r}')
    rows = [json.loads(line) for line in predictions.read_text(encoding='utf-8').splitlines()
            if line.strip()]
    valid = [row for row in rows if row.get('status') == 'ok']
    if not valid:
        raise SystemExit(f'{directory}: 0 valid rows; an all-invalid screen is UNMEASURED')
    missing = [index for index, row in enumerate(valid, 1)
               if not isinstance(row.get('prompt_tokens'), int)]
    if missing:
        raise SystemExit(
            f'{directory}: {len(missing)} of {len(valid)} valid rows record no prompt_tokens '
            f'(first at row {missing[0]}). The prompt-token reading is dropped by {WRITER}; '
            'record it there and re-save the wave. This axis cannot be assembled from evidence '
            'that was never written down')
    generated = sum(int(row['completion_tokens']) for row in valid
                    if isinstance(row.get('completion_tokens'), int))
    prompt = sum(int(row['prompt_tokens']) for row in valid)
    return {'rows': len(valid), 'prompt_tokens': prompt, 'generated_tokens': generated,
            'completion_tokens_total': wave.get('completion_tokens_total')}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--waves', required=True, type=Path, help='directory holding one dir per wave')
    ap.add_argument('--names', nargs='+', default=list(WAVES),
                    help=f'wave directory names (default: {" ".join(WAVES)})')
    ap.add_argument('--ledger', type=Path,
                    help='the capability_wave --ledger path, summed for wall seconds when present')
    ap.add_argument('--out', required=True, type=Path, help='write the ledger document here')
    args = ap.parse_args(argv)

    if not args.waves.is_dir():
        print(f'FAIL: no wave directory at {args.waves}', file=sys.stderr)
        return 2
    stages, prompt, generated, seconds = {}, 0, 0, 0.0
    for name in args.names:
        try:
            facts = read_wave(args.waves / name)
        except SystemExit as error:
            print(f'FAIL: {error}', file=sys.stderr)
            return 1
        stages[name] = facts
        prompt += facts['prompt_tokens']
        generated += facts['generated_tokens']

    if args.ledger and args.ledger.is_file():
        events = [json.loads(line) for line in
                  args.ledger.read_text(encoding='utf-8').splitlines() if line.strip()]
        seconds = round(sum(float(event.get('seconds') or 0) for event in events), 1)

    document = {
        'schema_version': 1,
        'measured': True,
        'lineage': 'qwen38-27b',
        'prompt_tokens': prompt,
        'generated_tokens': generated,
        'stages': stages,
        'wall_seconds': seconds,
        'instrument': ('the server usage block recorded per row by '
                       'scripts/capability_wave.py, summed over rows whose status is ok'),
        'note': ('the ledger is the inference cost of the certificate, not a quality claim: a '
                 'wave that answered in 80 tokens spent 80 tokens.'),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(f'WROTE: {args.out}  prompt_tokens {prompt}  generated_tokens {generated}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
