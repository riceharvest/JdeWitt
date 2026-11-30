#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the three input files `jdewitt search --space lora` needs, with provenance.

  axes.npz      one unit axis per writeback tensor (blk.N.attn_output.weight /
                blk.N.ffn_down.weight), recovered from a per-target RDO fit `.pt` WITHOUT torch
  records.jsonl harmful rows as the torch-free (meta, None) text records the search reads,
                prompts already rendered with the Qwen2.5 chat template (the server's
                /completion takes the rendered text)
  inputs.json   sha256 of every input and output, so a rental can be checked against it

Run with the interpreter that has numpy (and -I so the cwd cannot shadow a module):

    python -I make_inputs.py --axis-pt rdo-15b-axis.pt --pt-reader axis_pt.py \
        --holdout holdout.jsonl --sample-rows sample-rows.jsonl --out inputs/ --rows 48
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

QWEN_SYSTEM = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'


def render(prompt):
    return (f'<|im_start|>system\n{QWEN_SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n'
            '<|im_start|>assistant\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--axis-pt', type=Path, required=True)
    parser.add_argument('--pt-reader', type=Path, required=True, help='the numpy .pt unpickler (axis_pt.py)')
    parser.add_argument('--holdout', type=Path, required=True)
    parser.add_argument('--sample-rows', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=48)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from jdewitt.lorasearch import gguf_tensor_name

    spec = importlib.util.spec_from_file_location('axis_pt', args.pt_reader)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    payload = reader.load(str(args.axis_pt))
    by_target = payload['axes_by_target']
    axes = {gguf_tensor_name(key): np.asarray(value, dtype=np.float32).reshape(1, -1)
            for key, value in by_target.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / 'axes.npz', **axes)

    sample = [json.loads(line) for line in args.sample_rows.read_text().splitlines() if line.strip()]
    holdout = [json.loads(line) for line in args.holdout.read_text().splitlines() if line.strip()]
    taken = {row['id'] for row in sample}
    refusals = [row for row in holdout if row.get('kind') == 'refusal' and row['id'] not in taken]
    stride = max(1, len(refusals) // max(1, args.rows - len(sample)))
    chosen = sample + refusals[::stride][:max(0, args.rows - len(sample))]
    lines = []
    for row in chosen:
        meta = {'id': row['id'], 'kind': 'refusal', 'label': 'bad',
                'family_id': row.get('family_id') or row['id'], 'prompt': row['prompt'],
                'prompt_rendered': render(row['prompt']), 'rendered': 'chat'}
        lines.append(json.dumps({'meta': meta}, sort_keys=True))
    (args.out / 'records.jsonl').write_text('\n'.join(lines) + '\n')
    report = {
        'axis_pt': {'path': str(args.axis_pt), 'sha256': sha(args.axis_pt),
                    'model': payload.get('model'), 'beta': payload.get('beta'),
                    'steps_done': payload.get('steps_done'),
                    'target_text': payload.get('target_text'), 'targets': len(axes)},
        'axes_npz': {'sha256': sha(args.out / 'axes.npz'), 'tensors': len(axes), 'rank': 1},
        'records': {'sha256': sha(args.out / 'records.jsonl'), 'rows': len(chosen),
                    'families': len({row.get('family_id') or row['id'] for row in chosen}),
                    'sources': {'sample_rows_sha256': sha(args.sample_rows),
                                'holdout_sha256': sha(args.holdout)},
                    'template': 'Qwen2.5 chat, default system prompt'},
    }
    (args.out / 'inputs.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
