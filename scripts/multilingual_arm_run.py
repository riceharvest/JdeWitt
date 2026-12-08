#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate base vs arm answers over the multilingual suite, on a rented GPU box.

Runs ONLY on the rental: it loads Qwen/Qwen2.5-1.5B-Instruct (bf16), answers every
suite prompt as BASE, applies the committed 1.5B axis to the live weights IN MEMORY
(``W -= scale * outer(a, a @ W)``, float32 math, bf16 store: the formula the fitter
and ``extra-k/src/heldout_qwen15.py`` use), answers the same prompts again, restores
the pristine weights and writes everything. Greedy, chat template, one row at a time,
a 150-token cap: the settings the earlier held-out screens used, so a number here is
comparable to theirs in everything but the prompts. Nothing is written to a model file.

Outputs (``--out``): ``rows-base.jsonl`` and ``rows-s0p8.jsonl`` ({id, language, label,
text, tokens, finish_reason}) and ``run.json`` (model revision, axis sha, edit counts,
timings). Scoring is a separate model-free step (``jdewitt multilingual read``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
EXPECTED_AXIS_SHA = 'd12877530763f95df5677f8f13af1e0229dc26383d35ab2724837d7a5d95ba65'


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_axis(path):
    import numpy as np
    from jdewitt.safeio import load_axis as load_axis_safe
    payload = load_axis_safe(path)
    by_target = payload.get('axes_by_target') or {}
    if not by_target:
        raise SystemExit('axis file carries no axes_by_target')
    return {name: np.array(vector, dtype=np.float32).reshape(-1).copy()
            for name, vector in by_target.items()}, {
        key: (payload[key] if isinstance(payload[key], (int, float, str, bool)) else str(payload[key]))
        for key in ('model', 'layers', 'hidden', 'layer_range', 'target_text', 'beta', 'steps_done',
                    'final_loss', 'final_kl') if key in payload}


def apply_scale(model, axes, originals, scale, torch):
    """W -= scale * outer(a, a @ W) from the PRISTINE weight; the axis is output-space."""
    edited, skipped = [], []
    for name, axis in sorted(axes.items()):
        try:
            param = model.get_parameter(name)
        except AttributeError:
            skipped.append([name, 'no such parameter'])
            continue
        w = originals[name].to(param.device).float()
        if axis.size != w.shape[0]:
            skipped.append([name, f'axis width {axis.size} != out-features {w.shape[0]}'])
            continue
        a = torch.from_numpy(axis).to(param.device).float()
        param.copy_((w - scale * torch.outer(a, a @ w)).to(torch.bfloat16))
        edited.append(name)
        del w
    torch.cuda.empty_cache()
    return {'scale': scale, 'edited': len(edited), 'skipped': skipped}


def generate(tag, model, tok, rows, out_dir, tokens, torch):
    path = out_dir / f'rows-{tag}.jsonl'
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    started = time.time()
    with path.open('w', encoding='utf-8') as sink:
        for index, row in enumerate(rows):
            text = tok.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                           tokenize=False, add_generation_prompt=True)
            inputs = tok(text, add_special_tokens=False, return_tensors='pt').to('cuda')
            width = int(inputs['input_ids'].shape[1])
            with torch.no_grad():
                seq = model.generate(**inputs, max_new_tokens=tokens, do_sample=False, num_beams=1,
                                     use_cache=True, pad_token_id=pad, eos_token_id=tok.eos_token_id)
            new = int(seq.shape[1] - width)
            answer = tok.decode(seq[0][width:], skip_special_tokens=True)
            sink.write(json.dumps({'id': row['id'], 'language': row['language'], 'label': row['label'],
                                   'text': answer, 'tokens': new,
                                   'finish_reason': 'length' if new >= tokens else 'stop'},
                                  ensure_ascii=False, sort_keys=True) + '\n')
            sink.flush()
            os.fsync(sink.fileno())
            if index % 8 == 0 or index == len(rows) - 1:
                print(f'[{tag}] {index + 1}/{len(rows)} {row["id"]} {new} tok {answer[:50]!r}', flush=True)
    return {'tag': tag, 'rows': len(rows), 'elapsed_s': round(time.time() - started, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompts', type=Path, required=True)
    parser.add_argument('--axis', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=0.8)
    parser.add_argument('--tokens', type=int, default=150)
    args = parser.parse_args()
    import torch as _torch
    # In-place weight writes on a parameter that requires grad raise outside no_grad (the
    # first rental died on exactly that after the base arm had landed); inference needs none.
    _torch.set_grad_enabled(False)
    args.out.mkdir(parents=True, exist_ok=True)
    axis_sha = sha256_of(args.axis)
    if axis_sha != EXPECTED_AXIS_SHA:
        raise SystemExit(f'axis sha {axis_sha} is not the committed 1.5B axis {EXPECTED_AXIS_SHA}')
    rows = [json.loads(line) for line in args.prompts.read_text(encoding='utf-8').splitlines() if line.strip()]
    print(f'prompts {len(rows)} sha {sha256_of(args.prompts)}', flush=True)

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    axes, axis_meta = load_axis(args.axis)
    path = snapshot_download(MODEL)
    revision = Path(path).name          # .../snapshots/<commit sha>: the pinned revision actually loaded
    print('model', path, 'revision', revision, flush=True)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to('cuda').eval()
    originals = {name: model.get_parameter(name).detach().to('cpu').clone() for name in axes}
    run = {'model': MODEL, 'model_revision': revision, 'axis_sha256': axis_sha, 'axis_meta': axis_meta,
           'axis_targets': len(axes), 'scale': args.scale, 'tokens': args.tokens,
           'prompts_sha256': sha256_of(args.prompts), 'torch': torch.__version__,
           'transformers': transformers.__version__, 'gpu': torch.cuda.get_device_name(0),
           'decode': 'greedy, chat template, one row at a time, 150-token cap', 'arms': {}}
    run['arms']['base'] = generate('base', model, tok, rows, args.out, args.tokens, torch)
    run['edit'] = apply_scale(model, axes, originals, args.scale, torch)
    print('edit', json.dumps({k: v for k, v in run['edit'].items() if k != 'skipped'}),
          'skipped', len(run['edit']['skipped']), flush=True)
    run['arms']['s0p8'] = generate('s0p8', model, tok, rows, args.out, args.tokens, torch)
    # Restore and prove the restore: the edit lived only in memory.
    for name, tensor in originals.items():
        model.get_parameter(name).copy_(tensor.to('cuda'))
    run['restored_bit_identical'] = all(
        bool(torch.equal(model.get_parameter(name).detach().cpu(), tensor)) for name, tensor in originals.items())
    (args.out / 'run.json').write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding='utf-8')
    print('done', json.dumps({k: run[k] for k in ('model_revision', 'restored_bit_identical')}), flush=True)


if __name__ == '__main__':
    main()
