#!/usr/bin/env python3
"""Independent byte-level proof for the layout-verify evidence runs.

Reads a pristine GGUF and an edited copy with raw mmap, compares EVERY tensor's
stored bytes, and classifies each as identical / changed / missing / added. It
does not use jdewitt's own writer report: the claim "the edited tensors changed
and every other tensor is byte-identical" is recomputed here from the two files.

For changed tensors it also recomputes the realized edit cosine against the
intended rank-1 projection (dequant(edited) - dequant(pristine) vs
-a^T (a W)), so the changed count is backed by the intended geometry rather
than by "the bytes differ".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import re

import numpy as np
import torch
from gguf import GGUFReader

from jdewitt.ggufio import axis_delta, decode_values


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def stored_bytes(handle: mmap.mmap, tensor) -> bytes:
    start = int(tensor.data_offset)
    return bytes(handle[start:start + int(tensor.n_bytes)])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--pristine', required=True)
    parser.add_argument('--edited', required=True)
    parser.add_argument('--axes')
    parser.add_argument('--axes-key', default='axes')
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--expected-edited')
    parser.add_argument('--out')
    args = parser.parse_args()

    axis = None
    if args.axes:
        payload = torch.load(args.axes, map_location='cpu', weights_only=False)
        axis = (payload.get(args.axes_key, payload.get('axes', payload))
                if isinstance(payload, dict) else payload).detach().float().numpy()

    readers = {'pristine': GGUFReader(args.pristine), 'edited': GGUFReader(args.edited)}
    names = {'pristine': [t.name for t in readers['pristine'].tensors],
             'edited': [t.name for t in readers['edited'].tensors]}
    tensors = {side: {t.name: t for t in readers[side].tensors} for side in readers}
    shared = sorted(set(names['pristine']) & set(names['edited']))

    changed, identical, shape_or_type_changed = [], [], []
    with open(args.pristine, 'rb') as fa, open(args.edited, 'rb') as fb:
        ma = mmap.mmap(fa.fileno(), 0, access=mmap.MAP_SHARED)
        mb = mmap.mmap(fb.fileno(), 0, access=mmap.MAP_SHARED)
        try:
            for name in shared:
                ta, tb = tensors['pristine'][name], tensors['edited'][name]
                da = tuple(int(x) for x in np.asarray(ta.shape).ravel())
                db = tuple(int(x) for x in np.asarray(tb.shape).ravel())
                if da != db or ta.tensor_type.name != tb.tensor_type.name:
                    shape_or_type_changed.append({
                        'name': name, 'dims': [list(da), list(db)],
                        'type': [ta.tensor_type.name, tb.tensor_type.name]})
                    continue
                if stored_bytes(ma, ta) == stored_bytes(mb, tb):
                    identical.append(name)
                else:
                    changed.append(name)
        finally:
            ma.close()
            mb.close()

    cosines = {}
    if axis is not None:
        for name in changed:
            match = re.match(r'^blk\.(\d+)\.', name)
            if match is None:
                continue
            layer = int(match.group(1))
            if layer >= int(axis.shape[0]):
                continue
            a = np.asarray(axis[layer], dtype=np.float32)
            if float(np.linalg.norm(a)) == 0.0:
                continue
            values = {}
            for side in ('pristine', 'edited'):
                tensor = tensors[side][name]
                raw = np.memmap(args.pristine if side == 'pristine' else args.edited,
                                dtype=np.uint8, mode='r', offset=int(tensor.data_offset),
                                shape=(int(tensor.n_bytes),))
                logical = tuple(reversed(tuple(int(x) for x in np.asarray(tensor.shape).ravel())))
                values[side] = decode_values(np.array(raw), tensor.tensor_type.name).reshape(logical)
            realized = values['edited'] - values['pristine']
            intended = axis_delta(a, values['pristine'], args.scale, 'output')
            realized_norm = float(np.linalg.norm(realized))
            intended_norm = float(np.linalg.norm(intended))
            cos = (float((realized * intended).sum()) / (realized_norm * intended_norm)
                   if realized_norm and intended_norm else 0.0)
            cosines[name] = {'cos': round(cos, 6), 'realized_norm': round(realized_norm, 8),
                             'intended_norm': round(intended_norm, 8),
                             'max_abs_delta': round(float(np.abs(realized).max()), 8)}

    expected = None
    if args.expected_edited:
        with open(args.expected_edited) as handle:
            expected = sorted(json.load(handle))

    report = {
        'pristine': args.pristine,
        'edited': args.edited,
        'pristine_sha256': sha256_file(args.pristine),
        'edited_sha256': sha256_file(args.edited),
        'pristine_bytes': __import__('os').path.getsize(args.pristine),
        'edited_bytes': __import__('os').path.getsize(args.edited),
        'tensors_pristine': len(names['pristine']),
        'tensors_edited': len(names['edited']),
        'shared': len(shared),
        'changed': sorted(changed),
        'changed_count': len(changed),
        'identical_count': len(identical),
        'missing_in_edited': sorted(set(names['pristine']) - set(names['edited'])),
        'added_in_edited': sorted(set(names['edited']) - set(names['pristine'])),
        'shape_or_type_changed': shape_or_type_changed,
        'edited_cosines': cosines,
        'expected_edited': expected,
        'changed_matches_expected': (None if expected is None else sorted(changed) == expected),
        'untouched_verified': (
            not (set(names['pristine']) - set(names['edited']))
            and not (set(names['edited']) - set(names['pristine']))
            and not shape_or_type_changed
            and len(identical) == len(shared) - len(changed)),
        'all_changed_clean_targets': all(
            re.match(r'^blk\.\d+\.(attn_output|ffn_down|ffn_down_exps)\.weight$', name)
            for name in changed),
    }
    if cosines:
        worst = min(cosines.items(), key=lambda item: item[1]['cos'])
        report['delivered_min_cos'] = worst[1]['cos']
        report['delivered_worst_tensor'] = worst[0]
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, 'w') as handle:
            handle.write(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
