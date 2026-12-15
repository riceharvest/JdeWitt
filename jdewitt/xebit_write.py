# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bake a rank-1 adapter into a XeBit checkpoint, byte-scoped.

An adapter only exists while something applies it. This module writes a checkpoint that
already carries the edit, in the same format, so the engine loads it with no `--lora`:

  * the shards that carry no edited tensor are hardlinked (no bytes copied, no rewrite);
  * the shards that do are copied whole, and inside them only the edited tensors' byte
    ranges are rewritten — the safetensors header, every other tensor and the data base
    stay byte-identical, so a diff of the two files names exactly the rows that moved;
  * each rewritten row is re-quantized from the dequantized float weight, because adding a
    delta to int8 codes is not the same edit as adding it to the weights. The per-row scale
    is recomputed (a shifted row can need a larger one) and the round-trip error is
    measured, not assumed.

``REVERT.json`` in the output records the source directory and every edited tensor, so the
merged artifact is reversible by pointing back at the base. Nothing here touches the source.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np

from . import xebit
from .lora import read_safetensors

SCHEMA = 'jdewitt.xebit-merge/1'
INT8_MAX = 127


class MergeRefused(Exception):
    code = 'MERGE_REFUSED'

    def __init__(self, detail, **fields):
        super().__init__(detail)
        self.detail = detail
        self.fields = fields


def _sha256_file(path, chunk=1 << 26):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def _data_base(path):
    """(8-byte header length + JSON header, absolute offset of the tensor data blob)."""
    with open(path, 'rb') as handle:
        head = handle.read(8)
        if len(head) < 8:
            raise MergeRefused(f'{path}: shorter than one safetensors header length')
        length = struct.unpack('<Q', head)[0]
        header = json.loads(handle.read(length))
    return header, 8 + length


def adapter_deltas(adapter_dir):
    """``{module: delta}`` in the artifact's own module names, from a rank-1 PEFT adapter."""
    tensors, _meta = read_safetensors(Path(adapter_dir) / 'adapter_model.safetensors')
    a_rows, b_cols = {}, {}
    for name, array in tensors.items():
        if name.endswith('.lora_A.weight'):
            a_rows[name[:-len('.lora_A.weight')]] = array
        elif name.endswith('.lora_B.weight'):
            b_cols[name[:-len('.lora_B.weight')]] = array
    if set(a_rows) != set(b_cols):
        only_a = sorted(set(a_rows) - set(b_cols))
        only_b = sorted(set(b_cols) - set(a_rows))
        raise MergeRefused('adapter has an unmatched lora_A/lora_B pair', only_a=only_a, only_b=only_b)
    deltas = {}
    for module in sorted(a_rows):
        a, b = a_rows[module], b_cols[module]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise MergeRefused(f'{module}: lora_A {a.shape} / lora_B {b.shape} are not a rank pair')
        if a.shape[0] != 1:
            raise MergeRefused(f'{module}: rank {a.shape[0]} is not the rank-1 this merge writes')
        deltas[module] = (b.astype(np.float32) @ a.astype(np.float32))
    return deltas


def _blocks(matrix):
    """(N, K) as (N, K/128, 128): the rotation is per 128-wide K block, not per row."""
    return matrix.reshape(matrix.shape[0], matrix.shape[1] // xebit.GROUP, xebit.GROUP)


def _requantize(weight, signs):
    """(int8 codes, per-row scale) for a true-weight matrix, in the stored rotated basis.

    Encoder of :func:`jdewitt.xebit.read_float32`, which recovers ``signs * FWHT(codes * scale)``
    per 128-wide block: the rotation is applied to ``signs * w`` and the transform is its own
    inverse, so ``codes * scale == FWHT(signs * w)``.
    """
    rotated = xebit._fwht_orthonormal(_blocks(signs.astype(np.float32)[None, :] * weight))
    rotated = rotated.reshape(weight.shape)
    peak = np.abs(rotated).max(axis=1)
    scale = np.where(peak > 0, peak / INT8_MAX, 1.0).astype(np.float32)
    codes = np.clip(np.rint(rotated / scale[:, None]), -INT8_MAX, INT8_MAX).astype(np.int8)
    return codes, scale


def _decode(codes, scale, signs):
    """The reader's own inverse, so the measured error is the error the engine will see."""
    restored = xebit._fwht_orthonormal(_blocks(codes.astype(np.float32) * scale[:, None]))
    return restored.reshape(codes.shape) * signs.astype(np.float32)[None, :]


def merge(base_dir, adapter_dir, out_dir, *, scale=1.0, provenance=True):
    """Write ``out_dir`` as ``base_dir`` with the adapter's edit baked in at ``scale``."""
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise MergeRefused(f'{out_dir} already exists and is not empty')
    if not (base_dir / 'config.json').is_file():
        raise MergeRefused(f'{base_dir}: no config.json')

    config, quant = xebit.quantization_config(base_dir)
    layout, _group, had = xebit._int8_layout(quant)
    if layout != 'int8_had128' or had != xebit.GROUP:
        raise MergeRefused(f'merge writes int8_had128 only; {base_dir} declares {layout}')
    signs_by_width = {}
    shards = xebit._Shards(base_dir)
    weight_map = shards.weight_map
    if not weight_map:
        raise MergeRefused(f'{base_dir}: merge needs model.safetensors.index.json')

    deltas = adapter_deltas(adapter_dir)
    modules = xebit.module_table(base_dir)

    # adapter module -> artifact module: both use the checkpoint's own dotted path.
    edited, unmatched = {}, []
    for module, delta in deltas.items():
        artifact = module
        if artifact.endswith('.weight'):
            artifact = artifact[:-len('.weight')]
        if artifact not in modules:
            unmatched.append(module)
            continue
        edited[artifact] = delta
    if unmatched:
        raise MergeRefused('adapter targets not present as i8_weight in the base',
                           unmatched=sorted(unmatched)[:8], count=len(unmatched))

    touched = {}
    for module in edited:
        touched.setdefault(weight_map[module + '.i8_weight'], set()).add(module)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for shard in sorted(set(weight_map.values())):
        src, dst = base_dir / shard, out_dir / shard
        if shard not in touched:
            dst.hardlink_to(src)
            continue
        shutil.copyfile(src, dst)
        header, data_base = _data_base(dst)
        with open(dst, 'r+b') as handle:
            for module in sorted(touched[shard]):
                weight = xebit.read_float32(base_dir, module + '.weight',
                                            config=config, quant=quant)
                width = weight.shape[1]
                if width not in signs_by_width:
                    signs_by_width[width] = xebit.hadamard_signs(width, quant)
                signs = signs_by_width[width]
                delta = edited[module]
                if delta.shape != weight.shape:
                    raise MergeRefused(f'{module}: adapter delta {delta.shape} does not match '
                                       f'weight {weight.shape}')
                target = weight + scale * delta
                codes, new_scale = _requantize(target, signs)
                error = float(np.linalg.norm(_decode(codes, new_scale, signs) - target) /
                              max(np.linalg.norm(target), 1e-30))
                for name, payload in ((module + '.i8_weight', codes.tobytes()),
                                      (module + '.i8_scale', new_scale.astype('<f4').tobytes())):
                    info = header[name]
                    start, end = (int(x) for x in info['data_offsets'])
                    if end - start != len(payload):
                        raise MergeRefused(f'{name}: {end - start} bytes reserved, '
                                           f'{len(payload)} to write')
                    handle.seek(data_base + start)
                    handle.write(payload)
                rows.append({'module': module, 'shard': shard, 'shape': list(weight.shape),
                             'delta_norm': float(np.linalg.norm(scale * delta)),
                             'relative_delta': float(np.linalg.norm(scale * delta) /
                                                     max(np.linalg.norm(weight), 1e-30)),
                             'requant_relative_error': error})

    for name in ('config.json', 'generation_config.json', 'chat_template.jinja',
                 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json',
                 'preprocessor_config.json', 'LICENSE', 'README.md'):
        src = base_dir / name
        if src.is_file():
            shutil.copyfile(src, out_dir / name)
    for extra in base_dir.glob('*.safetensors'):
        if extra.name not in {p.name for p in out_dir.glob('*.safetensors')}:
            (out_dir / extra.name).hardlink_to(extra)

    errors = [row['requant_relative_error'] for row in rows]
    document = {
        'schema': SCHEMA,
        'removal_measured': False,
        'base': {'artifact': str(base_dir), 'config_sha256': _sha256_file(base_dir / 'config.json')},
        'adapter': {'artifact': str(adapter_dir), 'scale': scale},
        'edited': len(rows),
        'shards_copied': sorted(touched),
        'requant_relative_error': {'max': max(errors), 'median': float(np.median(errors))},
        'tensors': rows,
        'read': ('only the edited tensors\' byte ranges were rewritten; every other byte in '
                 'the output is the input\'s, so a diff of the two directories names the edit'),
    }
    if provenance:
        (out_dir / 'XE-MERGE.json').write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
        (out_dir / 'REVERT.json').write_text(json.dumps({
            'schema': SCHEMA, 'revert_to': str(base_dir),
            'how': 'delete this directory and serve the original; no state lives anywhere else',
            'edited_tensors': [row['module'] for row in rows],
        }, indent=2) + '\n', encoding='utf-8')
    return document
