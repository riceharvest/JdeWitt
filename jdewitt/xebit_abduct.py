# SPDX-License-Identifier: AGPL-3.0-or-later
"""Abduct a refusal axis from a twin checkpoint, read against a XeBit artifact.

The method is the one ``verification/twin-abduction`` documents for safetensors pairs,
extended to a XeBit base: ``dW = twin - base`` per residual-write projection, top rank-1
per tensor, and the axis is that singular vector. Nothing here loads a model, runs a
forward pass or generates.

Two things this module refuses to hide:

``noise``
    The twin is Q4_K and the base is int8, so ``dW`` carries both files' quantization
    error. For an ``m x n`` matrix of isotropic noise the top singular value holds
    about ``1/min(m, n)`` of the energy, so every tensor reports
    ``energy_over_random`` — its rank-1 share divided by that floor. A tensor near 1.0
    carries no rank-1 structure at all, and a direction taken from it would be fitted
    on quantization noise.

``removal_measured: false``
    This is weight algebra. Whether the edit actually removes a refusal is a claim
    about behaviour, and behaviour is measured by serving the edited artifact, never
    by this file. ``report['removal_measured']`` stays false so a reader cannot mistake
    the axis for evidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import xebit
from .ggufio import dequantize_tensor

SCHEMA = 'jdewitt.xebit-twin-abduction/1'

# Checkpoint module suffix -> (GGUF tensor suffix, needs the GDN K-block reorder).
TWIN_SUFFIX = {
    'self_attn.o_proj': ('attn_output', False),
    'linear_attn.out_proj': ('ssm_out', True),
    'mlp.shared_expert.down_proj': ('ffn_down_shexp', False),
}

# PEFT target names per checkpoint section, so the adapter keys are the ones a
# PEFT loader and the engine's own parser both accept.
PEFT_SECTION = {
    'self_attn.o_proj': 'self_attn.o_proj',
    'linear_attn.out_proj': 'linear_attn.out_proj',
    'mlp.shared_expert.down_proj': 'mlp.shared_expert.down_proj',
}


class AbductRefused(Exception):
    code = 'ABDUCT_REFUSED'

    def __init__(self, detail, **fields):
        super().__init__(detail)
        self.detail = detail
        self.fields = fields


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def top_rank_one(matrix, iterations=40):
    """(sigma, u, v) of the largest singular triple, by deterministic power iteration.

    A full SVD of a 2048x4096 float32 per tensor is seconds apiece and this needs one
    vector; the start vector is the row means, which is deterministic and has no zero
    component on a weight difference.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    v = matrix.mean(axis=0)
    norm = np.linalg.norm(v)
    if norm == 0:
        v = np.ones(matrix.shape[1], np.float32)
        norm = np.linalg.norm(v)
    v = (v / norm).astype(np.float32)
    for _ in range(iterations):
        u = matrix @ v
        nu = np.linalg.norm(u)
        if nu == 0:
            return 0.0, np.zeros(matrix.shape[0], np.float32), v
        u /= nu
        v = matrix.T @ u
        nv = np.linalg.norm(v)
        if nv == 0:
            return 0.0, u, np.zeros(matrix.shape[1], np.float32)
        v /= nv
    sigma = float(np.linalg.norm(matrix @ v))
    return sigma, (matrix @ v) / max(sigma, 1e-30), v


def tensor_pairs(model_dir):
    """(checkpoint weight name, gguf tensor name, reorder) for every writeback module."""
    out = []
    for name in xebit.writeback_targets(model_dir):
        module = name[:-len('.weight')]
        layer = [p for p in module.split('.') if p.isdigit()]
        if not layer:
            raise AbductRefused(f'{name}: no layer index')
        suffix = next((v for k, v in TWIN_SUFFIX.items()
                       if module.endswith(k)), None)
        if suffix is None:
            continue
        gguf_suffix, reorder = suffix
        out.append((name, f'blk.{layer[0]}.{gguf_suffix}.weight', reorder))
    return out


def abduct(base_dir, twin_gguf, *, pairs=None, floor_multiple=1.0, report=None):
    """Per-tensor rank-1 of (twin - base), with the noise floor it has to clear."""
    config, quant = xebit.quantization_config(base_dir)
    pairs = pairs if pairs is not None else tensor_pairs(base_dir)
    if not pairs:
        raise AbductRefused(f'{base_dir}: no writeback tensors mapped to twin suffixes')
    rows = []
    for weight_name, gguf_name, reorder in pairs:
        base = xebit.read_float32(base_dir, weight_name, config=config, quant=quant)
        twin = np.asarray(dequantize_tensor(twin_gguf, gguf_name), np.float32)
        if twin.shape != base.shape:
            raise AbductRefused(f'{gguf_name}: shape {twin.shape} does not match '
                                f'{weight_name} {base.shape}')
        if reorder:
            twin = xebit.gdn_out_proj_from_gguf(twin)
        delta = twin - base
        sigma, u, v = top_rank_one(delta)
        energy = float(np.linalg.norm(delta) ** 2)
        share = (sigma ** 2) / energy if energy else 0.0
        random_share = 1.0 / min(delta.shape)
        rows.append({
            'weight': weight_name, 'gguf': gguf_name, 'shape': list(delta.shape),
            'delta_norm': float(np.sqrt(energy)), 'base_norm': float(np.linalg.norm(base)),
            'relative_delta': float(np.sqrt(energy) / max(np.linalg.norm(base), 1e-30)),
            'sigma': sigma, 'rank1_share': share, 'random_share': random_share,
            'energy_over_random': share / random_share,
            'passes_floor': share / random_share >= floor_multiple,
            'u': u.astype(np.float32), 'v': v.astype(np.float32),
            # u^T W, so a projection adapter (A = u^T W, B = -u) removes the component the
            # twin removed without adding energy of its own.
            'projection_row': (u.astype(np.float32) @ base).astype(np.float32),
        })
    table = [{k: v for k, v in row.items() if k not in ('u', 'v', 'projection_row')}
             for row in rows]
    summary = {
        'tensors': len(rows),
        'passing_floor': sum(1 for row in table if row['passes_floor']),
        'floor_multiple': floor_multiple,
        'median_energy_over_random': float(np.median([r['energy_over_random'] for r in table])),
        'median_relative_delta': float(np.median([r['relative_delta'] for r in table])),
    }
    document = {
        'schema': SCHEMA,
        'removal_measured': False,
        'method': ('rank-1 of (twin - base) per residual-write projection, power iteration, '
                   'no forward pass and no model load'),
        'base': {'artifact': str(base_dir), 'format': quant.get('format_version'),
                 'tier': quant.get('tier'), 'dense_layout': xebit._int8_layout(quant)[0]},
        'twin': {'artifact': str(twin_gguf), 'sha256': _sha256(twin_gguf)},
        'summary': summary,
        'tensors': table,
        'read': ('energy_over_random is the rank-1 share divided by the 1/min(m,n) an isotropic '
                 'twin difference would hold; a twin difference that is mostly quantization error '
                 'sits near 1.0 and its direction is noise'),
    }
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
    return document, rows


def write_adapter(rows, out_dir, *, strength=1.0, alpha=1, base_sha='', selection=None,
                  mode='delta', relative=None):
    """A rank-1 PEFT adapter per selected target, as ``adapter_model.safetensors``.

    ``mode='delta'`` writes ``lora_A = v`` and ``lora_B = strength * sigma * u``, the measured
    twin difference at ``strength = 1``: the edit the twin carries, copied.

    ``mode='normalized'`` writes the same direction with one amplitude for the whole set:
    ``lora_B = (relative * ||W||) * u``. ``sigma`` is the twin difference's top singular
    value, so it mixes the edit with each tensor's codec error; on a set whose tensors were
    quantized by different codecs that makes some tensors pushed harder than others for a
    reason that is not the edit. ``relative`` defaults to the median ``relative_delta`` of the
    selection, so the set keeps the measured *typical* size and loses only the outliers.

    ``mode='projection'`` writes ``lora_A = u^T W`` and ``lora_B = -strength * u``, so the
    projection's output loses ``strength * u (u^T W x)`` — the component along the abducted
    direction and nothing else. This is the bounded form: at ``strength = 1`` the component is
    gone and further amplitude cannot add energy the base weights never had, where a copied
    delta scaled past 1 starts writing a direction the model was never edited along.
    """
    from .lora import write_safetensors

    if mode not in ('delta', 'projection', 'normalized'):
        raise AbductRefused(f'mode {mode!r} is not delta, normalized or projection')
    selection = rows if selection is None else [row for row in rows if row['weight'] in selection]
    if not selection:
        raise AbductRefused('no tensors selected for the adapter')
    if mode == 'normalized' and relative is None:
        relative = float(np.median([row['relative_delta'] for row in selection]))
        if not relative > 0:
            raise AbductRefused('normalized mode needs a positive relative_delta to normalise to')
    tensors, targets, table = {}, set(), []
    for row in selection:
        module = row['weight'][:-len('.weight')]
        section = next((peft for key, peft in PEFT_SECTION.items() if module.endswith(key)), None)
        if section is None:
            raise AbductRefused(f'{module}: no PEFT section mapping')
        prefix = module[:-len(section)].rstrip('.')
        name = f'{prefix}.{section}'
        if mode == 'projection':
            if 'projection_row' not in row:
                raise AbductRefused(f'{row["weight"]}: no projection_row; re-run abduct()')
            tensors[f'{name}.lora_A.weight'] = row['projection_row'].reshape(1, -1).astype(np.float32)
            tensors[f'{name}.lora_B.weight'] = (-strength * row['u']).reshape(-1, 1).astype(np.float32)
            amplitude = strength
        else:
            sigma = row['sigma'] if mode == 'delta' else relative * row['base_norm']
            tensors[f'{name}.lora_A.weight'] = row['v'].reshape(1, -1).astype(np.float32)
            tensors[f'{name}.lora_B.weight'] = (strength * sigma * row['u']).reshape(-1, 1).astype(np.float32)
            amplitude = strength * sigma
        # PEFT records leaf module names here, and so does the engine's own target check.
        targets.add(section.rsplit('.', 1)[-1])
        table.append({'module': name, 'rank': 1, 'sigma': row['sigma'], 'strength': strength,
                      'mode': mode, 'amplitude': amplitude})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_safetensors(out / 'adapter_model.safetensors', list(tensors.items()))
    config = {
        'peft_type': 'LORA', 'r': 1, 'lora_alpha': alpha, 'lora_dropout': 0.0,
        'target_modules': sorted(targets), 'bias': 'none',
        'base_model_name_or_path': base_sha or 'xebit-checksum-not-given',
        'fan_in_fan_out': False, 'use_rslora': False,
        'note': (f'written by jdewitt.xebit_abduct ({mode} of the abducted direction); '
                 'scale applied at serve time is lora_alpha/r * --lora-scale'),
    }
    (out / 'adapter_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    return {'adapter': str(out / 'adapter_model.safetensors'), 'tensors': len(tensors),
            'modules': table}
