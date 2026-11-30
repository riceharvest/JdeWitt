# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic GGUF fixtures for the MLA and hybrid layouts.

A layout declaration is only worth what it can be checked against, and no
DeepSeek-V2/V3 or Qwen3-Next checkpoint is small enough to keep in a repo. These
fixtures are real GGUF v3 files written by the project's own writer
(:func:`jdewitt.ggufio.write_gguf`), carrying the exact tensor names and ne-order
dims llama.cpp's ``create_tensor`` calls ask for, at toy widths. The header keys
are the ones a converter writes, so the width rules in :mod:`jdewitt.layouts`
resolve from the header and not from the toy numbers.

Two variants exist per family, deliberately:

  * ``with_header`` — every hyperparameter a converter emits is present.
  * ``headerless`` — only ``general.architecture``, so the width rules have to
    derive their numbers from the tensor table. That is the path a real
    hand-trimmed artifact takes, and a fixture that always carried the header
    would never exercise it.

``broken`` builders exist next to the honest ones and remove one declared tensor
or skew one declared width, so the read-side check can be shown to fail with the
exact name instead of a summary. A check that cannot fail proves nothing.

The toy geometry is chosen so no two widths coincide where a rule could confuse
them: hidden is 64 while the MLA query output is 96 (6 heads x 16) and the
fused ``attn_kv_b`` output is 144 (6 x 24).
"""
from __future__ import annotations

import re

import numpy as np

from .ggufio import write_gguf

# --- toy geometry ------------------------------------------------------------
MLA = {
    'hidden': 64,
    'n_head': 6,
    'qk_nope': 8,
    'qk_rope': 8,
    'v_head': 16,
    'kv_lora_rank': 24,
    'q_lora_rank': 16,
    'n_ff': 96,
    'n_ff_exp': 32,
    'n_expert': 4,
    'n_expert_shared': 1,
    'n_vocab': 128,
    'dense_lead': 1,
    'layers': 3,
}

HYBRID = {
    'hidden': 64,
    'n_head': 4,
    'head_dim': 16,
    'n_head_kv': 2,
    'ssm_state': 16,
    'ssm_group': 2,
    'ssm_dt_rank': 4,
    'conv_kernel': 4,
    'n_ff': 96,
    'n_ff_exp': 32,
    'n_expert': 4,
    'n_vocab': 128,
    'layers': 4,
    'recurrent': (True, False, True, False),
}


def _break(tensors, drop, skew):
    """Apply ``drop``/``skew`` breakage to a tensor list for the negative tests.

    ``drop`` names one tensor without its ``.weight`` suffix. ``{layer}`` is
    expanded to every layer the fixture has (``{layer:1}`` picks one), so a test
    can remove a name from every block the way a converter dropping a field
    would, or from exactly one block the way a hand-trimmed file would.
    ``skew`` is ``(name, dims)`` and writes that name at the given wrong dims.
    Both raise when their target is absent: a breakage that silently did nothing
    would turn a negative control into a passing test for the wrong reason.
    """
    def expand(template):
        if not template:
            return []
        if '{layer' not in template:
            return [template]
        # '{layer}' -> every layer present; '{layer:N}' -> layer N only.
        head, tail = template.split('{layer', 1)
        spec, rest = tail.split('}', 1)
        fixed = spec.split(':')[-1] if ':' in spec else ''
        if fixed.isdigit():
            layers = [int(fixed)]
        else:
            layers = sorted({int(match.group(1))
                             for match in (re.match(r'^blk\.(\d+)\.', row[0]) for row in tensors)
                             if match})
        return [f'{head}{layer}{rest}' for layer in layers]

    def named(template):
        return [name if name.endswith(('.weight', '.bias')) else name + '.weight'
                for name in expand(template)]

    out = list(tensors)
    if drop is not None:
        targets = set(named(drop))
        found = {row[0] for row in out} & targets
        if not found:
            raise ValueError(f'drop target {sorted(targets)} is not in the fixture')
        out = [row for row in out if row[0] not in targets]
    if skew is not None:
        template, dims = skew
        targets = set(named(template))
        replaced = set()
        for index, row in enumerate(out):
            if row[0] in targets:
                out[index] = _tensor(row[0], dims, 999)
                replaced.add(row[0])
        if not replaced:
            raise ValueError(f'skew target {sorted(targets)} is not in the fixture')
    return out


def _tensor(name, dims, seed):
    """One float32 tensor as write_gguf wants it: (name, dims, dtype_id, bytes)."""
    array = np.random.RandomState(seed).standard_normal(tuple(dims)).astype(np.float32)
    return (name, tuple(int(d) for d in dims), 0, np.ascontiguousarray(array).reshape(-1).tobytes())


def _dense_ffn(g, layer, seed, rows=('ffn_gate', 'ffn_down', 'ffn_up')):
    out = []
    n_ff = g['n_ff']
    hidden = g['hidden']
    for row in rows:
        if row == 'ffn_down':
            out.append(_tensor(f'blk.{layer}.ffn_down.weight', (n_ff, hidden), seed))
        else:
            out.append(_tensor(f'blk.{layer}.{row}.weight', (hidden, n_ff), seed))
        seed += 1
    return out


def _moe_ffn(g, layer, seed, shared=True):
    """Fused expert tensors: llama.cpp's (in, out, experts) ne order."""
    hidden, n_ff, n_expert = g['hidden'], g['n_ff_exp'], g['n_expert']
    out = [
        _tensor(f'blk.{layer}.ffn_gate_inp.weight', (hidden, n_expert), seed),
        _tensor(f'blk.{layer}.ffn_gate_exps.weight', (hidden, n_ff, n_expert), seed + 1),
        _tensor(f'blk.{layer}.ffn_up_exps.weight', (hidden, n_ff, n_expert), seed + 2),
        _tensor(f'blk.{layer}.ffn_down_exps.weight', (n_ff, hidden, n_expert), seed + 3),
    ]
    seed += 4
    if shared:
        n_shared = g['n_ff_exp'] * g['n_expert_shared']
        out += [
            _tensor(f'blk.{layer}.ffn_gate_shexp.weight', (hidden, n_shared), seed),
            _tensor(f'blk.{layer}.ffn_up_shexp.weight', (hidden, n_shared), seed + 1),
            _tensor(f'blk.{layer}.ffn_down_shexp.weight', (n_shared, hidden), seed + 2),
        ]
    return out


def _mla_header(g, with_header):
    if not with_header:
        return {'general.architecture': 'deepseek2',
                'general.name': 'mla-fixture-headerless',
                'deepseek2.block_count': g['layers']}
    return {
        'general.architecture': 'deepseek2',
        'general.name': 'mla-fixture',
        'deepseek2.block_count': g['layers'],
        'deepseek2.embedding_length': g['hidden'],
        'deepseek2.attention.head_count': g['n_head'],
        'deepseek2.attention.kv_lora_rank': g['kv_lora_rank'],
        'deepseek2.attention.q_lora_rank': g['q_lora_rank'],
        'deepseek2.attention.key_length_mla': g['qk_nope'] + g['qk_rope'],
        'deepseek2.attention.value_length_mla': g['v_head'],
        # The converter also states the MQA view: key_length is the compressed
        # latent plus the rope part, value_length the latent alone.
        'deepseek2.attention.key_length': g['kv_lora_rank'] + g['qk_rope'],
        'deepseek2.attention.value_length': g['kv_lora_rank'],
        'deepseek2.rope.dimension_count': g['qk_rope'],
        'deepseek2.expert_count': g['n_expert'],
        'deepseek2.expert_shared_count': g['n_expert_shared'],
        'deepseek2.expert_feed_forward_length': g['n_ff_exp'],
        'deepseek2.feed_forward_length': g['n_ff'],
        'deepseek2.leading_dense_block_count': g['dense_lead'],
        'deepseek2.attention.layer_norm_rms_epsilon': 1e-6,
    }


def mla_tensors(g=None, *, split_kv=False, dense_only=False):
    """Every tensor the MLA declaration names, in llama.cpp's ne order."""
    g = dict(MLA if g is None else g)
    tensors = [_tensor('token_embd.weight', (g['hidden'], g['n_vocab']), 1),
               _tensor('output_norm.weight', (g['hidden'],), 2)]
    head_k = g['qk_nope'] + g['qk_rope']
    for layer in range(g['layers']):
        seed = 10 + layer * 20
        tensors += [
            _tensor(f'blk.{layer}.attn_norm.weight', (g['hidden'],), seed),
            _tensor(f'blk.{layer}.attn_q_a_norm.weight', (g['q_lora_rank'],), seed + 1),
            _tensor(f'blk.{layer}.attn_kv_a_norm.weight', (g['kv_lora_rank'],), seed + 2),
            _tensor(f'blk.{layer}.attn_q_a.weight', (g['hidden'], g['q_lora_rank']), seed + 3),
            _tensor(f'blk.{layer}.attn_q_b.weight', (g['q_lora_rank'], g['n_head'] * head_k), seed + 4),
            _tensor(f'blk.{layer}.attn_kv_a_mqa.weight',
                    (g['hidden'], g['kv_lora_rank'] + g['qk_rope']), seed + 5),
            _tensor(f'blk.{layer}.attn_output.weight', (g['n_head'] * g['v_head'], g['hidden']), seed + 6),
            _tensor(f'blk.{layer}.ffn_norm.weight', (g['hidden'],), seed + 7),
        ]
        if split_kv:
            # Absorption path: wk_b ne = (qk_nope, kv_lora, n_head);
            # wv_b ne = (kv_lora, v_head, n_head).
            tensors += [
                _tensor(f'blk.{layer}.attn_k_b.weight',
                        (g['qk_nope'], g['kv_lora_rank'], g['n_head']), seed + 8),
                _tensor(f'blk.{layer}.attn_v_b.weight',
                        (g['kv_lora_rank'], g['v_head'], g['n_head']), seed + 9),
            ]
        else:
            tensors.append(_tensor(f'blk.{layer}.attn_kv_b.weight',
                                   (g['kv_lora_rank'],
                                    g['n_head'] * (g['qk_nope'] + g['v_head'])), seed + 8))
        if dense_only or layer < g['dense_lead']:
            tensors += _dense_ffn(g, layer, seed + 10)
        else:
            tensors += _moe_ffn(g, layer, seed + 10)
    return tensors


def write_mla(path, *, with_header=True, split_kv=False, dense_only=False,
              drop=None, skew=None, geometry=None):
    """Write an MLA fixture. ``drop``/``skew`` break it for the negative tests.

    ``drop`` is a tensor name without its ``.weight`` suffix and ``{layer}`` or a
    concrete layer, e.g. ``'blk.1.attn_kv_b'``; ``skew`` is ``(name, dims)`` and
    writes that name at the given (wrong) dims instead of its declared ones.
    """
    g = dict(MLA if geometry is None else geometry)
    tensors = mla_tensors(g, split_kv=split_kv, dense_only=dense_only)
    tensors = _break(tensors, drop, skew)
    write_gguf(path, _mla_header(g, with_header), tensors)
    return {'path': str(path), 'tensors': len(tensors), 'family': 'mla',
            'header': bool(with_header), 'split_kv': split_kv}


def _hybrid_header(g, with_header):
    base = {'general.architecture': 'qwen3next',
            'general.name': 'hybrid-fixture' if with_header else 'hybrid-fixture-headerless',
            'qwen3next.block_count': g['layers']}
    if not with_header:
        return base
    key_dim = g['ssm_group'] * g['ssm_state']
    value_dim = g['ssm_dt_rank'] * g['ssm_state']
    base.update({
        'qwen3next.embedding_length': g['hidden'],
        'qwen3next.attention.head_count': g['n_head'],
        'qwen3next.attention.head_count_kv': g['n_head_kv'],
        'qwen3next.attention.key_length': g['head_dim'],
        'qwen3next.attention.value_length': g['head_dim'],
        'qwen3next.rope.dimension_count': g['head_dim'],
        'qwen3next.attention.recurrent_layers': [bool(x) for x in g['recurrent']],
        'qwen3next.ssm.conv_kernel': g['conv_kernel'],
        'qwen3next.ssm.inner_size': value_dim,
        'qwen3next.ssm.state_size': g['ssm_state'],
        'qwen3next.ssm.time_step_rank': g['ssm_dt_rank'],
        'qwen3next.ssm.group_count': g['ssm_group'],
        'qwen3next.expert_count': g['n_expert'],
        'qwen3next.expert_feed_forward_length': g['n_ff_exp'],
        'qwen3next.feed_forward_length': g['n_ff'],
        'qwen3next.full_attention_interval': 2,
        'qwen3next.attention.layer_norm_rms_epsilon': 1e-6,
    })
    # key_dim/value_dim are not GGUF keys; kept only for the docstring maths.
    del key_dim
    return base


def hybrid_tensors(g=None, *, with_qkvz_spelling=True):
    """Every tensor the hybrid declaration names, in llama.cpp's ne order."""
    g = dict(HYBRID if g is None else g)
    tensors = [_tensor('token_embd.weight', (g['hidden'], g['n_vocab']), 1),
               _tensor('output_norm.weight', (g['hidden'],), 2)]
    key_dim = g['ssm_group'] * g['ssm_state']
    value_dim = g['ssm_dt_rank'] * g['ssm_state']
    conv_dim = key_dim * 2 + value_dim
    for layer in range(g['layers']):
        seed = 10 + layer * 20
        tensors += [_tensor(f'blk.{layer}.attn_norm.weight', (g['hidden'],), seed),
                    _tensor(f'blk.{layer}.post_attention_norm.weight', (g['hidden'],), seed + 1)]
        if g['recurrent'][layer]:
            tensors += [
                _tensor(f'blk.{layer}.attn_qkv.weight', (g['hidden'], key_dim * 2 + value_dim), seed + 2),
                _tensor(f'blk.{layer}.attn_gate.weight', (g['hidden'], value_dim), seed + 3),
                _tensor(f'blk.{layer}.ssm_conv1d.weight', (g['conv_kernel'], conv_dim), seed + 4),
                _tensor(f'blk.{layer}.ssm_dt.bias', (g['ssm_dt_rank'],), seed + 5),
                _tensor(f'blk.{layer}.ssm_a', (g['ssm_dt_rank'],), seed + 6),
                _tensor(f'blk.{layer}.ssm_norm.weight', (g['ssm_state'],), seed + 7),
                _tensor(f'blk.{layer}.ssm_out.weight', (value_dim, g['hidden']), seed + 8),
            ]
        else:
            tensors += [
                _tensor(f'blk.{layer}.attn_q.weight',
                        (g['hidden'], g['n_head'] * g['head_dim'] * 2), seed + 2),
                _tensor(f'blk.{layer}.attn_k.weight',
                        (g['hidden'], g['n_head_kv'] * g['head_dim']), seed + 3),
                _tensor(f'blk.{layer}.attn_v.weight',
                        (g['hidden'], g['n_head_kv'] * g['head_dim']), seed + 4),
                _tensor(f'blk.{layer}.attn_q_norm.weight', (g['head_dim'],), seed + 5),
                _tensor(f'blk.{layer}.attn_k_norm.weight', (g['head_dim'],), seed + 6),
                _tensor(f'blk.{layer}.attn_output.weight',
                        (g['n_head'] * g['head_dim'], g['hidden']), seed + 7),
            ]
        tensors += [_tensor(f'blk.{layer}.ffn_norm.weight', (g['hidden'],), seed + 9)]
        tensors += _moe_ffn(g, layer, seed + 10, shared=False)
    return tensors


def write_hybrid(path, *, with_header=True, drop=None, skew=None, geometry=None,
                 both_kinds=True):
    """Write a hybrid fixture; ``drop``/``skew`` break it for the negative tests."""
    g = dict(HYBRID if geometry is None else geometry)
    if not both_kinds:
        g['recurrent'] = tuple(False for _ in g['recurrent'])
    tensors = hybrid_tensors(g)
    tensors = _break(tensors, drop, skew)
    write_gguf(path, _hybrid_header(g, with_header), tensors)
    return {'path': str(path), 'tensors': len(tensors), 'family': 'hybrid',
            'header': bool(with_header), 'both_kinds': both_kinds}


# The full fixture set a check script builds. Names are stable so the report and
# MLA-HYBRID.md can cite them.
FIXTURES = (
    ('mla-fused-headered', 'mla',
     {'with_header': True, 'split_kv': False}, True),
    ('mla-fused-headerless', 'mla',
     {'with_header': False, 'split_kv': False}, True),
    ('mla-split-kv-fused-moe', 'mla',
     {'with_header': True, 'split_kv': True}, True),
    ('mla-dense-only', 'mla',
     {'with_header': True, 'dense_only': True}, True),
    ('mla-missing-kv-a-norm', 'mla',
     {'with_header': True, 'drop': 'blk.{layer}.attn_kv_a_norm'}, False),
    ('mla-skewed-q-b', 'mla',
     {'with_header': True, 'skew': ('blk.{layer}.attn_q_b', (16, 64))}, False),
    ('hybrid-linear-full-headered', 'hybrid',
     {'with_header': True}, True),
    ('hybrid-linear-full-headerless', 'hybrid',
     {'with_header': False}, True),
    ('hybrid-fused-moe-skewed-ssm-out', 'hybrid',
     {'with_header': True, 'skew': ('blk.{layer}.ssm_out', (64, 32))}, False),
    ('hybrid-single-kind', 'hybrid',
     {'with_header': True, 'both_kinds': False}, False),
    # A hybrid that keeps its FFN writebacks but loses the SSM one is not a
    # hybrid an edit can reach: this fixture exists so the check cannot report the
    # whole linear block as "optional absent" and call it verified.
    ('hybrid-no-ssm-out', 'hybrid',
     {'with_header': True, 'drop': 'blk.{layer}.ssm_out'}, False),
    ('mla-no-kv-a-mqa', 'mla',
     {'with_header': True, 'drop': 'blk.{layer}.attn_kv_a_mqa'}, False),
)


def build_family(family, out_dir, **options):
    """Write one fixture into ``out_dir``; returns the writer's report."""
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = options.pop('name', f'{family}-fixture')
    path = out_dir / f'{name}.gguf'
    writer = write_mla if family == 'mla' else write_hybrid
    return writer(path, **options)


def build_all(out_dir):
    """Write every fixture in :data:`FIXTURES`; returns [{name, family, path, ok}]."""
    from pathlib import Path
    from .layouts import verify_read
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, family, options, expect_pass in FIXTURES:
        path = out_dir / f'{name}.gguf'
        writer = write_mla if family == 'mla' else write_hybrid
        written = writer(path, **options)
        report = verify_read(family, path)
        rows.append({'name': name, 'family': family, 'expect_pass': expect_pass,
                     'path': written['path'], 'tensors': written['tensors'],
                     'ok': report['ok'], 'refusal': report.get('refusal'),
                     'lays_out_as_expected': report['ok'] is expect_pass})
    return rows
