# SPDX-License-Identifier: AGPL-3.0-only
"""Build a tiny synthetic MoE GGUF with the repo's writer, for the per-expert check.

The fixture is deliberately small enough that every byte can be read and compared
in a second, and it carries BOTH storage layouts the edit path has to name:

  * ``blk.0.ffn_down_exps.weight``  a fused stack ``[experts, out, in]``
    (llama.cpp's layout, expert dim = logical dim 0);
  * ``blk.1.ffn_down_exps.weight``  a fused stack written ``[out, experts, in]``
    (gpt_oss's fused-transposed layout, expert dim = logical dim 1) — the case
    where reading ``shape[0]`` as the output width is wrong;
  * ``blk.2.ffn_down_exps.<e>.weight``  one 2-D tensor per expert, no expert dim;
  * ``blk.N.attn_output.weight`` and ``blk.N.ffn_down.weight`` ordinary 2-D
    writebacks, so the shared path is exercised in the same file;
  * ``blk.N.ffn_gate_inp.weight`` the router, whose output width IS the expert
    count and is how the artifact states its own count.

Tensors are written at Q8_0 by default (a real block codec with block boundaries
that the per-expert write set has to respect) and can be written F32 for a probe.

No model, no GPU: numpy + gguf-py only.
"""
from __future__ import annotations

import numpy as np

from jdewitt.quants import CODECS

HIDDEN = 64
FFN = 128
EXPERTS = 4
LAYERS = 3


def _pack(values, qtype):
    """Quantize a float32 flat array to ``qtype`` bytes; returns (bytes, block_els)."""
    block_bytes, block_els, quantize, _dequantize = CODECS[qtype]
    flat = np.ascontiguousarray(np.asarray(values, dtype=np.float32)).reshape(-1)
    pad = (-flat.size) % block_els
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])
    packed = np.asarray(quantize(flat), dtype=np.uint8).reshape(-1)
    return packed, block_els


def _add_quantized(writer, name, logical, qtype):
    """Add ``logical`` (a numpy array in ggufio LOGICAL order) at ``qtype``.

    gguf-py's writer takes packed bytes as ``(rows, bytes_per_row)`` with the
    LOGICAL innermost dim as the row length, and derives the rest of the ggml
    dims from those rows; the packed shape here is ``logical.shape[:-1] +
    (bytes_per_row,)``.
    """
    from gguf import GGMLQuantizationType

    packed, block_els = _pack(logical, qtype)
    row_len = int(logical.shape[-1])
    if row_len % block_els:
        raise ValueError(f'{name}: row width {row_len} is not a whole number of {qtype} blocks')
    bytes_per_row = row_len // block_els * CODECS[qtype][0]
    # gguf-py's raw path squeezes the BLOCK structure out of the last dim and
    # expands it back with `quant_shape_from_byte_shape`, so the packed shape is
    # the logical shape with its last dim replaced by bytes-per-row. The file's
    # stored dims come out equal to this logical shape; GGUFReader reads them
    # back reversed, which is the `logical = reversed(tensor.shape)` convention
    # every reader in this repo uses.
    raw_shape = tuple(int(x) for x in logical.shape[:-1]) + (bytes_per_row,)
    raw = packed.reshape(raw_shape)
    writer.add_tensor(name, raw, raw_shape=raw_shape,
                      raw_dtype=getattr(GGMLQuantizationType, qtype))


def _rgb(rng, shape):
    """A tensor with a clear value range, so a projection is visible in the bytes."""
    return (rng.standard_normal(shape).astype(np.float32) * 0.05)


def build(path, qtype='Q8_0', seed=17, layout='both'):
    """Write the fixture to ``path``; returns a dict of the logical tensors written.

    ``layout`` selects which expert layouts are present: ``both`` (the default
    proof fixture), ``stack`` or ``stack-transposed``. ``qtype`` is any codec in
    ``jdewitt.quants.CODECS`` that gguf-py can also write.
    """
    from gguf import GGUFWriter

    rng = np.random.default_rng(seed)
    written = {}
    writer = GGUFWriter(str(path), 'moefix')
    writer.add_uint32('moefix.expert_count', EXPERTS)
    writer.add_uint32('moefix.hidden', HIDDEN)
    writer.add_uint32('moefix.intermediate', FFN)

    def put(name, logical):
        _add_quantized(writer, name, logical, qtype)
        written[name] = np.array(logical, dtype=np.float32, copy=True)

    if layout in ('both', 'stack'):
        # llama.cpp layout: [experts, out, in]
        put('blk.0.ffn_down_exps.weight', _rgb(rng, (EXPERTS, HIDDEN, FFN)))
        put('blk.0.ffn_gate_exps.weight', _rgb(rng, (EXPERTS, FFN, HIDDEN)))
        put('blk.0.ffn_up_exps.weight', _rgb(rng, (EXPERTS, FFN, HIDDEN)))
    if layout in ('both', 'stack-transposed'):
        # gpt_oss fused-transposed layout: [out, experts, in]
        put('blk.1.ffn_down_exps.weight', _rgb(rng, (HIDDEN, EXPERTS, FFN)))
        put('blk.1.ffn_up_exps.weight', _rgb(rng, (FFN, EXPERTS, HIDDEN)))
    # One tensor per expert: no expert dim at all, so the whole tensor is the plane.
    for expert in range(EXPERTS):
        put(f'blk.2.ffn_down_exps.{expert}.weight', _rgb(rng, (HIDDEN, FFN)))

    for layer in range(LAYERS):
        put(f'blk.{layer}.attn_output.weight', _rgb(rng, (HIDDEN, HIDDEN)))
        put(f'blk.{layer}.ffn_down.weight', _rgb(rng, (HIDDEN, FFN * 2)))
        put(f'blk.{layer}.attn_norm.weight',
            np.abs(rng.standard_normal(HIDDEN)).astype(np.float32) + 0.5)
    # Routers: output width == expert count, one per layer that has experts.
    put('blk.0.ffn_gate_inp.weight', _rgb(rng, (EXPERTS, HIDDEN)))
    put('blk.1.ffn_gate_inp.weight', _rgb(rng, (EXPERTS, HIDDEN)))
    put('blk.2.ffn_gate_inp.weight', _rgb(rng, (EXPERTS, HIDDEN)))

    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return written


def build_axes(path, *, space='output', coverage=None, expert_count=None,
               format='json', kind='ffn_down', experts=(1, 3), seed=23, rank=1):
    """Write a per-expert axis file fitted against :func:`build`'s fixture.

    The directions are random orthonormal vectors of the width each expert's
    plane needs, so the edit is a real projection and its removal is checkable
    to float32 precision. ``coverage`` and ``expert_count`` are written verbatim
    so the loading path's refusal of an incomplete or mismatched file is
    exercised against a real file, not a dict built in a test.
    """
    import json

    rng = np.random.default_rng(seed)

    def basis(width):
        if rank == 1:
            vector = rng.standard_normal(width)
            return (vector / np.linalg.norm(vector)).astype(np.float32)
        q, _r = np.linalg.qr(rng.standard_normal((width, rank)))
        return np.ascontiguousarray(q[:, :rank].T.astype(np.float32))

    down_width = HIDDEN if space == 'output' else FFN
    payload = {'schema': 'jdewitt-moe-axes-v1', 'space': space,
               'coverage': coverage if coverage is not None else 'all',
               'experts': {}}
    if expert_count is not None:
        payload['expert_count'] = int(expert_count)
    for layer, width in ((0, down_width), (1, down_width)):
        payload['experts'][str(layer)] = {
            kind: {str(expert): basis(width).round(6).tolist() for expert in experts}}
    if format == 'json':
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, sort_keys=True)
        return payload
    meta = {key: value for key, value in payload.items() if key != 'experts'}
    arrays = {'meta': np.array(json.dumps(meta, sort_keys=True))}
    for layer, kinds in payload['experts'].items():
        for tensor_kind, by_expert in kinds.items():
            for expert, vector in by_expert.items():
                arrays[f'e.{layer}.{tensor_kind}.{expert}'] = np.asarray(vector, dtype=np.float32)
    np.savez(path, **arrays)
    return payload
