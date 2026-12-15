# SPDX-License-Identifier: AGPL-3.0-or-later
"""XeBit safetensors as an artifact this tree can read: geometry, then float32.

Everything else here treats an artifact as a set of residual-write projections read
as float32 (``twin - base`` per tensor, SVD per tensor). A GGUF supplies that through
``ggufgeom``/``quants``; a XeBit checkpoint supplies it through ``<m>.i8_weight`` /
``<m>.i8_scale`` pairs, and the dense half of a XeBit checkpoint is stored **rotated**:

  int8_had128  w'[n] = FWHT128(signs_k * w[n]) per 128-wide K block, one symmetric
               scale per row (``i8_scale`` is F32 [N]); the runtime feeds
               FWHT128(signs_k * x) into the same dot product.
  int8_g128    w[n][k] * scale[n][k // 128], no rotation (``i8_scale`` is F32 [N, K/128]).

So a float32 read has to undo the scale *and* the rotation. A direction fitted on the
stored bytes without undoing them is a direction in a basis the served weights are not
in, and it would still pass every shape check. ``hadamard_signs`` reproduces the sign
vector from ``quantization_config.had_seed`` (std::mt19937, seed = had_seed*100003 + K)
and verifies it against the per-width sha256 the checkpoint publishes, so a mismatch
fails closed instead of silently rotating by the wrong signs.

Read-only: nothing here writes to a checkpoint. The edit that consumes these weights is
a runtime PEFT adapter (``lora.py``), which the engine applies on activations, so no
quantized byte is rewritten and the artifact stays byte-identical.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

__all__ = ['SCHEMA', 'XebitRefused', 'quantization_config', 'module_table',
           'weight_shapes', 'writeback_targets', 'read_float32', 'hadamard_signs',
           'inspect']

SCHEMA = 'jdewitt.xebit-inspect/1'

# Safetensors dtypes a XeBit checkpoint may carry, and the numpy view over each.
ST_DTYPES = {'I8': np.int8, 'I16': np.int16, 'I32': np.int32, 'U8': np.uint8,
             'F32': np.float32, 'F16': np.float16, 'BF16': None}

# Suffixes that make a module a residual-write projection (same canonical set the
# GGUF-side discovery and capture.py use).
WRITEBACK_SUFFIXES = ('o_proj', 'out_proj', 'down_proj', 'ssm_out', 'w2')

# Stored weight-kind suffixes this reader understands; anything else is reported.
TENSOR_KINDS = ('i8_weight', 'i8_scale', 'q_pack', 'u_pack', 'd_row', 'weight')
GROUP = 128


class XebitRefused(Exception):
    """A XeBit checkpoint this reader will not guess about."""

    code = 'XEBIT_REFUSED'

    def __init__(self, detail, **fields):
        super().__init__(detail)
        self.detail = detail
        self.fields = fields


class _Mt19937:
    """std::mt19937, which is the C++ reference MT19937 and not numpy's seeding."""

    N, M = 624, 397
    MATRIX_A, UPPER, LOWER = 0x9908B0DF, 0x80000000, 0x7FFFFFFF

    def __init__(self, seed):
        self.mt = [0] * self.N
        self.index = self.N
        self.mt[0] = seed & 0xFFFFFFFF
        for i in range(1, self.N):
            prev = self.mt[i - 1]
            self.mt[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF

    def _twist(self):
        for i in range(self.N):
            y = (self.mt[i] & self.UPPER) | (self.mt[(i + 1) % self.N] & self.LOWER)
            nxt = self.mt[(i + self.M) % self.N]
            value = y >> 1
            if y & 1:
                value ^= self.MATRIX_A
            self.mt[i] = nxt ^ value
        self.index = 0

    def next(self):
        if self.index >= self.N:
            self._twist()
        y = self.mt[self.index]
        self.index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        return y ^ (y >> 18)


def _sha256_hex(data):
    return hashlib.sha256(bytes(data)).hexdigest()


def hadamard_signs(k, config):
    """The int8 sign vector the cutter used for width ``k``, verified against its sha256.

    ``quantization_config.hadamard_sign_sha256`` is keyed by width on a Qwen4 XeBit
    checkpoint; a checkpoint that publishes no hash for this width is refused, because
    the alternative is rotating by signs nothing can check.
    """
    if k <= 0 or k % GROUP:
        raise XebitRefused(f'sign width {k} is not a positive multiple of {GROUP}')
    seed = config.get('had_seed')
    if not isinstance(seed, int):
        raise XebitRefused('quantization_config.had_seed is missing', seed=seed)
    hashes = config.get('hadamard_sign_sha256') or {}
    expected = hashes.get(str(k)) if isinstance(hashes, dict) else None
    if not isinstance(expected, str) or len(expected) != 64:
        raise XebitRefused(f'no hadamard_sign_sha256 declared for width {k}',
                           available=sorted(hashes) if isinstance(hashes, dict) else None)
    generator = _Mt19937((seed * 100003 + k) & 0xFFFFFFFF)
    signs = np.array([(generator.next() & 1) * 2 - 1 for _ in range(k)], dtype=np.int8)
    got = _sha256_hex(signs.tobytes())
    if got != expected.lower():
        raise XebitRefused(f'sign vector for width {k} hashes to {got}, checkpoint says '
                           f'{expected.lower()}', width=k, seed=seed)
    return signs


def _fwht_orthonormal(block):
    """FWHT over the last axis, orthonormal (its own inverse), on a copy.

    Leading axes are flattened so this holds for one row, a stack of groups, or any
    shape whose last axis is the transform width; a 2-D-only butterfly silently
    permuted anything else.
    """
    out = np.array(block, dtype=np.float32, copy=True)
    length = out.shape[-1]
    if length & (length - 1):
        raise XebitRefused(f'FWHT width {length} is not a power of two')
    flat = out.reshape(-1, length)
    step = 1
    while step < length:
        view = flat.reshape(-1, length // (2 * step), 2, step)
        low = view[:, :, 0, :].copy()
        high = view[:, :, 1, :].copy()
        view[:, :, 0, :] = low + high
        view[:, :, 1, :] = low - high
        step *= 2
    return flat.reshape(out.shape) / np.sqrt(length)


def _shard_header(path):
    with open(path, 'rb') as handle:
        head = handle.read(8)
        if len(head) < 8:
            raise XebitRefused(f'{path}: shorter than one safetensors header length')
        length = struct.unpack('<Q', head)[0]
        if length == 0 or length > 1 << 30:
            raise XebitRefused(f'{path}: implausible safetensors header length {length}')
        header = json.loads(handle.read(length))
    if not isinstance(header, dict):
        raise XebitRefused(f'{path}: safetensors header is not an object')
    return header, 8 + length


class _Shards:
    """Lazily mmapped shards, so one tensor is one slice and nothing is read twice."""

    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        index = self.dir / 'model.safetensors.index.json'
        if index.is_file():
            self.weight_map = json.loads(index.read_text())['weight_map']
        else:
            single = self.dir / 'model.safetensors'
            if not single.is_file():
                raise XebitRefused(f'{model_dir}: neither model.safetensors.index.json nor '
                                   'model.safetensors is present')
            self.weight_map = {}
        self._headers = {}

    def files(self):
        return sorted(set(self.weight_map.values()))

    def header(self, shard):
        if shard not in self._headers:
            self._headers[shard] = _shard_header(self.dir / shard)[0]
        return self._headers[shard]

    def names(self):
        if self.weight_map:
            return sorted(self.weight_map)
        names = []
        for shard in sorted(p.name for p in self.dir.glob('*.safetensors')):
            names.extend(n for n in self.header(shard) if n != '__metadata__')
        return sorted(names)

    def shard_of(self, name):
        if self.weight_map:
            if name not in self.weight_map:
                raise XebitRefused(f'{name} is not in the checkpoint index')
            return self.weight_map[name]
        for shard in sorted(p.name for p in self.dir.glob('*.safetensors')):
            if name in self.header(shard):
                return shard
        raise XebitRefused(f'{name} is not in any shard of {self.dir}')

    def tensor(self, name):
        """One tensor as a numpy copy, or its dtype name when this reader has no view."""
        shard = self.shard_of(name)
        info = self.header(shard).get(name)
        if not isinstance(info, dict):
            raise XebitRefused(f'{name}: no safetensors entry in {shard}')
        dtype = info.get('dtype')
        view = ST_DTYPES.get(dtype)
        shape = tuple(int(x) for x in info['shape'])
        start, end = (int(x) for x in info['data_offsets'])
        base = _shard_header(self.dir / shard)[1]
        expected = int(np.prod(shape)) * np.dtype(view).itemsize if view is not None else None
        if expected is not None and end - start != expected:
            raise XebitRefused(f'{name}: {end - start} bytes for {shape} of {dtype}')
        if view is None:
            return dtype, shape, None
        array = np.fromfile(self.dir / shard, dtype=view, count=int(np.prod(shape)),
                            offset=base + start)
        return dtype, shape, array.reshape(shape)


def quantization_config(model_dir):
    """``config.json``'s quantization block, refused unless it is one this reader knows."""
    path = Path(model_dir) / 'config.json'
    if not path.is_file():
        raise XebitRefused(f'{model_dir}: no config.json')
    config = json.loads(path.read_text())
    quant = config.get('quantization_config')
    if not isinstance(quant, dict):
        raise XebitRefused(f'{model_dir}: no quantization_config; not a quantized checkpoint')
    version = quant.get('format_version')
    if version != 'xebit_qwen4/1':
        raise XebitRefused(f'{model_dir}: format_version {version!r} is not xebit_qwen4/1')
    return config, quant


def _int8_layout(quant):
    """(group_size, had_block) for the dense int8 half, refused unless it is one known pair."""
    int8 = quant.get('int8')
    if not isinstance(int8, dict):
        raise XebitRefused('quantization_config.int8 is missing; cannot tell g128 from had128')
    group = int8.get('group_size')
    had = int8.get('had_block')
    if (group, had) == (GROUP, 0):
        return 'int8_g128', GROUP, 0
    if (group, had) == (0, GROUP):
        return 'int8_had128', 0, GROUP
    raise XebitRefused(f'int8 layout group_size={group} had_block={had} is not '
                       'int8_g128 (128, 0) or int8_had128 (0, 128)')


def module_table(model_dir):
    """Every ``<module>`` carried as ``i8_weight``(+``i8_scale``), with its declared shapes."""
    _, quant = quantization_config(model_dir)
    layout, group, had = _int8_layout(quant)
    shards = _Shards(model_dir)
    names = shards.names()
    modules = {}
    for name in names:
        if not name.endswith('.i8_weight'):
            continue
        module = name[:-len('.i8_weight')]
        dtype, shape, _ = shards.tensor(name)
        if dtype != 'I8':
            raise XebitRefused(f'{name}: i8_weight dtype is {dtype}, expected I8')
        if len(shape) != 2:
            raise XebitRefused(f'{name}: i8_weight shape {shape} is not 2-D')
        scale_name = module + '.i8_scale'
        if scale_name not in names:
            raise XebitRefused(f'{module}: i8_weight without i8_scale')
        sdtype, sshape, _ = shards.tensor(scale_name)
        if sdtype != 'F32':
            raise XebitRefused(f'{scale_name}: dtype is {sdtype}, expected F32')
        out_features, in_features = shape
        if in_features % GROUP:
            raise XebitRefused(f'{module}: K={in_features} is not a multiple of {GROUP}')
        expected = (out_features, in_features // GROUP) if layout == 'int8_g128' else (out_features,)
        if tuple(sshape) != expected:
            raise XebitRefused(f'{scale_name}: shape {tuple(sshape)} is not {expected} for {layout}')
        modules[module] = {'out_features': out_features, 'in_features': in_features,
                           'layout': layout, 'weight': name, 'scale': scale_name}
    if not modules:
        raise XebitRefused(f'{model_dir}: no i8_weight modules; this is not a XeBit dense checkpoint')
    return modules


def weight_shapes(model_dir):
    """``{tensor name: (out, in)}`` for every dense int8 module, named as the artifact names it.

    The name keeps the checkpoint's own dotted path (``model.language_model.layers.3.self_attn.
    o_proj.weight``), because a downstream edit is pinned to this artifact and must say so.
    """
    return {record['weight'][:-len('.i8_weight')] + '.weight':
            (record['out_features'], record['in_features'])
            for record in module_table(model_dir).values()}


def writeback_targets(model_dir):
    """The dense residual-write modules, by the same suffix set the GGUF side uses."""
    out = {}
    for module, record in module_table(model_dir).items():
        suffix = module.rsplit('.', 1)[-1]
        if suffix in WRITEBACK_SUFFIXES:
            out[module + '.weight'] = (record['out_features'], record['in_features'])
    return out


def read_float32(model_dir, weight_name, *, config=None, quant=None, signs=None):
    """The true (unrotated, unscaled) float32 weight a XeBit module stores.

    ``weight_name`` is the artifact's own name ending in ``.weight``; the module keeps its
    ``i8_weight``/``i8_scale`` pair. The returned array is ``[out_features, in_features]``.
    """
    if not weight_name.endswith('.weight'):
        raise XebitRefused(f'{weight_name}: expected a .weight name')
    module = weight_name[:-len('.weight')]
    config = config or quantization_config(model_dir)[0]
    quant = quant or quantization_config(model_dir)[1]
    layout, _group, had = _int8_layout(quant)
    shards = _Shards(model_dir)
    wdtype, wshape, weights = shards.tensor(module + '.i8_weight')
    sdtype, sshape, scale = shards.tensor(module + '.i8_scale')
    if wdtype != 'I8' or sdtype != 'F32':
        raise XebitRefused(f'{module}: dtypes {wdtype}/{sdtype} are not I8/F32')
    values = weights.astype(np.float32)
    if layout == 'int8_g128':
        grouped = values.reshape(values.shape[0], values.shape[1] // GROUP, GROUP)
        return (grouped * scale.astype(np.float32)[:, :, None]).reshape(values.shape)
    if had != GROUP:
        raise XebitRefused(f'{module}: had_block {had} is not {GROUP}')
    vector = signs if signs is not None else hadamard_signs(values.shape[1], quant)
    rotated = values * scale.astype(np.float32)[:, None]
    blocks = rotated.reshape(rotated.shape[0], rotated.shape[1] // GROUP, GROUP)
    restored = _fwht_orthonormal(blocks).reshape(rotated.shape)
    return restored * vector.astype(np.float32)[None, :]


def gdn_k_block_map(blocks):
    """Checkpoint block ``i`` of a GDN ``out_proj`` against the GGUF's block ``map[i]``.

    Measured, not assumed: on layers 0-2 every 128-wide K block of
    ``linear_attn.out_proj`` matches exactly one block of the GGUF's ``ssm_out`` at
    |cos| >= 0.9997, and the pairing is ``[0, n/2, 1, n/2+1, ...]`` — the two halves of
    the K axis interleaved. The rotation itself is block-local, so the reorder is the
    whole difference between the two files; without it every direction fitted on the
    GDN third of the writeback set would be fitted across the wrong K channels.
    """
    if blocks < 2 or blocks % 2:
        raise XebitRefused(f'GDN block count {blocks} is not an even count >= 2')
    half = blocks // 2
    return np.array([(i % 2) * half + i // 2 for i in range(blocks)], dtype=np.int64)


def gdn_out_proj_from_gguf(matrix, blocks=None):
    """Reorder a GGUF ``ssm_out`` row into the checkpoint's K order.

    The checkpoint is canonical: its order is the order the served activations arrive
    in, so a twin's tensor is converted to it and never the other way round.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise XebitRefused(f'expected a 2-D GDN out_proj, got shape {matrix.shape}')
    n, k = matrix.shape
    blocks = blocks or max(2, min(k // GROUP, 32))
    if k % blocks:
        raise XebitRefused(f'K={k} is not divisible by {blocks} blocks')
    width = k // blocks
    return matrix.reshape(n, blocks, width)[:, gdn_k_block_map(blocks), :].reshape(n, k)


def inspect(model_dir):
    """One JSON-able report: what the checkpoint declares and what this reader found."""
    config, quant = quantization_config(model_dir)
    layout, group, had = _int8_layout(quant)
    modules = module_table(model_dir)
    shards = _Shards(model_dir)
    names = shards.names()
    kinds = {}
    for name in names:
        tail = name.rsplit('.', 1)[-1]
        kinds[tail] = kinds.get(tail, 0) + 1
    targets = writeback_targets(model_dir)
    sign_widths = {}
    for width in sorted({record['in_features'] for record in modules.values()}):
        signs = hadamard_signs(width, quant) if had else None
        sign_widths[str(width)] = (_sha256_hex(signs.tobytes()) if signs is not None else None)
    return {
        'schema': SCHEMA,
        'artifact': str(model_dir),
        'format_version': quant.get('format_version'),
        'tier': quant.get('tier') or quant.get('xebit_tier'),
        'quant_method': quant.get('quant_method'),
        'dense_layout': layout,
        'group_size': group,
        'had_block': had,
        'had_seed': quant.get('had_seed'),
        'hidden_size': (config.get('text_config') or {}).get('hidden_size'),
        'layers': (config.get('text_config') or {}).get('num_hidden_layers'),
        'shards': shards.files(),
        'tensor_kinds': kinds,
        'int8_modules': len(modules),
        'writeback_modules': len(targets),
        'writeback_by_suffix': {s: sum(1 for n in targets if n.rsplit('.', 2)[-2] == s)
                                for s in WRITEBACK_SUFFIXES
                                if any(n.rsplit('.', 2)[-2] == s for n in targets)},
        'sign_sha256_recomputed': sign_widths,
        'read': ('dense modules are int8 with ' + ('a per-row scale and FWHT128(signs * w) '
                 'rotation, undone here' if had else 'per-128-group scales, no rotation')),
    }
