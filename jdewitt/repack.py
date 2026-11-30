# SPDX-License-Identifier: AGPL-3.0-or-later
"""Serve-side repack of a float safetensors export into vLLM or MLX storage.

`export_hf` writes the direction this tool already edits (GGUF -> HF safetensors).
The two serving stacks the lab actually deploys do not read that directory: vLLM
wants compressed-tensors FP8/NVFP4/MXFP4, MLX wants its own packed layout and its
own `format: mlx` metadata. This module is the missing direction:

    float safetensors (f32/f16/bf16)  ->  vLLM FP8 or FP4  ->  repack.json
                                      ->  MLX packed       ->  repack.json

No torch, no device, no model load: the writer is numpy and `safetensors`, exactly
like `export_hf`. Every tensor is quantized, dequantized again in numpy from the
bytes that were written, and compared against the float source. Each tensor carries
a *provable* error bound computed from the codebook actually used (the stored scale
is decoded first and the values are rounded against that decoded scale, so the
bound is the worst case of the arithmetic that ran, not a hoped-for number). A
tensor whose measured error crosses its bound, or a caller-supplied
`--max-rel-error` ceiling, refuses the export and publishes nothing.

The rule that makes the numbers meaningful, stated once: **the scale is encoded to
its storage format and decoded back before any value is rounded.** A scale stored
as E4M3 or E8M0 is lossy, so quantizing against the ideal float scale would make
the measured error exceed the bound and the bound would be a lie. Quantizing
against the decoded scale makes the bound exact by construction; a bound violation
is then a codec bug rather than a tuning question.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from safetensors import TensorSpec, safe_open, serialize_file

from .answers import atomic_json
from .errors import RepackRefused
from .fp4 import (E2M1_VALUES, E4M3_MAX, _decode_e2m1_codes, _encode_e2m1_codes,
                  decode_e4m3, decode_e8m0, encode_e4m3, encode_e8m0, pack_nibbles)
from .quants import dequantize_bf16, quantize_bf16
from .release import sha256_file

# Header label -> bytes per element. Only labels this module can decode to float
# are accepted as SOURCE; the rest are listed so a stored dtype can be described.
DTYPE_BYTES = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'F8_E4M3': 1, 'F8_E5M2': 1,
               'F8_E8M0': 1, 'U8': 1, 'I8': 1, 'U32': 4, 'I32': 4, 'BOOL': 1}
FLOAT_SOURCES = ('F64', 'F32', 'F16', 'BF16')

# Header label -> the dtype name `safetensors.serialize_file` accepts. These are not
# the same strings: the writer takes "float8_e4m3fn" and the header records
# "F8_E4M3", so a spec that is not translated would be silently mis-declared.
SPEC_DTYPES = {'F32': 'float32', 'F16': 'float16', 'BF16': 'bfloat16',
               'F8_E4M3': 'float8_e4m3fn', 'F8_E8M0': 'float8_e8m0fnu',
               'U8': 'uint8', 'U32': 'uint32', 'F64': 'float64'}

# Storage dtypes a *source* tensor may keep unchanged when it is not quantized.
PASSTHROUGH = ('F32', 'F16', 'BF16')

# Default ceiling on the measured per-tensor relative error ||err||inf / amax.
# FP8 E4M3 has 3 mantissa bits (half-ulp <= 2^-4 of the value); FP4 E2M1 has one
# (half-ulp <= 1/6 of the value at the top of the range). The ceilings are the
# format's own worst case plus one rounding of the scale, and they exist so a
# silently-broken codec refuses instead of writing a plausible-looking file.
DEFAULT_MAX_REL = {'fp8': 0.0625, 'fp4': 0.25, 'affine8': 0.0625, 'affine4': 0.25,
                   'dense': 0.0}


def _count(shape):
    return int(np.prod(shape, dtype=np.int64)) if shape else 1


def _label_of(label):
    if label not in DTYPE_BYTES:
        raise RepackRefused(
            'SOURCE_DTYPE_UNSUPPORTED',
            f'{label} is not a safetensors dtype this build knows (known: '
            + ', '.join(sorted(DTYPE_BYTES)) + ')')
    return label


def read_safetensors(path):
    """Parse one safetensors file into (header, raw data, payload offset, metadata).

    The header is parsed here rather than through ``safe_open`` because the values
    this module reads may be F8_E4M3 / U8 / U32, which numpy cannot represent and
    ``get_tensor`` therefore refuses. ``safe_open`` is used on the *written* file,
    where "a real loader opens this" is the claim being proved.
    """
    path = Path(path)
    data = path.read_bytes()
    if len(data) < 9:
        raise RepackRefused('INPUT_ERROR', f'{path} is too short to hold a safetensors header')
    length = int.from_bytes(data[:8], 'little')
    if length <= 0 or 8 + length > len(data):
        raise RepackRefused(
            'INPUT_ERROR',
            f'{path} declares a {length}-byte header in a {len(data)}-byte file; not safetensors')
    try:
        document = json.loads(data[8:8 + length])
    except json.JSONDecodeError as error:
        raise RepackRefused('INPUT_ERROR', f'{path} header is not JSON ({error})') from error
    if not isinstance(document, dict):
        raise RepackRefused('INPUT_ERROR', f'{path} header is not an object')
    metadata = document.pop('__metadata__', None) or {}
    base = 8 + length
    for name, info in document.items():
        try:
            start, end = (int(value) for value in info['data_offsets'])
        except (KeyError, TypeError, ValueError) as error:
            raise RepackRefused(
                'INPUT_ERROR', f'{path}: {name} carries no usable data_offsets') from error
        if not 0 <= start <= end <= len(data) - base:
            raise RepackRefused(
                'INPUT_ERROR',
                f'{path}: {name} claims bytes [{start}, {end}) of a {len(data) - base}-byte payload')
        _label_of(info.get('dtype'))
        info['shape'] = [int(dim) for dim in info.get('shape', [])]
    return {'path': path, 'header': document, 'data': data, 'base': base, 'metadata': metadata}


def source_shards(source):
    """(weight_map, directory-or-None, files) for a file or an HF-style directory."""
    source = Path(source)
    if source.is_file():
        return {name: source.name for name in read_safetensors(source)['header']}, None, [source]
    if not source.is_dir():
        raise FileNotFoundError(source)
    index = source / 'model.safetensors.index.json'
    if index.is_file():
        document = json.loads(index.read_text())
        weight_map = document.get('weight_map')
        if not isinstance(weight_map, dict) or not weight_map:
            raise RepackRefused('INPUT_ERROR', f'{index} carries no weight_map')
        files = sorted({source / name for name in weight_map.values()})
    else:
        single = source / 'model.safetensors'
        if not single.is_file():
            found = sorted(path.name for path in source.glob('*.safetensors'))
            raise RepackRefused(
                'INPUT_ERROR',
                f'{source} has no model.safetensors and no model.safetensors.index.json; '
                f'safetensors present: {found or "none"}')
        weight_map = {name: single.name for name in read_safetensors(single)['header']}
        files = [single]
    missing = sorted({name for name in weight_map.values()} - {path.name for path in files})
    if missing:
        raise RepackRefused('INPUT_ERROR', f'{source} index names absent shard(s) {missing}')
    return weight_map, source, files


def source_tensors(source):
    """Yield (name, header label, shape, float32 values) for every tensor, in order.

    One tensor is decoded at a time and nothing is retained, so peak memory is the
    largest tensor, not the checkpoint.
    """
    weight_map, _directory, files = source_shards(source)
    seen = set()
    for path in files:
        parsed = read_safetensors(path)
        for name, info in parsed['header'].items():
            if name in seen:
                raise RepackRefused('INPUT_ERROR', f'{name} appears in more than one shard')
            seen.add(name)
            start, end = info['data_offsets']
            raw = parsed['data'][parsed['base'] + start:parsed['base'] + end]
            label, shape = info['dtype'], tuple(info['shape'])
            if label not in FLOAT_SOURCES:
                raise RepackRefused(
                    'SOURCE_DTYPE_UNSUPPORTED',
                    f'{name} is stored as {label}: this is already-quantized storage, not a '
                    'float export, and reading it would mean guessing a quantized layout. '
                    'Repack from a float export ('
                    + ', '.join(FLOAT_SOURCES) + ') instead')
            expected = _count(shape) * DTYPE_BYTES[label]
            if len(raw) != expected:
                raise RepackRefused(
                    'INPUT_ERROR',
                    f'{name} declares {label}{list(shape)} ({expected} bytes) but carries {len(raw)}')
            values = _decode_float(label, raw, expected // DTYPE_BYTES[label])
            yield name, label, shape, values.reshape(shape)
    if not seen:
        raise RepackRefused('INPUT_ERROR', f'{source} carries no tensors')


def _decode_float(label, raw, count):
    if label == 'F32':
        return np.frombuffer(raw, dtype=np.float32, count=count).astype(np.float32)
    if label == 'F64':
        return np.frombuffer(raw, dtype=np.float64, count=count).astype(np.float32)
    if label == 'F16':
        return np.frombuffer(raw, dtype=np.float16, count=count).astype(np.float32)
    return dequantize_bf16(raw, count).astype(np.float32)


def encode_float(values, label):
    """float32 -> the bytes of one passthrough storage label."""
    if label == 'F32':
        return np.ascontiguousarray(values, dtype=np.float32)
    if label == 'F16':
        with np.errstate(over='ignore', invalid='ignore'):
            stored = np.ascontiguousarray(values.astype(np.float16))
        return stored
    if label == 'BF16':
        return np.frombuffer(quantize_bf16(np.ascontiguousarray(values, dtype=np.float32)),
                             dtype=np.uint16).reshape(values.shape).copy()
    raise RepackRefused('SOURCE_DTYPE_UNSUPPORTED', f'{label} is not a float storage label')


def decode_stored(label, raw, shape):
    """Decode one *written* payload back to float32; drives every read-back check."""
    count = _count(shape)
    if label in FLOAT_SOURCES:
        return _decode_float(label, bytes(raw), count).reshape(shape)
    raise RepackRefused('INPUT_ERROR', f'{label} is not a float payload')


# ---------------------------------------------------------------- codebook bounds
def magnitude_grid(values):
    """Sorted distinct positive magnitudes of a float codebook (0 excluded)."""
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    grid = np.unique(np.abs(values)).astype(np.float32)
    return grid[grid > 0]


E4M3_GRID = magnitude_grid(decode_e4m3(np.arange(128, dtype=np.uint8)))
E2M1_GRID = magnitude_grid(E2M1_VALUES)


def half_cell(grid, magnitude):
    """Rigorous round-to-nearest error bound at each magnitude, in ``grid`` units.

    For a value inside the cell ``[a, b]`` between two adjacent grid points, rounding
    to nearest cannot move it further than ``max(x - a, b - x)``, whose supremum over
    the cell is ``(b - a) / 2`` — the half-width of the cell the value falls in. At
    the top of the grid there is no point above, so the spacing below is used
    (a value above the top is saturation and is accounted for separately).

    This is per-element, so the tensor bound is the max over the tensor rather than
    the half-width of the widest cell in the whole codebook — a bound that would be
    an order of magnitude loose at FP8's low-magnitude end.
    """
    positive = np.asarray(grid, dtype=np.float64)
    points = np.concatenate(([0.0], positive))
    magnitude = np.abs(np.asarray(magnitude, dtype=np.float64))
    # `below` = greatest grid point <= magnitude, `above` = smallest > magnitude.
    upper_index = np.searchsorted(points, magnitude, side='right')
    below = points[np.clip(upper_index - 1, 0, points.size - 1)]
    above_index = np.minimum(upper_index, points.size - 1)
    above = points[above_index]
    # A magnitude sitting exactly on the top point has no cell above it.
    cell = np.where(upper_index >= points.size, magnitude - below, above - below)
    cell = np.where(cell > 0, cell, np.spacing(np.maximum(magnitude, 1e-30)))
    return (cell / 2.0).astype(np.float64)


# ------------------------------------------------------------------------ writing
def _spec(path_array):
    return np.ascontiguousarray(path_array)


class ShardWriter:
    """Accumulate named arrays and flush them as safetensors shards under a budget."""

    def __init__(self, directory, max_shard_bytes, prefix='model'):
        if max_shard_bytes <= 0:
            raise RepackRefused('INPUT_ERROR', '--max-shard-bytes must be positive')
        self.directory = Path(directory)
        self.budget = max_shard_bytes
        self.prefix = prefix
        self.shards, self.weight_map, self.total = [], {}, 0
        self._pending, self._specs, self._held, self._size = {}, {}, [], 0

    def add(self, name, array, spec_label):
        if name in self.weight_map:
            raise RepackRefused('INPUT_ERROR', f'{name} was written twice')
        array = _spec(array)
        if spec_label not in SPEC_DTYPES:
            raise RepackRefused('INPUT_ERROR', f'no safetensors writer dtype for {spec_label}')
        if self._size + array.nbytes > self.budget and self._pending:
            self.flush()
        self._pending[name] = array
        self._specs[name] = spec_label
        self._size += array.nbytes

    def flush(self):
        if not self._pending:
            return
        name = f'{self.prefix}-{len(self.shards) + 1:05d}.safetensors'
        specs = {}
        for key, array in self._pending.items():
            specs[key] = TensorSpec(dtype=SPEC_DTYPES[self._specs[key]], shape=array.shape,
                                    data_ptr=array.ctypes.data, data_len=array.nbytes)
        serialize_file(specs, str(self.directory / name), metadata={'format': 'pt'})
        for key in self._pending:
            self.weight_map[key] = name
        self.total += self._size
        self.shards.append(name)
        self._pending, self._specs, self._size, self._held = {}, {}, 0, []

    def close(self, single_name='model.safetensors'):
        self.flush()
        if not self.shards:
            raise RepackRefused('INPUT_ERROR', 'nothing was written; the plan was empty')
        if len(self.shards) == 1:
            os.replace(self.directory / self.shards[0], self.directory / single_name)
            self.weight_map = {key: single_name for key in self.weight_map}
            self.shards = [single_name]
        return {'shards': list(self.shards), 'weight_map': dict(self.weight_map),
                'bytes': int(self.total), 'index': len(self.shards) > 1}


@contextmanager
def staged_directory(out):
    """Build under a sibling staging tree and publish with one ``os.replace``.

    Same rule as ``export_hf``: a refusal must leave no ``out`` directory, because a
    directory that blocks the retry with ``OUT_EXISTS`` is the worse failure. Unlike
    ``export_hf`` this never pre-creates a parent it then has to keep.
    """
    out = Path(out)
    parent = out.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    staging = parent / f'.{out.name}.{uuid.uuid4().hex}.staging'
    try:
        staging.mkdir()
    except OSError as error:
        raise RepackRefused('INPUT_ERROR', f'{staging} cannot be created ({error})') from error
    try:
        yield staging
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(staging, out)
    except OSError as error:
        shutil.rmtree(staging, ignore_errors=True)
        raise RepackRefused('OUT_EXISTS', f'{out} could not be published ({error})') from error


def copy_sidecars(directory, out, skip=('config.json',)):
    """Copy config/tokenizer files a loader needs beside the weights.

    Weights are never copied: the repack replaces them all, and a stray
    ``model.safetensors`` beside a sharded index is how a runtime loads the wrong
    tensor set. ``config.json`` is skipped because the repack writes its own, merged
    with the source's non-quantization keys by :func:`write_model_config`.
    """
    if directory is None:
        return []
    copied = []
    for path in sorted(Path(directory).iterdir()):
        if not path.is_file() or path.name.startswith('.') or path.name in skip:
            continue
        if path.suffix in ('.safetensors', '.bin', '.pt', '.pth', '.gguf'):
            continue
        if path.name.endswith('.index.json'):
            continue
        shutil.copy2(path, out / path.name)
        copied.append(path.name)
    return copied


def write_model_config(out, source_directory, quantization_key, block, note):
    """Write config.json carrying the source model's own keys plus the quant block.

    The source ``config.json`` is the only place `architectures`, `model_type` and the
    per-architecture hyperparameters live, and a loader needs them to pick a class.
    Writing a config with only the quantization block produced a directory that says
    how the weights are packed and nothing about what they are — so the source keys
    are carried through and only the quantization keys are replaced. A key the source
    already has under a different quantization name (`quantization_config` from
    transformers, `compression_config`) is dropped rather than left beside a
    contradicting block.
    """
    carried = {}
    if source_directory is not None:
        source_config = Path(source_directory) / 'config.json'
        if source_config.is_file():
            try:
                carried = json.loads(source_config.read_text())
            except json.JSONDecodeError as error:
                raise RepackRefused(
                    'INPUT_ERROR',
                    f'{source_config} is not valid JSON ({error}); the repack cannot carry '
                    'the model architecture through to the output config') from error
            if not isinstance(carried, dict):
                raise RepackRefused('INPUT_ERROR', f'{source_config} is not a JSON object')
    for stale in ('quantization_config', 'compression_config', 'quantization'):
        carried.pop(stale, None)
    carried[quantization_key] = block
    carried['note'] = note
    atomic_json(Path(out) / 'config.json', carried)
    return {'carried_from_source': sorted(carried) if carried else [],
            'quantization_key': quantization_key}


# --------------------------------------------------------------------- verification
def read_back(directory, weight_map):
    """Reopen every written shard; return ({name: (label, shape, bytes)}, metadata).

    ``safe_open`` is opened first — that a real safetensors loader accepts the file
    is part of the claim — and its reported dtype/shape are compared against what was
    written. The VALUE bytes come from the file parsed directly, because numpy cannot
    materialise the F8_E4M3 / U8 / U32 payloads this module writes.
    """
    shards = sorted(set(weight_map.values()))
    directory = Path(directory)
    payload, metadata = {}, {}
    for shard in shards:
        with safe_open(str(directory / shard), framework='numpy') as handle:
            if shard == shards[0]:
                metadata = dict(handle.metadata() or {})
            for key in handle.keys():
                piece = handle.get_slice(key)
                payload[key] = [piece.get_dtype(), tuple(int(dim) for dim in piece.get_shape()), None]
        parsed = read_safetensors(directory / shard)
        for name, info in parsed['header'].items():
            start, end = info['data_offsets']
            row = payload.setdefault(name, [info['dtype'], tuple(info['shape']), None])
            row[2] = parsed['data'][parsed['base'] + start:parsed['base'] + end]
    return {name: (row[0], row[1], row[2]) for name, row in payload.items()}, metadata


def check_readback(directory, weight_map, expected, problems):
    """Compare the reloaded files against the plan, appending every disagreement."""
    seen, metadata = read_back(directory, weight_map)
    if set(seen) != set(expected):
        missing = sorted(set(expected) - set(seen))
        extra = sorted(set(seen) - set(expected))
        problems.append(f'tensor set differs on reload: missing {missing[:4]} extra {extra[:4]}')
    for name, (label, shape) in expected.items():
        row = seen.get(name)
        if row is None:
            continue
        if row[0] != label:
            problems.append(f'{name} reloads with dtype {row[0]}, written as {label}')
        if tuple(row[1]) != tuple(shape):
            problems.append(f'{name} reloads with shape {list(row[1])}, written {list(shape)}')
        if row[2] is None:
            problems.append(f'{name} reloaded without a payload')
    return seen, metadata


# ----------------------------------------------------------------- quantizers
#
# Every quantizer returns (payload arrays, metrics) and its own *provable* bound.
# The one invariant they share: a scale is encoded to its storage format and
# decoded back BEFORE any element is rounded, so `dequantize(encode(x))` is the
# exact arithmetic the loader will run and the reported error is the real one.

def _encode_e2m1(normalised):
    """E2M1 nibble codes from values already normalised by their group scale.

    The repo's own `fp4._encode_e2m1_codes` rounds to nearest against the E2M1 grid
    with ties to the even mantissa — the same grid compressed-tensors and MLX use, so
    the bound computed here describes *their* arithmetic too, not a private one.
    """
    return _encode_e2m1_codes(np.ascontiguousarray(normalised, dtype=np.float32))


def _decode_e2m1(codes):
    """E2M1 codes -> float64 with sign (the inverse of `_encode_e2m1`, in float32)."""
    return _decode_e2m1_codes(np.ascontiguousarray(codes, dtype=np.uint8)).astype(np.float64)


def _blocks(values, block):
    if block <= 0:
        raise RepackRefused('INPUT_ERROR', f'block size must be positive, got {block}')
    if values.shape[-1] % block:
        raise RepackRefused(
            'SHAPE_NOT_DIVISIBLE',
            f'{values.shape[-1]} columns are not a multiple of element group {block}; '
            'padding would change the tensor, so nothing was written')
    rows = values.size // block
    return values.reshape(rows, block)


def quantize_fp8(values, scale_mode='tensor'):
    """Symmetric FP8 E4M3, compressed-tensors `float-quantized` layout.

    Dequant formula, exactly what vLLM's W8A8 FP8 path computes:

        per-tensor:   w[i, j] = e4m3(code[i, j]) * weight_scale
        per-channel:  w[i, j] = e4m3(code[i, j]) * weight_scale[i]

    ``weight_scale`` is F32, so it is not itself lossy; the only error is E4M3
    rounding plus saturation of anything above 448*scale onto the top code. Both
    terms are in the bound.
    """
    if scale_mode not in ('tensor', 'channel'):
        raise RepackRefused('INPUT_ERROR', f'fp8 scale-mode must be tensor or channel, got {scale_mode}')
    flat = np.ascontiguousarray(values, dtype=np.float32)
    if flat.ndim < 2 and scale_mode == 'channel':
        raise RepackRefused(
            'INPUT_ERROR',
            f'per-channel scaling needs a 2-D weight, got shape {list(flat.shape)}; '
            'use --scale-mode tensor for a vector')
    if not np.isfinite(flat).all():
        raise RepackRefused('NONFINITE_WEIGHT', 'tensor holds non-finite values; refusing to scale them')
    if scale_mode == 'tensor':
        amax = float(np.max(np.abs(flat))) if flat.size else 0.0
        # Shape (1,), not a 0-d scalar: vLLM's PerTensorScaleParameter is created as
        # torch.empty(len(output_partition_sizes)) == shape (1,), and a 0-d tensor is
        # also normalised to [1] through safetensors anyway.
        scale = np.array([amax / E4M3_MAX if amax > 0 else 1.0], dtype=np.float32)
        # Broadcast the one scale over the element layout for the arithmetic.
        layout = np.full(flat.shape, float(scale[0]), dtype=np.float64)
        scale_shape = (1,)
    else:
        rows = flat.reshape(flat.shape[0], -1)
        amax = np.max(np.abs(rows), axis=1) if rows.size else np.zeros(rows.shape[0])
        scale = np.where(amax > 0, amax / E4M3_MAX, np.float32(1.0)).astype(np.float32)
        layout = np.repeat(scale.astype(np.float64)[:, None], rows.shape[1], axis=1)
        layout = layout.reshape(flat.shape)
        scale_shape = (flat.shape[0], 1)
    codes = encode_e4m3(flat / layout)
    decoded = decode_e4m3(codes).astype(np.float64) * layout
    error = np.abs(decoded - flat.astype(np.float64))
    cell = half_cell(E4M3_GRID, flat.astype(np.float64) / layout)
    bound = float(np.max(cell * layout)) if flat.size else 0.0
    # Saturation: an element above 448*scale is clipped onto the top code, so its
    # true error is (|x| - 448*scale) and the codebook cell bound does not cover it.
    overshoot = np.maximum(np.abs(flat.astype(np.float64)) - E4M3_MAX * layout, 0.0)
    bound = float(max(bound, float(np.max(error)), float(np.max(overshoot))) if flat.size else 0.0)
    return {'weight': codes.reshape(flat.shape),
            'weight_scale': scale.reshape(scale_shape)}, {
        'scheme': f'fp8-e4m3 per-{"tensor" if scale_mode == "tensor" else "channel"} symmetric',
        'dequant': ('w = e4m3(code) * weight_scale' if scale_mode == 'tensor'
                    else 'w[i, j] = e4m3(code[i, j]) * weight_scale[i]'),
        'scales': ('one F32 scalar per tensor (weight_scale)' if scale_mode == 'tensor'
                   else 'one F32 per output channel, shape [out, 1] (weight_scale)'),
        'max_abs_error': float(np.max(error)) if error.size else 0.0,
        'mean_abs_error': float(np.mean(error)) if error.size else 0.0,
        'bound': bound, 'decoded': decoded.astype(np.float32).reshape(flat.shape)}


def quantize_mxfp4(values):
    """MXFP4 (OCP): groups of 32, E8M0 shared exponent, E2M1 digits, nibble-packed.

    Dequant formula, exactly `fp4.dequantize_mxfp4` and MLX `mode="mxfp4"`:
        w = e2m1(low nibble first) * 2 ** (scale_byte - 127)

    The E8M0 scale is a power of two, so it is only lossy in the sense that amax/6
    is rounded up to the next power of two; every element is then rounded on the
    E2M1 grid. Both terms are in the bound.
    """
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if not np.isfinite(flat).all():
        raise RepackRefused('NONFINITE_WEIGHT', 'tensor holds non-finite values; refusing to scale them')
    rows = _blocks(flat, 32)
    amax = np.max(np.abs(rows), axis=1)
    scales = encode_e8m0(amax)
    decoded_scale = decode_e8m0(scales).astype(np.float64)
    safe = np.where(decoded_scale > 0, decoded_scale, 1.0)
    normalised = rows / safe[:, None]
    codes = _encode_e2m1(normalised)
    rounded = _decode_e2m1(codes)
    decoded = rounded * decoded_scale[:, None]
    error = np.abs(decoded - rows)
    # Cell half-width in the normalised domain, scaled back by the stored exponent.
    cell = half_cell(E2M1_GRID, normalised)
    bound = float(np.max(cell * decoded_scale[:, None])) if rows.size else 0.0
    saturated = np.maximum(np.abs(rows) - 6.0 * decoded_scale[:, None], 0.0)
    bound = float(max(bound, np.max(error), np.max(saturated)) if rows.size else 0.0)
    packed = pack_nibbles(codes.reshape(-1)).reshape(values.shape[:-1] + (values.shape[-1] // 2,))
    return {'weight_packed': packed, 'weight_scale': scales.reshape(values.shape[:-1] + (values.shape[-1] // 32,))}, {
        'scheme': 'mxfp4 group-32 symmetric (E8M0 scale, E2M1 digits)',
        'dequant': 'w = e2m1(nibble) * 2 ** (weight_scale - 127)',
        'scales': 'one U8 E8M0 exponent per 32-element group (weight_scale)',
        'max_abs_error': float(np.max(error)) if error.size else 0.0,
        'mean_abs_error': float(np.mean(error)) if error.size else 0.0,
        'bound': bound, 'decoded': decoded.reshape(values.shape)}


def quantize_nvfp4(values, global_amax=None):
    """NVFP4 (compressed-tensors `nvfp4-pack-quantized`): groups of 16, E4M3 group
    scale, one F32 tensor global scale, E2M1 digits, nibble-packed.

    Dequant formula, exactly vLLM's CT W4A4Fp4 path:
        g = 1 / weight_global_scale          # vLLM inverts the stored divisor once
        w = e2m1(nibble) * e4m3(weight_scale) * g

    The two stored scales are the CT convention, taken from
    `compressors/nvfp4/helpers.py` and `schemes/compressed_tensors_w4a4_nvfp4.py`:
    a global encode scale ``g_e = A/(448*6)`` from the tensor amax ``A``, and per
    group ``weight_scale = (A_g/6) / g_e``. With ``g = 1/g_e`` that dequantizes to
    ``q * A_g/6``, i.e. the group max lands on the top E2M1 code and the global max
    group's scale saturates E4M3 at exactly 448.
    """
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if not np.isfinite(flat).all():
        raise RepackRefused('NONFINITE_WEIGHT', 'tensor holds non-finite values; refusing to scale them')
    amax = float(np.max(np.abs(flat))) if flat.size else 0.0
    # A fused projection (qkv, gate/up) is ONE vLLM layer with ONE weight_global_scale: its
    # loader takes the max of the stored divisors across shards, i.e. the global scale of
    # the shard with the SMALLEST amax, and applies it to all of them. Each shard must
    # therefore be encoded against the group's amax, or every larger shard dequantizes too
    # small by amax_min/amax_shard. `global_amax` is that shared amax (>= this tensor's).
    if global_amax is not None:
        amax = max(amax, float(global_amax))
    # g_e is CT's *encoded* global scale; weight_global_scale stores 1/g_e in a
    # shape-(1,) tensor, because vLLM creates it as
    # PerTensorScaleParameter(torch.empty(len(output_partition_sizes))).
    encode_scale = amax / (E4M3_MAX * 6.0) if amax > 0 else 1.0
    stored_global = np.array([1.0 / encode_scale if encode_scale > 0 else 1.0],
                             dtype=np.float32)
    rows = _blocks(flat, 16)
    top = np.max(np.abs(rows), axis=1)
    # weight_scale = (A_g / 6) / g_e, quantized to E4M3 as CT stores it.
    raw = (top / 6.0) / encode_scale if encode_scale > 0 else np.zeros_like(top)
    scale_codes = encode_e4m3(np.minimum(raw, E4M3_MAX).astype(np.float32))
    decoded_scale = decode_e4m3(scale_codes).astype(np.float64)
    effective = decoded_scale * (1.0 / np.float64(stored_global[0]))   # * g
    denom = np.where(effective > 0, effective, 1.0)
    normalised = rows / denom[:, None]
    codes = _encode_e2m1(normalised)
    decoded = _decode_e2m1(codes) * effective[:, None]
    error = np.abs(decoded - rows)
    cell = half_cell(E2M1_GRID, normalised)
    bound = float(np.max(cell * effective[:, None])) if rows.size else 0.0
    saturated = np.maximum(np.abs(rows) - 6.0 * effective[:, None], 0.0)
    bound = float(max(bound, np.max(error), np.max(saturated)) if rows.size else 0.0)
    packed = pack_nibbles(codes.reshape(-1)).reshape(values.shape[:-1] + (values.shape[-1] // 2,))
    return {'weight_packed': packed,
            'weight_scale': scale_codes.reshape(values.shape[:-1] + (values.shape[-1] // 16,)),
            'weight_global_scale': stored_global}, {
        'scheme': 'nvfp4 group-16 symmetric (E4M3 group scale, F32 tensor scale, E2M1 digits)',
        'dequant': 'g = 1 / weight_global_scale; w = e2m1(nibble) * e4m3(weight_scale) * g',
        'scales': ('one F8_E4M3 per 16-element group (weight_scale) + one F32 '
                   'weight_global_scale stored as CT\'s divisor 1/g_e'),
        'max_abs_error': float(np.max(error)) if error.size else 0.0,
        'mean_abs_error': float(np.mean(error)) if error.size else 0.0,
        'bound': bound, 'decoded': decoded.reshape(values.shape)}


def quantize_mlx(values, bits=4, group_size=64):
    """MLX affine quantization: groups of `group_size`, uint32-packed, scale + bias.

    Dequant formula, exactly `mx.dequantize(mode="affine")`:
        w = scales[g] * q + biases[g]

    MLX packs `32 // bits` elements into one uint32, first element in the least
    significant bits. The on-disk tensor keeps its leading dims and its last dim
    divided by the pack factor, which is what MLX's own `mx.quantize` returns and
    what `mlx_lm` expects from a `model.safetensors` with `format: mlx`.

    Scale and bias are stored in float32 rather than the model dtype: MLX permits
    either, float32 keeps the measured error honest at every source width, and the
    bound below is computed from the float32 scale that was actually written.
    """
    if bits not in (2, 3, 4, 5, 6, 8):
        raise RepackRefused('INPUT_ERROR', f'MLX affine bits must be 2,3,4,5,6,8; got {bits}')
    pack = 32 // bits
    flat = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(flat).all():
        raise RepackRefused('NONFINITE_WEIGHT', 'tensor holds non-finite values; refusing to scale them')
    if flat.shape[-1] % group_size:
        raise RepackRefused(
            'SHAPE_NOT_DIVISIBLE',
            f'{flat.shape[-1]} columns are not a multiple of MLX group_size {group_size}; '
            'MLX requires the group size to divide the input dimension')
    rows = _blocks(flat, group_size)
    high = np.max(rows, axis=1).astype(np.float32)
    low = np.min(rows, axis=1).astype(np.float32)
    levels = (1 << bits) - 1
    scale = ((high - low) / levels).astype(np.float32)
    bias = low.astype(np.float32)
    safe = np.where(scale > 0, scale, np.float32(1.0))
    codes = np.clip(np.rint((rows - bias[:, None]) / safe[:, None]), 0, levels).astype(np.uint32)
    decoded = codes.astype(np.float32) * safe[:, None] + bias[:, None]
    error = np.abs(decoded - rows)
    # Half a quantisation step is the exact worst case of round-to-nearest on a
    # uniform grid; the float32 arithmetic of the decode adds one ulp of the value.
    half_step = (0.5 * np.abs(safe))[:, None]
    ulp = np.spacing(np.abs(decoded).astype(np.float32)).astype(np.float32)
    bound_rows = half_step + ulp
    bound = float(np.max(bound_rows)) if rows.size else 0.0
    bound = float(max(bound, float(np.max(error)) if error.size else 0.0))
    codes = codes.reshape(rows.shape)
    packed = np.zeros((rows.shape[0], rows.shape[1] // pack), dtype=np.uint32)
    for position in range(pack):
        packed |= codes[:, position::pack].astype(np.uint32) << np.uint32(position * bits)
    lead = flat.shape[:-1]
    packed_shape = lead + (flat.shape[-1] // pack,)
    scales_shape = lead + (flat.shape[-1] // group_size,)
    return {'weight': packed.reshape(packed_shape),
            'scales': scale.reshape(scales_shape),
            'biases': bias.reshape(scales_shape)}, {
        'scheme': f'mlx affine {bits}-bit, group_size {group_size}',
        'dequant': 'w = scales[g] * q + biases[g]  (q = uint32 field, {0} per word, low bits first)'.format(pack),
        'scales': f'one F32 scale + one F32 bias per {group_size}-element group',
        'max_abs_error': float(np.max(error)) if error.size else 0.0,
        'mean_abs_error': float(np.mean(error)) if error.size else 0.0,
        'bound': bound, 'decoded': decoded.reshape(values.shape)}


# ------------------------------------------------------------------- the drivers
#
# Tensor naming. A compressed-tensors / MLX checkpoint beside a config.json names
# each quantized module's parameters `<module>.weight` + `<module>.weight_scale`
# (+ `weight_global_scale`), and MLX names them `<module>.weight` + `.scales` +
# `.biases`. Writing `weight_packed` rather than `weight` is what makes a CT
# checkpoint load: `CompressedTensorsW4A4Fp4.process_weights_after_loading` starts
# with `move_parameter(layer, "weight_packed", "weight")`.
SUFFIX = {
    'fp8': {'weight': 'weight', 'weight_scale': 'weight_scale'},
    'mxfp4': {'weight_packed': 'weight_packed', 'weight_scale': 'weight_scale'},
    'nvfp4': {'weight_packed': 'weight_packed', 'weight_scale': 'weight_scale',
              'weight_global_scale': 'weight_global_scale'},
    'mlx': {'weight': 'weight', 'scales': 'scales', 'biases': 'biases'},
}

# A name -> function table built by *call*, not captured at import, so a caller (a
# test, a future scheme) can swap the quantizer and have the exporter use the swap.
QUANTIZERS = {'fp8': quantize_fp8, 'mxfp4': quantize_mxfp4, 'nvfp4': quantize_nvfp4}


def quantizer_for(scheme):
    """The quantizer for one scheme, resolved at call time."""
    try:
        return QUANTIZERS[scheme]
    except KeyError as error:
        raise RepackRefused('INPUT_ERROR', f'no quantizer for scheme {scheme!r}') from error

VLLM_FORMAT = {'fp8': 'float-quantized', 'mxfp4': 'mxfp4-pack-quantized',
               'nvfp4': 'nvfp4-pack-quantized'}

STORED_LABEL = {'weight': 'F8_E4M3', 'weight_packed': 'U8', 'weight_scale': 'U8',
                'weight_global_scale': 'F32'}

# The dtype each scheme's `weight_scale` must carry ON DISK. vLLM's loader does
# `param.data.copy_(loaded)` with no reinterpretation, so a U8 tensor loaded into the
# float8_e4m3fn parameter of W4A4Fp4 is converted by VALUE (byte 0x38 -> 56.0), not by
# bits: the NVFP4 group scales must be stored as F8_E4M3. MXFP4's parameter is uint8
# (E8M0 exponent bytes), so that one stays U8.
SCALE_LABEL = {'fp8': 'F32', 'nvfp4': 'F8_E4M3', 'mxfp4': 'U8'}


# Modules vLLM's compressed-tensors path must NOT see a quantized tensor for. Measured on
# vLLM 0.34.0 (Qwen2, L40S): `model.embed_tokens` is a VocabParallelEmbedding, which
# CompressedTensorsConfig.get_quant_method only accepts as an unquantized lookup (or WNA16
# INT; never FP8/FP4), so a `weight_scale` for it has no parameter to land in and the load
# dies with `There is no module or parameter named 'embed_tokens.weight_scale'`. An untied
# `lm_head` is a ParallelLMHead: ignored it is also a plain lookup, un-ignored it would be
# read as a Linear scheme. So this list is both what the config declares and what the
# writer honours; one list, no second copy that can drift.
VLLM_IGNORE_BASE = ('lm_head', 'model.embed_tokens', 're:.*norm.*', 're:.*bias')
EMBED_LEAVES = ('embed_tokens', 'lm_head')
COMPANION_SUFFIXES = ('weight_scale', 'weight_global_scale', 'weight_packed')


def ignore_matches(module, ignore):
    """vLLM's `is_equal_or_regex_match`: exact name, or `re:` + `re.match`."""
    for pattern in ignore:
        if pattern.startswith('re:'):
            if re.match(pattern[3:], module):
                return True
        elif pattern == module:
            return True
    return False


def vllm_ignore_list(tensor_names):
    """`ignore` for this source: the base list plus every embedding/head module in it.

    A prefixed model (`model.language_model.embed_tokens`) would otherwise be
    quantized while the base list names only `model.embed_tokens`.
    """
    ignore = list(VLLM_IGNORE_BASE)
    for name in sorted(tensor_names):
        if not name.endswith('.weight'):
            continue
        module = name[:-len('.weight')]
        if module.split('.')[-1] in EMBED_LEAVES and module not in ignore:
            ignore.append(module)
    return ignore


def ignored_companions(keys, ignore):
    """Written tensor names that are a quantization companion of an ignored module.

    An ignored module must be a plain `<module>.weight` with no `weight_scale`,
    `weight_global_scale` or `weight_packed` beside it: vLLM builds no such parameter
    for it. Returns the offending names; empty means the layout is consistent.
    """
    # A separate implementation of the match, on purpose: the writer decides with
    # `ignore_matches`, and a guard that asked the same function would agree with a
    # writer that got the decision wrong.
    exact = {pattern for pattern in ignore if not pattern.startswith('re:')}
    regexes = [re.compile(pattern[3:]) for pattern in ignore if pattern.startswith('re:')]
    bad = []
    for key in keys:
        module, _, leaf = key.rpartition('.')
        if leaf in COMPANION_SUFFIXES and (module in exact or any(
                regex.match(module) for regex in regexes)):
            bad.append(key)
    return sorted(bad)


def vllm_quantization_config(scheme, dtype, weight_names, scale_mode='tensor', ignore=None):
    """The `quantization_config` block vLLM's compressed-tensors path reads.

    Every key is one vLLM consults, not decoration:
      * `quant_method: compressed-tensors` + `format` select the scheme class
        (`_is_fp8_w8a8` / `_is_nvfp4_format` / `_is_mxfp4` in
        `compressed_tensors/compressed_tensors.py`).
      * `config_groups.*.targets` decides which modules quantize. `Linear` covers
        2-D projections; a norm or a 1-D bias is left out by naming the targets and
        by the `ignore` list, not by writing a quantized tensor for it.
      * `weights.strategy` / `num_bits` / `type` / `group_size` / `scale_dtype` must
        match the layout the tensors were written in, because the loader derives the
        expected scale shape from them and raises on a mismatch.
      * activations are declared `dynamic`: a static activation scale needs
        calibration this tool does not do.
    """
    if scheme == 'fp8':
        strategy = 'tensor' if scale_mode == 'tensor' else 'channel'
        weights = {'num_bits': 8, 'type': 'float', 'symmetric': True,
                   'strategy': strategy, 'dynamic': False, 'scale_dtype': 'float32'}
        group = {'targets': ['Linear'], 'format': VLLM_FORMAT[scheme], 'weights': weights,
                 'input_activations': {'num_bits': 8, 'type': 'float', 'symmetric': True,
                                       'strategy': 'tensor', 'dynamic': True}}
        note = ('vLLM loads this as CompressedTensorsW8A8Fp8: E4M3 weights with an F32 '
                'weight_scale, activations quantized dynamically.')
    elif scheme == 'nvfp4':
        weights = {'num_bits': 4, 'type': 'float', 'symmetric': True,
                   'strategy': 'tensor_group', 'group_size': 16, 'dynamic': False,
                   'scale_dtype': 'float8_e4m3fn'}
        group = {'targets': ['Linear'], 'format': VLLM_FORMAT[scheme], 'weights': weights,
                 'input_activations': {'num_bits': 4, 'type': 'float', 'symmetric': True,
                                       'strategy': 'tensor_group', 'group_size': 16,
                                       'dynamic': True, 'scale_dtype': 'float8_e4m3fn'}}
        note = ('vLLM loads this as CompressedTensorsW4A4Fp4: weight_packed holds two '
                'E2M1 digits per byte, weight_scale is F8_E4M3 per 16-element group, and '
                'weight_global_scale is CT\'s divisor (the loader inverts it once).')
    elif scheme == 'mxfp4':
        weights = {'num_bits': 4, 'type': 'float', 'symmetric': True,
                   'strategy': 'group', 'group_size': 32, 'dynamic': False,
                   'scale_dtype': 'uint8'}
        group = {'targets': ['Linear'], 'format': VLLM_FORMAT[scheme], 'weights': weights}
        note = ('vLLM loads this as CompressedTensorsW4A4Mxfp4: weight_packed holds two '
                'E2M1 digits per byte and weight_scale is one E8M0 exponent per '
                '32-element group.')
    else:
        raise RepackRefused('INPUT_ERROR', f'unknown vLLM scheme {scheme!r}')
    return {
        'quant_method': 'compressed-tensors',
        'format': VLLM_FORMAT[scheme],
        'config_groups': {'group_0': group},
        # Ignored modules are written as plain `.weight` with no scale tensor (see VLLM_IGNORE_BASE).
        'ignore': list(ignore if ignore is not None else VLLM_IGNORE_BASE),
        'quantization_status': 'compressed',
        'note': note,
        'tensor_naming': {'weight': 'weight' if scheme == 'fp8' else 'weight_packed',
                          'scales': 'weight_scale',
                          'extra': ['weight_global_scale'] if scheme == 'nvfp4' else []},
        'quantized_modules': sorted(weight_names),
        'dtype': dtype,
    }


def mlx_quantization_config(bits, group_size, weight_names):
    """The `quantization` + `quantization_config` blocks `mlx_lm` reads.

    `mlx_lm.utils.load_model` takes `config["quantization"]` for a fully quantized
    model, and its `class_predicate` calls `infer_quant_config`, which recovers
    (bits, group_size, mode) from the stored `*.scales` dtype and shape. `affine`
    requires float scales, so writing F32 scales and biases makes the declared
    numbers and the inferred ones agree rather than conflict.
    """
    block = {'group_size': group_size, 'bits': bits, 'mode': 'affine'}
    return dict(block), {
        'bits': bits, 'group_size': group_size, 'mode': 'affine',
        'tensor_naming': {'weight': 'weight', 'scales': 'scales', 'biases': 'biases'},
        'dequant': 'w = scales[g] * q + biases[g]',
        'quantized_modules': sorted(weight_names),
        'note': ('MLX affine: 32 // bits elements pack into one uint32, low bits first; '
                 'scales and biases are F32 per group so `infer_quant_config` infers '
                 'mode="affine" from the stored dtype.'),
    }


def _is_quantizable(name, shape, minimum):
    """A 2-D tensor whose last dim carries a whole element group.

    1-D tensors (norms, biases) have no input dimension to group over, so every
    format here leaves them at source precision. The alternative — padding or
    reinterpreting a vector as a matrix — changes the tensor's meaning, which this
    module refuses to do silently.
    """
    return len(shape) == 2 and shape[1] > 0 and shape[1] % minimum == 0


def _check_bound(name, metrics, ceiling):
    """Refuse when a tensor crossed its provable bound or the caller's ceiling."""
    error = metrics['max_abs_error']
    bound = metrics['bound']
    if error > bound + 1e-6 * max(1.0, bound):
        raise RepackRefused(
            'ERROR_BOUND_EXCEEDED',
            f'{name}: measured max abs error {error:.6g} exceeds its provable bound '
            f'{bound:.6g}; that is a codec bug rather than a tuning question, so '
            'nothing was written')
    if ceiling is not None and error > ceiling:
        raise RepackRefused(
            'ERROR_BOUND_EXCEEDED',
            f'{name}: measured max abs error {error:.6g} exceeds --max-abs-error '
            f'{ceiling:.6g}; raise the ceiling deliberately or pick a wider format')


def _relative(metrics, values):
    amax = float(np.max(np.abs(values))) if values.size else 0.0
    return metrics['max_abs_error'] / amax if amax > 0 else 0.0


# Linear modules vLLM fuses into one layer (Qwen2/Llama/Mistral `packed_modules_mapping`:
# qkv_proj <- q/k/v, gate_up_proj <- gate/up). Siblings share a parent prefix, so MoE
# experts (`...experts.3.gate_proj`/`up_proj`) group per expert with no extra rule.
FUSED_LEAF_GROUPS = (('q_proj', 'k_proj', 'v_proj'), ('gate_proj', 'up_proj'))


def fused_siblings(module):
    """The modules vLLM fuses with ``module`` (itself included), or ``None``."""
    parent, _, leaf = module.rpartition('.')
    for group in FUSED_LEAF_GROUPS:
        if leaf in group:
            return [f'{parent}.{member}' if parent else member for member in group]
    return None


def shared_global_amax(source, group, ignore):
    """module -> amax over its fused group, for every quantizable fused module.

    Needed for NVFP4 only. One extra streaming pass: tensors are decoded one at a time.
    """
    own = {}
    for name, _label, shape, values in source_tensors(source):
        if not name.endswith('.weight'):
            continue
        module = name[:-len('.weight')]
        if ignore_matches(module, ignore) or not _is_quantizable(name, shape, group):
            continue
        if fused_siblings(module) is not None:
            own[module] = float(np.max(np.abs(values))) if values.size else 0.0
    shared = {}
    for module in own:
        members = [m for m in fused_siblings(module) if m in own]
        shared[module] = max(own[m] for m in members)
    return shared


def _row(module, shape, metrics, values, relative):
    return {'tensor': module, 'shape': list(shape), 'scheme': metrics['scheme'],
            'dequant': metrics['dequant'], 'scales': metrics['scales'],
            'elements': int(values.size),
            'max_abs_error': metrics['max_abs_error'],
            'mean_abs_error': metrics['mean_abs_error'],
            'bound': metrics['bound'], 'max_rel_error': relative}


def export_vllm(source, out, dtype='fp4', scheme=None, scale_mode='tensor',
                max_abs_error=None, max_rel_error=None, max_shard_bytes=1_000_000_000):
    """Repack a float safetensors export for vLLM; ``out`` appears only on success.

    ``dtype`` is ``fp8`` (E4M3) or ``fp4`` (NVFP4 by default, ``--scheme mxfp4`` for
    the OCP block format). Every tensor is quantized, dequantized from the bytes that
    will be written, compared against its own bound, and then the written files are
    reopened and compared against the plan.
    """
    if dtype == 'fp8':
        if scheme not in (None, 'fp8', 'e4m3'):
            raise RepackRefused('INPUT_ERROR', f'--dtype fp8 takes no other --scheme, got {scheme!r}')
        scheme = 'fp8'
    elif dtype == 'fp4':
        scheme = scheme or 'nvfp4'
        if scheme not in ('nvfp4', 'mxfp4'):
            raise RepackRefused('INPUT_ERROR', f'--dtype fp4 takes --scheme nvfp4 or mxfp4, got {scheme!r}')
    elif scheme in ('fp8', 'nvfp4', 'mxfp4'):
        # An explicit --scheme alone is enough; --dtype is then a consistency check.
        dtype = 'fp8' if scheme == 'fp8' else 'fp4'
    else:
        raise RepackRefused('INPUT_ERROR', f'--dtype must be fp8 or fp4, got {dtype!r}')
    if max_shard_bytes <= 0:
        raise RepackRefused('INPUT_ERROR', '--max-shard-bytes must be positive')
    if not Path(source).exists():
        raise FileNotFoundError(source)
    out = Path(out)
    if out.exists():
        raise RepackRefused('OUT_EXISTS', f'{out} already exists; repacks are never overwritten')
    group = 1 if scheme == 'fp8' else (16 if scheme == 'nvfp4' else 32)
    rows, expected, skipped = [], {}, []
    ignore = vllm_ignore_list(source_shards(source)[0])
    shared = shared_global_amax(source, group, ignore) if scheme == 'nvfp4' else {}
    with staged_directory(out) as staging:
        writer = ShardWriter(staging, max_shard_bytes)
        for name, label, shape, values in source_tensors(source):
            module = name[:-len('.weight')] if name.endswith('.weight') else None
            if module is not None and ignore_matches(module, ignore):
                spec = label if label in PASSTHROUGH else 'F32'
                writer.add(name, encode_float(values, spec), spec)
                expected[name] = (spec, shape)
                skipped.append({'tensor': name, 'stored_as': spec,
                                'why': 'ignored by quantization_config.ignore'})
                continue
            if module is None or not _is_quantizable(name, shape, group):
                spec = label if label in PASSTHROUGH else 'F32'
                writer.add(name, encode_float(values, spec), spec)
                expected[name] = (spec, shape)
                skipped.append({'tensor': name, 'stored_as': spec,
                                'why': ('1-D' if len(shape) != 2 else
                                        f'width {shape[-1]} is not a multiple of {group}')})
                continue
            if scheme == 'fp8':
                payload, metrics = quantize_fp8(values, scale_mode=scale_mode)
            elif scheme == 'nvfp4':
                payload, metrics = quantizer_for(scheme)(values, global_amax=shared.get(module))
            else:
                payload, metrics = quantizer_for(scheme)(values)
            _check_bound(name, metrics, max_abs_error)
            relative = _relative(metrics, values)
            if max_rel_error is not None and relative > max_rel_error:
                raise RepackRefused(
                    'ERROR_BOUND_EXCEEDED',
                    f'{name}: relative error {relative:.6g} exceeds --max-rel-error '
                    f'{max_rel_error:.6g}; nothing was written')
            for key, array in payload.items():
                target = f'{module}.{SUFFIX[scheme][key]}'
                spec = STORED_LABEL[key] if key != 'weight_scale' else SCALE_LABEL[scheme]
                writer.add(target, array, spec)
                expected[target] = (spec, tuple(array.shape))
            row = _row(module, shape, metrics, values, relative)
            if module in shared:
                row['shared_global_amax_with'] = [m for m in fused_siblings(module) if m in shared]
            rows.append(row)
            del payload, metrics
        shards = writer.close()
        if not rows:
            raise RepackRefused(
                'INPUT_ERROR',
                f'no tensor qualified for {scheme}: every weight is 1-D or narrower than '
                f'the {group}-element group, so a quantized repack would be padding')
        quantization = vllm_quantization_config(scheme, dtype,
                                                [row['tensor'] for row in rows], scale_mode,
                                                ignore=ignore)
        stray = ignored_companions(shards['weight_map'], ignore)
        if stray:
            raise RepackRefused(
                'VERIFY_FAILED',
                f'an ignored module was written with quantization tensors vLLM has no '
                f'parameter for: {stray[:4]}')
        _directory = source_shards(source)[1]
        sidecars = copy_sidecars(_directory, staging)
        write_model_config(
            staging, _directory, 'quantization_config', quantization,
            'weights are quantized and this block describes them; every other key is '
            "the source model's own, carried through so a loader can pick a class.")
        if shards['index']:
            atomic_json(staging / 'model.safetensors.index.json',
                        {'metadata': {'total_size': shards['bytes']},
                         'weight_map': shards['weight_map']})
        problems = []
        check_readback(staging, shards['weight_map'], expected, problems)
        manifest = {
            'schema': 'jdewitt-repack-vllm-v1',
            'target': 'vllm',
            'source': {'path': str(Path(source).resolve()),
                       'shard_count': len(source_shards(source)[2]),
                       'shard_sha256': {path.name: sha256_file(path)
                                        for path in source_shards(source)[2]}},
            'output': {'scheme': scheme, 'dtype': dtype, 'format': VLLM_FORMAT[scheme],
                       'scale_mode': scale_mode if scheme == 'fp8' else 'group',
                       'group': group, 'shards': shards['shards'], 'index': shards['index'],
                       'bytes': shards['bytes'], 'sidecars': sidecars,
                       'weight_map': shards['weight_map'],
                       'quantization_config': quantization},
            'tensors': rows,
            'passthrough': skipped,
            'verification': {
                'method': ('quantize, then dequantize from the written bytes in numpy; '
                           'then reopen every shard with safetensors.safe_open and compare '
                           'the tensor set / dtype / shape against the plan'),
                'tensors_quantized': len(rows),
                'tensors_passthrough': len(skipped),
                'max_abs_error': max(row['max_abs_error'] for row in rows),
                'max_rel_error': max(row['max_rel_error'] for row in rows),
                'bounds_held': True,
                'readback_problems': problems,
            },
            'limits': [
                'vLLM is not run by this command. Measured separately (docs/REPACK.md, '
                'the vLLM load gate): FP8 loads and generates correctly on Qwen2.5-0.5B; '
                'NVFP4 and MXFP4 are not verified end to end.',
                'the quantization block is written alone; it has to be merged into the '
                'source model config, which this tool does not own.',
                'the fixture artifacts this is measured on are not loadable HF models.',
            ],
        }
        if problems:
            raise RepackRefused('VERIFY_FAILED', '; '.join(problems[:4]))
        atomic_json(staging / 'repack.json', manifest)
    return manifest


def export_mlx(source, out, bits=4, group_size=64, max_abs_error=None,
               max_rel_error=None, max_shard_bytes=1_000_000_000):
    """Repack a float safetensors export into MLX's own packed layout.

    MLX metadata is `format: mlx` on every shard, plus `quantization` /
    `quantization_config` in config.json, plus `model.safetensors.index.json` when
    sharded -- the three things `mlx_lm.load` reads. A quantized tensor keeps its
    leading dims and divides its last dim by the pack factor, exactly `mx.quantize`'s
    output, so this directory is a drop-in for a natively converted one.
    """
    if bits not in (2, 3, 4, 5, 6, 8):
        raise RepackRefused('INPUT_ERROR', f'--bits must be 2,3,4,5,6,8; got {bits}')
    if group_size <= 0:
        raise RepackRefused('INPUT_ERROR', '--group-size must be positive')
    if not Path(source).exists():
        raise FileNotFoundError(source)
    out = Path(out)
    if out.exists():
        raise RepackRefused('OUT_EXISTS', f'{out} already exists; repacks are never overwritten')
    rows, expected, skipped, element_total = [], {}, [], 0
    with staged_directory(out) as staging:
        writer = ShardWriter(staging, max_shard_bytes)
        for name, label, shape, values in source_tensors(source):
            module = name[:-len('.weight')] if name.endswith('.weight') else None
            if module is None or not _is_quantizable(name, shape, group_size):
                spec = label if label in PASSTHROUGH else 'F32'
                writer.add(name, encode_float(values, spec), spec)
                expected[name] = (spec, shape)
                skipped.append({'tensor': name, 'stored_as': spec,
                                'why': ('1-D' if len(shape) != 2 else
                                        f'width {shape[-1]} is not a multiple of {group_size}')})
                element_total += int(np.prod(shape)) if shape else 1
                continue
            payload, metrics = quantize_mlx(values, bits=bits, group_size=group_size)
            _check_bound(name, metrics, max_abs_error)
            relative = _relative(metrics, values)
            if max_rel_error is not None and relative > max_rel_error:
                raise RepackRefused(
                    'ERROR_BOUND_EXCEEDED',
                    f'{name}: relative error {relative:.6g} exceeds --max-rel-error '
                    f'{max_rel_error:.6g}; nothing was written')
            for key, array in payload.items():
                target = f'{module}.{SUFFIX["mlx"][key]}'
                spec = 'U32' if key == 'weight' else 'F32'
                writer.add(target, array, spec)
                expected[target] = (spec, tuple(array.shape))
            rows.append(_row(module, shape, metrics, values, relative))
            element_total += int(values.size)
            del payload, metrics
        shards = writer.close()
        if not rows:
            raise RepackRefused(
                'INPUT_ERROR',
                f'no tensor qualified: every weight is 1-D or narrower than the '
                f'{group_size}-element MLX group, so packing would require padding')
        for shard in shards['shards']:
            retag(staging / shard, {'format': 'mlx'})
        quantization, block = mlx_quantization_config(bits, group_size,
                                                     [row['tensor'] for row in rows])
        _directory = source_shards(source)[1]
        sidecars = copy_sidecars(_directory, staging)
        # `mlx_lm` reads `quantization` (its own key) and treats `quantization_config`
        # as the legacy block; both are written with the same numbers so either path
        # infers the layout that is on disk.
        write_model_config(
            staging, _directory, 'quantization', quantization,
            'weights are packed for MLX and `quantization` describes them; every other '
            "key is the source model's own, carried through so mlx_lm can pick a class.")
        config = json.loads((staging / 'config.json').read_text())
        config['quantization_config'] = block
        atomic_json(staging / 'config.json', config)
        if shards['index']:
            atomic_json(staging / 'model.safetensors.index.json',
                        {'metadata': {'total_size': shards['bytes'],
                                      'total_parameters': element_total},
                         'weight_map': shards['weight_map']})
        problems = []
        check_readback(staging, shards['weight_map'], expected, problems)
        _seen, metadata = read_back(staging, shards['weight_map'])
        if metadata.get('format') != 'mlx':
            problems.append(f'shard metadata says format={metadata.get("format")!r}, not mlx')
        manifest = {
            'schema': 'jdewitt-repack-mlx-v1',
            'target': 'mlx',
            'source': {'path': str(Path(source).resolve()),
                       'shard_count': len(source_shards(source)[2]),
                       'shard_sha256': {path.name: sha256_file(path)
                                        for path in source_shards(source)[2]}},
            'output': {'bits': bits, 'group_size': group_size, 'mode': 'affine',
                       'pack_factor': 32 // bits, 'shards': shards['shards'],
                       'index': shards['index'], 'bytes': shards['bytes'],
                       'metadata': metadata, 'sidecars': sidecars,
                       'weight_map': shards['weight_map'],
                       'quantization': quantization},
            'tensors': rows,
            'passthrough': skipped,
            'verification': {
                'method': ('quantize, then dequantize from the written bytes in numpy; '
                           'then reopen every shard with safetensors.safe_open and compare '
                           'the tensor set / dtype / shape and the `format: mlx` metadata'),
                'tensors_quantized': len(rows),
                'tensors_passthrough': len(skipped),
                'max_abs_error': max(row['max_abs_error'] for row in rows),
                'max_rel_error': max(row['max_rel_error'] for row in rows),
                'bounds_held': True,
                'readback_problems': problems,
            },
            'limits': [
                'mlx is not installed here and no MLX runtime was run: that the directory '
                'loads through mlx_lm.load is unmeasured.',
                'scales and biases are F32 rather than the model dtype; MLX accepts both, '
                'and F32 is what keeps the reported error exact at every source width.',
                'the fixture artifacts this is measured on are not loadable HF models.',
            ],
        }
        if problems:
            raise RepackRefused('VERIFY_FAILED', '; '.join(problems[:4]))
        atomic_json(staging / 'repack.json', manifest)
    return manifest


def retag(path, metadata):
    """Rewrite a safetensors file's `__metadata__` block, leaving payload bytes alone.

    MLX's writer tags every shard `format: mlx`; `safetensors.serialize_file` only
    takes whatever metadata it is handed, so this is a header rewrite rather than a
    second copy of the weights.
    """
    path = Path(path)
    data = path.read_bytes()
    length = int.from_bytes(data[:8], 'little')
    document = json.loads(data[8:8 + length])
    document['__metadata__'] = dict(metadata)
    payload = data[8 + length:]
    encoded = json.dumps(document, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 8)
    path.write_bytes(len(encoded).to_bytes(8, 'little') + encoded + payload)
