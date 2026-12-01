# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export an axis as a LoRA adapter: safetensors (PEFT layout) and GGUF (llama.cpp).

Competitors ship adapters so a *stock* quant can be steered without rewriting
weights. This repo's edits already have the form ``W <- W + B @ A``: an
AblatedLinear stores A [rank, in] and B [out, rank], and llama.cpp applies that
same product when it loads an adapter. So the export is not a new math, it is
the repo's own projection algebra written into the two container formats a
stock runtime already reads.

Convention (stated in every file this module writes, and in LORA.md):

  output-side (the default, and the only side a writeback tensor has):
      d   [k, out]  orthonormal axis rows (k = rank); out is the residual width
      A = d @ W          [k, in]
      B = -strength * d.T [out, k]
      delta = B @ A = -strength * d.T @ d @ W        (== ggufio.axis_delta)

  input-side (input-side projections, same algebra on the other operand):
      A = d                 [k, in]   (the axis itself)
      B = -strength * W @ d.T [out, k]

  The axis is what ships: B is the axis (scaled, transposed), A is the base
  weight projected onto it. That is why a rank-k adapter here is exactly the
  rank-k removal the merged edit would apply, not an approximation of it.

  alpha = rank.  Both runtimes scale the product by ``alpha / rank``
  (llama.cpp: ``adapter.lora.alpha``; PEFT: ``lora_alpha / r``), so alpha =
  rank makes the stored product the applied delta with scale 1.0. The rule is
  recorded, not implied, and --check re-derives the scale from the file.

Nothing here opens a torch device or a model: a GGUF is read through
``ggufio.dequantize_tensor`` (which dequantizes ONE tensor at a time) and the
axis is numpy. The base artifact is opened read-only and its sha256 is recorded
before and after the write, so "the base was not touched" is a measured fact
rather than a promise.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from .ggufgeom import (discover_writeback_targets, gguf_weight_shapes,
                       inferred_hidden_width)
from .ggufio import FLOAT_DTYPE_IDS, dequantize_tensor, write_gguf
from .release import sha256_file

# ggml weight suffix -> HF module suffix. Architecture independent on purpose:
# this is a naming table for the PEFT layout, and a name is not a layout claim.
GGUF_TO_HF = {'attn_output': 'self_attn.o_proj', 'ffn_down': 'mlp.down_proj',
              'attn_out': 'self_attn.o_proj', 'ssm_out': 'linear_attn.out_proj',
              'w2': 'mlp.down_proj', 'o_proj': 'self_attn.o_proj',
              'down_proj': 'mlp.down_proj'}
# Bank/edit kind, matching bank.json's strength groups.
GGUF_TO_KIND = {'attn_output': 'attn', 'attn_out': 'attn', 'ssm_out': 'attn',
                'o_proj': 'attn', 'ffn_down': 'mlp', 'w2': 'mlp',
                'down_proj': 'mlp'}

DEFAULT_MODULE_PREFIX = 'base_model.model.model.layers'
LORA_A_SUFFIX = '.lora_a'
LORA_B_SUFFIX = '.lora_b'
PEFT_A_SUFFIX = '.lora_A.weight'
PEFT_B_SUFFIX = '.lora_B.weight'

CONVENTION = ('output-side: A = d @ W [rank,in], B = -strength * d.T [out,rank]; '
              'delta = B @ A = -strength * d.T @ d @ W; alpha = rank so the runtime '
              'scale alpha/rank is 1.0 and the stored product IS the applied delta')
GGUF_CONVENTION = CONVENTION
SAFETENSORS_CONVENTION = CONVENTION + '; PEFT lora_A=[rank,in], lora_B=[out,rank]'

ST_DTYPES = {'float32': 'F32', 'float16': 'F16'}
# Accepted spellings for --dtype (the CLI's short form and numpy's own names).
DTYPE_ALIASES = {'f32': 'float32', 'f16': 'float16', 'float32': 'float32',
                 'float16': 'float16'}
ST_READ_DTYPES = {'F32': ('<f4', np.float32), 'F16': ('<f2', np.float16),
                  'F64': ('<f8', np.float64), 'U8': ('u1', np.uint8)}

FORMATS = ('gguf', 'safetensors')


# ---------------------------------------------------------------- axis algebra
def as_axis(axis):
    """(k, W) float32 axis rows; refuses a non-orthonormal or non-finite span.

    Orthonormality is enforced because the removal semantics are only true for an
    orthonormal span: a rank-1 removal with |d| != 1 silently scales the edit,
    and a rank-k span with d_i.dot(d_j) != 0 double-counts the shared component.
    One axis therefore cannot mean two different edits in the adapter and in the
    merged preview.
    """
    d = np.atleast_2d(np.asarray(axis, dtype=np.float32))
    if d.ndim != 2 or d.shape[1] == 0:
        raise ValueError(f'axis is {np.shape(axis)}; expected (W,) or (rank, W)')
    if not np.isfinite(d).all():
        raise ValueError('axis contains NaN/Inf')
    gram = d @ d.T
    if not np.allclose(gram, np.eye(d.shape[0], dtype=np.float32), atol=1e-4):
        worst = float(np.abs(gram - np.eye(d.shape[0])).max())
        raise ValueError(f'axis rows must be orthonormal (max |gram - I| = {worst:.3g}); '
                         f'normalize the axis or re-orthogonalize it before export')
    return d


def axis_factors(axis, weight, strength=1.0, space='output'):
    """(A [rank,in], B [out,rank]) whose product is the repo's projection delta."""
    d = as_axis(axis)
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f'weight is {w.shape}; adapter targets are 2-D matrices')
    if not np.isfinite(w).all():
        raise ValueError('weight contains NaN/Inf')
    strength = float(strength)
    if not np.isfinite(strength) or strength < 0:
        raise ValueError('strength must be a finite number >= 0')
    if space == 'output':
        if d.shape[1] != w.shape[0]:
            raise ValueError(f'axis is {d.shape[1]}-wide but the weight writes '
                             f'{w.shape[0]} features; output-side needs the out width')
        a = d @ w
        b = -strength * d.T
    elif space == 'input':
        if d.shape[1] != w.shape[1]:
            raise ValueError(f'axis is {d.shape[1]}-wide but the weight reads '
                             f'{w.shape[1]} features; input-side needs the in width')
        a = d.copy()
        b = -strength * (w @ d.T)
    else:
        raise ValueError(f'unknown side {space!r}; expected output or input')
    return np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)


def top_axis(delta):
    """Unit top singular vector of a [out, in] delta: the rank-1 axis it carries."""
    d = np.asarray(delta, dtype=np.float32)
    if d.ndim != 2:
        raise ValueError(f'delta is {d.shape}; expected (out, in)')
    u, _s, _vt = np.linalg.svd(d, full_matrices=False)
    return u[:, 0].astype(np.float32)


def axis_from_twin(base_gguf, twin_gguf, tensor):
    """Top rank-1 axis of (twin - base) on one tensor, in the tensor's out space.

    Both files are dequantized one tensor at a time; nothing else is read. The
    result is a single unit row, i.e. the rank-1 edit the twin carries on that
    tensor -- the same axis the audit scripts recover.
    """
    base = dequantize_tensor(base_gguf, tensor)
    twin = dequantize_tensor(twin_gguf, tensor)
    if base.shape != twin.shape:
        raise ValueError(f'{tensor}: base {base.shape} vs twin {twin.shape}')
    delta = (twin - base).astype(np.float32)
    norm = float(np.linalg.norm(delta))
    if norm <= 0:
        raise ValueError(f'{tensor}: twin equals base; there is no axis to recover')
    return top_axis(delta)


# ------------------------------------------------------- safetensors container
def _st_header(payloads, metadata):
    """8-byte-LE length + padded JSON header, per the safetensors spec."""
    header, offset = {}, 0
    if metadata:
        header['__metadata__'] = {str(k): str(v) for k, v in metadata.items()}
    for name, array in payloads:
        dtype = ST_DTYPES.get(str(array.dtype))
        if dtype is None:
            raise ValueError(f'{name}: safetensors adapter tensors must be float32 or '
                             f'float16; got {array.dtype}')
        raw = array.tobytes()
        header[name] = {'dtype': dtype, 'shape': list(array.shape),
                        'data_offsets': [offset, offset + len(raw)]}
        offset += len(raw)
    blob = json.dumps(header, separators=(',', ':')).encode()
    blob += b' ' * (-len(blob) % 8)
    return struct.pack('<Q', len(blob)) + blob


def write_safetensors(path, payloads, metadata=None):
    """Write (name, ndarray) pairs as one safetensors file; returns the header.

    A pure-numpy writer, because the readers in this repo (fp4/fp8/nf4, the axis
    audit) parse the header directly and the adapter path must not need torch.
    ``payloads`` is consumed twice, so it is materialized first.
    """
    path = Path(path)
    payloads = list(payloads)
    for name, array in payloads:
        if not isinstance(array, np.ndarray) or array.dtype not in (np.float32, np.float16):
            raise ValueError(f'{name}: expected a float32/float16 ndarray')
    head = _st_header(payloads, metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as handle:
        handle.write(head)
        for _name, array in payloads:
            handle.write(array.tobytes())
    return {'path': str(path), 'bytes': path.stat().st_size, 'tensors': len(payloads)}


def read_safetensors(path):
    """(name -> array, metadata) from a safetensors file; no torch, no mmap tricks."""
    data = Path(path).read_bytes()
    if len(data) < 8:
        raise ValueError(f'{path}: shorter than one safetensors header length')
    length = struct.unpack('<Q', data[:8])[0]
    if length == 0 or 8 + length > len(data):
        raise ValueError(f'{path}: implausible safetensors header length {length}')
    header = json.loads(data[8:8 + length])
    if not isinstance(header, dict):
        raise ValueError(f'{path}: safetensors header is not an object')
    base = 8 + length
    tensors, metadata = {}, {}
    for name, info in header.items():
        if name == '__metadata__':
            metadata = dict(info or {})
            continue
        dtype = info.get('dtype')
        if dtype not in ST_READ_DTYPES:
            raise ValueError(f'{name}: unsupported safetensors dtype {dtype!r}')
        code, np_dtype = ST_READ_DTYPES[dtype]
        shape = tuple(int(x) for x in info['shape'])
        start, end = (int(x) for x in info['data_offsets'])
        if end > len(data) - base or end < start:
            raise ValueError(f'{name}: data offsets [{start}, {end}] exceed the payload')
        count = int(np.prod(shape, dtype=np.int64)) if shape else 1
        raw = np.frombuffer(data, dtype=code, count=count, offset=base + start)
        if dtype == 'F32':
            values = raw.astype(np.float32)
        elif dtype == 'F16':
            values = raw.astype(np.float32)
        elif dtype == 'F64':
            values = raw.astype(np.float32)
        else:
            values = raw
        tensors[name] = values.reshape(shape)
    return tensors, metadata


# ------------------------------------------------------------ target discovery
def lora_targets(gguf, kinds=None, layers=None):
    """{tensor name: (out, in)} for the writeback projections an adapter can carry.

    Discovery is the repo's: a residual-write suffix at the artifact's own hidden
    width (ggufgeom). Nothing is guessed from dimensions, so a q_proj that happens
    to share the width is not exported.
    """
    shapes = gguf_weight_shapes(gguf)
    width = inferred_hidden_width(shapes)
    if width is None:
        raise ValueError(f'{gguf} carries no residual-write projection at any width; '
                         f'nothing can be named against a residual axis')
    discovered = discover_writeback_targets(shapes, width)
    wanted = None if kinds is None else {str(k).strip().lower() for k in kinds if str(k).strip()}
    if wanted:
        unknown = wanted - {'attn', 'mlp'}
        if unknown:
            raise ValueError(f'unknown kind(s) {sorted(unknown)}; pick from attn, mlp')
    chosen = {}
    for layer in sorted(discovered['targets']):
        if layers is not None and int(layer) not in layers:
            continue
        for name in discovered['targets'][layer]:
            suffix = name.split('.')[2]
            kind = GGUF_TO_KIND.get(suffix)
            if kind is None:
                continue
            if wanted and kind not in wanted:
                continue
            in_width, out_width = shapes[name]
            chosen[name] = (int(out_width), int(in_width))
    if not chosen:
        raise ValueError(f'{gguf}: the discovery found no writeback tensor matching '
                         f'kinds={sorted(wanted) if wanted else "all"} on layers '
                         f'{sorted(layers) if layers else "all"}')
    return chosen, width


def _pair_names(base_name, fmt):
    if fmt == 'gguf':
        return base_name + LORA_A_SUFFIX, base_name + LORA_B_SUFFIX
    stem = base_name[:-len('.weight')] if base_name.endswith('.weight') else base_name
    parts = stem.split('.')
    layer = next((int(p) for p in parts if p.isdigit()), None)
    suffix = parts[2] if len(parts) > 2 else ''
    hf = GGUF_TO_HF.get(suffix)
    if layer is None or hf is None:
        raise ValueError(f'{base_name}: no PEFT module path for this tensor name; '
                         f'pass --module-prefix or export gguf')
    module = f'{DEFAULT_MODULE_PREFIX}.{layer}.{hf}'
    return module + PEFT_A_SUFFIX, module + PEFT_B_SUFFIX


# ------------------------------------------------------------------- exporting
def build_tensor_factors(gguf, tensor_axes, strength=1.0, space='output', kinds=None,
                         layers=None, weight_loader=None, targets=None):
    """Per-tensor axes: ``(pairs, rank, width, axis_sha256)``.

    ``tensor_axes`` maps a GGUF tensor name to ITS OWN orthonormal axis rows -- the
    shape ``edit --shape perlayer`` and a per-target fit carry: one direction per
    writeback tensor, not one shared direction. Only tensors the discovery names (and
    the kind/layer filters keep) are exported, every one needs an axis, and every axis
    must have the same rank, because one adapter file has one rank.

    ``weight_loader(name)`` is a seam for a caller that already holds dequantized
    weights; it defaults to ``dequantize_tensor`` on the base, one tensor at a time.
    """
    chosen, width = lora_targets(gguf, kinds=kinds, layers=layers)
    if targets is not None:
        unknown = [name for name in targets if name not in chosen]
        if unknown:
            raise ValueError(f'{len(unknown)} requested target(s) are not writebacks of '
                             f'{gguf} (first: {unknown[0]})')
        chosen = {name: chosen[name] for name in targets}
    missing = [name for name in sorted(chosen) if name not in tensor_axes]
    if missing:
        raise ValueError(f'{len(missing)} exported target(s) carry no axis (first: '
                         f'{missing[0]}); a per-tensor adapter needs one axis per target')
    load = weight_loader or (lambda name: dequantize_tensor(gguf, name))
    pairs, ranks, digest = [], set(), hashlib.sha256()
    for name in sorted(chosen):
        out_width, in_width = chosen[name]
        d = as_axis(tensor_axes[name])
        ranks.add(int(d.shape[0]))
        if space == 'output' and d.shape[1] != width:
            raise ValueError(f'{name}: axis is {d.shape[1]}-wide but {gguf} writes a '
                             f'{width}-wide residual stream')
        weight = load(name)
        if tuple(weight.shape) != (out_width, in_width):
            raise ValueError(f'{name}: dequantized shape {tuple(weight.shape)} disagrees with '
                             f'the header {out_width, in_width}')
        a, b = axis_factors(d, weight, strength=strength, space=space)
        pairs.append((name, a, b, out_width, in_width))
        digest.update(name.encode() + b'\0' + np.asarray(d, dtype=np.float32).tobytes())
    if len(ranks) != 1:
        raise ValueError(f'per-tensor axes disagree on rank {sorted(ranks)}; one adapter has '
                         f'one rank')
    return pairs, ranks.pop(), int(width), digest.hexdigest()


def build_factors(gguf, axis, strength=1.0, space='output', kinds=None, layers=None):
    """[(base_name, A, B, out, in)] for every discovered target, plus the axis used."""
    d = as_axis(axis)
    chosen, width = lora_targets(gguf, kinds=kinds, layers=layers)
    expected = width if space == 'output' else None
    if expected is not None and d.shape[1] != expected:
        raise ValueError(f'axis is {d.shape[1]}-wide but {gguf} writes a {expected}-wide '
                         f'residual stream; export an output-space axis of that width')
    pairs = []
    for name in sorted(chosen):
        out_width, in_width = chosen[name]
        weight = dequantize_tensor(gguf, name)
        if tuple(weight.shape) != (out_width, in_width):
            raise ValueError(f'{name}: dequantized shape {weight.shape} disagrees with '
                             f'the header {out_width, in_width}')
        a, b = axis_factors(d, weight, strength=strength, space=space)
        pairs.append((name, a, b, out_width, in_width))
    if not pairs:
        raise ValueError(f'{gguf}: no target survived the filters; nothing exported')
    return pairs, d, width


def combine_axes(rows):
    """One shared axis from several recovered rows: sign-aligned mean, normalized.

    Each recovered axis is only defined up to sign (a singular vector), so summing
    raw vectors would cancel a shared direction that one tensor recovered
    negatively. Rows are aligned to the first row before the mean, which is the
    same rule the audit scripts use.
    """
    rows = [np.asarray(row, dtype=np.float32).reshape(-1) for row in rows]
    if not rows:
        raise ValueError('no axis rows to combine')
    base = rows[0]
    if float(np.linalg.norm(base)) <= 0:
        raise ValueError('the first recovered axis is all zeros')
    total = np.zeros_like(base)
    for row in rows:
        if row.shape != base.shape:
            raise ValueError(f'axis rows disagree: {base.shape} vs {row.shape}')
        sign = 1.0 if float(row @ base) >= 0 else -1.0
        total += sign * row
    norm = float(np.linalg.norm(total))
    if norm <= 1e-12:
        raise ValueError('the recovered axes cancel out; they do not share one direction')
    return (total / norm).astype(np.float32)


def axis_from_twin_shared(base_gguf, twin_gguf, tensors=None, kinds=None, layers=None):
    """A single rank-1 axis for every target, recovered from a merged twin.

    ``tensors`` names the tensors to recover from; when omitted, every exported
    target is recovered and the rows are combined. The recovered rows are per
    tensor and only one shared axis is written, so the report says how much of
    each tensor's own axis the shared one explains -- it is a fit, not a claim
    that the twin was rank-1 on all of them.
    """
    chosen, _width = lora_targets(base_gguf, kinds=kinds, layers=layers)
    names = [t for t in (tensors or sorted(chosen)) if t]
    unknown = [t for t in names if t not in chosen]
    if unknown:
        raise ValueError(f'{unknown} is not an exported writeback target of {base_gguf}; '
                         f'known targets: {sorted(chosen)[:8]}')
    rows, per_tensor = [], []
    for name in names:
        row = axis_from_twin(base_gguf, twin_gguf, name)
        rows.append(row)
        per_tensor.append({'tensor': name, 'recovered_axis_sha256':
                           hashlib.sha256(row.tobytes()).hexdigest()})
    axis = combine_axes(rows) if len(rows) > 1 else rows[0]
    for row, item in zip(rows, per_tensor):
        item['cos_with_shared_axis'] = round(float(abs(row @ axis)), 6)
    return axis, {'recovered_from': names, 'per_tensor': per_tensor,
                  'combination': 'sign-aligned mean, normalized' if len(rows) > 1
                  else 'single tensor, used as-is'}


def load_axis(path):
    """An axis .npy: (W,) or (rank, W) float, returned as (rank, W) orthonormal rows."""
    array = np.load(Path(path), allow_pickle=False)
    if not isinstance(array, np.ndarray):
        raise ValueError(f'{path}: --axis must be a plain .npy array')
    return as_axis(np.asarray(array, dtype=np.float32))


def command_export_lora(args):
    """CLI front door: export from --axis/--axis-from-twin, or --check an adapter."""
    if args.check is not None:
        report = check_lora(args.check, args.gguf)
        if not report['ok']:
            report['note'] = ('The adapter does not verify against this base; every '
                              'problem is listed in problems and no delta is claimed '
                              'for a pair whose shapes failed.')
        return report
    provenance = None
    if args.axis is not None and args.axis_from_twin is not None:
        raise ValueError('pass --axis or --axis-from-twin, not both')
    if args.axis is not None:
        axis = load_axis(args.axis)
    elif args.axis_from_twin is not None:
        axis, provenance = axis_from_twin_shared(
            args.gguf, args.axis_from_twin, tensors=args.twin_tensor or None,
            kinds=args.kind or None, layers=set(args.layer) if args.layer else None)
    else:
        raise ValueError('provide --axis FILE or --axis-from-twin TWIN.gguf (or --check ADAPTER)')
    report = export_lora(args.gguf, args.out, axis, fmt=args.fmt, strength=args.strength,
                         space=args.space, kinds=args.kind or None,
                         layers=set(args.layer) if args.layer else None,
                         dtype=args.dtype, module_prefix=args.module_prefix)
    if provenance is not None:
        report['axis_provenance'] = provenance
    return report


def export_lora(gguf, out, axis, fmt='gguf', strength=1.0, space='output',
                kinds=None, layers=None, dtype='f32', module_prefix=None,
                tensor_axes=None, weight_loader=None, targets=None):
    """Write one adapter from one axis. ``fmt`` is 'gguf', 'safetensors' or 'both'.

    The base file is opened read-only: its sha256 is taken before the write and
    re-taken after, and a difference refuses the report instead of publishing it.

    ``tensor_axes`` ({tensor name: axis rows}) replaces the single shared ``axis``
    (pass ``axis=None``): each exported tensor then carries its own direction, the
    ``--shape perlayer`` / per-target-fit shape. ``weight_loader(name)`` lets a search
    that exports many adapters from one unchanged base dequantize each weight once.
    """
    gguf, out = Path(gguf), Path(out)
    if not gguf.is_file():
        raise ValueError(f'{gguf} is not a file')
    if fmt not in FORMATS + ('both',):
        raise ValueError(f'unknown format {fmt!r}; pick from gguf, safetensors, both')
    dtype = DTYPE_ALIASES.get(str(dtype))
    if dtype is None:
        raise ValueError(f'adapter dtype {dtype!r}: numpy has no bfloat16, so this '
                         f'writer offers float32 or float16 only')
    if (axis is None) == (tensor_axes is None):
        raise ValueError('pass exactly one of axis (one shared direction) or tensor_axes '
                         '(one direction per tensor)')
    base_before = sha256_file(gguf)
    if tensor_axes is not None:
        pairs, rank, width, axis_sha = build_tensor_factors(
            gguf, tensor_axes, strength=strength, space=space, kinds=kinds, layers=layers,
            weight_loader=weight_loader, targets=targets)
    else:
        pairs, d, width = build_factors(gguf, axis, strength=strength, space=space,
                                        kinds=kinds, layers=layers)
        rank = int(d.shape[0])
        axis_sha = hashlib.sha256(np.asarray(d, dtype=np.float32).tobytes()).hexdigest()
    alpha = float(rank)
    from gguf import GGUFReader
    arch_field = GGUFReader(str(gguf)).fields.get('general.architecture')
    arch = None
    if arch_field is not None:
        raw = arch_field.contents()
        arch = bytes(raw).decode('utf-8', 'replace') if not isinstance(raw, str) else raw
        arch = arch.strip('\x00')
    if not arch:
        raise ValueError(f'{gguf}: no general.architecture, so a llama.cpp adapter '
                         f'could not name its base (that key is required for the load '
                         f'check); the safetensors export does not need it')
    common = {
        'command': 'export-lora', 'base': {'path': str(gguf), 'sha256': base_before,
                                           'architecture': arch},
        'rank': rank, 'alpha': alpha, 'scale_alpha_over_rank': alpha / rank,
        'strength': float(strength), 'space': space, 'dtype': dtype,
        'targets': [name for name, *_ in pairs],
        'residual_width': int(width), 'axis_sha256': axis_sha,
        'convention': CONVENTION, 'base_untouched': True,
    }
    if fmt == 'both':
        out.mkdir(parents=True, exist_ok=True)
    written = []
    if fmt in ('gguf', 'both'):
        written.append(_export_gguf(out if fmt == 'gguf' else out / 'adapter-gguf.gguf',
                                    pairs, arch, rank, alpha, strength, space, dtype,
                                    base_before, axis_sha))
    if fmt in ('safetensors', 'both'):
        target = out if fmt == 'safetensors' else out / 'adapter-safetensors.safetensors'
        written.append(_export_safetensors(target, pairs, rank, alpha, strength, space,
                                           dtype, base_before, axis_sha,
                                           module_prefix or DEFAULT_MODULE_PREFIX,
                                           common['targets']))
    if sha256_file(gguf) != base_before:
        raise RuntimeError(f'{gguf} changed during the export; the adapter was written '
                           f'but the base no longer matches its recorded digest')
    report = dict(common)
    report['formats'] = written
    report['note'] = ('Adapters carry the axis, not a trained fit: A is the base weight '
                      'projected onto the axis and B is the axis itself, so B @ A equals '
                      'the merged projection delta at alpha/rank = 1. The base artifact '
                      'was read only; its digest is unchanged.')
    return report


def _export_gguf(out, pairs, arch, rank, alpha, strength, space, dtype, base_sha, axis_sha):
    """llama.cpp adapter container: general.type=adapter, adapter.type=lora."""
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} already exists')
    tensors = []
    for name, a, b, _out_w, _in_w in pairs:
        a_name, b_name = _pair_names(name, 'gguf')
        # ggufio.write_gguf takes dims in GGML order (innermost first), which is
        # the reverse of the numpy shape: A (rank,in) -> (in,rank), B (out,rank)
        # -> (rank,out). That is exactly llama-adapter.cpp's load-time check.
        a_stored = a.astype(np.float32 if dtype == 'float32' else np.float16)
        b_stored = b.astype(np.float32 if dtype == 'float32' else np.float16)
        dtype_id = FLOAT_DTYPE_IDS['f32' if dtype == 'float32' else 'f16']
        tensors.append((a_name, tuple(reversed(a_stored.shape)), dtype_id,
                        np.ascontiguousarray(a_stored).tobytes()))
        tensors.append((b_name, tuple(reversed(b_stored.shape)), dtype_id,
                        np.ascontiguousarray(b_stored).tobytes()))
    metadata = {
        'general.type': 'adapter',
        'general.architecture': arch,
        'adapter.type': 'lora',
        'adapter.lora.alpha': float(alpha),
        'jdewitt.lora.rank': int(rank),
        'jdewitt.lora.strength': float(strength),
        'jdewitt.lora.space': space,
        'jdewitt.lora.base_sha256': base_sha,
        'jdewitt.lora.axis_sha256': axis_sha,
        'jdewitt.lora.convention': GGUF_CONVENTION,
        'jdewitt.lora.targets': [name for name, *_ in pairs],
    }
    # Per-tensor alpha. llama.cpp reads ONE global adapter.lora.alpha and ignores
    # unknown KVs, so these ride beside it as the per-pair record a reader can
    # check without inventing a key llama.cpp would reject in the tensor list.
    for name, _a, _b, _out_w, _in_w in pairs:
        metadata[f'jdewitt.lora.alpha.{name}'] = float(alpha)
    written = write_gguf(out, metadata, tensors)
    # write_gguf names the artifact 'output'; every format report uses 'path' so a
    # caller can iterate the two containers without a per-format branch.
    return {'format': 'gguf', **written, 'path': str(out), 'pairs': len(pairs),
            'metadata': {k: v for k, v in metadata.items()
                         if not k.startswith('jdewitt.lora.alpha.')}}


def _export_safetensors(out, pairs, rank, alpha, strength, space, dtype, base_sha,
                        axis_sha, module_prefix, target_names):
    """PEFT-layout adapter: lora_A/lora_B per module plus adapter_config.json."""
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} already exists')
    np_dtype = np.float32 if dtype == 'float32' else np.float16
    payloads, modules, rows = [], [], []
    for name, a, b, out_w, in_w in pairs:
        a_name, b_name = _pair_names(name, 'safetensors')
        if module_prefix != DEFAULT_MODULE_PREFIX:
            layer = int(next(p for p in name.split('.') if p.isdigit()))
            hf = GGUF_TO_HF[name.split('.')[2]]
            a_name = f'{module_prefix}.{layer}.{hf}{PEFT_A_SUFFIX}'
            b_name = f'{module_prefix}.{layer}.{hf}{PEFT_B_SUFFIX}'
        payloads.append((a_name, np.ascontiguousarray(a.astype(np_dtype))))
        payloads.append((b_name, np.ascontiguousarray(b.astype(np_dtype))))
        modules.append(a_name.rsplit('.lora_A', 1)[0])
        rows.append({'gguf_tensor': name, 'module': a_name.rsplit('.lora_A', 1)[0],
                     'lora_A': list(a.shape), 'lora_B': list(b.shape),
                     'delta_norm': round(float(np.linalg.norm(b.astype(np.float32)
                                                              @ a.astype(np.float32))), 6)})
    metadata = {
        'format': 'pt',
        'jdewitt.lora.format': 'peft-adapter-v1',
        'jdewitt.lora.rank': str(rank),
        'jdewitt.lora.alpha': str(alpha),
        'jdewitt.lora.strength': str(float(strength)),
        'jdewitt.lora.space': space,
        'jdewitt.lora.base_sha256': base_sha,
        'jdewitt.lora.axis_sha256': axis_sha,
        'jdewitt.lora.convention': SAFETENSORS_CONVENTION,
    }
    written = write_safetensors(out, payloads, metadata)
    config = {
        'peft_type': 'LORA',
        'task_type': 'CAUSAL_LM',
        'adapter_type': 'LORA',
        'base_model_name_or_path': base_sha,
        'r': rank,
        'lora_alpha': alpha,
        'lora_dropout': 0.0,
        'bias': 'none',
        'fan_in_fan_out': False,
        'inference_mode': True,
        'target_modules': sorted({m.rsplit('.', 1)[-1] for m in modules}),
        'module_path_convention': DEFAULT_MODULE_PREFIX,
        'jdewitt': {
            'format': 'peft-adapter-v1',
            'convention': SAFETENSORS_CONVENTION,
            'scale_alpha_over_rank': alpha / rank,
            'strength': float(strength),
            'space': space,
            'base_sha256': base_sha,
            'axis_sha256': axis_sha,
            'gguf_tensors': target_names,
            'pairs': rows,
            'note': ('LoRA adapter exported from an axis, not trained: A = d @ W on the '
                     'source artifact and B = -strength * d.T. The module paths follow '
                     'the Llama-family PEFT layout; a different family needs '
                     '--module-prefix, and the mapping is recorded here rather than '
                     'guessed.'),
        },
    }
    config_path = out.with_suffix('.config.json')
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
    return {'format': 'safetensors', **written, 'pairs': len(pairs),
            'config': str(config_path), 'metadata': metadata}


# -------------------------------------------------------------------- checking
def _delta_from_factors(a, b):
    return np.asarray(b, dtype=np.float32) @ np.asarray(a, dtype=np.float32)


def _kv_field(fields, key):
    field = fields.get(key)
    return None if field is None else field.contents()


def _kv_text(fields, key):
    raw = _kv_field(fields, key)
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).decode('utf-8', 'replace').strip('\x00')
    return str(raw)


def _kv_float(fields, key):
    raw = _kv_field(fields, key)
    if raw is None:
        return None
    return float(np.asarray(raw).ravel()[0])


def _gguf_tensor_matrix(tensor):
    """A tensor's values as numpy in *logical* (reversed ne) order.

    ``tensor.data`` is a typed array for float types and uint8 for quantized
    ones, so the bytes are taken through ``tobytes()`` and handed to the same
    decoder the edit path uses -- a dtype cast here would truncate floats to
    integers instead of reinterpreting their bytes.
    """
    from .ggufio import decode_values
    raw = np.frombuffer(np.ascontiguousarray(tensor.data).tobytes(), dtype=np.uint8)
    flat = decode_values(raw, tensor.tensor_type.name, int(tensor.n_elements))
    ne = tuple(int(x) for x in np.asarray(tensor.shape).ravel())
    return np.asarray(flat, dtype=np.float32).reshape(ne[::-1])


def _check_gguf(adapter, gguf):
    from gguf import GGUFReader
    reader = GGUFReader(str(adapter))
    fields = reader.fields
    problems = []

    general_type = _kv_text(fields, 'general.type')
    adapter_type = _kv_text(fields, 'adapter.type')
    alpha = _kv_float(fields, 'adapter.lora.alpha')
    if general_type != 'adapter':
        problems.append(f'general.type is {general_type!r}, llama.cpp requires "adapter"')
    if adapter_type != 'lora':
        problems.append(f'adapter.type is {adapter_type!r}, llama.cpp requires "lora"')
    arch = _kv_text(fields, 'general.architecture')
    base_shapes = gguf_weight_shapes(gguf)
    by_name = {t.name: t for t in reader.tensors}
    rank = None
    rows = []
    pairs = sorted({name[:-len(LORA_A_SUFFIX)] for name in by_name
                    if name.endswith(LORA_A_SUFFIX)})
    if not pairs:
        problems.append('no .lora_a tensors: this is not a LoRA adapter')
    for base_name in pairs:
        a_name, b_name = base_name + LORA_A_SUFFIX, base_name + LORA_B_SUFFIX
        if b_name not in by_name:
            problems.append(f'{base_name}: .lora_a without .lora_b')
            continue
        if base_name not in base_shapes:
            problems.append(f'{base_name}: not a tensor of the supplied base')
            continue
        a_ne = tuple(int(x) for x in by_name[a_name].shape)
        b_ne = tuple(int(x) for x in by_name[b_name].shape)
        in_width, out_width = (int(x) for x in base_shapes[base_name])
        a_ok = a_ne[0] == in_width and a_ne[1] == b_ne[0]
        b_ok = b_ne[1] == out_width and len(b_ne) == 2
        rank_here = a_ne[1]
        if rank is None:
            rank = rank_here
        elif rank != rank_here:
            problems.append(f'{base_name}: rank {rank_here} disagrees with {rank}')
        if not a_ok or not b_ok or len(a_ne) != 2:
            problems.append(
                f'{base_name}: lora_a ne={a_ne} lora_b ne={b_ne}; expected '
                f'({in_width},rank)/(rank,{out_width}) for base ne=({in_width},{out_width})')
            continue
        a_mat = _gguf_tensor_matrix(by_name[a_name])
        b_mat = _gguf_tensor_matrix(by_name[b_name])
        if tuple(a_mat.shape) != (rank_here, in_width) or \
                tuple(b_mat.shape) != (out_width, rank_here):
            problems.append(f'{base_name}: stored factors read back as {a_mat.shape}/'
                            f'{b_mat.shape}, not (rank,in)/(out,rank)')
            continue
        scale = (alpha / rank_here) if alpha else 1.0
        delta = scale * _delta_from_factors(a_mat, b_mat)
        weight = dequantize_tensor(gguf, base_name)
        weight_norm = float(np.linalg.norm(weight))
        delta_norm = float(np.linalg.norm(delta))
        rows.append({'gguf_tensor': base_name, 'base_shape': [out_width, in_width],
                     'lora_a_shape': list(a_ne), 'lora_b_shape': list(b_ne),
                     'rank': rank_here, 'shapes_verified': True,
                     'implied_delta_norm': round(delta_norm, 6),
                     'base_weight_norm': round(weight_norm, 6),
                     'relative_delta': round(delta_norm / (weight_norm + 1e-12), 6)})
    return {'command': 'export-lora', 'ok': not problems, 'problems': problems, 'format': 'gguf',
            'adapter': str(adapter), 'base': str(gguf), 'architecture': arch,
            'general_type': general_type, 'adapter_type': adapter_type,
            'alpha': alpha, 'rank': rank,
            'scale_alpha_over_rank': (alpha / rank) if alpha and rank else 1.0,
            'tensors': rows, 'pairs': len(rows),
            'implied_delta_norm_total': round(float(sum(r['implied_delta_norm'] ** 2
                                                        for r in rows) ** 0.5), 6)}


def _check_safetensors(adapter, gguf):
    tensors, metadata = read_safetensors(adapter)
    problems = []
    rank = None
    alpha = None
    try:
        rank = int(metadata['jdewitt.lora.rank'])
        alpha = float(metadata['jdewitt.lora.alpha'])
    except (KeyError, TypeError, ValueError):
        problems.append('missing/invalid jdewitt.lora.rank or jdewitt.lora.alpha metadata')
    if rank is not None and rank < 1:
        problems.append(f'declared rank {rank} is not a positive integer')
        rank = None
    if alpha is not None and alpha <= 0:
        problems.append(f'declared alpha {alpha} is not positive')
        alpha = None
    base_shapes = gguf_weight_shapes(gguf)
    by_hf = {}
    for name in tensors:
        if name.endswith(PEFT_A_SUFFIX):
            by_hf[name[:-len(PEFT_A_SUFFIX)]] = name
    rows = []
    for module, a_name in sorted(by_hf.items()):
        b_name = module + PEFT_B_SUFFIX
        if b_name not in tensors:
            problems.append(f'{module}: lora_A without lora_B')
            continue
        a = tensors[a_name]
        b = tensors[b_name]
        layer = next((int(p) for p in module.split('.') if p.isdigit()), None)
        # Match on the last TWO path components so 'self_attn.o_proj' is not read
        # as a bare 'o_proj': a module table keyed by the short suffix alone would
        # also accept e.g. 'linear_attn.out_proj', which is a different tensor.
        tail = '.'.join(module.split('.')[-2:])
        gguf_suffix = {'self_attn.o_proj': 'attn_output',
                       'mlp.down_proj': 'ffn_down'}.get(tail)
        base_name = f'blk.{layer}.{gguf_suffix}.weight' if (layer is not None and
                                                           gguf_suffix) else None
        if base_name is None or base_name not in base_shapes:
            problems.append(f'{module}: no base tensor this module path maps to '
                            f'(mapped {base_name!r})')
            continue
        in_width, out_width = (int(x) for x in base_shapes[base_name])
        expected_a = (a.shape[0] if rank is None else rank, in_width)
        expected_b = (out_width, a.shape[0] if rank is None else rank)
        if tuple(a.shape) != expected_a or tuple(b.shape) != expected_b:
            problems.append(f'{module}: lora_A {list(a.shape)} / lora_B {list(b.shape)}; '
                            f'expected {list(expected_a)} / {list(expected_b)}')
            continue
        if a.ndim != 2 or b.ndim != 2:
            problems.append(f'{module}: factors are not 2-D')
            continue
        scale = (alpha / rank) if (alpha is not None and rank) else 1.0
        delta = scale * _delta_from_factors(a, b)
        weight = dequantize_tensor(gguf, base_name)
        weight_norm = float(np.linalg.norm(weight))
        delta_norm = float(np.linalg.norm(delta))
        rows.append({'gguf_tensor': base_name, 'module': module,
                     'base_shape': [out_width, in_width],
                     'lora_a_shape': list(a.shape), 'lora_b_shape': list(b.shape),
                     'shapes_verified': True, 'rank': int(a.shape[0]),
                     'implied_delta_norm': round(delta_norm, 6),
                     'base_weight_norm': round(weight_norm, 6),
                     'relative_delta': round(delta_norm / (weight_norm + 1e-12), 6)})
    return {'command': 'export-lora', 'ok': not problems, 'problems': problems,
            'format': 'safetensors',
            'adapter': str(adapter), 'base': str(gguf),
            'architecture': metadata.get('jdewitt.lora.format'),
            'general_type': None, 'adapter_type': 'lora', 'alpha': alpha, 'rank': rank,
            'scale_alpha_over_rank': (alpha / rank) if alpha and rank else 1.0,
            'tensors': rows, 'pairs': len(rows),
            'implied_delta_norm_total': round(float(sum(r['implied_delta_norm'] ** 2
                                                        for r in rows) ** 0.5), 6),
            'convention': SAFETENSORS_CONVENTION}


def _sniff(adapter):
    """'gguf' or 'safetensors', decided by the bytes rather than the suffix."""
    head = adapter.read_bytes()[:8]
    if head[:4] == b'GGUF':
        return 'gguf'
    if len(head) == 8:
        length = struct.unpack('<Q', head)[0]
        if 2 <= length <= 100_000_000 and adapter.stat().st_size > 8 + length:
            return 'safetensors'
    raise ValueError(f'{adapter}: neither a GGUF magic nor a safetensors header length; '
                     f'--adapter must be an adapter this tool wrote or a llama.cpp one')


def check_lora(adapter, gguf):
    """Verify an adapter's tensor shapes against a supplied GGUF; report the delta.

    The base is only opened for its tensor table and for one dequantized weight
    per pair (to give the implied delta a scale); nothing is written.
    """
    adapter, gguf = Path(adapter), Path(gguf)
    if not adapter.is_file():
        raise ValueError(f'{adapter} is not a file')
    if not gguf.is_file():
        raise ValueError(f'{gguf} is not a file')
    return _check_gguf(adapter, gguf) if _sniff(adapter) == 'gguf' \
        else _check_safetensors(adapter, gguf)
