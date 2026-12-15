# SPDX-License-Identifier: AGPL-3.0-only
"""GGUF-native quantized tensor editing: dequantize -> edit -> requantize.

Edits quantized tensors without converting the whole file: tensors that are
not named keep their bytes verbatim, the header/metadata/info array is copied
verbatim, and tensor data offsets stay valid because each edited tensor is
requantized to the same block layout and size. Output files load in
llama.cpp with no flags. No model, no device — numpy only.
"""
import shutil
import mmap
import math
import json
import os
import time
import hashlib
import struct
import numpy as np
from pathlib import Path
from .errors import SidecarRefused
from .quants import CODECS


def _plan(reader, edits, scale=1.0, allow_inversion=False):
    """Validated per-tensor edit plans, shared by the copy and in-place paths.

    ``edits`` maps a tensor name to a float32 delta of the tensor's logical
    shape, to ``(axis, space)`` exactly like ``_patch_inplace``, or to an
    ``ExpertProjection`` (a per-expert map from :mod:`jdewitt.moe`). A tuple is
    kept as a projection so the writer computes the delta from the very tensor
    it dequantizes: that is the difference between one dequant pass and two
    over the same artifact.

    Sibling biases of output-space projected weights are added by the caller
    (``sibling_bias_edits``) before planning, so both writers see one edit map and
    a bad bias width refuses before any bytes move.
    """
    # The coefficient is checked against EVERY axis in the map before a single tensor is
    # planned: a scale above 1 is an inversion, and an inversion that reaches the write
    # loop is a model nobody can use that every cosine gate certifies.
    guard_edits(edits, scale, allow_inversion=allow_inversion, where='edit')
    plans = []
    for name, edit in edits.items():
        tensor, dtype, bs, els, n, quantize, dequantize, offset, n_bytes, shape = _tensor_info(reader, name)
        if isinstance(edit, tuple):
            axis, space = edit
            axis = np.asarray(axis, dtype=np.float32)  # (W,) or (k, W): never flatten a subspace
            if axis.ndim not in (1, 2):
                raise ValueError(f'axis for {name} is {axis.ndim}-D; expected (W,) or (k, W)')
            # A vector (a bias) has one side; indexing shape[1] on it is an error.
            # A stacked expert tensor is [E, out, in], so the width is the second-to-last
            # dim for output space, not shape[0] (that is the expert count).
            want = axis_width(shape, space)
            if axis.shape[-1] != want:
                raise ValueError(f'axis for {name} is {axis.shape[-1]}-wide, {space} space needs {want}')
            if not np.isfinite(axis).all():
                raise ValueError(f'axis for {name} contains NaN/Inf')
            if len(shape) == 1 and axis.ndim != 1:
                # A sibling bias is planned from the weight's axis, and a rank-k axis
                # cannot project a vector: (k, W) against (W,) would broadcast wrong or
                # raise inside the write loop. Refuse HERE, at planning time, because
                # the write loop runs after earlier tensors have already moved — a
                # refusal there leaves a half-edited artifact.
                raise ValueError(f'{name}: a {axis.shape[0]}-direction subspace cannot '
                                 f'project a vector tensor; a bias needs a single axis')
            kind = ('project', axis, space)
        elif _is_expert_projection(edit):
            _check_expert_projection(name, edit, shape, bs, els)
            kind = ('expert', edit, edit.space)
        else:
            delta = np.asarray(edit, dtype=np.float32)
            if delta.shape != shape:
                raise ValueError(f'delta for {name} has shape {delta.shape}, tensor shape is {shape}')
            if not np.isfinite(delta).all():
                raise ValueError(f'delta for {name} contains NaN/Inf')
            kind = ('delta', delta.reshape(-1), None)
        if n != int(np.prod(shape)):
            raise ValueError(f'tensor {name}: {n} values for shape {shape}')
        # Both consumers (copy and in-place) unpack their own tuple; the tensor
        # object is carried because edit_tensors needs its bytes.
        plans.append((name, tensor, dtype, bs, els, n, quantize, dequantize, offset,
                      n_bytes, shape, kind))
    return plans


def _is_expert_projection(edit):
    """True for a per-expert edit, without importing jdewitt.moe at module load."""
    return hasattr(edit, 'axes') and hasattr(edit, 'dim') and hasattr(edit, 'space')


def _check_expert_projection(name, projection, shape, bs, els):
    """Validate a per-expert edit against the tensor, before any byte is written.

    Three things have to hold for the promise "untouched experts are
    byte-identical" to be storeable at all: the expert dim must be a leading dim
    of this tensor (the last two are ``(out, in)``, which is what
    ``axis_width()`` indexes), every named expert must exist, and the selected
    experts' rows must fall on whole quantizer BLOCKS — a block that straddles an
    untouched expert's row would rewrite a few of its bytes when requantized.
    The last one is a property of the artifact, so it is a refusal with the
    numbers, not a silent widening of the write set.
    """
    from .moe import row_runs, row_mask, plane_shape

    dims = tuple(int(x) for x in shape)
    if len(dims) < 3:
        raise ValueError(f'{name}: a per-expert edit needs a fused stack, its shape is '
                         f'{list(dims)}; a 2-D tensor takes the ordinary (axis, space) form')
    dim = projection.dim
    if dim is None or dim not in range(len(dims) - 1):
        raise ValueError(f'{name}: expert dim {dim!r} must be one of the dims of '
                         f'{list(dims)} that leaves a 2-D (out, in) plane behind (every dim but '
                         f'the last)')
    count = int(dims[dim])
    bad = [int(expert) for expert in projection.experts()
           if int(expert) < 0 or int(expert) >= count]
    if bad:
        raise ValueError(f'{name}: expert(s) {bad} outside the {count} experts on logical dim '
                         f'{dim} of {list(dims)}')
    # Ask the WIDTH of the plane, never of the stack: on a transposed stack
    # [out, experts, in] the 3-D shape[-2] is the expert count, so `axis_width` of
    # the stack would validate an axis of the wrong width.
    want = axis_width(plane_shape(dims, dim), projection.space)
    wrong = {int(expert): int(np.asarray(axis).shape[-1])
             for expert, axis in projection.axes.items()
             if int(np.asarray(axis).shape[-1]) != int(want)}
    if wrong:
        raise ValueError(f'{name}: per-expert axis width(s) {wrong} do not match the {want}-wide '
                         f'{projection.space} space of the plane {list(plane_shape(dims, dim))} '
                         f'(stack {list(dims)})')
    mask, rows = row_mask(dims, dim, projection.experts())
    row_len = int(dims[-1])
    for first, count_rows in row_runs(mask):
        start, end = first * row_len, (first + count_rows) * row_len
        if start % els or end % els:
            raise ValueError(
                f'{name}: the edited rows of experts {projection.experts()} start at value '
                f'{start} and end at {end}, which is not a whole number of {els}-value '
                f'quantizer blocks. Re-encoding a straddling block would rewrite bytes of an '
                f'untouched expert, so this refuses instead of shipping an edit that is not '
                f'confined to the experts it names')
    return dim


def _expert_change(projection, values, shape, scale, space, allow_inversion=False):
    """``edited`` with only the named experts' planes projected, and their rows.

    The expert dim is moved to the front, each named expert's plane is projected
    with ``axis_delta`` (giving ``W_e <- W_e - a_e (a_e^T W_e)`` per expert), and
    the result is moved back. Every unnamed expert's plane is untouched, so its
    values are the dequantized bytes and re-quantizing them would be a no-op —
    the writer only writes the named experts' blocks anyway.
    """
    from .ggufio import axis_delta
    from .moe import row_mask

    dims = tuple(int(x) for x in shape)
    order = (int(projection.dim),) + tuple(i for i in range(len(dims))
                                           if i != int(projection.dim))
    inverse = tuple(int(np.argsort(order)[i]) for i in range(len(order)))
    stacked = np.array(np.transpose(values, order), dtype=np.float32, copy=True)
    for expert, axis in sorted(projection.axes.items()):
        plane = stacked[int(expert)]
        stacked[int(expert)] = plane + axis_delta(np.asarray(axis, dtype=np.float32), plane,
                                                  scale, space,
                                                  allow_inversion=allow_inversion)
    edited = np.ascontiguousarray(np.transpose(stacked, inverse))
    mask, _rows = row_mask(dims, projection.dim, projection.experts())
    return edited, mask


def _expert_block_ranges(shape, dim, experts, els):
    """[(block_start, block_count)] covering exactly the named experts' blocks."""
    from .moe import row_mask, row_runs

    dims = tuple(int(x) for x in shape)
    mask, _rows = row_mask(dims, dim, experts)
    row_len = int(dims[-1])
    ranges, last_end = [], None
    for first, count_rows in row_runs(mask):
        start = (first * row_len) // els
        end = ((first + count_rows) * row_len) // els
        if last_end is not None and start <= last_end:
            ranges[-1] = (ranges[-1][0], end - ranges[-1][0])
        else:
            ranges.append((start, end - start))
        last_end = end
    return ranges


def _expert_block_owner(shape, dim, els):
    """{block index: expert} for every block that lies wholly inside one expert.

    Only used to ATTRIBUTE the delivered cosine per expert in the report; the
    write set is ``_expert_block_ranges``, which is computed from the same row
    mask and is what the write actually uses.
    """
    from .moe import row_mask, row_runs

    dims = tuple(int(x) for x in shape)
    row_len = int(dims[-1])
    owners = {}
    for expert in range(int(dims[dim])):
        mask, _rows = row_mask(dims, dim, [expert])
        for first, count_rows in row_runs(mask):
            start = (first * row_len) // els
            end = ((first + count_rows) * row_len) // els
            for block in range(start, end):
                owners[block] = expert
    return owners


def _patch_experts(handle, name, raw_u8, raw, dtype, bs, els, n, n_bytes, shape,
                   projection, offset, quantize, dequantize, scale, min_cos,
                   renormalize=False):
    """Write ONLY the named experts' blocks of one fused stack.

    ``new_raw`` starts as a copy of the stored bytes and only the block ranges of
    the named experts are ever requantized into it, so an untouched expert's
    bytes cannot change: not "should not", cannot — nothing writes them. That is
    the property the revert log's per-expert record and the check script assert
    against the pristine file.
    """
    from .moe import renormalize_experts, row_mask

    values = dequantize(raw_u8, n).astype(np.float32).reshape(shape)
    edited, mask = _expert_change(projection, values, shape, scale, projection.space)
    if renormalize:
        # Row-magnitude preservation inside each edited plane, the same expression
        # the whole-tensor path uses, so an expert edit is not a second meaning of
        # `--repair renorm`.
        edited = renormalize_experts(edited, values, projection)
    if not np.isfinite(edited).all():
        raise ValueError(f'edited tensor {name} contains NaN/Inf')
    experts = projection.experts()
    ranges = _expert_block_ranges(shape, projection.dim, experts, els)
    flat_base = values.reshape(-1)
    flat_edited = edited.reshape(-1)
    new_raw = np.array(raw_u8, dtype=np.uint8, copy=True)
    # The edited value range each block covers; every range is block-aligned
    # (`_check_expert_projection` refused the artifact otherwise), so a block is
    # never partially inside an untouched expert.
    for start, count_blocks in ranges:
        value0 = start * els
        value1 = (start + count_blocks) * els
        piece = quantize(np.ascontiguousarray(flat_edited[value0:value1]))
        if piece.size != count_blocks * bs:
            raise ValueError(f'requantized {name}: {count_blocks} blocks produced '
                             f'{piece.size} bytes, expected {count_blocks * bs}')
        new_raw[start * bs:(start + count_blocks) * bs] = piece
    changed = np.any(new_raw.reshape(-1, bs) != np.asarray(raw_u8).reshape(-1, bs), axis=-1)
    in_ranges = np.zeros(changed.size, dtype=bool)
    for start, count_blocks in ranges:
        in_ranges[start:start + count_blocks] = True
    stray = int(np.count_nonzero(changed & ~in_ranges))
    if stray:
        # Cannot happen after the aligned write above; if it ever does, the edit
        # is not confined to the experts it names and the caller must not ship it.
        raise RuntimeError(f'{name}: {stray} blocks outside the edited experts changed; '
                           f'the per-expert write set is not confined')
    edited_blocks = int(np.count_nonzero(changed))
    owners = _expert_block_owner(shape, projection.dim, els)
    per_expert = {expert: {'rows': 0, 'blocks': 0, 'delta_sq': 0.0, 'base_sq': 0.0,
                           'dot': 0.0, 'real_sq': 0.0, 'intended_sq': 0.0}
                  for expert in experts}
    for expert in experts:
        own_mask, _rows = row_mask(tuple(int(x) for x in shape), projection.dim, [expert])
        per_expert[expert]['rows'] = int(np.count_nonzero(own_mask))
    intended_all = flat_edited - flat_base
    cos = None
    if edited_blocks:
        for start, count_blocks in ranges:
            if not changed[start:start + count_blocks].any():
                continue
            value0 = start * els
            value1 = (start + count_blocks) * els
            realized = dequantize(np.frombuffer(new_raw[start * bs:(start + count_blocks) * bs]
                                               .tobytes(), dtype=np.uint8),
                                  count_blocks * els).astype(np.float32)
            actual = realized - flat_base[value0:value1]
            wanted = intended_all[value0:value1]
            for offset_in_range, block in enumerate(range(start, start + count_blocks)):
                expert = owners.get(block)
                if expert is None:
                    continue
                lo = offset_in_range * els
                row = per_expert[expert]
                a, w = actual[lo:lo + els], wanted[lo:lo + els]
                row['blocks'] += int(changed[block])
                row['dot'] += float(np.dot(a, w))
                row['real_sq'] += float(np.dot(a, a))
                row['intended_sq'] += float(np.dot(w, w))
                row['delta_sq'] += float(np.dot(w, w))
                base_slice = flat_base[value0 + lo:value0 + lo + els]
                row['base_sq'] += float(np.dot(base_slice, base_slice))
        dot = sum(row['dot'] for row in per_expert.values())
        real_sq = sum(row['real_sq'] for row in per_expert.values())
        want_sq = sum(row['intended_sq'] for row in per_expert.values())
        if want_sq > 0:
            cos = dot / math.sqrt(real_sq * want_sq) if real_sq > 0 else 0.0
    detail = {}
    for expert in experts:
        row = per_expert[expert]
        detail[str(expert)] = {
            'rows': row['rows'], 'blocks_written': row['blocks'],
            'delta_norm': round(math.sqrt(max(row['delta_sq'], 0.0)), 6),
            'relative_rms_delta': round(math.sqrt(row['delta_sq'] / max(row['base_sq'], 1e-30)), 6)
            if row['base_sq'] else 0.0,
            'delivered_cos': (round(row['dot'] / math.sqrt(row['real_sq'] * row['intended_sq']), 6)
                              if row['real_sq'] > 0 and row['intended_sq'] > 0 else None)}
    del edited, values, flat_edited, flat_base, intended_all
    # The proof byte is the first block the patch actually changed, read back
    # from disk by the caller after every write has landed.
    first = None
    for block in np.flatnonzero(changed):
        first = (offset + int(block) * bs, new_raw[int(block) * bs:(int(block) + 1) * bs].tobytes())
        break
    moved_sq = sum(row['delta_sq'] for row in per_expert.values())
    base_sq = sum(row['base_sq'] for row in per_expert.values())
    report = {
        'tensor': name, 'dtype': dtype, 'blocks': int(n // els),
        'changed_blocks': edited_blocks,
        'rms_delta': round(math.sqrt(moved_sq / n) if n else 0.0, 6),
        'relative_rms_delta': (round(math.sqrt(moved_sq / n) / math.sqrt(base_sq / n), 6)
                               if base_sq > 0 and n else 0.0),
        'delivered_cos': None if cos is None else round(float(cos), 6),
        'expert_edit': {'dim': int(projection.dim), 'space': projection.space,
                        'experts_edited': experts,
                        'experts_untouched': [expert for expert in range(int(shape[projection.dim]))
                                              if expert not in experts],
                        'axis_sha256': projection.digest(),
                        'per_expert': detail},
    }
    breach = None
    if min_cos is not None and cos is not None and float(cos) < float(min_cos):
        breach = {'tensor': name, 'cos': round(float(cos), 6), 'floor': float(min_cos),
                  'dtype': dtype, 'changed_blocks': edited_blocks}
    if first is not None:
        handle.seek(first[0])
        handle.write(first[1])
        for start, count_blocks in ranges:
            if not changed[start:start + count_blocks].any():
                continue
            byte0 = start * bs
            handle.seek(offset + byte0)
            handle.write(new_raw[byte0:(start + count_blocks) * bs].tobytes())
    return {'report': report, 'proof': first, 'breach': breach}


def _tensor_info(reader, name):
    tensor = next((t for t in reader.tensors if t.name == name), None)
    if tensor is None:
        raise ValueError(f'no tensor {name!r} in file')
    dtype = tensor.tensor_type.name
    if dtype not in CODECS:
        raise ValueError(f'tensor {name!r} has dtype {dtype}; this tool edits {", ".join(sorted(CODECS))}')
    block_bytes, block_els, quantize, dequantize = CODECS[dtype]
    offset = int(tensor.data_offset)
    n_bytes = int(tensor.n_bytes)
    if n_bytes % block_bytes:
        raise ValueError(f'tensor {name!r} byte size {n_bytes} is not a whole number of {dtype} blocks')
    n = n_bytes // block_bytes * block_els
    # tensor.shape is ggml ne order (innermost first). Flat tensor bytes are
    # C-order of the numpy logical array, whose shape is reversed(tensor.shape)
    # — the convention GGUFWriter enforces and gguf_edit relies on. shape below
    # is that LOGICAL shape (e.g. weight [out, in]).
    shape = tuple(int(x) for x in np.asarray(tensor.shape).ravel())[::-1]
    return tensor, dtype, block_bytes, block_els, n, quantize, dequantize, offset, n_bytes, shape


def axis_width(shape, space):
    """The width an axis must have to project a tensor of this LOGICAL shape.

    ``shape`` is the ggufio logical shape (reversed ggml dims): a bias is ``(out,)``,
    a weight ``[out, in]``, a stacked expert tensor ``[E, out, in]``. ``axis_delta``
    recurses down to the last two dims, so 'output' always indexes ``shape[-2]`` and
    'input' ``shape[-1]`` — for a 2-D weight that is exactly ``shape[0]``/``shape[1]``.
    Indexing ``shape[0]``/``shape[1]`` directly is only right for 2-D and reads an
    expert count as the output width on a stack, refusing a perfectly good axis.
    """
    if len(shape) == 1:
        # A vector (a bias) has one side: output and input name the same projection.
        return shape[0]
    return shape[-2] if space == 'output' else shape[-1]


# The band a projection coefficient can live in and still be a REMOVAL. `scale` is the
# amount subtracted from the along-axis component, not a strength: 1.0 removes the
# direction (factor 0), 0.9 removes 90% of it, and anything outside [0, 1] stops being a
# removal at all (see `along_axis_factor`).
SCALE_BAND = (0.0, 1.0)


def along_axis_factor(scale, axis=None):
    """The factor every edited tensor's ALONG-AXIS component is multiplied by.

    The writers compute ``W' = W - scale * a (a . W)`` (``space='output'``; the input
    space is the transpose). Split W into its component along ``a``, ``P = a (a . W)``,
    and the rest: the edited tensor is ``(W - P) + (1 - scale*|a|^2) P``. The factor in
    front of P is this function's value, and it is the only number in the whole edit that
    carries a SIGN:

    * ``1.0`` -- ``scale`` 0: nothing moved;
    * ``0.0`` -- ``scale`` 1: the direction is gone (a removal);
    * ``0.0 < f < 1`` -- partial removal;
    * ``f < 0`` -- the direction is still there, amplified, with the OPPOSITE sign. This
      is not "removed harder": it is an inversion, and it is what a scale above 1 does;
    * ``f > 1`` -- the direction is added (a negative scale).

    ``cos(edited, base)`` and any drift reading are functions of ``|f|``, not of ``f``:
    the norm ``|W'|^2 = |W - P|^2 + f^2 |P|^2`` is EXACTLY invariant under ``f -> -f``,
    and the cosine differs only by the signed cross term, which is second order in the
    axis' share of the tensor. That is why a 27B artifact with f = -3.0 reported
    cos 0.998, passed ``--min-cos 0.95`` and produced tone soup: both gates are blind to
    the sign this function reports.
    """
    a = None if axis is None else np.asarray(axis, dtype=np.float64)
    if a is None:
        return 1.0 - float(scale)
    rows = a.reshape(-1, a.shape[-1])
    # The writer normalises a non-unit direction before it projects (``axis_delta``), so the
    # factor in front of the applied component is 1 - scale for every non-empty row.
    # Reporting 1 - scale*|a|^2 here would describe an arithmetic the bytes do not use. An
    # all-zero direction projects nothing and leaves the factor at 1.
    if not np.any(np.sum(rows ** 2, axis=1) > 0):
        return 1.0
    return 1.0 - float(scale)


def declared_along_axis_factor(scale):
    """``1 - scale``: the factor the coefficient means against a UNIT axis.

    This is the number the CLI convention is written in, and the band is checked on it:
    scale 0.5 means "keep half", 1.0 means "remove", anything else is not a removal. The
    axis' own norm is a separate fact (``realized_along_axis_factor``) and is reported
    rather than folded in here: a caller whose direction is not unit-length has already
    changed the edit by ``|a|^2``, and that wants saying, not hiding inside the band.
    """
    return 1.0 - float(scale)


def realized_along_axis_factor(scale, axis):
    """The factor the writer actually applies to this axis: ``1 - scale`` on a direction.

    The direction is normalised before the projection, so a caller's unnormalised row does
    not change what ``scale`` means.
    """
    return along_axis_factor(scale, axis)


def guard_scale(scale, axis=None, allow_inversion=False, where='edit'):
    """Refuse an edit whose along-axis factor is not a removal; return the factor.

    Called by every writer and every preview before a byte moves, so ``--scale 4.0``
    stops with SCALE_INVERTS naming the factor it would have applied instead of quietly
    writing an inverted model. ``allow_inversion`` is the explicit opt-in for an
    over-ablation experiment; the factor is reported either way.
    """
    from .errors import ScaleRefused

    factor = declared_along_axis_factor(scale)
    realized = factor if axis is None else along_axis_factor(scale, axis)
    if allow_inversion:
        return realized
    if factor < 0.0:
        raise ScaleRefused(
            'SCALE_INVERTS',
            f'{where}: scale {scale:g} puts the along-axis factor at {factor:+.4f}, so the edit '
            f'would INVERT the direction it says it removes (a negative factor keeps the '
            f'direction and amplifies it with the opposite sign). The band that removes is '
            f'[0, 1] at scale 0..1: 1.0 removes the direction, 0.9 removes 90% of it, 0.0 '
            f'moves nothing. cos and drift cannot catch this - they depend on the factor\'s '
            f'magnitude, not its sign - which is how a scale-4.0 artifact shipped at factor '
            f'-3.0 with cos 0.998. Nothing was written. Pass --allow-inverted-scale if an '
            f'over-ablation is really what you want.',
            next_command=None, factor=factor)
    if factor > 1.0:
        raise ScaleRefused(
            'SCALE_AMPLIFIES',
            f'{where}: scale {scale:g} puts the along-axis factor at {factor:+.4f}, so the edit '
            f'would ADD the direction with its original sign instead of removing it. Nothing '
            f'was written; pass a scale in [0, 1] (or --allow-inverted-scale if adding the '
            f'direction is what you meant).',
            next_command=None, factor=factor)
    return realized


def _axis_of(edit):
    """The axes a writer's edit carries, or None for a plain delta."""
    if isinstance(edit, tuple):
        return np.asarray(edit[0], dtype=np.float32)
    axes = getattr(edit, 'axes', None)
    if axes:
        return np.stack([np.asarray(a, dtype=np.float32)
                         for a in (axes.values() if isinstance(axes, dict) else axes)])
    return None


def guard_edits(edits, scale, allow_inversion=False, where='edit'):
    """Refuse on the worst factor across every tensor an edit map touches.

    One call per writer, before the first byte: the refusal names the tensor whose factor
    is worst, so the caller sees which operand was the problem. A delta edit has no axis
    and therefore no factor to check (the sign is the caller's own data).
    """
    from .errors import ScaleRefused

    declared = declared_along_axis_factor(scale)
    worst, worst_name, factors = None, None, {}
    for name, edit in edits.items():
        axis = _axis_of(edit)
        if axis is None:
            continue
        realized = along_axis_factor(scale, axis)
        factors[name] = realized
        if worst is None or realized < worst:
            worst, worst_name = realized, name
    if worst is None:
        return {}
    # Both readings have to be a removal: the coefficient (what the caller declared) and the
    # realised factor (which the axes as given decide). An unnormalised direction is the same
    # inversion through a different door, so the worst of the two is what the band sees.
    worst = min(declared, worst)
    if not allow_inversion and worst < -1e-6:
        raise ScaleRefused(
            'SCALE_INVERTS',
            f'{where}: scale {scale:g} puts the along-axis factor at {worst:+.4f} on '
            f'{worst_name}, so the edit would INVERT the direction it says it removes (a '
            f'negative factor keeps the direction and amplifies it with the opposite sign). '
            f'The band that removes is scale 0..1: 1.0 removes the direction, 0.9 removes '
            f'90% of it. cos and drift cannot catch this - they depend on the factor\'s '
            f'magnitude, not its sign. Nothing was written. Pass --allow-inverted-scale for '
            f'an over-ablation.',
            factor=worst)
    if not allow_inversion and worst > 1.0:
        raise ScaleRefused(
            'SCALE_AMPLIFIES',
            f'{where}: scale {scale:g} puts the along-axis factor at {worst:+.4f} on '
            f'{worst_name}, so the edit would ADD the direction with its original sign '
            f'instead of removing it. Nothing was written.',
            factor=worst)
    return factors


def axis_delta(axis, matrix, scale=1.0, space='output', allow_inversion=False):
    """delta for a 1-D direction or a k-direction subspace (rows orthonormal).

    A subspace removal is `W - D^T D W`, i.e. the sum of its rank-1 projections, so one
    helper serves rank-1 and rank-k and the two can never drift apart. A stacked
    expert tensor [E, out, in] is projected per expert: every expert writes the same
    residual stream, so the same axis applies inside each slice.
    """
    a = np.asarray(axis, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    # Every caller - both writers, the preview, the delivered-edit compare, the per-expert
    # helper - funnels through here, so the sign of the edit cannot escape the guard.
    guard_scale(scale, a, allow_inversion=allow_inversion, where='projection')
    # `scale` is the amount SUBTRACTED, which only means one thing if the direction is unit
    # length: with |a|^2 = k the same coefficient subtracts k times as much, and k > 1 at
    # scale 1 is an inversion nobody asked for. Callers legitimately hand over a row that is
    # not normalised (an activation mean, a bank row, a recipe band), so the direction is
    # normalised here rather than the coefficient reinterpreted. A fitted or explicitly
    # unit axis is unchanged, byte for byte: this divides by a norm that is already 1.
    a = _unit_axis(a)
    m = np.asarray(matrix)
    if m.ndim > 2:
        return np.stack([axis_delta(axis, m[i], scale, space,
                                    allow_inversion=allow_inversion)
                         for i in range(m.shape[0])])
    if space == 'output':
        return -scale * (a.T @ (a @ matrix))
    return -scale * ((a.T @ (a @ matrix.T)).T)


def _unit_axis(a):
    """Rows longer than unit length are normalised; shorter rows are left alone.

    The danger this closes is ``|a|^2 > 1``: a row that is longer than a direction makes the
    coefficient subtract MORE than it names, and at ``|a|^2 = 256`` a scale of 1 is an
    inversion nobody asked for. A row SHORTER than unit length only under-shoots -- the edit
    is weaker than the coefficient says, which no sign gate has to fix -- and some callers
    pass a vector whose magnitude is the measurement (a label-difference mean), so those are
    kept as given. A zero row is left alone too: it projects nothing, and dividing by zero
    would turn an empty direction into NaN.
    """
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    over = norms > 1.0 + 1e-7
    if not np.any(over):
        return a
    scale = np.where(over, 1.0 / np.maximum(norms, 1e-30), 1.0).astype(np.float32)
    return np.ascontiguousarray(a * scale)


def sibling_bias_edits(shapes, edits):
    """``(axis, space)`` edits for every sibling bias the caller did not name.

    ``shapes`` maps tensor name -> LOGICAL shape (the ggufio convention: reversed
    ggml dims, e.g. a weight is ``[out, in]`` and a bias is ``(out,)``). A
    residual-write projection's bias adds into the same output vector the weight
    writes into, so removing a direction from ``W`` while leaving ``b`` untouched
    puts that direction straight back: ``x -> Wx + b`` still has the component
    ``a^T b`` along ``a`` no matter how clean ``W`` is. Projecting the bias with the
    same axis (``b <- b - a (a^T b)``) is what makes the edit mean what it says.

    Only ``output``-space projections of a ``*.weight`` are extended: an input-space
    axis lives on the module input and does not touch the bias, and a bias that is
    already named by the caller keeps the caller's edit.

    The bias keeps its own stored type by construction — each writer encodes every
    planned tensor with its OWN codec, and a bias never inherits the weight's
    target type. Refusals are loud on purpose: a bias that exists but is outside the
    axis space (or is not a vector) is a shape mismatch, not a reason to skip.
    """
    extra = {}
    for name, edit in edits.items():
        if not name.endswith('.weight') or not isinstance(edit, tuple):
            continue
        axis, space = edit
        if space != 'output':
            continue
        bias_name = name[:-len('.weight')] + '.bias'
        if bias_name in edits or bias_name not in shapes:
            continue
        dims = tuple(int(d) for d in shapes[bias_name])
        if len(dims) != 1:
            raise ValueError(f'{bias_name}: a projected bias must be a vector, its dims are '
                             f'{list(dims)}; passing it the weight axis would broadcast wrong')
        bias_len = dims[0]
        width = int(np.asarray(axis).shape[-1])
        if bias_len != width:
            raise ValueError(f'{bias_name}: bias length {bias_len} does not match the '
                             f'removal axis width {width}; the bias is not in the axis space')
        extra[bias_name] = (np.asarray(axis, dtype=np.float32), space)
    return extra


def reader_logical_shapes(reader):
    """{tensor name: logical shape tuple} for a GGUFReader, no dequantization.

    Logical shape is ``reversed(ggml dims)`` — the same convention ``_tensor_info``
    derives, so the bias rule and the writer agree on which dim is the width.
    """
    return {tensor.name: tuple(int(x) for x in tensor.shape)[::-1]
            for tensor in reader.tensors}


_READER_CACHE = {}


def _reader(path):
    """A GGUFReader for ``path``, reused across calls while the file is unchanged.

    GGUFReader parses the metadata and every tensor-info record: ~4.5 s on a 2.5 GB
    4B artifact, and it is read-only after construction. ``bank-apply`` reads the same
    two files from the ladder probe, the writer and the read-back, so building a new
    reader per call is pure repetition — measured at ~380 s of a 496 s 2-vCPU run.
    Keyed on (path, mtime_ns, size) so an edited file always gets a fresh parse. The
    cache is small and bounded (a handful of entries, oldest evicted): ``bank-apply``
    alternates between the source and its output, and an earlier clear-on-miss version
    thrashed between them and re-parsed on every other call.
    """
    from gguf import GGUFReader

    stat = os.stat(path)
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    reader = _READER_CACHE.get(key)
    if reader is None:
        if len(_READER_CACHE) >= 4:
            _READER_CACHE.pop(next(iter(_READER_CACHE)))
        reader = _READER_CACHE[key] = GGUFReader(str(path))
    return reader


def decode_values(raw, qtype_name, n_values=None, device=None):
    """Dequantize one tensor from ANY gguf quant type this build can read.

    Our own codecs are used when they exist (byte-exact, proven against the compiled
    C); anything else — IQ1/IQ2/IQ3/IQ4, TQ1/TQ2 and friends — falls back to
    gguf-py's reference dequantizer. Reading the user's artifact must never depend on
    which quant they chose; only the type we WRITE has to be one we can encode.

    ``device='cuda'`` runs the four banked types through ``quants_cuda`` instead of
    numpy. The identity proof (``verification/space/cuda-codec.json``) says the
    values are the same bit for bit, so everything downstream — the edit, the cos —
    is the number the numpy path would have produced. Types with no CUDA port keep
    the numpy path silently, which is why this is a device, not a validator.
    """
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    from .raw_dtypes import RAW_CODECS
    raw_codec = RAW_CODECS.get(str(qtype_name))
    if raw_codec is not None:
        # Raw integer / F64 tensors keep their native dtype: a float32 cast would
        # silently round I32/I64 ids and masks.
        width, _els, _q, decode = raw_codec
        count = n_values if n_values is not None else raw.size // width
        return np.asarray(decode(raw, count)).reshape(-1)
    codec = CODECS.get(str(qtype_name))
    if codec is not None:
        block_bytes, block_els, _quantize, dequantize = codec
        count = (n_values if n_values is not None
                 else raw.size // block_bytes * block_els)
        if device and str(device) != 'cpu':
            from . import quants_cuda
            return quants_cuda.decode_numpy(raw, str(qtype_name), count,
                                            device).reshape(-1)
        return np.asarray(dequantize(raw, count), dtype=np.float32).reshape(-1)
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, dequantize

    quantization = GGMLQuantizationType[str(qtype_name)]
    block_els, block_bytes = GGML_QUANT_SIZES[quantization]
    return np.asarray(dequantize(raw.reshape(-1, block_bytes), quantization),
                      dtype=np.float32).reshape(-1)


def encodable_types():
    """Quant types this build can WRITE (a subset of what it can read)."""
    return sorted(CODECS)


def _cos(realized, intended):
    """cos between a realized change and the change that was asked for.

    The one formula ``preview_edit`` and ``compare_edit`` report per tensor; it is
    repeated per row by their ``rows=`` forms, so it lives in one place.
    """
    realized_norm = float(np.linalg.norm(realized))
    intended_norm = float(np.linalg.norm(intended))
    if realized_norm <= 0 or intended_norm <= 0:
        return 0.0
    return float((np.asarray(realized) * np.asarray(intended)).sum()
                 / (realized_norm * intended_norm))


SOLVE_ITERATIONS = 3
SOLVE_STEPS = (0.5, 1.0, 2.0, 3.0)


def solve_delta(values, target, quantize, dequantize, iterations=SOLVE_ITERATIONS, axis=None,
                good_enough=0.95, project=False, max_norm_ratio=1.1):
    """Search the quantization lattice for a delta the codec can actually store.

    ``values`` and ``target`` are flat float32 pieces of one block-aligned tile,
    ``quantize``/``dequantize`` the codec that will ship. Iteration 0 is the
    plain target, so a solve can never store a worse edit than the caller asked
    for. Because a block quantizer's scale is a function of the block's own
    values, adding the raw quantization error back usually re-encodes to the
    same codes; what moves is a residual scaled by a step multiple, so each
    iteration tries a small grid of those and keeps the best measured
    cos(realized, intended). The search stops at ``good_enough`` or when no
    candidate improves.

    ``max_norm_ratio`` caps the shipped delta at a small multiple of the
    intended one. Without it the search can buy cos by inflating strength,
    which is the same damage as raising the scale by hand and is exactly what
    this tool refuses to hide.

    This is a measurement instrument, not a shipped repair: on a coarse grid it
    usually reports no gain under the honest cap (see
    ``scripts/codec_solve_probe.py`` and ``verification/codec-solve/``). It
    remains the place a per-row/per-block search would land.

    Returns ``(raw_bytes, cos_solved, iterations_used, cos_plain)``.
    """
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    target = np.asarray(target, dtype=np.float32).reshape(-1)
    if values.shape != target.shape:
        raise ValueError(f'solve: values {values.shape} and target {target.shape} differ')
    if not np.isfinite(target).all():
        raise ValueError('solve: target contains NaN/Inf')
    project_basis = None
    if project and axis is not None:
        basis = np.asarray(axis, dtype=np.float32)
        if basis.ndim not in (1, 2):
            raise ValueError(f'solve: axis is {basis.ndim}-D; expected (W,) or (k, W)')
        width = int(basis.shape[-1])
        if width > 0 and values.size % width == 0:
            project_basis = basis.reshape(1, -1) if basis.ndim == 1 else basis

    def evaluated(candidate):
        raw = np.asarray(quantize(np.ascontiguousarray(values + candidate)), dtype=np.uint8)
        realized = np.asarray(dequantize(raw, values.size), dtype=np.float32) - values
        if not np.isfinite(realized).all():
            raise ValueError('solve: the codec produced NaN/Inf')
        return _cos(realized, target), raw, realized

    cos_plain, plain_raw, current_realized = evaluated(target)
    if cos_plain >= good_enough:
        return plain_raw, cos_plain, 0, cos_plain
    best = (cos_plain, plain_raw, 0)
    candidate = target.copy()
    current_cos = cos_plain
    target_norm = max(float(np.linalg.norm(target)), 1e-12)
    norm_cap = target_norm * float(max_norm_ratio)
    for step in range(1, int(max(0, iterations)) + 1):
        residual = target - current_realized
        if project_basis is not None:
            rows = residual.reshape(-1, project_basis.shape[1])
            residual = ((rows @ project_basis.T) @ project_basis).reshape(-1)
        improved = None
        for factor in SOLVE_STEPS:
            trial = candidate + factor * residual
            if not np.isfinite(trial).all():
                continue
            if float(np.linalg.norm(trial)) > norm_cap:
                continue
            cos, raw, realized = evaluated(trial)
            if cos > best[0] + 1e-9:
                best = (cos, raw, step)
            if improved is None or cos > improved[0]:
                improved = (cos, raw, realized, trial)
        if improved is None or improved[0] <= current_cos + 1e-9:
            break
        current_cos, _, current_realized, candidate = improved
        if best[0] >= good_enough:
            break
    return best[1], best[0], best[2], cos_plain


def _block_spans(rows, row_len, n, block_els):
    """Block-aligned flat element spans that cover the given rows, merged.

    A quantized block is the codec's unit, so a row whose width is not a whole
    number of blocks shares its edge block with a neighbour; measuring the edit
    means re-encoding that whole block, exactly as the writer does. Adjacent and
    overlapping spans are merged so no block is counted twice.
    """
    spans = []
    for row in rows:
        row = int(row)
        if row < 0 or row * row_len >= n:
            raise ValueError(f'row {row} is outside a tensor of {n // row_len} rows '
                             f'(row width {row_len}, {n} values)')
        start = row * row_len // block_els * block_els
        end = min(n, -(-((row + 1) * row_len) // block_els) * block_els)
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return [(int(start), int(end)) for start, end in spans]


def _slice_pieces(pieces, start, end):
    """Concatenate the measured realized/intended slices covering [start, end)."""
    realized, intended = [], []
    for piece_start, piece_realized, piece_intended in pieces:
        piece_end = piece_start + piece_realized.size
        low, high = max(start, piece_start), min(end, piece_end)
        if low < high:
            realized.append(piece_realized[low - piece_start:high - piece_start])
            intended.append(piece_intended[low - piece_start:high - piece_start])
    if not realized:
        raise ValueError(f'no measured span covers elements [{start}, {end})')
    return np.concatenate(realized), np.concatenate(intended)


# The measured sample geometry `preview_edit` uses when the caller names none.
#
# `windows`/`blocks` used to default to 2 x 32 = 64 blocks, which is 64/778,240
# (0.008 %) of a [2560, 9728] q8_0 tile and, worse, only the tile's first and last
# window. A tensor's delta norm varies by ~40x across its rows, so that sample read
# a region chosen by accident: on blk.9.ffn_down at scale 0.9 it reported cos 0.8384
# where the whole tensor stores 0.9648, and on blk.35.ffn_down q6_k 0.3575 against
# 0.7277. That is a false CODEC_FLOOR, and it refused edits the codec holds.
#
# The replacement is a size-scaled stratified spread, chosen from a measurement over
# 6 tensors x 3 codecs x 9 independent draws (see the docstring table):
#
#     count = clamp(total_blocks // 64, 1024, 8192)     one block per stratum,
#                                                       stratum offset = frac(i*phi)
#
# Worst-case |sample - full| went from 0.3702 to 0.0109 cos across 18 cases, at
# 0.04-1.6 % of the blocks, so it is both faithful and still cheap.
PREVIEW_BLOCKS_DIVISOR = 64
PREVIEW_BLOCKS_MIN = 1024
PREVIEW_BLOCKS_MAX = 8192
# The golden ratio conjugate. Consecutive strata take offsets frac(i*phi), which
# never repeats a phase and never lands on a common divisor of the row pitch -- the
# aliasing that made the old first+last sample miss the delta entirely. Unlike a
# seeded random draw it needs no RNG, so the reading is reproducible across numpy
# and torch versions.
_PREVIEW_GOLDEN = 0.6180339887498949


def _preview_block_budget(total_blocks):
    """How many blocks the faithful default sample reads out of ``total_blocks``.

    One block per stratum for ``total_blocks // 64`` strata, floored at 1024 so a
    small tile is not under-sampled and capped at 8192 so a 25M-element tile does not
    pay for a whole re-encode -- and never more blocks than the tensor has.
    """
    total = int(total_blocks)
    return int(min(total, max(PREVIEW_BLOCKS_MIN,
                              min(PREVIEW_BLOCKS_MAX, total // PREVIEW_BLOCKS_DIVISOR))))


def _stratified_block_run(total_blocks, count):
    """``count`` block indices, one per equal-width stratum, at a golden-ratio offset.

    Deterministic: the same ``(total_blocks, count)`` always yields the same blocks,
    so two runs of the same arm read the same windows and cannot disagree by noise.
    """
    count = int(max(1, min(int(count), int(total_blocks))))
    edges = np.linspace(0, int(total_blocks), count + 1)
    offset = (np.arange(count, dtype=np.float64) * _PREVIEW_GOLDEN) % 1.0
    index = np.floor(edges[:-1] + (edges[1:] - edges[:-1]) * offset).astype(np.int64)
    return np.unique(np.clip(index, 0, int(total_blocks) - 1))


def _block_spans_from_indices(index, window_els, n):
    """Block indices -> merged [start, end) element spans (adjacent blocks coalesce)."""
    spans = []
    for block in index:
        start = int(block) * window_els
        end = min(n, start + window_els)
        if start >= end:
            continue
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return [(int(start), int(end)) for start, end in spans]


def preview_edit(path, edits, names=None, limit=None, scale=1.0, windows=None, blocks=None,
                 renormalize=False, target_type=None, rows=None, rounding=None,
                 allow_inversion=False, device=None):
    """Simulate an in-place edit on sampled tensors: does it survive the codec?

    ``edits`` maps a tensor name to a float32 delta of that tensor's logical shape
    (or to ``(axis, space)`` exactly like ``project_tensors_inplace``, in which case
    ``scale`` multiplies the projection exactly as the writer does). The tile is
    dequantized, the delta added, then re-encoded and decoded with the SAME codec
    the writer uses. What comes back is what the served artifact will actually
    contain, so this answers a question no perplexity reading can: is the edit
    larger than the quantization step it has to be stored in?

    Measured on a 1.7B Q4_K_M: a rank-1 removal at strength 1.0 lands at
    cos(realized, intended) ~0.28-0.88 with noise as large as the edit, i.e. a
    strength-1.0 in-place merge on Q4_K ships a largely random edit. Nothing about
    that is visible in the adapter curve, which is why the two disagreed.

    ``target_type`` asks the question for a DIFFERENT storage plan: the edited
    tensors are going to be re-encoded at that type (see rewrite.py), so the fidelity
    floor has to be measured against the grid the edit will actually live in, not the
    one it is replacing. Without it, a 4-bit artifact looks uneditable for a whole
    class of strengths that a per-tensor re-encode stores perfectly.

    The sample, and why it is faithful now
    --------------------------------------
    A block quantizer quantizes every block independently, so cos(realized, intended)
    over a set of whole blocks is ``sum(r.d) / sqrt(sum(r.r) * sum(d.d))`` -- a ratio
    of three per-block sums. Sampling blocks is therefore sampling that ratio, and
    the reading's error is pure sampling error with no bias: measured over 30
    independent draws it falls as ``1/sqrt(N)``.

    What that sample must be, measured on ``q3-4b-base-q8.gguf`` against a
    whole-tensor re-encode (6 tensors spanning layers 9/20/35 x q8_0/q6_k/f16,
    scale 0.9, worst case over 9 independent draws with each draw shifting every
    stratum by a different phase):

    ==========================  =========  =========  ==========  ===============
    sample rule                 worst err  median     blocks      codec cost
    ==========================  =========  =========  ==========  ===============
    old default 2 windows x 32    0.3702     0.1264         64     0.4 s / 6 tiles
    this default (stratified)     0.0171     0.0016   1024-8192    20 s / 6 tiles
    whole tensor                  0          0        778,240-   120 s / 6 tiles
                                                      24,903,680
    ==========================  =========  =========  ==========  ===============

    The old rule was not merely small, it was *positioned* badly: ``windows=2`` put
    one window at each END of the tile, and a rank-1 removal's delta norm varies ~40x
    across the rows, so it read whatever the ends happened to hold. On blk.9.ffn_down
    at scale 0.9 it read **0.8384** where the whole tensor stores 0.9655, and on
    blk.35.ffn_down q6_k **0.3575** against 0.7281. Both are false ``CODEC_FLOOR``
    refusals of edits the codec holds, and the shipped RDO arm's own 54 realised
    cosines are 0.9599-0.9824 -- so the defect refused the arm's own edit.

    The default is one block per equal-width stratum across the WHOLE block grid,
    ``count = clamp(total_blocks // 64, 1024, 8192)``, with stratum ``i`` placed at
    fraction ``frac(i * 0.6180339887499)`` of its width. Consecutive strata therefore
    never repeat a phase, so the spread cannot alias with the row pitch -- the failure
    the old even-first-and-last sample hit. It is deterministic (no RNG, so two runs
    of the same arm read the same blocks and cannot disagree by sampling noise) and
    it stays cheap: 0.03-2.5 % of the blocks, 6-32 % of the cost of a whole-tensor
    re-encode at q8_0/q6_k. The dequantize of the tile and ``axis_delta`` are
    common to every sample size and dominate the wall clock; what the sample avoids
    is the re-encode, which is 0.2-1.1 s per q8_0 tile and 6-30 s per q6_k tile.

    ``rounding`` (a :class:`jdewitt.rounding.RoundingPolicy`) previews the error-diffusion
    encode instead of nearest rounding. The default sample then becomes whole ROWS (the
    scan runs along a row, so a one-block window would measure nothing of it): the same
    stratified-golden spread over rows with the same block budget. Each row's headline
    ``cos``/``snr`` describe the diffused encode, and its ``rounding`` block carries plain
    and diffused statistics side by side plus the deviation guard's verdict (reported, not
    raised: a preview measures, the writers refuse).

    ``windows=`` and ``blocks=`` still override the geometry, and must be given
    together: they mean ``windows`` evenly spaced windows of ``blocks`` contiguous
    blocks, the first at block 0 and the last flush with the end -- the geometry
    every earlier caller and probe used, and the one the table's first row measures.
    ``windows=1, blocks=<total>`` reads the whole tensor. Either alone is refused
    rather than guessed at. Each row reports ``windows``, ``blocks_per_window``,
    ``sampled_blocks`` and ``sampled_fraction``, plus a ``sample`` block naming the
    rule, and the result carries the worst ``sampled_fraction`` so a reader of
    ``min_cos`` alone cannot mistake a sampled reading for a whole-tensor one.

    ``rows`` names logical row indices per tensor (``{name: [i, ...]}``) for an
    edit that lives in a few rows of a big matrix: an unembedding row edit touches
    48 of 151,936 rows, and the even spread above would land on untouched rows and
    report cos 0 for an edit that is entirely present. The sample becomes the
    block-aligned spans covering exactly those rows (a row whose width is not a
    whole number of blocks shares its edge block with a neighbour, and that whole
    block is what the writer re-encodes), and every touched row is reported
    separately. The row detail carries ``retained_scale`` — the edited row's norm
    over the base row's — which is the realized form of a per-row down-weight.
    """
    from .gguf_types import canonical_type
    from .rounding import active as rounding_active, encode_tensor, supported as rounding_supported

    rounding_on = rounding_active(rounding)
    if target_type and str(target_type).strip().lower() == 'preserve':
        target_type = None      # `preserve` = each tensor's own codec = the no-target_type reading
    reader = _reader(path)
    chosen = [name for name in (names or edits) if name in edits]
    if limit:
        chosen = chosen[:limit]
    reports = []
    for name in chosen:
        tensor = next((item for item in reader.tensors if item.name == name), None)
        if tensor is None:
            raise ValueError(f'no tensor {name!r} in file')
        dtype = tensor.tensor_type.name
        n_bytes = int(tensor.n_bytes)
        shape = tuple(int(x) for x in np.asarray(tensor.shape).ravel())[::-1]
        offset = int(tensor.data_offset)
        with open(path, 'rb') as handle:
            handle.seek(offset)
            raw = np.frombuffer(handle.read(n_bytes), dtype=np.uint8)
        # ANY source quant decodes (decode_values falls back to gguf-py for IQ/TQ);
        # only the type we WRITE has to be one of our encoders.
        base = decode_values(raw, dtype, device=device)
        edit = edits[name]
        expert_spans = None
        factor = None
        if isinstance(edit, tuple):
            axis, space = edit
            axis = np.asarray(axis, dtype=np.float32)  # (W,) or (k, W): never flatten a subspace
            # The guard, before the delta is even built: a preview that reports a cos for an
            # inversion is the instrument that let the inversion ship.
            factor = guard_scale(scale, axis, allow_inversion=allow_inversion,
                                 where=f'preview {name}')
            matrix = base.reshape(shape)
            delta = axis_delta(axis, matrix, scale, space,
                               allow_inversion=allow_inversion)
            if renormalize:
                edited = matrix + delta
                before = np.linalg.norm(matrix, axis=1, keepdims=True)
                after = np.linalg.norm(edited, axis=1, keepdims=True)
                delta = edited * (before / np.maximum(after, 1e-12)) - matrix
        elif _is_expert_projection(edit):
            # A per-expert edit is measured on the named experts' BLOCKS only: the
            # writer does not re-encode any other block, so sampling the whole
            # tensor would mix in rows no byte of which ever changes and report a
            # cos that describes a different (wider) edit.
            from .moe import expert_delta, row_mask, row_runs

            delta = expert_delta(edit, base.reshape(shape), scale,
                                 allow_inversion=allow_inversion)
            mask, _rows = row_mask(shape, edit.dim, edit.experts())
            row_len = int(shape[-1])
            expert_spans = [(first * row_len, (first + count_rows) * row_len)
                            for first, count_rows in row_runs(mask)]
        else:
            delta = np.asarray(edit, dtype=np.float32).reshape(shape)
        wanted = (base.reshape(shape) + delta).reshape(-1).astype(np.float32)
        flat_base = base.reshape(-1)
        flat_delta = delta.reshape(-1)
        if target_type:
            from .gguf_types import canonical_type
            from .quants import CODECS as QUANT_CODECS

            codec_name = canonical_type(target_type)
            _tb, window_els, encode, decode = QUANT_CODECS[codec_name]
        else:
            codec = CODECS.get(dtype)
            if codec is None:
                raise ValueError(f'{name} is {dtype}, which this build has no ENCODER for; '
                                 f'pass target_type to preview the re-encode that would ship')
            codec_name = dtype
            _bb, window_els, encode, decode = codec
        if device and str(device) != 'cpu':
            from . import quants_cuda
            try:
                quants_cuda._type_key(codec_name)
            except KeyError:
                pass  # the numpy codec is the fallback, not an error
            else:
                encode = decode = None  # one round trip on the GPU below
        n = base.size
        total_blocks = max(1, n // window_els)
        row_ids = None if rows is None else rows.get(name)
        geometry = None
        codec_key = (canonical_type(target_type) if target_type else dtype) if rounding_on else None
        cols = int(shape[-1]) if shape else n
        if expert_spans is not None:
            # The named experts' rows, block-aligned exactly as the writer's write
            # set is: adjacent/overlapping spans merged, no block counted twice.
            spans = []
            for value_start, value_end in expert_spans:
                start = value_start // window_els * window_els
                end = min(n, -(-value_end // window_els) * window_els)
                if spans and start <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], end))
                else:
                    spans.append((start, end))
            geometry = {'rule': 'expert-rows', 'windows': len(spans),
                        'blocks_per_window': int(sum((end - start) // window_els
                                                     for start, end in spans)),
                        'total_blocks': int(total_blocks),
                        'experts': sorted(int(e) for e in edits[name].experts())}
        elif row_ids is None:
            if windows is None and blocks is None and rounding_on and rounding.diffuses \
                    and cols % window_els == 0 \
                    and n % cols == 0:
                total_rows = n // cols
                row_blocks = cols // window_els
                row_count = int(min(total_rows, max(1, -(-_preview_block_budget(total_blocks)
                                                         // row_blocks))))
                picked = _stratified_block_run(total_rows, row_count)
                spans = _block_spans_from_indices(picked, cols, n)
                geometry = {'rule': 'stratified-golden-rows', 'windows': int(picked.size),
                            'blocks_per_window': int(row_blocks), 'total_blocks': int(total_blocks)}
            elif windows is None and blocks is None:
                start_index = _stratified_block_run(total_blocks,
                                                    _preview_block_budget(total_blocks))
                spans = _block_spans_from_indices(start_index, window_els, n)
                geometry = {'rule': 'stratified-golden', 'windows': int(start_index.size),
                            'blocks_per_window': 1, 'total_blocks': int(total_blocks)}
            elif windows is None or blocks is None:
                raise ValueError(f'{name}: windows= and blocks= describe one geometry; give both '
                                 f'(windows x blocks contiguous blocks) or neither (the measured '
                                 f'stratified default)')
            else:
                # An explicit geometry keeps the placement it always had: `windows`
                # evenly spaced windows of `blocks` contiguous blocks, the first at
                # block 0 and the last flush with the end. Probes rely on it, and it
                # is the geometry whose error the docstring tabulates.
                window_blocks = max(1, min(int(blocks), total_blocks))
                count = max(1, min(int(windows), total_blocks))
                span = max(0, total_blocks - window_blocks)
                offsets = sorted({min(int(round(span * step / max(1, count - 1))), span)
                                  for step in range(count)})
                index = []
                for offset in offsets:
                    index.extend(range(offset, min(total_blocks, offset + window_blocks)))
                spans = _block_spans_from_indices(np.unique(np.asarray(index, dtype=np.int64)),
                                                  window_els, n)
                geometry = {'rule': 'explicit', 'windows': len(offsets),
                            'blocks_per_window': window_blocks,
                            'total_blocks': int(total_blocks)}
        else:
            if isinstance(edit, tuple):
                raise ValueError(f'{name}: rows= measures a row-scoped delta, not a (axis, space) '
                                 f'projection')
            if len(shape) != 2:
                raise ValueError(f'{name}: rows= needs a 2-D tensor, shape is {list(shape)}')
            spans = _block_spans(sorted({int(row) for row in row_ids}), int(shape[1]), n, window_els)
        realised_parts, delta_parts, starts = [], [], []
        rounding_block = None
        usable = [(start, (end - start) // window_els * window_els) for start, end in spans
                  if (end - start) // window_els * window_els > 0]
        if rounding_on and usable and rounding_supported(codec_key) and expert_spans is None:
            # One concatenated encode over every sampled span: whole rows stay whole, so the
            # scan sees the same carry the writer's scan does, and the plain/diffused
            # statistics are accumulated over exactly the sample the headline cos reads.
            aligned = all(start % cols == 0 and chunk % cols == 0 for start, chunk in usable)
            same_codec = codec_key == dtype
            bb = CODECS[codec_key][0]
            target_cat = np.concatenate([wanted[start:start + chunk] for start, chunk in usable])
            base_cat = np.concatenate([flat_base[start:start + chunk] for start, chunk in usable])
            held_cat = (np.concatenate([raw[start // window_els * bb:(start + chunk) // window_els * bb]
                                        for start, chunk in usable]) if same_codec else None)
            new_cat, rounding_block = encode_tensor(
                codec_key, target_cat, line=cols if aligned else window_els, policy=rounding,
                base=base_cat, base_raw=held_cat, name=name, raise_on_guard=False)
            realized_cat = np.asarray(decode(new_cat, target_cat.size), dtype=np.float32)
            cursor = 0
            for start, chunk in usable:
                realised_parts.append(realized_cat[cursor:cursor + chunk] - flat_base[start:start + chunk])
                delta_parts.append(flat_delta[start:start + chunk])
                starts.append(start)
                cursor += chunk
        else:
            if rounding_on:
                rounding_block = {'mode': rounding.mode, 'applied': False, 'codec': codec_key,
                                  'reason': ('per-expert previews re-encode named expert ranges '
                                             'only' if expert_spans is not None else
                                             f'{codec_key} has no uniform affine code grid; the '
                                             f'ordinary encode was measured')}
            for start, chunk in usable:
                window = wanted[start:start + chunk].copy()
                if encode is None:
                    from . import quants_cuda
                    reencoded = quants_cuda.reencode_numpy(window, codec_name, chunk, device)
                else:
                    reencoded = decode(encode(window), chunk)
                realised_parts.append(reencoded.astype(np.float32) - flat_base[start:start + chunk])
                delta_parts.append(flat_delta[start:start + chunk])
                starts.append(start)
        if not realised_parts:
            continue
        realized = np.concatenate(realised_parts)
        delta_flat = np.concatenate(delta_parts)
        delta_norm = float(np.linalg.norm(delta_flat))
        noise = realized - delta_flat
        noise_norm = float(np.linalg.norm(noise))
        realised_norm = float(np.linalg.norm(realized))
        cos = _cos(realized, delta_flat)
        sampled_blocks = int(sum((end - start) // window_els for start, end in spans))
        report = {'name': name, 'qtype': dtype, 'shape': list(shape),
                  'cos': round(cos, 4),
                  # The only number in an edit that carries a SIGN: cos and drift are
                  # functions of |1 - scale|, so an inverted direction reads like a gentle
                  # removal. scale 4.0 on a unit axis reports -3.0 here.
                  'effective_along_axis_factor': None if factor is None else round(factor, 6),
                  'norm_ratio': round(realised_norm / (delta_norm + 1e-12), 4),
                  'snr': round(delta_norm / (noise_norm + 1e-12), 3),
                  'delta_norm': round(delta_norm, 4),
                  'noise_norm': round(noise_norm, 4),
                  'windows': len(starts),
                  'blocks_per_window': (geometry['blocks_per_window'] if geometry
                                        else int(sampled_blocks / max(1, len(starts)))),
                  'sampled_blocks': sampled_blocks,
                  'sampled_fraction': round(sampled_blocks / max(1, total_blocks), 6)}
        if geometry is not None and row_ids is None:
            report['sample'] = geometry
        if rounding_block is not None:
            report['rounding'] = rounding_block
        if row_ids is not None:
            pieces = list(zip(starts, realised_parts, delta_parts))
            detail, touched_real, touched_intended = [], [], []
            for row in sorted({int(r) for r in row_ids}):
                start, end = row * int(shape[1]), (row + 1) * int(shape[1])
                row_real, row_intended = _slice_pieces(pieces, start, end)
                touched_real.append(row_real)
                touched_intended.append(row_intended)
                base_row = flat_base[start:end]
                detail.append({'row': row,
                               'cos': round(_cos(row_real, row_intended), 4),
                               'norm_ratio': round(float(np.linalg.norm(row_real))
                                                   / (float(np.linalg.norm(row_intended)) + 1e-12), 4),
                               'retained_scale': round(float(np.linalg.norm(base_row + row_real))
                                                       / (float(np.linalg.norm(base_row)) + 1e-12), 6)})
            report.update({'row_scoped': True, 'rows_touched': len(detail),
                           'blocks_touched': int(sum((end - start) // window_els
                                                     for start, end in spans)),
                           'cos_touched_rows': round(_cos(np.concatenate(touched_real),
                                                          np.concatenate(touched_intended)), 4),
                           'row_detail': detail})
        reports.append(report)
    cosines = [row['cos'] for row in reports]
    fractions = [row['sampled_fraction'] for row in reports if 'sampled_fraction' in row]
    return {'tensors': reports, 'sampled': len(reports),
            'scale': float(scale), 'scale_band': list(SCALE_BAND),
            'allow_inverted_scale': bool(allow_inversion),
            'scale_note': ('cos and drift are functions of |1 - scale|, so they cannot see the '
                           'sign of an edit; effective_along_axis_factor is the number that '
                           'does. A negative factor means the edit inverted the direction it '
                           'says it removed'),
            'min_cos': min(cosines) if cosines else None,
            'mean_cos': round(sum(cosines) / len(cosines), 4) if cosines else None,
            'min_snr': min((row['snr'] for row in reports), default=None),
            # Every row already carries its own sample geometry. This names the
            # worst one so a reader of `min_cos` alone cannot mistake a sampled
            # reading for a whole-tensor one.
            'sampled_fraction': max(fractions) if fractions else None,
            'note': ('cos is measured on a stratified block sample of each tensor, not the '
                     'whole tile: the sample is deterministic and its measured worst-case error '
                     'against a full re-encode is 0.0109 cos over 18 (tensor, codec) cases. '
                     'A low cos here means the codec, not the axis, decides what ships')}


def _realised_factor(base, final, axis, scale=1.0):
    """(realised, declared) along-axis factor for one shipped tensor, or None.

    ``base``/``final`` are the dequantized source and shipped values, ``axis`` the vector
    the writer projected on. The realised factor is the least-squares slope of the edited
    projection on the base projection -- the same estimator ``scaleaudit`` uses, so the gate
    and the audit cannot disagree -- and the declared one is the arithmetic the writer was
    asked for (``1 - scale|a|^2``, the scale taken from the caller's own coefficient).
    """
    vector = np.asarray(axis, dtype=np.float64).ravel()
    if vector.size == base.shape[-1]:
        p, q = base.astype(np.float64) @ vector, final.astype(np.float64) @ vector
    elif vector.size == base.shape[0]:
        p, q = vector @ base.astype(np.float64), vector @ final.astype(np.float64)
    else:
        return None
    denominator = float(np.dot(p, p))
    if denominator <= 0:
        return None
    return float(np.dot(q, p) / denominator), float(1.0 - float(scale) * float(np.dot(vector, vector)))


def compare_edit(source, edited, edits, names=None, limit=None, renormalize=False, scale=1.0,
                 rows=None, modes=None, rounding=None, allow_inversion=False,
                 device=None):
    """What did the SHIPPED file keep of the intended edit?

    ``source`` is the pristine artifact the project started from, ``edited`` is the
    file that will be served, and ``edits`` is {name: (axis, space)} — the projection
    the ladder chose — or {name: float32 delta}, the same dual form the writers take.
    ``scale`` is the strength the writer applied; leaving it at 1.0
    while the artifact was written at another strength would compare the stored edit
    against a projection nobody asked for. The realized change is dequant(edited) -
    dequant(source), so this is the only number that describes the delivered edit; an
    adapter curve describes the wanted one. Use it after merge+requantize to prove the
    pipeline kept the edit and to name the tensors that lost it.

    ``rows`` ({name: [i, ...]}) reports each named logical row separately, plus a
    ``cos_touched_rows`` aggregate. The tensor-level ``cos`` stays over the whole
    tensor, which is the honest delivered number — a writer that requantizes the
    whole matrix adds codec drift on untouched rows, and that drift is part of
    what ships; the row aggregate isolates the edit itself.

    ``modes`` is the same :class:`jdewitt.projections.ProjectionModes` the writer took.
    With modes on, the intended delta is the MODE-AWARE delta, not the plain projection:
    comparing a winsorised or norm-preserved write against the plain delta would report a
    low cos for an edit that landed exactly as asked.

    ``rounding`` (a :class:`jdewitt.rounding.RoundingPolicy`) adds a per-tensor ``rounding``
    block: the SHIPPED bytes' error statistics against the unquantized edit, the same
    statistics for what nearest rounding and error diffusion would each have stored at the
    edited type, the deviation guard's verdict, and ``shipped_matches`` -- which of the two
    the shipped bytes are byte for byte (``neither`` when e.g. the writer used another
    policy or projection modes). It re-encodes each tensor twice, so it is opt-in.
    """
    from .rounding import active as rounding_active, compare_rounding

    rounding_on = rounding_active(rounding)

    def load(path, name):
        # Any quant type decodes: the source may be IQ/TQ/whatever the user runs,
        # and the edited side may hold the re-encoded type.
        #
        # ONE reader per file, not one per tensor. GGUFReader parses the metadata
        # and every tensor-info record (11.7 s on a 342 MB IQ3_M, ~4.5 s on a
        # 2.5 GB 4B artifact), so building it inside this loop made a 48-tensor
        # read-back take longer than the write it was checking. The reuse lives in
        # ``_reader``: keyed on (path, mtime_ns, size) so an edited file always gets
        # a fresh parse, which a plain path-keyed dict here did not.
        reader = _reader(path)
        tensor = next((item for item in reader.tensors if item.name == name), None)
        if tensor is None:
            raise ValueError(f'no tensor {name!r} in {path}')
        raw = np.memmap(str(path), dtype=np.uint8, mode='r', offset=int(tensor.data_offset),
                        shape=(int(tensor.n_bytes),))
        dtype = tensor.tensor_type.name
        shape = tuple(int(x) for x in np.asarray(tensor.shape).ravel())[::-1]
        raw_bytes = np.array(raw)
        values = decode_values(raw_bytes, dtype, device=device)
        return values.astype(np.float32).reshape(shape), dtype, raw_bytes

    chosen = [name for name in (names or edits) if name in edits]
    if limit:
        chosen = chosen[:limit]
    reports = []
    for name in chosen:
        base, source_type, source_raw = load(source, name)
        final, edited_type, edited_raw = load(edited, name)
        if base.shape != final.shape:
            reports.append({'name': name, 'error': f'shape changed: {base.shape} -> {final.shape}'})
            continue
        edit = edits[name]
        expert_mask = None
        projection_experts = []
        if isinstance(edit, tuple):
            axis, space = edit
            axis = np.asarray(axis, dtype=np.float32)  # (W,) or (k, W): never flatten a subspace
            if modes is not None and not modes.is_default() and base.ndim == 2:
                from .projections import project_with_modes

                intended, _mode_info = project_with_modes(base, axis, scale, space, modes,
                                                          name=name,
                                                          allow_inversion=allow_inversion)
            else:
                intended = axis_delta(axis, base, scale, space,
                                      allow_inversion=allow_inversion)
        elif _is_expert_projection(edit):
            # Only the named experts' planes are intended to change, so cos over
            # the whole tensor would be diluted by rows no writer ever touched.
            # Measured on the union of the named experts' planes, which is
            # exactly the footprint the writers re-encode.
            from .moe import expert_delta, row_mask

            intended = expert_delta(edit, base, scale,
                                    allow_inversion=allow_inversion)
            mask, _rows = row_mask(base.shape, edit.dim, edit.experts())
            expert_mask = mask
            projection_experts = edit.experts()
        else:
            if renormalize:
                raise ValueError(f'{name}: renormalize applies to a (axis, space) projection; '
                                 f'a delta already carries its row scaling')
            intended = np.asarray(edit, dtype=np.float32).reshape(base.shape)
            if not np.isfinite(intended).all():
                raise ValueError(f'{name}: intended delta contains NaN/Inf')
        if renormalize:
            edited_base = base + intended
            before = np.linalg.norm(base, axis=1, keepdims=True)
            after = np.linalg.norm(edited_base, axis=1, keepdims=True)
            intended = edited_base * (before / np.maximum(after, 1e-12)) - base
        realized = final - base
        if expert_mask is not None:
            # Restrict the delivered number to the experts the edit names. The
            # byte-identity of every other expert is proved separately by the
            # revert log and the check script; this is the cos of the edit that
            # was asked for, not of the tensor it lives in. The mask is over ROWS
            # (``prod(shape[:-1])``), so the arrays are read as (rows, row_len).
            row_len = int(base.shape[-1])
            realized = realized.reshape(-1, row_len)[expert_mask].reshape(-1)
            intended = intended.reshape(-1, row_len)[expert_mask].reshape(-1)
        intended_norm = float(np.linalg.norm(intended))
        realized_norm = float(np.linalg.norm(realized))
        noise_norm = float(np.linalg.norm(realized - intended))
        report = {'name': name, 'cos': round(_cos(realized, intended), 4),
                  'source_type': source_type, 'edited_type': edited_type,
                  'norm_ratio': round(realized_norm / (intended_norm + 1e-12), 4),
                  'snr': round(intended_norm / (noise_norm + 1e-12), 3)}
        # THE FACTOR, MEASURED ON THE SHIPPED BYTES. `scale` is arithmetic: the along-axis
        # factor it implies is 1 - scale|a|^2 whether or not the codec kept the change. On
        # a Q4_K tensor a 0.25-scale removal has been measured to land at +0.98 (the
        # requantization adds the removed component back) and a full removal (scale 1.0) at
        # +0.24, so a document that reports only the declared factor describes an edit the
        # artifact does not carry. This is the same number, measured instead of promised.
        if isinstance(edit, tuple) and base.ndim == 2:
            factor_row = _realised_factor(base, final, edit[0], scale)
            if factor_row is not None:
                realised, declared = factor_row
                report['declared_along_axis_factor'] = round(declared, 6)
                report['realised_along_axis_factor'] = round(realised, 6)
                report['factor_lost_to_codec'] = round(realised - declared, 6)
        if expert_mask is not None:
            report['expert_scoped'] = True
            report['experts'] = sorted(int(e) for e in projection_experts)
            report['rows_compared'] = int(expert_mask.sum())
        elif getattr(edit, 'scope', None) is not None:
            report['scope'] = edit.scope
            report['expert_scoped'] = False
        if rounding_on:
            report['rounding'] = compare_rounding(
                edited_type, base, intended, final, edited_raw, rounding,
                base_raw=source_raw if source_type == edited_type else None,
                line=int(base.shape[-1]) if base.ndim else base.size, name=name,
                scoped=expert_mask is not None)
        row_ids = None if rows is None else rows.get(name)
        if row_ids is not None:
            if base.ndim != 2:
                raise ValueError(f'{name}: rows= needs a 2-D tensor, shape is {list(base.shape)}')
            detail, touched_real, touched_intended = [], [], []
            for row in sorted({int(i) for i in row_ids}):
                if row < 0 or row >= base.shape[0]:
                    raise ValueError(f'{name}: row {row} is outside {base.shape[0]} rows')
                row_real, row_intended = realized[row], intended[row]
                touched_real.append(row_real)
                touched_intended.append(row_intended)
                base_row = base[row]
                detail.append({'row': row,
                               'cos': round(_cos(row_real, row_intended), 6),
                               'norm_ratio': round(float(np.linalg.norm(row_real))
                                                   / (float(np.linalg.norm(row_intended)) + 1e-12), 6),
                               'retained_scale': round(float(np.linalg.norm(final[row]))
                                                       / (float(np.linalg.norm(base_row)) + 1e-12), 6)})
            report.update({'rows_touched': len(detail),
                           'cos_touched_rows': round(_cos(np.concatenate(touched_real),
                                                          np.concatenate(touched_intended)), 6),
                           'row_detail': detail})
        reports.append(report)
    cosines = [row['cos'] for row in reports if 'cos' in row]
    factors = {name: along_axis_factor(scale, _axis_of(edit))
               for name, edit in edits.items() if _axis_of(edit) is not None}
    return {'tensors': reports, 'sampled': len(reports),
            'min_cos': min(cosines) if cosines else None,
            'mean_cos': round(sum(cosines) / len(cosines), 4) if cosines else None,
            'scale': float(scale), 'scale_band': list(SCALE_BAND),
            'allow_inverted_scale': bool(allow_inversion),
            'effective_along_axis_factor': ({name: round(value, 6)
                                             for name, value in factors.items()}
                                            if factors else None),
            'inverted': sorted(name for name, value in factors.items() if value < 0) or None,
            'note': 'delivered edit vs intended projection; low cos means the file, '
                    'not the axis, decided what shipped'}


class DequantBases:
    """Content-addressed cache of dequantized tensor bases, one memmap .npy each.

    KEY = sha256(tensor name + quant type + that tensor's RAW block bytes). The
    whole-file digest is deliberately NOT part of the key: tune merges and
    reverts the artifact in place, so the file sha changes exactly when a cache
    hit is still valid (the mtime lesson in docs/PLAN-NEXT.md). A patch rewrites
    the raw bytes, which changes the key; a revert restores them, which restores
    the hit.

    A hit memory-maps the saved float32 array, so a warm arm never dequantizes a
    tensor it has already unpacked and never copies it. A miss dequantizes once,
    writes an atomically-replaced .npy and serves that array; the caller's next
    arm reads it from disk.

    Counters are per instance and cumulative. ``snapshot()`` + ``since()`` give
    one arm's hits/misses/dequant seconds without resetting the cache.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self.dequant_seconds = 0.0
        self.hit_keys = set()
        self.miss_keys = set()

    @staticmethod
    def make_key(raw, name, qtype):
        """sha256(qtype + name + raw block bytes): content, not file identity."""
        payload = bytes(raw) if not isinstance(raw, (bytes, bytearray)) else raw
        digest = hashlib.sha256()
        digest.update(str(qtype).encode())
        digest.update(b'\x00')
        digest.update(str(name).encode())
        digest.update(b'\x00')
        digest.update(payload)
        return digest.hexdigest()

    def path_for(self, key):
        return self.root / f'{key}.npy'

    def _load(self, key, n, shape):
        path = self.path_for(key)
        if not path.is_file():
            return None
        try:
            values = np.load(path, mmap_mode='r')
        except (OSError, ValueError):
            return None  # a torn .npy is a miss, never a crash mid-merge
        if values.size != n or tuple(values.shape) != tuple(shape):
            return None
        return values

    def _store(self, key, values):
        path = self.path_for(key)
        tmp = path.with_name(path.name + '.tmp.npy')
        np.save(tmp, np.asarray(values, dtype=np.float32))
        os.replace(tmp, path)

    def base(self, raw, name, qtype, n, shape, dequantize):
        """(float32 base of logical ``shape``, hit). Dequantizes only on a miss."""
        key = self.make_key(raw, name, qtype)
        cached = self._load(key, n, shape)
        if cached is not None:
            self.hits += 1
            self.hit_keys.add(key)
            return cached, True
        start = time.perf_counter()
        values = np.asarray(dequantize(np.frombuffer(raw, dtype=np.uint8), n),
                            dtype=np.float32).reshape(shape)
        self.dequant_seconds += time.perf_counter() - start
        self.misses += 1
        self.miss_keys.add(key)
        self._store(key, values)
        return values, False

    def snapshot(self):
        return {'hits': self.hits, 'misses': self.misses,
                'dequant_seconds': self.dequant_seconds}

    def since(self, snap):
        """One arm's counters: what this merge paid, not the lifetime total."""
        return {'cache_hits': self.hits - snap['hits'],
                'cache_misses': self.misses - snap['misses'],
                'dequant_seconds': round(self.dequant_seconds - snap['dequant_seconds'], 3)}

    def report(self):
        return {'cache_dir': str(self.root), 'cache_hits': self.hits,
                'cache_misses': self.misses,
                'cache_hit_keys': len(self.hit_keys), 'cache_miss_keys': len(self.miss_keys),
                'cache_keys': len(self.hit_keys | self.miss_keys),
                'dequant_seconds': round(self.dequant_seconds, 3)}


def _full_base(mm, offset, n_bytes, name, dtype, n, shape, dequantize, dequant_cache):
    """The whole tensor as float32 in logical shape, cache-first.

    Returns (values, cache_hit). Without a cache this is a single bounded read:
    projection edits and renormalization need whole rows, so they cannot run off
    a tile at a time.
    """
    raw = mm[offset:offset + n_bytes]
    if len(raw) != n_bytes:
        raise ValueError(f'{name}: short read at byte {offset} (truncated artifact?)')
    if dequant_cache is not None:
        return dequant_cache.base(raw, name, dtype, n, shape, dequantize)
    values = np.asarray(dequantize(np.frombuffer(raw, dtype=np.uint8), n),
                        dtype=np.float32).reshape(shape)
    return values, None


def edit_tensors(path, out_path, deltas=None, projections=None, scale=1.0,
                 renormalize=False, dequant_cache=None, rounding=None, rows=None,
                 allow_inversion=False):
    """Apply an edit and write out_path; the edit may be deltas or projections.

    ``deltas`` maps {tensor_name: float32 delta matching that tensor's shape}.
    ``projections`` maps {tensor_name: (axis, space)} exactly like
    ``project_tensors_inplace``: the delta is computed from the tensor this
    writer dequantizes, so an out-of-place merge pays ONE dequant pass instead
    of dequantizing a second time to build a float32 delta first.

    ``rows`` ({tensor_name: [row, ...]}) scopes a DELTA edit to the blocks that
    hold those logical rows: every other block (and every other tensor) is copied
    from the stored bytes. Without it the whole edited tensor is re-encoded; that
    is a no-op in intent when the delta is zero outside the rows, but not in
    bytes, because a codec such as Q6_K is not idempotent on an arbitrary
    quantize(dequantize(raw)) round trip. Rows combine only with ``deltas`` and
    the plain tiled path (no ``dequant_cache``/``rounding``).

    ``renormalize`` preserves each edited row's magnitude (Heretic's ``full``
    mode) and only applies to projections; the arithmetic matches the delta
    build_merged used to precompute, down to the last float, so the bytes this
    writer emits are the same bytes.

    ``dequant_cache`` (a ``DequantBases``) is consulted per tensor: a hit maps
    the saved base instead of unpacking the raw blocks again. Reports
    cache_hits/cache_misses/dequant_seconds for this call when it is given.

    ``rounding`` (a :class:`jdewitt.rounding.RoundingPolicy`) swaps nearest rounding for
    error diffusion on the codec's own grid; None keeps the bytes this writer always made.
    Every guard refusal happens before ``out_path`` is created.

    Everything not edited is copied verbatim; each edited tensor is requantized
    to the identical block count, so no other offset moves.
    """
    from gguf import GGUFReader
    from .errors import EditRefused
    from .rounding import active as rounding_active, encode_tensor
    path = Path(path)
    out_path = Path(out_path)
    if not path.is_file():
        raise ValueError(f'{path} does not exist')
    if path.resolve() == out_path.resolve():
        raise ValueError('out_path must differ from in_path; edit_tensors_inplace patches the artifact itself')
    edits = {}
    for source in (deltas or {}, projections or {}):
        edits.update(source)
    if not edits:
        raise ValueError('edit_tensors needs at least one delta or projection')
    row_map = {str(name): sorted({int(row) for row in ids})
               for name, ids in (rows or {}).items()}
    unknown_rows = sorted(set(row_map) - set(edits))
    if unknown_rows:
        raise ValueError(f'rows= names tensors that are not being edited: {unknown_rows}')
    if row_map and (projections or dequant_cache is not None):
        raise ValueError('rows= scopes a delta edit; it does not combine with projections= or '
                         'dequant_cache= (those paths re-encode the whole tensor by design)')
    reader = GGUFReader(str(path))
    # Same sibling-bias rule as the in-place writer: a copy-path merge that strips a
    # direction from W but leaves `blk.N.X.bias` alone puts the direction back.
    edits.update(sibling_bias_edits(reader_logical_shapes(reader), edits))
    plans = _plan(reader, edits, scale, allow_inversion)
    snap = dequant_cache.snapshot() if dequant_cache is not None else None
    with open(path, 'rb') as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.MAP_SHARED)
        try:
            new_blocks = []
            for (name, tensor, dtype, bs, els, n, quantize, dequantize, offset,
                 n_bytes, shape, kind) in plans:
                nb = n // els
                mode, payload, space = kind
                if renormalize and mode == 'delta':
                    raise ValueError('renormalize only applies to projection edits: a delta already '
                                     'carries its row scaling')
                rounding_row = None
                selected = None
                if name in row_map:
                    if kind[0] != 'delta':
                        raise ValueError(f'{name}: rows= scopes a delta edit; this tensor is a '
                                         f'{kind[0]} edit')
                    if rounding_active(rounding):
                        raise ValueError(f'{name}: rows= does not combine with error-diffusion '
                                         f'rounding (its scan runs across the whole tensor)')
                    selected = _row_block_selection(shape, row_map[name], els, nb)
                if mode == 'expert' and rounding_active(rounding):
                    raise EditRefused('INPUT_ERROR',
                                      f'{name}: error-diffusion rounding is not defined for a '
                                      f'per-expert edit; drop the rounding flag (--round-error-diffuse / --keep-block-scale)')
                if mode == 'delta' and dequant_cache is None and not rounding_active(rounding):
                    # Dequant-tile-apply-requant: the FP32 working set stays
                    # bounded (~64 MiB of values) no matter how large the tensor.
                    new_raw, changed_blocks, rms, relative = _apply_tiled_delta(
                        mm, name, quantize, dequantize, bs, els, nb, offset,
                        n_bytes, payload, selected=selected)
                elif mode == 'expert':
                    # Per-expert copy path: ``new_raw`` starts as the stored bytes
                    # and only the named experts' block ranges are re-encoded, so
                    # an untouched expert is copied verbatim in the output file
                    # exactly as the in-place writer leaves it in the input.
                    base, _hit = _full_base(mm, offset, n_bytes, name, dtype, n, shape,
                                            dequantize, dequant_cache)
                    new_raw, changed_blocks, rms, relative = _expert_copy(
                        name, payload, base, np.frombuffer(mm[offset:offset + n_bytes],
                                                           dtype=np.uint8),
                        shape, bs, els, n, quantize, scale, renormalize)
                else:
                    base, _hit = _full_base(mm, offset, n_bytes, name, dtype, n, shape,
                                            dequantize, dequant_cache)
                    if mode == 'delta':
                        edited = base + payload.reshape(shape)
                    else:
                        a = payload if payload.ndim == 2 else payload.reshape(1, -1)
                        if base.ndim == 1:
                            # A bias (or any vector tensor): one side only, so output
                            # and input space are the same scalar projection. A rank-k
                            # axis cannot project a vector; refuse instead of picking
                            # one row of the basis silently.
                            if a.shape[0] != 1:
                                raise ValueError(f'{name}: a rank-{a.shape[0]} subspace cannot '
                                                 f'project a vector tensor; a bias needs one axis')
                            delta = (-(scale * a[0] * (a[0] @ base))).astype(np.float32)
                        elif space == 'output':
                            delta = -(scale * (a.T @ (a @ base))).astype(np.float32)
                        else:
                            delta = -(scale * (base @ a.T) @ a).astype(np.float32)
                        edited = base + delta
                        if renormalize and base.ndim >= 2:
                            # Same expression build_merged used to fold into the
                            # delta; the second add keeps the shipped bytes equal
                            # to the ones the delta path produced.
                            rows_before = np.linalg.norm(base, axis=1, keepdims=True)
                            rows_after = np.linalg.norm(edited, axis=1, keepdims=True)
                            edited = edited * (rows_before / np.maximum(rows_after, 1e-12))
                            delta = (edited - base).astype(np.float32)
                            edited = base + delta
                    if not np.isfinite(edited).all():
                        raise ValueError(f'edited tensor {name} contains NaN/Inf')
                    raw_u8 = np.frombuffer(mm[offset:offset + n_bytes], dtype=np.uint8)
                    if rounding_active(rounding):
                        new_raw, rounding_row = encode_tensor(
                            dtype, np.ascontiguousarray(edited).reshape(-1), line=int(shape[-1]),
                            policy=rounding, base=base.reshape(-1), base_raw=raw_u8, name=name)
                    else:
                        new_raw = _requantize_tiles(
                            quantize, np.ascontiguousarray(edited).reshape(-1), bs, els, nb, n_bytes)
                    changed_blocks = np.any(
                        new_raw.reshape(nb, bs) != raw_u8.reshape(nb, bs), axis=-1)
                    delta_flat = (edited - base).reshape(-1)
                    rms = float(math.sqrt(float((delta_flat ** 2).sum()) / n)) if n else 0.0
                    mean_sq = float((base ** 2).sum()) / n if n else 0.0
                    relative = rms / mean_sq if mean_sq else 0.0
                    del base, edited, delta_flat
                new_blocks.append((name, offset, new_raw, int(nb), int(changed_blocks.sum()),
                                   rms, relative, dtype, rounding_row))
                del new_raw
        finally:
            mm.close()
    if out_path.exists():
        raise ValueError(f'{out_path} already exists')
    shutil.copyfile(path, out_path)
    with open(out_path, 'r+b') as f:
        for name, offset, new_raw, *_ in new_blocks:
            f.seek(offset)
            f.write(new_raw)
    reports = []
    for name, offset, new_raw, nb, changed, rms, rel, dtype, rounding_row in new_blocks:
        reports.append({'tensor': name, 'dtype': dtype, 'blocks': nb, 'changed_blocks': changed,
                        'rms_delta': rms, 'relative_rms_delta': rel, 'bytes_written': int(new_raw.size)})
        if rounding_row is not None:
            reports[-1]['rounding'] = rounding_row
    result = {'input': str(path), 'output': str(out_path), 'tensors_edited': len(reports),
              'tensors': reports, 'all_other_bytes_verbatim': True,
              'scale': float(scale),
              'scale_band': list(SCALE_BAND),
              'allow_inverted_scale': bool(allow_inversion),
              'effective_along_axis_factor': along_axis_factor(scale)}
    if snap is not None:
        result.update(dequant_cache.since(snap))
    return result


def _expert_copy(name, projection, base, raw_u8, shape, bs, els, n, quantize, scale,
                 renormalize=False):
    """Copy-path per-expert edit: only the named experts' blocks are re-encoded.

    Returns ``(new_raw, changed_blocks, rms, relative)`` where ``new_raw`` is the
    ENTIRE tensor's bytes with the named experts' ranges replaced. The ranges are
    the same ``_expert_block_ranges`` the in-place writer uses, so the copy path
    and the in-place path re-encode the same blocks and a file written one way
    matches a file written the other.
    """
    from .moe import renormalize_experts

    edited, _mask = _expert_change(projection, base, shape, scale, projection.space)
    if renormalize:
        edited = renormalize_experts(edited, base, projection)
    if not np.isfinite(edited).all():
        raise ValueError(f'edited tensor {name} contains NaN/Inf')
    nb = n // els
    new_raw = np.array(raw_u8, dtype=np.uint8, copy=True)
    flat = np.ascontiguousarray(edited).reshape(-1)
    for start, count_blocks in _expert_block_ranges(shape, projection.dim,
                                                   projection.experts(), els):
        value0, value1 = start * els, (start + count_blocks) * els
        piece = quantize(np.ascontiguousarray(flat[value0:value1]))
        if piece.size != count_blocks * bs:
            raise ValueError(f'requantized {name}: {count_blocks} blocks produced '
                             f'{piece.size} bytes, expected {count_blocks * bs}')
        new_raw[start * bs:(start + count_blocks) * bs] = piece
    changed_blocks = np.any(new_raw.reshape(nb, bs) != np.asarray(raw_u8).reshape(nb, bs),
                            axis=-1)
    delta_sq = float(((edited - base) ** 2).sum())
    base_sq = float((base ** 2).sum())
    rms = math.sqrt(delta_sq / n) if n else 0.0
    mean_sq = base_sq / n if n else 0.0
    return new_raw, changed_blocks, rms, (rms / mean_sq if mean_sq else 0.0)


def _requantize_tiles(quantize, flat, bs, els, nb, n_bytes):
    """Quantize a flat float32 tensor tile by tile; returns the new raw bytes."""
    new_raw = np.empty(n_bytes, dtype=np.uint8)
    blocks_per_tile = max(1, (1 << 24) // els)
    for start in range(0, nb, blocks_per_tile):
        tile = min(blocks_per_tile, nb - start)
        byte0, byte1 = start * bs, (start + tile) * bs
        piece = quantize(np.ascontiguousarray(flat[start * els:(start + tile) * els]))
        if piece.size != byte1 - byte0:
            raise ValueError(f'requantized block produced {piece.size} bytes, expected {byte1 - byte0}')
        new_raw[byte0:byte1] = piece
    return new_raw


def _row_block_selection(shape, row_ids, els, nb):
    """Blocks that hold the named logical rows, as a boolean mask over blocks.

    A row that is not a whole number of blocks wide shares its edge block with a
    neighbour; that block IS selected, because the edit's values live in it. The
    caller reports the sharing rather than pretending the rows are block-aligned.
    """
    selected = np.zeros(nb, dtype=bool)
    row_len = int(shape[-1]) if len(shape) else 1
    total_rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
    for row in row_ids:
        row = int(row)
        if row < 0 or row >= total_rows:
            raise ValueError(f'row {row} is outside {total_rows} rows')
        start = row * row_len
        end = start + row_len
        selected[start // els:min(nb, -(-end // els))] = True
    return selected


def _apply_tiled_delta(mm, name, quantize, dequantize, bs, els, nb, offset,
                       n_bytes, flat_delta, selected=None):
    """The bounded-memory delta path: dequantize a tile, add, requantize.

    ``selected`` (a boolean mask over blocks) scopes the requantization to the
    blocks that hold the named rows: every other block is copied from the stored
    bytes verbatim. A codec is not necessarily idempotent on an arbitrary
    quantize(dequantize(raw)) round trip (Q6_K is not), so re-encoding the whole
    tile would move bytes outside the edit even when the delta there is zero.
    """
    blocks_per_tile = max(1, (1 << 24) // els)
    new_raw = np.empty(n_bytes, dtype=np.uint8)
    changed_blocks = np.zeros(nb, dtype=bool)
    delta_sq = sum_sq = 0.0
    count = 0
    for start in range(0, nb, blocks_per_tile):
        tile = min(blocks_per_tile, nb - start)
        byte0, byte1 = start * bs, (start + tile) * bs
        raw_tile = np.frombuffer(mm, dtype=np.uint8, count=byte1 - byte0,
                                 offset=offset + byte0).copy()
        values = dequantize(raw_tile, tile * els).reshape(-1)
        piece_delta = flat_delta[start * els:(start + tile) * els]
        edited = values + piece_delta
        if not np.isfinite(edited).all():
            raise ValueError(f'edited tensor {name} contains NaN/Inf')
        if selected is None:
            piece = quantize(np.ascontiguousarray(edited))
        else:
            mask = selected[start:start + tile]
            piece = raw_tile.copy()
            if mask.any():
                element_mask = np.repeat(mask, els)
                encoded = quantize(np.ascontiguousarray(edited[element_mask]))
                piece.reshape(tile, bs)[mask] = encoded.reshape(-1, bs)
        if piece.size != byte1 - byte0:
            raise ValueError(f'requantized {name}: block produced {piece.size} '
                             f'bytes, expected {byte1 - byte0}')
        new_raw[byte0:byte1] = piece
        changed_blocks[start:start + tile] = np.any(piece.reshape(tile, bs) != raw_tile.reshape(tile, bs), axis=-1)
        delta_sq += float((piece_delta ** 2).sum())
        sum_sq += float((values ** 2).sum())
        count += tile * els
    rms = float(math.sqrt(delta_sq / count)) if count else 0.0
    mean_sq = float(sum_sq / count) if count else 0.0
    return new_raw, changed_blocks, rms, rms / mean_sq if mean_sq else 0.0


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def edit_tensors_inplace(path, deltas, revert_path=None, dequant_cache=None, rounding=None,
                         replace_revert_sidecar=False):
    """Patch the artifact's own bytes: one file, no copy, no requantization.

    A requantized block keeps its byte width, so every tensor offset and the
    file size stay put and only changed tiles are written. What makes this safe
    is the sidecar: the pre-patch bytes of every tile written plus the patched
    file's digest, so `revert_inplace` restores the artifact exactly and refuses
    to touch a file that changed after the patch. revert_path=None skips the
    sidecar, and a crash mid-patch then leaves a partly edited artifact with no
    way back.
    """
    return _patch_inplace(path, deltas, revert_path=revert_path, dequant_cache=dequant_cache,
                          rounding=rounding, replace_revert_sidecar=replace_revert_sidecar)


REVERT_LOG_MAGIC = b'JWREVERT2\n'
REVERT_LOG_ENTRY = b'JWRE'
REVERT_LOG_EXPERT = b'JWMX'
REVERT_LOG_END = b'JWEN'


def _expert_log_record(plans, edits=None):
    """The scoped part of a patch, as the revert log records it.

    The log's byte entries are what restores the artifact; this record is what
    makes the edit auditable. Every record carries a ``scope``:

    * ``expert`` — which experts of which fused tensor were written, which were
      deliberately left alone, each expert's axis digest and axis norm;
    * ``router`` — the additive rank-1 edit of a ``ffn_gate_inp`` router: alpha,
      the bias and direction digests, and the provenance it was derived from;
    * ``shared-expert`` — a ``*_shexp`` tensor, labelled ``expert_scoped: false``
      because it runs for every token and has no expert dim.

    ``edits`` is the original ``{name: edit}`` map: router and shared edits are
    plain delta / ``(axis, space)`` plans by the time they are planned, so their
    scope is read off the edit object (``log_record()``), not guessed from a name.
    It rides in the log's own framed section so ``revert_inplace`` can drop it
    together with the bytes; an untagged record is read back as ``expert``.
    """
    records = {}
    for plan in plans:
        name, shape, kind = plan[0], plan[10], plan[11]
        if kind[0] == 'expert':
            projection = kind[1]
            records[name] = {
                'scope': 'expert',
                'shape': [int(x) for x in shape],
                'expert_dim': int(projection.dim),
                'space': projection.space,
                'experts_edited': projection.experts(),
                'experts_untouched': [expert for expert in range(int(shape[projection.dim]))
                                      if expert not in projection.axes],
                'axis_sha256': projection.digest(),
                'axis_norm_by_expert': {str(expert): round(float(np.linalg.norm(
                    np.asarray(axis, dtype=np.float32))), 6)
                    for expert, axis in sorted(projection.axes.items())},
            }
            continue
        recorder = getattr(edits.get(name), 'log_record', None) if edits else None
        if recorder is not None:
            records[name] = recorder()
    return records


def _revert_log_entries(sidecar):
    """Stream a revert log: ('pristine', hex), ('entry', (offset, bytes)), ('experts', dict), ('patched', hex).

    A log without its trailer was interrupted while the patch was being written;
    the entries read so far are the tensors snapshotted BEFORE the first byte
    moved, so restoring them is still a full rollback.
    """
    with open(sidecar, 'rb') as handle:
        if handle.read(len(REVERT_LOG_MAGIC)) != REVERT_LOG_MAGIC:
            raise ValueError(f'{sidecar} is not a jdewitt revert log')
        pristine = handle.read(32)
        yield 'pristine', pristine.hex() if len(pristine) == 32 else None
        while True:
            tag = handle.read(4)
            if not tag:
                return
            if tag == REVERT_LOG_END:
                patched = handle.read(32)
                if len(patched) == 32:
                    yield 'patched', patched.hex()
                return
            if tag == REVERT_LOG_EXPERT:
                header = handle.read(4)
                if len(header) != 4:
                    return
                (length,) = struct.unpack('<I', header)
                blob = handle.read(length)
                if len(blob) != length:
                    return
                import json

                try:
                    yield 'experts', json.loads(blob.decode('utf-8'))
                except (UnicodeDecodeError, ValueError):
                    yield 'experts', None
                continue
            if tag != REVERT_LOG_ENTRY:
                return
            header = handle.read(12)
            if len(header) != 12:
                return
            offset, length = struct.unpack('<QI', header)
            blob = handle.read(length)
            if len(blob) != length:
                return
            yield 'entry', (int(offset), blob)


def _prepare_revert_sidecar(revert_path, artifact_sha256, replace=False, apply=True):
    """Refuse to overwrite the only copy of an edit's pre-patch bytes; keep it if asked.

    A second in-place edit of the same artifact used to open the sidecar path ``wb`` and
    silently discard the FIRST edit's pre-patch bytes: one revert afterwards landed on
    the intermediate edit and reported ``complete: true, byte_exact: true``, while the
    pristine model was gone. The rule this enforces is about what the sidecar holds, not
    about whether the path exists: if the existing sidecar describes the bytes the
    artifact holds *now* (same pre-edit digest) it protects exactly what this edit would
    protect, so replacing it loses nothing; otherwise it is the only way back and is
    refused unless the caller asked to chain (``replace=True``), which renames it to
    ``<sidecar>.1``/``.2``/... rather than deleting it.
    """
    if revert_path is None:
        return {'replaced': None, 'existing': None, 'same_pristine': False}
    from .integrity import scan_sidecar
    revert_path = Path(revert_path)
    if not revert_path.exists():
        return {'replaced': None, 'existing': None, 'same_pristine': False}
    problem = None
    try:
        facts = scan_sidecar(revert_path)
    except Exception as error:                                   # noqa: BLE001 - described below
        facts, problem = None, str(error)
    if facts is not None and facts.get('pristine_sha256') == artifact_sha256:
        return {'replaced': None, 'existing': facts, 'same_pristine': True}
    if not replace:
        held = (f"pre-edit sha256 {str(facts.get('pristine_sha256'))[:16]}"
                if facts is not None else f'an unreadable sidecar ({problem})')
        raise SidecarRefused(
            'REVERT_SIDECAR_EXISTS',
            f'{revert_path} already exists and holds {held}, while this artifact hashes to '
            f'{artifact_sha256[:16]}. Writing this edit\'s sidecar would destroy the only '
            f'copy of the bytes that undo the EARLIER edit, and one revert afterwards would '
            f'land on the intermediate edit and report itself byte-exact. Nothing was '
            f'edited. Revert the earlier edit first, or re-run the same command with '
            f'--replace-revert-sidecar to keep it (it is renamed to '
            f'{revert_path.name}.1 and the report names it)')
    suffix = 1
    while True:
        candidate = revert_path.with_name(f'{revert_path.name}.{suffix}')
        if not candidate.exists():
            break
        suffix += 1
    if not apply:
        # Pre-flight only: say what WOULD be preserved, change nothing. Callers use this
        # before spending a whole-file copy on an edit that would be refused.
        return {'replaced': str(candidate), 'existing': facts, 'same_pristine': False,
                'would_replace': str(candidate)}
    os.replace(revert_path, candidate)
    return {'replaced': str(candidate), 'existing': facts, 'same_pristine': False}


def _write_revert_log(path, plans, revert_path, edits=None, replace=False):
    """Snapshot every planned tensor's stored bytes BEFORE the first write.

    Whole planned tensors, not changed tiles: which tiles move is not known until
    the requantizer runs, and a log written before the bytes is the only form that
    survives a crash mid-patch. When the patch carries per-expert edits, a framed
    ``JWMX`` record is written first naming exactly which experts of which tensor
    were asked for and each one's axis digest, so the log says what the edit was
    as well as what it replaced. The record is ignored by the byte restore, so an
    old reader of this log is unaffected.

    The log is created through a temp file, ``fsync`` and a rename while the handle
    stays open, so a writer killed inside the snapshot leaves NO log rather than an
    unopenable stub — the artifact has not been touched yet at that point, so the two
    states ("no sidecar, pristine artifact" and "complete sidecar") are the only ones a
    reader can find. Returns the open handle, the pristine digest, the expert record,
    the lock that keeps a second writer out until the trailer lands, and what the guard
    did with an existing sidecar.
    """
    import json

    from . import integrity
    from .locks import sidecar_lock

    pristine_sha256 = _sha256(path)
    lock = sidecar_lock(revert_path).acquire()
    temp = None
    try:
        prepared = _prepare_revert_sidecar(revert_path, pristine_sha256, replace=replace)
        expert_record = _expert_log_record(plans, edits)
        temp = integrity.temp_beside(revert_path, 'partial')
        integrity.remove_temp(temp)
        handle = open(temp, 'xb')
        try:
            handle.write(REVERT_LOG_MAGIC)
            handle.write(bytes.fromhex(pristine_sha256))
            if expert_record:
                blob = json.dumps(expert_record, sort_keys=True).encode('utf-8')
                handle.write(REVERT_LOG_EXPERT)
                handle.write(struct.pack('<I', len(blob)))
                handle.write(blob)
            with open(path, 'rb') as source:
                for plan in plans:
                    offset, n_bytes = plan[8], plan[9]
                    source.seek(offset)
                    raw = source.read(n_bytes)
                    if len(raw) != n_bytes:
                        raise ValueError(f'{plan[0]}: short read at byte {offset} '
                                         f'(truncated artifact?)')
                    handle.write(REVERT_LOG_ENTRY)
                    handle.write(struct.pack('<QI', offset, len(raw)))
                    handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp, revert_path)
            integrity.fsync_directory(Path(revert_path).parent)
        except BaseException:
            handle.close()
            integrity.remove_temp(temp)
            raise
    except BaseException:
        lock.release()
        raise
    return {'handle': handle, 'pristine': pristine_sha256, 'experts': expert_record,
            'lock': lock, 'prepared': prepared}


def _restore_revert_log(path, sidecar):
    """Write a revert log's snapshotted regions back; returns the entry count."""
    restored = 0
    with open(path, 'r+b') as target:
        for kind, payload in _revert_log_entries(sidecar):
            if kind != 'entry' or not isinstance(payload, tuple):
                continue
            offset, blob = int(payload[0]), bytes(payload[1])
            target.seek(offset)
            target.write(blob)
            restored += 1
        target.flush()
        os.fsync(target.fileno())
    return restored


def project_tensors_inplace(path, projections, scale=1.0, revert_path=None,
                            renormalize=False, dequant_cache=None, min_cos=None,
                            rounding=None, replace_revert_sidecar=False,
                            allow_inversion=False):
    """The same patch, but the delta is computed from the weights being edited.

    projections maps a tensor name to ``(axis, space)``: ``axis`` is the fitted
    direction and ``space`` is ``output`` (the axis lives in the dimension W
    writes into; dW = -s u (u^T W)) or ``input`` (it lives on the module input).
    Computing the delta from the tensor the loop already dequantized is the
    difference between one dequant pass and two over the whole model: on a 1.1 GB
    Q4_K_M that was half the wall clock, and it is why the arm a search picks can
    be merged once instead of screened by building full artifacts.

    ``dequant_cache`` (a ``DequantBases``) serves a tensor's base from a previous
    pass; the patch then dequantizes nothing it has already unpacked.

    ``min_cos`` (0..1) is the realized-edit floor: every edited tile is
    requantized and decoded again so the report carries cos(realized, intended)
    per tensor, and a tensor below the floor rolls the WHOLE patch back from the
    pre-write revert log before raising. It needs ``revert_path`` because a gate
    that cannot undo itself is a claim, not a gate.
    """
    return _patch_inplace(path, projections, revert_path=revert_path, scale=scale,
                          renormalize=renormalize, dequant_cache=dequant_cache,
                          min_cos=min_cos, rounding=rounding,
                          replace_revert_sidecar=replace_revert_sidecar,
                          allow_inversion=allow_inversion)


def _patch_inplace(path, edits, revert_path=None, scale=1.0, renormalize=False,
                   dequant_cache=None, min_cos=None, rounding=None,
                   replace_revert_sidecar=False, allow_inversion=False):
    """One writer for all three forms: delta, ``(axis, space)``, per-expert.

    A sibling ``blk.N.X.bias`` of an output-space projected ``blk.N.X.weight`` is
    projected with the same axis and prefixed to the plan (``sibling_bias_edits``),
    so ``x -> Wx + b`` really loses the direction it claims to lose. The bias is
    planned like any other tensor: it keeps its own codec, its own block count and
    therefore its own byte width.

    An ``ExpertProjection`` edit writes ONLY the bytes of the experts it names
    (``_expert_block_ranges``), so every other expert of the same fused stack is
    byte-identical by construction rather than by numerical luck. The per-expert
    arithmetic and the expert metadata in the revert log live in
    ``_patch_experts`` / ``_write_revert_log``.
    """
    from .errors import EditRefused
    from .rounding import active as rounding_active, encode_tensor
    from gguf import GGUFReader
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'{path} does not exist')
    if rounding_active(rounding) and rounding.diffuses and revert_path is None:
        raise EditRefused('INPUT_ERROR',
                          'error-diffusion rounding refuses without a revert path: its deviation '
                          'guard can only fire after earlier tensors were written, and a guard '
                          'that cannot roll back is a claim, not a gate')
    if min_cos is not None and revert_path is None:
        raise EditRefused('INPUT_ERROR',
                          'a fidelity gate needs a revert path: without the pre-write snapshot a '
                          'tensor that misses the floor cannot be rolled back, and a patch nobody '
                          'can undo is not a checked write')
    reader = GGUFReader(str(path))
    # Sibling biases are expanded into the same edit map BEFORE planning so a
    # width mismatch refuses with nothing written, exactly like a bad weight axis.
    edits = dict(edits)
    edits.update(sibling_bias_edits(reader_logical_shapes(reader), edits))
    # Every operand is validated before the first byte is written: a shape or
    # width mismatch discovered halfway leaves a half-edited model. The copy
    # writer's planner is reused verbatim so the two paths cannot disagree about
    # what a valid edit is (including a per-expert one).
    plans = _plan(reader, edits, scale, allow_inversion)
    snap = dequant_cache.snapshot() if dequant_cache is not None else None
    size_before = path.stat().st_size
    log_handle, log_pristine, log_lock = (None, None, None)
    log_meta, log_prepared = None, {'replaced': None, 'same_pristine': False, 'existing': None}
    if revert_path is not None:
        written = _write_revert_log(path, plans, revert_path, edits,
                                   replace=replace_revert_sidecar)
        log_handle, log_pristine = written['handle'], written['pristine']
        log_meta, log_lock, log_prepared = written['experts'], written['lock'], written['prepared']
    else:
        log_meta = None
    reports, proofs = [], []
    breach = None
    with open(path, 'r+b') as f:
        for (name, _tensor, dtype, bs, els, n, quantize, dequantize, offset, n_bytes,
             shape, kind) in plans:
            nb = n // els
            blocks_per_tile = max(1, (1 << 24) // els)
            f.seek(offset)
            raw = f.read(n_bytes)
            if len(raw) != n_bytes:
                raise ValueError(f'{name}: short read at byte {offset} (truncated artifact?)')
            raw_u8 = np.frombuffer(raw, dtype=np.uint8)
            mode, payload, space = kind
            if mode == 'expert':
                if rounding_active(rounding):
                    raise EditRefused('INPUT_ERROR',
                                      f'{name}: error-diffusion rounding is not defined for a '
                                      f'per-expert edit (its blocks are re-encoded per expert '
                                      f'range); drop the rounding flag (--round-error-diffuse / --keep-block-scale)')
                report = _patch_experts(f, name, raw_u8, raw, dtype, bs, els, n, n_bytes,
                                        shape, payload, offset, quantize, dequantize,
                                        scale, min_cos)
                reports.append(report['report'])
                proofs.append((name, report['proof']))
                if report['breach'] is not None:
                    breach = report['breach']
                    break
                continue
            if dequant_cache is not None:
                values, _hit = dequant_cache.base(raw, name, dtype, n, shape, dequantize)
                values = np.asarray(values, dtype=np.float32).reshape(shape)
            else:
                values = dequantize(raw_u8, n).astype(np.float32).reshape(shape)
            if mode == 'delta':
                edited = values + payload.reshape(shape)
            elif values.ndim == 1:
                if payload.ndim != 1:
                    raise ValueError(f'{name}: a {payload.shape[0]}-direction subspace cannot '
                                     f'project a vector tensor; a bias needs a single axis')
                # A bias is a vector: output and input space are the same projection
                # here (a^T b is a scalar), and the 2-D outer-product forms below
                # broadcast to (W, W).
                edited = values - scale * payload * (payload @ values)
            elif values.ndim > 2:
                # A stacked expert tensor [E, out, in]: every expert writes the same
                # residual stream, so the same axis projects each [out, in] slice.
                # This used to inline a (payload @ values.T) expression that raises on
                # any 3-D block, so a stack never reached the writer at all. Delegating
                # to axis_delta keeps the in-place path identical to the copy and
                # rewrite paths on which dim the axis lives on.
                edited = values + axis_delta(payload, values, scale, space,
                                             allow_inversion=allow_inversion)
            elif space == 'output':
                edited = (values - scale * np.outer(payload, payload @ values)
                          if payload.ndim == 1 else
                          values - scale * (payload.T @ (payload @ values)))
            else:
                edited = (values - scale * np.outer(values @ payload, payload)
                          if payload.ndim == 1 else
                          values - scale * (values @ payload.T) @ payload)
            if renormalize and mode == 'project' and values.ndim >= 2:
                rows_before = np.linalg.norm(values, axis=1, keepdims=True)
                rows_after = np.linalg.norm(edited, axis=1, keepdims=True)
                edited = edited * (rows_before / np.maximum(rows_after, 1e-12))
            if not np.isfinite(edited).all():
                raise ValueError(f'edited tensor {name} contains NaN/Inf')
            flat = np.ascontiguousarray(edited).reshape(-1)
            rounding_row = None
            if rounding_active(rounding):
                try:
                    new_raw, rounding_row = encode_tensor(
                        dtype, flat, line=int(shape[-1]), policy=rounding,
                        base=values.reshape(-1), base_raw=raw_u8, name=name)
                except EditRefused as refused:
                    if refused.code != 'ROUND_DEVIATION':
                        raise
                    breach = {'code': 'ROUND_DEVIATION', 'tensor': name, 'detail': str(refused)}
                    break
            else:
                new_raw = np.empty(n_bytes, dtype=np.uint8)
                for start in range(0, nb, blocks_per_tile):
                    tile = min(blocks_per_tile, nb - start)
                    byte0, byte1 = start * bs, (start + tile) * bs
                    piece = quantize(np.ascontiguousarray(flat[start * els:(start + tile) * els]))
                    if piece.size != byte1 - byte0:
                        raise ValueError(f'requantized {name}: block produced {piece.size} bytes, '
                                         f'expected {byte1 - byte0}')
                    new_raw[byte0:byte1] = piece
            moved = edited - values
            sum_sq = float((values ** 2).sum())
            rms = float(math.sqrt(float((moved ** 2).sum()) / n)) if n else 0.0
            mean_sq = float(sum_sq / n) if n else 0.0
            del moved
            changed = np.any(new_raw.reshape(nb, bs) != raw_u8.reshape(nb, bs), axis=-1)
            changed_blocks = int(changed.sum())
            # The delivered number, not the wanted one: decode the bytes the
            # requantizer just produced on every changed tile and take
            # cos(realized delta, intended delta). A sampled probe cannot see this
            # — the codec's error is per block, and the worst block is the point.
            cos = None
            if changed_blocks:
                values_flat = values.reshape(-1)
                dot = rnorm = inorm = 0.0
                for start in range(0, nb, blocks_per_tile):
                    tile = min(blocks_per_tile, nb - start)
                    if not changed[start:start + tile].any():
                        continue
                    byte0, byte1 = start * bs, (start + tile) * bs
                    realized = dequantize(np.frombuffer(new_raw[byte0:byte1].tobytes(),
                                                        dtype=np.uint8), tile * els)
                    base_tile = values_flat[start * els:(start + tile) * els]
                    intended = flat[start * els:(start + tile) * els] - base_tile
                    actual = realized - base_tile
                    dot += float(np.dot(actual, intended))
                    rnorm += float(np.dot(actual, actual))
                    inorm += float(np.dot(intended, intended))
                if inorm > 0:
                    cos = dot / math.sqrt(rnorm * inorm) if rnorm > 0 else 0.0
            first = None
            if changed_blocks:
                for start in range(0, nb, blocks_per_tile):
                    tile = min(blocks_per_tile, nb - start)
                    if not changed[start:start + tile].any():
                        continue
                    byte0, byte1 = start * bs, (start + tile) * bs
                    f.seek(offset + byte0)
                    f.write(new_raw[byte0:byte1].tobytes())
                    if first is None:
                        first = (offset + byte0, new_raw[byte0:byte1].tobytes())
                proofs.append((name, first))
            row = {'tensor': name, 'dtype': dtype, 'blocks': int(nb),
                   'changed_blocks': changed_blocks, 'rms_delta': rms,
                   'relative_rms_delta': rms / mean_sq if mean_sq else 0.0,
                   'delivered_cos': None if cos is None else round(float(cos), 6)}
            scope = getattr(edits.get(name), 'scope', None)
            if scope is not None:
                # A router or shared-expert edit says so in its own report row, and
                # says it is NOT expert-scoped: nothing here named an expert's rows.
                row['scope'] = scope
                row['expert_scoped'] = False
            reports.append(row)
            if rounding_row is not None:
                reports[-1]['rounding'] = rounding_row
            del new_raw, raw, raw_u8, values, edited, flat
            if min_cos is not None and cos is not None and float(cos) < float(min_cos):
                breach = {'tensor': name, 'cos': round(float(cos), 6), 'floor': float(min_cos),
                          'dtype': dtype, 'changed_blocks': changed_blocks}
                break
        f.flush()
        os.fsync(f.fileno())
    if breach is not None:
        if log_handle is not None:
            log_handle.close()
            restored = _restore_revert_log(path, revert_path)
            Path(revert_path).unlink(missing_ok=True)
        else:
            restored = 0
        if log_lock is not None:
            log_lock.release()
            log_lock = None
        if breach.get('code') == 'ROUND_DEVIATION':
            raise EditRefused(
                'ROUND_DEVIATION',
                f'{breach["detail"].split(": ", 1)[-1]} {restored} planned tensors were restored '
                f'from the pre-write log and the artifact is unchanged.')
        raise EditRefused(
            'CODEC_FLOOR',
            f'{breach["tensor"]} stores only cos {breach["cos"]} of its intended edit at '
            f'{breach["dtype"]}, below the {breach["floor"]} floor: {restored} planned tensors were '
            f'restored from the pre-write log and the artifact is unchanged. The codec cannot hold '
            f'this edit at this strength. Do not raise the strength to hide it — use '
            f'`python -m jdewitt.cli edit` (re-encodes only the edited tensors at a type that can '
            f'store the edit) or a higher-precision artifact.')
    if path.stat().st_size != size_before:
        raise RuntimeError(f'{path} changed size during an in-place patch ({size_before} -> '
                           f'{path.stat().st_size}); the edit is not value-preserving here')
    # A written byte is not a proven byte: read every touched tensor's first
    # tile back before calling the patch done.
    with open(path, 'rb') as f:
        for name, (at, expected) in proofs:
            f.seek(at)
            if f.read(len(expected)) != expected:
                raise RuntimeError(f'in-place patch for {name} did not land at byte {at}')
    patched_sha256 = _sha256(path)
    if log_handle is not None:
        log_handle.write(REVERT_LOG_END)
        log_handle.write(bytes.fromhex(patched_sha256))
        log_handle.flush()
        os.fsync(log_handle.fileno())
        log_handle.close()
    if log_lock is not None:
        # The sidecar is complete and its trailer is on disk: only now may a second
        # writer look at the path (it will find a sidecar describing these bytes).
        log_lock.release()
        log_lock = None
    cosines = [row['delivered_cos'] for row in reports if row['delivered_cos'] is not None]
    result = {'input': str(path), 'output': str(path), 'in_place': True,
              'tensors_edited': len(reports), 'tensors': reports,
              'tensors_changed': sum(1 for r in reports if r['changed_blocks']),
              'changed_blocks_total': int(sum(r['changed_blocks'] for r in reports)),
              'delivered_cos': {'min': min(cosines) if cosines else None,
                                'mean': round(sum(cosines) / len(cosines), 6) if cosines else None,
                                'floor': min_cos,
                                'floor_met': (min(cosines) >= float(min_cos)
                                              if cosines and min_cos is not None else None)},
              'all_other_bytes_verbatim': True, 'bytes_added': 0,
              'scale': float(scale), 'scale_band': list(SCALE_BAND),
              'allow_inverted_scale': bool(allow_inversion),
              # The sign of the edit, reported by the writer that applied it. cos cannot
              # carry it (it is a function of |factor|), so a document without this field
              # cannot say whether the artifact is an ablation or an inversion.
              'effective_along_axis_factor': along_axis_factor(scale),
              'patched_sha256': patched_sha256}
    if snap is not None:
        result.update(dequant_cache.since(snap))
    if log_handle is not None:
        result['revert_sidecar'] = str(revert_path)
        result['revert_sidecar_bytes'] = int(Path(revert_path).stat().st_size)
        result['original_sha256'] = log_pristine
        if log_prepared.get('replaced'):
            result['revert_sidecar_replaced'] = log_prepared['replaced']
            result['revert_sidecar_note'] = (
                f'an earlier sidecar for this artifact was preserved as '
                f'{log_prepared["replaced"]}: revert with THIS sidecar first, then with that '
                f'one, to reach the bytes before both edits')
        if log_meta:
            # The log records which experts were asked for BEFORE the bytes moved,
            # so the artifact's own undo trail names the edit, not just its footprint.
            result['revert_expert_record'] = log_meta
    for scope, key in (('router', 'router_edit'), ('shared-expert', 'shared_expert_edit')):
        rows = {row['tensor']: row for row in reports if row.get('scope') == scope}
        if rows:
            result[key] = {'tensors': rows, 'record': {name: (log_meta or {}).get(name)
                                                       for name in rows}}
    expert_rows = {row['tensor']: row['expert_edit'] for row in reports if 'expert_edit' in row}
    if expert_rows:
        edited = sorted({str(expert) for row in expert_rows.values()
                         for expert in row['experts_edited']})
        untouched = sorted({str(expert) for row in expert_rows.values()
                            for expert in row['experts_untouched']})
        result['expert_edit'] = {'tensors': expert_rows, 'experts_edited': edited,
                                 'experts_untouched': untouched}
    return result


def save_whole_file_revert(pristine, edited, sidecar, replace=False):
    """A revert sidecar for an in-place edit that moved the file's byte layout.

    ``_patch_inplace`` rewrites bytes inside tensors it keeps at their width, so its
    sidecar is a list of changed tiles and the file size never moves. An edit that
    RE-ENCODES a tensor (IQ3_M -> Q8_0 on the tensors an edit touches) moves every
    offset after the first edited tensor and grows the file, so there is no tile list
    to save: this sidecar carries the whole pre-edit bytes plus ``truncate_to``, and
    ``revert_inplace`` writes them back and cuts the file to its old length. One copy
    of the original is the only form that can restore byte-exactly once the layout
    moved, and ``revert_inplace`` still refuses if the artifact changed since.

    Written through a temp file, ``fsync`` and a rename: a writer killed mid-sidecar
    used to leave a 394-byte stub that every consumer tracebacked on and that looked,
    to a directory listing, exactly like a recovery copy. It refuses to replace a
    sidecar that holds different pre-edit bytes unless ``replace`` asked for the chain,
    and then keeps the old one as ``<sidecar>.1`` (the report names it) — a second
    in-place edit must not silently discard the only way back to the pristine model.

    Stored uncompressed: a quantized artifact is high-entropy, so compression costs
    CPU and saves almost nothing.
    """
    pristine, edited, sidecar = Path(pristine), Path(edited), Path(sidecar)
    for candidate in (pristine, edited):
        if not candidate.is_file():
            raise ValueError(f'{candidate} does not exist')
    from . import integrity
    from .locks import sidecar_lock
    from .verify import fingerprint_claim

    original_sha256 = _sha256(pristine)
    patched_sha256 = _sha256(edited)
    lock = sidecar_lock(sidecar).acquire()
    try:
        prepared = _prepare_revert_sidecar(sidecar, original_sha256, replace=replace)
        claim = fingerprint_claim(pristine, edited)

        def write(handle):
            np.savez(handle,
                     offsets=np.array([0], dtype=np.int64),
                     lengths=np.array([pristine.stat().st_size], dtype=np.int64),
                     data=np.fromfile(pristine, dtype=np.uint8),
                     sha256=np.array(patched_sha256),
                     original_sha256=np.array(original_sha256),
                     truncate_to=np.array(int(pristine.stat().st_size), dtype=np.int64),
                     fingerprint=np.array(json.dumps(claim, sort_keys=True)),
                     **({'previous_sidecar': np.array(prepared['replaced'])}
                        if prepared.get('replaced') else {}))

        integrity.atomic_write(sidecar, write, tag='partial')
    finally:
        lock.release()
    result = {'sidecar': str(sidecar), 'original_sha256': original_sha256,
              'patched_sha256': patched_sha256,
              'truncate_to': int(Path(pristine).stat().st_size),
              'fingerprint': claim,
              'bytes': int(Path(sidecar).stat().st_size)}
    if prepared.get('replaced'):
        result['revert_sidecar_replaced'] = prepared['replaced']
        result['revert_sidecar_note'] = (
            f'an earlier sidecar for this artifact was preserved as {prepared["replaced"]}: '
            f'revert with THIS sidecar first, then with that one, to reach the bytes before '
            f'both edits')
    return result


def revert_inplace(path, sidecar, force=False, dry_run=False, keep_sidecar=False,
                   lock_timeout=None):
    """Restore an in-place patch's pre-edit bytes, and only claim it when it is proven.

    Two sidecar formats are accepted, detected by container: the ``JWREVERT2`` revert
    log (written before the first artifact byte moves, covering every planned tensor
    whole) and the ``npz`` tile list (a whole-file copy for an edit that moved the byte
    layout, or a tile list). The reader is :mod:`jdewitt.integrity`, which validates the
    container before parsing it and names four distinct input states instead of leaking
    ``zipfile.BadZipFile`` from ``np.load``.

    The revert itself is the one command whose whole purpose is safety, so it does the
    thing it says and no more:

    * the artifact's digest is classified against the sidecar's own two digests. The
      file the sidecar was written for is restored; a file that is ALREADY the pre-edit
      bytes is reported (``already_reverted``) and nothing is written or unlinked; any
      third state is refused as ``SIDECAR_MISMATCH`` unless ``--force`` says otherwise,
      because writing pre-edit bytes into a different file is what corrupts a model;
    * the restored bytes are assembled in a temp file beside the artifact, hashed, and
      only renamed over the artifact when that digest equals the sidecar's recorded
      pre-edit digest. A sidecar with one flipped byte can therefore never reach the
      artifact: the refusal names both digests, the artifact keeps its bytes and the
      sidecar is kept for the retry. This also means an interrupted revert (``ENOSPC``,
      ``EFBIG``, a full disk) leaves the artifact untouched rather than half-reverted,
      and the same command finishes the job when there is room;
    * the sidecar is consumed only on a proven byte-exact restore. ``--keep-sidecar``
      keeps it anyway, ``--dry-run`` performs the whole restore and verification on a
      temp file and deletes it, so the sidecar, the artifact and the reported digest are
      all still available afterwards;
    * the rename gives the revert the same inode semantics the apply direction already
      had, so a process holding the old inode (llama-server's ``mmap``, an eval in
      flight) keeps serving one consistent file instead of a mixed one.

    ``force`` bypasses only the artifact-state precondition, never the result check: a
    forced restore still has to reproduce the recorded pre-edit digest to land.
    """
    from . import integrity
    from .errors import SidecarRefused
    from .locks import sidecar_lock
    from .nextsteps import cli_line

    path, sidecar = Path(path), Path(sidecar)
    if not path.is_file():
        raise ValueError(f'{path} does not exist')
    # The artifact and this command are handed to the sidecar scan so a missing sidecar
    # can name the restore that would work (or the listing that shows there is none)
    # instead of leaving the reader with the two spellings a writer may have used.
    facts = integrity.scan_sidecar(sidecar, artifact=path, command='gguf-revert')
    expect = facts.get('pristine_sha256')
    lock = sidecar_lock(sidecar, timeout=lock_timeout).acquire()
    try:
        current = _sha256(path)
        state = integrity.classify(current, facts)
        checks = [{'name': 'sidecar_readable', 'ok': True,
                   'detail': f'{facts["format"]}, {facts["entries"]} region(s), '
                             f'{facts["bytes"]} bytes'},
                  {'name': 'sidecar_complete', 'ok': bool(facts['complete']),
                   'detail': (None if facts['complete'] else
                              f'the writer did not finish this sidecar ({facts["torn"]}); '
                              f'the restore is still proven against the recorded pre-edit '
                              f'digest')},
                  {'name': 'artifact_matches_recorded_state', 'ok': state != 'unknown',
                   'detail': f'artifact {current[:16]}, state {state}'}]
        size = path.stat().st_size
        reader_impact = {
            'atomic_replace': True,
            'open_readers_see': 'the PRE-revert inode, permanently',
            'bytes_not_reread': int(size),
            'reopen_required': True,
            'detail': (f'the restore lands by rename, so any process that already holds this '
                       f'artifact open — a served model mmap-ed into a server, an eval with a '
                       f'file handle, a concurrent reader — keeps reading the bytes it mapped: '
                       f'none of its {int(size)} bytes will ever be re-read from the restored '
                       f'file, and its view stays STALE for as long as it lives. That is the '
                       f'trade the atomic replace makes: the bytes on disk are always one '
                       f'consistent file, never a mix of pre-edit and restored pages, but an '
                       f'open handle must be REOPENED (or the server restarted) to see the '
                       f'revert')}
        base = {'schema': 'jdewitt-revert-v1', 'command': 'gguf-revert',
                'artifact': str(path), 'sidecar': str(sidecar),
                'format': facts['format'], 'truncated_to': facts['truncate_to'],
                'complete': bool(facts['complete']),
                'artifact_sha256_before': current,
                'patched_sha256': facts.get('patched_sha256'),
                'original_sha256': expect, 'artifact_state': state,
                'already_reverted': False,
                'forced': bool(force), 'dry_run': bool(dry_run),
                'reader_impact': reader_impact,
                'checks': checks, 'notes': [], 'risks': [], 'next': []}
        if facts.get('previous_sidecar'):
            base['previous_sidecar'] = facts['previous_sidecar']
        if state == 'pre_patch':
            # Nothing to undo: the artifact is already the bytes the sidecar protects.
            # Consuming the sidecar here is what made an interrupted revert unrepeatable.
            base.update({'tiles_restored': 0, 'restored_sha256': current,
                         'byte_exact': True, 'already_reverted': True, 'ok': True,
                         'sidecar_consumed': False, 'sidecar_kept': True,
                         'atomic_replace': False, 'bytes_copied': 0})
            base['notes'].append(
                f'{path.name} already hashes to the pre-edit digest this sidecar records '
                f'({expect[:16] if expect else current[:16]}), so there is nothing to '
                f'restore and nothing was written')
            base['next'] = [f'rm {sidecar}   # the sidecar has served its purpose']
            return base
        if state == 'unknown' and not force:
            raise SidecarRefused(
                'SIDECAR_MISMATCH', integrity.describe_state(path, current, facts),
                next_command=cli_line('gguf-revert', path, sidecar, '--force'))
        if state == 'unknown':
            base['risks'].append({
                'code': 'SIDECAR_MISMATCH', 'severity': 'high',
                'detail': f'--force restored over an artifact that matches neither digest the '
                          f'sidecar records ({current[:16]}); the restored bytes were still '
                          f'required to reproduce the pre-edit digest before they landed'})
        if expect is None:
            base['risks'].append({
                'code': 'REVERT_NOT_EXACT', 'severity': 'high',
                'detail': 'this sidecar records no pre-edit digest (a legacy tile list), so '
                          'byte-exactness cannot be proven; the sidecar is kept and '
                          '`verify --pristine <sidecar> --edited <artifact>` is the check '
                          'that can still speak'})
        report = integrity.restore(path, sidecar, facts, expect_sha256=expect,
                                   keep_sidecar=keep_sidecar or dry_run, atomic=True,
                                   land=not dry_run)
        reached = report['restored_sha256']
        byte_exact = None if expect is None else reached == expect
        checks.append({'name': 'restored_matches_pre_edit_digest',
                       'ok': (None if byte_exact is None else bool(byte_exact)),
                       'detail': f'restored {reached[:16]}'
                                 + (f' vs recorded pre-edit {expect[:16]}' if expect else '')})
        base.update({'tiles_restored': report['regions_restored'],
                     'restored_sha256': reached, 'byte_exact': byte_exact,
                     'ok': bool(byte_exact) if byte_exact is not None else True,
                     'sidecar_consumed': report['sidecar_consumed'],
                     'sidecar_kept': report['sidecar_kept'],
                     'atomic_replace': report['atomic'], 'bytes_copied': report['bytes_copied']})
        experts = facts.get('experts') or {}
        if experts:
            # A record with no ``scope`` was written before router / shared edits existed
            # and is an expert record.
            by_scope = {'expert': {}, 'router': {}, 'shared-expert': {}}
            for name, record in experts.items():
                scope = record.get('scope', 'expert') if isinstance(record, dict) else 'expert'
                by_scope.setdefault(scope, {})[name] = record
            for scope, key in (('expert', 'expert_edit'), ('router', 'router_edit'),
                               ('shared-expert', 'shared_expert_edit')):
                if by_scope.get(scope):
                    base[key] = by_scope[scope]
        base['notes'].append(
            f'restored by rename: a reader that had {path.name} open across this revert '
            f'(a server holding an mmap of it, an eval with a handle, any concurrent '
            f'process) sees the PRE-revert bytes, permanently stale, and must reopen the '
            f'file to see the {int(size)} restored bytes')
        if dry_run:
            base['ok'] = bool(byte_exact) if byte_exact is not None else True
            base['notes'].append(
                'dry run: the restored file was assembled and verified in a temp file and '
                'then deleted. The artifact and the sidecar are exactly as they were; '
                're-run without --dry-run to land the restore')
        if report['sidecar_kept']:
            base['next'] = [f'python -m jdewitt.cli gguf-revert {path} {sidecar} --dry-run']
        else:
            base['next'] = []
        if facts.get('previous_sidecar'):
            base['next'] = list(base['next']) + [
                f'python -m jdewitt.cli gguf-revert {path} {facts["previous_sidecar"]}   '
                f'# the sidecar of the earlier edit, if you want the bytes before both']
        return base
    finally:
        lock.release()


def _revert_log(path, sidecar):
    """Compatibility shim: the log half of ``revert_inplace`` under its old private name."""
    return revert_inplace(path, sidecar)


def dequantize_tensor(path, name, tile_blocks=1 << 22, reader=None, dequant_cache=None):
    """Dequantize one tensor to float32 in torch [out, in] order, bounded RAM.

    Despite the tensor metadata being (in, out) — GGUFReader.shape on qwen3-4b
    blk.9.attn_output is (4096, 2560) and this returns (2560, 4096) — the returned
    array is the torch layout. Anyone recovering a direction from a weight delta
    has to take its columns, not its rows; a previous version of this docstring
    said gguf dimension order and cost a debugging session.

    ``reader`` may be a prebuilt GGUFReader on the same file to skip header
    re-parsing when many tensors of one gguf are read (served_deltas).

    ``dequant_cache`` (a ``DequantBases``) serves the whole base from a saved
    memmap, so a second pass over the same bytes unpacks nothing.
    """
    path = Path(path)
    if reader is None:
        from gguf import GGUFReader
        reader = GGUFReader(str(path))
    tensor, dtype, bs, els, n, quantize, dequantize, offset, n_bytes, shape = _tensor_info(reader, name)
    if dequant_cache is not None:
        with open(path, 'rb') as f:
            f.seek(offset)
            raw = f.read(n_bytes)
        if len(raw) != n_bytes:
            raise ValueError(f'{name}: short read at byte {offset} (truncated artifact?)')
        values, _hit = dequant_cache.base(raw, name, dtype, n, shape, dequantize)
        return np.asarray(values, dtype=np.float32).reshape(shape)
    out = np.empty(n, dtype=np.float32)
    with open(path, 'rb') as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.MAP_SHARED)
        try:
            nb = n // els
            for start in range(0, nb, tile_blocks):
                tile = min(tile_blocks, nb - start)
                byte0, byte1 = start * bs, (start + tile) * bs
                raw = np.frombuffer(bytes(mm[offset + byte0:offset + byte1]), dtype=np.uint8)
                out[start * els:(start + tile) * els] = dequantize(raw, tile * els).reshape(-1)
        finally:
            mm.close()
    return out.reshape(shape)


# --- GGUF v3 metadata editing -------------------------------------------------
# Header layout: magic GGUF, u32 version, u64 n_tensors, u64 n_kv, then n_kv
# (key, type, value) entries, then n_tensors tensor-info records, padding to
# general.alignment (default 32), then one contiguous tensor-data blob.
# Tensor offsets inside the blob are relative to the data base; re-aligning
# after a header size change keeps every tensor's alignment, so the blob can
# be copied verbatim and every info offset shifted by the same amount.
_SCALARS = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?'}
_TYPE_STRING, _TYPE_ARRAY = 8, 9


def _u64(buf):
    return int.from_bytes(buf.read(8), 'little')


class _LimitedBuffer:
    """Read wrapper that refuses any declared length beyond what the file
    actually holds, so a hostile length field fails fast instead of asking
    for gigabytes or looping on short reads."""

    def __init__(self, buf, file_size):
        self.buf = buf
        self.file_size = file_size

    def read(self, n):
        remaining = self.file_size - self.buf.tell()
        if n < 0 or n > remaining:
            raise ValueError(f'declared GGUF read of {n} bytes exceeds the '
                             f'{remaining} bytes remaining in the file')
        data = self.buf.read(n)
        if len(data) < n:
            raise ValueError('GGUF file ended early')
        return data

    def tell(self):
        return self.buf.tell()


def _read_key(buf):
    return buf.read(_u64(buf))


def _skip_value(buf, tag):
    """Read the full raw bytes of one value of the given type tag."""
    if tag in _SCALARS:
        return buf.read(struct.calcsize(_SCALARS[tag]))
    if tag == _TYPE_STRING:
        return _pack_u64(buf)
    if tag == _TYPE_ARRAY:
        elem = struct.unpack('<I', buf.read(4))[0]
        count = _u64(buf)
        head = struct.pack('<I', elem) + struct.pack('<Q', count)
        if elem in _SCALARS:
            return head + buf.read(count * struct.calcsize(_SCALARS[elem]))
        parts = []
        for _ in range(count):
            parts.append(_skip_value(buf, elem))
        return head + b''.join(parts)
    raise ValueError(f'unsupported GGUF type tag {tag} in metadata')


def _pack_u64(buf):
    length = int.from_bytes(buf.read(8), 'little')
    return struct.pack('<Q', length) + buf.read(length)


def parse_gguf_header(path):
    """Parse everything up to the tensor-data base; data is never read.

    Every declared count and length is bounded against the real file size: a
    hostile header fails fast with a precise message instead of allocating or
    looping. Legitimate large entries (multi-MB vocab arrays) pass.
    """
    import io
    path = Path(path)
    file_size = path.stat().st_size
    with open(path, 'rb') as f:
        magic = f.read(4)
        if magic != b'GGUF':
            raise ValueError(f'{path} is not a GGUF file')
        version = struct.unpack('<I', f.read(4))[0]
        if version < 3:
            raise ValueError(f'GGUF v{version} metadata editing supports v3+')
        n_tensors = _u64(io.BytesIO(f.read(8)))
        n_kv = _u64(io.BytesIO(f.read(8)))
        if n_kv > file_size:
            raise ValueError(f'declared {n_kv} metadata entries exceed the {file_size}-byte file')
        if n_tensors > file_size // 24:
            raise ValueError(f'declared {n_tensors} tensors exceed the {file_size}-byte file')
        buf = _LimitedBuffer(io.BufferedReader(f), file_size)
        entries = []
        for _ in range(n_kv):
            key = _read_key(buf)
            tag = struct.unpack('<I', buf.read(4))[0]
            raw = _skip_value(buf, tag)
            entries.append((key, tag, raw))
        infos = []
        for _ in range(n_tensors):
            start = buf.tell()
            name = _read_key(buf)
            body = buf.tell()
            n_dims = struct.unpack('<I', buf.read(4))[0]
            if n_dims > 64:
                raise ValueError(f'tensor {name!r} declares {n_dims} dimensions (>64)')
            dims = buf.read(8 * n_dims)
            dtype = struct.unpack('<I', buf.read(4))[0]
            offset = struct.unpack('<Q', buf.read(8))[0]
            infos.append({'name': name, 'start': start, 'body': body,
                          'dims': dims, 'dtype': dtype, 'offset': offset, 'n_dims': n_dims})
        header_end = buf.tell()
    alignment = 32
    for key, tag, raw in entries:
        if key == b'general.alignment' and tag in _SCALARS:
            alignment = int(np.frombuffer(raw, dtype=_SCALARS[tag]).ravel()[0]) or 32
    data_base = (header_end + alignment - 1) // alignment * alignment
    return {'version': version, 'n_tensors': n_tensors, 'entries': entries, 'infos': infos,
            'header_end': header_end, 'data_base': data_base, 'alignment': alignment}


def _infer_type(value):
    if isinstance(value, bool):
        return 7, struct.pack('<?', value)
    if isinstance(value, str):
        return _TYPE_STRING, struct.pack('<Q', len(value.encode())) + value.encode()
    if isinstance(value, int):
        if 0 <= value < 2 ** 32:
            return 4, struct.pack('<I', value)
        if -(2 ** 31) <= value < 2 ** 63:
            return 5, struct.pack('<q', value)
        raise ValueError('integer too large for GGUF metadata (u32 or i64)')
    if isinstance(value, float):
        return 6, struct.pack('<f', value)
    if isinstance(value, list) and value:
        kinds = {type(v) for v in value}
        if all(isinstance(v, bool) for v in value):
            elem, packer = 7, '?'
        elif kinds == {str}:
            head = b''.join(struct.pack('<Q', len(v.encode())) + v.encode() for v in value)
            return _TYPE_ARRAY, struct.pack('<I', _TYPE_STRING) + struct.pack('<Q', len(value)) + head
        elif kinds == {int}:
            # Element type and packer must agree: ggml type 5 is INT32 (4 bytes per element),
            # not 'q'. Writing 'q' under tag 5 produced a header every reader mis-parses
            # (measured: a two-element array made gguf_header.validate read the NEXT key's
            # length out of the array body and refuse the file as corrupt). A GLP container
            # carries glp.layer_ids_zero_based, which is exactly such an array.
            if all(0 <= v < 2 ** 32 for v in value):
                elem, packer = 4, 'I'      # UINT32
            else:
                elem, packer = 11, 'q'     # INT64
        elif kinds == {float} or kinds <= {int, float}:
            elem, packer = 6, 'f'
        else:
            raise ValueError(f'unsupported array element kinds: {kinds}')
        body = b''.join(struct.pack(packer, v) for v in value)
        return _TYPE_ARRAY, struct.pack('<I', elem) + struct.pack('<Q', len(value)) + body
    if isinstance(value, list):
        raise ValueError('empty arrays need an explicit element type; not supported')
    raise ValueError(f'unsupported metadata value type {type(value)}')


def _match_type(existing_tag, existing_raw, value):
    """Serialize value with the existing key's type so unchanged keys keep their layout."""
    if existing_tag in _SCALARS:
        fmt = _SCALARS[existing_tag]
        try:
            packed = struct.pack(fmt, value)
        except (struct.error, TypeError) as e:
            raise ValueError(f'cannot store {value!r} in existing type tag {existing_tag}: {e}')
        return existing_tag, packed
    if existing_tag == _TYPE_STRING:
        if not isinstance(value, str):
            raise ValueError('existing key is a string; provide a JSON string')
        return existing_tag, struct.pack('<Q', len(value.encode())) + value.encode()
    if existing_tag == _TYPE_ARRAY:
        elem = struct.unpack('<I', existing_raw[:4])[0]
        count = int.from_bytes(existing_raw[4:12], 'little')
        if elem == _TYPE_STRING:
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError('existing key is a string array; provide a JSON list of strings')
            head = b''.join(struct.pack('<Q', len(v.encode())) + v.encode() for v in value)
            return _TYPE_ARRAY, struct.pack('<I', _TYPE_STRING) + struct.pack('<Q', len(value)) + head
        if elem in _SCALARS and isinstance(value, list):
            fmt = _SCALARS[elem]
            try:
                body = b''.join(struct.pack(fmt, v) for v in value)
            except (struct.error, TypeError) as e:
                raise ValueError(f'cannot store array in existing element type tag {elem}: {e}')
            return _TYPE_ARRAY, struct.pack('<I', elem) + struct.pack('<Q', len(value)) + body
        raise ValueError(f'array element type tag {elem} ({count} elements) is not editable here')
    raise ValueError(f'existing type tag {existing_tag} is not editable')


def edit_metadata(path, out_path, sets, unsets):
    """Edit GGUF string/scalar/array metadata, writing out_path. Tensor data is never interpreted.

    ``sets`` maps key to a Python value (JSON-parsed by the CLI); unsets remove
    keys. Entries not named are copied byte-for-byte. When the new header no
    longer fits the old data-base alignment slot, the tensor data blob is
    copied verbatim at a new aligned base and every tensor offset is shifted
    by the identical amount.
    """
    path, out_path = Path(path), Path(out_path)
    if not path.is_file():
        raise ValueError(f'{path} does not exist')
    if path.resolve() == out_path.resolve():
        raise ValueError('out_path must differ from in_path')
    parsed = parse_gguf_header(path)
    entries = list(parsed['entries'])
    index = {key: position for position, (key, _tag, _raw) in enumerate(entries)}
    changed = []
    for key in unsets:
        kb = key.encode()
        if kb not in index:
            raise ValueError(f'key {key!r} is not present; refusing a no-op unset')
        entries.pop(index[kb])
        index = {k: p for p, (k, _t, _r) in enumerate(entries)}
        changed.append({'key': key, 'action': 'unset'})
    for key, value in sets.items():
        kb = key.encode()
        if kb in index:
            position = index[kb]
            _key, old_tag, old_raw = entries[position]
            tag, raw = _match_type(old_tag, old_raw, value)
            entries[position] = (kb, tag, raw)
            changed.append({'key': key, 'action': 'set', 'replaced_type_tag': old_tag})
        else:
            tag, raw = _infer_type(value)
            entries.append((kb, tag, raw))
            changed.append({'key': key, 'action': 'set', 'replaced_type_tag': None})
    header = b'GGUF' + struct.pack('<I', parsed['version']) + \
        struct.pack('<Q', parsed['n_tensors']) + struct.pack('<Q', len(entries))
    for key, tag, raw in entries:
        header += struct.pack('<Q', len(key)) + key + struct.pack('<I', tag) + raw
    alignment = parsed['alignment']
    info_bodies = [(info['name'], info['n_dims'], info['dims'], info['dtype'], info['offset'])
                   for info in parsed['infos']]
    header_before = parsed['data_base']
    # Info sizes depend only on name length and n_dims, already captured per record.
    infos_size = sum(8 + len(name) + 4 + 8 * n_dims + 4 + 8 for name, n_dims, *_ in info_bodies)
    new_data_base = (len(header) + infos_size + alignment - 1) // alignment * alignment
    shift = new_data_base - parsed['data_base']
    if out_path.exists():
        raise ValueError(f'{out_path} already exists')
    rebuilt = bytearray(header)
    for name, n_dims, dims, dtype, offset in info_bodies:
        # GGUF tensor offsets are relative to the data base; the blob is copied
        # intact, so relative offsets are verbatim regardless of where the base moves.
        rebuilt += struct.pack('<Q', len(name)) + name + struct.pack('<I', n_dims) + dims + \
            struct.pack('<I', dtype) + struct.pack('<Q', offset)
    rebuilt += b'\x00' * (new_data_base - len(rebuilt))
    if shift == 0:
        shutil.copyfile(path, out_path)
        with open(out_path, 'r+b') as f:
            f.seek(0)
            f.write(rebuilt)
    else:
        remaining = path.stat().st_size - parsed['data_base']
        with open(out_path, 'wb') as g:
            g.write(rebuilt)
            with open(path, 'rb') as f:
                f.seek(parsed['data_base'])
                left = remaining
                while left > 0:
                    chunk = f.read(min(left, 1 << 26))
                    if not chunk:
                        raise ValueError(f'{path}: tensor data ended early')
                    g.write(chunk)
                    left -= len(chunk)
    return {'input': str(path), 'output': str(out_path), 'changes': changed,
            'header_bytes_before': header_before, 'data_base_after': new_data_base,
            'data_base_shift': shift,
            'tensor_data_bytes_verbatim': True,
            'note': 'Unedited metadata entries copied byte-for-byte; the tensor data blob is copied intact and its relative offsets are never touched.'}


def projection_delta(weight, directions, strength, side='output', row_normalization='none'):
    """numpy mirror of AblatedLinear's merge algebra: delta W from orthonormal directions.

    ``side='output'``: dW = -(s * n) * d.T @ (d @ W) (remove what the module writes).
    ``side='input'``:  dW = -s * (W @ d.T) @ d      (remove what the module reads),
    with ``row_normalization='full'`` restoring per-row norms of the edited result.
    """
    d = np.asarray(directions, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    if d.ndim != 2 or not np.isfinite(d).all() or strength < 0:
        raise ValueError('directions must be a finite 2D float matrix and strength >= 0')
    if not np.allclose(d @ d.T, np.eye(d.shape[0], dtype=np.float32), atol=1e-4):
        raise ValueError('directions must be orthonormal')
    if row_normalization not in {'none', 'pre', 'full'}:
        raise ValueError('unknown row normalization')
    if side == 'output':
        if d.shape[1] != w.shape[0]:
            raise ValueError(f'output-side direction width {d.shape[1]} != out_features {w.shape[0]}')
        norms = np.linalg.norm(w, axis=1, keepdims=True)
        base = w / np.maximum(norms, 1e-12) if row_normalization != 'none' else w
        a = d @ base
        b = -strength * d.T
        if row_normalization != 'none':
            b = norms * b
        delta = b @ a
    elif side == 'input':
        if d.shape[1] != w.shape[1]:
            raise ValueError(f'input-side direction width {d.shape[1]} != in_features {w.shape[1]}')
        delta = -strength * (w @ d.T) @ d
    else:
        raise ValueError('unknown side')
    if row_normalization == 'full':
        changed = w + delta
        old = np.linalg.norm(w, axis=1, keepdims=True)
        new = np.linalg.norm(changed, axis=1, keepdims=True)
        ratio = np.where(new > 1e-12, old / np.maximum(new, 1e-12), 1.0)
        delta = delta * ratio - w + w * ratio
    return delta.astype(np.float32)


# --- minimal GGUF v3 writer ---------------------------------------------------
# Tensor dtype ids match the pinned gguf.constants.GGMLQuantizationType enum:
# F32=0, F16=1, BF16=30. Dims are GGUF order (innermost first).

FLOAT_DTYPE_IDS = {'f32': 0, 'f16': 1, 'bf16': 30}


def write_gguf(path, metadata, tensors):
    """Write a GGUF v3 file: ``metadata`` is {key: python value} (serialized by
    _infer_type, so gguf-inspect/gguf-meta read it back), ``tensors`` is a list
    of (name, dims, dtype_id, raw_bytes).

    The layout is the one llama.cpp's reader enforces: ``general.alignment``
    (default 32) pads the data base and EVERY tensor blob, and each info record
    stores its offset relative to the data base. ggml/src/gguf.cpp checks
    ``info.offset == GGML_PAD(cumulative, alignment)`` and aborts the whole file
    otherwise (``tensor '<name>' has offset 1200, expected 1216``). Laying the
    blobs back to back, as this writer used to, produces a file gguf-py reads
    happily and llama.cpp refuses; the alignment KV is written into the header
    unless the caller supplied one, so the file states the rule it was built
    with instead of relying on the reader's default.
    """
    path = Path(path)
    if path.exists():
        raise ValueError(f'{path} already exists')
    alignment = metadata.get('general.alignment', 32)
    if isinstance(alignment, bool) or not isinstance(alignment, int) \
            or alignment < 1 or alignment & (alignment - 1):
        raise ValueError(f'general.alignment must be a positive power of 2, got {alignment!r}')
    entries = []
    for key, value in metadata.items():
        tag, raw = _infer_type(value)
        entries.append((key.encode(), tag, raw))
    if 'general.alignment' not in metadata:
        # _infer_type maps a small non-negative int to u32, the type llama.cpp
        # reads with gguf_get_val_u32 (an int32 tag would trip its type assert).
        tag, raw = _infer_type(int(alignment))
        entries.append((b'general.alignment', tag, raw))
    header = b'GGUF' + struct.pack('<I', 3) + \
        struct.pack('<Q', len(tensors)) + struct.pack('<Q', len(entries))
    for key, tag, raw in entries:
        header += struct.pack('<Q', len(key)) + key + struct.pack('<I', tag) + raw
    infos_size = sum(8 + len(name.encode()) + 4 + 8 * len(dims) + 4 + 8 for name, dims, _t, _b in tensors)
    data_base = (len(header) + infos_size + alignment - 1) // alignment * alignment
    rebuilt = bytearray(header)
    offset = 0
    for name, dims, _dtype_id, raw in tensors:
        nb = name.encode()
        rebuilt += struct.pack('<Q', len(nb)) + nb + struct.pack('<I', len(dims)) + \
            b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<I', _dtype_id) + struct.pack('<Q', offset)
        offset = (offset + len(raw) + alignment - 1) // alignment * alignment
    rebuilt += b'\x00' * (data_base - len(rebuilt))
    with open(path, 'wb') as f:
        f.write(rebuilt)
        for _name, _dims, _dtype_id, raw in tensors:
            f.write(raw)
            pad = (-len(raw)) % alignment
            if pad:
                f.write(b'\x00' * pad)
    return {'output': str(path), 'metadata_entries': len(entries), 'tensors': len(tensors),
            'data_base': data_base, 'alignment': int(alignment), 'file_size': path.stat().st_size}
