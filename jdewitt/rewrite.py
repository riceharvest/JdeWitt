# SPDX-License-Identifier: AGPL-3.0-or-later
"""Targeted re-encode: remove a direction from YOUR quantized artifact.

The point of this module is the user's own file. A rank-1 removal computed in fp32 and
patched into a Q4_K tile is below the 4-bit grid — ``ggufio.preview_edit`` measures cos
~0.45 between the intended projection and what the tile can store — so a plain byte
patch on a 4-bit artifact ships a partly random edit. Raising the strength until it
survives costs tens of nats of perplexity. What actually works is minimum surgery:

  * every tensor the edit does NOT touch is copied BYTE FOR BYTE, so the user's
    quantization, their imatrix calibration and every offset-adjacent choice survive,
  * the tensors the edit DOES touch are re-encoded at a type that can hold it
    (Q6_K/Q8_0 by default), inside the same file, so nobody has to re-quantize a whole
    model or own a 16-bit copy,
  * the delivered change is measured (``ggufio.compare_edit``) against the pristine
    source, so "what ships" is a number rather than an assumption.

Byte-identity of untouched tensors is verified by re-reading both files, not asserted.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

SCALAR_ADDERS = {
    'BOOL': 'add_bool', 'STRING': 'add_string',
    'UINT8': 'add_uint8', 'INT8': 'add_int8',
    'UINT16': 'add_uint16', 'INT16': 'add_int16',
    'UINT32': 'add_uint32', 'INT32': 'add_int32',
    'UINT64': 'add_uint64', 'INT64': 'add_int64',
    'FLOAT32': 'add_float32', 'FLOAT64': 'add_float64',
}


REPAIR_MODES = ('none', 'renorm', 'norms')


def _is_residual_norm(name):
    """blk.N.attn_norm / ffn_norm / post_* weights; the per-head q/k norms are not residual-stream."""
    leaf = name.split('.', 2)[2]
    return leaf.endswith('_norm.weight') and not leaf.startswith(('attn_q_norm', 'attn_k_norm'))


def _copy_metadata(reader, writer, skip=('general.architecture',)):
    """Copy every kv pair verbatim through the typed writer API."""
    from gguf import GGUFValueType

    copied = []
    for key, field in reader.fields.items():
        if key in skip or key.startswith('GGUF.'):
            continue
        types = list(field.types)
        value = field.contents()
        if types[0] == GGUFValueType.ARRAY.value:
            # This gguf-py's add_array takes (key, values) and infers the element
            # type; numpy scalars must become python ones or the inference fails.
            elements = [item.item() if hasattr(item, 'item') else item for item in value]
            writer.add_array(key, elements)
        else:
            name = GGUFValueType(types[0]).name
            getattr(writer, SCALAR_ADDERS[name])(key, value)
        copied.append(key)
    return copied


def _raw_slice(path, offset, n_bytes):
    with open(path, 'rb') as handle:
        handle.seek(offset)
        return np.frombuffer(handle.read(n_bytes), dtype=np.uint8)


def _add_packed(writer, name, raw, ggml_shape, qtype):
    """Add an already-quantized tensor.

    gguf-py's writer takes the PACKED shape when ``raw_dtype`` is given and converts
    it back with ``quant_shape_from_byte_shape``, which requires the last dimension to
    be a whole number of blocks. A flat byte array and the logical shape therefore
    both fail the check; the packed (rows, bytes_per_row) shape is what it wants.
    """
    rows = int(ggml_shape[0])
    if rows <= 0 or raw.size % rows:
        raise ValueError(f'{name}: {raw.size} packed bytes do not split into {rows} rows')
    bytes_per_row = raw.size // rows
    writer.add_tensor(name, np.asarray(raw, dtype=np.uint8).reshape(rows, bytes_per_row),
                      raw_shape=(rows, bytes_per_row), raw_dtype=qtype)


def axis_fingerprint(edits, names=None):
    """Digest of the axis -> tensor map: what anyone can recompute from the two files.

    ``edits`` is the same map ``rewrite_with_edits`` takes. Entries carrying a
    (axis, space) tuple hash the axis rows; entries carrying an explicit float32
    delta hash the delta itself, tagged so the two forms cannot collide. Only
    entries in ``names`` (the tensors the writer actually re-encoded) are hashed,
    so the digest describes the edit as it landed rather than the request.
    """
    import hashlib

    digest = hashlib.sha256()
    layer_norms = {}
    for name in sorted(names if names is not None else edits):
        entry = edits[name]
        if not isinstance(entry, tuple):
            # An explicit delta is the edit: hash the rounded matrix so two runs that
            # ship different deltas cannot carry the same fingerprint, and a reduced
            # (rank-k) transplant is distinguishable from the full one.
            delta = np.asarray(entry, dtype=np.float32)
            delta = delta.reshape(1, -1) if delta.ndim == 1 else delta
            digest.update(name.encode())
            digest.update(b'delta')
            digest.update(np.round(delta, 6).tobytes())
            layer = int(name.split('.')[1])
            layer_norms[layer] = round(float(np.linalg.norm(delta)), 4)
            continue
        axis = np.asarray(entry[0], dtype=np.float32)
        axis = axis.reshape(1, -1) if axis.ndim == 1 else axis
        digest.update(name.encode())
        digest.update(b'axis')
        digest.update(np.round(axis, 6).tobytes())
        layer = int(name.split('.')[1])
        layer_norms[layer] = round(float(np.linalg.norm(axis, axis=1).sum()), 4)
    return {'edit_sha256': digest.hexdigest()[:32],
            'layers': sorted(layer_norms), 'axis_norm_by_layer': layer_norms}


def fingerprint_block(edits, matrices, *, untouched, scale, scales, axis_space,
                      edit_type, per_tensor_types, repair_block):
    """The ``jdewitt.fingerprint`` document both writers carry.

    Grafted from branch ``ab/t_...`` at a73304b, where both writers called this one
    builder so their outputs could be byte-identical (the card id is elided: the
    Space's staging sanitisation refuses that shape). Here it is the sharded writer's
    copy of the same
    block: ``rewrite_with_edits`` still assembles its own inline (master's newer
    ``encode_edited_tensor`` write path was not refactored to call this), so the two
    are kept field-for-field identical by construction rather than by refactor. Any
    change to one belongs in the other.
    """
    fingerprint = {**axis_fingerprint(edits, matrices),
                   'edited': len(matrices),
                   'untouched': int(untouched),
                   'scale': scale, 'axis_space': axis_space,
                   'edit_type': edit_type,
                   'edit_type_per_tensor': per_tensor_types,
                   'repair': repair_block}
    if scales:
        fingerprint['scale_per_tensor'] = {name: scales.get(name, scale)
                                           for name in sorted(matrices)}
    return fingerprint

def rewrite_with_edits(src, out, edits, *, scale=1.0, scales=None, axis_space='output',
                       edit_type='q6_k', renormalize=False, verify_untouched=True,
                       repair='none', norm_clamp=(0.9, 1.1), claims=None, modes=None,
                       rounding=None, allow_inversion=False,
                       device=None):
    """Write `out`: the user's artifact, with the edited tensors re-encoded.

    ``edits`` maps a tensor name to ``(axis, space)`` (a fitted direction) or to an
    explicit float32 delta. Tensors in that map are re-encoded at ``edit_type``;
    everything else is copied byte for byte, metadata included.

    ``scales`` overrides ``scale`` per tensor name. A bank entry (§5.1) carries a
    strength per projection kind — attention output and FFN down are not the same
    edit — and flattening those to one number would silently over-apply one kind
    and weaken the other, so the per-tensor values are applied where they belong
    and recorded in the fingerprint.

    ``repair`` runs after the edit and before encoding: 'none' (default) changes
    nothing, 'renorm' rescales every edited row back to its pre-edit L2 norm, 'norms'
    does that and also rescales the F32 residual-stream norm weights of the edited
    layers by the median row-norm ratio of those layers, clamped to ``norm_clamp``.

    ``modes`` (a :class:`jdewitt.projections.ProjectionModes`) adds the norm-preserving,
    null-space and winsorized options to the projection. It is OFF by default: with
    ``modes`` None or all-off, the delta is ``ggufio.axis_delta`` and the bytes are the
    same bytes this writer always produced. 1-D tensors (a sibling bias) always take the
    plain projection, and the report says so per tensor.

    ``rounding`` (a :class:`jdewitt.rounding.RoundingPolicy`) re-encodes each edited tensor
    with error diffusion on the codec's own scale/min bytes instead of nearest rounding.
    It is OFF by default (None): without it every byte this writer emits is unchanged.
    Each edited row of the report then carries a ``rounding`` block (plain vs diffused
    statistics, grid source, deviation guard) and a guard refusal (``ROUND_DEVIATION``)
    is raised before ``out`` exists. A type with no uniform grid (F16, BF16, F32, Q2_K,
    Q3_K, IQ*) keeps the ordinary encode and says ``applied: false``.

    ``device='cuda'`` runs only the CODEC on the GPU: the decode of the source
    tensor and the encode of the edited one go through ``quants_cuda``, whose bytes
    are the numpy codec's bytes (``verification/space/cuda-codec.json``). The edit
    arithmetic stays numpy on purpose — it is what the bank's delivered numbers were
    measured with, and a BLAS-vs-cuBLAS summation order would move the last bits and
    with them the stored bytes.
    """


    from .ggufwrite import parse_container, tensor_nbytes, write_container
    from .gguf_types import canonical_type
    from .ggufio import axis_delta, decode_values
    from .quants import CODECS as QUANT_CODECS

    src, out = Path(src), Path(out)
    per_tensor_scale = {} if scales is None else {str(k): float(v) for k, v in scales.items()}
    # The sign of the edit, computed from the same axes and coefficients the writer uses.
    # A record that carries `scale: 4.0` alone cannot be told from a removal; this can.
    from .ggufio import along_axis_factor
    _factors = [along_axis_factor(per_tensor_scale.get(str(name), scale), axis)
                for name, edit in edits.items()
                if isinstance(edit, tuple) and (axis := edit[0]) is not None]
    factor_for_fingerprint = round(min(_factors), 6) if _factors else None
    if not src.is_file():
        raise ValueError(f'{src} does not exist')
    if src.resolve() == out.resolve():
        raise ValueError('refusing to rewrite onto the input artifact')
    if repair not in REPAIR_MODES:
        raise ValueError(f'repair must be one of {", ".join(REPAIR_MODES)}, not {repair!r}')
    renormalize = renormalize or repair != 'none'
    preserve = str(edit_type).strip().lower() == 'preserve'
    target_name = None if preserve else canonical_type(edit_type)
    from .quants import CODECS as _WRITABLE

    if not preserve and target_name not in _WRITABLE:
        raise ValueError(f'cannot WRITE {target_name}: this build encodes {", ".join(sorted(_WRITABLE))}. '
                         f'The source artifact can be any type; only the re-encoded tensors '
                         f'have to be.')
    from .quants import type_id_for_name, type_name_for_id
    from .ggufio import sibling_bias_edits
    from .rounding import active as rounding_active, encode_tensor
    header = parse_container(src)
    header['source'] = str(src)
    # Bias-term projection: a residual-write layer with a bias carries the same
    # direction on the output side. When the artifact has `blk.N.X.bias` beside an
    # edited `blk.N.X.weight`, project that bias with the same axis and strength;
    # the bias keeps its own stored type (it is not requantized to the weight type).
    # The rule lives in one place (ggufio.sibling_bias_edits) so the copy path, the
    # in-place path and the rewrite path cannot drift apart; here the tensors come
    # from parse_container's header rather than a GGUFReader.
    edits = dict(edits)
    bias_names = set()
    by_name = {tensor['name']: tensor for tensor in header['tensors']}
    logical_shapes = {name: tuple(int(d) for d in tensor['dims'])[::-1]
                      for name, tensor in by_name.items()}
    for bias_name, bias_edit in sibling_bias_edits(logical_shapes, edits).items():
        edits[bias_name] = bias_edit
        bias_names.add(bias_name)
    started = time.monotonic()
    payloads, qtypes, edited_rows = {}, {}, []
    ratios_by_layer = {}
    with open(src, 'rb') as handle:
        for tensor in header['tensors']:
            name = tensor['name']
            if name not in edits:
                continue
            dtype = type_name_for_id(tensor['qtype'])
            keep_type = preserve or name in bias_names
            write_name = dtype if keep_type else target_name
            if keep_type and write_name not in _WRITABLE:
                raise ValueError(f'cannot PRESERVE the codec of {name}: {write_name} has no '
                                 f'encoder in this build (encodes {", ".join(sorted(_WRITABLE))}); '
                                 f'pass an explicit --edit-type instead of shipping a type nobody '
                                 f'measured')
            nbytes = tensor_nbytes(tensor['dims'], tensor['qtype'])
            handle.seek(header['data_base'] + tensor['offset'])
            raw = np.frombuffer(handle.read(nbytes), dtype=np.uint8)
            # ANY source quant is readable (decode_values falls back to gguf-py);
            # only the WRITTEN type has to be one of our encoders.
            values = decode_values(raw, dtype, device=device)
            logical = tuple(reversed(tensor['dims']))
            matrix = values.reshape(logical)
            edit = edits[name]
            mode_info = None
            if isinstance(edit, tuple):
                axis, space = edit
                if modes is not None and not modes.is_default() and matrix.ndim == 2:
                    # The mode path: norm preservation, the protected complement and the
                    # winsoriser run on THIS tensor's own dequantized values, so the delta
                    # the codec is asked to store is the delta the modes measured.
                    from .projections import project_with_modes

                    delta, mode_info = project_with_modes(
                        matrix, axis, per_tensor_scale.get(name, scale), space, modes,
                        name=name, allow_inversion=allow_inversion)
                else:
                    delta = axis_delta(axis, matrix, per_tensor_scale.get(name, scale), space,
                                       allow_inversion=allow_inversion)
                    if modes is not None and not modes.is_default():
                        mode_info = {'plain_projection': 'a 1-D tensor (a bias) has one axis, '
                                                         'so the subspace modes do not apply'}
            else:
                delta = np.asarray(edit, dtype=np.float32).reshape(logical)
                if modes is not None and not modes.is_default():
                    mode_info = {'skipped': 'an explicit delta already carries its arithmetic'}
            edited = matrix + delta
            row_scale = None
            if renormalize and matrix.ndim >= 2 and not (mode_info and mode_info.get('norm')):
                # `modes.norm_preserve` is the same claim made with a stated tolerance and
                # measured; applying `repair=renorm` on top would rescale twice and break
                # the very tolerance the mode just certified. The mode wins, and the
                # report says which one ran.
                before = np.linalg.norm(matrix, axis=1, keepdims=True)
                after = np.linalg.norm(edited, axis=1, keepdims=True)
                row_scale = before / np.maximum(after, 1e-12)
                edited = edited * row_scale
                ratios_by_layer.setdefault(int(name.split('.')[1]), []).append(row_scale.reshape(-1))
            _tb, new_block_els, quantize_fn, _dq = QUANT_CODECS[write_name]
            flat = np.ascontiguousarray(edited.reshape(-1), dtype=np.float32)
            padded = flat.size + (-flat.size) % new_block_els
            if padded != flat.size:
                flat = np.concatenate([flat, np.zeros(padded - flat.size, dtype=np.float32)])
            rounding_row = None
            if rounding_active(rounding):
                held = raw if write_name == dtype and padded == matrix.size else None
                base_padded = matrix.reshape(-1).astype(np.float32)
                if padded != base_padded.size:
                    base_padded = np.concatenate(
                        [base_padded, np.zeros(padded - base_padded.size, dtype=np.float32)])
                packed, rounding_row = encode_tensor(
                    write_name, flat, line=int(logical[-1]) if logical else padded,
                    policy=rounding, base=base_padded, base_raw=held, name=name)
            elif device and str(device) != 'cpu':
                from . import quants_cuda
                try:
                    packed = quants_cuda.encode_numpy(flat, write_name, device)
                except KeyError:
                    packed = np.asarray(quantize_fn(flat), dtype=np.uint8).reshape(-1)
            else:
                packed = np.asarray(quantize_fn(flat), dtype=np.uint8).reshape(-1)
            payloads[name] = packed
            qtypes[name] = type_id_for_name(write_name)
            row = {'name': name, 'from_dtype': dtype, 'to_dtype': write_name,
                   'bytes_before': int(nbytes), 'bytes_after': int(packed.size)}
            if mode_info is not None:
                row['projection_modes'] = mode_info
            if rounding_row is not None:
                row['rounding'] = rounding_row
            edited_rows.append(row)
            if repair != 'none' and row_scale is not None:
                edited_rows[-1]['row_scale_min'] = round(float(row_scale.min()), 6)
                edited_rows[-1]['row_scale_max'] = round(float(row_scale.max()), 6)
    matrices = set(payloads)
    repair_block = {'mode': repair, 'tensors': sorted(matrices) if repair != 'none' else [],
                    'scale_min': None, 'scale_max': None, 'norms': [], 'clamp': None,
                    'clamp_hits': 0}
    if repair != 'none':
        every = np.concatenate([row for rows in ratios_by_layer.values() for row in rows])
        repair_block['scale_min'] = round(float(every.min()), 6)
        repair_block['scale_max'] = round(float(every.max()), 6)
    if repair == 'norms':
        low, high = float(norm_clamp[0]), float(norm_clamp[1])
        repair_block['clamp'] = [low, high]
        with open(src, 'rb') as handle:
            for tensor in header['tensors']:
                name = tensor['name']
                parts = name.split('.')
                if (len(parts) < 3 or parts[0] != 'blk' or not parts[1].isdigit()
                        or int(parts[1]) not in ratios_by_layer
                        or not _is_residual_norm(name) or int(tensor['qtype']) != 0):
                    continue
                handle.seek(header['data_base'] + tensor['offset'])
                old = np.frombuffer(handle.read(tensor_nbytes(tensor['dims'], 0)), dtype=np.float32)
                measured = float(np.median(np.concatenate(ratios_by_layer[int(parts[1])])))
                factor = min(max(measured, low), high)
                hit = factor != measured
                new = (old * np.float32(factor)).astype(np.float32)
                payloads[name] = np.frombuffer(new.tobytes(), dtype=np.uint8)
                qtypes[name] = 0
                repair_block['clamp_hits'] += int(hit)
                repair_block['norms'].append({
                    'name': name, 'median_row_ratio': round(measured, 6),
                    'factor': round(factor, 6), 'clamped': hit,
                    'median_old': round(float(np.median(old)), 6),
                    'median_new': round(float(np.median(new)), 6)})
    # Edit fingerprint: the machine-checkable claim a release needs (changed tensors,
    # untouched count, the axis digest and its per-layer norm). Anyone can recompute
    # it from the two files, so "this is a fresh edit" stops being a matter of trust —
    # the same idea as publishing "81 matrices changed, 1,111 tensors untouched".
    fingerprint = {**axis_fingerprint(edits, matrices),
                   'edited': len(matrices), 'untouched': len(header['tensors']) - len(payloads),
                   'scale': scale, 'axis_space': axis_space,
                   # THE SIGN. The 27B shipped at scale 4.0 with factor -3.0 and its own
                   # record said only "scale: 4.0", so nothing in the artifact could be
                   # told apart from a removal.
                   'effective_along_axis_factor': factor_for_fingerprint,
                   'edit_type': 'preserve' if preserve else target_name,
                   'edit_type_per_tensor': {row['name']: row['to_dtype'] for row in edited_rows},
                   'repair': repair_block}
    if rounding_active(rounding):
        fingerprint['rounding'] = rounding.to_json(compact=True)
    if per_tensor_scale:
        fingerprint['scale_per_tensor'] = {name: per_tensor_scale.get(name, scale)
                                           for name in sorted(matrices)}
    # The fingerprint travels WITH the artifact: a claim nobody can check is marketing,
    # and `verify --claim` can only compare fields it can find in the file.
    import json as _json

    if claims:
        # Behavioural claims ride along WITH their provenance, never as a verdict: a
        # screen on an adapter is not a certification of these bytes (R2/R8), so the
        # artifact records certified=false, what was screened and what it left open.
        # A release that reads as "clears" because of a field we wrote is the exact
        # failure mode this project exists to prevent.
        fingerprint.update({k: v for k, v in claims.items() if v is not None})
    written = write_container(out, header, payloads, qtypes,
                              extra_kv=[('jdewitt.fingerprint',
                                         _json.dumps(fingerprint, sort_keys=True))])
    by_name = {entry['name']: entry for entry in written['entries']}
    report = {
        'source': str(src), 'output': str(out), 'edit_type': target_name,
        'scale': scale, 'axis_space': axis_space, 'renormalize': bool(renormalize),
        'effective_along_axis_factor': factor_for_fingerprint,
        'tensors': len(header['tensors']), 'tensors_edited': len(matrices), 'repair': repair,
        'edited': edited_rows,
        'bytes_in': src.stat().st_size, 'bytes_out': out.stat().st_size,
        'fingerprint': fingerprint,
        'elapsed_s': round(time.monotonic() - started, 1),
    }
    if rounding_active(rounding):
        report['rounding'] = rounding_summary(rounding, edited_rows)
    if verify_untouched:
        mismatched, missing = [], []
        with open(src, 'rb') as old, open(out, 'rb') as new:
            for tensor in header['tensors']:
                name = tensor['name']
                if name in payloads:
                    continue
                entry = by_name.get(name)
                if entry is None:
                    missing.append(name)
                    continue
                nbytes = tensor_nbytes(tensor['dims'], tensor['qtype'])
                old.seek(header['data_base'] + tensor['offset'])
                new.seek(written['data_base'] + entry['offset'])
                if entry['qtype'] != int(tensor['qtype']) or old.read(nbytes) != new.read(nbytes):
                    mismatched.append(name)
        report['untouched'] = {'verified': not mismatched and not missing,
                               'checked': len(header['tensors']) - len(payloads),
                               'mismatched': mismatched[:12], 'missing': missing[:12]}
    report['next'] = edit_next_steps(src, out)
    return report


DEFAULT_LADDER = ('q6_k', 'q8_0', 'f16')


def rounding_summary(policy, rows):
    """One block for a write report: the policy, and how many tensors it actually applied to."""
    applied = [row for row in rows if (row.get('rounding') or {}).get('applied')]
    return {**policy.to_json(), 'tensors': len(rows), 'applied': len(applied),
            'not_applied': [{'name': row['name'], 'to_dtype': row['to_dtype'],
                             'reason': row['rounding'].get('reason')}
                            for row in rows if row.get('rounding') and not row['rounding'].get('applied')][:12]}


def edit_next_steps(source, output, records=None):
    """The commands that re-derive and read this edit, built from its own paths.

    One JSON is not a handoff until it says what to run next: `verify` recomputes
    the edit fingerprint from the two files, `gguf-tensor-diff` names every tensor
    the edit did not touch, and `board` reads behaviour only when capture records
    are supplied (without them the flag keeps a placeholder rather than inventing
    a file the run never saw). The commands use the interpreter that produced the
    report, so replaying them does not hit a system Python without this package.
    """
    from .nextsteps import cli_line

    hint = records if records is not None else 'records.pt'
    return [
        cli_line('verify', '--pristine', source, '--edited', output),
        cli_line('gguf-tensor-diff', source, output),
        cli_line('board', '--artifact', output, '--records', hint, '--base', source),
    ]


def run_ladder(out, ladder, floor, write, measure, refuse=None, strict=True):
    """Write storage types smallest-first until the FULL footprint clears ``floor``.

    ``write(kind, candidate)`` writes one candidate file and returns its report;
    ``measure(candidate)`` reads back EVERY edited tensor and returns
    ``{tensors, min_cos, mean_cos}``. The first candidate that clears is moved into
    place at ``out``; every other candidate is deleted. When none clears, nothing
    is left at ``out`` and a CODEC_FLOOR refusal carries each attempt's worst
    number — the floor is never dropped and the strength is never raised to force
    a write, because that ships an edit nobody measured.

    ``refuse`` lets a caller keep its own typed refusal (bank-apply uses
    BankApplyRefused); the default is EditRefused.
    """
    from .errors import EditRefused

    out = Path(out)
    attempts, best, written = [], None, None
    for kind in ladder:
        candidate = out.with_name(f'{out.name}.attempt-{kind}')
        try:
            written = write(kind, candidate)
            delivered = measure(candidate)
        except BaseException:
            candidate.unlink(missing_ok=True)
            raise
        rows = delivered.get('tensors') or []
        min_cos = delivered.get('min_cos')
        # The SIGN as the shipped bytes carry it, next to the cosine the floor reads. A
        # codec can only destroy an edit, but a destroyed edit is not a neutral outcome: on
        # a Q4_K tensor the removal can come back at +0.24 (measured), and a candidate whose
        # measured factor is NEGATIVE is an inverted artifact however it was asked for.
        factors = [row.get('realised_along_axis_factor') for row in rows
                   if row.get('realised_along_axis_factor') is not None]
        attempts.append({'edit_type': kind, 'min_cos': min_cos,
                         'mean_cos': delivered.get('mean_cos'),
                         'tensors': len(rows),
                         'min_realised_along_axis_factor': (min(factors) if factors else None),
                         'max_realised_along_axis_factor': (max(factors) if factors else None),
                         'below_floor': [row.get('name') for row in rows
                                         if float(row.get('cos') if row.get('cos') is not None else 0.0)
                                         < float(floor)]})
        inverted = [row.get('name') for row in rows
                    if (row.get('realised_along_axis_factor') or 0.0) < 0.0
                    and (row.get('declared_along_axis_factor') if
                         row.get('declared_along_axis_factor') is not None else 1.0) >= 0.0]
        if inverted:
            # Nothing was asked for here, so the artifact would ship inverted. Report it on
            # the attempt and refuse on this candidate rather than pick the next type: the
            # refusal is about the edit, not about the storage type's fidelity.
            attempts[-1]['inverted'] = inverted
            candidate.unlink(missing_ok=True)
            raise (refuse or EditRefused)(
                'CODEC_UNDOES_EDIT',
                f'{kind} stores this edit INVERTED on {len(inverted)} tensors '
                f'({", ".join(inverted[:4])}): the along-axis factor measured on the shipped '
                f'bytes is negative while the requested factor was not, and cos cannot see '
                f'the sign. Nothing was left at {out}.')
        if min_cos is not None and float(min_cos) >= float(floor):
            candidate.replace(out)
            return {'mode': 'ladder', 'floor': float(floor), 'chosen': kind,
                    'floor_met': True, 'attempts': attempts, 'delivered': delivered,
                    'write': written}
        if best is None or float(min_cos or 0.0) > float(best.get('min_cos') or 0.0):
            best = attempts[-1]
        candidate.unlink(missing_ok=True)
    detail = '; '.join(f"{row['edit_type']} min cos {row['min_cos']} over {row['tensors']} tensors"
                       for row in attempts) or 'no candidate could be written'
    message = (f'no storage type in the ladder ({", ".join(ladder)}) stores this edit at '
               f'cos >= {floor} over the FULL edited footprint ({detail}). Nothing was left at '
               f'{out}. The floor is not dropped and the strength is not raised to force a write: '
               f'that ships an edit nobody measured')
    if not strict:
        return {'mode': 'ladder', 'floor': float(floor), 'chosen': None,
                'floor_met': False, 'attempts': attempts, 'delivered': None,
                'write': None, 'detail': message}
    if refuse is not None:
        raise refuse('CODEC_FLOOR', message)
    raise EditRefused('CODEC_FLOOR', message)


def write_with_floor(src, out, edits, *, ladder=DEFAULT_LADDER, floor=0.95, scale=1.0,
                     axis_space='output', renormalize=False, verify_untouched=True,
                     repair='none', claims=None, records=None, modes=None, rounding=None,
                     allow_inversion=False):
    """The one write gate: a candidate per storage type, judged on the shipped tensors.

    The sampled preview only ranks; this is the verdict. Each candidate is written
    whole, then every edited tensor is read back out of it (`compare_edit` with the
    full name set) and the smallest type whose worst tensor clears ``floor`` wins.
    A sampled probe is what let a Q6_K bank edit ship at whole-tensor cos 0.8808
    under a 0.95 floor on a real run, so no caller decides the type from a sample
    anymore.

    ``modes`` forwards the projection modes to every candidate write, and the truth of
    the delivered edit is measured on the SHIPPED file with the same modes, so the
    ladder's ``cos`` describes the arithmetic the caller asked for.

    ``rounding`` is forwarded to every candidate write. The shipped bytes are still judged by
    the same full-footprint read-back, so a diffused encode has to clear the same floor.
    """
    from .ggufio import compare_edit

    names = list(edits)
    state = {}

    def write(kind, candidate):
        state['report'] = rewrite_with_edits(
            src, candidate, edits, scale=scale, axis_space=axis_space, edit_type=kind,
            allow_inversion=allow_inversion,
            renormalize=renormalize, repair=repair, verify_untouched=verify_untouched,
            claims=claims, modes=modes, rounding=rounding)
        return state['report']

    def measure(candidate):
        return compare_edit(str(src), str(candidate), edits, names=names, scale=scale,
                            allow_inversion=allow_inversion,
                            renormalize=renormalize or repair != 'none', modes=modes)

    selection = run_ladder(out, ladder, floor, write, measure)
    report = dict(selection['write'])
    report['edit_type'] = selection['chosen']
    # The coefficient and its SIGN belong at the top of the document the user reads, not
    # only inside the per-tensor rows: the 27B apply report said `scale: 4.0` and nothing
    # about the factor, so nothing in it could be told apart from a removal.
    report['scale'] = float(scale)
    report['scale_band'] = [0.0, 1.0]
    report['allow_inverted_scale'] = bool(allow_inversion)
    # The factor comes from the shipped candidate's own report (rewrite_with_edits computes
    # it from the axes it actually applied), so this gate never re-derives it from arguments
    # and can never disagree with the bytes.
    report['delivered_edit'] = selection['delivered']
    report['gate'] = {key: selection[key] for key in
                      ('mode', 'floor', 'chosen', 'floor_met', 'attempts')}
    report['path'] = str(out)
    report['next'] = edit_next_steps(src, out, records)
    return report

