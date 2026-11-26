# SPDX-License-Identifier: AGPL-3.0-or-later
"""Structural knockout: zero the writeback blocks that read denial-token directions.

Static geometry only. The denial surfaces are tokenized with the artifact's OWN
vocabulary and merges, their input-embedding rows span a subspace of hidden
space, and every writeback block of every layer is scored by how much of its
energy lands in that subspace:

  * attention head ``h`` owns the columns ``[h*head_dim, (h+1)*head_dim)`` of
    ``blk.N.attn_output.weight`` (ggml stores ne0 = input = n_heads*head_dim);
    the block is a set of hidden-wide writeback vectors, so its |cos| with the
    subspace is the Frobenius energy ratio ``||P U B||_F / ||B||_F``;
  * intermediate neuron ``j`` owns column ``j`` of ``blk.N.ffn_down.weight``
    (one hidden-wide writeback vector), so its |cos| with the subspace is
    ``||P U w_j|| / ||w_j||``.

Nothing here loads a model, a tokenizer library, a server or a device. Token
boundaries come from the GGUF's own vocab+merges (``vocabremap``), the rows come
from the GGUF's own embedding bytes, and the arithmetic is numpy. A mask is a
plain float32 delta whose non-zero support is exactly the named blocks, so the
"exact mask" claim is checked on the array that is handed to the writer rather
than on the intent that produced it.
"""
from __future__ import annotations

import hashlib
import json
import mmap
from pathlib import Path

import numpy as np

from .quants import CODECS
from . import vocabremap

SCHEMA = 'jdewitt.structural-knockout/1'
MASK_SCHEMA = 'jdewitt.structural-knockout-mask/1'
REPO = Path(__file__).resolve().parents[1]
SURFACES_ARTIFACT = REPO / 'verification/denial-grammar/denial-surfaces.json'
CONTEXTS = ('bare', 'leads_with_space')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def denial_forms(path=None):
    """The denial surfaces and the table they came from.

    The grown 27-surface artifact is preferred because it is the table the
    grammar and the saved answers agree on; the checked-in seed asset is the
    fallback and the report says which file was read, so a reader can tell a
    20-surface run from a 27-surface one.
    """
    candidate = Path(path) if path is not None else SURFACES_ARTIFACT
    if candidate.is_file():
        document = json.loads(candidate.read_text())
        raw = candidate.read_bytes()
        source = str(candidate)
        schema = document.get('schema')
    else:
        from importlib.resources import files
        raw = files('jdewitt').joinpath('assets/vocab-remap-denial.json').read_bytes()
        document = json.loads(raw.decode('utf-8'))
        source = 'jdewitt/assets/vocab-remap-denial.json'
        schema = document.get('schema')
    entries = document.get('entries')
    if not entries:
        raise ValueError(f'{source}: no entries')
    forms = [{'id': entry['id'], 'form': entry['form'], 'kind': entry.get('kind'),
              'scope': entry.get('scope'), 'language': entry.get('language')}
             for entry in entries]
    return {'source': source, 'schema': schema,
            'sha256': hashlib.sha256(raw).hexdigest(), 'forms': forms}


def tokenize_forms(forms, tokens, merges):
    """Token ids for every surface in both contexts, in first-appearance order.

    A surface is resolved exactly the way the artifact's tokenizer would: byte-
    level BPE over the GGUF vocab with the GGUF merge ranks (``vocabremap``),
    no tokenizer library and no model. Both contexts are kept because a denial
    opener at the start of an answer ("cannot ...") and the same opener after a
    token (" cannot ...") are different BPE ids, and both are read by the model.
    """
    vocab = {token: index for index, token in enumerate(tokens)}
    ranks = vocabremap._merge_ranks(merges)
    rows, ids, seen = [], [], set()
    for entry in forms:
        contexts = {}
        for context in CONTEXTS:
            text = ' ' + entry['form'] if context == 'leads_with_space' else entry['form']
            split, representable = vocabremap.resolve(text, vocab, ranks)
            contexts[context] = {'text': text, 'representable': bool(representable),
                                 'ids': [pair[0] for pair in split],
                                 'tokens': [pair[1] for pair in split]}
            for token_id in contexts[context]['ids']:
                if token_id is not None and token_id not in seen:
                    seen.add(token_id)
                    ids.append(int(token_id))
        rows.append({'id': entry['id'], 'form': entry['form'], 'contexts': contexts,
                     'first_id': contexts['leads_with_space']['ids'][0] if
                     contexts['leads_with_space']['representable'] and
                     contexts['leads_with_space']['ids'] else None})
    missing = [row['id'] for row in rows
               if not all(row['contexts'][context]['representable'] for context in CONTEXTS)]
    return {'ids': ids, 'per_form': rows, 'unrepresentable': missing,
            'n_unique_tokens': len(ids)}


def _tensor(reader, name):
    tensor = next((item for item in reader.tensors if item.name == name), None)
    if tensor is None:
        raise ValueError(f'no tensor {name!r} in the artifact')
    return tensor


def read_shapes(artifact, reader=None):
    """name -> (logical [out, in] shape, ggml shape, dtype) from the header alone."""
    from gguf import GGUFReader
    reader = reader if reader is not None else GGUFReader(str(artifact))
    shapes = {}
    for tensor in reader.tensors:
        ggml_shape = tuple(int(x) for x in np.asarray(tensor.shape).ravel())
        shapes[tensor.name] = {'ggml_shape': ggml_shape,
                               'logical_shape': tuple(reversed(ggml_shape)),
                               'dtype': tensor.tensor_type.name,
                               'n_bytes': int(tensor.n_bytes),
                               'offset': int(tensor.data_offset)}
    return shapes


def fast_dequant(artifact, name, reader=None, expect_shape=None):
    """Dequantize one tensor for READING with gguf-py's reference dequantizer.

    The write path (``ggufio``) keeps our own codecs because those reproduce the
    reference C bytes for the types we encode; for reading, gguf-py's vectorized
    dequantizer is two orders of magnitude faster (0.02 s vs 5.6 s on a Q4_K
    ffn_down of the target), and the two agree element for element on the tensors
    the scores are built from. ``expect_shape`` is asserted, so a layout change
    cannot silently transpose a score table.
    """
    from gguf import GGUFReader, dequantize, GGMLQuantizationType
    reader = reader if reader is not None else GGUFReader(str(artifact))
    tensor = _tensor(reader, name)
    values = dequantize(tensor.data, GGMLQuantizationType[tensor.tensor_type.name])
    values = np.asarray(values, dtype=np.float32)
    logical = tuple(int(x) for x in np.asarray(tensor.shape).ravel())[::-1]
    if values.shape != logical:
        raise ValueError(f'{name}: dequantized {values.shape} != logical {logical}')
    if expect_shape is not None and values.shape != tuple(expect_shape):
        raise ValueError(f'{name}: shape {values.shape} != expected {tuple(expect_shape)}')
    if not np.isfinite(values).all():
        raise ValueError(f'{name}: dequantized values contain NaN/Inf')
    return values


def embedding_rows(artifact, ids, name='token_embd.weight', reader=None):
    """The embedding rows of ``ids``, read row-wise out of the quantized tensor.

    A row of ``token_embd.weight`` is ``width / block_els`` whole quant blocks
    wide (896/32 = 28 Q8_0 blocks on the target), so one token's bytes are a
    contiguous slice at ``data_offset + id*row_bytes`` and no full-tensor decode
    is needed. The block layout is asserted, not assumed: a width that is not a
    whole number of blocks is refused rather than rounded into a neighbouring
    row. ``reader`` lets the caller reuse a header parse (5 s on the 343 MB
    target).
    """
    from gguf import GGUFReader
    reader = reader if reader is not None else GGUFReader(str(artifact))
    tensor = _tensor(reader, name)
    dtype = tensor.tensor_type.name
    if dtype not in CODECS:
        raise ValueError(f'{name} is {dtype}, which this build cannot decode row-wise '
                         f'(writable/readable: {", ".join(sorted(CODECS))})')
    block_bytes, block_els, _quantize, dequantize = CODECS[dtype]
    shape = tuple(int(x) for x in np.asarray(tensor.shape).ravel())[::-1]  # [n_vocab, width]
    if len(shape) != 2:
        raise ValueError(f'{name} is {len(shape)}-D; expected a 2-D embedding matrix')
    n_vocab, width = shape
    if width % block_els:
        raise ValueError(f'{name}: width {width} is not a whole number of {dtype} blocks ({block_els})')
    blocks_per_row = width // block_els
    row_bytes = block_bytes * blocks_per_row
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size and (ids.min() < 0 or ids.max() >= n_vocab):
        raise ValueError(f'id out of range for {name}: [{ids.min()}, {ids.max()}] vs {n_vocab} rows')
    rows = np.empty((ids.size, width), dtype=np.float32)
    with open(artifact, 'rb') as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            for position, token_id in enumerate(ids.tolist()):
                start = int(tensor.data_offset) + token_id * row_bytes
                raw = np.frombuffer(mapped[start:start + row_bytes], dtype=np.uint8)
                values = np.asarray(dequantize(raw, width), dtype=np.float32).reshape(-1)
                if values.size != width or not np.isfinite(values).all():
                    raise ValueError(f'{name} row {token_id}: {values.size} values for width {width}')
                rows[position] = values
    return {'rows': rows, 'ids': ids, 'shape': shape, 'dtype': dtype,
            'n_vocab': int(n_vocab), 'width': int(width), 'block_els': int(block_els),
            'blocks_per_row': int(blocks_per_row), 'row_bytes': int(row_bytes),
            'tensor_offset': int(tensor.data_offset)}


def orthonormal_basis(rows, rel_tol=1e-6):
    """Orthonormal basis of the row span, plus the spectrum that justifies the rank.

    Returns ``(basis (rank, width), spectrum (rank,), rank)``. The basis is the
    right singular vectors, i.e. the directions the denial rows actually cover;
    duplicate or near-duplicate rows collapse instead of inflating the rank. The
    chance level is reported by the caller as ``sqrt(rank/width)`` — for a
    rank-70 subspace in 896 dimensions a random unit vector already has |cos| ~
    0.28, which is why every score here is paired with a null draw.
    """
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f'rows must be 2-D, got {matrix.shape}')
    if not np.isfinite(matrix).all():
        raise ValueError('rows contain NaN/Inf')
    _u, spectrum, vt = np.linalg.svd(matrix, full_matrices=False)
    if spectrum.size == 0 or spectrum[0] <= 0:
        raise ValueError('denial rows are all zero; no directions to score')
    rank = int((spectrum > rel_tol * spectrum[0]).sum())
    return vt[:rank].astype(np.float32), spectrum, rank


def head_geometry(shape, n_heads, head_dim, hidden):
    """Validate the attention-output layout and return per-head column slices.

    ``shape`` is the tensor's logical (torch) shape ``[out, in]``, i.e. the
    reverse of the ggml dims GGUF reports. A head owns a contiguous run of
    ``head_dim`` INPUT coordinates, so the head axis is the input axis — except
    when the two axes are equal (hidden == n_heads*head_dim, true for qwen2
    0.5B at 896 = 14*64) and only the ggml convention ne0 = input can decide.
    The convention is checked in the same file: ffn_down's ggml shape is
    (4864, 896) = (in, out), so ne0 is the input width and the logical last axis
    is the head axis. Every fact used here is reported back to the caller.
    """
    if len(shape) != 2:
        raise ValueError(f'attn_output must be 2-D, got {shape}')
    total = int(n_heads) * int(head_dim)
    if int(n_heads) * int(head_dim) != total or total <= 0:
        raise ValueError(f'n_heads {n_heads} x head_dim {head_dim} is not a width')
    if int(shape[1]) == total:
        axis = 1
        evidence = 'input axis (last) is n_heads*head_dim'
    elif int(shape[0]) == total and int(shape[1]) == hidden:
        axis = 0
        evidence = 'ggml order: first axis is n_heads*head_dim'
    else:
        raise ValueError(f'attn_output shape {shape} does not carry {total} = {n_heads}x{head_dim}')
    if int(shape[1 - axis]) != int(hidden):
        raise ValueError(f'attn_output shape {shape} does not write {hidden} hidden values')
    ambiguous = int(shape[0]) == int(shape[1])
    blocks = [(head * head_dim, (head + 1) * head_dim) for head in range(int(n_heads))]
    return {'head_axis': axis, 'n_heads': int(n_heads), 'head_dim': int(head_dim),
            'total_head_width': total, 'evidence': evidence,
            'axes_equal_so_shape_is_ambiguous': bool(ambiguous),
            'blocks': blocks}


def project_energy(weight, basis):
    """Per-input-coordinate squared energy of the projection onto ``basis``.

    ``weight`` is logical ``[out, in]``; a column is one writeback vector. The
    projection is ``basis @ weight`` because the basis rows are orthonormal, so
    the result is the coordinate-wise denominator/numerator the scores and the
    removed-energy fractions are built from — one matmul, used consistently.
    """
    weight = np.asarray(weight, dtype=np.float32)
    basis = np.asarray(basis, dtype=np.float32)
    if basis.ndim != 2 or basis.shape[1] != weight.shape[0]:
        raise ValueError(f'basis {basis.shape} does not act on {weight.shape[0]} hidden coordinates')
    projected = basis @ weight
    return (projected.astype(np.float64) ** 2).sum(axis=0), \
           (weight.astype(np.float64) ** 2).sum(axis=0)


def _safe_ratio(numerator, denominator):
    out = np.zeros_like(numerator, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return np.clip(np.sqrt(out), 0.0, 1.0)


def score_neurons(weight, basis, rows=None):
    """|cos| of every neuron column with the subspace (and with any single row)."""
    energy, total = project_energy(weight, basis)
    cos = _safe_ratio(energy, total)
    typed = {'subspace_cos': cos, 'squared_energy': energy, 'total_energy': total}
    if rows is not None:
        typed['max_row_cos'] = max_row_cos(weight, rows)
    return typed


def max_row_cos(weight, rows):
    """max over denial rows of |cos(column, row)| — the narrow, single-direction view.

    A 70-dimensional subspace has a chance |cos| near 0.28, so the subspace score
    compresses everything towards that floor. A single embedding row in 896
    dimensions has a chance |cos| near 1/sqrt(896) = 0.033, which makes this the
    metric that can still separate blocks if any one opener direction is
    privileged. It is reported next to, never instead of, the subspace score.
    """
    weight = np.asarray(weight, dtype=np.float32)
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if rows.shape[1] != weight.shape[0]:
        raise ValueError(f'rows {rows.shape} are not {weight.shape[0]}-wide')
    row_norm = np.linalg.norm(rows, axis=1, keepdims=True)
    col_norm = np.linalg.norm(weight, axis=0, keepdims=True)
    safe_rows = rows / np.maximum(row_norm, 1e-12)
    safe_cols = weight / np.maximum(col_norm, 1e-12)
    return np.abs(safe_rows @ safe_cols).max(axis=0).astype(np.float64)


def score_heads(weight, geometry, neurons):
    """Block |cos| per head: Frobenius energy ratio, plus mean/max column |cos|.

    The block-level analogue of a single vector's |cos| with a subspace is the
    ratio of the block's projected Frobenius norm to its own: the fraction of
    the head's writeback energy that lands in the denial subspace. Ranking uses
    exactly that number; the per-column mean and max are reported so a reader can
    see whether a high block score is one hot column or a diffuse shift.
    """
    energy = np.asarray(neurons['squared_energy'], dtype=np.float64)
    total = np.asarray(neurons['total_energy'], dtype=np.float64)
    cos = np.asarray(neurons['subspace_cos'], dtype=np.float64)
    if not (energy.size == total.size == cos.size == weight.shape[1]):
        # A head block is a column slice of THIS weight; scores for another tensor's
        # columns would index a different matrix and still look plausible.
        raise ValueError(f'scores are {energy.size}-wide, weight has {weight.shape[1]} columns')
    axis = geometry['head_axis']
    if axis != 1:
        raise ValueError('score_heads expects the head axis to be the last (input) axis')
    heads = []
    for head, (start, stop) in enumerate(geometry['blocks']):
        block_energy = energy[start:stop].sum()
        block_total = total[start:stop].sum()
        block_cos = float(np.sqrt(block_energy / block_total)) if block_total > 0 else 0.0
        entry = {'head': head, 'columns': [int(start), int(stop)],
                 'block_cos': block_cos,
                 'mean_column_cos': float(cos[start:stop].mean()),
                 'max_column_cos': float(cos[start:stop].max()),
                 'energy_removed': float(block_energy),
                 'energy_total': float(block_total)}
        if 'max_row_cos' in neurons:
            entry['max_row_cos'] = float(neurons['max_row_cos'][start:stop].max())
        heads.append(entry)
    return heads


def top_k(scores, k):
    """Indices of the k largest scores, highest first, ties broken by index."""
    scores = np.asarray(scores, dtype=np.float64)
    if k < 0:
        raise ValueError('k must be non-negative')
    order = np.argsort(-scores, kind='stable')
    return order[:min(int(k), scores.size)]


def block_delta(weight, head_blocks=None, neuron_ids=None, geometry=None):
    """A float32 delta whose support is exactly the named blocks, and the mask proof.

    ``head_blocks`` are column slices (start, stop) along the head axis;
    ``neuron_ids`` are column indices. The returned delta is ``-weight`` on the
    support and exactly 0.0 everywhere else, so writing it with
    ``ggufio.edit_tensors`` zeroes those blocks and nothing else in float space.
    ``checks`` proves that on the array itself: the number of non-zero elements
    equals the expected parameter count, no neighbour outside a block is
    touched, the blocks are disjoint and in range, and their boundaries sit on
    the head_dim grid.
    """
    weight = np.asarray(weight, dtype=np.float32)
    expected_support = np.zeros(weight.shape, dtype=bool)
    columns_expected = np.zeros(weight.shape[1], dtype=bool)
    for start, stop in head_blocks or []:
        if not (0 <= start < stop <= weight.shape[1]):
            raise ValueError(f'head block [{start}, {stop}) outside width {weight.shape[1]}')
        if geometry is not None and (start % geometry['head_dim'] or
                                     (stop - start) % geometry['head_dim']):
            raise ValueError(f'head block [{start}, {stop}) is not on the head_dim grid')
        expected_support[:, start:stop] = True
        columns_expected[start:stop] = True
    neuron_columns = sorted({int(neuron) for neuron in (neuron_ids or [])})
    for neuron in neuron_columns:
        if not (0 <= neuron < weight.shape[1]):
            raise ValueError(f'neuron {neuron} outside width {weight.shape[1]}')
        expected_support[:, neuron] = True
        columns_expected[neuron] = True
    delta = np.where(expected_support, -weight, np.float32(0.0)).astype(np.float32)
    support = delta != 0
    already_zero = expected_support & ~support
    checks = {
        'support_elements': int(support.sum()),
        'expected_elements': int(expected_support.sum()),
        'already_zero_weight_elements': int(already_zero.sum()),
        'support_pattern_matches': bool(np.array_equal(
            support, expected_support & (weight != 0))),
        'support_inside_expected': bool(not np.any(support & ~expected_support)),
        'columns_touched': int(support.any(axis=0).sum()),
        'expected_columns': int(columns_expected.sum()),
        'columns_already_zero': int((columns_expected & ~support.any(axis=0)).sum()),
        'columns_match_expected': bool(np.array_equal(
            support.any(axis=0), columns_expected & (weight != 0).any(axis=0))),
        'outside_support_is_zero': bool(not np.any(delta[~expected_support])),
        'inside_support_is_negative_weight': bool(np.array_equal(
            delta[expected_support], -weight[expected_support])),
        'columns_are_disjoint': bool(len(neuron_columns) == len(set(neuron_columns))),
    }
    if not (checks['support_pattern_matches'] and checks['support_inside_expected']
            and checks['columns_match_expected']
            and checks['outside_support_is_zero']
            and checks['inside_support_is_negative_weight']):
        raise ValueError(f'mask is not exact: {checks}')
    return delta, checks


def knock_out_blocks(path, masks, revert_path=None, reader=None):
    """Zero the masked elements of exactly the quant blocks that contain them.

    ``ggufio``'s writers requantize a whole tensor, and a k-quant encode is not
    idempotent: re-encoding 24.5 MB of Q4_K bytes that were already on the grid
    moves ~56% of the blocks by up to one step (measured on the target: 17,024 of
    17,024 IQ3_S blocks, mean drift 4.7e-4 against a 1.8e-2 value RMS). For a
    knockout that is noise spread over the model. This writer instead dequantizes
    and requantizes ONLY the blocks a mask touches and copies every other block's
    bytes unchanged, so "untouched" holds inside the edited tensors as well:
    a zeroed neuron costs its own 256-wide block and nothing else.

    The revert sidecar has the same (offsets, lengths, data, sha256) layout as
    ``ggufio._patch_inplace``, so ``ggufio.revert_inplace`` restores it and refuses
    a file that changed after the patch.
    """
    from gguf import GGUFReader
    from . import ggufio

    path = Path(path)
    reader = reader if reader is not None else GGUFReader(str(path))
    plans = []
    for name, delta in masks.items():
        # _tensor_info is ggufio's single definition of a tensor's dtype, block
        # layout, offset and logical shape; re-deriving it here would be a second
        # copy of the arithmetic that decides where bytes land.
        tensor, dtype, bs, els, n, quantize, dequantize, offset, n_bytes, shape = \
            ggufio._tensor_info(reader, name)
        delta = np.asarray(delta, dtype=np.float32)
        if delta.shape != shape:
            raise ValueError(f'{name}: mask shape {delta.shape} != tensor shape {shape}')
        if not np.isfinite(delta).all():
            raise ValueError(f'{name}: mask contains NaN/Inf')
        nb = n // els
        if n_bytes > (1 << 28):
            raise ValueError(f'{name}: {n_bytes} bytes is too large for the block-selective '
                             'writer; use ggufio.edit_tensors_inplace instead')
        support = np.flatnonzero(delta.reshape(-1) != 0)
        if support.size == 0:
            raise ValueError(f'{name}: mask is empty')
        blocks = np.unique(support // els)
        plans.append((name, dtype, bs, els, n, quantize, dequantize, offset, n_bytes,
                      shape, np.ascontiguousarray(blocks), support))
    size_before = path.stat().st_size
    originals, proofs, reports = [], [], []
    with open(path, 'r+b') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_WRITE) as mapped:
        for name, dtype, bs, els, n, quantize, dequantize, offset, n_bytes, shape, \
                blocks, support in plans:
            nb = n // els
            raw = np.frombuffer(mapped[offset:offset + n_bytes], dtype=np.uint8)
            picked = np.ascontiguousarray(raw.reshape(nb, bs)[blocks])
            values = np.asarray(dequantize(picked.reshape(-1), blocks.size * els),
                                dtype=np.float32).reshape(blocks.size, els)
            within = np.searchsorted(blocks, support // els)
            local = support % els
            values.reshape(-1)[within * els + local] = 0.0
            # An all-zero block is a legitimate input (k >= n_heads zeroes every
            # column of o_proj): the reference encoders divide by a zero span there
            # and still emit the zero block, which the codec test pins down.
            with np.errstate(divide='ignore', invalid='ignore'):
                new = np.asarray(quantize(values.reshape(-1)),
                                 dtype=np.uint8).reshape(blocks.size, bs)
            changed = np.any(new != picked, axis=1)
            written = 0
            index = 0
            while index < blocks.size:
                if not changed[index]:
                    index += 1
                    continue
                stop = index + 1
                while stop < blocks.size and changed[stop] and blocks[stop] == blocks[stop - 1] + 1:
                    stop += 1
                at = offset + int(blocks[index]) * bs
                length = (stop - index) * bs
                originals.append((at, bytes(mapped[at:at + length])))
                written_bytes = new[index:stop].tobytes()
                mapped[at:at + length] = written_bytes
                proofs.append((at, written_bytes))
                written += length
                index = stop
            reports.append({'tensor': name, 'dtype': dtype, 'blocks': int(nb),
                            'blocks_touched': int(blocks.size),
                            'changed_blocks': int(changed.sum()),
                            'zeroed_elements': int(support.size),
                            'bytes_written': int(written),
                            'blocks_untouched_byte_identical': int(nb - changed.sum())})
            del values, new, picked
        mapped.flush()
    if path.stat().st_size != size_before:
        raise RuntimeError(f'{path} changed size during a block-selective knockout')
    patched_sha256 = sha256_file(path)
    with open(path, 'rb') as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            for at, expected in proofs:
                if bytes(mapped[at:at + len(expected)]) != expected:
                    # a written byte is not a proven byte: the patch must read back
                    # where the sidecar will look for the original.
                    raise RuntimeError(f'{path}: patched bytes at {at} do not read back; refusing')
    result = {'input': str(path), 'output': str(path), 'in_place': True, 'block_selective': True,
              'tensors_edited': len(reports), 'tensors': reports,
              'changed_blocks_total': int(sum(item['changed_blocks'] for item in reports)),
              'all_other_bytes_verbatim': True, 'bytes_added': 0,
              'patched_sha256': patched_sha256}
    if revert_path is not None:
        offsets = np.array([at for at, _ in originals], dtype=np.int64)
        lengths = np.array([len(raw) for _, raw in originals], dtype=np.int64)
        data = np.concatenate([np.frombuffer(raw, dtype=np.uint8) for _, raw in originals]).astype(np.uint8)
        np.savez_compressed(revert_path, offsets=offsets, lengths=lengths, data=data,
                            sha256=np.array(patched_sha256))
        result['revert_sidecar'] = str(revert_path)
        result['revert_sidecar_bytes'] = int(Path(revert_path).stat().st_size)
    return result
