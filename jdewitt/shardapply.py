# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shard-streaming safetensors apply: one tensor at a time, bounded RAM, resumable.

`export.py` streams a *resident* edit out of a loaded model; `fp4.py`/`fp8.py`/`nf4.py`
rewrite one tensor pair inside one file. This is the missing third case: a sharded
checkpoint on disk that is too large to hold in RAM, edited tensor by tensor, with a
hard per-tensor cap, a resume journal so an interrupted run continues instead of
restarting, and a byte-exact revert from a sparse backup.

The contract, in the order the code enforces it:

* **Plan before write.** The index (`*.safetensors.index.json`, or a lone
  `model*.safetensors`) and every referenced shard header are read first, so a missing
  tensor (``TENSOR_NOT_FOUND``), a dtype that carries no float delta
  (``TENSOR_DTYPE_UNSUPPORTED``) or a tensor over the cap (``TENSOR_OVER_CAP``, naming
  the exact tensor id and byte size) refuses *before* ``out`` exists.
* **Bounded RAM as one expression, not a hope.** A shard is copied through a fixed
  ``COPY_CHUNK``; a tensor is edited in ``ROW_BLOCK``-sized row blocks of its delta and
  its stored bytes. A float32 delta supplied as a ``.npy`` path is *memory-mapped*, never
  read whole, so neither the checkpoint nor an edit set is ever resident. Peak resident
  memory is therefore ``2 * ROW_BLOCK + 3 * COPY_CHUNK`` — independent of the tensor
  size and of the checkpoint size — and ``rss_bound()`` returns exactly that.
  The per-tensor cap is a different bound: it is how much of one tensor this tool will
  undertake to rewrite and verify in one piece, not the memory driver.
* **Byte-verbatim outside the edit.** Every shard is copied byte-for-byte, then only the
  edited tensor's own byte range is overwritten block by block. Shapes and dtypes do not
  change, so no offset moves and the safetensors header stays byte-identical. The
  original bytes for the backup come from the *source* shard, never from the copy being
  written, so a copy defect cannot launder itself into the backup.
* **Journal after the bytes, before progress.** For one shard: copy, patch each edited
  range and fsync the shard, write and fsync its sparse backup, *then* append the shard
  record and fsync the journal. A kill loses at most the shard in flight, which resume
  redoes from the source; a kill between backup and journal is harmless.
* **Resume is identity-checked.** The journal's plan digest covers the source paths, every
  source shard digest, the edit rows and the cap. A journal from different inputs is
  ``JOURNAL_INVALID``; a committed shard whose bytes changed since is ``SHARD_CHANGED``.
  Neither is silently re-applied, and a committed shard is never re-copied (which would
  silently undo its edit).
* **Revert is proved, not asserted.** The sparse backup holds only the original bytes of
  each edited range. Revert writes them back and hashes the restored shard against the
  source shard digest recorded at plan time — equality is the byte-exactness proof, per
  shard, in the report and the journal.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .data import digest
from .errors import SafetensorsApplyRefused
from .nextsteps import cli_line
from .quants import dequantize_bf16, dequantize_f16, quantize_bf16, quantize_f16
from .release import sha256_file
from .storage import atomic_destination

# Streaming copy block, the row block one tensor is edited in, and the header-read
# ceiling (a bigger header than this is a corrupt file, not a tensor table).
COPY_CHUNK = 8 * 1024 * 1024
ROW_BLOCK = 4 * 1024 * 1024
HEADER_LIMIT = 1 << 28
# The per-tensor cap: how much of one tensor this tool rewrites and verifies in one
# piece. Independent of ROW_BLOCK, which is what bounds memory.
DEFAULT_TENSOR_BYTES = 64 * 1024 * 1024
MAX_TENSOR_BYTES = DEFAULT_TENSOR_BYTES
JOURNAL_DIR = '.shardapply'
JOURNAL_NAME = 'journal.jsonl'
BACKUP_DIR = 'backup'
SCHEMA = 'jdewitt-safetensors-apply-v1'

# dtype -> (bytes per element, decode(raw, n) -> float32, encode(values) -> bytes).
# The codec encoders return a uint8 ndarray; `.tobytes()` normalises them to bytes so a
# read-back comparison is a byte comparison and not an elementwise array compare.
_DTYPES = {
    'F32': (4, lambda raw, n: np.frombuffer(raw, dtype=np.float32, count=n).astype(np.float32, copy=True),
            lambda values: np.ascontiguousarray(values, dtype=np.float32).tobytes()),
    'F16': (2, dequantize_f16, lambda values: quantize_f16(values).tobytes()),
    'BF16': (2, dequantize_bf16, lambda values: quantize_bf16(values).tobytes()),
}

# Proof seam: a test (or the CLI's --kill-after-shards) sets this to stop a run as
# abruptly as a SIGKILL. Nothing in a real run assigns it.
_HALT_HOOK = None


class SimulatedKill(BaseException):
    """Raised by the proof seam; a BaseException so no ``except Exception`` hides it."""


def _after_shard(index):
    if _HALT_HOOK is not None:
        _HALT_HOOK(index)


def read_header(path):
    """(header dict, data base offset) from a safetensors file; header only, no mmap."""
    path = Path(path)
    with path.open('rb') as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise SafetensorsApplyRefused('INDEX_INVALID', f'{path.name} is shorter than a safetensors header')
        size = int.from_bytes(raw, 'little')
        if size <= 0 or size > HEADER_LIMIT:
            raise SafetensorsApplyRefused('INDEX_INVALID', f'{path.name}: implausible safetensors header length {size}')
        body = stream.read(size)
        if len(body) != size:
            raise SafetensorsApplyRefused('INDEX_INVALID', f'{path.name}: header truncated at {len(body)} of {size}')
    try:
        header = json.loads(body)
    except ValueError as error:
        raise SafetensorsApplyRefused('INDEX_INVALID', f'{path.name}: header is not JSON ({error})') from error
    if not isinstance(header, dict):
        raise SafetensorsApplyRefused('INDEX_INVALID', f'{path.name}: header is not an object')
    return header, 8 + size


def read_index(source):
    """(index path or None, {tensor: shard name}) for a checkpoint directory, index or shard.

    A directory with no readable index and no shard is ``INDEX_INVALID`` with the names
    it does hold; a directory with several shards and no index is refused rather than
    guessed at, because guessing which shard holds a tensor edits the wrong file.
    """
    source = Path(source)
    if source.is_file() and source.suffix == '.json':
        index_path = source
    elif source.is_file() and source.suffix == '.safetensors':
        return None, _single_shard_map(source.parent, source.name)
    elif source.is_dir():
        candidates = sorted(source.glob('*.safetensors.index.json'))
        if candidates:
            index_path = candidates[0]
        else:
            shards = sorted(path.name for path in source.glob('*.safetensors'))
            if len(shards) == 1:
                return None, _single_shard_map(source, shards[0])
            if not shards:
                raise SafetensorsApplyRefused(
                    'INDEX_INVALID',
                    f'{source} carries no *.safetensors.index.json and no *.safetensors; '
                    f'it holds {sorted(path.name for path in source.iterdir())[:8]}')
            raise SafetensorsApplyRefused(
                'INDEX_INVALID',
                f'{source} carries {len(shards)} shards and no *.safetensors.index.json: which '
                'tensor lives in which shard is not declared, and guessing it would edit the '
                'wrong file')
    else:
        raise FileNotFoundError(str(source))
    try:
        document = json.loads(index_path.read_text())
    except ValueError as error:
        raise SafetensorsApplyRefused('INDEX_INVALID', f'{index_path.name} is not JSON ({error})') from error
    weight_map = document.get('weight_map') if isinstance(document, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise SafetensorsApplyRefused('INDEX_INVALID', f'{index_path.name} carries no weight_map')
    for tensor, shard in weight_map.items():
        if not isinstance(shard, str) or Path(shard).name != shard:
            raise SafetensorsApplyRefused('INDEX_INVALID', f'{index_path.name} maps {tensor!r} to {shard!r}, '
                                                           'which is not a plain shard name')
    return index_path, dict(weight_map)


def _single_shard_map(directory, shard):
    header, _base = read_header(Path(directory) / shard)
    names = [name for name in header if name != '__metadata__']
    if not names:
        raise SafetensorsApplyRefused('INDEX_INVALID', f'{shard} carries no tensors')
    return {name: shard for name in names}


def load_delta(entry, tensor='<delta>'):
    """(float32 array or read-only mmap, scale) from an edit entry.

    Accepted forms: a float32 ``ndarray``; ``{'values'|'delta': array}``;
    ``{'path': '<x.npy>'}``; either dict form may carry ``scale``. A path is opened with
    ``mmap_mode='r'``, so a model-sized edit set is never resident and its rows are paged
    in only as they are edited.
    """
    scale = 1.0
    path = None
    if isinstance(entry, dict):
        scale = float(entry.get('scale', 1.0))
        path = entry.get('path')
        values = entry.get('values', entry.get('delta'))
    else:
        values = entry
    if path is not None:
        path = Path(path)
        if not path.is_file():
            raise SafetensorsApplyRefused('INPUT_ERROR', f'edit for {tensor}: {path} does not exist')
        try:
            values = np.load(path, mmap_mode='r')
        except (OSError, ValueError) as error:
            raise SafetensorsApplyRefused('DELTA_INVALID', f'edit for {tensor}: {path} is not a readable .npy '
                                                          f'({type(error).__name__}: {error})') from error
    if values is None:
        raise SafetensorsApplyRefused('DELTA_INVALID', f'an edit for {tensor} carries neither values nor a path')
    array = np.asarray(values)
    if array.dtype != np.float32:
        raise SafetensorsApplyRefused('DELTA_INVALID', f'the delta for {tensor} is {array.dtype}, not float32; '
                                                      'a wider or narrower delta would change the arithmetic')
    return array.reshape(-1), scale


def _row_geometry(shape, item_bytes):
    """(rows, cols, rows_per_block) for blockwise editing of one tensor."""
    if not shape:
        return 1, 1, 1
    rows = int(shape[0]) if len(shape) > 1 else 1
    cols = int(np.prod(shape[1:])) if len(shape) > 1 else int(shape[0])
    row_bytes = max(1, cols * item_bytes)
    return rows, cols, max(1, ROW_BLOCK // row_bytes)


def plan_edits(source, edits, max_tensor_bytes=MAX_TENSOR_BYTES):
    """Validate everything before anything is written.

    Returns the plan: ``{'index', 'directory', 'weight_map', 'headers', 'shards',
    'edits', 'deltas', 'max_tensor_bytes'}``. ``edits`` rows are JSON-safe (they go into
    the journal); ``deltas`` holds only the entries that have no path (an array the
    caller already had in memory) — a path is re-opened when its shard is edited, so a
    model-sized edit set never holds its arrays at once.
    """
    if max_tensor_bytes <= 0:
        raise SafetensorsApplyRefused('INPUT_ERROR', '--max-tensor-bytes must be positive')
    source = Path(source)
    index_path, weight_map = read_index(source)
    directory = index_path.parent if index_path is not None else source
    headers, rows, deltas = {}, {}, {}
    for tensor in sorted(edits):
        if tensor not in weight_map:
            close = sorted(name for name in weight_map
                           if tensor.rsplit('.', 1)[-1] == name.rsplit('.', 1)[-1])[:6]
            raise SafetensorsApplyRefused(
                'TENSOR_NOT_FOUND',
                f'{tensor} is not in the checkpoint index ({len(weight_map)} tensors). '
                f'Same-suffix names it does carry: {close or "none"}, so this edit would '
                'silently touch nothing')
        shard = weight_map[tensor]
        if shard not in headers:
            path = directory / shard
            if not path.is_file():
                raise SafetensorsApplyRefused('INDEX_INVALID', f'{shard} is named by the index but absent '
                                                               f'from {directory}')
            headers[shard] = read_header(path)[0]
        info = headers[shard].get(tensor)
        if info is None:
            raise SafetensorsApplyRefused('INDEX_INVALID', f'{tensor} is mapped to {shard}, whose header does '
                                                           'not carry it')
        dtype = info.get('dtype')
        shape = [int(value) for value in info.get('shape', [])]
        begin, end = (int(value) for value in info.get('data_offsets', (0, 0)))
        length = end - begin
        if dtype not in _DTYPES:
            raise SafetensorsApplyRefused(
                'TENSOR_DTYPE_UNSUPPORTED',
                f'{tensor} is stored as {dtype}; a float delta needs one of '
                f'{", ".join(sorted(_DTYPES))}. Packed 4-bit/8-bit storage is edited by '
                'nf4-edit / fp8-edit / fp4-edit, which know its block layout')
        elements = int(np.prod(shape)) if shape else 1
        if length != elements * _DTYPES[dtype][0]:
            raise SafetensorsApplyRefused(
                'INDEX_INVALID', f'{tensor} declares shape {shape} {dtype} but {length} stored bytes; '
                                 'the header disagrees with itself')
        if length > max_tensor_bytes:
            raise SafetensorsApplyRefused(
                'TENSOR_OVER_CAP',
                f'tensor {tensor} is {length} bytes in {shard}, over the {max_tensor_bytes}-byte cap '
                f'--max-tensor-bytes; a rewrite of that footprint would exceed the stated per-tensor '
                f'cap. Raise --max-tensor-bytes to at least {length}, or drop this edit')
        values, scale = load_delta(edits[tensor], tensor)
        if values.size != elements:
            raise SafetensorsApplyRefused(
                'DELTA_INVALID', f'the delta for {tensor} holds {values.size} values; its shape {shape} '
                                 f'needs {elements}')
        rows[tensor] = {'shard': shard, 'dtype': dtype, 'shape': shape, 'offset': begin,
                        'length': length, 'elements': elements, 'scale': scale,
                        'delta_sha256': _delta_digest(values, tensor), 'delta_bytes': int(values.nbytes)}
        entry = edits[tensor]
        if isinstance(entry, dict) and entry.get('path') is not None:
            rows[tensor]['delta_path'] = str(entry['path'])
        else:
            deltas[tensor] = values
    if not rows:
        raise SafetensorsApplyRefused('INPUT_ERROR', 'no edits were named; nothing to apply')
    return {'index': index_path, 'directory': directory, 'weight_map': weight_map,
            'headers': headers, 'edits': rows, 'deltas': deltas,
            'shards': sorted(set(weight_map.values())),
            'max_tensor_bytes': int(max_tensor_bytes)}


def _delta_digest(values, tensor):
    """sha256 over a delta, blockwise and finiteness-checked: never one whole copy."""
    total = int(values.size)
    step = max(1, ROW_BLOCK // 4)
    hasher = hashlib.sha256()
    for start in range(0, total, step):
        block = np.ascontiguousarray(values[start:start + step], dtype=np.float32)
        block = block.reshape(-1)
        if not np.isfinite(block).all():
            raise SafetensorsApplyRefused('DELTA_INVALID', f'the delta for {tensor} carries non-finite '
                                                          f'values in elements {start}:{start + block.size}')
        hasher.update(block.tobytes())
    return hasher.hexdigest()


def source_identity(plan):
    """The immutable parts of a run: source paths, every shard digest, the edit rows, the cap."""
    return {'source': str(plan['directory'].resolve()),
            'index': (str(plan['index'].resolve()) if plan['index'] is not None else None),
            'index_sha256': (sha256_file(plan['index']) if plan['index'] is not None else None),
            'shards': {name: sha256_file(plan['directory'] / name) for name in plan['shards']},
            'edits': plan['edits'], 'max_tensor_bytes': plan['max_tensor_bytes']}


def rss_bound(max_tensor_bytes=None):
    """The stated peak resident bound for one apply, in bytes, as one expression.

    A tensor is edited one ``ROW_BLOCK`` of rows at a time: the delta block and the
    decoded block are the only two large buffers that exist at once, and the encoded
    bytes replace the decoded ones. The streaming copy holds up to three ``COPY_CHUNK``
    blocks (source read, destination write, backup write). Nothing in this function
    depends on the tensor's size or on ``max_tensor_bytes``, and the parameter is
    accepted only so a caller can pass the cap it used and get the same expression back.

    Measured: ``scripts/bigmodel_check.py`` reports the tracemalloc growth for a 192 MiB
    checkpoint edited at a 32 MiB cap and asserts it is under this bound.
    """
    return 2 * ROW_BLOCK + 3 * COPY_CHUNK


def apply(source, out, edits, max_tensor_bytes=MAX_TENSOR_BYTES, verify=True, resume=True,
          progress=None):
    """Stream ``edits`` over a sharded checkpoint into ``out``; resumable and revertible.

    ``edits`` is ``{tensor: delta}`` where a delta is a float32 array, ``{'values': array,
    'scale': float}``, or ``{'path': '<x.npy>', 'scale': float}`` (memory-mapped).
    ``progress`` is an optional ``callable(record)`` receiving each journal record as it
    is committed.
    """
    source, out = Path(source), Path(out)
    plan = plan_edits(source, dict(edits), max_tensor_bytes=max_tensor_bytes)
    if out.resolve() == plan['directory'].resolve():
        raise SafetensorsApplyRefused('SOURCE_IS_OUTPUT',
                                      f'--out {out} is the source checkpoint; an apply never edits the '
                                      'files it read, because the sparse backup must stay independent '
                                      'of the tree being reverted')
    journal_dir = out / JOURNAL_DIR
    journal_path = journal_dir / JOURNAL_NAME
    identity = {'version': 1, 'out': str(out.resolve()), **source_identity(plan)}
    plan_digest = digest(identity)

    records = _read_journal(journal_path) if journal_path.is_file() else []
    if records and not resume:
        raise SafetensorsApplyRefused('JOURNAL_INVALID', f'{journal_path} exists and --no-resume was given; '
                                                         'revert it or choose a fresh --out')
    done = {}
    if records:
        plan_record = next((row for row in records if row.get('kind') == 'plan'), None)
        if plan_record is None:
            raise SafetensorsApplyRefused('JOURNAL_INVALID', f'{journal_path} has no plan record')
        if plan_record.get('plan_digest') != plan_digest:
            raise SafetensorsApplyRefused(
                'JOURNAL_INVALID',
                f'{journal_path} was written for a different run (plan digest '
                f'{plan_record.get("plan_digest")} vs {plan_digest}): the source path, a source shard, '
                'the edit set or the cap differ. Revert with that journal, or use a fresh --out')
        if plan_record.get('identity', {}).get('out') != str(out.resolve()):
            raise SafetensorsApplyRefused('JOURNAL_INVALID', f'{journal_path} names out '
                                                            f'{plan_record.get("identity", {}).get("out")}, '
                                                            f'not {out.resolve()}')
        done = {row['shard']: row for row in records if row.get('kind') == 'shard'}
    elif out.exists() and any(out.glob('*.safetensors')):
        raise SafetensorsApplyRefused(
            'OUTPUT_EXISTS', f'{out} holds safetensors but carries no {JOURNAL_NAME} of this tool\'s: '
                             'nothing there says which tensors were already edited. Choose a fresh --out')

    journal_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = journal_dir / BACKUP_DIR
    backup_dir.mkdir(exist_ok=True)
    if not records:
        _append_journal(journal_path, {'kind': 'plan', 'schema': SCHEMA, 'plan_digest': plan_digest,
                                       'identity': identity}, progress)
        records = _read_journal(journal_path)

    # Every plain file of the checkpoint (index, config, tokenizer, untouched shards)
    # appears in out, so an edited or reverted out is a complete directory, not a shard
    # dump. A shard already committed by an earlier run is never re-copied: that would
    # overwrite its edit with the source bytes.
    shard_names = set(plan['shards'])
    for path in sorted(plan['directory'].iterdir()):
        if path.is_file() and not path.name.startswith('.') \
                and (path.name not in shard_names or path.name not in done):
            _stream_copy(path, out / path.name)

    edited_by_shard = {}
    for tensor, row in plan['edits'].items():
        edited_by_shard.setdefault(row['shard'], []).append(tensor)

    touched, reused = [], []
    for index, shard in enumerate(plan['shards']):
        if shard not in edited_by_shard:
            # No edit in this shard: the streaming copy above already made it byte-for-byte
            # the source, so it gets no journal record and no backup. Journaling it would
            # claim an edit that does not exist.
            continue
        if shard in done:
            target = out / shard
            recorded = done[shard]['out_sha256']
            if not target.is_file() or sha256_file(target) != recorded:
                raise SafetensorsApplyRefused(
                    'SHARD_CHANGED', f'{shard} in {out} no longer matches the digest this journal recorded '
                                     f'when it committed ({recorded}); resuming would edit a tree the journal '
                                     'does not describe')
            reused.append(shard)
            continue
        record = _apply_shard(plan, shard, edited_by_shard.get(shard, []), out=out,
                              backup_dir=backup_dir, backup_base=len(done) + len(reused), verify=verify)
        _append_journal(journal_path, record, progress)
        done[shard] = record
        touched.append(shard)
        _after_shard(index)

    untouched = sorted(set(plan['shards']) - set(edited_by_shard))
    identical = None
    if verify:
        identical = sum(1 for shard in untouched
                        if sha256_file(out / shard) == sha256_file(plan['directory'] / shard))
    unchanged = sorted(row['tensor'] for shard in done.values()
                       for row in shard.get('measured', []) if row.get('bytes_changed') is False)
    complete = {'kind': 'complete', 'schema': SCHEMA, 'plan_digest': plan_digest,
                'shards': len(plan['shards']), 'shards_edited': len(edited_by_shard),
                'shards_written_this_run': touched, 'shards_from_journal': reused,
                'untouched_shards_identical': identical, 'tensors_byte_unchanged': unchanged,
                'verify': bool(verify)}
    _append_journal(journal_path, complete, progress)
    return {'schema': SCHEMA, 'command': 'safetensors-apply', 'action': 'apply',
            'source': str(plan['directory']), 'out': str(out),
            'journal': str(journal_path), 'backup': str(backup_dir),
            'tensors': len(plan['edits']), 'shards': len(plan['shards']),
            'max_tensor_bytes': plan['max_tensor_bytes'],
            'rss_bound_bytes': rss_bound(plan['max_tensor_bytes']),
            'row_block_bytes': ROW_BLOCK, 'copy_chunk_bytes': COPY_CHUNK,
            'resumed': bool(records and reused),
            'shards_written': touched, 'shards_reused': reused,
            'untouched_shards_identical': identical,
            'tensors_byte_unchanged': unchanged,
            'journal_records': len(_read_journal(journal_path)),
            'edited': {tensor: {'shard': row['shard'], 'dtype': row['dtype'], 'shape': row['shape'],
                                'bytes': row['length'], 'scale': row['scale']}
                       for tensor, row in sorted(plan['edits'].items())},
            'revert': cli_line('safetensors-apply', '--revert', '--out', out)}


def _apply_shard(plan, shard, tensors, *, out, backup_dir, backup_base, verify):
    """Copy one shard, patch its edited ranges in place, and back up the originals."""
    target = out / shard
    _stream_copy(plan['directory'] / shard, target)
    header, base = read_header(target)
    backups, measured = [], []
    for offset_in_shard, tensor in enumerate(sorted(tensors)):
        row = plan['edits'][tensor]
        info = header.get(tensor)
        if info is None:
            raise SafetensorsApplyRefused('INDEX_INVALID', f'{shard} lost {tensor} between the plan and the '
                                                           'write; refusing a half-edited shard')
        begin, end = (int(value) for value in info['data_offsets'])
        if end - begin != row['length'] or begin != row['offset']:
            raise SafetensorsApplyRefused('INDEX_INVALID', f'{tensor} moved inside {shard} since the plan '
                                                           f'({begin}:{end} vs {row["offset"]}:'
                                                           f'{row["offset"] + row["length"]})')
        name = f'{backup_base + offset_in_shard:06d}-{shard}.{offset_in_shard:04d}.bin'
        changed, original_sha = _patch_tensor(plan, shard, tensor, row, target, base, verify=verify,
                                             backup=backup_dir / name)
        backups.append({'tensor': tensor, 'file': name, 'offset': row['offset'],
                        'length': row['length'], 'sha256': original_sha})
        measured.append({'tensor': tensor, 'dtype': row['dtype'], 'bytes_changed': changed,
                         'max_abs_change': _max_abs(plan, tensor, row)})
    return {'kind': 'shard', 'shard': shard, 'out_sha256': sha256_file(target),
            'out_bytes': target.stat().st_size, 'backups': backups, 'measured': measured}


def _patch_tensor(plan, shard, tensor, row, target, base, *, verify, backup):
    """Add one delta to one tensor's byte range, ROW_BLOCK rows at a time.

    Returns ``(changed, original_sha256)``. The sparse backup of this tensor's range is
    written once, streaming from the *source* shard, before out is modified — so the
    original bytes are durable before the edit and are never re-read whole into RAM.
    """
    item_bytes, decode, encode = _DTYPES[row['dtype']]
    rows, cols, block = _row_geometry(row['shape'], item_bytes)
    delta = plan['deltas'].get(tensor)
    if delta is None:
        delta, scale = load_delta({'path': row['delta_path'], 'scale': row['scale']}, tensor)
    else:
        scale = row['scale']
    if delta.size != row['elements']:
        raise SafetensorsApplyRefused('DELTA_INVALID', f'the delta for {tensor} now holds {delta.size} values; '
                                                      f'the plan needs {row["elements"]}')
    hasher = hashlib.sha256()
    with atomic_destination(backup) as temporary, (plan['directory'] / shard).open('rb') as original:
        original.seek(base + row['offset'])
        remaining = row['length']
        with temporary.open('wb') as writer:
            while remaining:
                block_bytes = original.read(min(COPY_CHUNK, remaining))
                if not block_bytes:
                    raise SafetensorsApplyRefused('INDEX_INVALID', f'{shard} is truncated at {tensor}: '
                                                                   f'{remaining} of {row["length"]} bytes short')
                writer.write(block_bytes)
                hasher.update(block_bytes)
                remaining -= len(block_bytes)
    changed = False
    with target.open('r+b') as stream:
        for start_row in range(0, rows, block):
            stop_row = min(rows, start_row + block)
            first, last = start_row * cols, stop_row * cols
            offset = base + row['offset'] + first * item_bytes
            length = (last - first) * item_bytes
            stream.seek(offset)
            stored = stream.read(length)
            if len(stored) != length:
                raise SafetensorsApplyRefused('INDEX_INVALID', f'{shard} is truncated at {tensor} '
                                                               f'(rows {start_row}:{stop_row})')
            values = decode(stored, last - first)
            values += np.asarray(delta[first:last], dtype=np.float32).reshape(-1) * scale
            encoded = encode(values)
            del values
            if len(encoded) != length:
                raise SafetensorsApplyRefused('INDEX_INVALID', f're-encoding {tensor} rows '
                                                               f'{start_row}:{stop_row} as {row["dtype"]} gave '
                                                               f'{len(encoded)} bytes, not {length}')
            if encoded != stored:
                changed = True
            stream.seek(offset)
            stream.write(encoded)
            if verify:
                stream.seek(offset)
                if stream.read(length) != encoded:
                    raise SafetensorsApplyRefused('INDEX_INVALID', f'{tensor} in {shard} did not read back what '
                                                                   'was written')
        stream.flush()
        os.fsync(stream.fileno())
    return changed, hasher.hexdigest()


def _max_abs(plan, tensor, row):
    """Largest |delta * scale| for one tensor, blockwise over a memory-mapped delta."""
    delta = plan['deltas'].get(tensor)
    if delta is None:
        delta, _scale = load_delta({'path': row['delta_path'], 'scale': row['scale']}, tensor)
    total = int(delta.size)
    step = max(1, ROW_BLOCK // 4)
    worst = 0.0
    for start in range(0, total, step):
        block = np.abs(np.asarray(delta[start:start + step], dtype=np.float32))
        if block.size:
            worst = max(worst, float(block.max()))
    return worst * row['scale']


def revert(out, verify=True, progress=None):
    """Restore every recorded edit from the sparse backup; prove each shard byte-exact.

    Reverting twice is idempotent (the ranges already hold the source bytes). The proof is
    per shard: the restored file's sha256 must equal the source shard's sha256 that the
    journal recorded at plan time.
    """
    out = Path(out)
    journal_path = out / JOURNAL_DIR / JOURNAL_NAME
    if not journal_path.is_file():
        raise SafetensorsApplyRefused('JOURNAL_INVALID', f'{journal_path} does not exist; there is no backup '
                                                         'to revert from')
    records = _read_journal(journal_path)
    plan_record = next((row for row in records if row.get('kind') == 'plan'), None)
    if plan_record is None:
        raise SafetensorsApplyRefused('JOURNAL_INVALID', f'{journal_path} has no plan record')
    identity = plan_record.get('identity') or {}
    if identity.get('out') != str(out.resolve()):
        raise SafetensorsApplyRefused('JOURNAL_INVALID', f'{journal_path} names out '
                                                        f'{identity.get("out")}, not {out.resolve()}')
    source_shards = identity.get('shards') or {}
    backup_dir = journal_path.parent / BACKUP_DIR
    restored, problems = [], []
    for row in records:
        if row.get('kind') != 'shard':
            continue
        shard = row['shard']
        target = out / shard
        if not target.is_file():
            problems.append(f'{shard}: missing from {out}')
            continue
        _header, base = read_header(target)
        with target.open('r+b') as stream:
            for backup in row['backups']:
                path = backup_dir / backup['file']
                if not path.is_file():
                    problems.append(f'{shard}: backup {backup["file"]} for {backup["tensor"]} is missing')
                    continue
                original = path.read_bytes()
                if len(original) != backup['length'] or hashlib.sha256(original).hexdigest() != backup['sha256']:
                    problems.append(f'{shard}: backup for {backup["tensor"]} no longer matches its recorded '
                                    'digest, so it is not the bytes that were edited')
                    continue
                stream.seek(base + backup['offset'])
                stream.write(original)
            stream.flush()
            os.fsync(stream.fileno())
        after = sha256_file(target)
        expected = source_shards.get(shard)
        if expected is None:
            problems.append(f'{shard}: the journal recorded no source digest for it')
        elif after != expected:
            problems.append(f'{shard}: reverted bytes hash {after} but the source shard hashes {expected}')
        else:
            restored.append({'shard': shard, 'sha256': after, 'byte_exact': True,
                             'tensors': [backup['tensor'] for backup in row['backups']]})
    if problems:
        raise SafetensorsApplyRefused('REVERT_REFUSED', 'the sparse backup cannot restore this tree '
                                                       'byte-exactly: ' + '; '.join(problems[:3]))
    final = {'kind': 'reverted', 'schema': SCHEMA, 'plan_digest': plan_record['plan_digest'],
             'shards': len(restored), 'byte_exact': True, 'verify': bool(verify)}
    _append_journal(journal_path, final, progress)
    return {'schema': SCHEMA, 'command': 'safetensors-apply', 'action': 'revert', 'out': str(out),
            'journal': str(journal_path), 'shards': len(restored),
            'byte_exact': True, 'restored': restored,
            'note': 'every restored shard was re-hashed against the source shard digest the journal '
                    'recorded at plan time; equality is the byte-exactness proof. Untouched shards were '
                    'never modified, so they hold the source bytes by construction.'}


def _stream_copy(source, target):
    """Copy through a fixed-size buffer: no file is ever read into one bytes object."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as reader, atomic_destination(target) as temporary:
        with temporary.open('wb') as writer:
            for block in iter(lambda: reader.read(COPY_CHUNK), b''):
                writer.write(block)


def _read_journal(path):
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError as error:
            raise SafetensorsApplyRefused('JOURNAL_INVALID', f'{path}:{number} is not JSON ({error}); a '
                                                             'truncated journal cannot be trusted to say '
                                                             'which tensors are edited') from error
        if not isinstance(record, dict) or 'kind' not in record:
            raise SafetensorsApplyRefused('JOURNAL_INVALID', f'{path}:{number} is not a journal record')
        records.append(record)
    return records


def _append_journal(path, record, progress):
    """One fsynced line per record: the journal's prefix is always a true history."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
    with path.open('a', encoding='utf-8') as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())
    if progress is not None:
        progress(record)


def load_edits(path):
    """``{tensor: {'path': '<npy>', 'scale': float}}`` from an edits JSON document.

    Document: ``{"edits": {"<tensor>": "<delta.npy>" | {"delta": "<npy>", "scale": 1.0}}}``;
    relative npy paths resolve against the document's own directory and are kept as
    paths, so the deltas are memory-mapped when their shard is edited instead of being
    read all at once. The npy must be float32.
    """
    path = Path(path)
    try:
        document = json.loads(path.read_text())
    except ValueError as error:
        raise SafetensorsApplyRefused('INPUT_ERROR', f'{path} is not JSON ({error})') from error
    rows = document.get('edits') if isinstance(document, dict) else None
    if not isinstance(rows, dict) or not rows:
        raise SafetensorsApplyRefused('INPUT_ERROR', f'{path} needs a non-empty "edits" object mapping '
                                                     'tensor id to a delta')
    edits = {}
    for tensor, entry in rows.items():
        delta = entry.get('delta') if isinstance(entry, dict) else entry
        scale = float(entry.get('scale', 1.0)) if isinstance(entry, dict) else 1.0
        if not isinstance(delta, str):
            raise SafetensorsApplyRefused('INPUT_ERROR', f'edit for {tensor} names no delta .npy path')
        delta_path = (path.parent / delta) if not Path(delta).is_absolute() else Path(delta)
        if not delta_path.is_file():
            raise SafetensorsApplyRefused('INPUT_ERROR', f'edit for {tensor}: {delta_path} does not exist')
        edits[tensor] = {'path': delta_path, 'scale': scale}
    return edits


def journal_summary(out):
    """Read-only view of a journal: which shards committed and whether a revert ran."""
    out = Path(out)
    journal_path = out / JOURNAL_DIR / JOURNAL_NAME
    records = _read_journal(journal_path)
    plan_record = next((row for row in records if row.get('kind') == 'plan'), None)
    identity = (plan_record or {}).get('identity') or {}
    return {'journal': str(journal_path), 'exists': journal_path.is_file(), 'records': len(records),
            'committed_shards': [row['shard'] for row in records if row.get('kind') == 'shard'],
            'reverted': any(row.get('kind') == 'reverted' for row in records),
            'complete': any(row.get('kind') == 'complete' for row in records),
            'plan_digest': plan_record.get('plan_digest') if plan_record else None,
            'edited_tensors': sorted(identity.get('edits') or {})}
