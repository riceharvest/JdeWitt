# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded-RAM streaming apply: edit an artifact bigger than the host's memory.

``ggufio.edit_tensors`` builds each requantized tensor in RAM and then copies the
whole file; ``ggufio._patch_inplace`` reads one whole planned tensor into RAM. Both
are bounded by the tensor, not by the host — and a 100 B-parameter MoE carries single
tensors of several GB whose float32 decode is 7-19x the stored bytes for a K-quant.
This module is the third writer and its contract is a memory *bound*, not a file size:

    peak working set <= budget
        = max over planned tensors of
              one row-aligned tile of stored bytes
            + that tile decoded to float32
            + the codec's requantize scratch

For a delta edit the tile is a run of whole rows, so a tensor of any size streams
through a fixed window and the peak does not depend on it. A *projection* is not
row-separable — the delta at row r is ``-s a^T (a W)`` and reads every row of ``W`` —
so a projected tensor is read whole and its bound is one tensor. That is the honest
cost of the operator, not a limitation added here. Either way the bound is computed
before the first byte moves and a tensor that cannot fit refuses BY NAME AND SIZE
(``TENSOR_EXCEEDS_BUDGET``), never half-written.

Three things make the write recoverable, and they are why this is its own module
rather than a switch on the existing writers:

  * **A journal** (``<artifact>.stream.journal``): JSONL, one record per finished
    tensor carrying that tensor's pristine and patched sha256 and the backup's length
    after its ranges. A resume replays it, rehashes every recorded tensor to prove the
    write is still there, and skips exactly those tensors.
  * **A sparse backup** (``<artifact>.stream.revert``): the pre-edit bytes of the
    tiles that actually change, appended in the existing ``JWREVERT2`` format so
    ``jdewitt gguf-revert`` reads it unchanged. It is written BEFORE the bytes it
    protects, so a kill between the two leaves pristine bytes in the backup, never a
    patched tensor with no way back.
  * **A tail rollback on resume**: ranges appended after the last journal record
    belong to the tensor that was in flight. Resuming restores them (undoing the
    partial write), truncates the log to the recorded length and redoes that tensor
    from pristine bytes. Without it the resumed tile would be added on top of an
    already-edited tile, applying the delta twice.

Byte-exactness is not asserted, it is re-read: ``stream_revert`` writes every range
back, reads each one again and compares it to the backup, then rehashes the whole
artifact against the pristine digest the backup recorded.

Encoded bytes do not depend on the tile size — every codec here is block-local and a
block never straddles a tile — so the artifact is identical for any budget.
``tests/test_stream_apply.py`` pins that instead of trusting it.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import resource
import struct
import time
from pathlib import Path

import numpy as np

from .errors import StreamRefused
from .ggufio import (REVERT_LOG_END, REVERT_LOG_ENTRY, REVERT_LOG_MAGIC, SCALE_BAND,
                     _plan, _sha256, along_axis_factor, guard_edits,
                     reader_logical_shapes, sibling_bias_edits)

STREAM_SCHEMA = 'jdewitt-stream-apply-v1'
STREAM_VERSION = 1

# Measured peak heap per logical element for the exact sequence ``_stream_delta``
# runs (frombuffer+copy -> dequantize -> add delta -> requantize -> compare), by
# tracemalloc on the real path at 65,536 / 131,072 / 262,144 elements per tensor and
# taking the slope between the extremes. STREAMING.md carries the raw table and the
# command that reproduces it; each value here is that measured slope rounded UP, so a
# tile sized from it cannot overrun. F32/F16/BF16 cost more per element than a K-quant
# because their "blocks" are single elements and the codec widens each one to float32.
WORK_BYTES_PER_ELEMENT = {
    'Q2_K': 45, 'Q3_K': 35, 'Q4_0': 27, 'Q4_1': 23, 'Q4_K': 41, 'Q5_0': 42,
    'Q5_1': 38, 'Q5_K': 41, 'Q6_K': 56, 'Q8_0': 27, 'Q8_K': 22, 'F32': 13,
    'F16': 16, 'BF16': 24, 'F64': 33, 'I8': 25, 'I16': 26, 'I32': 28, 'I64': 32,
}
# A codec this build has no measurement for gets the widest number plus headroom, so
# an unknown type is slower to edit, never over budget.
DEFAULT_WORK_BYTES_PER_ELEMENT = 64
# The measured fixed term: interpreter and tracer bookkeeping that every tensor pays
# once, independent of its size (~265 KB across every codec measured). It is part of
# the stated bound because a bound that omits it is wrong for small tensors.
FIXED_WORK_BYTES = 320 << 10
# Resident growth the interpreter itself contributes and this writer cannot: lazily
# imported modules and allocator arenas that never return to the OS. Measured at
# 0.4-1.6 MB on the fixtures; 16 MiB is the allowance before a resident breach is
# called a real overrun rather than process overhead.
INTERPRETER_PROCESS_ALLOWANCE = 16 << 20

DEFAULT_BUDGET_BYTES = 256 << 20      # streaming is the default, not an opt-in
MIN_BUDGET_BYTES = 8 << 20            # a decoded row at 4096 wide needs ~0.2 MiB

JOURNAL_SUFFIX = '.stream.journal'
REVERT_SUFFIX = '.stream.revert'


# ---------------------------------------------------------------- measurement

def _proc_status(field):
    """One ``/proc/self/status`` size field in bytes, or None where /proc is absent."""
    try:
        with open('/proc/self/status', encoding='ascii') as handle:
            for line in handle:
                if line.startswith(field):
                    return int(line.split()[1]) * 1024
    except OSError:                                    # pragma: no cover - non-Linux
        return None
    return None                                        # pragma: no cover - non-Linux


def rss_bytes():
    """Current resident set size in bytes, or None where /proc is unavailable."""
    return _proc_status('VmRSS:')


def peak_rss_bytes():
    """High-water resident set size since process start, or None."""
    return _proc_status('VmHWM:')


def _data_bytes():
    """Private data-segment size: what ``RLIMIT_DATA`` caps on Linux 4.7+."""
    return _proc_status('VmData:')


class MemoryCap:
    """A hard working-set cap, the gate that enforces it, and a measurement.

    The hard cap is ``RLIMIT_DATA``: it is set to this process's current data segment
    plus the budget, so an allocation that would exceed the bound is refused BY THE
    KERNEL with ``MemoryError`` rather than quietly succeeding on a box with page cache
    to spare. That is what makes the bound hard — a tile size this module got wrong
    cannot be paid for, which is why the fixture-sized proof in
    ``tests/test_stream_apply.py`` cannot pass by accidentally loading a whole tensor.

    The measurement is resident growth (``VmRSS`` minus its start value). It is the
    cheap instrument and it is the one that must be used here: ``tracemalloc`` itself
    allocates a trace record per allocation, which lands in the same data segment
    ``RLIMIT_DATA`` caps, so enabling it inside a tight cap would measure the tracer
    and then die of it. The precise per-allocation peak is measured offline instead
    (``measure_allocations=True``, run without the cap; that is how
    ``WORK_BYTES_PER_ELEMENT`` was obtained — see STREAMING.md).

    ``observe`` gates on resident growth against ``budget + INTERPRETER_PROCESS_ALLOWANCE``
    — the stated bound plus the process overhead no writer can control — and records
    the peak. Resident growth is recorded per tensor and the peak kept, so a run that
    spikes on one tensor cannot average it away.
    """

    def __init__(self, budget_bytes, measure_allocations=False):
        self.budget = int(budget_bytes)
        if self.budget < MIN_BUDGET_BYTES:
            raise StreamRefused(
                'INPUT_ERROR',
                f'a {self.budget}-byte budget is below the {MIN_BUDGET_BYTES}-byte floor: one '
                f'decoded row plus the codec scratch for it already exceeds that, so every '
                f'tensor would refuse and nothing could be measured')
        self.baseline_rss = rss_bytes()
        self.baseline_data = _data_bytes()
        self.peak_rss = self.baseline_rss or 0
        self.peak_data = self.baseline_data or 0
        self.measure_allocations = bool(measure_allocations)
        self.baseline_traced = None
        self.peak_traced = 0
        self._started_tracer = False
        self._saved_limit = None
        self._rlimit_applied = False
        self._rlimit_was_enforced = False

    def __enter__(self):
        if self.measure_allocations:
            # Only for offline constant measurement: the tracer's own records live in
            # the data segment, so a caller tracing must not also install RLIMIT_DATA.
            try:
                import tracemalloc
                if not tracemalloc.is_tracing():
                    tracemalloc.start()
                    self._started_tracer = True
                self.baseline_traced = tracemalloc.get_traced_memory()[0]
            except Exception:                          # pragma: no cover - tracer unavailable
                self.measure_allocations = False
        if self.baseline_data is not None and not self.measure_allocations:
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
                # The cap is the budget this writer promises PLUS the interpreter's own
                # growth, the same two terms the `observe` gate uses. A cap of exactly
                # `budget` would be a cap of budget-minus-process-overhead, and a tile
                # sized correctly for `budget` would then die on the first byte of
                # interpreter overhead it did not allocate.
                cap = self.baseline_data + self.budget + INTERPRETER_PROCESS_ALLOWANCE
                if hard == resource.RLIM_INFINITY or cap < hard:
                    resource.setrlimit(resource.RLIMIT_DATA, (cap, hard))
                    self._saved_limit = (soft, hard)
                    self._rlimit_applied = True
                    self._rlimit_was_enforced = True
            except (ValueError, OSError):              # pragma: no cover - restricted box
                self._rlimit_applied = False
        return self

    def __exit__(self, *_exc):
        if self._rlimit_applied and self._saved_limit is not None:
            try:
                resource.setrlimit(resource.RLIMIT_DATA, self._saved_limit)
            except (ValueError, OSError):              # pragma: no cover - best effort
                pass
        self._rlimit_applied = False
        if self._started_tracer:                       # pragma: no cover - tracer teardown
            import tracemalloc
            tracemalloc.stop()
            self._started_tracer = False
        return False

    def observe(self, tensor):
        """Fold this tensor's usage into the peaks, and fail a real breach.

        A resident breach beyond the stated bound plus the interpreter allowance means
        the per-element constants or the tile arithmetic are wrong, which is a defect
        in the bound rather than a user error: the message names the tensor, the
        measured growth and what it was measured against, and the journal makes the run
        resumable once it is corrected.
        """
        if self.measure_allocations:
            try:
                import tracemalloc
                if tracemalloc.is_tracing():
                    _current, peak = tracemalloc.get_traced_memory()
                    # baseline is taken at tracer start; each tensor resets the peak, so
                    # the delta here is that tensor's own allocation high-water mark.
                    baseline = self.baseline_traced or 0
                    self.peak_traced = max(self.peak_traced, int(peak - baseline))
            except Exception:                          # pragma: no cover
                self.measure_allocations = False
        rss = rss_bytes()
        data = _data_bytes()
        if rss is not None:
            self.peak_rss = max(self.peak_rss, rss)
        if data is not None:
            self.peak_data = max(self.peak_data, data)
        if self.baseline_rss is None or rss is None:
            return
        used = rss - self.baseline_rss
        allowed = self.budget + INTERPRETER_PROCESS_ALLOWANCE
        if used > allowed:
            raise RuntimeError(
                f'memory bound breached while editing {tensor}: resident growth {used} bytes '
                f'over the {self.budget}-byte budget plus the {INTERPRETER_PROCESS_ALLOWANCE}-byte '
                f'interpreter allowance ({allowed}). The per-element scratch constant or the tile '
                f'arithmetic is wrong for this codec; the journal makes this run resumable once '
                f'it is corrected.')

    def report(self):
        """The measured numbers a caller compares against the stated bound."""
        rss_delta = None
        if self.baseline_rss is not None and self.peak_rss:
            rss_delta = self.peak_rss - self.baseline_rss
        traced = self.peak_traced if self.measure_allocations else None
        allowed = self.budget + INTERPRETER_PROCESS_ALLOWANCE
        return {'budget_bytes': self.budget,
                'baseline_rss_bytes': self.baseline_rss,
                'peak_rss_bytes': self.peak_rss if self.baseline_rss is not None else None,
                'peak_working_set_bytes': rss_delta,
                'traced_peak_bytes': traced,
                'interpreter_allowance_bytes': INTERPRETER_PROCESS_ALLOWANCE,
                'budget_with_allowance_bytes': allowed,
                'budget_respected': None if rss_delta is None else rss_delta <= allowed,
                'rlimit_data_enforced': self._rlimit_was_enforced}


# ---------------------------------------------------------------- tile layout

def _row_elements(shape):
    """Elements per row: the innermost dimension, or the whole vector for a 1-D."""
    return int(shape[-1]) if len(shape) >= 2 else int(shape[0])


def tile_layout(shape, n, els, work_per_element, budget_bytes):
    """The tile this tensor streams in, and why it is that size.

    ``row_aligned`` says whether the stored bytes are a whole number of block-aligned
    rows. ggml packs a tensor whose row is not a multiple of the block length as ONE
    flat run of blocks — ``blk.0.attn_gate.weight`` is ``[2048, 8]`` Q4_K and stores
    64 blocks, not 2048 rows of one — and then a row is not an addressable unit at
    all. The smallest unit that decodes is a padded row where rows exist and a single
    block where they do not, and the refusal is decided on that unit: if one row's
    decode cannot fit, no tiling of this tensor can, so it refuses here rather than
    discovering it after the write has begun.

    ``budget_bytes`` here is the budget left for per-element work, i.e. the caller has
    already deducted ``FIXED_WORK_BYTES``; see ``plan_stream``.
    """
    row = _row_elements(shape)
    padded = -(-row // els) * els
    if len(shape) >= 2:
        row_aligned = int(np.prod(shape[:-1])) * padded == n
    else:
        row_aligned = padded == n
    unit = padded if row_aligned else els
    unit_work = unit * work_per_element
    base = {'row_elements': row, 'row_aligned': bool(row_aligned),
            'unit_elements': int(unit), 'unit_work_bytes': int(unit_work)}
    if unit_work > budget_bytes:
        return {**base, 'tile_elements': 0, 'tile_bytes': 0, 'rows_per_tile': 0,
                'fits': False, 'whole_tensor': False}
    per_tile = (budget_bytes // work_per_element) // unit * unit
    tile = max(unit, per_tile)
    tile = min(n, tile) // els * els or min(n, els)
    return {**base, 'tile_elements': int(tile), 'tile_bytes': int(tile * work_per_element),
            'rows_per_tile': int(tile // padded) if row_aligned else None,
            'fits': True, 'whole_tensor': tile >= n}


# -------------------------------------------------------------------- journal

def _canonical(record):
    """One journal record's exact bytes, so its chain digest is reproducible."""
    body = {key: value for key, value in record.items() if key != 'chain'}
    return json.dumps(body, sort_keys=True, separators=(',', ':')).encode()


def _chain(previous, record):
    return hashlib.sha256(previous + _canonical(record)).hexdigest()


def plan_digest(plans, artifact_bytes):
    """A digest over what is being applied, not over how it is tiled.

    Two runs of the same edit agree here even at different budgets — the tiling is
    byte-invariant — and two runs of DIFFERENT edits cannot. That is what stops a
    resume from finishing somebody else's plan on top of half of this one.
    """
    digest = hashlib.sha256(b'jdewitt-stream-plan-v1')
    digest.update(struct.pack('<Q', int(artifact_bytes)))
    for entry in plans:
        kind = entry['kind']
        digest.update(struct.pack('<QQ', int(entry['offset']), int(entry['n_bytes'])))
        digest.update(entry['name'].encode() + b'\0' + entry['dtype'].encode()
                      + b'\0' + kind[0].encode())
        digest.update(struct.pack('<Q', int(entry['elements'])))
        if kind[0] == 'project':
            axis = np.ascontiguousarray(kind[1], dtype=np.float32).reshape(-1, kind[1].shape[-1]) \
                if np.ndim(kind[1]) > 1 else np.ascontiguousarray(kind[1], dtype=np.float32).reshape(1, -1)
            digest.update(struct.pack('<II', int(axis.shape[0]), int(axis.shape[1])))
            digest.update(axis.tobytes())
            digest.update((kind[2] or '').encode())
    return digest.hexdigest()


class Journal:
    """Append-only per-tensor done log with checksums and a tamper-evident chain.

    A record is appended only AFTER its tensor's bytes are on disk and hashed, so
    "the journal says done" and "the bytes are there" are one fact. The chain is
    seeded from the header line, so a record edited afterwards breaks every later
    digest and ``read_journal`` refuses instead of resuming a lie.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._handle = None
        self._previous = None

    def start(self, header):
        """Create the journal with its header line."""
        header = dict(header, kind='header', schema=STREAM_SCHEMA, version=STREAM_VERSION)
        raw = json.dumps(header, sort_keys=True, separators=(',', ':')).encode() + b'\n'
        self._handle = open(self.path, 'wb')
        self._handle.write(raw)
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._previous = hashlib.sha256(raw).digest()
        return self._previous.hex()

    def resume(self):
        """Reopen an existing journal for appending, continuing its chain."""
        lines = self.path.read_bytes().splitlines(True)
        self._handle = open(self.path, 'ab')
        if len(lines) == 1:
            self._previous = hashlib.sha256(lines[0]).digest()
        else:
            self._previous = bytes.fromhex(json.loads(lines[-1])['chain'])

    def append(self, record):
        if self._handle is None:
            raise RuntimeError('journal is not open for appending')
        record = dict(record)
        record['chain'] = _chain(self._previous, record)
        self._handle.write(json.dumps(record, sort_keys=True,
                                      separators=(',', ':')).encode() + b'\n')
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._previous = bytes.fromhex(record['chain'])
        return record['chain']

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False


def read_journal(path, next_command=None):
    """Header plus verified records; raises STREAM_JOURNAL_MISMATCH on any damage.

    ``next_command`` is threaded through every refusal here because they are all the
    same statement - this journal cannot be resumed - and the reader is stuck in the
    same place: a journal that is empty, torn, hand-edited, foreign or chained to
    nothing is cleared by starting the run on a journal of its own, and the line for
    that is handed back instead of leaving the reader to guess.
    """
    path = Path(path)
    if not path.is_file():
        raise StreamRefused('INPUT_ERROR', f'{path} is not a stream journal',
                            next_command=next_command)
    lines = path.read_bytes().splitlines()
    if not lines:
        raise StreamRefused('STREAM_JOURNAL_MISMATCH',
                            f'{path} is empty; there is nothing to resume',
                            next_command=next_command)
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise StreamRefused('STREAM_JOURNAL_MISMATCH',
                            f'{path} header is not JSON: {exc}',
                            next_command=next_command) from exc
    if header.get('schema') != STREAM_SCHEMA:
        raise StreamRefused(
            'STREAM_JOURNAL_MISMATCH',
            f'{path} is schema {header.get("schema")!r}, not {STREAM_SCHEMA!r}',
            next_command=next_command)
    previous = hashlib.sha256(lines[0] + b'\n').digest()
    records = []
    for index, line in enumerate(lines[1:], start=1):
        if not line.strip():
            continue
        torn = (index == len(lines) - 1)
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            if torn:
                # A killed writer can leave one half-written line. It is the LAST line, so
                # nothing after it claims anything, and the record it belonged to is the
                # tensor that was in flight — whose ranges the resume rolls back anyway.
                # Refusing here is what wedged a 27 GB artifact behind a journal that only
                # deleting by hand could clear.
                header['torn_tail'] = f'record {index} is incomplete ({exc})'
                break
            raise StreamRefused(
                'STREAM_JOURNAL_MISMATCH',
                f'{path} record {index} is not JSON ({exc}); the journal is torn or was '
                f'edited and cannot be resumed', next_command=next_command) from exc
        claimed = record.pop('chain', None)
        expected = _chain(previous, record)
        if claimed != expected:
            if torn:
                header['torn_tail'] = (f'record {index} ({record.get("tensor")!r}) fails its '
                                       f'chain digest and is the last line')
                break
            raise StreamRefused(
                'STREAM_JOURNAL_MISMATCH',
                f'{path} record {index} ({record.get("tensor")!r}) fails its chain digest: the '
                f'journal was edited after it was written, so what it says has moved cannot be '
                f'trusted', next_command=next_command)
        record['chain'] = claimed
        previous = bytes.fromhex(claimed)
        records.append(record)
    return header, records


# ----------------------------------------------------------------- revert log

def _read_ranges(handle, start):
    """Entries in an open JWREVERT2 log from ``start``: ({offset: blob}, end position).

    Keyed by offset so a tensor whose tile was backed up twice keeps the FIRST copy:
    the first copy is the only one guaranteed to be pristine.
    """
    handle.seek(start)
    ranges, end = {}, start
    while True:
        tag = handle.read(4)
        if not tag or tag == REVERT_LOG_END:
            return ranges, end
        if tag != REVERT_LOG_ENTRY:
            return ranges, end
        header = handle.read(12)
        if len(header) != 12:
            return ranges, end
        offset, length = struct.unpack('<QI', header)
        blob = handle.read(length)
        if len(blob) != length:
            return ranges, end
        ranges.setdefault(int(offset), blob)
        end = handle.tell()


def _revert_append(handle, offset, blob):
    """Append one pre-edit range, straight to the file.

    ``blob`` may be any buffer: it is written, not copied. The handle is opened
    unbuffered by ``stream_apply`` and this does one ``os.write`` per field, because a
    backup that sits in a ``BufferedReader`` when the process is killed is not a
    backup. A ``SIGKILL`` between the tile write and the journal record is exactly the
    case the sparse backup exists for, and a buffered append would lose the bytes that
    make the tensor revertible.
    """
    handle.write(REVERT_LOG_ENTRY + struct.pack('<QI', int(offset), len(blob)))
    handle.write(blob)


def tensor_sha256(source, offset, length, chunk=1 << 20):
    """sha256 of a byte range, in bounded chunks.

    ``source`` is a path or an open fd, and the read goes through ``os.pread`` rather
    than a buffered file object on purpose: the writer stores tiles with ``os.pwrite``,
    which bypasses a ``BufferedReader``'s cache, so a ``handle.read()`` here would
    happily return the pre-write bytes from the buffer and report a tensor as unchanged
    after it had been rewritten. ``pread`` on a shared fd sees the file.
    """
    fd = os.open(source, os.O_RDONLY) if isinstance(source, (str, Path)) else source
    close = fd is not source
    digest = hashlib.sha256()
    try:
        done = 0
        while done < length:
            piece = os.pread(fd, min(chunk, length - done), int(offset) + done)
            if not piece:
                raise ValueError(f'short read at byte {int(offset) + done}: '
                                 f'the artifact is truncated')
            digest.update(piece)
            done += len(piece)
    finally:
        if close:
            os.close(fd)
    return digest.hexdigest()


# ------------------------------------------------------------- the edit itself

def apply_kind(values, kind, name, scale=1.0, renormalize=False, allow_inversion=False):
    """Delta or projection applied to a decoded block, matching ``_patch_inplace``.

    Deliberately the same expressions as ``ggufio._patch_inplace`` — including the
    stacked-expert branch delegating to ``axis_delta`` — because two writers that
    disagree on which dimension an axis lives on produce two different models.
    ``tests/test_stream_apply.py`` pins the parity by comparing this path's bytes to
    the in-place writer's on one fixture rather than trusting the copy.
    """
    from .ggufio import axis_delta, guard_scale

    mode, payload, space = kind
    # The same band the batch writers enforce, checked before a block is touched: a
    # streamed write at scale 4.0 is the same inversion as a batch write at 4.0.
    if mode != 'delta':
        guard_scale(scale, payload, allow_inversion=allow_inversion, where=f'stream {name}')
    if mode == 'delta':
        return values + payload.reshape(-1)[:values.size].reshape(values.shape)
    if values.ndim == 1:
        if payload.ndim != 1:
            raise ValueError(f'{name}: a {payload.shape[0]}-direction subspace cannot project a '
                             f'vector tensor; a bias needs a single axis')
        edited = values - scale * payload * (payload @ values)
    elif values.ndim > 2:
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
    if renormalize and values.ndim >= 2:
        rows_before = np.linalg.norm(values, axis=1, keepdims=True)
        rows_after = np.linalg.norm(edited, axis=1, keepdims=True)
        edited = edited * (rows_before / np.maximum(rows_after, 1e-12))
    return edited


def _after_tensor(name, index):
    """Test seam: a hook between a durable journal record and the next tensor.

    Production does nothing here. ``tests/test_stream_apply.py`` replaces it in a
    child process with a real ``SIGKILL``, so the resume path is proven against a kill
    the process could not have caught or cleaned up after.
    """
    return None


def _after_tile(name, tile_index, tiles):
    """Test seam: a hook between two tiles of one tensor, i.e. mid-tensor.

    This is the harder kill: the tensor has some tiles written and no journal record
    yet. Production does nothing here; the test kills the process from it to prove the
    resume restores the in-flight tile from the backup before redoing the tensor,
    instead of adding the delta a second time.
    """
    return None


# --------------------------------------------------------------------- planning

def plan_stream(reader, edits, budget_bytes=DEFAULT_BUDGET_BYTES, scale=1.0,
                allow_inversion=False):
    """Validate every operand and every tile BEFORE the first byte moves.

    Returns one entry per planned tensor with its tile layout, or raises
    ``TENSOR_EXCEEDS_BUDGET`` naming every tensor that cannot be edited under the cap.
    A refusal here leaves the artifact untouched, which is the only refusal a
    streaming writer can afford: one raised mid-write would have to unwrite.
    """
    edits = dict(edits)
    edits.update(sibling_bias_edits(reader_logical_shapes(reader), edits))
    # The fixed term is deducted once, here, so every tile is sized from the budget
    # that is actually available for per-element work and the stated bound (below)
    # is the fixed term plus the largest tile's per-element cost.
    per_element_budget = max(MIN_BUDGET_BYTES // 8, int(budget_bytes) - FIXED_WORK_BYTES)
    entries, refused = [], []
    # Same guard as the batch writers, at plan time: the streamed path must refuse a
    # coefficient that inverts before the journal is even opened, or a 27 GB run writes
    # an inverted model one tile at a time and reports cos for it.
    guard_edits(edits, scale, allow_inversion=allow_inversion, where='gguf-stream-edit')
    for plan in _plan(reader, edits):
        (name, _tensor, dtype, bs, els, n, quantize, dequantize, offset,
         n_bytes, shape, kind) = plan
        work = WORK_BYTES_PER_ELEMENT.get(dtype, DEFAULT_WORK_BYTES_PER_ELEMENT)
        mode = kind[0]
        if mode == 'project':
            # A projection's delta at one row reads every row, so the tensor itself is
            # the smallest unit that can be edited; its bound is one tensor + scratch.
            fits = FIXED_WORK_BYTES + n * work <= budget_bytes
            layout = {'row_elements': _row_elements(shape), 'row_aligned': True,
                      'tile_elements': n, 'tile_bytes': int(n * work), 'rows_per_tile': None,
                      'fits': fits, 'whole_tensor': True,
                      'unit_elements': int(n), 'unit_work_bytes': int(n * work)}
        else:
            layout = tile_layout(shape, n, els, work, per_element_budget)
        if not layout['fits']:
            refused.append({'tensor': name, 'dtype': dtype, 'stored_bytes': int(n_bytes),
                            'elements': int(n), 'mode': mode,
                            'smallest_unit': 'tensor' if mode == 'project' else 'row',
                            'smallest_unit_elements': layout['unit_elements'],
                            'smallest_unit_bytes': int(FIXED_WORK_BYTES
                                                       + layout['unit_work_bytes'])})
        entries.append({'name': name, 'dtype': dtype, 'block_bytes': bs, 'block_elements': els,
                        'elements': n, 'quantize': quantize, 'dequantize': dequantize,
                        'offset': offset, 'n_bytes': n_bytes, 'shape': shape, 'kind': kind,
                        'layout': layout, 'work_bytes_per_element': work})
    if refused:
        detail = '; '.join(
            f'{row["tensor"]} ({row["dtype"]}, {row["stored_bytes"]} stored bytes, '
            f'{row["elements"]} elements) needs at least {row["smallest_unit_bytes"]} bytes to '
            f'edit one {row["smallest_unit"]}' for row in refused)
        raise StreamRefused(
            'TENSOR_EXCEEDS_BUDGET',
            f'{len(refused)} of {len(entries)} planned tensors cannot be edited inside the '
            f'{int(budget_bytes)}-byte budget: {detail}. Nothing was written. Raise --budget '
            f'above the largest figure above, or edit this artifact on a host with more RAM.')
    return entries


# -------------------------------------------------------------------- streaming

def _stream_delta(fd, mm, entry, delta, cap, backup):
    """One tensor, one tile at a time: read, decode, add, requantize, write, drop.

    ``MADV_DONTNEED`` after each tile is what keeps RSS bounded rather than address
    space: the pages this run read leave the resident set instead of staying until the
    file is closed, so a 60 GB artifact does not slowly become 60 GB of RSS.
    """
    offset = entry['offset']
    bs, els = entry['block_bytes'], entry['block_elements']
    quantize, dequantize = entry['quantize'], entry['dequantize']
    n, tile = entry['elements'], entry['layout']['tile_elements']
    changed, rms_sq, base_sq, written = 0, 0.0, 0.0, 0
    tiles = -(-n // tile)
    for tile_index, start in enumerate(range(0, n, tile)):
        count = min(tile, n - start)
        byte0 = start // els * bs
        nbytes = count // els * bs
        raw = np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=offset + byte0).copy()
        values = np.asarray(dequantize(raw, count), dtype=np.float32).reshape(-1)
        edited = values + delta[start:start + count]
        if not np.isfinite(edited).all():
            raise ValueError(f'edited tensor {entry["name"]} contains NaN/Inf')
        piece = np.asarray(quantize(np.ascontiguousarray(edited)), dtype=np.uint8).reshape(-1)
        if piece.size != nbytes:
            raise ValueError(f'requantized {entry["name"]}: tile produced {piece.size} bytes, '
                             f'expected {nbytes}')
        base_sq += float((values ** 2).sum())
        rms_sq += float((delta[start:start + count] ** 2).sum())
        if not np.array_equal(piece, raw):
            # Backup BEFORE the write it protects. Tile-granular on purpose: the backup
            # is then the edit's real footprint, not a second copy of the artifact.
            # Both writes take the buffer directly — ``tobytes()`` would allocate a
            # second copy of the whole tile and double this function's peak.
            _revert_append(backup, offset + byte0, raw)
            os.pwrite(fd, piece, offset + byte0)
            written += nbytes
            changed += int(np.count_nonzero(
                np.any(piece.reshape(-1, bs) != raw.reshape(-1, bs), axis=-1)))
        del raw, values, edited, piece
        _drop(mm, offset + byte0, nbytes)
        cap.observe(entry['name'])
        _after_tile(entry['name'], tile_index, tiles)
    mean_sq = base_sq / n if n else 0.0
    rms = (rms_sq / n) ** 0.5 if n else 0.0
    return {'changed_blocks': changed, 'rms_delta': rms,
            'relative_rms_delta': rms / mean_sq if mean_sq else 0.0,
            'bytes_written': written}


def _stream_whole(fd, mm, entry, cap, backup, scale, renormalize):
    """One tensor read whole: the honest bound for a projection, one tensor + scratch."""
    offset, n_bytes = entry['offset'], entry['n_bytes']
    raw = np.frombuffer(mm, dtype=np.uint8, count=n_bytes, offset=offset).copy()
    values = np.asarray(entry['dequantize'](raw, entry['elements']),
                        dtype=np.float32).reshape(entry['shape'])
    edited = apply_kind(values, entry['kind'], entry['name'], scale, renormalize)
    if not np.isfinite(edited).all():
        raise ValueError(f'edited tensor {entry["name"]} contains NaN/Inf')
    piece = np.asarray(entry['quantize'](np.ascontiguousarray(edited).reshape(-1)),
                       dtype=np.uint8).reshape(-1)
    if piece.size != n_bytes:
        raise ValueError(f'requantized {entry["name"]}: {piece.size} bytes, expected {n_bytes}')
    moved = float(((edited - values) ** 2).sum())
    sumsq = float((values ** 2).sum())
    bs = entry['block_bytes']
    changed = int(np.count_nonzero(
        np.any(piece.reshape(-1, bs) != raw.reshape(-1, bs), axis=-1)))
    written = 0
    if changed:
        _revert_append(backup, offset, raw)
        os.pwrite(fd, piece, offset)
        written = n_bytes
    del raw, values, edited, piece
    _drop(mm, offset, n_bytes)
    cap.observe(entry['name'])
    n = entry['elements']
    rms = (moved / n) ** 0.5 if n else 0.0
    mean_sq = sumsq / n if n else 0.0
    return {'changed_blocks': changed, 'rms_delta': rms,
            'relative_rms_delta': rms / mean_sq if mean_sq else 0.0,
            'bytes_written': written}


def _drop(mm, offset, length):
    """Ask the kernel to drop these file pages from the resident set."""
    if not hasattr(mm, 'madvise'):                    # pragma: no cover - non-Linux
        return
    try:
        mm.madvise(mmap.MADV_DONTNEED, offset, length)
    except (OSError, ValueError):                     # pragma: no cover - kernel-dependent
        pass


# ------------------------------------------------------------------------- apply

def _plan_layout(header):
    """tile_elements/whole_tensor per tensor, from the journal header's plan block."""
    layout = {}
    for row in header.get('plan') or []:
        if isinstance(row, dict) and row.get('tensor') is not None:
            layout[row['tensor']] = row
    return layout


def _resumed_row(record, header, reserved_rms=None):
    """One report row for a tensor a PREVIOUS run wrote, in the published shape.

    A resumed row used to be the raw journal record, which carries the digests and the
    byte counts but not the tile layout or the measured rms — so the document a resumed
    run printed violated its own schema (``$.tensors[0].tile_elements: required and
    missing``) and the command exited 1 having already done the edit. The layout is in
    the journal header and the rms is now in the record; a journal written before that
    field existed reports ``rms_delta: null`` with ``measured: false`` rather than
    inventing a number.
    """
    plan = _plan_layout(header).get(record.get('tensor'), {})
    row = {'tensor': record.get('tensor'), 'dtype': record.get('dtype'),
           'mode': record.get('mode'),
           'changed_blocks': int(record.get('changed_blocks') or 0),
           'bytes_written': int(record.get('bytes_written') or 0),
           'tile_elements': int(plan.get('tile_elements') or 0),
           'whole_tensor': bool(plan.get('whole_tensor')),
           'rms_delta': record.get('rms_delta'),
           'relative_rms_delta': record.get('relative_rms_delta'),
           'resumed': True,
           'measured': record.get('rms_delta') is not None,
           'patched_sha256': record.get('patched_sha256'),
           'pristine_sha256': record.get('pristine_sha256')}
    if reserved_rms is not None:
        row.update(reserved_rms)
    return row


def _already_applied(path, journal_path, revert_path, header, records, entries, started,
                     digest, recorded):
    """The document for a re-run of a run that ALREADY finished: nothing is written.

    This is the answer an agent that is unsure after any error needs, because
    ``--resume`` is the documented retry. Before it existed, resuming a finished run
    restored every backed-up range — undoing the edit — and then refused with a schema
    violation in its own document, leaving a journal that neither a plain re-run nor
    ``--no-resume`` could get past.
    """
    from .nextsteps import cli_line

    pristine = header.get('artifact_sha256')
    rows = [_resumed_row(record, header) for record in records if 'final' not in record]
    return {'schema': STREAM_SCHEMA, 'command': 'gguf-stream-edit', 'artifact': str(path),
            'in_place': True, 'bytes_unchanged': True,
            'already_applied': True, 'wrote_nothing': True,
            'artifact_bytes': path.stat().st_size,
            'original_sha256': pristine, 'patched_sha256': recorded,
            'tensors_planned': len(entries), 'tensors_edited': 0,
            'tensors_resumed': len(entries), 'resumed': True,
            'resume_tail_restored_ranges': 0,
            'journal': str(journal_path), 'revert_sidecar': str(revert_path),
            'tensors': rows,
            'memory': {'budget_bytes': int(header.get('budget_bytes') or 0),
                       'stated_bound_bytes': 0, 'measured_peak_bytes': None,
                       'bound_holds': None},
            'elapsed_s': round(time.time() - started, 3),
            'notes': [f'{journal_path.name} records this run as finished and {path.name} still '
                      f'hashes to its recorded patched digest {str(recorded)[:16]}, so there '
                      f'is nothing to resume and nothing was written. Re-running is safe and '
                      f'does not apply the edit twice.'],
            'next': [cli_line('gguf-stream-revert', path, revert_path)]}


def _write_revert_base(revert_path, pristine):
    """Create the revert log's HEADER, durably, before anything claims a base.

    The log starts with the magic and the pre-edit digest, and ``revert_base`` — the
    offset the first entry lands at — is exactly its length. ``stream_apply`` writes
    this page before it writes the journal, because the journal's header STATES that
    offset: written the other way round, a ``SIGKILL`` in the window left a journal
    claiming a base with no log behind it, and the next run refused with "the pre-edit
    bytes are gone", which was false — nothing had been written.

    ``fsync`` here is the whole point of the ordering: a header that is still in the
    page cache when the machine dies is not a captured base.
    """
    with open(revert_path, 'wb') as handle:
        handle.write(REVERT_LOG_MAGIC + bytes.fromhex(pristine))
        handle.flush()
        os.fsync(handle.fileno())


def _stale_journal_note(journal_path, state, artifact_sha256, observed):
    """What the caller cleared, and the two digests that made clearing it safe.

    A journal is only cleared when the artifact still hashes to the digest the journal
    itself recorded as pre-edit, so no written byte can be lost. The fact is reported
    rather than done quietly: a run that silently deleted a journal would be the same
    class of defect as one that silently kept a red.
    """
    return {'state': state, 'journal': str(journal_path),
            'cleared_because': ('the artifact still hashes to the pre-edit digest the journal '
                                'recorded, so no tensor was written and nothing can be lost by '
                                'starting this run fresh'),
            'artifact_sha256': artifact_sha256, 'observed': dict(observed)}


def stream_apply(path, edits, budget_bytes=DEFAULT_BUDGET_BYTES, revert_path=None,
                 journal_path=None, resume=True, scale=1.0, renormalize=False,
                 measure_allocations=False, allow_inversion=False):
    """Apply ``edits`` to ``path`` in place, one tensor at a time, under a hard cap.

    ``edits`` is the map ``ggufio.edit_tensors_inplace`` takes — ``{name: float32
    delta}`` or ``{name: (axis, space)}`` — so a caller switches writers without
    rebuilding its operands, and both produce the same bytes (pinned by test).

    ``budget_bytes`` caps the working set: the decoded tile, the codec scratch and the
    mmap window all fit inside it, and a tensor that cannot refuses by name and size
    before anything is written. ``revert_path`` and ``journal_path`` default beside
    the artifact; both are append-only and fsynced, so a ``SIGKILL`` between any two
    lines resumes.

    The report carries the measured numbers a caller compares against STREAMING.md: the
    per-tensor rows, the measured peak working set, the stated bound and whether the
    bound held. ``measure_allocations`` additionally traces allocations per tensor,
    which is how the per-element constants were measured; it must not be combined with
    the production globals' cap (see ``MemoryCap``), so it is a diagnostic-only switch.
    """
    from gguf import GGUFReader

    path = Path(path)
    if not path.is_file():
        raise ValueError(f'{path} does not exist')
    if not edits:
        raise ValueError('stream_apply needs at least one delta or projection')
    revert_path = Path(revert_path) if revert_path is not None else Path(str(path) + REVERT_SUFFIX)
    journal_path = (Path(journal_path) if journal_path is not None
                    else Path(str(path) + JOURNAL_SUFFIX))
    started = time.time()
    artifact_bytes = path.stat().st_size

    from .nextsteps import cli_line

    reader = GGUFReader(str(path))
    entries = plan_stream(reader, edits, budget_bytes, scale, allow_inversion)
    del reader
    # A DELTA IS NOT A DIRECTION TO SCALE. `--scale` multiplies a projection; on a
    # `--tensor NAME=DELTA.npy` map there is no axis, so the coefficient reaches no
    # arithmetic -- the old run with `--scale 2.0` produced the BYTE-IDENTICAL artifact
    # to `--scale 1.0` (2c5e5a59629d1c88 both) and still printed
    # `effective_along_axis_factor: -1.0`, the number that everywhere else means the
    # removal was inverted. So the coefficient only has a meaning when at least one
    # planned tensor is a projection; anything else refuses before the journal opens
    # rather than reporting a factor for bytes that did not move.
    has_axis = any(entry['kind'][0] in ('project', 'expert') for entry in entries)
    if not has_axis and float(scale) != 1.0:
        raise StreamRefused(
            'SETTING_INAPPLICABLE',
            f'--scale {float(scale):g} cannot be honoured on this run: every planned tensor '
            f'is an explicit delta ({len(entries)} of them), and a delta is added to the '
            f'stored weight rather than projected along a direction, so no axis exists for '
            f'a scale to multiply. Multiplying the delta by {float(scale):g} is a different '
            f'operand: pass --tensor NAME=<delta.npy> whose values are already scaled, or '
            f'edit a projection (--tensor NAME=AXIS.npy) where --scale is defined. Nothing '
            f'was written',
            next_command=cli_line('gguf-stream-edit', path, '--tensor', '<NAME=DELTA.npy>',
                                  '--scale', '1.0'))
    digest = plan_digest(entries, artifact_bytes)

    axis_factor = along_axis_factor(scale) if has_axis else None

    resuming = journal_path.is_file()
    done, previous_records, header = {}, [], None
    revert_base = 0
    discarded = None
    # A journal for another plan, another file, or a damaged one is not this run and
    # cannot be resumed: the way forward is a journal of its own. Built before the read
    # so every refusal on this path hands back the same runnable line.
    fresh_run = cli_line('gguf-stream-edit', path, '--tensor', '<NAME=DELTA.npy>',
                         '--journal', str(journal_path) + '.new',
                         '--revert', str(revert_path) + '.new')
    if resuming:
        header, previous_records = read_journal(journal_path, next_command=fresh_run)
        pristine = header.get('artifact_sha256')
        if header.get('plan_digest') != digest:
            raise StreamRefused(
                'STREAM_JOURNAL_MISMATCH',
                f'{journal_path} was written for a different edit of this artifact (plan '
                f'{str(header.get("plan_digest"))[:16]} != {digest[:16]}) or for a different '
                f'artifact. Resuming would finish somebody else\'s plan on top of half of this '
                f'one; point --journal at the run you mean to continue',
                next_command=fresh_run)
        if int(header.get('artifact_bytes', -1)) != artifact_bytes:
            raise StreamRefused(
                'STREAM_JOURNAL_MISMATCH',
                f'{path} is {artifact_bytes} bytes but the journal describes '
                f'{header.get("artifact_bytes")}; this is not the artifact the run edited',
                next_command=fresh_run)
        final = [record for record in previous_records if 'final' in record]
        if final:
            # The journal says this run FINISHED. There is nothing to resume: resuming
            # used to restore every backed-up range (its "in-flight tensor" base was the
            # log header, because the last record is the final one and carries no
            # revert_log_bytes), i.e. a plain `--resume` silently UNDID a completed edit.
            recorded = final[-1].get('patched_sha256')
            current = _sha256(path)
            if recorded is not None and current == recorded:
                return _already_applied(path, journal_path, revert_path, header,
                                        previous_records, entries, started, digest, recorded)
            if pristine is not None and current == pristine:
                # The run finished and the artifact is its PRE-EDIT file again: a revert
                # ran (a restore consumes the sidecar) or the edit was never landed. The
                # journal describes bytes this file no longer carries and blocks nothing,
                # so it is cleared rather than refused; the report says so.
                discarded = _stale_journal_note(
                    journal_path, 'finished-run-already-reverted', current,
                    {'recorded_patched_sha256': recorded, 'recorded_pristine_sha256': pristine})
                journal_path.unlink(missing_ok=True)
                resuming = False
            else:
                raise StreamRefused(
                    'STREAM_JOURNAL_MISMATCH',
                    f'{journal_path} records this run as FINISHED (patched sha256 '
                    f'{str(recorded)[:16]}) but {path} now hashes to {current[:16]}, which is '
                    f'neither that digest nor the pre-edit digest the journal recorded '
                    f'({(str(pristine)[:16] if pristine else "unrecorded")}). The artifact '
                    f'changed after the edit, so there is no run to resume and re-applying '
                    f'would edit bytes twice',
                    next_command=(cli_line('gguf-stream-revert', path, revert_path)
                                  if revert_path.is_file() else cli_line('gguf-inspect', path)))
        written = [record for record in previous_records if 'tensor' in record]
        if written and not resume:
            # A refusal that contradicted itself: it offered "re-run WITHOUT --no-resume"
            # and "revert this sidecar", and the sidecar it named may not exist. It now
            # names what the journal records and offers two moves that are both real.
            names = ', '.join(str(record.get('tensor')) for record in written[:6])
            more = '' if len(written) <= 6 else f' (+{len(written) - 6} more)'
            raise StreamRefused(
                'STREAM_JOURNAL_MISMATCH',
                f'{journal_path} describes a run that did NOT finish and {len(written)} '
                f'tensor(s) are already rewritten ({names}{more}), so starting over would '
                f're-apply the edit to bytes the journal says are done',
                next_command=cli_line('gguf-stream-edit', path, '--tensor', '<NAME=DELTA.npy>'))
        if not written and not revert_path.is_file():
            # THE WEDGE: the journal exists, a tensor is not written and the revert base
            # was never captured (writers before this one wrote the journal header FIRST,
            # so any kill in that window left a journal claiming a base that was never
            # there). Nothing can have moved, and the only question is whether this is
            # still the file the journal started on.
            current = _sha256(path)
            if pristine is not None and current == pristine:
                discarded = _stale_journal_note(
                    journal_path, 'journal-before-revert-base', current,
                    {'recorded_pristine_sha256': pristine,
                     'journal_revert_base': header.get('revert_base')})
                journal_path.unlink(missing_ok=True)
                resuming = False
            else:
                raise StreamRefused(
                    'STREAM_JOURNAL_MISMATCH',
                    f'{journal_path} records no written tensor and its revert base is missing, '
                    f'and {path} hashes to {current[:16]}, not the pre-edit digest the journal '
                    f'recorded ({(str(pristine)[:16] if pristine else "unrecorded")}), so this is '
                    f'not the file that run started on. This command wrote nothing',
                    next_command=cli_line('gguf-inspect', path))
    if resuming:
        for record in previous_records:
            if 'final' not in record:
                done[record['tensor']] = record
        # The last record can be the FINAL one, which carries no log offset: the base for
        # the tail rollback is the last offset ANY written tensor recorded.
        offsets = [int(record['revert_log_bytes']) for record in previous_records
                   if 'revert_log_bytes' in record]
        revert_base = (max(offsets) if offsets
                       else int(header.get('revert_base', len(REVERT_LOG_MAGIC) + 32)))
        # A record whose bytes no longer hash to what was written means the artifact
        # moved under the journal, so resuming would skip a tensor that is not edited.
        for record in previous_records:
            if 'final' in record:
                continue
            current = tensor_sha256(path, int(record['offset']), int(record['n_bytes']))
            if current != record['patched_sha256']:
                raise StreamRefused(
                    'STREAM_JOURNAL_MISMATCH',
                    f'{journal_path} records {record["tensor"]} as written with sha256 '
                    f'{record["patched_sha256"][:16]} but its bytes now hash to '
                    f'{current[:16]}; the artifact changed outside this run, so resuming '
                    f'would skip a tensor that is no longer edited',
                    next_command=cli_line('gguf-inspect', path))
        if not revert_path.is_file():
            # Bytes really were written and the copy that undoes them is gone. No jdewitt
            # command can conjure that copy back, so the line names the read that says
            # what this file is now; the message says where the bytes have to come from.
            written = [record.get('tensor') for record in previous_records if 'tensor' in record]
            raise StreamRefused(
                'STREAM_JOURNAL_MISMATCH',
                f'{journal_path} records {len(written)} rewritten tensor(s) '
                f'({", ".join(str(name) for name in written[:6])}) but {revert_path} does not '
                f'exist, so the pre-edit bytes of those ranges are gone and this run cannot be '
                f'reverted by this tool. Nothing was written by this command. Restore {path.name} '
                f'from its own source copy; do not re-run the edit on these bytes',
                next_command=cli_line('gguf-inspect', path))
        journal = Journal(journal_path)
        journal.resume()
    else:
        pristine = _sha256(path)
        journal = Journal(journal_path)
        # ORDER THAT MATTERS, and the reason this is written before `journal.start`:
        # the journal header states `revert_base`, so the revert log has to exist and be
        # durable FIRST. Written the other way round, a SIGKILL in the window between the
        # two left a journal claiming base 42 with no log to back it, and every later run
        # refused with a diagnosis ("the pre-edit bytes are gone") that was false.
        _write_revert_base(revert_path, pristine)
        journal.start({'artifact': str(path), 'artifact_bytes': artifact_bytes,
                       'artifact_sha256': pristine, 'budget_bytes': int(budget_bytes),
                       'plan_digest': digest, 'revert_base': len(REVERT_LOG_MAGIC) + 32,
                       'plan': [{'tensor': e['name'], 'offset': int(e['offset']),
                                 'n_bytes': int(e['n_bytes']),
                                 'tile_elements': e['layout']['tile_elements'],
                                 'whole_tensor': e['layout']['whole_tensor']}
                                for e in entries]})

    # Roll the in-flight tensor's partial writes back to pristine before redoing it:
    # its ranges sit AFTER the last recorded length, so restoring them and truncating
    # the log is what stops the resumed tile being added twice.
    tail_restored = 0
    if resuming:
        with open(revert_path, 'r+b') as backup:
            ranges, _end = _read_ranges(backup, revert_base)
            if ranges:
                with open(path, 'r+b') as target:
                    for at, blob in ranges.items():
                        os.pwrite(target.fileno(), blob, at)
                    os.fsync(target.fileno())
                tail_restored = len(ranges)
            backup.truncate(revert_base)
            backup.flush()
            os.fsync(backup.fileno())

    cap = MemoryCap(budget_bytes, measure_allocations=measure_allocations)
    rows, skipped = [], 0
    try:
        # The backup is opened UNBUFFERED. A killed run must find the pre-edit bytes of
        # every tile it already wrote on disk; a BufferedReader would hold them and lose
        # them with the process, which is the one failure the sparse backup exists for.
        with cap, open(path, 'r+b') as handle, open(revert_path, 'ab', buffering=0) as backup:
            mm = mmap.mmap(handle.fileno(), 0, access=mmap.MAP_SHARED)
            try:
                if hasattr(mm, 'madvise'):
                    mm.madvise(mmap.MADV_RANDOM)
                for index, entry in enumerate(entries):
                    name = entry['name']
                    if name in done:
                        rows.append(_resumed_row(done[name], header))
                        skipped += 1
                        continue
                    # Hash the tensor BEFORE it moves: this is the only record of what
                    # the resume must not re-edit, and post-write it would be the patch.
                    handle.flush()
                    pristine_tensor = tensor_sha256(handle.fileno(), entry['offset'],
                                                    entry['n_bytes'])
                    try:
                        import tracemalloc
                        if tracemalloc.is_tracing():
                            tracemalloc.reset_peak()
                    except Exception:              # pragma: no cover - tracer unavailable
                        pass
                    if entry['kind'][0] == 'delta':
                        result = _stream_delta(handle.fileno(), mm, entry,
                                               entry['kind'][1].reshape(-1), cap, backup)
                    else:
                        result = _stream_whole(handle.fileno(), mm, entry, cap, backup,
                                               scale, renormalize)
                    os.fsync(handle.fileno())
                    os.fsync(backup.fileno())
                    patched = tensor_sha256(handle.fileno(), entry['offset'], entry['n_bytes'])
                    record = {'seq': index, 'tensor': name, 'offset': int(entry['offset']),
                              'n_bytes': int(entry['n_bytes']), 'dtype': entry['dtype'],
                              'mode': entry['kind'][0], 'patched_sha256': patched,
                              'pristine_sha256': pristine_tensor,
                              'revert_log_bytes': int(backup.tell()),
                              'changed_blocks': result['changed_blocks'],
                              'bytes_written': result['bytes_written'],
                              # The fidelity numbers ride in the journal so a RESUMED run
                              # can report them instead of dropping the fields (which is
                              # what made its own document fail its own schema).
                              'rms_delta': result['rms_delta'],
                              'relative_rms_delta': result['relative_rms_delta']}
                    journal.append(record)
                    rows.append({**record, 'rms_delta': result['rms_delta'],
                                 'relative_rms_delta': result['relative_rms_delta'],
                                 'tile_elements': entry['layout']['tile_elements'],
                                 'whole_tensor': entry['layout']['whole_tensor'],
                                 'resumed': False, 'pristine_sha256': pristine_tensor})
                    _after_tensor(name, index)
            finally:
                try:
                    mm.close()
                except BufferError:                   # pragma: no cover - defensive
                    pass
        if path.stat().st_size != artifact_bytes:
            raise RuntimeError(
                f'{path} changed size during a streamed apply ({artifact_bytes} -> '
                f'{path.stat().st_size}); a streamed tile must keep its width')
        patched_sha256 = _sha256(path)
        with open(revert_path, 'ab', buffering=0) as backup:
            backup.write(REVERT_LOG_END + bytes.fromhex(patched_sha256))
            os.fsync(backup.fileno())
        journal.append({'seq': len(entries), 'final': True, 'patched_sha256': patched_sha256})
    finally:
        journal.close()

    measured = cap.report()
    bound = FIXED_WORK_BYTES + max(
        (entry['layout']['tile_elements'] * entry['work_bytes_per_element']
         for entry in entries), default=0)
    # The stated bound is what this writer allocates; the gate and the verdict add the
    # interpreter allowance the process pays regardless (see MemoryCap). `bound_holds`
    # is the honest question — did the run stay inside bound + allowance.
    peak = measured['peak_working_set_bytes']
    ceiling = bound + INTERPRETER_PROCESS_ALLOWANCE
    return {'schema': STREAM_SCHEMA, 'command': 'gguf-stream-edit', 'artifact': str(path),
            'in_place': True, 'bytes_unchanged': True, 'artifact_bytes': artifact_bytes,
            'original_sha256': pristine, 'patched_sha256': patched_sha256,
            'tensors_planned': len(entries), 'tensors_edited': len(rows) - skipped,
            'scale': float(scale), 'scale_band': list(SCALE_BAND),
            'allow_inverted_scale': bool(allow_inversion),
            # NULL on a delta-only run: there is no axis, so there is no along-axis factor
            # and printing one (0.0 at scale 1.0, -1.0 at scale 2.0) is a number about an
            # edit that does not exist. `scale_applied` says which of the two this is.
            'effective_along_axis_factor': axis_factor,
            'scale_applied': has_axis and float(scale) != 1.0,
            'tensors_resumed': skipped, 'resumed': bool(resuming),
            'resume_tail_restored_ranges': tail_restored,
            'journal': str(journal_path), 'revert_sidecar': str(revert_path),
            'tensors': [{key: row[key] for key in
                         ('tensor', 'dtype', 'mode', 'changed_blocks', 'bytes_written',
                          'tile_elements', 'whole_tensor', 'rms_delta', 'relative_rms_delta',
                          'resumed', 'patched_sha256', 'pristine_sha256') if key in row}
                        for row in rows],
            'memory': {**measured, 'stated_bound_bytes': int(bound),
                       'measured_peak_bytes': peak,
                       'bound_with_allowance_bytes': int(ceiling),
                       'bound_holds': None if peak is None else peak <= ceiling},
            # A journal this run cleared because it could not describe any written byte.
            # Null on the ordinary path, so a reader can tell "cleared a stale journal"
            # from "there was none" without reading prose.
            'stale_journal_discarded': discarded,
            'notes': (([f'{discarded["journal"]} described no written byte and was cleared '
                        f'before this run started ({discarded["state"]}); the artifact hashes '
                        f'to {str(discarded["artifact_sha256"])[:16]}, the pre-edit digest that '
                        f'journal recorded, so nothing was lost']
                       if discarded else [])
                      + ([] if has_axis else
                         ['no planned tensor is a projection, so this run has no axis: '
                          'effective_along_axis_factor answers null rather than a number '
                          'about an edit that was never made, and --scale is refused on this '
                          'path (SETTING_INAPPLICABLE) because it multiplies a projection'])),
            'elapsed_s': round(time.time() - started, 3)}


# ------------------------------------------------------------------------ revert

def stream_revert(path, revert_path, journal_path=None, *, force=False, dry_run=False,
                  keep_sidecar=False, lock_timeout=None):
    """Restore the pre-edit bytes, prove it, then land them by rename.

    The backup is the same ``JWREVERT2`` container ``gguf-revert`` reads, so this goes
    through :mod:`jdewitt.integrity` and gets the same guarantees as the batch revert:
    the container is validated before it is parsed (a truncated backup is
    ``SIDECAR_INCOMPLETE``, not a ``struct``/``zipfile`` traceback), the artifact's
    digest is classified against the backup's own two digests, the restored file is
    assembled in a temp beside the artifact and hashed, and only a digest equal to the
    recorded pristine one is renamed over the artifact. A restore that fails any of
    those leaves the artifact's bytes alone and KEEPS the backup.

    The list of ranges is not trusted either: it is the artifact digest that decides
    whether the restore is byte-exact, so a backup altered in transit cannot be
    "verified" by the ranges it altered.
    """
    from . import integrity
    from .locks import sidecar_lock
    from .nextsteps import cli_line

    path, revert_path = Path(path), Path(revert_path)
    if not path.is_file():
        raise ValueError(f'{path} does not exist')
    facts = integrity.scan_sidecar(revert_path, artifact=path,
                                   command='gguf-stream-revert')
    pristine = facts.get('pristine_sha256')
    lock = sidecar_lock(revert_path, timeout=lock_timeout).acquire()
    try:
        current = _sha256(path)
        state = integrity.classify(current, facts)
        base = {'schema': STREAM_SCHEMA, 'command': 'gguf-stream-revert',
                'artifact': str(path), 'revert_sidecar': str(revert_path),
                'format': facts['format'],
                'original_sha256': pristine or current,
                'restored_sha256': current,
                'patched_sha256': facts.get('patched_sha256'),
                'ranges_checked': int(facts['entries']), 'ranges_restored': 0,
                'complete': bool(facts['complete']), 'byte_exact': None,
                'artifact_state': state, 'forced': bool(force), 'dry_run': bool(dry_run),
                'atomic_replace': False, 'bytes_copied': 0,
                'already_reverted': False, 'ok': False, 'risks': [], 'next': [],
                'reader_impact': {
                    'atomic_replace': True,
                    'open_readers_see': 'the PRE-revert inode, permanently',
                    'bytes_not_reread': int(path.stat().st_size),
                    'reopen_required': True,
                    'detail': ('the restore lands by rename, so a process that already holds '
                               'this artifact open (a served mmap, an eval handle, a concurrent '
                               'reader) keeps its stale view of the pre-revert bytes and must '
                               'reopen the file to see them restored')}}
        if state == 'pre_patch':
            base.update({'byte_exact': True, 'already_reverted': True, 'ok': True,
                         'ranges_restored': 0})
            return base
        if state == 'unknown' and not force:
            raise StreamRefused(
                'STREAM_REVERT_NOT_EXACT',
                f'{path} hashes to {current[:16]}, and {revert_path} records pre_edit='
                f'{str(pristine)[:16]} patched={str(facts.get("patched_sha256"))[:16]}: this '
                f'artifact is neither, so it is partly reverted or foreign. Nothing was '
                f'written and the backup is kept. Re-run with --force to restore anyway (the '
                f'restored bytes are still verified against the recorded pristine digest '
                f'before they land), or restore the artifact from its own source copy',
                next_command=cli_line('gguf-stream-revert', path, revert_path, '--force'))
        if state == 'unknown':
            base['risks'].append({
                'code': 'STREAM_REVERT_NOT_EXACT', 'severity': 'high',
                'detail': f'--force restored over an artifact that matches neither digest '
                          f'({current[:16]})'})
        report = integrity.restore(path, revert_path, facts, expect_sha256=pristine,
                                   keep_sidecar=keep_sidecar or dry_run, atomic=True,
                                   land=not dry_run)
        reached = report['restored_sha256']
        base.update({'ranges_restored': report['regions_restored'],
                     'restored_sha256': reached,
                     'byte_exact': True if pristine is None else reached == pristine,
                     'atomic_replace': report['atomic'],
                     'bytes_copied': report['bytes_copied'],
                     'ok': True})
        if journal_path is not None and not dry_run and report['sidecar_consumed']:
            Path(journal_path).unlink(missing_ok=True)
        if report['sidecar_kept']:
            base['next'] = [f'python -m jdewitt.cli gguf-stream-revert {path} {revert_path} '
                            f'--dry-run']
        return base
    finally:
        lock.release()
