# SPDX-License-Identifier: AGPL-3.0-only
"""Requantize one in-place patch across tensors, in parallel.

The four-arms-under-three-minutes gate is requant-bound, not I/O-bound. On the
pinned Spark 1.7B Q4_K_M the writer requantizes the whole footprint and the codec
costs most of an arm's wall clock while dequant is 0.0 s once P2b's base cache is
warm (verification/p2/bench-cache.json). Serial arms cannot be made cheaper by
caching; they have to run concurrently.

How the split works. The parent validates every operand and then hands the pool
one TENSOR per task; the workers pull tasks as they finish, so a slow tensor
delays only its own task instead of a fixed group of three. Each worker:

  * parses the header itself once (``parse_gguf_header``: tensor records only,
    ~0.5 s on a 262k-token vocab, versus ~5 s for ``GGUFReader`` walking the
    tokenizer arrays) and refuses a plan whose offset disagrees with its own read;
  * opens its own read handle on the artifact and its own ``DequantBases`` on the
    same directory (atomic replaces make concurrent miss writes safe);
  * dequantizes, applies, requantizes its own tensor and returns its changed tile
    bytes.

No worker ever writes the artifact, and no mmap or writable handle is shared: the
parent is the only writer. A worker that raises leaves the file untouched, so a
failed task cannot leave a partial artifact (there is nothing to restore because
nothing moved). The parent then writes the tiles, reads each pre-patch tile back
for the revert sidecar, proves the first tile of every changed tensor, and builds
the same sidecar the serial writer builds.

The bytes are the serial writer's bytes: there is one ``_edit_tensor``
implementation, the codec sees the same blocks, and quantization is block-local,
so task boundaries and tile sizes cannot change what is emitted. ``--jobs 1``
does not enter this module at all.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

# Installed in the parent and inherited through fork, so the plans (and any delta
# payload) are never pickled to a worker; only a worker's changed tile bytes
# travel back.
_TASK: dict = {}
# Per-process resources: one header read, one read handle, one cache, built by the
# pool initializer and reused by every task that worker takes.
_WORKER: dict = {}


def default_jobs() -> int:
    """The default worker count: the box's cores, capped at 16.

    The codec is numpy over 1 MB tiles, so more than 16 workers on a 16-core
    machine only buys SMT siblings of cores that are already saturated.
    """
    return max(1, min(16, os.cpu_count() or 1))


def partition(plans, jobs: int) -> list[list[dict]]:
    """Split plans into at most ``jobs`` groups, balanced by n_bytes.

    Longest-processing-time first against the least loaded group. ``run_edits``
    schedules one tensor per task instead (dynamic balance); this static form is
    what a caller that must keep tensors together (or a test of the balance) uses.
    """
    count = max(1, min(int(jobs), len(plans)))
    groups, loads = [[] for _ in range(count)], [0] * count
    for plan in sorted(plans, key=lambda p: -int(p['n_bytes'])):
        target = min(range(count), key=lambda i: loads[i])
        groups[target].append(plan)
        loads[target] += int(plan['n_bytes'])
    return [sorted(group, key=lambda p: p['index']) for group in groups if group]


def _init_worker(path: str, cache_root) -> None:
    """One header read, one read handle and one base cache per worker process."""
    from . import ggufio

    header = ggufio.parse_gguf_header(path)
    offsets = {(info['name'].decode() if isinstance(info['name'], bytes) else info['name']):
               header['data_base'] + int(info['offset']) for info in header['infos']}
    _WORKER.clear()
    _WORKER.update({'offsets': offsets, 'handle': open(path, 'rb'),
                    'cache': None if cache_root is None else ggufio.DequantBases(cache_root),
                    'dequant_s': 0.0, 'requant_s': 0.0,
                    'dequant_calls': 0, 'requant_calls': 0})


def _close_worker() -> None:
    handle = _WORKER.get('handle')
    if handle is not None and not handle.closed:
        handle.close()
    _WORKER.clear()


def _timed(fn, key: str):
    """Wrap a codec callable so the worker can report the seconds it spent.

    merge_bench's PhaseClock lives in the parent, so a forked worker's ticks never
    reach it; timing here and sending the seconds back keeps an arm row's
    dequant/requant honest for --jobs > 1 (they become sums across workers: work
    done, not elapsed).
    """
    def wrapped(*args):
        start = time.perf_counter()
        out = fn(*args)
        _WORKER[key + '_s'] += time.perf_counter() - start
        _WORKER[key + '_calls'] += 1
        return out
    return wrapped


def _run_tensor(index: int) -> dict:
    """Edit one tensor; return its row, this task's codec seconds and cache delta."""
    from . import ggufio
    from .quants import CODECS

    task = _TASK
    spec = task['plans'][index]
    at = _WORKER['offsets'].get(spec['name'])
    if at != int(spec['offset']):
        # The worker read the header itself; a disagreement is a stale plan or a
        # file that moved under us, and either one means these byte ranges are not
        # the ones the parent validated.
        raise RuntimeError(
            f"{spec['name']}: plan offset {spec['offset']} but this worker's own "
            f"header read says {at}; refusing to edit a range that moved")
    handle = _WORKER['handle']
    handle.seek(int(spec['offset']))
    raw = handle.read(int(spec['n_bytes']))
    if len(raw) != int(spec['n_bytes']):
        raise ValueError(f"{spec['name']}: short read at byte {spec['offset']} "
                         f"(truncated artifact?)")
    cache = _WORKER['cache']
    before = {'dequant_s': _WORKER['dequant_s'], 'requant_s': _WORKER['requant_s'],
              'dequant_calls': _WORKER['dequant_calls'],
              'requant_calls': _WORKER['requant_calls'],
              'hits': len(cache.hit_keys) if cache is not None else 0,
              'misses': len(cache.miss_keys) if cache is not None else 0,
              'hit_keys': set(cache.hit_keys) if cache is not None else set(),
              'miss_keys': set(cache.miss_keys) if cache is not None else set(),
              'cache_seconds': cache.dequant_seconds if cache is not None else 0.0}
    _block_bytes, _block_els, quantize, dequantize = CODECS[spec['dtype']]
    quantize = _timed(quantize, 'requant')
    dequantize = _timed(dequantize, 'dequant')
    if task.get('op') == 'copy':
        # Out-of-place writer: no sidecar, every edited tensor is written whole,
        # so the full new bytes go back to the parent.
        new_raw, changed_blocks, rms, relative = ggufio._copy_edit_tensor(
            raw, spec['name'], spec['dtype'], spec['bs'], spec['els'], spec['n'],
            spec['shape'], spec['kind'], 0, spec['n_bytes'], task['scale'],
            task['renormalize'], quantize, dequantize, cache)
        row = {'index': int(spec['index']), 'name': spec['name'], 'new_raw': new_raw,
               'changed_blocks': int(changed_blocks), 'rms_delta': rms,
               'relative_rms_delta': relative}
    else:
        new_raw, changed, rms, mean_sq, hit = ggufio._edit_tensor(
            raw, spec['name'], spec['dtype'], spec['bs'], spec['els'], spec['n'],
            spec['shape'], spec['kind'], task['scale'], task['renormalize'], quantize,
            dequantize, dequant_cache=cache)
        row = {'index': int(spec['index']), 'name': spec['name'],
               'changed_blocks': int(changed.sum()), 'rms': rms, 'mean_sq': mean_sq,
               'cache_hit': hit,
               'tiles': ggufio._changed_tiles(new_raw, changed, spec['bs'], spec['els'],
                                              spec['n'] // spec['els'])}
    row['timings'] = {
        'dequant_s': _WORKER['dequant_s'] - before['dequant_s'],
        'requant_s': _WORKER['requant_s'] - before['requant_s'],
        'dequant_calls': _WORKER['dequant_calls'] - before['dequant_calls'],
        'requant_calls': _WORKER['requant_calls'] - before['requant_calls'],
    }
    if cache is not None:
        row['cache'] = {
            'hits': len(cache.hit_keys) - before['hits'],
            'misses': len(cache.miss_keys) - before['misses'],
            'dequant_seconds': cache.dequant_seconds - before['cache_seconds'],
            'hit_keys': cache.hit_keys - before['hit_keys'],
            'miss_keys': cache.miss_keys - before['miss_keys'],
        }
    return row


def _empty_timings() -> dict:
    return {'dequant_s': 0.0, 'requant_s': 0.0, 'dequantize_calls': 0,
            'quantize_calls': 0, 'parallel_s': 0.0}


def _empty_counts() -> dict:
    return {'hits': 0, 'misses': 0, 'dequant_seconds': 0.0,
            'hit_keys': set(), 'miss_keys': set()}


def run_edits(path, plans, jobs: int, scale: float = 1.0, renormalize: bool = False,
              cache_root=None, op: str = 'inplace') -> dict:
    """Edit every plan in a fork pool of at most ``jobs`` workers.

    ``op`` selects the writer whose per-tensor arithmetic the workers run:
    'inplace' (changed tiles back to the parent, which writes and builds the
    sidecar) or 'copy' (whole edited tensors back to the parent, which writes the
    out-of-place copy). Returns {'rows': [row per plan, in plan order], 'cache':
    summed counters or None, 'workers': pool size, 'timings': summed codec
    seconds (work done) and the pool phase's wall clock}. Raises if any task
    raises: the caller has not written a byte at that point.
    """
    if not plans:
        return {'rows': [], 'cache': None, 'workers': 0, 'timings': _empty_timings()}
    workers = max(1, min(int(jobs), len(plans)))
    cache_root = str(cache_root) if cache_root is not None else None
    _TASK.clear()
    _TASK.update({'plans': plans, 'scale': scale, 'renormalize': renormalize, 'op': op})
    started = time.perf_counter()
    try:
        try:
            context = mp.get_context('fork')
        except ValueError:
            context = None
        if workers == 1 or context is None:
            # No fork (Windows), or a single tensor: run the same per-tensor code
            # here. Slower, never different.
            _init_worker(str(path), cache_root)
            try:
                rows = [_run_tensor(index) for index in range(len(plans))]
            finally:
                _close_worker()
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                     initializer=_init_worker,
                                     initargs=(str(path), cache_root)) as pool:
                rows = list(pool.map(_run_tensor, range(len(plans)), chunksize=1))
    finally:
        _TASK.clear()
    parallel_s = time.perf_counter() - started
    rows.sort(key=lambda row: row['index'])
    timings, counts = _empty_timings(), None
    timings['parallel_s'] = round(parallel_s, 3)
    for row in rows:
        clock = row.pop('timings', {})
        timings['dequant_s'] += float(clock.get('dequant_s', 0.0))
        timings['requant_s'] += float(clock.get('requant_s', 0.0))
        timings['dequantize_calls'] += int(clock.get('dequant_calls', 0))
        timings['quantize_calls'] += int(clock.get('requant_calls', 0))
        cache = row.pop('cache', None)
        if cache is None:
            continue
        if counts is None:
            counts = _empty_counts()
        counts['hits'] += int(cache['hits'])
        counts['misses'] += int(cache['misses'])
        counts['dequant_seconds'] += float(cache['dequant_seconds'])
        counts['hit_keys'] |= cache['hit_keys']
        counts['miss_keys'] |= cache['miss_keys']
    return {'rows': rows, 'cache': counts, 'workers': workers, 'timings': timings}
