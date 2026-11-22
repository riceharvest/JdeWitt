# SPDX-License-Identifier: AGPL-3.0-only
"""Requantize one in-place patch across disjoint tensor groups, in parallel.

The four-arms-under-three-minutes gate is requant-bound, not I/O-bound. On the
pinned Spark 1.7B Q4_K_M the writer requantizes 279.9M parameters for the 36-tensor
footprint and the codec costs ~1.2 us/param, so one arm spends ~175 s in
``quantize`` alone (verification/p2/bench-cache.json: requant_s 163-182 per arm)
while dequant is 0.0 s once P2b's base cache is warm. Serial arms cannot be made
cheaper by caching; they have to run concurrently.

How the split works. The parent validates every operand, then hands each worker a
DISJOINT group of tensors, balanced by byte size. A worker:

  * parses the header itself (``parse_gguf_header``: tensor records only, ~0.5 s
    on a 262k-token vocab, versus ~5 s for ``GGUFReader`` walking the tokenizer
    arrays) and refuses a plan whose offset disagrees with its own read;
  * opens its own read handle on the artifact and its own ``DequantBases`` on the
    same directory (atomic replaces make concurrent miss writes safe);
  * dequantizes, applies, requantizes its own tensors only, and returns the
    changed tile bytes.

No worker ever writes the artifact, and no mmap or writable handle is shared: the
parent is the only writer. A worker that raises leaves the file untouched, so a
failed group cannot leave a partial artifact (there is nothing to restore because
nothing moved). The parent then writes the tiles, reads each pre-patch tile back
for the revert sidecar, proves the first tile of every changed tensor, and builds
the same sidecar the serial writer builds.

The bytes are the serial writer's bytes: there is one ``_edit_tensor``
implementation, the codec sees the same blocks, and quantization is block-local,
so group boundaries and tile sizes cannot change what is emitted. ``--jobs 1``
does not enter this module at all.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

# The pool state is installed in the parent and inherited through fork, so a
# delta payload (a whole float32 tensor) is never pickled to a worker; only the
# worker's changed tile bytes travel back. Results are tiny by comparison.
_TASK: dict = {}


def default_jobs() -> int:
    """The default worker count: the box's cores, capped at 16.

    The codec is numpy over 1 MB tiles, so more than 16 workers on a 16-core
    machine only buys SMT siblings of cores that are already saturated.
    """
    return max(1, min(16, os.cpu_count() or 1))


def partition(plans, jobs: int) -> list[list[dict]]:
    """Split plans into at most ``jobs`` groups, balanced by n_bytes.

    Longest-processing-time first against the least loaded group: the footprint
    mixes 4.2M-param attention projections with 13.6M-param ffn_down tensors, and
    an unweighted round-robin would make one worker do twice the others' work.
    """
    count = max(1, min(int(jobs), len(plans)))
    groups, loads = [[] for _ in range(count)], [0] * count
    for plan in sorted(plans, key=lambda p: -int(p['n_bytes'])):
        target = min(range(count), key=lambda i: loads[i])
        groups[target].append(plan)
        loads[target] += int(plan['n_bytes'])
    return [sorted(group, key=lambda p: p['index']) for group in groups if group]


def _run_group(group_index: int) -> dict:
    """Edit one worker's group; returns its rows and cache counters."""
    task = _TASK
    from . import ggufio
    from .quants import CODECS

    path = task['path']
    scale, renormalize = task['scale'], task['renormalize']
    op = task.get('op', 'inplace')
    header = ggufio.parse_gguf_header(path)
    absolute = {(info['name'].decode() if isinstance(info['name'], bytes) else info['name']):
                header['data_base'] + int(info['offset']) for info in header['infos']}
    cache = None if task['cache_root'] is None else ggufio.DequantBases(task['cache_root'])
    rows = []
    with open(path, 'rb') as handle:
        for spec in task['groups'][group_index]:
            at = absolute.get(spec['name'])
            if at != int(spec['offset']):
                # The worker read the header itself; a disagreement is a stale
                # plan or a file that moved under us, and either one means its
                # byte ranges are not the ones the parent validated.
                raise RuntimeError(
                    f"{spec['name']}: plan offset {spec['offset']} but this worker's own "
                    f"header read says {at}; refusing to edit a range that moved")
            handle.seek(int(spec['offset']))
            raw = handle.read(int(spec['n_bytes']))
            if len(raw) != int(spec['n_bytes']):
                raise ValueError(f"{spec['name']}: short read at byte {spec['offset']} "
                                 f"(truncated artifact?)")
            _block_bytes, _block_els, quantize, dequantize = CODECS[spec['dtype']]
            if op == 'copy':
                # Out-of-place writer: no sidecar, every edited tensor is written
                # whole, so the full new bytes go back to the parent.
                new_raw, changed_blocks, rms, relative = ggufio._copy_edit_tensor(
                    raw, spec['name'], spec['dtype'], spec['bs'], spec['els'], spec['n'],
                    spec['shape'], spec['kind'], 0, spec['n_bytes'], scale, renormalize,
                    quantize, dequantize, cache)
                rows.append({'index': int(spec['index']), 'name': spec['name'],
                             'new_raw': new_raw, 'changed_blocks': int(changed_blocks),
                             'rms_delta': rms, 'relative_rms_delta': relative})
                continue
            new_raw, changed, rms, mean_sq, hit = ggufio._edit_tensor(
                raw, spec['name'], spec['dtype'], spec['bs'], spec['els'], spec['n'],
                spec['shape'], spec['kind'], scale, renormalize, quantize, dequantize,
                dequant_cache=cache)
            rows.append({'index': int(spec['index']), 'name': spec['name'],
                         'changed_blocks': int(changed.sum()), 'rms': rms, 'mean_sq': mean_sq,
                         'cache_hit': hit,
                         'tiles': ggufio._changed_tiles(
                             new_raw, changed, spec['bs'], spec['els'],
                             spec['n'] // spec['els'])})
    counts = None
    if cache is not None:
        report = cache.report()
        counts = {'hits': report['cache_hits'], 'misses': report['cache_misses'],
                  'dequant_seconds': cache.dequant_seconds,
                  'hit_keys': cache.hit_keys, 'miss_keys': cache.miss_keys}
    return {'rows': rows, 'cache': counts, 'plan_names': None}


def run_edits(path, plans, jobs: int, scale: float = 1.0, renormalize: bool = False,
              cache_root=None, op: str = 'inplace') -> dict:
    """Edit every plan in a fork pool of at most ``jobs`` workers.

    ``op`` selects the writer whose per-tensor arithmetic the workers run:
    'inplace' (changed tiles back to the parent, which writes and builds the
    sidecar) or 'copy' (whole edited tensors back to the parent, which writes
    the out-of-place copy). Returns {'rows': [row per plan, in plan order],
    'cache': summed counters or None, 'workers': group count}. Raises if any
    worker raises: the caller has not written a byte at that point.
    """
    if not plans:
        return {'rows': [], 'cache': None, 'workers': 0}
    groups = partition(plans, jobs)
    _TASK.clear()
    _TASK.update({'path': str(path), 'plans': plans, 'groups': groups,
                  'scale': scale, 'renormalize': renormalize, 'op': op,
                  'cache_root': str(cache_root) if cache_root is not None else None})
    try:
        if len(groups) == 1:
            results = [_run_group(0)]
        else:
            try:
                context = mp.get_context('fork')
            except ValueError:
                # No fork (Windows): one group, in this process. Slower, never wrong.
                results = [_run_group(0)]
            else:
                with ProcessPoolExecutor(max_workers=len(groups), mp_context=context) as pool:
                    results = list(pool.map(_run_group, range(len(groups))))
    finally:
        _TASK.clear()
    rows = [row for result in results for row in result['rows']]
    rows.sort(key=lambda row: row['index'])
    counts = None
    for result in results:
        if result['cache'] is None:
            continue
        if counts is None:
            counts = {'hits': 0, 'misses': 0, 'dequant_seconds': 0.0,
                      'hit_keys': set(), 'miss_keys': set()}
        counts['hits'] += result['cache']['hits']
        counts['misses'] += result['cache']['misses']
        counts['dequant_seconds'] += result['cache']['dequant_seconds']
        counts['hit_keys'] |= result['cache']['hit_keys']
        counts['miss_keys'] |= result['cache']['miss_keys']
    return {'rows': rows, 'cache': counts, 'workers': len(groups)}
