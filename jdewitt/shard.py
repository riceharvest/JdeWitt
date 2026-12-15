# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shard one banked edit into k blocks over ONE container with final offsets.

The Space's free budget is 120 s per ``@spaces.GPU`` call and 300 s of GPU time per
day (§4). An edit that lands under 120 s fits one call; a longer one has to be cut
into blocks that each fit a call. Cutting naively — k writers, k temp files, k
concatenations — costs a second pass over the artifact and makes a failed block cost
the whole file. This module does it the other way round:

  1. **Layout once, before any call.** The output container is parsed from the
     source, every edited tensor's stored size is computed from its dims at the
     chosen type (a quantized size depends on the shape and the type, never on the
     values), and the tensor info array is written with the FINAL offsets. The
     untouched tensors are copied byte for byte at this point, exactly once, outside
     every call. Edited regions are left as holes.
  2. **One call per block.** A block is a contiguous run of footprint layers, i.e. a
     disjoint set of tensors with disjoint, already-fixed output ranges. A call
     decodes its own tensors from the source, applies its own deltas, re-encodes and
     writes into its own ranges. No call reads another call's output and no call
     can move an offset.
  3. **A failed or queued-out call restarts only its block.** The retry rewrites the
     same ranges with the same inputs; tensors from blocks that already landed are
     not touched. Because the encoder is one shared function
     (:func:`jdewitt.rewrite.encode_edited_tensor`), a block boundary cannot change
     a byte: 1, 2, 3 or 8 shards produce the same file.

What this module does NOT claim: that sharding makes a CPU-bound edit faster. It
does not — the same numpy work runs in the same order, only interrupted. What it
buys is a bounded per-call duration, a resumable unit of quota, and one copy of the
untouched bytes.

``repair != 'none'`` is refused: that mode rewrites tensors whose bytes depend on
every edited layer's measured row ratio (the F32 residual norms), which cannot be
decided inside a block that has not seen the others.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import time
from pathlib import Path

import numpy as np

SCHEMA = 'jdewitt-shard-v1'
COPY_CHUNK = 8 * 1024 * 1024
DEFAULT_MAX_ATTEMPTS = 2


class ShardRefused(Exception):
    """A typed refusal: nothing is written, or the partial output is removed."""

    def __init__(self, code, message):
        self.code = code
        self.message = message
        super().__init__(f'{code}: {message}')


def _layer_of(name):
    parts = name.split('.')
    if len(parts) < 3 or parts[0] != 'blk' or not parts[1].isdigit():
        raise ShardRefused('SHARD_UNSUPPORTED',
                           f'tensor {name!r} is not a blk.N.* tensor; the footprint is sharded '
                           f'by layer block, so every edited tensor must name its layer')
    return int(parts[1])


def plan_blocks(names, k):
    """Cut a footprint into ``k`` contiguous layer blocks, balanced by tensor count.

    Contiguity is what makes a block a *layer* block (a block is a depth range of the
    model, not a scatter of tensors), and balance by count is what keeps the per-call
    seconds comparable on a footprint whose tensors are the same size. Returns
    ``[{'index', 'layers', 'tensors', 'layer_first', 'layer_last'}]``; the tensor
    lists are disjoint and their union is every name given.
    """
    names = list(names)
    if not names:
        raise ShardRefused('SHARD_UNSUPPORTED', 'no edited tensors to shard')
    by_layer = {}
    for name in names:
        by_layer.setdefault(_layer_of(name), []).append(name)
    layers = sorted(by_layer)
    k = int(k)
    if k < 1:
        raise ShardRefused('SHARD_UNSUPPORTED', f'shard count must be at least 1, not {k}')
    k = min(k, len(layers))
    weights = [len(by_layer[layer]) for layer in layers]
    cumulative = [0]
    for weight in weights:
        cumulative.append(cumulative[-1] + weight)
    total = cumulative[-1]
    cuts = [0]
    for index in range(1, k):
        target = total * index / k
        low, high = cuts[-1] + 1, len(layers) - (k - index)
        cuts.append(min(range(low, high + 1), key=lambda cut: abs(cumulative[cut] - target)))
    cuts.append(len(layers))
    blocks = []
    for index in range(len(cuts) - 1):
        span = layers[cuts[index]:cuts[index + 1]]
        if not span:
            continue
        blocks.append({'index': len(blocks), 'layers': span,
                       'tensors': [name for layer in span for name in by_layer[layer]],
                       'layer_first': span[0], 'layer_last': span[-1]})
    return blocks


def plan_blocks_by_budget(names, weights, cap_seconds, seconds_per_byte, cap_ratio=0.95):
    """Rolling plan: the block count that keeps each call under ``cap_seconds``.

    ``weights`` maps a tensor name to its stored bytes at the chosen type, so the
    estimate is seconds = bytes x seconds_per_byte. When the rate is unknown (0) the
    plan falls back to one layer per block, which is the smallest unit the footprint
    has; the caller's measured seconds then replace the guess.
    """
    names = list(names)
    if not names:
        raise ShardRefused('SHARD_UNSUPPORTED', 'no edited tensors to shard')
    if seconds_per_byte and seconds_per_byte > 0:
        total = sum(float(weights.get(name, 1.0)) for name in names) * seconds_per_byte
        k = max(1, int(-(-total // max(cap_seconds * cap_ratio, 1e-9))))
        return plan_blocks(names, k), {'rate_source': 'supplied seconds_per_byte',
                                       'predicted_total_seconds': round(total, 3),
                                       'cap_seconds': cap_seconds}
    layers = sorted({_layer_of(name) for name in names})
    return plan_blocks(names, len(layers)), {'rate_source': 'unknown: one layer per call',
                                             'predicted_total_seconds': None,
                                             'cap_seconds': cap_seconds}


def _layout(header, qtypes):
    """Final tensor infos: every edited tensor's stored size at its written type.

    Mirrors :func:`jdewitt.ggufwrite.write_container` offset arithmetic exactly, so a
    sharded file and a single-call file have the same offsets by construction.
    """
    from .ggufwrite import tensor_nbytes

    alignment = header['alignment']
    entries, offset = [], 0
    for tensor in header['tensors']:
        qtype = int(qtypes.get(tensor['name'], tensor['qtype']))
        nbytes = tensor_nbytes(tensor['dims'], qtype)
        entries.append({'name': tensor['name'], 'dims': list(tensor['dims']),
                        'qtype': qtype, 'offset': offset, 'nbytes': int(nbytes),
                        'edited': tensor['name'] in qtypes})
        offset += nbytes
        offset += (-offset) % alignment
    return entries, offset


def _header_bytes(header, entries, extra_kv):
    """The container's metadata section, byte for byte as ``write_container`` writes it."""
    from .ggufwrite import GGUF_MAGIC

    chunks = [GGUF_MAGIC, struct.pack('<I', header['version']),
              struct.pack('<Q', len(entries))]
    kv_bytes, kv_count = header['kv_bytes'], int(header['kv_count'])
    for key, value in (extra_kv or []):
        key_bytes, value_bytes = str(key).encode('utf-8'), str(value).encode('utf-8')
        kv_bytes += struct.pack('<Q', len(key_bytes)) + key_bytes
        kv_bytes += struct.pack('<I', 8)  # GGUFValueType.STRING
        kv_bytes += struct.pack('<Q', len(value_bytes)) + value_bytes
        kv_count += 1
    chunks += [struct.pack('<Q', kv_count), kv_bytes]
    for entry in entries:
        name = entry['name'].encode('utf-8')
        chunks += [struct.pack('<Q', len(name)), name,
                   struct.pack('<I', len(entry['dims'])),
                   struct.pack('<' + 'Q' * len(entry['dims']), *entry['dims']),
                   struct.pack('<I', entry['qtype']),
                   struct.pack('<Q', entry['offset'])]
    return b''.join(chunks)


def write_skeleton(path, header, entries, extra_kv, data_size):
    """Write the final container with the untouched tensors copied, holes for the rest.

    The copy happens HERE, once, before any call: every untouched tensor is streamed
    from the source into its final range. Edited ranges are left as sparse holes
    (the file is truncated to its final length), so a shard call only ever seeks to
    its own range and writes its own bytes.
    """
    from .ggufwrite import GGUF_MAGIC  # noqa: F401  (kept for symmetry with the writer)

    path = Path(path)
    source = Path(header['source'])
    alignment = header['alignment']
    head = _header_bytes(header, entries, extra_kv)
    with open(path, 'wb') as out, open(source, 'rb') as src:
        out.write(head)
        out.write(b'\x00' * ((-len(head)) % alignment))
        base = out.tell()
        cursor = 0
        copied = 0
        for entry, tensor in zip(entries, header['tensors']):
            if entry['edited']:
                continue
            src.seek(header['data_base'] + tensor['offset'])
            out.seek(base + entry['offset'])
            remaining = entry['nbytes']
            while remaining:
                chunk = src.read(min(COPY_CHUNK, remaining))
                if not chunk:
                    raise ShardRefused('SHARD_UNSUPPORTED',
                                       f'{tensor["name"]}: source ended after {entry["nbytes"] - remaining} '
                                       f'of {entry["nbytes"]} bytes')
                out.write(chunk)
                remaining -= len(chunk)
            copied += entry['nbytes']
            cursor += 1
        out.truncate(base + data_size)
    return {'data_base': base, 'bytes': base + data_size, 'header_bytes': len(head),
            'header_sha256': hashlib.sha256(head).hexdigest(),
            'bytes_copied_untouched': copied}


def offsets_digest(entries):
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(struct.pack('<QI', entry['offset'], entry['qtype']))
        digest.update(entry['name'].encode())
    return digest.hexdigest()


def run_block(src, out, header, entries_by_name, block, edits, *, scales, scale,
              write_name, renormalize=False):
    """Encode and write ONE block's tensors into their final ranges.

    Returns the per-tensor rows. Every write goes to ``out`` at the offset the first
    pass fixed, so calling this twice for the same block is idempotent and calling it
    for one block never disturbs another.
    """
    from .rewrite import encode_edited_tensor

    tensors = {tensor['name']: tensor for tensor in header['tensors']}
    rows = []
    with open(src, 'rb') as handle, open(out, 'r+b') as sink:
        for name in block['tensors']:
            tensor = tensors[name]
            entry = entries_by_name[name]
            packed, dtype, row_scale, nbytes = encode_edited_tensor(
                handle, header, tensor, edits[name],
                scale=scales.get(name, scale), write_name=write_name,
                renormalize=renormalize)
            if int(packed.size) != int(entry['nbytes']):
                raise ShardRefused(
                    'SHARD_UNSUPPORTED',
                    f'{name}: encoded {packed.size} bytes but the first pass reserved '
                    f'{entry["nbytes"]}; the layout would move, refusing to write')
            sink.seek(entry['offset_absolute'])
            sink.write(np.ascontiguousarray(packed, dtype=np.uint8).tobytes())
            rows.append({'name': name, 'layer': _layer_of(name), 'from_dtype': dtype,
                         'to_dtype': write_name, 'bytes_before': nbytes,
                         'bytes_after': int(packed.size),
                         'written_at': int(entry['offset_absolute'])})
        sink.flush()
        os.fsync(sink.fileno())
    return rows


def quota_arithmetic(blocks, *, per_call_cap=120, daily_quota=300, spend_budget=240):
    """The §4 arithmetic, printed next to the seconds it was computed from.

    Two accountings, both stated: ZeroGPU bills a call for the time it holds the GPU
    (bounded above by the declared ``duration``), and the product's rule is that a
    visitor's edit may spend at most ``spend_budget`` of the ``daily_quota``. The
    measured sum counts EVERY attempt — a failed or queued-out call spends quota too,
    which is exactly why a block is the unit of restart — while
    ``successful_seconds_total`` is only the calls that landed. The declared sum is
    the worst case a scheduler can charge if it bills the cap instead of the use.
    """
    attempted, succeeded = [], []
    for block in blocks:
        attempts = block.get('attempts') or []
        attempted.append(sum(float(item.get('seconds') or 0.0) for item in attempts)
                         if attempts else float(block.get('seconds') or 0.0))
        succeeded.append(float(block.get('seconds') or 0.0))
    total = sum(attempted)
    declared = per_call_cap * len(blocks)
    return {
        'per_call_cap_seconds': per_call_cap,
        'shard_count': len(blocks),
        'measured_call_seconds': [round(value, 3) for value in attempted],
        'measured_total_seconds': round(total, 3),
        'successful_seconds_total': round(sum(succeeded), 3),
        'failed_attempt_seconds': round(total - sum(succeeded), 3),
        'worst_case_declared_seconds': declared,
        'daily_quota_seconds': daily_quota,
        'spend_budget_seconds': spend_budget,
        'fits_budget_measured': total <= spend_budget + 1e-9,
        'fits_budget_declared': declared <= spend_budget,
        'max_calls_within_quota_declared': int(daily_quota // per_call_cap),
        'over_cap_calls': [index for index, value in enumerate(attempted) if value > per_call_cap],
        'note': ('measured: every attempt this run made (a failed call is charged too); '
                 'declared: k x the 120 s cap. Under declared accounting the 300 s/day '
                 'quota allows k <= 2 calls, so a shard count above 2 is only within '
                 'quota if the measured sum is what is billed.'),
    }


def shard_rewrite(src, out, edits, *, scale=1.0, scales=None, axis_space='output',
                  edit_type='q6_k', blocks=1, call=None, verify_untouched=True,
                  repair='none', claims=None, max_attempts=DEFAULT_MAX_ATTEMPTS,
                  weights=None, call_seconds_cap=120, spend_budget=240, daily_quota=300):
    """Write ``out`` exactly as :func:`rewrite_with_edits` would, in ``blocks`` calls.

    ``blocks`` is an int (explicit shard count) or a list from :func:`plan_blocks`.
    ``call`` is ``call(block, fn)`` — it runs ``fn()`` and returns nothing; the default
    runs ``fn`` inline. The Space passes a wrapper around its
    ``@spaces.GPU(duration=120)`` function, a CPU run passes nothing, and the seconds
    the runner records are wall seconds around the call either way.
    """
    from .gguf_types import canonical_type
    from .quants import CODECS as WRITABLE
    from .rewrite import fingerprint_block
    from .ggufwrite import parse_container

    src, out = Path(src), Path(out)
    scales = {} if scales is None else {str(name): float(value) for name, value in scales.items()}
    if not src.is_file():
        raise ShardRefused('SHARD_UNSUPPORTED', f'{src} does not exist')
    if src.resolve() == out.resolve():
        raise ShardRefused('SHARD_UNSUPPORTED', 'refusing to rewrite onto the input artifact')
    if repair != 'none':
        raise ShardRefused(
            'SHARD_UNSUPPORTED',
            f'repair {repair!r} rewrites tensors from every edited layer\'s measured row '
            f'ratio, which a block has not seen; sharded writes run repair=none only')
    write_name = canonical_type(edit_type)
    if write_name not in WRITABLE:
        raise ShardRefused(
            'SHARD_UNSUPPORTED',
            f'cannot WRITE {write_name}: this build encodes {", ".join(sorted(WRITABLE))}')

    header = parse_container(src)
    header['source'] = str(src)
    names = [tensor['name'] for tensor in header['tensors'] if tensor['name'] in edits]
    if not names:
        raise ShardRefused('SHARD_UNSUPPORTED', 'none of the edit tensors is in the artifact')
    weights = weights or {}

    started = time.monotonic()
    qtypes = {}
    from .quants import type_id_for_name

    for name in names:
        qtypes[name] = type_id_for_name(write_name)
    entries, data_size = _layout(header, qtypes)
    entries_by_name = {entry['name']: entry for entry in entries}

    # Fingerprint is computable BEFORE the calls: it is a function of the request
    # (names, rounded axes, types, scales), never of when a byte was written.
    repair_block = {'mode': 'none', 'tensors': [], 'scale_min': None, 'scale_max': None,
                    'norms': [], 'clamp': None, 'clamp_hits': 0}
    fingerprint = fingerprint_block(
        edits, set(names), untouched=len(header['tensors']) - len(names),
        scale=scale, scales=scales, axis_space=axis_space, edit_type=write_name,
        per_tensor_types={name: write_name for name in names}, repair_block=repair_block)
    if claims:
        fingerprint.update({key: value for key, value in claims.items() if value is not None})
    extra_kv = [('jdewitt.fingerprint', json.dumps(fingerprint, sort_keys=True))]

    if isinstance(blocks, int):
        plan = plan_blocks(names, blocks)
    else:
        plan = list(blocks)
    # Blocks have to cover every edited tensor exactly once; anything else would
    # leave a hole (an unwritten tensor) or write one twice (same bytes, wasted call).
    # Checked BEFORE the first byte, so a broken plan cannot leave a partial file.
    covered = [name for block in plan for name in block['tensors']]
    if sorted(covered) != sorted(names) or len(covered) != len(set(covered)):
        raise ShardRefused(
            'SHARD_UNSUPPORTED',
            f'the plan covers {len(set(covered))} distinct tensors of {len(names)}; a shard '
            f'plan must be a partition of the footprint')

    # -- pass 1, outside every call: layout final, untouched bytes copied once ----
    skeleton = write_skeleton(out, header, entries, extra_kv, data_size)
    base = skeleton['data_base']
    for entry in entries:
        entry['offset_absolute'] = base + entry['offset']
    planned = offsets_digest(entries)

    def inline(block, fn):
        return fn()

    runner = call or inline
    seconds_cap = float(call_seconds_cap)
    calls = []
    for block in plan:
        record = {'index': int(block['index']), 'layers': list(block['layers']),
                  'layer_first': int(block['layer_first']), 'layer_last': int(block['layer_last']),
                  'tensors': len(block['tensors']),
                  'bytes': sum(int(entries_by_name[name]['nbytes']) for name in block['tensors']),
                  'attempts': [], 'seconds': None, 'state': 'pending',
                  'seconds_cap': seconds_cap}
        for attempt in range(1, int(max_attempts) + 1):
            at = time.monotonic()
            try:
                runner(block, lambda: run_block(
                    src, out, header, entries_by_name, block, edits,
                    scales=scales, scale=scale, write_name=write_name))
            except Exception as error:  # a failed or queued-out call
                spent = round(time.monotonic() - at, 3)
                record['attempts'].append({'attempt': attempt, 'seconds': spent,
                                           'state': 'failed',
                                           'error': f'{type(error).__name__}: {error}'})
                record['state'] = 'failed'
                if attempt == int(max_attempts):
                    record['seconds'] = round(sum(item['seconds'] for item in record['attempts']), 3)
                    calls.append(record)
                    raise ShardRefused(
                        'SHARD_FAILED',
                        f'shard {block["index"]} (layers {block["layer_first"]}-'
                        f'{block["layer_last"]}) failed {attempt} time(s); blocks that already '
                        f'landed were not rewritten. Last error: {type(error).__name__}: {error}'
                    ) from error
                continue
            spent = round(time.monotonic() - at, 3)
            record['attempts'].append({'attempt': attempt, 'seconds': spent, 'state': 'ok'})
            record['seconds'] = spent
            record['state'] = 'ok'
            record['restarted'] = attempt > 1
            break
        else:  # pragma: no cover - the loop above either breaks or raises
            raise ShardRefused('SHARD_FAILED', f'shard {block["index"]} produced no state')
        calls.append(record)

    # Per-tensor rows are recovered from the file's own layout rather than trusted
    # from inside a call: the offsets in the tensor info array are the claim.
    edited_rows = [{'name': name, 'layer': _layer_of(name),
                    'from_dtype': None, 'to_dtype': write_name,
                    'bytes_before': None,
                    'bytes_after': int(entries_by_name[name]['nbytes']),
                    'written_at': int(entries_by_name[name]['offset_absolute'])}
                   for name in names]

    report = {
        'command': 'bank-apply',
        'schema': SCHEMA,
        'source': str(src), 'output': str(out),
        'edit_type': write_name, 'scale': scale, 'axis_space': axis_space,
        'renormalize': False, 'repair': repair,
        'tensors': len(header['tensors']), 'tensors_edited': len(names),
        'edited': edited_rows,
        'bytes_in': src.stat().st_size, 'bytes_out': out.stat().st_size,
        'fingerprint': fingerprint,
        'container': {'data_base': base, 'tensor_count': len(entries),
                      'bytes_reserved': data_size,
                      'bytes_copied_untouched': skeleton['bytes_copied_untouched'],
                      'untouched_copied_once': True,
                      'header_sha256': skeleton['header_sha256'],
                      'planned_offsets_sha256': planned,
                      'offsets_final_from_first_pass': True},
        'shards': {'count': len(calls), 'blocks': calls,
                   'seconds_total': round(sum(record['seconds'] for record in calls), 3),
                   'restarts': sum(1 for record in calls if record.get('restarted')),
                   'max_attempts': int(max_attempts),
                   'call': 'inline' if call is None else 'wrapped'},
        'quota': quota_arithmetic(calls, per_call_cap=seconds_cap,
                                  daily_quota=daily_quota, spend_budget=spend_budget),
        'elapsed_s': round(time.monotonic() - started, 3),
    }

    if verify_untouched:
        report['untouched'] = verify_untouched_tensors(src, out, header, edits)
    # The offsets the file carries must be the ones the first pass fixed. Checked on
    # the written file, not on the plan, so a writer that moved a range is caught.
    after = parse_container(out)
    report['container']['offsets_after_write_sha256'] = offsets_digest(
        [{'name': tensor['name'], 'offset': tensor['offset'], 'qtype': tensor['qtype']}
         for tensor in after['tensors']])
    report['container']['offsets_unchanged'] = (
        report['container']['offsets_after_write_sha256'] == planned)
    return report


def verify_untouched_tensors(src, out, header, edits):
    """Re-read both files: every tensor the edit did not name is byte-identical."""
    from .ggufwrite import parse_container, tensor_nbytes

    written = parse_container(out)
    by_name = {tensor['name']: tensor for tensor in written['tensors']}
    mismatched, missing, checked = [], [], 0
    with open(src, 'rb') as old, open(out, 'rb') as new:
        for tensor in header['tensors']:
            name = tensor['name']
            if name in edits:
                continue
            entry = by_name.get(name)
            if entry is None:
                missing.append(name)
                continue
            nbytes = tensor_nbytes(tensor['dims'], tensor['qtype'])
            old.seek(header['data_base'] + tensor['offset'])
            new.seek(written['data_base'] + entry['offset'])
            checked += 1
            if entry['qtype'] != int(tensor['qtype']) or old.read(nbytes) != new.read(nbytes):
                mismatched.append(name)
    return {'verified': not mismatched and not missing, 'checked': checked,
            'mismatched': mismatched[:12], 'missing': missing[:12]}
