#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Byte-level diff between two GGUF artifacts of the same size, as a committed record.

Why this exists: runbook/W3-DIAGNOSIS.md claimed "the mechanism, measured
(thread-count control, $0)" while the control's artifacts were deleted after
their digests were written into prose. A digest that exists only in a table is
not evidence. This writes the missing half: where the two files actually differ,
how many bytes, and which of the edited tensors those bytes fall inside.

    python3 runbook/controls/byte_diff.py --a <committed.gguf> --b <other.gguf> \
        --patch <artifact.jdwpatch> --out runbook/controls/threads-11.diff.json

The patch is optional: it names the transported tensor blocks and their offsets,
so the diff can say "all differences fall inside the 12 edited blocks" rather
than leaving the reader to guess.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

CHUNK = 8 << 20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(CHUNK), b''):
            digest.update(block)
    return digest.hexdigest()


def diff_ranges(a: Path, b: Path):
    """Yield (offset, length) of every maximal run where the bytes differ."""
    run_start = None
    run_len = 0
    offset = 0
    with open(a, 'rb') as fa, open(b, 'rb') as fb:
        while True:
            ba = fa.read(CHUNK)
            bb = fb.read(CHUNK)
            if not ba and not bb:
                break
            if len(ba) != len(bb):
                raise SystemExit(f'size differs at offset {offset}: {len(ba)} vs {len(bb)}')
            if ba == bb:
                if run_start is not None:
                    yield run_start, run_len
                    run_start, run_len = None, 0
                offset += len(ba)
                continue
            i = 0
            n = len(ba)
            while i < n:
                if ba[i] != bb[i]:
                    if run_start is None:
                        run_start = offset + i
                        run_len = 1
                    else:
                        run_len += 1
                else:
                    if run_start is not None:
                        yield run_start, run_len
                        run_start, run_len = None, 0
                i += 1
            offset += n
    if run_start is not None:
        yield run_start, run_len


def patch_blocks(patch: Path) -> list[dict]:
    """Tensor blocks the transport patch carries, with their offsets.

    Format (runbook/gguf_transport.py): MAGIC "JDWGGUF2", then a 4-byte
    little-endian header length, then the JSON header whose "tensors" list names
    every tensor with its offset, nbytes and whether the payload is "patch".
    """
    with open(patch, 'rb') as handle:
        magic = handle.read(8)
        if magic != b'JDWGGUF2':
            raise SystemExit(f'not a JDWGGUF2 patch: {magic!r}')
        (header_len,) = struct.unpack('<I', handle.read(4))
        header = json.loads(handle.read(header_len))
    blocks = [t for t in header.get('tensors', []) if t.get('source') == 'patch']
    return blocks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--a', type=Path, required=True, help='reference artifact')
    parser.add_argument('--b', type=Path, required=True, help='artifact under comparison')
    parser.add_argument('--patch', type=Path, default=None,
                        help='transport patch naming the edited blocks (optional)')
    parser.add_argument('--label', default='')
    parser.add_argument('--note', default='')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-ranges', type=int, default=5000,
                        help='stop recording ranges past this many and say so')
    args = parser.parse_args(argv)

    for path in (args.a, args.b):
        if not path.is_file():
            raise SystemExit(f'not a file: {path}')
    if args.a.stat().st_size != args.b.stat().st_size:
        raise SystemExit('the two artifacts are different sizes; this tool compares equal-size files')

    blocks = patch_blocks(args.patch) if args.patch else []
    ranges, total, truncated = [], 0, False
    for offset, length in diff_ranges(args.a, args.b):
        total += length
        if len(ranges) < args.max_ranges:
            inside = [b.get('name') for b in blocks
                      if b.get('offset') is not None
                      and b['offset'] <= offset < b['offset'] + (b.get('nbytes') or 0)]
            ranges.append({'offset': offset, 'length': length,
                           'edited_block': inside[0] if inside else None})
        else:
            truncated = True

    document = {
        'schema_version': 1,
        'kind': 'artifact-byte-diff',
        'label': args.label,
        'note': args.note,
        'reference': {'path': str(args.a), 'bytes': args.a.stat().st_size, 'sha256': sha256(args.a)},
        'comparison': {'path': str(args.b), 'bytes': args.b.stat().st_size, 'sha256': sha256(args.b)},
        'identical': total == 0,
        'differing_bytes': total,
        'differing_ranges': len(ranges),
        'ranges_truncated': truncated,
        'inside_edited_blocks': sorted({r['edited_block'] for r in ranges if r['edited_block']}),
        'outside_edited_blocks': sum(1 for r in ranges if not r['edited_block']),
        'patch_blocks': len(blocks),
        'largest_range': max(ranges, key=lambda r: r['length']) if ranges else None,
        'ranges': ranges[:200],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1) + '\n')
    print(json.dumps({k: document[k] for k in ('identical', 'differing_bytes', 'differing_ranges',
                                               'outside_edited_blocks', 'patch_blocks')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
