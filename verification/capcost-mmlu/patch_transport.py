"""Byte-range patch for a GGUF artifact, applied with the STANDARD LIBRARY only.

Why an edit travels as a patch: `runbook/W3-DIAGNOSIS.md` shows the same edit on the same stored
bytes writes different numbers on a different CPU, so the bytes that were measured are the bytes
that have to be served. A jdewitt edit re-encodes a fixed set of tensors and leaves every other
byte alone, so the transportable difference is those tensors' stored blocks (267,386,880 B for the
24 `attn_output` tensors of this 4B arm at Q8_0) plus the container's own header, not the 4.28 GB
file.

The layout, and why the obvious version of this tool is wrong twice over
-----------------------------------------------------------------------
The edit adds a fingerprint field to the GGUF metadata, so the edited file's header is **1,664
bytes longer** than the base's and every tensor's `data_offset` is shifted by that amount. Two
consequences:

1. A block must be written at the **edited** file's offset, not the base's, or it lands 1,664
   bytes early. `runbook/gguf_byte_patch.py` records the edited offset but then writes its JSON
   header over the first 4 + len(header) bytes of the first block, so its first block is corrupt
   and every later block is shifted: measured on this lane's own patch, the first block's digest
   does not match the digest that patch's own header records. Not used here.
2. Base + blocks alone is **not** the artifact: the header must travel too, and the result has to
   end at the edited file's length. So the patch carries the prefix `[0, first_tensor_offset)` of
   the edited file as one range, then one range per differing tensor, and `apply` truncates or
   extends to the edited length. The result is byte-identical to the artifact, so the assertion
   the box makes is a whole-file sha256 -- the strongest gate available, and the only one that
   proves the served bytes are the measured bytes.

  python patch_transport.py diff  --base BASE.gguf --edited EDITED.gguf --out patch.bin   (needs gguf)
  python patch_transport.py apply --base BASE.gguf --patch patch.bin --out OUT.gguf        (stdlib only)
  python patch_transport.py list  --patch patch.bin                                        (stdlib only)

`apply` is a copy plus seeks: no float maths and no quantizer, so it is exact on any host. It
refuses when the base digest is not the one the patch was made from, when any range's digest is
wrong, and when the result's digest is not the digest the patch promises.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

MAGIC = b'JDWPATCH2'


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def read_patch(path):
    with open(path, 'rb') as handle:
        if handle.read(len(MAGIC)) != MAGIC:
            raise SystemExit(f'{path}: not a {MAGIC.decode()} file')
        (header_len,) = struct.unpack('<I', handle.read(4))
        blob = handle.read(header_len)
        if len(blob) != header_len:
            raise SystemExit(f'{path}: truncated header')
        try:
            header = json.loads(blob)
        except Exception as error:  # noqa: BLE001
            raise SystemExit(f'{path}: header does not parse ({error})')
        prefix = handle.read(header['prefix_bytes'])
        if len(prefix) != header['prefix_bytes']:
            raise SystemExit(f'{path}: truncated prefix')
        ranges = []
        for entry in header['ranges']:
            data = handle.read(entry['length'])
            if len(data) != entry['length']:
                raise SystemExit(f"{path}: truncated block at {entry['offset']}")
            ranges.append((entry, data))
        if handle.read(1):
            raise SystemExit(f'{path}: trailing bytes after the last block')
    return header, prefix, ranges


def cmd_diff(args) -> int:
    import gguf

    base, edited = Path(args.base), Path(args.edited)
    rb = gguf.GGUFReader(str(base))
    re_ = gguf.GGUFReader(str(edited))
    tb = [(str(t.name), int(t.data_offset), int(t.n_bytes)) for t in rb.tensors]
    te = [(str(t.name), int(t.data_offset), int(t.n_bytes)) for t in re_.tensors]
    if [n for n, _, _ in tb] != [n for n, _, _ in te]:
        raise SystemExit('tensor name lists differ; not the same container')
    shifts = {int(t.data_offset) - tb[i][1] for i, t in enumerate(re_.tensors)}
    if len(shifts) != 1:
        raise SystemExit(f'the tensor region is not shifted uniformly ({sorted(shifts)[:4]}); '
                         'this patch format cannot express that, so nothing is written')
    delta = shifts.pop()
    base_start = min(off for _, off, _ in tb)
    edited_start = min(off for _, off, _ in te)
    if edited_start != base_start + delta:
        raise SystemExit('prefix length disagrees with the tensor shift')
    differing = []
    with open(base, 'rb') as fb, open(edited, 'rb') as fe:
        for (name, off_b, nbytes), (_, off_e, nbytes_e) in zip(tb, te):
            if nbytes != nbytes_e:
                raise SystemExit(f'{name}: stored size differs')
            fb.seek(off_b)
            fe.seek(off_e)
            if fb.read(nbytes) != fe.read(nbytes):
                differing.append((name, off_e, nbytes))
    ranges = [(off, n) for _, off, n in differing]
    total = sum(n for _, n in ranges)
    header = {'schema': 'jdewit.gguf-patch/3',
              'base_sha256': sha256_file(base),
              'edited_sha256': sha256_file(edited),
              'base_bytes': base.stat().st_size,
              'edited_bytes': edited.stat().st_size,
              'base_tensor_start': base_start,
              'edited_tensor_start': edited_start,
              'shift': delta,
              'prefix_bytes': edited_start,
              'transport_bytes': edited_start + total,
              'tensors': len(differing),
              'ranges': []}
    # Pass 1: the prefix and every block digest, so the header is complete before writing.
    with open(edited, 'rb') as fe:
        fe.seek(0)
        header['prefix_sha256'] = hashlib.sha256(fe.read(edited_start)).hexdigest()
        for offset, length in ranges:
            fe.seek(offset)
            header['ranges'].append({'offset': offset, 'length': length,
                                     'sha256': hashlib.sha256(fe.read(length)).hexdigest()})
    blob = json.dumps(header, sort_keys=True).encode()
    # Pass 2: magic, header length, header, the edited prefix, then the edited blocks.
    with open(args.out, 'wb') as out, open(edited, 'rb') as fe:
        out.write(MAGIC)
        out.write(struct.pack('<I', len(blob)))
        out.write(blob)
        fe.seek(0)
        out.write(fe.read(edited_start))
        for offset, length in ranges:
            fe.seek(offset)
            out.write(fe.read(length))
    print(f'differing tensors: {len(differing)} of {len(tb)}; header shift {delta:+,} B; '
          f'prefix {edited_start:,} B + blocks {total:,} B = {edited_start + total:,} B')
    print(f'wrote {args.out}: {Path(args.out).stat().st_size:,} B, '
          f'edited sha256 {header["edited_sha256"]}')
    return 0


def cmd_apply(args) -> int:
    base, patch, out = Path(args.base), Path(args.patch), Path(args.out)
    header, prefix, ranges = read_patch(patch)
    got = sha256_file(base)
    if header['base_sha256'] != got:
        print(f'BASE MISMATCH: patch wants {header["base_sha256"]}, file is {got}', file=sys.stderr)
        return 3
    if hashlib.sha256(prefix).hexdigest() != header['prefix_sha256']:
        print('PATCH PREFIX CORRUPT', file=sys.stderr)
        return 4
    for entry, data in ranges:
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            print(f'PATCH BLOCK CORRUPT at offset {entry["offset"]}', file=sys.stderr)
            return 4
    if base.stat().st_size != header['base_bytes']:
        print('BASE SIZE MISMATCH', file=sys.stderr)
        return 3
    # The container's header grew by `shift` bytes, so the whole tensor region moves: copy the
    # base's tensor region to the edited positions rather than leaving it where it was.
    with open(out, 'wb') as dst, open(base, 'rb') as src:
        dst.write(prefix)
        src.seek(header['base_tensor_start'])
        while True:
            chunk = src.read(1 << 25)
            if not chunk:
                break
            dst.write(chunk)
    with open(out, 'r+b') as dst:
        for entry, data in ranges:
            dst.seek(entry['offset'])
            dst.write(data)
        dst.flush()
        os.fsync(dst.fileno())
    if Path(out).stat().st_size != header['edited_bytes']:
        os.truncate(out, header['edited_bytes'])
    result = sha256_file(out)
    ok = result == header['edited_sha256']
    print(f'{"OK " if ok else "MISMATCH "} {out} sha256={result}')
    print(f'expected {header["edited_sha256"]}')
    return 0 if ok else 5


def cmd_list(args) -> int:
    header, _prefix, _blocks = read_patch(args.patch)
    print(f'base     {header["base_sha256"]}  ({header["base_bytes"]:,} B)')
    print(f'edited   {header["edited_sha256"]}  ({header["edited_bytes"]:,} B)')
    print(f'ranges   {len(header["ranges"])}, transport {header["transport_bytes"]:,} B '
          f'(prefix {header["prefix_bytes"]:,} B, tensors {header["tensors"]}, '
          f'header shift {header["shift"]:+,} B)')
    for entry in header['ranges'][:3] + header['ranges'][-2:]:
        print(f'  off={entry["offset"]:>12,} len={entry["length"]:>11,} '
              f'sha={entry["sha256"][:16]}...')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('diff')
    d.add_argument('--base', required=True)
    d.add_argument('--edited', required=True)
    d.add_argument('--out', required=True)
    d.set_defaults(fn=cmd_diff)
    a = sub.add_parser('apply')
    a.add_argument('--base', required=True)
    a.add_argument('--patch', required=True)
    a.add_argument('--out', required=True)
    a.set_defaults(fn=cmd_apply)
    li = sub.add_parser('list')
    li.add_argument('--patch', required=True)
    li.set_defaults(fn=cmd_list)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    raise SystemExit(main())
