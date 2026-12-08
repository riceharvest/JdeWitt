#!/usr/bin/env python3
"""Patch a u32 metadata value in a GGUF header without moving a single tensor byte.

Why: the pinned MiniCPM-V 4.7 1B operand (/mnt/ssd/p7-minicpm/base.gguf, sha256
67dd31f5...) declares qwen35.block_count = 25 and qwen35.nextn_predict_layers = 1
but stores 24 blocks, so llama.cpp builds that load the MTP block as required
tensors (src/models/qwen35.cpp load_block_mtp) refuse it with
"missing tensor 'blk.24.attn_norm.weight'". The trunk is complete; only the MTP
head is absent. Setting block_count = 24 and nextn_predict_layers = 0 makes the
file describable as what it is.

Both values are u32, so the replacement is the same width in the same place: the
key/value table does not move, the tensor table does not move, and the tensor
data region stays byte-for-byte identical. The tool asserts both of those after
writing: the tensor table (name/offset/shape/type) must be unchanged, and the
sha256 of the file from the start of the data region to EOF must be unchanged.

    gguf_meta_u32.py show IN.gguf KEY ...
    gguf_meta_u32.py patch --in A.gguf --out B.gguf --set key=value [--set ...]
    gguf_meta_u32.py truncate --in A.gguf --out B.gguf --key ARRAY --keep N

`truncate` exists because the same operand also carries
qwen35.attention.recurrent_layers as a 25-entry array, while block_count = 24
after the patch above; the loader then reports "wrong array length; expected 24,
got 25". The 25th entry is the MTP layer's flag and it is already 0, so dropping
it loses nothing. That edit shortens the header, so the data region is re-aligned
and copied verbatim; the tool asserts the tensor table (name/offset/shape/type)
and the sha256 of the data region are unchanged.

Standard library only; reads the header directly, so it does not depend on gguf.
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

GGUF_MAGIC = b"GGUF"
# GGUF metadata value types (gguf spec): 4 = UINT32.
T_UINT32 = 4


class Header:
    """A parsed GGUF key/value + tensor-info table, with file offsets."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = path.open("rb")
        self.kv = {}          # key -> (type, value, value_offset, value_len)
        self.tensors = []     # list of dicts, in file order
        self._parse()

    def _read(self, n: int) -> bytes:
        b = self.fh.read(n)
        if len(b) != n:
            raise SystemExit(f"{self.path}: truncated header")
        return b

    def _str(self) -> str:
        (n,) = struct.unpack("<Q", self._read(8))
        return self._read(n).decode("utf-8")

    def _value(self, vtype: int):
        """Return (value, nbytes) for one metadata value of type vtype."""
        if vtype in (0, 1):                      # uint8, int8
            return struct.unpack("<B", self._read(1))[0], 1
        if vtype in (2, 3):                      # uint16, int16
            return struct.unpack("<H", self._read(2))[0], 2
        if vtype in (4, 5, 6):                   # uint32, int32, float32
            return struct.unpack("<I", self._read(4))[0], 4
        if vtype == 7:                           # bool
            return self._read(1)[0] != 0, 1
        if vtype in (10, 11, 12):                # uint64, int64, float64
            return struct.unpack("<Q", self._read(8))[0], 8
        if vtype == 8:                           # string
            start = self.fh.tell()
            self._str()
            return None, self.fh.tell() - start
        if vtype == 9:                           # array
            (etype,) = struct.unpack("<I", self._read(4))
            (count,) = struct.unpack("<Q", self._read(8))
            start = self.fh.tell()
            for _ in range(count):
                self._value(etype)
            return None, self.fh.tell() - start
        raise SystemExit(f"{self.path}: unknown metadata type {vtype}")

    def _parse(self) -> None:
        if self._read(4) != GGUF_MAGIC:
            raise SystemExit(f"{self.path}: not a GGUF file")
        self.version = struct.unpack("<I", self._read(4))[0]
        n_tensors, n_kv = struct.unpack("<QQ", self._read(16))
        for _ in range(n_kv):
            key = self._str()
            (vtype,) = struct.unpack("<I", self._read(4))
            offset = self.fh.tell()
            value, nbytes = self._value(vtype)
            self.kv[key] = (vtype, value, offset, nbytes)
        for _ in range(n_tensors):
            name = self._str()
            n_dims = struct.unpack("<I", self._read(4))[0]
            dims = struct.unpack("<" + "Q" * n_dims, self._read(8 * n_dims))
            (ttype,) = struct.unpack("<I", self._read(4))
            (offset,) = struct.unpack("<Q", self._read(8))
            self.tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})
        self.alignment = self.kv.get("general.alignment", (0, 32, 0, 0))[1] or 32
        self.data_start = self.fh.tell()
        if self.data_start % self.alignment:
            self.data_start += self.alignment - (self.data_start % self.alignment)

    def table(self) -> list[tuple]:
        return [(t["name"], t["dims"], t["type"], t["offset"]) for t in self.tensors]

    def data_sha(self) -> str:
        self.fh.seek(self.data_start)
        h = hashlib.sha256()
        for chunk in iter(lambda: self.fh.read(1 << 24), b""):
            h.update(chunk)
        return h.hexdigest()


def cmd_show(args) -> int:
    h = Header(Path(args.path))
    print(f"version={h.version} tensors={len(h.tensors)} data_start={h.data_start}")
    for key in args.keys:
        if key not in h.kv:
            print(f"{key}: absent")
            continue
        vtype, value, offset, nbytes = h.kv[key]
        print(f"{key}: type={vtype} value={value} offset={offset} bytes={nbytes}")
    return 0


def cmd_patch(args) -> int:
    src, dst = Path(args.inp), Path(args.out)
    if src.resolve() == dst.resolve():
        raise SystemExit("refusing to patch the source file in place")
    h = Header(src)
    edits = {}
    for item in args.set:
        key, _, raw = item.partition("=")
        if key not in h.kv:
            raise SystemExit(f"{key}: absent from {src}")
        vtype, value, offset, nbytes = h.kv[key]
        if vtype != T_UINT32:
            raise SystemExit(f"{key}: type {vtype} is not u32; this tool only moves u32 values")
        new = int(raw)
        if nbytes != 4:
            raise SystemExit(f"{key}: value is {nbytes} bytes, not 4")
        edits[key] = (offset, value, new)

    data_sha_before = h.data_sha()
    table_before = h.table()

    with src.open("rb") as fin, dst.open("wb") as fout:
        fin.seek(0)
        fout.write(fin.read())            # full copy, same length
    with dst.open("r+b") as f:
        for key, (offset, old, new) in edits.items():
            f.seek(offset)
            packed = struct.pack("<I", new)
            if len(packed) != 4:
                raise SystemExit("internal: u32 width changed")
            f.write(packed)
            print(f"{key}: {old} -> {new} at byte {offset}")

    after = Header(dst)
    if after.table() != table_before:
        raise SystemExit("REFUSED: the tensor table changed; the edit is not metadata-only")
    if after.data_start != h.data_start:
        raise SystemExit("REFUSED: the data region moved; offsets would no longer match")
    data_sha_after = after.data_sha()
    if data_sha_after != data_sha_before:
        raise SystemExit("REFUSED: tensor data bytes changed")
    for key, (offset, old, new) in edits.items():
        if after.kv[key][1] != new:
            raise SystemExit(f"REFUSED: {key} did not take the new value")
    print(f"tensor table unchanged: {len(table_before)} tensors")
    print(f"data region sha256 unchanged: {data_sha_after}")
    print(f"wrote {dst} ({dst.stat().st_size} B)")
    return 0


def cmd_truncate(args) -> int:
    src, dst = Path(args.inp), Path(args.out)
    if src.resolve() == dst.resolve():
        raise SystemExit("refusing to rewrite the source file in place")
    h = Header(src)
    if args.key not in h.kv:
        raise SystemExit(f"{args.key}: absent from {src}")
    vtype, _value, offset, nbytes = h.kv[args.key]
    if vtype != 9:
        raise SystemExit(f"{args.key}: type {vtype} is not an array")
    # array value layout: u32 element type, u64 count, then count elements
    h.fh.seek(offset)
    (etype,) = struct.unpack("<I", h.fh.read(4))
    (count,) = struct.unpack("<Q", h.fh.read(8))
    if not 0 <= args.keep < count:
        raise SystemExit(f"{args.key}: keep must be in [0,{count}), got {args.keep}")
    widths = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
    if etype not in widths:
        raise SystemExit(f"{args.key}: element type {etype} is not fixed width; refusing")
    elem = widths[etype]
    drop = (count - args.keep) * elem

    data_sha_before = h.data_sha()
    table_before = h.table()
    header_bytes = bytearray(src.open("rb").read(h.data_start))
    count_at = offset + 4
    header_bytes[count_at:count_at + 8] = struct.pack("<Q", args.keep)
    del header_bytes[count_at + 8 + args.keep * elem:count_at + 8 + count * elem]
    align = h.alignment
    pad = (-len(header_bytes)) % align
    header_bytes += b"\x00" * pad

    with src.open("rb") as fin, dst.open("wb") as fout:
        fin.seek(0)
        fout.write(header_bytes)
        fin.seek(h.data_start)
        for chunk in iter(lambda: fin.read(1 << 24), b""):
            fout.write(chunk)
    print(f"{args.key}: count {count} -> {args.keep} (dropped {drop} B of element data)")
    print(f"header {h.data_start} -> {len(header_bytes)} B (padding {pad} B, alignment {align})")

    after = Header(dst)
    if after.table() != table_before:
        raise SystemExit("REFUSED: the tensor table changed; the edit is not metadata-only")
    data_sha_after = after.data_sha()
    if data_sha_after != data_sha_before:
        raise SystemExit("REFUSED: tensor data bytes changed")
    print(f"tensor table unchanged: {len(table_before)} tensors")
    print(f"data region sha256 unchanged: {data_sha_after}")
    print(f"wrote {dst} ({dst.stat().st_size} B)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show")
    s.add_argument("path")
    s.add_argument("keys", nargs="+")
    s.set_defaults(func=cmd_show)
    p = sub.add_parser("patch")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", dest="out", required=True)
    p.add_argument("--set", action="append", default=[], required=True)
    p.set_defaults(func=cmd_patch)
    t = sub.add_parser("truncate")
    t.add_argument("--in", dest="inp", required=True)
    t.add_argument("--out", dest="out", required=True)
    t.add_argument("--key", required=True)
    t.add_argument("--keep", type=int, required=True)
    t.set_defaults(func=cmd_truncate)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
