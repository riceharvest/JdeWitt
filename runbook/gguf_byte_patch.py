#!/usr/bin/env python3
"""Byte-range patch for a GGUF artifact: transport the edited bytes, not the whole file.

Why: runbook/W3-DIAGNOSIS.md shows the merged-4.0 artifact reproduces on its producing host
and not on a rented host — the same edit on the same bytes with the same libraries stores
different numbers on a different CPU. So a certificate on that artifact has to serve the
exact bytes, and the only safe way to move them is to move the stored bytes themselves.

A jdewitt edit changes a fixed set of tensors and leaves every other byte alone, so the
transportable difference is the edited tensors' raw blocks (626,688,000 B for the 27B arm),
not the 16.8 GB file. This tool writes those blocks plus their (offset, length, name), and
applies them to a byte-identical base. Applying is a copy: no float maths, no quantizer, so
the result is exact on any machine, and the caller asserts the full-file sha256 afterwards.

    gguf_byte_patch.py diff --base BASE.gguf --edited EDITED.gguf --out patch.bin
    gguf_byte_patch.py apply --base BASE.gguf --patch patch.bin --out OUT.gguf
    gguf_byte_patch.py list --patch patch.bin

patch.bin layout: an 8-byte magic 'JDWPATCH1', a 4-byte little-endian JSON header length, the
JSON header {"base_sha256", "edited_sha256", "edited_bytes", "tensors":[{name,offset,length,
sha256}]}, then the raw blocks concatenated in listed order. Standard library + gguf only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

MAGIC = b"JDWPATCH1"


def _tensors(path: Path):
    import gguf

    reader = gguf.GGUFReader(str(path))
    out = [{"name": str(t.name), "offset": int(t.data_offset), "nbytes": int(t.n_bytes)}
           for t in reader.tensors]
    return reader, out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_diff(args) -> int:
    base, edited = Path(args.base), Path(args.edited)
    rb, tb = _tensors(base)
    re_, te = _tensors(edited)
    if [t["name"] for t in tb] != [t["name"] for t in te]:
        print("tensor name lists differ; this is not the same container", file=sys.stderr)
        return 2
    differing = []
    with open(base, "rb") as fb, open(edited, "rb") as fe:
        for b, e in zip(tb, te):
            if b["nbytes"] != e["nbytes"]:
                print(f"size differs on {b['name']}: {b['nbytes']} vs {e['nbytes']}", file=sys.stderr)
                return 2
            fb.seek(b["offset"])
            fe.seek(e["offset"])
            if fb.read(b["nbytes"]) != fe.read(e["nbytes"]):
                differing.append(e)
    total = sum(t["nbytes"] for t in differing)
    print(f"differing tensors: {len(differing)} of {len(tb)}; bytes to transport: {total:,}")
    header = {"base_sha256": _sha256(base), "edited_sha256": _sha256(edited),
              "edited_bytes": total, "tensors": []}
    with open(args.out, "wb") as out, open(edited, "rb") as fe:
        out.write(MAGIC)
        out.write(struct.pack("<I", 0))          # placeholder, rewritten below
        for t in differing:
            fe.seek(t["offset"])
            block = fe.read(t["nbytes"])
            header["tensors"].append({"name": t["name"], "offset": t["offset"],
                                      "length": t["nbytes"],
                                      "sha256": hashlib.sha256(block).hexdigest()})
            out.write(block)
        blob = json.dumps(header, sort_keys=True).encode()
        out.seek(len(MAGIC))
        out.write(struct.pack("<I", len(blob)))
        out.write(blob)
    print(f"wrote {args.out}: {len(differing)} blocks, {total:,} bytes, base {header['base_sha256'][:16]}…")
    return 0


def _read_patch(path: Path):
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise SystemExit("not a JDWPATCH1 file")
        (hlen,) = struct.unpack("<I", f.read(4))
        header = json.loads(f.read(hlen))
        blocks = {}
        for t in header["tensors"]:
            blocks[t["name"]] = f.read(t["length"])
    return header, blocks


def cmd_list(args) -> int:
    header, _ = _read_patch(Path(args.patch))
    print(f"base   {header['base_sha256']}")
    print(f"edited {header['edited_sha256']}")
    print(f"blocks {len(header['tensors'])}, bytes {header['edited_bytes']:,}")
    for t in header["tensors"]:
        print(f"  {t['name']:44s} off={t['offset']:>12,} len={t['length']:>11,} sha={t['sha256'][:16]}…")
    return 0


def cmd_apply(args) -> int:
    base, patch, out = Path(args.base), Path(args.patch), Path(args.out)
    header, blocks = _read_patch(patch)
    got = _sha256(base)
    if header["base_sha256"] != got:
        print(f"BASE MISMATCH: patch wants {header['base_sha256']}, file is {got}", file=sys.stderr)
        return 3
    print(f"base verified {got[:16]}…; copying {base.stat().st_size:,} B -> {out}")
    with open(base, "rb") as src, open(out, "wb") as dst:
        while True:
            chunk = src.read(1 << 25)
            if not chunk:
                break
            dst.write(chunk)
    with open(out, "r+b") as dst:
        for t in header["tensors"]:
            block = blocks[t["name"]]
            if hashlib.sha256(block).hexdigest() != t["sha256"]:
                print(f"PATCH BLOCK CORRUPT: {t['name']}", file=sys.stderr)
                return 4
            dst.seek(t["offset"])
            dst.write(block)
    result = _sha256(out)
    ok = result == header["edited_sha256"]
    print(f"{'OK ' if ok else 'MISMATCH '} {out} sha256={result}")
    print(f"expected {header['edited_sha256']}")
    return 0 if ok else 5


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    diff = sub.add_parser("diff")
    diff.add_argument("--base", required=True)
    diff.add_argument("--edited", required=True)
    diff.add_argument("--out", required=True)
    diff.set_defaults(fn=cmd_diff)
    apply = sub.add_parser("apply")
    apply.add_argument("--base", required=True)
    apply.add_argument("--patch", required=True)
    apply.add_argument("--out", required=True)
    apply.set_defaults(fn=cmd_apply)
    listing = sub.add_parser("list")
    listing.add_argument("--patch", required=True)
    listing.set_defaults(fn=cmd_list)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
