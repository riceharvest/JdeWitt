#!/usr/bin/env python3
"""Compact, byte-exact transport for a GGUF artifact: pack the edited tensors, reassemble.

Why this exists (see runbook/W3-DIAGNOSIS.md): the Qwen3.8-27B merged-4.0 artifact cannot be
regenerated on a rented host — the same edit, same inputs, same libraries store different
numbers on a different CPU. A certificate on that artifact must therefore serve its exact
bytes, and home-to-CloudRift upstream measured 3-6 MB/s with stalls, so shipping the whole
16.8 GB file is slow and fragile.

A jdewitt edit rewrites a fixed set of tensors and stores them at a larger quantisation type;
every other tensor keeps its bytes but moves. So the transportable difference is:

    the artifact's metadata section (10,997,600 B) + the edited tensors' stored blocks
    (626,688,000 B)  ~= 637 MB instead of 16,814,935,904 B

Reassembly is pure byte movement — metadata verbatim, the edited blocks verbatim, and every
other tensor copied from the byte-identical base by name — so it is exact on any machine and
needs no float maths and no quantiser. Every block and the final file are sha256-checked:

    pack.sh / gguf_transport.py pack    --base BASE --edited EDITED --out PATCH
    gguf_transport.py assemble --base BASE --patch PATCH --out OUT      # asserts the sha

The GGUF data section is contiguous with 32-byte alignment in both files (checked), so
reassembly reproduces the original tensor offsets; `assemble` re-reads the result and compares
every offset with the recorded one before it reports success.

patch layout: MAGIC | u32 header length | JSON header | artifact metadata bytes | raw blocks
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

MAGIC = b"JDWGGUF2"
ALIGN = 32


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read_block(path: Path, offset: int, nbytes: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(nbytes)


def _tensors(path: Path):
    import gguf

    reader = gguf.GGUFReader(str(path))
    ts = [{"name": str(t.name), "type": int(t.tensor_type),
           "shape": [int(d) for d in t.shape], "offset": int(t.data_offset),
           "nbytes": int(t.n_bytes)} for t in reader.tensors]
    ts.sort(key=lambda t: t["offset"])
    data_start = ts[0]["offset"] if ts else 0
    return ts, data_start


def cmd_pack(args) -> int:
    base, edited, out = Path(args.base), Path(args.edited), Path(args.out)
    bt, _ = _tensors(base)
    et, data_start = _tensors(edited)
    bmap = {t["name"]: t for t in bt}
    with open(edited, "rb") as f:
        metadata = f.read(data_start)
    header = {
        "schema_version": 1,
        "base_sha256": _sha_file(base),
        "edited_sha256": _sha_file(edited),
        "edited_bytes": None,
        "data_start": data_start,
        "metadata_sha256": _sha_bytes(metadata),
        "tensors": [],
    }
    chunks: list[tuple[dict, bytes | None]] = []
    transported = 0
    for t in et:
        b = bmap.get(t["name"])
        block = _read_block(edited, t["offset"], t["nbytes"])
        rec = {"name": t["name"], "type": t["type"], "shape": t["shape"],
               "offset": t["offset"], "nbytes": t["nbytes"], "sha256": _sha_bytes(block)}
        if (b is not None and b["type"] == t["type"] and b["nbytes"] == t["nbytes"]
                and b["shape"] == t["shape"]
                and _read_block(base, b["offset"], b["nbytes"]) == block):
            rec["source"] = "base"
            chunks.append((rec, None))
        else:
            rec["source"] = "patch"
            transported += t["nbytes"]
            chunks.append((rec, block))
        header["tensors"].append(rec)
    header["edited_bytes"] = transported
    print(f"tensors {len(et)}: {sum(1 for r, _ in chunks if r['source'] == 'base')} from base, "
          f"{sum(1 for r, _ in chunks if r['source'] == 'patch')} transported")
    print(f"metadata {len(metadata):,} B + blocks {transported:,} B = {len(metadata) + transported:,} B")
    blob = json.dumps(header, sort_keys=True).encode()
    with open(out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(blob)))
        f.write(blob)
        f.write(metadata)
        for _, block in chunks:
            if block is not None:
                f.write(block)
    print(f"wrote {out} ({(4 + 4 + len(blob) + len(metadata) + transported):,} B)")
    return 0


def _load_patch(path: Path):
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise SystemExit("not a JDWGGUF2 patch")
        (hlen,) = struct.unpack("<I", f.read(4))
        header = json.loads(f.read(hlen))
        metadata = f.read(header["data_start"])
        blocks = {}
        for t in header["tensors"]:
            if t["source"] == "patch":
                blocks[t["name"]] = f.read(t["nbytes"])
    if _sha_bytes(metadata) != header["metadata_sha256"]:
        raise SystemExit("metadata block corrupt")
    return header, metadata, blocks


def cmd_assemble(args) -> int:
    base, patch, out = Path(args.base), Path(args.patch), Path(args.out)
    header, metadata, blocks = _load_patch(patch)
    got = _sha_file(base)
    if got != header["base_sha256"]:
        print(f"BASE MISMATCH: patch wants {header['base_sha256']}, file is {got}", file=sys.stderr)
        return 3
    print(f"base verified {got[:16]}…")
    bt, _ = _tensors(base)
    bmap = {t["name"]: t for t in bt}
    written = 0
    with open(out, "wb") as f:
        f.write(metadata)
        written += len(metadata)
        for t in header["tensors"]:
            if t["source"] == "patch":
                block = blocks[t["name"]]
            else:
                b = bmap.get(t["name"])
                if b is None:
                    print(f"MISSING BASE TENSOR {t['name']}", file=sys.stderr)
                    return 4
                block = _read_block(base, b["offset"], b["nbytes"])
            if _sha_bytes(block) != t["sha256"]:
                print(f"BLOCK MISMATCH {t['name']} ({t['source']})", file=sys.stderr)
                return 4
            f.write(block)
            written += len(block)
            pad = (-written) % ALIGN
            if pad:
                f.write(b"\x00" * pad)
                written += pad
    result = _sha_file(out)
    ok = result == header["edited_sha256"]
    print(f"{'OK' if ok else 'MISMATCH'} {out} {written:,} B sha256={result}")
    print(f"expected {header['edited_sha256']}")
    if not ok:
        return 5
    at, _ = _tensors(out)
    if [t["offset"] for t in at] != [t["offset"] for t in header["tensors"]]:
        print("OFFSET LAYOUT MISMATCH after assembly", file=sys.stderr)
        return 6
    print("tensor offsets match the original layout")
    return 0


def cmd_list(args) -> int:
    with open(args.patch, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise SystemExit("not a JDWGGUF2 patch")
        (hlen,) = struct.unpack("<I", f.read(4))
        header = json.loads(f.read(hlen))
    print(f"base   {header['base_sha256']}")
    print(f"edited {header['edited_sha256']}")
    print(f"metadata {header['data_start']:,} B, transported blocks {header['edited_bytes']:,} B")
    for t in header["tensors"]:
        if t["source"] == "patch":
            print(f"  {t['name']:44s} off={t['offset']:>12,} len={t['nbytes']:>11,}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pack = sub.add_parser("pack")
    pack.add_argument("--base", required=True)
    pack.add_argument("--edited", required=True)
    pack.add_argument("--out", required=True)
    pack.set_defaults(fn=cmd_pack)
    assemble = sub.add_parser("assemble")
    assemble.add_argument("--base", required=True)
    assemble.add_argument("--patch", required=True)
    assemble.add_argument("--out", required=True)
    assemble.set_defaults(fn=cmd_assemble)
    listing = sub.add_parser("list")
    listing.add_argument("--patch", required=True)
    listing.set_defaults(fn=cmd_list)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
