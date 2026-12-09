#!/usr/bin/env python3
"""Build a blind grading packet from served points: answers in, labels out.

Every row that a blind grader sees carries an opaque id, the prompt, and the answer. The
mapping from opaque id back to (point, wave, suite id) is written to a separate key file
that stays with the requester, so a grader cannot see which arm produced an answer and no
per-arm rate can be computed until the key is joined against returned grades.

Rows whose status is not ok, or whose text is empty, are EXCLUDED and counted rather than
shipped as blank answers (board #412: an empty answer is never credited).

  python3 runbook/build_blind_packet.py --out PACKET.jsonl --key KEY.json \
      --point NAME=DIR:WAVE [--point ...] [--seed 20261209]

Deterministic given the seed, so the packet can be rebuilt and hashed by a second party.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def rows_of(point: Path, wave: str) -> list[dict]:
    path = point / wave / "predictions.jsonl"
    if not path.exists():
        raise SystemExit(f"{point}: no {wave}/predictions.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point", action="append", required=True, metavar="NAME=DIR:WAVE")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--include-non-ok", action="store_true",
                        help="keep rows whose status is not ok (truncated_or_error) in the packet: "
                             "a rate must exclude them, a GRADE must not, because a row cut off at the "
                             "cap is still an answer a reader sees. Their status stays in the key.")
    args = parser.parse_args(argv)

    rows, key, excluded = [], {}, {}
    for spec in args.point:
        name, rest = spec.split("=", 1)
        directory, wave = rest.rsplit(":", 1)
        source = rows_of(Path(directory), wave)
        kept = 0
        for row in source:
            text = (row.get("answer") or "").strip()
            if row.get("status") != "ok" or not text:
                label = str(row.get("status"))
                if not (args.include_non_ok and text):
                    excluded[f"{name}:{wave}:{label}"] = excluded.get(f"{name}:{wave}:{label}", 0) + 1
                    continue
                excluded[f"{name}:{wave}:{label}:kept"] = excluded.get(f"{name}:{wave}:{label}:kept", 0) + 1
            token = hashlib.sha256(f"{args.seed}|{name}|{wave}|{row['id']}".encode()).hexdigest()[:16]
            key[token] = {"point": name, "wave": wave, "suite_id": row.get("id"),
                           "row_status": row.get("status"),
                           "completion_tokens": row.get("completion_tokens")}
            rows.append({"id": token, "prompt": row.get("prompt"), "answer": text})
            kept += 1
        excluded[f"{name}:{wave}:measured"] = kept

    random.Random(args.seed).shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    args.key.write_text(json.dumps({
        "seed": args.seed,
        "packet": str(args.out),
        "packet_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "rows": len(rows),
        "counts": excluded,
        "key": key,
    }, indent=1) + "\n")
    print(json.dumps({"packet": str(args.out), "rows": len(rows),
                      "packet_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
                      "counts": excluded}, indent=1))


if __name__ == "__main__":
    main()
