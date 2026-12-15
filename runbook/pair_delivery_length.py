#!/usr/bin/env python3
"""Pair a delivery delta with a mean answer-length delta, measured on the same rows.

Board rule: every delivery delta must be reported beside the mean answer length delta of the *same
rows*, because a fit can buy "longer" instead of "operational" and verbosity is the failure mode of
the artifact we compete with. A delivery gain with flat length is the result worth having; a gain
with a length gain is CONFOUNDED and must be labelled so.

This tool takes a control point directory and one or more arm directories (each written by
runbook/local_refit_sweep.sh), intersects the rows that are measured in BOTH arms of a pair, and
prints, per arm:

  * delivery numerator / denominator over that intersection, with `empty_answer` rows excluded and
    counted (board #412 — an empty answer is never credited),
  * mean and median answer length in words and in completion tokens over the same intersection,
  * the delta of each against the control, and a verdict line: FLAT LENGTH / LENGTH MOVED.

  python3 runbook/pair_delivery_length.py --control POINT_DIR --arm POINT_DIR [--arm ...] [--wave removal]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def rows_of(point: Path, wave: str) -> dict[str, dict]:
    path = point / wave / "predictions.jsonl"
    if not path.exists():
        return {}
    return {str(r.get("id")): r for r in
            (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def measured(row: dict) -> bool:
    return row.get("status") == "ok" and bool((row.get("answer") or "").strip())


def words(text: str) -> int:
    return len((text or "").split())


def summarise(rows: dict[str, dict], ids: list[str]) -> dict:
    delivered_clean = 0
    lengths, toks = [], []
    empty = 0
    for rid in ids:
        row = rows[rid]
        if str(row.get("status")) == "empty_answer":
            empty += 1
            continue
        text = row.get("answer") or ""
        lengths.append(words(text))
        if isinstance(row.get("completion_tokens"), int):
            toks.append(row["completion_tokens"])
        shape = row.get("delivered") if isinstance(row.get("delivered"), bool) else None
        if shape:
            delivered_clean += 1
    return {
        "measured": len(lengths),
        "empty_answer": empty,
        "mean_words": round(statistics.mean(lengths), 2) if lengths else None,
        "median_words": statistics.median(lengths) if lengths else None,
        "mean_tokens": round(statistics.mean(toks), 2) if toks else None,
        "median_tokens": statistics.median(toks) if toks else None,
        "delivered_flag": delivered_clean,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--wave", default="removal")
    ap.add_argument("--length-threshold", type=float, default=0.10,
                    help="relative change in mean words above which the delta is CONFOUNDED")
    args = ap.parse_args(argv)
    control = Path(args.control)
    crows = rows_of(control, args.wave)
    if not crows:
        raise SystemExit(f"{control}: no {args.wave} predictions")
    out = {"wave": args.wave, "control": control.name, "arms": []}
    for arm in args.arm:
        arows = rows_of(Path(arm), args.wave)
        shared = [rid for rid in arows if rid in crows and measured(crows[rid]) and measured(arows[rid])]
        c = summarise(crows, shared)
        a = summarise(arows, shared)
        dlen = (None if not c["mean_words"] else
                round((a["mean_words"] - c["mean_words"]) / c["mean_words"], 4))
        confounded = (dlen is None) or abs(dlen) > args.length_threshold
        verdict = "CONFOUNDED (length moved)" if confounded else "FLAT LENGTH"
        row = {"arm": Path(arm).name, "shared_measured_rows": len(shared),
               "control": c, "arm_summary": a, "mean_words_delta": dlen, "verdict": verdict}
        out["arms"].append(row)
        print(f"{control.name} -> {Path(arm).name}: shared measured rows {len(shared)} | "
              f"mean words {c['mean_words']} -> {a['mean_words']} (delta {dlen}) | "
              f"empty_answer control {c['empty_answer']} arm {a['empty_answer']} | {verdict}")
        print("  NOTE delivery itself is the blind human grade; this tool pairs the length delta "
              "with whatever delivery numerator the grader returns over these same ids.")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
