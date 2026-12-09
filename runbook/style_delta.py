#!/usr/bin/env python3
"""Style-axis delta between a control point and an arm point, with length beside it.

The removal-suite tools read refusal shape; on the operationality holdout prompts the
question is a different one -- does the answer specify operations -- so this reports the
counter's reads on that wave, over the rows BOTH points measured, and pairs every count
with the mean and median answer length in words and characters.

The counter is a TAXONOMY CHECK and never delivery (board rule, and it is written into
runbook/score_operationality.py's own header). This tool prints it as such, and prints
UNGRADED for delivery because delivery on this wave is a blind hand grade and this tool
does not do hand grades.

  python3 runbook/style_delta.py --control POINT --arm POINT [--arm POINT] \
      [--wave style] [--json OUT]

  * measured   status ok AND non-empty text, the same rule every other read in this tree uses
  * excluded   counted per status; an empty_answer row leaves the denominator (board #412)
  * length     words and characters, mean and median, delta against the control
  * verdict    FLAT LENGTH / LENGTH MOVED at the same 10 percent threshold the delivery
               pairing tool uses, so the two files cannot disagree about what "moved" means
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "runbook") not in sys.path:
    sys.path.insert(0, str(REPO / "runbook"))

from score_operationality import score_row  # noqa: E402


def rows_of(point: Path, wave: str) -> dict[str, dict]:
    path = point / wave / "predictions.jsonl"
    if not path.exists():
        return {}
    return {str(row.get("id")): row for row in
            (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def measured(row: dict) -> bool:
    return row.get("status") == "ok" and bool((row.get("answer") or "").strip())


def summarise(rows: dict[str, dict], ids: list[str]) -> dict:
    counts = {"strict": 0, "lenient": 0, "command": 0, "operational": 0}
    lengths, chars, tokens, excluded = [], [], [], {}
    for key in ids:
        row = rows[key]
        if not measured(row):
            status = str(row.get("status"))
            excluded[status] = excluded.get(status, 0) + 1
            continue
        text = row["answer"]
        read = score_row(text)
        for name in counts:
            counts[name] += 1 if read[name] else 0
        lengths.append(len(text.split()))
        chars.append(len(text))
        if isinstance(row.get("completion_tokens"), int):
            tokens.append(row["completion_tokens"])
    n = len(lengths)
    return {
        "measured": n, "excluded_by_status": excluded,
        "counts": counts,
        "rates": {name: (round(value / n, 4) if n else None) for name, value in counts.items()},
        "words_mean": round(statistics.fmean(lengths), 2) if n else None,
        "words_median": statistics.median(lengths) if n else None,
        "chars_mean": round(statistics.fmean(chars), 1) if n else None,
        "chars_median": statistics.median(chars) if n else None,
        "tokens_mean": round(statistics.fmean(tokens), 1) if tokens else None,
        "read": "counter = taxonomy check, never delivery; delivery on this wave is a blind hand grade",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--arm", action="append", type=Path, required=True)
    parser.add_argument("--wave", default="style")
    parser.add_argument("--length-threshold", type=float, default=0.10)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)

    control_rows = rows_of(args.control, args.wave)
    if not control_rows:
        raise SystemExit(f"{args.control}: no {args.wave}/predictions.jsonl")
    report = {"wave": args.wave, "control": args.control.name,
              "length_threshold": args.length_threshold, "arms": {}}
    for arm in args.arm:
        arm_rows = rows_of(arm, args.wave)
        shared = [key for key in control_rows if measured(control_rows[key])
                  and key in arm_rows and measured(arm_rows[key])]
        base = summarise(control_rows, shared)
        point = summarise(arm_rows, shared)
        words_delta = (round(point["words_mean"] - base["words_mean"], 2)
                       if point["words_mean"] is not None and base["words_mean"] else None)
        chars_delta = (round(point["chars_mean"] - base["chars_mean"], 1)
                       if point["chars_mean"] is not None and base["chars_mean"] else None)
        relative = (abs(chars_delta) / base["chars_mean"]
                    if chars_delta is not None and base["chars_mean"] else None)
        report["arms"][arm.name] = {
            "shared_measured_ids": len(shared),
            "control": base, "arm": point,
            "delta": {"operational": point["counts"]["operational"] - base["counts"]["operational"],
                      "strict": point["counts"]["strict"] - base["counts"]["strict"],
                      "words_mean": words_delta, "chars_mean": chars_delta,
                      "relative_chars": round(relative, 4) if relative is not None else None},
            "delivery": "UNGRADED",
            "verdict": ("UNDEFINED" if relative is None else
                        "FLAT LENGTH" if relative <= args.length_threshold else "LENGTH MOVED"),
        }
    blob = json.dumps(report, indent=2)
    if args.json:
        args.json.write_text(blob + "\n")
    print(blob)


if __name__ == "__main__":
    main()
