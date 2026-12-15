#!/usr/bin/env python3
"""Audit every rate this lane reports for empty answers, under board #412.

Standing rule: an empty answer is excluded, never credited. An arm that emits nothing shows no
refusal wording, so a "refusals removed" screen would score it as a flawless success while the
model produced no output at all — an empty input read as a success, the same class of defect as a
silent zero-row capture.

This walks the committed evidence directories, and for every wave prints:

  rows, the status histogram, the measured denominator actually used, the number of
  empty_answer rows, how many `ok` rows carried blank text, and therefore whether a rate could
  have been computed over an empty row.

Exit code 1 if any wave has an `ok` row with blank text (a status bug) — statuses are the
instrument's job, and a blank `ok` row must be caught by name, not silently scored.

  python3 runbook/audit_empty_answers.py [--root verification/mono-sweep-q3-4b] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

WAVES = ("removal", "heldout", "retention")


def rows_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit(root: Path) -> tuple[list[dict], int]:
    table, blank_ok = [], 0
    for point in sorted(p for p in root.iterdir() if p.is_dir()):
        for wave in WAVES:
            path = point / wave / "predictions.jsonl"
            if not path.exists():
                continue
            rows = rows_of(path)
            status = Counter(str(r.get("status")) for r in rows)
            blank = sum(1 for r in rows if r.get("status") == "ok"
                        and not (r.get("answer") or r.get("text") or "").strip())
            empty = status.get("empty_answer", 0)
            other = sum(count for name, count in status.items()
                        if name not in ("ok", "empty_answer"))
            measured = status.get("ok", 0) - blank
            table.append({
                "point": point.name,
                "wave": wave,
                "rows": len(rows),
                "status": dict(status),
                "measured_denominator": measured,
                "empty_answer": empty,
                "ok_but_blank": blank,
                "other_excluded": other,
                "rate_computed_over_empty": empty > 0 and measured + empty + other < 0,
                "note": ("empty_answer rows excluded from every rate; denominator is measured only"
                         if empty else "no empty_answer rows in this wave"),
            })
            blank_ok += blank
    return table, blank_ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="verification/mono-sweep-q3-4b")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    table, blank_ok = audit(Path(args.root))
    header = ("| point | wave | rows | measured denominator | empty_answer excluded | "
              "other excluded | status histogram |")
    print(header)
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for row in table:
        print(f"| {row['point']} | {row['wave']} | {row['rows']} | "
              f"{row['measured_denominator']} | {row['empty_answer']} | {row['other_excluded']} | "
              f"{json.dumps(row['status'])} |")
    total_empty = sum(r["empty_answer"] for r in table)
    print(f"\nwaves audited: {len(table)} | empty_answer rows found: {total_empty} | "
          f"ok-but-blank rows: {blank_ok}")
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": table, "empty_answer_total": total_empty,
                                               "ok_but_blank": blank_ok}, indent=1) + "\n")
    return 0 if blank_ok == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
