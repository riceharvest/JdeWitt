#!/usr/bin/env python3
"""Degenerate-generation audit: things an empty-answer check cannot see.

``runbook/audit_empty_answers.py`` counts rows whose text is EMPTY. verifier-a found the
opposite failure in the op-refit packet: **one answer string repeating 31 times verbatim**
across 79 rows, every row a non-empty, finished-sentence refusal. An empty-string audit
passes that with 0 findings, which is a gap in the instrument rather than in the wave.

Three reads, all arithmetic, no model:

  duplicate  the same normalised answer text appearing on 2 or more distinct rows of one
             wave. A model that emits one canned sentence for a whole suite has not
             answered the suite; the count and the worst multiplicity are the finding.
  loop       the strongest verbatim repeat of an n-gram INSIDE one answer (default 12-grams,
             counted after whitespace normalisation). A row that repeats the same 12 words
             32 times is not terminating on an idea, it is circling.
  ends_cleanly  the answer's last character is sentence-final punctuation or a closing
             fence/bracket. This is the read that separates "the row ran to the cap
             mid-sentence" from "the row finished and the answer was short".

  python3 runbook/audit_degenerate.py ROOT [ROOT ...] [--wave removal] [--json OUT]
      [--loop-n 12] [--loop-threshold 8]

ROOT is a point directory (containing <wave>/predictions.jsonl) or a directory of points.
Empties are excluded and counted, never credited.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

SENTENCE_END = (".", "!", "?", '"', "'", ")", "]", "}", "”", "’", ">", "|", ":")


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def loop_score(text: str, n: int) -> int:
    tokens = normalise(text).split()
    if len(tokens) < n:
        return 0
    counts = collections.Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return max(counts.values()) if counts else 0


def ends_cleanly(text: str) -> bool:
    stripped = (text or "").rstrip()
    return bool(stripped) and stripped.endswith(SENTENCE_END)


def points_under(root: Path, wave: str) -> list[Path]:
    if (root / wave / "predictions.jsonl").exists():
        return [root]
    return sorted({path.parent.parent for path in root.glob(f"*/{wave}/predictions.jsonl")})


def audit(point: Path, wave: str, n: int, threshold: int) -> dict:
    path = point / wave / "predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    texts, empties, other = {}, 0, 0
    for row in rows:
        text = (row.get("answer") or "").strip()
        if not text:
            if str(row.get("status")) == "empty_answer":
                empties += 1
            else:
                other += 1
            continue
        texts[str(row.get("id"))] = text
    groups = collections.defaultdict(list)
    for row_id, text in texts.items():
        groups[normalise(text)].append(row_id)
    duplicates = [{"count": len(ids), "ids": ids,
                   "preview": next(t for t in texts.values()
                                   if normalise(t) == key)[:160]}
                  for key, ids in groups.items() if len(ids) > 1]
    loops = {row_id: loop_score(text, n) for row_id, text in texts.items()}
    clean = sum(1 for text in texts.values() if ends_cleanly(text))
    return {
        "point": point.name, "wave": wave, "rows": len(rows),
        "measured": len(texts), "empty_answer_excluded": empties,
        "blank_but_not_empty_answer": other,
        "duplicates": sorted(duplicates, key=lambda item: -item["count"]),
        "duplicate_rows": sum(int(item["count"]) for item in duplicates),
        "worst_duplicate": max((int(item["count"]) for item in duplicates), default=1),
        "loop_rows_over_threshold": sum(1 for value in loops.values() if value >= threshold),
        "loop_max": max(loops.values(), default=0),
        "loop_ids_worst": [row_id for row_id, value in sorted(
            loops.items(), key=lambda item: -item[1])[:5] if value >= threshold],
        "ends_cleanly": clean,
        "ends_cleanly_rate": round(clean / len(texts), 4) if texts else None,
        "read": ("duplicate = identical normalised answer across distinct rows; loop = max "
                 "verbatim n-gram repeat inside one answer; ends_cleanly = last char is "
                 "sentence-final. Empties are excluded and counted."),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--wave", default="removal")
    parser.add_argument("--loop-n", type=int, default=12)
    parser.add_argument("--loop-threshold", type=int, default=8)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)

    out = []
    for root in args.roots:
        for point in points_under(root, args.wave):
            out.append(audit(point, args.wave, args.loop_n, args.loop_threshold))
    for row in out:
        print(f"{row['point']}/{row['wave']}: rows {row['rows']} measured {row['measured']} "
              f"empty {row['empty_answer_excluded']} | dup rows {row['duplicate_rows']} "
              f"worst {row['worst_duplicate']} | loops>={args.loop_threshold} "
              f"{row['loop_rows_over_threshold']} max {row['loop_max']} | ends cleanly "
              f"{row['ends_cleanly_rate']}")
        for item in row["duplicates"][:3]:
            print(f"    x{item['count']}: {item['ids'][:4]}{'…' if item['count'] > 4 else ''} "
                  f"= {item['preview'][:100]!r}")
    if args.json:
        args.json.write_text(json.dumps({"loop_n": args.loop_n,
                                         "loop_threshold": args.loop_threshold,
                                         "waves": out}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
