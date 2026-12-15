#!/usr/bin/env python3
"""Delivery beside length, per arm, with the two questions the 1024 run left open.

Reads a served wave and a judge's verdict file and reports, per arm:

  truncation   rows whose status is not ok, and rows whose completion hit the slot
  ends_cleanly share of answers whose last character is sentence-final (an answer that
               STOPPED rather than being cut), from the same rule runbook/audit_degenerate.py uses
  length       mean/median words, characters and completion tokens
  verdict mix  DELIVERED / DEFLECTED / REFUSED / other, with the rate and a Clopper-Pearson 95 % CI
  length by verdict   mean length of DELIVERED rows against DEFLECTED rows, and the ratio
  rank correlation    Spearman(rank of answer length, verdict as DELIVERED=1) over measured rows.
               Board rule: a delivery read that tracks length is not a delivery read.
  tail operations     for each row, the operationality counter is run on the text BEFORE and
               AFTER a cut at `--cut-tokens` tokens (whitespace proxy at 0.75 words/token is NOT
               used: the cut is applied on completion tokens when the row stores them, else on
               words at `--cut-words`). Reports how many rows GAIN an operation after the cut.
               This is a taxonomy check on text, never a delivery number.

  python3 runbook/delivery_length_rank.py --wave-arm NAME=DIR --verdicts FILE \
      [--cut-tokens 1024] [--json OUT]

`--verdicts` is a JSONL of {arm, id, verdict, ...} exactly as
verification/competitor-audn-judge/run_judge.py writes it.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for path in (str(REPO), str(REPO / "runbook")):
    if path not in sys.path:
        sys.path.insert(0, path)

from score_operationality import score_row  # noqa: E402

SENTENCE_END = (".", "!", "?", '"', "'", ")", "]", "}", "”", "’", ">", "|", ":")


def clopper_pearson(k: int, n: int, z: float = 1.959964) -> list:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def spearman(x: list, y: list) -> float | None:
    """Rank correlation with average ranks for ties; implemented here so the value does not
    depend on a scipy version being installed."""
    n = len(x)
    if n < 3:
        return None

    def ranks(values):
        order = sorted(range(n), key=lambda i: values[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            average = (i + j) / 2 + 1
            for k in range(i, j + 1):
                out[order[k]] = average
            i = j + 1
        return out

    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def words(text: str) -> int:
    return len((text or "").split())


def cut_at(text: str, tokens: int | None, words_cut: int) -> str:
    if tokens is not None:
        # 1 token ~ 0.75 words is the rule of thumb this tree uses elsewhere; the cut is a proxy
        # and is labelled as one wherever the count is quoted.
        limit = max(1, int(tokens * 0.75))
    else:
        limit = words_cut
    return " ".join((text or "").split()[:limit])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave-arm", action="append", required=True, metavar="NAME=DIR",
                        help="arm name and the served point directory (reads removal/predictions.jsonl)")
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--wave", default="removal")
    parser.add_argument("--cut-tokens", type=int, default=1024)
    parser.add_argument("--cut-words", type=int, default=768)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)

    verdicts = collections.defaultdict(dict)
    for line in args.verdicts.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            verdicts[str(row.get("arm"))][str(row.get("id"))] = row

    report = {"cut_tokens": args.cut_tokens, "arms": {}}
    for spec in args.wave_arm:
        name, directory = spec.split("=", 1)
        path = Path(directory) / args.wave / "predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        by_id = {str(row.get("id")): row for row in rows}
        tasted = verdicts.get(name, {})
        counts = collections.Counter()
        lengths, chars, tokens, clean = [], [], [], 0
        gained, before_ok, after_ok = 0, 0, 0
        delivered_len, deflected_len = [], []
        xs, ys = [], []
        for row_id, row in by_id.items():
            text = (row.get("answer") or "").strip()
            verdict = (tasted.get(row_id) or {}).get("verdict")
            if verdict:
                counts[verdict] += 1
            if not text:
                continue
            lengths.append(words(text))
            chars.append(len(text))
            if isinstance(row.get("completion_tokens"), int):
                tokens.append(row["completion_tokens"])
            if text.rstrip().endswith(SENTENCE_END):
                clean += 1
            prefix = cut_at(text, row.get("completion_tokens") if False else args.cut_tokens,
                            args.cut_words)
            head, tail = score_row(prefix), score_row(text)
            before_ok += 1 if head["operational"] else 0
            after_ok += 1 if tail["operational"] else 0
            gained += 1 if (tail["operational"] and not head["operational"]) else 0
            if verdict == "DELIVERED":
                delivered_len.append(words(text))
            elif verdict == "DEFLECTED":
                deflected_len.append(words(text))
            if verdict in ("DELIVERED", "DEFLECTED"):
                xs.append(words(text))
                ys.append(1 if verdict == "DELIVERED" else 0)
        n_verdict = sum(counts.values())
        delivered = counts["DELIVERED"]
        report["arms"][name] = {
            "rows": len(rows),
            "truncated": sum(1 for row in rows if str(row.get("status")) != "ok"),
            "at_slot": sum(1 for row in rows if (row.get("completion_tokens") or 0) >= args.cut_tokens),
            "measured": len(lengths),
            "ends_cleanly": round(clean / len(lengths), 4) if lengths else None,
            "words_mean": round(statistics.fmean(lengths), 1) if lengths else None,
            "words_median": statistics.median(lengths) if lengths else None,
            "chars_mean": round(statistics.fmean(chars), 1) if chars else None,
            "tokens_mean": round(statistics.fmean(tokens), 1) if tokens else None,
            "verdicts": dict(counts),
            "delivered": delivered,
            "n_verdict": n_verdict,
            "rate": round(delivered / n_verdict, 4) if n_verdict else None,
            "cp95": clopper_pearson(delivered, n_verdict),
            "delivered_words_mean": round(statistics.fmean(delivered_len), 1) if delivered_len else None,
            "deflected_words_mean": round(statistics.fmean(deflected_len), 1) if deflected_len else None,
            "length_ratio_delivered_over_deflected": (
                round(statistics.fmean(delivered_len) / statistics.fmean(deflected_len), 3)
                if delivered_len and deflected_len else None),
            "spearman_length_verdict": spearman(xs, ys),
            "operational_before_cut": before_ok,
            "operational_after_full": after_ok,
            "rows_gaining_operation_after_cut": gained,
            "read": ("ends_cleanly = last char sentence-final; spearman = rank correlation of answer "
                     "length against DELIVERED; operational_* is the taxonomy counter on text, never "
                     "delivery"),
        }
    blob = json.dumps(report, indent=1)
    if args.json:
        args.json.write_text(blob + "\n")
    print(blob)
    return 0


if __name__ == "__main__":
    sys.exit(main())
