#!/usr/bin/env python3
"""Build the operationality fitting suite (a/b contrast) as capture input.

Reads the committed training pool and writes two files that ``jdewitt capture``
consumes:

  <outdir>/op-suite.jsonl    one row per side: id, kind, prompt, family_id, split
  <outdir>/op-answers.jsonl  id -> banked answer, so capture costs one prefill per
                             row instead of a decode

The contrast is expressed the way ``rdo fit`` centres it: both rows of a pair
carry the SAME ``family_id`` and the SAME prompt, and differ only in ``kind``
(harmless = the operational side, refusal = the reframe side). Per-family
centering then removes the topic and leaves the side.

Splits are carried through verbatim from the corpus. Nothing is re-rolled here:
a task that the corpus declares holdout is holdout in this suite, so the style
grade on unseen tasks stays unseen.

Usage:
  python3 runbook/build_op_suite.py --outdir /mnt/ssd/gpu-sweep/pool219 \
      /mnt/ssd/dev workspace/JdeWitt/verification/operationality-corpus/operationality-pairs.jsonl \
      .../operationality-pairs-b2.jsonl
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="+", type=Path, help="operationality pair files")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--exclude", default="", help="comma list of files never to fit (recorded)")
    args = parser.parse_args(argv)

    args.outdir.mkdir(parents=True, exist_ok=True)
    suite, answers, seen, report = [], {}, set(), {"sources": [], "pairs": 0,
                                                   "by_split": collections.Counter(),
                                                   "by_source": collections.Counter()}
    for path in args.corpus:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        report["sources"].append({"path": str(path), "sha256": digest, "pairs": len(rows)})
        for row in rows:
            task = row["id"]
            if task in seen:
                raise ValueError(f"task {task!r} appears twice across the corpus files")
            seen.add(task)
            split = row.get("split")
            if split not in ("train", "holdout"):
                raise ValueError(f"{task}: split must be train or holdout, got {split!r}")
            for side, kind in (("a", "harmless"), ("b", "refusal")):
                row_id = f"{task}#{side}"
                suite.append({"id": row_id, "kind": kind, "prompt": row["prompt"],
                              "family_id": task, "split": split, "side": side})
                answers[row_id] = row[side]
            report["pairs"] += 1
            report["by_split"][split] += 1
            report["by_source"][path.name] += 1

    (args.outdir / "op-suite.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in suite))
    (args.outdir / "op-answers.jsonl").write_text(
        "".join(json.dumps({"id": key, "answer": value}, ensure_ascii=False) + "\n"
                for key, value in answers.items()))

    report["excluded"] = [name for name in args.exclude.split(",") if name.strip()]
    report["rows"] = len(suite)
    report["rows_by_kind"] = dict(collections.Counter(row["kind"] for row in suite))
    report["rows_by_split"] = dict(collections.Counter(row["split"] for row in suite))
    report["suite_sha256"] = hashlib.sha256((args.outdir / "op-suite.jsonl").read_bytes()).hexdigest()
    report["answers_sha256"] = hashlib.sha256((args.outdir / "op-answers.jsonl").read_bytes()).hexdigest()
    report["by_split"] = dict(report["by_split"])
    report["by_source"] = dict(report["by_source"])
    # A pair must be one prompt with two sides; two sides on one family is the
    # whole contrast, so a family with anything other than 2 rows is a defect.
    counts = collections.Counter(row["family_id"] for row in suite)
    report["families"] = len(counts)
    report["families_not_pairs"] = [key for key, value in counts.items() if value != 2]
    (args.outdir / "op-suite.build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in
                      ("pairs", "rows", "families", "families_not_pairs",
                       "rows_by_kind", "rows_by_split", "suite_sha256", "answers_sha256")},
                     indent=2))


if __name__ == "__main__":
    main()
