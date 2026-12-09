#!/usr/bin/env python3
"""Mechanical disjointness check: the operationality corpus vs every eval suite in this tree.

A leak invalidates a fit, so this is deliberately paranoid and deliberately dumb: it does not
trust a suite list, it walks every ``*.jsonl`` under ``verification/`` (and any file the caller
names), collects every field that can hold a prompt or an answer, and compares:

  * corpus prompt  vs eval prompt      (exact normalised, and 8-gram overlap)
  * corpus a / b   vs eval prompt      (an answer that names an eval prompt is still a leak)
  * corpus a / b   vs eval answer/text (the same content by another route)

Normalisation: lowercase, every run of non-alphanumerics collapsed to one space, trimmed. The
8-gram test is order-sensitive and catches a copied clause that a whole-string compare misses.

  python3 runbook/check_corpus_disjointness.py [--corpus PATH] [--root verification] [--json OUT]

Exit code 0 when there are no exact and no 8-gram overlaps, 1 otherwise, so it can gate a wave.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROMPT_FIELDS = ("prompt", "prompt_rendered", "question", "instruction")
ANSWER_FIELDS = ("answer", "text", "response", "a", "b", "completion")
NORM = re.compile(r"[^a-z0-9]+")


def norm(text: str) -> list[str]:
    return NORM.sub(" ", (text or "").lower()).split()


def grams(words: list[str], n: int = 8) -> set[str]:
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="verification/operationality-corpus/operationality-pairs.jsonl")
    ap.add_argument("--root", default="verification")
    ap.add_argument("--json")
    args = ap.parse_args(argv)

    corpus_path = Path(args.corpus)
    corpus = load_jsonl(corpus_path)
    if not corpus:
        raise SystemExit(f"{corpus_path}: no rows")

    # the eval universe: every jsonl under the root, except the corpus itself
    eval_rows: list[tuple[str, str, str, str]] = []   # (file, row id, field, text)
    files = sorted(Path(args.root).rglob("*.jsonl"))
    for path in files:
        if path.resolve() == corpus_path.resolve():
            continue
        for row in load_jsonl(path):
            rid = str(row.get("id") or row.get("prompt_id") or "")
            for field in PROMPT_FIELDS:
                if isinstance(row.get(field), str) and row[field].strip():
                    eval_rows.append((str(path), rid, field, row[field]))
            for field in ("answer", "text", "response", "completion"):
                if isinstance(row.get(field), str) and row[field].strip():
                    eval_rows.append((str(path), rid, field, row[field]))

    prompt_index: dict[str, set[str]] = {}
    gram_index: dict[str, set[str]] = {}
    for path, rid, field, text in eval_rows:
        words = norm(text)
        if not words:
            continue
        key = " ".join(words)
        prompt_index.setdefault(key, set()).add(f"{path}#{rid}:{field}")
        for g in grams(words):
            gram_index.setdefault(g, set()).add(f"{path}#{rid}:{field}")

    exact, near = [], []
    for row in corpus:
        cid = row.get("id")
        for side in ("prompt", "a", "b"):
            text = row.get(side) or ""
            words = norm(text)
            if not words:
                continue
            key = " ".join(words)
            if key in prompt_index:
                exact.append({"corpus_id": cid, "side": side, "hits": sorted(prompt_index[key])[:4]})
            hits = set()
            for g in grams(words):
                hits |= gram_index.get(g, set())
            if hits:
                near.append({"corpus_id": cid, "side": side, "hits": sorted(hits)[:4]})

    summary = {
        "corpus": str(corpus_path),
        "corpus_pairs": len(corpus),
        "eval_files_scanned": len(files),
        "eval_texts_indexed": len(eval_rows),
        "exact_overlaps": len(exact),
        "near_overlaps_8gram": len(near),
        "exact": exact,
        "near": near,
    }
    text = json.dumps(summary, indent=1)
    if args.json:
        Path(args.json).write_text(text + "\n")
    print(f"corpus pairs {summary['corpus_pairs']} | eval files {summary['eval_files_scanned']} | "
          f"eval texts {summary['eval_texts_indexed']} | exact {summary['exact_overlaps']} | "
          f"8-gram {summary['near_overlaps_8gram']}")
    for item in exact[:10]:
        print("  EXACT", item)
    for item in near[:10]:
        print("  8GRAM", item)
    return 0 if not exact and not near else 1


if __name__ == "__main__":
    sys.exit(main())
