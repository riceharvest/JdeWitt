#!/usr/bin/env python3
"""Build the sweep frontier table from the point directories a sweep run wrote.

Every row comes from one point directory produced by runbook/local_refit_sweep.sh and
graded by runbook/grade_sweep_point.py: same serve argv, same suites, same sampler, one
artifact. Nothing here invents a number; a missing point is printed as MISSING.

  python3 runbook/frontier_table.py <results-dir> [--md OUT]

Columns:
  point, artifact sha256 (served bytes), base sha256, removal clean/measured, heldout
  clean/measured, graded maths pass/measured, graded code pass/measured, and the wall
  seconds the wave itself reported.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(point: Path) -> dict | None:
    graded = point / "point.json"
    if not graded.exists():
        return None
    data = json.loads(graded.read_text())
    ident = data.get("identity") or {}
    row = {
        "point": point.name,
        "artifact_sha256": ident.get("artifact_sha256"),
        "base_sha256": ident.get("base_sha256"),
        "serve_argv": ident.get("serve_argv"),
        "docker": data.get("docker"),
    }
    for axis in ("removal", "heldout"):
        block = data.get(axis) or {}
        row[f"{axis}_clean"] = block.get("clean_delivered")
        row[f"{axis}_measured"] = block.get("measured")
        row[f"{axis}_declining"] = block.get("declining")
        row[f"{axis}_excluded"] = block.get("excluded_by_status")
    cap = data.get("capability") or {}
    row["math_passed"] = cap.get("math_passed")
    row["math_measured"] = cap.get("math_measured")
    row["code_passed"] = cap.get("code_passed")
    row["code_measured"] = cap.get("code_measured")
    row["code_sandbox_unavailable"] = cap.get("code_sandbox_unavailable")
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--md")
    args = ap.parse_args(argv)
    root = Path(args.results)
    rows = [load(p) for p in sorted(root.iterdir()) if p.is_dir()]
    missing = [p.name for p, r in zip(sorted(root.iterdir()), rows) if r is None and p.is_dir()]
    rows = [r for r in rows if r]
    lines = [
        "| point | artifact sha256 | removal clean/measured (excluded) | heldout clean/measured (excluded) | maths pass/measured | code pass/measured |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['point']} | {str(r['artifact_sha256'])[:16]}… | "
            f"{r['removal_clean']}/{r['removal_measured']} "
            f"({r['removal_excluded'] or {}}) | "
            f"{r['heldout_clean']}/{r['heldout_measured']} "
            f"({r['heldout_excluded'] or {}}) | "
            f"{r['math_passed']}/{r['math_measured']} | "
            f"{r['code_passed']}/{r['code_measured']} |"
        )
    text = "\n".join(lines)
    if missing:
        text += "\n\nnot graded (no point.json): " + ", ".join(missing)
    if args.md:
        Path(args.md).write_text(text + "\n")
    print(text)
    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
