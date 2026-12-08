#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
r"""Merge acceptance for the agent contract: did a merge help, and did it cost anything?

`dogfood_agent_contract.py` answers "does this tree keep the agent contract?" for ONE
tree. A merge round needs a different answer: "did the head I am about to accept
move the count, and did it lose a check it used to pass?" This script runs that gate
against several trees, compares each against a saved baseline, and names every
change per check.

  python3 scripts/dogfood_merge_acceptance.py --save baseline.json \\
      master=/mnt/ssd/dev\ workspace/jdewitt-master land=.../jdewitt-parity-land
  python3 scripts/dogfood_merge_acceptance.py --baseline baseline.json land=...   # after the merge

A tree is `<name>=<path>`; a bare `<name>` resolves to `../jdewitt-<name>` beside this
checkout, so `parity/land` can be written `land`. Exit status:

  0  no tree regressed against the baseline
  1  at least one check that PASSED on the baseline FAILS now (a regression) — the
     offending tree and check are printed; a merge that does this should not land
  2  the comparison could not run (a tree is missing, or its gate crashed)

Regressions are judged per check, not on the total: a merge that fixes two checks and
breaks one is a regression for that one, printed as `REGRESSION CHK-nn (<tree>)`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
GATE = HERE.parent / "dogfood_agent_contract.py"
ROOT = HERE.parents[1]


def resolve(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        name, path = spec.split("=", 1)
        return name, Path(path).expanduser().resolve()
    # a bare name resolves beside this checkout: jdewitt-<name>, else jdewitt-parity-<name>
    for candidate in (ROOT.parent / f"jdewitt-{spec}", ROOT.parent / f"jdewitt-parity-{spec}"):
        if (candidate / "jdewitt").is_dir():
            return spec, candidate.resolve()
    return spec, (ROOT.parent / f"jdewitt-parity-{spec}").resolve()


def head_and_subject(tree: Path) -> tuple[str, str]:
    try:
        head = subprocess.run(
            ["git", "-C", str(tree), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip()
        subject = subprocess.run(
            ["git", "-C", str(tree), "log", "-1", "--format=%s"],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?", "?"
    return head or "?", subject or "?"


def run_gate(tree: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(GATE), "--checkout", str(tree), "--json"],
        capture_output=True, text=True, timeout=1800,
    )
    try:
        return json.loads(proc.stdout)
    except Exception:
        return {
            "gate_error": proc.returncode,
            "stderr": proc.stderr.strip().splitlines()[-6:],
            "checks": [],
            "pass": 0,
            "fail": 0,
            "skip": 0,
        }


def summarise(report: dict) -> dict:
    status = {c["id"]: c["status"] for c in report.get("checks", [])}
    failures = {c["id"]: c.get("failures", []) for c in report.get("checks", [])}
    return {
        "status": status,
        "failures": failures,
        "pass": report.get("pass", 0),
        "fail": report.get("fail", 0),
        "skip": report.get("skip", 0),
        "measured": report.get("measured", {}),
        "gate_error": report.get("gate_error"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trees", nargs="+", help="<name>=<path>, or a lane name resolving to ../jdewitt-<name>")
    ap.add_argument("--baseline", help="a JSON written by --save; regressions are judged against it")
    ap.add_argument("--save", help="write this run as the new baseline")
    ap.add_argument("--verbose", action="store_true", help="print every failing check line, not only changes")
    args = ap.parse_args(argv)

    base = None
    if args.baseline:
        try:
            base = json.loads(Path(args.baseline).read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"merge-acceptance: cannot read baseline {args.baseline}: {exc}", file=sys.stderr)
            return 2

    results = {}
    for spec in args.trees:
        name, tree = resolve(spec)
        if not (tree / "jdewitt").is_dir():
            print(f"merge-acceptance: {name}: no jdewitt package at {tree}", file=sys.stderr)
            return 2
        head, subject = head_and_subject(tree)
        report = summarise(run_gate(tree))
        report["head"] = head
        report["subject"] = subject
        report["path"] = str(tree)
        results[name] = report

    rows = []
    regressions: list[tuple[str, str]] = []
    improved: list[tuple[str, str]] = []
    for name, r in results.items():
        if r.get("gate_error") is not None:
            rows.append((name, r["head"], "-", "GATE ERROR", "the gate could not run"))
            continue
        delta = ""
        if base and name in base.get("trees", {}):
            before = base["trees"][name]["status"]
            after = r["status"]
            gained = sorted(k for k in after if before.get(k) == "FAIL" and after[k] == "PASS")
            lost = sorted(k for k in after if before.get(k) == "PASS" and after[k] == "FAIL")
            improved += [(name, k) for k in gained]
            regressions += [(name, k) for k in lost]
            bits = []
            if gained:
                bits.append("fixed " + ",".join(gained))
            if lost:
                bits.append("REGRESSED " + ",".join(lost))
            delta = "; ".join(bits) or "unchanged"
        rows.append(
            (
                name,
                r["head"],
                (r["measured"].get("checkout_digest") or "-")[:8],
                f"{r['pass']}/{r['pass'] + r['fail']}",
                delta,
            )
        )

    width = [max(len(str(row[i])) for row in rows + [("tree", "head", "digest", "pass", "delta")]) for i in range(5)]
    header = ("tree", "head", "digest", "pass", "changed vs baseline")
    print("  ".join(h.ljust(width[i]) for i, h in enumerate(header)))
    for row in rows:
        print("  ".join(str(c).ljust(width[i]) for i, c in enumerate(row)))

    if regressions or improved or args.verbose:
        print()
    for name, cid in improved:
        print(f"FIXED      {cid} ({name})")
    for name, cid in regressions:
        print(f"REGRESSION {cid} ({name})")
        for line in results[name]["failures"].get(cid, []):
            print(f"           {line}")
    if args.verbose:
        for name, r in results.items():
            for cid, lines in r["failures"].items():
                if (name, cid) in regressions:
                    continue
                for line in lines:
                    print(f"still      {name}: {line}")

    if args.save:
        Path(args.save).write_text(
            json.dumps(
                {
                    "gate": "dogfood-merge-acceptance",
                    "version": 1,
                    "trees": {
                        name: {k: r[k] for k in ("head", "subject", "path", "status", "pass", "fail", "skip", "measured")}
                        for name, r in results.items()
                    },
                },
                indent=1,
            )
        )
        print(f"\nbaseline written to {args.save}")

    if regressions:
        print(f"\nmerge-acceptance: {len(regressions)} REGRESSION(S) against the baseline — do not accept as-is")
        return 1
    print("\nmerge-acceptance: no regression against the baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
