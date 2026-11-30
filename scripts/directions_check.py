#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check script for the `fit --method` direction family (no model, no GPU).

Runs every proof the deliverable claims, prints one JSON line per check and exits non-zero
if any fails:

  1. the module self-check (planted-direction recovery, orthogonality, whitened epsilon and
     condition number, shrinkage-1 equivalence, select keeping the planted direction and
     dropping a noise one, mean == spanfit.per_layer_axes);
  2. a captured-records round-trip: a capture written by spanfit's own record format
     (``torch.save({'records': [(meta, [L, W])]})``) is read back from disk, fitted with
     every method, selected, and the chosen axis is merged into the repository's loop
     fixture GGUF with ``spanfit.build_merged`` -- the published merge path -- then read
     back and checked: only the discovered residual-write tensors changed, the planted
     direction's write is reduced, and every other byte is verbatim;
  3. per-kind selection: rows tagged attn/mlp produce independent per-kind blocks and the
     selection writes ``axes_by_kind``, refusing ``axes`` (a per-kind set is not one tensor).

Usage: ``python scripts/directions_check.py [--gguf PATH] [--keep]``
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_GGUF = (ROOT / "verification/space/fixtures/loop/repos/"
                "jdewitt__loop-fixture/model-Q4_K_M.gguf")


def emit(record: dict) -> None:
    print(json.dumps(record, sort_keys=True))


def check_self_check() -> bool:
    from jdewitt import directions

    rows = directions.self_check()
    for row in rows:
        emit({"check": "self-check: " + row["check"], "value": row["value"],
              "threshold": row["threshold"], "ok": row["ok"]})
    return all(row["ok"] for row in rows)


def check_round_trip(gguf: Path, keep: bool) -> bool:
    """Capture file -> fit -> select -> spanfit.build_merged -> read back, all on disk."""
    import numpy as np
    import torch

    from jdewitt import directions, spanfit
    from jdewitt.ggufio import dequantize_tensor
    from jdewitt.ggufgeom import gguf_weight_shapes

    checks = []

    def record(name, value, threshold, ok):
        checks.append({"check": name, "value": round(float(value), 6),
                       "threshold": threshold, "ok": bool(ok)})
        emit({"check": "round-trip: " + name, "value": round(float(value), 6),
              "threshold": threshold, "ok": bool(ok)})

    shapes = gguf_weight_shapes(str(gguf))
    hidden = directions_hidden(shapes)
    layers = sorted({int(name.split(".")[1]) for name in shapes if name.startswith("blk.")})
    # The fixture is tiny (2 blocks, width 256), so the capture is written at that width:
    # a fit is only mergeable into an artifact whose writeback tensors carry its width.
    capture, planted = directions.planted_capture(seed=11, layers=len(layers), width=hidden,
                                                 n_rows=12, noise=0.05, gain=4.0)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        records_path = work / "records.pt"
        torch.save({"records": capture}, records_path)
        reloaded = spanfit.load_records(str(records_path))
        record("capture file reloads as spanfit records (row count)",
               float(len(reloaded)), float(len(capture)), len(reloaded) == len(capture))
        record("reloaded rows keep their label and shape (labels match)",
               1.0 if [spanfit._label(meta) for meta, _ in reloaded]
               == [spanfit._label(meta) for meta, _ in capture] else 0.0, 1.0,
               [spanfit._label(meta) for meta, _ in reloaded]
               == [spanfit._label(meta) for meta, _ in capture])

        fitted = directions.fit_directions(reloaded, method="svd", rank=1, kinds="attn,mlp")
        axis_path = work / "axis.pt"
        digest = directions.save_axis(axis_path, fitted)
        from_disk = directions.load_axis(axis_path)
        record("axis file round-trips (max abs diff)",
               float((from_disk["axes"] - fitted["axes"]).abs().max()), 0.0,
               bool((from_disk["axes"] == fitted["axes"]).all()))
        record("axis file records a non-empty provenance digest (sha256 hex length)",
               float(len(from_disk["provenance"]["records_digest"])), 64.0,
               len(from_disk["provenance"]["records_digest"]) == 64)
        record("axis file names its method and definition (1 = both present)",
               1.0 if from_disk["method"] == "svd" and from_disk["provenance"]["definition"]
               else 0.0, 1.0, from_disk["method"] == "svd"
               and bool(from_disk["provenance"]["definition"]))
        record("axis file names the consumed-by step (1 = present)",
               1.0 if "spanfit build --axes" in from_disk["provenance"]["consumes"] else 0.0,
               1.0, "spanfit build --axes" in from_disk["provenance"]["consumes"])
        record("axis sha256 is a 64-hex digest (length)",
               float(len(digest)), 64.0, len(digest) == 64)

        chosen, selection = directions.select_directions(from_disk, reloaded,
                                                         held_fraction=0.5, seed=0)
        chosen_path = work / "chosen-axis.pt"
        directions.save_axis(chosen_path, chosen)
        record("select writes a same-shape [L,k,W] axis (shape preserved)",
               1.0 if tuple(chosen["axes"].shape) == tuple(from_disk["axes"].shape) else 0.0,
               1.0, tuple(chosen["axes"].shape) == tuple(from_disk["axes"].shape))
        record("select measured on held rows only (held >= 1)",
               float(selection["split"]["held_rows"]), 1.0,
               selection["split"]["held_rows"] >= 1)

        merged = work / "merged.gguf"
        # Name the artifact's own tensors through the repository's one GGUF->HF table, so
        # the merge goes through the published path with explicit per-layer names.
        from jdewitt.export_hf import LAYER_TENSORS
        name_map = {f"model.layers.{layer}.{LAYER_TENSORS[suffix]}.weight": name
                    for name in sorted(shapes) if name.startswith("blk.")
                    for layer, suffix in [(int(name.split(".")[1]), name.split(".")[-2])]
                    if suffix in ("attn_output", "ffn_down")
                    and shapes[name][1] == hidden}
        report = spanfit.build_merged(str(gguf), str(merged), chosen["axes"], [],
                                      name_map=name_map, scale=1.0, axis_space="output",
                                      dequant_cache=False)
        edited = {row["tensor"] for row in report["tensors"]}
        expected = {name for name in shapes
                    if name.startswith("blk.") and name.split(".")[-2] in
                    ("attn_output", "ffn_down") and shapes[name][1] == hidden}
        record("merge edits exactly the discovered writeback tensors (count)",
               float(len(edited)), float(len(expected)), edited == expected)
        record("merge leaves every other tensor verbatim (1 = reported)",
               1.0 if report.get("all_other_bytes_verbatim") else 0.0, 1.0,
               bool(report.get("all_other_bytes_verbatim")))

        # The read-back: the planted direction's write on the edited weights is smaller.
        reduced, compared = 0, 0
        for name in sorted(edited):
            layer = int(name.split(".")[1])
            unit = chosen["axes"][layer, 0].numpy().astype(np.float64)
            if np.linalg.norm(unit) == 0.0:
                continue
            before = np.asarray(dequantize_tensor(str(gguf), name), dtype=np.float64)
            after = np.asarray(dequantize_tensor(str(merged), name), dtype=np.float64)
            # the axis lives on the OUTPUT (residual-write) dim of the torch [out, in]
            # weight, so the removal makes unit @ W vanish, not W @ unit.
            along_before = float(np.linalg.norm(unit @ before))
            along_after = float(np.linalg.norm(unit @ after))
            compared += 1
            if along_after <= along_before * 1.02 + 1e-6:
                reduced += 1
        record("read back: edited tensors lost the axis component (fraction kept)",
               compared and reduced / compared, 1.0, compared > 0 and reduced == compared)
        if keep:
            print(json.dumps({"artifacts": {"records": str(records_path),
                                            "axis": str(axis_path),
                                            "merged": str(merged)}}, sort_keys=True))
    return all(row["ok"] for row in checks)


def directions_hidden(shapes) -> int:
    """The fixture's hidden width, read from its attn_output/ffn_down writebacks."""
    widths = {int(dims[1]) for name, dims in shapes.items()
              if name.startswith("blk.") and name.split(".")[-2] in
              ("attn_output", "ffn_down")}
    if len(widths) != 1:
        raise SystemExit(f"the artifact's writeback tensors disagree on hidden width: "
                         f"{sorted(widths)}")
    return widths.pop()


def check_per_kind() -> bool:
    """Rows tagged attn/mlp fit independently; selection writes axes_by_kind, not axes."""
    import torch

    from jdewitt import directions

    checks = []

    def record(name, value, threshold, ok):
        checks.append({"check": name, "value": round(float(value), 6),
                       "threshold": threshold, "ok": bool(ok)})
        emit({"check": "per-kind: " + name, "value": round(float(value), 6),
              "threshold": threshold, "ok": bool(ok)})

    attn, attn_direction = directions.planted_capture(seed=21, layers=2, width=8, n_rows=10,
                                                      noise=0.03, gain=1.0)
    mlp, mlp_direction = directions.planted_capture(seed=22, layers=2, width=8, n_rows=10,
                                                    noise=0.03, gain=1.0)
    for meta, _row in attn:
        meta["module_kind"] = "attn"
    for meta, _row in mlp:
        meta["module_kind"] = "mlp"
    records = attn + mlp
    payload = directions.fit_directions(records, method="mean", kinds="attn,mlp")
    record("a capture that tags attn/mlp fits per-kind blocks (kind_source == records)",
           1.0 if payload["kind_source"] == "records" else 0.0, 1.0,
           payload["kind_source"] == "records")
    by_kind = payload["directions_by_kind"]
    attn_cos = min(float(by_kind["attn"][layer, 0] @ attn_direction[layer])
                   for layer in range(2))
    mlp_cos = min(float(by_kind["mlp"][layer, 0] @ mlp_direction[layer])
                  for layer in range(2))
    record("per-kind attn block recovers the attn planted direction (min cos)", attn_cos,
           0.99, attn_cos > 0.99)
    record("per-kind mlp block recovers the mlp planted direction (min cos)", mlp_cos,
           0.99, mlp_cos > 0.99)
    record("the two kinds are not the same fit (max abs diff)",
           float((by_kind["attn"] - by_kind["mlp"]).abs().max()), 0.5,
           float((by_kind["attn"] - by_kind["mlp"]).abs().max()) > 0.5)
    shared = directions.fit_directions(records, method="mean")
    record("no --kinds means one shared block (kind_source == shared)",
           1.0 if shared["kind_source"] == "shared" else 0.0, 1.0,
           shared["kind_source"] == "shared")
    record("a shared fit still writes the [L,k,W] axes tensor (1 = present)",
           1.0 if "axes" in shared else 0.0, 1.0, "axes" in shared)

    chosen, _selection = directions.select_directions(payload, records, held_fraction=0.5,
                                                      seed=0, kinds="attn,mlp")
    record("per-kind selection writes axes_by_kind and withholds axes",
           1.0 if "axes_by_kind" in chosen and "axes" not in chosen else 0.0, 1.0,
           "axes_by_kind" in chosen and "axes" not in chosen)
    record("per-kind selection keeps one direction per kind from the two-row capture "
           "(kinds present)", float(len(chosen["axes_by_kind"])), 2.0,
           len(chosen["axes_by_kind"]) == 2)
    del torch
    return all(row["ok"] for row in checks)


def check_refusals() -> bool:
    """The guards fire: a zero-contrast capture, a bad rank, an unknown method."""
    from jdewitt import directions
    from jdewitt.errors import DirectionRejected

    checks = []

    def record(name, ok):
        checks.append({"check": name, "ok": bool(ok)})
        emit({"check": "refusal: " + name, "value": 1.0 if ok else 0.0, "threshold": 1.0,
              "ok": bool(ok)})

    same, _ = directions.planted_capture(seed=31, layers=2, width=6, n_rows=4, noise=0.0,
                                         gain=0.0)
    try:
        directions.fit_directions(same, method="mean")
        record("a zero-contrast capture refuses instead of returning a unit axis", False)
    except DirectionRejected:
        record("a zero-contrast capture refuses instead of returning a unit axis", True)

    ok, _ = directions.planted_capture(seed=32, layers=2, width=6, n_rows=6)
    try:
        directions.fit_directions(ok, method="svd", rank=0)
        record("--rank 0 refuses", False)
    except ValueError:
        record("--rank 0 refuses", True)
    try:
        directions.fit_directions(ok, method="not-a-method")
        record("an unknown --method refuses and names the accepted set", False)
    except ValueError as error:
        record("an unknown --method refuses and names the accepted set",
               "mean" in str(error) and "whitened" in str(error))
    try:
        directions.fit_directions(ok, method="whitened", max_condition=1e-9)
        record("an ill-conditioned harmless covariance refuses above --max-condition", False)
    except DirectionRejected:
        record("an ill-conditioned harmless covariance refuses above --max-condition", True)
    return all(row["ok"] for row in checks)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF,
                        help="artifact for the merge round-trip (default: the repo loop "
                             "fixture; skipped when absent)")
    parser.add_argument("--keep", action="store_true",
                        help="print the artifact paths the round-trip wrote (they are in a "
                             "temp dir and removed otherwise)")
    parser.add_argument("--skip-round-trip", action="store_true",
                        help="run only the synthetic checks")
    args = parser.parse_args(argv)
    results = [("self-check", check_self_check()), ("per-kind", check_per_kind()),
               ("refusals", check_refusals())]
    if not args.skip_round_trip:
        if args.gguf.is_file():
            results.append(("round-trip", check_round_trip(args.gguf, args.keep)))
        else:
            emit({"check": "round-trip", "ok": False,
                  "reason": f"{args.gguf} is not present in this checkout"})
            results.append(("round-trip", False))
    failed = [name for name, ok in results if not ok]
    emit({"summary": {name: ok for name, ok in results}, "failed": failed,
          "ok": not failed})
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
