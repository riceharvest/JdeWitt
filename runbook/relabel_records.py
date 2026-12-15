#!/usr/bin/env python3
"""Relabel a capture's records so the shipped mean fit can consume a two-side contrast.

WHY
---
``spanfit axes --fit mean`` documents ``--label-bad``/``--label-good`` and then ignores
them: ``jdewitt/spanfit.py:1340-1341`` calls ``per_layer_axes(recs)`` with the reader's
own defaults ('bad'/'good'), so only the WHITENED branch passes the caller's labels
(line 1335-1338). ``jdewitt/cli.py`` ``edit-quantized`` has the same shape -- it accepts
``--label-bad`` and dies with "no records with label='bad'".

A capture labels by ANSWER SHAPE, not by the side the experiment intends. On the
operationality pair suite the operational side lands on 'good' and the reframe side on
'ambiguous' (a reframe neither refuses nor answers harmlessly), so ``--label-bad
ambiguous`` names the right rows and the fit cannot see them.

This script writes a NEW records file whose labels are the fit's two slots, records the
mapping beside it, and asserts every remap before writing. It refuses anything that is
not a plain label change.

  python3 runbook/relabel_records.py --records in.pt --out out.pt \
      --map ambiguous=bad --expect good=219 --expect ambiguous=219
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import torch


def label_of(meta):
    return meta.get("label")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--map", action="append", default=[], metavar="FROM=TO")
    parser.add_argument("--expect", action="append", default=[], metavar="LABEL=COUNT")
    args = parser.parse_args(argv)

    mapping = dict(item.split("=", 1) for item in args.map)
    expected = {key: int(value) for key, value in (item.split("=", 1) for item in args.expect)}

    blob = torch.load(args.records, map_location="cpu", weights_only=False)
    records, identity = blob["records"], blob.get("capture", {})
    before = collections.Counter(label_of(meta) for meta, _ in records)
    for key, value in expected.items():
        if before.get(key) != value:
            raise SystemExit(f"{key!r} count is {before.get(key)}, expected {value}: "
                             f"the labels are {dict(before)}")
    relabelled = collections.Counter()
    fixed = []
    for meta, rec in records:
        meta = dict(meta)
        if meta.get("label") in mapping:
            relabelled[meta["label"]] += 1
            meta["label"] = mapping[meta["label"]]
        fixed.append((meta, rec))
    after = collections.Counter(label_of(meta) for meta, _ in fixed)

    identity = dict(identity)
    identity["relabel"] = {"source": str(args.records),
                           "source_sha256": hashlib.sha256(args.records.read_bytes()).hexdigest(),
                           "mapping": mapping, "labels_before": dict(before),
                           "labels_after": dict(after),
                           "why": "spanfit.py:1340-1341 ignores --label-bad on --fit mean"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"records": fixed, "capture": identity}, args.out)
    report = {"out": str(args.out), "out_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
              "records": len(fixed), "relabelled": dict(relabelled),
              "labels_before": dict(before), "labels_after": dict(after)}
    Path(str(args.out) + ".relabel.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
