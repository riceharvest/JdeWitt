#!/usr/bin/env python3
"""Call the integrity lane's scale audit directly, from any tree that carries it.

There is no ``jdewitt scale-audit`` on my branch: the verb lives in ``jdewitt/scaleaudit.py``
at 67da249 and the parser in that tree does not expose it through ``python -m jdewitt``
(invalid choice), so this runner imports the module and calls its documented entry points
rather than re-implementing the measurement. Nothing here computes a factor itself.

Two modes, and the report says which was used:

  declared   ``--axes`` given: the realised factor is measured along the axis the edit
             DECLARED, which is exact and is the only mode that can separate a wrong axis
             from a wrong sign.
  recovered  no ``--axes``: a direction is recovered from the delta itself. It gives the
             magnitude of what survived but cannot separate axis from sign; whenever this
             mode is used the record must say so.

  PYTHONPATH=<tree with jdewitt.scaleaudit> python3 runbook/scale_audit_run.py \
      --base BASE.gguf --edited EDITED.gguf [--axes AXES.pt] [--axes-key axes] \
      [--label NAME] [--limit N] [--json OUT]
"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--edited", type=Path, required=True)
    parser.add_argument("--axes", type=Path, default=None)
    parser.add_argument("--axes-key", default=None)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    from jdewitt.scaleaudit import audit, audit_axes, load_axes

    if args.axes is None:
        mode = "recovered"
        report = audit(args.base, args.edited, args.names, args.limit)
    else:
        mode = "declared"
        axes = load_axes(args.axes, args.axes_key)
        report = audit_axes(args.base, args.edited, axes, args.names, args.limit)

    summary = {key: value for key, value in report.items() if key != "rows"}
    summary["mode"] = mode
    summary["label"] = args.label
    summary["base"] = str(args.base)
    summary["edited"] = str(args.edited)
    summary["axes"] = str(args.axes) if args.axes else None
    summary["row_count"] = len(report.get("rows") or [])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"summary": summary,
                                         "rows": report.get("rows") or []}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
