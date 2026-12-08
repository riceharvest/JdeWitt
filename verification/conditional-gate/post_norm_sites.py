#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read a committed graph trace and report which operator each residual writer needs.

    python verification/conditional-gate/post_norm_sites.py \
        --graph verification/gemma4/graph-gemma4-12b.json \
        --out verification/conditional-gate/post-norm-sites.json

No model, no torch: the trace is the evidence and this is arithmetic over it. The output
is what `docs/CONDITIONAL-GATE.md` quotes for Task 4.4's architectural blocker, so it is
regenerated rather than typed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from jdewitt.graphtrace import injection_sites  # noqa: E402
from jdewitt.residual_inject import GATES, architecture_support_report  # noqa: E402

SCHEMA = 'jdewitt-post-norm-sites-v1'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--graph', type=Path,
                        default=ROOT / 'verification/gemma4/graph-gemma4-12b.json')
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'verification/conditional-gate/post-norm-sites.json')
    args = parser.parse_args()
    trace = json.loads(args.graph.read_text())
    sites = injection_sites(trace)
    support = architecture_support_report(
        architecture=(trace.get('model') or {}).get('model_type'),
        writers=trace.get('writers'), has_site_bias=False)
    report = {
        'schema': SCHEMA,
        'source': str(args.graph.resolve().relative_to(ROOT)) if args.graph.resolve().is_relative_to(ROOT) else str(args.graph),
        'model': trace.get('model'),
        'counts': {key: sites[key] for key in ('writers', 'linear_write', 'post_norm')},
        'hook_point_count': len(sites['hook_points']),
        'hook_points': sites['hook_points'],
        'support': support,
        'gates': list(GATES),
        'note': sites['note'],
    }
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'source': report['source'], 'counts': report['counts'],
                      'hook_point_count': report['hook_point_count'],
                      'written': str(args.out)}, indent=2))


if __name__ == '__main__':
    main()
