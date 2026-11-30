#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write the six verify-read reports REGISTRY6.md cites, from the synthetic fixtures.

    PYTHONPATH=. python verification/registry6/verify_read.py \
        --out verification/registry6/read-reports

Each report is what ``jdewitt verify-read --layout <family> <fixture>`` emits. The
fixtures are built by jdewitt.layoutfixtures.write_trace (the project's own GGUF
writer), so a pass is a header claim about a synthetic file, not about any real
checkpoint: none of these six families has a downloaded GGUF here.
"""
import argparse
import json
import tempfile
from pathlib import Path

from jdewitt import layoutfixtures
from jdewitt.layouts import verify_read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='verification/registry6/read-reports')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as work:
        for family in layoutfixtures.TRACE_FAMILIES:
            path = Path(work) / f'{family}.gguf'
            layoutfixtures.write_trace(path, family)
            report = verify_read(family, path)
            (out / f'{family}.json').write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
            rows.append({'layout': family, 'ok': report['ok'],
                         'gguf_architecture': report['gguf_architecture'],
                         'layers': report['layers'],
                         'declared': {role: len(names) for role, names in report['declared'].items()},
                         'resolved': {role: len(names) for role, names in report['resolved'].items()},
                         'refusal': report.get('refusal')})
    print(json.dumps({'ok': all(row['ok'] for row in rows), 'rows': rows,
                      'note': 'synthetic fixtures only; no real checkpoint of these six was read'},
                     indent=1))
    return 0 if all(row['ok'] for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
