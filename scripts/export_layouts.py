#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate ``jdewitt/assets/layouts.json`` from ``registry/layouts/*.yaml``.

The YAML files are the single source; the packaged JSON is only the fallback a
wheel needs when it installs without the ``registry`` directory. Run this after
editing a layout, and ``scripts/recipe_check.py`` fails when the two disagree.

  python scripts/export_layouts.py           # write the snapshot
  python scripts/export_layouts.py --check   # exit 1 if the snapshot is stale
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt.layouts import LayoutRegistryError, export_snapshot  # noqa: E402

TARGET = ROOT / 'jdewitt' / 'assets' / 'layouts.json'


def render():
    return json.dumps(export_snapshot(ROOT / 'registry'), indent=2) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='compare the packaged snapshot with the registry; write nothing')
    args = parser.parse_args()
    try:
        body = render()
    except LayoutRegistryError as error:
        print(json.dumps({'ok': False, 'error': str(error)}))
        return 1
    if args.check:
        current = TARGET.read_text() if TARGET.is_file() else None
        ok = current == body
        print(json.dumps({'ok': ok, 'target': str(TARGET.relative_to(ROOT)),
                          'state': 'current' if ok else 'stale or missing'}))
        return 0 if ok else 1
    TARGET.write_text(body)
    print(json.dumps({'ok': True, 'target': str(TARGET.relative_to(ROOT)), 'bytes': len(body)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
