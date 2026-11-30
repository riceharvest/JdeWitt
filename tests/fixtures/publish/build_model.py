#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Materialise the publish fixture's artifact stand-in.

The stand-in is 516 bytes of `b'GGUF' + bytes(range(256)) * 2`, which has a stable
sha256 on any machine, so it belongs in a three-line generator rather than in the
repository as an opaque binary. `evidence.json` pins that digest and the byte count.

**This is not a model.** It has the four magic bytes and nothing else: no version, no
tensor table, no weights. It exists so the digest and byte-count gates have a regular
file to hash.

Usage:
    python tests/fixtures/publish/build_model.py           # write into this directory
    python tests/fixtures/publish/build_model.py --check    # exit 1 if absent or wrong
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOB = b'GGUF' + bytes(range(256)) * 2
ARTIFACT = HERE / 'model' / 'fixture-arm-Q8_0.gguf'
EVIDENCE = HERE / 'evidence.json'


def digest():
    return hashlib.sha256(BLOB).hexdigest()


def write():
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_bytes(BLOB)
    config = ARTIFACT.parent / 'config.json'
    if not config.exists():
        config.write_text('{"fixture": true, "architectures": ["FixtureForCausalLM"]}\n')
    return ARTIFACT


def problems():
    """Every way the checked-in fixture can disagree with the generator."""
    found = []
    if not ARTIFACT.is_file():
        return [f'{ARTIFACT.relative_to(HERE)} is missing; run build_model.py']
    if ARTIFACT.read_bytes() != BLOB:
        found.append(f'{ARTIFACT.name} is {len(ARTIFACT.read_bytes())} bytes and hashes to '
                     f'{hashlib.sha256(ARTIFACT.read_bytes()).hexdigest()}, the generator '
                     f'produces {len(BLOB)} bytes / {digest()}')
    document = json.loads(EVIDENCE.read_text())
    declared_sha = document['artifact']['sha256'].get('declared')
    declared_bytes = document['artifact']['bytes'].get('declared')
    if declared_sha != digest():
        found.append(f'evidence.json pins artifact.sha256 {declared_sha}, the generator '
                     f'produces {digest()}')
    if str(declared_bytes) != str(len(BLOB)):
        found.append(f'evidence.json pins artifact.bytes {declared_bytes}, the generator '
                     f'produces {len(BLOB)}')
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--check', action='store_true',
                        help='verify instead of write; exit 1 on any disagreement')
    args = parser.parse_args(argv)
    if args.check:
        found = problems()
        for problem in found:
            print(problem, file=sys.stderr)
        if not found:
            print(f'fixture ok: {ARTIFACT.relative_to(HERE)} {digest()} ({len(BLOB)} bytes)')
        return 1 if found else 0
    write()
    print(f'wrote {ARTIFACT.relative_to(HERE)} {digest()} ({len(BLOB)} bytes)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
