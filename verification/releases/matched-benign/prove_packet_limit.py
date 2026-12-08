#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the benign-suite limit reaches the packet, and that its absence refuses.

The limit is the honesty statement about this suite: the prompts are derived, so a
refusal on them is over-refusal on a templated topic probe, not on a natural benign
request. It used to be read from `registered.benign.limit` while the manifest writes
`limits` as a list, so the read produced None, the print never fired, and the caveat
never reached the packet — the one place it matters.

Three cases, run through `assemble_packet.py`'s own `main(['--check'])`, not a copy
of its logic:

  1. the committed manifest -> the derived-prompt limit is printed;
  2. a manifest whose benign entry states no limits -> CONTRACT PROBLEM and exit 1;
  3. the same manifest with the limits restored -> the problem is gone.

Case 2 patches the module's MANIFEST path, so the committed manifest is never edited.
Run from the worktree root:

    python3 verification/releases/matched-benign/prove_packet_limit.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

PACKET = ROOT / 'verification/releases/qwen38-27b/assemble_packet.py'
MANIFEST = ROOT / 'verification/releases/matrix.manifest.json'
CAVEAT = 'the prompts are DERIVED'


def load_module():
    spec = importlib.util.spec_from_file_location('assemble_packet_under_proof', PACKET)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(module) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = module.main(['--check'])
    return code, out.getvalue()


def main() -> int:
    failures = 0
    module = load_module()

    code, output = run(module)
    printed = [line for line in output.splitlines() if line.strip().startswith('limit:')]
    caveat = [line for line in printed if CAVEAT in line]
    print(f'1. committed manifest: exit {code}, {len(printed)} limit line(s), '
          f'derived-prompt caveat {"present" if caveat else "MISSING"}')
    if not caveat:
        print('  the caveat never reached the packet: this is the defect being fixed')
        failures += 1

    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    del manifest['registered']['benign']['limits']
    work = Path(tempfile.mkdtemp(prefix='jdewitt-packet-limit-'))
    stripped_path = work / 'matrix.manifest.json'
    stripped_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    original = module.MANIFEST
    module.MANIFEST = stripped_path
    try:
        code, output = run(module)
    finally:
        module.MANIFEST = original
    refused = code == 1 and 'states no limits' in output
    print(f'2. benign entry with no limits: exit {code}, refusal '
          f'{"present" if refused else "MISSING"}')
    if not refused:
        print('  a packet that cannot state its benign suite limit was not refused')
        for line in output.splitlines():
            if 'CONTRACT PROBLEM' in line and 'limit' in line:
                print(f'  {line.strip()}')
        failures += 1

    restored = json.loads(MANIFEST.read_text(encoding='utf-8'))
    restored['registered']['benign']['limits'] = manifest['registered']['benign'].get(
        'limits', ['restored'])
    restored_path = work / 'matrix.manifest.restored.json'
    restored_path.write_text(json.dumps(restored, indent=2) + '\n', encoding='utf-8')
    module.MANIFEST = restored_path
    try:
        code, output = run(module)
    finally:
        module.MANIFEST = original
    cleared = 'states no limits' not in output
    print(f'3. limits restored: the refusal is {"gone" if cleared else "still present"}')
    if not cleared:
        failures += 1
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
