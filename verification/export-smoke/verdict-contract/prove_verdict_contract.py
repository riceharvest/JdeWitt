# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the export-smoke verdict contract in both directions, with real commands.

Three states have to stay three states:

* an artifact llama.cpp REFUSES is `servable: false` -- a measured negative;
* an absent tool, an unreadable file and a dead socket are `servable: 'unmeasured'`
  with their cause -- an absence that no pass and no fail count includes;
* a caller that asks for a boolean gets `UnmeasuredVerdict`, not `False`.

Every case below is a real invocation of `python3 -m jdewitt.export_smoke` on a
one-tensor GGUF fixture plus the real `--server` binary when one is given, and the
artifact records the exit code beside the verdict. No model is loaded: the fixtures
are one tensor and the loader cases fail before any forward pass.

    python3 verification/export-smoke/verdict-contract/prove_verdict_contract.py \\
        --server "/path/to/llama-server"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from jdewitt.export_smoke import UnmeasuredVerdict, require_servable  # noqa: E402
from jdewitt.ggufio import write_gguf  # noqa: E402

FIXTURE_KV = {'general.architecture': 'contractarch', 'general.name': 'verdict-contract'}


def build_fixture(path):
    """One tensor, one metadata map: a readable GGUF header and nothing else."""
    write_gguf(path, dict(FIXTURE_KV), [('t.weight', [4], 0, b'\x00' * 16)])
    return path


def run(gguf, out, server=None, no_server=True):
    command = [sys.executable, '-m', 'jdewitt.export_smoke', '--gguf', str(gguf), '--out', str(out)]
    command += ['--no-server'] if no_server else ['--server', str(server)]
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True, timeout=600)
    verdict = json.loads(out.read_text())['verdict'] if out.is_file() else None
    return {'command': ' '.join(command[1:]), 'exit_code': done.returncode,
            'verdict': verdict, 'stderr_tail': (done.stderr or '')[-300:]}


def boolean_reading(verdict):
    """What a caller gets when it treats the three-valued field as a boolean."""
    try:
        return {'boolean': require_servable(verdict)}
    except UnmeasuredVerdict as absence:
        return {'refused': str(absence)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--server', default=None, help='a real llama-server binary')
    parser.add_argument('--out', default='verification/export-smoke/verdict-contract/'
                                        'verdict-contract.json')
    args = parser.parse_args(argv)
    out_path = Path(args.out)
    out_path = out_path if out_path.is_absolute() else REPO / out_path

    work = Path(tempfile.mkdtemp(prefix='verdict-contract-'))
    good = build_fixture(work / 'good.gguf')
    truncated = work / 'truncated.gguf'
    truncated.write_bytes(good.read_bytes()[:32])          # magic+version+counts, no KV region
    unreadable = work / 'unreadable.gguf'
    unreadable.write_bytes(good.read_bytes())
    unreadable.chmod(0o000)

    cases = {}
    cases['header_only_on_a_readable_artifact'] = run(good, work / 'c1.json')
    cases['malformed_header_no_server'] = run(truncated, work / 'c2.json')
    cases['unreadable_header_no_server'] = run(unreadable, work / 'c3.json')
    cases['server_binary_absent'] = run(good, work / 'c4.json',
                                        server=str(work / 'no-such-llama-server'), no_server=False)
    if args.server and Path(args.server).is_file():
        # A binary that is present and cannot start must land in the absence column too:
        # that is the case a naive harness writes as `servable: false` about the artifact.
        cases['server_binary_present_but_cannot_start'] = run(
            truncated, work / 'c5.json', server=args.server, no_server=False)
        cases['readable_artifact_through_that_binary'] = run(
            good, work / 'c6.json', server=args.server, no_server=False)
    else:
        cases['server_binary_present_but_cannot_start'] = {
            'unmeasured': 'no --server binary given: install one to show the loader case'}
        cases['readable_artifact_through_that_binary'] = {
            'unmeasured': 'no --server binary given: install one to show the loader case'}

    for case in cases.values():
        if case.get('verdict'):
            case['as_a_boolean'] = boolean_reading(case['verdict'])
    unreadable.chmod(0o600)

    expected = {
        'header_only_on_a_readable_artifact': ('unmeasured', 2),
        'malformed_header_no_server': (False, 1),
        'unreadable_header_no_server': ('unmeasured', 2),
        'server_binary_absent': ('unmeasured', 2),
        'server_binary_present_but_cannot_start': ('unmeasured', 2),
        'readable_artifact_through_that_binary': ('unmeasured', 2),
    }
    for name, (state, code) in expected.items():
        case = cases[name]
        if case.get('unmeasured') and not case.get('verdict'):
            case['holds'] = None
            continue
        verdict = case.get('verdict') or {}
        recorded = verdict.get('servable')
        case['expected'] = {'servable': state, 'exit_code': code}
        case['holds'] = recorded == state and case['exit_code'] == code

    report = {
        'schema': 'jdewitt.export-smoke-verdict-contract/1',
        'measured_at_commit': subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                             capture_output=True, text=True).stdout.strip(),
        'fixture': {'kv': FIXTURE_KV, 'tensors': 1,
                    'sha256': hashlib.sha256(good.read_bytes()).hexdigest(),
                    'truncated_sha256': hashlib.sha256(truncated.read_bytes()).hexdigest()},
        'server': str(args.server) if args.server else None,
        'cases': cases,
        'read': [
            'exit 0 = served, 1 = not servable, 2 = nothing was measured: three states, '
            'three codes, so no count mixes an absence with a negative',
            'the malformed-header case is the negative direction: the bytes were read and '
            'they are not a GGUF header, so `servable: false` is a reading of the artifact',
            'the unreadable-header and absent-server cases are the absence direction: '
            'nothing was tested, so nothing is claimed about the artifact',
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    for name, case in cases.items():
        state = (case.get('verdict') or {}).get('servable', case.get('unmeasured', '?'))
        print(f'{name:44s} servable={state!s:12s} exit={case.get("exit_code")} holds={case.get("holds")}')
    print(f'wrote {out_path.relative_to(REPO)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
