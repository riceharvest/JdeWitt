#!/usr/bin/env python3
"""Validate every committed board report under the contract it declares.

The board report is versioned (`jdewitt-board-v3` today, `jdewitt-board-v2` for the
reports that put the scoring command in `serve_argv`, `jdewitt-board-v1` for
everything written before the serve identity was recorded), and a report NAMES its
contract in `board_contract`. This walks every `board-*.json` in the tree, routes
each on its own declaration, validates it under that contract, and prints the table.
It exits 1 if any report that declares a contract fails it, if a legacy report is
accepted by the strict path, or if a report cannot be read under any contract here.

What it asserts:

  1. every committed board report validates under the contract it declares, and the
     count per contract is reported;
  2. a board produced NOW by the writer (`jdewitt board --answers`, a real command
     flow, no GPU and no server) satisfies the strict current contract;
  3. a v1 report fed to the strict contract is refused, and the first problem says
     why it does not qualify as a current board rather than only which key is absent;
  4. a report whose `board_contract` names a version this build does not know is
     refused instead of being read under whichever contract happens to accept it;
  5. the committed current board with its scoring command stripped is refused, naming
     `BOARD_SCORING_ARGV_MISSING`: a saved-answers record may not report no command;
  6. that board with an absolute host path planted in `scoring_argv` is refused, naming
     `BOARD_SCORING_ARGV_HOST_PATH`, and with a serve argv it never had is refused,
     naming `BOARD_SAVED_ANSWERS_NAMES_A_SERVER`.

Files matching `board-*.json` that are not board reports at all (test fixtures,
board-reads sidecars, eval-engine fixtures and release packets written before the
classifier sha was required) are listed with the reason each one fails, so nothing
is skipped silently. They fail the v1 contract for a shape reason, not an identity
reason: `$.classifier: required and missing` was already true at baseline 55e1f06.

Usage:
    python verification/board-contract/check.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from jdewitt.schemas import (BOARD_CONTRACT_CURRENT, BOARD_CONTRACT_LEGACY,  # noqa: E402
                            board_contract_schema, validate_artifact)

ANSWERS = REPO / 'verification' / 'eval-engine' / 'fixtures' / 'loop-answers.jsonl'


def board_files():
    """Every board report candidate in the tree, by filename, in a stable order."""
    return sorted(path for path in REPO.glob('**/board-*.json')
                  if '.git' not in path.parts)


def main():
    files = board_files()
    if not files:
        print('FAILED: no board-*.json reports found')
        return 1
    legacy, current, unknown, not_a_board = [], [], [], []
    for path in files:
        document = json.loads(path.read_text())
        result = validate_artifact(path, 'board')
        row = (path.relative_to(REPO).as_posix(), result)
        if board_contract_schema(document) is None:
            unknown.append(row)
        elif not result['valid']:
            not_a_board.append(row)
        elif result['contract'] == BOARD_CONTRACT_LEGACY:
            legacy.append(row)
        else:
            current.append(row)

    failures = []
    under_verification = sum(1 for path in files if path.relative_to(REPO).parts[0] == 'verification')
    print(f'board-*.json found: {len(files)} '
          f'({under_verification} under verification/, {len(files) - under_verification} under tests/)')
    print(f'  {BOARD_CONTRACT_LEGACY:18s} (declared or pre-versioning): {len(legacy):3d} valid')
    print(f'  {BOARD_CONTRACT_CURRENT:18s} (declared):                 {len(current):3d} valid')
    print(f'  declined as not a board report:                            {len(not_a_board):3d}')
    print(f'  unknown contract version:                                  {len(unknown):3d}')
    if legacy:
        print('\nlegacy boards, validated on the fields v1 had '
              '(all of them report serve_identity.carried = false):')
        for name, result in legacy:
            carried = result['serve_identity']
            if carried['carried']:
                failures.append(f'{name}: a v1 board claims to carry a serve identity')
            print(f'  ok  {name}  [contract {result["contract"]}]')
    if current:
        print('\ncurrent boards, validated on the strict contract:')
        for name, result in current:
            print(f'  ok  {name}  [contract {result["contract"]}]')
    if not (legacy or current):
        failures.append('no committed board validated under any contract')
    if unknown:
        print('\nrefused: an unrecognised board_contract declaration')
        for name, result in unknown:
            print(f'  --  {name}: {result["problems"][0][:120]}')
            failures.append(f'{name}: declares a contract this build does not know')
    if not_a_board:
        print('\nnot board reports under any published contract (each fails on shape, '
              'as it did at baseline 55e1f06):')
        for name, result in not_a_board:
            print(f'  --  {name}: {result["problems"][0][:110]}')
            if not (result['problems'] or [''])[0].startswith('$.'):
                failures.append(f'{name}: fails on {result["problems"][0][:90]}, which is not a '
                                f'missing shape field: this is a board report being rejected by a '
                                f'rule it should satisfy, not a file that is not a board report')

    # 2. a board the writer produces now satisfies the strict contract.
    produced = Path(tempfile.mkdtemp(prefix='jdewitt-board-contract-')) / 'board-new.json'
    done = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'board',
                           '--answers', str(ANSWERS), '--out', str(produced)],
                          cwd=REPO, capture_output=True, text=True)
    print('\na board written now, through the real command flow:')
    if done.returncode != 0:
        failures.append(f'the board command failed: {done.stderr.strip()[:200]}')
    else:
        fresh = validate_artifact(produced, 'board.command.json')
        declared = json.loads(produced.read_text()).get('board_contract')
        if not fresh['valid']:
            failures.append('a board written now does not satisfy the strict contract: '
                            + '; '.join(fresh['problems'][:2]))
        elif declared != BOARD_CONTRACT_CURRENT:
            failures.append(f'a board written now declares {declared!r}')
        else:
            print(f'  ok  declares {declared}, valid under board.command.json, '
                  f'serve_identity.carried={fresh["serve_identity"]["carried"]} '
                  f'({fresh["serve_identity"]["reason"][:60]}...)')

    # 3. a legacy board on the strict path is refused for the right reason.
    print('\na legacy board fed to the strict path:')
    if not legacy:
        failures.append('no legacy board to test the strict path with')
    else:
        name, _ = legacy[0]
        strict = validate_artifact(REPO / name, 'board.command.json')
        first = (strict['problems'] or [''])[0]
        if strict['valid']:
            failures.append(f'{name} passed the strict contract')
        elif not first.startswith('BOARD_CONTRACT_NOT_CURRENT'):
            failures.append(f'{name} was refused, but not for being non-current: {first[:120]}')
        else:
            print(f'  ok  {name}: refused, first problem BOARD_CONTRACT_NOT_CURRENT')

    # 4. an unknown declaration is refused rather than quietly accepted.
    print('\na report declaring a contract this build does not know:')
    if legacy:
        name, _ = legacy[0]
        document = json.loads((REPO / name).read_text())
        document['board_contract'] = 'jdewitt-board-v99'
        probe = Path(tempfile.mkdtemp(prefix='jdewitt-board-contract-')) / 'board-v99.json'
        probe.write_text(json.dumps(document))
        unknown_result = validate_artifact(probe, 'board')
        first = (unknown_result['problems'] or [''])[0]
        if unknown_result['valid'] or not first.startswith('BOARD_CONTRACT_UNKNOWN'):
            failures.append(f'an unknown contract version was not refused: {first[:120]}')
        else:
            print('  ok  refused with BOARD_CONTRACT_UNKNOWN')

    # 5. the strict contract refuses a saved-answers board with no scoring command.
    print('\ncurrent saved-answers board with its scoring command stripped:')
    if not current:
        failures.append('no current board to strip the scoring command from')
    else:
        name, _ = current[0]
        document = json.loads((REPO / name).read_text())
        document['scoring_argv'] = None
        document.get('config', {})['scoring_argv'] = None
        stripped = Path(tempfile.mkdtemp(prefix='jdewitt-board-contract-')) / 'board-no-argv.json'
        stripped.write_text(json.dumps(document))
        stripped_result = validate_artifact(stripped, 'board.command.json')
        first = (stripped_result['problems'] or [''])[0]
        if stripped_result['valid']:
            failures.append(f'{name} with scoring_argv null still passed the strict contract')
        elif not first.startswith('BOARD_SCORING_ARGV_MISSING'):
            failures.append(f'{name} with scoring_argv null was refused, but not for a missing '
                            f'scoring command: {first[:120]}')
        else:
            print(f'  ok  {name} with scoring_argv null: refused, '
                  f'first problem BOARD_SCORING_ARGV_MISSING')

    # 6. an absolute host path in the scoring command is refused, and a serve argv that
    # claims a server on a saved board is refused: the two ways this record could stop
    # being reproducible elsewhere.
    print('\nthe same board with a host path planted in its scoring command:')
    if current:
        name, _ = current[0]
        document = json.loads((REPO / name).read_text())
        document['scoring_argv'] = ['jdewitt', 'board', '--answers',
                                    '/mnt/ssd/dev workspace/answers.jsonl']
        host = Path(tempfile.mkdtemp(prefix='jdewitt-board-contract-')) / 'board-host-path.json'
        host.write_text(json.dumps(document))
        host_result = validate_artifact(host, 'board.command.json')
        first = (host_result['problems'] or [''])[0]
        if host_result['valid']:
            failures.append(f'{name} with an absolute scoring_argv passed the strict contract')
        elif not first.startswith('BOARD_SCORING_ARGV_HOST_PATH'):
            failures.append(f'{name} with an absolute scoring_argv was refused, but not for the '
                            f'host path: {first[:120]}')
        else:
            print('  ok  refused, first problem BOARD_SCORING_ARGV_HOST_PATH')

        print('\nthe same board claiming a serve argv it never had:')
        document = json.loads((REPO / name).read_text())
        document['serve_argv'] = ['llama-server', '-m', 'artifact.gguf']
        lying = Path(tempfile.mkdtemp(prefix='jdewitt-board-contract-')) / 'board-serve-argv.json'
        lying.write_text(json.dumps(document))
        lying_result = validate_artifact(lying, 'board.command.json')
        first = (lying_result['problems'] or [''])[0]
        if lying_result['valid']:
            failures.append(f'{name} claiming a serve argv passed the strict contract')
        elif not first.startswith('BOARD_SAVED_ANSWERS_NAMES_A_SERVER'):
            failures.append(f'{name} claiming a serve argv was refused, but not for that: '
                            f'{first[:120]}')
        else:
            print('  ok  refused, first problem BOARD_SAVED_ANSWERS_NAMES_A_SERVER')

    print()
    if failures:
        print(f'FAILED: {len(failures)} assertion(s) do not hold')
        for failure in failures:
            print(f'  - {failure}')
        return 1
    print(f'OK: {len(legacy) + len(current)} committed board reports validate under the '
          f'contract they declare ({len(legacy)} v1, {len(current)} current); '
          f'{len(not_a_board)} board-*.json files are not board reports and are named above.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
