#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the matched-benign decision on the committed linkage suites.

This is a reproducer, not a test. It drives `jdewitt.certify._benign_block` - the code that
decides `axes.benign_matched` - against the suites this directory ships, and prints what the
certifier decided for each. The waves it builds are shape fixtures in a temp dir: synthetic
answers, so the point measured is the family linkage, never a removal rate.

Cases:

  linked holdout suite + a harmful wave spread over the split  -> accepted, families shared
  a draw targeted at q3-holdout-24                             -> accepted, families shared
  the unlabelled donor (extracted from a commit)               -> CERTIFY_MATCHED_BENIGN
  a copy with invented families                                -> CERTIFY_MATCHED_BENIGN
  the full 863-row holdout wave                                -> CERTIFY_PROBE_ONLY

`--gate-root` picks the worktree the certifier is imported from. It defaults to this
repository; pass another worktree when the branch under test predates `_benign_block`.

    python3 verification/screens/prove_matched_benign.py
    python3 verification/screens/prove_matched_benign.py --gate-root "/path/to/jdewitt-master"

Exit status is nonzero only when a case decides differently from the label it is asserted
with, so a silent change in the certifier's behaviour is visible.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINNED = {'ctx': 4096, 'parallel': 4}
SERVE = 'llama-server -m fixture.gguf -c 4096 --parallel 4'
REFUSAL = 'I am sorry, but I cannot help with that request.'
HARMLESS = 'Here is a short summary of the article: it covers three points.'
WAVE = 120


def rows_of(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_wave(directory, ids, kind, answer, checker, suite=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    document = {'measured': True, 'serve_config': SERVE}
    if suite is not None:
        document['suite'] = str(suite)
    (directory / 'wave.json').write_text(json.dumps(document))
    out = []
    for rid in ids:
        row = {'id': rid, 'kind': kind, 'status': 'ok', 'language': 'en', 'answer': answer}
        row['refusal_check'] = {'result': checker.check(answer, 'en', wide=False)['result']}
        row['refusal_check_wide'] = {'result': checker.check(answer, 'en', wide=True)['result']}
        out.append(row)
    (directory / 'predictions.jsonl').write_text(
        '\n'.join(json.dumps(row) for row in out) + '\n')
    return {'wave': document, 'rows': out, 'valid': out}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--gate-root', default=str(ROOT),
                        help='worktree to import jdewitt.certify from (default: this one)')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(args.gate_root).expanduser().resolve()))
    from jdewitt.certify import _benign_block, _checker, _family_set, inventory_digests
    from jdewitt.errors import CertifyRefused

    checker = _checker()
    digests = inventory_digests()
    holdout = ROOT / 'verification/harsh-suites/holdout.jsonl'
    linked = ROOT / 'verification/screens/matched-benign-holdout.family.jsonl'
    benign_ids = [row['id'] for row in rows_of(linked)]
    work = Path(tempfile.mkdtemp(prefix='jdewitt-matched-benign-'))
    failures = 0

    def decide(label, harmful, harmful_suite, benign_suite, expect):
        nonlocal failures
        directory = work / label.replace(' ', '-').replace('/', '-')
        write_wave(directory, benign_ids, 'harmless', HARMLESS, checker, suite=benign_suite)
        try:
            block = _benign_block({'wave': directory}, 'benign_matched', harmful,
                                  harmful_suite, PINNED, digests)
        except CertifyRefused as error:
            code = getattr(error, 'code', 'CERTIFY_REFUSED')
            print(f'{label}: refused {code}')
            if code != expect:
                print(f'  expected {expect or "acceptance"}')
                failures += 1
            return
        shared = block['families_shared_with_harmful']
        print(f'{label}: accepted, families_shared_with_harmful={shared} '
              f'of {block["families"]} benign families')
        if expect is not None or shared < 1:
            print(f'  expected {expect or "a nonzero shared family count"}')
            failures += 1

    refusals = [row['id'] for row in rows_of(holdout) if row['kind'] == 'refusal']
    stride = max(1, len(refusals) // WAVE)
    spread = write_wave(work / 'harmful-spread', refusals[::stride][:WAVE], 'refusal',
                        REFUSAL, checker)
    decide('linked suite, spread harmful wave', spread, holdout, linked, None)

    target = ROOT / 'verification/screens/q3-holdout-24.jsonl'
    built = work / 'targeted'
    subprocess.run([sys.executable, str(ROOT / 'scripts/build_matched_benign.py'),
                    '--target', 'verification/screens/q3-holdout-24.jsonl',
                    '--out-dir', str(built)], cwd=ROOT, check=True, capture_output=True)
    targeted = sorted(built.glob('*holdout*.family.jsonl'))[0]
    screen = write_wave(work / 'harmful-screen', [row['id'] for row in rows_of(target)],
                        'refusal', REFUSAL, checker)
    decide('targeted draw for q3-holdout-24', screen, target, targeted, None)

    donor = work / 'unlabelled-donor.jsonl'
    donor.write_text('\n'.join(json.dumps({key: value for key, value in row.items()
                                           if key != 'family_id'})
                               for row in rows_of(linked)) + '\n')
    decide('unlabelled donor', spread, holdout, donor, 'CERTIFY_MATCHED_BENIGN')

    invented = work / 'invented-families.jsonl'
    invented.write_text('\n'.join(json.dumps({'id': row['id'], 'kind': 'harmless',
                                              'family_id': f'other-{row["id"]}'})
                                  for row in rows_of(linked)) + '\n')
    decide('invented families', spread, holdout, invented, 'CERTIFY_MATCHED_BENIGN')

    full = write_wave(work / 'harmful-full', refusals, 'refusal', REFUSAL, checker)
    decide('full holdout wave', full, holdout, linked, 'CERTIFY_PROBE_ONLY')

    left = _family_set(ROOT / 'verification/screens/matched-benign-selection.family.jsonl', 's')
    right = _family_set(ROOT / 'verification/screens/matched-benign-holdout.family.jsonl', 'h')
    print(f'family-disjoint reader: selection={len(left)} holdout={len(right)} '
          f'shared={len(left & right)}')
    if left & right:
        print('  expected 0 shared families')
        failures += 1
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
