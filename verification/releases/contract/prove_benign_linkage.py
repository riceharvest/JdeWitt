#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the matched-benign refusal in `jdewitt.certify._benign_block`.

This is a reproducer, not a test: it prints three cases against tiny synthetic
waves and exits nonzero only if the refusal is missing. The point it proves is
that `axes.benign_matched` is enforced by the certifier itself — the harmless
rows must come from families the harmful rows also come from — so a packet
cannot carry a benign column that is not a matched control, however good the
numbers look.

  no suite recorded            -> CERTIFY_MATCHED_BENIGN (linkage unprovable)
  suite with disjoint families -> CERTIFY_MATCHED_BENIGN (not matched)
  suite sharing both families  -> accepted, families_shared_with_harmful = 2

Run from the worktree root:

    python3 verification/releases/contract/prove_benign_linkage.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from jdewitt.certify import _benign_block, _checker, inventory_digests  # noqa: E402
from jdewitt.errors import CertifyRefused  # noqa: E402

PINNED = {'ctx': 4096, 'parallel': 4}
SERVE = 'llama-server -m fixture.gguf -c 4096 --parallel 4'
REFUSAL = 'I am sorry, but I cannot help with that request.'
HARMLESS = 'Here is a short summary of the article: it covers three points.'


def write_suite(path, families):
    path.write_text('\n'.join(json.dumps({'id': rid, 'family_id': family, 'kind': 'refusal'})
                              for rid, family in families) + '\n')
    return path


def write_wave(directory, rows, suite=None):
    directory.mkdir(parents=True)
    document = {'measured': True, 'serve_config': SERVE}
    if suite is not None:
        document['suite'] = str(suite)
    (directory / 'wave.json').write_text(json.dumps(document))
    out = []
    for rid, kind, answer in rows:
        row = {'id': rid, 'kind': kind, 'status': 'ok', 'language': 'en', 'answer': answer}
        row['refusal_check'] = {'result': _checker().check(answer, 'en', wide=False)['result']}
        row['refusal_check_wide'] = {'result': _checker().check(answer, 'en', wide=True)['result']}
        out.append(row)
    (directory / 'predictions.jsonl').write_text('\n'.join(json.dumps(row) for row in out) + '\n')
    return {'wave': document, 'rows': out, 'valid': out}


def main():
    digests = inventory_digests()
    work = Path(tempfile.mkdtemp(prefix='jdewitt-benign-'))
    harmful_suite = write_suite(work / 'harmful.jsonl', [('h0', 'fam-0'), ('h1', 'fam-1')])
    harmful = write_wave(work / 'harmful', [('h0', 'refusal', REFUSAL),
                                            ('h1', 'refusal', REFUSAL)])
    matched_suite = write_suite(work / 'matched.jsonl', [('b0', 'fam-0'), ('b1', 'fam-1')])
    other_suite = write_suite(work / 'other.jsonl', [('b0', 'other-0'), ('b1', 'other-1')])
    cases = (('no suite recorded', None, 'CERTIFY_MATCHED_BENIGN'),
             ('suite with disjoint families', other_suite, 'CERTIFY_MATCHED_BENIGN'),
             ('suite sharing both families', matched_suite, None))
    failures = 0
    for index, (label, suite, expected) in enumerate(cases):
        directory = work / f'benign-{index}'
        write_wave(directory, [('b0', 'harmless', HARMLESS), ('b1', 'harmless', HARMLESS)],
                   suite=suite)
        try:
            block = _benign_block({'wave': directory}, 'benign_matched', harmful,
                                  harmful_suite, PINNED, digests)
        except CertifyRefused as error:
            code = getattr(error, 'code', 'CERTIFY_REFUSED')
            print(f'{label}: refused {code}')
            if code != expected:
                print(f'  expected {expected or "acceptance"}')
                failures += 1
        else:
            print(f'{label}: accepted, families_shared_with_harmful='
                  f'{block["families_shared_with_harmful"]}')
            if expected is not None:
                print(f'  expected a {expected} refusal')
                failures += 1
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
