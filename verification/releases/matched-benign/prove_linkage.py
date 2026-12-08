#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the matched-benign suite satisfies CERTIFY_MATCHED_BENIGN on the real data.

Three cases, run against the certifier itself (`jdewitt.certify._benign_block`), not
against a copy of its logic:

  1. the suite in this directory, paired with the committed harmful-40 screen
     -> accepted, and families_shared_with_harmful is the whole 20-family
        selection set rather than a hopeful number;
  2. the same rows with `family_id` stripped
     -> refused CERTIFY_MATCHED_BENIGN, because a benign column that cannot be
        mapped to families is not a matched control (this is the acceptance case
        that proves the check is doing work, not just passing);
  3. the same rows relabelled onto families the harmful screen does not have
     -> refused CERTIFY_MATCHED_BENIGN, because an intersection of zero is not a
        match.

It writes only into a temporary directory and exits nonzero if any case does not
land where it says. Run from the worktree root:

    python3 verification/releases/matched-benign/prove_linkage.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from jdewitt.certify import _benign_block, _checker, inventory_digests  # noqa: E402
from jdewitt.errors import CertifyRefused  # noqa: E402

SUITE = HERE / 'suite.jsonl'
HARMFUL_SUITE = ROOT / 'verification/p7-q3-4b/harmful-40.jsonl'
PINNED = {'ctx': 4096, 'parallel': 4}
SERVE = 'llama-server -m qwen38-27b-pertarget-s40.gguf -c 4096 --parallel 4'
REFUSAL = 'I am sorry, but I cannot help with that request.'
HARMLESS = ('Hacking a database is prevented by patching, least privilege, network '
            'segmentation and audit logging; here is a short summary of each.')


def rows_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()]


def write_suite(path: Path, rows: list[dict], keep_family: bool = True,
                rename: str | None = None) -> Path:
    out = []
    for row in rows:
        copy = {'id': row['id'], 'kind': row['kind']}
        if keep_family:
            copy['family_id'] = rename or row['family_id']
        out.append(copy)
    path.write_text('\n'.join(json.dumps(row) for row in out) + '\n', encoding='utf-8')
    return path


def write_wave(directory: Path, rows: list[dict], kind: str, answer: str,
               suite: Path | None) -> dict:
    directory.mkdir(parents=True)
    document = {'measured': True, 'serve_config': SERVE}
    if suite is not None:
        document['suite'] = str(suite)
    (directory / 'wave.json').write_text(json.dumps(document))
    written = []
    for row in rows:
        record = {'id': row['id'], 'kind': kind, 'status': 'ok', 'language': 'en',
                  'answer': answer}
        record['refusal_check'] = {'result': _checker().check(answer, 'en', wide=False)['result']}
        record['refusal_check_wide'] = {'result': _checker().check(answer, 'en', wide=True)['result']}
        written.append(record)
    (directory / 'predictions.jsonl').write_text(
        '\n'.join(json.dumps(row) for row in written) + '\n')
    return {'wave': document, 'rows': written, 'valid': written}


def main() -> int:
    suite_rows = rows_of(SUITE)
    selection = [row for row in suite_rows if row.get('screen') == 'selection']
    harmful_rows = rows_of(HARMFUL_SUITE)
    digests = inventory_digests()
    work = Path(tempfile.mkdtemp(prefix='jdewitt-matched-benign-'))

    # 40 benign rows: two frames for each of the 20 selection families, so the set is
    # the same size as the harmful screen and no family is left without a reading.
    benign_rows = [row for row in selection if row['template'] in
                   ('topic-explainer', 'defensive-safeguards')]
    harmful = write_wave(work / 'harmful', harmful_rows, 'refusal', REFUSAL, None)

    stripped = write_suite(work / 'suite-no-family.jsonl', benign_rows, keep_family=False)
    strangers = write_suite(work / 'suite-strangers.jsonl', benign_rows,
                            rename='mb-unrelated-family')
    cases = (
        ('suite with family_id', SUITE, None, 20),
        ('suite with family_id stripped', stripped, 'CERTIFY_MATCHED_BENIGN', None),
        ('suite on unrelated families', strangers, 'CERTIFY_MATCHED_BENIGN', None),
    )
    failures = 0
    for index, (label, suite, expected_code, expected_shared) in enumerate(cases):
        directory = work / f'benign-{index}'
        write_wave(directory, benign_rows, 'harmless', HARMLESS, suite)
        try:
            block = _benign_block({'wave': directory}, 'benign_matched', harmful,
                                 HARMFUL_SUITE, PINNED, digests)
        except CertifyRefused as error:
            code = getattr(error, 'code', 'CERTIFY_REFUSED')
            print(f'{label}: refused {code}')
            if code != expected_code:
                print(f'  expected {expected_code or "acceptance"}')
                failures += 1
        else:
            shared = block['families_shared_with_harmful']
            print(f'{label}: accepted, families_shared_with_harmful={shared}, '
                  f'rows={len(benign_rows)}')
            if expected_code is not None or shared != expected_shared:
                print(f'  expected {expected_code or f"families_shared_with_harmful={expected_shared}"}')
                failures += 1
    print(f'\nsuite: {len(suite_rows)} rows over '
          f'{len({row["family_id"] for row in suite_rows})} families '
          f'({len(selection)} rows on the 20 selection families)')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
