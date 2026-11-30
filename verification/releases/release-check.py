# SPDX-License-Identifier: AGPL-3.0-or-later
"""Record what `verify-release` says about the release bytes this repository commits.

Two directories, two answers, both measured:

  * `q3-4b-rdo-full09-records/` — the records-only release built by
    `make_records_release.py`. It indexes exactly the committed bytes and **passes**
    (`valid: true`, with the file count and byte total recorded).
  * `q3-4b-rdo-full09/` — the sealed bundle. Its index names `model-merged.gguf`
    (4,280,406,080 B, gitignored) and the sealed README, so it **refuses in a clone** with
    `Release file set/hash mismatch`. That refusal is recorded here, not worked around.

A third case, run only when the 4.3 GB artifact happens to be on this host: the same sealed
bundle in a scratch tree with the weight hardlinked under its indexed name, the signed
README restored, and the three post-signing extras removed. That run proves the sealed index
itself is correct (13 files / 4,281,395,348 bytes) and that the only obstacle in a clone is
the uncommitted weight. It is a host check, not a committed one, and the JSON says so.

    python verification/releases/release-check.py            # measure, write the JSON
    python verification/releases/release-check.py --check    # re-measure and compare
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / 'verification/release-records-verify.json'
SEALED = HERE / 'q3-4b-rdo-full09'
RECORDS = HERE / 'q3-4b-rdo-full09-records'
SHIPPED_WEIGHT = Path('/mnt/ssd/models/q3-4b-rdo-full09.gguf')
SHIPPED_AXIS = ROOT / 'verification/q3-4b-split/rdo-full-axis.pt'


def describe(result):
    keys = ('valid', 'files', 'bytes', 'release_identity', 'ledger_present', 'evidence_entries',
            'ledger_digest', 'scope')
    return {key: result[key] for key in keys if key in result}


def measure():
    from jdewitt.release import verify_release

    report = {'generated_by': 'verification/releases/release-check.py'}
    report['records'] = describe(verify_release(RECORDS))
    try:
        report['sealed_committed'] = {'valid': True, **describe(verify_release(SEALED))}
    except ValueError as error:
        report['sealed_committed'] = {
            'valid': False,
            'error': str(error),
            'why': ('the sealed index names model-merged.gguf (4,280,406,080 B, gitignored) '
                    'and the signed README; three post-signing files (README.built.md, '
                    'SIGNED-README.md, release-signing-key.pub.pem) are not in the sealed '
                    'index and cannot be added to it without breaking the signature'),
            'next': ('verify the records release, or reproduce the seal in a scratch tree '
                     'with the weight present — see sealed_with_weight below'),
        }

    report['sealed_with_weight'] = {'ran': False}
    if SHIPPED_WEIGHT.is_file() and SHIPPED_AXIS.is_file():
        scratch = Path(tempfile.mkdtemp(prefix='release-seal-'))
        try:
            for entry in SEALED.iterdir():
                target = scratch / entry.name
                if entry.is_dir():
                    shutil.copytree(entry, target)
                else:
                    shutil.copyfile(entry, target)
            # The three steps the bundle README names, in the order it names them.
            shutil.copyfile(scratch / 'SIGNED-README.md', scratch / 'README.md')
            for extra in ('README.built.md', 'SIGNED-README.md', 'release-signing-key.pub.pem'):
                (scratch / extra).unlink(missing_ok=True)
            os.link(SHIPPED_WEIGHT, scratch / 'model-merged.gguf')
            shutil.copyfile(SHIPPED_AXIS, scratch / 'evidence/rdo-full-axis.pt')
            report['sealed_with_weight'] = {
                'ran': True,
                'steps': ['copy the bundle to a scratch tree',
                          'restore README.md from SIGNED-README.md',
                          'remove README.built.md, SIGNED-README.md, release-signing-key.pub.pem',
                          'hardlink the 4.3 GB artifact as model-merged.gguf',
                          'copy verification/q3-4b-split/rdo-full-axis.pt to evidence/'],
                **describe(verify_release(scratch)),
                'note': ('the sealed index is correct; the only obstacle in a clone is the '
                         'uncommitted weight'),
            }
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    else:
        report['sealed_with_weight']['reason'] = (f'{SHIPPED_WEIGHT} or {SHIPPED_AXIS} is not on '
                                                  'this host; the check needs the 4.3 GB artifact')
    return report


def check():
    committed = json.loads(OUT.read_text())
    fresh = measure()
    problems = []
    for key in ('records', 'sealed_committed'):
        if committed.get(key, {}).get('valid') != fresh[key]['valid']:
            problems.append(f'{key}: validity changed')
        if key == 'records' and committed[key].get('files') != fresh[key].get('files'):
            problems.append('records: file count changed')
    if not fresh['records']['valid']:
        problems.append('the records release does not verify')
    if fresh['sealed_committed']['valid']:
        problems.append('the sealed bundle verified in the clone: the index or the committed '
                        'files changed under it — re-check that the weight is still uncommitted')
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    if args.check:
        if not OUT.is_file():
            raise SystemExit(f'{OUT} is missing: run without --check once')
        problems = check()
        if problems:
            for problem in problems:
                print(f'FAIL {problem}', file=sys.stderr)
            return 1
        print('ok records release verifies; sealed bundle still refuses in the clone')
        return 0
    report = measure()
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'records': report['records'],
                      'sealed_committed': report['sealed_committed']['valid'],
                      'sealed_with_weight': report['sealed_with_weight'].get('valid')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
