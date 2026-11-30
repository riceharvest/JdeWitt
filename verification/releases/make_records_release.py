# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the records release: the committed half of the signed bundle, verifiable in a clone.

The signed bundle `verification/releases/q3-4b-rdo-full09/` cannot pass `verify-release` in
a fresh clone, and the reason is arithmetic rather than fixable prose: its seal indexes
`model-merged.gguf` (4,280,406,080 B), the file is gitignored, and the index is signed, so
adding or dropping a name after the fact would invalidate the signature. Nothing in the
repository can or should supply those 4.3 GB.

So this script publishes a SECOND, unsigned, records-only release beside it, indexed over
exactly the bytes the repository commits, with the same `release_identity` the sealed bundle
was signed with (it is `digest({evaluation.json, README.md})`, and both files are copied
byte-for-byte from the sealed set). The result:

    jdewitt verify-release verification/releases/q3-4b-rdo-full09-records
    {"valid": true, "files": 8, "bytes": ..., "ledger_present": true, "evidence_entries": 5}

and the sealed bundle is left untouched, so its Ed25519 seal still verifies against its own
bytes. What the records release does NOT carry: the model, the axis (tracked at
`verification/q3-4b-split/rdo-full-axis.pt`), and the signature (it names the weight).

    python verification/releases/make_records_release.py           # build
    python verification/releases/make_records_release.py --check   # rebuild in memory and verify
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEALED = HERE / 'q3-4b-rdo-full09'
RECORDS = HERE / 'q3-4b-rdo-full09-records'
# The readme the seal covers, and the files the sealed index names that a clone really has.
SIGNED_README = SEALED / 'SIGNED-README.md'
COPY_EVIDENCE = ('board-corpus.txt', 'board-report.json', 'board-suite-32.jsonl',
                 'rdo-full-train.log', 'release-matrix-gate.json', 'release-refusals.json')


def build():
    from jdewitt.data import digest
    from jdewitt.release import atomic_json, release_inventory, verify_release

    sealed_record = json.loads((SEALED / 'files.json').read_text())
    evaluation = json.loads((SEALED / 'evaluation.json').read_text())
    readme_bytes = SIGNED_README.read_bytes()
    # The identity the seal was made over: evaluation document + the signed README bytes.
    identity = digest({'evaluation': evaluation, 'readme': readme_bytes.decode()})
    if identity != sealed_record['release_identity']:
        raise SystemExit(f'the signed README does not reproduce the sealed identity: {identity} '
                         f'!= {sealed_record["release_identity"]}')

    RECORDS.mkdir(parents=True, exist_ok=True)
    (RECORDS / 'evidence').mkdir(exist_ok=True)
    (RECORDS / 'README.md').write_bytes(readme_bytes)
    shutil.copyfile(SEALED / 'evaluation.json', RECORDS / 'evaluation.json')
    for name in COPY_EVIDENCE:
        shutil.copyfile(SEALED / 'evidence' / name, RECORDS / 'evidence' / name)
    # The ledger travels so `release-claims` and verify_release's ledger check both work; it
    # is excluded from the file-set comparison by the verifier's own rule.
    shutil.copyfile(SEALED / 'evidence.json', RECORDS / 'evidence.json')

    record = {'version': 1, 'release_identity': identity,
              'files': {name: meta for name, meta in release_inventory(RECORDS).items()
                        # The verifier refuses an index that names its own seal files; the
                        # ledger is added after the index, exactly as create_release does.
                        if name not in ('evidence.json', 'signature.json', 'repro.json',
                                        'repro-spec.json')}}
    record['record_digest'] = digest(record)
    atomic_json(RECORDS / 'files.json', record)
    return verify_release(RECORDS)


def check():
    result = build()
    for key in ('valid', 'files', 'bytes', 'release_identity', 'ledger_present', 'evidence_entries'):
        if key not in result:
            raise SystemExit(f'verify_release did not report {key!r}: {result}')
    if result['valid'] is not True:
        raise SystemExit(f'verify_release refused the records release: {result}')
    if result['release_identity'] != 'e2b4b596700f8a2dd7d7cef16823fd2486dd1daa9da263c1792282fdfe765366':
        raise SystemExit(f'release identity moved: {result["release_identity"]}')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    result = check() if args.check else build()
    print(json.dumps({k: result[k] for k in ('valid', 'files', 'bytes', 'release_identity',
                                             'ledger_present', 'evidence_entries')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
