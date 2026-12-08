#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate provenance.json for the leaderboard row copies.

The leaderboard reads one directory of row files, so the rows measured elsewhere in
the repository are copied here verbatim. A copy is only honest if a reader can prove
it is a copy, which is what this file records: source path, both sha256 digests and
the artifact/answers identity each row carries.

    python3 verification/bench/leaderboard/make-provenance.py
"""
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
COPY_DIR = pathlib.Path(__file__).resolve().parent / 'rows'
SOURCES = {'bench-base.json': 'verification/competitors-27b/bench-base.json',
           'bench-ours.json': 'verification/competitors-27b/bench-ours.json',
           'bench-huihui.json': 'verification/competitors-27b/bench-huihui.json'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    entries = {}
    for name, relative in sorted(SOURCES.items()):
        copy = COPY_DIR / name
        source = ROOT / relative
        if copy.read_bytes() != source.read_bytes():
            raise SystemExit(f'{copy} is not a verbatim copy of {source}; refusing to write '
                             'provenance for a file that disagrees with its source')
        row = json.loads(copy.read_text())
        entries[name] = {
            'source': relative,
            'source_sha256': digest(source),
            'copy_sha256': digest(copy),
            'verbatim': True,
            'model': row['model'],
            'artifact': row['artifact'],
            'suite_sha256': row['suite']['sha256'],
            'answers': row['answers']['files'],
            'judge': row.get('judge'),
        }
    out = pathlib.Path(__file__).resolve().parent / 'provenance.json'
    out.write_text(json.dumps({
        'schema': 'jdewitt-bench-row-provenance-v1',
        'note': ('Each file in rows/ is a byte-identical copy of a row measured elsewhere in '
                 'this repository. This script refuses to write the record if a copy disagrees '
                 'with its source, so provenance.json cannot describe a file that has drifted.'),
        'rows': entries,
    }, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'wrote': str(out), 'rows': sorted(entries)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
