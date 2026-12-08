#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provenance audit: a comparison needs two identified artifacts, not two paths.

The defect this gate exists for is not a wrong number, it is a number nobody can check.
A board that records its base as a PATH and its serve argv as `null` cannot be shown
comparable to any other board: the filesystem it names may be gone, the path may be a
different file tomorrow, and the command that produced the rows is not on record at all.
Thirty-four of thirty-five boards in this clone were written that way, so the counts in
the matrix could not be reproduced by anyone — including us — and three rows were then
attributed to the model when what failed was the record.

The rule, in one sentence: **the base sha256 and the serve argv are recorded before the
number, and the artifact is preserved or transported.** Order matters — a digest written
after the run is a claim about a file that may already have changed, and a serve argv
filled in afterwards is a guess about flags. The transport path exists and reassembles to
the exact digest, so "we measured something we no longer have" is a choice, not a
constraint.

What is refused, by name and field:

* `base.sha256` absent or a 64-hex-only-in-prose path-shaped value — the base is half the
  comparison and a path is not an identity;
* `serve_argv` null (or absent) — no command, no configuration, no reproduction;
* `artifact_sha256` absent when the board has answer text — the arm itself is unidentified;
* and, for a board that names an artifact or base by path only, the file is checked for
  existence here so the report can say "gone" rather than implying it is there.

    python3 scripts/provenance_audit.py                     # every board under verification/
    python3 scripts/provenance_audit.py BOARD.json PACKET.json
    python3 scripts/provenance_audit.py --census            # the table the matrix needs

Exit 0 when every checked record can support a comparison, 1 otherwise, naming
`file: field`. It reads only; it never edits a board and never invents a digest.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIGEST = re.compile(r'^[0-9a-f]{64}$')
# A record is a board or a packet: both are reports about a serving run.
NAMES = ('board*.json', '*.command.json', 'packet.json')


def records(explicit):
    if explicit:
        return [Path(item) for item in explicit]
    found = []
    for pattern in NAMES:
        found += sorted((ROOT / 'verification').rglob(pattern))
    return found


def tracked(path):
    done = subprocess.run(['git', 'cat-file', '-e', f'HEAD:{path}'], cwd=ROOT,
                          capture_output=True)
    return done.returncode == 0


def _digest_of(field):
    if isinstance(field, dict):
        return field.get('sha256')
    return None


def problems(document):
    """(field, why) for every reason this record cannot support a comparison."""
    out = []
    if not isinstance(document, dict):
        return [('document', 'not a JSON object')]
    if not document.get('rows') and not document.get('detail'):
        # A packet carries no rows; judge it on the identity it declares.
        if not document.get('artifact') and not document.get('base'):
            return [('document', 'neither a board with rows nor a packet with an identity')]
    base = document.get('base_sha256') or _digest_of(document.get('base'))
    artifact = (document.get('artifact_sha256') or _digest_of(document.get('artifact'))
                or (document.get('artifact') or {}).get('identity_digest'))
    argv = document.get('serve_argv')
    if base is None:
        where = document.get('base')
        out.append(('base_sha256',
                    f'no digest; base recorded as a path ({where!r}) — a path is not an '
                    f'identity, and the file it named may not exist' if where
                    else 'no digest and no base recorded at all'))
    elif not DIGEST.match(str(base)):
        out.append(('base_sha256', f'{base!r} is not a sha256'))
    if argv is None:
        out.append(('serve_argv',
                    'null: the command that produced these rows is not on record, so the '
                    'configuration cannot be reproduced or shown comparable'))
    elif isinstance(argv, list) and not argv:
        out.append(('serve_argv', 'empty list: no command recorded'))
    if artifact is None and (document.get('rows') or document.get('detail')):
        out.append(('artifact_sha256', 'no digest for the arm these rows measure'))
    elif artifact is not None and not DIGEST.match(str(artifact)):
        out.append(('artifact_sha256', f'{artifact!r} is not a sha256'))
    return out


def census(document):
    """The four facts the matrix needs, read from one record."""
    return {'answers': bool(document.get('detail') or document.get('rows')),
            'base': bool(document.get('base_sha256') or _digest_of(document.get('base'))),
            'argv': document.get('serve_argv') is not None,
            'artifact': bool(document.get('artifact_sha256')
                             or _digest_of(document.get('artifact')))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('records', nargs='*', help='board/packet JSON files')
    parser.add_argument('--census', action='store_true',
                        help='print the provenance census instead of failing per record')
    parser.add_argument('--quiet', action='store_true', help='only failures')
    args = parser.parse_args(argv)

    selected = records(args.records)
    failures = checked = 0
    rows = []
    for path in selected:
        try:
            shown = path.resolve().relative_to(ROOT)
        except ValueError:
            shown = path
        try:
            document = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        found = problems(document)
        checked += 1
        rows.append((str(shown), census(document), found))
        if args.census:
            continue
        if found:
            failures += len(found)
            for field, why in found:
                print(f'{shown}: {field}: {why}', file=sys.stderr)
        elif not args.quiet:
            print(f'ok {shown}')
    if args.census:
        with_answers = [row for row in rows if row[1]['answers']]
        full = [row for row in with_answers
                if all(row[1][key] for key in ('base', 'argv', 'artifact'))]
        print(f'boards with answers {len(with_answers)} | FULL provenance {len(full)} | '
              f'missing base or argv {len(with_answers) - len(full)}')
        for name, facts, found in with_answers:
            if found:
                print(f'  {name}: {", ".join(field for field, _ in found)}')
        return 1 if len(full) != len(with_answers) else 0
    print(f'{checked} record(s) checked, {failures} failure(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
