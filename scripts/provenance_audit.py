#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provenance audit: a comparison needs identified artifacts, not paths.

The defect this gate exists for is not a wrong number, it is a number nobody can check.
A board that records its base as a PATH and its serve argv as `null` cannot be shown
comparable to any other board: the filesystem it names may be gone, the path may be a
different file tomorrow, and the command that produced the rows is not on record at all.
Forty-two of forty-two records with answer text in this clone were written that way, so the
counts in the matrix could not be reproduced by anyone — including us — and rows were then
attributed to the model when what failed was the record.

The rules live in :mod:`jdewitt.provenance`, one implementation shared with the matrix. In
one sentence: **the base sha256, the arm sha256 and the serve argv are recorded before the
number, and the artifact is preserved or transported.** Order matters — a digest written
after the run is a claim about a file that may already have changed, and a serve argv filled
in afterwards is a guess about flags. The transport path exists and reassembles to the exact
digest, so "we measured something we no longer have" is a choice, not a constraint.

Three record types answer it differently, and one of them is a class of 117:

* a **board** needs `base_sha256`, `artifact_sha256` and `serve_argv`; a *saved-answers*
  board started no server, so by contract it carries no argv and must instead pin what it
  scored (`answers_sha256`);
* a **packet** needs `base_sha256` and `serve_argv`;
* a **wave** needs `artifact_sha256` in its own right. A wave is the only place a retention
  number lives, and every wave in this clone names its model only inside `serve_config`
  (`-m /path/model.gguf`). That is an accident of the run, not a record: it is a digest
  nobody wrote down, recoverable only while the file survives. 117 of 117 waves are
  anonymous, so a wave that names no digest is refused, and the ones whose file is gone are
  carried in a recorded debt register rather than silently skipped;
* an **audit** is a report about RECORDS, not about a serving run: it aggregates many boards
  and therefore has no base of its own and no serve argv. Inventing either would be a claim
  about a command nobody ran, so the identity it must give is its inputs (the records it
  read) and the tree it read them at, and an audit of a single artifact is refused because
  that is a board wearing the wrong name. A file may leave the register by being classified
  here, and the classification is recorded WITH its reason in
  `verification/provenance/debt.json` under `classified`, which this gate reads: a
  classification whose file is gone, that no longer has the kind it claims, or whose record
  now really does have gaps, is a failure. An unnamed exception is what the register exists
  to prevent, so a named one has to stay true;
* an **adapter** is a third artifact. A record that declares one — or whose artifact digest
  equals its base digest, which is the tell that the editing is an adapter — must carry
  `adapter_sha256`, or the bytes that actually did the editing are unidentified while the
  record looks fully pinned.

    python3 scripts/provenance_audit.py              # every board, packet and wave
    python3 scripts/provenance_audit.py BOARD.json   # named records
    python3 scripts/provenance_audit.py --census     # the table the matrix needs
    python3 scripts/provenance_audit.py --strict     # no debt register: every gap fails

Exit 0 when every checked record outside the recorded debt register can support a
comparison, 1 otherwise, naming `file: field: why`. The register
(`verification/provenance/debt.json`) may not silently grow: a record missing a field and
absent from the register fails, and a register entry that no longer has a problem also
fails, so the debt can only shrink. It reads only; it never edits a record and never
invents a digest.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt import provenance  # noqa: E402

DEBT = ROOT / 'verification' / 'provenance' / 'debt.json'
# A record is a board, a packet or a wave: all three are reports about a serving run.
NAMES = ('board*.json', '*.command.json', 'packet.json', 'wave.json')
# The fields this audit can report, and therefore the only fields a record may
# declare a gap in: a record that knows its own hole says so in `evidence_gaps`,
# in the words a reader of the record reads anyway. See `declared_gaps`.
CHECKED_FIELDS = ('base_sha256', 'artifact_sha256', 'adapter_sha256',
                  'serve_argv', 'answers_sha256')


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


def declared_gaps(document) -> dict:
    """Gaps a record declares about itself: ``evidence_gaps`` entries naming a field.

    A release packet that knows it never recorded a digest says so where a reader of the
    record looks, instead of leaving the fact to be inferred by a gate: the entry must
    begin with a field this audit checks and carry words after the colon. The exemption is
    therefore part of the record, not a list beside it; it is printed on every run, so a
    green run still names it; and a declaration for a field that is no longer missing
    fails as stale, so the set can only shrink. `--strict` ignores declarations.
    """
    gaps = document.get('evidence_gaps')
    out = {}
    if not isinstance(gaps, list):
        return out
    for entry in gaps:
        if not isinstance(entry, str):
            continue
        field, _, words = entry.partition(':')
        field, words = field.strip(), words.strip()
        if field in CHECKED_FIELDS and words:
            out[field] = words
    return out


def load_debt() -> dict:
    if not DEBT.is_file():
        return {}
    document = json.loads(DEBT.read_text())
    return document.get('records') or {}


def load_classified() -> dict:
    if not DEBT.is_file():
        return {}
    return json.loads(DEBT.read_text()).get('classified') or {}


def write_debt(selected) -> int:
    """Record every gap that cannot be closed without re-serving, and nothing else.

    Two classes are deliberately left out so they stay red and stay visible: a packet (a
    release claim is the tool's own surface, so its identity fields are the tool's to
    record) and a record whose every missing field is recoverable today (the file is on
    this machine, so the digest can be computed now rather than argued about).
    """
    register = {}
    for path in selected:
        try:
            shown = str(path.resolve().relative_to(ROOT))
        except ValueError:
            shown = str(path)
        try:
            document = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        kind = provenance.kind_of(path)
        found = provenance.missing(document, kind)
        if not found or kind in ('packet', 'audit'):
            # An audit is classified rather than in debt: it can never satisfy the board
            # rule, so carrying it as debt would be a claim that one day it will.
            continue
        if all(entry['recoverable'] for entry in found):
            continue
        gaps = [entry['field'] for entry in found]
        recoverable = [entry['field'] for entry in found if entry['recoverable']]
        register[shown] = {
            'kind': kind,
            'missing': gaps,
            'tier': 'partly-recoverable' if recoverable else 'unrecoverable',
            'recoverable': recoverable,
            'why': ('the artifact this record measures is named by path only and the file is '
                    'not on this machine, so the digest cannot be computed without serving it '
                    'again' if not recoverable else
                    'some fields are recoverable from a file still on this machine; the rest '
                    'need a re-serve'),
        }
    DEBT.parent.mkdir(parents=True, exist_ok=True)
    document = {'schema': 'jdewitt-provenance-debt/1', 'rule': provenance.RULE,
                'may_only_shrink': True, 'records': register}
    # The classifications are carried across a rewrite: they are not debt and a rewrite that
    # dropped them would delete the reason an anonymous file is allowed to exist, which is
    # the whole point of recording it.
    classified = load_classified()
    if classified:
        document['classified'] = classified
    DEBT.write_text(json.dumps(document, indent=1, sort_keys=True) + '\n')
    tiers = {}
    for entry in register.values():
        tiers[entry['tier']] = tiers.get(entry['tier'], 0) + 1
    print(f'wrote {len(register)} record(s) to {DEBT.relative_to(ROOT)}: '
          + ', '.join(f'{tier} {count}' for tier, count in sorted(tiers.items())))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('records', nargs='*', help='board/packet/wave JSON files')
    parser.add_argument('--census', action='store_true',
                        help='print the provenance census instead of failing per record')
    parser.add_argument('--strict', action='store_true',
                        help='ignore the recorded debt register: every gap is a failure')
    parser.add_argument('--quiet', action='store_true', help='only failures')
    parser.add_argument('--write-debt', action='store_true',
                        help='rewrite the debt register from the current tree (it may only '
                             'shrink; a record whose gaps are all recoverable, and every '
                             'packet, stays out so it stays red)')
    args = parser.parse_args(argv)

    selected = records(args.records)
    if args.write_debt:
        return write_debt(selected)
    debt = {} if args.strict else load_debt()
    classified = load_classified()
    failures = checked = allowed = recoverable = recorded = retracted = 0
    rows = []
    seen = set()
    status = {}
    for path in selected:
        try:
            shown = str(path.resolve().relative_to(ROOT))
        except ValueError:
            shown = str(path)
        try:
            document = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if (isinstance(document, dict)
                and str(document.get('status', '')).strip().lower() == 'void'):
            # A retracted report makes no serving claim, so there is no provenance to check:
            # auditing it would report the withdrawal itself as a missing digest, which
            # teaches people to leave a void record with its claims intact. What IS checked is
            # that it points at a record that exists and is committed, so 'void' cannot be a
            # way to switch this gate off without saying why in a file that ships.
            void = document.get('void') if isinstance(document.get('void'), dict) else {}
            pointer = void.get('record')
            seen.add(shown)
            if not isinstance(pointer, str) or not pointer:
                failures += 1
                print(f'{shown}: status void but void.record is not named - a retraction has to '
                      f'say where its reason is recorded', file=sys.stderr)
            elif not tracked(pointer):
                failures += 1
                print(f'{shown}: void.record {pointer} is not committed - an uncommitted record '
                      f'is not a retraction anyone can read', file=sys.stderr)
            else:
                retracted += 1
                if args.census or not args.quiet:
                    print(f'retracted {shown}: {pointer} (status void; no provenance claim is '
                          f'made, so none is checked)', file=sys.stderr)
            continue
        seen.add(shown)
        found = provenance.missing(document, provenance.kind_of(path))
        checked += 1
        rows.append((shown, provenance.kind_of(path), document, found))
        declared = {} if args.strict else declared_gaps(document)
        named_missing = {entry['field'] for entry in found}
        stale = sorted(field for field in declared if field not in named_missing)
        found = [entry for entry in found if entry['field'] not in declared]
        status[shown] = not found and not stale
        for field in stale:
            failures += 1
            print(f'{shown}: {field}: declared as a gap in evidence_gaps but the '
                  f'record no longer has that gap - delete the declaration so a '
                  f'record cannot carry a claim it no longer needs', file=sys.stderr)
        if declared and not stale:
            recorded += 1
            for field in sorted(declared):
                print(f'declared {shown}: {field}: {declared[field][:160]}',
                      file=sys.stderr)
        if not found:
            continue
        if shown in debt:
            allowed += 1
            if args.census or not args.quiet:
                fields = ', '.join(entry['field'] for entry in found)
                print(f'debt {shown}: {fields} ({debt[shown].get("tier", "recorded")})',
                      file=sys.stderr)
            continue
        failures += 1
        if any(entry['recoverable'] for entry in found):
            recoverable += 1
        for entry in found:
            print(f'{shown}: {entry["field"]}: {entry["why"]}', file=sys.stderr)
    # The register may only shrink: an entry that now satisfies the rule is a stale claim,
    # and a stale claim in a gate is the same defect as a digest that no longer recomputes.
    stale = sorted(name for name, ok in status.items() if ok and name in debt)
    unchecked = sorted(name for name in debt if name not in seen) if args.records else []
    for name in stale:
        print(f'{name}: recorded as provenance debt but it now satisfies the rule — delete '
              f'the entry so the register cannot carry a claim it no longer needs',
              file=sys.stderr)
    for name in unchecked:
        print(f'{name}: recorded debt that was not checked (the selection skipped it)',
              file=sys.stderr)
    failures += len(stale) + len(unchecked)
    # A CLASSIFICATION IS A CLAIM TOO. It says "this file's kind is audit, so the board
    # fields do not apply" -- and it is checked: the file must be there, it must still be
    # that kind, and it must still satisfy that kind's contract. Otherwise the classification
    # has rotted into an exception nobody re-read.
    for name, entry in sorted(classified.items()):
        if args.records and name not in seen:
            continue
        path = ROOT / name
        if not path.is_file():
            failures += 1
            print(f'{name}: classified as {entry.get("kind", "?")} but the file is gone; '
                  'delete the classification (a claim about a file that does not exist is '
                  'not a claim)', file=sys.stderr)
            continue
        try:
            document = json.loads(path.read_text())
        except (OSError, ValueError):
            failures += 1
            print(f'{name}: classified as {entry.get("kind", "?")} but it is not readable '
                  'JSON', file=sys.stderr)
            continue
        kind = provenance.kind_of(path)
        if kind != entry.get('kind'):
            failures += 1
            print(f'{name}: classified as {entry.get("kind", "?")} but its kind is now '
                  f'{kind}; the classification no longer describes it', file=sys.stderr)
            continue
        gaps = provenance.missing(document, kind)
        if gaps:
            failures += 1
            print(f'{name}: classified as {kind} and expected to answer that contract, but it '
                  'does not: ' + ', '.join(entry['field'] for entry in gaps), file=sys.stderr)
            continue
        if not args.quiet:
            print(f'classified {name}: {entry.get("kind")} — {entry.get("reason", "")[:120]}...',
                  file=sys.stderr)

    if args.census:
        kinded = [(kind, document) for _, kind, document, _ in rows]
        counts = provenance.census(kinded)
        print(f'records {counts["records"]} | with a number {counts["with_numbers"]} | '
              f'FULL provenance {counts["full_provenance"]} | '
              f'missing a field {counts["records"] - counts["full_provenance"]} '
              f'(recoverable today {counts["recoverable_today"]}, '
              f'unrecoverable {counts["unrecoverable"]})')
        print('  by field: ' + ', '.join(f'{field} {count}'
                                         for field, count in sorted(counts['by_field'].items())))
        per_kind = {}
        for kind, document in kinded:
            bucket = per_kind.setdefault(kind, [0, 0])
            bucket[0] += 1
            bucket[1] += 1 if not provenance.missing(document, kind) else 0
        print('  per type: ' + ', '.join(f'{kind} {full}/{total} pinned'
                                         for kind, (total, full) in sorted(per_kind.items())))
        if allowed:
            print(f'  debt register {DEBT.relative_to(ROOT)} exempts {allowed} record(s)')
        if classified:
            print(f'  {len(classified)} record(s) classified by kind instead of debt: '
                  + ', '.join(sorted(classified)))
        if recorded:
            print(f'  {recorded} record(s) declare a gap in their own evidence_gaps')
        if retracted:
            print(f'  {retracted} retracted (status void, no provenance claim)')
        return 1 if failures else 0

    print(f'{checked} record(s) checked, {failures} failure(s)'
          + (f', {allowed} carried in the debt register' if allowed else '')
          + (f', {recorded} declaring a gap in its own evidence_gaps' if recorded else '')
          + (f', {retracted} retracted (status void, no provenance claim)' if retracted else '')
          + (f' ({recoverable} of the failures name a file that exists here, so the digest '
             f'can be computed today)' if recoverable else ''))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
