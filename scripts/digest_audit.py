#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Digest audit: every sha256 a doc quotes must recompute from what it names.

A status table that quotes a digest is claiming an identity. When the artifact is
in the clone that claim is checkable, and an unchecked claim rots the moment the
file changes: this repository shipped a release-matrix row carrying a digest that
no longer recomputed while its own column said it had been recomputed here. The
row was not lying on purpose; nothing recomputed it.

This gate recomputes it. For the pages whose job is *current* identity — the
repository's own root pages and everything under docs/ — it reads each line that
quotes a 64-hex digest, resolves the file the line names, and requires the quoted
digest to be explainable by that file:

  - the digest equals ``sha256`` of the file's bytes, or
  - the digest is one this file itself records inside it (the digest a report or a
    generated matrix carries about its own operands).

A line that names nothing present in the clone is reported as ``external`` and is
not a failure: there is nothing here to recompute, and the honest thing for such a
row to say is that it is external.

Two additional claims are checked because they are the ones a reader trusts:

  - a row whose last cell says ``yes`` (in the clone) must have a digest that
    recomputes from a file that really is in the clone;
  - a row whose last cell says ``no`` must NOT resolve to a file in the clone, or
    the row is mislabelled.

Failures print ``<file>:<line>: <reason>`` and the audit exits 1. Nothing is
rewritten: a stale digest is a finding for the owner of the artifact, not a value
this script is allowed to guess.

    python3 scripts/digest_audit.py                     # root pages and docs/
    python3 scripts/digest_audit.py docs/PROCESS_STATUS.md
    python3 scripts/digest_audit.py --all --quiet        # run records too
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIGEST = re.compile(r'\b([0-9a-f]{64})\b')
TICKED = re.compile(r'`([^`]+)`')
CLAIM = re.compile(r'^(yes|no)\b', re.I)
SKIP_DIRS = {'.git', '.venv', '__pycache__', 'node_modules', 'runs', 'experiments'}
MAX_SCAN_BYTES = 32 << 20


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _index():
    """basename -> [paths], for the docs that name an artifact without its directory."""
    index = {}
    for path in ROOT.rglob('*'):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        index.setdefault(path.name, []).append(path)
    return index


def resolve(token, index):
    """The in-clone file a backticked token names, or None."""
    token = token.strip()
    if not token or ' ' in token and '/' not in token:
        return None
    candidate = (ROOT / token).expanduser()
    try:
        if candidate.is_file():
            return candidate
    except OSError:
        return None
    if '/' in token or token.startswith('~') or token.startswith('/'):
        return None
    found = index.get(token) or []
    return found[0] if len(found) == 1 else None


def document_digests(path):
    try:
        text = path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return set()
    return set(DIGEST.findall(text))


FILENAME_TAIL = re.compile(r'^\.[A-Za-z0-9]{1,6}\b')


def claims(line):
    """The 64-hex digests this line asserts about bytes.

    A digest that is part of a filename is a name, not a claim: content-addressed
    captures are stored as `<sha256>.json`, and matching those produced a wall of
    false findings before this rule existed. Same for a digest quoted inside a
    backticked path. Only free-standing digests are evidence claims.
    """
    spans = []
    for match in TICKED.finditer(line):
        # a backticked digest on its own IS the claim; a digest inside a longer
        # backticked token is part of a name (a content-addressed path)
        if DIGEST.fullmatch(match.group(1).strip()):
            continue
        spans.append((match.start(), match.end()))
    out = []
    for match in DIGEST.finditer(line):
        if any(start <= match.start() < end for start, end in spans):
            continue
        if FILENAME_TAIL.match(line[match.end():]):
            continue
        out.append(match.group(1))
    return out


def audit_page(path, index):
    """(failures, external) for one markdown page."""
    failures, external = [], 0
    cache = {}
    for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
        digests = claims(line)
        if not digests:
            continue
        named = []
        for token in TICKED.findall(line):
            target = resolve(token, index)
            if target is not None and target not in named:
                named.append(target)
        claim = None
        cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
        if len(cells) > 1:
            found = CLAIM.match(cells[-1].strip('*').strip())
            claim = found.group(1).lower() if found else None
        if not named:
            external += 1
            if claim == 'yes':
                failures.append((number, 'claims the artifact is in the clone but names no file '
                                       'that exists here'))
            continue
        explained = set()
        for target in named:
            if target not in cache:
                cache[target] = (sha256(target), document_digests(target))
            digest, inside = cache[target]
            explained.add(digest)
            explained |= inside
        stale = [value for value in digests if value not in explained]
        if stale:
            where = ', '.join(str(target.relative_to(ROOT)) for target in named)
            failures.append((number, f'digest {stale[0]} does not recompute from {where} '
                                     f'(neither its sha256 nor a digest it records)'))
        elif claim == 'no':
            where = ', '.join(str(target.relative_to(ROOT)) for target in named)
            failures.append((number, f'says "no" for an artifact that is in the clone as {where}'))
    return failures, external


def pages(explicit, every=False):
    """The pages whose job is *current* identity: the root pages and docs/.

    A `verification/**/README.md` is a run record: the digests in it describe the
    bytes a past wave used (an older classifier, a rental's operand), which are
    allowed to differ from today's file. Holding those to the current bytes would
    be wrong, and evidence_map already binds the claims they make. `--all` sweeps
    them anyway, for anyone auditing provenance rather than identity.
    """
    if explicit:
        return [Path(item).expanduser() for item in explicit]
    found = sorted(ROOT.glob('*.md')) + sorted((ROOT / 'docs').rglob('*.md'))
    if every:
        found = sorted(ROOT.rglob('*.md'))
    return [path for path in found
            if not any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('pages', nargs='*', help='markdown pages (default: the whole repository)')
    parser.add_argument('--quiet', action='store_true', help='only failures')
    parser.add_argument('--all', action='store_true',
                        help='sweep verification/**/README.md run records too')
    args = parser.parse_args(argv)
    index = _index()
    failures = 0
    checked = 0
    external = 0
    for page in pages(args.pages, every=args.all):
        if not page.is_file():
            print(f'{page}: does not exist', file=sys.stderr)
            failures += 1
            continue
        issues, outside = audit_page(page, index)
        external += outside
        try:
            shown = page.resolve().relative_to(ROOT)
        except ValueError:
            shown = page
        for number, reason in issues:
            print(f'{shown}:{number}: {reason}', file=sys.stderr)
            failures += 1
        if not issues:
            checked += 1
            if not args.quiet:
                print(f'ok {shown}')
    print(f'{checked} page(s) with every quoted in-clone digest recomputed, '
          f'{external} line(s) naming an artifact outside the clone, {failures} failure(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
