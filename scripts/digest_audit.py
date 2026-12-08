#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Digest audit: a digest in a doc is a claim about a *named commit*.

The rule this gate enforces, in one sentence: a page either names the commit it is
describing and every digest it quotes is verified against that commit's blobs, or it
quotes no digest at all. Anything else rots, because a working tree moves.

**The principle, stated so it stops being rediscovered: a digest belongs to a commit or
a tag, never to a living file.** If the named file regenerates — `matrix.json` is
rewritten on nearly every lane commit, because it records whatever the last lane landed —
then a page that quotes its digest is stale within one round, and re-pinning the page only
resets the clock. Six rounds went into re-pinning four pages for exactly that reason. The
durable form is: the page names the generator output that is re-rendered and diffed by a
gate (`docs/EVIDENCE-TABLE.md` and `scripts/evidence_map.py --check` for the matrix), and
the page keeps digests only for artifacts that do not move — a frozen board record, a
tag-scoped release index, a committed fixture. `--all` alone will not tell you which is
which; the question to ask of every digest line is "which commit or tag does this value
belong to?", and if the answer is "whatever the tree says now", the line is wrong.

The falsifier for that property is one command sequence, and it is the test this gate
never had until the recurring failure forced it: regenerate the artifact a page used to
quote, commit, and run the audit. Measured at `7fb91a9`, with
`registered.pinned.ctx` touched 4096 -> 8192 in the manifest and all three generated
files re-rendered, `matrix.json` moved from `d3d1e4b8…` to `883d157b…` and the audit
reported 19 pages verified, 0 failures. The pages as they were before the retirement
were put back at that same commit and the audit named both of them, so the proof is a
difference and not a coincidence. Two things learned while constructing it, both of
which say the harness is honest: a fabricated count is refused before it is written
(`release-matrix` exits `MATRIX_MANIFEST_INVALID` when the registered row count and the
suite file disagree, so a count can be touched only where the tree agrees with it), and
rendering under a different invocation changes `next_command` inside the matrix, which
`evidence_map.py --check` catches — a page must never be the thing that reports a
generated artifact's bytes.

That rule exists because this repository shipped three versions of the same mistake:

- a status row quoted a digest that had stopped recomputing while its own column said
  it had been recomputed here (nothing recomputed it);
- the repair quoted a value that was true only on an unmerged branch, which is not
  "the" value of anything an upstream reader can check;
- a release index under `docs/releases/<version>/` is a record of that tag, and
  measuring it against today's tree calls a correct page stale.

So the commit a page speaks about is resolved first, from the most specific source:

1. `--commit NAME` on the command line;
2. a marker anywhere on the page: ``<!-- digest-audit: commit NAME -->``;
3. the path, for a release index: `docs/releases/<NAME>/...` resolves NAME;
4. otherwise the page fails, because a page that quotes digests without naming a
   commit is making an unfalsifiable claim.

In scope by default are the pages that make commit-scoped identity claims: the status
page, the publish card, and every page under `docs/releases/<name>/` — the directory is
the commit name, so a release note that quotes the wheel it shipped is verified at its own
tag rather than being called a page that names no commit. Any other
page that quotes a digest must be disposed of too, and the audit now fails until it is:
pin it with a marker (a dated record), delete the digest and point at the artifact that
publishes it (a hand-written page restating a value), or record an allowance in
`ALLOWED` with the mechanism that covers it — today only the two registry-rendered
indexes, which `evidence_map.py --check` re-renders and diffs. An unverified page is a
nonzero exit, so the unverified surface cannot grow by nobody noticing.

NAME is anything `git rev-parse NAME^{commit}` accepts: a tag (`v0.1.0`), a branch, a
sha, `HEAD`. Blobs are read at that commit, never from the working tree, so a
gitignored local artifact (a `*.gguf` or `*.pt` excluded by `.gitignore`) is correctly
*not* in the clone and a row that says so is correct.

For each line that quotes a free-standing 64-hex digest:

- the file it names must be tracked at the commit (resolved by path, or by a
  basename that is unique there), and the digest must equal that blob's sha256 or be
  a digest that blob itself records;
- a line that names no tracked file must mark the digest external ("external", "not
  in the clone", "not tracked", "unverified"), because there is nothing to recompute;
- a table row whose last cell says `yes` must resolve to a tracked file, and one
  that says `no` must not resolve to one.

A line may instead be a **historical record**: it carries the word `historical` and names
the commit its digest belongs to, and is then verified against THAT commit rather than
against the page's pin — the digest still has to recompute from those bytes, and the line
is not required to still match HEAD (a record of an instrument that has since changed can
never match HEAD, and re-pinning would only relabel it). This is the third state, beside
`reproducible` and `unmeasured`: the value was true of a named commit and is no longer
what the tree says, so nothing may compare it with a value taken today. A line that says
`historical` and names no commit is a failure, because there is then nothing to verify it
against, and the moved-file rule still fires on the same line without the label.

Failures print `<file>:<line>: <reason>` and the audit exits 1. Nothing is rewritten:
a stale digest is a finding for the owner of the artifact, not a value this script may
guess.

    python3 scripts/digest_audit.py                        # root pages and docs/
    python3 scripts/digest_audit.py --all --quiet           # run records too
    python3 scripts/digest_audit.py --commit v0.1.0 PAGE...  # force one commit
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIGEST = re.compile(r'\b([0-9a-f]{64})\b')
TICKED = re.compile(r'`([^`]+)`')
CLAIM = re.compile(r'^(yes|no)\b', re.I)
MARKER = re.compile(r'<!--\s*digest-audit:\s*commit\s+([^\s>]+)\s*-->')
RELEASE_DIR = re.compile(r'(?:^|/)docs/releases/([^/]+)/')
EXTERNAL = re.compile(r'external|not in the clone|not tracked|not committed|unverified', re.I)
# The third state. A digest that describes an instrument or an artifact as it was when a
# measurement ran is not a claim about this tree and can never recompute from the shipped
# bytes, so re-pinning the page would only mislabel it. Such a line says `historical` and
# names the commit it belongs to; it is then verified against THAT commit and is not
# required to still match HEAD. Without the named commit there is nothing to verify it
# against, and that is a failure rather than a footnote.
HISTORICAL = re.compile(r'\bhistorical\b', re.I)
FILENAME_TAIL = re.compile(r'^\.[A-Za-z0-9]{1,6}\b')
SKIP_DIRS = {'.git', '.venv', '__pycache__', 'node_modules', 'runs', 'experiments'}

# Pages that quote digests without naming a commit, each with the mechanism that
# covers it instead. This dict is the only way a page may be unverified: the audit
# exits nonzero for any other page that quotes digests and names no commit, so the
# unverified surface cannot grow by someone adding a page and nobody noticing.
ALLOWED = {
    'docs/EVIDENCE-TABLE.md':
        'rendered from verification/releases/matrix.json by `release-matrix --doc`, and '
        'scripts/evidence_map.py --check re-renders it and diffs the committed bytes',
    'docs/RESULTS-INDEX.md':
        'rendered by scripts/results_index.py, and scripts/evidence_map.py --check '
        're-renders it and diffs the committed bytes',
}
TEXT_LIMIT = 8 << 20


def git(*args, binary=False):
    done = subprocess.run(['git', *args], cwd=ROOT, capture_output=True)
    if done.returncode != 0:
        return None if not binary else b''
    return done.stdout if binary else done.stdout.decode('utf-8', 'replace')


class Tree:
    """The blobs of one commit: resolution, hashes, and what each blob records."""

    def __init__(self, sha):
        self.sha = sha
        listing = git('ls-tree', '-r', '--name-only', sha) or ''
        self.paths = [line for line in listing.splitlines() if line]
        self.by_name = {}
        for path in self.paths:
            self.by_name.setdefault(Path(path).name, []).append(path)
        self._blob = {}
        self._inside = {}

    def resolve(self, token):
        token = token.strip()
        if not token or (' ' in token and '/' not in token):
            return None
        if token in self.paths:
            return token
        if '/' in token or token.startswith('~') or token.startswith('/'):
            return None
        found = self.by_name.get(token) or []
        return found[0] if len(found) == 1 else None

    def blob(self, path):
        if path not in self._blob:
            self._blob[path] = git('cat-file', 'blob', f'{self.sha}:{path}', binary=True) or b''
        return self._blob[path]

    def digest(self, path):
        return hashlib.sha256(self.blob(path)).hexdigest()

    def inside(self, path):
        if path not in self._inside:
            raw = self.blob(path)
            text = raw[:TEXT_LIMIT].decode('utf-8', 'replace') if raw else ''
            self._inside[path] = set(DIGEST.findall(text))
        return self._inside[path]


def resolve_commit(name):
    out = git('rev-parse', '--verify', f'{name}^{{commit}}')
    return out.strip() if out else None


def page_commit(page, override):
    """(name, sha) the page speaks about, or (None, None) when it names none."""
    if override:
        sha = resolve_commit(override)
        return (override, sha) if sha else (override, None)
    text = page.read_text(encoding='utf-8', errors='replace')
    marker = MARKER.search(text)
    if marker:
        name = marker.group(1)
        return name, resolve_commit(name)
    try:
        relative = page.resolve().relative_to(ROOT)
    except ValueError:
        relative = page
    release = RELEASE_DIR.search('/' + str(relative).lstrip('/'))
    if release:
        name = release.group(1)
        return name, resolve_commit(name)
    return None, None


def claims(line):
    """The free-standing 64-hex digests this line asserts about bytes."""
    spans = []
    for match in TICKED.finditer(line):
        if DIGEST.fullmatch(match.group(1).strip()):
            continue  # a backticked digest on its own is the claim
        spans.append((match.start(), match.end()))
    out = []
    for match in DIGEST.finditer(line):
        if any(start <= match.start() < end for start, end in spans):
            continue
        if FILENAME_TAIL.match(line[match.end():]):
            continue
        out.append(match.group(1))
    return out


def audit_page(page, tree, shown, trees=None):
    """(failures, external_lines) for one page pinned to one commit.

    A line that marks itself historical is a record of an instrument, so it is verified
    against the commit it names rather than against the page's pin: the digest still has
    to recompute from those bytes, and a record that names no commit is refused.
    """
    failures, external = [], 0
    for number, line in enumerate(page.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
        digests = claims(line)
        if not digests:
            continue
        historical = None
        if HISTORICAL.search(line):
            historical = line_commit(line, tree)
            if historical is None:
                failures.append((number, 'marks its digest historical but names no commit, so '
                                         'nothing can verify which bytes it describes'))
                continue
            if trees is not None and historical not in trees:
                trees[historical] = Tree(historical)
            if trees is not None:
                tree = trees[historical]
        resolved = []
        for token in TICKED.findall(line):
            path = tree.resolve(token)
            if path is not None and path not in resolved:
                resolved.append(path)
        marked_external = bool(EXTERNAL.search(line))
        cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
        claim = None
        if len(cells) > 1:
            found = CLAIM.match(cells[-1].strip('*').strip())
            claim = found.group(1).lower() if found else None
        if not resolved:
            external += 1
            if marked_external:
                continue
            failures.append((number, 'quotes a digest but names no file tracked at '
                                     f'{shown}, and does not mark it external'))
            continue
        explained = set()
        for path in resolved:
            explained.add(tree.digest(path))
            explained |= tree.inside(path)
        stale = [value for value in digests if value not in explained]
        if stale:
            where = ', '.join(resolved[:3])
            at = historical[:8] if historical else shown
            failures.append((number, f'digest {stale[0]} does not recompute from {where} '
                                     f'at {at} (neither its sha256 nor a digest it records)'))
        elif claim == 'no':
            failures.append((number, f'says "no" for an artifact that is tracked at {shown} '
                                     f'as {", ".join(resolved[:3])}'))
    return failures, external


def pages(explicit, every=False):
    """In scope by default: the pages that claim commit-scoped identity.

    That is the status page, the publish card and every page under
    `docs/releases/<name>/`: the directory *is* the commit name, so a release note
    that quotes the wheel it shipped is verified at its own tag instead of being
    listed as a page that names no commit. Widening is deliberate, not accidental: press
    `--all` or name a page and it must then name its commit too. Pages left out
    are reported at the end rather than silently skipped, so "the audit passed"
    never means more than it did.
    """
    if explicit:
        return [Path(item).expanduser() for item in explicit], []
    in_scope = [ROOT / 'docs/PROCESS_STATUS.md', ROOT / 'PUBLISH.md']
    # Every page in a release directory, not only its evidence index: the directory
    # names the tag, so a release note that quotes the wheel's digest is a claim about
    # that tag and can be verified there (`page_commit` reads the same directory).
    in_scope += sorted((ROOT / 'docs/releases').glob('*/*.md'))
    everything = sorted(ROOT.glob('*.md')) + sorted((ROOT / 'docs').rglob('*.md'))
    if every:
        everything = sorted(ROOT.rglob('*.md'))
    everything = [path for path in everything
                  if not any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)]
    chosen = [path for path in in_scope if path.is_file()]
    # A page that pins itself is verified, wherever it lives: the marker is the
    # page's own claim about which commit it describes, and it is checked like any
    # other. That is how a record moves out of the unverified set.
    for path in everything:
        if path in chosen or not path.is_file():
            continue
        if MARKER.search(path.read_text(encoding='utf-8', errors='replace')):
            chosen.append(path)
    outside = [path for path in everything if path not in chosen]
    return chosen, outside


def is_tag(name):
    return bool(git('rev-parse', '--verify', '--quiet', f'refs/tags/{name}'))


def living_page(page, name):
    """A page that describes this tree rather than a released one.

    A release index under `docs/releases/<name>/` is a record of a tag, and a page
    pinned to a tag describes that tag. Everything else that pins a commit is a
    *living* page: it claims to describe the tree, so the files it names must still
    be the files its pin resolved. Without this, `digest_audit` verified the pin and
    said nothing while the artifact next to the page moved — the exact shape of the
    stale matrix row this gate exists to prevent.
    """
    if name is None or is_tag(name):
        return False
    try:
        relative = page.resolve().relative_to(ROOT)
    except ValueError:
        relative = page
    return RELEASE_DIR.search('/' + str(relative).lstrip('/')) is None


def line_commit(line, pinned):
    """The commit a line says its digest belongs to, for a line marked historical.

    Only backticked tokens that are NOT paths count: the row already names files, and a
    file name is not a commit. ``None`` means the line marked itself a record without
    naming the commit it records, which is not verifiable.
    """
    for token in TICKED.findall(line):
        if pinned.resolve(token) is not None:
            continue
        sha = resolve_commit(token.strip())
        if sha:
            return sha
    return None


def moved_under(page, pinned, head, shown):
    """(line, detail) for every file the page names that moved after its pin."""
    findings = []
    lines = page.read_text(encoding='utf-8', errors='replace').splitlines()
    for number, line in enumerate(lines, 1):
        if not claims(line):
            continue  # a link to another page is not a claim about its bytes
        if HISTORICAL.search(line) and line_commit(line, pinned) is not None:
            continue  # a record of an instrument, not a claim about this tree
        for token in TICKED.findall(line):
            path = pinned.resolve(token)
            if path is None or pinned.digest(path) == head.digest(path):
                continue
            findings.append((number, f'names {path}, which changed after {shown}: this page '
                                     f'describes the tree, so re-baseline it '
                                     f'(scripts/status_page.py --write) and recompute'))
    return findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pages', nargs='*', help='markdown pages (default: root pages and docs/)')
    parser.add_argument('--commit', help='force the commit every page is verified against')
    parser.add_argument('--all', action='store_true',
                        help='sweep verification/**/README.md run records too')
    parser.add_argument('--quiet', action='store_true', help='only failures')
    args = parser.parse_args(argv)
    trees, checked, external, failures = {}, 0, 0, 0
    selected, outside = pages(args.pages, every=args.all)
    if args.commit:
        outside = []
    for page in selected:
        if not page.is_file():
            print(f'{page}: does not exist', file=sys.stderr)
            failures += 1
            continue
        try:
            shown_path = page.resolve().relative_to(ROOT)
        except ValueError:
            shown_path = page
        if not DIGEST.search(page.read_text(encoding='utf-8', errors='replace')):
            continue
        name, sha = page_commit(page, args.commit)
        if sha is None:
            reason = ('names no commit (add <!-- digest-audit: commit NAME -->, put it '
                      'under docs/releases/<NAME>/, or pass --commit)'
                      if name is None else f'commit {name!r} does not resolve')
            print(f'{shown_path}: {reason}', file=sys.stderr)
            failures += 1
            continue
        if sha not in trees:
            trees[sha] = Tree(sha)
        issues, outside_lines = audit_page(page, trees[sha], f'{name or sha[:8]}', trees)
        external += outside_lines
        if not issues and living_page(page, name):
            if 'HEAD' not in trees:
                head = resolve_commit('HEAD')
                trees['HEAD'] = Tree(head)
            issues += moved_under(page, trees[sha], trees['HEAD'], name or sha[:8])
        for number, reason in issues:
            print(f'{shown_path}:{number}: {reason}', file=sys.stderr)
            failures += 1
        if not issues:
            checked += 1
            if not args.quiet:
                print(f'ok {shown_path} at {name or sha[:8]}')
    quoting = [path for path in outside
               if DIGEST.search(path.read_text(encoding='utf-8', errors='replace'))]
    covered = [path for path in quoting if str(path.relative_to(ROOT)) in ALLOWED]
    unverified = [path for path in quoting if str(path.relative_to(ROOT)) not in ALLOWED]
    for path in unverified:
        print(f'{path.relative_to(ROOT)}: quotes digests and names no commit; pin it with '
              f'<!-- digest-audit: commit NAME -->, delete the digest and point at the '
              f'artifact that publishes it, or record an allowance in scripts/digest_audit.py '
              f'with the mechanism that covers it', file=sys.stderr)
        failures += 1
    if covered and not args.quiet:
        print(f'{len(covered)} page(s) quote digests and are covered by another mechanism: '
              + '; '.join(f'{path.relative_to(ROOT)} ({ALLOWED[str(path.relative_to(ROOT))]})'
                          for path in covered))
    print(f'{checked} page(s) verified against the commit they name, {external} line(s) '
          f'quoting an artifact outside the clone, {failures} failure(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
