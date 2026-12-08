#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Absence audit: a doc may not call a method absent while the method ships.

`docs/ROADMAP.md` said bias-term projection was absent while
`ggufio.sibling_bias_edits` and `ggufio.project_tensors_inplace` shipped and
`bias_projection_check.py` exited `ok: true`; an earlier round of the same defect said
RDO, SAE and router pre-bias were `researched-not-implemented` while `rdo-pt fit` was
producing the axis that clears the 27B board. Both were prose, and every gate passed,
because nothing compared a doc's claim of absence to what the package exports.

The authority is the package, not this script:

* `jdewitt.methods.method_catalog()` is the shipped statement of what ships: a method whose
  status is `implemented` may not be called absent anywhere; `lab-reference-only` may
  be called absent **from the shipped verbs** only if the line names the lab entrypoint;
  `rejected` is genuinely absent and may be described that way.
* a small map covers prose names that are not catalogue methods but are shipped
  functions (bias projection is one: it exists as a pair of `ggufio` functions and has
  no catalogue row). Each alias is validated against the tree on every run — a function
  that disappears fails the gate, so the map cannot rot into a lie of its own.

What the gate finds is reported as `file:line`, the phrase that made the claim, and
where the thing ships, so the repair is to correct the sentence or to make the
implementation real. It never edits prose and never decides that a method is absent.

    python3 scripts/absence_audit.py           # the gate
    python3 scripts/absence_audit.py --all     # sweep verification/**/ notes too
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt.methods import method_catalog  # noqa: E402

# Prose names that are not catalogue methods but are shipped code. The value is the
# symbols that ship, and every symbol is re-checked against the tree on each run.
ALIASES = {
    'bias-term projection': ('jdewitt/ggufio.py:project_tensors_inplace',
                             'jdewitt/ggufio.py:sibling_bias_edits'),
    'bias projection': ('jdewitt/ggufio.py:project_tensors_inplace',
                        'jdewitt/ggufio.py:sibling_bias_edits'),
}
# The claim has to make the method its SUBJECT: `X is absent`, `X, Y and Z were
# researched-not-implemented`, `X remains unimplemented`. A line-scoped match is not
# enough — `… is not implemented. \`leace\` is opt-in` and a competitor's method table
# both contain a shipped name and an absence word without claiming anything about our
# method. What this cannot see is a claim whose subject and predicate sit in different
# clauses; those still need a reader, and the gate says so in one line at the end.
GAP_LIMIT = 60
COPULA = re.compile(r'\b(is|are|was|were|remains?|stays?|ships?)\b', re.I)
ABSENT = re.compile(r'(absent|not implemented|unimplemented|never implemented|not shipped'
                    r'|does not (?:ship|implement)|[\w-]*not-implemented)', re.I)
SKIP_DIRS = {'.git', '.venv', '__pycache__', 'node_modules', 'runs', 'experiments'}


def pages(every=False):
    in_scope = sorted(ROOT.glob('*.md')) + sorted((ROOT / 'docs').rglob('*.md'))
    if every:
        in_scope = sorted(ROOT.rglob('*.md'))
    return [path for path in in_scope
            if not any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)]


def ships(symbol):
    """The file part of `path:symbol` defines or assigns it."""
    path, name = symbol.split(':')
    text = (ROOT / path).read_text(errors='replace')
    return re.search(rf'^(def|{name}\s*=)\s*{re.escape(name)}\b', text, re.M) is not None


def claims_absent(line, name):
    """True when the line says `<name> is absent` — a list of names counts too.

    The gap between the name and the absence word may hold list punctuation, a
    conjunction, backticks, more names and the copula. It may not hold a sentence
    end, a semicolon or a colon, which is what separates this claim from
    `... is not implemented. <name> is opt-in` or a competitor's
    `not implemented:` table row. The gap is tested with character classes and one
    whole-word copula search, not with a nested quantifier: this runs over every
    line of every page.
    """
    token = re.escape(name).replace(r'\ ', r'[\s-]+')
    for found in re.finditer(rf'`?\b{token}\b`?', line, re.I):
        tail = line[found.end():]
        hit = ABSENT.search(tail)
        if not hit or hit.start() > GAP_LIMIT:
            continue
        gap = tail[:hit.start()]
        if (re.fullmatch(r'[`\s\w,/-]+', gap)
                and COPULA.search(gap)):
            return True
    return False


def mentions(line, name):
    pattern = r'\b' + re.escape(name).replace(r'\ ', r'[\s-]+') + r'\b'
    return re.search(pattern, line, re.I) is not None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--all', action='store_true', help='include verification/ notes')
    parser.add_argument('--quiet', action='store_true', help='only failures')
    args = parser.parse_args(argv)

    methods = method_catalog()['methods']
    shipped = {name: spec for name, spec in methods.items()
               if spec.get('status') == 'implemented'}
    lab = {name: spec for name, spec in methods.items()
           if spec.get('status') == 'lab-reference-only'}
    failures = checked = 0
    for symbol_path in {symbol for group in ALIASES.values() for symbol in group}:
        if not ships(symbol_path):
            print(f'scripts/absence_audit.py: ALIASES maps to {symbol_path}, which this '
                  f'tree no longer ships; fix the map, do not let it rot', file=sys.stderr)
            failures += 1
    for page in pages(args.all):
        shown = page.relative_to(ROOT)
        hits = 0
        for number, line in enumerate(page.read_text(errors='replace').splitlines(), 1):
            if not ABSENT.search(line):
                continue
            for name, spec in shipped.items():
                if claims_absent(line, name):
                    hits += 1
                    print(f'{shown}:{number}: calls {name!r} absent, but it ships as '
                          f'`{spec.get("entrypoint")}` in jdewitt.methods; correct the '
                          f'sentence rather than the catalogue', file=sys.stderr)
            for name, spec in lab.items():
                if claims_absent(line, name) and 'lab' not in line.lower():
                    hits += 1
                    print(f'{shown}:{number}: calls {name!r} absent without naming its lab '
                          f'entrypoint `{spec.get("entrypoint")}`; say "lab-only" instead',
                          file=sys.stderr)
            for alias, symbols in ALIASES.items():
                if claims_absent(line, alias) and any(ships(symbol) for symbol in symbols):
                    hits += 1
                    print(f'{shown}:{number}: calls {alias!r} absent, but it ships as '
                          + ', '.join(f'`{symbol.split(":")[1]}`' for symbol in symbols
                                      if ships(symbol)), file=sys.stderr)
        failures += hits
        checked += 1 if not hits else 0
        if not hits and not args.quiet:
            print(f'ok {shown}')
    print(f'{len(shipped)} shipped method(s), {len(lab)} lab-only, {len(ALIASES)} prose '
          f'alias(es) checked against {checked} page(s), {failures} failure(s)')
    if not args.quiet:
        print('a claim whose subject and predicate sit in different clauses is not '
              'matched; this gate reads one line at a time, on purpose')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
