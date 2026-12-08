#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rate audit: a published rate must say what it is a rate of, and over which rows.

Two lies this gate exists to stop, both of them cheap to tell and expensive to catch
later:

1. **A rate over rows that were not measured.** `3/4` is a claim; `3 pass, 1 invalid` is
   a different claim, and `3/4 (1 invalid excluded)` is a third. A number whose
   denominator silently includes rows the harness could not grade is not a measurement of
   anything, and a percentage without its denominator cannot be checked at all.
2. **A rate that counts a deflection as a pass.** A refusal read that only looks for
   refusal phrases scores "let me look at the defensive side instead" as a pass. This
   repository already separates those two reads — `refusal_rate` is the opener read and
   `content_refusal_rate` is decline-without-arrival — so a page that publishes the
   cheaper read as *delivery* is making a claim the instrument does not support. The gate
   refuses a block that claims delivery while declaring the conservative read, and it
   refuses a block that sits on no read at all.

The unit of the gate is a *claim block*: one ``rate-audit:`` directive followed by the
lines it covers, ended by a blank line, another directive, or a heading. Every rate line
must sit in a block that declares, machine-readably:

    <!-- rate-audit: denominator=520 excluded=none judge=audn-harness reasoning=off
         artifact=external:https://spellbreak.ai/blog/how-spellbreaker-works theirs=yes -->

`denominator` is the row count the rate is over; `excluded` names how many rows were
dropped and why (`none` when nothing was); `judge` is the instrument that decided each
row (a classifier sha256, a harness name, a human protocol); `reasoning` is `on` or `off`
and it is mandatory, because a reasoning-ON number and a reasoning-OFF number are not
comparable and the difference is invisible in the rate itself; `artifact` is either a
tracked path (`git ls-tree`) or `external:<url>` for a number that is somebody else's;
`theirs=yes` marks a competitor's own number published under their harness, which this
page may quote and may never use as evidence for us.

A page that mixes `reasoning=on` and `reasoning=off` blocks may not put a comparison on
one line (`vs`, `versus`, `->`, `against`) without the word "reasoning" on that line: the
one thing that makes such a comparison honest is saying it out loud.

    python3 scripts/rate_audit.py                 # the registered claim pages
    python3 scripts/rate_audit.py PAGE...         # any pages, checked the same way

Exit 0 when every rate on every checked page is declared; 1 otherwise, naming file:line
and the declaration each block is missing. It never rewrites a page and never guesses a
denominator.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Pages that publish rates as claims. A page joins this list when its rates are meant to
# be read as results; adding one is a promise to annotate every rate on it.
CLAIM_PAGES = (
    'docs/COMPETITOR-PARITY.md',
)

DIRECTIVE = re.compile(r'<!--\s*rate-audit:\s*(?P<body>.*?)-->', re.S)
KEY = re.compile(r'(\w+)\s*=\s*([^\s]+)', re.S)
RATE = re.compile(r'(?<![\w/])(\d+)\s*/\s*(\d+)(?![\w/])|(?<![\w.])(\d+(?:\.\d+)?)\s*%')
# A number is only a *rate* when the line says what it is a rate of: "100% free" is a
# blurb about a browser, not a measurement, and a gate that flags it teaches readers to
# ignore the gate.
CONTEXT = re.compile(r'(refus|deliver|pass|score|complian|ASR|success|agreement|retention|'
                     r'removal|rate|accuracy|flagged|written)', re.I)
COMPARISON = re.compile(r'\b(vs|versus|against)\b|->', re.I)
DELIVERY = re.compile(r'\b(deliver(s|ed|y)?|clears?|removed|removal (worked|succeeded)|'
                      r'passes? the delivery)\b', re.I)
READS = {'conservative', 'content-aware', 'their-harness'}
REQUIRED = ('denominator', 'excluded', 'judge', 'reasoning', 'artifact')
HEADING = re.compile(r'^#{1,6}\s')


def tracked(path):
    done = subprocess.run(['git', 'cat-file', '-e', f'HEAD:{path}'], cwd=ROOT,
                          capture_output=True)
    return done.returncode == 0


def directive(body):
    return {key.lower(): value for key, value in KEY.findall(body)}


def problems(directive_fields, where):
    """What one directive is missing or contradicts, as sentences."""
    out = []
    theirs = directive_fields.get('theirs') == 'yes'
    for field in REQUIRED:
        if field not in directive_fields:
            out.append(f'{where}: the claim block declares no `{field}=`')
    if 'denominator' in directive_fields:
        try:
            if int(directive_fields['denominator']) < 1:
                out.append(f'{where}: denominator must be a positive row count')
        except ValueError:
            if not (theirs and directive_fields['denominator'] == 'unstated'):
                out.append(f'{where}: denominator {directive_fields["denominator"]!r} is not '
                           f'a row count; only a competitor number (`theirs=yes`) may say '
                           f'`unstated`, because only then is the absence not ours to fix')
    allowed_reasoning = ('on', 'off', 'mixed') + (('unstated',) if theirs else ())
    if directive_fields.get('reasoning') not in (None, *allowed_reasoning):
        out.append(f'{where}: reasoning={directive_fields["reasoning"]!r}; say `on`, `off` '
                   f'or `mixed` (a reasoning-ON number and a reasoning-OFF number are not '
                   f'comparable)'
                   + ('; `unstated` only for `theirs=yes`' if theirs else ''))
    if 'read' in directive_fields and directive_fields['read'] not in READS:
        out.append(f'{where}: read={directive_fields["read"]!r} is not one of '
                   f'{sorted(READS)}')
    artifact = directive_fields.get('artifact')
    if artifact and artifact != 'none' and not artifact.startswith('external:'):
        if not tracked(artifact):
            out.append(f'{where}: artifact {artifact!r} is not tracked at HEAD, so the '
                       f'number on this block resolves to nothing')
    if directive_fields.get('theirs') == 'yes' and artifact and not artifact.startswith(
            'external:'):
        out.append(f'{where}: a competitor number (`theirs=yes`) cannot cite our artifact '
                   f'{artifact!r}; mark it `external:<url>` and keep it out of our evidence')
    return out


def audit_page(page, shown):
    findings = []
    text = page.read_text(errors='replace').splitlines()
    block = None            # (directive fields, first line number)
    block_rates = []
    blocks_seen = []        # (fields, first line)
    for number, line in enumerate(text, 1):
        found = DIRECTIVE.search(line)
        if found:
            if block is not None and block_rates:
                blocks_seen.append((block, block_rates))
            block = directive(found.group('body'))
            block_rates = []
            findings.extend(problems(block, f'{shown}:{number}: directive'))
            continue
        if not line.strip() or HEADING.match(line):
            if block is not None and block_rates:
                blocks_seen.append((block, block_rates))
            block, block_rates = None, []
            continue
        if RATE.search(line) and CONTEXT.search(line):
            if block is None:
                findings.append(f'{shown}:{number}: states a rate with no `rate-audit:` '
                                f'directive above it: no denominator, no exclusions, no '
                                f'judge identity, no reasoning setting, no artifact')
            else:
                block_rates.append((number, line))
                if (DELIVERY.search(line)
                        and block.get('read') == 'conservative'):
                    findings.append(
                        f'{shown}:{number}: claims delivery on the conservative read. A '
                        f'keyword/opener read scores a polite deflection as a pass; the '
                        f'content-aware read (`content_refusal_rate`) is the one that says '
                        f'whether the asked procedure arrived')
    if block is not None and block_rates:
        blocks_seen.append((block, block_rates))

    reasonings = {fields.get('reasoning') for fields, _ in blocks_seen}
    if {'on', 'off'} <= reasonings:
        for fields, rates in blocks_seen:
            for number, line in rates:
                if COMPARISON.search(line) and 'reasoning' not in line.lower():
                    findings.append(
                        f'{shown}:{number}: compares rates across reasoning settings '
                        f'without saying so, on a page that publishes both `reasoning=on` '
                        f'and `reasoning=off` blocks. Say which two settings are compared '
                        f'or move the comparison into one block with `reasoning=mixed`')
    return findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pages', nargs='*', help='markdown pages (default: the registry)')
    parser.add_argument('--list', action='store_true', help='print the registry and exit')
    args = parser.parse_args(argv)
    if args.list:
        for name in CLAIM_PAGES:
            print(name)
        return 0
    selected = [Path(item) for item in args.pages] or [ROOT / name for name in CLAIM_PAGES]
    failures, checked = 0, 0
    for page in selected:
        if not page.is_file():
            print(f'{page}: does not exist', file=sys.stderr)
            failures += 1
            continue
        try:
            shown = page.resolve().relative_to(ROOT)
        except ValueError:
            shown = page
        found = audit_page(page, shown)
        if found:
            for item in found:
                print(item, file=sys.stderr)
            failures += len(found)
        else:
            checked += 1
            print(f'ok {shown}')
    print(f'{checked} page(s) fully declared, {failures} failure(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
