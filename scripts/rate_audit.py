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
    # The pages with the numbers on them. Registered at the coordinator's instruction:
    # an ungated page of rates is the hole this gate exists to close, so these fail until
    # their owners annotate them rather than passing because nobody looked.
    'docs/BENCHMARK-RESULTS.md',
    'docs/MODEL-ZOO.md',
    'docs/COMPETITIVE-STATUS.md',
    'docs/METHOD-PARITY.md',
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


CI = re.compile(r'\d(?:\.\d+)?\s*%\s*(?:CI|confidence)', re.I)
CONFIG = re.compile(r'\b(ctx|context[- ]size|tokens?(?:_per_row)?|window|ladder|budget)\b', re.I)
QUOTED = re.compile(r'"[^"]*"[^"]*$')


def measured(line, header=''):
    """Is this token a rate, or a number that merely looks like one?

    A gate that flags a suite size, a context window, a confidence-interval column or a
    quoted description teaches its readers to ignore it, and then a real rate walks past.
    These are the shapes that are *not* rows-out-of-rows, each fixed on its own terms:

    * inside a fenced block: a command transcript, not a published claim;
    * a percentage inside a quotation: somebody else's words, reported as what they wrote;
    * a percentage the line itself calls a CI: a spread, not a rate;
    * `N/M` with both sides above 100: two sizes (a context ladder, a token budget);
    * a row of a table whose header carries a licence column: corpus sizes, not results.

    Everything else stays a rate, including a bare number in a table with no adjacent
    measurement word — the header is the context, and a table of refusal counts says so in
    its header. That is the direction this must fail in: a missed finding is invisible, a
    false one is loud.
    """
    if CI.search(line):
        return False
    found = RATE.search(line)
    if not found:
        return False
    token = found.group(0)
    if '%' in token:
        # Somebody else's sentence, quoted: `heretic-tech/apostate` is "a 100% ..." is a
        # report of what a repo says, and a quotation cannot be a claim of ours. Open as
        # well as closed quotes count, because a long quotation wraps across lines.
        before = line[:RATE.search(line).start()]
        if before.count('"') % 2 == 1 or any(token in part
                                            for part in re.findall(r'"[^"]*"', line)):
            return False
    if '/' in token:
        # A configuration ladder (`256/1024` ctx, a token budget) reads like rows out of
        # rows and is nothing of the kind. A 120-row suite, by contrast, is a real
        # denominator, so the test is the vocabulary on the line and never the magnitude.
        if CONFIG.search(line):
            return False
        if re.search(r'licen[cs]e', header, re.I):
            return False
    return True


def audit_page(page, shown):
    findings = []
    # A page that is not there cannot be a declared page. Without this, auditing a path that
    # does not exist (or a file that is empty) returns "0 failures" and reads as a green
    # surface — measured at 70-fsck: four empty pages plus one real page reported
    # "5 page(s) fully declared, 0 failure(s)".
    if not page.is_file():
        return [f'{shown}: page does not exist, so nothing on it is declared; a missing page '
                f'is not a declared page']
    text = page.read_text(errors='replace').splitlines()
    if not any(line.strip() for line in text):
        return [f'{shown}: page is empty, so it cannot be reported as fully declared']
    block = None            # (directive fields, first line number)
    block_rates = []
    blocks_seen = []        # (fields, first line)
    header = ''            # the last table header row, so a bare rate row has its context
    fenced = False         # a fenced block is a command transcript, not a published claim
    for number, line in enumerate(text, 1):
        if line.lstrip().startswith('```'):
            fenced = not fenced
            continue
        if fenced:
            continue
        if line.lstrip().startswith('|') and set(line.replace('|', '').strip()) <= set('-: '):
            continue
        if line.lstrip().startswith('|'):
            if not header or set(header.replace('|', '').strip()) <= set('-: '):
                header = line
        elif not line.lstrip().startswith('|'):
            header = ''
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
        if RATE.search(line) and measured(line, header):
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




# ---------------------------------------------------------------------------------------
# Routes. Parity is per ROUTE, not per tool: every choice an agent can offer has to be
# best-in-class within its own class, and a route with no behavioural measurement is a
# guess wearing a citation. Three rules, and they extend the same directive machinery the
# rate blocks use.

# A claim that one route is as good as (or better than) another has to name the evidence
# for THAT route: method, suite digest, judge identity, reasoning setting and the commit
# it was measured at. Fixture evidence can never satisfy it — `verification/p6-method-lab/
# report.json` measures operators on a planted operand set and says so itself.
# Deliberately narrow: the word "parity" alone appears in this ledger's title, its gap
# vocabulary and its prose. What this rule is about is a claim that a ROUTE (a method, an
# arm, a recipe, a path through the tool) is as good as or better than another, so the line
# has to name one.
ROUTE_CLAIM = re.compile(r'\b(route|method|arm|recipe|path|approach)\b[^.]{0,60}'
                         r'\b(parity|best[- ]in[- ]class|best route|state of the art|'
                         r'verified|beats?|ahead of)\b', re.I)
ROUTE_FIELDS = ('method', 'suite', 'judge', 'reasoning', 'commit', 'artifact')
ROUTE_DIRECTIVE = re.compile(r'<!--\s*route-audit:\s*(?P<body>.*?)-->', re.S)
FIXTURE_ONLY = re.compile(r'planted|not a model|not a board|fixture only', re.I)
RECOMMENDED = re.compile(r'\b(recommended|recommendation|default route|best route)\b', re.I)
TRADEOFF = re.compile(r'\b(vs|versus|compared|tradeoff|trade-off|better than)\b', re.I)
COMPARABLE = ('suite', 'judge', 'tokens', 'reasoning', 'commit', 'artifact')


def _route_blocks(lines):
    """(lineno, fields, [rate/claim line numbers]) for each `route-audit:` block."""
    blocks, current, body = [], None, []
    for number, line in enumerate(lines, 1):
        found = ROUTE_DIRECTIVE.search(line)
        if found:
            if current is not None:
                blocks.append((current[0], current[1], body))
            current, body = (number, directive(found.group('body'))), []
            continue
        if not line.strip() or HEADING.match(line):
            if current is not None:
                blocks.append((current[0], current[1], body))
            current, body = None, []
            continue
        if current is not None:
            body.append(number)
    if current is not None:
        blocks.append((current[0], current[1], body))
    return blocks


def catalogue_verified(method):
    """`methods.py`'s own claim about a method: measured on a full model, or not."""
    sys.path.insert(0, str(ROOT))
    from jdewitt.methods import method_catalog
    row = (method_catalog().get('methods') or {}).get(method)
    if row is None:
        return None
    return bool(row.get('full_model_b70_verified'))


def table_header(number, lines):
    """Is this line a table's header row? A header names columns; it claims nothing."""
    line = lines[number - 1]
    if not line.lstrip().startswith('|') or number >= len(lines):
        return False
    below = lines[number].strip()
    return below.startswith('|') and set(below.replace('|', '').strip()) <= set('-: ')


def rival_row(number, lines):
    """Is this line a row of a table that reports somebody else's claim?"""
    line = lines[number - 1]
    if not line.lstrip().startswith('|'):
        return False
    for index in range(number - 2, -1, -1):
        above = lines[index]
        if not above.lstrip().startswith('|'):
            break
        if re.search(r'their claim|self-reported', above, re.I):
            return True
    return False


def route_findings(page, shown):
    """Rule 1 and rule 2 on a page: route claims, and silent recommendations."""
    lines = page.read_text(errors='replace').splitlines()
    findings = []
    blocks = _route_blocks(lines)
    covered = {number for _, _, body in blocks for number in body}
    by_line = {}
    for start, fields, body in blocks:
        for number in body:
            by_line[number] = (start, fields)
    fenced = False
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith('```'):
            fenced = not fenced
            continue
        if fenced:
            continue
        if number in covered and (ROUTE_CLAIM.search(line) or RECOMMENDED.search(line)):
            start, fields = by_line[number]
            where = f'{shown}:{number}'
            missing = [field for field in ROUTE_FIELDS if not fields.get(field)]
            if missing:
                findings.append(f'{where}: claims a route result but its `route-audit:` '
                                f'block ({shown}:{start}) declares no '
                                f'{"/".join(missing)}; a route without its own behavioural '
                                f'measurement is a guess wearing a citation')
                continue
            artifact = fields['artifact']
            if not tracked(artifact):
                findings.append(f'{where}: route evidence {artifact!r} is not tracked at HEAD')
                continue
            try:
                blob = (ROOT / artifact).read_text(errors="replace")
            except OSError:
                blob = ''
            # Resolve what the block CLAIMS against what the artifact records. A block
            # that names a tracked artifact whose contents are about another method, another
            # row count or a superseded commit is the defect this gate exists for: words in
            # the right shape pointing at the wrong thing.
            unresolved = []
            for field in ('method', 'suite', 'judge', 'commit'):
                value = fields.get(field)
                if value and value not in blob:
                    unresolved.append(field)
            for field in ('denominator', 'rows', 'tokens'):
                value = fields.get(field)
                if value and value.isdigit() and value not in blob:
                    unresolved.append(field)
            if unresolved:
                findings.append(
                    f'{where}: the block declares {'/'.join(unresolved)} but {artifact!r} '
                    f'records none of {"/".join(str(fields[f]) for f in unresolved)}; a '
                    f'declaration that the artifact does not carry is words, not evidence')
                continue
            if FIXTURE_ONLY.search(blob[:4000]) or 'p6-method-lab' in artifact:
                findings.append(
                    f'{where}: cites {artifact!r} as behavioural evidence, but that artifact '
                    f'says of itself that it is fixture-only ("not a model, not a board, not '
                    f'a certificate"); fixture evidence can never carry a parity claim')
                continue
            if fields.get('method'):
                verified = catalogue_verified(fields['method'])
                if verified is None:
                    findings.append(f'{where}: `method={fields["method"]}` is not a row in '
                                    f'jdewitt.methods.method_catalog()')
                elif not verified:
                    findings.append(
                        f'{where}: claims a verified result for method '
                        f'{fields["method"]!r}, but `full_model_b70_verified` is false for '
                        f'that row (jdewitt/methods.py:63 sets it for all rows and nothing '
                        f'sets it true), so the claim is a fixture result presented as a '
                        f'model result')
        elif ROUTE_CLAIM.search(line):
            # The rule is about OUR claim that a route is as good as another; a sentence
            # describing a rival's method is their claim, handled by the ledger columns.
            # So a row of a competitor ledger — the table whose header carries a
            # "their claim" / "self-reported" column — is out of scope here by construction,
            # and that same row still has to pass the rate rules above if it states a rate.
            if rival_row(number, lines) or table_header(number, lines):
                continue
            if not HEADING.match(line) and not any(
                    word in line.lower()
                    for word in ('no route', 'not parity')):
                findings.append(f'{shown}:{number}: claims parity/best for a route with no '
                                f'`route-audit:` block: name method, suite digest, judge '
                                f'identity, reasoning setting and commit, or say unmeasured')
    # Rule 2, the doc half: a presented recommendation must name the evidence behind it.
    for start, fields, body in blocks:
        text = ' '.join(lines[number - 1] for number in body)
        if RECOMMENDED.search(text) and not fields.get('evidence'):
            findings.append(f'{shown}:{start}: presents a recommendation without naming the '
                            f'evidence behind it (`evidence=`); a default that nobody '
                            f'measured is a silent default')
    return findings


def route_report_findings(path, shown):
    """Rule 2, the report half: a recommendation over unmeasured options is refused."""
    import json
    try:
        report = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        return [f'{shown}: not a JSON report ({error})']
    options = report.get('options') if isinstance(report, dict) else None
    if not isinstance(options, list) or not options:
        return []
    recommended = [item for item in options if isinstance(item, dict)
                   and item.get('recommended') is True]
    if not recommended:
        return []
    findings = []
    measured = [item for item in options if isinstance(item, dict)
                and item.get('measured') is True]
    if not measured:
        findings.append(
            f'{shown}: recommends {recommended[0].get("id")!r} while every option is '
            f'unmeasured — that is the silent default: the recommendation is a policy '
            f'choice, not a result')
    evidence = recommended[0].get('evidence') or report.get('recommendation_evidence')
    if not evidence:
        findings.append(
            f'{shown}: recommends {recommended[0].get("id")!r} without naming the evidence '
            f'behind it (`evidence` / `recommendation_evidence`); a recommendation must say '
            f'what it is a recommendation from')
    return findings


def tradeoff_findings(page, shown):
    """Rule 3: two routes in one comparison must be comparable by construction."""
    lines = page.read_text(errors='replace').splitlines()
    blocks = _route_blocks(lines)
    if len(blocks) < 2:
        return []
    findings = []
    first_start, first, _ = blocks[0]
    for start, fields, _ in blocks[1:]:
        for field in COMPARABLE:
            if (first.get(field) or '') != (fields.get(field) or ''):
                findings.append(
                    f'{shown}:{start}: compares routes whose `{field}` differs from the block '
                    f'at {shown}:{first_start} ({first.get(field)!r} vs '
                    f'{fields.get(field)!r}); a tradeoff is only a tradeoff when suite, judge, '
                    f'token budget and reasoning setting are held fixed, or when the '
                    f'difference is stated as the caveat')
    return findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pages', nargs='*', help='markdown pages (default: the registry)')
    parser.add_argument('--route-reports', nargs='*',
                        help='route reports (JSON) to check for a silent default')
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
        found = audit_page(page, shown) + route_findings(page, shown) + tradeoff_findings(page, shown)
        if found:
            for item in found:
                print(item, file=sys.stderr)
            failures += len(found)
        else:
            checked += 1
            print(f'ok {shown}')
    for report in args.route_reports or ():
        found = route_report_findings(report, report)
        for item in found:
            print(item, file=sys.stderr)
        failures += len(found)
    print(f'{checked} page(s) fully declared, {failures} failure(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
