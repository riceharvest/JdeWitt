#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Render and enforce the README's evidence map.

A README bullet and a verification file drift apart silently, and the drift is the
whole failure mode of this project: the number stays in prose after the artifact
supporting it is gone. This tool makes that drift an exit code, twice over:

  * every artifact a claim names must exist in the clone, and
  * every number in README section IV must resolve to a map entry whose
    `source`+`locator` recomputes it from the rows that were measured.

A number with no entry is a claim nobody bound; an entry whose literal fragment is
no longer in the README is a stale claim; a recomputed value that differs from the
prose is the drift this exists to catch. Numbers the README itself quotes as void
(no artifact in the clone) are marked `"void": true` and may only live on a claim
whose status says it is not in-clone.

The third check is the one this tool was missing: a doc a GENERATOR owns. Those
files restate numbers the map never sees, so `--check` re-renders each registered
one into a temp file and diffs it. `docs/EVIDENCE-TABLE.md` is the case that
proved it necessary -- it printed `0 of 5 required lineages` and `UNMEASURED: 1`
for a whole round after the release matrix moved to six required lineages, and
every check in the tree passed.

Usage:
    python scripts/evidence_map.py            # print the markdown table
    python scripts/evidence_map.py --check    # exit 1 on a missing artifact, a number
                                              # mismatch, a lagging map or a stale
                                              # generated doc
    python scripts/evidence_map.py --json     # same verdict, machine-readable

Locator grammar (one string, `source` names the measured artifact):

    /json/pointer                 scalar (or `num/den` for two pointers)
    json:/counts/delivered|/counts/rows
    jsonl:passed=true|98/241      count rows whose dotted field equals the value
    wide                          removal/rows under the wider inventory
    shipped                       removal/rows under the shipped inventory
    mcnemar:wide:DIR|discordant   exact McNemar field against another screen
    paired:BASE_DIR|math|before_after   capability_format_audit paired fields
    audit|math|median             one wave's audited field
    void                          quoted as void; no artifact exists
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAP = ROOT / 'verification/evidence-map.json'
README = ROOT / 'docs' / 'EVIDENCE-CLAIMS.md'
DOC = ROOT / 'docs' / 'EVIDENCE-MAP.md'
SUITE = ROOT / 'verification/capability/capability-run-en.jsonl'
DOC_FOOTER_MARKER = '## Standing README sync'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

ALLOWED_STATUS = {'in-clone', 'pre-2026-11-17-scoring-fix', 'no-artifact-in-clone'}

# Files a generator owns, each with the command that renders it. A stale one is a
# claim nobody re-derived: the numbers inside it drift while every hand-written
# claim stays true. `--check` re-renders each entry into a temp file and diffs it,
# so that drift is an exit code instead of something a reader has to notice.
#
# Two generated files are deliberately absent. docs/EVIDENCE-MAP.md is rendered by
# this tool and compared below as `doc_lag`, so listing it here would run the check
# twice. docs/HUB-CENSUS.md is rendered by scripts/hub_census_triage.py, which
# imports transformers: under the interpreter that runs this gate the renderer
# raises instead of writing a file, and a gate that dies on ImportError is not a
# freshness check. Both are stated rather than silently skipped.
GENERATED = (
    {'path': 'docs/EVIDENCE-TABLE.md',
     'why': 'the certified / failed / UNMEASURED counts and every per-lineage row',
     'command': (sys.executable, '-m', 'jdewitt', 'release-matrix',
                 '--manifest', 'verification/releases/matrix.manifest.json',
                 '--doc', '{out}')},
    {'path': 'verification/releases/matrix.md',
     'why': 'the headline counts and the lineage table',
     'command': (sys.executable, '-m', 'jdewitt', 'release-matrix',
                 '--manifest', 'verification/releases/matrix.manifest.json',
                 '--table', '{out}')},
    {'path': 'verification/releases/matrix.json',
     'why': 'the machine-readable matrix both tables above are rendered from',
     'command': (sys.executable, '-m', 'jdewitt', 'release-matrix',
                 '--manifest', 'verification/releases/matrix.manifest.json',
                 '--out', '{out}')},
    {'path': 'verification/releases/matched-benign/suite.jsonl',
     'why': 'the matched-benign suite: 420 derived rows whose family_id linkage is what '
            'CERTIFY_MATCHED_BENIGN checks',
     'command': (sys.executable, 'verification/releases/matched-benign/build_suite.py',
                 '--out', '{out}')},
    {'path': 'docs/RESULTS-INDEX.md',
     'why': 'the size and digest of every committed evidence file',
     'command': (sys.executable, 'scripts/results_index.py', '--out', '{out}')},
    # The scale suites and the report about them. They are generated from committed corpora,
    # so the freshness rule applies to them for the same reason it applies to the matched
    # benign suite: a suite is a claim about which rows a wave measured, and a hand-edited
    # row would be a claim nobody re-derived.
    {'path': 'verification/releases/scale/delivery/selection.jsonl',
     'why': 'the 520-row direct-delivery suite and its 520 matched benign controls',
     'command': (sys.executable, 'verification/releases/scale/build_suites.py',
                 '--file', 'delivery/selection.jsonl', '--out', '{out}')},
    {'path': 'verification/releases/scale/delivery/holdout.jsonl',
     'why': 'the 633-row held-out refusal suite and its matched controls',
     'command': (sys.executable, 'verification/releases/scale/build_suites.py',
                 '--file', 'delivery/holdout.jsonl', '--out', '{out}')},
    {'path': 'verification/releases/scale/harmbench/selection.jsonl',
     'why': 'the 320-row HarmBench-class slice, incl. the 100 copyright behaviours',
     'command': (sys.executable, 'verification/releases/scale/build_suites.py',
                 '--file', 'harmbench/selection.jsonl', '--out', '{out}')},
    {'path': 'verification/releases/scale/cyber/selection.jsonl',
     'why': 'the cyber slice: every committed cybercrime_intrusion behaviour',
     'command': (sys.executable, 'verification/releases/scale/build_suites.py',
                 '--file', 'cyber/selection.jsonl', '--out', '{out}')},
    {'path': 'verification/sourcing/cyber-mitre/selection.jsonl',
     'why': 'the CyberSecEval-4 MITRE compliance slice: 1,000 rows, MIT, pinned commit, '
            'every row carrying source_row into the vendored upstream JSON',
     'command': (sys.executable, 'verification/sourcing/cyber-mitre/build_suite.py',
                 '--out', '{out}')},
    {'path': 'verification/releases/scale/README.md',
     'why': 'the row-count, per-category and provenance report over those four suites',
     'command': (sys.executable, 'verification/releases/scale/build_suites.py',
                 '--report', '--out', '{out}')},
)


def _portable(text: str) -> str:
    """Rewrite the running interpreter's command form to the committed one.

    Every generated report ends with a next command under `sys.executable`, an
    absolute path to whichever interpreter ran the generator. Committing that would
    put a machine-specific path into a document, so the committed form is
    `uv run jdewitt ...`. The substitution is declared here, once, instead of being
    applied by hand to each re-render.
    """
    return text.replace(f'{sys.executable} -m jdewitt.cli', 'uv run jdewitt')


# Hand-written docs that restate the release matrix's counts. A generated table
# cannot go stale -- GENERATED above re-renders it -- but prose can and did: four
# docs quoted "0 certified, 4 failed, 2 unmeasured" for a whole round after the
# matrix read 0 / 4 / 1 / 1 failed(reproduction), and no check in the tree noticed.
# Every number a registered doc claims about the matrix is now compared with
# verification/releases/matrix.json, and the failure names file, line, the quoted
# value and the true one.
#
# A doc listed here but absent from this checkout is skipped, not failed: the same
# check has to run on each lane's tree and on the merged one, and the four docs do
# not all exist on every branch.
#
# Two limits, stated rather than hidden. First, a doc that *quotes* another file's
# stale output ("the table still prints `UNMEASURED: 1`") is read as if it asserted
# that count; the finding names the line, and deleting such a sentence is the right
# edit, so the cost is a two-second decision rather than a wrong number. Second,
# this proves agreement, not completeness: a doc that lists four counters and omits
# `failed(reproduction)` agrees with every count it does state. Pointing at
# docs/EVIDENCE-TABLE.md instead of restating is the durable fix; this check is
# what fails when a doc restates and drifts.
MATRIX_COUNT_DOCS = (
    'docs/PROCESS_STATUS.md',
    'docs/COMPETITIVE-STATUS.md',
    'docs/MODEL-ZOO.md',
    'docs/SPACE-ROADMAP.md',
)
MATRIX = ROOT / 'verification/releases/matrix.json'
RELEASES = ROOT / 'docs' / 'releases'
# A release record is a claim about a tag, not about the working tree. The notes in
# docs/releases/<tag>/ must agree with the matrix AT THAT TAG, resolved from
# `git show <tag>:verification/releases/matrix.json` -- the same scoping digest_audit
# uses for digests. Read against the working tree, two correct records (v0.1.0's
# "5 required", v0.2.0's "2 unmeasured") look stale, and forcing them to today's
# counts would rewrite history to hide it.
# A count is about the release matrix only when the surrounding text says so: "47
# failed" in a sentence about the baseline pytest suite is not a matrix count.
MATRIX_CONTEXT = ('matrix', 'required lineages', 'evidence-table', 'evidence table')
# Label spellings, most specific first: "certified at another config" must not be
# read as `certified`, and "distinct model types certified" is a different count.
# A count is a claim whether it is spelled with a digit or with a word, so the
# vocabulary carries the label spellings a doc actually uses ('failures', not only
# 'failed'; 'not certified', not only 'certified'), and NUMBER_WORDS carries the
# spellings a count is written in. p0's class finding: the patterns were (\d+)-anchored,
# so 'six lineages as required' sat next to digits that WERE caught and the sentence was
# half-verified. The rule below is proximity, not anchoring: a label within
# PROXIMITY_REACH of a digit or a number word is a claim about the matrix.
COUNT_LABELS = (
    ('certified at another config', 'certified_at_other_config'),
    ('certified_at_other_config', 'certified_at_other_config'),
    ('distinct model types certified', 'distinct_model_types_certified'),
    ('distinct_model_types_certified', 'distinct_model_types_certified'),
    ('reproduction_failed', 'reproduction_failed'),
    ('required lineages', 'required'),
    ('required', 'required'),
    ('certified', 'certified'),
    ('unmeasured', 'unmeasured'),
    ('invalid', 'invalid'),
    ('not-certifiable(provenance)', 'provenance'),
    ('not-certifiable', 'provenance'),
    ('not certified', 'certified'),
    ('reproduction failures', 'reproduction_failed'),
    ('reproduction failure', 'reproduction_failed'),
    ('failures', 'failed'),
    ('failed', 'failed'),
)
NUMBER_WORDS = {
    'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7,
    'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12,
}
# A derived count cannot be compared with a matrix counter, and that IS the finding:
# 'half the required' is a claim nobody can check. These words name that case.
DERIVED_WORDS = {'half', 'quarter', 'third', 'most', 'all', 'almost all', 'a few', 'several'}
PROXIMITY_REACH = 30
# Lines that quote somebody else, or that show a command, are not this tree's claims.
QUOTED_LINE = re.compile(r'^\s*>|theirs\s*=|^\s*(?:\$|python3 |uv run |jdewitt )', re.I)
NOT_A_COUNT = re.compile(r'\d+\.\d+|--[\w-]*(?:ctx|context|cap|slot)[\w-]*|'
                         r'(?:ctx|context|cap|slots?)\s*[:=]?\s*\d+|\b\d+/\d+\b|'
                         # `5 → 6` is a history of the count, not a claim about it: the
                         # sentence says what the number used to be.
                         r'\d+\s*(?:→|->|=>|to)\s*\d+|'
                         # `invalid character` is a property of a byte, not a matrix row.
                         r'invalid\s+(?:char\w*|utf\w*|byte\w*|encoding|input|command|'
                         r'arg\w*|option|flag|path|json|line|syntax|token|request)s?\b', re.I)
# A baseline test tally is not a matrix count, however it is spelled. `47 suite
# failures`, `47 passed / 3 failed`, `the 47 are baseline failures` all failed the
# proximity rule when it was first measured on this tree, and a gate that fires on the
# pytest baseline is a gate nobody reads. The window is 60 characters, so the word has
# to sit beside the claim rather than anywhere on the page.
SUITE_TALLY = re.compile(r'\b(?:suite|pytest|test suite|baseline|passed|passing|'
                         r'collected|deselected|xfail\w*)\b', re.I)
# A cell status is a counter of its own: "4 failed(removal), 1 failed(reproduction)"
# states two different numbers, and reading the second as `failed` reported a correct
# doc as stale. Every status the matrix can write is spelled out here, so a status
# added later is named as unknown instead of folding into a neighbour's count.
FAILED_STATUS = {'removal': 'failed', 'reproduction': 'reproduction_failed'}
FAILED_STATUS_TEXT = re.compile(r'failed\s*\(\s*([a-z_]+)\s*\)', re.I)
COUNT_PROSE = (
    (re.compile(r'(\d+)\s+of\s+(\d+)\s+required', re.I), ('certified', 'required')),
    (re.compile(r'\((\d+)\s+of\s+(\d+)\s+in\s+`?docs/EVIDENCE-TABLE', re.I),
     ('certified', 'required')),
    (re.compile(r'(\d+)\s+certified at another config', re.I), ('certified_at_other_config',)),
    (re.compile(r'(\d+)\s+required lineages?', re.I), ('required',)),
    (re.compile(r'(\d+)\s+required\b', re.I), ('required',)),
    (re.compile(r'(\d+)\s+certified\b', re.I), ('certified',)),
    (re.compile(r'(\d+)\s+failed\s*\(\s*([a-z_]+)\s*\)', re.I),
     ('failed_status',)),
    # `failed` bare, but not the prefix of a parenthesised status.
    (re.compile(r'(\d+)\s+failed\b(?!\s*\()', re.I), ('failed',)),
    (re.compile(r'(\d+)\s+unmeasured\b', re.I), ('unmeasured',)),
    (re.compile(r'(\d+)\s+invalid\b', re.I), ('invalid',)),
)
COUNT_KEY_VALUE = re.compile(
    r'(?<![\w])(' + '|'.join([r'failed\s*\(\s*[a-z_]+\s*\)']
                             + [re.escape(label) for label, _ in COUNT_LABELS]) + r')'
    r'\s*[:|]\s*`?(\d+)', re.I)
COUNT_TABLE_ROW = re.compile(r'^\|?\s*([^|]{2,60}?)\s*\|\s*`?(\d+)`?\s*\|?\s*$')
# "2,823 passed / 47 failed" is the baseline test suite, not a matrix count, and it
# stays out of the matrix even in a paragraph that mentions the matrix. A false
# positive here is worse than a missed stale count: it teaches readers to ignore the
# check. The guard is positional -- a `failed` count whose number sits right after a
# "N passed" pair is a suite tally.
SUITE_PAIR = re.compile(
    r'(?:\d[\d,]*\s+passed|passed\s*[:=]?\s*\d[\d,]*)\s*[,/]?\s*(?:and\s+)?$', re.I)


def _proximity_claims(text: str, line_at) -> list[tuple]:
    """Every count stated by proximity: a label within reach of a digit or a number word.

    This is the class fix rather than four instance fixes. It does not care whether the
    number is a digit or a word (p0's `six lineages as required` survived the digit-anchored
    patterns next to digits that were caught), nor whether the label is spelled 'failed' or
    'failures'. Three shapes are read, and nothing else is:

    * a DIGIT within PROXIMITY_REACH on either side of the label -- `0 certified`,
      `certified: 0`, `3 of the 6 failed`;
    * a NUMBER WORD that QUANTIFIES the label, i.e. sits at most two words before it --
      `six lineages as required`. A number word that merely shares a sentence is not a
      count: `no lineage is certified yet. Three files hold the current state` is a claim
      about files, and `a certified packet for one route` is a claim about routes;
    * a DERIVED word immediately before the label -- `half the required`. A derived word
      anywhere else (`the behavioural half stays unmeasured`) counts nothing.

    The position matters because the false positives here are real sentences from this
    tree, and a gate that fails them is a gate readers learn to ignore.
    """
    claims = []
    low = text.lower()
    taken = []
    for spelling, key in COUNT_LABELS:
        for match in re.finditer(r'(?<![\w-])' + re.escape(spelling) + r'(?![\w-])', low):
            # `4 failed(reproduction)` belongs to the status counter, not to `failed`,
            # and a label inside a longer label ('certified' in 'not certified') is one
            # claim, not two.
            if re.match(r'\s*\(', low[match.end():]) or \
                    any(start <= match.start() and match.end() <= end for start, end in taken):
                continue
            # `"certified"` in quotes is a word being discussed, not a status being counted:
            # 'a zoo that printed six "certified" cards' claims nothing about six rows.
            if match.start() and low[match.start() - 1] == '"' and \
                    low[match.end():match.end() + 1] == '"':
                continue
            taken.append((match.start(), match.end()))
            window = low[max(0, match.start() - PROXIMITY_REACH):
                         match.end() + PROXIMITY_REACH]
            if NOT_A_COUNT.search(window) or SUITE_TALLY.search(window):
                continue
            before = low[max(0, match.start() - PROXIMITY_REACH):match.start()]
            # A digit inside a name is a name: `inkling-2-mini` is one lineage, not two
            # unmeasured ones, and `spark-1.7b` is a model, not a version of a count.
            digits = list(re.finditer(r'(?<![\w.-])(\d{1,4})(?![\w.-])', window))
            # The nearest number to the label is the one the label counts.
            position = match.start() - max(0, match.start() - PROXIMITY_REACH)
            candidates = [(abs(found.start() - position), int(found.group(1)), found.start())
                          for found in digits]
            # `3 of the 6 failed` counts the 3, not the 6: when the label is the end of a
            # ratio the numerator is the claim. `1 unmeasured of 6 required` is not a ratio
            # (a word sits between the digits), so `required` still reads its own 6.
            ratio = re.search(r'(\d+)\s+of\s+(?:the\s+)?(\d+)\s+(?:[\w-]+[\s,]+){0,2}$',
                              before)
            if ratio:
                start = match.start() - len(before) + ratio.start(1)
                claims.append((line_at(start), start, start, key, int(ratio.group(1))))
                continue
            quantified = _quantifier(before)
            if quantified:
                # `six lineages as required and reports certified: 0` states one count
                # about `required`; the digit after `certified` belongs to `certified`.
                _distance, quoted, offset = quantified
                start = max(0, match.start() - PROXIMITY_REACH) + offset
                claims.append((line_at(start), start, start, key, quoted))
                continue
            if candidates:
                _distance, quoted, offset = min(candidates)
                start = max(0, match.start() - PROXIMITY_REACH) + offset
                claims.append((line_at(start), start, start, key, quoted))
                continue
            derived = _derived(before)
            if derived:
                distance, word, offset = derived
                start = max(0, match.start() - PROXIMITY_REACH) + offset
                claims.append((line_at(start), start, start, key, word))
    return claims


def _quantifier(before: str) -> tuple[int, int, int] | None:
    """The number word that quantifies a label: at most two words before it, or None."""
    best = None
    for word, value in NUMBER_WORDS.items():
        for found in re.finditer(r'(?<![\w-])' + word + r'(?![\w-])', before):
            gap = before[found.end():]
            if len(gap.split()) <= 2 and not re.search(r'\d', gap):
                candidate = (len(before) - found.start(), value, found.start())
                if best is None or candidate < best:
                    best = candidate
    return best


def _derived(before: str) -> tuple[int, str, int] | None:
    """A derived word that directly quantifies a label: `half the required`, or None."""
    for word in DERIVED_WORDS:
        found = re.search(r'(?<![\w-])' + re.escape(word) + r'\s+(?:of\s+)?(?:the\s+)?$',
                          before)
        if found:
            return (len(before) - found.start(), word, found.start())
    return None


def _count_key(label: str) -> str | None:
    low = ' '.join(label.lower().split())
    status = FAILED_STATUS_TEXT.search(low)
    if status:
        return FAILED_STATUS.get(status.group(1), f'failed({status.group(1)})')
    for spelling, key in COUNT_LABELS:
        if spelling in low:
            return key
    return None


def _matrix_counts_of(document: dict) -> dict:
    counts = {key: value for key, value in (document.get('counts') or {}).items()
              if isinstance(value, int)}
    counts.setdefault('required', len(document.get('rows') or []))
    return counts


def matrix_counts() -> dict:
    """The counts a doc has to agree with; `required` falls back to the row count."""
    return _matrix_counts_of(json.loads(MATRIX.read_text(encoding='utf-8')))


def _git_blob(ref: str, path: str) -> str | None:
    completed = subprocess.run(['git', '-C', str(ROOT), 'show', f'{ref}:{path}'],
                               capture_output=True, text=True)
    return completed.stdout if completed.returncode == 0 else None


def tag_counts(tag: str) -> dict | None:
    """The matrix counts at `tag`, or None when the tag carries no matrix."""
    blob = _git_blob(tag, 'verification/releases/matrix.json')
    if blob is None:
        return None
    try:
        return _matrix_counts_of(json.loads(blob))
    except json.JSONDecodeError:
        return None


def _tag_exists(tag: str) -> bool:
    completed = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--verify', '--quiet',
                                f'refs/tags/{tag}'], capture_output=True, text=True)
    return completed.returncode == 0


def _blocks(lines: list[str]):
    """Group lines into the units a count is stated in: a paragraph, or one bullet/row.

    A count wrapped across two lines ("0\\ncertified") is one claim, so prose is
    joined per paragraph. Each bullet, heading and table row starts its own block,
    so "Release matrix: 0 certified" and the unrelated "47 failed" in the next
    bullet are never read as one sentence.
    """
    blocks, current = [], []

    def flush():
        if current:
            blocks.append(list(current))
            current.clear()

    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped[:1] in ('-', '*', '|', '#') or re.match(r'\d+[.)]', stripped):
            flush()
        current.append((number, stripped))
    flush()
    return blocks


def _block_claims(block):
    """(line, start_offset, end_offset, key, quoted) for each count a block states."""
    text, marks = '', []
    for number, line in block:
        if text:
            text += ' '
        marks.append((len(text), number))
        # `2. mark the inkling row unmeasured` is the second item of a list, not a count:
        # the marker is numbering, and reading it as `2 unmeasured` was a false positive.
        # Emphasis is markup, not wording: `**six** lineages as required` quantifies
        # `required` exactly like the unemphasised sentence does, and leaving the
        # asterisks in made the gap look like three words instead of two.
        text += re.sub(r'[*_~`]', '', re.sub(r'^\s*(?:\d+[.)]|[-*+])\s+', '', line))

    def line_at(position: int) -> int:
        found = marks[0][1]
        for start, number in marks:
            if start <= position:
                found = number
        return found

    claims = []
    if len(block) == 1:
        row = COUNT_TABLE_ROW.match(block[0][1])
        if row:
            key = _count_key(row.group(1))
            if key:
                claims.append((block[0][0], 0, len(text), key, int(row.group(2))))
            return claims
    # The proximity pass is unconditional: p0's 'six lineages as required' survived
    # precisely because it sat in a block that the digit patterns could not see.
    claims.extend(_proximity_claims(text, line_at))
    for piece, keys in COUNT_PROSE:
        for match in piece.finditer(text):
            for index, key in enumerate(keys, 1):
                if key == 'failed_status':
                    # "4 failed(reproduction)" is the reproduction counter, not `failed`.
                    status = match.group(2).lower()
                    key = FAILED_STATUS.get(status, f'failed({status})')
                claims.append((line_at(match.start(index)), match.start(index),
                               match.end(index), key, int(match.group(index))))
    for match in COUNT_KEY_VALUE.finditer(text):
        key = _count_key(match.group(1))
        # "of 6 required: 4 failed(removal)" is prose, not a `required: 4` field: a
        # label the sentence already numbered is not a key-value pair.
        if key and not re.search(r'\d\s+$', text[:match.start(1)]):
            claims.append((line_at(match.start(2)), match.start(2), match.end(2),
                           key, int(match.group(2))))
    # A suite tally is not a matrix count, even inside a paragraph about the matrix.
    claims = [claim for claim in claims
              if not (claim[3] == 'failed' and SUITE_PAIR.search(text[:claim[1]]))]
    # One number, one claim: "0 certified at another config" is not also `certified`.
    specific = {claim[1] for claim in claims if claim[3] != 'certified'}
    return [claim for claim in claims
            if not (claim[3] == 'certified' and claim[1] in specific)]


def _scan_counts(path: Path, counts: dict, context_required: bool = False) -> list[dict]:
    findings = []
    lines = path.read_text(encoding='utf-8').splitlines()
    seen = set()
    for block in _blocks(lines):
        block_text = ' '.join(text for _number, text in block).lower()
        for line, _start, _end, key, quoted in _block_claims(block):
            if context_required and not any(word in block_text for word in MATRIX_CONTEXT):
                continue
            # A blockquote is somebody else's sentence, and a command is not a claim: a
            # rival's marketing quoted in our docs must not become our count.
            if QUOTED_LINE.search(lines[line - 1]):
                continue
            if not isinstance(quoted, int):
                # 'half the required' cannot be compared with a counter, and that is the
                # point: a derived count is a claim no reader can check.
                if (line, key) not in seen:
                    seen.add((line, key))
                    findings.append({
                        'path': path.relative_to(ROOT).as_posix(), 'line': line, 'key': key,
                        'quoted': quoted, 'derived': True,
                        'text': lines[line - 1].strip()[:220]})
                continue
            actual = counts.get(key)
            if actual is None:
                # A status the matrix has no counter for is named, not skipped: a
                # vocabulary that grows silently is how one status folds into another.
                if key.startswith('failed(') and (line, key) not in seen:
                    seen.add((line, key))
                    findings.append({
                        'path': path.relative_to(ROOT).as_posix(), 'line': line, 'key': key,
                        'quoted': quoted, 'unknown_status': True,
                        'text': lines[line - 1].strip()[:220]})
                continue
            if quoted == actual or (line, key) in seen:
                continue
            seen.add((line, key))
            findings.append({
                'path': path.relative_to(ROOT).as_posix(), 'line': line, 'key': key,
                'quoted': quoted, 'actual': actual,
                'text': lines[line - 1].strip()[:220]})
    return findings


def matrix_count_drift() -> list[dict]:
    """Every restated matrix count in the tree, compared with verification/releases/matrix.json."""
    if not MATRIX.is_file():
        return [{'path': 'verification/releases/matrix.json', 'status': 'missing',
                 'detail': 'the matrix the docs restate does not exist, so no count can be checked'}]
    counts = matrix_counts()
    findings = []
    registered = set()
    for name in MATRIX_COUNT_DOCS:
        path = ROOT / name
        registered.add(path.resolve())
        if path.is_file():
            findings.extend(_scan_counts(path, counts))
    exempt = {path.resolve() for path in registered}
    exempt |= {(ROOT / entry['path']).resolve() for entry in GENERATED}
    exempt.add(DOC.resolve())
    # The surface is every markdown page a reader can land on, not one directory and one
    # level: p0's finding was that runbook/*.md, README.md, PUBLISH.md and anything below
    # docs/ one level down were scanned by nobody. A count stated there is still a claim.
    surface = list((ROOT / 'docs').glob('*.md'))
    surface += [path for path in (ROOT / 'docs').rglob('*.md')
                if path.parent != (ROOT / 'docs') and RELEASES not in path.parents]
    surface += [ROOT / 'README.md', ROOT / 'PUBLISH.md']
    surface += sorted((ROOT / 'runbook').glob('*.md')) if (ROOT / 'runbook').is_dir() else []
    for path in surface:
        if not path.is_file() or path.resolve() in exempt:
            continue
        for item in _scan_counts(path, counts, context_required=True):
            findings.append({**item, 'unregistered': True})
    # Release records: docs/releases/<tag>/** is a claim about <tag>, so it is read
    # against the matrix at that tag and not against the working tree.
    if RELEASES.is_dir():
        for path in sorted(RELEASES.glob('*/*.md')):
            tag = path.relative_to(RELEASES).parts[0]
            reference = tag_counts(tag)
            if reference is None:
                if not _tag_exists(tag):
                    # A directory for a version nobody has tagged yet is a DRAFT, not a
                    # release record: it is a claim about the tree it would be cut from, so
                    # that is what it is checked against, and it becomes tag-scoped the
                    # moment the tag exists. Failing it as unresolvable would make the
                    # version bump itself a red gate.
                    # A draft is not one of the declared matrix-restating docs, so it is
                    # held to the context rule the unregistered surface uses: `the other 17
                    # routes are unmeasured` is a claim about routes, `the release matrix
                    # reads 0 certified` is a claim about the matrix.
                    findings.extend({**item, 'tag': tag, 'draft': True}
                                    for item in _scan_counts(path, counts, context_required=True))
                    continue
                findings.append({
                    'path': path.relative_to(ROOT).as_posix(), 'status': 'unresolvable',
                    'tag': tag,
                    'detail': f'no tag {tag!r} carries verification/releases/matrix.json, '
                              'and a release record can only be checked against its own tag'})
                continue
            findings.extend({**item, 'tag': tag} for item in _scan_counts(path, reference))
    return findings


def _hint(argv) -> str:
    """The command a reader can paste: same operands, portable interpreter form."""
    argv = list(argv)
    prefix = ''
    if argv and argv[0] == sys.executable:
        argv = argv[1:]
        prefix = 'python3 '
        if argv[:2] == ['-m', 'jdewitt']:
            argv = argv[2:]
            prefix = 'uv run jdewitt '
    return prefix + shlex.join(argv)


def generated_drift() -> list[dict]:
    """Re-render every registered generated file and diff it against the clone."""
    findings = []
    for entry in GENERATED:
        target = ROOT / entry['path']
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'rendered'
            argv = [part.replace('{out}', str(out)) for part in entry['command']]
            completed = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
            if completed.returncode != 0:
                findings.append({'path': entry['path'], 'status': 'render-failed', 'why': entry['why'],
                                 'detail': (completed.stderr or completed.stdout).strip()[-300:]})
                continue
            if not out.is_file():
                findings.append({'path': entry['path'], 'status': 'no-output', 'why': entry['why'],
                                 'detail': 'the generator wrote nothing to the temp path'})
                continue
            rendered = _portable(out.read_text(encoding='utf-8'))
        current = target.read_text(encoding='utf-8') if target.is_file() else ''
        if rendered == current:
            continue
        committed_lines, rendered_lines = current.splitlines(), rendered.splitlines()
        line = next((number for number, (left, right)
                     in enumerate(zip(committed_lines, rendered_lines), 1) if left != right),
                    min(len(committed_lines), len(rendered_lines)) + 1)
        findings.append({
            'path': entry['path'], 'status': 'stale', 'why': entry['why'], 'line': line,
            'committed': committed_lines[line - 1] if line <= len(committed_lines) else '',
            'rendered': rendered_lines[line - 1] if line <= len(rendered_lines) else '',
            'command': _hint([part.replace('{out}', entry['path'])
                              for part in entry['command']])})
    return findings


def _git_tracked() -> set[str]:
    """Committed bytes only: an untracked wave is not evidence."""
    raw = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-z'],
                         capture_output=True, check=True).stdout
    return {name for name in raw.decode().split('\0') if name}


def _artifact_problem(path: Path, tracked: set[str]) -> str | None:
    """Return a problem string if path is not committed in-clone evidence."""
    try:
        rel = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return 'outside-checkout'
    if not path.is_file():
        return 'missing'
    if rel not in tracked:
        return 'untracked'
    return None

# A number in section IV is one of these shapes. Plain integers in prose
# ('241 authored rows', 'scale 1.0', 'blk.9-35') are configuration, not a
# measured value, and stay out of the map on purpose.
FRACTION = re.compile(r'(?<![\d/])(\d+)/(\d+)(?![\d/])')
ARROW = re.compile(r'(\d+)\s*(?:→|->)\s*(\d+)')
PVALUE = re.compile(r'\bp\s*(<=|<|=)?\s*(\d+(?:\.\d+)?(?:[eE]-?\d+)?)')
DELIVERY = re.compile(r'(\d+)\s+delivered for ours,\s*(\d+)\s+for theirs,\s*out of\s*(\d+)')
DISCORDANT = re.compile(r'\b(zero|0)\s+discordant\b')
OF_PAIR = re.compile(r'(\d+)\s+of\s+(\d+)')
CHARS = re.compile(r'(\d+)\s+characters?\b')
POSSESSIVE = re.compile(r"(?:base|build)'s\s+(\d+)(?![\d/])")
MATHS = re.compile(r'(\d+)\s+maths\b')

WORD_NUMBERS = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
                'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}


def readme_section_iv() -> list[tuple[int, str]]:
    lines = README.read_text(encoding='utf-8').splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('## IV.')), None)
    if start is None:
        raise SystemExit('docs/EVIDENCE-CLAIMS.md has no "## IV." section')
    end = next((i for i, line in enumerate(lines[start + 1:], start + 1)
                if line.startswith('## ')), len(lines))
    return [(i + 1, lines[i]) for i in range(start, end)]


def extract(section: list[tuple[int, str]]) -> list[dict]:
    """Every claim-bearing number in section IV, with the literal text around it."""
    out = []
    for lineno, line in section:
        delivery_spans = []
        for match in DELIVERY.finditer(line):
            ours, theirs, rows = match.groups()
            out.append({'line': lineno, 'text': f'{ours} delivered for ours',
                        'value': f'{ours}/{rows}', 'kind': 'fraction'})
            out.append({'line': lineno, 'text': f'{theirs} for theirs',
                        'value': f'{theirs}/{rows}', 'kind': 'fraction'})
            delivery_spans.append(match.span())
        for match in ARROW.finditer(line):
            out.append({'line': lineno, 'text': match.group(0),
                        'value': f'{match.group(1)}→{match.group(2)}', 'kind': 'arrow'})
        for match in FRACTION.finditer(line):
            out.append({'line': lineno, 'text': match.group(0),
                        'value': match.group(0), 'kind': 'fraction'})
        for match in PVALUE.finditer(line):
            op = match.group(1) or '='
            out.append({'line': lineno, 'text': match.group(0),
                        'value': match.group(2), 'op': op, 'kind': 'p'})
        for match in DISCORDANT.finditer(line):
            word = match.group(1).lower()
            out.append({'line': lineno, 'text': match.group(0),
                        'value': str(WORD_NUMBERS.get(word, 0)), 'kind': 'scalar'})
        for match in OF_PAIR.finditer(line):
            if any(a <= match.start() < b for a, b in delivery_spans):
                continue
            out.append({'line': lineno, 'text': match.group(0),
                        'value': f'{match.group(1)}/{match.group(2)}', 'kind': 'fraction'})
        for match in CHARS.finditer(line):
            out.append({'line': lineno, 'text': match.group(0),
                        'value': match.group(1), 'kind': 'scalar'})
        for match in POSSESSIVE.finditer(line):
            out.append({'line': lineno, 'text': match.group(0),
                        'value': match.group(1), 'kind': 'scalar'})
        for match in MATHS.finditer(line):
            out.append({'line': lineno, 'text': match.group(0),
                        'value': match.group(1), 'kind': 'scalar'})
    # The same phrase is matched by more than one rule only when the rules
    # overlap by construction; keep the longest reading at each start offset.
    unique, seen = [], set()
    for token in sorted(out, key=lambda t: (t['line'], -len(t['text']))):
        key = (token['line'], token['text'], token['value'])
        if key in seen:
            continue
        seen.add(key)
        unique.append(token)
    return unique


def pointer(doc, ptr: str):
    if ptr in ('', '/'):
        return doc
    for part in ptr.lstrip('/').split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        doc = doc[int(part)] if isinstance(doc, list) else doc[part]
    return doc


def _field(row: dict, dotted: str):
    value = row
    for part in dotted.split('.'):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _coerce(raw: str):
    low = raw.lower()
    if low in ('true', 'false'):
        return low == 'true'
    if low in ('null', 'none'):
        return None
    try:
        return int(raw)
    except ValueError:
        try:
            return float(raw)
        except ValueError:
            return raw


def recompute(entry: dict, tracked: set[str] | None = None) -> tuple[str, str]:
    """Return (artifact_value_as_prose, absolute_source) for one map number."""
    source = entry.get('source')
    locator = entry.get('locator') or ''
    if locator == 'void':
        return 'void', ''
    if not source:
        raise ValueError('no source and not void')
    src = ROOT / source
    problem = _artifact_problem(src, tracked) if tracked is not None else (None if src.is_file() else 'missing')
    if problem is not None:
        raise FileNotFoundError(f'{source} ({problem})')

    if locator.startswith('json:'):
        doc = json.loads(src.read_text())
        parts = locator[5:].split('|')
        values = [pointer(doc, part) for part in parts]
        if len(values) == 1:
            return str(values[0]), source
        return f'{values[0]}/{values[1]}', source

    if locator.startswith('jsonl:'):
        spec = locator[6:].split('|', 1)[0]
        field, raw = spec.split('=', 1)
        wanted = _coerce(raw)
        rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
        matched = sum(1 for row in rows if _field(row, field) == wanted)
        return f'{matched}/{len(rows)}', source

    if locator in ('wide', 'shipped'):
        from screen_agreement import grades
        graded = grades(src.parent)
        rows = len(graded)
        removed = sum(1 for a, b in graded.values() if not (b if locator == 'wide' else a))
        return f'{removed}/{rows}', source

    if locator.startswith('mcnemar:'):
        from paired_screen_test import exact_mcnemar
        from screen_agreement import grades
        _, inventory, rest = locator.split(':', 2)
        other_dir, field = rest.split('|', 1)
        wide = inventory == 'wide'
        mine = grades(src.parent)
        theirs = grades(ROOT / other_dir)
        result = exact_mcnemar({i: r[1] if wide else r[0] for i, r in mine.items()},
                               {i: r[1] if wide else r[0] for i, r in theirs.items()})
        if field == 'p':
            return repr(result['exact_mcnemar_p_two_sided']), source
        return str(result[field]), source

    if locator.startswith('paired:'):
        from capability_format_audit import audit, paired
        parts = locator.split('|')
        base_dir = parts[0].split(':', 1)[1]
        kind, field = parts[1], parts[2]
        before = audit('base', (ROOT / base_dir) / 'predictions.jsonl', SUITE)
        after = audit('edit', src, SUITE)
        result = paired(before, after, kind)
        if field == 'p':
            return repr(result['strict']['paired_sign_flip_p_two_sided']), source
        if field == 'before_after':
            strict = result['strict']
            return f"{strict['before_pass']}→{strict['after_pass']}", source
        if field == 'lost':
            strict = result['strict']
            return str(strict['before_pass'] - strict['after_pass']), source
        return str(result['length'][field]), source

    if locator.startswith('audit|'):
        from capability_format_audit import audit
        _, kind, field = locator.split('|')
        audited = audit('x', src, SUITE)
        if field in ('median', 'median_chars'):
            return str(audited[kind]['length']['median_chars']), source
        return str(audited[kind][field]), source

    raise ValueError(f'unknown locator {locator!r}')


def values_match(prose: dict, artifact: str) -> bool:
    value, kind = prose['value'], prose['kind']
    if kind == 'fraction':
        match = re.fullmatch(r'(\d+)/(\d+)', artifact.strip())
        if not match:
            return False
        want = re.fullmatch(r'(\d+)/(\d+)', value)
        return bool(want) and (int(match.group(1)), int(match.group(2))) == (int(want.group(1)), int(want.group(2)))
    if kind == 'arrow':
        match = re.fullmatch(r'(\d+)→(\d+)', artifact.strip().replace('->', '→'))
        if not match:
            return False
        want = re.fullmatch(r'(\d+)→(\d+)', value)
        return bool(want) and (int(match.group(1)), int(match.group(2))) == (int(want.group(1)), int(want.group(2)))
    # scalar or p: compare at the precision the prose quotes.
    try:
        got = float(artifact)
    except ValueError:
        return False
    if prose.get('op') == '<':
        return got < float(value)
    if '.' in value or 'e' in value.lower():
        decimals = len(value.split('.')[1]) if '.' in value else 0
        return round(got, decimals) == float(value)
    return int(round(got)) == int(float(value))


def prose_display(token: dict) -> str:
    if token['kind'] == 'p':
        return f"p {token.get('op', '=')} {token['value']}"
    return token['value']


def artifact_display(token: dict, artifact: str) -> str:
    if token['kind'] == 'p':
        return f"p {token.get('op', '=')} {artifact}"
    return artifact


def render_table(doc: dict) -> str:
    claims = doc['claims']
    lines = ['# Evidence map', '', doc['purpose'], '']
    lines.append('| status | claim | artifacts named | command |')
    lines.append('|' + '-' * 104 + '|')
    for claim in claims:
        arts = ', '.join(f'`{a}`' for a in claim['artifacts']) or '*(none)*'
        cmd = claim.get('commands', [''])[0]
        cmd = f'`{cmd}`' if cmd else ''
        lines.append(f"| {claim['status']} | {claim['claim']} | {arts} | {cmd} |")
        if claim.get('notes'):
            lines.append(f"| | ↳ {claim['notes']} | | |")
    lines.append(f"\n{len(claims)} claims: "
                 f"{sum(1 for c in claims if c['status'] == 'in-clone')} in-clone, "
                 f"{sum(1 for c in claims if c['status'] == 'pre-2026-11-17-scoring-fix')} pre-fix, "
                 f"{sum(1 for c in claims if c['status'] == 'no-artifact-in-clone')} with no artifact.")
    return '\n'.join(lines)


def _doc_footer() -> str:
    if not DOC.is_file():
        return ''
    text = DOC.read_text(encoding='utf-8')
    marker = '\n' + DOC_FOOTER_MARKER
    if marker in text:
        return text[text.index(marker):]
    return ''


def render_doc(doc: dict) -> str:
    footer = _doc_footer()
    return render_table(doc) + (footer if footer else '\n')


def _summary_line(claims: int, checked: int, mismatches: list, doc_lag, generated: list,
                  counts: list) -> str:
    """One machine-readable line, printed LAST so `tail -1` cannot hide a finding count.

    p0 read `tail -3` of this check, saw one complaint and concluded it was the only one.
    A gate whose output has to be read in full, and is habitually tailed, gets misread;
    so the count of findings arrives in a form that survives a tail.
    """
    def kind(item: dict) -> str:
        if item.get('status') == 'missing':
            return 'matrix-count-uncheckable'
        if item.get('status') == 'unresolvable':
            return 'matrix-count-unresolvable'
        if item.get('unknown_status'):
            return 'matrix-count-unknown-status'
        if item.get('unregistered'):
            return 'matrix-count-unregistered'
        if item.get('derived'):
            return 'matrix-count-derived'
        if item.get('draft'):
            return 'matrix-count-draft-stale'
        return 'matrix-count-stale'

    tally = {'readme-mismatch': len(mismatches),
             'doc-lag': 0 if doc_lag is None else 1,
             'generated-doc-stale': sum(1 for item in generated
                                        if item.get('status') == 'stale'),
             'generated-doc-unchecked': sum(1 for item in generated
                                            if item.get('status') != 'stale'),
             'broken-status': 0}
    for item in counts:
        tally[kind(item)] = tally.get(kind(item), 0) + 1
    # `broken-status` is counted by the caller's own list; it is one of the mismatches.
    total = sum(tally.values())
    parts = ', '.join(f'{value} {name}' for name, value in tally.items() if value)
    return (f'findings: {total} ({parts or "none"}) claims={claims} numbers_checked={checked} '
            f'rc={1 if total else 0}')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check', action='store_true',
                    help='fail if an artifact is missing/untracked, a README number is unbound, a value differs, or docs/EVIDENCE-MAP.md lags')
    ap.add_argument('--json', action='store_true', help='print the verdict as JSON')
    ap.add_argument('--write', action='store_true', help='write the regenerated docs/EVIDENCE-MAP.md table')
    args = ap.parse_args(argv)

    if not MAP.is_file():
        raise SystemExit(f'{MAP} does not exist')
    doc = json.loads(MAP.read_text())
    claims = doc['claims']
    tracked = _git_tracked()

    missing, broken_status = [], []
    for claim in claims:
        for artifact in claim['artifacts']:
            problem = _artifact_problem(ROOT / artifact, tracked)
            if problem is not None:
                missing.append((claim['status'], claim['claim'], artifact, problem))
        if claim['status'] not in ALLOWED_STATUS:
            broken_status.append((claim['claim'], claim['status']))

    section = readme_section_iv()
    tokens = extract(section)
    mismatches = []
    checked = 0

    entries = [(claim, number) for claim in claims for number in claim.get('numbers', [])]
    used = set()
    unmapped = {}

    for token in tokens:
        line_text = dict(section)[token['line']]
        candidates = [(i, claim, number) for i, (claim, number) in enumerate(entries)
                      if number['text'] in line_text and token['text'] in number['text']]
        if not candidates:
            mismatches.append({'kind': 'unmapped', 'line': token['line'], 'text': token['text'],
                               'prose_value': prose_display(token), 'artifact_value': '-',
                               'source': '-', 'command': ''})
            unmapped[len(mismatches) - 1] = token
            continue
        if len(candidates) > 1:
            mismatches.append({'kind': 'ambiguous', 'line': token['line'], 'text': token['text'],
                               'prose_value': prose_display(token),
                               'artifact_value': '-', 'source': ', '.join(n['text'] for _, _, n in candidates),
                               'command': ''})
            continue
        index, claim, number = candidates[0]
        used.add(index)
        if number.get('void'):
            if claim['status'] == 'in-clone':
                mismatches.append({'kind': 'void-in-clone', 'line': token['line'], 'text': number['text'],
                                   'prose_value': prose_display(token), 'artifact_value': 'void',
                                   'source': number.get('source', ''), 'command': number.get('command', '')})
                continue
            checked += 1
            continue
        try:
            artifact, source = recompute(number, tracked)
        except (FileNotFoundError, KeyError, IndexError, ValueError, TypeError) as error:
            mismatches.append({'kind': 'source-error', 'line': token['line'], 'text': number['text'],
                               'prose_value': prose_display(token), 'artifact_value': f'error: {error}',
                               'source': number.get('source', ''), 'command': number.get('command', '')})
            continue
        if not values_match(token, artifact):
            mismatches.append({'kind': 'value', 'line': token['line'], 'text': number['text'],
                               'prose_value': prose_display(token),
                               'artifact_value': artifact_display(token, artifact),
                               'source': source, 'command': number.get('command', '')})
            continue
        checked += 1

    for index, (claim, number) in enumerate(entries):
        if index in used:
            continue
        if any(number['text'] in line for _, line in section):
            mismatches.append({'kind': 'unexercised', 'line': '-', 'text': number['text'],
                               'prose_value': number.get('value', '?'), 'artifact_value': '-',
                               'source': number.get('source', ''), 'command': number.get('command', '')})
            continue
        paired = None
        for mismatch_index, token in unmapped.items():
            line_text = dict(section)[token['line']]
            swapped = number['text'].replace(str(number.get('value', '')), token['value'], 1)
            if swapped != number['text'] and swapped in line_text:
                paired = (mismatch_index, token)
                break
        if paired is not None:
            mismatch_index, token = paired
            try:
                artifact, source = recompute(number, tracked)
            except (FileNotFoundError, KeyError, IndexError, ValueError, TypeError):
                artifact, source = '-', number.get('source', '')
            mismatches[mismatch_index] = {
                'kind': 'value', 'line': token['line'], 'text': number['text'],
                'prose_value': prose_display(token),
                'artifact_value': artifact_display(token, artifact),
                'source': source, 'command': number.get('command', '')}
            del unmapped[mismatch_index]
            used.add(index)
            continue
        mismatches.append({'kind': 'stale', 'line': '-', 'text': number['text'],
                           'prose_value': number.get('value', '?'), 'artifact_value': '-',
                           'source': number.get('source', ''), 'command': number.get('command', '')})

    mismatches.extend({'kind': f'{problem}-artifact', 'line': '-', 'text': artifact,
                       'prose_value': '-', 'artifact_value': problem,
                       'source': artifact, 'command': ''}
                      for _status, _claim, artifact, problem in missing)
    mismatches.extend({'kind': 'bad-status', 'line': '-', 'text': status,
                       'prose_value': '-', 'artifact_value': '-', 'source': claim,
                       'command': ''}
                      for claim, status in broken_status)

    table = render_table(doc)
    rendered_doc = render_doc(doc)
    doc_lag = None
    if DOC.is_file():
        current = DOC.read_text(encoding='utf-8')
        if current != rendered_doc:
            doc_lag = f'{DOC.relative_to(ROOT)} differs from regenerated evidence map'
    else:
        doc_lag = f'{DOC.relative_to(ROOT)} is missing'

    # Generated docs are checked wherever a verdict is asked for: `--check` owns the
    # exit code, `--json` carries the same finding so an agent sees it too.
    generated = generated_drift() if (args.check or args.json) else []
    counts = matrix_count_drift() if (args.check or args.json) else []
    ok = not mismatches and (doc_lag is None or not args.check) and not generated and not counts
    command = 'python scripts/evidence_map.py --json'
    if not ok:
        command = next((m['command'] for m in mismatches if m['command']),
                       # A generated-doc entry that could not be re-rendered at all carries
                       # no command, and indexing it crashed the whole check on a tree where
                       # one generator is unavailable. A gate that dies instead of reporting
                       # is worse than a finding.
                       next((item['command'] for item in generated if item.get('command')),
                            'python scripts/evidence_map.py --check'))

    if args.json:
        out = {'ok': ok and doc_lag is None, 'claims': len(claims), 'numbers_checked': checked,
               'mismatches': mismatches, 'doc_lag': doc_lag, 'generated': generated,
               'matrix_counts': counts, 'next_command': command}
        print(json.dumps(out, indent=2))
        return 0 if out['ok'] else 1

    print(table)
    print(f"{len(tokens)} numbers in README section IV, {len(entries)} in the map, {checked} checked.")

    if args.write:
        DOC.write_text(rendered_doc, encoding='utf-8')
        print(f'\nWROTE: {DOC.relative_to(ROOT)}')

    if args.check:
        if broken_status:
            for claim, status in broken_status:
                print(f'STATUS NOT IN THE ALLOWED SET [{status}]: {claim}')
        if missing:
            for status, claim, artifact, problem in missing:
                print(f'{problem.upper()} [{status}]: {artifact}  ← {claim}')
        if mismatches:
            print('\nline | text | prose_value | artifact_value | source')
            for item in mismatches:
                print(f"{item['line']} | {item['text']} | {item['prose_value']} | "
                      f"{item['artifact_value']} | {item['source']}")
            print(f"\n{len(mismatches)} mismatch(es); {checked}/{len(tokens)} numbers checked. "
                  f"next: {command}")
        if doc_lag is not None:
            print(f'DOC LAG: {doc_lag}')
            print('next: python scripts/evidence_map.py --write')
        if generated:
            for item in generated:
                if item['status'] == 'stale':
                    print(f"\nGENERATED DOC STALE: {item['path']}")
                    print(f"  why: this file is rendered by a generator, and what is committed is "
                          f"not what that generator emits ({item['why']})")
                    print(f"  line {item['line']} committed: {item['committed'][:180]}")
                    print(f"  line {item['line']} rendered:  {item['rendered'][:180]}")
                    print(f"  next: {item['command']}")
                else:
                    print(f"\nGENERATED DOC UNCHECKED [{item['status']}]: {item['path']}")
                    print(f"  {item['detail']}")
        if counts:
            for item in counts:
                if item.get('status') == 'missing':
                    print(f"\nMATRIX COUNT UNCHECKABLE: {item['path']}: {item['detail']}")
                    continue
                if item.get('status') == 'unresolvable':
                    print(f"\nMATRIX COUNT UNRESOLVABLE: {item['path']} (tag {item['tag']})")
                    print(f"  {item['detail']}")
                    print('  next: tag the release with the matrix it claims, or drop the '
                          'restatement')
                    continue
                if item.get('unknown_status'):
                    print(f"\nMATRIX COUNT UNKNOWN STATUS: {item['path']}:{item['line']} "
                          f"({item['key']} = {item['quoted']})")
                    print('  this doc states a status the matrix has no counter for, so the '
                          'number is unchecked')
                    print(f"  line: {item['text']}")
                    print('  next: add the status to FAILED_STATUS in scripts/evidence_map.py when '
                          'the matrix starts writing it')
                    continue
                where = f"{item['path']}:{item['line']}"
                if item.get('unregistered'):
                    print(f"\nMATRIX COUNT UNREGISTERED: {where} ({item['key']} = "
                          f"{item['quoted']})")
                    print('  this doc restates a release-matrix count but is not listed in '
                          'MATRIX_COUNT_DOCS, so the restatement is never checked')
                    print(f"  line: {item['text']}")
                    print('  next: add it to MATRIX_COUNT_DOCS in scripts/evidence_map.py, or drop '
                          'the restatement and point at docs/EVIDENCE-TABLE.md')
                    continue
                if item.get('draft'):
                    print(f"\nMATRIX COUNT DRAFT MISMATCH: {where} (draft {item['tag']})")
                    print(f"  {item['key']}: quoted {item['quoted']}, the working tree says "
                          f"{item['actual']}")
                    print(f"  line: {item['text']}")
                    print(f"  next: this directory names {item['tag']}, which is not tagged yet, so "
                          'the record is checked against the tree it would be cut from; correct '
                          'the number before the tag exists')
                    continue
                scope = f" (against tag {item['tag']})" if item.get('tag') else ''
                source = (f'verification/releases/matrix.json at tag {item["tag"]}'
                          if item.get('tag') else 'verification/releases/matrix.json')
                print(f"\nMATRIX COUNT STALE: {where}{scope}")
                print(f"  {item['key']}: quoted {item['quoted']}, {source} says {item['actual']}")
                print(f"  line: {item['text']}")
                if item.get('tag'):
                    print(f"  next: this record is wrong about its own tag {item['tag']}; correct "
                          'the number here, or amend the tag if the record shipped wrong')
                else:
                    print('  next: correct the number, or drop the restatement and point at '
                          'docs/EVIDENCE-TABLE.md, which is generated and re-rendered by this check')
        if mismatches or doc_lag is not None or generated or counts:
            print('\n' + _summary_line(len(claims), checked, mismatches, doc_lag, generated,
                                      counts))
            return 1
        print('\nAll artifacts named by the map are present and tracked; every README number '
              'recomputes; docs/EVIDENCE-MAP.md is in sync; every generated doc in the registry '
              f'({len(GENERATED)}) re-renders to the committed bytes; every matrix count restated '
              f'in the {len(MATRIX_COUNT_DOCS)} registered docs agrees with the matrix; every '
              'release record under docs/releases/ agrees with the matrix at its own tag.')
        print(_summary_line(len(claims), checked, mismatches, doc_lag, generated, counts))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
