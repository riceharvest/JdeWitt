#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit `docs/CPU-QUEUE.md` as what it is: a dated narrative queue, not a gate.

That file is a work queue, and a queue is history: items land, baselines move on, and a
restated count rots the moment the gate under it changes. So its *numbers* are gated by
the commands it points at, not by this script. What this script does check is the part
that can be checked honestly:

  * every `scripts/<file>.py` it names still exists;
  * every `jdewitt <subcommand>` it names is a subcommand the live parser still
    accepts — "docs and CLI describing different tools" is the exact failure that file
    warns about;
  * the file still says, in its own words, that it is narrative and NOT a gate, and
    still carries the date its baseline was recorded. A declaration nobody can read is
    not a declaration, and one that can be silently deleted is not enforced.

Exit 0 iff every reference resolves and the declaration is present. One JSON on stdout.

Usage:
    python3 scripts/cpu_queue_audit.py            # verdict
    python3 scripts/cpu_queue_audit.py --json     # identical; kept for symmetry with
                                                  # the other audits
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs' / 'CPU-QUEUE.md'

SCRIPT_REF = re.compile(r'scripts/([a-z0-9_]+\.py)')
# A command reference, not the flags of another tool: `ruff check jdewitt scripts` names
# a directory, so a match preceded by "check " belongs to ruff and not to the CLI.
COMMAND_REF = re.compile(r'(?<!check )(?:uv run )?jdewitt ([a-z][a-z0-9]*(?:[- ][a-z][a-z0-9]*)?)')
# The declaration this file must keep: it has to say both halves in plain words.
NARRATIVE_PHRASES = ('not a gate', 'narrative')
SNAPSHOT = re.compile(r'\b(20\d\d-\d\d-\d\d)\b')


def subcommands():
    """Every top-level subcommand and its nested ones, from the live parser."""
    sys.path.insert(0, str(ROOT))
    from jdewitt.cli import build_parser
    parser = build_parser()
    found = set()
    for action in parser._actions:
        if not hasattr(action, 'choices') or not isinstance(action.choices, dict):
            continue
        for name, child in action.choices.items():
            found.add(name)
            for nested in child._actions:
                if hasattr(nested, 'choices') and isinstance(nested.choices, dict):
                    for sub in nested.choices:
                        found.add(f'{name} {sub}')
                        found.add(sub)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--file', type=Path, default=DOC,
                        help='the queue to audit (default: docs/CPU-QUEUE.md); a copy can be '
                             'audited to falsify the checks')
    args = parser.parse_args()
    document = args.file if args.file.is_absolute() else ROOT / args.file
    if not document.is_file():
        print(json.dumps({'ok': False, 'problems': [f'{document} is missing']}, indent=2))
        return 1
    text = document.read_text(encoding='utf-8')
    # A declaration wrapped across two lines is still a declaration: the phrase check
    # runs over whitespace-normalised text, not over raw lines.
    lowered = re.sub(r'\s+', ' ', text.casefold())
    known = subcommands()
    problems, scripts, commands = [], [], {}
    for name in sorted(set(SCRIPT_REF.findall(text))):
        present = (ROOT / 'scripts' / name).is_file()
        scripts.append({'script': name, 'present': present})
        if not present:
            problems.append(f'scripts/{name} is named but does not exist')
    for name in sorted(set(COMMAND_REF.findall(text))):
        token = name.strip()
        resolved = token in known or token.split()[0] in known
        commands[token] = resolved
        if not resolved:
            problems.append(f'jdewitt {token} is named but the parser does not accept it')
    declared = {phrase: phrase in lowered for phrase in NARRATIVE_PHRASES}
    if not all(declared.values()):
        problems.append('the file no longer declares itself narrative and not a gate; a '
                        'queue that reads like a gate is the drift this audit exists for')
    dates = sorted(set(SNAPSHOT.findall(text)))
    if not dates:
        problems.append('the baseline block carries no recorded date, so a reader cannot '
                        'tell a snapshot from a live claim')
    report = {
        'schema': 'jdewitt-cpu-queue-audit-v1',
        'file': str(document.relative_to(ROOT)) if document.is_relative_to(ROOT) else str(document),
        'narrative_declared': declared,
        'snapshot_dates': dates,
        'scripts_named': scripts,
        'commands_named': commands,
        'problems': problems,
        'ok': not problems,
        'note': ('this audit checks that the queue still says what it is and that every '
                 'reference it makes resolves. It does not and cannot check its counts: '
                 'those are owned by scripts/evidence_map.py and scripts/help_audit.py'),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
