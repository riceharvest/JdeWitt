#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Diff what the job handlers READ against what the live parser DECLARES.

`jdewitt generate`, `score` and `status` broke because two builders existed: the
live parser in ``jdewitt/arguments.py`` and a dead duplicate in
``jdewitt/job_cli.py``. Reading `--help` cannot catch that -- a handler can read
a field the parser never declares, and argparse will not object until the
command runs. This walks the real ``build_parser()`` tree, walks the handler
bodies with ``ast``, and prints the two sets and their difference:

* a field a handler reads but the parser does not declare is parser drift and
  an ``AttributeError`` at runtime;
* a field the parser declares but no handler reads is dead help text -- an
  agent may pass it and nothing happens;
* a *store* (``args.x = ...``) is a handler-invented field, not a parser output,
  and is listed separately instead of being mistaken for one.

Exit 0 when both differences are empty. Usage: ``python3 scripts/job_parser_diff.py``.
"""
import argparse
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from jdewitt.cli import build_parser  # noqa: E402

COMMANDS = ('generate', 'score', 'status')
HANDLERS = {'generate_job': 'generate', 'score_job': 'score', 'status_job': 'status'}
# score_job delegates the judge path to this helper and passes `args` through it.
HELPERS = {'calibrate_cached': 'score_job'}


def declared_fields():
    """dest -> None for every option the live parser declares per job command."""
    parser = build_parser()
    subparsers = next(action for action in parser._actions
                      if isinstance(action, argparse._SubParsersAction))
    out = {}
    for command in COMMANDS:
        out[command] = {action.dest for action in subparsers.choices[command]._actions
                        if action.dest != 'help'}
    return out


def handler_fields():
    """What each handler reads off the namespace, and what it writes onto it."""
    tree = ast.parse((REPO / 'jdewitt' / 'job_cli.py').read_text(encoding='utf-8'))
    reads = {handler: set() for handler in HANDLERS}
    written = set()
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        owner = (function.name if function.name in HANDLERS
                 else HELPERS.get(function.name))
        for node in ast.walk(function):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == 'args'):
                if isinstance(node.ctx, ast.Load) and owner is not None:
                    reads[owner].add(node.attr)
                elif isinstance(node.ctx, ast.Store):
                    written.add(node.attr)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == 'getattr' and node.args
                    and isinstance(node.args[0], ast.Name) and node.args[0].id == 'args'
                    and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
                    and owner is not None):
                reads[owner].add(node.args[1].value)
    return reads, written


def getattr_fallbacks():
    """`getattr(args, 'x', default)` on the handlers: legal only for optional fields."""
    tree = ast.parse((REPO / 'jdewitt' / 'job_cli.py').read_text(encoding='utf-8'))
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == 'getattr' and node.args
                and isinstance(node.args[0], ast.Name) and node.args[0].id == 'args'):
            name = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else '?'
            out.append(name)
    return sorted(out)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    declared = declared_fields()
    reads, written = handler_fields()
    problems = []
    print('live parser: jdewitt/arguments.py add_arguments(), wired in jdewitt/cli.py build_parser()')
    for handler, command in HANDLERS.items():
        drift = sorted(reads[handler] - declared[command])
        print(f'  {handler:12s} reads {len(reads[handler]):2d} fields off `{command}`; '
              f'read but not declared: {drift or "none"}')
        problems += [f'{handler} reads --{field.replace("_", "-")} which `{command}` does not declare'
                     for field in drift]
    for command in COMMANDS:
        unread = sorted(declared[command] - set().union(*reads.values()))
        print(f'  `{command}` declares {len(declared[command]):2d} fields; '
              f'declared but never read: {unread or "none"}')
        problems += [f'`{command}` declares --{field.replace("_", "-")} which no handler reads'
                     for field in unread]
    invented = sorted(written - set().union(*declared.values()))
    print(f'  handler-invented namespace fields (stored after parse, not parser outputs): '
          f'{invented or "none"}')
    print(f'  getattr(args, ...) in job_cli (optional fields only): {getattr_fallbacks() or "none"}')
    for problem in problems:
        print(f'drift: {problem}')
    print('RESULT:', 'FAIL' if problems else 'PASS')
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
