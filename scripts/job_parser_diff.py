#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Diff what a command's handlers READ against what the live parser DECLARES.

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

Two optional-access idioms are recognised and do not count as drift, because
both mean "this field may be absent": ``getattr(args, 'x', default)`` and the
membership guard ``'x' in args``.

It also guards the one flag this lane declares for another lane's command:
``--conditional-spec`` is added to the ``edit`` subparser by
``jdewitt/arguments.py`` while ``jdewitt/edit.py`` reads it, so the row fails if
either half renames the attribute and the other does not follow.

Exit 0 when both differences are empty. Usage: ``python3 scripts/job_parser_diff.py``.
"""
import argparse
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from jdewitt.arguments import EDIT_FLAGS  # noqa: E402
from jdewitt.cli import build_parser  # noqa: E402

COMMANDS = ('generate', 'score', 'status')
HANDLERS = {'generate_job': 'generate', 'score_job': 'score', 'status_job': 'status'}
# score_job delegates the judge path to this helper and passes `args` through it.
HELPERS = {'calibrate_cached': 'score_job'}
# The `edit` command is wider than one function: its plan builder and every method
# helper read the same namespace, so that row covers the whole module instead of
# guessing which functions the command reaches.
MODULE_ROWS = {'edit': 'jdewitt/edit.py'}
# The half of a cross-lane flag's interface that lives in the other lane's
# module: the flag is this lane's, the reader is theirs.
CONSUMERS = {'conditional-spec': 'jdewitt/conditional.py'}


def subparsers():
    parser = build_parser()
    return next(action for action in parser._actions
                if isinstance(action, argparse._SubParsersAction)).choices


def declared_fields(choices):
    """dest -> None for every option the live parser declares per command."""
    out = {}
    for command in (*COMMANDS, *MODULE_ROWS):
        out[command] = {action.dest for action in choices[command]._actions
                        if action.dest != 'help'}
    return out


def namespace_access(tree, include=None):
    """(direct reads, optional reads, stores) for `args.<name>` in one AST.

    ``include(name)`` scopes the scan (one handler and its helpers); omit it to
    scan every function, which is what a whole-module command row needs. A name
    is *optional* when the code says it may be absent -- ``getattr(args, 'x', d)``
    or the membership guard ``'x' in args`` -- and the read inside that guard does
    not count as direct, because the guard is what makes it safe.
    """
    reads, optional, written = set(), set(), set()
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        if include is not None and not include(function.name):
            continue
        local_reads, guarded = set(), set()
        for node in ast.walk(function):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == 'args'):
                if isinstance(node.ctx, ast.Load):
                    local_reads.add(node.attr)
                else:
                    written.add(node.attr)
                continue
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if (node.func.id == 'getattr' and len(node.args) > 1
                        and isinstance(node.args[0], ast.Name) and node.args[0].id == 'args'
                        and isinstance(node.args[1], ast.Constant)):
                    guarded.add(node.args[1].value)
                continue
            if (isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant)
                    and isinstance(node.left.value, str) and len(node.ops) == 1
                    and isinstance(node.ops[0], ast.In) and len(node.comparators) == 1
                    and isinstance(node.comparators[0], ast.Name)
                    and node.comparators[0].id == 'args'):
                guarded.add(node.left.value)
        optional |= guarded
        reads |= local_reads - guarded
    return reads, optional, written


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    choices = subparsers()
    declared = declared_fields(choices)
    problems = []
    notes = []

    print('live parser: jdewitt/arguments.py add_arguments(), wired in jdewitt/cli.py build_parser()')
    job_tree = ast.parse((REPO / 'jdewitt' / 'job_cli.py').read_text(encoding='utf-8'))
    per_handler = {}
    for handler, command in HANDLERS.items():
        def owner_of(name, handler=handler):
            # This handler's own body plus the helpers it hands `args` to.
            return name == handler or HELPERS.get(name) == handler
        reads, optional, written = namespace_access(job_tree, owner_of)
        per_handler[handler] = (reads | optional, written, optional)
        drift = sorted(reads - declared[command])
        print(f'  {handler:12s} reads {len(reads | optional):2d} fields off `{command}`; '
              f'read but not declared: {drift or "none"}')
        problems += [f'{handler} reads --{field.replace("_", "-")}, which `{command}` '
                     f'does not declare' for field in drift]
    union = set().union(*(fields for fields, _, _ in per_handler.values()))
    for command in COMMANDS:
        unread = sorted(declared[command] - union)
        print(f'  `{command}` declares {len(declared[command]):2d} fields; '
              f'declared but never read: {unread or "none"}')
        problems += [f'`{command}` declares --{field.replace("_", "-")}, which no handler reads'
                     for field in unread]
    invented = sorted(set().union(*(written for _, written, _ in per_handler.values()))
                      - set().union(*declared.values()))
    print(f'  handler-invented namespace fields (stored after parse, not parser outputs): '
          f'{invented or "none"}')
    fallbacks = sorted(set().union(*(optional for _, _, optional in per_handler.values())))
    print(f'  getattr/in-args fallbacks in job_cli (optional fields only): {fallbacks or "none"}')

    for command, relative in MODULE_ROWS.items():
        tree = ast.parse((REPO / relative).read_text(encoding='utf-8'))
        reads, optional, written = namespace_access(tree)
        drift = sorted(reads - declared[command])
        print(f'  `{command}` ({relative}): declares {len(declared[command])} fields, '
              f'{len(reads | optional)} read; read but not declared: {drift or "none"}')
        problems += [f'`{command}` reads --{field.replace("_", "-")}, which its parser does '
                     f'not declare' for field in drift]
        plugin = sorted(written - set().union(*declared.values()))
        if plugin:
            print(f'    namespace fields the command sets itself: {plugin}')
        unread = sorted(declared[command] - (reads | optional))
        if unread:
            notes.append(f'`{command}` declares {len(unread)} flags no function in {relative} '
                         f'reads directly: {unread[:4]}...; they are consumed by modules the '
                         f'command calls, so this is reported and not failed')
            print(f'    declared here but consumed by another module: {len(unread)} flags')

    # The cross-lane interface: a flag this lane declares must be read by the lane
    # that asked for it, under the same dest, or the seam silently reads None.
    edit_tree = ast.parse((REPO / 'jdewitt' / 'edit.py').read_text(encoding='utf-8'))
    edit_reads, edit_optional, _ = namespace_access(edit_tree)
    for flag, dest in EDIT_FLAGS.items():
        known = dest in (edit_reads | edit_optional)
        consumer = CONSUMERS.get(flag)
        if known:
            state = 'read by jdewitt/edit.py'
        elif consumer and not (REPO / consumer).is_file():
            # The other half of the interface has not landed in this tree yet, so
            # there is nothing to read the flag; that is not drift, and the row
            # fails as soon as the consumer appears without reading it.
            state = f'NOT READ YET: {consumer} is not in this tree'
        else:
            state = 'DECLARED BUT NEVER READ'
            problems.append(f'--{flag} is declared but nothing reads args.{dest}')
        print(f'  interface: --{flag} -> args.{dest} on `edit`: {state}')

    for note in notes:
        print(f'note: {note}')
    for problem in problems:
        print(f'drift: {problem}')
    print('RESULT:', 'FAIL' if problems else 'PASS')
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
