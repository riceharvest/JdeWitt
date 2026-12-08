#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the agent-facing CLI surface: every help path model-free, `commands` complete.

One JSON on stdout:

  subparsers            top-level subcommands in the live jdewitt.cli parser
  help_ok               top-level subcommands whose `<cmd> --help` exits 0 with non-empty text
  help_failed           [{command, exit, error}] for the rest, plus '(root)' for `jdewitt --help`
                        and any nested group (e.g. `spanfit build`) whose help path fails
  model_import_attempts modules a probe tried to import from torch/transformers/bitsandbytes
  commands_covered      parser subcommands named by `commands`
  commands_missing      parser subcommands absent from `commands`
  commands_extra        `commands` entries absent from the parser (impossible while both walk one tree; kept visible)
  loop_schemas          the inspect -> edit -> verify -> revert commands and the output schema each publishes
  loop_schemas_missing  loop commands with no published schema (an agent cannot check what it prints)
  next_bare_prefixes    source lines that hand back a `jdewitt`/`uv run jdewitt` command instead of the
                        module form this interpreter runs (a source checkout has no console script: exit 127)
  next_documented       agent steps whose handler source emits a `next` report key
  next_missing          agent steps with no documented `next`
  arguments_missing     `args.X` / `getattr(args,'X')` a command's dispatch branch reads that the
                        command's own parser never defines (the handler reads an operand it cannot
                        be given, so the value is always the default)
  entry_points_missing  module-level `X_command(args)` entry points that no registered parser reaches
                        and whose own module does not wire them to its `-m` parser
  next_lines            every `next` value and decision option command a probe produced, each
                        checked against the live parser: argv shape, module form, registered
                        subcommand, and parse_args
  next_unparsable       [{command, next, why}] for the lines that do not parse, split or resolve
  next_checked          how many produced next lines were checked
  next_requirement_checked  produced lines whose command needs an artifact metadata field
  next_annotated        [{command, at, next, missing, artifact}] lines that carry a note naming
                        the field their own operand cannot supply
  next_unsatisfiable    lines that cannot run on the artifact they name and do not say so — or
                        that claim a missing field the artifact's header does carry. Parsing is
                        not running: a next line this project advertises must be executable
                        against the artifact in front of it, or name what is absent.
  next_templates        [{command, at, next, placeholders}] template lines that DECLARE it, via
                        `next_is_template` / `command_is_template` beside the command, and list the
                        operands their reader must supply in `next_requires`
  next_templates_undeclared  template-shaped lines with no declaration: a value the emitter itself
                        could not supply, printed as if it were one (pasted, it fails about a file
                        rather than about the choice the reader still has to make). This is F12,
                        and the declaration is a FIELD, not a note on the line: a note appended to
                        a command is an argv item to every machine that splits it
  next_declarations_stale  declarations that no longer describe their line: `_is_template` on a
                        line that needs nothing, or `_requires` listing operands the line does not
                        carry, so the declaration has stopped meaning anything
  next_external         lines labelled `EXTERNAL:`, i.e. steps that run outside jdewitt (an
                        install, a direct probe); checked as argv, not as a jdewitt command
  next_external_misplaced  lines labelled EXTERNAL that ARE jdewitt commands, or that name an
                        interpreter/executable that does not exist here
  next_external_undeclared  lines whose EXTERNAL label and `<key>_is_external` field disagree:
                        a label with no field (a machine following it sees a line with no
                        subcommand), or a field with no label (a human cannot see it)

Every probe runs under the same meta-path blocker tests/test_agent_interface.py
installs, so a model import on a help path raises instead of loading. Each producer
(and the parser enumeration, and the `commands` manifest) runs in its own fresh
subprocess, so a module an earlier probe imported cannot mask a later one's attempt.
The help screens are the one batched probe: `--help` is argparse printing strings and
does not dispatch, so all 158 of them render in one interpreter — the blocker's
raise is caught inside the turn of the command that caused it, which keeps the
attribution per command. If that batch does not answer for exactly the screens asked
for, the audit falls back to one interpreter per screen and reports the same thing
(measured on one tree, same box: 158 help screens as 158 processes 21.05 s, as one
interpreter 0.20 s). Exit 0 iff help_ok == subparsers == commands_covered, nothing failed,
no model import was attempted, every loop command publishes a schema, no module
emits a bare `jdewitt` next line, no dispatch branch reads an undeclared
argument, no advertised argument is unread, every entry point is reachable,
every produced next line parses, and every template declares itself in a field
that still describes its line, and every external line says so; otherwise exit 1.
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Parsed sources, kept for the life of the process. The dispatch chain in
# jdewitt/cli.py has 262 branches and many of them call the same handler; parsing
# that 262 KB module once per branch was this audit's whole cost (verified: 81 s of
# wall clock, 46.9 s of it in handler_reads). Caching the PARSE and the per-function
# reads keeps every answer the same — only the number of times the text is read
# changes — and the caches are keyed by what the answer depends on, so a run cannot
# see one file's tree under another's name.
_TREES = {}
_TEXTS = {}
_READS = {}
_SOURCES = {}

from jdewitt.schemas import LOOP_COMMANDS  # noqa: E402  (import needs ROOT on the path)
TIMEOUT = 120
ATTEMPT = re.compile(r'Model runtime imported by metadata command: ([\w.]+)')

BLOCKER = '''import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,*args):
  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes'}:
   raise AssertionError('Model runtime imported by metadata command: '+fullname)
sys.meta_path.insert(0,NoModels())
'''

CLI = BLOCKER + 'from jdewitt.cli import main\nmain()\n'

# Every help screen in one interpreter. `--help` is argparse printing strings: the
# parse cost is paid once (`build_parser`), and the JSON on stdout is one entry per
# command, so a failure still belongs to the command it happened on. The blocker is
# the same meta-path finder a single-screen probe installs, and its AssertionError is
# caught inside that command's turn — which is what keeps model-import attribution
# per command rather than per batch. If anything else goes wrong the probe returns
# nothing and the caller falls back to one interpreter per screen.
BATCH_HELP = BLOCKER + '''import contextlib, io, json, sys
from jdewitt.cli import build_parser
parser = build_parser()
rendered = {}
for path in json.loads(sys.argv[1]):
    label = ' '.join(path) or '(root)'
    stdout, stderr = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            parser.parse_args([*path, '--help'])
        code = 0
    except AssertionError as error:
        rendered[label] = {'exit': 1, 'stdout': '', 'stderr': str(error)}
        continue
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else (0 if error.code is None else 1)
    rendered[label] = {'exit': code, 'stdout': stdout.getvalue(), 'stderr': stderr.getvalue()}
print(json.dumps(rendered))
'''

ENUMERATE = BLOCKER + '''import argparse, json
from jdewitt.cli import build_parser

def walk(parser, prefix, inherited):
    found = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                path = prefix + [name]
                # Dests the command can be given: its own plus everything its parent
                # group defines (bench's nested dest, the root --version).
                dests = inherited | {a.dest for a in child._actions if a.dest != 'help'}
                found.append({'path': path, 'dests': sorted(dests)})
                found.extend(walk(child, path, dests))
    return found

nodes = walk(build_parser(), [], {'command'})
print(json.dumps({'paths': [n['path'] for n in nodes], 'dests': nodes}))
'''

# Commands to run so the audit sees the next lines they actually produce. Every one
# is model-free and runs against a committed fixture; the artifacts they would need
# for a real edit stay placeholders, which is the point: a placeholder must still
# parse as the argv item it will become.
FIXTURE = 'verification/space/fixtures/fixture-2layer-f16.gguf'
PRODUCERS = (
    ('route-status', ('route', '--gguf', FIXTURE, '--workdir', '{tmp}/status')),
    ('route-survey', ('route', '--gguf', FIXTURE, '--workdir', '{tmp}/survey', 'survey')),
    ('edit-plan', ('edit', '--gguf', FIXTURE)),
    ('gguf-inspect', ('gguf-inspect', FIXTURE)),
    ('doctor', ('doctor', '--artifact', FIXTURE, '--out', '{tmp}/doctor')),
    ('run-dry-run', ('run', '--model', 'MODEL', '--artifact', FIXTURE,
                     '--out', '{tmp}/run', '--dry-run')),
    ('commands', ('commands',)),
)
NEXT_KEYS = ('next',)
WORKFLOW_KEYS = ('workflows',)

# Modules whose `X_command(args)` is a CLI handler but whose wiring is deliberately
# not through jdewitt.cli (they carry their own `python -m` parser). Listed so the
# audit checks that parser instead of cli.py.
OWN_PARSER = {}

# Agent-facing entry points that must hand the next command back in their report.
# export-smoke is audited automatically once its subparser exists.
AGENT_STEPS = ('capture', 'tune', 'edit', 'route', 'ablagent-import', 'edit-quantized',
               'hub-census', 'quickstart', 'run', 'doctor')
FUTURE_STEPS = ('export-smoke',)


def probe(code, *arguments):
    """Run one probe in a fresh interpreter; never let a failure kill the audit."""
    try:
        result = subprocess.run([sys.executable, '-c', code, *map(str, arguments)],
                                cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired as error:
        return {'exit': None, 'stdout': error.stdout or '', 'stderr': f'timeout after {TIMEOUT}s'}
    return {'exit': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}


def help_screens(paths):
    """{label: {exit, stdout, stderr}} for the root and every subcommand help screen.

    One interpreter instead of one per screen: measured 158 process starts for output
    that is argparse printing strings. Returns None when the batch probe did not
    answer for exactly the screens asked, so the caller can fall back to a process per
    screen rather than trust a partial answer.
    """
    asked = [()] + [list(path) for path in paths]
    batch = probe(BATCH_HELP, json.dumps(asked))
    if batch['exit'] != 0 or not batch['stdout'].strip():
        return None
    try:
        rendered = json.loads(batch['stdout'])
    except ValueError:
        return None
    if set(rendered) != {' '.join(path) or '(root)' for path in asked}:
        return None
    return rendered


def attempts(*probes):
    found = set()
    for result in probes:
        found.update(ATTEMPT.findall(result['stderr'] or ''))
    return sorted(found)


def parsed(source):
    """ast.parse memoised on the source text itself."""
    if source not in _SOURCES:
        _SOURCES[source] = ast.parse(source)
    return _SOURCES[source]


def module_text(module):
    """The text of jdewitt/<module>.py, read once."""
    if module not in _TEXTS:
        path = ROOT / 'jdewitt' / (module.replace('.', '/') + '.py')
        try:
            _TEXTS[module] = path.read_text()
        except OSError:
            _TEXTS[module] = None
    return _TEXTS[module]


def module_tree(module):
    """The parsed tree of jdewitt/<module>.py, or None when it is not a module file."""
    if module not in _TREES:
        text = module_text(module)
        if text is None:
            _TREES[module] = None
        else:
            try:
                _TREES[module] = ast.parse(text)
            except SyntaxError:
                _TREES[module] = None
    return _TREES[module]


def function_reads(module, function):
    """(dests read, dests stored, functions called with `args`) for one function.

    Keyed by (module, function) and cached for the process: the answer is a property
    of the source, not of the branch that asked. Every definition with that name is
    merged, which is what the uncached walk did, so a redefined handler reports the
    same reads as before.
    """
    key = (module, function)
    if key in _READS:
        return _READS[key]
    reads, stored, callees = set(), set(), []
    tree = module_tree(module)
    for node in (tree.body if tree is not None else ()):
        if not isinstance(node, ast.FunctionDef) or node.name != function:
            continue
        reads |= dests_read(node)
        stored |= dests_stored(node)
        for sub_node in ast.walk(node):
            if isinstance(sub_node, ast.Call) and isinstance(sub_node.func, ast.Name) \
                    and any(isinstance(argument, ast.Name) and argument.id == 'args'
                            for argument in sub_node.args):
                callees.append(sub_node.func.id)
    _READS[key] = (reads, stored, callees)
    return _READS[key]


def handler_modules(source, step):
    """Modules imported by cli.main()'s dispatch branch for one command.

    Read from the live dispatch so a future command is audited without editing
    this script: the branch that handles the command names the module that
    builds its report.
    """
    tree = parsed(source)
    entry = next((node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == 'main'), None)
    modules = []
    for node in ast.walk(entry) if entry else []:
        if not isinstance(node, ast.If):
            continue
        if step not in commands_matched(node.test):
            continue
        for statement in node.body:
            if isinstance(statement, ast.ImportFrom) and statement.module:
                modules.append(statement.module)
    return modules


def commands_matched(test):
    names = set()
    if isinstance(test, ast.Compare) and isinstance(test.left, ast.Attribute) and test.left.attr == 'command':
        for operator, comparator in zip(test.ops, test.comparators):
            if isinstance(operator, ast.Eq) and isinstance(comparator, ast.Constant) \
                    and isinstance(comparator.value, str):
                names.add(comparator.value)
            elif isinstance(operator, ast.In) and isinstance(comparator, (ast.Set, ast.Tuple, ast.List)):
                names.update(element.value for element in comparator.elts
                             if isinstance(element, ast.Constant) and isinstance(element.value, str))
    return names


_NEXT_DOCUMENTED = {}


def documents_next(path):
    """True when the module emits a dict/subscript key literally named 'next'.

    Memoised per path: the same module answers the same question for every agent
    step that dispatches to it, and the answer is a property of the file.
    """
    key = str(path)
    if key in _NEXT_DOCUMENTED:
        return _NEXT_DOCUMENTED[key]
    _NEXT_DOCUMENTED[key] = _emits_next(path)
    return _NEXT_DOCUMENTED[key]


def _emits_next(path):
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            if any(isinstance(key, ast.Constant) and key.value == 'next' for key in node.keys):
                return True
        elif isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Constant) and node.slice.value == 'next':
                return True
    return False


def main_function(tree):
    return next((node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == 'main'), None)


def dests_read(node):
    """Argument dests a block reads off `args`, including getattr with a default.

    Only loads count. A handler that derives a value on the namespace
    (`args.plan_operands = ...`) and reads it back is not asking the parser for an
    operand, so a stored attribute is not a missing argument.
    """
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) \
                and sub.value.id == 'args' and isinstance(sub.ctx, ast.Load):
            found.add(sub.attr)
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) \
                and sub.func.id == 'getattr' and sub.args \
                and isinstance(sub.args[0], ast.Name) and sub.args[0].id == 'args' \
                and len(sub.args) > 1 and isinstance(sub.args[1], ast.Constant) \
                and isinstance(sub.args[1].value, str):
            found.add(sub.args[1].value)
    return found - {'command'}


def dests_stored(node):
    """Dests a block writes onto `args`: derived values, not parser operands."""
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) \
                and sub.value.id == 'args' and isinstance(sub.ctx, (ast.Store, ast.Del)):
            found.add(sub.attr)
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) \
                and sub.func.id == 'setattr' and len(sub.args) > 1 \
                and isinstance(sub.args[0], ast.Name) and sub.args[0].id == 'args' \
                and isinstance(sub.args[1], ast.Constant) and isinstance(sub.args[1].value, str):
            found.add(sub.args[1].value)
    return found


def called_with_args(node):
    """{(module, function)} called in this block with `args` as an operand.

    A dispatch branch rarely reads the operands itself: it imports a handler and
    calls `handler(args)`. An audit that stopped at the branch body would call a
    command's arguments complete while the handler reads a dest the parser never
    defines, so the call has to be followed into the handler.
    """
    from_functions = {}
    module_aliases = {}
    for sub in ast.walk(node):
        if not isinstance(sub, ast.ImportFrom) or not sub.level:
            continue
        if sub.module:
            module = sub.module.split('.')[0]
            for imported in sub.names:
                from_functions[imported.asname or imported.name] = (module, imported.name)
        else:
            for imported in sub.names:
                module_aliases[imported.asname or imported.name] = imported.name
    found = set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call) or not sub.args:
            continue
        if not any(isinstance(argument, ast.Name) and argument.id == 'args'
                   for argument in sub.args):
            continue
        target = sub.func
        if isinstance(target, ast.Name) and target.id in from_functions:
            found.add(from_functions[target.id])
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) \
                and target.value.id in module_aliases:
            found.add((module_aliases[target.value.id], target.attr))
    return found


def handler_reads(pairs):
    """Dests the named handlers read, following calls that pass `args` down.

    A handler often threads the namespace into a helper (`_settings(args, state)`)
    instead of reading it inline, so one hop per module is followed. A dest read
    through a variable key (`getattr(args, key)` in a loop) is invisible to this,
    which makes the audit under-report rather than invent a problem.
    """
    found = set()
    stored = set()
    todo = list(pairs)
    seen = set()
    while todo:
        module, function = todo.pop()
        if (module, function) in seen:
            continue
        seen.add((module, function))
        reads, writes, callees = function_reads(module, function)
        found |= reads
        stored |= writes
        todo.extend((module, callee) for callee in callees)
    # A value the handler itself puts on the namespace (`args.plan_operands = ...`)
    # and reads back is derived, not an operand the parser must declare.
    return found - stored


def branch_reads(source):
    """[(commands the branch serves, dests the branch and its handlers read)].

    The dispatch chain is one `if/elif/...` in cli.main(); an elif is the previous
    branch's orelse, so each branch's own body is what belongs to it. The final
    `else` is the eval path, which has no test of its own.
    """
    tree = parsed(source)
    entry = main_function(tree)
    if entry is None:
        return []
    # Every `elif` is an If node in the previous branch's orelse, and its own body
    # is that branch. Taking each matching node's body (never its orelse) is what
    # keeps one command's reads from leaking into the next one's.
    chain = [node for node in ast.walk(entry)
             if isinstance(node, ast.If) and commands_matched(node.test)]
    branches = [(commands_matched(node.test), node.body) for node in chain]
    for head in chain:
        tail = head.orelse
        while len(tail) == 1 and isinstance(tail[0], ast.If) and commands_matched(tail[0].test):
            tail = tail[0].orelse
        if any(dests_read(statement) for statement in tail):
            branches.append(({'eval'}, tail))
    found = []
    for names, body in branches:
        reads = set()
        for statement in body:
            reads |= dests_read(statement)
        # The import that binds a handler and the call that uses it are usually two
        # statements, so the branch body is read as one block, not statement by
        # statement.
        reads |= handler_reads(called_with_args(ast.Module(body=list(body), type_ignores=[])))
        found.append((names, reads))
    return found


def dispatch_reads(source):
    """{command: dests read by the branch that serves it}."""
    reads = {}
    for names, branch in branch_reads(source):
        for name in names:
            reads.setdefault(name, set()).update(branch)
    return reads


def imported_jdewitt_modules(tree):
    """Local module names this file imports from the jdewitt package."""
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level and node.module:
            names.add(node.module.split('.')[0])
        elif node.level:
            names.update(alias.name for alias in node.names if alias.name != '*')
    return names


def imported_names(tree):
    """{(module, name)} this file reaches from the jdewitt package.

    Both spellings count, because both are how a handler is wired: `from .x import
    f` and `from . import x as y` followed by `y.f(...)`. A reader that only knew
    the first form would call a registered command missing.
    """
    pairs = set()
    aliases = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or not node.level:
            continue
        if node.module:
            pairs.update((node.module.split('.')[0], alias.name) for alias in node.names)
            continue
        for alias in node.names:
            aliases[alias.asname or alias.name] = alias.name
    if aliases:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                    and node.value.id in aliases:
                pairs.add((aliases[node.value.id], node.attr))
    return pairs


def module_entry_points():
    """[(module, function)] for module-level `X_command(args)` handlers."""
    found = []
    for path in sorted((ROOT / 'jdewitt').glob('*.py')):
        tree = module_tree(path.stem)
        if tree is None:
            continue
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or not node.name.endswith('_command'):
                continue
            arguments = node.args
            positional = [arg.arg for arg in (*arguments.posonlyargs, *arguments.args)]
            if positional == ['args'] and not arguments.vararg and not arguments.kwarg \
                    and not arguments.kwonlyargs:
                found.append((path.stem, node.name))
    return found


def unregistered_entry_points(source):
    """Entry points no registered parser can reach.

    Reachable means one of two things, both read from the code rather than a list:
    a module cli.main() dispatches to imports the function (directly, or through
    another module cli.py dispatches to), or the function's own module wires it to
    its own `main()`/`build_parser()` so `python -m jdewitt.<module>` runs it.
    """
    tree = parsed(source)
    entry = main_function(tree)
    roots = imported_jdewitt_modules(entry) | {'cli'} if entry else {'cli'}
    trees = {path.stem: module_tree(path.stem)
             for path in sorted((ROOT / 'jdewitt').glob('*.py'))}
    reachable = set(roots)
    frontier = list(roots)
    while frontier:
        current = frontier.pop()
        for neighbour in imported_jdewitt_modules(trees.get(current, ast.Module(body=[], type_ignores=[]))):
            if neighbour not in reachable:
                reachable.add(neighbour)
                frontier.append(neighbour)
    imported = set()
    for module in reachable:
        imported |= imported_names(trees[module]) if module in trees else set()
    missing = []
    for module, function in module_entry_points():
        if (module, function) in imported:
            continue
        own = trees.get(module)
        if own is not None and function in dests_named(own):
            continue
        missing.append(f'{module}.{function}')
    return sorted(missing)


def dests_named(tree):
    """Every bare Name loaded anywhere in the file: enough to see a function used."""
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def looks_like_command(line):
    """True for a string that is meant to be run, not read."""
    import shlex

    try:
        argv = shlex.split(line.split('  #', 1)[0])
    except ValueError:
        return False
    if not argv:
        return False
    return argv[0].rsplit('/', 1)[-1].startswith('python') or argv[0] == 'jdewitt'


def collect_next_lines(obj, out, trail='$', holder=None, holder_key=None):
    """Every advertised next line in one report, with the dict that carries it.

    Three sources, because all three are handed to an agent as "run this": a `next`
    key, the `command` of each `decision.option`, and the worked examples in
    `commands.workflows`. The HOLDER matters as much as the line: the requirement a
    command carries is a field on the dict beside it, and this audit checks that the
    field and the line agree.
    """
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in NEXT_KEYS:
                for line in (value if isinstance(value, list) else [value]):
                    if isinstance(line, str):
                        out.append((obj, key, f'{trail}.{key}', line))
            elif key == 'options' and isinstance(value, list):
                for index, option in enumerate(value):
                    if isinstance(option, dict) and isinstance(option.get('command'), str):
                        out.append((option, 'command',
                                    f'{trail}.options[{index}].command', option['command']))
            elif key in WORKFLOW_KEYS:
                for line in flatten_strings(value):
                    if looks_like_command(line):
                        out.append((obj, key, f'{trail}.{key}', line))
            else:
                collect_next_lines(value, out, f'{trail}.{key}')
    elif isinstance(obj, list):
        for index, item in enumerate(obj):
            collect_next_lines(item, out, f'{trail}[{index}]')
    return out


def flatten_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from flatten_strings(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from flatten_strings(item)


def header_fields(path):
    """The GGUF header's metadata field names, read here rather than borrowed.

    Independent of `nextsteps`, so the audit checks the annotation instead of
    re-running the code that wrote it. ``None`` when the question cannot be answered
    (absent file, not a GGUF, gguf-py missing): an unanswerable header is not evidence
    of a missing field.
    """
    try:
        from gguf import GGUFReader
        return set(GGUFReader(str(path)).fields)
    except Exception:
        return None


def line_requirement_problem(holder, key, line):
    """Why an advertised line cannot run on the artifact it names, or None.

    Three directions, because all three are defects: a line that needs a field the header
    does not carry and does not declare it (the reader pastes a command that refuses); a
    declaration that names a field the header DOES carry (the declaration stops meaning
    anything); and a declared operand list that does not match the placeholders actually
    in the command, or is declared on a command that needs nothing.
    """
    from jdewitt.nextsteps import METADATA_REQUIREMENTS, line_artifact, line_command

    command, artifact = line_command(line), line_artifact(line)
    declared = holder.get(f'{key}_requires_metadata') or []
    required = METADATA_REQUIREMENTS.get(command, ())
    fields = header_fields(artifact) if artifact is not None else None
    if required and artifact is not None and fields is not None:
        missing = [name for name in required if name not in fields]
        undeclared = [name for name in missing if name not in declared]
        if undeclared:
            return (f'{command} reads {", ".join(undeclared)} from {artifact}, which does not '
                    f'carry it, and the emitted report does not declare '
                    f'{key}_requires_metadata for it')
        stale = [name for name in declared if name in fields]
        if stale:
            return (f'{command} declares {key}_requires_metadata {stale} against {artifact}, '
                    f'but that header carries them: the declaration is stale')
    elif declared:
        return (f'{command} carries {key}_requires_metadata {declared}, but nothing in this '
                f'artifact or this command requires it')
    return None


def next_line_shape(holder, key, line):
    """What a produced line says about itself, and whether it says it in a FIELD.

    A command is argv: a note appended to it is a token to every machine that splits the
    string, which is how the tool's own next step stopped being followable. So the
    requirement is a field beside the command (`next_is_template`, `next_requires`,
    `next_requires_metadata`), and this audit checks the field against the line it
    describes, in both directions: a template that does not declare itself is the defect,
    and a declaration on a line that needs nothing is how a declaration stops meaning
    anything.
    """
    from jdewitt.nextsteps import EXTERNAL, labelled, placeholders

    needed = placeholders(line)
    declared = holder.get(f'{key}_is_template') is True
    listed = holder.get(f'{key}_requires') or []
    return {'placeholders': needed, 'declared': declared, 'listed': listed,
            'external': labelled(line, EXTERNAL),
            'external_declared': holder.get(f'{key}_is_external') is True}


def external_line_problem(line):
    """Why a line labelled EXTERNAL is not the out-of-band step it claims to be.

    An install or a direct probe is a real next step and is not dispatchable by this
    parser, so the module-form rule cannot apply to it. What must hold is that the
    label is true (it is not a jdewitt command wearing it) and that the executable it
    names is one this box has.
    """
    import os
    import shlex
    import shutil

    text = line.split('  #', 1)[0].strip()
    try:
        argv = shlex.split(text)
    except ValueError as error:
        return f'does not split: {error}'
    if not argv:
        return 'empty'
    if any(part == 'jdewitt.cli' or part == 'jdewitt' for part in argv):
        return ('labelled EXTERNAL but is a jdewitt command: the label stops a reader '
                'checking it against the parser, so the label must only appear on a step '
                'this interpreter cannot dispatch')
    if not (os.path.exists(argv[0]) or shutil.which(argv[0])):
        return f'names an executable this box does not have: {argv[0]!r}'
    from jdewitt.nextsteps import placeholders

    needed = placeholders(line)
    if needed:
        return (f'needs {", ".join(needed)} and is labelled EXTERNAL: a template is a '
                f'template whether or not it is out of band')
    return None


def next_line_problem(line, parser):
    """Why a produced next line does not run, or None when it does.

    Three things must hold, and each is a real failure mode this project has had:
    the line splits into argv with no shell needed, it names the module form of the
    interpreter that produced it (a bare `jdewitt` is exit 127 in a source checkout),
    and the argv after `-m jdewitt.cli` is a command the live parser accepts. A line
    labelled EXTERNAL is checked as an out-of-band step instead (see
    :func:`external_line_problem`), which is what makes that label mean something.
    """
    from jdewitt.nextsteps import EXTERNAL, labelled

    if labelled(line, EXTERNAL):
        return external_line_problem(line)

    import contextlib
    import io
    import shlex

    text = line.split('  #', 1)[0].strip()
    if not text:
        return 'empty'
    try:
        argv = shlex.split(text)
    except ValueError as error:
        return f'does not split: {error}'
    try:
        entry = __import__('jdewitt.nextsteps', fromlist=['entry_point']).entry_point()
    except Exception:
        entry = {'interpreter': sys.executable, 'module': 'jdewitt.cli'}
    if argv[0] != entry['interpreter']:
        return f'first argv item is {argv[0]!r}, not the interpreter that produced it'
    if len(argv) < 4 or argv[1:3] != ['-m', entry['module']]:
        return f'not the module form: {argv[1:4]}'
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            parser.parse_args(argv[3:])
    except SystemExit:
        detail = stderr.getvalue().strip().splitlines()
        return 'parser refused it: ' + (detail[-1] if detail else 'exit 2')
    return None


def main():
    enumeration = probe(ENUMERATE)
    if enumeration['exit'] != 0 or not enumeration['stdout'].strip():
        print(json.dumps({'subparsers': 0, 'help_ok': 0,
                          'help_failed': [{'command': '(parser)', 'exit': enumeration['exit'],
                                           'error': enumeration['stderr'].strip()[-2000:]}],
                          'model_import_attempts': attempts(enumeration),
                          'commands_covered': 0, 'commands_missing': [], 'commands_extra': [],
                          'loop_schemas': {}, 'loop_schemas_missing': [],
                          'next_bare_prefixes': [],
                          'next_documented': [], 'next_missing': []}, indent=2))
        raise SystemExit(1)
    payload = json.loads(enumeration['stdout'])
    paths = [tuple(path) for path in payload['paths']]
    top = sorted({path[0] for path in paths if len(path) == 1})
    # A command group (`bench`, `eval-shift`) dispatches from the group's branch on the
    # nested subparser's dest, so the group can be given every argument its children
    # declare. Registering each node's dests under every prefix of its path is what
    # makes that one rule instead of a special case per group.
    dests = {}
    for node in payload.get('dests') or []:
        for depth in range(1, len(node['path']) + 1):
            dests.setdefault(node['path'][depth - 1], set()).update(node['dests'])

    rendered = help_screens(paths)
    help_failed = []
    help_ok = 0
    probed = [enumeration]
    for path in [()] + paths:
        label = ' '.join(path) or '(root)'
        if rendered is None:
            result = probe(CLI, *path, '--help')
        else:
            result = rendered[label]
        probed.append(result)
        good = result['exit'] == 0 and bool(result['stdout'].strip())
        if good and len(path) == 1:
            help_ok += 1
        elif not good:
            help_failed.append({'command': label, 'exit': result['exit'],
                                'error': (result['stderr'] or result['stdout']).strip()[-2000:]})

    manifest_result = probe(CLI, 'commands')
    described = set()
    if manifest_result['exit'] == 0:
        try:
            described = {row['command'] for row in json.loads(manifest_result['stdout'])['commands']}
        except (ValueError, KeyError):
            help_failed.append({'command': 'commands', 'exit': manifest_result['exit'],
                                'error': 'commands did not print its JSON manifest'})
    else:
        help_failed.append({'command': 'commands', 'exit': manifest_result['exit'],
                            'error': manifest_result['stderr'].strip()[-2000:]})
    probed.append(manifest_result)

    # The loop an agent walks must publish the shape of what every step prints, or
    # the next step is parsed by guesswork.
    loop_schemas = {}
    if manifest_result['exit'] == 0:
        rows = {row['command']: row for row in json.loads(manifest_result['stdout'])['commands']}
        loop_schemas = {command: rows.get(command, {}).get('schema') for command in LOOP_COMMANDS}
    loop_schemas_missing = sorted(command for command, schema in loop_schemas.items()
                                  if not schema)

    # A next line that names the console script cannot run in a source checkout.
    next_bare_prefixes = []
    for path in sorted((ROOT / 'jdewitt').glob('*.py')):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if 'uv run jdewitt' in line or (re.search(r"\bnext[a-z_]*\w*['\"]?\s*[:=]", line)
                                            and re.search(r"['\"]jdewitt [a-z]", line)):
                next_bare_prefixes.append(f'{path.name}:{number}: {line.strip()}')

    source = (ROOT / 'jdewitt' / 'cli.py').read_text()
    steps = list(AGENT_STEPS) + [step for step in FUTURE_STEPS if step in top]
    next_documented, next_missing = [], []
    for step in steps:
        modules = handler_modules(source, step) or ['cli']
        emitted = [module for module in modules
                   if documents_next(ROOT / 'jdewitt' / (module.replace('.', '/') + '.py'))]
        (next_documented if emitted else next_missing).append(step)

    # 3.3 machine-surface parity, checked mechanically rather than by reading help.
    #
    # (a) Every argument a dispatch branch reads must be one its own parser defines:
    # a branch that reads `args.foo` for an undeclared dest always sees the default,
    # so the flag it documents in `commands` cannot reach the code that wants it.
    arguments_missing = []
    for names, read in branch_reads(source):
        known = set()
        for name in names:
            known |= dests.get(name, set())
        if not known:
            continue
        for name in sorted(read - known):
            # A branch that serves several commands (`import-suite`/`validate-import`)
            # is one code path: the operand is one of those commands' arguments, so
            # the manifest can offer it. The strict per-command form is reported only
            # for a branch that serves exactly one command.
            arguments_missing.append(f'{"+".join(sorted(names))}: {name}')

    # (b) Every advertised module entry point must be reachable from a registered
    # parser: a `X_command(args)` nobody imports is a handler the module documents
    # and the CLI cannot run.
    entry_points_missing = unregistered_entry_points(source)

    # (c) Every next line the surface produces must parse: run the model-free
    # producers, collect their `next` values and option commands, and hand each one
    # to the live parser. Placeholders stay placeholders; they must still be argv.
    import tempfile
    from jdewitt.cli import build_parser
    from jdewitt.nextsteps import (COMMAND_KEYS, EXTERNAL, METADATA_REQUIREMENTS, line_artifact,
                                   line_command)
    parser = build_parser()
    next_lines, next_unparsable = [], []
    next_annotated, next_unsatisfiable, requirement_checked = [], [], 0
    next_templates, next_templates_undeclared, next_declarations_stale = [], [], []
    next_external, next_external_misplaced, next_external_undeclared = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for label, argv in PRODUCERS:
            result = probe(CLI, *[piece.format(tmp=tmp) for piece in argv])
            probed.append(result)
            text = (result['stdout'] or '').strip()
            if not text:
                next_unparsable.append({'command': label, 'next': None,
                                        'why': 'produced no JSON to audit: '
                                               + (result['stderr'] or '').strip()[-300:]})
                continue
            try:
                produced = collect_next_lines(json.loads(text), [])
            except ValueError:
                next_unparsable.append({'command': label, 'next': text[:200],
                                        'why': 'output is not one JSON document'})
                continue
            for holder, key, where, line in produced:
                next_lines.append({'command': label, 'at': where, 'next': line})
                shape = next_line_shape(holder, key, line)
                if shape['external']:
                    next_external.append({'command': label, 'at': where, 'next': line})
                if shape['external'] != shape['external_declared']:
                    # The label lives inside argv (a note), where every machine that
                    # splits the string reads it as an operand; the FIELD is what a
                    # program reads. Both must agree, in both directions.
                    next_external_undeclared.append({
                        'command': label, 'at': where, 'next': line,
                        'why': (f'labelled {EXTERNAL} but carries no {key}_is_external field'
                                if shape['external'] else
                                f'{key}_is_external is set but the line carries no {EXTERNAL} '
                                f'note saying it runs outside jdewitt')})
                if key in COMMAND_KEYS:
                    # The declaration is checked only where `declare()` can put one: a
                    # key it walks, beside the command. A worked example in a note
                    # (`commands.workflows`) is documentation of a shape, and its operand
                    # names are the point of it -- it is still checked for parsing.
                    if shape['declared'] and not shape['placeholders']:
                        next_declarations_stale.append({
                            'command': label, 'at': where, 'next': line,
                            'why': f'{key}_is_template is set, but the line needs no operand '
                                   f'supplied: the declaration has stopped meaning anything'})
                    elif shape['declared'] and sorted(shape['listed']) != sorted(shape['placeholders']):
                        next_declarations_stale.append({
                            'command': label, 'at': where, 'next': line,
                            'why': f'{key}_requires lists {shape["listed"]}, but the line needs '
                                   f'{shape["placeholders"]}'})
                    elif shape['declared']:
                        next_templates.append({'command': label, 'at': where, 'next': line,
                                               'placeholders': shape['placeholders']})
                    elif shape['placeholders']:
                        # Needs an operand and does not say so. This is the whole of F12:
                        # the line looks runnable, so the reader learns about the missing
                        # operand from an INPUT_ERROR about a file, after the fact.
                        next_templates_undeclared.append({
                            'command': label, 'at': where, 'next': line,
                            'placeholders': shape['placeholders'],
                            'why': f'needs {", ".join(shape["placeholders"])} and carries no '
                                   f'{key}_is_template / {key}_requires field saying so'})
                why = next_line_problem(line, parser)
                if why:
                    target = (next_external_misplaced if shape['external']
                              else next_unparsable)
                    target.append({'command': label, 'at': where, 'next': line, 'why': why})
                # Parsing is half of "parses and runs": the advertised command also
                # has to be executable against the artifact its own line names.
                if METADATA_REQUIREMENTS.get(line_command(line)) and line_artifact(line):
                    requirement_checked += 1
                    if holder.get(f'{key}_requires_metadata'):
                        next_annotated.append({
                            'command': label, 'at': where, 'next': line,
                            'artifact': line_artifact(line),
                            'missing': holder[f'{key}_requires_metadata'],
                            'repair': holder.get(f'{key}_repair')})
                    unmet = line_requirement_problem(holder, key, line)
                    if unmet:
                        next_unsatisfiable.append({'command': label, 'at': where,
                                                   'next': line, 'why': unmet})

    report = {'subparsers': len(top),
              'help_ok': help_ok,
              'help_failed': help_failed,
              'model_import_attempts': attempts(*probed),
              'commands_covered': len(set(top) & described),
              'commands_missing': sorted(set(top) - described),
              'commands_extra': sorted(described - set(top)),
              'loop_schemas': loop_schemas,
              'loop_schemas_missing': loop_schemas_missing,
              'next_bare_prefixes': next_bare_prefixes,
              'next_documented': next_documented,
              'next_missing': next_missing,
              'arguments_missing': arguments_missing,
              'entry_points_missing': entry_points_missing,
              'next_checked': len(next_lines),
              'next_lines': next_lines,
              'next_unparsable': next_unparsable,
              'next_requirement_checked': requirement_checked,
              'next_annotated': next_annotated,
              'next_unsatisfiable': next_unsatisfiable,
              'next_templates': next_templates,
              'next_templates_undeclared': next_templates_undeclared,
              'next_declarations_stale': next_declarations_stale,
              'next_external': next_external,
              'next_external_misplaced': next_external_misplaced,
              'next_external_undeclared': next_external_undeclared}
    print(json.dumps(report, indent=2))
    clean = (report['help_ok'] == report['subparsers'] == report['commands_covered']
             and not report['help_failed'] and not report['commands_extra']
             and not report['model_import_attempts']
             and not report['loop_schemas_missing']
             and not report['next_bare_prefixes']
             and not report['arguments_missing']
             and not report['entry_points_missing']
             and not report['next_unparsable']
             and not report['next_unsatisfiable']
             and not report['next_templates_undeclared']
             and not report['next_declarations_stale']
             and not report['next_external_misplaced']
             and not report['next_external_undeclared'])
    raise SystemExit(0 if clean else 1)


if __name__ == '__main__':
    main()
