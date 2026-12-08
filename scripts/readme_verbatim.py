#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""README-verbatim gate: every fenced shell command either runs or refuses by name.

This docstring is the authority for the convention, like ``scripts/gate_all.py`` is for
the gate set.

The Definition of Done says every command in README.md runs verbatim. Twice in one
session it did not, and every other gate stayed green, because nothing executed the
README: ``jdewitt capture`` was printed without its required ``--ctx-size``
(``session`` error: ``the following arguments are required: --ctx-size``), and the
route plan -> gate -> apply -> verify block printed a next step that refused. So this
gate runs the README instead of reading it.

WHAT IT DOES, per fenced shell block (``sh``/``bash``/``shell``/``zsh``/``console``;
``text``, logs and other fences are reported as not shell and never run):

1. **Parse layer, always.** Every line whose entry point is ``jdewitt`` is handed to the
   live parser (``jdewitt.cli.build_parser``) in this interpreter with no dispatch, so a
   documented flag that the parser does not accept — or a required flag the line omits —
   fails here even when the command itself is exempt from execution. Building the parser
   loads no model: ``scripts/help_audit.py`` proves that under a meta-path blocker.
2. **Run layer, unless marked.** The block's commands run in order, in one scratch
   directory, against the committed fixtures under ``verification/``, with the repo on
   ``PYTHONPATH`` and the same pure-python ``gguf`` overlay recipe ``gate_all.py`` uses.
   A command passes when it exits 0, or when it refuses with the CLI's JSON envelope
   whose message names an operand from that same line (a file the reader does not have,
   a path that is absent) or names the interpreter's missing capability
   (``EXTRA_MISSING``). A usage error never passes: that is the ``--ctx-size`` class.

ENTRY-POINT TRANSLATION, stated rather than inherited. A source checkout has no
``jdewitt`` console script (it would exit 127), so a bare ``jdewitt`` runs as
``{sys.executable} -m jdewitt.cli`` and a bare ``python``/``python3`` runs as
``{sys.executable}``. Nothing after the entry point is touched — the subcommand, its
flags and its operands are exactly the bytes in the README, which is the part that was
wrong twice. The interpreter is this gate's own, so under ``gate_all.py`` it is
``b70-venv``: the README's ``rdo-pt self-check`` cannot pass on a bare ``python3 3.14``
whose ``torch`` is a hollow namespace (``AttributeError: module 'torch' has no attribute
'zeros'``), and that is a fact about the interpreter, not about the README.

THE MARKER CONVENTION. A command that cannot run here because it needs hardware or the
network is marked on its own line (or on the comment line directly above it):

    jdewitt capture --model Qwen/Qwen3-4B-Instruct-2507 --suite fit-prompts.jsonl \
      --out records.pt --ctx-size 4096   # readme-verbatim: exempt needs-hub — downloads Qwen3-4B and needs a device

The marker is ``readme-verbatim: exempt <kind> — <reason>``. Kinds:

  needs-gpu      a device or a torch build the gate host may not have
  needs-serve    a running ``llama-server`` endpoint (``--serve``)
  needs-hub      a model or dataset download
  needs-network  a package or index fetch (``pip install``)
  needs-suite    the full pytest suite, which this project runs in its own lane

NEVER EXECUTED, marked or not: ``pip``/``uv``/``conda``/``apt``/``git``/``curl``/``wget``
and anything naming a hub id on ``--model``/``--dataset``/``--repo`` or a server on
``--serve``. An unmarked one is a failure, not a skip. This is not a hypothetical: an
early version of this file ran the README's ``pip install`` lines, which pulled torch
2.15, transformers and the nvidia CUDA wheels into the user site-packages of
``python3`` 3.14 and so quietly changed a fact other lanes measure against — that
``python3``'s torch is a hollow namespace. It was uninstalled, and the recipe now
refuses rather than repeats it. A gate that installs packages is a gate that changes
the box it is measuring.

An exemption exempts EXECUTION, never the parse layer: the marked line's flags are still
checked against the parser, which is how the missing ``--ctx-size`` stays caught on a
line nobody can run here. A marker with an unknown kind or with no reason is a failure,
so an exemption cannot be smuggled in: this gate exists because a block that is silently
skipped looks exactly like a block that passed.

VERDICTS. ``ok`` (exit 0), ``refused`` (typed refusal naming its operand or its missing
capability), ``parse_ok`` (marked, flags check out), ``exempt`` (marked, no parse layer
applies), ``delegated`` (the line runs a command the gate set already declares — see
below), ``not_shell`` (a fence this gate does not run), or ``fail`` with the reason.

ONE DEFINITION, in code: ``scripts/gate_all.py`` is the single definition of the gate set,
so a README line that runs a command that table declares is NOT re-run and re-coloured
here. It is reported ``delegated``, naming the gate, because running a gate inside a gate
gives two answers to one question and the wrong one wins when they disagree: on master a
README line ``python scripts/evidence_map.py --check`` was red because a *generated doc*
was stale, which is a finding of that gate and not a defect in the README. Where
``gate_all.py`` is absent (a lane branch), nothing is delegated and the line runs.

TWO SAFETY RULES. A token that names a repository path (``verification/…``, ``docs/…``,
``presets/…``, ``registry/…``) must exist in the tree, or the block fails: a README that
promises a committed fixture and does not ship it is the same defect as a bad flag. The
run happens in a scratch directory with those directories symlinked, and the tree is
checked with ``git status --porcelain`` afterwards; a command that writes into the
checkout fails the gate instead of silently dirtying the tree.

ONE JSON on stdout. Exit codes: 0 every shell command ran or refused by name and every
marker is well formed; 1 a command failed, a marker is malformed, a promised path is
absent or the tree was dirtied; 2 nothing to audit (no shell block, or none with a
command) — an empty audit is not a pass.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHELL_LANGS = ('sh', 'bash', 'shell', 'zsh', 'console')
FENCE = re.compile(r'^```(?P<lang>[\w+-]*)\s*$')
MARKER = re.compile(r'#\s*readme-verbatim:\s*exempt\s+(?P<kind>[a-z-]+)\s*(?:—|--|-)\s*(?P<reason>\S.*)$')
EXEMPT_KINDS = {
    'needs-gpu': 'a device or a torch build this host may not have',
    'needs-serve': 'a running llama-server endpoint',
    'needs-hub': 'a model or dataset download',
    'needs-network': 'a package or index fetch',
    'needs-suite': 'the full pytest suite, which this project runs in its own lane',
}
# Entry points this gate never executes, whatever the README says: they fetch from a
# network index or rewrite an interpreter, and this gate must not change the box it
# measures. An unmarked one fails; a marked one is reported as exempt.
NEVER_RUN = {
    'pip': ('needs-network', 'it fetches and installs packages'),
    'pip3': ('needs-network', 'it fetches and installs packages'),
    'uv': ('needs-network', 'it fetches and installs packages'),
    'conda': ('needs-network', 'it fetches and installs packages'),
    'mamba': ('needs-network', 'it fetches and installs packages'),
    'apt': ('needs-network', 'it installs system packages'),
    'apt-get': ('needs-network', 'it installs system packages'),
    'dnf': ('needs-network', 'it installs system packages'),
    'brew': ('needs-network', 'it installs system packages'),
    'git': ('needs-network', 'it reaches a remote'),
    'curl': ('needs-network', 'it reaches a remote'),
    'wget': ('needs-network', 'it reaches a remote'),
}
# Predicates that make a command un-runnable here even when the entry point is python.
HUB_FLAGS = ('--model', '--dataset', '--repo', '--hub', '--from-hub', '--model-id')
SERVE_FLAGS = ('--serve', '--base-url', '--endpoint', '--server')
# A refusal that means "this interpreter cannot run the command", not "the line is
# wrong": the message names the package or the build that is missing.
ENVIRONMENT_CODES = {'EXTRA_MISSING'}
# A refusal about the parser itself is always a defect in the line.
USAGE_CODES = {'ARGUMENT_ERROR', 'UNKNOWN_COMMAND', 'UNRECOGNIZED'}
# Where a documented path is a promise that the file is in the tree.
PROMISED_PREFIXES = ('verification', 'docs', 'presets', 'registry', 'runtime', 'examples')
OVERLAY_HINTS = ('/tmp/p0-gguf-overlay', '/tmp/p3gguf', os.environ.get('JDEWITT_GGUF_OVERLAY'))
TIMEOUT = 300


def overlay_dir():
    """The directory carrying a pure-python gguf, if one is on this host."""
    for candidate in OVERLAY_HINTS:
        if candidate and (Path(candidate) / 'gguf').is_dir():
            return str(Path(candidate).resolve())
    return None


def child_env(extra=()):
    """The env a README command runs in: overlay, the repo under audit, then PYTHONPATH."""
    env = dict(os.environ)
    overlay = overlay_dir()
    ordered = ([overlay] if overlay else []) + [str(ROOT)]
    ordered.extend(extra)
    ordered.extend(env.get('PYTHONPATH', '').split(os.pathsep))
    env['PYTHONPATH'] = os.pathsep.join(part for part in ordered if part)
    return env


def commit():
    """The commit this run reads, so no claim here floats free of a tree."""
    try:
        done = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return (done.stdout or '').strip() or None


def blocks(text):
    """[(start line, language, [(line number, text)])] for every fenced block."""
    found = []
    inside, language, start, body = False, '', 0, []
    for number, line in enumerate(text.splitlines(), 1):
        fence = FENCE.match(line.strip())
        if fence and not inside:
            inside, language, start, body = True, fence.group('lang').lower(), number, []
            continue
        if inside and line.strip().startswith('```'):
            found.append((start, language, body))
            inside = False
            continue
        if inside:
            body.append((number, line))
    if inside:  # an unterminated fence is a defect in the doc, not a silent block
        found.append((start, language + ' (unterminated)', body))
    return found


def logical_commands(body):
    """[(first line number, command text, marker or None)] from one block's lines.

    Shell continuations (a trailing backslash) join into one command, because that is
    one command to the reader. Blank lines and comment lines are not commands; a comment
    line carrying a marker applies to the command after it, which is how a marker is
    written when the command itself ends in a continuation.
    """
    commands, pending, first, carry = [], [], None, None
    for number, line in body:
        stripped = line.strip()
        if pending:
            pending[-1] = pending[-1].rstrip('\\').rstrip()
            pending.append(stripped)
            if not stripped.endswith('\\'):
                commands.append((first, ' '.join(piece for piece in pending if piece), carry))
                pending, carry = [], None
            continue
        if not stripped:
            continue
        if stripped.startswith('#'):
            marker = MARKER.search(stripped)
            if marker:
                carry = {'line': number, 'kind': marker.group('kind'),
                         'reason': marker.group('reason').strip()}
            continue
        # A console block carries a `$` or `#` prompt; the prompt is not the command.
        if stripped[0] in '$%' and stripped[1:2] == ' ':
            stripped = stripped[2:]
        if stripped.startswith('\\'):
            continue
        if stripped.endswith('\\'):
            pending, first = [stripped], number
            continue
        commands.append((number, stripped, carry))
        carry = None
    if pending:
        commands.append((first, ' '.join(piece for piece in pending if piece), carry))
    return commands


def marker_of(text, carried):
    """The marker for one command: on its own line, or on the comment above it."""
    found = MARKER.search(text)
    if found:
        return {'line': None, 'kind': found.group('kind'), 'reason': found.group('reason').strip()}
    return carried


def strip_marker(text):
    """The command without its trailing marker comment (and without other comments)."""
    marker = MARKER.search(text)
    if marker:
        text = text[:marker.start()].rstrip()
    return text


def argv_of(text):
    """The argv a shell would give this line, or None with the reason it will not split.

    ``comments=True`` is shell semantics, and it is what makes the README's trailing
    ``# this prints a plan`` annotations stop being arguments: they are comments to every
    shell, so they are comments here too. Leaving them in is how a gate manufactures
    ``unrecognized arguments: # plan the edit`` failures that no reader would ever see.
    """
    try:
        return shlex.split(text, comments=True), None
    except ValueError as error:
        return None, f'does not split: {error}'


def entry_and_argv(argv):
    """(entry note, argv) with the entry point translated for a source checkout."""
    head = argv[0]
    if head.rsplit('/', 1)[-1] == 'jdewitt':
        return 'jdewitt -> python -m jdewitt.cli', [sys.executable, '-m', 'jdewitt.cli', *argv[1:]]
    name = head.rsplit('/', 1)[-1]
    if name in ('python', 'python3') or re.fullmatch(r'python3\.\d+', name):
        return f'{head} -> this gate interpreter', [sys.executable, *argv[1:]]
    return 'unchanged', argv


def is_cli_line(note):
    return note.startswith('jdewitt')


def delegated_gates():
    """Normalised command lines that scripts/gate_all.py already declares.

    Imported from the tree under audit, not copied: the point of one definition is that
    there is one. A missing or unimportable gate_all means nothing is delegated.
    """
    path = ROOT / 'scripts' / 'gate_all.py'
    if not path.is_file():
        return {}
    # Running the gate set from inside a gate would run every gate twice and colour them
    # twice: the file that defines the set is delegated to itself.
    found = {'{py} scripts/gate_all.py': 'gate_all (the gate set itself)'}
    sys.path.insert(0, str(path.parent))
    try:
        import gate_all  # noqa: PLC0415  (imported from the tree under audit, on purpose)
    except Exception:
        return found
    finally:
        sys.path.remove(str(path.parent))
    for gate in getattr(gate_all, 'GATES', ()):
        command = list(gate.get('cmd') or ())
        if command:
            command[0] = '{py}'
            found[' '.join(command)] = gate.get('name', '?')
    return found


def normalised(argv, note):
    """The command as gate_all would spell it: the interpreter is `{py}`."""
    if is_cli_line(note):
        return ' '.join(['{py}', '-m', 'jdewitt.cli', *argv[4:]])
    if argv and argv[0] == sys.executable:
        return ' '.join(['{py}', *argv[1:]])
    return ' '.join(argv)


def unrunnable(argv):
    """(kind, why) when this gate refuses to execute a line, whatever the README says.

    Two families, both physical rather than stylistic: an entry point that reaches a
    network index and rewrites an interpreter (``pip install`` — an early version of this
    gate ran those and pulled a whole torch + CUDA wheel set into a shared python3), and
    an operand that names something to fetch (a hub id on ``--model``, a server on
    ``--serve``, the full suite through ``pytest``). The suggestion is what the marker
    should say; an author may name a different known kind and that is reported as theirs.
    """
    names = [piece.rsplit('/', 1)[-1] for piece in argv[:2]]
    for name in names:
        if name in NEVER_RUN:
            return NEVER_RUN[name]
    if 'pytest' in ' '.join(argv) and ('-m' in argv or any(name.startswith('pytest') for name in names)):
        return ('needs-suite', 'it runs the full pytest suite')
    for index, piece in enumerate(argv):
        value = argv[index + 1] if index + 1 < len(argv) else ''
        if piece in HUB_FLAGS and '/' in value and not value.startswith('/'):
            return ('needs-hub', f'{piece} {value} is a hub id, so running it downloads a model')
        if piece in SERVE_FLAGS:
            return ('needs-serve', f'{piece} needs a running server')
    return None


def parse_problem(argv):
    """Why the live parser refuses this argv, or None. No dispatch, so no model loads."""
    from jdewitt.cli import build_parser

    parser = build_parser()
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            parser.parse_args(argv[3:] if argv[1:3] == ['-m', 'jdewitt.cli'] else argv[1:])
    except SystemExit as error:
        detail = stderr.getvalue().strip().splitlines()
        return f'parser refused it (exit {error.code}): ' + (detail[-1] if detail else 'no detail')
    except Exception as error:  # a parser that raises is worse than one that refuses
        return f'parser raised {type(error).__name__}: {error}'
    return None


def envelope(text):
    """The last JSON error object the CLI printed, or None."""
    for chunk in reversed(re.findall(r'\{"error".*', text)):
        chunk = chunk.strip()
        try:
            found = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(found, dict) and isinstance(found.get('error'), dict):
            return found['error']
    return None


PATHLIKE = ('.gguf', '.pt', '.npy', '.npz', '.json', '.jsonl', '.txt', '.json.gz')


def operands(argv):
    """The operands on a line: a flag's value, or a token that names a file or a path.

    The subcommand is not an operand, and neither is a bare word: a refusal that mentions
    ``board`` is telling the reader about the command, not pointing at the thing it could
    not use. What counts is a value the caller supplied — which is what "names its
    operand" has to mean for the sentence to be actionable.
    """
    found = []
    for index, token in enumerate(argv):
        if token.startswith('-'):
            continue
        if index and argv[index - 1].startswith('-'):
            found.append(token)
        elif '/' in token or token.endswith(PATHLIKE):
            found.append(token)
    return found


def named_operands(error, text):
    """Which of the line's own operands the refusal's message mentions."""
    message = str(error.get('message') or '')
    return [token for token in operands(argv_of(text)[0] or []) if token and token in message]


def promised_paths(argv):
    """Repository paths this line names that the tree does not carry."""
    missing = []
    for token in argv:
        head = token.split('/', 1)[0]
        if '/' in token and head in PROMISED_PREFIXES:
            if not (ROOT / token.split(':', 1)[0]).exists():
                missing.append(token)
    return missing


def run(text, cwd, env):
    """(exit code, combined output) for one README command line."""
    argv, why = argv_of(text)
    if argv is None:
        return None, why
    note, argv = entry_and_argv(argv)
    try:
        done = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                              timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f'timed out after {TIMEOUT}s'
    except (OSError, PermissionError) as error:
        return None, f'could not start {argv[0]}: {error}'
    return done.returncode, (done.stdout or '') + (done.stderr or '')


def verdict_for(rc, output, text):
    """(verdict, why) for a command that was actually run."""
    if rc is None:
        return 'fail', output
    if 'Traceback (most recent call last)' in output:
        last = [line for line in output.strip().splitlines() if line.strip()][-1:]
        return 'fail', 'crashed with a traceback: ' + (last[0][:200] if last else 'no detail')
    if rc == 0:
        return 'ok', 'exit 0'
    error = envelope(output)
    if error is None:
        # Not one of our envelopes: a script, a shell builtin, another tool. Report the
        # last line that says something, not the `}` that closes a JSON report.
        tail = [line.strip() for line in output.strip().splitlines()
                if line.strip() and line.strip() not in ('}', ']', '},', '],', '},]')][-1:]
        return 'fail', f'exit {rc}, no JSON error envelope: ' + (tail[0][:200] if tail else 'no output')
    code = error.get('code')
    if code in USAGE_CODES:
        return 'fail', f'usage error {code}: {error.get("message")}'
    mentioned = named_operands(error, text)
    if mentioned:
        return 'refused', f'{code}: names {", ".join(mentioned)}'
    if code in ENVIRONMENT_CODES:
        return 'refused', f'{code}: the interpreter cannot run it ({error.get("package") or code})'
    return 'fail', f'{code} names no operand of its own line: {error.get("message")}'


def scratch_dir(root):
    """A throwaway working directory with the repo's data directories symlinked in.

    The commands run here, not in the checkout: a README that writes `model.gguf` must
    not dirty the tree, and reading `verification/…` must still resolve to the committed
    fixtures. Only the directories a block actually names are linked.
    """
    scratch = Path(tempfile.mkdtemp(prefix='jdewitt-readme-'))
    return scratch


def link_paths(scratch, texts):
    """Symlink the top-level repo directories these commands name into the scratch dir."""
    wanted = set()
    for text in texts:
        for token in argv_of(strip_marker(text))[0] or []:
            head = token.split('/', 1)[0]
            if '/' in token and (ROOT / head).is_dir():
                wanted.add(head)
    for name in sorted(wanted):
        target = scratch / name
        if not target.exists():
            target.symlink_to(ROOT / name, target_is_directory=True)
    return sorted(wanted)


def tree_state():
    """`git status --porcelain` now, as a set: the run compares it before and after."""
    try:
        done = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain'],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return set()
    return {line for line in (done.stdout or '').splitlines() if line.strip()}


def audit(readme, run_commands=True):
    """The whole report: parse layer, run layer, markers and the promises in the text."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))  # the parser under audit, not an installed copy
    text = readme.read_text()
    env = child_env()
    rows, exempt_rows, failures = [], [], []
    shell_blocks = 0
    before = tree_state()
    scratch = scratch_dir(ROOT)
    try:
        ordered = [(block, commands_of(block)) for block in blocks(text)]
        link_paths(scratch, [command for _block, commands in ordered for _n, command, _m in commands])
        for (start, language, _body), commands in ordered:
            is_shell = language in SHELL_LANGS
            if is_shell and commands:
                shell_blocks += 1
            elif is_shell:
                rows.append({'block_line': start, 'language': language, 'commands': [],
                             'note': 'shell fence with no command'})
                continue
            elif commands:
                rows.append({'block_line': start, 'language': language, 'commands': [],
                             'note': 'not a shell fence: not run'})
                continue
            for number, command, carried in commands:
                marker = marker_of(command, carried)
                row = {'block_line': start, 'language': language, 'line': number,
                       'command': strip_marker(command)}
                note, argv = entry_and_argv(argv_of(strip_marker(command))[0] or [''])
                row['entry'] = note
                if marker:
                    marker['reason'] = marker.get('reason') or ''
                    if marker['kind'] not in EXEMPT_KINDS:
                        row.update(verdict='fail',
                                   why=f'exemption names an unknown kind {marker["kind"]!r}; '
                                       f'known: {", ".join(sorted(EXEMPT_KINDS))}')
                        failures.append(row)
                        rows.append(row)
                        continue
                    if not marker['reason']:
                        row.update(verdict='fail',
                                   why=f'exemption {marker["kind"]} gives no reason')
                        failures.append(row)
                        rows.append(row)
                        continue
                    row['exempt'] = {'kind': marker['kind'], 'reason': marker['reason']}
                    exempt_rows.append({'line': number, 'kind': marker['kind'],
                                        'reason': marker['reason'], 'command': row['command']})
                if is_cli_line(note):
                    problem = parse_problem(argv)
                    if problem:
                        row.update(verdict='fail', why=f'parse layer: {problem}')
                        failures.append(row)
                        rows.append(row)
                        continue
                    row['parse'] = 'ok'
                missing = promised_paths(argv_of(strip_marker(command))[0] or [])
                if missing:
                    row.update(verdict='fail',
                               why='names repository paths the tree does not carry: '
                                   + ', '.join(missing))
                    failures.append(row)
                    rows.append(row)
                    continue
                if row.get('exempt'):
                    heads = 'flags check out; not run: ' if row.get('parse') else 'not run: '
                    row.update(verdict='parse_ok' if row.get('parse') else 'exempt',
                               why=heads + f'{row["exempt"]["kind"]} — {row["exempt"]["reason"]}')
                    rows.append(row)
                    continue
                spoken = argv_of(strip_marker(command))[0] or []
                gates = delegated_gates()
                if gates and normalised(argv, note) in gates:
                    row.update(verdict='delegated',
                               why=f'gate_all declares {gates[normalised(argv, note)]}: its '
                                   f'green/tolerated table decides, this gate does not re-run it')
                    rows.append(row)
                    continue
                refused_to_run = unrunnable(spoken)
                if refused_to_run and not row.get('exempt'):
                    kind, why = refused_to_run
                    row.update(verdict='fail',
                               why=f'this gate will not run it ({why}): mark the line '
                                   f'`readme-verbatim: exempt {kind} — <reason>`')
                    failures.append(row)
                    rows.append(row)
                    continue
                if not run_commands:
                    row.update(verdict='parse_ok' if row.get('parse') else 'not_run',
                               why='--no-run')
                    rows.append(row)
                    continue
                rc, output = run(command, scratch, env)
                verdict, why = verdict_for(rc, output, command)
                row.update(verdict=verdict, why=why, exit=rc, output_tail=output.strip()[-600:])
                if verdict == 'fail':
                    failures.append(row)
                rows.append(row)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    dirt = sorted(tree_state() - before)
    report = {
        'readme': str(readme),
        'commit': commit(),
        'interpreter': sys.executable,
        'overlay': overlay_dir(),
        'shell_blocks': shell_blocks,
        'commands': rows,
        'exempt': exempt_rows,
        'failures': [{'line': row['line'], 'command': row['command'], 'why': row['why']}
                     for row in failures],
        'dirtied': dirt,
        'counts': {verdict: sum(1 for row in rows if row.get('verdict') == verdict)
                   for verdict in ('ok', 'refused', 'delegated', 'parse_ok', 'exempt',
                                   'fail', 'not_run')},
    }
    audited = sum(report['counts'][key] for key in ('ok', 'refused', 'delegated'))
    report['ok'] = (bool(failures) is False and bool(dirt) is False and audited > 0)
    if audited == 0 and not failures:
        report['why_not_ok'] = 'nothing ran: no shell command in the README is executable here'
    elif dirt:
        report['why_not_ok'] = 'a README command wrote into the checkout: ' + ', '.join(dirt)
    return report


def commands_of(block):
    """[(line, command, carried marker)] for one block, with the language check outside."""
    return logical_commands(block[2])


def main():
    parser = argparse.ArgumentParser(
        description='Run every fenced shell command in README.md: exit 0, or a typed '
                    'refusal naming its operand. Marked blocks are exempt from execution '
                    'but not from the parser.')
    parser.add_argument('--root', default=None,
                        help='checkout to audit (default: the one this script lives in)')
    parser.add_argument('--readme', default='README.md', help='path, relative to --root')
    parser.add_argument('--no-run', action='store_true',
                        help='parse layer only: what the live parser says about every line')
    parser.add_argument('--json', action='store_true', help='the report (the default)')
    arguments = parser.parse_args()
    global ROOT
    if arguments.root:
        ROOT = Path(arguments.root).resolve()
    report = audit((ROOT / arguments.readme), run_commands=not arguments.no_run)
    print(json.dumps(report, indent=2))
    if report['ok']:
        return 0
    return 2 if not report['failures'] and not report['dirtied'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
