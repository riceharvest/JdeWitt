# SPDX-License-Identifier: AGPL-3.0-or-later
"""The exact next command must run in the interpreter that produced this report.

Every report ends with the command an agent should run next. A hardcoded
``python`` resolves to whatever is first on PATH — on a workstation that is
often a system interpreter without this package, so the handoff fails at the
first step with an import error that looks like a broken tool. Emitting
``sys.executable`` makes the printed command the one that already worked.

The *form* matters as much as the interpreter: a bare ``jdewitt`` is a console
script that only exists in an installed environment, so a source checkout (the
way this tool is actually run for experiments) prints a command that fails with
127. Every line therefore goes through ONE resolver that records the module form
this process is running — ``<interpreter> -m jdewitt.cli`` — so a report can only
hand back a command this same installation can execute.
"""
from __future__ import annotations

import importlib.util
import shlex
import sys

ENTRY_MODULE = 'jdewitt.cli'

_ENTRY = None


def entry_point():
    """The module form this process runs, resolved once and recorded verbatim.

    ``importable`` is measured with ``find_spec`` (no module body is executed) so
    a caller can report whether the command it prints is reachable from here
    instead of asserting it.
    """
    global _ENTRY
    if _ENTRY is None:
        try:
            importable = importlib.util.find_spec(ENTRY_MODULE) is not None
        except (ImportError, ValueError):  # a broken/partial install is not a crash here
            importable = False
        _ENTRY = {'form': 'module', 'module': ENTRY_MODULE,
                  'interpreter': sys.executable or 'python',
                  'importable': importable}
    return dict(_ENTRY)


def module_command(module, *args):
    """Interpreter + module + args, using the interpreter running this process."""
    interpreter = sys.executable or 'python'
    return [interpreter, '-m', module, *[str(arg) for arg in args]]


def module_line(module, *args):
    """Shell-quoted form of :func:`module_command`."""
    return shlex.join(module_command(module, *args))


def cli_command(*args):
    """The jdewitt CLI under the current interpreter."""
    return module_command(ENTRY_MODULE, *args)


# The canonical spelling of a command that is RECORDED INSIDE a generated artifact.
#
# Two different jobs, and they need two different forms. A ``next_step`` printed at a
# terminal has to run in the interpreter that printed it, so it names that interpreter
# (the module docstring above is about exactly that). A command *stored in an artifact*
# has to be the same bytes whoever generated the artifact, so it may not name an
# interpreter at all: `release-matrix` run the uv way and run as
# ``/mnt/ssd/.../python -m jdewitt.cli`` must re-render ``matrix.json`` byte for byte,
# and while the recorded command carried ``sys.executable`` it did not. That is the same
# defect as an absolute host path in a board's scoring argv, one layer down: a generated
# artifact whose bytes depend on how it was generated is not reproducible.
ARTIFACT_PREFIX = ('uv', 'run', 'jdewitt')


def artifact_command(*args):
    """A command recorded inside an artifact: canonical, interpreter-free, re-runnable.

    The uv console form, tool name and no interpreter, is what every committed packet
    and matrix row already carries
    (``verification/p7-q3-4b/packet.json``, ``verification/releases/matrix.json``), so a
    generator emitting anything else is the thing that has to change, not the records.
    """
    return [*ARTIFACT_PREFIX, *[str(arg) for arg in args]]


def artifact_line(*args):
    """Shell-quoted form of :func:`artifact_command`."""
    return shlex.join(artifact_command(*args))


def canonical_command(line):
    """Re-render a command COPIED from a record into the one artifact-safe form.

    A generator that copies a command out of a packet or a reproduction record inherits
    whatever spelling that record used — ``python3 scripts/...``, ``/usr/bin/python3 -m
    jdewitt.cli ...``, a bare ``jdewitt ...``. Storing any of those in `matrix.json` makes
    the artifact's bytes a function of the box that wrote the record, so a copy is passed
    through here first: interpreter or console-script entry becomes ``uv run``, a
    ``-m jdewitt.cli`` becomes that same console form, a ``-m jdewitt.something`` keeps its
    module under ``uv run python -m``. Anything already canonical, and anything whose
    entry is not an interpreter or `jdewitt`, comes back unchanged — this rewrites the
    entry and never the arguments, so a command it does not recognise is left alone
    rather than approximated.
    """
    if not isinstance(line, str) or not line.strip():
        return line
    body, separator, tail = line.partition('  #')
    parts = shlex.split(body)
    if not parts:
        return line
    head, rest = parts[0], parts[1:]
    base = head.rsplit('/', 1)[-1]
    if tuple(parts[:3]) == ARTIFACT_PREFIX:
        rendered = parts
    elif head == 'jdewitt':
        rendered = [*ARTIFACT_PREFIX, *rest]
    elif base.startswith('python') or base == 'uv':
        if rest[:1] == ['-m'] and len(rest) > 1 and rest[1] == ENTRY_MODULE:
            rendered = [*ARTIFACT_PREFIX, *rest[2:]]
        elif rest[:1] == ['-m'] and len(rest) > 1 and rest[1].startswith('jdewitt'):
            rendered = ['uv', 'run', 'python', *rest]
        else:
            rendered = ['uv', 'run', 'python', *rest]
    else:
        return line
    rewritten = shlex.join(rendered)
    return f'{rewritten}  #{tail}' if separator else rewritten


# Which artifact metadata field a command's own reader needs. This is the one place
# that says "this command cannot apply to that artifact", so the advertisement, the
# refusal and the audit read the same table instead of guessing at each other. Only
# commands whose loader was read out of the module are listed; an unlisted command
# behaves exactly as before rather than inheriting a guess.
#
# Each row names the fields the command's own reader raises on, taken from that
# module: ``vocabremap.read_tokenizer`` wants ``tokenizer.ggml.tokens``, and
# ``vocab_delete`` additionally raises ``no tokenizer.ggml.token_type entry``
# (jdewitt/vocabdelete.py:752). ``vocab-repair`` is deliberately absent: its
# ``--revert`` path restores bytes from a sidecar and reads no token table, so a
# blanket requirement would refuse a revert that works.
METADATA_REQUIREMENTS = {
    'vocab-centroid': ('tokenizer.ggml.tokens',),
    'vocab-conjugate': ('tokenizer.ggml.tokens',),
    'vocab-delete': ('tokenizer.ggml.tokens', 'tokenizer.ggml.token_type'),
    'vocab-onset-orth': ('tokenizer.ggml.tokens',),
    'vocab-remap': ('tokenizer.ggml.tokens',),
    'grammar': ('tokenizer.ggml.tokens',),
}

# Commands whose own report can resolve the table against a vocabulary without a
# weights operand (`vocab-remap --list`). The repair sentence may only name a flag
# the command actually has, or it would advertise a line that refuses.
LIST_PROBE = ('vocab-remap',)

# Flags whose value is the artifact a next command reads or edits.
ARTIFACT_OPERANDS = ('--weights', '--artifact', '--gguf')

METADATA_CODE = 'ARTIFACT_METADATA_MISSING'

# An operand the emitter cannot supply. A line that still needs one is a template,
# and a template is honest only while it says so on the line: pasted literally, a
# `capture --model MODEL` fails with an error about a missing file, and the reader
# learns nothing about the one choice they still have to make. Every emitted line
# therefore carries the operands it wants (`UNRESOLVED:`) or the fact that it is
# not a jdewitt command at all (`EXTERNAL:`), and scripts/help_audit.py checks
# both directions mechanically instead of a reader eyeballing the output.
UNRESOLVED = 'UNRESOLVED'
EXTERNAL = 'EXTERNAL'

# The template vocabulary this project's emitters actually use for a value the
# user has to supply. Bare upper-case tokens are only placeholders when they are
# listed here, because `--quant Q6_K` is a real value and a rule keyed on
# "looks like shouting" would label it unresolved. A caps stem carrying a data
# extension (`RECORDS.pt`) is unambiguous and recognised without being listed.
PLACEHOLDER_NAMES = frozenset({
    'AXES', 'AXES.pt', 'AXIS', 'AXIS.pt', 'ART', 'ARTIFACT', 'ARTIFACT.gguf', 'BANK',
    'BASE', 'BASE.gguf', 'CHECKPOINT', 'DELTA', 'DELTA.gguf', 'DIR', 'EDITED',
    'HF-CHECKPOINT', 'MANIFEST', 'MODEL', 'OUTDIR', 'PLAN', 'PLAN.json', 'RECORDS',
    'RECORDS.pt',
    'RUN_OR_MANIFEST', 'SIDECAR', 'SPEC', 'SPEC.json', 'SUITE', 'SUITE.jsonl',
    'WORKDIR', 'llama-server',
})

# Extensions that make `<STEM>.<ext>` a data file. An upper-case stem over one of
# these is a template; `Q6_K`, `F16` and `AUTO` carry none and cannot false-match.
DATA_EXTENSIONS = frozenset({'pt', 'gguf', 'json', 'jsonl', 'npz', 'safetensors',
                             'bin', 'csv', 'txt', 'npy'})

_FIELDS = {}


def artifact_fields(artifact):
    """The GGUF header's metadata field names; no tensor is read. Cached per path.

    ``None`` means "not answerable" (absent, unreadable, not a GGUF, or gguf-py not
    installed). That is deliberately different from an empty set: a preflight that
    cannot measure must not report a missing field, because the next step would then
    be to "fix" an artifact nobody looked at.
    """
    path = str(artifact)
    if path in _FIELDS:
        return _FIELDS[path]
    try:
        from gguf import GGUFReader
        fields = set(GGUFReader(path).fields)
    except Exception:
        fields = None
    _FIELDS[path] = fields
    return fields


def missing_metadata(artifact, command):
    """Fields ``command`` needs that ``artifact`` does not carry (empty when unknown)."""
    required = METADATA_REQUIREMENTS.get(command)
    if not required or artifact is None:
        return []
    fields = artifact_fields(artifact)
    if fields is None:
        return []
    return [name for name in required if name not in fields]


def artifact_gap(artifact, command):
    """``(path, missing)`` for the first artifact that lacks a required field, else None.

    ``--artifact`` is repeatable on ``vocab-remap``, so the operand can arrive as a
    list. The gap is then reported against the file that has it, never against the
    list, because the fix is a different path and not a different flag.
    """
    for operand in (artifact if isinstance(artifact, (list, tuple)) else (artifact,)):
        missing = missing_metadata(operand, command)
        if missing:
            return str(operand), missing
    return None


def metadata_repair(command, missing, artifact):
    """What to do about it, in one sentence a caller can act on.

    The fix names a flag only when the command has it: ``--list`` exists on
    ``vocab-remap`` and not on the row writers, and a repair that suggests a flag the
    parser rejects would be the same defect one step further along.
    """
    repair = (f'point --weights/--artifact/--gguf at a GGUF whose header carries '
              f'{" and ".join(missing)} ({artifact} does not)')
    if command in LIST_PROBE:
        repair += f', or run `{command} --list` against a vocabulary that has them'
    return repair


def line_command(line):
    """The jdewitt subcommand a resolved next line runs, or None."""
    if not isinstance(line, str):
        return None
    parts = shlex.split(line.split('  #', 1)[0])
    try:
        index = parts.index('-m')
    except ValueError:
        return None
    return parts[index + 2] if len(parts) > index + 2 else None


def line_artifact(line):
    """The artifact path a resolved next line names on an artifact operand, or None."""
    if not isinstance(line, str):
        return None
    parts = shlex.split(line.split('  #', 1)[0])
    for index, part in enumerate(parts):
        if part in ARTIFACT_OPERANDS and index + 1 < len(parts):
            return parts[index + 1]
    return None


def line_blocker(line):
    """None when the line can run against the artifact it names, else the named block.

    ``{'code', 'command', 'artifact', 'missing', 'message', 'repair'}``: the field
    that is absent, the file that lacks it, and what to do. A line whose artifact is
    absent, unreadable or unknown to gguf-py returns None — see :func:`artifact_fields`.
    """
    gap = artifact_gap(line_artifact(line), line_command(line))
    if gap is None:
        return None
    command, (artifact, missing) = line_command(line), gap
    return {'code': METADATA_CODE, 'command': command, 'artifact': artifact,
            'missing': missing,
            'message': f'{command} reads {" and ".join(missing)} from {artifact}, which that '
                       f'artifact does not carry, so the command cannot run on it',
            'repair': metadata_repair(command, missing, artifact)}


def with_requirement(line):
    """A next line, annotated with the artifact field its own operand cannot supply.

    The note goes AFTER the quoted command (:func:`with_comment` keeps it out of
    argv), so the line still parses and still runs. What it no longer does is promise
    a command that will refuse the moment it is pasted: the missing field and the fix
    are on the same line as the command. A line with no blocker comes back unchanged.
    """
    blocker = line_blocker(line)
    if blocker is None:
        return line
    return with_comment(line, f'needs {", ".join(blocker["missing"])}, which '
                              f'{blocker["artifact"]} does not carry: {blocker["repair"]}')


def require_metadata(artifact, command):
    """The typed refusal for a command whose artifact lacks a field it reads.

    Called before the command's own loader, which would otherwise raise a bare
    ``ValueError`` that the CLI flattens to INPUT_ERROR — an agent cannot branch on
    that and a user cannot tell a missing field from a bad flag.
    """
    gap = artifact_gap(artifact, command)
    if gap is None:
        return
    artifact, missing = gap
    from .errors import EditRefused
    raise EditRefused(METADATA_CODE,
                      f'{command} reads {" and ".join(missing)} from {artifact}, which that '
                      f'artifact does not carry. {metadata_repair(command, missing, artifact)}')


def cli_line(*args):
    """Shell-quoted jdewitt CLI command under the current interpreter.

    Every next line in this project goes through here, so this is also the one
    place that decides what the line says about itself: an operand the emitter
    could not supply is named on the line (see :func:`mark_placeholders`), and a
    line whose artifact operand cannot satisfy its command comes back with that
    requirement named too (see :func:`with_requirement`). Resolving a next command
    includes saying whether this artifact can carry it out and what the reader
    still has to bring.
    """
    return with_requirement(mark_placeholders(shlex.join(cli_command(*args))))


def module_form(line):
    """Re-render a bare `jdewitt ...` console-script line as the module form.

    A sub-module that builds its own command string can print the console-script
    spelling, which does not exist in a source checkout (exit 127). The argv is
    already right — only the entry needs pinning — so the line is re-rendered here
    instead of being rejected. Anything that is not a bare `jdewitt` line comes back
    unchanged, including a line already in the module form.
    """
    if not isinstance(line, str):
        return line
    parts = shlex.split(line.split('  #', 1)[0])
    if parts and parts[0] == 'jdewitt':
        return cli_line(*parts[1:])
    return line


def contract_command(step, workdir, artifact=None, **options):
    """The exact `route` command for one stage, quoted for this interpreter.

    The contract block of a route report must hand back a command that runs HERE,
    so it goes through the same resolver as every other next line rather than
    being written as prose. ``artifact`` adds the ``--gguf`` the first step needs;
    later steps read it from the state file, so passing it again would be noise.
    A None/False option is dropped, a True option becomes a bare flag, and every
    other value is quoted (a placeholder like ``RECORDS.pt`` stays one argv item).
    """
    args = ['route', '--workdir', str(workdir)]
    if artifact is not None:
        args.extend(['--gguf', str(artifact)])
    args.append(step)
    for key, value in options.items():
        if value is None or value is False:
            continue
        flag = '--' + key.replace('_', '-')
        if value is True:
            args.append(flag)
        else:
            args.extend([flag, str(value)])
    return cli_line(*args)


def note(line, text):
    """``line`` plus ``text`` as a shell comment, keeping it OUT of the argv.

    ``shlex.join`` would quote a trailing ``#`` into an argument, so the note is
    appended after the quoted command instead of being passed to it. A line that
    already carries a note keeps it: two notes on one line are two facts, and the
    second one used to silently replace the first.
    """
    if not text:
        return line
    command, _, existing = line.partition('  # ')
    return f'{command}  # {existing}; {text}' if existing else f'{command}  # {text}'


def with_comment(line, comment):
    """A next line plus its human note, kept OUT of the argv."""
    return note(line, comment)


def is_placeholder(token):
    """True when an argv item is a value the emitter itself could not supply."""
    text = str(token)
    if len(text) > 2 and text.startswith('<') and text.endswith('>'):
        return True
    if text in PLACEHOLDER_NAMES:
        return True
    stem, _, extension = text.rpartition('.')
    return bool(stem) and extension in DATA_EXTENSIONS and not any(
        character.islower() for character in stem)


def placeholders(line):
    """The placeholder operands a line still needs, in argv order, without repeats."""
    if not isinstance(line, str):
        return []
    try:
        argv = shlex.split(line.split('  #', 1)[0])
    except ValueError:
        return []
    found = []
    for token in argv[1:]:
        if is_placeholder(token) and token not in found:
            found.append(token)
    return found


def annotated(line):
    """The note text a resolved line carries, without the argv."""
    return line.split('  # ', 1)[1] if isinstance(line, str) and '  # ' in line else ''


def labelled(line, marker):
    """True when any note on the line starts with ``marker``.

    A line can carry two notes (what it needs and what it is), and the label is read
    from whichever one states it rather than from only the first: an emitter that
    annotates a template and then labels it out of band must not lose the label.
    """
    return any(segment.strip().startswith(marker) for segment in annotated(line).split(';'))


def mark_placeholders(line):
    """A next line labelled with the operands its reader still has to supply.

    The label goes after the quoted command, so the line still splits into argv
    and still runs the moment the operands are filled in. What it stops doing is
    pretending to be a command: `capture --model MODEL` told nobody that MODEL was
    the one thing standing between them and a capture.
    """
    if not isinstance(line, str) or labelled(line, UNRESOLVED):
        return line
    needed = placeholders(line)
    if not needed:
        return line
    return note(line, f'{UNRESOLVED}: this line is a template, not a run -- supply '
                      f'{", ".join(needed)} first')


def environment_line(command, action):
    """A next step that runs outside jdewitt, labelled as such.

    A preflight may hand back `python -m pip install gguf`: a real command, and not
    one this project can dispatch. Emitting it unlabelled is why an audit that
    checks "every next line is a command this parser accepts" went red on a line
    that was correct — and labelling it is also what keeps the next reader from
    treating an install as the next stage of a route.
    """
    return note(str(command), f'{EXTERNAL}: not a jdewitt command, it changes this '
                              f'interpreter -- {action}')


def script_line(script, *args):
    """Interpreter + a repository script, using the interpreter running this process.

    Same rule as :func:`cli_line`: a bare ``python`` is whatever PATH resolves to,
    which is frequently an interpreter without this project's dependencies. The
    script is emitted as given (relative to the repository root the report belongs
    to), only the interpreter is pinned.
    """
    return mark_placeholders(
        shlex.join([sys.executable or 'python', str(script), *[str(arg) for arg in args]]))


def destructive_revert(edited, sidecar, *, undoes=None):
    """The undo line as a labelled, deliberately out-of-band offer.

    ``gguf-revert`` restores the pre-patch bytes AND consumes the sidecar, so a
    reader who pastes a printed chain in order reverts the work that chain just
    produced and cannot put it back. That is why it is not in ``commands``: it is
    returned here with what it destroys named, and running it is a decision.
    """
    return {
        'command': cli_line('gguf-revert', edited, sidecar),
        'destructive': True,
        'effect': ('restores the pre-patch bytes of the artifact and CONSUMES the revert '
                   'sidecar: the edit is gone and the sidecar cannot be replayed'),
        'undoes': str(undoes or edited),
        'run_only_to': 'abandon the edit',
        'safe_to_ignore': True,
    }


def edited_artifact_next(source, edited, sidecar=None, unfitted=None, include_revert=False):
    """The non-destructive inspect -> diff chain a weight-editing command hands back.

    ``unfitted`` is the command that still has to run when the edited artifact
    does not exist yet (a dry run), so the chain is executable either way: every
    line names concrete paths and every positional argument the target parser
    requires. The revert is NOT in the chain (see :func:`destructive_revert`);
    a caller that wants it inline must pass ``include_revert=True``, which exists
    so a test or an explicit scripted undo can ask for it by name.
    """
    steps = []
    if unfitted:
        steps.append(unfitted)
    steps.append(cli_line('gguf-inspect', edited))
    if source:
        steps.append(cli_line('gguf-tensor-diff', source, edited))
    if sidecar and include_revert:
        steps.append(cli_line('gguf-revert', edited, sidecar))
    return steps
