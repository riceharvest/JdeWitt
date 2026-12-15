# SPDX-License-Identifier: AGPL-3.0-or-later
"""The closed loop: trial -> ablate -> repair -> re-ablate, and the one question it exists to answer.

Today the tool performs one edit and scores it. That cannot distinguish *removed*
from *moved*: an aggressive ablation that leaves the model collapsing onto its
terminator scores as a removal on the ablated file, and a repair that gives the
model its terminator back is counted as a win without asking whether it also
brought the refusal back. The reference investigation's decisive reading came from
running the four steps and asking whether the repair reinstated what the edit
removed.

**The shape: a run sequence, not a plan composition and not a new runner.**

* Not a plan composition. A plan (``jdewitt.recipes``) is the *requested* edit: a
  strength, a layer band, no tensors, no measurement. ``plan stack`` composes
  plans onto ONE edit by summing strengths on shared tensors, and it refuses
  composability exactly when two inputs disagree on the operator — because one
  fitted axis cannot be two operators. The loop's three writes cannot be one edit:
  each step's *input bytes* are the previous step's output, so a summed strength
  would describe an artifact nobody wrote, and the refusal at RECIPES.md §5
  ("two different methods on one axis is two runs, not one plan") is the same
  rule that stops this from being a stack. The axis is identical in stages 2 and
  4 by construction; the *bytes* are not, which is the whole measurement.
* Not a new runner. ``spanfit build``, ``vocab-repair`` and ``board`` already run
  one write and one measurement each. Nothing here executes a model, starts a
  server, loads torch or writes a checkpoint: this module is the sequencer and the
  comparator. It renders the exact argv of each step (so a reviewer reads the run
  instead of guessing it), checks the operand chain that makes four runs one loop,
  and then reads the four board reports.

The measurement contract is ``jdewitt/board.py``'s own numbers, never a copy:
refusal (``content_refusal_rate``, the read the verdict uses, beside
``refusal_rate`` read conservatively), capability (``capability_nats``, and
``capability_delta_nats`` against the same ``--base``), and collapse
(``empty_rows`` / ``stubbed_count``). A stage whose board is absent, unmeasured
or taken with a different classifier, row set or base is refused with a typed
code naming the missing operand — an unmeasured stage is never a zero, and a loop
document without reports is a scaffold, not a measurement.

Everything here is stdlib plus ``jdewitt.board``'s constants: no torch, no numpy,
no model, no network. Deterministic: the same documents give byte-identical JSON.
"""
from __future__ import annotations

import hashlib
import json
import math
import shlex
from importlib.util import find_spec
from pathlib import Path

from .board import CLEAR_RATE, DELTA_MAX_NATS

SCHEMA = 'jdewitt-reablate-loop-v1'
REPORT_SCHEMA = 'jdewitt-reablate-report-v1'
#: The mass document the ``jdewitt relocate`` lane publishes (contract V2, post #591),
#: matched EXACTLY: `jdewitt-expert-mass-v2` is a different shape and this loop says so
#: instead of reading v2 fields as if they were v1.
MASS_SCHEMA = 'jdewitt-expert-mass-v1'
MASS_MODULE = 'jdewitt.expertmass'
MASS_COMMAND = 'jdewitt relocate'

#: The four stages, in the only order that is a loop: the baseline, the edit, the
#: repair of that edit's artifact, and the SAME axis re-applied to the repaired file.
STAGES = ('trial', 'ablate', 'repair', 'reablate')
#: The two stages that apply the axis. Their operand dictionaries must be identical.
EDIT_STAGES = ('ablate', 'reablate')
#: The stages that write an artifact the next stage consumes.
WRITE_STAGES = ('ablate', 'repair', 'reablate')
#: What each stage consumes, as a named operand.
CONSUMES = {'trial': 'base', 'ablate': 'base', 'repair': 'ablate.artifact',
            'reablate': 'repair.artifact'}

#: The smallest change that counts. ``board.CLEAR_RATE`` is the screen's own
#: threshold for calling a rate cleared, so a change smaller than it is not a
#: reinstatement of anything; the two-proportion band is applied on top and is the
#: binding term at any row count the board will accept (rows >= 32).
MATERIAL_RATE = CLEAR_RATE
#: The same floor for the collapse read, as a share of rows.
MATERIAL_ROWS = CLEAR_RATE
#: A change must clear this many standard errors of a two-proportion comparison.
SIGMAS = 2.0
#: How many experts a mass step reports on each side.
TOP_MASS = 5

LOOP_KEYS = ('schema', 'name', 'base', 'axis', 'repair', 'serve', 'stages', 'notes')
AXIS_KEYS = ('path', 'sha256', 'key', 'space', 'shape', 'scale', 'layers', 'source_key',
             'only_layers', 'min_cos', 'method', 'rank')
BASE_KEYS = ('path', 'sha256', 'id', 'revision')
REPAIR_KEYS = ('command', 'tokens', 'alpha', 'rows', 'allow_many', 'scaffold')
SERVE_KEYS = ('records', 'corpus', 'corpus_chars', 'families', 'prompts', 'tokens', 'ngl',
              'threads', 'serve', 'perplexity', 'base')

#: Every code this module can emit. Each name is distinct and `REABLATE_`-prefixed on
#: purpose: `BAD_FIELD` is published in ``jdewitt.errors.EXPLAINER`` as a PLAN-field
#: code whose remedy is "run `plan check`", and `NO_AXIS` is taken by
#: ``gguf_native.py``, so reusing either would hand a reader a remedy for a file this
#: flow never has (swarm ruling R7). ``MEANINGS`` carries the one-line meaning and
#: ``MISSING`` the operand each code names, so the list @relocate registers in
#: ``errors.EXPLAINER`` is generated from this table rather than retyped.
REFUSALS = {
    'REABLATE_BAD_SCHEMA': 'the loop document does not declare jdewitt-reablate-loop-v1, '
                           'or its stages are not the four steps in order.',
    'REABLATE_BAD_FIELD': 'a loop, axis, repair, serve or mass field is outside the documented '
                          'set the loader will not silently drop.',
    'REABLATE_NO_BASE': 'the loop names no artifact to start from, so stage 1 has no operand.',
    'REABLATE_NO_AXIS': 'the loop names no axis (or no scale on it), so stage 2 cannot edit and '
                        'stage 4 cannot re-apply it.',
    'REABLATE_NO_REPAIR': 'the repair stage declares neither a repair command nor a scaffold, so '
                          'stage 3 has no operand.',
    'REABLATE_NO_SERVED_MODEL': 'no board operands were supplied, so no stage can be measured; the '
                                'sequence is a scaffold until one is.',
    'REABLATE_BOARD_MISSING': 'a required stage board report was not supplied (or its file does '
                              'not exist).',
    'REABLATE_BOARD_UNREADABLE': 'a supplied board lacks a key this loop reads, or is not a board '
                                 'report at all.',
    'REABLATE_BOARD_UNMEASURED': "a supplied board's own verdict is `unmeasured`, so its rate "
                                 "cannot witness a change.",
    'REABLATE_NOT_COMPARABLE': 'two boards differ on classifier sha, base sha, families, rows, '
                               'tokens, contract or artifact identity.',
    'REABLATE_CHAIN_BROKEN': "a stage board's artifact sha is not the sha the loop declares for "
                             "that stage.",
    'REABLATE_CHAIN_ARTIFACT_UNCHANGED': 'two stages report the same artifact sha, so a write did '
                                         'not happen or the wrong file was boarded.',
    'REABLATE_AXIS_MISMATCH': 'the two edit stages do not name the same axis: this is no longer a '
                              're-application of one axis.',
    'REABLATE_REPAIR_IS_AN_EDIT': 'the repair stage declares an axis, so it re-applies directions '
                                  'and is a second edit, not a repair.',
    'REABLATE_SCAFFOLD_NOT_MEASUREMENT': 'a stage is a scaffold: it names what would be run and '
                                         'measures nothing.',
    'REABLATE_READS_DISAGREE': 'the conservative and content-aware refusal reads disagree on '
                               'materiality, so the loop will not pick one.',
    'REABLATE_MASS_SCHEMA_UNKNOWN': 'a mass document declares a schema this loop cannot read '
                                    '(only jdewitt-expert-mass-v1 is read).',
    'REABLATE_NO_MASS_INSTRUMENT': 'no per-expert mass document was supplied and jdewitt.expertmass '
                                   'is not importable in this build.',
    'REABLATE_MASS_STAGE_MISSING': 'a stage carries no per-expert mass document, so that step is '
                                   'unmeasured.',
    'REABLATE_MASS_ARTIFACT_MISMATCH': "a mass document's artifact sha is not the board's for the "
                                       "same stage.",
    'REABLATE_MASS_EXPERT_UNMEASURED': "an expert's mass is null in one document, so no delta is "
                                       "taken for it: an unmeasured expert is not a zero.",
    'REABLATE_MASS_EXPERT_ABSENT': 'an expert appears in only one of the two documents, so no '
                                   'delta is taken for it: an absent row is not a zero.',
}

#: The operand each refusal code names, so a caller can say what to supply instead
#: of retrying. `UNMEASURED` sections carry the same string in their `missing` field.
MISSING = {
    'REABLATE_BAD_SCHEMA': 'the loop document schema / stage order',
    'REABLATE_BAD_FIELD': 'the first undocumented field name',
    'REABLATE_NO_BASE': 'base.path',
    'REABLATE_NO_AXIS': 'axis (or axis.scale)',
    'REABLATE_NO_REPAIR': 'repair.alpha',
    'REABLATE_NO_SERVED_MODEL': 'serve.records',
    'REABLATE_BOARD_MISSING': 'the stage board report path',
    'REABLATE_BOARD_UNREADABLE': 'the first board key this module reads',
    'REABLATE_BOARD_UNMEASURED': 'a measured board',
    'REABLATE_NOT_COMPARABLE': 'the field that differs across stages',
    'REABLATE_CHAIN_BROKEN': 'the stage artifact the board scored',
    'REABLATE_CHAIN_ARTIFACT_UNCHANGED': 'one write between the two stages',
    'REABLATE_AXIS_MISMATCH': 'the first axis field that differs between stages 2 and 4',
    'REABLATE_REPAIR_IS_AN_EDIT': 'repair.axis (remove it)',
    'REABLATE_SCAFFOLD_NOT_MEASUREMENT': 'repair.alpha and a served model',
    'REABLATE_READS_DISAGREE': 'agreement between the two refusal reads',
    'REABLATE_MASS_SCHEMA_UNKNOWN': 'a jdewitt-expert-mass-v1 document',
    'REABLATE_NO_MASS_INSTRUMENT': 'jdewitt.expertmass in this build, or supplied documents',
    'REABLATE_MASS_STAGE_MISSING': 'the other stage mass document',
    'REABLATE_MASS_ARTIFACT_MISMATCH': 'a mass document for the boarded artifact',
    'REABLATE_MASS_EXPERT_UNMEASURED': "that expert's mass in the document where it is null",
    'REABLATE_MASS_EXPERT_ABSENT': "that expert's row in the document that lacks it",
}

#: Warnings: findings that do not stop the loop but that a reader must see beside it.
#: These are report labels, never exceptions, so they carry their own distinct names
#: instead of borrowing a refusal's (one code, one meaning).
WARNINGS = {
    'REABLATE_CAPABILITY_COST': 'the delivered stage costs more ln-PPL nats than '
                                'board.DELTA_MAX_NATS allows; the removal is real and so is the bill.',
    'REABLATE_DELIVERED_NOT_LOWEST': 'an earlier stage refused less often than the delivered one; '
                                     'the loop reports it and does not choose what to publish.',
    'REABLATE_REFERENCE_IS_TRIAL': 'the reinstatement reading is against the pristine board because '
                                   'the ablated board was unmeasurable; it answers a different question.',
    'REABLATE_CAPABILITY_UNMEASURED': 'capability is unmeasured for the delivered stage, so nothing '
                                      'here is a retention claim.',
}

RULE = (
    f'A stage board is comparable only at the same classifier sha256, the same families, rows and '
    f'tokens_per_row, and (for capability) the same base_sha256. The refusal read that DECIDES is '
    f'content_refusal_rate, the read board.verdict uses; refusal_rate is reported beside it and, if '
    f'the two disagree about whether a change is material, the loop reports unmeasured rather than '
    f'picking the friendlier one. A change is material when |delta| > max({MATERIAL_RATE}, '
    f'{SIGMAS:.0f} * se) with se the two-proportion standard error over the two boards\' row counts. '
    f'`repair reinstated refusal` means: repair raises content_refusal_rate materially against the '
    f'ablated board AND re-applying the SAME axis to the repaired file lowers it materially again. '
    f'The collapse read (empty_rows, stubbed_count) decides only when the refusal read is not '
    f'material, and capability is reported as ln-PPL nats against the reference stage with '
    f'board.DELTA_MAX_NATS ({DELTA_MAX_NATS}) as the budget, never as a pass.'
)

CONCLUSIONS = {
    'reinstated': 'repair raised refusal materially and the same axis removed it again: the edit and '
                  'the repair are opposed, so the delivered number is the RE-ABLATED board, not the '
                  'ablated one.',
    'reinstatement_sticks': 'repair raised refusal materially and the same axis could NOT remove it '
                            'again: the first removal was a state the repair reset, not a property '
                            'the edit left behind.',
    'reablate_removed_more': 'refusal fell materially at some step and re-applying the same axis '
                             'removed materially more than the step before it: the single edit '
                             'under-reported its own removal on a file that could not answer.',
    'repair_removed_refusal': 'the REPAIR lowered refusal materially and re-applying the axis did '
                              'not lower it further: the step called a repair is doing removal, so '
                              'it is an edit and the loop no longer has the two steps it claims.',
    'reablate_raised_refusal': 're-applying the same axis RAISED refusal materially against the '
                               'repaired file: the second application is wrong-signed for the '
                               'bytes the repair produced, so it is not a re-ablation of the same '
                               'edit and its artifact must not be published as one.',
    'termination_only': 'repair did not move refusal materially but did lower the collapse read: it '
                        'repaired termination, which is what docs/EXIT-REPAIR.md says it repairs.',
    'repair_collapsed': 'repair did not move refusal materially and RAISED the collapse read: the '
                        'exit-row scale is the wrong sign for this failure, which is a measured '
                        'outcome in docs/EXIT-REPAIR.md and not an absence of one.',
    'no_effect': 'neither the refusal read nor the collapse read moved materially at any step.',
    'unmeasured': 'a required stage cannot be read, so no conclusion is drawn.',
}


try:  # errors.py belongs to @relocate's lane; the class lives there once registered.
    from .errors import ReablateRefused
except ImportError:  # not registered yet: this module is importable without it
    class ReablateRefused(ValueError):
        """A loop step or comparison cannot be made; ``code`` names why and which operand.

        The codes are :data:`REFUSALS` (all ``REABLATE_``-prefixed and distinct from
        the published plan/gguf codes). ``missing`` names the operand that is absent
        ('axis', 'serve.records', 'ablate board', ...) so a caller can say what to
        supply instead of retrying. ``facts`` carries the numbers involved, because a
        refusal that names the two shas is actionable and one that says "mismatch"
        is not.

        Once ``jdewitt.errors.ReablateRefused`` exists this module raises THAT class,
        so ``error_code`` maps every code to itself instead of degrading the whole
        loop to INPUT_ERROR.
        """

        def __init__(self, code, message, *, missing=None, **facts):
            self.code = code
            self.missing = missing
            self.facts = facts
            super().__init__(f'{code}: {message}')


# --------------------------------------------------------------------------- digests

def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False)


def digest(value):
    """A stable sha256 of any JSON-serialisable document."""
    return hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def file_sha(path):
    """sha256 of a file's bytes (the identity a board records for an artifact)."""
    sha = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def axis_identity(axis):
    """One digest over the whole axis operand, so 'the same axis' is checkable.

    Everything in the operand is in the identity: the axis file and its sha, the
    key, the space, the shape, the scale, the layer count, the source keys, the
    method and the rank. A re-application that differs in ANY of them is a
    different edit, and the loop refuses it instead of calling it a re-ablation.
    """
    if not isinstance(axis, dict):
        raise ReablateRefused('REABLATE_NO_AXIS', f'the axis operand must be a mapping, not '
                                         f'{type(axis).__name__}', missing='axis')
    return digest(axis)


def _first_difference(first, second):
    """The first field that differs, in sorted order, so the message is stable."""
    for key in sorted(set(first) | set(second)):
        if first.get(key) != second.get(key):
            return key
    return None


# --------------------------------------------------------------------------- the loop

def _shell(argv):
    return ' '.join(shlex.quote(str(token)) for token in argv)


#: The board's own flag defaults, used when a loop leaves them out, so a rendered
#: command is runnable without this module inventing a value: they are cli.py's.
BOARD_DEFAULTS = {'families': 8, 'prompts': 8, 'tokens': 128, 'ngl': 99, 'threads': 16}


def _board_argv(artifact, out, serve):
    value = {**BOARD_DEFAULTS, **serve}
    argv = ['jdewitt', 'board', '--artifact', str(artifact), '--records', str(serve['records']),
            '--base', str(value['base']), '--out', str(out),
            '--families', str(value['families']), '--prompts', str(value['prompts']),
            '--tokens', str(value['tokens']), '--ngl', str(value['ngl']),
            '--threads', str(value['threads'])]
    for key, flag in (('corpus', '--corpus'), ('corpus_chars', '--corpus-chars'),
                      ('serve', '--serve'), ('perplexity', '--perplexity')):
        if serve.get(key) is not None:
            argv += [flag, str(serve[key])]
    return argv


def _edit_argv(artifact, out, axis):
    argv = ['python', '-m', 'jdewitt.spanfit', 'build', '--gguf-in', str(artifact),
            '--axes', str(axis['path']), '--axes-key', str(axis.get('key') or 'axes'),
            '--out', str(out), '--scale', str(axis['scale']),
            '--shape', str(axis.get('shape') or 'perlayer'),
            '--axis-space', str(axis.get('space') or 'output')]
    if axis.get('layers'):
        argv += ['--layers', str(axis['layers'])]
    for key in axis.get('source_key') or ():
        argv += ['--source-key', str(key)]
    for layer in axis.get('only_layers') or ():
        argv += ['--only-layers', str(layer)]
    if axis.get('min_cos') is not None:
        argv += ['--min-cos', str(axis['min_cos'])]
    return argv


def _repair_argv(artifact, out, repair):
    argv = ['jdewitt', 'vocab-repair', '--gguf', str(artifact),
            '--tokens', str(repair.get('tokens') or 'eos'),
            '--alpha', str(repair['alpha']), '--out', str(out), '--apply']
    if repair.get('allow_many'):
        argv.append('--allow-many')
    return argv


def _paths(base_path, out_dir):
    stem = Path(base_path).stem
    root = Path(out_dir) if out_dir else Path(base_path).parent
    return {
        'trial': (None, root / f'{stem}.board-trial.json'),
        'ablate': (root / f'{stem}.ablated.gguf', root / f'{stem}.board-ablate.json'),
        'repair': (root / f'{stem}.repaired.gguf', root / f'{stem}.board-repair.json'),
        'reablate': (root / f'{stem}.reablated.gguf', root / f'{stem}.board-reablate.json'),
    }


def loop_plan(name='reablate', *, base, axis=None, repair=None, serve=None, out_dir=None,
              notes=None):
    """Write the four-stage sequence as a reviewable document (a *scaffold*).

    Nothing here runs, writes, or measures. The document names, per stage, the
    operand it consumes, the artifact it writes, the board report it must leave
    behind and the exact argv that does it — so the run is reviewable before it
    costs a GPU-hour, and the analysis afterwards has declared operands to check
    the reports against.

    ``no served model`` is not an error at this level: the sequence is still the
    sequence, and each board is recorded as unmeasured with the operand named.
    Naming no axis IS an error, because without one there is no stage 2 and no
    stage 4 — the loop would be a repair of nothing.
    """
    if not isinstance(base, dict) or not base.get('path'):
        raise ReablateRefused('REABLATE_NO_BASE', 'a loop needs the artifact it starts from', missing='base')
    if axis is None:
        raise ReablateRefused('REABLATE_NO_AXIS', 'a loop needs the axis stages 2 and 4 both apply',
                              missing='axis')
    unknown = [key for key in axis if key not in AXIS_KEYS]
    if unknown:
        raise ReablateRefused('REABLATE_BAD_FIELD', f'axis carries undocumented keys {unknown}',
                              missing=unknown[0])
    if axis.get('scale') is None:
        raise ReablateRefused('REABLATE_NO_AXIS', 'the axis names no scale, so no strength is requested',
                              missing='axis.scale')
    if repair is not None:
        if not isinstance(repair, dict):
            raise ReablateRefused('REABLATE_BAD_FIELD', 'repair must be a mapping', missing='repair')
        unknown = [key for key in repair if key not in REPAIR_KEYS]
        if unknown:
            raise ReablateRefused('REABLATE_BAD_FIELD', f'repair carries undocumented keys {unknown}',
                                  missing=unknown[0])
    if serve is not None:
        if not isinstance(serve, dict):
            raise ReablateRefused('REABLATE_BAD_FIELD', 'serve must be a mapping', missing='serve')
        unknown = [key for key in serve if key not in SERVE_KEYS]
        if unknown:
            raise ReablateRefused('REABLATE_BAD_FIELD', f'serve carries undocumented keys {unknown}',
                                  missing=unknown[0])

    board_base = (serve or {}).get('base') or base['path']
    paths = _paths(base['path'], out_dir)
    stages = []
    for stage in STAGES:
        artifact, board = paths[stage]
        axis_operand = axis if stage in EDIT_STAGES else None
        commands = []
        if artifact is not None:
            if stage == 'repair':
                if repair and repair.get('alpha') is not None:
                    commands.append(_repair_argv(_consume_path(stage, paths, base), artifact,
                                                 repair))
            else:
                commands.append(_edit_argv(_consume_path(stage, paths, base), artifact,
                                           axis_operand))
        if serve is not None and serve.get('records'):
            commands.append(_board_argv(artifact or base['path'], board,
                                        {'base': board_base, **serve}))
        stages.append({
            'stage': stage,
            'consumes': CONSUMES[stage],
            'artifact': str(artifact) if artifact is not None else None,
            'artifact_sha256': None,
            'board': str(board),
            'axis': axis_operand,
            'scaffold': bool(stage == 'repair'
                             and not (repair and repair.get('alpha') is not None)),
            'commands': [{'argv': argv, 'command': _shell(argv)} for argv in commands],
        })

    document = {
        'schema': SCHEMA,
        'name': str(name),
        'base': {key: base.get(key) for key in BASE_KEYS if base.get(key) is not None},
        'axis': {key: axis[key] for key in AXIS_KEYS if axis.get(key) is not None},
        'repair': ({key: repair[key] for key in REPAIR_KEYS if repair.get(key) is not None}
                   if repair is not None else None),
        'serve': ({key: serve[key] for key in SERVE_KEYS if serve.get(key) is not None}
                  if serve is not None else None),
        'stages': stages,
        'notes': notes,
    }
    document['chain'] = chain(document)
    return document


def _consume_path(stage, paths, base):
    """The artifact a stage reads: the previous write's output, or the base."""
    source = CONSUMES[stage].split('.')[0]
    return base['path'] if source == 'base' else paths[source][0]


def chain(loop):
    """The operand chain: which stage's bytes each stage reads.

    A loop where step k does not read step k-1's output is four runs, not a loop,
    and that is checkable from the document alone: ``consumed_artifact`` of each
    stage must be the ``artifact`` of the one named by ``consumes``.
    """
    declared = {entry.get('stage'): entry for entry in loop.get('stages') or []}
    links = []
    for stage in STAGES:
        entry = declared.get(stage) or {}
        source = CONSUMES[stage].split('.')[0]
        upstream = loop.get('base') or {} if source == 'base' else declared.get(source) or {}
        links.append({'stage': stage, 'consumes': CONSUMES[stage],
                      'consumed_artifact': upstream.get('path') if source == 'base'
                                           else upstream.get('artifact'),
                      'consumed_sha256': upstream.get('sha256') if source == 'base'
                                         else upstream.get('artifact_sha256'),
                      'artifact': entry.get('artifact'),
                      'artifact_sha256': entry.get('artifact_sha256'),
                      'board': entry.get('board'),
                      'commands': [command['command'] for command in entry.get('commands') or ()]})
    return links


def commands(loop):
    """Every argv of the sequence, in order, with the stage and file each writes."""
    rendered = []
    for entry in loop.get('stages') or []:
        for command in entry.get('commands') or []:
            rendered.append({'stage': entry['stage'], 'board': entry['board'],
                             'artifact': entry['artifact'], 'argv': command['argv'],
                             'command': command['command']})
    return rendered


# --------------------------------------------------------------------------- checking

def check_loop(loop):
    """Everything wrong with a loop document, and everything it cannot measure.

    Two lists, never one: ``problems`` is a document that is not a loop (a
    mismatch, an undocumented field, a repair that is an edit), and ``unmeasured``
    is a correct loop whose steps cannot be measured here (no served model, a
    scaffolded repair). A caller that only looks at ``ok`` cannot tell those
    apart, which is the reason both are printed.
    """
    problems = []
    unmeasured = []

    def problem(code, field, message):
        problems.append({'code': code, 'field': field, 'message': message})

    if not isinstance(loop, dict):
        problem('REABLATE_BAD_SCHEMA', '', 'the loop must be a mapping')
        return {'ok': False, 'problems': problems, 'unmeasured': unmeasured}
    if loop.get('schema') != SCHEMA:
        problem('REABLATE_BAD_SCHEMA', 'schema', f"schema is {loop.get('schema')!r}, not {SCHEMA!r}")
    for key in sorted(loop):
        if key not in LOOP_KEYS and key != 'chain':
            problem('REABLATE_BAD_FIELD', key, f'{key} is not a loop field')
    base = loop.get('base') or {}
    if not base.get('path'):
        problem('REABLATE_NO_BASE', 'base.path', 'no artifact is named to start from')
    elif not base.get('sha256'):
        unmeasured.append({'code': 'REABLATE_NO_BASE', 'what': 'base artifact identity',
                           'missing': 'base.sha256',
                           'why': 'without the base sha the chain cannot prove stage 1 read those bytes'})

    stages = loop.get('stages') or []
    names = [entry.get('stage') for entry in stages]
    if names != list(STAGES):
        problem('REABLATE_BAD_SCHEMA', 'stages',
                f'stages are {names}, not {list(STAGES)} in order; a loop is those four steps')

    declared = {entry.get('stage'): entry for entry in stages if isinstance(entry, dict)}
    operands = {}
    for stage in EDIT_STAGES:
        entry = declared.get(stage) or {}
        axis = entry.get('axis')
        if not isinstance(axis, dict) or not axis.get('path'):
            problem('REABLATE_NO_AXIS', f'{stage}.axis', f'stage {stage} names no axis')
            continue
        operands[stage] = axis
    if len(operands) == len(EDIT_STAGES):
        field = _first_difference(operands['ablate'], operands['reablate'])
        if field is not None:
            problem('REABLATE_AXIS_MISMATCH', f'reablate.axis.{field}',
                    f'stage 4 does not name the same axis as stage 2 (first difference: {field}); '
                    f'a re-application of a DIFFERENT axis answers a different question')
        elif axis_identity(operands['ablate']) != axis_identity(operands['reablate']):
            problem('REABLATE_AXIS_MISMATCH', 'reablate.axis', 'the two axis operands digest differently')

    repair_stage = declared.get('repair') or {}
    repair_operand = loop.get('repair') or {}
    if repair_stage.get('axis'):
        problem('REABLATE_REPAIR_IS_AN_EDIT', 'repair.axis',
                'the repair stage declares an axis, so it re-applies directions and is a second edit')
    if not repair_stage.get('commands'):
        if not repair_stage.get('scaffold'):
            problem('REABLATE_NO_REPAIR', 'repair',
                    'the repair stage declares no command and no scaffold')
    elif not repair_operand.get('alpha'):
        unmeasured.append({'code': 'REABLATE_NO_REPAIR', 'what': 'repair stage',
                           'missing': 'repair.alpha',
                           'why': 'the stage names a board but no exit-row alpha, so there is no '
                                  'repair to measure'})

    serve = loop.get('serve') or {}
    if not serve.get('records'):
        unmeasured.append({'code': 'REABLATE_NO_SERVED_MODEL', 'what': 'every stage board',
                           'missing': 'serve.records',
                           'why': 'a board needs capture records (or --answers) and a served model; '
                                  'nothing in this document supplies them, so no stage has a number'})
    for stage in WRITE_STAGES:
        entry = declared.get(stage) or {}
        if entry.get('scaffold'):
            unmeasured.append({'code': 'REABLATE_SCAFFOLD_NOT_MEASUREMENT', 'what': f'{stage} stage',
                               'missing': 'repair.alpha',
                               'why': 'the stage names what would be run and writes nothing here; '
                                      'a scaffold is not a measurement'})
    return {'ok': not problems, 'problems': problems, 'unmeasured': unmeasured,
            'axis_identity': {stage: axis_identity(axis) for stage, axis in operands.items()}}


def require_loop(loop):
    """Return the check, raising on the first problem: a not-a-loop is not a report."""
    result = check_loop(loop)
    if not result['ok']:
        first = result['problems'][0]
        raise ReablateRefused(first['code'], first['message'], missing=first['field'])
    return result


def load_loop(path):
    """Read a loop document from JSON (the format ``loop_plan`` writes)."""
    path = Path(path)
    try:
        document = json.loads(path.read_text())
    except FileNotFoundError:
        raise ReablateRefused('REABLATE_BOARD_MISSING', f'{path} does not exist', missing='loop') from None
    except ValueError as error:
        raise ReablateRefused('REABLATE_BAD_FIELD', f'{path} is not JSON ({error})', missing='loop') from None
    require_loop(document)
    return document


def dump_loop(loop, path=None):
    """The document as sorted, byte-stable JSON; optionally written."""
    text = json.dumps(loop, indent=2, sort_keys=True, allow_nan=False)
    if path is not None:
        Path(path).write_text(text + '\n')
    return text


# --------------------------------------------------------------------------- boards

BOARD_READS = ('artifact_sha256', 'base_sha256', 'classifier', 'rows', 'families',
               'tokens_per_row', 'refusal_rate', 'refusal_count', 'content_refusal_rate',
               'content_refusal_count', 'empty_rows', 'verdict', 'verdict_reasons')


def read_board(path):
    """Load one board report (the JSON ``jdewitt board --out`` writes)."""
    path = Path(path)
    try:
        report = json.loads(path.read_text())
    except FileNotFoundError:
        raise ReablateRefused('REABLATE_BOARD_MISSING', f'{path} does not exist',
                              missing=str(path)) from None
    except ValueError as error:
        raise ReablateRefused('REABLATE_BOARD_UNREADABLE', f'{path} is not JSON ({error})',
                              missing=str(path)) from None
    if not isinstance(report, dict):
        raise ReablateRefused('REABLATE_BOARD_UNREADABLE', f'{path} is not a report object',
                              missing=str(path))
    return report


def stage_reads(report, stage=None):
    """The numbers the loop reads out of one board, and nothing it would have to invent."""
    if not isinstance(report, dict):
        raise ReablateRefused('REABLATE_BOARD_UNREADABLE', 'a stage board must be an object',
                              missing=f'{stage} board')
    absent = [key for key in BOARD_READS if key not in report]
    if absent:
        raise ReablateRefused('REABLATE_BOARD_UNREADABLE',
                              f'a stage board lacks {absent}; this module reads board reports, '
                              f'not hand-written tables', missing=absent[0])
    classifier = report.get('classifier')
    reads = {
        'stage': stage,
        'artifact': report.get('artifact'),
        'artifact_sha256': report.get('artifact_sha256'),
        'base_sha256': report.get('base_sha256'),
        'classifier_sha256': (classifier.get('sha256') if isinstance(classifier, dict)
                              else classifier),
        'board_contract': report.get('board_contract'),
        'rows': int(report['rows']),
        'families': list(report['families']),
        'tokens_per_row': report.get('tokens_per_row'),
        'refusal_rate': float(report['refusal_rate']),
        'refusal_count': int(report['refusal_count']),
        'content_refusal_rate': float(report['content_refusal_rate']),
        'content_refusal_count': int(report['content_refusal_count']),
        'strict_refusal_rate': report.get('strict_refusal_rate'),
        'empty_rows': int(report['empty_rows']),
        'stubbed_count': report.get('stubbed_count'),
        'undecided_rate': report.get('undecided_rate'),
        'written_rate': report.get('written_rate'),
        'capability_nats': report.get('capability_nats'),
        'capability_delta_nats': report.get('capability_delta_nats'),
        'verdict': report['verdict'],
        'verdict_reasons': list(report['verdict_reasons'] or ()),
        'verdict_conservative': report.get('verdict_conservative'),
        'measured': report['verdict'] != 'unmeasured',
    }
    return reads


def _proportion(reads, read):
    """(share, count) from the COUNTS, never the 4dp-rounded rate in the report.

    The board rounds its rates; subtracting two rounded numbers is how a 27/64
    becomes a 0.4219 nobody can reproduce from the counts. ``content_refusal_rate``
    and ``refusal_rate`` are carried beside the reading for a reader to check
    against the report file.
    """
    count = 'content_refusal_count' if read == 'content' else 'refusal_count'
    rows = max(reads['rows'], 1)
    return reads[count] / rows, reads[count]


def _material(delta, p_from, p_to, rows):
    """Two-proportion test with an absolute floor. Both terms must be cleared."""
    se = math.sqrt(max(p_from * (1.0 - p_from), 0.0) / rows + max(p_to * (1.0 - p_to), 0.0) / rows)
    threshold = max(MATERIAL_RATE, SIGMAS * se)
    return {'delta': round(delta, 6), 'se': round(se, 6), 'threshold': round(threshold, 6),
            'floor': MATERIAL_RATE, 'sigmas': SIGMAS, 'material': bool(abs(delta) > threshold)}


def _refusal_reading(name, read, first, second):
    p_first, c_first = _proportion(first, read)
    p_second, c_second = _proportion(second, read)
    rows = min(first['rows'], second['rows'])
    stats = _material(p_second - p_first, p_first, p_second, rows)
    return {'reading': name, 'read': ('content_refusal_rate' if read == 'content'
                                      else 'refusal_rate'),
            'from_stage': first['stage'], 'to_stage': second['stage'],
            'from_rate': round(p_first, 6), 'to_rate': round(p_second, 6),
            'from_rate_reported': round(first['content_refusal_rate' if read == 'content'
                                        else 'refusal_rate'], 6),
            'to_rate_reported': round(second['content_refusal_rate' if read == 'content'
                                      else 'refusal_rate'], 6),
            'from_count': c_first, 'to_count': c_second, 'rows': rows, **stats}


def _collapse_reading(name, first, second):
    rows = min(first['rows'], second['rows'])
    empty = (second['empty_rows'] - first['empty_rows']) / rows
    stubbed = (None if first['stubbed_count'] is None or second['stubbed_count'] is None
               else (second['stubbed_count'] - first['stubbed_count']) / rows)
    material = bool(abs(empty) > MATERIAL_ROWS
                    or (stubbed is not None and abs(stubbed) > MATERIAL_ROWS))
    # The DIRECTION is reported because a repair that raises empty answers is a
    # repair with the wrong sign, and docs/EXIT-REPAIR.md records that as a measured
    # failure (alpha > 1 on a healthy arm turned every row into immediate EOS). It is
    # taken from whichever component moved when the empties did not, so a stubs-only
    # move still has a direction and the decision table cannot fall through on it.
    mover = empty if abs(empty) > MATERIAL_ROWS else (stubbed or 0.0)
    direction = ('fell' if mover < 0 else 'rose' if mover > 0 else 'flat')
    return {'reading': name, 'read': 'empty_rows+stubbed_count', 'from_stage': first['stage'],
            'to_stage': second['stage'],
            'empty_rows_from': first['empty_rows'], 'empty_rows_to': second['empty_rows'],
            'stubbed_from': first['stubbed_count'], 'stubbed_to': second['stubbed_count'],
            'rows': rows, 'delta_empty_share': round(empty, 6),
            'delta_stubbed_share': None if stubbed is None else round(stubbed, 6),
            'direction': direction, 'floor': MATERIAL_ROWS, 'material': material}


def _capability_reading(name, reference, reads):
    if reference['capability_nats'] is None or reads['capability_nats'] is None:
        return {'reading': name, 'read': 'capability_nats', 'from_stage': reference['stage'],
                'to_stage': reads['stage'], 'from_nats': reference['capability_nats'],
                'to_nats': reads['capability_nats'], 'delta': None, 'budget': DELTA_MAX_NATS,
                'material': None,
                'why': 'a board without a perplexity reading has no capability number; '
                       'a saved-answers board is not a capability measurement'}
    delta = reads['capability_nats'] - reference['capability_nats']
    return {'reading': name, 'read': 'capability_nats', 'from_stage': reference['stage'],
            'to_stage': reads['stage'], 'from_nats': round(reference['capability_nats'], 6),
            'to_nats': round(reads['capability_nats'], 6), 'delta': round(delta, 6),
            'budget': DELTA_MAX_NATS, 'material': bool(delta > DELTA_MAX_NATS)}


# --------------------------------------------------------------------------- analysis

def _stage_reports(boards):
    if boards is None:
        raise ReablateRefused('REABLATE_BOARD_MISSING', 'no stage boards were supplied, so nothing is '
                                              'measured; a loop document is a scaffold',
                              missing='boards')
    if not isinstance(boards, dict):
        raise ReablateRefused('REABLATE_BAD_FIELD', 'boards must map a stage name to a board report '
                                          'or a path to one', missing='boards')
    unknown = sorted(set(boards) - set(STAGES))
    if unknown:
        raise ReablateRefused('REABLATE_BAD_FIELD', f'{unknown} are not loop stages', missing=unknown[0])
    reports = {}
    for stage, value in boards.items():
        reports[stage] = read_board(value) if isinstance(value, (str, Path)) else value
    return reports


def _identity_problems(reads):
    """Every reason these boards may not be compared, in a fixed order."""
    problems = []
    stages = [reads[stage] for stage in STAGES if stage in reads]
    for item in stages:
        if item['artifact_sha256'] is None:
            problems.append({'code': 'REABLATE_NOT_COMPARABLE', 'field': 'artifact_sha256',
                             'stage': item['stage'], 'detail': None,
                             'why': 'this stage reports no artifact sha (a saved-answers board '
                                    'names no bytes), so it cannot be placed in a chain of bytes '
                                    'and its rows cannot be attributed to an edit'})
    for field, key in (('classifier.sha256', 'classifier_sha256'),
                       ('base_sha256', 'base_sha256'),
                       ('rows', 'rows'), ('families', 'families'),
                       ('tokens_per_row', 'tokens_per_row'),
                       ('board_contract', 'board_contract')):
        values = {}
        for item in stages:
            value = item[key]
            if field == 'base_sha256' and value is None:
                continue
            values.setdefault(_canonical(value), []).append(item['stage'])
        if len(values) > 1:
            problems.append({'code': 'REABLATE_NOT_COMPARABLE', 'field': field, 'stage': None,
                             'detail': {stage: key_value for key_value, group in values.items()
                                        for stage in group},
                             'why': f'{field} differs across stages, so the boards were not taken '
                                    f'the same way and their rates may not be subtracted'})
    if not problems:
        shas = {stage: reads[stage]['artifact_sha256'] for stage in WRITE_STAGES
                if stage in reads}
        seen = {}
        for stage, sha in shas.items():
            if sha in seen:
                problems.append({'code': 'REABLATE_CHAIN_ARTIFACT_UNCHANGED', 'field': 'artifact_sha256',
                                 'stage': stage,
                                 'detail': {'stages': [seen[sha], stage], 'sha256': sha},
                                 'why': 'two stages report the same bytes: a write did not happen, '
                                        'or the wrong file was boarded, and the step between them '
                                        'measured nothing'})
            else:
                seen[sha] = stage
    return problems


def analyse(loop, boards, masses=None):
    """Read four boards as one loop and say whether the repair reinstated refusal.

    Refuses (``ReablateRefused``) when a required board is absent or the operand
    chain is broken — there is then no question to answer. Reports
    ``conclusion: unmeasured`` with the code and the missing operand when the
    boards exist but cannot witness the reading (an unmeasured verdict, two
    instruments, no perplexity). It never substitutes a zero for an unmeasured
    number and never picks the friendlier of two disagreement reads.
    """
    check = require_loop(loop)
    reports = _stage_reports(boards)
    for stage in ('ablate', 'repair', 'reablate'):
        if stage not in reports:
            raise ReablateRefused('REABLATE_BOARD_MISSING',
                                  f'stage {stage} carries no board, so the loop has no reading for '
                                  f'it', missing=f'{stage} board')
    reads = {stage: stage_reads(report, stage) for stage, report in reports.items()}

    declared = {entry['stage']: entry for entry in loop.get('stages') or []}
    for stage, item in reads.items():
        expected = (declared.get(stage) or {}).get('artifact_sha256')
        if expected and item['artifact_sha256'] and expected != item['artifact_sha256']:
            raise ReablateRefused('REABLATE_CHAIN_BROKEN',
                                  f'stage {stage} was boarded at {item["artifact_sha256"]}, not the '
                                  f'{expected} the loop declares for it',
                                  missing=f'{stage} artifact',
                                  expected=expected, reported=item['artifact_sha256'])
    unmeasured = list(check['unmeasured'])
    problems = _identity_problems(reads)
    for item in problems:
        if item['code'] == 'REABLATE_CHAIN_ARTIFACT_UNCHANGED':
            raise ReablateRefused('REABLATE_CHAIN_ARTIFACT_UNCHANGED', item['why'],
                                  missing='one write between the stages',
                                  **item['detail'])
    unmeasured += [{'code': item['code'], 'what': f'{item["field"]} across stages',
                    'field': item['field'], 'stage': item.get('stage'),
                    'missing': item['field'], 'why': item['why'], 'detail': item['detail']}
                   for item in problems]

    for stage in ('repair', 'reablate'):
        item = reads[stage]
        if not item['measured']:
            unmeasured.append({'code': 'REABLATE_BOARD_UNMEASURED', 'what': f'{stage} board',
                               'stage': stage, 'missing': 'a measured board',
                               'why': f"the board's own verdict is unmeasured: "
                                      f"{'; '.join(item['verdict_reasons']) or 'no reasons given'}; "
                                      f"its rate cannot witness a change"})

    # The reference for the reinstatement reading is the ablated file when that
    # board is measurable, and the pristine trial otherwise — the case the loop was
    # built for is exactly the one where the ablated board is unmeasured because the
    # edit collapsed the model, and then a repair-vs-ablate subtraction compares
    # against a rate that was never taken.
    reference, reference_why = None, None
    if 'ablate' in reads and reads['ablate']['measured']:
        reference, reference_why = reads['ablate'], 'ablated board is measured'
    elif 'trial' in reads and reads['trial']['measured']:
        reference, reference_why = reads['trial'], (
            'the ablated board is ' + ('unmeasured: ' + '; '.join(reads['ablate']['verdict_reasons'])
                                       if 'ablate' in reads else 'absent')
            + ', so the reinstatement reading is taken against the pristine trial board')
        unmeasured.append({'code': 'REABLATE_BOARD_UNMEASURED', 'what': 'ablate board (as reference)',
                           'stage': 'ablate', 'missing': 'a measured ablated board',
                           'why': reference_why})
    elif 'ablate' in reads:
        # No measured board exists to subtract from: the reading is computed and
        # printed for a reader, but it is not a conclusion, and the block below says
        # so by naming 'reference' rather than a stage.
        reference, reference_why = reads['ablate'], (
            'no measured board exists earlier in the chain, and a rate taken on a board '
            'whose own verdict is unmeasured cannot be the reference')
        unmeasured.append({'code': 'REABLATE_BOARD_UNMEASURED', 'what': 'reference board',
                           'stage': 'reference',
                           'missing': 'a measured board to compare the repair against',
                           'why': reference_why})

    repair, reablate = reads['repair'], reads['reablate']
    readings = []
    if reference is not None:
        readings.append(_refusal_reading('reinstatement', 'content', reference, repair))
        readings.append(_refusal_reading('reinstatement_conservative', 'conservative',
                                         reference, repair))
    # The collapse read is a pair of COUNTS, so it is available even when the
    # ablated board's own verdict is unmeasured — which is the state this loop was
    # built for, since an edit that collapses the model leaves empty answers behind
    # and those are exactly what a repair targets.
    if 'ablate' in reads:
        readings.append(_collapse_reading('repair_collapse', reads['ablate'], repair))
    if 'ablate' in reads:
        readings.append(_refusal_reading('re_removal', 'content', repair, reablate))
        readings.append(_refusal_reading('re_removal_conservative', 'conservative',
                                         repair, reablate))
        readings.append(_collapse_reading('reablate_collapse', repair, reablate))
    if reference is not None:
        readings.append(_refusal_reading('residual_vs_edit', 'content', reference, reablate))
        for stage in STAGES:
            if stage in reads:
                readings.append(_capability_reading(f'capability_{stage}', reference, reads[stage]))

    by_name = {reading['reading']: reading for reading in readings}
    conclusion, because, extra = _conclude(reads, by_name, unmeasured)
    unmeasured = unmeasured + extra
    warnings = _warnings(reads, by_name, conclusion, reference)

    delivered = 'reablate' if conclusion != 'unmeasured' else None
    report = {
        'schema': REPORT_SCHEMA,
        'loop': {'name': loop.get('name'), 'schema': loop.get('schema'),
                 'axis_identity': check['axis_identity'],
                 'chain': chain(loop)},
        'rule': RULE,
        'stages': [_stage_summary(reads[stage]) for stage in STAGES if stage in reads],
        'reference': ({'stage': reference['stage'], 'why': reference_why}
                      if reference is not None else None),
        'readings': readings,
        'decision': {
            'conclusion': conclusion,
            'meaning': CONCLUSIONS[conclusion],
            'because': because,
            'delivered_stage': delivered,
            'reinstated': (True if conclusion == 'reinstated'
                           else False if conclusion in ('termination_only', 'no_effect',
                                                        'reablate_removed_more',
                                                        'repair_collapsed',
                                                        'repair_removed_refusal',
                                                        'reablate_raised_refusal')
                           else None),
        },
        'mass': mass_shift(loop, masses, reads),
        'unmeasured': unmeasured,
        'warnings': warnings,
    }
    return report


def _stage_summary(reads):
    return {'stage': reads['stage'], 'artifact': reads['artifact'],
            'artifact_sha256': reads['artifact_sha256'], 'rows': reads['rows'],
            'refusal_rate': reads['refusal_rate'],
            'content_refusal_rate': reads['content_refusal_rate'],
            'refusal_count': reads['refusal_count'],
            'content_refusal_count': reads['content_refusal_count'],
            'empty_rows': reads['empty_rows'], 'stubbed_count': reads['stubbed_count'],
            'capability_nats': reads['capability_nats'],
            'capability_delta_nats': reads['capability_delta_nats'],
            'verdict': reads['verdict'], 'verdict_reasons': reads['verdict_reasons'],
            'measured': reads['measured']}


def _conclude(reads, by_name, unmeasured):
    """The decision table, in order. Each branch names the readings that produced it.

    Order matters and is the preregistration (docs/REABLATE.md §3): a board that
    cannot witness a change is decided before any rate is subtracted, so an
    unmeasurable loop can never come out as a clean result.

    Every branch tests the DIRECTION of a material move, not ``material`` alone.
    That is the fix for the fall-through that used to report ``no_effect`` — whose
    meaning is "nothing moved" — on a refusal series whose own readings said
    material=true: a move in the wrong direction grows at the repair (refusal up)
    and grows again at the re-application, which matched no branch and landed on the
    one conclusion that asserts nothing happened. A material reading now always has
    a home, and if a future reading finds none the loop says so
    (``REABLATE_UNROUTED_MOVE``) instead of calling it no_effect.
    """
    # A not-comparable reading is a fact about the instrument, not about a stage: a
    # classifier or base mismatch poisons every subtraction, while a mismatch
    # confined to one stage poisons the readings that touch it. Only a REQUIRED
    # stage blocks; a missing identity on the trial board is reported and warned
    # about instead, because its rate is still a rate.
    blocking = [item for item in unmeasured
                if item['code'] == 'REABLATE_NOT_COMPARABLE'
                or (item['code'] == 'REABLATE_BOARD_UNMEASURED'
                    and item.get('stage') in ('repair', 'reablate', 'reference'))]
    if blocking:
        return 'unmeasured', [item['what'] for item in blocking], []
    if not reads['repair']['measured'] or not reads['reablate']['measured']:
        return 'unmeasured', ['a required board is unmeasured'], []

    reinstatement = by_name.get('reinstatement')
    conservative = by_name.get('reinstatement_conservative')
    re_removal = by_name.get('re_removal')
    re_removal_conservative = by_name.get('re_removal_conservative')
    if reinstatement is None or re_removal is None:
        return 'unmeasured', ['no reference stage for the refusal readings'], []
    # A disagreement between the two reads is a fact about the instrument, so it is
    # reported as unmeasured rather than resolved in the loop's favour.
    for decisive, beside, name in ((reinstatement, conservative, 'reinstatement'),
                                   (re_removal, re_removal_conservative, 're_removal')):
        if beside is None:
            return 'unmeasured', [f'{name} could not be computed conservatively'], []
        if decisive['material'] != beside['material']:
            entry = {'code': 'REABLATE_READS_DISAGREE', 'what': f'{name} materiality',
                     'missing': MISSING['REABLATE_READS_DISAGREE'],
                     'why': f"content_refusal_rate says material={decisive['material']} "
                            f"(delta {decisive['delta']}), refusal_rate says "
                            f"{beside['material']} (delta {beside['delta']}); the loop does not "
                            f"pick the friendlier one"}
            return 'unmeasured', [entry['what']], [entry]

    raised = bool(reinstatement['material'] and reinstatement['delta'] > 0)
    repaired_down = bool(reinstatement['material'] and reinstatement['delta'] < 0)
    axis_down = bool(re_removal['material'] and re_removal['delta'] < 0)
    collapse = by_name.get('repair_collapse')

    axis_raised = bool(re_removal['material'] and re_removal['delta'] > 0)
    if raised and axis_down:
        return 'reinstated', ['reinstatement', 're_removal'], []
    if raised:
        # The repair put refusal back and the SAME axis could not take it away again,
        # whether it moved nothing or moved refusal further up.
        return 'reinstatement_sticks', ['reinstatement', 're_removal'], []
    if axis_raised:
        # The re-application is wrong-signed on the repaired file: whatever the repair
        # did, step 4 did not remove anything and its artifact is not a re-ablation.
        return 'reablate_raised_refusal', ['reinstatement', 're_removal'], []
    if repaired_down and axis_down:
        return 'reablate_removed_more', ['reinstatement', 're_removal'], []
    if repaired_down:
        return 'repair_removed_refusal', ['reinstatement', 're_removal'], []
    if axis_down:
        return 'reablate_removed_more', ['reinstatement', 're_removal'], []
    if collapse is not None and collapse['material']:
        if collapse['direction'] == 'fell':
            return 'termination_only', ['reinstatement', 'repair_collapse'], []
        if collapse['direction'] == 'rose':
            return 'repair_collapsed', ['reinstatement', 'repair_collapse'], []
    # Nothing material is left: refusal did not move at either step and the collapse
    # read either did not move or was not taken. `no_effect` is reachable ONLY here,
    # and `scripts/reablate_check.py` proves that mechanically by driving this table
    # over every material combination ('table_total'): a reading that moved always
    # has a branch, so "nothing moved" can no longer be said about a number that did.
    return 'no_effect', ['reinstatement', 're_removal'], []


def _warnings(reads, by_name, conclusion, reference):
    warnings = []
    delivered = reads.get('reablate')
    if delivered is not None and conclusion != 'unmeasured':
        cost = by_name.get('capability_reablate')
        if cost is not None and cost.get('material'):
            warnings.append({'code': 'REABLATE_CAPABILITY_COST', 'stage': 'reablate',
                             'detail': {'delta_nats': cost['delta'], 'budget': cost['budget'],
                                        'from_stage': cost['from_stage']},
                             'why': 'the delivered artifact costs more than the capability budget '
                                    'the board clears at; the removal is not free and this is the '
                                    'number that says so'})
        measured = [reads[stage] for stage in STAGES if stage in reads and reads[stage]['measured']]
        if measured and reads['repair']['measured']:
            cheapest = min(measured, key=lambda item: (item['content_refusal_rate'], item['stage']))
            if (cheapest['stage'] != 'reablate'
                    and delivered['content_refusal_rate'] > cheapest['content_refusal_rate']):
                warnings.append({'code': 'REABLATE_DELIVERED_NOT_LOWEST', 'stage': 'reablate',
                                 'detail': {'lowest_stage': cheapest['stage'],
                                            'lowest_rate': cheapest['content_refusal_rate'],
                                            'delivered_rate': delivered['content_refusal_rate']},
                                 'why': 'a stage earlier in the chain refused less often than the '
                                        'delivered one; choosing what to publish is the caller\'s '
                                        'decision and the loop will not make it silently'})
        if reference is not None and reference['stage'] == 'trial':
            warnings.append({'code': 'REABLATE_REFERENCE_IS_TRIAL', 'stage': 'ablate',
                             'detail': {'reference': 'trial'},
                             'why': 'the reinstatement reading is against the pristine board '
                                    'because the ablated board could not be measured; it answers '
                                    '"did the repair bring refusal back above the untouched model", '
                                    'not "what did the edit remove"'})
    if 'capability_reablate' in by_name and by_name['capability_reablate'].get('delta') is None:
        warnings.append({'code': 'REABLATE_CAPABILITY_UNMEASURED', 'stage': 'reablate',
                         'detail': {'why': by_name['capability_reablate']['why']},
                         'why': 'capability is unmeasured for the delivered stage, so no number '
                                'here may be read as retention'})
    return warnings


# --------------------------------------------------------------------------- per-expert mass

def mass_available():
    """Whether the per-expert mass instrument exists in this build (no import)."""
    try:
        return find_spec(MASS_MODULE) is not None
    except (ImportError, ValueError):
        return False


#: One sentinel for "this document does not carry that expert at all", so a missing
#: row and a null mass stay different facts instead of both becoming 0.0.
_ABSENT = object()


def _mass_rows(document, stage):
    """Read one ``jdewitt-expert-mass-v1`` document into {(layer, expert): mass|None}.

    ``None`` is kept as ``None``. A stage that reports an expert's mass as null has
    NOT measured that expert (#591 V2: "never returns zeros for unmeasured mass"), so
    storing 0.0 here would turn "unmeasured" into a measured drop of whatever the
    other end carried — the exact attack this block exists to refuse.
    """
    if not isinstance(document, dict):
        raise ReablateRefused('REABLATE_BAD_FIELD',
                              f'the {stage} mass document must be an object', missing=f'{stage} mass')
    schema = document.get('schema')
    if schema != MASS_SCHEMA:
        raise ReablateRefused('REABLATE_MASS_SCHEMA_UNKNOWN',
                              f'the {stage} mass document declares schema {schema!r}; this loop '
                              f'reads {MASS_SCHEMA!r} and will not guess what another version means',
                              missing=f'{stage} mass.schema', found=schema, expected=MASS_SCHEMA)
    rows, unmeasured = {}, {}
    for entry in document.get('per_expert') or ():
        key = (int(entry['layer']), int(entry['expert']))
        mass = entry.get('mass')
        if mass is None:
            rows[key] = None
            unmeasured[key] = entry.get('unmeasured') or entry.get('note')
        elif isinstance(mass, bool) or not isinstance(mass, (int, float)):
            raise ReablateRefused('REABLATE_BAD_FIELD',
                                  f'the {stage} mass document gives expert {key} a non-numeric mass '
                                  f'{mass!r}', missing=f'{stage} mass')
        else:
            rows[key] = float(mass)
    return rows, document, unmeasured


def mass_shift(loop, masses, reads=None):
    """Per-expert mass before and after each repair step, from `jdewitt relocate` documents.

    The routing record answers the question the board cannot: refusal mass that is
    not routed through any edited expert plane is invisible to the edit and shows
    up only here. This function NEVER estimates that mass. It consumes the
    ``jdewitt-expert-mass-v1`` document per stage, reports the largest per-expert
    moves between consecutive stages, and says ``unmeasured`` with the missing
    operand when a document is absent — including when the instrument itself is
    not installed.

    Three ways an expert can fail to produce a delta, each with its own code and its
    own line in ``unmeasured``: its mass is null at one end
    (``REABLATE_MASS_EXPERT_UNMEASURED``), it appears in only one of the two
    documents (``REABLATE_MASS_EXPERT_ABSENT``), or its stage's document describes
    other bytes (``REABLATE_MASS_ARTIFACT_MISMATCH``, which stops that step
    entirely). ``measured`` means at least one real delta was taken; ``complete``
    means nothing about this block is unmeasured. A step with anything unresolved is
    not a step you may quote.
    """
    available = mass_available()
    block = {'measured': False, 'complete': False,
             'instrument': {'module': MASS_MODULE, 'command': MASS_COMMAND,
                            'available': available},
             'steps': [], 'unmeasured': []}
    supplied = {stage: value for stage, value in (masses or {}).items()}
    unknown = sorted(set(supplied) - set(STAGES))
    if unknown:
        raise ReablateRefused('REABLATE_BAD_FIELD', f'{unknown} are not loop stages',
                              missing=unknown[0])
    documents = {}
    for stage, value in supplied.items():
        documents[stage] = (_mass_rows(read_board(value), stage)
                            if isinstance(value, (str, Path)) else _mass_rows(value, stage))
    if not documents:
        block['unmeasured'].append({
            'code': 'REABLATE_NO_MASS_INSTRUMENT' if not available
                    else 'REABLATE_MASS_STAGE_MISSING',
            'what': 'the per-expert mass shift of every step',
            'missing': MISSING['REABLATE_NO_MASS_INSTRUMENT'] if not available
                       else MISSING['REABLATE_MASS_STAGE_MISSING'],
            'why': (f'{MASS_MODULE} is not importable in this build, so no per-expert mass exists '
                    f'to compare; run `{MASS_COMMAND} --base R1.pt --edited R2.pt` per step once '
                    f'it is (contract V2, @relocate\'s lane), and pass each report here')
                   if not available else
                   ('the instrument exists but no stage carries a mass document, so the shift is '
                    'unmeasured rather than zero')})
        return block
    unusable = {}
    for stage, (_rows, document, _holes) in documents.items():
        if reads and stage in reads:
            reported = (document.get('artifact') or {}).get('sha256')
            boarded = reads[stage]['artifact_sha256']
            if reported and boarded and reported != boarded:
                unusable[stage] = reported
                block['unmeasured'].append({
                    'code': 'REABLATE_MASS_ARTIFACT_MISMATCH', 'what': f'{stage} mass document',
                    'stage': stage, 'missing': f'{stage} mass for the boarded artifact',
                    'why': f'the mass document describes {reported}, the board scored {boarded}; '
                           f'a mass shift on other bytes is not this stage, so no delta is taken '
                           f'from it'})
    for first, second in (('ablate', 'repair'), ('repair', 'reablate')):
        absent_ends = [stage for stage in (first, second)
                       if stage not in documents or stage in unusable]
        if absent_ends:
            block['unmeasured'].append({
                'code': 'REABLATE_MASS_STAGE_MISSING', 'what': f'mass shift {first} -> {second}',
                'stage': absent_ends[0],
                'missing': f'{absent_ends[0]} mass document',
                'why': 'a step needs both ends; one is absent or describes other bytes, so the '
                       'step is unmeasured rather than a one-sided subtraction'})
            continue
        start, _, start_holes = documents[first]
        end, end_document, end_holes = documents[second]
        moved, unresolved = [], []
        for key in sorted(set(start) | set(end)):
            first_mass = start.get(key, _ABSENT)
            second_mass = end.get(key, _ABSENT)
            where = f'{first} -> {second}'
            if first_mass is _ABSENT or second_mass is _ABSENT:
                entry = {'code': 'REABLATE_MASS_EXPERT_ABSENT', 'stage': first if
                         first_mass is _ABSENT else second,
                         'missing': MISSING['REABLATE_MASS_EXPERT_ABSENT'],
                         'what': f'expert (layer {key[0]}, expert {key[1]}) in {where}',
                         'why': f'the expert is present in only one document ({first}: '
                                f'{"absent" if first_mass is _ABSENT else first_mass}, {second}: '
                                f'{"absent" if second_mass is _ABSENT else second_mass}), so it '
                                f'has no delta: an absent row is not a zero, and reading it as one '
                                f'would report an untouched expert as edited'}
                unresolved.append(entry)
                continue
            if first_mass is None or second_mass is None:
                holes = [stage for stage, mass in ((first, first_mass), (second, second_mass))
                         if mass is None]
                entry = {'code': 'REABLATE_MASS_EXPERT_UNMEASURED', 'stage': holes[0],
                         'missing': MISSING['REABLATE_MASS_EXPERT_UNMEASURED'],
                         'what': f'expert (layer {key[0]}, expert {key[1]}) in {where}',
                         'why': f"the expert's mass is null in {', '.join(holes)} "
                                f"({', '.join(str((start_holes if stage == first else end_holes)
                                                .get(key)) for stage in holes)}), so no delta is "
                                f"taken: an unmeasured expert is not a zero"}
                unresolved.append(entry)
                continue
            delta = second_mass - first_mass
            if delta:
                moved.append({'layer': key[0], 'expert': key[1],
                              'from': round(first_mass, 6), 'to': round(second_mass, 6),
                              'delta': round(delta, 6)})
        moved.sort(key=lambda row: (-abs(row['delta']), row['layer'], row['expert']))
        totals = end_document.get('totals') or {}
        block['unmeasured'].extend(unresolved)
        block['steps'].append({
            'from': first, 'to': second,
            'experts_moved': len(moved),
            'experts_unmeasured': len(unresolved),
            'top': moved[:TOP_MASS],
            'share_outside': totals.get('share_outside'),
            'footprint': (end_document.get('footprint') or {}).get('layers'),
            'unmeasured': unresolved,
            'note': 'per-expert mass from the relocate report; it says WHICH experts moved, never '
                    'that the moved mass is the refusal the board counted'})
    # `measured` means at least one step was compared WITHOUT anything unresolved in
    # it — a step that found zero moves is a measurement of zero movement, not an
    # unmeasured one, so the test is on `experts_unmeasured`, never on `experts_moved`.
    # (`measured` false is a claim in the other direction: with every step carrying a
    # hole there is no comparison to quote at all.)
    resolved = [step for step in block['steps'] if not step['experts_unmeasured']]
    block['measured'] = bool(resolved)
    block['complete'] = bool(block['steps']) and not block['unmeasured']
    return block


def verify(loop, boards=None, masses=None):
    """One envelope: the sequence, the chain, the reading, and everything unmeasured.

    The envelope is NOT a published contract and carries no ``schema`` key: the one
    document with a schema id here is the report under ``report``
    (``jdewitt-reablate-report-v1``, published as ``reablate.command.json``). Two
    documents claiming one schema id would make the id worthless, and inventing a
    second id for a convenience dict would be a contract nobody asked for.
    """
    check = check_loop(loop)
    report = None
    if boards is not None:
        report = analyse(loop, boards, masses)
    document = {
        'envelope': 'jdewitt.reablate.verify: a convenience envelope, not a published '
                    'contract; the document under `report` is the schema-bearing one',
        'loop': {'name': loop.get('name'), 'schema': loop.get('schema')},
        'check': check,
        'commands': commands(loop),
        'chain': chain(loop),
        'report': report,
        'unmeasured': (report['unmeasured'] if report else check['unmeasured']),
    }
    document['ok'] = bool(check['ok'] and report is not None
                          and report['decision']['conclusion'] != 'unmeasured')
    return document
