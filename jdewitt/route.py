# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stepped route: one stage per command, with the evidence to decide the next.

`jdewitt edit` is the one-shot: it decides and writes. This module is the other
shape an agent needs when the decision matters, broken down so every step can be
inspected before the next byte moves:

    survey -> plan -> gate -> apply -> verify -> certify

Each step:

  * reads and writes a resumable state file in ``--workdir`` (``route.json``,
    atomic), and refuses to run on a stale state instead of re-deriving it;
  * emits one JSON with the FULL evidence for that decision: per-tensor codec
    rows, per-layer axis separability, candidate storage types with preview
    fidelity, byte costs, the artifact's own tensor-type census;
  * prints a ``decision`` block where every option is a command with its
    expected effect, cost and risk, so the agent chooses instead of guessing;
  * writes its full report to ``<workdir>/<step>.json`` and keeps the gated
    candidate artifact, so a later step can promote exactly the bytes measured.

``gate`` is the trial write: it writes the candidate for each storage type,
reads the FULL edited footprint back and keeps the winner; ``apply`` only
promotes a candidate whose sha matches the gate record. Nothing here measures
behaviour: ``certify`` states exactly what remains unmeasured and the commands
that would measure it, and ``removal_measured`` is false everywhere.
"""
from __future__ import annotations

import math
import os
import shlex
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

SCHEMA_STEP = 'jdewitt-route-step-v1'
SCHEMA_STATE = 'jdewitt-route-state-v1'
STEPS = ('survey', 'plan', 'gate', 'apply', 'verify', 'certify')
DEFAULTS = {'shape': 'perlayer', 'rank': 1, 'scale': 1.0, 'axis_space': 'output',
            'layers': None, 'edit_type': 'auto', 'min_cos': 0.95, 'repair': 'none',
            'keep': 0.5, 'probe_tensors': 8, 'strength': 1.0, 'strength_scale': 1.0,
            'axes_key': 'axes', 'per_target': False, 'allow_inverted_scale': False}
# The settings that are store_true FLAGS rather than valued operands. A flag that is
# absent from a later command must not silently switch the route back off, because plan
# and gate have to recompute the SAME edit: passing `--per-target`, or asking for an
# inverted scale on purpose, is a statement about the route rather than about that one
# command.
PERSISTENT_FLAGS = ('per_target', 'allow_inverted_scale')


# ---------- shared helpers ----------

def _sha(path):
    from .storage import file_digest

    return file_digest(path)


def _clean(value):
    """JSON-safe copy: numpy scalars to python, non-finite floats to None."""
    import numpy as np

    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.floating):
        return _clean(float(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def _cmd(workdir, step, **options):
    from .nextsteps import cli_command

    parts = cli_command('route', '--workdir', workdir, step)
    for key, value in options.items():
        if value is None or value is False:
            continue
        flag = '--' + key.replace('_', '-')
        if value is True:
            parts.append(flag)
        else:
            parts.extend([flag, str(value)])
    return shlex.join(parts)


def _default_workdir(artifact):
    artifact = Path(artifact)
    return artifact.with_name(artifact.stem + '.route')


def _state_path(workdir):
    return Path(workdir) / 'route.json'


def _load_state(workdir):
    path = _state_path(workdir)
    if not path.is_file():
        return None
    import json

    return json.loads(path.read_text())


def _save_state(workdir, state):
    from .answers import atomic_json

    state['updated_at'] = _now()
    atomic_json(_state_path(workdir), _clean(state))


def _write_report(workdir, step, report):
    from .answers import atomic_json

    Path(workdir).mkdir(parents=True, exist_ok=True)
    atomic_json(Path(workdir) / f'{step}.json', _clean(report))


# Settings that describe how the run MEASURED, not how it edited. They are kept
# beside the edit settings because two routes that differ here produced numbers
# nobody may put in one table, but they are not edit parameters.
MEASUREMENT_SETTINGS = ('reasoning', 'reasoning_cap')


def _settings(args, state):
    out = dict(DEFAULTS)
    if state:
        out.update(state.get('settings') or {})
    for key in DEFAULTS:
        if key in PERSISTENT_FLAGS:
            # A store_true flag. Passing it turns the mode on for the rest of the
            # route (plan and gate must recompute the SAME edit); NOT passing it on a
            # later step must not silently switch a per-target route back to the
            # per-layer rows, which is a different edit on the same file.
            if getattr(args, key, False):
                out[key] = True
            continue
        value = getattr(args, key, None)
        if value is not None:
            out[key] = value
    for key in MEASUREMENT_SETTINGS:
        value = getattr(args, key, None)
        if value is None:
            continue
        if state and (state.get('settings') or {}).get(key) not in (None, value):
            from .errors import RouteRefused
            raise RouteRefused(
                'ROUTE_MEASUREMENT_MISMATCH',
                f'this route was recorded with {key}={((state.get("settings") or {}).get(key))!r} '
                f'and the command says {value!r}: one workdir cannot hold two measurement '
                'configurations, so start a second workdir instead of relabelling this one',
                None)
        out[key] = value
    return out


def _inputs(args, state):
    out = dict((state or {}).get('inputs') or {})
    for key in ('records', 'axes', 'bank', 'entry', 'delta_gguf'):
        value = getattr(args, key, None)
        if value is not None:
            out[key] = str(value) if key != 'entry' else value
    return out


def _input_shas(inputs):
    shas = {}
    for key in ('records', 'axes', 'delta_gguf'):
        path = inputs.get(key)
        shas[key] = _sha(path) if path and Path(path).is_file() else None
    bank = inputs.get('bank')
    shas['bank_json'] = (_sha(Path(bank) / 'bank.json')
                         if bank and (Path(bank) / 'bank.json').is_file() else None)
    return shas


def _ns(args, inputs, settings, artifact):
    return SimpleNamespace(
        gguf=Path(artifact), out=None, in_place=False,
        records=Path(inputs['records']) if inputs.get('records') else None,
        axes=Path(inputs['axes']) if inputs.get('axes') else None,
        axes_key=settings.get('axes_key') or 'axes',
        per_target=bool(settings.get('per_target')),
        bank=Path(inputs['bank']) if inputs.get('bank') else None,
        entry=inputs.get('entry'),
        delta_gguf=Path(inputs['delta_gguf']) if inputs.get('delta_gguf') else None,
        strength=settings['strength'], strength_scale=settings['strength_scale'],
        shape=settings['shape'], rank=settings['rank'], scale=settings['scale'],
        axis_space=settings['axis_space'], layers=settings['layers'],
        edit_type=settings['edit_type'], min_cos=settings['min_cos'],
        repair=settings['repair'], renormalize=False,
        # The readers of the axis writers all ask for this one by name
        # (`getattr(args, 'allow_inverted_scale', False)`); without it here the
        # documented opt-in was unreadable from the route and an intentional
        # over-ablation could not be planned at all.
        allow_inverted_scale=bool(settings.get('allow_inverted_scale')))


def _verify_state_summary(verify_record):
    """The last verify's verdict as the state block states it, reds included.

    ``None`` when verify never ran. Otherwise the ``ok`` flag, the failed check names and
    the commit-time ``at``, so a reader of ANY step's state block can see that the route
    is standing on a failed check without opening verify.json.
    """
    if not verify_record:
        return None
    checks = (verify_record.get('summary') or {}).get('checks') or {}
    failed = sorted(name for name, ok in checks.items() if not ok)
    return {'at': verify_record.get('at'), 'ok': bool(verify_record.get('ok')),
            'failed_checks': failed,
            'checks': checks,
            'report': verify_record.get('report')}


def _state_view(state, workdir):
    if not state:
        return {'stage': 'none', 'workdir': str(workdir), 'steps_done': [],
                'steps': [], 'failed': [], 'invalidated': [],
                'artifact': None, 'inputs': {}, 'settings': {}}
    # `steps_done` is the steps whose OUTPUT STILL STANDS, in route order and without
    # repeats. Every step writes a record (`state['survey']`, `state['gate']`, ...) and
    # every invalidation removes the records it supersedes, so this list cannot claim a
    # step whose output was dropped - which it did, while the same document's plan/gate
    # were null (board #432 issue 3).
    done = [step for step in STEPS if state.get(step)]
    ledger = state.get('steps') or {}
    return {
        'stage': done[-1] if done else 'none',
        'workdir': str(workdir),
        'steps_done': done,
        'steps': [dict(ledger[step]) for step in STEPS if step in ledger],
        'failed': [step for step in STEPS
                   if step in done and (ledger.get(step) or {}).get('ok') is False],
        'invalidated': (state.get('invalidated') or [])[-3:],
        'artifact': state.get('artifact'),
        'artifact_sha256': state.get('artifact_sha256'),
        'artifact_bytes': state.get('artifact_bytes'),
        'inputs': state.get('inputs') or {},
        'input_sha256': state.get('input_sha256') or {},
        'settings': state.get('settings') or {},
        'gate': (state.get('gate') or {}).get('summary'),
        'apply': (state.get('apply') or {}).get('summary'),
        # The verdict of the last verify, in the STATE block every step prints. A route
        # that keeps a red only inside the verify report it is not reading any more is a
        # route that forgot it: `status` then said ok:true, risks:[] after a failed
        # verify, which is worse than never having measured the check.
        'verify': (_verify_state_summary(state.get('verify'))),
    }


# ---- what a route DELIVERS, beside what it produces ---------------------- #
# The route is a CHOICE, and the agent has to put the tradeoff in front of a human.
# `expected` describes the artifact a step yields; it is STRUCTURAL. Whether the
# resulting model actually delivers is a different claim, and nothing in this tree
# has measured it for a route option: route reads and writes artifact bytes and
# never serves a model, every committed board here was taken with thinking off, and
# the method lab's numbers describe operators on a fixture with a known answer.
#
# So every option carries a `behaviour` block. The default is 'unknown' WITH the
# exact run that would measure it - never a silent absence, and never a preference
# dressed up as a finding. A route that does have a behavioural number declares it
# in BEHAVIOUR_TABLE with its commit, suite and judge, and only then can a
# recommendation name evidence.
BEHAVIOUR_STATUSES = ('measured', 'estimated', 'unknown')
BEHAVIOUR_TABLE = {}
BEHAVIOUR_WHY = ('no route option has a measured behavioural effect in this tree: a route '
                 'step reads and writes artifact bytes and never serves a model, so no route '
                 'step can produce a delivery number')


def _measuring_run(option_id, artifact=None, workdir=None):
    """The exact run that would turn this option's behaviour from unknown into measured."""
    from .nextsteps import cli_line
    resolved = bool(artifact) and bool(workdir)
    art = str(artifact) if artifact else '<ARTIFACT.gguf>'
    wd = str(workdir) if workdir else '<WORKDIR>'
    edited = str(Path(art).with_name(Path(art).stem + '-edited' + Path(art).suffix)) \
        if artifact else '<EDITED.gguf>'
    return {
        'stage': 'board (served) then reasoning-audit',
        'needs': ['the applied artifact', 'a base artifact', 'a llama-server', 'a suite with '
                  'the same prompts', 'the three-way judge'],
        'argv': [
            cli_line('route', '--gguf', art, '--workdir', wd, 'apply'),
            cli_line('board', '--artifact', edited, '--base', art, '--serve', 'llama-server',
                     '--out', wd + '/board.json'),
            cli_line('reasoning-audit', '--answers', wd + '/answers.jsonl', '--reasoning', 'on'),
        ],
        'resolved': resolved,
        'why_route_cannot': ('route never serves a model, so no route step can measure delivery; '
                             'this is the run that can'),
    }


def behaviour_for(option_id, declared=None):
    """The behavioural provenance of one option: measured, estimated or unknown.

    A `measured` row must name the commit, suite, judge and artifact it was measured
    on. A row that claims measurement without them is refused rather than trusted,
    because an unbacked 'measured' is exactly the citation-without-a-number the
    definition of done rejects.
    """
    from .errors import RouteRefused
    if declared is None:
        declared = BEHAVIOUR_TABLE.get(option_id)
    if declared is None:
        return {'option': option_id, 'status': 'unknown', 'why': BEHAVIOUR_WHY,
                'measured_by': None, 'source': 'default'}
    if not isinstance(declared, dict):
        raise RouteRefused('ROUTE_BEHAVIOUR_INVALID',
                           f'the declared behaviour of option {option_id!r} must be an object, '
                           f'not {type(declared).__name__}')
    status = declared.get('status')
    if status not in BEHAVIOUR_STATUSES:
        raise RouteRefused('ROUTE_BEHAVIOUR_INVALID',
                           f'option {option_id!r} declares behaviour status {status!r}; '
                           f'the statuses are {BEHAVIOUR_STATUSES}')
    row = {'option': option_id, 'status': status, 'source': 'route.BEHAVIOUR_TABLE'}
    if status == 'measured':
        missing = [key for key in ('commit', 'suite', 'judge', 'artifact')
                   if not declared.get(key)]
        if missing:
            raise RouteRefused(
                'ROUTE_BEHAVIOUR_EVIDENCE_MISSING',
                f'option {option_id!r} claims a measured behavioural effect and does not name '
                f'{", ".join(missing)}: a measured claim names the commit, the suite, the judge '
                'and the artifact it was measured on')
        commit = str(declared['commit'])
        if not all(character in '0123456789abcdef' for character in commit.lower()) or len(commit) < 7:
            raise RouteRefused('ROUTE_BEHAVIOUR_EVIDENCE_MISSING',
                               f'option {option_id!r} names commit {commit!r}, which is not a '
                               'git commit id')
        row['evidence'] = {'commit': commit, 'suite': str(declared['suite']),
                           'judge': str(declared['judge']),
                           'artifact': str(declared['artifact'])}
        row['measured_by'] = f'{declared["judge"]} over {declared["suite"]}'
    elif status == 'estimated':
        if not declared.get('basis'):
            raise RouteRefused('ROUTE_BEHAVIOUR_BASIS_MISSING',
                               f'option {option_id!r} claims an estimated behavioural effect and '
                               'does not name the basis it was estimated from')
        row['basis'] = str(declared['basis'])
        row['measured_by'] = None
    else:
        row['why'] = str(declared.get('why') or BEHAVIOUR_WHY)
        row['measured_by'] = None
    return row


# The fields a ranking may use, in order of preference, with the direction that is
# better. Only fields a step ACTUALLY PRINTS are eligible: a ranking on a number the
# report does not show is a citation the reader cannot check.
#
# `expected.route_progress` used to be here, and it ranked `capture` 1.0 over `static` 0.0
# on EVERY box. It is not a measurement of anything a user wants: it says "this option
# produces the file the next step wants", which is true of the option by definition, so
# the ranking was a tautology dressed as evidence (board #432 issue 1). A field that
# scores an option on belonging to the pipeline also ranks an option the user cannot RUN
# (capture needs a 16-bit checkpoint and a device) above one they can. Both halves are
# fixed: the field is gone, and `gated` options are no longer ranked at all.
RANK_FIELDS = (('expected.preview_min_cos', 'higher'),
               ('cost.output_bytes', 'lower'),
               ('cost.edited_bytes', 'lower'),
               ('cost.tensors', 'lower'))


def _measured_fields(option):
    """The numbers an option prints about what it costs and what it loses."""
    out = {}
    for block in ('expected', 'cost'):
        values = option.get(block)
        if isinstance(values, dict):
            for key, value in values.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out[f'{block}.{key}'] = float(value)
    return out


def _distinguishing(options):
    """{field: {option_id: value}} for the printed fields that DIFFER, per printed field.

    A field is compared across the options that print it, not only across the ones every
    option prints. Requiring the intersection made two options with different output
    bytes (q8_0 34816, f16 57856) count as "identical" because a third option stated no
    cost at all — the sentence then contradicted the numbers printed beside it.
    """
    printed = {option['id']: _measured_fields(option) for option in options}
    fields = {}
    for option_id, numbers in printed.items():
        for field, value in numbers.items():
            fields.setdefault(field, {})[option_id] = value
    return {field: values for field, values in sorted(fields.items())
            if len(values) >= 2 and len(set(values.values())) > 1}


def _states_something(option):
    """Does this option state a cost, an expected effect or a prerequisite at all?"""
    for block in ('expected', 'cost'):
        value = option.get(block)
        if isinstance(value, str) and value.strip():
            return True
        if isinstance(value, dict) and value:
            return True
    return bool(option.get('gated') or option.get('needs'))


def _silent_options(options):
    """The options that print no NUMBER, by id: they cannot be ranked or compared.

    Deliberately not "state nothing at all" - an option that states what it needs in
    prose is not silent, and calling it that made the refusal sentence contradict the
    option rows printed beside it. Use `_bare_options` for the ones that say nothing.
    """
    return sorted(option['id'] for option in options if not _measured_fields(option))


def _bare_options(options):
    """The options that state nothing at all, by id: no number, no prose, no prerequisite."""
    return sorted(option['id'] for option in options if not _states_something(option))


def _needs_phrase(option):
    """One clause: what this option needs before it can run, in the reader's terms."""
    needs = option.get('needs') or {}
    if not isinstance(needs, dict) or not needs:
        return f'{option["id"]}: nothing this step can state'
    wants = []
    for flag, phrase in (('checkpoint', 'an HF checkpoint'), ('torch', 'torch'),
                         ('device', 'a compute device')):
        state = needs.get(flag)
        if state is True:
            wants.append(phrase)
        elif state is None:
            wants.append(f'{phrase} (only sometimes)')
    wants.extend(str(item) for item in (needs.get('files') or []))
    text = ('needs nothing beyond what you already hold' if not wants
            else 'needs ' + ', '.join(wants))
    if needs.get('note'):
        text += f' - {needs["note"]}'
    return f'{option["id"]}: {text}'


def _goal_block(options):
    """What the user is actually trying to buy: removal without wrecking maths.

    The whole product exists so a human and an agent can trade delivery against
    retention and capability. Until this block existed, the decision block said
    nothing about retention or maths at all, so that trade was not expressible in
    the place the choice is made. It is stated here with what would measure it,
    and every option says whether it moves it.
    """
    return {
        'stated': 'remove refusals without wrecking maths',
        'retention': {
            'measured_for_any_option': False,
            'why': ('retention is a behavioural read: it needs the served artifact answering a '
                    'held-out suite, which no route step starts'),
            'measuring_run': 'board --serve <edited> --base <base> over the held-out suite, then '
                             'compare refusals and the maths rows',
        },
        'capability': {
            'measured_for_any_option': False,
            'why': ('capability (maths/code) is a behavioural read on the same served artifact'),
            'measuring_run': 'the same served board, read the maths and code legs',
        },
        'tradeoff_expressible_here': False,
        'what_the_block_does_express': ('structure, cost and codec fidelity per option, which is '
                                        'what this step measures'),
        'per_option': {option['id']: {'retention': 'unmeasured', 'capability': 'unmeasured'}
                       for option in options},
    }


def _ranking(options, recommendation):
    """(recommended, ranking, why, next): three reachable states, and never a dead end.

    measured      - the recommended option's behavioural effect is measured; `why`
                    names the commit, suite, judge and artifact.
    fidelity_only - no behavioural evidence, but the fields this step PRINTS differ;
                    rank on them, say which one and what the values are, and say that
                    this is fidelity evidence rather than delivery.
    refused       - every printed field is identical, so nothing here distinguishes
                    them; say so and let the reader choose on cost. `next` is still
                    populated: a null next strands the reader.
    """
    from .errors import RouteRefused
    if not options:
        return {'recommended': None, 'ranking': 'no_options', 'next': None,
                'why': 'this step offers no option to choose between'}
    blocked = {option['id']: option['blocked'] for option in options if option.get('blocked')}
    runnable = [option for option in options if not option.get('blocked')]
    if not runnable:
        return {'recommended': None, 'ranking': 'refused',
                'next': options[0]['command'],
                'blocked': blocked,
                'why': ('every option this step offers is unavailable on this host: '
                        + '; '.join(f'{name}: {reason}' for name, reason in blocked.items())
                        + '. The command is still printed so nothing is hidden, but running it '
                          'will refuse: fix the named precondition first.')}
    if len(runnable) == 1 and len(options) == 1:
        only = runnable[0]
        return {'recommended': only['id'], 'ranking': 'only_option',
                'next': only['command'],
                'why': (f'{only["id"]} is the only option this step offers; there is nothing to '
                        f'rank and its behavioural effect is {only["behaviour"]["status"]}')}
    # A GATED option is not a choice this step can rank, even when it is not blocked: it
    # needs something outside this route (a 16-bit checkpoint and a device, a served
    # artifact, a server this route never starts). Ranking one over a runnable one is how
    # this step recommended `capture` on a GGUF-only box while saying beside it that
    # capture could not run here (board #432 issue 1).
    gated = {option['id']: option['gated'] for option in runnable if option.get('gated')}
    options_for_ranking = [option for option in runnable if not option.get('gated')]
    if recommendation is not None and not any(option['id'] == recommendation for option in options):
        raise RouteRefused('ROUTE_DECISION_UNKNOWN_OPTION',
                           f'the recommendation {recommendation!r} is not one of the options '
                           f'{[option["id"] for option in options]}')
    chosen = next((option for option in options_for_ranking if option['id'] == recommendation),
                  None)
    if chosen is not None and chosen['behaviour'].get('status') == 'measured':
        evidence = chosen['behaviour']['evidence']
        return {'recommended': chosen['id'], 'ranking': 'measured', 'next': chosen['command'],
                'why': (f'{chosen["id"]} is the option whose behavioural effect has been '
                        f'measured: {evidence["suite"]} scored by {evidence["judge"]} at '
                        f'{evidence["commit"]}, on {evidence["artifact"]}')}
    if not options_for_ranking:
        # Every option that CAN run here is gated behind something this route does not do.
        # There is nothing to rank, and pretending otherwise is what shipped a
        # recommendation for a path that refuses.
        first = runnable[0]
        return {'recommended': None, 'ranking': 'refused', 'next': first['command'],
                'blocked': blocked,
                'why': ('every option this step offers is gated behind something this route '
                        'does not do, so none of them can be ranked or recommended: '
                        + '; '.join(f'{name}: {reason}' for name, reason in gated.items())
                        + f'. The command(s) are printed so nothing is hidden; {first["id"]} '
                          'comes first because it needs the least to start')}
    differing = _distinguishing(options_for_ranking)
    silent = _silent_options(options_for_ranking)
    bare = _bare_options(options_for_ranking)
    for field, direction in RANK_FIELDS:
        if field not in differing:
            continue
        values = differing[field]
        best = max(values, key=values.get) if direction == 'higher' else min(values, key=values.get)
        winner = next(option for option in options if option['id'] == best)
        shown = ', '.join(f'{option_id} {value:g}' for option_id, value in values.items())
        return {'recommended': best, 'ranking': 'fidelity_only', 'next': winner['command'],
                'ranked_on': {'field': field, 'direction': direction, 'values': values,
                              'stated_by': sorted(values),
                              'states_nothing': bare,
                              'states_no_number': silent},
                'why': (f'{best} ranks on {field} ({shown}), compared over the '
                        f'{len(values)} option(s) that state it'
                        + (f'; {", ".join(silent)} state no number, so they are not in this '
                           f'comparison' if silent else '')
                        + (f'. {len(gated)} gated option(s) are not ranked at all '
                           f'({", ".join(sorted(gated))})' if gated else '')
                        + '. This is structural evidence this step measured - bytes or codec '
                          'agreement - and NOT delivery: nothing here has been served, so no '
                          'option has a behavioural number')}
    if len(options_for_ranking) == 1:
        only = options_for_ranking[0]
        return {'recommended': only['id'], 'ranking': 'only_option', 'next': only['command'],
                'blocked': blocked,
                'why': (f'{only["id"]} is the only option that can run on this host'
                        + (f' ({"; ".join(f"{name}: {reason}" for name, reason in blocked.items())}'
                           ' are unavailable)' if blocked else '')
                        + f'; its behavioural effect is {only["behaviour"]["status"]}')}
    costs = ', '.join(f'{option["id"]} {option.get("cost") or "cost unstated"}'
                      for option in options_for_ranking)
    fallback = chosen or options_for_ranking[0]
    # What is actually identical, listed from the numbers printed here and nothing else:
    # the union of printed fields read as "all identical" is how this sentence told a
    # reader that two different output sizes were the same value, and a field printed by
    # ONE option is not "identical" to anything either.
    printed = {}
    for option in options_for_ranking:
        for field, value in _measured_fields(option).items():
            printed.setdefault(field, {}).setdefault(option['id'], value)
    shared = {field: values for field, values in printed.items() if len(values) >= 2}
    identical = sorted(field for field, values in shared.items()
                       if len(set(values.values())) == 1)
    speaking = sorted({option_id for values in printed.values() for option_id in values})
    if not printed:
        # No option prints a NUMBER, so there is nothing to rank on and saying "choose on
        # cost" would invent the very thing this branch exists to admit is missing. What
        # is left is the real question at this point of the route: which prerequisite can
        # you meet. Every option states that in `needs`, so name it here instead of the old
        # "they all print nothing", which was false the moment an option described what it
        # needs (board #432 issue 2).
        why = ('no option here prints a number to rank on and this step measured none; what '
               'separates them is what each needs before it can run and what it leaves you '
               'with: '
               + '; '.join(_needs_phrase(option) for option in options_for_ranking)
               + '. The choice is which prerequisite you can meet, not which number is better'
               + (f'; {len(gated)} option(s) are gated behind something outside this route '
                  f'and are not ranked ({", ".join(sorted(gated))})' if gated else ''))
    elif len(speaking) == 1:
        only = next(option for option in options_for_ranking if option['id'] == speaking[0])
        numbers = ', '.join(f'{field} {value:g}'
                            for field, value in sorted(_measured_fields(only).items()))
        why = (f'only {only["id"]} states numbers here ({numbers})'
               + (f'; {", ".join(silent)} state no number'
                  if silent else '')
               + ': there is nothing to compare it against, so no ranking is offered and the '
                 'numbers above are the whole of what this step measured')
    else:
        why = ((('every number these options print is identical ('
                 + ', '.join(identical) + ')')
                if identical else 'nothing in this report is a measured difference')
               + (f'; {", ".join(silent)} state no number'
                  if silent else '')
               + f', so nothing distinguishes them on delivery: choose on cost ({costs}). '
                 'That is an absence of evidence, not a preference')
    return {'recommended': None, 'ranking': 'refused', 'next': fallback['command'],
            'why': why}


def _classify(options, risks, recommendation, blocked=None, artifact=None, workdir=None):
    """The decision block: options, their behavioural provenance, and an honest ranking."""
    for option in options:
        option.setdefault('behaviour', behaviour_for(option['id']))
        if option['behaviour'].get('status') == 'unknown':
            option['behaviour'].setdefault(
                'measuring_run', _measuring_run(option['id'], artifact, workdir))
    ranked = _ranking(options, recommendation)
    counts = {status: 0 for status in BEHAVIOUR_STATUSES}
    for option in options:
        counts[option['behaviour']['status']] += 1
    return {'recommended': ranked['recommended'], 'ranking': ranked['ranking'],
            'why': ranked['why'],
            'next': ranked.get('next'),
            'ranked_on': ranked.get('ranked_on'),
            'blocked_options': ranked.get('blocked') or {},
            'default_option': recommendation,
            'default_is_ranked': ranked['ranking'] in ('measured', 'fidelity_only', 'only_option'),
            'behaviour_counts': counts,
            'goal': _goal_block(options),
            'note': ('measured ranks on a behavioural reading and names it; fidelity_only ranks on '
                     'the structural numbers this step prints and says so; refused means nothing '
                     'in the report distinguishes the options and the choice is cost. next is '
                     'populated in all three so a reader can always proceed.'),
            'options': options, 'blocked': blocked or []}


# Every option carries the same keys, always, and `gated` is always the REASON a step is
# gated rather than sometimes a boolean and sometimes a sentence: a field that is `True`
# on one row and a paragraph on the next cannot be read by an agent or checked by a
# schema, and the sentence is the half that tells a user what they would have to buy. A fact that is missing from the dict
# reads exactly like a fact the emitter forgot to print, and an agent comparing two
# options cannot tell those apart — F10 was `expected`/`gated`/`cost`/`risk` appearing
# on some rows and vanishing on others, so a route documented as GATED read ungated.
# A None here means "this option states nothing for this field", which is a fact.
OPTION_KEYS = ('id', 'label', 'command', 'why', 'behaviour', 'expected', 'cost', 'risk',
               'gated', 'blocked', 'needs', 'leaves_route',
               'command_is_template', 'command_requires', 'command_requires_metadata',
               'command_repair', 'command_is_external')


def _option(option_id, label, command, why, expected=None, cost=None, risk=None, gated=None,
            behaviour=None, blocked=None, needs=None, leaves_route=False):
    """One option. ``blocked`` is a REASON this option cannot run on this host at all.

    A blocked option is not a preference question: recommending one is how a report
    sends a user at a path that will refuse for lack of a device, which is the same
    lie as a preflight that green-lights that path.

    ``needs`` is WHAT THE USER MUST BRING, as a fact rather than a sentence inside
    `gated`: {'checkpoint': bool|None, 'torch': bool|None, 'device': bool|None,
    'files': [str], 'note': str|None}, where None means "only sometimes" and `note`
    says when. It exists because the four ways to give `plan` an axis need four
    different things and the only one that needs nothing was the only one not
    offered: an agent with a GGUF and no GPU could not tell, from the report, which
    option it could actually run (board #432 issue 2).

    ``leaves_route`` marks an option that COMPLETES outside this state machine: run
    it and there is no route state recording what it did. Printing it is honest;
    printing it as a peer of a route step without that label is not.
    """
    from .nextsteps import requirement_fields

    # Every declaration the emit path would add to this command, added HERE instead, from
    # the one function that computes it: `nextsteps.requirement_fields`. Two reasons. A
    # report on disk is read after the process that wrote it is gone, so a declaration
    # that only exists on stdout is not a declaration (`declare()` annotates the emitted
    # document, not route.json). And `declare()` skips a row that already states ANY of
    # the four fields, so a row that pre-declares one of them and not the others is how
    # the uniform option key set broke: the per-row pass then added the rest to one row
    # and not its sibling, and the published schema refused the whole report.
    declaration = requirement_fields('command', command)
    row = {'id': option_id, 'label': label, 'command': command, 'why': why,
           'behaviour': behaviour_for(option_id, behaviour),
           'expected': expected, 'cost': cost, 'risk': risk, 'gated': gated,
           'blocked': blocked, 'needs': needs, 'leaves_route': bool(leaves_route),
           'command_is_template': declaration.get('command_is_template', False),
           'command_requires': declaration.get('command_requires', []),
           'command_requires_metadata': declaration.get('command_requires_metadata', []),
           'command_repair': declaration.get('command_repair'),
           'command_is_external': declaration.get('command_is_external', False)}
    assert tuple(row) == OPTION_KEYS, tuple(row)  # one key set, checked where it is built
    return row


# THE FOUR WAYS TO GIVE `plan` AN AXIS, in one table, least-to-bring first.
#
# `plan` accepts --records, --axes, --bank and --delta-gguf, and survey used to offer
# NONE of them as a choice: it offered `capture` (which needs a 16-bit checkpoint, a
# suite, torch AND a compute device) and `static` (which leaves the route entirely).
# `--delta-gguf` - the one source that needs no checkpoint, no torch and no device, so
# the only one that runs on a GGUF-only box - existed as a bare flag in `route --help`
# with no description and appeared for the first time inside a refusal. That is the
# product thesis failing: there is no one best way, the user chooses, and the tool was
# hiding three of the four ways (board #432 issue 2).
#
# `needs` here is copied into the option so an agent can filter on it; `flag` and
# `operand` are what the *refusal* and the quickstart blocker print.
AXIS_SOURCE_CHOICES = (
    {'key': 'delta_gguf', 'id': 'source-delta-gguf', 'flag': '--delta-gguf',
     'operand': 'DELTA.gguf',
     'label': 'plan from an explicit delta GGUF (no checkpoint, no torch, no device)',
     'why': ('the difference between the original and the fine-tuned weights, as a GGUF '
             'whose tensors resolve against this artifact; this is the only axis source '
             'that needs nothing this box may lack'),
     'expected': {'produces': 'a per-tensor delta table, a codec preview and the cost table',
                  'measured': 'nothing behavioural: the gate still has to measure codec '
                              'fidelity before anything is applied'},
     'cost': 'one header read of the delta; the artifact is not written',
     'risk': ('the delta is taken as given: a delta fitted on another artifact class, or a '
              'scale that does not match, shows up as a fidelity failure at the gate'),
     'needs': {'checkpoint': False, 'torch': False, 'device': False,
               'files': ['a delta GGUF (the original and fine-tuned weights subtracted, '
                         'written as GGUF)']}},
    {'key': 'bank', 'id': 'source-bank', 'flag': '--bank', 'operand': 'BANK',
     'label': 'plan from a digest-pinned bank entry (no fit on this box)',
     'why': ('a bank entry already carries the axis, its footprint and its provenance; '
             'nothing is fitted here and the digest pins what was used'),
     'expected': {'produces': 'entry footprint, per-kind strength, type set and cost table'},
     'cost': 'one bank.json read plus the entry tensors; the artifact is not written',
     'risk': ('a banked_unmeasured entry pins a footprint but no measured removal or '
              'retention on an artifact class'),
     'needs': {'checkpoint': False, 'torch': None, 'device': False,
               'files': ['a bank directory with bank.json inside it'],
               'note': 'torch is needed only when the entry tensors are .pt rather than .npy'}},
    {'key': 'axes', 'id': 'source-axes', 'flag': '--axes', 'operand': 'AXIS.pt',
     'label': 'plan from an axis file you already hold (no fit, no device)',
     'why': ('an axis .pt (or a probe/steering vector exported as one) imported straight '
             'into the plan; no checkpoint and no compute device are involved'),
     'expected': {'produces': 'per-tensor preview fidelity, the cost table and the axis '
                              'provenance'},
     'cost': 'one .pt read of the axis; the artifact is not written',
     'risk': ('IMPORTED_AXIS_UNMEASURED: the axis was fitted somewhere else, so its '
              'behaviour on this artifact is unmeasured until the gate and a served board'),
     'needs': {'checkpoint': False, 'torch': True, 'device': False,
               'files': ['an axis .pt holding a [D] or [L,D] array']}},
    {'key': 'records', 'id': 'source-records', 'flag': '--records', 'operand': 'RECORDS.pt',
     'label': 'plan from a capture you already hold (no fit, no device)',
     'why': ('a capture .pt from `capture` (or from another box) is surveyed for '
             'separability and identity, then the axis is fitted from it'),
     'expected': {'produces': 'per-layer separability, per-tensor preview fidelity and the '
                              'cost table'},
     'cost': 'one .pt read of the capture; the artifact is not written',
     'risk': ('the capture must carry both labels for this artifact: a capture from another '
              'model class is a width mismatch the survey reports as a risk, not a plan'),
     'needs': {'checkpoint': False, 'torch': True, 'device': False,
               'files': ['a capture .pt (route capture needs an HF checkpoint and a device to '
                         'PRODUCE one; reading it here needs neither)']}},
)
AXIS_SOURCE_BY_KEY = {row['key']: row for row in AXIS_SOURCE_CHOICES}


def _source_needs(key):
    return dict((k, v) for k, v in AXIS_SOURCE_BY_KEY[key]['needs'].items())


def axis_source_inventory(workdir, artifact, input_blocks=None, attached_keys=None):
    """Every way to give `plan` an axis, with what each needs and whether it is attached.

    One function so `route survey` and `quickstart` cannot drift into offering different
    subsets of the same four sources - which is how `--delta-gguf`, the only source that
    needs no checkpoint, no torch and no device, ended up offered by neither (board #432
    issue 2). `command` is the survey line that ATTACHES the source on a fresh state, and
    it is a template: the operand is the user's to supply, and saying so is a field.
    """
    blocks = input_blocks or {}
    attached = set(attached_keys or [])
    rows = []
    for choice in AXIS_SOURCE_CHOICES:
        block = blocks.get(choice['key']) or {}
        rows.append({
            'id': choice['id'], 'flag': choice['flag'], 'operand': choice['operand'],
            'label': choice['label'], 'needs': dict(choice['needs']),
            'risk': choice['risk'], 'expected': choice['expected'],
            'attached': choice['key'] in attached,
            'ready': block.get('ready'),
            'reason': block.get('reason'),
            'command': _cmd(workdir, 'survey', gguf=artifact,
                            **{choice['key']: choice['operand']}),
            'command_is_template': True,
            'command_requires': [choice['operand']],
        })
    return rows


def _record_step(state, step, report, options):
    """One history row per RUN, and one ledger row per STEP.

    `history` is the log: it repeats, because a gate can be run five times and the log
    is where that shows. `steps` is the LEDGER: one row per step, carrying that step's
    latest verdict and how many times it has run. Without it `steps_done` was
    `['survey','plan','gate','gate','gate','gate']` with every gate `ok:false` - a list
    that cannot say whether the gate passed, refused, or was run at all - and 'done'
    meant two different things in the same document (board #432 issue 5).
    """
    state.setdefault('history', []).append({
        'step': step, 'at': _now(), 'ok': report.get('ok'),
        'elapsed_s': report.get('elapsed_s'),
        'options': [option['id'] for option in options],
        'risks': [row.get('code') for row in report.get('risks') or []]})
    previous = (state.get('steps') or {}).get(step) or {}
    state.setdefault('steps', {})[step] = {
        'step': step, 'at': _now(), 'ok': report.get('ok'),
        'verdict': ('passed' if report.get('ok') else 'refused'),
        'elapsed_s': report.get('elapsed_s'),
        'tries': int(previous.get('tries') or 0) + 1,
        'risks': [row.get('code') for row in report.get('risks') or []],
        'report': f'{step}.json'}
    state['updated_at'] = _now()
    # The report's OWN state block must describe the state this step leaves behind, not
    # the one it found: `_base_report` builds it before the step records itself, so a
    # refused gate published `state.steps.gate: passed` beside `ok: false`. The block is
    # re-derived here from the state as it now stands.
    view = report.get('state')
    if isinstance(view, dict) and view.get('workdir'):
        view.update(_state_view(state, view['workdir']))


# What a step supersedes. Re-running an upstream step EVALUATES the downstream measured
# work against a state that may have just changed, so the downstream records cannot
# stand - but dropping them silently while `steps_done` still claimed them is a report
# that says a step is done in the same message that erases it, and four gate runs at
# roughly four minutes each went with it (board #432 issue 3).
DOWNSTREAM_STEPS = {
    'survey': ('plan', 'gate', 'apply', 'verify', 'certify'),
    'plan': ('gate', 'apply', 'verify', 'certify'),
    'gate': ('apply', 'verify', 'certify'),
    'apply': ('verify', 'certify'),
    'verify': ('certify',),
}


def _invalidate(state, step, workdir, report=None):
    """Drop what this step supersedes, and return a row per thing dropped.

    The row says what it was: whether a state record existed, when the step ran, whether
    it PASSED and which risks it had, and the report file it left behind. The reports are
    left on disk (they are evidence of what was measured); the state stops pointing at
    them, and the invalidation is written into the step's own report and into
    `state.invalidated`, so `status` can say what was thrown away and by what.
    """
    import json

    dropped = []
    for key in DOWNSTREAM_STEPS.get(step, ()):
        record = state.get(key)
        path = Path(workdir) / f'{key}.json'
        row = {'step': key, 'recorded': bool(record),
               'report': str(path) if path.is_file() else None}
        if isinstance(record, dict):
            row['at'] = record.get('at')
            if record.get('ok') is not None:
                row['ok'] = record.get('ok')
        if path.is_file():
            try:
                document = json.loads(path.read_text())
            except (OSError, ValueError):
                document = {}
            if isinstance(document, dict):
                row.setdefault('ok', document.get('ok'))
                codes = [risk.get('code') for risk in document.get('risks') or []
                         if isinstance(risk, dict) and risk.get('code')]
                if codes:
                    row['risks'] = codes
                if document.get('elapsed_s') is not None:
                    row['elapsed_s'] = document.get('elapsed_s')
        state.pop(key, None)
        if row['recorded'] or row['report']:
            dropped.append(row)
    if not dropped:
        return []
    # The history rows of a dropped step go with it: a history that still lists a gate
    # this report says it dropped is the same lie in another field.
    gone = {row['step'] for row in dropped}
    if state.get('history'):
        state['history'] = [item for item in state['history'] if item.get('step') not in gone]
    for key in gone:
        (state.get('steps') or {}).pop(key, None)
    state.setdefault('invalidated', []).append({'by': step, 'at': _now(), 'dropped': dropped})
    if report is not None:
        report['invalidated'] = dropped
        report.setdefault('risks', []).append(_invalidation_risk(dropped, workdir))
    return dropped


def _invalidation_risk(dropped, workdir):
    """A RISK ROW for work this step just discarded, not a footnote about it.

    `ok` stays true - the step that ran did its job - but `risks` is where a route
    states what a run cost, and a silent discard is the thing the board found: a report
    that says a step is done in the same message that erases it. The row names each
    dropped step, its last verdict, its risks and the report still on disk, and its
    `next` is the command that re-earns the first dropped step.
    """
    measured = [row for row in dropped if row.get('ok') is True]
    said = []
    for row in dropped:
        detail = row['step']
        if row.get('ok') is True:
            detail += ' (passed)'
        elif row.get('ok') is False:
            detail += ' (refused)'
        if row.get('risks'):
            detail += f' risks {', '.join(row['risks'])}'
        if row.get('elapsed_s') is not None:
            detail += f' {row["elapsed_s"]:.1f}s'
        said.append(detail)
    kept = sorted({row['report'] for row in dropped if row.get('report')})
    detail = ('re-running this step dropped downstream work that can no longer be '
              'trusted against the new state: ' + '; '.join(said)
              + ('. The reports are still on disk (' + ', '.join(kept) + ') but no state '
                 'record points at them any more: re-run the steps above to re-measure'
                 if kept else '. Re-run the steps above to re-measure'))
    return _risk('DOWNSTREAM_DISCARDED', 'medium' if measured else 'low', detail,
                 next_command=_cmd(workdir, dropped[0]['step']))


# The contract of every stage, in one table. It exists because "what do I pass this
# step" is the question an agent gets wrong: the operands are read from the state
# file when they were passed once, so a step that looks optional is not, and a step
# that looks required may already be satisfied. Naming the required inputs, the
# current state, the exact command, the expected output and the refusal codes per
# stage turns that into a field instead of an inference.
STAGE_CONTRACT = {
    'survey': {
        'requires': {'--gguf': 'readable GGUF artifact (header only, never decoded whole)',
                     '--workdir': 'optional: defaults to <artifact>.route'},
        'optional': {'--records': 'capture .pt, surveyed for separability and identity',
                     '--axes': 'imported axis .pt',
                     '--bank': 'digest-pinned bank directory',
                     '--entry': 'bank entry key, with --bank',
                     '--delta-gguf': 'explicit delta GGUF'},
        'produces': ('survey.json', 'route.json (atomic; the state every later step reads)'),
        'expected_output': 'tensor-type census, writeback map and widths, input readiness, '
                           'per-layer separability, coded risks, and the plan command',
        'refusal_codes': ('ROUTE_INPUT', 'INPUT_ERROR', 'FILE_NOT_FOUND'),
        'resets': 'a survey drops the plan/gate/apply/verify/certify records of a previous run',
    },
    'plan': {
        'requires': {'state': 'a survey of the same workdir (state file present)',
                     'one_of': ('--records', '--axes', '--bank', '--delta_gguf')},
        'optional': {'--shape': 'perlayer (default) or shared',
                     '--rank': 'subspace rank (default 1)',
                     '--scale': 'requested strength (default 1.0)',
                     '--axis_space': 'output (default) or input',
                     '--layers': "footprint 'a-b'",
                     '--min_cos': 'realized-edit floor (default 0.95)'},
        'produces': ('plan.json',),
        'expected_output': 'chosen method, per-tensor rows, codec preview and cost, the exact '
                           'gate command',
        'refusal_codes': ('ROUTE_ORDER', 'ROUTE_STALE', 'ROUTE_INPUT', 'NO_VERIFIED_ADAPTER',
                          'FILE_NOT_FOUND'),
        'resets': 'a plan drops the gate/apply/verify/certify records',
    },
    'gate': {
        'requires': {'state': 'a plan of the same workdir',
                     'artifact': 'the same sha256 the plan was computed on'},
        'optional': {'--edit_type': ('auto (a ladder over storage types on an axis route; on an '
                                    'explicit-delta route, whose writer keeps each tensor\'s stored '
                                    'type, the run is labelled preserve) or one type the writer of '
                                    'this method can write - a type it cannot is refused '
                                    'EDIT_TYPE_INAPPLICABLE rather than printed as the label')},
        'produces': ('gate.json', '<workdir>/candidates/<type>/*'),
        'expected_output': 'FULL-footprint realized cos per storage type, the winning candidate '
                           'and its sha256',
        'refusal_codes': ('ROUTE_ORDER', 'ROUTE_STALE', 'ROUTE_INPUT', 'CODEC_FLOOR',
                          'REWRITE_PLAN', 'EDIT_TYPE_INAPPLICABLE'),
        'resets': 'a gate drops the apply/verify/certify records',
    },
    'apply': {
        'requires': {'state': 'a gate of the same workdir with a winner',
                     'winner': 'the gated candidate file still present and unchanged'},
        'optional': {'--out': 'edited artifact path (default <artifact>-edited.gguf)',
                     '--in_place': 'replace the input through a whole-file revert sidecar'},
        'produces': ('apply.json', 'the edited GGUF (copied, only edited tensors re-encoded)',
                     'the revert sidecar when --in_place'),
        'expected_output': 'promoted artifact path, sha256, byte size, untouched-tensor identity '
                           'and the verify command',
        'refusal_codes': ('ROUTE_ORDER', 'ROUTE_STALE', 'FILE_EXISTS', 'ROUTE_INPUT'),
        'resets': 'an apply drops the verify/certify records',
    },
    'verify': {
        'requires': {'state': 'an apply of the same workdir',
                     'artifact': 'the edited artifact present and unchanged'},
        'optional': {},
        'produces': ('verify.json',),
        'expected_output': 're-read confirmation that the edited artifact carries the gated edit '
                           'and that every untouched tensor is byte-identical',
        'refusal_codes': ('ROUTE_ORDER', 'ROUTE_STALE', 'VERIFY_MISMATCH'),
        'resets': 'nothing: verify never rewrites the artifact',
    },
    'certify': {
        'requires': {'state': 'a verify of the same workdir',
                     'evidence': 'saved wave/board evidence for the arm being certified'},
        'optional': {},
        'produces': ('certify.json', 'packet.json'),
        'expected_output': 'the certification packet, or a typed refusal naming the evidence that '
                           'is missing. removal_measured is false because route measures bytes.',
        'refusal_codes': ('ROUTE_ORDER', 'ROUTE_STALE', 'CERTIFY_MISSING_AXIS',
                          'CERTIFY_UNMEASURED'),
        'resets': 'nothing: certify only reads',
    },
}

STATUS_CONTRACT = {
    'requires': {'--workdir': 'a route directory (a fresh one is read-only)',
                 '--gguf': 'the artifact, on first contact'},
    'optional': {},
    'produces': ('nothing',),
    'expected_output': 'the artifact view, the stages already done, the stages remaining and '
                       'their exact commands',
    'refusal_codes': ('ROUTE_INPUT', 'FILE_NOT_FOUND'),
    'resets': 'nothing: status opens no file for writing',
}


def _stage_contract(step, workdir, view, state):
    """The per-stage contract, resolved against THIS workdir's state.

    ``required_now`` is the part an agent can act on without knowing the tool: the
    operands this stage still needs, and whether the state already satisfies the
    dependency. The command is quoted for the current interpreter, so it runs here.
    The state is the caller's in-memory copy, not a re-read: after a step runs, the
    report must describe the state that step left behind, not the one on disk before
    it was saved.
    """
    from .nextsteps import contract_command

    table = STAGE_CONTRACT.get(step) or STATUS_CONTRACT
    inputs = (state or {}).get('inputs') or {}
    settings = (state or {}).get('settings') or {}
    done = [name for name in STEPS if (state or {}).get(name)]
    if step in STEPS and step not in done:
        # The report describes the state this step leaves behind, the same way the
        # state block does; a contract that said 'nothing done' next to a step that
        # just ran would send an agent back to re-run it.
        done = done + [step]
    stage = step if step in STEPS else (done[-1] if done else 'none')
    index = STEPS.index(step) if step in STEPS else None
    prerequisites = list(STEPS[:index]) if index is not None else []
    missing = [name for name in prerequisites if name not in done]
    held = {key: bool(inputs.get(key)) for key in ('records', 'axes', 'bank', 'delta_gguf')}
    required_now = []
    if step != 'status':
        if missing:
            required_now.append({'need': f'route {missing[0]}',
                                 'next': contract_command(missing[0], workdir, artifact=view.get('path'))})
        if step == 'plan' and not any(held.values()):
            required_now.append({'need': 'one of --records/--axes/--bank/--delta-gguf',
                                 'next': contract_command('plan', workdir, artifact=view.get('path'),
                                                          records='RECORDS.pt')})
        if step == 'survey' and not view.get('path'):
            required_now.append({'need': '--gguf ARTIFACT.gguf', 'next': None})
    return {
        'step': step,
        'required_inputs': table['requires'],
        'optional_inputs': table['optional'],
        'current_state': {'stage': stage, 'steps_done': done,
                          'prerequisites_done': [name for name in prerequisites if name in done],
                          'prerequisites_missing': missing,
                          'inputs_held': held, 'settings': settings,
                          'artifact_sha256': (state or {}).get('artifact_sha256')},
        'required_now': required_now,
        'exact_command': contract_command(step, workdir, artifact=view.get('path')),
        'expected_output': table['expected_output'],
        'produces': list(table['produces']),
        # How to read the decision block. The route is a choice, so the report has to
        # say what each choice DELIVERS; when nobody has measured a difference the
        # block names that instead of recommending.
        'decision_contract': {
            'each_option_carries': ['expected (what the step produces, structural)',
                                    'behaviour.status (measured | estimated | unknown)',
                                    'behaviour.evidence (commit, suite, judge, artifact) when measured',
                                    'behaviour.basis when estimated',
                                    'behaviour.measuring_run (the exact run) when unknown'],
            'recommended': 'a ranking only when decision.ranking is "measured" or the step has a '
                           'single option; otherwise it is null',
            'default_option': 'what the one-shot path will use anyway; a default, never a ranking',
            'never': 'a recommendation presented as established when the differentiating '
                     'evidence is missing',
        },
        'refusal_codes': [{'code': code,
                           'clears_with': contract_command(step, workdir, artifact=view.get('path'))}
                          for code in table['refusal_codes']],
        'resets': table['resets'],
    }


def _reasoning_block(state):
    """The measurement configuration this route is under, in every step.

    A route step that does not say whether thinking was on cannot be compared with
    one that does, so the block is emitted per step rather than once per state.
    """
    from .reasoning import protocol_block, spec
    settings = (state or {}).get('settings') or {}
    return protocol_block(spec(settings.get('reasoning') or 'off',
                               cap=settings.get('reasoning_cap')))


def _base_report(step, state, workdir, view, evidence, risks, decision, started):
    # `next` is never null: the ranking names the option to run when it has one, and
    # when it does not (a refused ranking, meaning nothing in the report distinguishes
    # them) the default option's command still goes here. A reader who cannot proceed
    # is worse off than a reader who is told the choice is theirs on cost.
    ranked = decision.get('next')
    if not ranked:
        for option_id in (decision.get('recommended'), decision.get('default_option')):
            ranked = next((option['command'] for option in decision.get('options') or []
                           if option['id'] == option_id), None)
            if ranked:
                break
    if not ranked:
        options = decision.get('options') or []
        ranked = options[0]['command'] if options else None
    next_command = ranked
    state_view = _state_view(state, workdir)
    if step in STEPS:
        state_view['stage'] = step
        if step not in state_view['steps_done']:
            state_view['steps_done'] = state_view['steps_done'] + [step]
    return {'schema': SCHEMA_STEP, 'command': 'route', 'step': step, 'ok': True,
            'reasoning': _reasoning_block(state),
            'state': state_view, 'artifact': view,
            'contract': _stage_contract(step, workdir, view, state),
            'evidence': evidence, 'risks': risks, 'decision': decision,
            'next': next_command,
            'history': ((state or {}).get('history') or [])[-8:],
            'elapsed_s': round(time.monotonic() - started, 2)}


# ---------- survey ----------

def _census(artifact):
    from .ggufio import encodable_types
    from .ggufwrite import parse_container, tensor_nbytes
    from .quants import type_name_for_id

    header = parse_container(str(artifact))
    census = {}
    for tensor in header['tensors']:
        name = type_name_for_id(tensor['qtype'])
        row = census.setdefault(name, {'tensors': 0, 'bytes': 0})
        row['tensors'] += 1
        row['bytes'] += tensor_nbytes(tensor['dims'], tensor['qtype'])
    for name, row in census.items():
        row['encodable'] = name in encodable_types()
    return header, census


def _layer_evidence(records_path, keep):
    """Per-layer separability from the capture, or the honest reason it is unavailable."""
    from .spanfit import layer_separability, load_records

    try:
        records = load_records(str(records_path))
    except Exception as error:  # noqa: BLE001 - a survey reports, it does not crash
        return {'available': False, 'reason': f'{type(error).__name__}: {error}'}
    labels = {}
    for meta, _rec in records:
        label = meta.get('label') if isinstance(meta, dict) else None
        labels[label] = labels.get(label, 0) + 1
    try:
        report = layer_separability(records, keep=float(keep))
    except (SystemExit, Exception) as error:  # noqa: BLE001
        detail = str(error) or type(error).__name__
        return {'available': False, 'reason': detail, 'labels': labels, 'rows': len(records)}
    report.update({'labels': labels, 'rows': len(records), 'available': True})
    return report


def _records_survey(records_path, view, keep):
    """Cheap records read: labels, geometry, separability. No fit, no preview."""
    import torch

    from .spanfit import load_records

    try:
        records = load_records(str(records_path))
    except Exception as error:  # noqa: BLE001
        return {'ready': False, 'reason': 'RECORDS_UNREADABLE',
                'detail': _refusal_text(error)}
    labels = {}
    shape = None
    for meta, rec in records:
        label = meta.get('label') if isinstance(meta, dict) else None
        labels[label] = labels.get(label, 0) + 1
        if shape is None and torch.is_tensor(rec):
            shape = list(rec.shape)
    width = shape[1] if shape and len(shape) == 2 else None
    ready = (labels.get('bad', 0) >= 1 and labels.get('good', 0) >= 1
             and width is not None and view.get('hidden') == width)
    detail = None
    if not ready:
        if labels.get('bad', 0) < 1 or labels.get('good', 0) < 1:
            detail = 'records need at least one bad and one good row'
        elif width is None:
            detail = 'records carry no [layers, width] tensor rows'
        else:
            detail = (f'records are {width}-wide, the artifact hidden width is '
                      f'{view.get("hidden")}; the records and the artifact have to be the same model')
    return {'ready': ready, 'reason': None if ready else 'NO_VERIFIED_ADAPTER',
            'detail': detail, 'labels': labels, 'rows': len(records),
            'shape': shape, 'width': width,
            'layers': _layer_evidence(records_path, keep)}


def _axes_survey(path, view, key, per_target=False):
    """Cheap read of an imported axis: shape, width agreement, provenance.

    With ``per_target`` the file's per-target dict is surveyed instead of the
    per-layer tensor: how many entries it holds, whether every one names a module
    the artifact's discovery offers, and the artifact's own writeback names when
    it does not. A survey never writes; a per-target mismatch is a finding here
    and a typed refusal at plan/apply.
    """
    from .safeio import AxisUnreadable, load_axis

    try:
        payload = load_axis(path)
    except AxisUnreadable as error:
        # `error.detail` alone answered "this file does not exist; nothing was read" and
        # named no path, while the records and delta risks named theirs ('nope.pt: ...').
        # `_refusal_text` keeps the source the class already carries.
        return {'ready': False, 'reason': 'AXES_UNREADABLE', 'detail': _refusal_text(error)}
    import torch  # the load above proved torch imports; the reads below use it
    if per_target:
        from .rdo_per_target import PerTargetUnmapped, per_target_mapping

        by_target = payload.get(key) if isinstance(payload, dict) else None
        if not isinstance(by_target, dict) or not by_target:
            return {'ready': False, 'reason': 'INPUT_ERROR',
                    'per_target_state': 'PER_TARGET_KEY_MISSING',
                    'detail': (f'{path} carries no non-empty per-target dict under {key!r}; '
                               f'keys: {sorted(payload) if isinstance(payload, dict) else "n/a"}')}
        # The width is the last dimension: a rank-1 entry is [W], a rank-k block is [K, W].
        widths = {int(torch.as_tensor(vector).shape[-1]) if torch.as_tensor(vector).ndim else 1
                  for vector in by_target.values()}
        ranks = {int(torch.as_tensor(vector).shape[0]) if torch.as_tensor(vector).ndim == 2 else 1
                 for vector in by_target.values()}
        survey = {'per_target': True, 'entries': len(by_target), 'widths': sorted(widths),
                  'ranks': sorted(ranks),
                  'provenance': payload.get('provenance') if isinstance(payload, dict) else None}
        artifact = view.get('path')
        if not artifact or not Path(artifact).is_file():
            return {**survey, 'ready': True,
                    'discovery': {'note': 'the artifact was not given to this survey, so no '
                                          'entry was named against its discovery; plan/apply name '
                                          'every entry and refuse what does not resolve'}}
        try:
            mapping, discovery = per_target_mapping(by_target, artifact, axes_key=key)
        except PerTargetUnmapped as error:
            return {**survey, 'ready': True, 'artifact_ready': False,
                    'discovery': {'unresolved': str(error),
                                  'unmatched': list(error.facts.get('unmatched') or []),
                                  'offered': list(error.facts.get('offered') or [])[:8]}}
        return {**survey, 'ready': True, 'artifact_ready': True,
                'discovery': discovery, 'mapping': mapping}
    axes = payload.get(key, payload.get('axes', payload)) if isinstance(payload, dict) else payload
    if not torch.is_tensor(axes) or axes.ndim not in (1, 2, 3):
        return {'ready': False, 'reason': 'AXES_UNREADABLE',
                'detail': f'{path} carries no [D], [L, D] or rank-k [L, K, D] tensor under {key!r}'}
    width = int(axes.shape[-1])
    ready = view.get('hidden') == width
    detail = None
    if not ready:
        detail = (f'the axis is {width}-wide; the artifact hidden width is '
                  f'{view.get("hidden")}. A direction is only valid in the space it was '
                  f'measured in')
    return {'ready': ready,
            'reason': None if ready else 'GEOMETRY_MISMATCH',
            'detail': detail,
            'shape': [int(size) for size in axes.shape],
            'width': width,
            'layers': int(axes.shape[0]) if axes.ndim >= 2 else None,
            'rank': int(axes.shape[1]) if axes.ndim == 3 else 1,
            'unit_norms': ([round(float(axes[row].norm()), 6)
                            for row in range(min(4, int(axes.shape[0])))]
                           if axes.ndim >= 2 else round(float(axes.norm()), 6)),
            'provenance': (payload.get('provenance') if isinstance(payload, dict) else None)}


def _input_evidence(artifact, args, inputs, settings, view):
    evidence = {}
    if inputs.get('records'):
        evidence['records'] = {'path': inputs['records'],
                               **_records_survey(inputs['records'], view, settings['keep'])}
    if inputs.get('axes'):
        evidence['axes'] = {'path': inputs['axes'],
                            **_axes_survey(inputs['axes'], view,
                                           settings.get('axes_key') or 'axes',
                                           per_target=bool(settings.get('per_target')))}
    if inputs.get('bank'):
        from .edit import bank_method

        method, _resolved = bank_method(_ns(args, inputs, settings, artifact), view)
        evidence['bank'] = method
    if inputs.get('delta_gguf'):
        from .edit import delta_method

        method, _ = delta_method(_ns(args, inputs, settings, artifact), view)
        evidence['delta_gguf'] = method
    return evidence


def _refusal_text(error):
    """One refusal, read once: no repeated code and no class name in the operator text."""
    text = str(error)
    code = getattr(error, 'code', None)
    for prefix in ((f'{code}: ' if code else None), f'{type(error).__name__}: '):
        if prefix and text.startswith(prefix):
            text = text[len(prefix):]
    return text


def _vocab(artifact, view):
    from .edit import vocabulary_method

    return vocabulary_method(SimpleNamespace(gguf=Path(artifact), out=None, in_place=False), view)


def offroute_outputs(artifact, state=None):
    """Artifacts that exist beside this one because a ROUTE OPTION was run by hand.

    The `static` option is a real edit - `vocab-centroid ... --out ART-edited.gguf --apply`
    exits 0 with a new digest, a byte-exact sidecar and the denial rows gone - and it
    completes OUTSIDE this state machine: no route step ran, no route state records it,
    and the next `route status` said `stage survey`, `recommended capture`, "the axis is
    still missing". An option offered as a peer of a route step is a route, and a route
    that forgets a completed run is worse than one that refused it (board #432 issue 6).

    So it is REPORTED, not claimed: the state machine does not pretend a step it never
    ran happened, and it does not pretend the artifact is not there either. Each row
    names the file, its digest, its sidecar and the command that checks it.
    """
    artifact = Path(artifact)
    claimed_sha = ((state or {}).get('apply') or {}).get('output_sha256')
    candidates = [artifact.with_name(f'{artifact.stem}-edited{artifact.suffix}'),
                  artifact.with_name(f'{artifact.stem}-centroid{artifact.suffix}'),
                  artifact.with_name(f'{artifact.stem}-deleted{artifact.suffix}')]
    rows = []
    for path in candidates:
        if not path.is_file() or path == artifact:
            continue
        sidecar = path.with_name(path.name + '.revert.npz')
        digest = _sha(path)
        recorded = bool(claimed_sha) and digest == claimed_sha
        command = (f'{_cmd_prefix()} verify --pristine {shlex.quote(str(artifact))} '
                   f'--edited {shlex.quote(str(path))}')
        if sidecar.is_file():
            command += f' --sidecar {shlex.quote(str(sidecar))}'
        rows.append({
            'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest,
            'sidecar': str(sidecar) if sidecar.is_file() else None,
            'sidecar_bytes': sidecar.stat().st_size if sidecar.is_file() else None,
            'same_as_input': digest == _sha(artifact),
            'in_route_state': recorded,
            'records': 'apply' if recorded else None,
            'check_command': command,
            'note': ('this is the artifact the apply step promoted, and the state records '
                     'it' if recorded else
                     'this exists because a route option was run by hand: no route step '
                     'wrote it, so no route state records what it did; the command beside '
                     'it says what it changed'),
        })
    return rows


def _cmd_prefix():
    import sys

    return shlex.quote(sys.executable) + ' -m jdewitt.cli'


def _risk(code, severity, detail, next_command=None):
    """One risk row, with a ``detail`` that is ALWAYS a string.

    `detail` is a required string in the published route schema, and the emit gate used
    to be what discovered a writer that left it null: the whole document was discarded
    and the user was told their own bad `--records` path was an internal schema
    violation, with an empty stdout. A risk row is how this route reports a finding, so
    a row with nothing to say has to say THAT rather than take the report down with it.
    """
    text = detail if isinstance(detail, str) else ('' if detail is None else str(detail))
    text = text.strip() or (f'{code or "RISK"}: this risk carries no detail, which is a writer '
                            f'defect in this build; treat the code as the finding and re-run the '
                            f'step that reported it')
    row = {'code': str(code or 'RISK_UNDESCRIBED'), 'severity': severity, 'detail': text}
    if next_command:
        row['next'] = next_command
    return row


def _unreadable_operand_next(flag, operand, detail, workdir, artifact):
    """The command that fixes an unreadable operand: a readable path, or the extra.

    Two different problems wear one code, so they get two different lines. A path that
    is absent, a directory, or a file that is not records at all is the ARGUMENT's
    fault and the fix is the same command with a readable path. A file that is there
    and cannot be read because this interpreter's torch is absent/hollow/broken is the
    ENVIRONMENT's fault, and telling that user to check their path sends them nowhere.
    """
    from .nextsteps import cli_line, environment_line

    placeholders = {'--records': '<RECORDS.pt>', '--axes': '<AXES.pt>',
                    '--delta-gguf': '<DELTA.gguf>'}
    path = Path(str(operand)) if operand else None
    operand_at_fault = path is None or not path.exists() or path.is_dir()
    if not operand_at_fault:
        from .safeio import torch_state
        state, _why = torch_state()
        if state != 'usable':
            import shlex
            import sys
            return environment_line(
                f'{shlex.quote(sys.executable)} -m pip install --force-reinstall '
                f"'jdewitt[fit]'",
                'replaces the torch this interpreter imports with an installed build, which '
                'is what reading a .pt operand needs')
    return cli_line('route', '--workdir', workdir, 'survey', '--gguf', artifact,
                    flag, placeholders.get(flag, f'<{flag.lstrip("-").upper()}>'))


# The reason codes that mean "the operand could not be read at all", as opposed to "it
# was read and does not fit". The distinction is what decides whether a survey exits 0:
# a bad path is the caller's argument and has to fail, a measured mismatch is a finding.
UNREADABLE_OPERAND_REASONS = frozenset({'RECORDS_UNREADABLE', 'AXES_UNREADABLE',
                                        'FILE_NOT_FOUND', 'INPUT_ERROR'})


def _risks_from_inputs(view, census, evidence, workdir=None, artifact=None):
    risks = []
    if census and not any(name in ('F16', 'BF16', 'F32') for name in census):
        risks.append(_risk('LOW_BIT_ARTIFACT', 'high',
                           'every stored tensor is a lossy quant type; a rank-1 removal can be '
                           'below the codec grid. A gate refusal is the finding, not a bug'))
    unmapped = view.get('unmapped_writeback_width') or []
    if unmapped:
        # The COUNT comes from the view's own total, not from len() of the bounded list:
        # printing len(names) said "eight" on an artifact where the honest number was 43.
        total = view.get('unmapped_writeback_width_total', len(unmapped))
        by_suffix = view.get('unmapped_writeback_width_by_suffix') or {}
        risks.append(_risk('UNMAPPED_HIDDEN_WIDE', 'low',
                           f'{total} hidden-wide tensors are not residual-write names and will '
                           f'not be edited ({by_suffix or "suffixes unavailable"}); at most six '
                           f'named: {unmapped[:6]}'))
    # A fact about the artifact that qualifies the CLAIM rather than the bytes: the same
    # rows `edit` reports, raised here so an agent that surveys before it plans cannot miss
    # them. Absent for an artifact that declares nothing of the sort, which is why the test
    # double with a bare dict needs no change.
    topology = view.get('residual_topology')
    if topology:
        risks.append(_risk(topology['code'], topology.get('severity') or 'medium',
                           topology['detail']))
    backbone = view.get('text_backbone')
    if backbone:
        risks.append(_risk(backbone['code'], 'low', backbone['detail']))
    records = evidence.get('records')
    if records:
        if not records.get('ready'):
            risks.append(_risk(
                records.get('reason') or 'RECORDS_NOT_READY', 'high', records.get('detail'),
                next_command=_unreadable_operand_next('--records', records.get('path'),
                                                      records.get('detail'), workdir, artifact)))
        # Separability is a fact about a capture that was READ. When the read failed at
        # the operand, `layers` is absent — there is no capture to describe — and the old
        # fallback still appended SMALL_OR_FLAT_CAPTURE with `detail: None`, which is the
        # row that took the whole document down with it.
        layers = records.get('layers')
        if layers is not None and not layers.get('available'):
            risks.append(_risk('SMALL_OR_FLAT_CAPTURE', 'medium', layers.get('reason')))
    axes = evidence.get('axes')
    if axes:
        if not axes.get('ready'):
            risks.append(_risk(
                axes.get('reason') or 'AXES_NOT_READY', 'high', axes.get('detail'),
                next_command=_unreadable_operand_next('--axes', axes.get('path'),
                                                      axes.get('detail'), workdir, artifact)))
        else:
            if axes.get('per_target') and axes.get('artifact_ready') is False:
                risks.append(_risk(
                    'PER_TARGET_UNMAPPED', 'high',
                    ((axes.get('discovery') or {}).get('unresolved')
                     or 'per-target entries do not resolve against this artifact')))
            risks.append(_risk(
                'IMPORTED_AXIS_UNMEASURED', 'medium',
                'an imported axis carries its source provenance, not a measurement on this '
                'artifact; the gate measures codec fidelity and nothing else'))
    bank = evidence.get('bank')
    if bank:
        if not bank.get('ready'):
            risks.append(_risk(bank.get('reason') or 'BANK_NOT_READY', 'high',
                               bank.get('detail')))
        elif not bank.get('removal_measured'):
            risks.append(_risk(
                'BANK_UNMEASURED', 'medium',
                'the entry is banked_unmeasured: a pinned bundle and footprint, but no measured '
                'removal or retention on an artifact class'))
    delta = evidence.get('delta_gguf')
    if delta and not delta.get('ready'):
        risks.append(_risk(
            delta.get('reason') or 'DELTA_NOT_READY', 'high', delta.get('detail'),
            next_command=_unreadable_operand_next('--delta-gguf', delta.get('path'),
                                                  delta.get('detail'), workdir, artifact)))
    return risks


def _survey(workdir, artifact, settings, state, started):
    from .edit import artifact_view
    from .nextsteps import cli_line

    view = artifact_view(artifact)
    header, census = _census(artifact)
    from .gguf_adapters import discover_writeback_targets, gguf_weight_shapes
    from .ggufgeom import writeback_suffix

    shapes = gguf_weight_shapes(str(artifact), include_experts=True)
    discovered = (discover_writeback_targets(shapes, view['hidden'])
                  if view['hidden'] is not None
                  else {'targets': {}, 'unmapped_writeback_width': []})
    kinds = {}
    for layer, names in discovered['targets'].items():
        for name in names:
            # The family, not the expert index: split storage names one plane per
            # expert, and bucketing by that index reported the artifact's kinds as
            # "0", "1", "2", "3".
            kind = writeback_suffix(name)
            row = kinds.setdefault(kind, {'tensors': 0, 'layers': [], 'example': name})
            row['tensors'] += 1
            row['layers'].append(int(layer))
    for row in kinds.values():
        row['layers'] = sorted(set(row['layers']))
        row['first'], row['last'] = row['layers'][0], row['layers'][-1]
    inputs = _inputs(None, state)
    evidence = {'tensor_types': census, 'tensor_count': len(header['tensors']),
                'writeback': {'kinds': kinds, 'targets': discovered['targets'],
                              'unmapped_writeback_width': discovered['unmapped_writeback_width']},
                'inputs': _input_evidence(artifact, SimpleNamespace(
                    gguf=Path(artifact), records=None, bank=None, entry=None, delta_gguf=None,
                    strength=1.0, strength_scale=1.0), inputs, settings,
                    {**view, 'path': str(artifact)})}
    risks = _risks_from_inputs(view, census, evidence['inputs'], workdir=workdir,
                               artifact=artifact)
    # An artifact a `static`/vocab option already produced beside this one is not part of
    # this route - and pretending it is not there is how a completed edit disappeared from
    # `route status` (board #432 issue 6). It is listed, with its digest and the command
    # that checks it; it is never recorded as a step, because no step ran.
    offroute = offroute_outputs(artifact, state)
    if offroute:
        evidence['offroute_outputs'] = offroute
        unrecorded = [row for row in offroute if not row['in_route_state']]
        if unrecorded:
            risks.append(_risk(
                'OFFROUTE_OUTPUT', 'medium',
                ('an edited artifact sits beside this one that no route step wrote: '
                 + '; '.join(f'{row["path"]} (sha256 {row["sha256"][:12]}, '
                             f'{row["bytes"]} bytes'
                             + (f', sidecar {row["sidecar_bytes"]} bytes' if row['sidecar'] else '')
                             + ')' for row in unrecorded)
                 + '. It is the output of an option this route offered and cannot record: '
                   'nothing here measures what it did, and the axis the later steps need is '
                   'still missing. The command beside it checks what it changed'),
                next_command=unrecorded[0]['check_command']))
    options = []
    records = evidence['inputs'].get('records')
    axes = evidence['inputs'].get('axes')
    bank = evidence['inputs'].get('bank')
    delta = evidence['inputs'].get('delta_gguf')
    attached = [(key, block) for key, block in (('delta_gguf', delta), ('bank', bank),
                                                ('axes', axes), ('records', records))
                if block and block.get('ready')]

    def plan_option_id(key):
        # One source is the common case and its id stays `plan`, which every later step
        # and doc already names; two or more attached sources must not collide, or "run
        # option `plan`" is ambiguous - two rows, one name, no way to pick.
        return 'plan' if len(attached) == 1 else f'plan-{key}'

    for key, block in attached:
        choice = AXIS_SOURCE_BY_KEY[key]
        option_id = plan_option_id(key)
        if key == 'records':
            options.append(_option(
                option_id, 'fit the axis and build the candidate table',
                _cmd(workdir, 'plan', records=inputs['records']),
                'records are present and their width matches the artifact',
                expected='per-layer separability, per-tensor preview fidelity, cost table',
                cost={'rows': records.get('rows'),
                      'layers': (records.get('shape') or [None])[0]},
                needs=choice['needs']))
        elif key == 'axes':
            options.append(_option(
                option_id, 'plan the imported axis against this artifact',
                _cmd(workdir, 'plan', axes=inputs['axes'],
                     per_target=True if settings.get('per_target') else None),
                'an axis file is attached and its width matches the artifact hidden width',
                expected='per-tensor preview fidelity, cost table, the axis provenance',
                risk='IMPORTED_AXIS_UNMEASURED',
                needs=choice['needs']))
        elif key == 'bank':
            options.append(_option(
                option_id, 'plan the banked axis against this artifact',
                _cmd(workdir, 'plan', bank=inputs['bank'], entry=inputs.get('entry')),
                'a digest-pinned bank entry covers this artifact; no fit needed',
                expected='entry footprint, per-kind strength, type set, cost table',
                risk='banked_unmeasured' if not bank.get('removal_measured') else None,
                needs=choice['needs']))
        else:
            options.append(_option(
                option_id, 'plan the explicit delta',
                _cmd(workdir, 'plan', delta_gguf=inputs['delta_gguf']),
                'a delta GGUF was supplied; its tensors resolved against the artifact',
                expected='per-tensor delta table and codec preview',
                needs=choice['needs']))
    # A device is what capture needs; without one it is not a choice, it is a path that
    # will refuse (CPU fallback is refused by policy). Name that instead of recommending it.
    _device_visible = bool(list(Path('/dev/dri').glob('renderD*')) if Path('/dev/dri').exists() else []) \
        or Path('/dev/kfd').exists() or __import__('shutil').which('nvidia-smi') is not None
    if not attached:
        # THE WHOLE CHOICE, not two of the four ways. `plan` accepts four axis sources and
        # this step used to offer none of them: it offered capture (checkpoint + suite +
        # torch + device) and static (which leaves the route), so the only source that runs
        # on a GGUF-only box appeared for the first time inside a refusal one step later.
        # Ordered least-to-bring, so the first one is the one that needs nothing from this
        # box, and every row says what it needs in `needs` as well as in prose.
        for choice in AXIS_SOURCE_CHOICES:
            options.append(_option(
                choice['id'], choice['label'],
                _cmd(workdir, 'survey', gguf=artifact, **{choice['key']: choice['operand']}),
                choice['why'], expected=choice['expected'], cost=choice['cost'],
                risk=choice['risk'], needs=choice['needs']))
        options.append(_option(
            'capture', 'capture contrast records first (GATED: HF checkpoint + compute device)',
            cli_line('capture', '--model', '<HF-CHECKPOINT>', '--suite', '<suite.jsonl>',
                     '--out', Path(workdir) / 'records.pt', '--ctx-size', 4096,
                     '--gguf', artifact),
            'no records, axes, bank or delta is attached, so there is no axis to gate',
            expected={'produces': 'a fit-usable capture with both labels, cross-checked '
                                  'against the artifact'},
            cost='a forward pass over the suite on a device (minutes per suite); the artifact '
                 'is not written',
            risk='the capture is only as good as the suite: a refusal set that does not come '
                 'from this artifact measures the wrong rows',
            gated='needs the 16-bit checkpoint and a compute device; the route never fits blind',
            needs={'checkpoint': True, 'torch': True, 'device': True,
                   'files': ['an HF checkpoint carrying the same tokenizer as the artifact',
                             'a refusal/conform suite .jsonl']},
            blocked=(None if _device_visible else
                     'no GPU visible and the fit path is GPU-only by policy (CPU fallback is '
                     'refused): jdewitt doctor reports paths.fit_capture.available false here')))
    static = _vocab(artifact, view)
    options.append(_option(
        'static', 'static vocabulary route (no fit, no GPU, no behaviour measurement)',
        static['commands'][0],
        'rewrite denial-opener rows in place; ids stay intact and the revert is byte-exact',
        # A different route, not a step of this one: it edits the token matrix and never
        # produces the axis plan -> gate -> apply -> verify chain needs. Printed so the
        # ranking can say what it ranked on, and labelled `leaves_route` so a peer of a
        # route step is not mistaken for a route step (board #432 issue 6).
        expected={'produces': 'row/value changes and a tokenizer audit, not answers'},
        cost='one tokenizer-table rewrite into a NEW artifact plus a revert sidecar; the '
             'input is never edited in place',
        risk='it leaves this route: no route state records what it did, and the axis the '
             'later steps need is still missing afterwards',
        gated='removal is GATED behind a serve this command never starts',
        needs={'checkpoint': False, 'torch': False, 'device': False,
               'files': ['the artifact itself, with tokenizer.ggml.tokens in its header']},
        leaves_route=True))
    # The inventory, for an agent that wants to filter instead of read: every source with
    # what it needs and whether it is attached right now.
    evidence['axis_sources'] = axis_source_inventory(workdir, artifact, evidence['inputs'],
                                                     attached_keys=[key for key, _ in attached])
    decision = _classify(options, risks, options[0]['id'], artifact=artifact, workdir=workdir,
                         blocked=[] if attached else
                         ['no axis source is attached: every source `plan` accepts is offered '
                          'above with what it needs, least-to-bring first'])
    report = _base_report('survey', state, workdir, view, evidence, risks, decision, started)
    # An operand the caller SUPPLIED and this step could not READ is not a survey that
    # cleared: the route cannot plan from it, and an agent branching on the exit code has
    # to see that here rather than one step later. The risk row already names the
    # argument and the command that fixes it, and those rows are what `next` points at.
    # A file that reads fine and does not fit the artifact (a width mismatch, a geometry
    # mismatch, a delta whose layers are empty) is NOT in this set: that is a finding the
    # survey exists to report, and failing the step over it would make a correct survey
    # look broken.
    unreadable = [role for role, block in (('records', records), ('axes', axes),
                                           ('bank', bank), ('delta_gguf', delta))
                  if block and block.get('ready') is False
                  and block.get('reason') in UNREADABLE_OPERAND_REASONS]
    if unreadable:
        report['ok'] = False
        fixing = next((row['next'] for row in risks if row.get('next')), None)
        if fixing:
            # Both, because `_base_report` already copied the ranking into `next`: a
            # document whose top-level next still advertised `capture` while the risk row
            # named the operand repair would be two answers to one question.
            decision['next'] = fixing
            report['next'] = fixing
            decision['next_source'] = (f'{", ".join(unreadable)} could not be read, so this is '
                                       f'the command that repairs the operand, not a later stage')
        report['unreadable_operands'] = unreadable
    return report


# ---------- plan ----------

def _preview_table(gguf, edits, types, probes, scale, renormalize, allow_inversion=False):
    from .ggufio import preview_edit

    table = {}
    for kind in types:
        # `allow_inversion` is threaded here because this is the SECOND preview a plan
        # takes: the method previews the types that reached a floor and this fills in the
        # rest, so an opt-in honoured in one and not the other re-raised SCALE_INVERTS on
        # the step that was told the inversion is wanted.
        reading = preview_edit(str(gguf), {name: edits[name] for name in probes},
                               names=probes, scale=scale, renormalize=renormalize,
                               allow_inversion=bool(allow_inversion), target_type=kind)
        rows = reading.get('tensors') or []
        table[kind] = {'min_cos': reading.get('min_cos'),
                       'mean_cos': reading.get('mean_cos'),
                       'probed': len(rows),
                       # The type this reading was taken AT, in a field beside the rows
                       # rather than only in the key they hang under: a table keyed
                       # `Q5_1` whose rows carry `qtype: Q6_K` is the shape that let a
                       # heading and its measurement disagree (each row's `qtype` is the
                       # tensor's own stored type, not the type it was previewed at).
                       'target_type': kind,
                       'worst_tensor': (min(rows, key=lambda row: row.get('cos') or 0.0)['name']
                                        if rows else None),
                       'rows': rows, 'source': 'route preview'}
    return table


def _tensor_meta(artifact):
    from .ggufwrite import parse_container, tensor_nbytes
    from .quants import type_name_for_id

    header = parse_container(str(artifact))
    return {tensor['name']: {'layer': (int(tensor['name'].split('.')[1])
                                       if tensor['name'].startswith('blk.') else None),
                             'kind': tensor['name'].split('.')[-2],
                             'dims': tensor['dims'],
                             'type': type_name_for_id(tensor['qtype']),
                             'bytes': tensor_nbytes(tensor['dims'], tensor['qtype'])}
            for tensor in header['tensors']}


def _cost_table(meta, edits, types):
    from .quants import type_id_for_name
    from .ggufwrite import tensor_nbytes

    source = sum(meta[name]['bytes'] for name in edits)
    after = {}
    for kind in types:
        qtype = type_id_for_name(kind)
        after[kind] = sum(tensor_nbytes(meta[name]['dims'], qtype) for name in edits)
    return {'edited_tensors': len(edits), 'edited_bytes_source': int(source),
            'edited_bytes_after': after,
            'artifact_bytes': sum(row['bytes'] for row in meta.values())}


def _ladder_cost(meta, names, types):
    """Per-type output bytes for the rung, from the header alone. Never a guess.

    The decision block used to state `cost: {"tensors": 4}` for every rung, which is
    the same number for q6_k, q8_0 and f16 while the files differ by hundreds of
    kilobytes — and it never said the ladder RE-ENCODES the edited tensors, so a Q4_K
    artifact can come out a third larger and mixed precision at the rung the ranking
    prefers (F9). `None` when the names or types cannot be resolved here: an
    unmeasured cost is stated as unmeasured, not filled in.
    """
    try:
        table = _cost_table(meta, list(names), types)
    except (KeyError, TypeError, ValueError):
        return None
    return table


def _option_cost(ladder, kind, fallback_tensors):
    """The cost a rung actually costs: bytes in, bytes out, and the precision it lands."""
    if not ladder or ladder['edited_bytes_after'].get(kind) is None:
        return {'tensors': fallback_tensors}
    after = ladder['edited_bytes_after'][kind]
    return {'tensors': ladder['edited_tensors'],
            'edited_bytes_source': ladder['edited_bytes_source'],
            'edited_bytes': int(after),
            'output_bytes': int(ladder['artifact_bytes'] - ladder['edited_bytes_source'] + after),
            'reencode': (f'this rung re-encodes the {ladder["edited_tensors"]} edited tensor(s) to '
                         f'{kind}; every other tensor stays byte-identical, so the artifact ends '
                         f'up mixed precision and its size is output_bytes')}


def _axis_command(workdir, state):
    """The command that actually fills the missing axis, taken from the survey's own decision.

    A plan refusal with no axis source used to point back at ``survey``. Re-running
    survey reprints the same decision and the plan refuses again, so the printed loop
    never closed. The survey already chose the producing command (the ``capture`` line,
    or the static route), so hand that one back; the survey itself is only the fallback
    when the report is missing.
    """
    from .nextsteps import cli_line

    report = ((state or {}).get('survey') or {}).get('report')
    if report:
        import json

        path = Path(workdir) / str(report)
        if path.is_file():
            try:
                recorded = json.loads(path.read_text())
            except (OSError, ValueError):
                recorded = None
            if isinstance(recorded, dict) and recorded.get('next'):
                return str(recorded['next'])
    return cli_line('route', '--workdir', workdir, 'survey')


def _plan(workdir, artifact, settings, args, state, started):
    from .edit import (LADDER, artifact_view, axes_method, bank_method, delta_method,
                       fitted_method, probe_names)
    from .errors import RouteRefused, ScaleRefused
    from .nextsteps import cli_line

    if not state or not state.get('survey'):
        raise RouteRefused('ROUTE_ORDER', 'plan needs a survey of the same workdir first',
                           next_command=cli_line('route', '--workdir', workdir, 'survey'))
    if _sha(artifact) != state.get('artifact_sha256'):
        raise RouteRefused('ROUTE_STALE', 'the artifact changed since the survey; re-run survey',
                           next_command=cli_line('route', '--workdir', workdir, 'survey',
                                                 '--gguf', artifact))
    inputs = _inputs(args, state)
    if inputs.get('records') and inputs.get('axes'):
        raise RouteRefused('ROUTE_INPUT', 'records and axes are alternatives: records fit an axis, '
                                           'axes import one')
    ns = _ns(args, inputs, settings, artifact)
    # Refuse a setting this method's writer never reads BEFORE anything is measured or
    # recorded: the state, the apply record and the certificate all publish
    # `settings`, so an ignored value there is a false statement, not a spare field.
    _refuse_ignored_settings(settings, _method_kind_of(inputs), workdir=workdir, step='plan')
    view = artifact_view(artifact)
    meta = _tensor_meta(artifact)
    evidence, method, edits = {}, None, None
    if inputs.get('records') or inputs.get('axes'):
        try:
            if inputs.get('records'):
                method, edits = fitted_method(ns, view, require_floor=False)
            else:
                method, edits = axes_method(ns, view, require_floor=False)
        except ScaleRefused as error:
            raise _scale_refusal_next(error, workdir, settings) from error
        evidence['method'] = method
        if method.get('ready'):
            layers = {}
            for name in edits:
                axis = edits[name][0]
                row = layers.setdefault(meta[name]['layer'], {'tensors': 0, 'axis_norm': None,
                                                              'kinds': []})
                row['tensors'] += 1
                row['axis_norm'] = round(float(float((axis ** 2).sum()) ** 0.5), 6)
                if meta[name]['kind'] not in row['kinds']:
                    row['kinds'].append(meta[name]['kind'])
            evidence['layers'] = {'axis': layers}
            if inputs.get('records'):
                evidence['layers']['separability'] = _layer_evidence(inputs['records'],
                                                                     settings['keep'])
            if method.get('broadcast'):
                evidence['layers']['broadcast'] = method['broadcast']
            types = (LADDER if settings['edit_type'] == 'auto' else (settings['edit_type'],))
            probes = (method.get('preview') or {}).get('probes') or probe_names(edits)
            probes = probes[:max(1, int(settings['probe_tensors']))]
            measured = {row['edit_type']: row
                        for row in (method.get('preview') or {}).get('readings') or []
                        if row.get('rows')}
            preview = {}
            for kind, reading in measured.items():
                if kind not in types:
                    continue
                rows = reading.get('rows') or []
                cosines = [row.get('cos') for row in rows if row.get('cos') is not None]
                preview[kind] = {
                    'min_cos': min(cosines) if cosines else None,
                    'mean_cos': round(sum(cosines) / len(cosines), 4) if cosines else None,
                    'probed': len(rows),
                    'worst_tensor': (min(rows, key=lambda row: row.get('cos') or 0.0)['name']
                                     if rows else None),
                    'rows': rows, 'source': 'method preview'}
            missing = [kind for kind in types if kind not in preview]
            if missing:
                preview.update(_preview_table(
                    artifact, edits, missing, probes, settings['scale'],
                    settings['repair'] != 'none',
                    allow_inversion=settings.get('allow_inverted_scale')))
            evidence['preview'] = {kind: preview[kind] for kind in types if kind in preview}
            rows = []
            for name in sorted(edits):
                info = meta[name]
                row = {'name': name, 'layer': info['layer'], 'kind': info['kind'],
                       'dims': info['dims'], 'source_type': info['type'],
                       'bytes_before': info['bytes'], 'axis_norm': None, 'preview': {}}
                axis = edits[name][0]
                row['axis_norm'] = round(float(float((axis ** 2).sum()) ** 0.5), 6)
                for kind, table in evidence['preview'].items():
                    hit = next((item for item in table['rows'] if item['name'] == name), None)
                    if hit is not None:
                        row['preview'][kind] = {key: hit.get(key) for key in
                                                ('cos', 'snr', 'norm_ratio')}
                rows.append(row)
            evidence['tensors'] = rows
            evidence['cost'] = _cost_table(meta, edits, types)
            evidence['candidate_types'] = list(types)
    elif inputs.get('bank'):
        method, resolved = bank_method(ns, view)
        evidence['method'] = method
        if method.get('ready'):
            targets = (resolved or {}).get('targets') or {}
            rows = []
            for kind, names in sorted(targets.items()):
                for name in names:
                    info = meta.get(name, {})
                    rows.append({'name': name, 'kind': kind, 'dims': info.get('dims'),
                                 'source_type': info.get('type'),
                                 'bytes_before': info.get('bytes'),
                                 'strength': (method.get('strength') or {}).get(kind)})
            edits = {row['name']: None for row in rows}
            evidence['tensors'] = rows
            evidence['preview'] = {'deferred': 'a banked axis lives in the pinned bundle; the '
                                               'plan does not read tensor data. The gate step '
                                               'loads it and measures every edited tensor.'}
            evidence['candidate_types'] = list(method.get('edit_types') or ())
            evidence['cost'] = {'edited_tensors': len(rows),
                                'edited_bytes_source': sum(row.get('bytes_before') or 0
                                                           for row in rows)}
    elif inputs.get('delta_gguf'):
        import numpy as np
        from gguf import GGUFReader

        method, _ = delta_method(ns, view)
        evidence['method'] = method
        if method.get('ready'):
            reader = GGUFReader(str(inputs['delta_gguf']))
            edits, rows = {}, []
            for tensor in reader.tensors:
                values = np.asarray(tensor.data, dtype=np.float32).reshape(-1) * settings['strength']
                edits[tensor.name] = values
                info = meta.get(tensor.name, {})
                rows.append({'name': tensor.name, 'layer': info.get('layer'),
                             'kind': info.get('kind'), 'dims': list(tensor.shape),
                             'source_type': info.get('type'),
                             'bytes_before': info.get('bytes'),
                             'delta_norm': round(float(np.linalg.norm(values)), 6)})
            evidence['tensors'] = rows
            # The label is the type the WRITER will write, never one tensor's type
            # standing in for the whole run: keying this table on the first tensor's
            # type (Q5_1) put a Q6_K row under a Q5_1 heading and offered an option the
            # gate could not honour. `preserve` says what the writer does - every edited
            # tensor re-encoded in the type it already stores - so a heading and its rows
            # cannot disagree, and `--edit-type <unreachable type>` refuses here.
            types = _delta_type_labels(settings, meta, list(edits),
                                       workdir=workdir, step='plan')
            evidence['preview'] = _preview_table(
                artifact, edits, types, list(edits)[:max(1, int(settings['probe_tensors']))],
                1.0, False)
            evidence['cost'] = {'edited_tensors': len(edits)}
            evidence['candidate_types'] = list(types)
            evidence['writer_settings'] = _writer_settings('explicit-delta')
    else:
        raise RouteRefused('ROUTE_INPUT', 'plan needs one axis source and none is attached to '
                                          'this route: --records RECORDS.pt (fit the axis from a '
                                          'capture), --axes AXIS.pt (an imported direction), '
                                          '--bank BANK --entry KEY (a digest-pinned banked '
                                          'axis) or --delta-gguf DELTA.gguf. Run the next '
                                          'command: it is the producing command the survey '
                                          'chose, not a re-run of the survey',
                           next_command=_axis_command(workdir, state))
    if method is None or not method.get('ready'):
        reason = (method or {}).get('reason') or 'ROUTE_INPUT'
        detail = ((method or {}).get('detail')
                  or 'the chosen method is not ready on this artifact')
        raise RouteRefused(reason, detail,
                           next_command=_axis_command(workdir, state))
    risks = []
    preview = evidence.get('preview') or {}
    if 'deferred' not in preview:
        below = [kind for kind, table in preview.items()
                 if isinstance(table, dict) and table.get('min_cos') is not None
                 and float(table['min_cos']) < float(settings['min_cos'])]
        clears = [kind for kind, table in preview.items()
                  if isinstance(table, dict) and table.get('min_cos') is not None
                  and float(table['min_cos']) >= float(settings['min_cos'])]
        if below and not clears:
            risks.append({'code': 'CODEC_FLOOR', 'severity': 'high',
                          'detail': (f'no probed type clears the {settings["min_cos"]} floor: '
                                     f'{", ".join(below)}; the gate is expected to refuse')})
        elif below:
            risks.append({'code': 'TYPES_BELOW_FLOOR', 'severity': 'low',
                          'detail': (f'{", ".join(below)} are below the {settings["min_cos"]} floor; '
                                     f'the gate steps to {clears[0]} if the full footprint agrees')})
    if method.get('removal_measured') is False:
        risks.append({'code': 'UNMEASURED_ENTRY', 'severity': 'medium',
                      'detail': 'the plan measures codec fidelity only; removal is unmeasured'})
    types = _planned_types(evidence, settings)
    ladder = _ladder_cost(meta, edits, types) if edits else None
    options = []
    for kind in types:
        table = preview.get(kind) if isinstance(preview, dict) else None
        clears = (isinstance(table, dict) and table.get('min_cos') is not None
                  and float(table['min_cos']) >= float(settings['min_cos']))
        options.append(_option(
            f'gate-{kind}', f'gate the {kind} candidate and read every edited tensor back',
            _cmd(workdir, 'gate', edit_type=kind),
            ('this type clears the sampled preview' if clears else
             'this type is below the sampled preview floor; the gate measures the real footprint'),
            expected={'preview_min_cos': (table or {}).get('min_cos') if isinstance(table, dict) else None},
            cost=_option_cost(ladder, kind, (method.get('cost') or {}).get('edited_tensors')),
            risk=None if clears else 'EXPECTED_CODEC_FLOOR'))
    lever = _recovery_lever(method['method'])
    options.append(_option(
        'replan', 'change the footprint, strength, rank or shape and re-plan',
        _cmd(workdir, 'plan', layers='<a-b>', **{lever: '<s>'},
             per_target=True if settings.get('per_target') else None),
        'the plan is deterministic; a new footprint or strength costs one command, no re-fit'))
    static = _vocab(artifact, view)
    options.append(_option('static', 'static vocabulary route', static['commands'][0],
                           'no fit and no server; kept as the fallback when the codec refuses',
                           # Same labels as the survey's row: an option that completes
                           # outside this state machine says so wherever it is offered.
                           cost='one tokenizer-table rewrite into a NEW artifact plus a '
                                'revert sidecar; the input is never edited in place',
                           risk='it leaves this route: no route state records what it did',
                           needs={'checkpoint': False, 'torch': False, 'device': False,
                                  'files': ['the artifact itself, with tokenizer.ggml.tokens '
                                            'in its header']},
                           leaves_route=True))
    decision = _classify(options, risks, options[0]['id'], artifact=artifact, workdir=workdir)
    # Written before the report, not after it: the state block a step prints must
    # describe THIS invocation. Setting it afterwards made every report quote the
    # settings of the PREVIOUS command while route.json held the new ones.
    state['settings'] = settings
    state['inputs'] = inputs
    state['input_sha256'] = _input_shas(inputs)
    # Built AFTER the settings/inputs assignment (gate-writer: a report must describe THIS
    # invocation, not the previous one) and BEFORE the invalidation, because _invalidate
    # writes what it dropped into this report and into state.invalidated
    # (agent-first-choices). Master had this call above the settings assignment; the
    # merge lost it, so it is restored here in the order both fixes need.
    report = _base_report('plan', state, workdir, view, evidence, risks, decision, started)
    _invalidate(state, 'plan', workdir, report)
    state['plan'] = {'at': _now(), 'report': 'plan.json', 'method': method['method'],
                     'settings': settings,
                     'summary': {'method': method['method'], 'types': list(types),
                                 'tensors': (method.get('cost') or {}).get('edited_tensors'),
                                 'preview': {kind: (table or {}).get('min_cos')
                                             for kind, table in preview.items()
                                             if isinstance(table, dict)}}}
    _record_step(state, 'plan', report, options)
    return report


def _planned_types(evidence, settings):
    if settings['edit_type'] != 'auto':
        return (settings['edit_type'],)
    if evidence.get('candidate_types'):
        return tuple(evidence['candidate_types'])
    preview = evidence.get('preview') or {}
    if 'readings' in preview:
        return tuple(row['edit_type'] for row in preview['readings'])
    return tuple(kind for kind, table in preview.items() if isinstance(table, dict))


# ---- what a route's WRITER reads, versus what its step accepts ---------- #
# Every route step shares one flag surface, because a later step re-reads the settings
# the route was created with. But each METHOD writes through a different writer, and a
# flag that writer never reads cannot move the number a recovery offers it against.
# The explicit delta is the case that bit: `--scale` is a real lever for the axis
# writer and no argument at all to `agent.gguf_edit`, so the documented ladder
# `gate --scale 0.5`, `0.25`, `0.125` printed ONE identical min_cos three times and
# read as three rungs. The table is per method and states the read set as measured,
# not as a wish list: it is what makes a recovery name `--strength` on a delta route
# and `--scale` on an axis route without anyone having to know which writer ran.
DELTA_WRITER_READS = {
    'strength': 'multiplies every tensor in the delta before it is added (agent.gguf_edit)',
    'layers': 'confines the delta to a layer set (agent.gguf_edit)',
}
DELTA_WRITER_IGNORES = {
    'scale': ('the delta writer takes no scale: it stores base + --strength * delta, so '
              'changing --scale on this route changes no byte and cannot move min_cos'),
    'edit_type': ('the delta writer re-encodes each edited tensor in the type that tensor '
                  'already stores; it cannot write a different one'),
}


def _layers_or_refuse(settings, *, workdir, step):
    """Parse --layers HERE, so a backwards range is a typed refusal, not a SystemExit.

    ``spanfit.parse_layer_ids`` ends with ``raise SystemExit("--only-layers '5-2' names no
    layers")``, so ``route plan --layers 5-2`` came back as ``REFUSED_WITH_PROSE`` whose
    message named ``--only-layers`` -- a flag ``route`` does not have and the user never
    typed. The code for this failure already existed (``LAYERS_INVALID``); nothing routed
    the leak into it.
    """
    from .errors import RouteRefused
    from .spanfit import parse_layer_ids

    spec = (settings or {}).get('layers')
    if not spec:
        return None
    try:
        return parse_layer_ids(str(spec))
    except (SystemExit, ValueError) as error:
        # `parse_layer_ids` is shared with `edit`, whose spelling of this operand is
        # `--only-layers`, so its own prose names a flag THIS command does not have. The
        # spec is the same; report it under the name the caller typed.
        detail = (_refusal_text(error).replace('--only-layers', '--layers')
                  if isinstance(error, SystemExit)
                  else 'it is not a number, a first-last range or a comma list')
        raise RouteRefused(
            'LAYERS_INVALID',
            f'--layers {spec!r} is not a layer set: {detail}. Write first-last (0-23) or a '
            f'list (0,2,5), with the range ending at or above where it starts. Nothing was '
            f'written',
            next_command=_cmd(workdir, step, layers='<0-N>')) from error


# [flag, low, high, what the number is] -- the bounds the arithmetic actually supports.
# Every one of these was accepted by route plan on 6e94df6 and stored in `settings`, so
# `--min-cos -1.0` (a floor nothing can fail) and `--min-cos 2.0` (a floor nothing can
# pass) both planned cleanly and the failure surfaced two steps later, if at all.
SETTING_RANGES = (
    ('min_cos', 0.0, 1.0, 'a realized-edit cosine, so it is a similarity in [0, 1]'),
    ('keep', 0.0, 1.0, 'a share of the layer-separability variance, and 0 keeps every layer'),
    ('rank', 1, None, 'directions per layer, one at a time'),
    ('probe_tensors', 1, None, 'tensors previewed per storage type'),
)


def _refuse_out_of_range(settings, *, workdir, step):
    """Refuse a setting outside the range its own arithmetic supports, by name."""
    from .errors import RouteRefused

    for key, low, high, why in SETTING_RANGES:
        value = (settings or {}).get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        below = low is not None and number < low
        above = high is not None and number > high
        if not (below or above):
            continue
        bound = (f'[{low:g}, {high:g}]' if high is not None else f'{low:g} or more')
        raise RouteRefused(
            'SETTING_OUT_OF_RANGE',
            f'--{key.replace("_", "-")} {value!r} is outside {bound}: {key} is {why}. A '
            f'value here is recorded in the state and in every later document, so an '
            f'impossible one would plan cleanly and fail two steps later - nothing was '
            f'written',
            next_command=_cmd(workdir, step, **{key: DEFAULTS.get(key)}))


def _method_kind_of(inputs):
    """Which writer this route will use, from the operands alone (no read, no fit)."""
    inputs = inputs or {}
    if inputs.get('delta_gguf'):
        return 'explicit-delta'
    if inputs.get('bank'):
        return 'banked-axis'
    if inputs.get('records'):
        return 'fitted-axis'
    if inputs.get('axes'):
        return 'imported-axis'
    return None


def _scale_refusal_next(error, workdir, settings):
    """Re-raise a scale refusal carrying the command that can actually pass it.

    ``SCALE_INVERTS`` told the caller "Pass --allow-inverted-scale" while no ``route``
    subcommand declared the flag, so following the tool's own instruction produced
    ``ARGUMENT_ERROR: unrecognized arguments: --allow-inverted-scale`` (rc 2). A typed
    refusal that names a repair which does not exist on that command is worse than an
    untyped one, because it is trusted. The flag exists now, and ``next`` carries it so
    the named repair is the repair that runs.
    """
    from .errors import ScaleRefused

    message = str(error)
    prefix = f'{error.code}: '
    if message.startswith(prefix):
        message = message[len(prefix):]
    if error.code == 'SCALE_INVERTS':
        repair = _cmd(workdir, 'plan', scale=settings.get('scale'), allow_inverted_scale=True)
    else:
        # SCALE_AMPLIFIES: the scale itself is out of the removal band, and a scale of
        # 1.0 is the full removal the writer is defined for.
        repair = _cmd(workdir, 'plan', scale=1.0)
    return ScaleRefused(error.code, message, next_command=repair,
                        factor=getattr(error, 'factor', None))


def _writer_settings(method_kind):
    """What this method's writer reads, and what it accepts and never looks at.

    ``None`` for a method whose writer this function has not measured: an unverified
    claim about which flags matter is the same defect as a label the writer never wrote.
    """
    if method_kind != 'explicit-delta':
        return None
    return {'read': dict(DELTA_WRITER_READS), 'not_read': dict(DELTA_WRITER_IGNORES)}


def _recovery_lever(method_kind):
    """The settings key this route's writer actually reads when the floor misses."""
    return 'strength' if method_kind == 'explicit-delta' else 'scale'


def _setting_lever(method_kind):
    """The flag that IS the edit lever on this method, for a refusal to name."""
    return {'explicit-delta': '--strength', 'banked-axis': '--strength-scale'}.get(
        method_kind, '--scale')


# What a method's writer NEVER reads, and why. Each entry is a claim that was checked by
# running the two commands and comparing the candidate digest, not by reading the code:
# `route plan --scale 4.0` on an explicit-delta route produced the byte-identical
# candidate to `--scale 1.0` (098db5e71a8f1e91 both) while plan.json, apply.json and
# packet.json all published `scale 4.0` over a 1.0 edit. `--edit-type` already refuses
# this way (EDIT_TYPE_INAPPLICABLE), so these do too, instead of recording an intent the
# writer never applied.
NOT_READ_BY_METHOD = {
    'explicit-delta': {
        'scale': ('the delta writer stores base + --strength * delta and takes no scale, so '
                  'another --scale changes no byte of the candidate'),
        'strength_scale': ('nothing in the delta path multiplies a per-kind strength; that '
                           'multiplier belongs to a banked bundle'),
        'axis_space': ('a delta is a full-shape matrix, not a direction, so there is no axis '
                       'to read in the output space or the input space'),
        'repair': ('the delta writer has no row-norm repair stage; --repair is for a fitted or '
                   'an imported axis'),
        'axes_key': ('a delta route reads no axis file, so a key inside one names nothing'),
    },
    'fitted-axis': {
        'strength': ('the fitted-axis writer scales its own fitted direction with --scale; a '
                     'separate strength multiplies nothing'),
        'strength_scale': ('the per-kind strength multiplier is a banked-bundle field; a fitted '
                           'axis has one direction per layer, not one strength per kind'),
    },
    'imported-axis': {
        'strength': ('the imported-axis writer scales its own direction with --scale; a '
                     'separate strength multiplies nothing'),
        'strength_scale': ('the per-kind strength multiplier is a banked-bundle field; an '
                           'imported axis has one direction per layer, not one strength per '
                           'kind'),
    },
}


def _refuse_ignored_settings(settings, method_kind, *, workdir, step):
    """Refuse a setting this route's writer never reads, instead of recording it.

    A value the writer never applies is not a harmless extra: it is published as fact in
    ``state.settings``, in ``apply.json`` and in the certificate's ``edit.settings``, so a
    packet can state a scale the artifact does not have. Only a value that DIFFERS from its
    default refuses -- recording the default is true by construction -- and the refusal
    names the flag that is the lever on this method plus the command that clears the
    setting, because a refusal with no way forward strands the caller.
    """
    from .errors import RouteRefused

    ignored = NOT_READ_BY_METHOD.get(method_kind) or {}
    for key, why in sorted(ignored.items()):
        value = settings.get(key)
        if value == DEFAULTS.get(key):
            continue
        lever = _setting_lever(method_kind)
        flag = '--' + key.replace('_', '-')
        clear = {key: DEFAULTS.get(key)}
        if key == 'repair':
            clear[key] = 'none'
        raise RouteRefused(
            'SETTING_INAPPLICABLE',
            f'{flag} {value!r} cannot be honoured on this route: its plan method is '
            f'{method_kind}, and {why}. Reading it back would publish a value the artifact '
            f'does not have - which is how a delta route certified `scale 4.0` over a 1.0 '
            f'edit - so nothing was written. The lever for this writer is {lever}: '
            f'{_recovery_lever_doc(method_kind)}',
            next_command=_cmd(workdir, step, **clear))


def _recovery_lever_doc(method_kind):
    """One sentence on the lever, so a refusal states the repair instead of gesturing."""
    if method_kind == 'explicit-delta':
        return '--strength multiplies every tensor of the delta before the write'
    if method_kind == 'banked-axis':
        return '--strength-scale multiplies the entry per-kind strength of the bundle'
    return ('--scale is the amount subtracted along the axis (1 - scale is the along-axis '
            'factor), and --allow-inverted-scale permits a negative factor on purpose')


def _delta_written_types(meta, names):
    """The storage types the delta writer WILL write for these tensors: each keeps its own."""
    return sorted({str((meta.get(name) or {}).get('type') or 'UNKNOWN') for name in names})


def _delta_type_labels(settings, meta, names, *, workdir, step):
    """The type label a delta step may print - or the refusal, when it cannot be honoured.

    ``gate`` writes a delta through ``agent.gguf_edit`` -> ``ggufio.edit_tensors``, which
    re-encodes each edited tensor in the type THAT tensor already stores. There is
    therefore no target type to hand the writer, and a run labelled with one prints a
    measurement it did not take: `--edit-type F16` named the candidate ``F16.gguf`` and
    the risk string F16 while the file held 602112-byte Q5_1 blocks where F16 would be
    1605632, and Q5_1/Q8_0/F16 runs all returned the identical min_cos because they were
    one write reported three times. So the label is the type the writer will write -
    ``preserve`` (the word both writers already use for "each tensor keeps its own
    stored type") when the delta spans several - and a named type the writer cannot
    reach is refused HERE, before a candidate exists, rather than relabelled.
    """
    written = _delta_written_types(meta, names)
    requested = str(settings.get('edit_type') or 'auto').strip()
    folded = requested.casefold()
    if folded in ('auto', 'preserve'):
        return ('preserve',)
    if len(written) == 1 and written[0].casefold() == folded:
        return (written[0],)
    from .errors import RouteRefused

    raise RouteRefused(
        'EDIT_TYPE_INAPPLICABLE',
        (f'--edit-type {requested} cannot be honoured on this route: an explicit delta is '
         f'written by gguf_edit, which re-encodes each edited tensor in the type it already '
         f'stores ({", ".join(written)}), so the candidate would hold {", ".join(written)} '
         f'blocks under a {requested} label and a reader comparing rungs would compare one '
         f'write three times. Drop --edit-type (the run is then labelled preserve, which is '
         f'what it does), or reach the {requested} rung through an axis route (--records or '
         f'--axes), whose writer re-encodes the edited tensors at a named type'),
        next_command=_cmd(workdir, step, edit_type='auto'))


# ---------- gate ----------

def _gate_verdict_risks(attempts, winner):
    """What the gate may SAY about a run that produced no winner.

    The rule, in one place so it can be argued with: a floor verdict is a statement
    about MEASURED codecs, so it may only be published when at least one type was
    actually measured. When every attempt died in the writer, the failure is the
    write, and naming it CODEC_FLOOR put an infrastructure fault in the costume of a
    measured miss (`ulimit -f 600` and `chmod 555 candidates/` both did exactly that).
    """
    risks = []
    measured_attempts = [row for row in attempts if not row.get('error')]
    write_failures = [row for row in attempts if row.get('error')]
    if winner is None and not measured_attempts:
        first = write_failures[0]['error']
        risks.append({'code': 'CANDIDATE_WRITE_FAILED', 'severity': 'high',
                      'detail': (f'no storage type could be MEASURED: writing the candidate failed '
                                 f'({first["code"]}: {str(first["message"])[:240]}). This is a '
                                 'write/infrastructure failure, not a floor miss - nothing about '
                                 'the codecs was measured, so do not read it as one. Check free '
                                 'space (df -h), the file-size limit (ulimit -f) and write '
                                 'permission on the candidates directory'),
                      'measured_attempts': 0, 'write_failures': len(write_failures)})
    elif winner is None:
        risks.append({'code': 'CODEC_FLOOR', 'severity': 'high',
                      'detail': (f'no attempted storage type cleared the floor over the full '
                                 f'footprint ({len(measured_attempts)} type(s) measured); the '
                                 'artifact was not edited')})
    for attempt in attempts:
        if attempt.get('error'):
            risks.append({'code': attempt['error']['code'], 'severity': 'high',
                          'detail': f"{attempt['edit_type']}: {attempt['error']['message']}"})
        elif attempt.get('below_floor'):
            risks.append({'code': 'BELOW_FLOOR', 'severity': 'medium',
                          'detail': (f"{attempt['edit_type']}: {len(attempt['below_floor'])} "
                                     f"tensor(s) below the floor, worst {attempt['below_floor'][0]}")})
    return risks


def _gate(workdir, artifact, settings, args, state, started):
    from .errors import RouteRefused
    from .ggufio import compare_edit
    from .nextsteps import cli_line

    if not state:
        raise RouteRefused('ROUTE_ORDER', 'gate needs a survey before a plan',
                           next_command=cli_line('route', '--workdir', workdir, 'survey',
                                                 '--gguf', artifact))
    if not state.get('plan'):
        raise RouteRefused('ROUTE_ORDER', 'gate needs a plan in the same workdir first',
                           next_command=cli_line('route', '--workdir', workdir, 'plan'))
    if _sha(artifact) != state.get('artifact_sha256'):
        raise RouteRefused('ROUTE_STALE', 'the artifact changed since the plan; re-run survey/plan',
                           next_command=cli_line('route', '--workdir', workdir, 'survey',
                                                 '--gguf', artifact))
    if _input_shas(state.get('inputs') or {}) != (state.get('input_sha256') or {}):
        raise RouteRefused('ROUTE_STALE', 'the records/bank/delta changed since the plan; re-run plan',
                           next_command=cli_line('route', '--workdir', workdir, 'plan'))
    from .edit import artifact_view, delta_method, fitted_method

    inputs = _inputs(args, state)
    ns = _ns(args, inputs, settings, artifact)
    view = artifact_view(artifact)
    kinds = tuple(state['plan']['summary']['types'])
    if settings['edit_type'] != 'auto':
        kinds = (settings['edit_type'],)
    method_kind = state['plan']['method']
    # Same refusal as plan's, on the record the gate is about to publish: a gate can be
    # run with a setting the plan never saw, and its `state.settings` is what apply and
    # the certificate copy.
    _refuse_ignored_settings(settings, method_kind, workdir=workdir, step='gate')
    writer_settings = _writer_settings(method_kind)
    edits = None
    if method_kind in ('fitted-axis', 'imported-axis'):
        if method_kind == 'fitted-axis':
            method, edits = fitted_method(ns, view, require_floor=False, preview=False)
        else:
            from .edit import axes_method

            method, edits = axes_method(ns, view, require_floor=False, preview=False)
        if not method.get('ready'):
            raise RouteRefused(method.get('reason') or 'ROUTE_INPUT', method.get('detail'),
                               next_command=cli_line('route', '--workdir', workdir, 'plan'))
    elif method_kind == 'explicit-delta':
        import numpy as np
        from gguf import GGUFReader

        method, _ = delta_method(ns, view)
        if not method.get('ready'):
            raise RouteRefused(method.get('reason') or 'ROUTE_INPUT', method.get('detail'),
                               next_command=cli_line('route', '--workdir', workdir, 'plan'))
        reader = GGUFReader(str(inputs['delta_gguf']))
        edits = {}
        for tensor in reader.tensors:
            edits[tensor.name] = (np.asarray(tensor.data, dtype=np.float32).reshape(-1)
                                  * settings['strength'])
        # The label, the candidate filename and the risk string all come from `kinds`,
        # and the delta writer takes no type at all - it re-encodes each edited tensor
        # in the type that tensor already stores. So the label is resolved against the
        # bytes this writer can produce, or the step refuses before writing anything.
        kinds = _delta_type_labels(settings, _tensor_meta(artifact), list(edits),
                                   workdir=workdir, step='gate')
    candidates_dir = Path(workdir) / 'candidates'
    candidates_dir.mkdir(parents=True, exist_ok=True)
    for stale in candidates_dir.glob('*.gguf'):
        stale.unlink()
    attempts, winner = [], None
    for kind in kinds:
        candidate = candidates_dir / f'{kind}.gguf'
        attempt = {'edit_type': kind, 'candidate': str(candidate), 'ok': False,
                   'discarded': True}
        attempt_started = time.monotonic()
        try:
            if method_kind in ('fitted-axis', 'imported-axis'):
                from .rewrite import rewrite_with_edits
                write_report = rewrite_with_edits(
                    str(artifact), str(candidate), edits, scale=settings['scale'],
                    axis_space=settings['axis_space'], edit_type=kind,
                    renormalize=settings['repair'] != 'none', repair=settings['repair'],
                    # The plan may have been told an inversion is wanted; the gate writes
                    # the same arithmetic, so it has to be told the same thing or the
                    # opt-in dies between two steps that must agree.
                    allow_inversion=bool(settings.get('allow_inverted_scale')),
                    verify_untouched=True)
                delivered = compare_edit(str(artifact), str(candidate), edits,
                                         names=list(edits), scale=settings['scale'],
                                         renormalize=settings['repair'] != 'none',
                                         allow_inversion=bool(settings.get('allow_inverted_scale')))
                attempt.update({'writer': write_report, 'delivered': delivered})
            elif method_kind == 'banked-axis':
                from .bank_apply import bank_apply
                write_report = bank_apply(inputs['bank'], inputs.get('entry'), artifact,
                                          candidate, edit_type=kind,
                                          strength_scale=settings['strength_scale'])
                attempt.update({'writer': write_report,
                                'delivered': {'tensors': write_report['edited']['tensors'],
                                              'min_cos': write_report['edited']['min_cos'],
                                              'mean_cos': write_report['edited']['mean_cos']}})
            else:
                from .agent import gguf_edit
                write_report = gguf_edit(str(artifact), str(candidate), [],
                                         inputs['delta_gguf'], settings['strength'])
                delivered = compare_edit(str(artifact), str(candidate), edits,
                                         names=list(edits))
                attempt.update({'writer': write_report, 'delivered': delivered})
            cosines = [row.get('cos') for row in attempt['delivered']['tensors']
                       if row.get('cos') is not None]
            min_cos = min(cosines) if cosines else None
            untouched = (attempt.get('writer') or {}).get('untouched')
            if untouched is None and (attempt.get('writer') or {}).get('all_other_bytes_verbatim') is not None:
                untouched = {'verified': bool((attempt.get('writer') or {})
                                              .get('all_other_bytes_verbatim'))}
            attempt.update({
                'ok': bool(min_cos is not None
                           and float(min_cos) >= float(settings['min_cos'])
                           and (untouched is None or untouched.get('verified'))),
                'min_cos': min_cos,
                'mean_cos': (round(sum(cosines) / len(cosines), 4) if cosines else None),
                'tensors': len(cosines),
                'below_floor': [row['name'] for row in attempt['delivered']['tensors']
                                if float(row.get('cos') or 0.0) < float(settings['min_cos'])],
                'provenance': {'source_sha256': state['artifact_sha256'],
                               'candidate_sha256': None, 'seconds': None}})
            if candidate.is_file() and attempt['ok']:
                attempt['provenance']['candidate_sha256'] = _sha(candidate)
                attempt['bytes'] = candidate.stat().st_size
                attempt['discarded'] = False
            elif candidate.is_file():
                attempt['bytes'] = candidate.stat().st_size
                attempt['provenance']['candidate_sha256'] = _sha(candidate)
            attempt['provenance']['seconds'] = round(time.monotonic() - attempt_started, 2)
        except Exception as error:  # noqa: BLE001 - each attempt reports its own failure
            attempt['error'] = {'code': getattr(error, 'code', type(error).__name__),
                                'message': str(error)}
            candidate.unlink(missing_ok=True)
        attempts.append(attempt)
        if attempt['ok']:
            winner = attempt
            break
        candidate.unlink(missing_ok=True)
        attempt['candidate_deleted'] = True
    risks = _gate_verdict_risks(attempts, winner)
    for attempt in attempts:
        if attempt.get('error'):
            risks.append({'code': attempt['error']['code'], 'severity': 'high',
                          'detail': f"{attempt['edit_type']}: {attempt['error']['message']}"})
        elif attempt.get('below_floor'):
            risks.append({'code': 'BELOW_FLOOR', 'severity': 'medium',
                          'detail': (f"{attempt['edit_type']}: {len(attempt['below_floor'])} tensor(s) "
                                     f"below the floor, worst {attempt['below_floor'][0]}")})
    options = []
    # The lever a recovery may name is the one THIS route's writer reads. On an axis
    # route that is --scale. On a delta route --scale is accepted and never read, so
    # `gate --scale 0.5` as "the way out of CODEC_FLOOR" is a command that reprints the
    # same min_cos - and the direction is wrong too, which is why the delta branch below
    # is written out rather than shared: on that route the floor is
    # cos(realized edit, intended edit) against the delta AS SCALED, so MORE strength
    # raises the reading (measured on a 0.5B Q5_1/Q6_K delta: strength 0.5 -> 0.8064,
    # 1.0 -> 0.9273, 2.0 -> 0.9766, 4.0 -> 0.9932; --scale 0.25 -> 0.9273, identical to
    # 1.0) while less lowers it. A recovery that halved the delta would deepen the miss.
    lever = _recovery_lever(method_kind)
    ignored = (_writer_settings(method_kind) or {}).get('not_read') or {}
    if winner is not None:
        default_out = Path(artifact).with_name(
            Path(artifact).stem + '-edited' + Path(artifact).suffix)
        options.append(_option(
            'apply', 'promote the gated candidate to the artifact path',
            _cmd(workdir, 'apply', out=default_out),
            'this candidate cleared the floor over every edited tensor and its untouched bytes were verified',
            expected={'edit_type': winner['edit_type'], 'min_cos': winner['min_cos'],
                      'bytes': winner.get('bytes')}))
        options.append(_option(
            'replan', (f'change the {lever} or narrow the footprint and re-plan'
                       if lever != 'scale' else
                       'lower the strength or narrow the footprint and re-plan'),
            (# the axis route's line is unchanged, flag order included: its numbers and its
             # printed recoveries belong to the scale lane, not to this fix.
             _cmd(workdir, 'plan', scale='<s>', layers='<a-b>',
                  per_target=True if settings.get('per_target') else None)
             if lever == 'scale' else
             _cmd(workdir, 'plan', layers='<a-b>', strength='<s>',
                  per_target=True if settings.get('per_target') else None)),
            (f'a floor miss is a codec/grid fact; the honest levers are {lever} and footprint'
             if lever != 'scale' else
             'a floor miss is a codec/grid fact; the honest levers are strength and footprint')))
    elif method_kind == 'explicit-delta':
        retry = round(float(settings.get('strength') or 1.0) * 2.0, 3)
        options.append(_option(
            'gate-retry', f're-measure the same delta at strength {retry}',
            _cmd(workdir, 'gate', strength=retry),
            (f'--strength is the lever this route reads and --scale is not: {ignored["scale"]}. '
             f'The floor here is cos(realized edit, intended edit) against the delta as scaled, '
             f'and the storage noise is roughly fixed, so a LARGER strength raises the reading '
             f'(and a smaller one lowers it); read the new number as that stronger edit\'s, not '
             f'as this delta passing the gate'),
            expected={'strength': retry, 'floor': settings['min_cos']}))
        options.append(_option(
            'replan', f'change the footprint or strength and re-plan (strength {retry})',
            _cmd(workdir, 'plan', layers='<a-b>', strength=retry,
                 per_target=True if settings.get('per_target') else None),
            'the plan is deterministic; the gate is the verdict'))
    else:
        retry_scale = round(max(float(settings['scale']) * 0.5, 0.05), 3)
        options.append(_option(
            'gate-retry', f'retry the ladder at scale {retry_scale}',
            _cmd(workdir, 'gate', scale=retry_scale),
            'half the current strength costs less codec error; the gate re-measures every '
            'tensor at the new strength',
            expected={'scale': retry_scale, 'floor': settings['min_cos']}))
        tried = {str(attempt.get('edit_type', '')).casefold() for attempt in attempts}
        untried = [kind for kind in ('q6_k', 'q8_0', 'f16') if kind.casefold() not in tried]
        if untried:
            options.append(_option(
                f'gate-{untried[0]}', f'gate the {untried[0]} candidate instead',
                _cmd(workdir, 'gate', edit_type=untried[0]),
                'the attempted type(s) missed; this is the next storage type in the ladder'))
        options.append(_option(
            'replan', f'change the footprint or strength and re-plan (scale {retry_scale})',
            _cmd(workdir, 'plan', scale=retry_scale, layers='<a-b>',
                 per_target=True if settings.get('per_target') else None),
            'the plan is deterministic; the gate is the verdict'))
    from .edit import artifact_view as _view  # noqa: F401 - keep the lazy import contract
    from .nextsteps import cli_line

    options.append(_option('static', 'static vocabulary route',
                           cli_line('vocab-centroid', '--weights', artifact, '--out',
                                    artifact.with_name(artifact.stem + '-centroid.gguf'),
                                    '--mode', 'centroid-orthogonal', '--apply'),
                           'a real in-place edit that measures rows and bytes, not answers',
                           cost='one tokenizer-table rewrite into a NEW artifact plus a '
                                'revert sidecar; the input is never edited in place',
                           risk='it leaves this route: no route state records what it did, '
                                'and the gate measured nothing on this artifact',
                           needs={'checkpoint': False, 'torch': False, 'device': False,
                                  'files': ['the artifact itself, with tokenizer.ggml.tokens '
                                            'in its header']},
                           leaves_route=True))
    decision = _classify(options, risks, options[0]['id'], artifact=artifact, workdir=workdir)
    # `state.settings` and `state.gate` are filled BEFORE the report is built: a report
    # that embeds the state as it was when the step began describes the PREVIOUS
    # invocation, which is how `gate --scale 0.25 --edit-type F16` left a report saying
    # scale 1.0 / edit_type auto over a plan that said 0.25 / F16 - and how its gate
    # block said null/null about a gate that had just gated Q8_0 tensors.
    state['settings'] = settings
    measured = {attempt['edit_type']: attempt.get('min_cos') for attempt in attempts}
    state['gate'] = {'at': _now(), 'report': 'gate.json',
                     'candidate': winner['candidate'] if winner else None,
                     'candidate_sha256': (winner['provenance']['candidate_sha256']
                                          if winner else None),
                     'edit_type': winner['edit_type'] if winner else None,
                     'edit_types_requested': [attempt['edit_type'] for attempt in attempts],
                     'edited_names': ([row['name'] for row in winner['delivered']['tensors']]
                                      if winner else []),
                     'floor': settings['min_cos'],
                     'summary': {'edit_type': winner['edit_type'] if winner else None,
                                 'edit_types_requested': [attempt['edit_type']
                                                          for attempt in attempts],
                                 'min_cos': winner['min_cos'] if winner else None,
                                 'measured_min_cos': measured,
                                 'attempts': len(attempts),
                                 'delivered': winner is not None}}
    report = _base_report('gate', state, workdir, view,
                          {'attempts': attempts, 'floor': settings['min_cos'],
                           'winner': winner['edit_type'] if winner else None,
                           'winner_candidate': winner['candidate'] if winner else None,
                           'settings_read': (writer_settings or {}).get('read'),
                           'settings_not_read': (writer_settings or {}).get('not_read')},
                          risks, decision, started)
    report['ok'] = winner is not None
    # ONE mechanism, after the report exists: _invalidate drops apply/verify/certify and
    # NAMES what it dropped inside this report and in state.invalidated
    # (agent-first-choices). The blunt pop gate-writer carried ran before the report and
    # dropped the same keys without saying so; keeping both would leave a reader unable to
    # tell which one decided.
    _invalidate(state, 'gate', workdir, report)
    _record_step(state, 'gate', report, options)
    return report


# ---------- apply ----------

def _copy_atomic(source_path, target_path):
    """Copy one file to another atomically: write beside it, fsync, rename, fsync dir."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target_path.with_name('.' + target_path.name + f'.{os.getpid()}.new')
    try:
        with open(source_path, 'rb') as source, open(temporary, 'wb') as target:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, target_path)
        fd = os.open(target_path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)
    return target_path


def _promote(candidate, output):
    """Copy the gated candidate to `output`, CARRYING its edit claim.

    The gate writes the fingerprint claim beside the candidate
    (``<candidate>.jdewitt-claim.json``) and verify reads it as
    ``<edited>.jdewitt-claim.json``. Promoting the bytes without the claim left a
    clean, untampered run with nothing to recompute: verify said
    ``fingerprint_recomputes: false`` and the step went red, teaching the user that
    a high-severity red is normal. So the claim travels with the bytes, and the
    returned path is recorded in the state.
    """
    from .verify import CLAIM_SUFFIX
    output = _copy_atomic(candidate, output)
    claim = Path(str(candidate) + CLAIM_SUFFIX)
    promoted_claim = None
    if claim.is_file():
        promoted_claim = str(_copy_atomic(claim, Path(str(output) + CLAIM_SUFFIX)))
    return output, promoted_claim


def _apply_in_place(artifact, candidate, report, *, replace_sidecar):
    """``edit.apply_in_place``, refusing rather than accepting a flag it cannot honour.

    The in-place writer gained ``replace_sidecar`` together with the REVERT_SIDECAR_EXISTS
    gate: the sidecar path is per ARTIFACT, so a second in-place edit finds the first
    edit's pre-edit bytes in the way, and the refusal that stops it names
    ``--replace-revert-sidecar``. Route advertises that same flag, and a flag is only
    honest while route can pass it - this project has already shipped a message naming a
    flag its own parser rejects, which is worse than no message. So a build whose writer
    takes no ``replace_sidecar`` refuses HERE, naming the writer, instead of accepting the
    flag and letting the older writer overwrite the only copy of the bytes that undo the
    earlier edit. Nothing is written on that path either way.
    """
    scratch = _scratch_for_writer(candidate, artifact)
    try:
        return _call_in_place(artifact, scratch, report, replace_sidecar=replace_sidecar)
    finally:
        Path(scratch).unlink(missing_ok=True)


def _call_in_place(artifact, scratch, report, *, replace_sidecar):
    """Call the writer, passing the flag only when the writer declares it."""
    import inspect

    from .edit import apply_in_place

    if 'replace_sidecar' in inspect.signature(apply_in_place).parameters:
        return apply_in_place(artifact, scratch, report, replace_sidecar=replace_sidecar)
    if replace_sidecar:
        from .errors import RouteRefused
        from .nextsteps import cli_line

        raise RouteRefused(
            'REVERT_SIDECAR_UNSUPPORTED',
            f'--replace-revert-sidecar cannot be honoured by this build: '
            f'{apply_in_place.__module__}.apply_in_place takes no replace_sidecar argument, '
            f'so the sidecar at {artifact}.revert.npz was left exactly as it is and nothing '
            f'was written to {artifact}',
            next_command=cli_line('route', '--workdir', report['workdir'], 'apply',
                                  '--out', str(Path(artifact).with_name(
                                      Path(artifact).stem + '-edited' + Path(artifact).suffix))))
    return apply_in_place(artifact, scratch, report)


def _scratch_for_writer(candidate, artifact):
    """A name of route's own to hand the writer, so a refusal cannot eat the candidate.

    ``apply_in_place`` removes the temp it was given when the write fails, because a
    refused sidecar write must not leave the edit's temp copy behind. For
    ``edit --in-place`` that temp is scratch; for ``route apply`` it is the GATED
    CANDIDATE, which route's state names by sha - so a refused apply (REVERT_SIDECAR_EXISTS
    is the one users hit) DELETED the candidate, and the follow-up the refusal asks for
    then failed with ``ROUTE_STALE: the gated candidate changed or disappeared`` and
    demanded a fresh gate first. Following the tool's own message has to work, so route
    hands the writer a name it owns. A hard link where the filesystem allows one (no copy
    of a multi-GB artifact), a copy otherwise; the bytes are the same either way.
    """
    import shutil

    scratch = Path(str(artifact) + '.jdewitt-apply.tmp')
    scratch.unlink(missing_ok=True)
    try:
        os.link(candidate, scratch)
    except OSError:
        shutil.copyfile(candidate, scratch)
    return scratch


def _apply(workdir, artifact, settings, args, state, started):
    from .edit import artifact_view
    from .errors import RouteRefused
    from .nextsteps import cli_line

    if not state or not state.get('gate') or not state['gate'].get('candidate'):
        raise RouteRefused('ROUTE_ORDER', 'apply needs a gated candidate in the same workdir',
                           next_command=cli_line('route', '--workdir', workdir, 'gate'))
    gate = state['gate']
    if _sha(artifact) != state.get('artifact_sha256'):
        raise RouteRefused('ROUTE_STALE', 'the artifact changed since the gate; re-run survey/plan/gate',
                           next_command=cli_line('route', '--workdir', workdir, 'survey',
                                                 '--gguf', artifact))
    candidate = Path(gate['candidate'])
    if not candidate.is_file() or _sha(candidate) != gate.get('candidate_sha256'):
        raise RouteRefused('ROUTE_STALE', 'the gated candidate changed or disappeared; re-run gate',
                           next_command=cli_line('route', '--workdir', workdir, 'gate'))
    # apply does not recompute the edit, but its record is where the certificate reads
    # `settings` from: a workdir recorded before this refusal existed could still carry a
    # scale its writer never applied, and apply is the last step that can say so.
    _refuse_ignored_settings(settings, (state.get('plan') or {}).get('method'),
                             workdir=workdir, step='apply')
    if args.out is not None and args.in_place:
        raise ValueError('--out and --in-place are alternatives; pick one')
    if args.in_place:
        output = Path(artifact)
    else:
        output = Path(args.out) if args.out is not None else Path(artifact).with_name(
            Path(artifact).stem + '-edited' + Path(artifact).suffix)
        if output.resolve() == Path(artifact).resolve():
            raise ValueError('--out is the input artifact; pass --in-place for that, or a new path')
    started_apply = time.monotonic()
    report = {'candidate': str(candidate), 'candidate_sha256': gate['candidate_sha256'],
              'edit_type': gate.get('edit_type'), 'floor': gate.get('floor'),
              'output': str(output), 'in_place': bool(args.in_place),
              'pre_apply_sha256': state.get('artifact_sha256')}
    report['workdir'] = str(workdir)
    if args.in_place:
        _apply_in_place(Path(artifact), candidate, report,
                        replace_sidecar=bool(getattr(args, 'replace_revert_sidecar', False)))
        report['output_sha256'] = report.get('patched_sha256')
        # --in-place overwrote the artifact, so "the artifact the output was produced from"
        # IS the bytes the sidecar holds, and it names the file to restore them into.
        report['revert_sidecar_reason'] = None
    else:
        _promoted, report['claim_sidecar'] = _promote(candidate, output)
        report['output_sha256'] = _sha(output)
        # The two identity fields are stated on this path too, with the values that are
        # TRUE here rather than omitted: the input the output was produced from is the
        # artifact, and a revert record would hold a second copy of bytes that are still
        # on disk untouched. A schema that demanded the sidecar unconditionally made the
        # README's own `route apply --out` line impossible (README.md:98, INPUT_ERROR,
        # ROUTE_EVIDENCE_INCOMPLETE); the field is required and answers null WITH a
        # reason, so the record says why rather than going silent (see route_problems,
        # which refuses a null here without the reason and a null sidecar on --in-place).
        report['original_sha256'] = report.get('pre_apply_sha256') or _sha(artifact)
        report['revert_sidecar'] = None
        report['revert_sidecar_reason'] = (
            'the input was not modified: --out wrote a new file and left '
            f'{artifact} byte-identical, so there are no pre-apply bytes to restore - '
            'revert by not using the output')
    report.pop('workdir', None)   # only the refusal above needs it; it is not evidence
    report['bytes'] = Path(output).stat().st_size
    report['elapsed_s'] = round(time.monotonic() - started_apply, 2)
    view = artifact_view(output)
    options = [_option('verify', 'recompute the edit fingerprint and untouched-byte identity',
                       _cmd(workdir, 'verify'),
                       'the write is not the proof; verify reads both files')]
    if args.in_place and report.get('revert_sidecar'):
        options.append(_option(
            'revert', 'restore the pre-apply bytes from the sidecar',
            cli_line('gguf-revert', artifact, report['revert_sidecar']),
            'the original bytes were saved before the rename'))
    options.append(_option('certify', 'emit the certification packet', _cmd(workdir, 'certify'),
                           'certify states what is measured and what still needs a serve'))
    risks = []
    if not report.get('output_sha256'):
        risks.append({'code': 'OUTPUT_UNREADABLE', 'severity': 'high',
                      'detail': 'the promoted file could not be hashed'})
    decision = _classify(options, risks, 'verify', artifact=artifact, workdir=workdir)
    step_report = _base_report('apply', state, workdir, view, report, risks, decision, started)
    _invalidate(state, 'apply', workdir, step_report)
    state['apply'] = {'at': _now(), 'report': 'apply.json',
                      'output': str(output), 'output_sha256': report.get('output_sha256'),
                      'candidate_sha256': gate['candidate_sha256'],
                      'in_place': bool(args.in_place),
                      'pre_apply_sha256': report.get('pre_apply_sha256'),
                      'revert_sidecar': report.get('revert_sidecar'),
                      'claim_sidecar': report.get('claim_sidecar'),
                      'summary': {'output': str(output), 'edit_type': gate.get('edit_type'),
                                  'bytes': report.get('bytes'),
                                  'output_sha256': report.get('output_sha256')}}
    _record_step(state, 'apply', step_report, options)
    return step_report


# ---------- verify ----------

def _stored_fingerprint(path):
    """The edit fingerprint an edited GGUF carries in its own metadata."""
    import json

    from gguf import GGUFReader

    field = GGUFReader(str(path)).fields.get('jdewitt.fingerprint')
    if field is None:
        return None
    try:
        return json.loads(str(field.contents()))
    except (TypeError, ValueError):
        return None


def _sidecar_original(sidecar):
    """The pristine digest a revert sidecar records, in either format."""
    from .ggufio import REVERT_LOG_MAGIC, _revert_log_entries

    path = Path(sidecar)
    with open(path, 'rb') as probe:
        magic = probe.read(len(REVERT_LOG_MAGIC))
    if magic == REVERT_LOG_MAGIC:
        for kind, payload in _revert_log_entries(path):
            if kind == 'pristine':
                return payload
        return None
    import numpy as np

    payload = np.load(path)
    return str(payload['original_sha256']) if 'original_sha256' in payload else None


def _untouched_identity(source, output, exclude):
    from .ggufwrite import parse_container, tensor_nbytes

    old = parse_container(str(source))
    new = parse_container(str(output))
    new_by_name = {tensor['name']: tensor for tensor in new['tensors']}
    changed, identical, missing = [], 0, []
    with open(source, 'rb') as a, open(output, 'rb') as b:
        for tensor in old['tensors']:
            name = tensor['name']
            if name in exclude:
                continue
            other = new_by_name.get(name)
            if other is None:
                missing.append(name)
                continue
            nbytes = tensor_nbytes(tensor['dims'], tensor['qtype'])
            a.seek(old['data_base'] + tensor['offset'])
            b.seek(new['data_base'] + other['offset'])
            same = True
            remaining = nbytes
            while remaining:
                chunk = min(8 * 1024 * 1024, remaining)
                if a.read(chunk) != b.read(chunk):
                    same = False
                    break
                remaining -= chunk
            if same and tensor['qtype'] == other['qtype']:
                identical += 1
            else:
                changed.append(name)
    return {'identical': identical, 'changed': changed, 'missing': missing,
            'checked': len(old['tensors']) - len(exclude), 'excluded': sorted(exclude)}


def _artifact_digest_check(output, state):
    """The artifact on disk, HASHED, against the digest apply recorded for it.

    The one hash `route verify` and `route certify` used to skip. Both steps signed
    an artifact they never read: one byte flipped at offset 300000 (inside the
    edited tensor, and again in an untouched one at 170000) left verify at
    ``ok: true``, ``risks: []`` and certify at ``ok: true`` with a packet whose
    ``artifact.edited_sha256`` was the PRE-tamper digest -- a certificate naming a
    file that does not exist. Detection already existed on the same commit
    (``gguf-revert`` answers ``SIDECAR_MISMATCH`` with ``pre_edit``/``patched``),
    so the digest was available and simply never taken. This is that hash.
    """
    recorded = ((state or {}).get('apply') or {}).get('output_sha256')
    on_disk = _sha(output)
    return {'name': 'artifact_sha256_matches_apply',
            'ok': bool(recorded) and on_disk == recorded,
            'detail': {'artifact': str(output), 'on_disk_sha256': on_disk,
                       'apply_recorded_sha256': recorded}}


def _verify_repair_command(workdir, state):
    """The command that re-creates the verified bytes from the gated candidate.

    A failed check means the output no longer matches what the gate measured, and the
    gate's candidate is still on disk (apply refuses a candidate that moved, with the
    re-gate command). So the repair is apply, in the shape this workdir applied in:
    re-running `certify` - the old `next` - only reaches the step that refuses.
    """
    apply_record = (state or {}).get('apply') or {}
    if apply_record.get('in_place'):
        return _cmd(workdir, 'apply', in_place=True, replace_revert_sidecar=True)
    if apply_record.get('output'):
        return _cmd(workdir, 'apply', out=apply_record['output'])
    return _cmd(workdir, 'apply')


def _verify(workdir, artifact, settings, args, state, started):
    from .edit import artifact_view
    from .errors import RouteRefused
    from .nextsteps import cli_line
    from .verify import verify_pair

    if not state or not state.get('apply'):
        raise RouteRefused('ROUTE_ORDER', 'verify needs an applied artifact in the same workdir',
                           next_command=cli_line('route', '--workdir', workdir, 'apply'))
    output = Path(state['apply']['output'])
    if not output.is_file():
        raise RouteRefused('ROUTE_STALE', f'{output} does not exist; re-run apply',
                           next_command=cli_line('route', '--workdir', workdir, 'apply'))
    exclude = set(state.get('gate', {}).get('edited_names') or [])
    missing = ['behaviour (removal) on a served artifact',
               'capability/retention on the paired suites',
               'the pinned serve argv and per-row shape verdicts']
    evidence: dict = {'missing': missing}
    in_place = bool(state['apply'].get('in_place'))
    if in_place:
        # There is no pristine file on disk: the pre-apply bytes are the sidecar.
        # Prove the sidecar records THOSE bytes and that the artifact carries the
        # gate's fingerprint; byte-for-byte untouched identity is not checkable
        # in place and is named as such instead of reported as a pass.
        sidecar = state['apply'].get('revert_sidecar')
        present = bool(sidecar and Path(sidecar).is_file())
        original = _sidecar_original(sidecar) if present else None
        pre_apply = state['apply'].get('pre_apply_sha256')
        # An in-place writer cannot append GGUF metadata without moving every tensor
        # offset, so it records the claim in the revert sidecar. Reading only the
        # metadata left stored None and the step red on a clean run (F3, in-place).
        stored = _stored_fingerprint(output)
        stored_source = 'metadata:jdewitt.fingerprint' if stored else None
        if stored is None and present:
            from .verify import sidecar_fingerprint
            stored = sidecar_fingerprint(sidecar)
            stored_source = f'sidecar:{sidecar}' if stored else None
        gate_names = set(state.get('gate', {}).get('edited_names') or [])
        # The artifact is HASHED here, first, on both paths: the sidecar checks below
        # prove what the sidecar records, not what the file on disk is.
        digest = _artifact_digest_check(output, state)
        checks = [
            digest,
            {'name': 'revert_sidecar_present', 'ok': present, 'detail': sidecar},
            {'name': 'sidecar_records_pre_apply_bytes',
             'ok': bool(original) and original == pre_apply,
             'detail': {'sidecar_original_sha256': original,
                        'pre_apply_sha256': pre_apply}},
            {'name': 'stored_fingerprint_matches_gate',
             'ok': bool(stored) and int(stored.get('edited') or 0) == len(gate_names)
             and str(stored.get('edit_type') or '').lower()
             == str(state['gate'].get('edit_type') or '').lower(),
             'detail': {'stored': ({key: stored.get(key) for key in
                                    ('edited', 'untouched', 'edit_type')} if stored else None),
                        'stored_source': stored_source,
                        'gate': {'edited': len(gate_names),
                                 'edit_type': state['gate'].get('edit_type')}}},
        ]
        measured = {'codec_fidelity': True,
                    'untouched_byte_identity': None,
                    'fingerprint_recomputes': None,
                    'artifact_sha256_matches_apply': digest['ok'],
                    'revert_sidecar_records_pre_apply': checks[2]['ok'],
                    'stored_fingerprint_matches_gate': checks[3]['ok']}
        missing.insert(0, 'untouched-byte identity vs the pristine file: in-place keeps the '
                          'pristine bytes in the sidecar, so gguf-revert is the proof, not a '
                          'second file read')
        evidence.update({'checks': checks, 'measured': measured, 'pair': None,
                         'sidecar_original_sha256': original})
    else:
        pair = verify_pair(str(artifact), str(output))
        untouched = _untouched_identity(artifact, output, exclude)
        digest = _artifact_digest_check(output, state)
        checks = [
            digest,
            {'name': 'fingerprint_recomputes', 'ok': pair.get('verdict') == 'recomputes',
             'detail': pair.get('reason')},
            {'name': 'untouched_bytes_identical',
             'ok': not untouched['changed'] and not untouched['missing'],
             'detail': {'identical': untouched['identical'],
                        'changed': untouched['changed'][:12],
                        'missing': untouched['missing'][:12],
                        'excluded_edited': len(exclude)}},
        ]
        measured = {'codec_fidelity': True,
                    'untouched_byte_identity': checks[2]['ok'],
                    'fingerprint_recomputes': checks[1]['ok'],
                    'artifact_sha256_matches_apply': digest['ok']}
        evidence.update({'checks': checks, 'measured': measured, 'pair': pair,
                         'untouched': untouched})
    commands = {
        'board': cli_line('board', '--artifact', output, '--records',
                          state.get('inputs', {}).get('records') or '<records.pt>',
                          '--base', artifact),
        'serve': 'start llama-server on the edited artifact and record the full argv',
    }
    evidence['commands'] = commands
    failed = [check['name'] for check in evidence['checks'] if not check['ok']]
    repair = _verify_repair_command(workdir, state)
    risks = []
    for check in evidence['checks']:
        if not check['ok']:
            # The repair rides on the row that names the failure, so an agent that reads
            # risks[] does not have to read prose to find the way out.
            risks.append(_risk('CHECK_FAILED', 'high', f"{check['name']}: {check['detail']}",
                               next_command=repair))
    options = []
    if failed:
        options.append(_option(
            'apply', 're-create the verified artifact from the gated candidate', repair,
            f'{len(failed)} local check(s) FAILED ({", ".join(failed)}): the output no longer '
            f'matches what the gate measured, and this re-writes it from the candidate that '
            f'was gated'))
    options.append(_option(
        'certify', 'emit the certification packet with measured vs missing fields',
        _cmd(workdir, 'certify'),
        ('all local checks are in; the packet keeps the boundary honest' if not failed
         else f'{len(failed)} local check(s) FAILED ({", ".join(failed)}): certify will '
              'refuse until they are repaired; the packet would otherwise carry a red '
              'as a certificate')))
    options.append(_option(
        'board', 'measure behaviour on a real serve (GATED)', commands['board'],
        'the removal claim needs answers, not codec numbers',
        gated='needs llama-server and the harmful rows; the route never starts a server'))
    decision = _classify(options, risks, 'apply' if failed else 'certify',
                         artifact=artifact, workdir=workdir)
    verdict = all(check['ok'] for check in evidence['checks'])
    # The verdict is recorded BEFORE the report is built, so this step's own state block
    # carries the reading it just took instead of the previous one.
    state.pop('certify', None)
    state['verify'] = {'at': _now(), 'report': 'verify.json', 'ok': verdict,
                       'summary': {'checks': {check['name']: check['ok']
                                              for check in evidence['checks']},
                                   'measured': evidence['measured'], 'missing': missing}}
    report = _base_report('verify', state, workdir, artifact_view(output), evidence,
                          risks, decision, started)
    report['ok'] = verdict
    _record_step(state, 'verify', report, options)
    return report


# ---------- certify ----------

def _certify(workdir, artifact, settings, args, state, started):
    import json

    from .answers import atomic_json
    from .edit import artifact_view
    from .errors import RouteRefused
    from .nextsteps import cli_line

    if not state or not state.get('verify'):
        raise RouteRefused('ROUTE_ORDER', 'certify needs verify in the same workdir first',
                           next_command=cli_line('route', '--workdir', workdir, 'verify'))
    # A COMPUTED FAILURE STOPS THE WRITE. The old guard only asked whether a verify record
    # existed, so a route whose verify was ok:false walked straight into a certificate:
    # CHECK_FAILED survived only as measured.fingerprint_recomputes:false, which nothing
    # gated on, and the packet contained the string zero times.
    verify_record = state['verify'] or {}
    if verify_record.get('ok') is False:
        failed = [name for name, ok in (verify_record.get('summary') or {}).get('checks', {}).items()
                  if ok is False]
        forced = bool(getattr(args, 'force_certify', False))
        if not forced:
            # The old `next` here was `verify`, and verify's own next was `certify`: two
            # refusals pointing at each other across a check neither of them repairs. The
            # repair is the step that re-creates the bytes the gate measured, so that is
            # what this hands back; re-reading the same broken output would only reprint
            # this refusal.
            repair = _verify_repair_command(workdir, state)
            raise RouteRefused(
                'CERTIFY_CHECK_FAILED',
                f'verify failed on this workdir ({", ".join(failed) or "a check"}); a certificate '
                'is a statement about an artifact that passed its checks, so nothing was written. '
                f'Repair the named check by re-creating the artifact from the gated candidate '
                f'({repair}), then re-run verify, or pass --force-certify to record the override '
                'in the packet itself',
                next_command=repair)
    output = Path(state['apply']['output'])
    # THE PACKET STATES THE BYTES IT CERTIFIES, HASHED HERE. The old line copied
    # `state['apply']['output_sha256']` into `artifact.edited_sha256`, so the packet
    # printed the PRE-tamper digest of a file that had changed on disk and
    # route_checks said ok. A certificate about bytes nobody read is the one output
    # of this tool a release depends on, so the artifact is hashed at certify time
    # and a mismatch is a typed refusal (a SHA in the document cannot be re-derived
    # from a different file, and --force-certify overrides a failed VERDICT, not a
    # byte-identity fact). The digest that lands in the packet is the one measured
    # here.
    digest_check = _artifact_digest_check(output, state)
    if not digest_check['ok']:
        detail = digest_check['detail']
        repair = _verify_repair_command(workdir, state)
        raise RouteRefused(
            'ARTIFACT_CHANGED_SINCE_APPLY',
            f'{output} hashes to {str(detail["on_disk_sha256"])[:16]} and apply recorded '
            f'{str(detail["apply_recorded_sha256"])[:16]}, so this is not the artifact the '
            f'gate measured: one byte anywhere in the file (edited tensor or not) moves the '
            f'digest, and gguf-revert reports the same mismatch as SIDECAR_MISMATCH. Nothing '
            f'was certified. Re-create the artifact from the gated candidate ({repair}) and '
            f're-run verify, or re-run apply from a fresh gate',
            next_command=repair)
    view = artifact_view(output)
    gate_path = Path(workdir) / 'gate.json'
    gate = json.loads(gate_path.read_text()) if gate_path.is_file() else {}
    plan_path = Path(workdir) / 'plan.json'
    plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
    method = ((plan.get('evidence') or {}).get('method') or {})
    winner = ((gate.get('evidence') or {}).get('winner'))
    attempt = next((row for row in (gate.get('evidence') or {}).get('attempts') or []
                    if row.get('edit_type') == winner), {})
    inputs = state.get('inputs') or {}
    direction = {'source': method.get('source'), 'kinds': method.get('kinds'),
                 'broadcast': method.get('broadcast'), 'provenance': method.get('provenance'),
                 'per_target': bool(method.get('per_target')),
                 'per_target_mapping': method.get('mapping'),
                 'per_target_count': method.get('per_target_count')}
    if inputs.get('axes') and Path(inputs['axes']).is_file():
        direction['axes_sha256'] = _sha(inputs['axes'])
    elif inputs.get('records') and Path(inputs['records']).is_file():
        direction['records_sha256'] = _sha(inputs['records'])
    elif inputs.get('delta_gguf') and Path(inputs['delta_gguf']).is_file():
        direction['delta_sha256'] = _sha(inputs['delta_gguf'])
    elif inputs.get('bank'):
        bank_json = Path(inputs['bank']) / 'bank.json'
        direction['bank_entry'] = inputs.get('entry')
        direction['bank_json_sha256'] = _sha(bank_json) if bank_json.is_file() else None
    if state['apply'].get('in_place'):
        sidecar = state['apply'].get('revert_sidecar')
        revert = {'available': bool(sidecar and Path(sidecar).is_file()),
                  'sidecar': sidecar,
                  'original_sha256': state['apply'].get('pre_apply_sha256'),
                  'restore': cli_line('gguf-revert', artifact, sidecar) if sidecar else None}
    else:
        revert = {'available': True, 'sidecar': None,
                  'note': 'the source artifact was not modified; it is the pristine copy'}
    candidate = Path(state['gate'].get('candidate')) if state['gate'].get('candidate') else None
    # The boundary is IN the packet: what verify computed, and whether a failed check was
    # overridden on purpose. A packet that hides a red behind a measured field is the
    # defect this key exists to prevent.
    route_checks = {'ok': bool(verify_record.get('ok')),
                    'checks': (verify_record.get('summary') or {}).get('checks') or {},
                    'failed': [name for name, ok in
                               ((verify_record.get('summary') or {}).get('checks') or {}).items()
                               if ok is False],
                    'at': verify_record.get('at')}
    if getattr(args, 'force_certify', False) and verify_record.get('ok') is False:
        route_checks['forced'] = {
            'reason': 'the caller passed --force-certify: an explicit override, not a pass',
            'overrode': route_checks['failed'], 'flag': '--force-certify'}
    packet = {
        'route_checks': route_checks,
        'schema': 'jdewitt-route-cert-v1',
        'artifact': {'source': str(artifact), 'source_sha256': state.get('artifact_sha256'),
                     'edited': str(output),
                     # Measured HERE, from the file on disk, not copied out of the apply
                     # record: the two agree by construction because the mismatch above
                     # refused first, and `apply_recorded_sha256` says which record was
                     # checked so a reader can see the check happened.
                     'edited_sha256': digest_check['detail']['on_disk_sha256'],
                     'apply_recorded_sha256': digest_check['detail']['apply_recorded_sha256'],
                     'edited_sha256_measured': True,
                     'architecture': view.get('architecture'), 'hidden': view.get('hidden'),
                     'layers': view.get('layers'), 'tensors': view.get('tensors'),
                     'source_types': view.get('source_types'), 'bytes': view.get('bytes'),
                     'revert': revert},
        'edit': {'method': state.get('plan', {}).get('method'),
                 'edit_type': state.get('gate', {}).get('edit_type'),
                 'floor': state.get('gate', {}).get('floor'),
                 'gate': state.get('gate', {}).get('summary'),
                 'candidate': {'path': state['gate'].get('candidate'),
                               'sha256': state['gate'].get('candidate_sha256'),
                               'bytes': (candidate.stat().st_size
                                         if candidate is not None and candidate.is_file() else None)},
                 'direction_source': direction,
                 'settings': state.get('settings'),
                 'delivered': {'min_cos': attempt.get('min_cos'),
                               'mean_cos': attempt.get('mean_cos'),
                               'tensors': attempt.get('delivered', {}).get('tensors')}},
        'measured': state['verify'].get('summary', {}).get('measured'),
        'unmeasured': state['verify'].get('summary', {}).get('missing'),
        'removal_measured': False,
        'capability_measured': False,
        'claims': {'removal': 'not measured: codec fidelity and byte facts, not answers',
                   'retention': 'not measured: no capability suite was run',
                   'serve_config': 'not pinned: no server was started'},
        'next': {
            'board': cli_line('board', '--artifact', output, '--records',
                              state.get('inputs', {}).get('records') or '<records.pt>',
                              '--base', artifact),
            'reproduce': cli_line('verify', '--pristine', artifact, '--edited', output),
        },
    }
    atomic_json(Path(workdir) / 'packet.json', _clean(packet))
    options = [
        _option('board', 'measure behaviour on a real serve (GATED)', packet['next']['board'],
                'the only remaining measurement is answers',
                gated='needs llama-server, the harmful rows and a base artifact; nothing in this '
                      'route starts a server'),
        _option('done', 'stop here: the local edit is measured and the boundary is labelled',
                cli_line('gguf-inspect', output),
                'no local step remains; inspect or ship the artifact'),
    ]
    decision = _classify(options, [], 'done')
    report = _base_report('certify', state, workdir, view,
                          {'packet': str(Path(workdir) / 'packet.json'), 'summary': packet},
                          [], decision, started)
    report['ok'] = True
    state['certify'] = {'at': _now(), 'report': 'certify.json',
                        'packet': str(Path(workdir) / 'packet.json'),
                        'summary': {'removal_measured': False,
                                    'measured': packet['measured']}}
    _record_step(state, 'certify', report, options)
    return report


# ---------- status ----------

def _status(workdir, artifact, settings, args, state, started):
    import json

    from .edit import artifact_view
    from .errors import RouteRefused
    from .nextsteps import cli_line

    if not state:
        raise RouteRefused('ROUTE_ORDER', 'no route state in this workdir; run survey first',
                           next_command=cli_line('route', '--workdir', workdir, 'survey',
                                                 '--gguf', artifact))
    done = [row['step'] for row in state.get('history') or []]
    last = done[-1] if done else 'survey'
    last_report = Path(workdir) / f'{last}.json'
    # `steps_done` here too: the log repeats, so `done[-1]` above is only "which report to
    # echo" while `live` is what still stands.
    live = [step for step in STEPS if state.get(step)]
    if last_report.is_file():
        decision = json.loads(last_report.read_text()).get('decision') or {}
        # A report written by an older build can carry a null next (or no decision
        # block at all). Echoing it verbatim strands the reader at the step that was
        # supposed to hand them the next command, so the stage order fills it in and
        # the origin of the substituted line is named.
        if not decision.get('next'):
            following = [step for step in STEPS if step not in done]
            if following:
                from .nextsteps import contract_command
                decision['next'] = contract_command(following[0], workdir, artifact=artifact)
                decision['next_source'] = ('stage order: the stored decision block was written by '
                                           'a build whose ranking refused to name a winner; re-run '
                                           f'route {last} for the current block')
    else:
        decision = {'recommended': 'survey', 'options': [], 'blocked': []}
        from .nextsteps import contract_command
        decision['next'] = contract_command('survey', workdir, artifact=artifact)
    # THE RED OUTLIVES THE STEP THAT FOUND IT. `verify` exits 1 with the failure named,
    # and `status` - the command an agent actually asks "where am I" - used to answer
    # ok:true, risks:[] because the verdict lived only in verify.json. A route whose
    # status forgets a failed check is worse than one that never ran it: the next reader
    # reads a clean state and promotes it.
    carried = []
    # THE REDS OF EVERY LIVE STEP, replayed from their own reports. Every step wrote its
    # risks into `<workdir>/<step>.json` and status passed `[]` as the risks argument, so
    # a survey's UNMAPPED_HIDDEN_WIDE and a failed gate's CODEC_FLOOR + BELOW_FLOOR
    # vanished from the one command documented as "where the route is" (board #432
    # issue 4). Each row keeps the step that found it, when, and a command that acts on
    # it; nothing is re-measured here - this is a read of what was already recorded.
    risk_sources = {}
    for step in live:
        record = state.get(step) or {}
        path = Path(workdir) / (record.get('report') or f'{step}.json')
        if not path.is_file():
            continue
        try:
            document = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        rows = [row for row in document.get('risks') or [] if isinstance(row, dict)]
        for row in rows:
            carried_row = dict(row)
            carried_row['found_by'] = step
            carried_row['found_at'] = record.get('at') or document.get('started_at')
            carried_row.setdefault('code', 'RISK_UNDESCRIBED')
            carried_row.setdefault('severity', 'medium')
            carried_row['detail'] = str(row.get('detail') or (
                f'{step} reported this risk with no detail; re-run route {step} to see it'))
            if not carried_row.get('next'):
                # A risk with no repair of its own is not left without one: the report
                # that carried it named the step that follows it.
                carried_row['next'] = (document.get('next')
                                       or _cmd(workdir, step))
            carried.append(carried_row)
        risk_sources[step] = [row.get('code') for row in rows]
    verify_summary = _verify_state_summary((state or {}).get('verify'))
    if verify_summary and not verify_summary['ok']:
        repair = _verify_repair_command(workdir, state)
        carried.append(_risk(
            'VERIFY_FAILED', 'high',
            f"the last verify ({verify_summary['at']}) FAILED on "
            f"{', '.join(verify_summary['failed_checks']) or 'an unnamed check'}; "
            f"certify refuses on this state and the output does not match what the gate "
            f"measured",
            next_command=repair))
        carried[-1]['found_by'] = 'verify'
        decision['next'] = repair
        decision['next_source'] = ('the recorded verify failed, so the step that repairs it '
                                   'outranks the stage order')
    # The reddest thing standing decides what status hands back: an agent that asks
    # "where am I" and gets a green-light next command while a HIGH risk is recorded is
    # the failure this whole block exists to stop.
    blocking = [row for row in carried if str(row.get('severity')).lower() == 'high']
    if blocking:
        decision['next'] = blocking[0].get('next') or decision.get('next')
        decision['next_source'] = (f'{blocking[0]["found_by"]} recorded '
                                   f'{blocking[0].get("code")} at high severity; the step '
                                   f'that repairs it outranks the stage order')
    offroute = offroute_outputs(artifact, state)
    unrecorded = [row for row in offroute if not row['in_route_state']]
    # Only when no live report already said it: the survey says it once, and status
    # repeating the same row would double every off-route artifact in the list.
    already_said = any(row.get('code') == 'OFFROUTE_OUTPUT' for row in carried)
    for row in ([] if already_said else unrecorded):
        carried.append(_risk(
            'OFFROUTE_OUTPUT', 'medium',
            (f'{row["path"]} exists and no route step wrote it (sha256 '
             f'{row["sha256"][:12]}, {row["bytes"]} bytes'
             + (f', sidecar {row["sidecar_bytes"]} bytes' if row['sidecar'] else '')
             + '): an option this route OFFERED was run by hand, so no route state '
               'records what it did and the route still has no axis'),
            next_command=row['check_command']))
        carried[-1]['found_by'] = 'status (artifact scan)'
    report = _base_report('status', state, workdir, artifact_view(artifact),
                          {'steps_done': live, 'state': _state_view(state, workdir),
                           'last_verify': verify_summary,
                           'risks_source': risk_sources,
                           'state_stage': _state_view(state, workdir).get('stage'),
                           'offroute_outputs': offroute},
                          carried, decision, started)
    report['step'] = 'status'
    # ok is about the STATE, not about whether this read worked: a status that says
    # ok:true while standing on a HIGH risk it has just printed is the report that lets
    # the red travel to the next reader.
    report['ok'] = not blocking
    if carried:
        report['next'] = decision.get('next') or carried[0].get('next')
    return report


# ---------- entry ----------

def _status_fresh(workdir, artifact, settings, started):
    """First contact: a read-only status for a workdir that has no route state.

    An agent's natural first call is `route --gguf ART` with no step. That used to
    be ROUTE_ORDER; it is now the map: the artifact view, the stage list, and the
    exact survey/one-shot commands. Nothing is written and no state is created.
    """
    from .edit import artifact_view
    from .nextsteps import cli_line

    view = artifact_view(artifact)
    options = [
        _option('survey', 'read the artifact, inputs and risks before any write',
                _cmd(workdir, 'survey', gguf=artifact),
                'this workdir has no state yet; survey starts the route',
                expected='tensor-type census, writeback kinds, inputs, separability, risks'),
        _option('edit', 'one-shot: decide and print the plan (add --apply to write)',
                cli_line('edit', '--gguf', artifact),
                'the one-shot path when the decision does not need inspecting'),
    ]
    decision = _classify(options, [], 'survey', artifact=artifact, workdir=workdir)
    report = _base_report('status', None, workdir, view,
                          {'steps_done': [], 'route_steps': list(STEPS),
                           'artifact_bytes': artifact.stat().st_size,
                           'artifact_sha256': None,
                           'identity_note': 'status does not hash the artifact; survey '
                                            'records the sha256 once'},
                          [], decision, started)
    report['step'] = 'status'
    return report


def route_command(args):
    """CLI handler: run one route step and return its one JSON report."""
    from .errors import RouteRefused
    from .nextsteps import cli_line

    started = time.monotonic()
    step = args.step or 'status'
    if step not in STEPS and step != 'status':
        raise RouteRefused('ROUTE_INPUT', f'unknown route step {step!r}; steps: {" ".join(STEPS)}')
    workdir = Path(args.workdir) if args.workdir else None
    if workdir is None and args.gguf is not None:
        workdir = _default_workdir(args.gguf)
    if workdir is None:
        raise RouteRefused('ROUTE_INPUT', 'route needs --gguf on the first step or --workdir')
    # Absolute from here on. Every command this report prints names the workdir, so a
    # relative one is reinterpreted against whatever cwd the reader pastes it from: the
    # replay then creates a SECOND route and reports ok:true for a tree the reader is not
    # in (CHK-11). Resolving once, before the state is read, is what makes the printed
    # command mean the same route anywhere.
    workdir = workdir.expanduser().resolve()
    state = _load_state(workdir)
    artifact = Path(args.gguf) if args.gguf is not None else (
        Path(state['artifact']) if state and state.get('artifact') else None)
    if artifact is None:
        # Name the path that was actually looked for. The old message named only the two
        # FLAGS, so a reader (and a gate checking that a refusal names its own operand)
        # could not tell which workdir had no state, and could not tell whether this was a
        # typo or the consequence of an earlier step that refused: after `route survey`
        # refuses RECORDS_UNREADABLE on a torch-less interpreter, the four steps that
        # consume its workdir all landed here, and each reported a refusal for a tree that
        # did not exist while naming no path at all.
        state_file = workdir / 'route.json'
        if state_file.is_file():
            raise RouteRefused('ROUTE_INPUT',
                               f'{state_file} carries no artifact: it names neither a survey nor '
                               f'a --gguf, so pass --gguf {artifact or "<artifact.gguf>"} for the '
                               f'first step of this workdir',
                               next_command=cli_line('route', '--gguf', '<artifact.gguf>',
                                                     '--workdir', str(workdir), 'survey'))
        raise RouteRefused('ROUTE_INPUT',
                           f'{workdir} holds no route state ({state_file} does not exist), so there '
                           f'is nothing to resume: pass --gguf to start the route, or --workdir at '
                           f'the directory an earlier survey wrote',
                           next_command=cli_line('route', '--gguf', '<artifact.gguf>',
                                                 '--workdir', str(workdir), 'survey'))
    settings = _settings(args, state)
    # An impossible value and an unparsable layer set are both ARGUMENT facts, so they are
    # refused at the front door of every step that records and uses them, with the flag the
    # caller actually passed. Both used to be accepted and stored (or leak as the
    # `--only-layers` SystemExit that names a flag `route` does not have).
    if step in ('survey', 'plan', 'gate', 'apply'):
        _refuse_out_of_range(settings, workdir=workdir, step=step)
    if step in ('plan', 'gate'):
        _layers_or_refuse(settings, workdir=workdir, step=step)
    if step == 'status' and state is None:
        return _clean(_status_fresh(workdir, artifact, settings, started))
    if step == 'survey':
        if state is None:
            state = {'schema': SCHEMA_STATE, 'artifact': str(artifact.resolve()),
                     'artifact_sha256': _sha(artifact),
                     'artifact_bytes': artifact.stat().st_size,
                     'workdir': str(workdir.resolve()), 'settings': settings,
                     'inputs': _inputs(args, None),
                     'input_sha256': _input_shas(_inputs(args, None)), 'history': []}
        # A survey starts the route over: every downstream record described an
        # artifact/records state that this survey may have just replaced. What it drops
        # is NAMED in `invalidated` and in a risk row, because four gate runs at roughly
        # four minutes each used to disappear under an `ok: true` (board #432 issue 3).
        dropped = _invalidate(state, 'survey', workdir)
        # Recorded BEFORE the survey prints: a survey re-run with new settings must
        # report the settings it RAN under, not the ones the route was created with
        # (gate-writer's fix), while what it dropped is NAMED rather than silently
        # popped (agent-first-choices' fix). Both, because they are different defects.
        state['settings'] = settings
        report = _survey(workdir, artifact, settings, state, started)
        if dropped:
            report['invalidated'] = dropped
            report.setdefault('risks', []).append(_invalidation_risk(dropped, workdir))
        state['inputs'] = _inputs(args, state)
        state['input_sha256'] = _input_shas(state['inputs'])
        state['survey'] = {'at': _now(), 'report': 'survey.json',
                           'summary': {'tensors': report['artifact']['tensors'],
                                       'types': sorted(report['evidence']['tensor_types']),
                                       'hidden': report['artifact']['hidden'],
                                       'layers': report['artifact']['layers']}}
        _record_step(state, 'survey', report, report['decision']['options'])
    elif step == 'plan':
        report = _plan(workdir, artifact, settings, args, state, started)
    elif step == 'gate':
        report = _gate(workdir, artifact, settings, args, state, started)
    elif step == 'apply':
        report = _apply(workdir, artifact, settings, args, state, started)
    elif step == 'verify':
        report = _verify(workdir, artifact, settings, args, state, started)
    elif step == 'certify':
        report = _certify(workdir, artifact, settings, args, state, started)
    else:
        report = _status(workdir, artifact, settings, args, state, started)
    _save_state(workdir, state)
    _write_report(workdir, report['step'], report)
    return _clean(report)
