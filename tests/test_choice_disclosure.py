# SPDX-License-Identifier: AGPL-3.0-or-later
"""Falsifiers for the choices the tool was hiding (fresh dogfood pass, board #432).

Each test names ONE defect and FAILS on the build before the fix, rather than describing
the fix's shape:

1. `route survey`, with no axis source attached, returned
   `recommended: "capture", ranking: "fidelity_only", ranked_on
   {"field": "expected.route_progress", "values": {"capture": 1.0, "static": 0.0}}` while
   `options.capture.gated` said "needs the 16-bit checkpoint and a compute device" and its
   cost and risk were null. `route_progress` is a tautology here - capture is by
   definition the option that produces records - so the step ranked a gated, non-runnable
   option against its own `decision_contract` (a recommendation only when `ranking` is
   `measured`, or when there is exactly one option).
2. `plan` accepts four axis sources and survey offered none of them: it offered `capture`
   and `static`, and `--delta-gguf` - the only source that needs no checkpoint, no torch
   and no device - appeared for the first time inside a refusal one step later.
   `run --dry-run`'s `NO_AXIS_SOURCE` blocker offered one command, `capture`.
3. Re-running an upstream step silently wiped downstream measured state and reported
   `ok: true`, with `steps_done` still claiming the dropped work: `["survey","plan",
   "gate","gate","gate","gate"]` beside `plan: null, gate: null`.
4. `route status` passed `[]` as its risks, so a survey's `UNMAPPED_HIDDEN_WIDE` and a
   refused gate's `CODEC_FLOOR` + `BELOW_FLOOR` vanished from the command documented as
   "where the route is".
5. `steps_done` could not distinguish a refused gate from a passed one, and repeated.
6. A `static` edit run by hand (`vocab-centroid … --apply`) completed outside the state
   machine and `route status` forgot it entirely: the artifact existed, nothing said so.
7. The advertised `commands.workflows.agent_path.stepped` sequence refused at its own
   step 2 (`route --workdir DIR plan` after a survey that never created DIR and never
   attached an axis).
8. A repeated or interrupted `--out` refused with no next command and no way to tell a
   corpse from an artifact.

Nothing here needs a model, a GPU or a network: the GGUF fixtures ship in the repo, and
the `--out` guard is exercised on plain files.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'verification' / 'space' / 'fixtures'
GGUF = FIXTURES / 'fixture-2layer-f16.gguf'
DELTA = FIXTURES / 'fixture-2layer-delta.gguf'


def run(*argv):
    """One CLI invocation, exactly as a user or an agent runs it."""
    done = subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, argv)],
                          cwd=ROOT, capture_output=True, text=True)
    document = {}
    if done.stdout.strip():
        document = json.loads(done.stdout)
    return done, document


def chain(tmp_path, *steps):
    """survey (with the delta attached) then each step, returning every document."""
    workdir = tmp_path / 'w.route'
    done, document = run('route', '--workdir', workdir, 'survey', '--gguf', tmp_path / 'm.gguf',
                         '--delta-gguf', DELTA)
    assert done.returncode == 0, done.stderr[-600:]
    documents = [document]
    for step in steps:
        done, document = run('route', '--workdir', workdir, *step)
        documents.append(document)
    return workdir, documents


def copied(tmp_path):
    artifact = tmp_path / 'm.gguf'
    shutil.copy(GGUF, artifact)
    return artifact


# ------------------------------------------------- (1)+(2) disclosure and the ranking

def test_survey_offers_every_axis_source_and_recommends_none_of_them(tmp_path):
    """Two options, `fidelity_only`, `recommended: capture` - and capture cannot run here.

    The old document also ranked on `expected.route_progress`, a field that scores an
    option on belonging to the pipeline: true of `capture` by definition, and false as
    evidence about this artifact.
    """
    artifact = copied(tmp_path)
    before = artifact.read_bytes()
    done, document = run('route', '--gguf', artifact, '--workdir', tmp_path / 'w.route', 'survey')
    assert done.returncode == 0, done.stderr[-600:]

    decision = document['decision']
    # 1. Nothing here is measured, so nothing is recommended - the decision_contract the
    #    same document publishes says a recommendation needs `measured` or ONE option.
    assert decision['recommended'] is None, decision['recommended']
    assert decision['ranking'] != 'fidelity_only', decision['ranking']
    assert decision['default_is_ranked'] is False
    assert decision.get('ranked_on') in (None, {}), decision.get('ranked_on')
    # 2. Every axis source `plan` accepts is on the table, with what it needs, and the
    #    torch-free one is among them rather than hidden inside a refusal.
    ids = [row['id'] for row in decision['options']]
    for source in ('source-delta-gguf', 'source-axes', 'source-records', 'source-bank'):
        assert source in ids, ids
    flags = ' '.join(row['command'] for row in decision['options'])
    for flag in ('--delta-gguf', '--axes', '--records', '--bank'):
        assert flag in flags, (flag, flags)
    delta = next(row for row in decision['options'] if row['id'] == 'source-delta-gguf')
    assert delta['needs'] == {'checkpoint': False, 'torch': False, 'device': False,
                              'files': ['a delta GGUF (the original and fine-tuned weights '
                                        'subtracted, written as GGUF)']}
    # 3. The rows that ARE gated say so, carry a cost and a risk, and are not ranked.
    capture = next(row for row in decision['options'] if row['id'] == 'capture')
    assert capture['gated'] and capture['needs']['checkpoint'] is True
    static = next(row for row in decision['options'] if row['id'] == 'static')
    assert static['leaves_route'] is True
    for row in decision['options']:
        assert row['cost'] and row['risk'], row['id']
        assert 'route_progress' not in json.dumps(row.get('expected')), row['id']
    # 4. The artifact is read, never written.
    assert artifact.read_bytes() == before


def test_the_dry_run_blocker_lists_the_sources_it_says_are_required(tmp_path):
    """`no records/axes/bank/delta supplied` used to be followed by ONE command: capture.

    Capture is the only source that needs a checkpoint, a suite, torch AND a device, so
    the single next line was the one path that could not run on a GGUF-only box.
    """
    artifact = copied(tmp_path)
    done, document = run('run', '--model', artifact, '--artifact', artifact,
                         '--out', tmp_path / 'out', '--dry-run')
    blocker = next(row for row in document['blockers'] if row['code'] == 'NO_AXIS_SOURCE')
    choices = blocker['choices']
    assert [row['flag'] for row in choices] == ['--delta-gguf', '--bank', '--axes', '--records']
    for row in choices:
        assert set(row['needs']) >= {'checkpoint', 'torch', 'device', 'files'}
        assert row['flag'] in row['command']
    # The next line is the one that needs nothing from this box, and it says why.
    assert '--delta-gguf' in blocker['next']
    assert blocker['next_source']


# ------------------------------------------- (3)+(5) invalidation and the step ledger

def test_rerunning_survey_names_the_work_it_discards_instead_of_claiming_it(tmp_path):
    """`ok: true` while plan and gate became null, and steps_done still listed them."""
    copied(tmp_path)
    workdir, documents = chain(tmp_path, ('plan',), ('gate',))
    assert documents[1]['ok'] is True and documents[2]['ok'] is True

    done, again = run('route', '--workdir', workdir, 'survey', '--gguf', tmp_path / 'm.gguf',
                      '--delta-gguf', DELTA)
    assert done.returncode == 0, done.stderr[-600:]
    dropped = {row['step']: row for row in again['invalidated']}
    assert set(dropped) == {'plan', 'gate'}, dropped
    assert dropped['plan']['ok'] is True and dropped['gate']['ok'] is True
    assert dropped['plan']['report'] and Path(dropped['plan']['report']).is_file()
    # The list of done steps now matches the state: the dropped work is not claimed.
    assert again['state']['steps_done'] == ['survey']
    risk = next(row for row in again['risks'] if row['code'] == 'DOWNSTREAM_DISCARDED')
    assert 'plan' in risk['detail'] and 'gate' in risk['detail']
    assert risk['next'], 'a discard with no next leaves the four minutes unrecoverable'


def test_a_refused_gate_is_recorded_as_refused_and_steps_never_repeat(tmp_path):
    """`["survey","plan","gate","gate","gate","gate"]` with every gate `ok: false`.

    The list could not say whether the gate passed, refused, or was run at all.

    The refusal is produced with ``--strength 0.25 --min-cos 1.0``: a floor at 1.0 that
    this delta cannot hold once its edit is shrunk. It used to be ``--min-cos 1.1``,
    which is outside the range a cosine can take, and route now refuses that at the
    front door (``SETTING_OUT_OF_RANGE``) instead of planning a floor nothing can pass -
    so the floor here is a real one and the gate that refuses is a gate that RAN.
    """
    copied(tmp_path)
    workdir, documents = chain(tmp_path, ('plan',), ('gate',),
                               ('gate', '--strength', '0.25', '--min-cos', '1.0'))
    refused = documents[-1]
    assert refused['ok'] is False, refused.get('risks')
    state = refused['state']
    assert state['steps_done'] == ['survey', 'plan', 'gate']
    assert state['failed'] == ['gate']
    ledger = {row['step']: row for row in state['steps']}
    assert ledger['gate']['verdict'] == 'refused'
    assert ledger['gate']['tries'] == 2
    assert ledger['survey']['verdict'] == 'passed'
    codes = [row['code'] for row in refused['risks']]
    assert 'CODEC_FLOOR' in codes


# -------------------------------------------------------- (4) status carries the reds

def test_status_reports_the_risks_the_steps_recorded(tmp_path):
    """`risks: []` after a survey that found UNMAPPED_HIDDEN_WIDE."""
    copied(tmp_path)
    workdir, documents = chain(tmp_path, ('plan',))
    survey_risks = [row['code'] for row in documents[0]['risks']]
    assert survey_risks, 'the fixture must produce at least one survey risk for this test'

    done, status = run('route', '--workdir', workdir, 'status')
    carried = {row['code']: row for row in status['risks']}
    for code in survey_risks:
        assert code in carried, (code, sorted(carried))
    assert carried[survey_risks[0]]['found_by'] == 'survey'
    assert carried[survey_risks[0]]['next'], 'a red with no repair strands the reader'
    assert status['evidence']['risks_source']['survey'] == survey_risks


# ------------------------------------------------------ (6) the off-route static edit

def test_an_edited_artifact_beside_the_route_is_reported_with_its_digest(tmp_path):
    """It exists, a route option produced it, and the state machine never ran a step."""
    artifact = copied(tmp_path)
    edited = artifact.with_name(f'{artifact.stem}-edited{artifact.suffix}')
    edited.write_bytes(b'not a real artifact, but a real 40-byte file\n')

    done, document = run('route', '--gguf', artifact, '--workdir', tmp_path / 'w.route', 'survey')
    assert done.returncode == 0, done.stderr[-600:]
    rows = document['evidence']['offroute_outputs']
    row = next(row for row in rows if row['path'] == str(edited))
    assert row['bytes'] == edited.stat().st_size
    assert row['sha256'] and row['in_route_state'] is False and row['records'] is None
    assert 'verify --pristine' in row['check_command']
    risk = next(row for row in document['risks'] if row['code'] == 'OFFROUTE_OUTPUT')
    assert str(edited) in risk['detail'] and risk['next'] == row['check_command']


# ------------------------------------------------------ (7) the advertised workflow

def test_the_advertised_stepped_workflow_runs_in_the_order_it_is_printed(tmp_path):
    """Step 1 created no DIR and attached no axis, so step 2 refused twice over."""
    done, document = run('commands')
    assert done.returncode == 0, done.stderr[-400:]
    stepped = document['workflows']['agent_path']['stepped']
    assert '--workdir DIR' in stepped[0] and '--delta-gguf' in stepped[0]
    assert all('--workdir DIR' in step for step in stepped), stepped
    # And the shape the workflow describes actually runs, in that order.
    copied(tmp_path)
    shutil.copy(DELTA, tmp_path / 'DELTA.gguf')
    for step in stepped[:3]:
        argv = step.split(' -m jdewitt.cli ', 1)[1]
        done, document = run(*argv.replace('DIR', str(tmp_path / 'DIR'))
                             .replace('ART', str(tmp_path / 'm.gguf'))
                             .replace('DELTA.gguf', str(tmp_path / 'DELTA.gguf')).split())
        assert done.returncode == 0, (step, done.stderr[-400:])
        assert document['ok'] is True, (step, [row['code'] for row in document.get('risks') or []])


# -------------------------------------------------------------- (8) the --out guard

def test_the_out_guard_names_the_file_and_answers_whether_it_is_the_same_artifact(tmp_path):
    """`already exists; ... refuses to clobber one` with no digest and no next command."""
    from jdewitt.errors import OutExistsRefused
    from jdewitt.outguard import land, prepare, refuse_existing_out

    artifact = tmp_path / 'ART.gguf'
    artifact.write_bytes(b'weights')
    existing = tmp_path / 'ART-edited.gguf'
    existing.write_bytes(b'the corpse of a killed run')
    Path(f'{existing}.revert.npz').write_bytes(b'sidecar')

    with pytest.raises(OutExistsRefused) as caught:
        refuse_existing_out(existing, artifact, 'vocab-centroid', extra=('--mode', 'centroid'))
    error = caught.value
    assert error.code == 'OUT_EXISTS'
    assert error.facts['bytes'] == len(b'the corpse of a killed run')
    assert error.facts['sidecar_bytes'] == len(b'sidecar')
    assert 'refuses to clobber' in str(error)
    assert '--overwrite' in error.next

    # `--overwrite` is the answer to "is this the artifact I would produce?", not a clobber:
    # identical bytes are not replaced, different bytes are, and both digests survive.
    write_path = prepare(existing, overwrite=True)
    write_path.write_bytes(b'the corpse of a killed run')
    same = land(write_path, existing, overwrite=True)
    assert same['identical'] is True and same['replaced'] is False
    assert not list(tmp_path.glob('.*.new'))

    write_path = prepare(existing, overwrite=True)
    write_path.write_bytes(b'a different edit')
    changed = land(write_path, existing, overwrite=True)
    assert changed['identical'] is False and changed['replaced'] is True
    assert changed['previous']['sha256']
    assert existing.read_bytes() == b'a different edit'


def test_every_vocab_writer_takes_the_overwrite_flag():
    """The guard is only reachable if the writers' parsers can ask the question."""
    from jdewitt.cli import build_parser

    parser = build_parser()
    subs = [action for action in parser._actions
            if isinstance(action, __import__('argparse')._SubParsersAction)][0]
    for name in ('vocab-centroid', 'vocab-conjugate', 'vocab-onset-orth', 'vocab-delete',
                 'vocab-remap'):
        options = {option for action in subs.choices[name]._actions
                   for option in action.option_strings}
        assert '--overwrite' in options, (name, sorted(options))
