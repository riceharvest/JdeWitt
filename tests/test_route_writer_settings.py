# SPDX-License-Identifier: AGPL-3.0-or-later
"""A route must refuse a setting its writer never reads, and accept the lever it documents.

FALSIFIERS for three defects the abuse lane confirmed on 6e94df6 (board #457):

  * ``--scale`` on an explicit-delta route was accepted, recorded in
    ``state.settings``/``apply.json``/``packet.json``, and applied to nothing: the
    ``--scale 4.0`` candidate was BYTE-IDENTICAL to ``--scale 1.0``
    (``098db5e71a8f1e91`` both) while every document said 4.0. ``--edit-type`` on the same
    route already refused (``EDIT_TYPE_INAPPLICABLE``), so ``--scale`` now does too.
  * ``SCALE_INVERTS`` told the caller to "Pass --allow-inverted-scale" while no ``route``
    subcommand declared the flag: following the tool's own instruction returned
    ``ARGUMENT_ERROR: unrecognized arguments`` (rc 2). A typed refusal that names a repair
    which does not exist is worse than an untyped one, because it is trusted.
  * ``route gate`` printed ``ok:false`` with a high ``CODEC_FLOOR`` and ``winner:null``
    and exited 0, while ``verify`` and ``gguf-revert`` exit 1 for the same class.

The fixtures are built here from numpy through the explicit-delta method, so no torch, no
model and no server is involved. The one test that needs a fitted axis for a real
``SCALE_INVERTS`` is marked skip-without-torch, and the parser/namespace test beside it is
the torch-free half of the same claim.
"""
import json
import shlex
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from jdewitt import route
from jdewitt.cli import build_parser

TENSOR = 'blk.0.attn_output.weight'
# Square, so the tensor's OUTPUT width equals the hidden width: an output-space
# axis is only valid in the space it was measured in, and the imported-axis test
# below needs a tensor the artifact's own discovery offers at width 32.
SHAPE = (32, 32)


def _fixture(tmp_path):
    """An F16 artifact and a float32 delta that names the same tensor."""
    from jdewitt.ggufio import write_gguf
    from jdewitt.quants import type_id_for_name

    rng = np.random.default_rng(11)
    weight = rng.standard_normal(SHAPE).astype(np.float32)
    rows, cols = SHAPE
    artifact = tmp_path / 'artifact.gguf'
    write_gguf(str(artifact), {'general.architecture': 'llama', 'general.name': 'settings',
                               'llama.block_count': 1, 'llama.attention.head_count': 2,
                               'llama.embedding_length': cols,
                               'llama.feed_forward_length': 32,
                               'llama.context_length': 64},
               [(TENSOR, [cols, rows], type_id_for_name('F16'),
                 weight.astype(np.float16).tobytes())])
    delta = tmp_path / 'delta.gguf'
    write_gguf(str(delta), {'general.architecture': 'llama', 'general.name': 'delta'},
               [(TENSOR, [cols, rows], type_id_for_name('F32'),
                 np.ascontiguousarray((weight * 0.05).reshape(-1)).tobytes())])
    return artifact, delta


def _args(artifact, delta, workdir, step, **overrides):
    values = dict(gguf=artifact, workdir=workdir, step=step, records=None, axes=None,
                  bank=None, entry=None, delta_gguf=delta, out=None, in_place=False,
                  shape=None, rank=None, scale=None, axis_space=None, layers=None,
                  edit_type=None, min_cos=None, repair=None, keep=None, probe_tensors=None,
                  axes_key=None, per_target=False, strength=None, strength_scale=None,
                  allow_inverted_scale=False, reasoning=None, reasoning_cap=None,
                  lock_timeout=0)
    values.update(overrides)
    return SimpleNamespace(**values)


def _refusal(call):
    """The typed refusal a step raises, whichever refusal class carries the code.

    The route raises `RouteRefused` for its own state refusals and re-raises the writer's
    `ScaleRefused` (with the repair attached) for a scale the arithmetic refuses; both
    carry `.code` and `.next`, which is what a caller branches on.
    """
    with pytest.raises(ValueError) as caught:
        call()
    assert getattr(caught.value, 'code', None), f'{caught.value!r} carries no typed code'
    return caught.value


def _candidate_digest(root, **plan_overrides):
    """survey -> plan -> gate in its own directory; returns the gate state block."""
    root.mkdir(parents=True, exist_ok=True)
    artifact, delta = _fixture(root)
    workdir = root / 'route'
    for step in ('survey', 'plan', 'gate'):
        report = route.route_command(_args(artifact, delta, workdir, step, **plan_overrides))
    assert report['ok'] is True, report['risks']
    return {**report['state']['gate'], 'settings': report['state']['settings']}


def _surveys(tmp_path, **overrides):
    artifact, delta = _fixture(tmp_path)
    workdir = tmp_path / 'route'
    route.route_command(_args(artifact, delta, workdir, 'survey', **overrides))
    return artifact, delta, workdir


# ------------------------------------------------ 1. a setting the writer never reads
def test_scale_on_a_delta_route_refuses_instead_of_being_recorded(tmp_path):
    """--scale 4.0 on an explicit-delta route must refuse, not publish 4.0 over a 1.0 edit.

    Old behaviour (measured on this fixture shape): plan returned ok:true with
    ``state.settings.scale = 4.0``, gate wrote a candidate with the byte-identical digest
    to ``--scale 1.0``, and apply.json/packet.json both carried 4.0 for a 1.0 artifact.
    """
    artifact, delta, workdir = _surveys(tmp_path)
    refused = _refusal(lambda: route.route_command(
        _args(artifact, delta, workdir, 'plan', scale=4.0)))
    assert refused.code == 'SETTING_INAPPLICABLE'
    assert '--scale 4.0' in str(refused)
    # It names the lever that DOES move this writer, and a runnable way out.
    assert '--strength' in str(refused)
    assert refused.next and '--scale 1.0' in refused.next
    # Nothing was measured or recorded: the state still says scale 1.0 and no plan exists.
    import json

    state = json.loads((workdir / 'route.json').read_text())
    assert state['settings']['scale'] == 1.0
    assert not state.get('plan')


@pytest.mark.parametrize('overrides', [
    {'axis_space': 'input'},
    {'repair': 'renorm'},
    {'axes_key': 'whatever'},
    {'strength_scale': 0.5},
], ids=['axis-space', 'repair', 'axes-key', 'strength-scale'])
def test_the_other_settings_the_delta_writer_ignores_also_refuse(tmp_path, overrides):
    """Each of these was accepted, stored in `settings`, and changed no byte.

    Measured on 6e94df6 with the shipped 2-layer fixture: the gate candidate for
    ``--axis-space input``, ``--repair renorm`` and ``--axes-key whatever`` was
    ``098db5e71a8f1e91`` in all four runs including the baseline.
    """
    artifact, delta, workdir = _surveys(tmp_path)
    refused = _refusal(lambda: route.route_command(
        _args(artifact, delta, workdir, 'plan', **overrides)))
    assert refused.code == 'SETTING_INAPPLICABLE'
    assert 'explicit-delta' in str(refused)


def test_strength_is_the_lever_that_does_move_the_delta(tmp_path):
    """NOT a falsifier: it holds before the fix too, and it is why the others are honest.

    Refusing `--scale` is only correct because `--strength` works. If a later change
    refused both, every test above would still pass and the route would have no lever.
    """
    baseline = _candidate_digest(tmp_path / 'one')
    stronger = _candidate_digest(tmp_path / 'four', strength=4.0)
    assert baseline != stronger, (
        '--strength moved no byte, so the delta route has no working lever at all')
    assert stronger['settings']['strength'] == 4.0


# ------------------------------------------------- 2. the SCALE_INVERTS repair exists
def test_scale_inverts_hands_back_a_command_this_build_can_run(tmp_path):
    """The repair a refusal names must parse. Old build: no `next`, and no such flag."""
    from jdewitt.errors import ScaleRefused

    workdir = tmp_path / 'route'
    original = ScaleRefused('SCALE_INVERTS',
                            'scale 2 puts the along-axis factor at -1.0000', factor=-1.0)
    repaired = route._scale_refusal_next(original, workdir, {'scale': 2.0})
    assert repaired.code == 'SCALE_INVERTS'
    assert repaired.factor == -1.0
    assert repaired.next and '--allow-inverted-scale' in repaired.next
    # The whole point: that line parses. `route plan --scale 2.0 --allow-inverted-scale`
    # returned rc 2 ARGUMENT_ERROR on the pre-fix tree.
    parts = shlex.split(repaired.next)
    parsed = build_parser().parse_args(parts[parts.index('route'):])
    assert parsed.command == 'route'
    assert parsed.step == 'plan'
    assert parsed.scale == 2.0
    assert parsed.allow_inverted_scale is True


def test_every_route_step_accepts_the_inversion_flag(tmp_path):
    """A flag named in a refusal has to exist on the command that refused."""
    parser = build_parser()
    for step in ('plan', 'gate', 'apply'):
        parsed = parser.parse_args(['route', step, '--workdir', str(tmp_path / 'w'),
                                    '--scale', '2.0', '--allow-inverted-scale'])
        assert parsed.allow_inverted_scale is True, step


def test_a_planned_inversion_is_recorded_and_reaches_the_gate(tmp_path):
    """End to end over a real imported axis: the opt-in must survive to the written bytes.

    Skip-without-torch: an axis file is read with torch. The two tests above state the
    same claim without it.
    """
    torch = pytest.importorskip('torch')
    from jdewitt.ggufio import write_gguf
    from jdewitt.quants import type_id_for_name

    rng = np.random.default_rng(4)
    weight = rng.standard_normal(SHAPE).astype(np.float32)
    rows, cols = SHAPE
    artifact = tmp_path / 'axis.gguf'
    write_gguf(str(artifact), {'general.architecture': 'llama', 'general.name': 'axis',
                               'llama.block_count': 1, 'llama.attention.head_count': 2,
                               'llama.embedding_length': cols,
                               'llama.feed_forward_length': 32, 'llama.context_length': 64},
               [(TENSOR, [cols, rows], type_id_for_name('F16'),
                 weight.astype(np.float16).tobytes())])
    axis = torch.tensor(np.eye(1, cols, 0, dtype=np.float32))
    axis_path = tmp_path / 'axis.pt'
    torch.save({'axes': axis}, axis_path)
    workdir = tmp_path / 'route'
    route.route_command(_args(artifact, None, workdir, 'survey', axes=axis_path))
    no_flag = _refusal(lambda: route.route_command(
        _args(artifact, None, workdir, 'plan', axes=axis_path, scale=2.0)))
    assert no_flag.code == 'SCALE_INVERTS'
    assert no_flag.next and '--allow-inverted-scale' in no_flag.next
    planned = route.route_command(_args(artifact, None, workdir, 'plan', axes=axis_path,
                                        scale=2.0, allow_inverted_scale=True))
    assert planned['ok'] is True
    assert planned['state']['settings']['scale'] == 2.0
    assert planned['state']['settings']['allow_inverted_scale'] is True
    gated = route.route_command(_args(artifact, None, workdir, 'gate', edit_type='f16'))
    factor = gated['evidence']['attempts'][0]['delivered']['effective_along_axis_factor']
    assert factor[TENSOR] == -1.0


# ----------------------------------------------- 3. the strength lever on a banked route
def test_route_accepts_the_strength_lever_its_help_documents(tmp_path):
    """`route --help` named --strength-scale for a banked route; every step rejected it.

    Old build: `route plan --strength-scale 0.5` → rc 2 ARGUMENT_ERROR, so a banked route
    had no per-kind strength control through the front door at all.
    """
    parser = build_parser()
    parsed = parser.parse_args(['route', 'plan', '--workdir', str(tmp_path / 'w'),
                                '--strength-scale', '0.5'])
    assert parsed.strength_scale == 0.5
    # And the value lands in the settings the writers read from, not just in argparse.
    settings = route._settings(parsed, None)
    assert settings['strength_scale'] == 0.5
    namespace = route._ns(parsed, {}, settings, tmp_path / 'a.gguf')
    assert namespace.strength_scale == 0.5


def test_a_banked_gate_hands_strength_scale_to_the_writer(tmp_path, monkeypatch):
    """NOT a falsifier: it holds before the fix too (the plumbing was already there).

    It guards the fix above: adding the parser flag is only worth anything if the value
    reaches `bank_apply`, and the shipped bundle cannot be loaded here (it needs torch),
    so the writer call itself is the seam that is observable.
    """
    import shutil

    import jdewitt.bank_apply as bank_apply_module
    from jdewitt.answers import atomic_json
    from jdewitt.ggufio import write_gguf
    from jdewitt.quants import type_id_for_name
    from jdewitt.storage import file_digest

    rng = np.random.default_rng(5)
    weight = rng.standard_normal(SHAPE).astype(np.float32)
    rows, cols = SHAPE
    artifact = tmp_path / 'artifact.gguf'
    write_gguf(str(artifact), {'general.architecture': 'llama', 'general.name': 'banked',
                               'llama.block_count': 1, 'llama.attention.head_count': 2,
                               'llama.embedding_length': cols,
                               'llama.feed_forward_length': 32, 'llama.context_length': 64},
               [(TENSOR, [cols, rows], type_id_for_name('F16'),
                 weight.astype(np.float16).tobytes())])
    bank = tmp_path / 'bank'
    bank.mkdir()
    atomic_json(bank / 'bank.json', {'schema': 'jdewitt-bank-v1', 'entries': {}})
    workdir = tmp_path / 'route'
    workdir.mkdir()
    inputs = {'bank': str(bank), 'entry': 'k/entry'}
    route._save_state(workdir, {
        'schema': route.SCHEMA_STATE, 'artifact': str(artifact),
        'artifact_sha256': file_digest(artifact), 'artifact_bytes': artifact.stat().st_size,
        'workdir': str(workdir), 'settings': dict(route.DEFAULTS), 'inputs': inputs,
        'input_sha256': route._input_shas(inputs), 'history': [],
        'survey': {'at': 'x', 'report': 'survey.json', 'summary': {}},
        'plan': {'at': 'x', 'report': 'plan.json', 'method': 'banked-axis',
                 'settings': dict(route.DEFAULTS),
                 'summary': {'method': 'banked-axis', 'types': ['F16'], 'tensors': 1,
                             'preview': {}}}})
    seen = {}

    def fake(bank_dir, entry, gguf, target, edit_type='auto', strength_scale=1.0):
        seen.update({'entry': entry, 'edit_type': edit_type,
                     'strength_scale': strength_scale})
        shutil.copyfile(gguf, target)
        return {'edited': {'tensors': [{'name': TENSOR, 'cos': 0.999}], 'min_cos': 0.999,
                           'mean_cos': 0.999},
                'untouched': {'verified': True}}

    monkeypatch.setattr(bank_apply_module, 'bank_apply', fake)
    route.route_command(_args(artifact, None, workdir, 'gate', bank=None, entry=None,
                              strength_scale=0.5))
    assert seen['strength_scale'] == 0.5
    assert seen['entry'] == 'k/entry'


# ------------------------------------------------- 3b. the exit code agrees with the verdict
def _cli(*argv, cwd):
    """Run the real CLI, as a script would: the exit code is part of the contract."""
    import os

    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *argv], cwd=str(cwd),
                          capture_output=True, text=True, env=dict(os.environ))


def test_gate_exits_nonzero_when_its_verdict_is_false(tmp_path):
    """`ok:false` with a high CODEC_FLOOR and winner:null must not exit 0.

    Old build: rc 0 while verify and gguf-revert exit 1 for the same class of failure, so
    an agent branching on the exit code read a refusal as a success and then hit
    ROUTE_ORDER at apply.
    """
    from jdewitt.answers import atomic_json
    from jdewitt.ggufio import write_gguf
    from jdewitt.quants import quantize_q5_1, type_id_for_name

    rng = np.random.default_rng(11)
    weight = rng.standard_normal(SHAPE).astype(np.float32)
    rows, cols = SHAPE
    artifact = tmp_path / 'artifact.gguf'
    write_gguf(str(artifact), {'general.architecture': 'llama', 'general.name': 'floor',
                               'llama.block_count': 1, 'llama.attention.head_count': 2,
                               'llama.embedding_length': cols,
                               'llama.feed_forward_length': 32,
                               'llama.context_length': 64},
               [(TENSOR, [cols, rows], type_id_for_name('Q5_1'),
                 np.ascontiguousarray(quantize_q5_1(weight.reshape(-1))).tobytes())])
    delta = tmp_path / 'delta.gguf'
    write_gguf(str(delta), {'general.architecture': 'llama', 'general.name': 'delta'},
               [(TENSOR, [cols, rows], type_id_for_name('F32'),
                 np.ascontiguousarray((weight * 0.10).reshape(-1)).tobytes())])
    workdir = tmp_path / 'route'
    # A floor above what this codec can store (cos ~0.9999x on a Q5_1 grid): a real
    # CODEC_FLOOR, not an out-of-range flag.
    for step in ('survey', 'plan'):
        ok = _cli('route', step, '--workdir', str(workdir), '--gguf', str(artifact),
                  '--delta-gguf', str(delta), '--min-cos', '0.99999', cwd=tmp_path)
        assert ok.returncode == 0, ok.stderr[-2000:]
    gated = _cli('route', 'gate', '--workdir', str(workdir), '--min-cos', '0.99999',
                 cwd=tmp_path)
    assert gated.returncode != 0, (
        'route gate printed a refusal and exited 0: the exit code disagrees with the '
        f'verdict. stdout={gated.stdout[:400]}')
    document = json.loads(gated.stdout)
    assert document['ok'] is False
    assert document['evidence']['winner'] is None
    assert 'CODEC_FLOOR' in [row['code'] for row in document['risks']]
    atomic_json(tmp_path / 'gate.json', document)   # keep the reading for a failing run


# ------------------------------------- 4. argument facts refuse at the front door (FRICTION)
def test_an_unparsable_layer_set_is_typed_and_names_the_flag_that_was_typed(tmp_path):
    """`--layers 5-2` on an AXIS route arrived as REFUSED_WITH_PROSE naming `--only-layers`.

    The explicit-delta route already typed this (it validates the footprint before it
    reaches `spanfit.parse_layer_ids`); the axis route reached the shared parser first,
    where `raise SystemExit("--only-layers '5-2' names no layers")` became
    ``code: REFUSED_WITH_PROSE, type: SystemExit`` -- a category an agent cannot branch on
    -- naming a flag `route` does not have and the caller never typed.

    Skip-without-torch: an axis file is read with torch. The same guard runs on the delta
    route too; this is the case the report reproduced.
    """
    torch = pytest.importorskip('torch')
    from jdewitt.ggufio import write_gguf
    from jdewitt.quants import type_id_for_name

    rng = np.random.default_rng(6)
    weight = rng.standard_normal(SHAPE).astype(np.float32)
    rows, cols = SHAPE
    artifact = tmp_path / 'axis.gguf'
    write_gguf(str(artifact), {'general.architecture': 'llama', 'general.name': 'layers',
                               'llama.block_count': 1, 'llama.attention.head_count': 2,
                               'llama.embedding_length': cols,
                               'llama.feed_forward_length': 32, 'llama.context_length': 64},
               [(TENSOR, [cols, rows], type_id_for_name('F16'),
                 weight.astype(np.float16).tobytes())])
    axis_path = tmp_path / 'axis.pt'
    torch.save({'axes': torch.ones(1, cols, dtype=torch.float32)}, axis_path)
    workdir = tmp_path / 'layers-route'
    route.route_command(_args(artifact, None, workdir, 'survey', axes=axis_path))
    refused = _refusal(lambda: route.route_command(
        _args(artifact, None, workdir, 'plan', axes=axis_path, layers='5-2')))
    assert refused.code == 'LAYERS_INVALID'
    assert '--layers' in str(refused)
    assert '--only-layers' not in str(refused)
    assert getattr(refused, 'next', None)
    # An unparsable token is the same category, not a ValueError traceback.
    refused = _refusal(lambda: route.route_command(
        _args(artifact, None, workdir, 'plan', axes=axis_path, layers='not-a-range')))
    assert refused.code == 'LAYERS_INVALID'


@pytest.mark.parametrize('overrides', [
    {'min_cos': -1.0},
    {'min_cos': 2.0},
    {'keep': 5.0},
    {'rank': 0},
    {'probe_tensors': 0},
], ids=['min-cos-low', 'min-cos-high', 'keep', 'rank', 'probe-tensors'])
def test_out_of_range_settings_refuse_at_plan(tmp_path, overrides):
    """Every one of these returned rc 0 with the value stored in `settings` on 6e94df6.

    A floor below 0 can never be missed and one above 1 can never be met, so the run plans
    cleanly and the failure lands two steps later - on the artifact, not on the flag.
    """
    artifact, delta, workdir = _surveys(tmp_path)
    refused = _refusal(lambda: route.route_command(
        _args(artifact, delta, workdir, 'plan', **overrides)))
    assert refused.code == 'SETTING_OUT_OF_RANGE'
    flag = '--' + next(iter(overrides)).replace('_', '-')
    assert flag in str(refused)


def test_axes_unreadable_names_the_operand(tmp_path):
    """The records and delta risks named theirs; the axis risk answered "this file"."""
    artifact, _ = _fixture(tmp_path)
    workdir = tmp_path / 'axis-route'
    missing = tmp_path / 'nope.pt'
    report = route.route_command(_args(artifact, None, workdir, 'survey', axes=missing,
                                       delta_gguf=None))
    rows = [row for row in report['risks'] if row['code'] == 'AXES_UNREADABLE']
    assert rows, [row['code'] for row in report['risks']]
    assert 'nope.pt' in rows[0]['detail'], rows[0]['detail']
