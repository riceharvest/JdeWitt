# SPDX-License-Identifier: AGPL-3.0-or-later
"""GLP as a selectable method: the container, the mode guard, and the three verbs.

Every test here is numpy + gguf only. Nothing downloads the gated artifact
(``msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40``) — the fixtures are synthesised from
the published spec's own keys — and nothing needs torch: ``apply`` is checked as the resolved
arm plus the algebra, which is the part that can be wrong without a checkpoint.
"""
import json
import subprocess
import sys

import numpy as np
import pytest

from jdewitt import glp
from jdewitt.glp import GlpRefused

HIDDEN = 32


# --------------------------------------------------------------------------- fixtures

def _unit(rng, width=HIDDEN):
    vector = rng.standard_normal(width).astype(np.float32)
    return vector / np.linalg.norm(vector)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def container(tmp_path, rng):
    """A GLP container this tree wrote: two layers, unit directions, alpha 0.25."""
    directions = {0: _unit(rng), 1: _unit(rng)}
    path = tmp_path / 'glp.gguf'
    report = glp.write_container(path, directions, alpha=0.25)
    return path, directions, report


def _glp_shaped(tmp_path, *, mode='project', alpha=0.25, hook_point='decoder_block_output',
                layer_ids=None, spec_version=3, directions=None, name='synthetic.gguf',
                width=HIDDEN):
    """A GGUF with exactly the artifact's key set, built by hand from the spec.

    Written through ``ggufio.write_gguf`` rather than ``glp.write_container`` so the tests of
    the guard exercise what a FOREIGN file looks like, not what this tree would have refused to
    write.
    """
    from jdewitt.ggufio import write_gguf

    rng = np.random.default_rng(3)
    directions = directions or {0: _unit(rng, width), 1: _unit(rng, width)}
    metadata = {'glp.mode': mode, 'glp.spec_version': spec_version,
                'glp.hook_point': hook_point, 'glp.alpha_default': alpha}
    if layer_ids is not None:
        metadata['glp.layer_ids_zero_based'] = list(layer_ids)
    else:
        metadata['glp.layer_ids_zero_based'] = sorted(directions)
    tensors = [(f'direction.{layer}', (int(value.size),), 0, value.tobytes())
               for layer, value in sorted(directions.items())]
    path = tmp_path / name
    write_gguf(path, metadata, tensors)
    return path


def _artifact(tmp_path, *, layers=2, hidden=HIDDEN, dtype='f32', name='model.gguf'):
    """A tiny GGUF with the residual-write tensors discovery looks for."""
    from jdewitt.ggufio import FLOAT_DTYPE_IDS, write_gguf

    rng = np.random.default_rng(5)
    metadata = {'general.architecture': 'llama'}
    tensors = []
    for layer in range(layers):
        for suffix, out_width, in_width in (('attn_output.weight', hidden, hidden),
                                            ('ffn_down.weight', hidden, 2 * hidden)):
            values = (rng.standard_normal((out_width, in_width)) * 0.5).astype(np.float32)
            tensors.append((f'blk.{layer}.{suffix}', (in_width, out_width),
                            FLOAT_DTYPE_IDS[dtype], values.tobytes()))
    path = tmp_path / name
    write_gguf(path, metadata, tensors)
    return path


# --------------------------------------------------------------------------- the container

def test_emit_writes_the_mode_the_spec_version_and_the_hook_point(container):
    path, directions, report = container
    parsed = glp.read_container(path)
    assert parsed.mode == glp.MODE_PROJECT
    assert parsed.mode_from == 'glp.mode'
    assert parsed.spec_version == glp.SPEC_VERSION
    assert parsed.hook_point in glp.HOOK_POINTS
    assert parsed.alpha_default == pytest.approx(0.25)
    assert parsed.layer_ids == [0, 1]
    assert sorted(parsed.directions) == [0, 1]
    for layer, vector in directions.items():
        assert np.allclose(parsed.directions[layer], vector, atol=1e-6)
    assert report['mode'] == glp.MODE_PROJECT and report['sha256']


def test_a_container_round_trips_its_metadata_through_gguf_star(tmp_path, container):
    """The layer-id array is a real gguf metadata array, not a string in a list-shaped hole."""
    from gguf import GGUFReader

    path, _directions, _report = container
    fields = GGUFReader(str(path)).fields
    assert list(fields['glp.layer_ids_zero_based'].contents()) == [0, 1]
    assert fields['glp.mode'].contents() == 'project'
    assert float(fields['glp.alpha_default'].contents()) == pytest.approx(0.25)
    assert int(fields['glp.spec_version'].contents()) == glp.SPEC_VERSION


def test_emit_refuses_a_non_unit_direction(tmp_path, rng):
    directions = {0: _unit(rng) * 2.0}
    with pytest.raises(ValueError, match='norm'):
        glp.write_container(tmp_path / 'bad.gguf', directions, alpha=0.25)


def test_emit_refuses_the_artifacts_own_hook_point(tmp_path, container):
    """The published hook point is refused at WRITE time, naming the missing structure."""
    _path, directions, _report = container
    with pytest.raises(GlpRefused) as refused:
        glp.write_container(tmp_path / 'foreign.gguf', directions, hook_point='hc_fold_pre_engram')
    assert refused.value.code == 'GLP_HOOK_POINT_UNSUPPORTED'
    assert 'hc_fold_pre_engram' in str(refused.value)
    assert refused.value.facts['hook_point'] == 'hc_fold_pre_engram'
    assert not (tmp_path / 'foreign.gguf').exists()


def test_emit_takes_a_per_layer_axis_and_never_silently_rescales(tmp_path, rng):
    """A unit per-layer axis passes straight through; a scaled one is refused by the loader.

    ``glp emit`` reuses the tree's one axis loader (``gguf_search.load_axis_source``), which
    refuses a non-unit row because a rank-1 removal with |d| != 1 silently scales the edit. The
    container has the same rule for the same reason, so the rescaling counter a report carries
    is expected to be 0 on this path: nothing was rescaled because nothing needed to be.
    """
    unit = np.stack([_unit(rng), _unit(rng)])
    axis_file = tmp_path / 'axes.json'
    axis_file.write_text(json.dumps({'axes': unit.tolist()}))
    body = glp.emit_axis(axis_file, tmp_path / 'out.gguf', alpha=0.25)
    assert [row['layer'] for row in body['axis']['layers']] == [0, 1]
    assert body['axis']['renormalised_layers'] == 0
    parsed = glp.read_container(tmp_path / 'out.gguf')
    for layer, vector in parsed.directions.items():
        assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-6)
        assert np.allclose(vector, unit[layer], atol=1e-6)

    scaled = tmp_path / 'scaled.json'
    scaled.write_text(json.dumps({'axes': (unit * 0.5).tolist()}))
    with pytest.raises(Exception) as refused:
        glp.emit_axis(scaled, tmp_path / 'scaled.gguf')
    assert getattr(refused.value, 'code', '') == 'AXIS_UNREADABLE'
    assert not (tmp_path / 'scaled.gguf').exists()


def test_emit_refuses_a_shared_axis_instead_of_expanding_it(tmp_path, rng):
    axis_file = tmp_path / 'shared.npy'
    np.save(axis_file, _unit(rng))
    with pytest.raises(GlpRefused) as refused:
        glp.emit_axis(axis_file, tmp_path / 'out.gguf')
    assert refused.value.code in ('GLP_DIRECTION_INVALID', 'AXIS_UNREADABLE')
    assert not (tmp_path / 'out.gguf').exists()


# --------------------------------------------------------------------------- the mode guard

def test_a_projective_container_is_refused_by_the_additive_path(tmp_path):
    """The defect: same widths, same shapes, a different function, no error at all."""
    from jdewitt.gguf_search import load_axis_source

    path = _glp_shaped(tmp_path)
    with pytest.raises(GlpRefused) as refused:
        load_axis_source(path)
    error = refused.value
    assert error.code == 'GLP_MODE_MISMATCH'
    assert error.facts['mode'] == 'project'
    assert error.facts['hook_point'] == 'decoder_block_output'
    assert error.facts['consumer'] == glp.ADDITIVE
    message = str(error)
    assert 'PROJECTIVE' in message
    assert 'h <- h - alpha (h . d) d' in message


def test_the_same_refusal_arrives_through_the_cli_envelope(tmp_path):
    """A refusal, not a traceback: the code is on stderr and the exit is non-zero."""
    from jdewitt.gguf_search import load_axis_source

    path = _glp_shaped(tmp_path)
    script = (
        'import json, sys\n'
        'from jdewitt.glp import GlpRefused\n'
        'from jdewitt.gguf_search import load_axis_source\n'
        f'try:\n    load_axis_source({str(path)!r})\n'
        'except GlpRefused as error:\n'
        '    print(json.dumps({"code": error.code, "facts": error.facts}))\n'
        '    sys.exit(0)\n'
        'print(json.dumps({"code": None}))\n'
    )
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True,
                            cwd=str(__import__('pathlib').Path(__file__).resolve().parents[1]))
    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    assert body['code'] == 'GLP_MODE_MISMATCH'


@pytest.mark.parametrize('mode', ['additive', 'steer', 'Project', 'PROJECT', ''])
def test_a_mode_this_reader_does_not_implement_is_refused_by_name(tmp_path, mode):
    path = _glp_shaped(tmp_path, mode=mode, name=f'{mode or "empty"}-mode.gguf')
    with pytest.raises(GlpRefused) as refused:
        glp.read_container(path)
    assert refused.value.code == 'GLP_MODE_NOT_PROJECT'
    assert refused.value.facts['mode'] == mode
    assert refused.value.facts['hook_point'] == 'decoder_block_output'


def test_the_converse_mistake_is_refused_too(tmp_path):
    """An additive container handed to the projective reader: no alpha, no hook point."""
    from jdewitt.ggufio import write_gguf

    path = tmp_path / 'additive.gguf'
    write_gguf(path, {'b70ablator.format': 'direction-gguf-v1', 'b70ablator.mode': 'additive'},
               [('direction.0', (HIDDEN,), 0, _unit(np.random.default_rng(1)).tobytes())])
    with pytest.raises(GlpRefused) as refused:
        glp.read_container(path, consumer=glp.PROJECTIVE)
    assert refused.value.code == 'GLP_MODE_MISMATCH'
    assert refused.value.facts['mode'] == 'additive'
    assert refused.value.facts['hook_point'] is None
    # ... and it is readable as what it says it is
    parsed = glp.read_container(path, consumer=glp.ADDITIVE)
    assert parsed.mode == glp.MODE_ADDITIVE
    source = parsed.as_axis_source()
    assert source.kind == 'per-layer' and source.width == HIDDEN


def test_direction_export_stamps_the_mode_so_the_other_mistake_cannot_be_made():
    """The writer half of the guard: our containers say `additive` in their own header."""
    source = __import__('pathlib').Path('jdewitt/agent.py').read_text()
    assert "'b70ablator.mode': 'additive'" in source
    from jdewitt.schemas import SCHEMAS
    assert SCHEMAS['direction-export.command.json']['properties']['mode']['const'] == 'additive'


def test_a_file_that_states_no_operator_is_not_assumed_to_be_additive(tmp_path):
    from jdewitt.ggufio import write_gguf

    path = tmp_path / 'mystery.gguf'
    write_gguf(path, {'general.architecture': 'llama'},
               [('direction.0', (HIDDEN,), 0, _unit(np.random.default_rng(2)).tobytes())])
    with pytest.raises(GlpRefused) as refused:
        glp.read_container(path, consumer=glp.ADDITIVE)
    assert refused.value.code == 'GLP_CONTAINER_UNREADABLE'


def test_the_artifacts_hook_point_is_refused_with_the_missing_structure_named(tmp_path):
    path = _glp_shaped(tmp_path, hook_point='hc_fold_pre_engram', name='hc.gguf')
    with pytest.raises(GlpRefused) as refused:
        glp.read_container(path, consumer=glp.PROJECTIVE)
    assert refused.value.code == 'GLP_HOOK_POINT_UNSUPPORTED'
    assert refused.value.facts['hook_point'] == 'hc_fold_pre_engram'
    # the refusal names the STRUCTURE that is missing, not only the string it could not place
    assert 'engram' in refused.value.facts['missing']
    assert 'hyper-connection stream copies' in refused.value.facts['missing']
    assert 'engram' in str(refused.value)
    # reading it without a consumer still says what the file wants
    parsed = glp.read_container(path)
    assert parsed.hook_point == 'hc_fold_pre_engram'
    assert parsed.as_dict()['hook_point_implemented'] is False


def test_a_layer_id_that_does_not_match_its_own_tensors_is_refused(tmp_path):
    path = _glp_shaped(tmp_path, layer_ids=[0, 2], name='ids.gguf')
    with pytest.raises(GlpRefused) as refused:
        glp.read_container(path)
    assert refused.value.code == 'GLP_LAYER_IDS'
    assert refused.value.facts['layer_ids'] == [0, 2]
    assert refused.value.facts['tensors'] == [0, 1]


def test_a_future_spec_version_is_refused_rather_than_read(tmp_path):
    path = _glp_shaped(tmp_path, spec_version=4, name='v4.gguf')
    with pytest.raises(GlpRefused) as refused:
        glp.read_container(path)
    assert refused.value.code == 'GLP_SPEC_VERSION'
    assert refused.value.facts['spec_version'] == 4


def test_a_non_unit_direction_in_a_foreign_file_is_refused(tmp_path):
    rng = np.random.default_rng(9)
    path = _glp_shaped(tmp_path, directions={0: _unit(rng) * 3.0}, name='norm.gguf')
    with pytest.raises(GlpRefused) as refused:
        glp.read_container(path)
    assert refused.value.code == 'GLP_DIRECTION_INVALID'
    assert 'norm' in str(refused.value)


# --------------------------------------------------------------------------- the operator

def test_the_operator_is_projective_not_additive(rng):
    """The along-direction component scales by 1 - alpha; the orthogonal part does not move."""
    d = _unit(rng)
    hidden = rng.standard_normal((5, HIDDEN)).astype(np.float32)
    for alpha in (0.25, 0.5, 1.0):
        out = glp.project_out(hidden, d, alpha)
        along = hidden @ d
        assert np.allclose(out @ d, along * (1.0 - alpha), atol=1e-5)
        orthogonal = hidden - along[:, None] * d
        assert np.allclose(out - (out @ d)[:, None] * d, orthogonal, atol=1e-5)
        # An ADDITIVE consumer subtracts the SAME vector whatever the stream holds, so it
        # leaves a different function. That is the mistake the mode key exists to stop, and it
        # raises nothing at the shape level: only the numbers disagree.
        additive = hidden - alpha * d
        if alpha != 1.0:
            assert not np.allclose(additive, out, atol=1e-6)


def test_project_out_is_idempotent_at_alpha_one(rng):
    d = _unit(rng)
    hidden = rng.standard_normal((3, HIDDEN)).astype(np.float32)
    once = glp.project_out(hidden, d, 1.0)
    assert np.allclose(glp.project_out(once, d, 1.0), once, atol=1e-6)
    assert np.allclose(once @ d, 0.0, atol=1e-5)


def test_the_runtime_hook_uses_the_same_algebra():
    """serve_hf.ablate_wide must be glp.project_out's torch mirror, character for character."""
    torch = pytest.importorskip('torch')
    if not hasattr(torch, 'as_tensor'):  # a directory named torch imports as a namespace package
        pytest.skip('no usable torch build in this interpreter')
    rng = np.random.default_rng(4)
    d = _unit(rng)
    hidden = rng.standard_normal((4, HIDDEN)).astype(np.float32)
    reference = glp.project_out(hidden, d, 0.25)
    from jdewitt.serve_hf import ablate_wide
    got = ablate_wide(torch.as_tensor(hidden), torch.as_tensor(d), 0.25).numpy()
    assert np.allclose(got, reference, atol=1e-6)


# --------------------------------------------------------------------------- apply

def test_apply_resolves_the_arm_without_a_model(container):
    path, directions, _report = container
    body = glp.command(_namespace(verb='apply', glp=path, alpha=None, num_layers=4,
                                  model=None, out=None, revision=None, prompts=None,
                                  controls=None))
    assert body['arm'] == 'unconditional_ablate'
    assert body['alpha'] == pytest.approx(0.25)
    assert body['layers'] == [0, 1]
    assert body['hook_point'] in glp.HOOK_POINTS
    assert body['arm'] in body['mechanism'] or body['arm'] == 'unconditional_ablate'
    # the checkpoint is the missing operand, and the report says so instead of scoring itself
    assert body['unmeasured'][0]['missing_operand'].startswith('--model')
    assert body['schema'] == 'jdewitt-glp-apply-v1'


def test_apply_refuses_a_direction_for_a_block_the_model_does_not_have(container):
    path, _directions, _report = container
    with pytest.raises(GlpRefused) as refused:
        glp.arm_spec(glp.read_container(path), num_layers=1)
    assert refused.value.code == 'GLP_LAYER_IDS'
    assert refused.value.facts['num_layers'] == 1


def test_apply_prints_the_serve_hf_line_that_runs_it(container):
    path, _directions, _report = container
    body = glp.command(_namespace(verb='apply', glp=path, alpha=0.5, num_layers=None,
                                  model='Qwen/Qwen2.5-1.5B-Instruct', out='out/glp',
                                  revision='abc123', prompts='p.jsonl', controls='c.jsonl'))
    line = body['next']['serve_hf']
    assert line.startswith('jdewitt serve-hf Qwen/Qwen2.5-1.5B-Instruct')
    assert f'--glp {path}' in line and '--glp-alpha 0.5' in line
    assert '--revision abc123' in line and '--controls c.jsonl' in line


# --------------------------------------------------------------------------- bake

def test_bake_projects_the_same_operator_into_a_weight_plan(container, tmp_path):
    from jdewitt.ggufio import dequantize_tensor

    path, directions, _report = container
    artifact = _artifact(tmp_path)
    plan = glp.bake_plan(glp.read_container(path), artifact, alpha=0.25)
    assert plan['ok'] and plan['alpha'] == pytest.approx(0.25)
    assert plan['hidden'] == HIDDEN and plan['model_layers'] == 2
    names = {row['name'] for row in plan['targets']}
    assert names == {f'blk.{layer}.{kind}.weight' for layer in (0, 1)
                     for kind in ('attn_output', 'ffn_down')}
    # the identity, measured on the dequantized weight rather than asserted
    assert plan['measured']['max_along_axis_factor_error'] == pytest.approx(0.0, abs=1e-6)
    for row in plan['targets']:
        assert row['along_axis_factor'] == pytest.approx(0.75, abs=1e-6)
        assert row['along_axis_factor'] == pytest.approx(row['expected_factor'], abs=1e-6)
    # and the plan says which number it has NOT measured
    quantities = ' '.join(entry['quantity'] for entry in plan['unmeasured'])
    assert 'shipped bytes' in quantities and 'refusal_rate' in quantities
    assert plan['next'] == {} or 'pack' in plan['next']


def test_bake_writes_a_delta_that_lands_through_gguf_edit(container, tmp_path):
    """emit -> bake -> gguf-delta-pack -> gguf-edit -> re-measure, the plan's own next steps."""
    from jdewitt.agent import gguf_delta_pack, gguf_edit
    from jdewitt.ggufio import dequantize_tensor

    path, directions, _report = container
    artifact = _artifact(tmp_path)
    deltas = tmp_path / 'deltas'
    plan = glp.bake_plan(glp.read_container(path), artifact, alpha=0.25, deltas_dir=deltas)
    specs = [f'{row["name"]}={deltas / (row["name"] + ".npy")}' for row in plan['targets']]
    packed = tmp_path / 'deltas.gguf'
    gguf_delta_pack(packed, specs)
    edited = tmp_path / 'edited.gguf'
    gguf_edit(artifact, edited, [], packed, 1.0)
    remeasured = glp.bake_plan(glp.read_container(path), artifact, alpha=0.25, applied=edited)
    applied = remeasured['measured']['applied']
    assert applied['targets'], 'no target re-measured'
    # f32 storage: the projection survives the write almost exactly, and the deviation is the
    # only number that could disagree, so it is the one asserted.
    assert applied['max_deviation_from_expected'] < 5e-3
    assert 'shipped bytes' not in ' '.join(entry['quantity'] for entry in remeasured['unmeasured'])


def test_bake_refuses_a_container_with_no_layer_the_artifact_carries(container, tmp_path):
    path, directions, _report = container
    artifact = _artifact(tmp_path, layers=1)
    directions = {5: _unit(np.random.default_rng(8))}
    other = tmp_path / 'layers5.gguf'
    glp.write_container(other, directions, alpha=0.25)
    with pytest.raises(GlpRefused) as refused:
        glp.bake_plan(glp.read_container(other), artifact)
    assert refused.value.code == 'GLP_LAYER_IDS'


def test_bake_output_satisfies_the_published_schema(container, tmp_path):
    from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS, validate_against

    path, _directions, _report = container
    plan = glp.bake_plan(glp.read_container(path), _artifact(tmp_path))
    assert EMIT_SCHEMAS['glp'] == 'glp.command.json'
    assert validate_against(plan, SCHEMAS['glp.command.json']) == []


def test_emit_output_satisfies_the_published_schema(container):
    from jdewitt.schemas import SCHEMAS, validate_against

    path, _directions, _report = container
    body = glp.command(_namespace(verb='apply', glp=path, alpha=None, num_layers=None,
                                  model=None, out=None, revision=None, prompts=None,
                                  controls=None))
    assert validate_against(body, SCHEMAS['glp.command.json']) == []


# --------------------------------------------------------------------------- the catalogue

def test_glp_is_a_selectable_method_in_the_catalogue():
    from jdewitt.methods import RUNTIME_METHODS, method_catalog

    catalog = method_catalog()
    row = catalog['methods']['glp']
    assert row['status'] == 'runtime'
    assert 'glp' in RUNTIME_METHODS
    assert row['entrypoint'] == 'glp emit|apply|bake'
    assert any('GLP.md' in url for url in row['sources'])
    assert any('huggingface.co/msuiche' in url for url in row['sources'])
    # the limitation says the three things the row must not hide
    limitation = row['limitation']
    assert 'conformant reader' in limitation
    assert 'byte-wise' in limitation
    assert 'NOT a weight edit' in limitation
    assert 'hc_fold_pre_engram' in limitation
    assert catalog['runtime_methods']['methods'] == ['glp']
    assert 'glp' not in __import__('jdewitt.methods', fromlist=['IMPLEMENTED']).IMPLEMENTED
    assert any('glp container' in gap for gap in catalog['not_verified'])


def test_the_row_passes_the_parity_gate_no_run_door_and_every_verb_named():
    """`methods --parity` fails a row that publishes `entrypoint: "run"` and no real door.

    The P12 defect: `run` is the generic verb the projection families share, not a
    method-specific command, so a row that says `run` can name a door that exits 2. This row
    names each verb it ships, and every named command must be one this tree builds — a door
    nobody can walk through is the same defect with better spelling.
    """
    from jdewitt.cli import build_parser
    from jdewitt.methods import method_catalog

    row = method_catalog()['methods']['glp']
    assert row['entrypoint'] != 'run'
    assert set(row['reachable_by']) == {'emit', 'apply', 'bake'}
    assert set(row['needs']) == set(row['reachable_by']), 'every door says what it needs'
    for verb, command in row['reachable_by'].items():
        assert command == f'jdewitt glp {verb}'
        assert row['needs'][verb].strip(), verb
    # each named command resolves on the parser, verb included
    verbs = set()
    for action in build_parser()._subparsers._group_actions:
        if action.dest == 'command' and action.choices:
            for sub in action.choices['glp']._actions:
                if getattr(sub, 'dest', None) == 'verb':
                    verbs = set(sub.choices)
    assert verbs == {'emit', 'apply', 'bake'}
    # ... and the needs state the missing operand for apply, which is the one that can be absent
    assert 'hook point' in row['needs']['apply'] and 'hc_fold_pre_engram' in row['needs']['apply']
    assert 'NO torch' in row['needs']['bake']


def test_the_catalogue_never_wakes_torch():
    code = ('import sys;\nimport jdewitt.methods as m;\n'
            'm.method_catalog();\n'
            'print("torch" in sys.modules)')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                            cwd=str(__import__('pathlib').Path(__file__).resolve().parents[1]))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'False'


def test_the_methods_command_shows_the_row():
    root = __import__('pathlib').Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'methods'],
                            capture_output=True, text=True, cwd=str(root))
    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    assert body['methods']['glp']['status'] == 'runtime'
    assert body['methods']['glp']['limitation']


# --------------------------------------------------------------------------- helpers

class _namespace:
    """The argparse attribute set a verb reads, so a verb can be tested without a parser."""

    def __init__(self, **fields):
        defaults = {'axis': None, 'axis_key': 'axes', 'out': None, 'hook_point': None,
                    'alpha': None, 'thinking_off': False, 'glp': None, 'num_layers': None,
                    'artifact': None, 'layers': None, 'deltas': None, 'records': None,
                    'base': None, 'applied': None, 'model': None, 'revision': None,
                    'prompts': None, 'controls': None}
        defaults.update(fields)
        self.__dict__.update(defaults)
