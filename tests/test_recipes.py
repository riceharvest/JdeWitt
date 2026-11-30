# SPDX-License-Identifier: AGPL-3.0-or-later
"""Editable YAML plans: round-trip, footprint resolution, composition, budgets.

The recipe layer is the reviewable half of an edit: a plan names the architecture,
surface, method, rank, layers, base strength and per-kind weights, and resolves to
the exact tensors it would touch — without a model, a fit or a GPU. This file pins
the four contracts that make that trustworthy:

  * a plan round-trips through YAML unchanged and validates against the registry;
  * the footprint it resolves to is the artifact's real tensors, with the layer
    strength the editor would compute (taper and per-layer override included);
  * stacking two plans sums per-tensor strength and refuses when the operators
    disagree (target/method/rank/row-normalization) or the layouts differ;
  * a declared KL/perplexity budget refuses a stack whose *supplied* measurement
    crosses it, and is reported unmeasured when nothing was supplied.

The loop fixture is the real artifact under test: `loopfixture` is not a
registered layout, so these tests also prove a plan can resolve against an
artifact's own tensor table when the registry does not know it.
"""
import json
from pathlib import Path

import pytest

from jdewitt import recipes
from jdewitt.errors import RecipeRefused

ROOT = Path(__file__).resolve().parents[1]
LOOP_GGUF = ROOT / 'verification' / 'space' / 'fixtures' / 'loop' / 'repos' \
    / 'jdewitt__loop-fixture' / 'model-Q4_K_M.gguf'
pytestmark = pytest.mark.skipif(not LOOP_GGUF.is_file(), reason='loop fixture not present')


@pytest.fixture(scope='module')
def surface():
    return recipes.artifact_surface(LOOP_GGUF)


def _plan(surface, **overrides):
    options = dict(target='writeback', method='directional', rank=1, strength=1.5,
                   layers={'first': 0, 'last': 1}, per_kind={'attn': 1.0, 'mlp': 0.5},
                   artifact=surface, name=overrides.pop('name', 'plan'))
    options.update(overrides)
    return recipes.new_plan('loopfixture', **options)


# ------------------------------------------------------------------ round-trip

def test_plan_round_trips_through_yaml_unchanged(tmp_path, surface):
    plan = _plan(surface)
    path = tmp_path / 'plan.yaml'
    body = recipes.dump_plan(plan, path)
    assert body == path.read_text()
    loaded = recipes.load_plan(path, gguf=LOOP_GGUF)
    for key in recipes.PLAN_KEYS:
        if key in plan:
            assert loaded[key] == plan[key], key


def test_plan_has_no_model_bytes_and_only_declared_fields(tmp_path, surface):
    plan = _plan(surface)
    path = tmp_path / 'plan.yaml'
    recipes.dump_plan(plan, path)
    import yaml
    document = yaml.safe_load(path.read_text())
    assert set(document) <= set(recipes.PLAN_KEYS)
    assert 'basis' not in document and 'directions' not in document


def test_load_refuses_an_unknown_field_by_name(tmp_path, surface):
    path = tmp_path / 'plan.yaml'
    recipes.dump_plan(_plan(surface), path)
    path.write_text(path.read_text() + 'mystery: 1\n')
    with pytest.raises(RecipeRefused, match='unknown field'):
        recipes.load_plan(path)


@pytest.mark.parametrize('field,value,needle', [
    ('strength', 99., 'strength'),
    ('rank', 0, 'rank'),
    ('target', 'nowhere', 'target'),
    ('method', 'sft', 'method'),
    ('row_normalization', 'wild', 'row_normalization'),
])
def test_a_bad_scalar_field_is_named(field, value, needle, surface):
    with pytest.raises(RecipeRefused, match=needle):
        _plan(surface, **{field: value})


def test_per_kind_must_stay_inside_the_targets_kinds(surface):
    with pytest.raises(RecipeRefused, match='per_kind'):
        _plan(surface, per_kind={'attn': 1.0, 'attn_in': .5})   # writeback has no attn_in
    plan = recipes.new_plan('llama', target='full',
                            per_kind={'attn': 1.0, 'attn_in': .5, 'mlp': 1.0, 'mlp_in': .5})
    assert recipes.check_report(plan)['valid'] is True
    # the loop fixture carries no mlp_in tensor, so resolving a 'full' plan onto it
    # refuses rather than silently skipping that group.
    full = recipes.new_plan('loopfixture', target='full',
                            per_kind={'attn': 1.0, 'attn_in': .5, 'mlp': 1.0, 'mlp_in': .5},
                            artifact=surface)
    with pytest.raises(RecipeRefused, match='no mlp_in target'):
        recipes.resolve_footprint(full, LOOP_GGUF)


def test_an_unregistered_architecture_needs_the_artifact(surface):
    problems = recipes.plan_problems({'schema': recipes.SCHEMA, 'architecture': 'loopfixture',
                                      'target': 'writeback', 'method': 'directional', 'rank': 1,
                                      'strength': 1.0, 'per_kind': {'attn': 1.0}})
    assert any('not a registered layout' in problem for problem in problems)
    assert recipes.plan_problems({'schema': recipes.SCHEMA, 'architecture': 'loopfixture',
                                  'target': 'writeback', 'method': 'directional',
                                  'rank': 1, 'strength': 1.0,
                                  'per_kind': {'attn': 1.0}}, artifact=surface) == []


# ------------------------------------------------------------------ footprint

def test_footprint_resolves_to_the_artifacts_real_tensors(surface):
    report = recipes.plan_report(_plan(surface), LOOP_GGUF)
    names = [entry['tensor'] for entry in report['footprint']]
    assert names == ['blk.0.attn_output.weight', 'blk.0.ffn_down.weight',
                     'blk.1.attn_output.weight', 'blk.1.ffn_down.weight']
    assert report['resolved'] == 'artifact'
    assert report['footprint_parameters'] == 2 * (256 * 256 + 512 * 256)


def test_per_kind_weights_scale_each_kind_independently(surface):
    report = recipes.plan_report(_plan(surface, strength=2.0,
                                       per_kind={'attn': 1.5, 'mlp': .5}), LOOP_GGUF)
    by_kind = {entry['kind']: entry['strength'] for entry in report['footprint']
               if entry['layer'] == 0}
    assert by_kind == {'attn': 3.0, 'mlp': 1.0}


def test_per_layer_rows_match_the_editors_taper_formula(surface):
    plan = _plan(surface, target='writeback', per_kind={'attn': 1.0}, strength=1.0,
                 layers={'first': 0, 'last': 1},
                 taper={'center': .5, 'width': 1., 'floor': .5})
    rows = recipes.layer_strengths(plan, layer_count=2)
    # span = max(2-1,1) = 1; layer 0 distance .5 -> 1 - .5/1 * (1-.5) = .75;
    # layer 1 distance .5 -> same. Symmetric taper on two layers.
    assert [round(row['strength'], 6) for row in rows] == [.75, .75]


def test_per_layer_override_replaces_rather_than_multiplies(surface):
    plan = _plan(surface, per_kind={'attn': 1.0}, strength=2.0,
                 per_layer={0: 0.5}, layers={'first': 0, 'last': 1})
    rows = {row['layer']: row['strength'] for row in recipes.layer_strengths(plan, 2)}
    assert rows == {0: 0.5, 1: 2.0}


def test_a_symbolic_last_layer_needs_an_artifact_or_a_count(surface):
    plan = _plan(surface, layers={'first': 0, 'last': -1})
    with pytest.raises(RecipeRefused, match='symbolic'):
        recipes.layer_strengths(plan)
    rows = recipes.layer_strengths(plan, layer_count=2)
    assert {row['layer'] for row in rows} == {0, 1}


def test_a_layer_past_the_artifact_is_refused_not_clamped(surface):
    plan = dict(_plan(surface))
    plan['layers'] = {'first': 0, 'last': 5}
    with pytest.raises(RecipeRefused, match='LAYERS_UNRESOLVED'):
        recipes.validate_plan(plan, artifact=surface)
    with pytest.raises(RecipeRefused, match='LAYERS_UNRESOLVED'):
        recipes.resolve_footprint(plan, LOOP_GGUF)


def test_pattern_resolution_is_labelled_so_it_is_not_mistaken_for_artifact(surface):
    report = recipes.plan_report(_plan(surface))
    assert report['resolved'] == 'pattern'
    assert all(entry['shape'] is None for entry in report['footprint'])
    # a pattern footprint expands every candidate suffix, so the report says the
    # count is an upper bound instead of reading as a real tensor count.
    assert 'upper bound' in report['footprint_note']


def test_show_emits_one_row_per_layer_with_per_kind_strengths(surface):
    report = recipes.plan_report(_plan(surface), LOOP_GGUF)
    assert [row['layer'] for row in report['rows']] == [0, 1]
    assert report['rows'][0]['kinds'] == {'attn': 1.5, 'mlp': .75}
    assert report['per_kind_summary']['attn']['tensors'] == 2
    assert report['per_kind_summary']['mlp']['tensors'] == 2


def test_check_reports_valid_and_exit_shape(surface):
    body = recipes.check_report(_plan(surface), LOOP_GGUF)
    assert body['valid'] is True and body['problems'] == []
    assert body['footprint_count'] == 4
    assert body['registry']['layouts'] == 62


# ------------------------------------------------------------------ composition

def test_stack_sums_strength_on_overlapping_tensors(surface):
    a = _plan(surface, strength=1.5, per_kind={'attn': 1.0, 'mlp': .5}, name='a')
    b = _plan(surface, strength=1.0, per_kind={'attn': 1.0, 'mlp': 1.0}, name='b')
    stack = recipes.stack_plans([a, b], LOOP_GGUF)
    strengths = {entry['tensor']: entry['strength'] for entry in stack['footprint']}
    assert strengths['blk.0.attn_output.weight'] == 2.5   # 1.5 + 1.0
    assert strengths['blk.0.ffn_down.weight'] == 1.75      # .75 + 1.0
    assert stack['overlaps'] == 4
    assert stack['composed_from'][0]['name'] == 'a'


def test_stack_refuses_disagreeing_operators_and_names_the_overlap(surface):
    a = _plan(surface, name='a')
    b = _plan(surface, rank=2, name='b')
    with pytest.raises(RecipeRefused, match='NOT_COMPOSABLE') as error:
        recipes.stack_plans([a, b], LOOP_GGUF)
    assert 'blk.0.attn_output.weight' in str(error.value)


@pytest.mark.parametrize('field,value', [('method', 'svd'), ('row_normalization', 'full'),
                                         ('target', 'full')])
def test_stack_refuses_a_different_operator(field, value, surface):
    a = _plan(surface, name='a')
    if field == 'target':
        # a 'full' plan against a registry architecture, so it validates without an
        # artifact that happens to lack a read-side tensor.
        b = recipes.new_plan('llama', target='full', name='b')
        a = recipes.new_plan('llama', name='a')
    else:
        b = _plan(surface, name='b', **{field: value})
    with pytest.raises(RecipeRefused, match='NOT_COMPOSABLE'):
        recipes.stack_plans([a, b])


def test_stack_refuses_different_architectures():
    a = recipes.new_plan('llama', name='a')
    b = recipes.new_plan('qwen3', name='b')
    with pytest.raises(RecipeRefused, match='ARCHITECTURE_MISMATCH'):
        recipes.stack_plans([a, b])


def test_stack_refuses_when_the_sum_breaks_the_strength_bound(surface):
    hi = _plan(surface, strength=5.0, per_kind={'attn': 1.0, 'mlp': 1.0}, name='hi')
    with pytest.raises(RecipeRefused, match='STRENGTH_EXCEEDED'):
        recipes.stack_plans([hi, hi], LOOP_GGUF)


def test_budget_refuses_a_supplied_kl_that_crosses_it(surface):
    a = _plan(surface, name='a')
    a['budget'] = {'kl': .02}
    b = _plan(surface, name='b')
    with pytest.raises(RecipeRefused, match='BUDGET_EXCEEDED'):
        recipes.stack_plans([a, b], LOOP_GGUF, kl=.05)
    ok = recipes.stack_plans([a, b], LOOP_GGUF, kl=.01)
    assert ok['budget']['state'] == 'within'
    assert ok['budget']['declared'] == {'kl': .02}


def test_budget_is_unmeasured_when_nothing_was_supplied(surface):
    a = _plan(surface, name='a')
    a['budget'] = {'kl': .02, 'ppl': 12.5}
    stack = recipes.stack_plans([a, _plan(surface, name='b')], LOOP_GGUF)
    assert stack['budget']['state'] == 'unmeasured'
    assert stack['budget']['declared'] == {'kl': .02, 'ppl': 12.5}


def test_budget_partially_supplied_is_unverified_not_assumed(surface):
    a = _plan(surface, name='a')
    a['budget'] = {'kl': .02, 'ppl': 12.5}
    stack = recipes.stack_plans([a, _plan(surface, name='b')], LOOP_GGUF, kl=.001)
    assert stack['budget']['state'] == 'unverified'


def test_the_tightest_budget_wins_across_plans(surface):
    a, b = _plan(surface, name='a'), _plan(surface, name='b')
    a['budget'] = {'kl': .05}
    b['budget'] = {'kl': .01}
    stack = recipes.stack_plans([a, b], LOOP_GGUF)
    assert stack['budget']['declared'] == {'kl': .01}


def test_a_composed_plan_reproduces_the_stack_when_shown(tmp_path, surface):
    a = _plan(surface, strength=1.5, per_kind={'attn': 1.0, 'mlp': .5}, name='a')
    b = _plan(surface, strength=1.0, per_kind={'attn': 1.0, 'mlp': 1.0}, name='b')
    stack = recipes.stack_plans([a, b], LOOP_GGUF)
    document = recipes.stacked_plan_document(stack, name='composed')
    path = tmp_path / 'composed.yaml'
    recipes.dump_plan(document, path)
    loaded = recipes.load_plan(path, gguf=LOOP_GGUF)
    shown = recipes.plan_report(loaded, LOOP_GGUF)
    assert [(entry['tensor'], entry['strength']) for entry in shown['footprint']] == \
           [(entry['tensor'], entry['strength']) for entry in stack['footprint']]


def test_stack_of_one_is_the_plan_itself(surface):
    plan = _plan(surface)
    stack = recipes.stack_plans([plan], LOOP_GGUF)
    assert stack['overlaps'] == 0
    assert [(e['tensor'], e['strength']) for e in stack['footprint']] == \
           [(e['tensor'], e['strength']) for e in recipes.resolve_footprint(plan, LOOP_GGUF)['tensors']]


# ------------------------------------------------------------------ JSON safety

def test_every_report_is_json_serialisable(surface):
    plan = _plan(surface)
    for body in (recipes.check_report(plan, LOOP_GGUF), recipes.plan_report(plan, LOOP_GGUF),
                 recipes.stack_plans([plan, _plan(surface, name='b')], LOOP_GGUF)):
        json.dumps(body)   # raises if any numpy scalar leaked through


# --------------------------------------------------------------- CLI surface

BLOCKER = """import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes','safetensors'}:
   raise AssertionError('model runtime imported: ' + fullname)
sys.meta_path.insert(0, NoModels())
"""


def _invoke(*argv):
    import subprocess
    import sys
    return subprocess.run([sys.executable, '-c', BLOCKER + 'from jdewitt.cli import main\nmain()',
                           *map(str, argv)], cwd=ROOT, capture_output=True, text=True)


def test_plan_is_in_the_live_parser_with_four_forms():
    import argparse
    from jdewitt.cli import build_parser
    choices = next(action.choices for action in build_parser()._actions
                   if isinstance(action, argparse._SubParsersAction))
    assert 'plan' in choices
    forms = set(choices['plan']._subparsers._group_actions[0].choices)
    assert forms == {'write', 'check', 'show', 'stack'}


@pytest.mark.parametrize('form', ['write', 'check', 'show', 'stack'])
def test_every_plan_help_path_is_model_free(form):
    result = _invoke('plan', form, '--help')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
    assert 'model runtime imported' not in result.stderr


def test_plan_is_described_by_commands_and_schema_enforced():
    from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS
    assert EMIT_SCHEMAS['plan'] in SCHEMAS
    result = _invoke('commands')
    assert result.returncode == 0, result.stderr
    row = {entry['command']: entry for entry in json.loads(result.stdout)['commands']}['plan']
    assert row['schema_enforced'] is True
    # `plan` is a group: its manifest entry names the sub-dest, and each form's own
    # help carries that form's flags (the audit walks those paths separately).
    assert {argument['dest'] for argument in row['arguments']} == {'plan_command'}
    for form, flag in (('write', '--architecture'), ('stack', '--plan')):
        help_text = _invoke('plan', form, '--help').stdout
        assert flag in help_text, (form, flag)


def test_cli_write_then_check_round_trips_on_the_fixture(tmp_path):
    out = tmp_path / 'plan.yaml'
    result = _invoke('plan', 'write', '--architecture', 'loopfixture', '--gguf', LOOP_GGUF,
                     '--strength', '1.5', '--first', '0', '--last', '1',
                     '--per-kind', 'attn=1.0,mlp=0.5', '--out', out)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['valid'] is True
    assert out.is_file()
    again = _invoke('plan', 'write', '--architecture', 'loopfixture', '--gguf', LOOP_GGUF,
                    '--out', out)
    assert again.returncode == 1
    assert json.loads(again.stderr)['error']['code'] == 'FILE_EXISTS'
    checked = _invoke('plan', 'check', out, '--gguf', LOOP_GGUF)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)['footprint_count'] == 4


def test_cli_check_exits_one_and_names_the_field_on_a_broken_plan(tmp_path):
    path = tmp_path / 'bad.yaml'
    path.write_text('schema: jdewitt-plan-v1\narchitecture: llama\ntarget: writeback\n'
                    'method: directional\nrank: 0\nstrength: 1.0\nper_kind:\n  attn: 1.0\n')
    result = _invoke('plan', 'check', path)
    assert result.returncode == 1
    body = json.loads(result.stdout)
    assert body['valid'] is False
    assert any('rank' in problem for problem in body['problems'])


def test_cli_stack_refuses_a_budget_crossing_with_the_typed_code(tmp_path):
    import yaml
    a = tmp_path / 'a.yaml'
    b = tmp_path / 'b.yaml'
    document = recipes.dump_plan(_plan(recipes.artifact_surface(LOOP_GGUF), name='a'))
    a.write_text(document.replace('layers:', 'budget:\n  kl: 0.02\nlayers:'))
    b.write_text(recipes.dump_plan(_plan(recipes.artifact_surface(LOOP_GGUF), name='b')))
    result = _invoke('plan', 'stack', '--plan', a, '--plan', b, '--gguf', LOOP_GGUF, '--kl', '.5')
    assert result.returncode == 1
    envelope = json.loads(result.stderr)
    assert envelope['error']['code'] == 'BUDGET_EXCEEDED'
    assert envelope['error']['type'] == 'RecipeRefused'
    assert yaml  # the plan files are real YAML, parsed by the loader
