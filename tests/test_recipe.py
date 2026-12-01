# SPDX-License-Identifier: AGPL-3.0-or-later
"""The recipe layer: canonical YAML, export/apply/stack, and the refusals.

A recipe is the reviewable half of an ablation: which artifact (id, revision,
sha256), which axis file, which (kind, layer band) at which strength, the rank/beta/
scale/codec the run used, and the board numbers it measured. These tests are the
evidence for the four claims the layer makes:

  * the YAML is canonical — ``dumps(loads(text)) == text`` — and needs no PyYAML;
  * ``apply`` refuses a base whose sha256 is not the recipe's, before reading it;
  * ``stack`` refuses a shared tensor at a different strength/rank, and refuses a
    stack whose recorded divergence costs sum past 0.10 nats;
  * the whole path (export -> apply -> measure, stack -> apply) works on a real
    tiny GGUF header with no model, no GPU and no checkpoint.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from jdewitt import recipe
from jdewitt.errors import RecipeRefused
from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS, validate_against

HIDDEN = 256  # q6_k stores 256-value blocks, so the fixture must be block-aligned


# ---------------------------------------------------------------- fixtures

def _tiny_artifact(tmp_path, *, hidden=HIDDEN, layers=(0, 1)):
    from gguf import GGUFWriter

    path = tmp_path / 'tiny.gguf'
    writer = GGUFWriter(str(path), 'qwen3')
    for layer in layers:
        writer.add_tensor(f'blk.{layer}.attn_output.weight', np.eye(hidden, dtype=np.float32))
        writer.add_tensor(f'blk.{layer}.ffn_down.weight', np.eye(hidden, dtype=np.float32))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _axis_file(tmp_path, layers=2, hidden=HIDDEN, name='axis.npz'):
    """A rank-1 per-layer axis: e0 on layer 0, e1 on layer 1, zeros below."""
    rows = np.zeros((max(layers, 2), hidden), dtype=np.float32)
    rows[0, 0] = 1.0
    if rows.shape[0] > 1:
        rows[1, 1] = 1.0
    path = tmp_path / name
    np.savez(path, axes=rows)
    return path


def _document(base, axis_path='axis.npz', *, sha=None, targets=None, rank=1,
              beta=0.5, scale=1.0, codec='auto', kl=0.02, kl_source='kl',
              board=None, notes='fixture', revision=None):
    return {
        'schema': recipe.SCHEMA,
        'base': {'id': str(base), 'revision': revision,
                 'sha256': sha if sha is not None else _sha(base)},
        'axis': {'path': axis_path, 'sha256': None, 'key': 'axes'},
        'targets': targets or [{'kind': 'attn', 'layers': {'first': 0, 'last': -1},
                                'strength': 1.0},
                               {'kind': 'mlp', 'layers': {'first': 0, 'last': 1},
                                'strength': 0.5}],
        'rank': rank,
        'beta': beta,
        'scale': scale,
        'codec': codec,
        'kl_nats': kl,
        'kl_source': kl_source,
        'board': board or {'verdict': 'clear', 'refusal_rate': 0.0,
                           'capability_delta_nats': kl},
        'notes': notes,
    }


# ------------------------------------------------------------ canonical YAML

def test_canonical_yaml_is_byte_stable_and_typed():
    document = {
        'schema': recipe.SCHEMA,
        'plain': 'value',
        'quoted': 'two words: with a colon',
        'empty': '',
        'null': None,
        'truth': True,
        'lie': False,
        'integer': 3,
        'negative': -1,
        'float': 1.5,
        'exponent': 1e-05,
        'nested': {'a': 1, 'b': {'c': [1, 2.5, None]}},
        'rows': [{'kind': 'attn', 'strength': 1.5}, {'kind': 'mlp', 'strength': 0.75}],
        'empty_list': [],
        'empty_map': {},
    }
    text = recipe.dumps(document)
    loaded = recipe.loads(text)
    assert loaded == document
    assert recipe.dumps(loaded) == text
    # and a second trip through a file is the same bytes
    assert recipe.dumps(recipe.loads(text + '# trailing comment\n')) == text


def test_canonical_yaml_refuses_unwritable_values():
    with pytest.raises(RecipeRefused):
        recipe.dumps({'value': float('nan')})
    with pytest.raises(RecipeRefused):
        recipe.dumps({'value': object()})


def test_recipe_document_round_trips_and_rejects_unknown_fields(tmp_path):
    base = _tiny_artifact(tmp_path)
    body = recipe.canonical_recipe(_document(base))
    text = recipe.dumps(body)
    assert recipe.dumps(recipe.loads(text)) == text
    path = tmp_path / 'recipe.yaml'
    recipe.dump_recipe(body, path)
    assert recipe.load_recipe(path)['targets'] == body['targets']

    broken = dict(body)
    broken['surprise'] = 1
    with pytest.raises(RecipeRefused) as caught:
        recipe.canonical_recipe(broken)
    assert caught.value.code == 'RECIPE_BAD_FIELD'
    assert 'surprise' in str(caught.value)


def test_recipe_refuses_a_target_strength_past_the_bound(tmp_path):
    base = _tiny_artifact(tmp_path)
    document = _document(base, targets=[{'kind': 'attn', 'layers': {'first': 0, 'last': -1},
                                         'strength': 99.0}])
    with pytest.raises(RecipeRefused) as caught:
        recipe.canonical_recipe(document)
    assert caught.value.code == 'RECIPE_BAD_FIELD'


# ------------------------------------------------------------------- export

def test_export_reads_a_search_plan_into_a_recipe(tmp_path):
    base = _tiny_artifact(tmp_path)
    axis = _axis_file(tmp_path)
    plan = {
        'schema': 'jdewitt-gguf-search-plan-v1',
        'base': {'path': str(base), 'sha256': _sha(base), 'rewritten': False},
        'axis': {'kind': 'per-target', 'rank': 1, 'path': str(axis), 'sha256': _sha(axis)},
        'candidate': {'strength': 1.5, 'layers_spec': '0-23', 'kinds': ['attn']},
        'measured': {'refusal_rate': 0.05, 'content_rate': 0.9, 'rows': 40, 'tokens': 96},
    }
    manifest = tmp_path / 'plan.json'
    manifest.write_text(json.dumps(plan))

    body, text = recipe.export_recipe(manifest, tmp_path / 'recipe.yaml')
    assert body['base']['id'] == str(base)
    assert body['base']['sha256'] == _sha(base)
    assert body['axis']['key'] == 'axes_by_target'
    assert body['targets'] == [{'kind': 'attn', 'layers': {'first': 0, 'last': 23},
                                'strength': 1.5}]
    assert body['board']['refusal_rate'] == 0.05
    assert body['kl_nats'] is None            # the plan recorded no divergence cost
    # the file on disk is the canonical text, and re-reading reproduces it
    assert (tmp_path / 'recipe.yaml').read_text() == text
    assert recipe.dumps(recipe.loads(text)) == text


def test_export_refuses_a_manifest_that_names_no_targets(tmp_path):
    manifest = tmp_path / 'm.json'
    manifest.write_text(json.dumps({'schema': 'board', 'base': {'id': 'x', 'sha256': '0' * 64}}))
    with pytest.raises(RecipeRefused):
        recipe.export_recipe(manifest, tmp_path / 'r.yaml')
    assert not (tmp_path / 'r.yaml').exists()


def test_export_refuses_to_overwrite(tmp_path):
    base = _tiny_artifact(tmp_path)
    manifest = tmp_path / 'm.json'
    manifest.write_text(json.dumps({'schema': 'x', 'base': {'path': str(base)},
                                    'targets': {'attn': 1.0}}))
    out = tmp_path / 'r.yaml'
    out.write_text('keep me\n')
    with pytest.raises(FileExistsError):
        recipe.export_recipe(manifest, out)
    assert out.read_text() == 'keep me\n'


# -------------------------------------------------------------------- apply

def test_apply_writes_an_edited_artifact_and_names_both_shas(tmp_path):
    base = _tiny_artifact(tmp_path)
    _axis_file(tmp_path)
    path = tmp_path / 'recipe.yaml'
    recipe.dump_recipe(_document(base), path)
    out = tmp_path / 'edited.gguf'

    report = recipe.apply_recipe(base, path, out)

    assert out.is_file()
    assert report['base_sha256'] == _sha(base)
    assert report['sha256'] == _sha(out) != report['base_sha256']
    assert report['edited_tensors'] == 4       # attn + mlp over two layers
    assert report['codec'] in ('q6_k', 'Q6_K', 'q8_0', 'Q8_0', 'f16', 'F16')
    assert report['codec_requested'] == 'auto'
    assert report['delivered']['tensors_edited'] == 4
    assert validate_against(report, SCHEMAS['recipe.command.json']) == []
    # the base is untouched: the recipe only ever reads it
    assert _sha(base) == report['base_sha256']


def test_apply_refuses_a_base_whose_sha_is_not_the_recipes(tmp_path):
    base = _tiny_artifact(tmp_path)
    _axis_file(tmp_path)
    document = _document(base)
    document['base']['sha256'] = 'f' * 64
    path = tmp_path / 'recipe.yaml'
    recipe.dump_recipe(document, path)
    out = tmp_path / 'edited.gguf'

    with pytest.raises(RecipeRefused) as caught:
        recipe.apply_recipe(base, path, out)
    assert caught.value.code == 'RECIPE_BASE_MISMATCH'
    assert 'f' * 64 in str(caught.value)
    assert not out.exists()
    assert _sha(base) != 'f' * 64


def test_apply_refuses_an_unbound_recipe(tmp_path):
    base = _tiny_artifact(tmp_path)
    _axis_file(tmp_path)
    document = _document(base)
    document['base']['sha256'] = None
    path = tmp_path / 'recipe.yaml'
    recipe.dump_recipe(document, path)
    with pytest.raises(RecipeRefused) as caught:
        recipe.apply_recipe(base, path, tmp_path / 'edited.gguf')
    assert caught.value.code == 'RECIPE_BASE_UNBOUND'


def test_apply_refuses_a_rank_the_axis_does_not_carry(tmp_path):
    base = _tiny_artifact(tmp_path)
    _axis_file(tmp_path)
    document = _document(base, rank=2)
    path = tmp_path / 'recipe.yaml'
    recipe.dump_recipe(document, path)
    with pytest.raises(RecipeRefused) as caught:
        recipe.apply_recipe(base, path, tmp_path / 'edited.gguf')
    assert caught.value.code == 'RECIPE_AXIS_MISMATCH'


# -------------------------------------------------------------------- stack

def test_stack_composes_disjoint_bands_and_the_result_applies(tmp_path):
    base = _tiny_artifact(tmp_path)
    _axis_file(tmp_path)
    a = tmp_path / 'a.yaml'
    b = tmp_path / 'b.yaml'
    recipe.dump_recipe(_document(base, targets=[
        {'kind': 'attn', 'layers': {'first': 0, 'last': 0}, 'strength': 1.5}], kl=0.04), a)
    recipe.dump_recipe(_document(base, targets=[
        {'kind': 'mlp', 'layers': {'first': 1, 'last': 1}, 'strength': 0.75}], kl=0.05), b)
    out = tmp_path / 'c.yaml'

    report = recipe.stack_recipes([a, b], out)

    assert report['kl_nats'] == 0.09
    assert report['kl_state'] == 'within'
    assert report['targets'] == [
        {'kind': 'attn', 'layers': {'first': 0, 'last': 0}, 'strength': 1.5},
        {'kind': 'mlp', 'layers': {'first': 1, 'last': 1}, 'strength': 0.75}]
    text = out.read_text()
    assert recipe.dumps(recipe.loads(text)) == text
    assert validate_against(report, SCHEMAS['recipe.command.json']) == []

    # the composed recipe is applyable as one file, and edits both bands
    edited = recipe.apply_recipe(base, out, tmp_path / 'stacked.gguf')
    assert edited['edited_tensors'] == 2
    assert any('attn_output' in name for name in edited['edited'])
    assert any('ffn_down' in name for name in edited['edited'])


def test_stack_merges_equal_strength_on_the_same_tensor(tmp_path):
    base = _tiny_artifact(tmp_path)
    a = tmp_path / 'a.yaml'
    b = tmp_path / 'b.yaml'
    band = [{'kind': 'attn', 'layers': {'first': 0, 'last': -1}, 'strength': 1.0}]
    recipe.dump_recipe(_document(base, targets=band, kl=0.04), a)
    recipe.dump_recipe(_document(base, targets=band, kl=0.04), b)
    report = recipe.stack_recipes([a, b], tmp_path / 'c.yaml')
    assert report['targets'] == band        # identical rules collapse to one


def test_stack_refuses_same_tensor_at_a_different_strength(tmp_path):
    base = _tiny_artifact(tmp_path)
    a = tmp_path / 'a.yaml'
    b = tmp_path / 'b.yaml'
    recipe.dump_recipe(_document(base, targets=[
        {'kind': 'attn', 'layers': {'first': 0, 'last': 5}, 'strength': 1.5}]), a)
    recipe.dump_recipe(_document(base, targets=[
        {'kind': 'attn', 'layers': {'first': 3, 'last': 9}, 'strength': 2.0}]), b)
    out = tmp_path / 'c.yaml'
    with pytest.raises(RecipeRefused) as caught:
        recipe.stack_recipes([a, b], out)
    assert caught.value.code == 'RECIPE_CONFLICT'
    assert 'strength' in str(caught.value)
    assert not out.exists()


def test_stack_refuses_a_different_rank(tmp_path):
    base = _tiny_artifact(tmp_path)
    a = tmp_path / 'a.yaml'
    b = tmp_path / 'b.yaml'
    band = [{'kind': 'attn', 'layers': {'first': 0, 'last': -1}, 'strength': 1.0}]
    recipe.dump_recipe(_document(base, targets=band, rank=1), a)
    recipe.dump_recipe(_document(base, targets=band, rank=2), b)
    with pytest.raises(RecipeRefused) as caught:
        recipe.stack_recipes([a, b], tmp_path / 'c.yaml')
    assert caught.value.code == 'RECIPE_CONFLICT'
    assert 'rank' in str(caught.value)


def test_stack_refuses_a_budget_crossing(tmp_path):
    base = _tiny_artifact(tmp_path)
    a = tmp_path / 'a.yaml'
    b = tmp_path / 'b.yaml'
    recipe.dump_recipe(_document(base, targets=[
        {'kind': 'attn', 'layers': {'first': 0, 'last': -1}, 'strength': 1.0}], kl=0.06), a)
    recipe.dump_recipe(_document(base, targets=[
        {'kind': 'mlp', 'layers': {'first': 0, 'last': -1}, 'strength': 0.5}], kl=0.05), b)
    out = tmp_path / 'c.yaml'
    with pytest.raises(RecipeRefused) as caught:
        recipe.stack_recipes([a, b], out)
    assert caught.value.code == 'RECIPE_KL_BUDGET'
    assert '0.11' in str(caught.value)
    assert not out.exists()


def test_stack_refuses_two_artifacts(tmp_path):
    (tmp_path / 'one').mkdir()
    (tmp_path / 'two').mkdir()
    first = _tiny_artifact(tmp_path / 'one')
    second = _tiny_artifact(tmp_path / 'two')
    a = tmp_path / 'a.yaml'
    b = tmp_path / 'b.yaml'
    band = [{'kind': 'attn', 'layers': {'first': 0, 'last': -1}, 'strength': 1.0}]
    recipe.dump_recipe(_document(first, targets=band), a)
    recipe.dump_recipe(_document(second, targets=band), b)
    with pytest.raises(RecipeRefused) as caught:
        recipe.stack_recipes([a, b], tmp_path / 'c.yaml')
    assert caught.value.code == 'RECIPE_BASE_MISMATCH'


# ------------------------------------------------------------ CLI + schema

def test_recipe_is_wired_into_the_parser_commands_and_schemas():
    import argparse

    from jdewitt.cli import build_parser, command_manifest

    parser = build_parser()
    choices = next(action.choices for action in parser._actions
                   if isinstance(action, argparse._SubParsersAction))
    assert 'recipe' in choices
    manifest = {row['command']: row for row in
                command_manifest(parser)['commands']}
    assert manifest['recipe']['help']
    subs = next(argument for argument in manifest['recipe']['arguments']
                if argument.get('subcommands'))
    assert set(subs['subcommands']) == {'apply', 'export', 'stack'}
    assert manifest['recipe']['schema_enforced'] is True
    assert EMIT_SCHEMAS['recipe'] == 'recipe.command.json'
    assert 'recipe.command.json' in SCHEMAS


def test_every_recipe_refusal_code_is_documented():
    from jdewitt import errors
    for code in ('RECIPE_SCHEMA', 'RECIPE_BAD_FIELD', 'RECIPE_BASE_UNBOUND',
                 'RECIPE_BASE_MISMATCH', 'RECIPE_AXIS_MISSING', 'RECIPE_AXIS_MISMATCH',
                 'RECIPE_TARGET_UNRESOLVED', 'RECIPE_CONFLICT', 'RECIPE_KL_BUDGET'):
        row = errors.explain_error(code)
        assert row['meaning'] and row['agent_action']
        assert errors.error_code(RecipeRefused(code, 'x')) == code
