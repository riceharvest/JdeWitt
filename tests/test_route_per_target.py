# SPDX-License-Identifier: AGPL-3.0-or-later
"""`route`'s per-target mode: the survey names entries against the artifact, the
settings keep the mode, and the plan/gate recompute the SAME edit.

The route is a stepped resumable state machine, so the failure this file guards
against is a route that plans a per-target edit and then gates the per-layer one
(or vice versa) because a later step forgot the flag. ``per_target`` is a
``store_true`` in the argparse surface and a sticky setting in the state. These
tests drive the pure parts (survey, settings, ``_ns``) without a serve.
"""
import numpy as np
import torch

from jdewitt import route


def _artifact(tmp_path, *, hidden=4, layers=(1, 2)):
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


def _per_target_axis(tmp_path, by_target):
    path = tmp_path / 'axis.pt'
    torch.save({'axes': torch.zeros(3, 4), 'axes_by_target': by_target}, path)
    return path


def test_survey_of_a_per_target_axis_names_entries_against_the_artifact(tmp_path):
    gguf = _artifact(tmp_path)
    by_target = {f'model.layers.{layer}.self_attn.o_proj.weight': torch.tensor([1.0, 0, 0, 0])
                 for layer in (1, 2)}
    axis = _per_target_axis(tmp_path, by_target)
    survey = route._axes_survey(axis, {'hidden': 4, 'path': str(gguf)}, 'axes_by_target',
                                per_target=True)
    assert survey['ready'] is True
    assert survey['entries'] == 2
    assert survey['artifact_ready'] is True
    assert survey['mapping']['model.layers.1.self_attn.o_proj.weight'] == 'blk.1.attn_output.weight'


def test_survey_refuses_a_per_target_dict_the_artifact_cannot_name(tmp_path):
    gguf = _artifact(tmp_path)
    by_target = {'model.layers.1.mlp.gate_up_proj.weight': torch.tensor([1.0, 0, 0, 0])}
    axis = _per_target_axis(tmp_path, by_target)
    survey = route._axes_survey(axis, {'hidden': 4, 'path': str(gguf)}, 'axes_by_target',
                                per_target=True)
    assert survey['ready'] is True and survey['artifact_ready'] is False
    assert 'gate_up_proj' in survey['discovery']['unresolved'] or \
        survey['discovery']['unmatched'] == ['model.layers.1.mlp.gate_up_proj.weight']


def test_survey_without_the_artifact_does_not_claim_a_mapping(tmp_path):
    by_target = {'model.layers.1.self_attn.o_proj.weight': torch.tensor([1.0, 0, 0, 0])}
    axis = _per_target_axis(tmp_path, by_target)
    survey = route._axes_survey(axis, {'hidden': 4}, 'axes_by_target', per_target=True)
    assert survey['ready'] is True
    assert 'note' in survey['discovery'] and 'artifact was not given' in survey['discovery']['note']


def test_survey_of_a_per_layer_axis_is_unchanged(tmp_path):
    gguf = _artifact(tmp_path)
    axis = tmp_path / 'layer.pt'
    torch.save({'axes': torch.ones(3, 4)}, axis)
    survey = route._axes_survey(axis, {'hidden': 4, 'path': str(gguf)}, 'axes')
    assert survey['ready'] is True
    assert survey['shape'] == [3, 4]
    assert 'per_target' not in survey or survey['per_target'] is False


def test_per_target_is_a_sticky_setting_across_route_steps():
    """Setting it once must survive a later step that does not pass the flag."""
    from types import SimpleNamespace

    state = {'settings': {'per_target': True}}
    # a later step whose args do NOT carry --per-target keeps the mode
    later = SimpleNamespace(per_target=False, scale=None, edit_type=None, min_cos=None,
                            repair=None, layers=None, axis_space=None, keep=None,
                            probe_tensors=None, shape=None, rank=None, strength=None,
                            strength_scale=None, axes_key=None)
    assert route._settings(later, state)['per_target'] is True
    # and a fresh route defaults it off
    fresh = route._settings(later, None)
    assert fresh['per_target'] is False


def test_ns_carries_per_target_into_the_edit_planner(tmp_path):
    from types import SimpleNamespace

    gguf = _artifact(tmp_path)
    args = SimpleNamespace(scale=None, edit_type=None, min_cos=None, repair=None, layers=None,
                           axis_space=None, keep=None, probe_tensors=None, shape=None, rank=None,
                           strength=None, strength_scale=None, axes_key=None, per_target=True)
    settings = route._settings(args, None)
    ns = route._ns(args, {'axes': str(tmp_path / 'a.pt')}, settings, gguf)
    assert ns.per_target is True


def test_survey_option_command_carries_per_target(tmp_path):
    """The plan command a survey emits for a per-target route names the mode."""
    from types import SimpleNamespace

    gguf = _artifact(tmp_path)
    axis = _per_target_axis(
        tmp_path, {f'model.layers.{layer}.self_attn.o_proj.weight': torch.tensor([1.0, 0, 0, 0])
                   for layer in (1, 2)})
    args = SimpleNamespace(
        gguf=gguf, workdir=tmp_path / 'route', step='survey', records=None, axes=axis,
        bank=None, entry=None, delta_gguf=None, out=None, in_place=False, shape=None, rank=None,
        scale=None, axis_space=None, layers=None, edit_type=None, min_cos=None, repair=None,
        keep=None, probe_tensors=None, axes_key='axes_by_target', per_target=True)
    report = route.route_command(args)
    plan_options = [row for row in report['decision']['options'] if row['id'] == 'plan']
    assert plan_options, report['decision']
    assert '--per-target' in plan_options[0]['command']
    assert report['evidence']['inputs']['axes']['entries'] == 2
