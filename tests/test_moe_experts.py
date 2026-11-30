# SPDX-License-Identifier: AGPL-3.0-only
"""Per-expert (MoE) editing: the format, the naming, the write set and the refusal.

The end-to-end proof lives in `scripts/moe_check.py` and is far heavier than a
unit suite wants. These are the invariants that must not regress, each on a small
fixture built by the same `scripts.moe_fixture` the proof uses.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from gguf import GGUFReader

from jdewitt import moe
from jdewitt.ggufio import (
    _tensor_info, compare_edit, edit_tensors, preview_edit, project_tensors_inplace,
    revert_inplace,
)
from jdewitt.moe import MoeAxesRefused
from scripts.moe_fixture import EXPERTS, FFN, HIDDEN, build, build_axes

STACK = 'blk.0.ffn_down_exps.weight'          # [experts, out, in]
TRANSPOSED = 'blk.1.ffn_down_exps.weight'     # [out, experts, in]
EDITED = (1, 3)
COVERAGE = {str(layer): {'ffn_down': list(EDITED)} for layer in (0, 1)}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def artifact(tmp_path):
    path = tmp_path / 'fixture.gguf'
    build(str(path))
    return path


@pytest.fixture()
def axes_file(tmp_path):
    path = tmp_path / 'axes.json'
    build_axes(str(path), coverage=COVERAGE, experts=EDITED)
    return path


def test_expert_dim_is_named_from_the_registry_and_detected_when_transposed(artifact, axes_file):
    planned = moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(axes_file))
    rows = planned['summary']['expert_tensors']
    assert rows[STACK]['dim'] == 0 and rows[STACK]['dim_source'] == 'registry'
    assert rows[TRANSPOSED]['dim'] == 1 and rows[TRANSPOSED]['dim_source'] == 'detected'
    assert planned['summary']['artifact_expert_count'] == EXPERTS


def test_transposed_stack_naive_width_is_the_expert_count(artifact):
    shape = _tensor_info(GGUFReader(str(artifact)), TRANSPOSED)[9]
    # shape[-2] is what axis_width() would index on a 3-D shape; on a transposed
    # stack it is the expert count, not the output width.
    assert shape == (HIDDEN, EXPERTS, FFN)
    assert shape[-2] == EXPERTS
    assert moe.plane_shape(shape, 1)[:-1] == (HIDDEN,)


def test_axis_of_the_expert_count_width_is_refused(artifact, tmp_path):
    payload = {'schema': 'jdewitt-moe-axes-v1', 'space': 'output',
               'experts': {'0': {'ffn_down': {'1': [0.1] * EXPERTS}}}}
    path = tmp_path / 'wide.json'
    path.write_text(json.dumps(payload))
    with pytest.raises(MoeAxesRefused) as caught:
        moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(path))
    assert caught.value.code == 'MOE_AXIS_WIDTH'


def test_unknown_expert_is_refused(artifact, tmp_path):
    path = tmp_path / 'unknown.json'
    build_axes(str(path), coverage={'0': {'ffn_down': [9]}}, experts=(9,))
    with pytest.raises(MoeAxesRefused) as caught:
        moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(path))
    assert caught.value.code == 'MOE_AXIS_UNKNOWN_EXPERT'


def test_incomplete_coverage_is_refused_before_writing(artifact, tmp_path):
    path = tmp_path / 'incomplete.json'
    build_axes(str(path), coverage='all', experts=EDITED)
    before = sha256(artifact)
    with pytest.raises(MoeAxesRefused) as caught:
        moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(path))
    assert caught.value.code == 'MOE_AXIS_INCOMPLETE'
    assert sha256(artifact) == before


def test_declared_expert_count_must_match(artifact, tmp_path):
    path = tmp_path / 'count.json'
    build_axes(str(path), coverage=COVERAGE, experts=EDITED, expert_count=EXPERTS + 2)
    with pytest.raises(MoeAxesRefused) as caught:
        moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(path))
    assert caught.value.code == 'MOE_AXIS_COUNT'


def test_npz_axes_plan_identically_to_json(artifact, axes_file, tmp_path):
    npz = tmp_path / 'axes.npz'
    build_axes(str(npz), coverage=COVERAGE, experts=EDITED, format='npz')
    json_plan = moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(axes_file))
    npz_plan = moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(npz))
    assert sorted(json_plan['edits']) == sorted(npz_plan['edits'])
    for name in json_plan['edits']:
        assert json_plan['edits'][name].experts() == npz_plan['edits'][name].experts()
        assert json_plan['edits'][name].dim == npz_plan['edits'][name].dim


def test_edit_changes_named_experts_and_keeps_the_rest_byte_identical(artifact, axes_file):
    pristine = artifact.read_bytes()
    planned = moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(axes_file))
    report = project_tensors_inplace(str(artifact), planned['edits'],
                                     revert_path=str(artifact) + '.rev', min_cos=0.90)
    edited = artifact.read_bytes()
    assert len(edited) == len(pristine)
    assert report['delivered_cos']['floor_met'] is True
    for name, dim in ((STACK, 0), (TRANSPOSED, 1)):
        _t, _dt, bs, els, _n, _q, _dq, offset, n_bytes, shape = _tensor_info(
            GGUFReader(str(artifact)), name)
        left = np.frombuffer(pristine[offset:offset + n_bytes], dtype=np.uint8)
        right = np.frombuffer(edited[offset:offset + n_bytes], dtype=np.uint8)
        changed = np.any(left.reshape(-1, bs) != right.reshape(-1, bs), axis=-1)
        named = np.zeros(int(np.prod(shape)), dtype=bool)
        for expert in EDITED:
            named |= moe.row_mask(shape, dim, [expert])[0].repeat(int(shape[-1]))
        named_blocks = named.reshape(-1, els).all(axis=1)
        # every changed block is inside the named experts, so every untouched
        # expert's blocks are byte-identical
        assert not np.any(changed & ~named_blocks)
        assert changed.any()


def test_revert_is_byte_exact_and_names_the_experts(artifact, axes_file):
    before = sha256(artifact)
    planned = moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(axes_file))
    project_tensors_inplace(str(artifact), planned['edits'],
                            revert_path=str(artifact) + '.rev', min_cos=0.90)
    reverted = revert_inplace(str(artifact), str(artifact) + '.rev')
    assert reverted['byte_exact'] is True
    assert sha256(artifact) == before
    assert set(reverted['expert_edit']) == {STACK, TRANSPOSED}


def test_copy_writer_matches_the_in_place_bytes(artifact, axes_file, tmp_path):
    pristine = tmp_path / 'pristine.gguf'
    pristine.write_bytes(artifact.read_bytes())
    planned = moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(axes_file))
    project_tensors_inplace(str(artifact), planned['edits'],
                            revert_path=str(artifact) + '.rev', min_cos=0.90)
    copy_out = tmp_path / 'copy.gguf'
    edit_tensors(str(pristine), str(copy_out), projections=planned['edits'])
    edited = artifact.read_bytes()
    for name in (STACK, TRANSPOSED):
        _t, _dt, _bs, _els, _n, _q, _dq, offset, n_bytes, _shape = _tensor_info(
            GGUFReader(str(artifact)), name)
        assert copy_out.read_bytes()[offset:offset + n_bytes] == edited[offset:offset + n_bytes]


def test_preview_measures_only_the_expert_rows(artifact, axes_file):
    planned = moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(axes_file))
    reading = preview_edit(str(artifact), planned['edits'], names=[STACK], target_type='Q8_0')
    row = reading['tensors'][0]
    assert row['sample']['rule'] == 'expert-rows'
    assert row['sample']['experts'] == list(EDITED)
    assert row['cos'] > 0.9


def test_shared_tensor_is_not_marked_expert_scoped(artifact, axes_file, tmp_path):
    pristine = tmp_path / 'pristine.gguf'
    pristine.write_bytes(artifact.read_bytes())
    rng = np.random.default_rng(3)
    vector = rng.standard_normal(HIDDEN)
    vector = (vector / np.linalg.norm(vector)).astype(np.float32)
    edits = {'blk.0.attn_output.weight': (vector, 'output')}
    project_tensors_inplace(str(artifact), edits, revert_path=str(artifact) + '.rev', min_cos=0.9)
    reading = compare_edit(str(pristine), str(artifact), edits,
                           names=['blk.0.attn_output.weight'])
    row = reading['tensors'][0]
    assert not row.get('expert_scoped')
    assert row['cos'] >= 0.9


def test_rank_k_per_expert_edit_delivers(artifact, tmp_path):
    path = tmp_path / 'rank2.json'
    build_axes(str(path), coverage={'0': {'ffn_down': [1]}, '1': {'ffn_down': [1]}},
               experts=(1,), rank=2)
    planned = moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(path))
    assert planned['edits'][STACK].axes[1].shape == (2, HIDDEN)
    report = project_tensors_inplace(str(artifact), planned['edits'],
                                     revert_path=str(artifact) + '.rev', min_cos=0.9)
    assert report['delivered_cos']['min'] >= 0.9


def test_per_expert_2d_tensor_takes_the_ordinary_tuple_form(artifact, tmp_path):
    name = 'blk.2.ffn_down_exps.1.weight'
    path = tmp_path / 'per-expert.json'
    build_axes(str(path), coverage={'2': {'ffn_down': [1]}}, experts=(1,))
    payload = json.loads(path.read_text())
    rng = np.random.default_rng(11)
    vector = rng.standard_normal(HIDDEN)
    payload['experts'] = {'2': {'ffn_down': {
        '1': (vector / np.linalg.norm(vector)).round(6).tolist()}}}
    path.write_text(json.dumps(payload))
    planned = moe.plan_shared_and_expert(GGUFReader(str(artifact)), moe.load_axes(path))
    assert isinstance(planned['edits'][name], tuple)
    assert planned['edits'][name][1] == 'output'


def test_expert_dim_never_equals_the_plane_output_width_on_a_transposed_stack(artifact):
    """The whole reason the plane exists: shape[-2] of a transposed stack is not the width."""
    shapes = moe.logical_shape(GGUFReader(str(artifact)), TRANSPOSED)
    dim, _note = moe.expert_dim(shapes, 'ffn_down', EXPERTS, 'stack-transposed')
    assert dim == 1
    plane = moe.plane_shape(shapes, dim)
    assert plane == (HIDDEN, FFN)
    assert shapes[-2] == EXPERTS != plane[-2]
