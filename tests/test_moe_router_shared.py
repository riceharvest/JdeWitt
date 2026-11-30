# SPDX-License-Identifier: AGPL-3.0-only
"""Router (``ffn_gate_inp``) and shared-expert (``*_shexp``) editing.

The end-to-end proof is `scripts/router_check.py`; these are the invariants that
must not regress, on the same synthetic fixture.
"""
from __future__ import annotations

import hashlib
import json
import struct
from argparse import Namespace

import numpy as np
import pytest
from gguf import GGUFReader, GGUFWriter

from jdewitt import moe
from jdewitt.ggufio import (
    REVERT_LOG_ENTRY, REVERT_LOG_EXPERT, REVERT_LOG_MAGIC, _tensor_info, dequantize_tensor,
    project_tensors_inplace, revert_inplace,
)
from jdewitt.moe import MoeAxesRefused
from scripts.moe_fixture import (
    EXPERTS, FFN, HIDDEN, SHEXP_FFN, _add_quantized, build, build_axes, synthetic_activations,
)

ROUTER = 'blk.0.ffn_gate_inp.weight'
SHARED = ('blk.0.ffn_down_shexp.weight', 'blk.1.ffn_gate_shexp.weight')
STACK = 'blk.0.ffn_down_exps.weight'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(seed, width):
    vector = np.random.default_rng(seed).standard_normal(width)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def tensor_spans(path):
    reader = GGUFReader(str(path))
    spans = {}
    for tensor in reader.tensors:
        info = _tensor_info(reader, tensor.name)
        spans[tensor.name] = (int(info[7]), int(info[7]) + int(info[8]))
    return spans


def changed_tensors(before, after, spans):
    diff = np.frombuffer(before, dtype=np.uint8) != np.frombuffer(after, dtype=np.uint8)
    return sorted(name for name, (a, b) in spans.items() if diff[a:b].any())


@pytest.fixture()
def artifact(tmp_path):
    path = tmp_path / 'fixture.gguf'
    build(str(path))
    return path


@pytest.fixture()
def entry(artifact):
    weight = dequantize_tensor(str(artifact), ROUTER)
    refusal, harmless = synthetic_activations(weight, seed=5)
    return moe.derive_router_axis(refusal, harmless, weight, top_k=2, target_shift=4.0)


SHARED_VECTORS = {0: {'ffn_down': unit(1, HIDDEN)}, 1: {'ffn_gate': unit(2, SHEXP_FFN)}}


def plan(path, axes_path):
    return moe.plan_shared_and_expert(GGUFReader(str(path)), moe.load_axes(axes_path))


def apply(path, planned):
    return project_tensors_inplace(str(path), planned['edits'], revert_path=str(path) + '.rev',
                                   min_cos=0.9)


def write_axes(tmp_path, entry, name='axes.json', **kwargs):
    path = tmp_path / name
    build_axes(str(path), expert_entries=False, **kwargs)
    return path


def test_derived_axis_follows_the_contrast(artifact, entry):
    weight = dequantize_tensor(str(artifact), ROUTER)
    _refusal, harmless = synthetic_activations(weight, seed=5)
    # orthogonal to the harmless mean: the harmless mean logit does not move
    assert abs(float(entry['direction'].astype(np.float64) @ harmless.astype(np.float64).mean(0))) < 1e-3
    bias = entry['bias']
    assert abs(float(np.linalg.norm(bias)) - 1) < 1e-4
    assert bias[0] < 0 and bias[2] < 0 and bias[1] > 0 and bias[3] > 0
    assert entry['provenance']['digest'] == moe.router_digest(
        entry['bias'], entry['direction'], entry['alpha'])


def test_router_edit_changes_only_the_router_and_reverts_exactly(artifact, entry, tmp_path):
    pristine = artifact.read_bytes()
    spans = tensor_spans(artifact)
    planned = plan(artifact, write_axes(tmp_path, entry, routers={0: entry}))
    assert set(planned['edits']) == {ROUTER}
    row = planned['summary']['router_tensors'][ROUTER]
    assert row['scope'] == 'router' and row['expert_scoped'] is False
    report = apply(artifact, planned)
    assert changed_tensors(pristine, artifact.read_bytes(), spans) == [ROUTER]
    assert report['tensors'][0]['scope'] == 'router'
    assert report['tensors'][0]['expert_scoped'] is False
    reverted = revert_inplace(str(artifact), str(artifact) + '.rev')
    assert reverted['byte_exact'] is True
    assert artifact.read_bytes() == pristine
    assert set(reverted['router_edit']) == {ROUTER} and 'expert_edit' not in reverted


def test_router_edit_is_rank_one_and_shifts_logits_as_the_algebra_says(artifact, entry, tmp_path):
    before = dequantize_tensor(str(artifact), ROUTER).astype(np.float64)
    refusal, _harmless = synthetic_activations(before, seed=99)
    apply(artifact, plan(artifact, write_axes(tmp_path, entry, routers={0: entry})))
    after = dequantize_tensor(str(artifact), ROUTER).astype(np.float64)
    sigma = np.linalg.svd(after - before, compute_uv=False)
    assert sigma[1] < 0.05 * sigma[0]
    mean = refusal.astype(np.float64).mean(axis=0)
    predicted = entry['alpha'] * entry['bias'] * float(entry['direction'] @ mean)
    assert np.max(np.abs((after - before) @ mean - predicted)) < 0.05 * np.max(np.abs(predicted))


def test_routing_moves_off_the_refusal_experts_on_held_out_tokens(artifact, entry, tmp_path):
    before = dequantize_tensor(str(artifact), ROUTER)
    held, _ = synthetic_activations(before, seed=99)

    def share(weight):
        logits = held.astype(np.float64) @ weight.astype(np.float64).T
        top = np.argpartition(-logits, 1, axis=1)[:, :2]
        return float(np.isin(top, (0, 2)).mean())

    apply(artifact, plan(artifact, write_axes(tmp_path, entry, routers={0: entry})))
    assert share(before) > 0.9
    assert share(dequantize_tensor(str(artifact), ROUTER)) < 0.1


def test_shared_edit_changes_only_shexp_tensors(artifact, tmp_path):
    pristine = artifact.read_bytes()
    spans = tensor_spans(artifact)
    planned = plan(artifact, write_axes(tmp_path, None, shared_experts=SHARED_VECTORS))
    assert set(planned['edits']) == set(SHARED)
    assert all(row['scope'] == 'shared-expert' and row['expert_scoped'] is False
               for row in planned['summary']['shared_expert_tensors'].values())
    report = apply(artifact, planned)
    assert changed_tensors(pristine, artifact.read_bytes(), spans) == sorted(SHARED)
    assert {row['scope'] for row in report['tensors']} == {'shared-expert'}
    assert not any('expert_edit' in row for row in report['tensors'])
    reverted = revert_inplace(str(artifact), str(artifact) + '.rev')
    assert reverted['byte_exact'] is True and artifact.read_bytes() == pristine
    assert set(reverted['shared_expert_edit']) == set(SHARED)


def test_per_kind_broadcast_never_reaches_a_shared_expert(artifact, tmp_path):
    path = tmp_path / 'broadcast.json'
    path.write_text(json.dumps({'schema': 'jdewitt-moe-axes-v1', 'space': 'output',
                                'axes': {'ffn_gate': unit(3, FFN).tolist()}}))
    assert sorted(plan(artifact, path)['edits']) == ['blk.0.ffn_gate_exps.weight']


def test_combined_patch_keeps_untouched_experts_and_reverts_exactly(artifact, entry, tmp_path):
    pristine = artifact.read_bytes()
    spans = tensor_spans(artifact)
    axes = tmp_path / 'combined.json'
    build_axes(str(axes), routers={0: entry}, shared_experts=SHARED_VECTORS,
               coverage={str(layer): {'ffn_down': [1, 3]} for layer in (0, 1)})
    report = apply(artifact, plan(artifact, axes))
    assert changed_tensors(pristine, artifact.read_bytes(), spans) == sorted(
        {ROUTER, STACK, 'blk.1.ffn_down_exps.weight', *SHARED})
    assert report['revert_expert_record'][STACK]['scope'] == 'expert'
    reverted = revert_inplace(str(artifact), str(artifact) + '.rev')
    assert reverted['byte_exact'] is True and artifact.read_bytes() == pristine
    assert set(reverted['expert_edit']) == {STACK, 'blk.1.ffn_down_exps.weight'}
    assert set(reverted['router_edit']) == {ROUTER}
    assert set(reverted['shared_expert_edit']) == set(SHARED)


def test_revert_log_frames_the_scoped_record_before_the_first_byte_entry(artifact, entry, tmp_path):
    axes = tmp_path / 'combined.json'
    build_axes(str(axes), routers={0: entry}, shared_experts=SHARED_VECTORS,
               expert_entries=False)
    apply(artifact, plan(artifact, axes))
    log = (tmp_path / 'fixture.gguf.rev').read_bytes()
    header = len(REVERT_LOG_MAGIC) + 32
    assert log[header:header + 4] == REVERT_LOG_EXPERT
    assert log.index(REVERT_LOG_ENTRY, header) > header
    (length,) = struct.unpack('<I', log[header + 4:header + 8])
    record = json.loads(log[header + 8:header + 8 + length])
    assert record[ROUTER]['scope'] == 'router'
    assert record[ROUTER]['provenance']['digest'] == entry['provenance']['digest']
    assert all(record[name]['scope'] == 'shared-expert' and record[name]['expert_scoped'] is False
               for name in SHARED)


def test_a_log_written_before_scopes_existed_reads_back_as_expert(artifact, tmp_path):
    axes = tmp_path / 'axes.json'
    build_axes(str(axes), coverage={str(layer): {'ffn_down': [1, 3]} for layer in (0, 1)})
    pristine = artifact.read_bytes()
    apply(artifact, plan(artifact, axes))
    sidecar = tmp_path / 'fixture.gguf.rev'
    log = sidecar.read_bytes()
    header = len(REVERT_LOG_MAGIC) + 32
    (length,) = struct.unpack('<I', log[header + 4:header + 8])
    record = json.loads(log[header + 8:header + 8 + length])
    for value in record.values():
        del value['scope']
    blob = json.dumps(record, sort_keys=True).encode()
    sidecar.write_bytes(log[:header + 4] + struct.pack('<I', len(blob)) + blob
                        + log[header + 8 + length:])
    reverted = revert_inplace(str(artifact), str(sidecar))
    assert reverted['byte_exact'] is True and artifact.read_bytes() == pristine
    assert set(reverted['expert_edit']) == {STACK, 'blk.1.ffn_down_exps.weight'}
    assert 'router_edit' not in reverted


def refused(tmp_path, artifact, code, **kwargs):
    before = sha256(artifact)
    path = tmp_path / f'{code}.json'
    build_axes(str(path), expert_entries=False, **kwargs)
    with pytest.raises(MoeAxesRefused) as caught:
        plan(artifact, path)
    assert caught.value.code == code
    assert sha256(artifact) == before


def entry_with(entry, **changes):
    copy = {key: (value.copy() if isinstance(value, np.ndarray) else value)
            for key, value in entry.items()}
    copy['provenance'] = dict(entry['provenance'])
    copy.update(changes)
    copy['provenance']['digest'] = moe.router_digest(copy['bias'], copy['direction'],
                                                     copy['alpha'])
    return copy


def test_router_for_a_layer_without_one_is_refused(artifact, entry, tmp_path):
    refused(tmp_path, artifact, 'MOE_ROUTER_UNKNOWN', routers={7: entry})


def test_router_widths_are_read_from_the_out_in_plane(artifact, entry, tmp_path):
    # bias must be experts (out) wide, direction hidden (in) wide, and swapping them fails
    refused(tmp_path, artifact, 'MOE_ROUTER_WIDTH',
            routers={0: entry_with(entry, bias=unit(4, HIDDEN))})
    refused(tmp_path, artifact, 'MOE_ROUTER_WIDTH',
            routers={0: entry_with(entry, direction=unit(5, FFN))})
    refused(tmp_path, artifact, 'MOE_ROUTER_WIDTH',
            routers={0: entry_with(entry, bias=entry['direction'], direction=entry['bias'])})


def test_router_without_or_with_stale_provenance_is_refused(artifact, entry, tmp_path):
    stale = entry_with(entry)
    stale['bias'] = stale['bias'] * np.float32(2.0)
    refused(tmp_path, artifact, 'MOE_ROUTER_PROVENANCE', routers={0: stale})
    bare = entry_with(entry)
    bare['provenance'] = {'method': 'hand-written'}
    refused(tmp_path, artifact, 'MOE_ROUTER_PROVENANCE', routers={0: bare})


def test_unknown_and_misshapen_shared_names_are_refused(artifact, tmp_path):
    refused(tmp_path, artifact, 'MOE_SHARED_UNKNOWN', shared_experts={9: SHARED_VECTORS[0]})
    refused(tmp_path, artifact, 'MOE_SHARED_UNKNOWN',
            shared_experts={2: {'ffn_gate_up': unit(6, SHEXP_FFN)}})
    refused(tmp_path, artifact, 'MOE_SHARED_UNKNOWN',
            shared_experts={0: {'ffn_bogus': unit(7, HIDDEN)}})
    refused(tmp_path, artifact, 'MOE_SHARED_WIDTH',
            shared_experts={1: {'ffn_gate': unit(8, HIDDEN)}})
    refused(tmp_path, artifact, 'MOE_SHARED_WIDTH',
            shared_experts={0: {'ffn_down': unit(9, FFN)}})
    refused(tmp_path, artifact, 'MOE_SHARED_UNSUPPORTED',
            shared_experts={0: {'ffn_gate_inp': unit(10, 1)}})


def test_v2_sections_in_a_v1_file_are_refused(entry, tmp_path):
    path = tmp_path / 'v1.json'
    build_axes(str(path), routers={0: entry}, expert_entries=False)
    payload = json.loads(path.read_text())
    payload['schema'] = 'jdewitt-moe-axes-v1'
    path.write_text(json.dumps(payload))
    with pytest.raises(MoeAxesRefused) as caught:
        moe.load_axes(path)
    assert caught.value.code == 'MOE_AXES_UNREADABLE'


def test_npz_container_plans_like_json(artifact, entry, tmp_path):
    json_path = write_axes(tmp_path, entry, routers={0: entry}, shared_experts=SHARED_VECTORS)
    npz_path = tmp_path / 'axes.npz'
    build_axes(str(npz_path), routers={0: entry}, shared_experts=SHARED_VECTORS, format='npz',
               expert_entries=False)
    left, right = plan(artifact, json_path), plan(artifact, npz_path)
    assert sorted(left['edits']) == sorted(right['edits'])
    assert np.array_equal(np.asarray(left['edits'][ROUTER]), np.asarray(right['edits'][ROUTER]))


def test_a_router_that_is_not_2d_is_refused(tmp_path, entry):
    path = tmp_path / 'odd.gguf'
    writer = GGUFWriter(str(path), 'moefix')
    writer.add_uint32('moefix.expert_count', EXPERTS)
    rng = np.random.default_rng(1)
    _add_quantized(writer, 'blk.0.ffn_gate_inp.weight',
                   rng.standard_normal((2, EXPERTS, HIDDEN)).astype(np.float32) * 0.05, 'Q8_0')
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    axes = write_axes(tmp_path, entry, routers={0: entry})
    with pytest.raises(MoeAxesRefused) as caught:
        plan(path, axes)
    assert caught.value.code == 'MOE_ROUTER_SHAPE'


def test_router_delta_is_a_plain_float32_delta_to_every_writer(entry):
    delta = moe.RouterDelta(entry['bias'], entry['direction'], entry['alpha'], layer=0,
                            tensor=ROUTER, provenance=entry['provenance'])
    plain = np.asarray(delta, dtype=np.float32)
    assert plain.shape == (EXPERTS, HIDDEN) and not isinstance(plain, moe.RouterDelta)
    assert delta.log_record()['rank'] == 1


def test_renormalize_with_a_router_edit_is_refused_at_plan_time(artifact, entry, tmp_path):
    from jdewitt import edit

    axes = write_axes(tmp_path, entry, routers={0: entry})
    args = Namespace(moe_axes=axes, gguf=artifact, layers=None, renormalize=True, repair='none')
    method, edits = edit._moe_method(args, {'path': str(artifact)}, preview=False)
    assert edits is None and method['reason'] == 'MOE_ROUTER_RENORM'
    args.renormalize = False
    args.repair = 'renorm'
    method, edits = edit._moe_method(args, {'path': str(artifact)}, preview=False)
    assert edits is None and method['reason'] == 'MOE_ROUTER_RENORM'
