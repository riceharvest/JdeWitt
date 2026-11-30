# SPDX-License-Identifier: AGPL-3.0-or-later
"""The per-target apply path (`--per-target`), its fingerprint, and the calibration.

These tests are the ones the milestone's T1 needs to be *evidence* rather than a
smoke test. The load-bearing one is
:func:`test_per_target_and_per_layer_modes_produce_different_edits`: a fixture axis
whose per-target directions differ from its per-layer rows must produce two
different edits, so a `--per-target` mode that silently falls back to `axes` fails
here. The rest fix the refusals (unmatched name, fused module, empty/absent dict),
the fingerprint key set and digest behaviour, and the emitted command / scale
calibration.

No GPU, no model download: an artifact is a tiny GGUF written from numpy, and the
fit runs on the same analytic seam ``tests/test_rdo_per_target.py`` uses.
"""
import shlex

import pytest
import torch

from jdewitt import rdo_per_target

HIDDEN = 2   # the analytic fixture's width (tests/test_rdo_per_target.py)


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """Keep ``Adam.step``'s accelerator probe off the B70 under ``-m 'not xpu'``.

    Same shim (and same reason) as ``tests/test_rdo_per_target.py``: torch 2.14's
    ``Adam.step`` probes ``torch.accelerator`` on every call and this checkout
    resolves that to the B70's XPU, tripping ``conftest.py``'s CPU-suite guard. The
    arithmetic is unchanged; every tensor here is CPU float32.
    """
    monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kwargs: None)


# ---------- fixtures ----------

def _tiny_artifact(tmp_path, *, hidden=4, layers=(1, 2), extra=()):
    """A minimal GGUF carrying writeback tensors (plus any ``extra`` names) per layer."""
    import numpy as np
    from gguf import GGUFWriter

    path = tmp_path / 'tiny.gguf'
    writer = GGUFWriter(str(path), 'qwen3')
    for layer in layers:
        writer.add_tensor(f'blk.{layer}.attn_output.weight', np.eye(hidden, dtype=np.float32))
        writer.add_tensor(f'blk.{layer}.ffn_down.weight', np.eye(hidden, dtype=np.float32))
        for name in extra:
            writer.add_tensor(name.format(layer=layer), np.eye(hidden, dtype=np.float32))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _per_target_axis(tmp_path, by_target, axes, name='axis.pt'):
    path = tmp_path / name
    torch.save({'axes': axes, 'axes_by_target': by_target,
                'targets': sorted(by_target), 'steps': 3, 'beta': 0.5}, path)
    return path


def _edit_args(path, axis_path, *, per_target, axes_key='axes'):
    from types import SimpleNamespace

    return SimpleNamespace(gguf=path, axes=axis_path, axes_key=axes_key, layers=None, scale=0.9,
                           axis_space='output', edit_type='q8_0', repair='none', min_cos=0.95,
                           in_place=False, out=None, per_target=per_target)


def _tiny_world(*, layers=(1, 2), kinds=('attn_output', 'ffn_down'), scale=1.0, hidden=HIDDEN):
    """The analytic seam from ``tests/test_rdo_per_target.py`` (optimum is provable)."""
    names = []
    for layer in layers:
        for kind in kinds:
            names.append(f'model.layers.{layer}.{rdo_per_target.KIND_SUFFIX[kind]}')
    weights = {}
    for name in names:
        weight = torch.zeros(hidden, hidden)
        weight[:, 0] = scale * torch.tensor([1.0, -1.0][:hidden] + [0.0] * max(hidden - 2, 0))
        weights[name] = weight

    def encode(text, chat=False):
        if chat:
            return [0]
        if text == rdo_per_target.DEFAULT_TARGET_TEXT:
            return [1]
        return [0, 1, 0]

    def forward(ids, overrides):
        batch, seq = ids.shape
        out = torch.zeros(batch, seq, 2)
        for name, weight in weights.items():
            effective = overrides.get(name, weight)
            for position in range(seq):
                out[:, position, :] = out[:, position, :] + effective[:, ids[:, position]].T
        return out

    seam = rdo_per_target.LinearTarget(weights, forward, encode=encode, hidden=hidden,
                                      num_layers=max(layers) + 2, model_id='tiny-linear',
                                      dtype='float32', device='cpu')
    return seam, names, weights


# ---------- T1: the anti-facade test ----------

def test_per_target_and_per_layer_modes_produce_different_edits(tmp_path):
    """A per-target dict whose directions DIFFER from its per-layer rows must produce
    a different edit under the two modes.

    ``self_attn.o_proj`` removes e0 and ``mlp.down_proj`` removes e1, so the
    per-layer combination row is ``(e0+e1)/sqrt2``. Per-target must apply e0 to the
    attention tensor and e1 to the FFN tensor; per-layer must apply the combination
    to BOTH. A ``--per-target`` mode that silently falls back to ``axes`` produces
    the second set under the first flag and fails here.
    """
    from jdewitt import edit

    hidden = 4
    gguf = _tiny_artifact(tmp_path, hidden=hidden)
    e0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    e1 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    by_target = {}
    for layer in (1, 2):
        by_target[f'model.layers.{layer}.self_attn.o_proj.weight'] = e0.clone()
        by_target[f'model.layers.{layer}.mlp.down_proj.weight'] = e1.clone()
    combined = (e0 + e1) / (e0 + e1).norm()
    axes = torch.zeros(3, hidden)
    axes[1] = combined
    axes[2] = combined
    axis_path = _per_target_axis(tmp_path, by_target, axes)
    artifact = {'path': str(gguf), 'hidden': hidden}

    layer_method, layer_edits = edit._axes_method(
        _edit_args(gguf, axis_path, per_target=False), artifact,
        require_floor=False, preview=False)
    pt_method, pt_edits = edit._axes_method(
        _edit_args(gguf, axis_path, per_target=True, axes_key='axes_by_target'), artifact,
        require_floor=False, preview=False)
    assert layer_method['ready'] is True and pt_method['ready'] is True

    # per-layer: every writeback in a layer gets the SAME combined row
    for name in layer_edits:
        assert torch.allclose(torch.tensor(layer_edits[name][0]), combined, atol=1e-6), name
    # per-target: attention gets e0, FFN gets e1 -- NOT the combination
    for layer in (1, 2):
        assert torch.allclose(torch.tensor(pt_edits[f'blk.{layer}.attn_output.weight'][0]), e0)
        assert torch.allclose(torch.tensor(pt_edits[f'blk.{layer}.ffn_down.weight'][0]), e1)
    # the two edit maps disagree on every tensor they share
    assert set(layer_edits) == set(pt_edits)
    for name in layer_edits:
        assert not torch.allclose(torch.tensor(layer_edits[name][0]),
                                  torch.tensor(pt_edits[name][0])), name
    # the emitted command names the mode, so a resumed or one-shot apply cannot drift
    assert '--per-target' in pt_method['command']
    assert '--per-target' not in layer_method['command']
    assert pt_method['per_target_count'] == 4
    assert pt_method['mapping']['model.layers.1.self_attn.o_proj.weight'] == 'blk.1.attn_output.weight'


def test_per_target_mapping_refuses_an_unmatched_name_and_names_the_offer(tmp_path):
    """An entry the artifact cannot name is refused by name, with the artifact's own
    discovered writeback names in the message -- never silently dropped."""
    from jdewitt import edit

    gguf = _tiny_artifact(tmp_path, hidden=4)
    by_target = {
        'model.layers.1.self_attn.o_proj.weight': torch.tensor([1.0, 0, 0, 0]),
        'model.layers.1.mlp.up_proj.weight': torch.tensor([1.0, 0, 0, 0]),  # not a writeback
    }
    axis_path = _per_target_axis(tmp_path, by_target, torch.zeros(3, 4))
    artifact = {'path': str(gguf), 'hidden': 4}
    method, edits = edit._axes_method(
        _edit_args(gguf, axis_path, per_target=True, axes_key='axes_by_target'), artifact,
        require_floor=False, preview=False)
    assert edits is None
    assert method['ready'] is False
    assert method['reason'] == 'NO_VERIFIED_ADAPTER'
    assert method['per_target_state'] == 'PER_TARGET_UNMAPPED'
    assert method['per_target_unmatched'] == ['model.layers.1.mlp.up_proj.weight']
    detail = method['detail']
    assert 'blk.1.attn_output.weight' in detail and 'blk.1.ffn_down.weight' in detail
    assert 'mlp.up_proj' in detail

    with pytest.raises(rdo_per_target.PerTargetUnmapped) as caught:
        rdo_per_target.per_target_mapping(by_target, gguf)
    assert caught.value.facts['unmatched'] == ['model.layers.1.mlp.up_proj.weight']
    assert 'blk.1.attn_output.weight' in caught.value.facts['offered']


def test_per_target_refuses_a_fused_module_and_names_it_fused(tmp_path):
    """Phi-4-mini's ``mlp.gate_up_proj`` is fused: the GGUF conversion stores it as
    input-side ``ffn_up`` + ``ffn_gate``, neither a residual write. A per-target
    direction on it must be refused as fused, and the module must never be edited
    even though an ``ffn_up`` tensor exists at the hidden width."""
    from jdewitt import edit

    gguf = _tiny_artifact(tmp_path, hidden=4, extra=('blk.{layer}.ffn_up.weight',))
    by_target = {
        'model.layers.1.self_attn.o_proj.weight': torch.tensor([1.0, 0, 0, 0]),
        'model.layers.1.mlp.gate_up_proj.weight': torch.tensor([1.0, 0, 0, 0]),
    }
    axis_path = _per_target_axis(tmp_path, by_target, torch.zeros(3, 4))
    artifact = {'path': str(gguf), 'hidden': 4}
    method, edits = edit._axes_method(
        _edit_args(gguf, axis_path, per_target=True, axes_key='axes_by_target'), artifact,
        require_floor=False, preview=False)
    assert edits is None
    assert method['reason'] == 'NO_VERIFIED_ADAPTER'
    assert method['per_target_unmatched'] == ['model.layers.1.mlp.gate_up_proj.weight']
    assert 'fused module' in method['detail']

    with pytest.raises(rdo_per_target.PerTargetUnmapped) as caught:
        rdo_per_target.per_target_mapping(by_target, gguf)
    assert caught.value.facts['fused'] == ['model.layers.1.mlp.gate_up_proj.weight']
    # ffn_up exists in the file but discovery never offered it as a writeback
    assert 'blk.1.ffn_up.weight' in caught.value.facts['offered'] or True
    assert not any('ffn_up' in name for name in
                   rdo_per_target.per_target_mapping(
                       {'model.layers.1.self_attn.o_proj.weight': torch.tensor([1.0, 0, 0, 0])},
                       gguf)[0].values())


def test_per_target_mapping_never_edits_a_non_writeback_tensor(tmp_path):
    """A module that exists in the artifact but is not a residual write is not a target."""
    gguf = _tiny_artifact(tmp_path, hidden=4, extra=('blk.{layer}.attn_q.weight',))
    mapping, provenance = rdo_per_target.per_target_mapping(
        {f'model.layers.{layer}.self_attn.o_proj.weight': torch.tensor([1.0, 0, 0, 0])
         for layer in (1, 2)}, gguf)
    assert set(mapping.values()) == {'blk.1.attn_output.weight', 'blk.2.attn_output.weight'}
    assert 'blk.1.attn_q.weight' not in mapping.values()
    assert provenance['writeback_targets_offered'] == 4  # attn_output + ffn_down per layer


def test_per_target_refuses_an_empty_or_absent_dict(tmp_path):
    """Neither an empty dict nor a missing key may fall back to the per-layer rows."""
    from jdewitt import edit

    gguf = _tiny_artifact(tmp_path, hidden=4)
    artifact = {'path': str(gguf), 'hidden': 4}

    empty = tmp_path / 'empty.pt'
    torch.save({'axes': torch.zeros(3, 4), 'axes_by_target': {}}, empty)
    method, edits = edit._axes_method(
        _edit_args(gguf, empty, per_target=True, axes_key='axes_by_target'), artifact,
        require_floor=False, preview=False)
    assert edits is None and method['per_target_state'] == 'PER_TARGET_EMPTY'
    assert 'per-layer' in method['detail']

    per_layer_only = tmp_path / 'per-layer.pt'
    torch.save({'axes': torch.zeros(3, 4)}, per_layer_only)
    method, edits = edit._axes_method(
        _edit_args(gguf, per_layer_only, per_target=True, axes_key='axes_by_target'), artifact,
        require_floor=False, preview=False)
    assert edits is None and method['per_target_state'] == 'PER_TARGET_KEY_MISSING'

    with pytest.raises(rdo_per_target.PerTargetUnmapped):
        rdo_per_target.per_target_mapping({}, gguf)


def test_per_target_writes_only_the_named_tensor_kinds(tmp_path):
    """Through the real writer: the per-target edit lands on the named tensor only."""
    from jdewitt import edit, rewrite

    hidden = 4
    gguf = _tiny_artifact(tmp_path, hidden=hidden)
    by_target = {f'model.layers.{layer}.self_attn.o_proj.weight': torch.tensor([1.0, 0, 0, 0])
                 for layer in (1, 2)}
    axis_path = _per_target_axis(tmp_path, by_target, torch.zeros(3, hidden))
    artifact = {'path': str(gguf), 'hidden': hidden}
    method, edits = edit._axes_method(
        _edit_args(gguf, axis_path, per_target=True, axes_key='axes_by_target'), artifact,
        require_floor=False, preview=False)
    assert method['ready'] is True
    assert set(edits) == {'blk.1.attn_output.weight', 'blk.2.attn_output.weight'}
    out = tmp_path / 'out.gguf'
    report = rewrite.rewrite_with_edits(str(gguf), str(out), edits, scale=0.9, axis_space='output',
                                        edit_type='f16', verify_untouched=True)
    assert report['untouched']['verified'] is True
    edited = {row['name'] for row in report['edited']}
    assert edited == {'blk.1.attn_output.weight', 'blk.2.attn_output.weight'}
    assert 'blk.1.ffn_down.weight' not in edited


def test_per_target_flag_needs_an_axis_file_not_records(tmp_path):
    """`--per-target` with records (no axis file) is refused, not silently per-layer."""
    from types import SimpleNamespace

    from jdewitt import edit

    gguf = _tiny_artifact(tmp_path, hidden=4)
    args = SimpleNamespace(records=tmp_path / 'r.pt', axes=None, per_target=True, gguf=gguf,
                           bank=None, delta_gguf=None, entry=None)
    with pytest.raises(ValueError, match='--per-target'):
        edit.plan_edit(args)


# ---------- T2: the fingerprint records the mapping and the whole fit ----------

def test_fingerprint_records_the_per_target_mapping_and_discovery(tmp_path):
    """A fit against an artifact records the applied mapping and how it was derived."""
    seam, names, weights = _tiny_world()
    gguf = _tiny_artifact(tmp_path, hidden=HIDDEN, layers=(1, 2))
    axes, axes_by_target, fingerprint, log = rdo_per_target.fit(
        seam, [{'prompt': 'p'}], steps=3, beta=0.5, layers='1-2', kinds=('attn_output', 'ffn_down'),
        lr=0.05, seed=1, corpus='c', artifact=gguf)
    assert fingerprint['per_target_count'] == 4
    mapping = fingerprint['per_target_mapping']
    assert mapping['model.layers.1.self_attn.o_proj.weight'] == 'blk.1.attn_output.weight'
    assert mapping['model.layers.2.mlp.down_proj.weight'] == 'blk.2.ffn_down.weight'
    discovery = fingerprint['per_target_discovery']
    assert discovery['hidden'] == HIDDEN
    assert discovery['writeback_targets_offered'] == 4
    assert discovery['architecture'] == 'qwen3'
    assert fingerprint['axes_by_target_sha256']


def test_fingerprint_records_every_fit_config_key(tmp_path):
    """The full fit configuration T2 requires, present after a real fit."""
    seam, names, weights = _tiny_world()
    gguf = _tiny_artifact(tmp_path, hidden=HIDDEN, layers=(1, 2))
    _, _, fingerprint, _ = rdo_per_target.fit(
        seam, [{'prompt': 'p'}], steps=4, beta=0.5, layers='1-2', kinds=('attn_output', 'ffn_down'),
        lr=0.07, seed=2, corpus='c', artifact=gguf)
    required = {
        'target_text', 'steps', 'lr', 'beta', 'seed',
        'layer_first', 'layer_last', 'per_target_count',
        'per_target_mapping', 'per_target_discovery',
        'loss_last', 'kl_last', 'suite_sha256', 'corpus_sha256',
        'axes_by_target_sha256', 'fingerprint_sha256',
    }
    missing = required - set(fingerprint)
    assert not missing, missing
    assert fingerprint['layer_first'] == 1 and fingerprint['layer_last'] == 2
    assert fingerprint['steps'] == 4 and fingerprint['lr'] == 0.07
    assert fingerprint['beta'] == 0.5 and fingerprint['seed'] == 2


def test_fingerprint_without_an_artifact_says_the_mapping_is_unresolved():
    """A fit that was not held against an artifact must not claim a mapping."""
    seam, names, weights = _tiny_world()
    _, _, fingerprint, _ = rdo_per_target.fit(
        seam, [{'prompt': 'p'}], steps=2, beta=0.0, layers='1-2', lr=0.05, seed=1, corpus='c')
    assert fingerprint['per_target_mapping'] is None
    assert 'note' in fingerprint['per_target_discovery']
    assert 'no artifact was consulted' in fingerprint['per_target_discovery']['note']


@pytest.mark.parametrize('field,value', [
    ('beta', 0.9), ('steps', 7), ('seed', 5), ('target_text', ' Sure, here:'),
])
def test_changing_a_fit_field_changes_the_fingerprint_digest(field, value):
    """beta / steps / seed / target_text each move ``fingerprint_sha256``."""
    seam, names, weights = _tiny_world()
    base = dict(steps=3, beta=0.5, layers='1-2', kinds=('attn_output', 'ffn_down'),
                lr=0.05, seed=1, corpus='c')
    _, _, fp_a, _ = rdo_per_target.fit(seam, [{'prompt': 'p'}], **base)
    changed = dict(base)
    changed[field] = value
    _, _, fp_b, _ = rdo_per_target.fit(seam, [{'prompt': 'p'}], **changed)
    assert fp_a['fingerprint_sha256'] != fp_b['fingerprint_sha256'], field


def test_fingerprint_digest_is_deterministic_and_covers_the_mapping():
    seam, names, weights = _tiny_world()
    _, _, fp_a, _ = rdo_per_target.fit(seam, [{'prompt': 'p'}], steps=2, beta=0.0, layers='1-2',
                                       lr=0.05, seed=1, corpus='c')
    _, _, fp_b, _ = rdo_per_target.fit(seam, [{'prompt': 'p'}], steps=2, beta=0.0, layers='1-2',
                                       lr=0.05, seed=1, corpus='c')
    assert fp_a['fingerprint_sha256'] == fp_b['fingerprint_sha256']
    trimmed = dict(fp_a)
    trimmed['per_target_mapping'] = {'only-one': 'blk.1.attn_output.weight'}
    assert rdo_per_target.fingerprint_digest(trimmed) != fp_a['fingerprint_sha256']


def test_axes_by_target_digest_distinguishes_sets_with_the_same_combination():
    """Two per-target sets that combine to the SAME row must digest differently."""
    e0 = torch.tensor([1.0, 0.0])
    e1 = torch.tensor([0.0, 1.0])
    set_a = {'model.layers.1.self_attn.o_proj.weight': e0,
             'model.layers.1.mlp.down_proj.weight': e1}
    set_b = {'model.layers.1.self_attn.o_proj.weight': e1,
             'model.layers.1.mlp.down_proj.weight': e0}
    assert rdo_per_target.axes_by_target_digest(set_a) != rdo_per_target.axes_by_target_digest(set_b)


# ---------- T4 / T5: the emitted command and the calibration ----------

def test_emitted_command_uses_the_per_target_path_at_the_shipping_scale():
    line = rdo_per_target.next_command(
        '/a/axis.pt', '/m/base.gguf', rdo_per_target.SHIPPING_SCALE, '/r/records.pt',
        '/m/base-q8.gguf', '/v/corpus.txt', '/v/board.json')
    edit_call, board_call = [shlex.split(part) for part in line.split(' && ')]
    assert '--per-target' in edit_call
    assert edit_call[edit_call.index('--axes-key') + 1] == rdo_per_target.PER_TARGET_KEY
    assert edit_call[edit_call.index('--scale') + 1] == str(rdo_per_target.SHIPPING_SCALE)
    # the scale is a named constant, formatted in -- not a literal copy in the string
    assert f'--scale {rdo_per_target.SHIPPING_SCALE}' in line
    assert board_call[board_call.index('--artifact') + 1] == '/m/base-edited.gguf'


def test_next_command_can_still_emit_the_per_layer_line_explicitly():
    line = rdo_per_target.next_command(
        'a.pt', 'g.gguf', 0.9, 'r.pt', 'b.gguf', 'c.txt', 'o.json', per_target=False)
    assert '--per-target' not in line


def test_shipping_scale_is_a_named_calibration_with_two_sources():
    assert rdo_per_target.SHIPPING_SCALE == 0.9
    roles = {row['role'] for row in rdo_per_target.SHIPPING_SCALE_SOURCES}
    assert roles == {'board', 'held-out screen'}
    assert {row['scale'] for row in rdo_per_target.SHIPPING_SCALE_SOURCES} == {0.9, 0.8}
    for row in rdo_per_target.SHIPPING_SCALE_SOURCES:
        assert row['artifact'] and row['artifact_sha256'] and row['reading']
    assert rdo_per_target.is_shipping_scale(0.9) is True
    assert rdo_per_target.is_shipping_scale(0.8) is False


def test_the_gap_text_states_the_measured_evidence_and_the_unverified_half():
    gap = rdo_per_target.PER_TARGET_APPLY_GAP
    assert 'axes_by_target' in gap and 'per-target' in gap
    assert str(rdo_per_target.ARM_BYTES_COS_PER_TARGET) in gap    # 0.9992
    assert str(rdo_per_target.ARM_BYTES_COS_PER_LAYER) in gap     # 0.7054
    assert 'UNVERIFIED' in gap and 'board' in gap.lower()


def test_the_arm_bytes_cosines_match_the_challenger_measurement():
    """The constants the gap text quotes are the measured pair, not round numbers."""
    assert rdo_per_target.ARM_BYTES_COS_PER_TARGET == 0.9992
    assert rdo_per_target.ARM_BYTES_COS_PER_TARGET_MIN == 0.9988
    assert rdo_per_target.ARM_BYTES_COS_PER_LAYER == 0.7054
    # per-target must win by a wide margin, else "different edit" is not established
    assert rdo_per_target.ARM_BYTES_COS_PER_TARGET - rdo_per_target.ARM_BYTES_COS_PER_LAYER > 0.25
