# SPDX-License-Identifier: AGPL-3.0-or-later
"""The runtime-backend boundary is satisfiable without torch, and enforced.

What this file proves, and why each proof is worth having:

* each of the four primitives has a stated input and output shape -- a fake
  in-memory backend is driven through all four and the shapes/dtypes are asserted,
  so the contract is executable rather than prose;
* ``apply_ephemeral_delta`` does not mutate the stored weights, on the normal exit
  path and on an exception inside the block -- the whole point of calling it
  ephemeral;
* a delta the contract does not allow (wrong dtype, wrong shape, an unknown name,
  a NaN, an empty map) is refused with ``BACKEND_CONTRACT`` before anything runs;
* an object missing a primitive is rejected at the boundary with
  ``BACKEND_INCOMPLETE`` and the missing names, and a primitive a backend does not
  implement raises the typed ``NotImplementedError`` with
  ``BACKEND_PRIMITIVE_UNSUPPORTED`` -- both map through ``errors.error_code``;
* the two shipped adapters are exercised honestly: the fit seam's discovery works
  with no torch import, and the GGUF adapter discovers, stages and commits a real
  artifact (the 1 MB two-layer fixture) while its ``collect_activations`` refuses.

No GPU, no model download, no torch tensor is created by this module's own fakes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from jdewitt import backend as boundary
from jdewitt.backend import (PRIMITIVES, EphemeralDelta, FitSeamBackend, GGUFBackend,
                             RuntimeBackend, TargetSpec, capabilities, require_backend,
                             validate_deltas)
from jdewitt.errors import (BackendPrimitiveUnsupported, BackendRefused, error_code,
                            explain_error)

FIXTURE = Path(__file__).resolve().parents[1] / 'verification/space/fixtures/fixture-2layer-f16.gguf'
HIDDEN = 4


def _weights():
    """Two layers x two kinds, [out, in], distinct values so a moved weight is visible."""
    out = {}
    for layer in (0, 1):
        for index, suffix in enumerate(('self_attn.o_proj.weight', 'mlp.down_proj.weight')):
            name = f'model.layers.{layer}.{suffix}'
            base = np.arange(HIDDEN * HIDDEN, dtype=np.float32).reshape(HIDDEN, HIDDEN)
            out[name] = base + np.float32(100 * layer + 10 * index)
    return out


class _FakeDelta(EphemeralDelta):
    """The fake's ephemeral state: a dict of active deltas, never a weight write."""

    def __init__(self, backend: FakeBackend, deltas):
        if backend.active is not None:
            raise BackendRefused('BACKEND_CONTRACT', 'already applied')
        self._backend = backend
        self._deltas = deltas
        self.backend_id = backend.backend_id

    def __enter__(self):
        self._backend.active = dict(self._deltas)
        return self

    def _revert(self):
        self._backend.active = None

    def effective_weight(self, name):
        weight = self._backend.weights[name].copy()
        if self._backend.active and name in self._backend.active:
            weight = weight + self._backend.active[name]
        return weight.astype(np.float32, copy=False)

    def logits(self, input_ids):
        ids = np.asarray(input_ids)
        if ids.ndim == 1:
            ids = ids[None, :]
        total = np.zeros((ids.shape[0], ids.shape[1], HIDDEN), dtype=np.float32)
        for spec in self._backend.discover_targets():
            effective = self.effective_weight(spec.name)
            # effective[:, row] is [out, seq] per batch row; stack -> [batch, out, seq]
            total += np.stack([effective[:, row] for row in ids], axis=0).transpose(0, 2, 1)
        return total


class FakeBackend:
    """A complete, torch-free backend: the contract's reference implementation."""

    backend_id = 'fake:memory'

    def __init__(self, weights=None):
        self.weights = {name: np.array(value, dtype=np.float32, copy=True)
                        for name, value in (weights or _weights()).items()}
        self.hidden = HIDDEN
        self.num_layers = 2
        self.active = None
        self.commits = []

    def discover_targets(self):
        specs = []
        for name, weight in self.weights.items():
            layer = int(name.split('.')[2])
            kind = 'attn_output' if 'o_proj' in name else 'ffn_down'
            specs.append(TargetSpec(name, layer, kind, tuple(weight.shape)))
        return sorted(specs, key=lambda spec: (spec.layer, spec.name))

    def collect_activations(self, prompts, positions, *, names=None):
        rows = [list(row) for row in prompts]
        cut = [int(position) for position in positions]
        wanted = [spec.name for spec in self.discover_targets()] if names is None else list(names)
        unknown = [name for name in wanted if name not in self.weights]
        if unknown:
            raise BackendRefused('BACKEND_CONTRACT', f'unknown names {unknown}')
        return {name: np.stack([np.stack([self.weights[name][:, row[position]]
                                          for position in cut])
                                for row in rows])
                for name in wanted}

    def apply_ephemeral_delta(self, deltas):
        specs = {spec.name: spec for spec in self.discover_targets()}
        return _FakeDelta(self, validate_deltas(deltas, specs))

    def commit_weights(self, deltas):
        specs = {spec.name: spec for spec in self.discover_targets()}
        validated = validate_deltas(deltas, specs)
        for name, delta in validated.items():
            self.weights[name] = (self.weights[name] + delta).astype(np.float32)
        report = {'backend_id': self.backend_id, 'tensors': sorted(validated)}
        self.commits.append(report)
        return report


# ---------- the four primitives, by shape ----------

def test_discover_targets_shape_and_order():
    backend = require_backend(FakeBackend())
    specs = backend.discover_targets()
    assert len(specs) == 4
    assert [spec.layer for spec in specs] == [0, 0, 1, 1]
    assert [(spec.layer, spec.name) for spec in specs] == sorted(
        (spec.layer, spec.name) for spec in specs)
    for spec in specs:
        assert isinstance(spec, TargetSpec)
        assert spec.shape == (HIDDEN, HIDDEN)      # [out_features, in_features]
        assert spec.kind in ('attn_output', 'ffn_down')
        assert spec.as_dict()['shape'] == [HIDDEN, HIDDEN]


def test_collect_activations_shape_dtype_and_values():
    backend = FakeBackend()
    prompts = [[0, 1, 2, 3, 0], [3, 3, 2, 1, 0]]
    positions = [0, 4]
    collected = backend.collect_activations(prompts, positions)
    assert set(collected) == {spec.name for spec in backend.discover_targets()}
    for name, block in collected.items():
        assert block.shape == (len(prompts), len(positions), HIDDEN)
        assert block.dtype == np.float32
        assert block.flags['C_CONTIGUOUS']
        for row_index, row in enumerate(prompts):
            for position_index, position in enumerate(positions):
                assert np.array_equal(block[row_index, position_index],
                                      backend.weights[name][:, row[position]])


def test_apply_is_ephemeral_and_does_not_touch_stored_weights():
    backend = FakeBackend()
    name = 'model.layers.0.mlp.down_proj.weight'
    before = backend.weights[name].copy()
    delta = np.full((HIDDEN, HIDDEN), 0.25, dtype=np.float32)
    with backend.apply_ephemeral_delta({name: delta}) as handle:
        assert isinstance(handle, EphemeralDelta)
        inside = handle.effective_weight(name)
        assert inside.shape == (HIDDEN, HIDDEN)
        assert inside.dtype == np.float32
        assert np.allclose(inside, before + delta)
        # the stored weight is untouched even while the delta is visible
        assert np.array_equal(backend.weights[name], before)
        assert handle.logits([[0, 1, 2]]).shape == (1, 3, HIDDEN)
    assert np.array_equal(backend.weights[name], before)
    assert np.array_equal(handle.effective_weight(name), before)


def test_apply_reverts_on_exception():
    backend = FakeBackend()
    name = 'model.layers.1.self_attn.o_proj.weight'
    before = backend.weights[name].copy()
    with pytest.raises(RuntimeError, match='boom'):
        with backend.apply_ephemeral_delta({name: np.ones((HIDDEN, HIDDEN), np.float32)}):
            raise RuntimeError('boom')
    assert backend.active is None
    assert np.array_equal(backend.weights[name], before)


def test_nested_apply_is_refused_not_composed():
    backend = FakeBackend()
    name = 'model.layers.0.self_attn.o_proj.weight'
    with backend.apply_ephemeral_delta({name: np.ones((HIDDEN, HIDDEN), np.float32)}):
        with pytest.raises(BackendRefused) as caught:
            backend.apply_ephemeral_delta({name: np.ones((HIDDEN, HIDDEN), np.float32)})
        assert caught.value.code == 'BACKEND_CONTRACT'


def test_commit_is_durable_and_reports_what_it_wrote():
    backend = FakeBackend()
    name = 'model.layers.0.mlp.down_proj.weight'
    before = backend.weights[name].copy()
    delta = np.eye(HIDDEN, dtype=np.float32)
    report = backend.commit_weights({name: delta})
    assert report['tensors'] == [name]
    assert np.allclose(backend.weights[name], before + delta)
    assert backend.commits == [report]


class _TensorLike:
    """Duck-types a torch tensor just enough to prove the boundary refuses it."""

    def detach(self):
        return self


def test_delta_must_be_numpy_not_a_runtime_tensor():
    backend = FakeBackend()
    backend = require_backend(backend)
    name = 'model.layers.0.mlp.down_proj.weight'
    with pytest.raises(BackendRefused) as caught:
        backend.apply_ephemeral_delta({name: _TensorLike()})
    assert caught.value.code == 'BACKEND_CONTRACT'
    assert 'detach().cpu().numpy()' in str(caught.value)


# ---------- contract refusals ----------

@pytest.mark.parametrize('deltas, needle', [
    ({}, 'empty'),
    ({'model.layers.0.mlp.down_proj.weight': np.zeros((HIDDEN, HIDDEN + 1), np.float32)}, 'shape'),
    ({'model.layers.0.mlp.down_proj.weight': np.zeros((HIDDEN, HIDDEN), np.float64)}, 'dtype'),
    ({'model.layers.0.mlp.down_proj.weight': np.full((HIDDEN, HIDDEN), np.nan, np.float32)}, 'nan/inf'),
    ({'model.layers.9.mlp.down_proj.weight': np.zeros((HIDDEN, HIDDEN), np.float32)}, 'not targets'),
])
def test_delta_contract_refusals(deltas, needle):
    backend = FakeBackend()
    specs = {spec.name: spec for spec in backend.discover_targets()}
    with pytest.raises(BackendRefused) as caught:
        validate_deltas(deltas, specs)
    assert caught.value.code == 'BACKEND_CONTRACT'
    assert error_code(caught.value) == 'BACKEND_CONTRACT'
    assert needle in str(caught.value).lower()
    if needle == 'not targets':
        assert caught.value.facts['unknown'] == ['model.layers.9.mlp.down_proj.weight']


def test_delta_is_copied_so_caller_mutation_cannot_move_a_weight():
    backend = FakeBackend()
    name = 'model.layers.0.mlp.down_proj.weight'
    delta = np.zeros((HIDDEN, HIDDEN), np.float32)
    with backend.apply_ephemeral_delta({name: delta}) as handle:
        delta += 5.0
        assert np.allclose(handle.effective_weight(name), backend.weights[name])


# ---------- the boundary gate ----------

def test_runtime_protocol_is_runtime_checkable():
    assert isinstance(FakeBackend(), RuntimeBackend)
    assert not isinstance(object(), RuntimeBackend)


@pytest.mark.parametrize('primitive', PRIMITIVES)
def test_missing_primitive_is_rejected_at_the_boundary(primitive):
    backend = FakeBackend()
    setattr(backend, primitive, None)     # shadows the method with a non-callable
    assert capabilities(backend)[primitive] is False
    with pytest.raises(BackendRefused) as caught:
        require_backend(backend)
    assert caught.value.code == 'BACKEND_INCOMPLETE'
    assert caught.value.facts['missing'] == [primitive]
    assert error_code(caught.value) == 'BACKEND_INCOMPLETE'
    assert explain_error('BACKEND_INCOMPLETE')['code'] == 'BACKEND_INCOMPLETE'


def test_missing_metadata_is_rejected_at_the_boundary():
    backend = FakeBackend()
    backend.hidden = None
    with pytest.raises(BackendRefused) as caught:
        require_backend(backend)
    assert caught.value.code == 'BACKEND_INCOMPLETE'
    assert caught.value.facts['missing'] == ['hidden']


def test_unsupported_primitive_is_a_typed_not_implemented_error():
    class _NoForward(FakeBackend):
        def collect_activations(self, prompts, positions, *, names=None):
            raise BackendPrimitiveUnsupported(
                'a file has no forward pass', primitive='collect_activations',
                backend_id=self.backend_id)

    with pytest.raises(NotImplementedError) as caught:
        _NoForward().collect_activations([[1, 2]], [0])
    assert isinstance(caught.value, BackendPrimitiveUnsupported)
    assert caught.value.code == 'BACKEND_PRIMITIVE_UNSUPPORTED'
    assert caught.value.primitive == 'collect_activations'
    assert error_code(caught.value) == 'BACKEND_PRIMITIVE_UNSUPPORTED'
    assert explain_error('BACKEND_PRIMITIVE_UNSUPPORTED')['code'] == 'BACKEND_PRIMITIVE_UNSUPPORTED'


# ---------- adapter 1: the fit seam ----------

class _Seam:
    """A TargetModel with numpy weights -- enough for discovery, no torch."""

    model_id = 'fake-seam'
    revision = None
    hidden = HIDDEN
    num_layers = 2
    dtype = 'float32'
    stack_prefix = 'model.layers.'

    def __init__(self):
        self._weights = {name: np.zeros((HIDDEN, HIDDEN), np.float32)
                         for name in _weights()}

    def has(self, name):
        return name in self._weights

    def weight(self, name):
        return self._weights[name]

    def names(self, layers, kinds):
        from jdewitt.rdo_per_target import KIND_SUFFIX

        found = []
        for layer in layers:
            for kind in kinds:
                name = f'model.layers.{layer}.{KIND_SUFFIX[kind]}'
                if self.has(name):
                    found.append(name)
        return sorted(found)


def test_fit_seam_adapter_discovers_without_torch():
    from jdewitt.rdo_per_target import TargetModel

    class _RealSeam(_Seam, TargetModel):
        pass

    adapter = require_backend(FitSeamBackend(_RealSeam()))
    specs = adapter.discover_targets()
    assert [spec.name for spec in specs] == sorted(_weights())
    assert {spec.kind for spec in specs} == {'attn_output', 'ffn_down'}
    assert all(spec.shape == (HIDDEN, HIDDEN) for spec in specs)
    assert adapter.backend_id == 'rdo-fit:fake-seam'


def test_fit_seam_commit_without_a_hook_is_the_typed_refusal():
    from jdewitt.rdo_per_target import TargetModel

    class _RealSeam(_Seam, TargetModel):
        pass

    adapter = FitSeamBackend(_RealSeam())
    deltas = {spec.name: np.zeros(spec.shape, np.float32)
              for spec in adapter.discover_targets()}
    with pytest.raises(BackendPrimitiveUnsupported) as caught:
        adapter.commit_weights(deltas)
    assert caught.value.primitive == 'commit_weights'
    assert error_code(caught.value) == 'BACKEND_PRIMITIVE_UNSUPPORTED'


def test_fit_seam_commit_delegates_to_a_wired_hook():
    from jdewitt.rdo_per_target import TargetModel

    class _RealSeam(_Seam, TargetModel):
        pass

    seen = {}

    def hook(deltas):
        seen.update(deltas)
        return {'written': sorted(deltas)}

    adapter = FitSeamBackend(_RealSeam(), commit=hook)
    name = adapter.discover_targets()[0].name
    report = adapter.commit_weights({name: np.zeros((HIDDEN, HIDDEN), np.float32)})
    assert report == {'written': [name]}
    assert list(seen) == [name]


def test_target_spec_refuses_a_non_positive_shape():
    with pytest.raises(ValueError):
        TargetSpec('x', 0, 'ffn_down', (0, HIDDEN))


# ---------- adapter 2: the GGUF artifact ----------

def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_gguf_backend_discovers_from_the_header_only():
    backend = GGUFBackend(FIXTURE)
    assert set(PRIMITIVES) <= set(capabilities(backend))
    specs = backend.discover_targets()
    assert backend.hidden == 256
    assert backend.num_layers == 2
    assert len(specs) == 4
    assert {spec.name for spec in specs} == {
        'blk.0.attn_output.weight', 'blk.0.ffn_down.weight',
        'blk.1.attn_output.weight', 'blk.1.ffn_down.weight'}
    by_name = {spec.name: spec for spec in specs}
    assert by_name['blk.0.attn_output.weight'].shape == (256, 256)
    assert by_name['blk.0.ffn_down.weight'].shape == (256, 512)   # [out, in], not GGUF [in, out]
    assert backend.unsupported_targets == ()


def test_gguf_backend_apply_is_a_staged_view_not_a_file_write():
    backend = GGUFBackend(FIXTURE)
    name = 'blk.0.ffn_down.weight'
    spec = {item.name: item for item in backend.discover_targets()}[name]
    source_digest = _sha256(FIXTURE)
    delta = np.zeros(spec.shape, np.float32)
    delta[1, 2] = 0.5
    handle = backend.apply_ephemeral_delta({name: delta})
    # outside the block the handle reports the stored weight, not the staged delta
    from jdewitt.ggufio import dequantize_tensor

    stored = dequantize_tensor(FIXTURE, name)
    assert np.array_equal(handle.effective_weight(name), stored)
    with handle:
        inside = handle.effective_weight(name)
        assert inside.shape == spec.shape
        assert inside.dtype == np.float32
    after = handle.effective_weight(name)
    assert np.isclose(inside[1, 2] - after[1, 2], 0.5, atol=1e-3)
    assert np.array_equal(after, stored)
    assert _sha256(FIXTURE) == source_digest


def test_gguf_backend_collect_is_refused_with_the_typed_error():
    backend = GGUFBackend(FIXTURE)
    with pytest.raises(BackendPrimitiveUnsupported) as caught:
        backend.collect_activations([[1, 2, 3]], [0])
    assert caught.value.primitive == 'collect_activations'
    assert error_code(caught.value) == 'BACKEND_PRIMITIVE_UNSUPPORTED'


def test_gguf_backend_commit_writes_a_new_artifact_and_leaves_the_source(tmp_path):
    backend = GGUFBackend(FIXTURE, out_path=tmp_path / 'edited.gguf')
    name = 'blk.0.ffn_down.weight'
    spec = {item.name: item for item in backend.discover_targets()}[name]
    source_digest = _sha256(FIXTURE)
    delta = np.zeros(spec.shape, np.float32)
    delta[0, 0] = 0.5
    report = backend.commit_weights({name: delta})
    assert report['tensors'] == [name]
    assert Path(report['output']).is_file()
    assert Path(report['output']) != FIXTURE
    assert _sha256(FIXTURE) == source_digest

    from jdewitt.ggufio import dequantize_tensor

    before = dequantize_tensor(FIXTURE, name)
    after = dequantize_tensor(report['output'], name)
    assert np.allclose(after[0, 0] - before[0, 0], 0.5, atol=1e-3)


def test_gguf_backend_refuses_committing_over_its_source():
    backend = GGUFBackend(FIXTURE, out_path=FIXTURE)
    name = 'blk.0.ffn_down.weight'
    spec = {item.name: item for item in backend.discover_targets()}[name]
    with pytest.raises(BackendRefused) as caught:
        backend.commit_weights({name: np.zeros(spec.shape, np.float32)})
    assert caught.value.code == 'BACKEND_CONTRACT'


def test_gguf_backend_refuses_a_missing_artifact(tmp_path):
    with pytest.raises(BackendRefused) as caught:
        GGUFBackend(tmp_path / 'absent.gguf')
    assert caught.value.code == 'BACKEND_CONTRACT'


def test_the_boundary_lists_the_four_primitives():
    assert PRIMITIVES == ('discover_targets', 'collect_activations',
                          'apply_ephemeral_delta', 'commit_weights')
    assert boundary.METADATA == ('backend_id', 'hidden', 'num_layers')
