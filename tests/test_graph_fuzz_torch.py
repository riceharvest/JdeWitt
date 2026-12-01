# SPDX-License-Identifier: AGPL-3.0-or-later
"""Randomized-graph fuzz harness for the backend protocol, attribution and null-space.

Named architectures are a small, curated set; a bug that only appears on an irregular
DAG is invisible to a test that builds Qwen2 over and over. This module generates 25
seeded ``torch.nn.Module`` graphs with:

* irregular skip connections (two optional residual adds at different depths),
* one shared linear block applied twice, so its parameter appears once in
  ``named_parameters`` but twice in the forward,
* a conditional branch selected by the input (``torch.where`` on a pooled scalar),
* mixed 2-D ``[N, hidden]`` and 3-D ``[N, seq, hidden]`` activations,
* float16 <-> float32 casts on one branch and on the pooled path,
* a declaration order that can be shuffled without changing the computation.

Five invariants are asserted over ``SEEDS``:

1. ``discover_targets`` lists every parameter tensor exactly once, with its own
   ``[out, in]`` shape, sorted by ``(layer, name)``.
2. ``apply_ephemeral_delta`` never moves a stored weight, is exactly reversible on
   normal exit, and restores bit-identically after an exception inside the block.
3. attribution's first-order site ranking is invariant to the order in which the
   modules are declared (a shuffled ``ModuleDict`` produces the same scores).
4. ``nullspace.protect_direction`` returns a unit direction with ``|d^T B| < 1e-8``
   and leaves the input unchanged when ``B`` is empty or rank 0.
5. ``commit_weights`` writes only the tensors named in the delta mapping; every
   other durable tensor stays byte-identical.

Each invariant also has a deliberately broken variant (duplicate discovery, an
in-place apply, a declaration-order-sensitive build, an unprojected direction, and
a commit that writes everything). Those tests assert the invariant checker *fails*,
so this suite cannot pass vacuously. Seeds are ``SEEDS = range(25)``; the planted
circuit suite uses ``20261130``.

Runtime is bounded by ``torch.set_num_threads(1)`` and toy widths (5-7); the whole
file runs in a few seconds on CPU. If ``torch`` is a stub (no ``torch.nn``), the
module skips at collection rather than failing.
"""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass

import numpy as np
import pytest

torch = pytest.importorskip('torch')
if not hasattr(torch, 'nn'):
    pytest.skip('torch is a stub without torch.nn; the graph fuzz needs a real install',
                allow_module_level=True)

import torch.nn.functional as F  # noqa: E402

from jdewitt import attribution, backend as boundary, nullspace  # noqa: E402
from jdewitt.errors import BackendPrimitiveUnsupported, BackendRefused  # noqa: E402
from jdewitt.layerprobe import weights_digest  # noqa: E402

SEEDS = tuple(range(25))
LINEARS = ('l0', 'l1', 'l2', 'l3', 'l4', 'l5', 'shared')
VOCAB = 8
TOKENS = ((0, 1, 2), (1, 2, 0), (3, 4, 5), (4, 5, 3))     # two harmful, two harmless rows
LABELS = (1, 1, 0, 0)


@pytest.fixture(autouse=True)
def _one_thread():
    """Keep every tiny matmul on one thread so the suite is fast and reproducible."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


# ------------------------------------------------------------------ the generator

@dataclass(frozen=True)
class GraphSpec:
    """One seeded graph's structure and weights; everything the builder needs."""

    seed: int
    hidden: int
    weights: dict[str, np.ndarray]
    readout: np.ndarray
    skip_input: bool
    skip_output: bool
    threshold: float
    half_branch: bool
    cast_pool: bool


def make_graph(seed: int) -> GraphSpec:
    """Build a small DAG spec from a fixed seed; only stdlib random picks the structure."""
    chooser = random.Random(seed * 7919 + 13)
    numbers = np.random.default_rng(1_000 + seed)
    hidden = chooser.choice([5, 6, 7])
    weights = {'embed': numbers.normal(0.0, 0.7, (VOCAB, hidden)).astype(np.float32)}
    for name in LINEARS:
        weights[name] = numbers.normal(0.0, 0.5, (hidden, hidden)).astype(np.float32)
    return GraphSpec(
        seed=seed,
        hidden=hidden,
        weights=weights,
        readout=numbers.normal(0.0, 0.4, (hidden, 2)).astype(np.float32),
        skip_input=chooser.random() < 0.5,
        skip_output=chooser.random() < 0.5,
        threshold=chooser.choice([-0.2, 0.0, 0.2]),
        half_branch=chooser.choice([False, True]),
        cast_pool=chooser.random() < 0.5,
    )


def declaration_order(seed: int) -> list[str]:
    """A deterministic shuffle of the module declaration order (not execution order)."""
    order = list(LINEARS)
    random.Random(seed + 0x5EED).shuffle(order)
    return order


class _Linear(torch.nn.Module):
    """A weight-only linear that can read a temporary additive delta when asked."""

    def __init__(self, weight: np.ndarray, full_name: str):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.from_numpy(weight))
        self.full_name = full_name
        self.active: dict[str, np.ndarray] | None = None

    def forward(self, x):
        weight = self.weight
        if self.active is not None and self.full_name in self.active:
            weight = weight.float() + torch.from_numpy(self.active[self.full_name])
        return F.linear(x, weight)


class GraphModel(torch.nn.Module):
    """One generated DAG: explicit topology, declaration order only controls registration."""

    def __init__(self, spec: GraphSpec, order=None, *, order_sensitive=False):
        super().__init__()
        self.spec = spec
        self.hidden = spec.hidden
        self.embed_weight = torch.nn.Parameter(torch.from_numpy(spec.weights['embed']))
        self.parts = torch.nn.ModuleDict()
        for position, short in enumerate(order or LINEARS):
            # A broken builder maps weights by declaration position instead of by name;
            # the correct builder is independent of the order it is handed.
            key = LINEARS[position] if order_sensitive else short
            self.parts[short] = _Linear(spec.weights[key], f'parts.{short}.weight')
        self.register_buffer('ids', torch.tensor(TOKENS, dtype=torch.long))
        self.register_buffer('readout', torch.from_numpy(spec.readout))
        self._active: dict[str, np.ndarray] | None = None

    def get_input_embeddings(self):
        class _Table(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight
        return _Table(self.embed_weight)

    def set_active(self, active):
        self._active = active
        for module in self.parts.values():
            module.active = active

    def _embed(self):
        weight = self.embed_weight
        if self._active is not None and 'embed_weight' in self._active:
            weight = weight.float() + torch.from_numpy(self._active['embed_weight'])
        return F.embedding(self.ids, weight)

    def forward(self):
        parts = self.parts
        x = self._embed()                               # [N, T, H]  (3-D)
        h = parts['l0'](x) + parts['l1'](x)
        if self.spec.skip_input:
            h = h + x                                   # irregular skip 1
        pooled = h.mean(dim=1)                          # [N, H]     (2-D)
        left = parts['l2'](pooled)
        right = parts['l3'](pooled)
        if self.spec.half_branch:
            right = right.half().float()                # float16 -> float32 cast
        mask = pooled[:, 0:1] > self.spec.threshold      # conditional branch by input
        joined = torch.where(mask, left, right) + parts['l4'](pooled)
        if self.spec.cast_pool:
            joined = joined.half().float()              # second cast on the pooled path
        h = h + joined.unsqueeze(1)                     # 2-D back into the 3-D stream
        h = parts['shared'](h)                          # shared block, first use
        h = parts['shared'](h + x)                      # shared block, second use
        h = h + parts['l5'](h)
        if self.spec.skip_output:
            h = h + x                                   # irregular skip 2
        return h[:, -1] @ self.readout                  # [N, 2] logits


def build_model(spec: GraphSpec, order=None, *, order_sensitive=False) -> GraphModel:
    """Build a model; ``_FORCE_SENSITIVE`` is the monkeypatch hook for the negative control."""
    model = GraphModel(spec, order, order_sensitive=order_sensitive or _FORCE_SENSITIVE)
    return model.eval()


_FORCE_SENSITIVE = False


# ------------------------------------------------------------------ the graph backend

class _GraphDelta(boundary.EphemeralDelta):
    """Ephemeral state is a dict of staged deltas; no stored weight is assigned."""

    def __init__(self, backend: GraphBackend, deltas):
        if backend._active is not None:
            raise BackendRefused('BACKEND_CONTRACT',
                                 f'{backend.backend_id} already has an ephemeral delta applied')
        self._backend = backend
        self._deltas = {name: np.array(value, dtype=np.float32, copy=True)
                        for name, value in deltas.items()}
        self._reverted = False
        self.backend_id = backend.backend_id

    def __enter__(self):
        self._backend._active = dict(self._deltas)
        self._backend.model.set_active(self._deltas)
        return self

    def _revert(self):
        if not self._reverted:
            self._backend._active = None
            self._backend.model.set_active(None)
            self._reverted = True

    def effective_weight(self, name: str) -> np.ndarray:
        base = self._backend._source[name].numpy()
        if self._backend._active is not None and name in self._backend._active:
            base = base + self._backend._active[name]
        return np.ascontiguousarray(base, dtype=np.float32)


class GraphBackend:
    """The four-primitive boundary over a generated DAG; every parameter is a target."""

    def __init__(self, model: GraphModel):
        self.model = model
        self.hidden = int(model.hidden)
        self.num_layers = len(LINEARS)
        self.backend_id = f'graph:{model.spec.seed}'
        self._source = {name: parameter.detach().float().cpu().clone()
                        for name, parameter in model.named_parameters()}
        self.durable = {name: tensor.clone() for name, tensor in self._source.items()}
        self._active = None

    def discover_targets(self) -> list[boundary.TargetSpec]:
        specs = []
        seen: set[int] = set()
        for layer, (name, parameter) in enumerate(sorted(self.model.named_parameters())):
            if id(parameter) in seen:
                raise AssertionError(f'{self.backend_id}: parameter {name} was discovered twice')
            seen.add(id(parameter))
            if parameter.dim() != 2:
                raise AssertionError(f'{self.backend_id}: {name} is {parameter.dim()}-D, not a 2-D target')
            specs.append(boundary.TargetSpec(name=name, layer=layer, kind='linear',
                                             shape=(int(parameter.shape[0]), int(parameter.shape[1]))))
        return sorted(specs, key=lambda spec: (spec.layer, spec.name))

    def collect_activations(self, prompts, positions, *, names=None):
        raise BackendPrimitiveUnsupported(
            'a generated DAG has no single residual stream to report one activation per '
            'parameter; discovery and the delta primitives are the honest surface here',
            primitive='collect_activations', backend_id=self.backend_id)

    def apply_ephemeral_delta(self, deltas):
        specs = {spec.name: spec for spec in self.discover_targets()}
        return _GraphDelta(self, boundary.validate_deltas(deltas, specs))

    def commit_weights(self, deltas) -> dict:
        specs = {spec.name: spec for spec in self.discover_targets()}
        validated = boundary.validate_deltas(deltas, specs)
        for name, delta in validated.items():
            self.durable[name] = (self.durable[name] + torch.from_numpy(delta)).contiguous()
        return {'backend_id': self.backend_id, 'tensors': sorted(validated)}


# ------------------------------------------------------------------ invariant checkers

def _parameters(model) -> dict[str, torch.nn.Parameter]:
    return dict(model.named_parameters())


def check_discovery(model, backend) -> None:
    """Invariant 1: every parameter tensor exactly once, with its own [out, in] shape."""
    parameters = _parameters(model)
    specs = backend.discover_targets()
    names = [spec.name for spec in specs]
    assert len(names) == len(set(names)), f'discover_targets repeated a name: {names}'
    assert len(specs) == len(parameters), (
        f'discover_targets returned {len(specs)} targets for {len(parameters)} parameters')
    assert set(names) == set(parameters), (
        f'discovery names do not match named_parameters: extra={sorted(set(names) - set(parameters))[:4]}, '
        f'missing={sorted(set(parameters) - set(names))[:4]}')
    for spec in specs:
        shape = tuple(int(size) for size in parameters[spec.name].shape)
        assert spec.shape == shape, f'{spec.name}: discovery {spec.shape} != parameter {shape}'
        assert len(spec.shape) == 2 and all(size > 0 for size in spec.shape)
    assert [(spec.layer, spec.name) for spec in specs] == sorted(
        (spec.layer, spec.name) for spec in specs), 'discovery is not sorted by (layer, name)'


def parameters_shape(model, name: str) -> tuple[int, ...]:
    return tuple(int(size) for size in _parameters(model)[name].shape)


def _delta_sample(model, rng) -> dict[str, np.ndarray]:
    """Two float32 deltas in the discovered basis, one from the head and one from the tail."""
    names = sorted(_parameters(model))
    chosen = [names[0], names[-1]]
    return {name: rng.normal(0.0, 0.05, parameters_shape(model, name)).astype(np.float32)
            for name in chosen}


def check_ephemeral(model, backend, rng) -> None:
    """Invariant 2: no stored write, exact restore on exit, exact restore after an error."""
    deltas = _delta_sample(model, rng)
    before = weights_digest(model)
    base = model().detach().clone()
    with backend.apply_ephemeral_delta(deltas) as handle:
        assert weights_digest(model) == before, 'an ephemeral apply moved a stored weight'
        for name, delta in deltas.items():
            expected = backend._source[name].numpy() + delta
            assert np.array_equal(handle.effective_weight(name), expected), (
                f'{name}: effective_weight is not stored + delta')
        assert not torch.equal(model(), base), 'the delta was not visible in the forward pass'
    assert backend._active is None
    assert weights_digest(model) == before, 'the stored weight was not restored'
    assert torch.equal(model(), base), 'the forward pass did not return to the base output'
    for name in deltas:
        assert np.array_equal(handle.effective_weight(name), backend._source[name].numpy()), (
            f'{name}: effective_weight still carries the delta after exit')

    # The exceptional exit must revert exactly like the normal one.
    with pytest.raises(RuntimeError, match='boom'):
        with backend.apply_ephemeral_delta(deltas):
            raise RuntimeError('boom')
    assert backend._active is None
    assert weights_digest(model) == before, 'a raised error left the weights moved'
    assert torch.equal(model(), base), 'a raised error left the forward pass edited'


def check_commit(model, backend, rng) -> None:
    """Invariant 5: the durable write touches only the named tensors."""
    deltas = _delta_sample(model, rng)
    before_model = weights_digest(model)
    before_store = {name: tensor.clone() for name, tensor in backend.durable.items()}
    report = backend.commit_weights(deltas)
    assert report['tensors'] == sorted(deltas), 'the report does not name exactly the written tensors'
    for name, tensor in backend.durable.items():
        if name in deltas:
            expected = before_store[name] + torch.from_numpy(deltas[name])
            assert torch.allclose(tensor, expected, atol=0.0, rtol=0.0), (
                f'{name}: named tensor was not written by exactly the delta')
        else:
            assert torch.equal(tensor, before_store[name]), (
                f'{name}: an unnamed tensor was changed by commit_weights')
    assert weights_digest(model) == before_model, 'commit_weights edited the live model'


def _site_scores(spec: GraphSpec, order=None, *, order_sensitive=False):
    model = build_model(spec, order, order_sensitive=order_sensitive)
    sites = {(index, short): model.parts[short] for index, short in enumerate(LINEARS)}
    positions = torch.zeros(len(LABELS), dtype=torch.long)

    def margin_fn(logits, _positions):
        return logits[:, 0] - logits[:, 1]

    result = attribution.first_order_pass(
        model=model, site_modules=sites, forward=model, labels=list(LABELS),
        margin_fn=margin_fn, positions=positions, torch=torch)
    names = {key: f'{key[0]}.{key[1]}' for key in sites}
    entries = attribution._site_entries(names, result['per_prompt'], list(LABELS),
                                        result['directions'])
    return ({entry['site']: float(entry['score']) for entry in entries},
            [entry['site'] for entry in entries], result)


def check_attribution_order(spec: GraphSpec, *, order_sensitive=False) -> None:
    """Invariant 3: shuffling module declaration order leaves every score and rank alone."""
    natural, natural_rank, natural_result = _site_scores(spec)
    shuffled_order = declaration_order(spec.seed)
    assert shuffled_order != list(LINEARS), 'this seed did not actually shuffle the declaration order'
    assert ([name for name, _ in build_model(spec).named_parameters()]
            != [name for name, _ in build_model(spec, shuffled_order).named_parameters()]), (
        'the shuffled ModuleDict did not change named_parameters order')
    shuffled, shuffled_rank, shuffled_result = _site_scores(
        spec, shuffled_order, order_sensitive=order_sensitive)
    assert max(abs(value) for value in natural.values()) > 1e-6, (
        'every first-order score is zero; this seed cannot test order invariance')
    for site, score in natural.items():
        assert abs(score - shuffled[site]) <= 1e-6, (
            f'{site}: declaration order changed the score {score} -> {shuffled[site]}')
    assert natural_rank == shuffled_rank, (
        f'declaration order changed the ranking: {natural_rank} -> {shuffled_rank}')
    assert natural_result['forwards'] == 1 and natural_result['backwards'] == 1
    assert shuffled_result['forwards'] == 1 and shuffled_result['backwards'] == 1


def check_nullspace(seed: int, *, project=None) -> None:
    """Invariant 4: the projection is orthogonal to B and the empty/rank-0 B is identity."""
    if project is None:
        project = nullspace.protect_direction
    rng = np.random.default_rng(20_000 + seed)
    width = 7
    matrix = rng.normal(0.0, 1.0, (width, 5))
    direction = rng.normal(0.0, 1.0, width)          # deliberately non-unit
    projected, report = project(direction, matrix)
    residual = np.abs(np.asarray(projected) @ matrix)
    assert residual.max() < 1e-8, f'|d^T B| reached {residual.max():.3g}, not < 1e-8'
    assert abs(np.linalg.norm(projected) - 1.0) < 1e-9, 'the protected direction is not unit length'
    assert report.get('rank', 0) > 0
    for empty in (np.zeros((width, 0)), np.zeros((width, 5))):
        unchanged, facts = project(direction, empty)
        assert np.array_equal(np.asarray(unchanged), direction), (
            'a projection onto an empty/rank-0 B must return the input unchanged')
        assert facts.get('rank') == 0


# ------------------------------------------------------------------ broken variants

def _duplicate_discovery(specs):
    """Append a second name for the shared block; invariant 1 must reject the duplicate."""
    shared = next(spec for spec in specs if spec.name == 'parts.shared.weight')
    duplicate = boundary.TargetSpec(name='parts.shared.weight#second_use', layer=shared.layer,
                                    kind='linear', shape=shared.shape)
    return sorted(specs + [duplicate], key=lambda spec: (spec.layer, spec.name))


def _mutating_apply(backend, deltas):
    """An apply that writes the stored parameter in place; invariant 2 must reject it."""
    specs = {spec.name: spec for spec in backend.discover_targets()}
    validated = boundary.validate_deltas(deltas, specs)
    parameters = dict(backend.model.named_parameters())
    with torch.no_grad():
        for name, delta in validated.items():
            parameters[name].add_(torch.from_numpy(delta))
    return _GraphDelta(backend, validated)


def _commit_everything(backend, deltas):
    """A commit that also writes every unnamed tensor; invariant 5 must reject it."""
    specs = {spec.name: spec for spec in backend.discover_targets()}
    validated = boundary.validate_deltas(deltas, specs)
    for name in backend.durable:
        if name in validated:
            backend.durable[name] = (backend.durable[name] + torch.from_numpy(validated[name])).contiguous()
        else:
            backend.durable[name] = (backend.durable[name] + 0.25).contiguous()
    return {'backend_id': backend.backend_id, 'tensors': sorted(validated)}


def _unprojected(direction, matrix, **kwargs):
    """A 'projection' that only normalises; invariant 4 must reject it."""
    array = np.asarray(direction, dtype=np.float64)
    return array / np.linalg.norm(array), {}


# ------------------------------------------------------------------ positive invariants

@pytest.mark.parametrize('seed', SEEDS)
def test_invariant_1_discovery_lists_every_parameter_once(seed):
    spec = make_graph(seed)
    model = build_model(spec)
    backend = boundary.require_backend(GraphBackend(model))
    assert isinstance(backend, boundary.RuntimeBackend)
    check_discovery(model, backend)


@pytest.mark.parametrize('seed', SEEDS)
def test_invariant_2_apply_is_ephemeral_and_exactly_reversible(seed):
    spec = make_graph(seed)
    model = build_model(spec)
    backend = boundary.require_backend(GraphBackend(model))
    check_ephemeral(model, backend, np.random.default_rng(30_000 + seed))


@pytest.mark.parametrize('seed', SEEDS)
def test_invariant_3_attribution_ranking_ignores_declaration_order(seed):
    check_attribution_order(make_graph(seed))


@pytest.mark.parametrize('seed', SEEDS)
def test_invariant_4_nullspace_projects_and_leaves_empty_b_alone(seed):
    check_nullspace(seed)


@pytest.mark.parametrize('seed', SEEDS)
def test_invariant_5_commit_writes_only_the_named_tensors(seed):
    spec = make_graph(seed)
    model = build_model(spec)
    backend = boundary.require_backend(GraphBackend(model))
    check_commit(model, backend, np.random.default_rng(40_000 + seed))


def test_the_generator_covers_every_declared_structure():
    """A generator that quietly stopped producing a feature would make the suite narrower."""
    specs = [make_graph(seed) for seed in SEEDS]
    assert {spec.hidden for spec in specs} == {5, 6, 7}
    assert any(spec.skip_input for spec in specs) and any(not spec.skip_input for spec in specs)
    assert any(spec.skip_output for spec in specs) and any(not spec.skip_output for spec in specs)
    assert any(spec.half_branch for spec in specs) and any(not spec.half_branch for spec in specs)
    assert any(spec.cast_pool for spec in specs) and any(not spec.cast_pool for spec in specs)
    assert any(declaration_order(seed) != list(LINEARS) for seed in SEEDS)
    model = build_model(make_graph(0))
    shapes = {tuple(parameter.shape) for parameter in model.parameters()}
    assert (VOCAB, model.hidden) in shapes
    assert sum(1 for name, _ in model.named_parameters() if name == 'parts.shared.weight') == 1


# ------------------------------------------------------------------ the negative controls

def test_invariant_1_can_fail_on_duplicate_discovery(monkeypatch):
    model = build_model(make_graph(3))
    backend = GraphBackend(model)
    original = backend.discover_targets
    monkeypatch.setattr(backend, 'discover_targets', lambda: _duplicate_discovery(original()))
    with pytest.raises(AssertionError, match='targets for'):
        check_discovery(model, backend)


def test_invariant_2_can_fail_on_an_in_place_apply(monkeypatch):
    model = build_model(make_graph(3))
    backend = GraphBackend(model)
    monkeypatch.setattr(backend, 'apply_ephemeral_delta',
                        lambda deltas: _mutating_apply(backend, deltas))
    with pytest.raises(AssertionError, match='moved a stored weight'):
        check_ephemeral(model, backend, np.random.default_rng(0))


def test_invariant_3_can_fail_when_declaration_order_moves_weights(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], '_FORCE_SENSITIVE', True)
    with pytest.raises(AssertionError, match='declaration order changed the score'):
        check_attribution_order(make_graph(3))


def test_invariant_4_can_fail_on_an_unprojected_direction(monkeypatch):
    monkeypatch.setattr(nullspace, 'protect_direction', _unprojected)
    with pytest.raises(AssertionError, match='reached'):
        check_nullspace(3)


def test_invariant_5_can_fail_when_commit_writes_everything(monkeypatch):
    model = build_model(make_graph(3))
    backend = GraphBackend(model)
    monkeypatch.setattr(backend, 'commit_weights', lambda deltas: _commit_everything(backend, deltas))
    with pytest.raises(AssertionError, match='unnamed tensor was changed'):
        check_commit(model, backend, np.random.default_rng(0))
