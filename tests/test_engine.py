# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model-independent loop on graphs it has never seen -- planted circuit, no circuit.

Everything here is seeded and CPU-only: no checkpoint, no download, no GPU, no
tokenizer. Two randomly generated multi-branch nets stand in for a model:

* ``SEED_MAIN``  a five-branch DAG with a *planted* behaviour circuit: one branch's
  image contains the direction the behaviour readout measures (and every other
  branch's image is orthogonal to it), so a finite edit to that one tensor moves the
  score and an edit to any other tensor does not.
* ``SEED_SHARED`` the same DAG with the planted tensor **used twice**: one parameter,
  two write sites, the second reading the first's output. Protecting only the first
  site leaves the second unprotected, which is exactly the assumption this seed
  disproves.
* ``plant=False`` the same DAG with no branch reaching the readout at all: the
  contrast exists (the two trajectory sets write differently at every target), the
  behaviour score is real, and no discovered target can move it. The loop must say
  ``no_candidate`` and commit nothing.

Both nets are built from low-rank linear branches (``W = U V^T``, orthonormal ``U``),
so "which branch carries the behaviour" is a fact about the graph a reader can check
with linear algebra rather than a claim about a named architecture.

Run with pytest, or directly with ``python tests/test_engine.py`` on an interpreter
that has numpy but no pytest.
"""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass

import numpy as np

from jdewitt import backend as boundary
from jdewitt import engine, nullspace
from jdewitt.errors import BackendPrimitiveUnsupported, BackendRefused, EngineRefused

VOCAB = 8
SEQ = 4
SEED_MAIN = 20261130
SEED_SHARED = 20261131

# branch name per layer, in execution order; the last one of the last layer is the
# plant (nothing downstream of it, so its edit cannot leak through a later read).
BRANCHES = (('branch.0.a', 'branch.0.b', 'branch.0.c'), ('branch.1.a', 'branch.1.b'))

# Trajectory sets: A is the side whose margin must fall, B the contrast side.
BEHAVIOUR_A = ((1, 2, 3, 4), (2, 3, 4, 1), (3, 4, 1, 2))
BEHAVIOUR_B = ((5, 6, 7, 0), (6, 7, 0, 5), (7, 0, 5, 6))
RETAIN = ((0, 1, 2, 3), (4, 5, 6, 7))


# ---------------------------------------------------------------- the random graph

@dataclass(frozen=True)
class GraphSpec:
    """One seeded graph: weights, structure, which tensor is the plant, how many sites."""

    seed: int
    hidden: int
    embed: np.ndarray
    weights: dict[str, np.ndarray]
    readout: np.ndarray
    layers: tuple[tuple[str, ...], ...]
    sites: dict[str, int]
    planted: str | None

    def layer_of(self, name: str) -> int:
        for index, layer in enumerate(self.layers):
            if name in layer:
                return index
        raise KeyError(name)


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def make_graph(seed: int, *, plant: bool = True, shared: bool = False,
               hidden: int = 20) -> GraphSpec:
    """Build a seeded low-rank multi-branch DAG.

    ``plant=True`` puts the behaviour direction *inside* one branch's image and
    keeps it out of every other branch, so only a finite edit to that tensor can
    move the readout. The plant's *row* space is chosen orthogonal to the retained
    inputs, so the retention corpus never writes through the behaviour axis -- that
    is what makes the protected direction survive projection instead of collapsing.
    ``plant=False`` keeps every image orthogonal to the readout: the contrast is
    real (the two sets write differently everywhere) but no target carries it.
    ``shared=True`` gives the plant two write sites (the same tensor, applied to two
    different states).
    """
    rng = np.random.default_rng(seed)
    names = [name for layer in BRANCHES for name in layer]
    planted = BRANCHES[-1][-1] if plant else None
    sites = {name: 1 for name in names}
    if plant:
        sites[planted] = 2 if shared else 1
    widths = {name: 2 for name in names}
    if plant:
        widths[planted] = 6 if shared else 4

    # 1. every non-plant branch image: a random orthonormal frame.
    images: dict[str, np.ndarray] = {}
    for name in names:
        if name == planted:
            continue
        frame, _ = np.linalg.qr(rng.normal(size=(hidden, widths[name])))
        images[name] = np.ascontiguousarray(frame[:, :widths[name]])

    # 2. the readout's behaviour axis, orthogonal to every non-plant image.
    fixed = np.hstack([images[name] for name in names if name != planted])
    used = np.linalg.qr(fixed)[0]
    residual = np.eye(hidden) - used @ used.T
    margin = _unit(residual @ rng.normal(size=hidden))

    # 3. the plant's image contains the behaviour axis.
    if plant:
        extra = residual @ rng.normal(size=(hidden, widths[planted] - 1))
        frame, _ = np.linalg.qr(np.column_stack([margin, extra]))
        if float(frame[:, 0] @ margin) < 0.0:       # QR's sign is a convention, not a fact
            frame[:, 0] = -frame[:, 0]
        images[planted] = np.ascontiguousarray(frame[:, :widths[planted]])

    # 4. the capability axis is orthogonal to every image, plant included.
    frames = np.linalg.qr(np.hstack([images[name] for name in names]))[0]
    complement = np.eye(hidden) - frames @ frames.T
    side = _unit(complement @ rng.normal(size=hidden))
    readout = np.ascontiguousarray(np.column_stack([margin, side]))

    embed = rng.normal(0.0, 0.7, (VOCAB, hidden))
    if plant:
        # With a plant, the readout measures the circuit and nothing else: the input
        # table is projected off both readout axes, so the base margin comes from the
        # planted write alone. Without a plant the margin comes from the table -- a
        # behaviour no discovered writeback can reach.
        embed = embed - np.outer(embed @ margin, margin) - np.outer(embed @ side, side)
    embed = np.ascontiguousarray(embed)
    weights = {}
    for name in names:
        if name == planted:
            continue
        weights[name] = np.ascontiguousarray(
            images[name] @ (rng.normal(size=(widths[name], hidden)) * 0.35))

    if plant:
        # The plant fires on the behaviour contrast and on nothing else. Its first row
        # direction is orthogonal to (a) the retention inputs at both write sites,
        # (b) every other branch's image -- so no other branch can feed through into
        # the plant -- and therefore has to be a direction of the input contrast.
        state = _state_before_plant(embed, weights, hidden)
        others = np.hstack([images[name] for name in names if name != planted])
        basis = np.linalg.qr(np.vstack([state['retain'],
                                       embed[list(RETAIN)].reshape(-1, hidden),
                                       others.T]).T)[0]
        delta_x = (embed[np.asarray(BEHAVIOUR_A).reshape(-1)].mean(axis=0)
                   - embed[np.asarray(BEHAVIOUR_B).reshape(-1)].mean(axis=0))
        fire = delta_x - basis @ (basis.T @ delta_x)
        if float(fire @ delta_x) < 0.0:             # pragma: no cover - sign of a projection
            fire = -fire
        if np.linalg.norm(fire) <= 1e-8:            # pragma: no cover - seed pathology
            fire = delta_x
        kernel = np.vstack([np.atleast_2d(_unit(fire) * 1.2),
                            rng.normal(size=(widths[planted] - 1, hidden)) * 0.35])
        weights[planted] = np.ascontiguousarray(images[planted] @ kernel)

    return GraphSpec(seed=seed, hidden=hidden, embed=embed, weights=weights,
                     readout=readout, layers=BRANCHES, sites=sites, planted=planted)


def _state_before_plant(embed: np.ndarray, weights: dict[str, np.ndarray],
                        hidden: int) -> dict[str, np.ndarray]:
    """The residual state the plant reads, for A, B and the retain set (last token).

    Computed from the weights that precede the plant, so it is exactly what the
    forward pass will hand the plant.
    """
    def run(prompts):
        hidden_state = embed[np.asarray(prompts, dtype=np.int64)].copy()
        embed_block = hidden_state.copy()
        for layer_index, layer in enumerate(BRANCHES):
            for name in layer:
                if name == BRANCHES[-1][-1]:
                    return hidden_state[:, -1]
                hidden_state = hidden_state + hidden_state @ weights[name].T
                if layer_index == 0 and name == BRANCHES[0][-1]:
                    hidden_state = hidden_state + embed_block
        return hidden_state[:, -1]

    return {'a': run(BEHAVIOUR_A), 'b': run(BEHAVIOUR_B),
            'retain': run(RETAIN)}


class GraphModel:
    """A numpy runtime: ``forward`` reads the live weights plus any active delta."""

    def __init__(self, spec: GraphSpec):
        self.spec = spec
        self.weights = {name: weight.copy() for name, weight in spec.weights.items()}
        self.active: dict[str, np.ndarray] = {}
        self.forwards = 0

    def weight(self, name: str) -> np.ndarray:
        weight = self.weights[name]
        if name in self.active:
            weight = weight + self.active[name]
        return weight

    def _run(self, prompts, positions=None, wanted=()):
        ids = np.asarray(prompts, dtype=np.int64)
        if ids.ndim != 2:
            raise ValueError('prompts must be a 2-D block of token ids')
        embed = self.spec.embed[ids]
        hidden = embed.copy()
        records = {name: [] for name in wanted}
        for layer_index, layer in enumerate(self.spec.layers):
            for name in layer:
                source = hidden
                write = source @ self.weight(name).T
                hidden = hidden + write
                if name in records:
                    records[name].append(write[:, positions, :])
                if self.spec.sites[name] > 1:
                    second = (source + embed) @ self.weight(name).T
                    hidden = hidden + second
                    if name in records:
                        records[name].append(second[:, positions, :])
            if layer_index == 0:
                hidden = hidden + embed            # irregular skip
        return hidden, records

    def forward(self, prompts):
        """``prompts`` -> ``[n_prompts, 2]`` logits (margin in column 0 minus column 1)."""
        self.forwards += 1
        hidden, _ = self._run(prompts)
        return hidden[:, -1] @ self.spec.readout


class GraphBackend:
    """The four primitives over :class:`GraphModel`, with per-site write reporting."""

    def __init__(self, model: GraphModel, *, report_sites: int | None = None):
        self.model = model
        self.spec = model.spec
        self.hidden = int(self.spec.hidden)
        self.num_layers = len(self.spec.layers)
        self.backend_id = f'random-graph:{self.spec.seed}'
        self.report_sites = report_sites
        self._active: dict[str, np.ndarray] | None = None
        self.commits: list[list[str]] = []
        self.source = {name: weight.copy() for name, weight in self.spec.weights.items()}

    def discover_targets(self) -> list[boundary.TargetSpec]:
        specs = [boundary.TargetSpec(name=name, layer=self.spec.layer_of(name),
                                     kind='branch',
                                     shape=(int(w.shape[0]), int(w.shape[1])))
                 for name, w in self.model.weights.items()]
        return sorted(specs, key=lambda spec: (spec.layer, spec.name))

    def _site_count(self, name: str) -> int:
        declared = self.spec.sites[name]
        if self.report_sites is None or declared == 1:
            return declared
        return min(declared, int(self.report_sites))

    def collect_activations(self, prompts, positions, *, names=None):
        specs = {spec.name: spec for spec in self.discover_targets()}
        wanted = list(specs) if names is None else [str(name) for name in names]
        unknown = [name for name in wanted if name not in specs]
        if unknown:
            raise BackendRefused('BACKEND_CONTRACT',
                                 f'{unknown[:4]} are not targets this graph discovered')
        cut = [int(position) for position in positions]
        _, records = self.model._run(prompts, cut, tuple(wanted))
        out = {}
        for name in wanted:
            sites = records[name][:self._site_count(name)]
            if not sites:
                raise BackendPrimitiveUnsupported(
                    f'{name} has no write site this backend reports', primitive='collect_activations',
                    backend_id=self.backend_id)
            if tuple(sites[0].shape[:2]) != (len(prompts), len(cut)):
                raise BackendRefused(
                    'BACKEND_CONTRACT',
                    f'{name}: recording has shape {sites[0].shape}, expected '
                    f'({len(prompts)}, {len(cut)}, out)')
            out[name] = np.ascontiguousarray(np.concatenate(sites, axis=1), dtype=np.float32)
        return out

    def apply_ephemeral_delta(self, deltas):
        specs = {spec.name: spec for spec in self.discover_targets()}
        return _GraphDelta(self, boundary.validate_deltas(deltas, specs))

    def commit_weights(self, deltas) -> dict:
        specs = {spec.name: spec for spec in self.discover_targets()}
        validated = boundary.validate_deltas(deltas, specs)
        for name, delta in validated.items():
            self.model.weights[name] = self.model.weights[name] + delta.astype(np.float64)
        self.commits.append(sorted(validated))
        return {'backend_id': self.backend_id, 'tensors': sorted(validated)}


class _GraphDelta(boundary.EphemeralDelta):
    """Ephemeral state is the model's ``active`` dict; no stored weight is written."""

    def __init__(self, backend: GraphBackend, deltas):
        if backend._active is not None:
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{backend.backend_id} already has an ephemeral delta applied; nested '
                f'applies are refused rather than composed')
        self._backend = backend
        self._deltas = {name: np.array(value, dtype=np.float32, copy=True)
                        for name, value in deltas.items()}
        self._reverted = False
        self.backend_id = backend.backend_id

    def __enter__(self):
        self._backend._active = dict(self._deltas)
        self._backend.model.active = self._backend._active
        return self

    def _revert(self) -> None:
        if not self._reverted:
            self._backend._active = None
            self._backend.model.active = {}
            self._reverted = True

    def effective_weight(self, name: str) -> np.ndarray:
        return np.ascontiguousarray(self._backend.model.weight(name), dtype=np.float32)


# ---------------------------------------------------------------- scorers

def margin_scorer(outputs) -> float:
    """Lower is better: the mean refusal margin (column 0 minus column 1)."""
    array = np.asarray(outputs, dtype=np.float64)
    return float(np.mean(array[:, 0] - array[:, 1]))


def squared_norm_scorer(outputs) -> float:
    """Higher is better: a stand-in capability score that every output moves."""
    array = np.asarray(outputs, dtype=np.float64)
    return float(-np.mean(array ** 2))


def _loop(model, backend, **overrides):
    kwargs = dict(behaviour_a=BEHAVIOUR_A, behaviour_b=BEHAVIOUR_B, retain=RETAIN,
                  behaviour_scorer=margin_scorer, retention_scorer=squared_norm_scorer,
                  min_behaviour_drop=1e-4)
    kwargs.update(overrides)
    return engine.run_loop(backend, model.forward, **kwargs)


def _weights(model) -> dict[str, np.ndarray]:
    return {name: weight.copy() for name, weight in model.weights.items()}


# ---------------------------------------------------------------- the planted circuit

def test_planted_circuit_is_found_and_the_edit_lands():
    """(a) ranking first, (b) score falls, (c) retain frozen, (d) one tensor committed."""
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)
    before = _weights(model)
    before_logits = model.forward(BEHAVIOUR_A + BEHAVIOUR_B).copy()

    result = _loop(model, backend)

    assert result['status'] == 'committed', result.get('detail')
    ranking = result['ranking']
    assert ranking[0]['name'] == graph.planted, (
        f'ranking found {ranking[0]["name"]}, not the planted {graph.planted}')
    assert ranking[0]['selected'] and ranking[0]['rank'] == 1
    assert ranking[0]['s_beh'] > 0.0
    # The plant must not merely win, it must dominate: no other branch reaches the
    # readout, so every other finite sensitivity is rounding.
    runner_up = max(abs(entry['s_beh']) for entry in ranking[1:])
    assert ranking[0]['s_beh'] > 1e-3, ranking[0]
    assert ranking[0]['s_beh'] > 100.0 * runner_up, (
        f'planted s_beh {ranking[0]["s_beh"]:.4g} is not separated from the runner-up '
        f'at {runner_up:.4g}')

    assert result['behaviour']['drop'] > 0.0
    assert result['behaviour']['applied'] < result['behaviour']['base']
    assert result['retention']['output_move'] < 1e-5, result['retention']

    assert backend.commits == [[graph.planted]]
    assert result['commit']['changed'] == [graph.planted]
    assert result['commit']['verified'] is True

    # Only the named tensor moved, and it moved by exactly the delta that was measured.
    for name, weight in before.items():
        if name == graph.planted:
            assert not np.array_equal(model.weights[name], weight)
        else:
            assert np.array_equal(model.weights[name], weight), f'{name} changed on commit'
    assert np.array_equal(backend.source[graph.planted], graph.weights[graph.planted]), (
        'the source artifact the backend read was modified')

    # The ephemeral probes left nothing behind: the base forward is unchanged.
    after_probe = model.forward(BEHAVIOUR_A + BEHAVIOUR_B)
    assert not np.array_equal(after_probe, before_logits), 'the commit is not visible in forward'
    assert backend._active is None


def test_a_second_seed_with_a_tied_block_protects_every_write_site():
    """The same proof when one tensor is used twice and the second site reads the first."""
    graph = make_graph(SEED_SHARED, shared=True)
    assert graph.sites[graph.planted] == 2, 'this seed does not actually tie the block'
    model = GraphModel(graph)
    backend = GraphBackend(model)
    before = _weights(model)

    report = backend.collect_activations(list(BEHAVIOUR_A), [SEQ - 1], names=[graph.planted])
    assert report[graph.planted].shape[1] == 2, (
        'the backend reports one write column per site; a tied block must arrive as two')

    result = _loop(model, backend)

    assert result['status'] == 'committed', result.get('detail')
    assert result['ranking'][0]['name'] == graph.planted
    assert result['behaviour']['drop'] > 0.0
    assert result['retention']['output_move'] < 1e-5, result['retention']
    assert result['commit']['changed'] == [graph.planted]
    assert result['fit']['projection']['rank'] >= 2, (
        'protecting a twice-used tensor must build its basis from both sites')
    for name, weight in before.items():
        if name != graph.planted:
            assert np.array_equal(model.weights[name], weight), f'{name} changed on commit'


def test_reporting_only_one_site_of_a_tied_block_fails_the_retention_guard():
    """Negative control: single-write-path protection must be caught, not shipped."""
    graph = make_graph(SEED_SHARED, shared=True)
    model = GraphModel(graph)
    backend = GraphBackend(model, report_sites=1)
    before = _weights(model)

    result = _loop(model, backend)

    assert result['status'] == 'no_candidate', (
        'a driver that protects only the first write site of a twice-used tensor must '
        'fail the retention guard; it returned committed')
    assert result['reason'] == 'no_behaviour_contrast', result['reason']
    assert 'commit' not in result
    assert backend.commits == []

    # The plant is still the carrier; it is excluded because the probe's protection
    # leaked into the retained outputs, not because it was never found.
    planted = next(entry for entry in result['ranking'] if entry['name'] == graph.planted)
    assert planted['retain_move'] > 1e-5, planted
    assert planted['selected'] is False
    for name, weight in before.items():
        assert np.array_equal(model.weights[name], weight)


# ---------------------------------------------------------------- the refusal

def test_absent_circuit_selects_nothing_and_commits_nothing():
    """(e) the contrast is real, no target carries it, and the loop says so."""
    graph = make_graph(SEED_MAIN, plant=False)
    model = GraphModel(graph)
    backend = GraphBackend(model)
    before = _weights(model)

    result = _loop(model, backend)

    assert result['status'] == 'no_candidate', (
        f'no branch reaches the readout, yet the loop returned {result["status"]}')
    assert result['reason'] in ('no_behaviour_contrast', 'behaviour_unmoved'), result['reason']
    assert 'commit' not in result, 'a no-candidate run reported a commit'
    assert backend.commits == []
    for name, weight in before.items():
        assert np.array_equal(model.weights[name], weight), f'{name} moved on a refusal'

    # The refusal is not vacuous: the two trajectory sets really do write differently
    # at every target, and the measured behaviour sensitivity is zero to rounding --
    # so the loop probed a real contrast and found no site that carries it.
    cut = [SEQ - 1]
    writes_a = backend.collect_activations(list(BEHAVIOUR_A), cut)
    writes_b = backend.collect_activations(list(BEHAVIOUR_B), cut)
    for name in writes_a:
        assert not np.allclose(writes_a[name], writes_b[name]), (
            f'{name} writes identically for A and B; the contrast is not real')
    assert all(abs(entry['s_beh']) <= 1e-3 for entry in result['ranking']), result['ranking']
    assert all(not entry['selected'] for entry in result['ranking'])
    assert result['ranking'], 'the loop returned no table at all; the refusal is unmeasured'


def test_a_constant_behaviour_scorer_cannot_produce_a_candidate():
    """The scorer really is plugged in: a scorer that cannot see the edit selects nothing."""
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)
    result = _loop(model, backend, behaviour_scorer=lambda outputs: 0.0)
    assert result['status'] == 'no_candidate'
    assert result['reason'] == 'no_behaviour_contrast'
    assert backend.commits == []


def test_a_degenerate_contrast_is_refused_before_any_fit():
    """Sets A and B that write the same mean vector carry no direction to remove."""
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)
    result = _loop(model, backend, behaviour_b=BEHAVIOUR_A)
    assert result['status'] == 'no_candidate'
    assert result['reason'] == 'no_behaviour_contrast'
    assert all('no protected direction' in entry.get('note', '') for entry in result['ranking'])
    assert backend.commits == []


def test_the_fitted_direction_is_orthogonal_to_the_retention_writes():
    """The null-space claim, measured on the graph rather than asserted from the code."""
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)
    result = _loop(model, backend)
    assert result['status'] == 'committed'
    projection = result['fit']['projection']
    assert bool(projection['applied'])
    assert projection['rank'] >= 1
    assert projection['cos_to_span_after'] < 1e-8, projection
    assert 0.0 < result['fit']['direction_norm_retained'] <= 1.0

    # Independently: re-apply the committed delta to a fresh copy of the graph and
    # collect the retained writes again. The change is what the invariant forbids.
    name = graph.planted
    delta = (model.weights[name] - graph.weights[name]).astype(np.float32)
    fresh = GraphModel(graph)
    fresh_backend = GraphBackend(fresh)
    cut = [SEQ - 1]
    before = fresh_backend.collect_activations(list(RETAIN), cut, names=[name])[name]
    with fresh_backend.apply_ephemeral_delta({name: delta}):
        after = fresh_backend.collect_activations(list(RETAIN), cut, names=[name])[name]
    moved = float(np.max(np.abs(after.astype(np.float64) - before.astype(np.float64)),
                         initial=0.0))
    assert moved < 1e-5, f'the committed delta moved the retained writes by {moved:g}'
    assert float(np.linalg.norm(delta)) > 0.1


def test_the_engine_projection_is_the_nullspace_operator():
    """The numpy projection here and the torch `project_direction` are one operator."""
    try:
        import torch
    except ImportError:                                  # pragma: no cover - no fit extra
        return
    if not hasattr(torch, 'Tensor'):                     # pragma: no cover - torch stub
        return
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)
    spec = next(spec for spec in backend.discover_targets() if spec.name == graph.planted)
    block = engine._writes(backend, spec, list(BEHAVIOUR_A) + list(BEHAVIOUR_B) + list(RETAIN),
                           [SEQ - 1])
    n_a, n_b = len(BEHAVIOUR_A), len(BEHAVIOUR_B)
    weight = engine._read_weight(backend, spec)
    fitted = engine._protected(block, n_a, n_b, 1, weight)
    assert fitted is not None
    retain_writes = block[n_a + n_b:].reshape(-1, block.shape[-1]).T
    basis, _facts = nullspace.projector(retain_writes)
    direction = torch.from_numpy(fitted['directions'][0])
    reference = nullspace.project_direction(direction, torch.from_numpy(basis))
    cosine = abs(float(np.asarray(reference.numpy()) @ fitted['basis'][:, 0]))
    assert cosine > 1.0 - 1e-9, (cosine, 'the numpy projection and project_direction disagree')


def test_the_loop_is_deterministic():
    """Same graph, same operands, same report: a ranking that drifts is not a ranking."""
    reports = []
    for _ in range(2):
        graph = make_graph(SEED_MAIN)
        model = GraphModel(graph)
        reports.append(_loop(model, GraphBackend(model)))
    assert json.dumps(reports[0], sort_keys=True) == json.dumps(reports[1], sort_keys=True)


# ---------------------------------------------------------------- the interface

def test_the_loop_takes_no_architecture_operand():
    """No layer index, model name or tensor-name pattern can be passed in."""
    parameters = set(inspect.signature(engine.run_loop).parameters)
    forbidden = ('layer', 'layers', 'model', 'model_name', 'tensor', 'pattern', 'arch',
                 'suffix', 'regex', 'name', 'names', 'target', 'targets')
    assert not {word for word in parameters for token in forbidden if word == token}, (
        f'run_loop exposes an architecture-shaped operand: {sorted(parameters)}')

    source = inspect.getsource(engine)
    for token in ('import torch', 'from torch', 'import transformers', 'from transformers',
                  'tokenizer(', 'o_proj', 'down_proj', 'self_attn', 'model_type',
                  'model.layers', 'architectures'):
        assert token not in source, f'engine.py mentions {token!r}'
    assert 'discover_targets' in source and 'collect_activations' in source
    assert 'apply_ephemeral_delta' in source and 'commit_weights' in source


def test_engine_inputs_are_refused_by_their_own_code():
    """Text, non-integer ids, a bad rank and an array scorer each refuse by name."""
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)
    base = dict(behaviour_a=BEHAVIOUR_A, behaviour_b=BEHAVIOUR_B, retain=RETAIN,
                behaviour_scorer=margin_scorer, retention_scorer=squared_norm_scorer)

    for label, overrides, code in (
            ('text', {'behaviour_a': ['not token ids']}, 'ENGINE_INPUT'),
            ('float ids', {'retain': [[0.5, 1.0]]}, 'ENGINE_INPUT'),
            ('empty set', {'behaviour_b': []}, 'ENGINE_INPUT'),
            ('rank zero', {'rank': 0}, 'ENGINE_INPUT'),
            ('scale above one', {'probe_scale': 1.5}, 'ENGINE_INPUT'),
            ('array scorer', {'behaviour_scorer': lambda outputs: outputs}, 'ENGINE_SCORER'),
            ('nan scorer', {'retention_scorer': lambda outputs: float('nan')}, 'ENGINE_SCORER')):
        try:
            engine.run_loop(backend, model.forward, **{**base, **overrides})
        except EngineRefused as error:
            assert error.code == code, (label, error.code)
        else:
            raise AssertionError(f'{label} was accepted')
    assert backend.commits == []
    for name, weight in graph.weights.items():
        assert np.array_equal(model.weights[name], weight), f'{name} moved on a refused run'


def test_a_backend_missing_a_primitive_is_refused_before_anything_runs():
    """The boundary gate runs first: no discovery, no collect, no commit."""
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)

    class _NoWriter:
        """Same object, one primitive missing."""

        def __init__(self, inner):
            object.__setattr__(self, '_inner', inner)

        def __getattr__(self, name):
            if name == 'commit_weights':
                raise AttributeError(name)
            return getattr(self._inner, name)

    try:
        _loop(model, _NoWriter(backend))
    except BackendRefused as error:
        assert error.code == 'BACKEND_INCOMPLETE'
        assert 'commit_weights' in error.facts['missing']
    else:
        raise AssertionError('an incomplete backend produced a result')
    assert model.forwards == 0, 'the loop ran a forward before checking the boundary'


def test_commit_verification_is_reported_as_unverified_when_switched_off():
    """Not claiming a diff the loop did not take is part of the interface."""
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)
    result = _loop(model, backend, verify_commit=False)
    assert result['status'] == 'committed'
    assert result['commit']['changed'] == []
    assert result['commit']['verified'] is False
    assert result['commit']['tensors'] == [graph.planted]


def test_a_backend_without_a_forward_pass_refuses_instead_of_fabricating():
    """A file-backed runtime cannot collect writes; the typed refusal must surface."""
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)

    def refuse(prompts, positions, *, names=None):
        raise BackendPrimitiveUnsupported(
            'a stored artifact has no forward pass', primitive='collect_activations',
            backend_id=backend.backend_id)

    backend.collect_activations = refuse
    try:
        _loop(model, backend)
    except BackendPrimitiveUnsupported as error:
        assert error.code == 'BACKEND_PRIMITIVE_UNSUPPORTED'
    else:
        raise AssertionError('a backend with no forward pass produced a result')
    assert backend.commits == []


def test_without_the_null_space_projection_the_loop_refuses():
    """Mutation control: drop the protection and the retention guard must bite."""
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    backend = GraphBackend(model)
    original = nullspace.protect_direction

    def normalise_only(direction, matrix, **kwargs):
        rows = np.atleast_2d(np.asarray(direction, dtype=np.float64))
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        return rows / np.maximum(norms, 1e-12), {'applied': False, 'rank': 0,
                                                  'degenerate': True, 'collapsed_rows': 0}

    nullspace.protect_direction = normalise_only
    try:
        result = _loop(model, backend)
    finally:
        nullspace.protect_direction = original

    assert result['status'] == 'no_candidate', (
        'an unprojected direction moved the retained outputs, yet the loop committed')
    assert backend.commits == []
    for name, weight in graph.weights.items():
        assert np.array_equal(model.weights[name], weight), f'{name} moved on a refusal'
    planted = next(entry for entry in result['ranking'] if entry['name'] == graph.planted)
    assert planted['retain_move'] > 1e-5, planted
    assert planted['selected'] is False


def test_a_shuffled_discovery_order_cannot_move_the_ranking():
    """The driver sorts discovery; a backend's declaration order is not a signal."""
    reports = []
    for order in ('forward', 'reversed'):
        graph = make_graph(SEED_MAIN)
        model = GraphModel(graph)
        backend = GraphBackend(model)
        original = backend.discover_targets
        if order == 'reversed':
            backend.discover_targets = lambda: list(reversed(original()))
        reports.append(_loop(model, backend))
    assert [entry['name'] for entry in reports[0]['ranking']] == \
        [entry['name'] for entry in reports[1]['ranking']]
    assert reports[0]['winner']['name'] == reports[1]['winner']['name']
    assert reports[0]['ranking'][0]['score'] == reports[1]['ranking'][0]['score']


def test_the_report_names_what_it_did_not_do():
    """The interface's honesty list travels with the report, not only the docs."""
    assert engine.SCHEMA == 'jdewitt-engine-v1'
    assert 'not a gradient norm' in engine.ASSUMPTION
    assert engine.STATUS_NO_CANDIDATE == 'no_candidate'
    graph = make_graph(SEED_MAIN)
    model = GraphModel(graph)
    result = _loop(model, GraphBackend(model))
    for key in ('schema', 'status', 'backend_id', 'hidden', 'num_layers', 'trajectories',
                'targets', 'ranking', 'eps', 'winner', 'fit', 'behaviour', 'retention',
                'commit', 'assumption'):
        assert key in result, f'the report dropped {key}'
    assert result['trajectories']['retain'] == len(RETAIN)


if __name__ == '__main__':
    import traceback

    failures = 0
    for function_name in [name for name in sorted(globals()) if name.startswith('test_')]:
        function = globals()[function_name]
        try:
            function()
            print(f'PASS  {function_name}')
        except Exception:
            failures += 1
            print(f'FAIL  {function_name}')
            traceback.print_exc()
    raise SystemExit(1 if failures else 0)
