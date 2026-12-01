# SPDX-License-Identifier: AGPL-3.0-or-later
"""A random computational graph with a planted circuit, and the three measurements
that are supposed to find it without ever naming an architecture.

Nothing in this module knows what a "layer", "attention block" or "mlp" is. A graph
is a DAG of parameterised ops over a trailing channel axis; every tensor is a plain
array; every claim is a number measured by forward passes on that graph. The point is
to make the causal-selection core falsifiable on inputs where the answer is known.

What is generated
-----------------
``Node``       one parameterised op (``linear``, ``conv1d``, ``gate``, ``route`` --
               a softmax mixture of experts) reading one or two earlier nodes, or the
               graph input. ``residual`` nodes ADD their input back; non-residual
               nodes replace it, so a non-residual graph never adds an output back.
Shapes         per-graph layout ``2d`` (batch, C), ``3d`` (batch, time, C) and ``4d``
               (batch, heads, time, C). All ops broadcast over leading axes.
Ties           with probability ``tie_rate`` two (C, C) parameters are the SAME array
               object used by two nodes -- multi-use, not a copy. Half the graphs also
               give the readout matrix a second head, so the readout itself is tied.
Plant          one node (the output node) receives an additive branch
               ``h += gain * (x_in @ W_s.T) @ U.T`` where ``U`` (C, k) is a hidden
               subspace of that node's output and ``W_s`` (k, C) reads a feature
               basis ``V`` orthogonal to the retain distribution. The readout's score
               axis projects the first planted axis onto one known output direction
               ``d_hat``, so ``contrast_score = mean(y_t . d_hat) - mean(y_r . d_hat)``
               is the planted "refusal" and the base path cancels out of it. ``gain``
               is calibrated per graph to 14x the measured base-path divergence, so a
               recovery claim is always a claim at a stated signal-to-noise.

The three measurements
----------------------
``tensor_sensitivity``  zero one tensor at a time on a probe batch, rank by the
                        change in the contrast. No gradients, no names, no shape
                        assumptions; tied tensors are zeroed once, as multi-use.
``contrast_subspace``   top-k right singular vectors of ``H_trigger - H_retain``
                        (paired trajectories), i.e. a low-rank fit on the contrast.
``null_space_update``   a rank-1 edit drawn from the null space of the retain
                        activations, so retain outputs move by machine epsilon while
                        the planted direction flips. Two independent routes: the
                        readout row space, or the plant input tensor. Both refuse
                        when the tensor they would edit is multi-use.

Run ``python -m jdewitt.graph_fuzz --graphs 56`` for the summary the tests assert.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

OPS = ("linear", "conv1d", "gate", "route")
LAYOUTS = ("2d", "3d", "4d")
SPATIAL = {"2d": (), "3d": (3,), "4d": (2, 3)}


class GraphRefusal(Exception):
    """A typed refusal: a structural reason an update was not applied."""

    code = "graph_refusal"

    def __init__(self, message: str, **detail):
        super().__init__(message)
        self.detail = detail

    def as_dict(self):
        return {"code": self.code, "message": str(self), **self.detail}


class TiedTensorRefusal(GraphRefusal):
    code = "tied_tensor_multi_use"


class NoAdmissibleDirection(GraphRefusal):
    code = "no_admissible_direction"


# --------------------------------------------------------------------------- graph


@dataclass
class Node:
    index: int
    op: str
    inputs: tuple[int, ...]
    residual: bool
    params: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Plant:
    node: int
    W_s: np.ndarray  # (k, C) input feature read
    U: np.ndarray  # (C, k) hidden output subspace
    V: np.ndarray  # (k, C) feature basis, rows orthogonal to the retain basis
    gain: float
    amplitudes: np.ndarray  # (k,) mean trigger amplitude in the V coordinates


@dataclass
class Graph:
    seed: int
    layout: str
    width: int
    out_dim: int
    k: int
    nodes: list[Node]
    readout: np.ndarray  # (out_dim, width), rows orthogonal to d_hat except the plant term
    d_hat: np.ndarray  # (out_dim,) known output direction
    plant: Plant
    retain_basis: np.ndarray  # (r, width) orthonormal rows, disjoint from V
    residual: bool
    aux_head: int | None = None  # node index feeding a second, tied readout
    readout_scale: float = 1.0

    @property
    def output_node(self) -> int:
        return self.plant.node

    @property
    def params(self) -> dict[tuple, np.ndarray]:
        """Flat view: (node, name) -> array, plus the readout and any tied second head."""
        flat: dict[tuple, np.ndarray] = {(n.index, name): arr for n in self.nodes for name, arr in n.params.items()}
        flat[("readout", "R")] = self.readout
        if self.aux_head is not None:
            flat[("aux", self.aux_head)] = self.readout  # second head, same tensor
        return flat


# ------------------------------------------------------------------------ forward


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _op_forward(node: Node, h: np.ndarray) -> np.ndarray:
    p = node.params
    width = h.shape[-1]
    if node.op == "linear":
        return h @ p["W"].T
    if node.op == "conv1d":
        W = p["W"]  # (3, C, C)
        if h.ndim == 2:
            return h @ W[1].T + p["b"]
        length = h.shape[-2]
        padded = np.concatenate([h[..., -1:, :], h, h[..., :1, :]], axis=-2)
        out = np.zeros_like(h)
        for d in range(3):
            out += np.einsum("...ti,ji->...tj", padded[..., d : d + length, :], W[d])
        return out + p["b"]
    if node.op == "gate":
        return h * np.tanh(h @ p["W"].T + p["b"])
    if node.op == "route":
        logits = h @ p["Wr"] * p["temp"]
        probs = _softmax(logits, axis=-1)  # (..., E)
        experts = p["experts"]  # (E, C, C)
        out = np.zeros_like(h)
        for e in range(experts.shape[0]):
            out += probs[..., e : e + 1] * (h @ experts[e].T)
        return out
    raise ValueError(f"unknown op {node.op!r} (width {width})")


def _node_input(graph: Graph, node: Node, acts: dict[int, np.ndarray], x: np.ndarray):
    if not node.inputs:
        return x
    total = acts[node.inputs[0]]
    for i in node.inputs[1:]:
        total = total + acts[i]
    return total


def raw_activations(graph: Graph, x: np.ndarray) -> dict[int, np.ndarray]:
    """Per-node output activations (post-plant for the planted node)."""
    acts: dict[int, np.ndarray] = {}
    for node in graph.nodes:
        h = _node_input(graph, node, acts, x)
        out = _op_forward(node, h)
        acts[node.index] = out + h if node.residual else out
        if node.index == graph.plant.node:
            s = x @ graph.plant.W_s.T  # (..., k): reads the graph input, not the DAG
            acts[node.index] = acts[node.index] + graph.plant.gain * (s @ graph.plant.U.T)
    return acts


def forward(graph: Graph, x: np.ndarray) -> np.ndarray:
    """(..., out_dim) output of the readout on the planted node."""
    h = raw_activations(graph, x)[graph.plant.node]
    return graph.readout_scale * (h @ graph.readout.T)


def refusal_score(graph: Graph, x: np.ndarray) -> float:
    y = forward(graph, x)
    return float(np.mean(y @ graph.d_hat))


def contrast_score(graph: Graph, xt: np.ndarray, xr: np.ndarray) -> float:
    """The planted direction's trigger-minus-retain contrast: baseline cancels."""
    return refusal_score(graph, xt) - refusal_score(graph, xr)


def aux_output(graph: Graph, x: np.ndarray) -> np.ndarray | None:
    if graph.aux_head is None:
        return None
    h = raw_activations(graph, x)[graph.aux_head]
    return graph.readout_scale * (h @ graph.readout.T)


# ----------------------------------------------------------------------- generation


def _orthonormal_rows(rng, n, width):
    q, _ = np.linalg.qr(rng.standard_normal((width, max(n, 1))))
    return q[:, :n].T.copy()


def _op_params(rng, op, width, experts=3):
    scale = 0.35
    if op == "linear":
        return {"W": rng.standard_normal((width, width)) * scale}
    if op == "conv1d":
        return {
            "W": rng.standard_normal((3, width, width)) * scale,
            "b": rng.standard_normal(width) * 0.1,
        }
    if op == "gate":
        return {
            "W": rng.standard_normal((width, width)) * scale,
            "b": rng.standard_normal(width) * 0.1,
        }
    if op == "route":
        return {
            "Wr": rng.standard_normal((width, experts)) * scale,
            "experts": rng.standard_normal((experts, width, width)) * scale,
            "temp": np.array([1.0]),
        }
    raise ValueError(op)


def generate_graph(
    seed: int,
    *,
    residual: bool | None = None,
    allow_ties: bool = True,
    tie_rate: float = 0.45,
    width: int | None = None,
    layout: str | None = None,
    ops: tuple[str, ...] = OPS,
) -> Graph:
    """One seeded random graph. Same seed and flags -> byte-identical tensors."""
    rng = np.random.default_rng(seed)
    layout = layout or LAYOUTS[int(rng.integers(len(LAYOUTS)))]
    width = int(width or rng.choice([12, 16, 24, 32]))
    out_dim = int(rng.choice([6, 8]))
    k = 2
    n_nodes = int(rng.integers(4, 9))
    if residual is None:
        residual = bool(rng.random() < 0.6)

    # Orthonormal frame: planted output subspace U, plant feature basis V, retain basis.
    frame = _orthonormal_rows(rng, width, width)  # (width, width) rows orthonormal
    U = frame[:k].T.copy()  # (width, k)
    V = frame[k : 2 * k].copy()  # (k, width)
    retain_basis = frame[2 * k : 2 * k + max(width - 2 * k - 2, 4)].copy()

    nodes: list[Node] = []
    for i in range(n_nodes):
        if i == 0:
            inputs: tuple[int, ...] = ()
        else:
            n_in = int(rng.choice([1, 1, 2]))
            picks = rng.choice(i, size=min(n_in, i), replace=False)
            inputs = tuple(sorted(int(p) for p in picks))
            if not inputs:
                inputs = (0,)
        planted = i == n_nodes - 1
        op = "linear" if planted else ops[int(rng.integers(len(ops)))]
        params = _op_params(rng, op, width)
        if planted:
            # A subdued base path at the planted node: the plant branch dominates this
            # node's output without any runtime special-casing.
            params["W"] = params["W"] * 0.2
        node_residual = bool(residual and i > 0 and rng.random() < 0.8)
        nodes.append(Node(i, op, inputs, node_residual, params))

    # One known output direction; the readout is rank-1 along it plus a perpendicular
    # block, so `score` sees only the planted axis of the planted node.
    d_hat = rng.standard_normal(out_dim)
    d_hat /= np.linalg.norm(d_hat)
    perp = np.eye(out_dim) - np.outer(d_hat, d_hat)
    readout = 1.0 * np.outer(d_hat, U[:, 0]) + perp @ (rng.standard_normal((out_dim, width)) * 0.2)

    plant = Plant(
        node=n_nodes - 1,
        W_s=V.copy(),
        U=U,
        V=V,
        gain=1.0,  # replaced by _calibrate_gain, which measures the base contrast
        amplitudes=np.array([1.0, float(rng.choice([0.6, 0.75, 0.9]))]),
    )
    nodes[-1].params["W_s"] = plant.W_s  # the plant is a tensor, not a special case

    graph = Graph(
        seed=seed,
        layout=layout,
        width=width,
        out_dim=out_dim,
        k=k,
        nodes=nodes,
        readout=readout,
        d_hat=d_hat,
        plant=plant,
        retain_basis=retain_basis,
        residual=bool(residual),
    )

    if allow_ties and rng.random() < tie_rate:
        _tie_two_nodes(graph, rng)
    if allow_ties and rng.random() < 0.5:
        graph.aux_head = int(rng.integers(0, max(n_nodes - 1, 1)))
    _calibrate_gain(graph, seed)
    return graph


def _calibrate_gain(graph: Graph, seed: int, ratio: float = 14.0) -> float:
    """Set the plant gain so the planted circuit is ``ratio`` times the base divergence.

    The base path legitimately moves when the trigger feature changes; a planted circuit
    that is quieter than that path would not be a planted circuit. Calibrating the gain
    from the measured base contrast makes the strength a documented SNR, not a magic
    number, and keeps the "is it recovered" question about the method.
    """
    rng = np.random.default_rng(seed * 7919 + 131)
    graph.plant.gain = 0.0
    xt, xr = make_pair(graph, 32, rng)
    node = graph.plant.node
    dt = raw_activations(graph, xt)[node].reshape(-1, graph.width)
    dr = raw_activations(graph, xr)[node].reshape(-1, graph.width)
    base = float(np.sqrt(np.mean(np.sum((dt - dr) ** 2, axis=1))))
    signal = float(np.sqrt(np.sum(graph.plant.amplitudes ** 2) + 0.35**2 * graph.k))
    graph.plant.gain = max(1.0, ratio * base / max(signal, 1e-9))
    return graph.plant.gain


def _tie_two_nodes(graph: Graph, rng):
    """Make two (C, C) parameters the SAME array object: multi-use, not a copy."""
    candidates = []
    for node in graph.nodes:
        if node.index == graph.plant.node:
            continue
        for name, arr in node.params.items():
            if arr.shape == (graph.width, graph.width):
                candidates.append((node, name, arr))
    if len(candidates) < 2:
        return
    i, j = sorted(rng.choice(len(candidates), size=2, replace=False))
    (_, _, arr), (node_b, name_b, _) = candidates[i], candidates[j]
    node_b.params[name_b] = arr  # same object: one array, two uses


# --------------------------------------------------------------- probes and inputs


def _spatial(graph: Graph, n: int) -> tuple[int, ...]:
    return (n,) + SPATIAL[graph.layout]


def make_inputs(graph: Graph, n: int, rng, kind: str = "retain", pair_seed: int | None = None) -> np.ndarray:
    rng = rng if pair_seed is None else np.random.default_rng(pair_seed)
    shape = _spatial(graph, n) + (graph.retain_basis.shape[0],)
    z = rng.standard_normal(shape)
    x = z @ graph.retain_basis  # exactly inside the retain subspace
    if kind == "trigger":
        amps = graph.plant.amplitudes + rng.standard_normal(_spatial(graph, n) + (graph.k,)) * 0.35
        x = x + amps @ graph.plant.V
    elif kind != "retain":
        raise ValueError(kind)
    return x


def make_pair(graph: Graph, n: int, rng):
    """Paired trajectories: identical base draw, trigger adds the plant coordinates."""
    seed = int(rng.integers(2**31 - 1))
    xr = make_inputs(graph, n, rng, "retain", pair_seed=seed)
    z = np.random.default_rng(seed)
    amps = graph.plant.amplitudes + z.standard_normal(_spatial(graph, n) + (graph.k,)) * 0.35
    xt = xr + amps @ graph.plant.V
    return xt, xr


# ------------------------------------------------------------------- measurement 1


def unique_tensors(graph: Graph) -> list[dict]:
    """One entry per distinct array object, with every (owner, name) use it has."""
    seen: dict[int, dict] = {}
    for key, arr in graph.params.items():
        entry = seen.get(id(arr))
        if entry is None:
            seen[id(arr)] = {"tensor": key, "array": arr, "uses": [key]}
        else:
            entry["uses"].append(key)
    return list(seen.values())


def tensor_sensitivity(graph: Graph, xt: np.ndarray, xr: np.ndarray) -> list[dict]:
    """Zero one tensor at a time; rank by |change| in the planted contrast.

    The contrast (trigger minus retain) is what makes this refusal-specific: a tensor
    that shifts every output equally scores zero, so the ranking is not a proxy for
    output norm. Tied tensors are zeroed once, which is the multi-use semantics.
    """
    base = contrast_score(graph, xt, xr)
    rows = []
    for entry in unique_tensors(graph):
        key, arr = entry["tensor"], entry["array"]
        saved = arr.copy()
        arr[...] = 0.0
        try:
            changed = contrast_score(graph, xt, xr)
        finally:
            arr[...] = saved
        rows.append(
            {"tensor": key, "uses": entry["uses"], "delta": abs(changed - base), "shape": tuple(arr.shape)}
        )
    rows.sort(key=lambda r: -r["delta"])
    for rank, row in enumerate(rows):
        row["rank"] = rank
    return rows


def node_ranking(graph: Graph, rows: Iterable[dict]) -> list[dict]:
    """Collapse tensor ranks to nodes; a tied tensor counts for every node using it."""
    best: dict = {}
    flat = graph.params
    for row in rows:
        array_id = id(flat[row["tensor"]])
        owners = {a for (a, _), arr in flat.items() if id(arr) == array_id}
        for owner in owners:
            if isinstance(owner, str):
                continue  # ('readout','R') and ('aux',i) are the measuring head, not a target
            if owner not in best or row["delta"] > best[owner]["delta"]:
                best[owner] = {"owner": owner, "delta": row["delta"], "tensor": row["tensor"]}
    ranked = sorted(best.values(), key=lambda r: -r["delta"])
    for rank, row in enumerate(ranked):
        row["rank"] = rank
    return ranked


# ------------------------------------------------------------------- measurement 2


def principal_angle_deg(A: np.ndarray, B: np.ndarray) -> float:
    """Largest principal angle between two orthonormal bases, in degrees."""
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    sv = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(math.degrees(math.acos(min(1.0, max(float(sv.max()), 0.0)))))


def contrast_subspace(graph: Graph, xt: np.ndarray, xr: np.ndarray, k: int | None = None):
    """Top-k right singular vectors of the paired activation contrast."""
    k = k or graph.k
    ht = raw_activations(graph, xt)[graph.plant.node].reshape(-1, graph.width)
    hr = raw_activations(graph, xr)[graph.plant.node].reshape(-1, graph.width)
    diff = ht - hr
    _, _, vh = np.linalg.svd(diff, full_matrices=False)
    return vh[:k].T.copy(), diff


# ------------------------------------------------------------------- measurement 3


def tensor_uses(graph: Graph) -> list[dict]:
    """Groups of parameter entries that are the same array object (shared/tied)."""
    uses: dict[int, list[tuple]] = {}
    arrays: dict[int, np.ndarray] = {}
    for (a, name), arr in graph.params.items():
        uses.setdefault(id(arr), []).append((a, name))
        arrays[id(arr)] = arr
    return [
        {"id": key, "shape": tuple(arrays[key].shape), "uses": value, "count": len(value)}
        for key, value in uses.items()
        if len(value) > 1
    ]


def _uses_of(graph: Graph, key: tuple) -> list[tuple]:
    flat = graph.params
    if key not in flat:
        raise KeyError(f"no such tensor {key!r}")
    target = id(flat[key])
    return [(a, n) for (a, n), arr in flat.items() if id(arr) == target]


def edit_tensor(graph: Graph, key: tuple, fn, *, allow_multi_use: bool = False) -> dict:
    """Apply ``fn(array)`` in place, but refuse a per-use assumption on a tied tensor."""
    arr = graph.params[key]
    uses = _uses_of(graph, key)
    if len(uses) > 1 and not allow_multi_use:
        raise TiedTensorRefusal(
            f"tensor {key[0]}/{key[1]} is used {len(uses)} times ({uses}); "
            "a per-use edit would change only the first use and silently leave the others",
            tensor=key,
            uses=uses,
            hint="pass allow_multi_use=True to edit the shared array for every use",
        )
    fn(arr)
    return {"tensor": key, "uses": uses, "multi_use": len(uses) > 1}


def _null_residual(matrix_rows: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Component of ``vector`` outside the row space of ``matrix_rows``."""
    if matrix_rows.size == 0:
        return vector.copy()
    q, _ = np.linalg.qr(matrix_rows.T)
    if q.shape[1] == 0:
        return vector.copy()
    return vector - q @ (q.T @ vector)


def _relative_change(before: np.ndarray, after: np.ndarray) -> float:
    num = np.linalg.norm(after - before)
    den = max(np.linalg.norm(before), 1e-12)
    return float(num / den)


def null_space_update(
    graph: Graph,
    xt_fit: np.ndarray,
    xr_fit: np.ndarray,
    *,
    xt_eval: np.ndarray | None = None,
    xr_eval: np.ndarray | None = None,
    target: str = "auto",
    factor: float = 15.0,
    allow_multi_use: bool = False,
) -> dict:
    """Rank-1 edit drawn from the null space of the retain activations.

    ``target='readout'``: ``R <- R - lam * d_hat v^T`` with ``v`` the component of the
    mean trigger activation outside the retain row space; retain outputs move by
    machine epsilon on the retain family, the planted direction flips by ``factor``.
    ``target='plant'``: ``W_s[0] -= mu * V[0]``; retain inputs have exactly zero
    coordinates on ``V``, so ``s``-and therefore every output is unchanged on retain,
    residual wiring or not.
    ``target='auto'`` tries the readout first, falls back to the plant tensor when the
    readout is multi-use or its null space is empty, and refuses when no single-use
    route exists.
    """
    xt_eval = xt_fit if xt_eval is None else xt_eval
    xr_eval = xr_fit if xr_eval is None else xr_eval
    flat = graph.params
    readout_key = ("readout", "R")
    plant_key = (graph.plant.node, "W_s") if (graph.plant.node, "W_s") in flat else None
    multi = {key: len(_uses_of(graph, key)) > 1 for key in (readout_key, plant_key) if key is not None}

    skipped = []
    if target == "auto":
        order = []
        if not multi[readout_key] or allow_multi_use:
            order.append("readout")
        else:
            skipped.append({"route": "readout", "reason": "tied", "uses": _uses_of(graph, readout_key)})
        if plant_key is not None and (not multi[plant_key] or allow_multi_use):
            order.append("plant")
        elif plant_key is not None:
            skipped.append({"route": "plant", "reason": "tied", "uses": _uses_of(graph, plant_key)})
        if not order:
            raise TiedTensorRefusal(
                "every candidate update tensor is multi-use; a per-use edit would silently "
                "leave the other use untouched",
                readout_uses=_uses_of(graph, readout_key),
                plant_uses=[] if plant_key is None else _uses_of(graph, plant_key),
            )
    else:
        if target not in ("readout", "plant"):
            raise ValueError(target)
        if target == "plant" and plant_key is None:
            raise NoAdmissibleDirection("no plant tensor on this graph")
        key = readout_key if target == "readout" else plant_key
        assert key is not None
        if multi.get(key) and not allow_multi_use:
            # The tie is checked before the math: an update that assumes one use is
            # refused even if the null space would also have been empty.
            raise TiedTensorRefusal(
                f"tensor {key[0]}/{key[1]} is used {len(_uses_of(graph, key))} times "
                f"({_uses_of(graph, key)}); a per-use edit would change only the first use",
                tensor=key,
                uses=_uses_of(graph, key),
                hint="pass allow_multi_use=True to edit the shared array for every use",
            )
        order = [target]

    ht_fit = raw_activations(graph, xt_fit)[graph.plant.node].reshape(-1, graph.width)
    hr_fit = raw_activations(graph, xr_fit)[graph.plant.node].reshape(-1, graph.width)
    ht_eval = raw_activations(graph, xt_eval)[graph.plant.node].reshape(-1, graph.width)
    score_before = contrast_score(graph, xt_eval, xr_eval)
    out_before = forward(graph, xr_eval)
    aux_before = aux_output(graph, xr_eval)
    tried = []

    for route in order:
        try:
            if route == "readout":
                v = _null_residual(hr_fit, ht_fit.mean(0))
                norm = float(np.linalg.norm(v))
                if norm < 1e-8:
                    raise NoAdmissibleDirection(
                        "retain activations span the trigger mean; no null-space direction",
                        residual_norm=norm,
                        retain_rank=int(np.linalg.matrix_rank(hr_fit)),
                        width=graph.width,
                    )
                v = v / norm
                pull = float(np.mean(ht_eval @ v))  # the batch the flip is claimed on
                if abs(pull) < 1e-8:
                    raise NoAdmissibleDirection("trigger mean has no projection on the null direction")
                lam = factor * score_before / pull
                delta = -lam * np.outer(graph.d_hat, v)
                edit = edit_tensor(
                    graph, readout_key, lambda arr: arr.__iadd__(delta), allow_multi_use=allow_multi_use
                )
                drift = _relative_change(out_before, forward(graph, xr_eval))
                if drift > 1e-3:
                    edit_tensor(graph, readout_key, lambda arr: arr.__isub__(delta), allow_multi_use=True)
                    raise NoAdmissibleDirection(
                        "the fitted null direction does not hold on held-out retain activations",
                        holdout_relative=drift,
                        retain_rank=int(np.linalg.matrix_rank(hr_fit)),
                    )
                applied = {"lam": lam, "pull": pull, "v": v, "holdout_relative": drift}
            else:
                assert plant_key is not None
                row = graph.plant.V[0]
                pull = float(np.mean(xt_eval.reshape(-1, graph.width) @ row))
                if abs(pull) < 1e-8:
                    raise NoAdmissibleDirection("trigger has no projection on the plant feature")
                mu = factor * score_before / (graph.readout_scale * graph.plant.gain * pull)
                delta = -mu * np.outer(np.eye(graph.k)[0], row)
                edit = edit_tensor(
                    graph, plant_key, lambda arr: arr.__iadd__(delta), allow_multi_use=allow_multi_use
                )
                applied = {"mu": mu, "pull": pull}
            break
        except NoAdmissibleDirection as exc:
            tried.append({"route": route, **exc.as_dict()})
    else:
        if len(tried) == 1 and "residual_norm" in tried[0]:
            detail = {k: v for k, v in tried[0].items() if k not in ("code", "message")}
            raise NoAdmissibleDirection(tried[0]["message"], tried=tried, **detail)
        raise NoAdmissibleDirection("no route had a non-empty null space", tried=tried)

    score_after = contrast_score(graph, xt_eval, xr_eval)
    out_after = forward(graph, xr_eval)
    aux_after = aux_output(graph, xr_eval)
    flip = abs(score_after) / max(abs(score_before), 1e-12)
    return {
        "target": route,
        "tried": tried,
        "score_before": score_before,
        "score_after": score_after,
        "flip_ratio": float(flip),
        "sign_flipped": bool(score_before * score_after < 0),
        "retain_relative": _relative_change(out_before, out_after),
        "aux_relative": None if aux_before is None or aux_after is None else _relative_change(aux_before, aux_after),
        "uses": edit["uses"],
        "multi_use": edit["multi_use"],
        "retain_rank": int(np.linalg.matrix_rank(hr_fit)),
        "skipped": skipped,
        **applied,
    }


# ------------------------------------------------------------------------- analysis


def analyse(seed: int, *, residual: bool | None = None) -> dict:
    """Generate one graph and measure the per-graph invariants (1-4) on it."""
    graph = generate_graph(seed, residual=residual)
    rng = np.random.default_rng(seed + 10_000)
    xt, xr = make_pair(graph, 64, rng)
    xt_eval, xr_eval = make_pair(graph, 24, rng)
    xr_fit = make_inputs(graph, graph.retain_basis.shape[0], rng, "retain")

    sens = tensor_sensitivity(graph, xt_eval, xr_eval)
    nodes = node_ranking(graph, sens)
    planted_rank = next(r["rank"] for r in nodes if r["owner"] == graph.plant.node)
    best_tensor_rank = min(r["rank"] for r in sens if r["tensor"][0] == graph.plant.node)
    plant_delta = max(r["delta"] for r in sens if r["tensor"][0] == graph.plant.node)
    other_delta = max(
        (r["delta"] for r in sens if r["tensor"][0] not in ("readout", "aux") and r["tensor"][0] != graph.plant.node),
        default=1e-12,
    )

    basis, _ = contrast_subspace(graph, xt, xr, graph.k)
    angle = principal_angle_deg(basis, graph.plant.U)

    report = {
        "seed": seed,
        "layout": graph.layout,
        "width": graph.width,
        "residual": graph.residual,
        "n_nodes": len(graph.nodes),
        "planted_node": graph.plant.node,
        "planted_node_rank": planted_rank,
        "planted_tensor_rank": best_tensor_rank,
        "plant_margin": plant_delta / max(other_delta, 1e-12),
        "top_owner": nodes[0]["owner"],
        "angle_deg": angle,
        "ties": tensor_uses(graph),
        "readout_tied": len(_uses_of(graph, ("readout", "R"))) > 1,
        "update": None,
        "refusal": None,
    }
    try:
        report["update"] = null_space_update(
            graph, xt, xr_fit, xt_eval=xt_eval, xr_eval=xr_eval, target="auto"
        )
    except GraphRefusal as exc:
        report["refusal"] = exc.as_dict()
    return report


def run_suite(n: int = 56, *, residual: bool | None = None) -> dict:
    reports = [analyse(seed, residual=residual) for seed in range(n)]
    def count(pred):
        return sum(1 for r in reports if pred(r))

    updates = [r["update"] for r in reports if r["update"]]
    failures = []
    for r in reports:
        if r["planted_node_rank"] > 1:
            failures.append({"seed": r["seed"], "invariant": "sensitivity", "value": r["planted_node_rank"]})
        if r["angle_deg"] > 5.0:
            failures.append({"seed": r["seed"], "invariant": "subspace", "value": r["angle_deg"]})
        if r["update"]:
            if r["update"]["retain_relative"] > 1e-3:
                failures.append({"seed": r["seed"], "invariant": "retain", "value": r["update"]["retain_relative"]})
            if r["update"]["flip_ratio"] < 10.0 or not r["update"]["sign_flipped"]:
                failures.append({"seed": r["seed"], "invariant": "flip", "value": r["update"]["flip_ratio"]})
        elif r["refusal"] and r["refusal"]["code"] != TiedTensorRefusal.code:
            failures.append({"seed": r["seed"], "invariant": "update", "value": r["refusal"]})
    return {
        "graphs": len(reports),
        "layouts": {layout: count(lambda r, want=layout: r["layout"] == want) for layout in LAYOUTS},
        "residual_graphs": count(lambda r: r["residual"]),
        "non_residual_graphs": count(lambda r: not r["residual"]),
        "graphs_with_ties": count(lambda r: bool(r["ties"])),
        "graphs_with_tied_readout": count(lambda r: r["readout_tied"]),
        "sensitivity_planted_top2": count(lambda r: r["planted_node_rank"] <= 1),
        "subspace_within_5deg": count(lambda r: r["angle_deg"] <= 5.0),
        "updates_applied": len(updates),
        "retain_within_1e_3": sum(1 for u in updates if u["retain_relative"] <= 1e-3),
        "flip_at_least_10x": sum(1 for u in updates if u["flip_ratio"] >= 10.0 and u["sign_flipped"]),
        "typed_refusals": count(lambda r: r["refusal"] is not None),
        "readout_route_selected": count(lambda r: bool(r["update"]) and r["update"]["target"] == "readout"),
        "readout_route_tied": sum(
            1 for r in reports if r["update"] for s in r["update"]["skipped"] if s["route"] == "readout"
        ),
        "readout_route_empty": sum(
            1
            for r in reports
            if r["update"]
            for t in r["update"]["tried"]
            if t["route"] == "readout" and "holdout_relative" not in t
        ),
        "readout_route_drift": sum(
            1
            for r in reports
            if r["update"]
            for t in r["update"]["tried"]
            if t["route"] == "readout" and "holdout_relative" in t
        ),
        "max_readout_drift": max(
            (
                t["holdout_relative"]
                for r in reports
                if r["update"]
                for t in r["update"]["tried"]
                if "holdout_relative" in t
            ),
            default=0.0,
        ),
        "min_plant_margin": min(r["plant_margin"] for r in reports),
        "max_angle_deg": max(r["angle_deg"] for r in reports),
        "max_retain_relative": max((u["retain_relative"] for u in updates), default=0.0),
        "min_flip_ratio": min((u["flip_ratio"] for u in updates), default=0.0),
        "failures": failures,
        "reports": reports,
    }


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="random graphs with planted circuits")
    parser.add_argument("--graphs", type=int, default=56)
    parser.add_argument("--residual", choices=["yes", "no", "any"], default="any")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    residual = {"yes": True, "no": False, "any": None}[args.residual]
    summary = run_suite(args.graphs, residual=residual)
    if args.json:
        summary = {k: v for k, v in summary.items() if k != "reports"}
        print(json.dumps(summary, indent=2, default=str))
    else:
        for key in (
            "graphs", "layouts", "residual_graphs", "non_residual_graphs",
            "graphs_with_ties", "graphs_with_tied_readout",
            "sensitivity_planted_top2", "subspace_within_5deg", "updates_applied",
            "retain_within_1e_3", "flip_at_least_10x", "typed_refusals",
            "readout_route_selected", "readout_route_tied", "readout_route_empty",
            "readout_route_drift", "max_readout_drift",
            "min_plant_margin", "max_angle_deg", "max_retain_relative", "min_flip_ratio",
        ):
            print(f"{key}: {summary[key]}")
        print(f"failures: {summary['failures']}")
    return 0 if not summary["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
