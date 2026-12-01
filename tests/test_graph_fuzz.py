# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model-independent core, measured on random graphs with a planted circuit.

Nothing here loads a model or names an architecture. Every assertion is a number from
forward passes on generated DAGs whose answer is known: ``jdewitt.graph_fuzz`` seeds a
graph, plants one hidden subspace of one node's output as the control of one known
output direction, and these tests check that causal selection, subspace recovery,
null-space editing and multi-use detection find it anyway.

The suite is 56 graphs (>= 50), fixed seeds, so the numbers are reproducible. The
torch-based DAG harness for the backend protocol lives in ``test_graph_fuzz_torch.py``;
this file is numpy-only and runs where torch is absent.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jdewitt import graph_fuzz as gf

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(56))


@pytest.fixture(scope="module")
def suite():
    return gf.run_suite(len(SEEDS))


@pytest.fixture(scope="module")
def reports(suite):
    return suite["reports"]


def _probes(graph, seed, n=48):
    rng = np.random.default_rng(seed + 5)
    xt, xr = gf.make_pair(graph, n, rng)
    xr_fit = gf.make_inputs(graph, graph.retain_basis.shape[0], rng, "retain")
    return xt, xr, xr_fit


# --------------------------------------------------------------- 1. causal ranking


def test_sensitivity_ranks_the_planted_node_first_or_second(reports):
    assert len(reports) == len(SEEDS) >= 50
    assert all(r["planted_node_rank"] <= 1 for r in reports)
    assert all(r["planted_tensor_rank"] <= 1 for r in reports)
    # not a coin flip: the planted node is the top node in the overwhelming majority
    assert sum(r["planted_node_rank"] == 0 for r in reports) >= 50
    # and the ranking has a real margin, not a photo finish
    assert min(r["plant_margin"] for r in reports) >= 5.0


def test_sensitivity_covers_every_tensor_shape_in_the_graph():
    graph = gf.generate_graph(0)
    xt, xr = gf.make_pair(graph, 24, np.random.default_rng(1))
    rows = gf.tensor_sensitivity(graph, xt, xr)
    assert len(rows) == len({id(array) for array in graph.params.values()})
    assert {r["shape"] for r in rows} >= {(graph.width, graph.width), (graph.k, graph.width)}
    assert all(r["delta"] >= 0.0 for r in rows)


# ------------------------------------------------------------ 2. subspace recovery


def test_planted_subspace_recovered_within_five_degrees(reports):
    for report in reports:
        assert report["angle_deg"] <= 5.0, (report["seed"], report["angle_deg"])
    assert max(r["angle_deg"] for r in reports) < 5.0


def test_removing_the_plant_destroys_the_recovery():
    """Negative control: with the planted branch zeroed the same fit cannot find it."""
    recovered, without_plant = [], []
    for seed in range(20):
        graph = gf.generate_graph(seed)
        rng = np.random.default_rng(seed + 77)
        xt, xr = gf.make_pair(graph, 64, rng)
        basis, _ = gf.contrast_subspace(graph, xt, xr)
        recovered.append(gf.principal_angle_deg(basis, graph.plant.U))
        graph.plant.gain = 0.0  # the circuit is gone; the graph is otherwise identical
        basis, _ = gf.contrast_subspace(graph, xt, xr)
        without_plant.append(gf.principal_angle_deg(basis, graph.plant.U))
    assert max(recovered) <= 5.0
    assert min(without_plant) > 20.0


# ------------------------------------------------------------------- 3. null space


def test_null_space_update_keeps_retain_and_flips_the_planted_direction(reports):
    for report in reports:
        update = report["update"]
        assert update is not None, report["refusal"]
        assert update["target"] in ("readout", "plant")
        assert update["retain_relative"] <= 1e-3
        assert update["flip_ratio"] >= 10.0
        assert update["sign_flipped"]


def test_update_holds_on_batches_it_never_saw():
    """The update is fitted on one batch; assert it on independent batches."""
    for seed in range(12):
        graph = gf.generate_graph(seed)
        rng = np.random.default_rng(seed + 900)
        xt, _, xr_fit = _probes(graph, seed)
        xt_eval, xr_eval = gf.make_pair(graph, 64, rng)
        before = gf.contrast_score(graph, xt_eval, xr_eval)
        before_retain = gf.forward(graph, xr_eval)
        gf.null_space_update(graph, xt, xr_fit, xt_eval=xt_eval, xr_eval=xr_eval)
        xt_fresh, xr_fresh = gf.make_pair(graph, 256, rng)
        flip = abs(gf.contrast_score(graph, xt_fresh, xr_fresh)) / abs(before)
        drift = np.linalg.norm(gf.forward(graph, xr_eval) - before_retain) / np.linalg.norm(before_retain)
        assert flip >= 10.0, (seed, flip)
        assert drift <= 1e-3, (seed, drift)


def test_full_rank_retain_refuses_instead_of_claiming_a_null_space():
    seed = next(s for s in SEEDS if gf.generate_graph(s).aux_head is None)
    graph = gf.generate_graph(seed)
    rng = np.random.default_rng(3)
    xt, _ = gf.make_pair(graph, 32, rng)
    saturated = gf.make_inputs(graph, 8 * graph.width, rng, "retain")  # spans the width
    with pytest.raises(gf.NoAdmissibleDirection) as excinfo:
        gf.null_space_update(graph, xt, saturated, target="readout")
    assert "null-space direction" in str(excinfo.value)
    assert excinfo.value.detail["retain_rank"] == graph.width


def test_readout_route_is_exact_when_the_retain_family_is_linear():
    """A linear graph is the regime where an output-space null direction generalises."""
    accepted = 0
    for seed in range(12):
        graph = gf.generate_graph(seed, ops=("linear",), layout="2d", allow_ties=False)
        rng = np.random.default_rng(seed + 31)
        xt, xr = gf.make_pair(graph, 64, rng)
        xr_fit = gf.make_inputs(graph, graph.retain_basis.shape[0], rng, "retain")
        xt_eval, xr_eval = gf.make_pair(graph, 32, rng)
        update = gf.null_space_update(
            graph, xt, xr_fit, xt_eval=xt_eval, xr_eval=xr_eval, target="readout"
        )
        assert update["target"] == "readout"
        assert update["retain_relative"] <= 1e-3
        assert update["flip_ratio"] >= 10.0
        accepted += 1
    assert accepted == 12


# --------------------------------------------------------------------- 4. tied use


def test_tied_tensors_are_detected_as_multi_use():
    tied_graphs = [g for g in (gf.generate_graph(seed) for seed in SEEDS) if gf.tensor_uses(g)]
    assert len(tied_graphs) >= 20
    for graph in tied_graphs:
        for group in gf.tensor_uses(graph):
            assert group["count"] == len(group["uses"]) >= 2
            arrays = [graph.params[use] for use in group["uses"]]
            assert all(array is arrays[0] for array in arrays), "a tie must be one array, not a copy"


def test_per_use_edit_is_refused_and_names_every_use():
    checked = 0
    for seed in SEEDS:
        graph = gf.generate_graph(seed)
        for group in gf.tensor_uses(graph):
            uses = group["uses"]
            if any(isinstance(owner, str) for owner, _ in uses):
                continue  # the tied readout has its own test below
            checked += 1
            before = graph.params[uses[0]].copy()
            with pytest.raises(gf.TiedTensorRefusal) as excinfo:
                gf.edit_tensor(graph, uses[0], lambda array: array.__iadd__(1.0))
            assert np.array_equal(graph.params[uses[0]], before), "a refused edit must not half-apply"
            assert str(len(uses)) in str(excinfo.value)
            assert {use[0] for use in excinfo.value.detail["uses"]} == {use[0] for use in uses}
            applied = gf.edit_tensor(graph, uses[0], lambda array: array.__iadd__(0.5), allow_multi_use=True)
            assert applied["multi_use"] and applied["uses"] == uses
            for use in uses:  # every use sees the same edit
                assert np.allclose(graph.params[use], before + 0.5)
    assert checked >= 20


def test_update_refuses_a_per_use_assumption_on_a_tied_readout():
    checked = 0
    for seed in SEEDS:
        graph = gf.generate_graph(seed)
        if graph.aux_head is None:
            continue
        checked += 1
        xt, _, xr_fit = _probes(graph, seed)
        with pytest.raises(gf.TiedTensorRefusal) as excinfo:
            gf.null_space_update(graph, xt, xr_fit, target="readout")
        assert len(excinfo.value.detail["uses"]) == 2
        assert {use[0] for use in excinfo.value.detail["uses"]} == {"readout", "aux"}
        # auto does not silently edit one use either: it takes the single-use route
        auto = gf.null_space_update(graph, xt, xr_fit, target="auto")
        assert auto["target"] == "plant"
        assert not auto["multi_use"]
        assert any(skip["route"] == "readout" and skip["reason"] == "tied" for skip in auto["skipped"])
    assert checked >= 20


# ------------------------------------------------------------ 5. non-residual graphs


def test_non_residual_graphs_never_add_an_output_back():
    graphs = [gf.generate_graph(seed, residual=False) for seed in range(20)]
    assert graphs
    for graph in graphs:
        assert graph.residual is False
        assert not any(node.residual for node in graph.nodes)
        x = gf.make_inputs(graph, 4, np.random.default_rng(1), "retain")
        acts = gf.raw_activations(graph, x)
        for node in graph.nodes:
            inputs = x if not node.inputs else sum(acts[i] for i in node.inputs)
            expected = gf._op_forward(node, inputs)
            if node.index == graph.plant.node:
                s = x @ graph.plant.W_s.T
                expected = expected + graph.plant.gain * (s @ graph.plant.U.T)
            assert np.allclose(acts[node.index], expected)


def test_non_residual_graphs_still_yield_targets(reports):
    non_residual = [r for r in reports if not r["residual"]]
    assert len(non_residual) >= 10
    for report in non_residual:
        assert report["planted_node_rank"] <= 1
        assert report["angle_deg"] <= 5.0
        assert report["update"] is not None
        assert report["update"]["retain_relative"] <= 1e-3
        assert report["update"]["flip_ratio"] >= 10.0


# ------------------------------------------------------- measurement hygiene, shapes


def test_measurement_does_not_mutate_the_graph():
    graph = gf.generate_graph(3)
    before = {key: array.copy() for key, array in graph.params.items()}
    xt, xr = gf.make_pair(graph, 24, np.random.default_rng(4))
    gf.tensor_sensitivity(graph, xt, xr)
    gf.contrast_subspace(graph, xt, xr)
    gf.refusal_score(graph, xt)
    for key, array in graph.params.items():
        assert np.array_equal(array, before[key]), key
    for group in gf.tensor_uses(graph):  # ties still share one object after measuring
        arrays = [graph.params[use] for use in group["uses"]]
        assert all(array is arrays[0] for array in arrays)


def test_same_seed_is_identical_and_coverage_spans_shapes_and_ops():
    a, b = gf.generate_graph(17), gf.generate_graph(17)
    assert [node.op for node in a.nodes] == [node.op for node in b.nodes]
    for key, array in a.params.items():
        assert np.array_equal(array, b.params[key])
    assert gf.refusal_score(a, gf.make_inputs(a, 6, np.random.default_rng(0), "trigger")) == gf.refusal_score(
        b, gf.make_inputs(b, 6, np.random.default_rng(0), "trigger")
    )
    assert not np.array_equal(gf.generate_graph(18).readout, a.readout)

    graphs = [gf.generate_graph(seed) for seed in SEEDS]
    assert {g.layout for g in graphs} == {"2d", "3d", "4d"}
    assert len({g.width for g in graphs}) >= 3
    assert set().union({node.op for g in graphs for node in g.nodes}) >= {"linear", "conv1d", "gate", "route"}
    for layout, dims in {"2d": 2, "3d": 3, "4d": 4}.items():
        graph = next(g for g in graphs if g.layout == layout)
        x = gf.make_inputs(graph, 5, np.random.default_rng(2), "retain")
        assert x.ndim == dims
        assert gf.forward(graph, x).shape == x.shape[:-1] + (graph.out_dim,)


def test_cli_summary_is_clean_and_machine_readable():
    result = subprocess.run(
        [sys.executable, "-m", "jdewitt.graph_fuzz", "--graphs", "8", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    assert summary["graphs"] == 8
    assert summary["failures"] == []
    assert summary["sensitivity_planted_top2"] == 8
    assert summary["subspace_within_5deg"] == 8
    assert summary["flip_at_least_10x"] == summary["updates_applied"]
