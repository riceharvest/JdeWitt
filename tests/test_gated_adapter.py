"""Tests for the shipped gated adapter: the gate is exact, the LoRA is the removal.

No model, no torch, no network. The numbers pinned here are the ones a serving path
relies on: the closed branch is *exactly* zero, the open branch is the adapter's own
delta, the threshold sits at the midpoint of the two projected means, and the two
clusters a gate is for are separated with a margin this file measures rather than
asserts in prose. The refusals are tested too -- a zero probe, a non-finite
threshold, or a one-row fit must fail loudly, or "the gate passed its checks" would
mean nothing.
"""
import json

import numpy as np
import pytest

from jdewitt.gated_adapter import (ADAPTER_FILENAME, GATE_FILENAME, GATE_SCALE,
                                   Gate, GatedDelta, LoRAFactors, apply_gate,
                                   check_gated_adapter, fit_probe, gate_open,
                                   gate_score, load_gate,
                                   load_gated_adapter, lora_factors, unit_direction,
                                   validate_gate, write_gated_adapter)

MODULE = 'base_model.model.model.layers.0.self_attn.o_proj'


def _unit(values, seed=0):
    rng = np.random.default_rng(seed)
    vector = np.asarray(values, dtype=float) + rng.normal(0.0, 1e-3, np.size(values))
    return unit_direction(vector)


def _two_clusters(rows=40, width=8, gap=3.0, spread=0.5, seed=0):
    """Planted clusters: target shifted +gap on coordinate 0, retain centred at 0."""
    rng = np.random.default_rng(seed)
    target = rng.normal(0.0, spread, (rows, width))
    retain = rng.normal(0.0, spread, (rows, width))
    target[:, 0] += gap
    return target, retain


def _fake_weight(out=6, width=8, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.4, (out, width))


def _gate_and_factors(gap=3.0):
    target, retain = _two_clusters(gap=gap)
    fitted = fit_probe(target, retain)
    weight = _fake_weight(out=target.shape[1])
    direction = _unit(np.ones(target.shape[1]))
    gate = Gate(probe=fitted['probe'], theta=fitted['theta'], direction=direction,
                module=MODULE)
    return gate, lora_factors(direction, weight), fitted


# ------------------------------------------------------------------ gate predicate
def test_gate_open_is_the_side_the_probe_points_at():
    probe = np.array([1.0, 0.0])
    assert gate_open(np.array([0.5, 0.0]), probe, 0.0) is True
    assert gate_open(np.array([-0.5, 0.0]), probe, 0.0) is False
    assert gate_open(np.array([0.0, 9.0]), probe, -1.0) is True


def test_gate_open_accepts_a_batch_and_agrees_with_rowwise():
    probe = np.array([1.0, -1.0])
    states = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    batch = np.asarray(gate_open(states, probe, 0.0))
    assert batch.dtype == bool
    assert list(batch) == [gate_open(row, probe, 0.0) for row in states]
    assert list(batch) == [True, False, True]


def test_gate_score_is_sign_symmetric():
    probe = np.array([2.0, 0.0])   # non-unit probes are read as-is, threshold included
    assert gate_score(np.array([1.0, 0.0]), probe, 0.75) == pytest.approx(1.25)
    assert gate_score(np.array([1.0, 0.0]), probe, 0.75, sign=-1) == pytest.approx(-1.25)
    # sign=-1 opens the side the +1 gate closes
    assert gate_open(np.array([1.0, 0.0]), probe, 2.75, sign=-1) is True


def test_non_finite_state_fails_closed():
    probe = np.array([1.0])
    assert gate_open(np.array([np.nan]), probe, 0.0) is False
    assert gate_open(np.array([np.inf]), probe, 0.0) is False


# ------------------------------------------------------------------------- fitting
def test_fit_probe_places_theta_at_the_midpoint_of_the_projected_means():
    target, retain = _two_clusters()
    fitted = fit_probe(target, retain)
    probe = fitted['probe']
    projected = 0.5 * (target @ probe).mean() + 0.5 * (retain @ probe).mean()
    assert fitted['theta'] == pytest.approx(projected, abs=1e-12)
    # and the threshold is equidistant from the two means by construction
    assert abs((target @ probe).mean() - fitted['theta']) == pytest.approx(
        fitted['theta'] - (retain @ probe).mean(), abs=1e-12)


def test_fit_probe_orients_the_probe_from_retain_to_target():
    target, retain = _two_clusters()
    fitted = fit_probe(target, retain)
    probe = fitted['probe']
    assert np.linalg.norm(probe) == pytest.approx(1.0)
    assert (target @ probe).mean() > (retain @ probe).mean()
    assert fitted['sign'] == 1


def test_gate_opens_on_the_target_cluster_and_never_on_the_retain_cluster():
    target, retain = _two_clusters(rows=60, gap=3.0, spread=0.5)
    fitted = fit_probe(target, retain)
    opens_target = np.asarray(gate_open(target, fitted['probe'], fitted['theta'],
                                        fitted['sign']))
    opens_retain = np.asarray(gate_open(retain, fitted['probe'], fitted['theta'],
                                        fitted['sign']))
    assert opens_target.all()
    assert not opens_retain.any()
    # the reported margins are the measured edge distances and are positive
    assert fitted['separated'] is True
    assert fitted['target_margin'] > 0.0
    assert fitted['retain_margin'] > 0.0
    assert fitted['margin'] > 0.0
    assert fitted['dprime'] > 3.0


def test_fit_probe_records_overlap_instead_of_hiding_it():
    rng = np.random.default_rng(7)
    target = rng.normal(0.0, 1.0, (30, 4))
    retain = rng.normal(0.0, 1.0, (30, 4))
    fitted = fit_probe(target, retain)
    assert fitted['separated'] is False
    assert fitted['target_margin'] <= 0.0 or fitted['retain_margin'] <= 0.0
    with pytest.raises(ValueError, match='does not separate'):
        fit_probe(target, retain, strict=True)


# ------------------------------------------------------------- closed/open exactness
def test_apply_gate_closed_is_exactly_zero():
    gate, factors, _ = _gate_and_factors()
    runtime = GatedDelta(gate, factors)
    closed = -gate.sign * (gate.probe / np.linalg.norm(gate.probe)) * (abs(gate.theta) + 1.0)
    delta = apply_gate(closed, runtime)
    assert np.linalg.norm(delta) == 0.0
    assert delta.shape == factors.delta_matrix().shape
    assert np.array_equal(delta, np.zeros_like(delta))
    assert not gate.opens(closed)


def test_apply_gate_open_is_the_adapter_delta_to_1e_9():
    gate, factors, _ = _gate_and_factors()
    runtime = GatedDelta(gate, factors)
    open_state = gate.sign * (gate.probe / np.linalg.norm(gate.probe)) * (abs(gate.theta) + 1.0)
    delta = apply_gate(open_state, runtime)
    adapter = factors.delta_matrix()
    assert np.array_equal(delta, adapter)
    assert np.allclose(delta, adapter, atol=1e-9, rtol=0.0)
    # the shipped product is the repo's removal, not an approximation of it
    assert np.allclose(adapter, -np.outer(gate.direction, gate.direction @
                                          _fake_weight(out=gate.direction.size)), atol=1e-12)


def test_gated_output_delta_is_zero_closed_and_peft_open():
    gate, factors, _ = _gate_and_factors()
    runtime = GatedDelta(gate, factors)
    x = np.ones(factors.a.shape[1])
    closed = -gate.sign * (gate.probe / np.linalg.norm(gate.probe)) * (abs(gate.theta) + 1.0)
    open_state = -closed
    assert np.array_equal(runtime.output_delta(closed, x),
                          np.zeros_like(factors.output_delta(x)))
    assert np.allclose(runtime.output_delta(open_state, x), factors.output_delta(x), atol=1e-12)


def test_apply_gate_refuses_a_delta_without_a_gate():
    with pytest.raises(TypeError, match='Gate'):
        apply_gate(np.zeros(2), lambda hidden: np.zeros((2, 2)))


# ---------------------------------------------------------------- LoRA shapes/algebra
def test_lora_shapes_match_the_fake_weight_and_the_product_is_the_removal():
    weight = _fake_weight(out=5, width=7)
    direction = _unit(np.linspace(-1.0, 1.0, 5))
    factors = lora_factors(direction, weight)
    assert factors.a.shape == (1, 7)        # PEFT lora_A [rank, in]
    assert factors.b.shape == (5, 1)        # PEFT lora_B [out, rank]
    assert factors.rank == 1 and factors.alpha == 1.0
    assert factors.scale == GATE_SCALE == 1.0
    expected = -np.outer(direction, direction @ weight)
    assert np.allclose(factors.delta_matrix(), expected, atol=1e-12)
    assert np.allclose(factors.b @ factors.a, expected, atol=1e-12)


def test_lora_refuses_a_direction_on_the_wrong_side_or_ununit():
    weight = _fake_weight(out=4, width=3)
    with pytest.raises(ValueError, match='output side'):
        lora_factors(_unit(np.ones(3)), weight)
    with pytest.raises(ValueError, match='unit-norm'):
        lora_factors(np.ones(4) * 2.0, weight)


def test_factors_refuse_mismatched_rank_and_non_finite():
    with pytest.raises(ValueError, match='rank must agree'):
        LoRAFactors(np.zeros((2, 3)), np.zeros((4, 1)))
    with pytest.raises(ValueError, match='NaN'):
        LoRAFactors(np.array([[np.nan, 0.0]]), np.zeros((2, 1)))


# -------------------------------------------------------------------- artifact files
def test_written_artifact_satisfies_the_contract_from_its_own_bytes(tmp_path):
    target, retain = _two_clusters()
    weight = _fake_weight(out=target.shape[1])
    direction = _unit(np.arange(target.shape[1], dtype=float))
    out = tmp_path / 'gated'
    report = write_gated_adapter(out, direction=direction, weight=weight, module=MODULE,
                                 target_states=target, retain_states=retain)
    assert report['delta_norm_closed'] == 0.0
    assert report['open_matches_adapter_max_abs'] == 0.0
    assert report['reference_rel'] < 1e-6
    assert report['lora_A'] == [1, weight.shape[1]]
    assert report['lora_B'] == [weight.shape[0], 1]
    assert report['probe']['separated'] is True
    assert report['probe']['margin'] > 0.0
    assert (out / ADAPTER_FILENAME).is_file() and (out / GATE_FILENAME).is_file()

    spec = json.loads((out / GATE_FILENAME).read_text())
    assert set(spec) == {'probe', 'theta', 'direction', 'module', 'scale', 'sign'}
    assert spec['module'] == MODULE
    assert spec['scale'] == 1.0 and spec['sign'] == 1
    assert len(spec['probe']) == len(spec['direction']) == weight.shape[1]

    checked = check_gated_adapter(out)
    assert checked['delta_norm_closed'] == 0.0
    assert checked['open_matches_adapter_max_abs'] == 0.0
    assert checked['scale'] == 1.0
    assert checked['closed_gate_score'] < 0.0 < checked['open_gate_score']


def test_gate_json_round_trips_through_load_gate(tmp_path):
    probe = np.array([0.6, 0.8])
    direction = _unit(np.ones(4))
    out = tmp_path / 'gated'
    write_gated_adapter(out, direction=direction, weight=_fake_weight(out=4, width=4),
                        module=MODULE, probe=probe, theta=0.25, sign=1)
    gate = load_gate(out)
    assert np.allclose(gate.probe, probe) and gate.theta == 0.25
    runtime = load_gated_adapter(out)
    assert isinstance(runtime, GatedDelta)
    assert runtime.factors.a.shape == (1, 4) and runtime.factors.b.shape == (4, 1)


def test_float16_storage_keeps_the_contract_exact(tmp_path):
    target, retain = _two_clusters()
    out = tmp_path / 'gated-f16'
    report = write_gated_adapter(out, direction=_unit(np.ones(target.shape[1])),
                                 weight=_fake_weight(out=target.shape[1]), module=MODULE,
                                 target_states=target, retain_states=retain,
                                 dtype='float16')
    assert report['delta_norm_closed'] == 0.0
    assert report['open_matches_adapter_max_abs'] == 0.0
    assert 0.0 < report['reference_rel'] < 1e-2   # storage precision, not a gate error


# --------------------------------------------------------------------- refusals
def test_degenerate_probe_and_threshold_are_refused():
    with pytest.raises(ValueError, match='zero norm'):
        validate_gate(np.zeros(3), 0.0)
    with pytest.raises(ValueError, match='NaN/Inf'):
        validate_gate(np.array([1.0, np.nan]), 0.0)
    with pytest.raises(ValueError, match='theta must be finite'):
        validate_gate(np.array([1.0]), np.inf)
    with pytest.raises(ValueError, match='not a number'):
        validate_gate(np.array([1.0]), 'midpoint')
    with pytest.raises(ValueError, match='sign must be'):
        validate_gate(np.array([1.0]), 0.0, sign=0)


def test_fit_probe_refuses_one_row_sides_and_width_mismatch():
    target, retain = _two_clusters()
    with pytest.raises(ValueError, match='at least two rows'):
        fit_probe(target[:1], retain)
    with pytest.raises(ValueError, match='matched widths'):
        fit_probe(target, retain[:, :-1])
    with pytest.raises(ValueError, match='2-D'):
        fit_probe(target[0], retain)
    with pytest.raises(ValueError, match='means coincide'):
        fit_probe(target, target)


def test_gate_open_refuses_a_width_mismatch():
    with pytest.raises(ValueError, match='probe reads'):
        gate_open(np.ones(3), np.ones(2), 0.0)


def test_write_refuses_missing_or_doubled_gate_inputs(tmp_path):
    weight = _fake_weight(out=4, width=4)
    direction = _unit(np.ones(4))
    with pytest.raises(ValueError, match='travel together'):
        write_gated_adapter(tmp_path / 'a', direction=direction, weight=weight,
                            module=MODULE, probe=np.ones(4))
    with pytest.raises(ValueError, match='needs a gate'):
        write_gated_adapter(tmp_path / 'b', direction=direction, weight=weight,
                            module=MODULE)
    target, retain = _two_clusters()
    with pytest.raises(ValueError, match='not both'):
        write_gated_adapter(tmp_path / 'c', direction=direction, weight=weight,
                            module=MODULE, probe=np.ones(4), theta=0.0,
                            target_states=target, retain_states=retain)


def test_write_refuses_a_non_unit_direction(tmp_path):
    with pytest.raises(ValueError, match='unit-norm'):
        write_gated_adapter(tmp_path / 'g', direction=np.ones(4), weight=_fake_weight(out=4),
                            module=MODULE, probe=np.ones(4), theta=0.0)


def test_write_refuses_to_overwrite_without_the_flag(tmp_path):
    def _write(path, **extra):
        return write_gated_adapter(path, direction=_unit(np.ones(4)),
                                   weight=_fake_weight(out=4, width=4),
                                   module=MODULE, probe=np.ones(4), theta=0.0, **extra)
    _write(tmp_path / 'g')
    with pytest.raises(ValueError, match='already exists'):
        _write(tmp_path / 'g')
    _write(tmp_path / 'g', overwrite=True)
