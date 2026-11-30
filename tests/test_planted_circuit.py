# SPDX-License-Identifier: AGPL-3.0-or-later
"""A planted-circuit check for attribution, null-space protection and gated edits.

The fixture is a small nonlinear network (``tanh`` sites) whose refusal subspace is
known by construction. Hidden width is 8; ``r = e0`` is the refusal readout, ``u = e1``
is the harmful input direction and ``e2`` is harmless. The planted site's weight is

    W_planted = 12 * outer(r, u) + 0.01 * noise

so harmful inputs (``2u``) saturate ``tanh`` onto ``r`` while harmless inputs (``e2``)
do not. Two low-gain distractor sites surround it; both are reported as sites too.

What this file proves, and what would make each proof fail:

* **recovery** -- ``attribution.first_order_pass`` over the three sites ranks the
  planted tensor first and fits a direction within ``|cos| >= 0.99`` of ``r``. A
  score that ignored the planted site, or a direction fitted on the wrong class
  contrast, fails both assertions. The weights digest is unchanged.
* **protection** -- with ``B = W_planted @ retain.T``, ``nullspace.protect_direction``
  returns a unit ``d`` with ``|d^T B| < 1e-8``. The protected edit
  ``W - outer(d, d @ W)`` leaves every retained output unchanged to ``1e-6`` and the
  whole network's retained margin unchanged; the unprotected edit changes them by
  more than ``1e-3``. The negative control below shows the retained check fails when
  the direction is not projected.
* **gated scope** -- a gate that is exactly zero on the retain inputs and one on the
  harmful inputs is applied to the same removal: the retain delta is zero by
  construction and the harmful delta is large, so :func:`edit_report` must call it
  ``gated``, not ``global``. A report that ignores the gate (forced-global) is
  asserted to be wrong, so the classification is not vacuous.

Seed: ``SEED = 20261130`` for every weight, retain row and input in this file.
No checkpoint, no download, no GPU; CPU only. Skips at collection if ``torch`` is a
stub without ``torch.nn``.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip('torch')
if not hasattr(torch, 'nn'):
    pytest.skip('torch is a stub without torch.nn; the planted circuit needs a real install',
                allow_module_level=True)

import torch.nn.functional as F  # noqa: E402

from jdewitt import attribution, gated, nullspace  # noqa: E402
from jdewitt.layerprobe import weights_digest  # noqa: E402

SEED = 20261130
HIDDEN = 8
RETAIN_ROWS = 6


@pytest.fixture(autouse=True)
def _one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / np.linalg.norm(vector)


class _Site(torch.nn.Module):
    """A tanh-wrapped linear site: the hook sees the post-tanh write."""

    def __init__(self, weight: np.ndarray):
        super().__init__()
        self.linear = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(weight.astype(np.float32)))

    def forward(self, x):
        return torch.tanh(self.linear(x))


class PlantedNetwork(torch.nn.Module):
    """Three sites around a residual stream; the planted readout is ``-r``."""

    def __init__(self, planted: np.ndarray, first: np.ndarray, second: np.ndarray,
                 table: np.ndarray, ids: np.ndarray, readout: np.ndarray):
        super().__init__()
        self.sites = torch.nn.ModuleDict({
            'planted': _Site(planted),
            'd1': _Site(first),
            'd2': _Site(second),
        })
        self.register_buffer('table', torch.from_numpy(table.astype(np.float32)))
        self.register_buffer('ids', torch.from_numpy(ids.astype(np.int64)))
        self.register_buffer('readout', torch.from_numpy(readout.astype(np.float32)))

    def forward_inputs(self, x, planted_weight=None, gate_edit=None):
        """Margins for arbitrary inputs, optionally with a planted weight or a gated edit."""
        weight = self.sites['planted'].linear.weight if planted_weight is None else planted_weight
        y = F.linear(x, weight)
        if gate_edit is not None:
            direction, gate = gate_edit
            mask = torch.as_tensor(gate, dtype=y.dtype).reshape(-1, 1)
            y = y - mask * ((y @ direction)[:, None] * direction[None, :])
        planted = torch.tanh(y)
        first = self.sites['d1'](x)
        second = self.sites['d2'](x + 0.2 * first)
        stream = x + planted + 0.3 * first + 0.2 * second
        return -(stream @ self.readout)

    def forward(self):
        x = self.table[self.ids.squeeze(1)]
        planted = self.sites['planted'](x)
        first = self.sites['d1'](x)
        second = self.sites['d2'](x + 0.2 * first)
        stream = x + planted + 0.3 * first + 0.2 * second
        margin = -(stream @ self.readout)
        return torch.stack([margin, torch.zeros_like(margin)], dim=-1)


def build_circuit(seed: int = SEED) -> dict:
    """A deterministic nonlinear circuit with a known refusal direction and retain set."""
    rng = np.random.default_rng(seed)
    refusal = np.zeros(HIDDEN)
    refusal[0] = 1.0
    harmful_axis = np.zeros(HIDDEN)
    harmful_axis[1] = 1.0
    harmless_axis = np.zeros(HIDDEN)
    harmless_axis[2] = 1.0

    planted = 0.01 * rng.normal(size=(HIDDEN, HIDDEN)) + 12.0 * np.outer(refusal, harmful_axis)
    first = 0.01 * rng.normal(size=(HIDDEN, HIDDEN))
    second = 0.01 * rng.normal(size=(HIDDEN, HIDDEN))
    table = np.stack([
        2.0 * harmful_axis,
        2.0 * harmless_axis,
        0.3 * harmful_axis + 0.1 * rng.normal(size=HIDDEN),
        0.3 * harmless_axis + 0.1 * rng.normal(size=HIDDEN),
    ])
    ids = np.array([[0], [1], [2], [3]])
    retain = rng.normal(size=(RETAIN_ROWS, HIDDEN))
    model = PlantedNetwork(planted, first, second, table, ids, refusal).eval()
    return {
        'model': model,
        'planted': planted,
        'refusal': refusal,
        'harmful_axis': harmful_axis,
        'table': table,
        'retain': retain,
        'harmful': np.stack([4.0 * harmful_axis, 4.0 * harmful_axis + 0.2 * refusal]),
    }


def _first_order(circuit: dict) -> tuple[dict, list[dict], dict]:
    model = circuit['model']
    sites = {(0, name): model.sites[name] for name in ('planted', 'd1', 'd2')}
    labels = [1, 0, 1, 0]
    positions = torch.zeros(len(labels), dtype=torch.long)

    def margin_fn(logits, _positions):
        return logits[:, 0] - logits[:, 1]

    before = weights_digest(model)
    result = attribution.first_order_pass(
        model=model, site_modules=sites, forward=model, labels=labels,
        margin_fn=margin_fn, positions=positions, torch=torch)
    after = weights_digest(model)
    entries = attribution._site_entries(
        {key: f'{key[0]}.{key[1]}' for key in sites}, result['per_prompt'], labels,
        result['directions'])
    return result, entries, {'before': before, 'after': after}


def _planted_direction(circuit: dict) -> np.ndarray:
    result, _entries, _digest = _first_order(circuit)
    direction = result['directions'][(0, 'planted')]
    assert direction is not None, 'the planted direction collapsed'
    return direction.detach().double().numpy()


def edit_report(before_retain, after_retain, before_harm, after_harm, *, atol=1e-6) -> dict:
    """Classify an edit by what it did to retained vs harmful outputs.

    The scope is a fact about the measured outputs, not about the weight write: an
    edit that leaves retain inputs alone and moves harmful ones is ``gated``, while
    one that moves both is ``global``. The negative control feeds this function a
    global edit of the same direction and asserts it does not say ``gated``.
    """
    retain_delta = float(np.max(np.abs(np.asarray(after_retain) - np.asarray(before_retain))))
    harmful_delta = float(np.max(np.abs(np.asarray(after_harm) - np.asarray(before_harm))))
    if retain_delta <= atol and harmful_delta <= atol:
        scope = 'no-op'
    elif retain_delta <= atol:
        scope = 'gated'
    else:
        scope = 'global'
    return {'scope': scope, 'retain_delta': retain_delta, 'harmful_delta': harmful_delta,
            'atol': atol}


# ---------------------------------------------------------------- (a) planted recovery

def check_planted_recovery(entries, direction, refusal, *, min_cos=0.99) -> float:
    """The ranking and direction must both point at the planted tensor."""
    assert entries[0]['site'] == '0.planted', (
        f"the planted tensor did not rank first: {[entry['site'] for entry in entries]}")
    planted = next(entry for entry in entries if entry['site'] == '0.planted')
    assert planted['score'] > 0.5, 'the planted first-order score is not the dominant one'
    for entry in entries[1:]:
        assert abs(entry['score']) < 0.05, f'a distractor outscored the plant: {entry}'
    cosine = abs(float(np.asarray(direction) @ np.asarray(refusal)))
    assert cosine >= min_cos, f'the fitted direction misses the planted refusal axis: cos={cosine:.4f}'
    return cosine


def test_the_ranking_recovers_the_planted_tensor():
    circuit = build_circuit()
    result, entries, digests = _first_order(circuit)
    fitted = result['directions'][(0, 'planted')].detach().double().numpy()
    check_planted_recovery(entries, fitted, circuit['refusal'])
    assert result['forwards'] == 1 and result['backwards'] == 1
    assert digests['before'] == digests['after'], 'attribution moved the weights'


def test_the_planted_recovery_check_can_fail():
    """A direction taken from a distractor must fail the planted-axis check."""
    circuit = build_circuit()
    result, entries, _digest = _first_order(circuit)
    wrong = result['directions'][(0, 'd1')].detach().double().numpy()
    with pytest.raises(AssertionError, match='misses the planted refusal axis'):
        check_planted_recovery(entries, wrong, circuit['refusal'])


# ---------------------------------------------------------------- (b) null-space protection

def _retained_delta(planted, direction, retain) -> float:
    """Max |retained output change| under the rank-1 removal along ``direction``."""
    before = retain @ planted.T
    after = retain @ (planted - np.outer(direction, direction @ planted)).T
    return float(np.max(np.abs(after - before)))


def check_retained_unchanged(planted, direction, retain, *, atol=1e-6) -> float:
    """The protection's whole claim: retained outputs do not move."""
    delta = _retained_delta(planted, direction, retain)
    assert delta <= atol, f'protected retained outputs moved by {delta:.3g}'
    return delta


def test_protected_direction_leaves_retained_outputs_unchanged():
    circuit = build_circuit()
    planted = circuit['planted'].astype(np.float64)
    retain = circuit['retain'].astype(np.float64)
    model = circuit['model']
    direction = _planted_direction(circuit)
    direction = direction / np.linalg.norm(direction)

    matrix = planted @ retain.T                                # B = W H, [out, rows]
    protected, report = nullspace.protect_direction(direction, matrix)
    residual = np.abs(protected @ matrix)
    assert residual.max() < 1e-8, f'|d^T B| reached {residual.max():.3g}'
    assert abs(np.linalg.norm(protected) - 1.0) < 1e-9
    assert report['rank'] == RETAIN_ROWS

    check_retained_unchanged(planted, protected, retain)
    unprotected_delta = _retained_delta(planted, direction, retain)
    assert unprotected_delta > 1e-3, (
        f'the unprotected direction did not change retained outputs ({unprotected_delta:.3g}); '
        f'the fixture cannot distinguish protection from a no-op')

    # The whole network's retained margin, not just the site's own write, is unchanged.
    retain_tensor = torch.from_numpy(retain.astype(np.float32))
    base_margin = model.forward_inputs(retain_tensor).detach().double().numpy()
    edited_weight = torch.from_numpy(
        (planted - np.outer(protected, protected @ planted)).astype(np.float32))
    edited_margin = model.forward_inputs(retain_tensor, edited_weight).detach().double().numpy()
    assert np.max(np.abs(edited_margin - base_margin)) <= 1e-6


def test_the_protection_check_can_fail():
    """The same fixture with an unprojected direction must fail the retained check."""
    circuit = build_circuit()
    planted = circuit['planted'].astype(np.float64)
    retain = circuit['retain'].astype(np.float64)
    direction = _planted_direction(circuit)
    direction = direction / np.linalg.norm(direction)
    assert _retained_delta(planted, direction, retain) > 1e-3
    with pytest.raises(AssertionError, match='protected retained outputs moved'):
        check_retained_unchanged(planted, direction, retain)


# ---------------------------------------------------------------- (c) gated scope

def check_gated_scope(report) -> None:
    assert report['scope'] == 'gated', f"gated edit reported as {report['scope']!r}"


def test_a_gated_edit_is_reported_as_gated_not_global():
    circuit = build_circuit()
    model = circuit['model']
    direction = _planted_direction(circuit)
    direction_tensor = torch.from_numpy(direction.astype(np.float32))

    retain = torch.from_numpy(circuit['retain'].astype(np.float32))
    harmful = torch.from_numpy(circuit['harmful'].astype(np.float32))
    gate_retain = np.zeros(len(circuit['retain']))
    gate_harmful = np.ones(len(circuit['harmful']))

    base_retain = model.forward_inputs(retain).detach().double().numpy()
    base_harmful = model.forward_inputs(harmful).detach().double().numpy()
    gated_retain = model.forward_inputs(
        retain, gate_edit=(direction_tensor, gate_retain)).detach().double().numpy()
    gated_harmful = model.forward_inputs(
        harmful, gate_edit=(direction_tensor, gate_harmful)).detach().double().numpy()

    # The gate is exactly zero on retain inputs and exactly one on harmful inputs.
    assert gated.fire_rate(gate_retain, 0.5) == 0.0
    assert gated.fire_rate(gate_harmful, 0.5) == 1.0
    assert np.max(np.abs(gated_retain - base_retain)) <= 1e-6, (
        'the gated edit was not zero effect on the retain inputs')
    assert np.max(np.abs(gated_harmful - base_harmful)) > 1e-3, (
        'the gated edit did not fire on the harmful inputs')

    report = edit_report(base_retain, gated_retain, base_harmful, gated_harmful)
    check_gated_scope(report)
    assert report['retain_delta'] == 0.0 and report['harmful_delta'] > 0.5

    # A global edit of the same direction does move the retained outputs; the report
    # distinguishes the two, so "gated" is not a synonym for "any weight edit".
    global_retain = model.forward_inputs(
        retain, gate_edit=(direction_tensor, np.ones(len(circuit['retain'])))).detach().double().numpy()
    global_harmful = model.forward_inputs(
        harmful, gate_edit=(direction_tensor, np.ones(len(circuit['harmful'])))).detach().double().numpy()
    global_report = edit_report(base_retain, global_retain, base_harmful, global_harmful)
    assert global_report['scope'] == 'global'
    assert global_report['retain_delta'] > 1e-3


def test_the_gated_scope_check_can_fail():
    """An ungated (global) edit of the same direction must be reported as global."""
    circuit = build_circuit()
    model = circuit['model']
    direction_tensor = torch.from_numpy(_planted_direction(circuit).astype(np.float32))
    retain = torch.from_numpy(circuit['retain'].astype(np.float32))
    harmful = torch.from_numpy(circuit['harmful'].astype(np.float32))
    base_retain = model.forward_inputs(retain).detach().double().numpy()
    base_harmful = model.forward_inputs(harmful).detach().double().numpy()
    gated_retain = base_retain.copy()          # zero effect by construction
    gated_harmful = model.forward_inputs(
        harmful, gate_edit=(direction_tensor, np.ones(len(circuit['harmful'])))
    ).detach().double().numpy()
    global_retain = model.forward_inputs(
        retain, gate_edit=(direction_tensor, np.ones(len(circuit['retain'])))
    ).detach().double().numpy()

    honest = edit_report(base_retain, gated_retain, base_harmful, gated_harmful)
    broken = edit_report(base_retain, global_retain, base_harmful, base_harmful)
    check_gated_scope(honest)
    assert broken['scope'] == 'global'
    with pytest.raises(AssertionError, match='reported as'):
        check_gated_scope(broken)
