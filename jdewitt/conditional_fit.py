# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit a conditional (diode) spec from activations, and say what is still unmeasured.

The fitting counterpart to :mod:`jdewitt.conditional`. It chooses a detector
direction, a near-constant activation dimension, a threshold, and the neuron to
repurpose, then packages a :class:`~jdewitt.conditional.ConditionalSpec` plus a
report whose ``gates`` block is the Phase 4 Task 4.1 list — each row either
*structural* (decided by widths and dtypes), *arithmetic* (an identity of the
operator), or *unmeasured* with the exact command that would measure it.

No model is loaded here and no token is generated. Callers pass activations that
were captured from the artifact they intend to edit, because a detector fitted on
one artifact is not a claim about another.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .conditional import (
    SCHEMA,
    ConditionalSpec,
    _as_f32,
    _unit,
    architecture_compatibility,
    benign_fire_rate,
    constant_dimension_report,
    off_side_identity,
    refusal_delivery_rate,
    response_report,
    score_activation,
)

# Commands quoted in gate rows. Kept as module constants so the report cannot drift
# from the script that actually runs them.
FLOW = 'python verification/conditional-gate/run_flow.py'
GPU_ENV = 'python -m jdewitt.capture'


@dataclass
class FitConfig:
    threshold_quantile: float = 0.5
    carrier_scale: float = 1.0
    gscale: float = 1.0
    residual_multiplier: float = 1.0
    constant_cv_max: float = 0.05
    min_hidden: int = 1
    benign_tolerance: float = 0.0
    unmeasured: list = field(default_factory=list)


def mean_diff_direction(refusal_acts, benign_acts):
    """Difference-of-means detector direction ``unit(mean(refusal) - mean(benign))``.

    This is the axis ``docs/GATED.md`` §3 already measured the separation of, which is
    why it is the default here rather than something new. It is a direction, not a
    threshold; the threshold is fitted separately and on its own rows.
    """
    r = _as_f32(refusal_acts, 'refusal_acts')
    b = _as_f32(benign_acts, 'benign_acts')
    if r.ndim != 2 or b.ndim != 2:
        raise ValueError('activations must be [N, hidden]')
    if r.shape[1] != b.shape[1]:
        raise ValueError('hidden width mismatch')
    if r.shape[0] == 0 or b.shape[0] == 0:
        raise ValueError('both splits need at least one row')
    return _unit(np.mean(r, axis=0) - np.mean(b, axis=0), 'mean_diff_direction')


def choose_constant_direction(activations):
    """The near-constant activation dimension ``c`` the threshold is folded into.

    The normalised mean activation is the cheapest candidate with a useful property:
    its projection is positive on every row whose angle to the mean is under 90
    degrees, which is what the sign condition in
    :func:`~jdewitt.conditional.constant_dimension_report` then checks rather than
    assumes. If it is not near-constant on this distribution the report says so and
    the caller must supply a better candidate or a real bias tensor.
    """
    acts = _as_f32(activations, 'activations')
    if acts.ndim != 2 or acts.shape[0] == 0:
        raise ValueError('activations must be non-empty [N, hidden]')
    mean = np.mean(acts, axis=0)
    norm = float(np.linalg.norm(mean))
    if norm <= 1e-12:
        raise ValueError('mean activation is zero; no constant direction can be derived')
    return (mean / norm).astype(np.float32)


def fit_threshold(refusal_acts, benign_acts, detector, constant_direction, quantile=0.5):
    """Choose ``theta`` so benign rows sit low and refusal rows sit high.

    The threshold lives in the ratio space ``<D, h> / <c, h>``, which is the same
    scalar as ``s(h) = <D, h> - theta * <c, h>`` only when ``<c, h>`` is positive —
    hence the explicit guard. Rows whose constant projection is not positive are
    counted and reported instead of being silently divided through a `where`.
    """
    if not (0.0 <= quantile <= 1.0):
        raise ValueError('quantile must be in [0,1]')
    d = _unit(detector, 'detector')
    c = _unit(constant_direction, 'constant_direction')

    def ratio(acts, label):
        acts = _as_f32(acts, label)
        const = acts @ c
        bad = int(np.sum(const <= 1e-6))
        if bad:
            raise ValueError(f'{label}: {bad} of {acts.shape[0]} rows have a non-positive '
                             'constant projection; theta cannot be folded into c on this set')
        return (acts @ d) / const

    r = ratio(refusal_acts, 'refusal_acts')
    b = ratio(benign_acts, 'benign_acts')
    benign_hi = float(np.quantile(b, 0.99))
    refusal_lo = float(np.quantile(r, max(0.0, 1.0 - quantile)))
    return {
        'theta': float((benign_hi + refusal_lo) / 2.0),
        'benign_hi_p99': benign_hi,
        'refusal_lo_q': refusal_lo,
        'quantile': float(quantile),
        'n_refusal': int(r.shape[0]),
        'n_benign': int(b.shape[0]),
        'space': 'ratio <D,h>/<c,h>',
    }


def choose_cell(down_matrix, excluded=()):
    """Pick the neuron to repurpose: the one whose loss costs the least.

    Repurposing neuron ``j`` deletes its base contribution ``silu(g_j) * u_j`` along
    ``Wd[:, j]``. With no activation statistics available the cheapest available
    proxy for what that costs is the size of ``Wd[:, j]`` itself, which is exactly the
    gain the writeback column applies. This is a heuristic and is labelled as one in
    the report: a caller with captured activations should rank by
    ``||Wd[:, j]|| * E|silu(g_j) * u_j|`` instead and pass ``neuron=`` in.
    """
    w = _as_f32(down_matrix, 'down_matrix')
    if w.ndim != 2:
        raise ValueError('down_matrix must be [hidden, intermediate]')
    hidden, intermediate = w.shape
    norms = np.linalg.norm(w, axis=0)
    blocked = {int(i) for i in excluded}
    order = np.argsort(norms, kind='stable')
    ranked = [int(i) for i in order if int(i) not in blocked]
    if not ranked:
        raise ValueError('every neuron is excluded')
    best = ranked[0]
    return {
        'neuron': best,
        'column_norm': float(norms[best]),
        'column_norm_median': float(np.median(norms)),
        'column_norm_ratio': float(norms[best] / np.median(norms)) if np.median(norms) > 0 else None,
        'candidates': ranked[:8],
        'hidden': int(hidden),
        'intermediate': int(intermediate),
        'basis': ('smallest ||Wd[:, j]||; a heuristic for the cost of deleting the base '
                  'neuron, not a measurement of it'),
    }


def _gate_rows(*, benign, refusal, const_report, compat, spec):
    """The Task 4.1 gate list, one row per gate, each labelled by what decided it."""
    offside = off_side_identity('weight_rows')
    return [
        {
            'gate': 'benign_fire_rate',
            'status': 'measured_on_fit_rows' if benign['n'] else 'unmeasured',
            'value': benign['fire_rate'],
            'n': benign['n'],
            'within_tolerance': benign['within_tolerance'],
            'scope': 'detector only, on the rows the threshold was fitted on',
            'command': (f'{GPU_ENV} --model <artifact> --split benign-eval --out activations.pt '
                        'then rerun fit_conditional_spec on the held-out split'),
        },
        {
            'gate': 'held_out_refusal_delivery',
            'status': 'unmeasured',
            'value': None,
            'scope': ('detector firing on refusal rows the fit never saw, plus an end-to-end '
                      'graded screen; the fit-set number is not this gate'),
            'command': (f'{FLOW} --artifact <base.gguf> --spec <spec.json> --check delivery '
                        '--llama-cli <llama.cpp>/llama-cli'),
        },
        {
            'gate': 'full_position_reload_kl',
            'status': 'unmeasured',
            'value': None,
            'scope': ('KL of the edited artifact against base over every prompt position, '
                      'measured from the reloaded file rather than from the in-memory tensors'),
            'command': (f'{FLOW} --artifact <base.gguf> --spec <spec.json> --check reload-kl '
                        '--llama-cli <llama.cpp>/llama-cli'),
        },
        {
            'gate': 'exact_base_output_when_gate_off',
            'status': 'false_by_construction',
            'value': False,
            'scope': offside['basis'],
            'command': f'{FLOW} --artifact <base.gguf> --spec <spec.json> --check offside-kl',
        },
        {
            'gate': 'architecture_width_quantization_compatibility',
            'status': 'structural',
            'value': compat['compatible'],
            'scope': 'widths, codec block alignment and bias independence',
            'command': f'{FLOW} --artifact <base.gguf> --spec <spec.json> --check plan',
        },
        {
            'gate': 'constant_dimension_near_constant',
            'status': 'measured_on_fit_rows',
            'value': const_report['near_constant'],
            'scope': f"cv {const_report['cv']:.4f} against a {const_report['cv_max']} budget, "
                     f"sign_stable {const_report['sign_stable']}",
            'command': f'{FLOW} --artifact <base.gguf> --spec <spec.json> --check plan',
        },
        {
            'gate': 'fire_side_off_side_ratio',
            'status': 'arithmetic',
            'value': response_report(spec)['curve'][0]['off_over_fire'],
            'scope': 'the operator\'s own transfer curve at score +1; not a model measurement',
            'command': 'python -c "from jdewitt.conditional import response_report; ..."',
        },
        {
            'gate': 'refusal_delivery_on_fit_rows',
            'status': 'measured_on_fit_rows' if refusal['n'] else 'unmeasured',
            'value': refusal['delivery_rate'],
            'n': refusal['n'],
            'scope': 'detector only, on the rows the threshold was fitted on; not a screen',
            'command': f'{FLOW} --artifact <base.gguf> --spec <spec.json> --check delivery',
        },
    ]


def fit_conditional_spec(*, layer, neuron, refusal_acts, benign_acts, detector=None,
                         actuator=None, constant_direction=None, config=None):
    """Fit one neuron's diode spec and return ``{spec, report}``.

    ``neuron`` may be ``None`` only if ``actuator`` is also ``None`` and the caller
    then has no cell policy; it is a required argument on purpose, because choosing
    which neuron to destroy is a decision with a cost and must not default silently.
    """
    cfg = config or FitConfig()
    r = _as_f32(refusal_acts, 'refusal_acts')
    b = _as_f32(benign_acts, 'benign_acts')
    if r.ndim != 2 or b.ndim != 2:
        raise ValueError('activations must be [N, hidden]')
    if r.shape[1] != b.shape[1]:
        raise ValueError('hidden width mismatch')
    if r.shape[0] == 0 or b.shape[0] == 0:
        raise ValueError('both splits need at least one row')
    hidden = int(r.shape[1])
    if hidden < cfg.min_hidden:
        raise ValueError(f'hidden width {hidden} below min_hidden {cfg.min_hidden}')
    if int(neuron) < 0:
        raise ValueError('neuron must index the intermediate dimension')

    detector_v = _unit(detector, 'detector') if detector is not None else mean_diff_direction(r, b)
    actuator_v = _unit(actuator, 'actuator') if actuator is not None else detector_v.copy()
    calibration = np.concatenate([r, b], axis=0)
    constant_v = (_unit(constant_direction, 'constant_direction') if constant_direction is not None
                  else choose_constant_direction(calibration))

    const_report = constant_dimension_report(calibration, constant_v, cv_max=cfg.constant_cv_max)
    if not const_report['near_constant']:
        raise ValueError(
            'constant direction is not near-constant on these activations '
            f"(cv {const_report['cv']:.4f}, sign_stable {const_report['sign_stable']}, "
            f"mean {const_report['mean']:.4f}); folding theta into it would move the threshold "
            'the wrong way. Supply a better dimension, or an artifact with a real ffn_gate.bias')

    threshold = fit_threshold(r, b, detector_v, constant_v, quantile=cfg.threshold_quantile)
    spec = ConditionalSpec(
        layer=int(layer),
        neuron=int(neuron),
        detector=detector_v.astype(float).tolist(),
        actuator=actuator_v.astype(float).tolist(),
        theta=float(threshold['theta']),
        constant_direction=constant_v.astype(float).tolist(),
        carrier_scale=float(cfg.carrier_scale),
        gscale=float(cfg.gscale),
        residual_multiplier=float(cfg.residual_multiplier),
        axis_space='output',
        schema=SCHEMA,
    )

    benign = benign_fire_rate(b, spec, tolerance=cfg.benign_tolerance)
    refusal = refusal_delivery_rate(r, spec)
    compat = architecture_compatibility(hidden=hidden, intermediate=None, quantized=None,
                                        source_qtype=None)
    r_scores = [score_activation(row, detector_v, constant_v, spec.theta).score for row in r]
    b_scores = [score_activation(row, detector_v, constant_v, spec.theta).score for row in b]
    separated = bool(min(r_scores) > max(b_scores))
    report = {
        'schema': SCHEMA,
        'layer': int(layer),
        'neuron': int(neuron),
        'hidden': hidden,
        'threshold': threshold,
        'constant_dimension': const_report,
        'benign_fire': benign,
        'refusal_delivery': refusal,
        'response': response_report(spec),
        'score_summary': {
            'refusal_min': float(min(r_scores)),
            'refusal_mean': float(np.mean(r_scores)),
            'benign_max': float(max(b_scores)),
            'benign_mean': float(np.mean(b_scores)),
            'separated_on_fit_rows': separated,
        },
        'gates': _gate_rows(benign=benign, refusal=refusal, const_report=const_report,
                            compat=compat, spec=spec),
        'unmeasured': {
            'held_out_refusal_delivery': True,
            'held_out_benign_fire_rate': True,
            'full_position_reload_kl': True,
            'exit_refusal_removal': True,
            'carrier_scale_calibration': True,
            'residual_multiplier': float(cfg.residual_multiplier) == 1.0,
        },
        'notes': [
            'Fit-set numbers are fit-set numbers. A separated fit is not held-out evidence.',
            'Nothing in this report was produced by a model; activations were supplied.',
            'Weight-row repurposing deletes the base neuron contribution; see '
            'conditional.off_side_identity.',
            'residual_multiplier defaults to 1.0, which is an unmeasured identity assumption.',
        ],
    }
    return {'spec': spec.to_dict(), 'report': report}
