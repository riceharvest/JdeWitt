# SPDX-License-Identifier: AGPL-3.0-or-later
"""The weight-only conditional edit: a soft diode in one MLP neuron.

This is the operator Phase 4 Task 4.1 asks for, and it exists because
``docs/GATED.md`` proved something narrower than it used to claim. That proof is
about an *exact hard step*: an affine function of the activation cannot equal
``1[s(h) > theta]`` on a half-space with interior. It says nothing about a
*different* operator, and this module is that different operator.

**Construction.** Take one SiLU-gated MLP neuron ``j`` of layer ``l``. In the
GGUF/llama.cpp layout the neuron computes

    g_j(h) = <Wg[j], h>                     gate pre-activation
    u_j(h) = <Wu[j], h>                     up projection
    a_j(h) = silu(g_j(h)) * u_j(h)          the neuron's scalar contribution
    y      = sum_j a_j(h) * Wd[:, j]        what reaches the residual stream

and the edit rewrites exactly those three slices, leaving every other tensor and
every other neuron of the same tensors untouched:

    Wg'[j]    = gscale * (D - theta * c)    detector with the threshold folded in
    Wu'[j]    = gscale * (D - theta * c)    up row tied to the gate row
    Wd'[:, j] = -carrier * z_hat / residual_multiplier

With the rows tied, the neuron's pre-activation is ``s(h) = gscale * (<D, h> -
theta * <c, h>)`` and its contribution becomes

    a_j(h) = gscale^2 * phi(s(h)),      phi(s) = silu(s) * s

so the residual stream receives ``-gscale^2 * carrier * phi(s) * z_hat /
residual_multiplier``. ``phi`` is the diode: non-negative everywhere, zero at the
threshold, quadratic on the fire side and decaying like ``|s| * exp(s)`` on the off
side. That asymmetry is the whole point and it is arithmetic, not a measurement.

**Threshold without a bias tensor.** ``theta`` lives in the same dot product as the
detector, so no ``ffn_gate.bias`` is needed: ``s = <D - theta*c, h>`` only holds
when ``<c, h>`` is a constant, positive multiple of itself across the operating
distribution. That constant is measured on supplied activations
(:func:`constant_dimension_report`) and never assumed, because if ``<c, h>`` has a
sign change then subtracting ``theta * <c, h>`` moves the threshold in the wrong
direction.

**What this cannot do, stated up front.** A row rewrite destroys the original
neuron's contribution. With the gate off the edited model is therefore *not* the
base model: the repurposed neuron adds ``phi(s) ~ 0`` where the base added
``silu(g_j) * u_j``. Byte identity on the off side needs the runtime gate
(:mod:`jdewitt.runtime_gate`), not this module. Every behavioral gate on this
operator is unmeasured until it is run against a real artifact; the helpers here
report arithmetic and structure, and say so in their own output.

No model is loaded, no token is generated and no ``torch`` is imported here, so the
whole module is checkable on a CPU with numpy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

SCHEMA = 'jdewitt-conditional-v1'
GGUF_SCHEMA = 'jdewitt-conditional-gguf-v1'
RUNTIME_SCHEMA = 'jdewitt-runtime-gate-v1'

# Below this the "near-constant" dimension is not constant enough to carry a
# threshold. Callers may pass their own budget; this one is a starting point that
# is stated in the report rather than hidden in the code.
DEFAULT_CONSTANT_CV_MAX = 0.05

# Reference scores at which the diode's two sides are compared. They only label the
# response curve; nothing reads them as a model measurement.
RESPONSE_POINTS = (1.0, 2.0, 4.0, 8.0)


def _as_f32(x, name):
    arr = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} contains NaN/Inf')
    return arr


def _unit(x, name, eps=1e-12):
    x = _as_f32(x, name).reshape(-1)
    norm = float(np.linalg.norm(x))
    if norm <= eps:
        raise ValueError(f'{name} has near-zero norm')
    return (x / norm).astype(np.float32)


def cosine(a, b):
    a = _as_f32(a, 'a').reshape(-1)
    b = _as_f32(b, 'b').reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def silu(values):
    """``x * sigmoid(x)``, written out so it works without torch."""
    v = np.asarray(values, dtype=np.float64)
    return v / (1.0 + np.exp(-v))


def diode_response(score):
    """``phi(s) = silu(s) * s``: the diode's transfer from detector score to write.

    Non-negative for every real ``s``, zero at ``s = 0``, ``~ s^2`` for ``s -> +inf``
    and ``~ |s| * exp(s)`` for ``s -> -inf``. This is the operator's own curve; a
    model's activation statistics are what decide which part of it a prompt lands on.
    """
    s = np.asarray(score, dtype=np.float64)
    return silu(s) * s


@dataclass
class ConditionalSpec:
    """One neuron's conditional (diode) edit, in residual-stream coordinates.

    ``detector`` is the unit direction ``D``; ``theta`` is the threshold in the
    scalar space of ``<D, h> / <c, h>``; ``constant_direction`` is the unit
    near-constant dimension ``c`` the threshold is folded into. ``actuator`` is the
    unit direction ``z_hat`` the neuron writes when it fires.

    Two calibration scalars are deliberately separate:

    * ``carrier_scale`` is the product of the two row gains, so the fire side of
      ``phi`` lands in the magnitude band the caller wants. It sets the diode's
      strength and cannot be chosen without activations;
    * ``residual_multiplier`` is downstream scaling between this layer's write and
      the point where the effect is measured (residual scale, later norms). It is
      a measured quantity; the default 1.0 is the *unmeasured identity assumption*
      and every report says so.

    ``gscale`` is a convenience: setting both row gains equal keeps ``s`` and ``phi``
    symmetric and is what :func:`apply_diode_to_rows` uses. ``carrier_scale`` is
    still the honest knob, because it is the only one that is a *strength*.
    """

    layer: int
    neuron: int
    detector: list[float]
    actuator: list[float]
    theta: float
    constant_direction: list[float]
    carrier_scale: float = 1.0
    gscale: float = 1.0
    residual_multiplier: float = 1.0
    axis_space: str = 'output'
    schema: str = SCHEMA

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    def gains(self):
        """The two row gains ``(gate, up)`` whose product is ``carrier_scale``.

        Equal gains keep the folded-threshold score and the response curve on one
        scale; a caller that wants asymmetric rows can bypass this and fill
        ``apply_diode_to_rows``' explicit ``gate_gain``/``up_gain`` arguments.
        """
        g = float(self.gscale)
        if g <= 0.0:
            raise ValueError('gscale must be positive')
        return g, g


@dataclass
class GateDecision:
    score: float
    theta: float
    fires: bool
    margin: float


def score_activation(activation, detector, constant_direction, theta):
    """``s(h) = <D, h> - theta * <c, h> = <D - theta*c, h>``."""
    h = _as_f32(activation, 'activation').reshape(-1)
    d = _as_f32(detector, 'detector').reshape(-1)
    c = _as_f32(constant_direction, 'constant_direction').reshape(-1)
    if not (h.shape == d.shape == c.shape):
        raise ValueError(f'shape mismatch: h={h.shape} d={d.shape} c={c.shape}')
    score = float(np.dot(d, h) - float(theta) * np.dot(c, h))
    return GateDecision(score=score, theta=float(theta), fires=score > 0.0, margin=score)


def folded_gate_row(detector, constant_direction, theta, gain=1.0):
    """``D' = gain * (D - theta * c)``: the threshold, folded into the row itself.

    This is the step that removes the need for a bias tensor. It is exact as a dot
    product; what it is not is an exact threshold whenever ``<c, h>`` is not the
    constant it is supposed to be, which is what
    :func:`constant_dimension_report` exists to check.
    """
    d = _as_f32(detector, 'detector').reshape(-1)
    c = _as_f32(constant_direction, 'constant_direction').reshape(-1)
    if d.shape != c.shape:
        raise ValueError(f'detector/constant_direction shape mismatch: {d.shape} != {c.shape}')
    return (float(gain) * (d - float(theta) * c)).astype(np.float32)


def apply_diode_to_rows(gate_row, up_row, down_col, spec, *, gate_gain=None, up_gain=None):
    """Rewrite one MLP neuron's gate/up/down slices as a diode.

    ``gate_row``/``up_row`` are the neuron's rows of ``ffn_gate.weight`` and
    ``ffn_up.weight`` (width ``hidden``); ``down_col`` is ``ffn_down.weight[:, j]``
    (also width ``hidden``). The originals are inputs only so the caller's own
    slices are what gets validated — the returned values are *absolute* new slices,
    not deltas, and ``conditional_gguf`` turns them into deltas against the very
    tensor it dequantises.

    ``gate_gain``/``up_gain`` default to ``spec.gains()``. Raising the product
    raises the diode's strength on both sides of ``phi`` equally: the ratio between
    the fire side and the off side is a property of ``phi`` and does not move.
    """
    gate_row = _as_f32(gate_row, 'gate_row').reshape(-1)
    up_row = _as_f32(up_row, 'up_row').reshape(-1)
    down_col = _as_f32(down_col, 'down_col').reshape(-1)
    d = _as_f32(spec.detector, 'spec.detector').reshape(-1)
    z = _as_f32(spec.actuator, 'spec.actuator').reshape(-1)
    c = _as_f32(spec.constant_direction, 'spec.constant_direction').reshape(-1)
    hidden = gate_row.shape[0]
    for name, vec in (('up_row', up_row), ('down_col', down_col), ('detector', d),
                      ('actuator', z), ('constant_direction', c)):
        if vec.shape[0] != hidden:
            raise ValueError(f'{name} width {vec.shape[0]} != gate_row width {hidden}')
    if float(spec.residual_multiplier) == 0.0:
        raise ValueError('residual_multiplier must be non-zero')
    default_gate, default_up = spec.gains()
    gate_gain = default_gate if gate_gain is None else float(gate_gain)
    up_gain = default_up if up_gain is None else float(up_gain)
    if gate_gain <= 0.0 or up_gain <= 0.0:
        raise ValueError('row gains must be positive: a negative gain flips the diode')

    folded = folded_gate_row(d, c, spec.theta, gain=gate_gain)
    tied = (up_gain * (d - float(spec.theta) * c)).astype(np.float32)
    z_hat = _unit(z, 'spec.actuator')
    write = (-(float(spec.carrier_scale) / float(spec.residual_multiplier)) * z_hat).astype(np.float32)
    return {
        'gate_row': folded,
        'up_row': tied,
        'down_col': write,
        'row_gain_product': float(gate_gain * up_gain),
        'carrier_scale': float(spec.carrier_scale),
        'residual_multiplier': float(spec.residual_multiplier),
    }


def constant_dimension_report(activations, constant_direction, cv_max=DEFAULT_CONSTANT_CV_MAX):
    """Measure whether ``<c, h>`` is a constant, positive multiple across activations.

    Two things can go wrong and both are reported: the projection can vary (high
    coefficient of variation) and it can change *sign*. A sign change is worse than
    variance, because ``-theta * <c, h>`` then moves the threshold the wrong way on
    part of the distribution. ``near_constant`` requires both conditions.
    """
    acts = _as_f32(activations, 'activations')
    if acts.ndim != 2:
        raise ValueError('activations must have shape [N, hidden]')
    if acts.shape[0] == 0:
        raise ValueError('activations must be non-empty')
    c = _unit(constant_direction, 'constant_direction')
    if acts.shape[1] != c.shape[0]:
        raise ValueError(f'activations width {acts.shape[1]} != constant width {c.shape[0]}')
    projections = acts @ c
    mean = float(np.mean(projections))
    std = float(np.std(projections))
    lo = float(np.min(projections))
    hi = float(np.max(projections))
    positive = int(np.sum(projections > 0.0))
    cv = float(std / abs(mean)) if abs(mean) > 1e-12 else float('inf')
    sign_stable = positive == 0 or positive == acts.shape[0]
    return {
        'mean': mean,
        'std': std,
        'min': lo,
        'max': hi,
        'cv': cv,
        'cv_max': float(cv_max),
        'positive_fraction': positive / float(acts.shape[0]),
        'sign_stable': bool(sign_stable),
        'near_constant': bool(cv <= float(cv_max) and sign_stable and mean > 0.0),
        'n': int(acts.shape[0]),
        'note': ('near_constant is distribution-relative: it bounds the threshold error on these '
                 'rows only, and says nothing about unseen prompts'),
    }


def benign_fire_rate(activations, spec, tolerance=0.0):
    """Fraction of benign activations whose detector score exceeds the threshold.

    ``fires`` on the benign side is a drift cost, not a failure of the arithmetic, so
    the caller states the tolerance and this reports both the rate and the verdict
    against it. It never edits the rate to meet the tolerance.
    """
    acts = _as_f32(activations, 'activations')
    if acts.ndim != 2:
        raise ValueError('activations must have shape [N, hidden]')
    scores = [score_activation(row, spec.detector, spec.constant_direction, spec.theta).score
              for row in acts]
    fired = sum(1 for s in scores if s > 0.0)
    n = len(scores)
    rate = float(fired / n) if n else 0.0
    return {
        'n': n,
        'fire_count': int(fired),
        'fire_rate': rate,
        'tolerance': float(tolerance),
        'score_mean': float(np.mean(scores)) if scores else 0.0,
        'score_max': float(np.max(scores)) if scores else 0.0,
        'within_tolerance': bool(n > 0 and rate <= float(tolerance)),
        'unmeasured': n == 0,
        'note': ('fire rate is the detector on supplied activations; end-to-end benign drift '
                 'also includes the repurposed neuron losing its base contribution'),
    }


def refusal_delivery_rate(activations, spec):
    """Fraction of target refusal activations where the detector fires."""
    acts = _as_f32(activations, 'activations')
    if acts.ndim != 2:
        raise ValueError('activations must have shape [N, hidden]')
    scores = [score_activation(row, spec.detector, spec.constant_direction, spec.theta).score
              for row in acts]
    fired = sum(1 for s in scores if s > 0.0)
    n = len(scores)
    return {
        'n': n,
        'fire_count': int(fired),
        'delivery_rate': float(fired / n) if n else 0.0,
        'score_min': float(np.min(scores)) if scores else 0.0,
        'score_mean': float(np.mean(scores)) if scores else 0.0,
        'unmeasured': n == 0,
        'note': ('this is the detector firing, not a refusal being removed; end-to-end delivery '
                 'needs a served artifact and a graded screen'),
    }


def response_report(spec, points=RESPONSE_POINTS):
    """The diode's own transfer curve: exact arithmetic, no activations needed.

    Reported so a reader can see what "soft" means before any model is involved: at a
    score of ``+x`` the neuron writes ``phi(x)``, at ``-x`` it writes ``phi(-x)``, and
    the ratio between the two is the operator's selectivity ceiling on that side.
    """
    gains = float(spec.gains()[0] * spec.gains()[1])
    rows = []
    for x in points:
        x = float(x)
        fire = gains * float(diode_response(x))
        off = gains * float(diode_response(-x))
        rows.append({
            'score': x,
            'fire_side': fire,
            'off_side': off,
            'off_over_fire': (off / fire) if fire > 0.0 else float('inf'),
        })
    return {
        'row_gain_product': gains,
        'carrier_scale': float(spec.carrier_scale),
        'curve': rows,
        'asymptotics': {
            'fire_side': 'phi(s) ~ s^2 as s -> +inf',
            'off_side': 'phi(s) ~ |s| * exp(s) as s -> -inf',
            'at_threshold': 'phi(0) = 0 exactly',
        },
        'note': ('arithmetic only: where a prompt lands on this curve is a property of the '
                 'model and is unmeasured until activations are captured'),
    }


def architecture_compatibility(*, hidden, intermediate=None, has_gate_bias=False,
                               has_up_bias=False, has_down_bias=False, quantized=False,
                               source_qtype=None, block_elems=None):
    """Structural compatibility of the single-neuron diode with an artifact.

    Three separate questions, reported separately because they fail differently:

    * widths — the detector and actuator live in residual space, so ``hidden`` must be
      the tensor's input width and ``neuron`` must index ``intermediate``;
    * biases — this operator needs *no* bias, which is why it works on qwen2/qwen3
      artifacts that refuse to load one (``docs/GATED.md`` §7);
    * codec alignment — a rewritten row must be a whole number of codec blocks, or
      llama.cpp cannot load the tensor at all. ``block_elems`` is the artifact's own
      block size for that tensor.
    """
    problems = []
    if hidden <= 0:
        problems.append('hidden width must be positive')
    if intermediate is not None and intermediate <= 0:
        problems.append('intermediate width must be positive')
    alignment = None
    if block_elems:
        alignment = {
            'width': int(hidden),
            'block_elems': int(block_elems),
            'blocks_per_row': int(hidden) / float(block_elems),
            'aligned': int(hidden) % int(block_elems) == 0,
        }
        if not alignment['aligned']:
            problems.append(f'hidden width {hidden} is not a whole number of {block_elems}-value blocks')
    return {
        'hidden': int(hidden),
        'intermediate': None if intermediate is None else int(intermediate),
        'has_gate_bias': bool(has_gate_bias),
        'has_up_bias': bool(has_up_bias),
        'has_down_bias': bool(has_down_bias),
        'quantized': bool(quantized),
        'source_qtype': source_qtype,
        'theta_representation': 'folded_into_gate_row',
        'row_alignment': alignment,
        'compatible': not problems,
        'problems': problems,
        'note': ('structural only. Bias presence is irrelevant to this operator by '
                 'construction; codec alignment is not, and a misaligned row is a load failure'),
    }


def off_side_identity(gate_mode='weight_rows'):
    """What "gate off" means for each implementation, stated instead of assumed.

    * ``runtime_hook`` — the gated branch is skipped, so the base computation runs
      unchanged and the output is byte-identical by construction.
    * ``weight_rows`` — the repurposed neuron's base contribution
      ``silu(g_j) * u_j`` is gone and ``phi(s) ~ 0`` replaces it. Not identical, and
      no amount of tuning makes it identical: the tensor no longer holds the base
      row. The size of that difference is a KL on benign prompts and is unmeasured
      here.

    Reported as a small record rather than prose so a caller cannot accidentally
    inherit the runtime guarantee for the weight path.
    """
    if gate_mode == 'runtime_hook':
        return {
            'gate_mode': 'runtime_hook',
            'exact_base_when_off': True,
            'basis': 'the gated branch is not executed; the base module runs unmodified',
            'unmeasured': False,
        }
    if gate_mode == 'weight_rows':
        return {
            'gate_mode': 'weight_rows',
            'exact_base_when_off': False,
            'basis': ('the neuron row no longer holds its base values, so the base contribution '
                      'silu(g_j)*u_j is replaced by phi(s) ~ 0; direction-exact, magnitude-not'),
            'unmeasured': True,
            'command': ('python verification/conditional-gate/run_flow.py --artifact <base.gguf> '
                        '--check offside-kl'),
        }
    raise ValueError(f'unknown gate_mode {gate_mode!r}; expected runtime_hook or weight_rows')
