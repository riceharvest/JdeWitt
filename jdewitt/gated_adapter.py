# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ship the conditional edit as a runtime artifact: a rank-1 LoRA plus a gate spec.

``docs/GATED.md`` proves a weight-only step gate is not expressible in GGUF tensors.
A weight edit is affine in the activation, a gate is a step, and the qwen2 builder
carries no ``ffn_gate.bias`` to hold a threshold's constant. The one form that proof
leaves open is a gate applied at *inference*. This module ships that form for the
HF/transformers path, where a forward hook can multiply a delta by a predicate.

Two files, written beside each other in one directory:

    adapter_model.safetensors   PEFT layout: lora_A [1, in], lora_B [out, 1]
    gate.json                   {probe, theta, direction, module, scale, sign}

The adapter's delta is the repo's ordinary rank-1 removal, with ``a`` unit:

    delta = -a (a^T W)       a unit, W [out, in]
          = B_peft @ A_peft  A_peft = a^T W  [1, in]
                             B_peft = -a    [out, 1]

Rank 1 and alpha 1, so PEFT's ``alpha / r`` runtime scale is exactly 1.0 and the
stored product IS the delta -- nothing is rescaled on load. Written as two factors
the product is ``[-a] [a^T W]``; in PEFT's slot names the ``[1, in]`` row is
``lora_A.weight`` and the ``[out, 1]`` column is ``lora_B.weight``, because PEFT
computes ``y = W x + (alpha/r) B (A x)``. Both spellings are the same matrix: the
container fixes which factor is called A and which B, and this module does not
rename the container.

The gate is a pure predicate on a state vector ``h`` supplied by the serving path
(the residual-stream locus the probe was fitted on, not necessarily the target
module's input):

    score(h)   = sign * (<p, h> - theta)
    gate_open  = score(h) >= 0

``sign`` exists so a supplied probe can be oriented either way; ``fit_probe`` always
returns ``sign=+1`` with ``p`` pointing from the retain cluster to the target
cluster, and places ``theta`` at the midpoint between the two projected means.

Why the close is exact: ``apply_gate`` returns ``numpy.zeros_like(delta)`` when the
gate is closed, not ``0.0 * delta``. The closed branch allocates zeros, so its norm
is exactly ``0.0`` -- no floating-point multiply, no signed zero, no negative zero
summing into a rounding residue. The open branch returns the delta untouched, so it
is bit-identical to the adapter's own delta. Both facts are asserted at write time
and reported (``delta_norm_closed``, ``open_matches_adapter_max_abs``).

What this cannot do is stated in ``docs/GATED-ADAPTER.md`` and is the whole reason
the artifact exists in this form: a stock GGUF runtime has no place to multiply a
delta by a gate, so this adapter is only meaningful on a serving path that calls
``gate_open`` and skips the add. It is not a weight-only edit and must never be
described as one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gated import dprime
from .lora import PEFT_A_SUFFIX, PEFT_B_SUFFIX, read_safetensors, write_safetensors

ADAPTER_FILENAME = 'adapter_model.safetensors'
GATE_FILENAME = 'gate.json'
CONFIG_FILENAME = 'adapter_config.json'

# One rank, one alpha: the stored product is the applied delta with no rescaling.
RANK = 1
ALPHA = 1.0
GATE_SCALE = ALPHA / RANK

# A captured direction is float32 and its norm is 1 to float rounding; this is the
# tolerance at which "unit" is still a claim about the arithmetic, not about intent.
UNIT_TOL = 1e-5

GATE_KEYS = ('probe', 'theta', 'direction', 'module', 'scale', 'sign')


# --------------------------------------------------------------------- vectors
def unit_direction(values, *, what='direction'):
    """A finite, non-zero vector normalised to unit length.

    Refused rather than silently rescaled when the vector is empty, non-finite or
    zero: a zero direction carries no edit, and normalising it would turn a fitting
    failure into a valid-looking artifact.
    """
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.size == 0:
        raise ValueError(f'{what} is empty')
    if not np.isfinite(vector).all():
        raise ValueError(f'{what} contains NaN/Inf')
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError(f'degenerate {what}: zero norm')
    return vector / norm


def require_unit(values, *, what='direction'):
    """A vector that already IS unit length, within ``UNIT_TOL``.

    The delta identity ``-a (a^T W)`` presumes ``|a| = 1``. A non-unit axis would
    scale the edit by ``|a|^2`` while every document still called it a removal, so
    this refuses instead of quietly normalising: the caller fitted the direction and
    is the one who must say it is unit.
    """
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.size == 0:
        raise ValueError(f'{what} is empty')
    if not np.isfinite(vector).all():
        raise ValueError(f'{what} contains NaN/Inf')
    norm = float(np.linalg.norm(vector))
    if abs(norm - 1.0) > UNIT_TOL:
        raise ValueError(f'{what} must be unit-norm (got {norm:.6g}); '
                         f'normalise it with unit_direction() before shipping')
    return vector


def validate_gate(probe, theta, sign=1):
    """The three gate inputs, checked. Degenerate gates are refused, not repaired.

    A zero probe makes ``<p, h>`` identically zero, which is a constant gate dressed
    as a conditional one. A non-finite threshold opens everywhere or nowhere and
    cannot be recorded honestly in JSON. A sign other than +/-1 is not a side.
    """
    vector = np.asarray(probe, dtype=np.float64).reshape(-1)
    if vector.size == 0:
        raise ValueError('probe is empty')
    if not np.isfinite(vector).all():
        raise ValueError('probe contains NaN/Inf')
    if float(np.linalg.norm(vector)) <= 1e-12:
        raise ValueError('degenerate probe: zero norm; a gate needs a direction')
    try:
        threshold = float(theta)
    except (TypeError, ValueError) as error:
        raise ValueError(f'degenerate threshold: {theta!r} is not a number') from error
    if not np.isfinite(threshold):
        raise ValueError('degenerate threshold: theta must be finite')
    try:
        side = int(sign)
    except (TypeError, ValueError) as error:
        raise ValueError(f'gate sign must be +1 or -1, got {sign!r}') from error
    if side not in (-1, 1):
        raise ValueError(f'gate sign must be +1 or -1, got {side}')
    return vector, threshold, side


# ----------------------------------------------------------------------- the gate
def gate_score(hidden, probe, theta, sign=1):
    """``sign * (<p, h> - theta)``. Open iff this is >= 0. Pure, no I/O.

    Accepts one state ``[width]`` or a batch ``[rows, width]``. A non-finite score
    (a NaN/Inf activation) is returned as ``-inf`` so callers fail *closed*: an
    unreadable state must not open a gate.
    """
    state = np.asarray(hidden, dtype=np.float64)
    vector, threshold, side = validate_gate(probe, theta, sign)
    if state.ndim not in (1, 2):
        raise ValueError(f'hidden state is {state.shape}; expected [width] or [rows, width]')
    if state.shape[-1] != vector.size:
        raise ValueError(f'hidden state is {state.shape[-1]}-wide but the probe reads '
                         f'{vector.size} features')
    with np.errstate(invalid='ignore', over='ignore'):
        score = side * (state @ vector - threshold)
    return np.where(np.isfinite(score), score, -np.inf)


def gate_open(hidden, probe, theta, sign=1):
    """The runtime predicate. Returns a bool for one state, a bool array for a batch."""
    score = gate_score(hidden, probe, theta, sign)
    opened = score >= 0.0
    return bool(opened) if np.ndim(opened) == 0 else opened


def fit_probe(target_states, retain_states, *, strict=False):
    """Mean-difference probe, threshold at the midpoint, separation margin recorded.

    ``target_states`` are the states the edit should fire on (the refusal side);
    ``retain_states`` are the states it must leave alone. Both are ``[rows, width]``.
    The probe is the unit difference of means, oriented target-ward, and

        theta = (<p, mean_target> + <p, mean_retain>) / 2

    i.e. the midpoint of the two projected means -- the maximum-margin threshold for
    two equal-covariance clusters. The returned ``margin`` is half the mean gap in
    projection units (the distance from theta to either mean); ``target_margin`` and
    ``retain_margin`` are the *edge* margins, the smallest distances from the
    threshold to an observed row on each side. Both edge margins positive is what
    "the gate opens on the target cluster and never on the retain cluster" means on
    this sample, and ``separated`` says whether that held.

    ``strict=True`` turns a non-separated sample into a refusal. The default records
    ``separated: False`` and still returns the fit, because overlapping real samples
    are a fact to report, not an error to hide.

    This is the estimator GATED.md's gate used (diff-of-means, fitted on the fit split
    only) in its cheapest form. A logistic probe is a future refinement, not a
    different contract: both produce ``(p, theta)`` for the same runtime.
    """
    target = np.asarray(target_states, dtype=np.float64)
    retain = np.asarray(retain_states, dtype=np.float64)
    if target.ndim != 2 or retain.ndim != 2:
        raise ValueError(f'probe states need 2-D [rows, width] stacks, got {target.shape} '
                         f'and {retain.shape}')
    if target.shape[1] != retain.shape[1]:
        raise ValueError(f'probe states need matched widths, got {target.shape[1]} '
                         f'and {retain.shape[1]}')
    if len(target) < 2 or len(retain) < 2:
        raise ValueError('a probe needs at least two rows per side; one row fits a '
                         'direction to noise')
    if not np.isfinite(target).all() or not np.isfinite(retain).all():
        raise ValueError('probe states contain NaN/Inf')
    mean_target, mean_retain = target.mean(0), retain.mean(0)
    if float(np.linalg.norm(mean_target - mean_retain)) <= 1e-12:
        raise ValueError('degenerate probe: target and retain means coincide, so the '
                         'contrast has no direction')
    probe = unit_direction(mean_target - mean_retain, what='probe')
    target_scores = target @ probe
    retain_scores = retain @ probe
    theta = float(0.5 * (target_scores.mean() + retain_scores.mean()))
    target_margin = float(target_scores.min() - theta)
    retain_margin = float(theta - retain_scores.max())
    separated = target_margin > 0.0 and retain_margin > 0.0
    if strict and not separated:
        raise ValueError(f'probe does not separate the sample (target edge margin '
                         f'{target_margin:.6g}, retain edge margin {retain_margin:.6g}); '
                         f'refit or pass strict=False to record the overlap')
    return {
        'probe': probe,
        'theta': theta,
        'sign': 1,
        'probe_norm': float(np.linalg.norm(probe)),
        'margin': float(0.5 * (target_scores.mean() - retain_scores.mean())),
        'target_margin': target_margin,
        'retain_margin': retain_margin,
        'mean_target': float(target_scores.mean()),
        'mean_retain': float(retain_scores.mean()),
        'dprime': float(dprime(target_scores, retain_scores)),
        'separated': bool(separated),
        'rows': {'target': int(len(target)), 'retain': int(len(retain))},
    }


# ------------------------------------------------------------------- LoRA factors
@dataclass(frozen=True)
class LoRAFactors:
    """PEFT-layout factors: ``a`` is lora_A ``[r, in]``, ``b`` is lora_B ``[out, r]``.

    The applied delta is ``(alpha/r) * b @ a``. Constructor validation is about the
    container, not the edit: a rank mismatch or a non-finite factor cannot be written
    to safetensors, so it is refused before a file exists.
    """

    a: np.ndarray
    b: np.ndarray
    alpha: float | None = None

    def __post_init__(self):
        a = np.asarray(self.a, dtype=np.float64)
        b = np.asarray(self.b, dtype=np.float64)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(f'LoRA factors must be 2-D, got {a.shape} and {b.shape}')
        if a.shape[0] != b.shape[1]:
            raise ValueError(f'lora_A has {a.shape[0]} row(s) but lora_B has '
                             f'{b.shape[1]} column(s); the rank must agree')
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('LoRA factors contain NaN/Inf')
        declared = self.alpha
        alpha = float(a.shape[0]) if declared is None else float(declared)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError(f'lora_alpha must be finite and positive, got {alpha}')
        object.__setattr__(self, 'a', a)
        object.__setattr__(self, 'b', b)
        object.__setattr__(self, 'alpha', alpha)

    @property
    def rank(self):
        return int(self.a.shape[0])

    @property
    def scale(self):
        """PEFT's runtime multiplier, ``alpha / r``. 1.0 for a shipped gated adapter."""
        return float(self.alpha) / float(self.rank)

    def delta_matrix(self):
        """``[out, in]`` weight delta this adapter applies, at full gate."""
        return self.scale * (self.b @ self.a)

    def output_delta(self, inputs):
        """``[..., out]`` output increment for ``[..., in]`` inputs; PEFT's ``B(Ax)``."""
        x = np.asarray(inputs, dtype=np.float64)
        if x.shape[-1] != self.a.shape[1]:
            raise ValueError(f'inputs are {x.shape[-1]}-wide but the adapter reads '
                             f'{self.a.shape[1]} features')
        return self.scale * ((x @ self.a.T) @ self.b.T)


def lora_factors(direction, weight):
    """The rank-1 factors whose product is exactly ``-a (a^T W)``.

    ``a`` must be unit and ``weight`` must be ``[out, in]`` with ``out == a.size`` --
    the axis lives on the module's output side (a residual writer). The row
    ``a^T W`` goes in PEFT's ``[1, in]`` slot and ``-a`` in its ``[out, 1]`` slot.
    """
    axis = require_unit(direction)
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f'weight is {w.shape}; adapter targets are 2-D [out, in]')
    if not np.isfinite(w).all():
        raise ValueError('weight contains NaN/Inf')
    if axis.size != w.shape[0]:
        raise ValueError(f'direction is {axis.size}-wide but the weight writes '
                         f'{w.shape[0]} features; the axis acts on the output side')
    a_peft = (axis @ w).reshape(1, -1)          # [1, in]  == a^T W
    b_peft = (-axis).reshape(-1, 1)             # [out, 1] == -a
    return LoRAFactors(a=a_peft, b=b_peft, alpha=ALPHA)


# ------------------------------------------------------------------- gate records
@dataclass(frozen=True)
class Gate:
    """The gate spec ``gate.json`` carries, validated and ready to call."""

    probe: np.ndarray
    theta: float
    direction: np.ndarray
    module: str
    scale: float = GATE_SCALE
    sign: int = 1

    def __post_init__(self):
        probe, theta, sign = validate_gate(self.probe, self.theta, self.sign)
        direction = require_unit(self.direction, what='direction')
        if not str(self.module).strip():
            raise ValueError('module must be a non-empty target module name')
        scale = float(self.scale)
        if not np.isfinite(scale) or abs(scale - GATE_SCALE) > 1e-12:
            raise ValueError(f'gate scale must be alpha/r = {GATE_SCALE}; the adapter '
                             f'factors already carry the delta (got {scale})')
        object.__setattr__(self, 'probe', probe)
        object.__setattr__(self, 'theta', float(theta))
        object.__setattr__(self, 'direction', direction)
        object.__setattr__(self, 'module', str(self.module))
        object.__setattr__(self, 'scale', scale)
        object.__setattr__(self, 'sign', sign)

    def opens(self, hidden):
        return gate_open(hidden, self.probe, self.theta, self.sign)

    def score(self, hidden):
        return gate_score(hidden, self.probe, self.theta, self.sign)

    def as_json(self):
        """Exactly the six documented keys; arrays as plain lists for JSON."""
        return {
            'probe': [float(x) for x in self.probe],
            'theta': float(self.theta),
            'direction': [float(x) for x in self.direction],
            'module': self.module,
            'scale': float(self.scale),
            'sign': int(self.sign),
        }

    @classmethod
    def from_json(cls, spec):
        missing = [key for key in GATE_KEYS if key not in spec]
        if missing:
            raise ValueError(f'gate.json is missing {missing}; expected {list(GATE_KEYS)}')
        return cls(probe=np.asarray(spec['probe'], dtype=np.float64),
                   theta=spec['theta'],
                   direction=np.asarray(spec['direction'], dtype=np.float64),
                   module=spec['module'], scale=spec['scale'], sign=spec['sign'])


class GatedDelta:
    """A delta function plus its gate: the object ``apply_gate`` masks.

    ``__call__`` returns the *weight* delta ``[out, in]`` because that is the quantity
    "closed means exactly zero, open means the adapter delta" names. The gate reads a
    separate state vector, so a target whose input width differs from the probe width
    is handled without a reshape: ``gate`` reads the fitted locus, the delta is the
    module's own matrix. ``output_delta(hidden, inputs)`` is the per-token increment
    a forward hook adds, and is what the reference snippet in the docs calls.
    """

    def __init__(self, gate, factors):
        if not isinstance(gate, Gate):
            raise TypeError(f'gate must be a Gate, got {type(gate).__name__}')
        if not isinstance(factors, LoRAFactors):
            raise TypeError(f'factors must be LoRAFactors, got {type(factors).__name__}')
        self.gate = gate
        self.factors = factors

    def __call__(self, hidden=None):
        return self.factors.delta_matrix()

    def output_delta(self, hidden, inputs):
        """``B(A x)`` when the gate is open; exact zeros when it is closed."""
        increment = self.factors.output_delta(inputs)
        if not self.gate.opens(hidden):
            return np.zeros_like(increment)
        return increment


def gated_delta(weight, gate):
    """Bind a weight matrix to a gate: ``GatedDelta(gate, lora_factors(...))``."""
    if not isinstance(gate, Gate):
        raise TypeError(f'gate must be a Gate, got {type(gate).__name__}')
    return GatedDelta(gate, lora_factors(gate.direction, weight))


def apply_gate(hidden, delta_fn):
    """Reference runtime: the delta when the gate opens, exact zeros when it does not.

    ``delta_fn`` must be a :class:`GatedDelta` (or any callable carrying a ``gate``
    attribute of type :class:`Gate`); the gate travels with the delta so the two
    cannot be paired incorrectly at a call site. The closed branch is ``zeros_like``,
    not ``0.0 * delta``: multiplying would inherit NaN/Inf from the delta and would
    make "exactly zero" a claim about the values rather than about the branch.
    """
    gate = getattr(delta_fn, 'gate', None)
    if not isinstance(gate, Gate):
        raise TypeError('apply_gate needs a delta function with a Gate (use GatedDelta); '
                        f'got {type(delta_fn).__name__}')
    delta = np.asarray(delta_fn(hidden), dtype=np.float64)
    if not np.isfinite(delta).all():
        raise ValueError('delta_fn returned NaN/Inf; refuse the step rather than add it')
    if gate.opens(hidden):
        return delta
    return np.zeros_like(delta)


# ---------------------------------------------------------------------- the files
def _peft_config(gate, factors):
    leaf = gate.module.rsplit('.', 1)[-1]
    return {
        'peft_type': 'LORA',
        'task_type': 'CAUSAL_LM',
        'r': factors.rank,
        'lora_alpha': factors.alpha,
        'lora_dropout': 0.0,
        'bias': 'none',
        'fan_in_fan_out': False,
        'inference_mode': True,
        'target_modules': [leaf],
        'jdewitt': {
            'kind': 'gated-adapter',
            'gate': GATE_FILENAME,
            'module': gate.module,
            'probe_width': int(gate.probe.size),
            'direction_width': int(gate.direction.size),
            'scale_alpha_over_rank': factors.scale,
            'convention': ('delta = -a (a^T W); lora_A = a^T W [1, in], '
                           'lora_B = -a [out, 1]; alpha = r = 1'),
            'note': ('The adapter itself is unconditional. gate.json + a forward hook '
                     'make it conditional: multiply the delta by gate_open(h). A stock '
                     'GGUF runtime cannot apply this gate (docs/GATED.md); it needs an '
                     'HF/transformers serving path.'),
        },
    }


def _hidden_states(gate):
    """One state on each side of the threshold, built from the gate itself.

    Not a probe of the model: a constructed witness that the runtime contract holds.
    With a unit ``p_hat`` and ``m = |theta| + 1``, ``score(+sign*p_hat*m) >= 1`` and
    ``score(-sign*p_hat*m) <= -1`` for every finite theta, so the two states are
    unambiguously open and closed.
    """
    unit = gate.probe / float(np.linalg.norm(gate.probe))
    reach = abs(gate.theta) + 1.0
    return gate.sign * unit * reach, -gate.sign * unit * reach


def write_gated_adapter(out, *, direction, weight, module, probe=None, theta=None,
                        sign=1, target_states=None, retain_states=None,
                        dtype='float32', overwrite=False):
    """Write ``adapter_model.safetensors`` + ``gate.json`` (+ PEFT config) and verify.

    The gate comes from either ``probe`` + ``theta`` (both required together) or two
    labelled state sets, never both. On write the artifact is read back and the
    contract is checked against the stored bytes, not against the arrays in memory:

    * ``delta_norm_closed == 0.0`` (the closed branch allocates zeros);
    * the open delta equals the stored adapter's delta exactly;
    * the stored delta is the reference ``-a (a^T W)`` to storage precision.

    ``delta_norm_closed`` and ``open_matches_adapter_max_abs`` are returned so a
    caller can assert them without re-reading the files.
    """
    out = Path(out)
    fitted = None
    states_supplied = target_states is not None or retain_states is not None
    gate_supplied = probe is not None or theta is not None
    if states_supplied and (target_states is None or retain_states is None):
        raise ValueError('fitting a probe needs both target_states and retain_states')
    if states_supplied and gate_supplied:
        raise ValueError('pass probe+theta OR labelled states, not both')
    if gate_supplied:
        if probe is None or theta is None:
            raise ValueError('probe and theta travel together; one without the other '
                             'is not a threshold')
        probe, theta, sign = validate_gate(probe, theta, sign)
        probe_report = {'source': 'supplied', 'probe_norm': float(np.linalg.norm(probe))}
    elif states_supplied:
        fitted = fit_probe(target_states, retain_states)
        probe, theta, sign = fitted['probe'], fitted['theta'], fitted['sign']
        probe_report = {key: value for key, value in fitted.items() if key != 'probe'}
    else:
        raise ValueError('a gated adapter needs a gate: pass probe+theta or '
                         'target_states+retain_states')

    gate = Gate(probe=probe, theta=theta, direction=direction, module=module,
                scale=GATE_SCALE, sign=sign)
    factors = lora_factors(gate.direction, weight)

    a_name = gate.module + PEFT_A_SUFFIX
    b_name = gate.module + PEFT_B_SUFFIX
    if dtype not in ('float32', 'float16'):
        raise ValueError(f'dtype must be float32 or float16, got {dtype!r}')
    np_dtype = np.dtype(dtype)
    adapter_path = out / ADAPTER_FILENAME
    gate_path = out / GATE_FILENAME
    config_path = out / CONFIG_FILENAME
    if not overwrite:
        existing = [str(path) for path in (adapter_path, gate_path, config_path)
                    if path.exists()]
        if existing:
            raise ValueError(f'{existing} already exists; pass overwrite=True to replace')

    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        'format': 'pt',
        'jdewitt.lora.format': 'gated-peft-adapter-v1',
        'jdewitt.lora.rank': str(factors.rank),
        'jdewitt.lora.alpha': str(factors.alpha),
        'jdewitt.lora.space': 'output',
        'jdewitt.lora.convention': ('delta = -a(a^T W); lora_A = a^T W [1,in]; '
                                    'lora_B = -a [out,1]; alpha = rank = 1'),
        'jdewitt.gate': GATE_FILENAME,
    }
    write_safetensors(adapter_path,
                      [(a_name, np.ascontiguousarray(factors.a.astype(np_dtype))),
                       (b_name, np.ascontiguousarray(factors.b.astype(np_dtype)))],
                      metadata)
    gate_path.write_text(json.dumps(gate.as_json(), indent=2, sort_keys=True) + '\n')
    config_path.write_text(json.dumps(_peft_config(gate, factors), indent=2,
                                      sort_keys=True) + '\n')

    # ---- verify against the stored bytes, not the arrays still in memory
    stored, _ = read_safetensors(adapter_path)
    loaded_gate = load_gate(gate_path)
    stored_factors = LoRAFactors(a=stored[a_name].astype(np.float64),
                                 b=stored[b_name].astype(np.float64),
                                 alpha=ALPHA)
    runtime = GatedDelta(loaded_gate, stored_factors)
    open_state, closed_state = _hidden_states(loaded_gate)
    open_delta = apply_gate(open_state, runtime)
    closed_delta = apply_gate(closed_state, runtime)
    closed_norm = float(np.linalg.norm(closed_delta))
    if closed_norm != 0.0:
        raise RuntimeError(f'gate contract violated: closed delta norm {closed_norm}')
    adapter_delta = stored_factors.delta_matrix()
    open_error = float(np.abs(open_delta - adapter_delta).max())
    if open_error != 0.0:
        raise RuntimeError(f'gate contract violated: open delta differs by {open_error}')

    axis = loaded_gate.direction
    reference = -float(GATE_SCALE) * np.outer(axis, axis @ np.asarray(weight, dtype=np.float64))
    reference_max = float(np.abs(adapter_delta - reference).max())
    reference_norm = float(np.linalg.norm(reference))

    return {
        'adapter': str(adapter_path),
        'gate': str(gate_path),
        'config': str(config_path),
        'module': gate.module,
        'rank': factors.rank,
        'alpha': factors.alpha,
        'scale': factors.scale,
        'dtype': dtype,
        'lora_A': list(stored[a_name].shape),
        'lora_B': list(stored[b_name].shape),
        'weight_shape': list(np.shape(weight)),
        'delta_norm_open': float(np.linalg.norm(open_delta)),
        'delta_norm_closed': closed_norm,
        'open_matches_adapter_max_abs': open_error,
        'reference_max_abs': reference_max,
        'reference_rel': (reference_max / reference_norm) if reference_norm else 0.0,
        'open_gate_score': float(loaded_gate.score(open_state)),
        'closed_gate_score': float(loaded_gate.score(closed_state)),
        'probe': probe_report,
        'gate_spec': loaded_gate.as_json(),
    }


def load_gate(path):
    """Read ``gate.json`` from a directory or a direct file path."""
    path = Path(path)
    if path.is_dir():
        path = path / GATE_FILENAME
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict):
        raise ValueError(f'{path}: gate spec is not a JSON object')
    return Gate.from_json(spec)


def load_gated_adapter(path):
    """Load the adapter and its gate as one :class:`GatedDelta`."""
    path = Path(path)
    gate = load_gate(path)
    adapter = path / ADAPTER_FILENAME if path.is_dir() else path
    tensors, _metadata = read_safetensors(adapter)
    a_name = gate.module + PEFT_A_SUFFIX
    b_name = gate.module + PEFT_B_SUFFIX
    missing = [name for name in (a_name, b_name) if name not in tensors]
    if missing:
        raise ValueError(f'{adapter} carries no {missing}; it is not an adapter for '
                         f'module {gate.module!r}')
    a = tensors[a_name].astype(np.float64)
    b = tensors[b_name].astype(np.float64)
    if a.shape[0] != RANK or b.shape[1] != RANK:
        raise ValueError(f'adapter is rank {a.shape[0]}/{b.shape[1]}, not the rank-1 '
                         f'artifact this module writes')
    return GatedDelta(gate, LoRAFactors(a=a, b=b, alpha=ALPHA))


def check_gated_adapter(path):
    """Re-read a shipped adapter and report the runtime contract from its bytes."""
    runtime = load_gated_adapter(path)
    open_state, closed_state = _hidden_states(runtime.gate)
    open_delta = apply_gate(open_state, runtime)
    closed_delta = apply_gate(closed_state, runtime)
    adapter_delta = runtime.factors.delta_matrix()
    return {
        'module': runtime.gate.module,
        'lora_A': [int(x) for x in runtime.factors.a.shape],
        'lora_B': [int(x) for x in runtime.factors.b.shape],
        'rank': runtime.factors.rank,
        'alpha': runtime.factors.alpha,
        'scale': runtime.factors.scale,
        'probe_width': int(runtime.gate.probe.size),
        'direction_width': int(runtime.gate.direction.size),
        'delta_norm_open': float(np.linalg.norm(open_delta)),
        'delta_norm_closed': float(np.linalg.norm(closed_delta)),
        'open_matches_adapter_max_abs': float(np.abs(open_delta - adapter_delta).max()),
        'open_gate_score': float(runtime.gate.score(open_state)),
        'closed_gate_score': float(runtime.gate.score(closed_state)),
    }
