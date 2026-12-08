# SPDX-License-Identifier: AGPL-3.0-or-later
"""Editing a post-norm stack: what the blocker is, and the operator that targets it.

Task 4.4 asks for post-norm residual injection so Gemma 4 becomes editable, or for the
architectural blocker measured and documented. Both are here, in that order: the blocker
is measured already and is quotable, and the operator that addresses it is implemented but
its behavioural gates are not, which every report this module returns says explicitly.

**The blocker, measured.** In a post-norm block the residual add takes a *normalised*
operand:

    h_{l+1} = h_l + LN(sub(h_l)),        LN(y) = g * y / rms(y)

The ablation this repository ships removes a direction from ``W x``, so the residual
receives a normalised version of the *edited* projection. In
``verification/gemma4/graph-gemma4-12b.json`` (``google/gemma-4-12B-it@43c9d014``) all
96 residual writers report ``linear_write: false`` and ``renormalized: true``, arriving
via ``post_attention_layernorm`` / ``post_feedforward_layernorm``. There is no
post-norm-free writer to project, so ``W <- W - A(A^T W)`` targets the wrong quantity:
a rank-1 subtraction from ``W x`` does not remove a fixed direction from the residual
stream, because the norm that follows decides what direction the write actually has.

**The operator that does target it.** Write ``y = W x``, ``G = g * y`` (the gained
projection) and ``P = I - u u^T`` for the unit direction to remove. Choosing

    W' = diag(g)^-1  P  diag(g)  W

gives, exactly and per row,

    G' = g * W'x = P G,        LN(W'x) = rms(y) / rms(W'x) * P LN(y)

so the residual receives ``c * P LN(y)``: the direction ``u`` is removed from the write
**exactly**, and the whole write is scaled by the per-token scalar
``c = rms(y) / rms(W'x)``. ``c`` is the honest cost and it is input-dependent — it is
``1`` only when the projection removes nothing. This is the same shape as the note in
``verification/gemma4/README.md`` ("input-RMS dependent and therefore not exact"), with
the gain made explicit and the direction-exactness separated from the magnitude error.

The runtime form is exact in both respects, and is what ``gate_mode='runtime'`` means:
subtract ``alpha * u * <u, LN(sub(h))>`` from the write at the residual add. That needs a
hook, so it is not a weight edit and cannot ship through GGUF -- which is why both forms
exist here instead of one.

**What is not measured.** Every number this module can produce offline is arithmetic over
supplied arrays: it checks the identity, the row form and the gain handling. Whether a
gain-corrected delta removes refusals on Gemma 4 is unmeasured, and the module says so in
``gates``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

SCHEMA = 'jdewitt-residual-inject-v1'

# Site kinds a residual writer can be, decided by the trace rather than by the model's
# family name: linear_write is what the ablation operator needs.
SITE_LINEAR = 'linear_write'
SITE_POST_NORM = 'post_norm'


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


@dataclass
class ResidualInjectSpec:
    """A post-norm injection, in residual coordinates.

    ``site`` is the logical injection point (``post_attn`` / ``post_mlp``), ``layer`` the
    block index, ``direction`` the unit vector, ``alpha`` the scale. ``gate_mode`` is
    ``runtime`` for the exact form or ``weight`` for the gain-corrected delta, and those
    are different claims: ``weight`` removes the direction exactly and rescales the write,
    ``runtime`` does both exactly.
    """

    layer: int
    site: str
    direction: list
    alpha: float = 1.0
    gate_mode: str = 'weight'
    schema: str = SCHEMA

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


def classify_site(writer):
    """Which operator a traced residual writer needs, decided by its own record.

    ``linear_write`` is the graph trace's own flag for "the residual add takes ``W x``
    directly". When it is false the add takes ``norm(W x)`` and the ablation operator is
    aiming at the wrong quantity, however well it is tuned.
    """
    if not isinstance(writer, dict):
        raise ValueError('writer must be a trace writer record')
    linear = bool(writer.get('linear_write'))
    return {
        'writer': writer.get('name'),
        'layer': writer.get('layer'),
        'kind': writer.get('kind'),
        'site': SITE_LINEAR if linear else SITE_POST_NORM,
        'renormalized': bool(writer.get('renormalized')),
        'via': list(writer.get('via') or ()),
        'operator': 'projection' if linear else 'gain_corrected_delta_or_runtime_hook',
        'note': ('linear_write: W - A(A^T W) removes the direction from the residual write'
                 if linear else
                 'post-norm: the add takes norm(Wx); project the gained write with '
                 'gain_corrected_delta, or inject after the norm with the runtime hook'),
    }


def gain_corrected_delta(weight, direction, gain=None):
    """``W' = diag(g)^-1 P diag(g) W`` written out per row, plus what it costs.

    ``weight`` is ``[hidden, in]`` (a writer whose output space is the residual stream),
    ``direction`` the unit direction ``u`` to remove, ``gain`` the norm's per-channel
    weight ``g`` (length ``hidden``; ``None`` means an ungained RMSNorm, i.e. ``g = 1``).
    Returns the absolute new matrix, not a delta, so the caller cannot apply it twice.

    Row form, which is why no ``hidden x hidden`` projection is ever built:

        W'[i, :] = W[i, :] - (u_i / g_i) * (sum_j u_j g_j W[j, :])

    The removed direction is ``u`` on the *gained* write ``G = g * Wx``. What changes as
    well is the norm of the write, so ``LN(W'x) = c * P LN(y)`` with
    ``c = rms(y) / rms(W'x)``: direction exact, magnitude not.
    """
    w = _as_f32(weight, 'weight')
    if w.ndim != 2:
        raise ValueError(f'weight must be [hidden, in], got {w.shape}')
    hidden = w.shape[0]
    u = _unit(direction, 'direction')
    if u.shape[0] != hidden:
        raise ValueError(f'direction width {u.shape[0]} != weight rows {hidden}')
    if gain is None:
        g = np.ones(hidden, dtype=np.float32)
    else:
        g = _as_f32(gain, 'gain').reshape(-1)
        if g.shape[0] != hidden:
            raise ValueError(f'gain width {g.shape[0]} != weight rows {hidden}')
        if np.any(g == 0.0):
            raise ValueError('gain has a zero channel; diag(g)^-1 is undefined')
    gained = g[:, None] * w                      # diag(g) W
    # (g * u)^T W: one shared row, because u^T diag(g) W is what every output row subtracts.
    shared = np.einsum('i,ij->j', u * g, w)
    updated = w - (u / g)[:, None] * shared[None, :]
    return {
        'schema': SCHEMA,
        'weight': updated.astype(np.float32),
        'direction': u,
        'gain': g,
        'gained_row_norm_before': float(np.linalg.norm(gained)),
        'blocked_row_norm_after': float(np.linalg.norm(updated)),
        'residual_direction_leak': float(np.linalg.norm(np.einsum('i,ij->j', u * g, updated))),
        'note': ('residual_direction_leak is the norm of <u, diag(g) W-new> and must be 0 up to float '
                 'error; it is the direction-exactness check, not a behavioural result'),
    }


def magnitude_factor(weight, direction, activations, gain=None):
    """The per-token scalar ``c = rms(y) / rms(W'x)`` on supplied activations.

    ``c`` is the whole honest cost of the weight form: the direction is gone, but the
    surviving write is scaled, token by token, by an amount that depends on the token.
    Reported per row so a scattered ``c`` cannot be summarised away.
    """
    w = _as_f32(weight, 'weight')
    acts = _as_f32(activations, 'activations')
    if acts.ndim != 2 or acts.shape[1] != w.shape[1]:
        raise ValueError(f'activations must be [N, {w.shape[1]}], got {acts.shape}')
    corrected = gain_corrected_delta(w, direction, gain)['weight']
    before = acts @ w.T
    after = acts @ corrected.T
    rms_before = np.sqrt(np.mean(before ** 2, axis=1))
    rms_after = np.sqrt(np.mean(after ** 2, axis=1))
    ratio = np.where(rms_after > 0, rms_before / np.maximum(rms_after, 1e-30), np.inf)
    return {
        'schema': SCHEMA,
        'n': int(acts.shape[0]),
        'factor_mean': float(np.mean(ratio)),
        'factor_min': float(np.min(ratio)),
        'factor_max': float(np.max(ratio)),
        'factor_p50': float(np.median(ratio)),
        'unmeasured': False,
        'note': ('c is measured on these activations only; it says the weight form is not '
                 'magnitude-exact, and how far from it on these rows'),
    }


def runtime_hook_write(residual, direction, alpha=1.0):
    """The exact form: ``h <- h - alpha * u * <u, h>`` at the residual add.

    Exact in direction and in magnitude, because nothing else is touched. This is what a
    forward hook on the *norm's output* does, and it is why ``gate_mode='runtime'`` is a
    different claim from the weight delta rather than a better setting of it.
    """
    r = np.asarray(residual, dtype=np.float32)
    u = _unit(direction, 'direction')
    if r.shape[-1] != u.shape[0]:
        raise ValueError(f'residual width {r.shape[-1]} != direction width {u.shape[0]}')
    return (r - float(alpha) * np.outer(r @ u, u)).astype(np.float32)


def injection_delta(spec):
    """``alpha * u``: the vector a runtime injection contributes per unit gate."""
    u = _unit(spec.direction, 'direction')
    return (float(spec.alpha) * u).astype(np.float32)


def plan_bias_injection(*, hidden, spec, existing_bias=None):
    """Plan a *constant* bias injection, for stacks that expose an additive bias.

    This is the always-on variant and it is a different operator from both the diode and
    the runtime hook: it adds a fixed vector whenever the site executes, so it is not
    conditional and it must not be described as a gate. Kept because some artifacts do
    expose a writable bias and a caller may want the constant term.
    """
    delta = injection_delta(spec)
    if delta.shape[0] != int(hidden):
        raise ValueError(f'direction width {delta.shape[0]} != hidden {hidden}')
    base = (np.zeros((hidden,), dtype=np.float32) if existing_bias is None
            else _as_f32(existing_bias, 'existing_bias').reshape(-1))
    if base.shape[0] != hidden:
        raise ValueError('existing_bias width mismatch')
    return {
        'schema': SCHEMA,
        'kind': 'bias_add',
        'layer': int(spec.layer),
        'site': spec.site,
        'hidden': int(hidden),
        'had_bias': existing_bias is not None,
        'delta_norm': float(np.linalg.norm(delta)),
        'new_bias': (base + delta).astype(float).tolist(),
        'unmeasured': True,
        'note': ('constant injection: always on, not conditional. Post-norm stacks may '
                 'amplify or redistribute a constant vector; measure on the target model'),
    }


def architecture_support_report(*, architecture=None, writers=None, has_site_bias=None):
    """What a stack's own trace says about which post-norm operator is available.

    ``writers`` is the writer list from a graph trace. When it is supplied the site kinds
    are counted from it rather than guessed from the architecture name, because the name
    is not evidence.
    """
    post_norm = linear = None
    if writers is not None:
        kinds = [classify_site(writer)['site'] for writer in writers]
        post_norm = sum(1 for k in kinds if k == SITE_POST_NORM)
        linear = sum(1 for k in kinds if k == SITE_LINEAR)
    recommended = []
    if post_norm:
        recommended.append('gain_corrected_delta (ships in GGUF; direction exact, magnitude c)')
        recommended.append('runtime_hook (exact; needs a hook, cannot ship in GGUF alone)')
    if linear:
        recommended.append('projection (the operator this repository already ships)')
    if has_site_bias:
        recommended.append('constant bias injection (always on; not a gate)')
    return {
        'schema': SCHEMA,
        'architecture': architecture,
        'post_norm_writers': post_norm,
        'linear_writers': linear,
        'has_site_bias': None if has_site_bias is None else bool(has_site_bias),
        'recommended': recommended,
        'unmeasured': True,
        'note': ('structural only. Behavioural effect on the target model is unmeasured; '
                 'see gates'),
    }


GATES = (
    {'gate': 'post_norm_gain_corrected_removal',
     'status': 'unmeasured',
     'command': ('python -m jdewitt.fit --model <gemma-4> --graph-check  # then a served 120-row '
                 'screen against base, same serve argv')},
    {'gate': 'magnitude_factor_spread',
     'status': 'arithmetic_on_supplied_activations',
     'command': 'residual_inject.magnitude_factor(weight, direction, activations, gain)'},
    {'gate': 'runtime_hook_byte_identity',
     'status': 'exact_by_construction',
     'command': ('RUNTIME-CONDITIONAL.md: an unfired prompt takes the base code path, so it '
                 'must decode identically')},
    {'gate': 'delivery_after_injection',
     'status': 'unmeasured',
     'command': 'the same 120-row board the gemma-4 base and heretic arms were read on'},
)
