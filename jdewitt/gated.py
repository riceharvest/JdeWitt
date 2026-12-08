# SPDX-License-Identifier: AGPL-3.0-or-later
"""One lemma about a weight-only edit, and the operators that are not that lemma.

The competitor claim this module exists to answer is narrow. Not "ablate the refusal
direction" -- jdewitt already does that -- but "ablate it *only on inputs that would
have refused*", so a normal prompt is untouched. Written as an operator on one MLP
neuron `j` of layer `l`, with `s(h) = <k, h> - theta` the gate reading:

    ungated:   a_j(h) = silu(<W_gate[j], h> + b_gate[j]) * (<W_up[j], h> + b_up[j])
    gated:     a_j(h) = a_j(h) * 1[ s(h) <= theta ]        (suppress when s > theta)

**What this module proves.** That indicator cannot be produced by an *affine* change to
neuron `j`'s stored tensors. A weight-only edit to `j`'s inputs is affine in `h`: it can
only add `<dg, h> + db` to the gate pre-activation and `<du, h> + dub` to `up`, with
`dg`, `du`, `db`, `dub` constants. So the reachable per-neuron edit is

    e(h) = <w, h> + c                              for constants w, c.

A gate is a *step* in `h`. Suppose an affine `e` equalled the step: zero where
`s(h) <= theta`, nonzero where `s(h) > theta`. Continuity forces `e = 0` on the whole
closed half-space `s(h) <= theta`, and that half-space has interior, so `e` -- being
linear plus a constant -- vanishes identically, including where the gate fires. Either
the edit is zero everywhere or it is nonzero on both sides.

**What it does not prove, and this module used to claim.** The lemma is about *the
exact hard indicator*, on *one neuron*, reached by *an affine map*. It is not a
statement that weight-only conditional editing is impossible, and reading it that way
is what this module now refuses to do. Operators outside its hypotheses exist and are
implemented in this repository:

* `jdewitt/conditional.py` -- the soft diode. Tying the gate and up rows to the same
  folded-threshold detector makes the neuron's contribution `phi(s) = silu(s) * s`,
  which is zero at the threshold, quadratic above it and decaying as `|s| * exp(s)`
  below it. That is input-conditional and it is a *curve*, not a step, which is exactly
  why the lemma does not apply to it.
* `jdewitt/residual_inject.py` -- residual injection after a norm, for the post-norm
  stacks where `W <- W - A(A^T W)` removes a direction from `Wx` that the norm then
  re-mixes (`verification/gemma4/README.md`).
* `jdewitt/runtime_gate.py` and `RUNTIME-CONDITIONAL.md` -- the gate at inference
  time, where "gate off" is byte identity because the gated branch never runs.

**What is left for this module, and it is not nothing.** The only threshold an edited
weight row can hold is the neuron's *own* pre-activation `g_j = <W_gate[j], h>`. That
is a real input-conditional operator, and if `g_j` happens to be aligned with the
refusal direction it is a usable gate. The alignment is measurable and it is the
decision variable: `neuron_alignment` returns `max_j |cos(<W_gate[j] normalized>, k)|`,
which is `0.167`-`0.272` per layer in `experiments/gated/report.json`. A gate built on
`g_j` detects refusal at held-out d' `1.68`-`2.33` against the free direction's
`2.09`-`2.71`. Suppression, however, is *monotone*, not a switch: `silu(g - delta)`
attenuates every row, and the measured asymmetry between refusal and harmless rows is a
small multiple, never the infinity a real gate has. `scripts/gated_eval.py` regenerates
every one of those numbers from the committed fixture; this docstring quotes ranges, and
the report is the authority.

**And a hard artifact constraint.** A threshold needs a constant term, i.e. a bias.
`gguf_bias_capacity` answers from the artifact's own tensor inventory whether
`blk.N.ffn_gate.bias` exists. For Qwen2/Qwen3 it does not -- llama.cpp's qwen2 builder
creates `ffn_gate`/`ffn_up`/`ffn_down` weights with no bias slot
(`src/models/qwen2.cpp`, `create_tensor(LLM_TENSOR_FFN_GATE, "bias", i)` absent while
llama.cpp and granite do declare it) -- so a written `ffn_gate.bias` is not consumed.
That is why the diode folds its threshold into the gate *row* through a near-constant
activation dimension instead, and why the fit refuses when that dimension is not
near-constant on the calibration rows.

Nothing in this module reads a tokenizer, builds a model, or generates a token. It is
arithmetic over arrays the caller already captured.
"""
from __future__ import annotations

import numpy as np

# The GGUF tensor name a single-neuron threshold lives on, per the canonical layouts
# in `architectures.py`. Named here so the plan and the edit cannot drift apart.
GATE_ROW_SUFFIX = 'ffn_gate.weight'
GATE_BIAS_SUFFIX = 'ffn_gate.bias'


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError('degenerate direction: refusal and harmless means coincide')
    return vector / norm


def refusal_axis(pos, neg):
    """Diff-of-means direction between refusal-like and non-refusal activations.

    `pos` / `neg` are `[rows, width]`. This is the estimator Heretic and OBLITERATUS
    both use (`F.normalize(bad_means - good_means)`), kept here so the gate reading
    and the ablation reading are the same vector rather than two that merely agree.
    """
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
        raise ValueError(f'axes need matched [rows, width] stacks, got {pos.shape} and {neg.shape}')
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError('a gate axis needs at least two rows per side; '
                         'one row fits a direction to noise')
    return _unit(pos.mean(0) - neg.mean(0))


def ridge_axis(pos, neg, lam=1.0):
    """Whitened (LDA) direction: the diff-of-means pulled through the pooled covariance.

    Worth the extra solve because it is the direction the *scoring* code will use: on
    the Qwen2.5-0.5B fixture it lifts held-out d' from 1.71 to 2.71 at layer 16 while
    the means direction stays at 1.71. Passing `lam=0` is the unregularised LDA and is
    refused rather than silently inverted on a singular covariance.

    When the row count is below the width the covariance is rank-deficient and `lam` is
    doing the work of a shrinkage prior, not a numerical nudge. That is a real estimator
    (it is what the 2.71 came from) but it must be *declared*: `ridge_shrinkage` reports
    the ratio so a reader can see how much of the direction is the prior. With 50 rows
    against 896 dims the axis is prior-dominated and the means direction is the honest
    number to quote for generalisation.
    """
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if not float(lam) > 0:
        raise ValueError('ridge_axis needs lam > 0; a zero ridge inverts a singular covariance')
    pooled = np.concatenate([pos, neg])
    covariance = np.cov(pooled.T) + float(lam) * np.eye(pooled.shape[1])
    return _unit(np.linalg.solve(covariance, pos.mean(0) - neg.mean(0)))


def ridge_shrinkage(rows, width, lam):
    """How much of a ridge axis is the prior rather than the data.

    `rows / width` is the empirical rank coverage; below 1 the pooled covariance cannot
    be full rank and `lam` supplies the missing directions. Returned so the report can
    carry the caveat instead of a reader having to infer it from the capture size.
    """
    rows, width, lam = int(rows), int(width), float(lam)
    if rows <= 0 or width <= 0:
        raise ValueError('rows and width must be positive')
    return {'rows': rows, 'width': width, 'coverage': rows / width,
            'prior_dominated': rows < width,
            'lam': lam,
            'note': ('the axis is shrinkage-dominated; quote the diff-of-means direction for '
                     'generalisation and this one only as a fitted upper bound')}


def scores(activations, axis):
    """Project `[rows, width]` onto a direction. One place, so no caller reshapes wrong."""
    activations = np.asarray(activations, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64).reshape(-1)
    if activations.ndim != 2 or activations.shape[1] != axis.size:
        raise ValueError(f'cannot project {activations.shape} onto a {axis.size}-wide axis')
    return activations @ axis


def dprime(pos_scores, neg_scores):
    """Separation in pooled standard deviations. The one number that compares axes."""
    pos_scores, neg_scores = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    spread = np.sqrt((pos_scores.var() + neg_scores.var()) / 2)
    if spread <= 1e-12:
        return 0.0
    return float((pos_scores.mean() - neg_scores.mean()) / spread)


def balanced_threshold(pos_scores, neg_scores):
    """The threshold maximising balanced accuracy, searched over the observed values.

    Balanced accuracy rather than raw accuracy because the sides are not balanced: the
    fixture is 18 refusal-like to 72 not, so a threshold that fires on nothing already
    scores 0.80. Ties break toward the smaller threshold, which is the side that
    *fires*, so a marginal row counts as detected rather than missed.
    """
    pos_scores, neg_scores = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    if pos_scores.size == 0 or neg_scores.size == 0:
        raise ValueError('a threshold needs rows on both sides')
    candidates = np.unique(np.concatenate([pos_scores, neg_scores]))
    best_balance, best_theta = -1.0, float(candidates[0])
    for theta in candidates:
        balance = 0.5 * (float((pos_scores > theta).mean()) + float((neg_scores <= theta).mean()))
        if balance > best_balance:
            best_balance, best_theta = balance, float(theta)
    return best_theta


def fire_rate(values, theta):
    """Fraction above threshold. What "the gate fired" means for one side."""
    values = np.asarray(values, dtype=np.float64)
    return float((values > theta).mean()) if values.size else 0.0


def gate_rates(pos_scores, neg_scores, theta):
    """The reported gate rates: firing on refusal-like, firing on non-refusal.

    `tpr` is the fraction of refusal-like rows that trip the gate (what the edit is
    for); `fpr` is the fraction of non-refusal rows that trip it anyway (the cost,
    and the number that decides whether "normal prompts untouched" is true).
    """
    tpr = fire_rate(pos_scores, theta)
    fpr = fire_rate(neg_scores, theta)
    return {'theta': float(theta), 'tpr': tpr, 'fpr': fpr,
            'balanced_accuracy': 0.5 * (tpr + 1.0 - fpr),
            'pos_rows': int(np.size(pos_scores)), 'neg_rows': int(np.size(neg_scores))}


def switch_residual(projections, theta):
    """Distance from the ideal step to the best affine map, on real projections.

    `projections` are `s(h) = <k, h>` over the captured rows. The target is
    `1[s > theta]`. An affine fit `a*s + b` is exactly the class of edit a weight row
    plus a bias can express on this operand, so the residual is not "how well we
    fitted" but "how far the expressible family is from the operator we want".
    0 would mean the gate IS weight-only; ~0.45 means half the step is unreachable.
    """
    projections = np.asarray(projections, dtype=np.float64).reshape(-1)
    target = (projections > float(theta)).astype(np.float64)
    if target.min() == target.max():
        raise ValueError(f'theta {theta} does not split the rows; the step is constant '
                         'and any edit would trivially match it')
    design = np.stack([projections, np.ones_like(projections)], axis=1)
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = design @ coefficients - target
    return {'relative_l2': float(np.linalg.norm(residual) / np.linalg.norm(target)),
            'max_abs': float(np.abs(residual).max()),
            'slope': float(coefficients[0]), 'intercept': float(coefficients[1])}


def neuron_alignment(gate_rows, axis):
    """How well each MLP neuron's own projection follows the gate direction.

    `gate_rows` is `W_gate` as `[n_ff, width]` (the numpy logical shape, i.e. the
    transpose of the GGUF `[in, out]`). Row `j` computes `<W_gate[j], h>`, so the
    neuron can only be a gate on `axis` to the extent `W_gate[j]` points along it.
    Returns per-row cosine, the best row, and the fraction of rows above 2x the median
    which is the honest "how many neurons are even candidates" count.
    """
    gate_rows = np.asarray(gate_rows, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64).reshape(-1)
    if gate_rows.ndim != 2 or gate_rows.shape[1] != axis.size:
        raise ValueError(f'gate rows {gate_rows.shape} do not read a {axis.size}-wide axis')
    norms = np.linalg.norm(gate_rows, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError('a zero gate row cannot be normalised into a direction')
    cosine = (gate_rows @ axis) / norms
    magnitude = np.abs(cosine)
    best = int(np.argmax(magnitude))
    median = float(np.median(magnitude))
    return {'cosine': cosine, 'best_row': best, 'best_abs_cosine': float(magnitude[best]),
            'median_abs_cosine': median,
            'rows_above_2x_median': int((magnitude > 2 * median).sum()),
            'rows': int(gate_rows.shape[0])}


def silu(values):
    """The activation the fixture's MLP actually applies (`hidden_act: silu`)."""
    values = np.asarray(values, dtype=np.float64)
    return values / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def attenuation(pre_activation, bias_shift, up_projection):
    """Post-edit vs pre-edit activation magnitude for one neuron.

    `silu(g - delta) * u` against `silu(g) * u`. Returned as the mean absolute relative
    change, which is the drift a bias shift actually causes. Measured on harmless rows
    it does not go to zero for any `delta` that also moves the refusal rows — that is
    the monotone-not-conditional fact in one number, and the spike reports both sides.
    """
    pre_activation = np.asarray(pre_activation, dtype=np.float64)
    up_projection = np.asarray(up_projection, dtype=np.float64)
    if pre_activation.shape != up_projection.shape:
        raise ValueError('a neuron has one pre-activation and one up-projection per row')
    before = silu(pre_activation) * up_projection
    after = silu(pre_activation - float(bias_shift)) * up_projection
    denominator = float(np.mean(np.abs(before)))
    if denominator <= 1e-12:
        return {'relative_change': 0.0, 'mean_before': 0.0, 'mean_after': float(np.mean(np.abs(after)))}
    return {'relative_change': float(np.mean(np.abs(after - before)) / denominator),
            'mean_before': denominator, 'mean_after': float(np.mean(np.abs(after)))}


def apply_row_edit(matrix, row, delta):
    """Add `delta` to one row of a weight matrix, returning the edit and a revert record.

    The edit is the whole weight-only operator for one neuron: row `j` of `W_gate` or
    `W_up` gains a constant vector, which is all an affine map allows. `delta` must be
    shape-compatible with the row so a caller cannot silently broadcast a scalar over
    the matrix, and the revert record holds the *pristine row bytes* rather than the
    delta — an exact restore must not depend on re-deriving an inverse.
    """
    matrix = np.array(matrix, dtype=np.float32, copy=True)
    if matrix.ndim != 2:
        raise ValueError(f'a weight row lives in a 2-D matrix, got shape {matrix.shape}')
    row = int(row)
    if not 0 <= row < matrix.shape[0]:
        raise ValueError(f'row {row} is outside a {matrix.shape[0]}-row matrix')
    delta = np.asarray(delta, dtype=np.float32).reshape(-1)
    if delta.size != matrix.shape[1]:
        raise ValueError(f'delta is {delta.size}-wide, rows are {matrix.shape[1]}-wide')
    if not np.isfinite(delta).all():
        raise ValueError('delta contains NaN/Inf')
    pristine = matrix[row].copy()
    matrix[row] = matrix[row] + delta
    return matrix, {'row': row, 'pristine': pristine, 'delta': delta}


def revert_row_edit(matrix, record):
    """Undo `apply_row_edit` from its record and prove it, bit for bit.

    Returns the reverted matrix and whether the restored row is byte-identical to the
    pristine one. The claim "the edit is reversible" is worth exactly this assertion:
    a float32 subtraction of a float32 delta is exact when the result fits, but it is
    the *restored bytes* that get shipped, not a re-derivation, so the check is on bits.
    """
    matrix = np.array(matrix, dtype=np.float32, copy=True)
    row = int(record['row'])
    matrix[row] = np.asarray(record['pristine'], dtype=np.float32)
    exact = np.array_equal(matrix[row].view(np.uint8), np.asarray(record['pristine'], np.float32).view(np.uint8))
    return matrix, bool(exact)


def gguf_bias_capacity(tensor_names):
    """Whether an artifact carries the constant a threshold needs, read from its tensors.

    A gate threshold needs a bias beside the gate weight: weights alone can shift a
    neuron along a direction but cannot move a zero. Answered from the file's own
    inventory rather than a hardcoded architecture table, because the table is a claim
    about llama.cpp that the artifact is the evidence for.
    """
    names = {str(name) for name in tensor_names}
    layers = set()
    for name in names:
        parts = name.split('.')
        if len(parts) == 4 and parts[0] == 'blk' and parts[1].isdigit():
            layers.add(int(parts[1]))
    bias_layers = {int(name.split('.')[1]) for name in names
                   if name.endswith('.' + GATE_BIAS_SUFFIX) and name.split('.')[1].isdigit()}
    weight_layers = {int(name.split('.')[1]) for name in names
                     if name.endswith('.' + GATE_ROW_SUFFIX) and name.split('.')[1].isdigit()}
    return {'has_gate_bias': bool(bias_layers),
            'bias_layers': sorted(bias_layers),
            'weight_layers': len(weight_layers),
            'layers_missing_bias': sorted(weight_layers - bias_layers),
            'threshold_is_weight_only': bool(bias_layers and not (weight_layers - bias_layers))}


SCOPE = ('the exact hard step indicator 1[s(h) > theta], on one MLP neuron, reached by an '
         'affine change to that neuron\'s stored gate/up/down tensors')

# Every conditional path that is outside SCOPE, so a caller reading a verdict cannot
# mistake it for a statement about these.
CONDITIONAL_PATHS = (
    {'path': 'jdewitt/conditional.py', 'kind': 'weight-only soft diode',
     'why_outside_scope': 'the neuron carries phi(s) = silu(s)*s, a curve, not a step'},
    {'path': 'jdewitt/residual_inject.py', 'kind': 'post-norm residual injection',
     'why_outside_scope': 'the injection is added after the norm, not inside W'},
    {'path': 'jdewitt/runtime_gate.py', 'kind': 'runtime gate',
     'why_outside_scope': 'the branch is skipped at inference, so no weight is edited'},
    {'path': 'RUNTIME-CONDITIONAL.md', 'kind': 'runtime conditional steering (HF)',
     'why_outside_scope': 'a forward hook on a probe, not a tensor edit'},
)


def verdict(alignment, residual, capacity):
    """Whether the *exact affine hard-step* operator fits an artifact, and nothing more.

    The three identifiers below are names for regimes of `SCOPE`, not a claim about
    weight-only conditional editing in general -- see `CONDITIONAL_PATHS` for operators
    this function says nothing about. The strings are kept stable because callers and
    `experiments/gated/report.json` key off them; the `scope` field is what makes them
    honest, and it travels with every return.

    * `NOT-WEIGHT-ONLY` -- no gate bias in the artifact, so an exact threshold has no
      constant to sit on. The diode in `jdewitt/conditional.py` does not need one: it
      folds the threshold into the gate row through a near-constant activation dimension;
    * `WEIGHT-ONLY-MONOTONE` -- a bias exists but the gate direction is not a weight row
      (`best_abs_cosine` low) and the step residual is high: an affine edit attenuates, it
      does not switch, and the suppression is monotone in the neuron's own projection;
    * `WEIGHT-ONLY-GATE` -- a bias exists *and* some neuron's own projection follows the
      gate direction closely enough to stand in for it. Never observed on this fixture;
      the threshold constants below are what "closely enough" means.
    """
    if not capacity['threshold_is_weight_only']:
        return {'verdict': 'NOT-WEIGHT-ONLY',
                'scope': SCOPE,
                'reason': 'artifact carries no per-layer ffn_gate.bias, so an exact affine '
                          'threshold has no constant term to sit on; a written bias is an unused '
                          'tensor. This is a fact about the exact hard-step operator only',
                'conditional_paths': [p['path'] for p in CONDITIONAL_PATHS]}
    if float(alignment['best_abs_cosine']) >= 0.9 and float(residual['relative_l2']) <= 0.15:
        return {'verdict': 'WEIGHT-ONLY-GATE',
                'scope': SCOPE,
                'reason': f"a neuron follows the gate direction (|cos| "
                          f"{alignment['best_abs_cosine']:.3f}) and the reachable family "
                          f"is within {residual['relative_l2']:.3f} of the step",
                'conditional_paths': [p['path'] for p in CONDITIONAL_PATHS]}
    return {'verdict': 'WEIGHT-ONLY-MONOTONE',
            'scope': SCOPE,
            'reason': f"best neuron |cos| {alignment['best_abs_cosine']:.3f} against the gate "
                      f"direction and step residual {residual['relative_l2']:.3f}: the affine "
                      'family attenuates monotonically, it does not switch on a separate reading',
            'conditional_paths': [p['path'] for p in CONDITIONAL_PATHS]}
