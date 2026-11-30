# The additive update engine: any tensor, one guarantee

`jdewitt.update` is a per-tensor edit that does not depend on a writeback geometry. The
existing operators are tied to one: `rdo-pt` fits `W <- W - A (A^T W)` for a tensor whose
output width is the residual width, and `--null-space` protects directions by projecting
them off `span(W H)` for that same writeback. This module takes any two-dimensional
tensor `theta`, a behaviour gradient `G` for it, and the inputs `H` that must not move,
and returns a low-rank additive step

    Delta theta = -A B^T                 A [out, r], B [in, r]

whose retained outputs are fixed by construction. It is numpy only: no torch, no model,
no capture hook. Nothing here rewires `rdo-pt`; the engine is a separate deliverable a
caller can point at any selected tensor.

## The guarantee

> **On the recorded retained rows `h_j`, the edited linear map changes by exactly
> `-A (B^T h_j) = 0` -- in exact arithmetic identically zero, in float64 at the
> `O(eps * kappa * ||A|| ||h_j||)` floor -- while the behaviour objective falls to first
> order by `<G, -A B^T>`.**

That is the whole claim, and the tests hold it to `< 1e-8` (measured ~`1e-15`). Two
qualifiers are part of it and are not optional footnotes:

* **First order, recorded rows only.** For a nonlinear network
  `delta f(h_j) = J(h_j) Delta theta h_j + O(||Delta theta h_j||^2)`. The first term
  vanishes on the recorded rows because `B` is orthogonal to the kept activations; the
  second is not covered.
* **The assumption it does not cover:** nonlinear interactions beyond the recorded
  rows. `H` must be the input this tensor actually receives on the corpus being
  preserved. New inputs, a different preprocessing/dtype/quantization path between the
  capture and the edit, or a large step whose second-order term matters are outside the
  guarantee. The engine cannot detect any of those; it can only report the rank, the
  conditioning and the predicted change on the rows it was given.

A non-zero step needs a non-empty null space. If the retained rows span every input
dimension, the only step that fixes all of them is zero, and the engine refuses rather
than quietly returning an unconstrained edit.

## The algebra

`theta` is `[out, in]`; `H` is `[kept, in]` with one row per retained activation; `G` is
`[out, in]`. For a linear map the retained output on a row `h` is `theta h`, so

    (theta + Delta theta) h - theta h = -A (B^T h).

`A` never appears in that expression's inner factor, which is why the constraint is on
`B` alone.

1. `H = U_h S_h V_h^T` (thin). `Q = V_h[:, :keep_rank]` spans the kept inputs, with
   `keep_rank` counted by the numpy convention
   `max(shape) * eps * s_max` and the absolute floor `DEGENERATE_S_MAX = 1e-12`
   (shared with `jdewitt.nullspace`).
2. The behaviour gradient is projected with `P = I - Q Q^T`:
   `M = G P = G - (G Q) Q^T`. Since `M^T = P G^T`, every right singular vector of `M`
   lies in `range(P)`, so truncating `M = U S V^T` to rank `r` names admissible
   directions directly. The complement basis is never materialised, so the cost is the
   gradient's factorisation rather than an `[in, in]` matrix.
3. `B = V_r diag(s_r)` carries the projected behaviour signal, so the design Gram is
   `B^T B = diag(s_i^2)`. `A` is the ridge-regression solution on that design:

       A = lr * M_r B (B^T B + ridge I)^{-1}
         = lr * U_r diag(s_i^2 / (s_i^2 + ridge))

   and the step is `Delta theta = -A B^T`. `ridge = 0` is the truncated SVD step on the
   projected gradient; `ridge > 0` is the Tikhonov-damped version.

The first-order behaviour change is `-<G, Delta theta> = lr * sum_i s_i^4 / (s_i^2 +
ridge) >= 0`: the step always descends the objective to first order, and `ridge` only
shrinks it. The retained-output change is `-A (B^T H^T)`, identically zero because
`B^T H^T = diag(s_r) V_r^T V_h[:, :keep_rank] = 0`.

## API

### `fit_additive_delta(grad_behaviour, activations_keep, rank, lr=1.0, ridge=0.0)`

Returns an `AdditiveUpdate` that unpacks as `A, B, diagnostics`.

| operand | shape | meaning |
|---|---|---|
| `grad_behaviour` | `[out, in]` | `dL/dtheta` for the behaviour objective |
| `activations_keep` | `[kept, in]` | the tensor's recorded INPUT activations on the corpus that must not move |
| `rank` | int >= 1 | maximum rank of the added matrix |
| `lr` | float > 0 | step scale, folded into `A` |
| `ridge` | float >= 0 | Tikhonov damping on the coefficient solve |

A tensor of higher rank is flattened to `[out, in]` and the activations flattened the
same way; the guarantee is about that reshape. The retained activations must be the
tensor's actual inputs, in the same dtype/layout that the edit will be applied in.

`diagnostics` (all measured, none inferred):

| field | meaning |
|---|---|
| `rank` | effective rank actually fitted |
| `rank_requested`, `rank_limited_by` | what was asked; `signal` when the gradient's numerical rank cut it |
| `keep_rank`, `null_dim` | numerical rank of `H` and the input dimension left free |
| `keep_samples` | rows of `H` |
| `keep_cond` | `s_max / s_keep_rank` of `H` -- how well the kept span is defined |
| `cond` | condition number of the ridge normal matrix `diag(s^2) + ridge I` |
| `cond_raw` | `s_1 / s_r` of the projected behaviour spectrum (undamped) |
| `spectrum` | the retained `s_i` |
| `predicted_behaviour_drop` | `-<G, Delta theta>` (positive = descends) |
| `predicted_keep_change_norm` / `_max` | Frobenius / max-abs of `Delta theta H^T` on the recorded rows |
| `predicted_keep_change_relative` | the same Frobenius residual divided by `||Delta theta||_F ||H||_F`: scale-free, `<= 1` by submultiplicativity and ~`eps` at the SVD's numerical rank |
| `behaviour_fraction_available` | `||G P||_F / ||G||_F`: the share of the gradient the constraint leaves reachable |

### `predicted_change(update, activations)`

`Delta theta @ h` for each row of `activations`: `[n, out]` for an `[n, in]` block,
`[out]` for a single `[in]` vector. On the recorded kept rows it is the guarantee's
left-hand side; on any other row it is the first-order prediction, not a claim about a
nonlinear net's output there. Accepts an `AdditiveUpdate` or a plain `(A, B)` pair.

### `delta(update)` / `apply_update(tensor, update)`

`delta` is `-A B^T`; `apply_update` returns `tensor + delta(update)` and checks the
shape. Applying, writing, quantizing and serving are the caller's steps, deliberately not
hidden here.

## Refusals

Every refusal is an `UpdateRefused` with a stable code, raised before any factor is
returned. Each one means the honest answer is "no step", not a weaker guarantee.

| code | when |
|---|---|
| `UPDATE_INPUT` | non-2-D or non-finite gradient/activations, mismatched widths, `lr <= 0` |
| `UPDATE_RANK_INVALID` | not an integer, `< 1`, or larger than `min(out, in)` |
| `UPDATE_RANK_EXCEEDS_NULL` | larger than the dimension the retained activations leave free |
| `UPDATE_RIDGE_INVALID` | negative or non-finite `ridge` |
| `UPDATE_KEEP_EMPTY` | `activations_keep` has zero rows: nothing to protect |
| `UPDATE_KEEP_DEGENERATE` | kept activations have numerical rank 0 (all-zero or rounding noise) |
| `UPDATE_NULL_SPACE_EMPTY` | kept activations span every input dimension: only the zero step is protected |
| `UPDATE_NO_SIGNAL` | the gradient has no component outside the kept span: no protected step descends |

All eight are registered in `jdewitt.errors.EXPLAINER`, so `error_code()` and
`explain-error` name them and their agent action.

A kept set of rank `r < in` is **not** degenerate: it leaves `in - r` input dimensions
free, and that is the room the update uses. The refusals cover the two ends of that
scale -- rank 0 (no input subspace to be orthogonal to, so any claim of protection is
vacuous) and rank `in` (no room left, so only the zero step is protected) -- not the
ordinary low-rank case in between.

## Ridge: what it fixes and what it does not touch

`ridge` acts only on `A`. It lowers the condition number of the normal matrix
`diag(s_i^2) + ridge I` toward 1, damping directions whose behaviour signal is below
`sqrt(ridge)`. Because `B`'s column space is untouched, the keep guarantee is identical
at every ridge value; the planted `[10, 1, 0.05]` fixture in `tests/test_update.py`
asserts that across a ladder while the reported `cond` falls from `cond_raw^2` (`4e4`)
to ~`2`. The price is progress: the predicted drop is monotonically non-increasing in
`ridge`, which is also asserted.

## Worked example

`python3 scripts/update_engine_check.py` -- a shared `tanh` trunk feeding three linear
heads, editing one `[5, 8]` head, 48 retained rows of numerical rank 3 in 8 dimensions:

```
fit: rank 2 (requested 2), cond 12.5344, cond_raw 3.5404, ridge 1e-09, lr 1
predicted behaviour drop (first order) : 0.280490
behaviour loss (branch 0)              : 0.194929 -> 0.043806 (drop 0.151124)
predicted keep change                  : max 8.025e-16  norm 3.165e-15
measured keep change                   : max 7.345e-16  norm 3.192e-15
relative keep residual                 : 1.807e-16  (||dTheta H^T|| / (||dTheta|| ||H||))
||H B|| (kept rows vs the update input factor): 3.165e-15

unprojected control (same truncation, no keep projection):
  keep change max 1.710285  norm 5.628302  (bar: > 1e-2)
```

The control is the same `_truncated_step` applied to the raw gradient -- identical
truncation and ridge, only the projection removed. It moves the retained outputs by
`1.71`, which is what the projection buys; the script exits non-zero if that control ever
stops moving them or the fitted step ever does.

## Boundary against the existing operator

| | `rdo-pt` | `jdewitt.update` |
|---|---|---|
| geometry | residual-wide writeback only | any `[out, in]` tensor |
| operator | `W <- W - A (A^T W)` | `theta <- theta + (-A B^T)` |
| protection | direction projected off `span(W H)` | update input factor orthogonal to the kept activations |
| needs | torch, checkpoint, capture hooks | numpy arrays the caller already has |
| first-order objective | model loss + retention KL through a real forward | caller's gradient |

Both are legitimate; they answer different questions. This module does not change
`rdo-pt`, and `tests/test_update.py` does not import it.

## Reproducing

```bash
python3 scripts/update_engine_check.py          # demo + pass/fail, exit code is the verdict
python3 -m pytest tests/test_update.py -q       # 25 tests, numpy only
```

The test file runs without torch (it asserts, in a fresh subprocess, that importing the
engine does not load `torch`). On an environment where the repo's root `conftest.py`
needs torch for the rest of the suite, run it as
`python3 -m pytest tests/test_update.py -q -o addopts="" --confcutdir=tests`.
