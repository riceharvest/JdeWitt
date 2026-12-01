# Two null-space modes: the recorded span and the ridge-whitened covariance

`rdo-pt fit --null-space N` holds one direction per writeback tensor off the writes a
retention corpus needs. It has two metrics:

    --null-space-mode span     (default)  project off span(W H), Euclidean
    --null-space-mode leace               project off span(W H), ridge-whitened

`span` is the committed operator and is byte-identical to the pre-mode code when the
flag is absent. `leace` is opt-in, records the ridge, and is the same constraint taken
in a different metric -- with one consequence that matters and one that is easy to
overclaim. Both are in `jdewitt/nullspace.py`; the fit wiring is shared, so the override
builder, the `--hook-fit` path and the stored axes all see the same protected direction.

## The contract both modes keep

For a writeback tensor with frozen weight `W` `[out, in]` and captured keep activations
`H` `[in, n]`, the corpus writes are `B = W H`. The rank-1 removal
`W' = W - a (a^T W)` moves them by

    W' H - W H = -a (a^T B)

so "the edit does not change these writes" is exactly

    a^T B = 0          a is orthogonal to the column space of B.

Both modes return a unit `a'` that satisfies this on the protection set, and both apply
it at the same places: every optimiser step (`protected` / `protected_rows`), the forward
hook, and the direction written to the axis file. Neither adds a differentiable op, so
the gradient stays the gradient of the projected forward pass.

## span: exact on the rows it was shown

`a' = normalize((I - Q Q^T) a)` with `Q` an orthonormal basis of `span(B)` over the first
`N` corpus positions. By construction `a'^T B = 0` for those `N` positions -- zero, to
rounding, not "small". The cost is reported as `mean_cos_retained`: the cosine between the
fitted direction and the protected one. If the fit wants a direction the corpus forbids,
that number is small and the axis under-removes by that much.

What it does not see: the distribution the `N` rows were drawn from. `N` rows span an
`N`-dimensional subspace, and the keep writes vary along every direction those rows only
weakly indicate. A held-out corpus position writes through them freely.

## leace: the same constraint over the covariance's span

    C   = B - mean over positions                       (centred writes)
    S   = C C^T / (n - 1) + ridge I                     (the keep covariance, ridged)
    B_w = S^{-1/2} B                                    (the whitened writes)
    U   = orthonormal basis of span(B_w)                 (the whitened capability subspace)
    a'  = normalize(S^{1/2} (I - U U^T) S^{-1/2} a)

The `S^{+-1/2}` factors are `jdewitt.erasure.leace_factors`' transform -- `variance =
s^2 / (n - 1)` along the centred sample's own axes, scaled by `(variance + ridge)^{+-1/2}`
-- with the ridge also applied to the orthogonal complement (`ridge^{+-1/2}`), so the
operator is exact rather than truncated at the sample's rank.

The guarantee survives the conjugation: `a'^T B = a^T S^{1/2} (I - U U^T) B_w`, and
`(I - U U^T)` annihilates every column of `B_w`. So `leace` also leaves the captured writes
exactly unchanged, and it chooses, among the directions that do, the one the covariance
says the keep distribution varies along least.

## What is provably the same, and measured

`S` is built from `B`, so `span(B)` is an invariant subspace of `S`; whitening is then a
congruence that commutes with the projector and cancels. Two identities follow, both
pinned in `tests/test_nullspace_leace.py`:

1. **Same sample, same operator.** With the covariance estimated from exactly the rows
   `span` protects, `leace` IS `span`. Measured maximum absolute difference over
   width 12/40/64/128 with 5/9/17/33 rows: `1.1e-13`, `2.2e-13`, `2.3e-13`, `2.2e-13`
   (float64), and the reported `cos_retained` agrees to the same order.
2. **Wider sample, span over that sample.** In general `leace` is the span projection over
   the covariance's span: `--null-space-mode leace` with `--null-space N` gives the same
   direction as `--null-space-mode span` at `N = len(capture)`.

Identity 1 is why the mode is described as a *metric*, not a second operator, and it is
worth knowing before reading any claim that a covariance-aware projection protects
something the span projection cannot protect at the same sample size. It cannot: the
finite sample's covariance has no support outside its own span.

What `leace` actually buys is the **wider protection set**. In `leace` mode the fit
captures the whole retention corpus (up to `CORPUS_TOKENS = 96` ids) and estimates the
covariance over all of it; `--null-space N` still bounds the capture and is recorded, but
the exactness claim is made on every captured position, not only the first `N`. A corpus
of 96 positions protects 96 directions instead of `N`.

## The fixture: where the wider set pays

Synthetic, numpy only (`tests/test_nullspace_leace.py`): width 256, a keep covariance with
24 dominant modes at variance 100 over a noise floor of 0.02, `N = 6` recorded rows and 64
captured positions, a refusal direction half inside the dominant subspace and half outside
it. `span` sees only the 6 recorded rows; `leace` sees the covariance of all 64.

Keep-write norm `||a'^T W H||` (RMS per position) on 3000 **held-out** draws from the same
covariance, each direction rescaled to a unit dot with the refusal direction it replaces
("equal refusal alignment"):

| seed | cos(refusal, span / leace) | span | leace |
|-----:|---------------------------|-----:|------:|
| 0 | 0.938 / 0.785 | 4.0434 | 0.2442 |
| 1 | 0.970 / 0.787 | 4.4765 | 0.2201 |
| 2 | 0.964 / 0.779 | 4.5180 | 0.2894 |

Both directions are exactly 0 on the six recorded rows (to ~1e-15). The difference is what
the 58 positions the span mode never saw cost it on a fresh draw: the dominant modes are
resolved by 64 samples and only weakly indicated by 6.

The advantage is a property of the *capture ratio*, not a constant. Same fixture, seed 0,
recorded rows swept up to the capture length:

| `--null-space N` | span | leace | ratio |
|-----:|-----:|------:|------:|
| 4 | 4.0559 | 0.2442 | 0.060 |
| 6 | 4.0434 | 0.2442 | 0.060 |
| 12 | 3.3919 | 0.2442 | 0.072 |
| 24 | 0.6552 | 0.2442 | 0.373 |
| 48 | 0.3102 | 0.2442 | 0.787 |
| 63 | 0.2521 | 0.2442 | 0.969 |

At `N = 63` (the full capture, minus the centring degree of freedom) the two modes are the
same operator and the ratio is 1. If your `N` is already the whole corpus, `leace` adds
nothing but the diagnostics -- and that is identity 2 above, measured.

## The ridge: a conditioning knob, not a strength knob

`--null-space-ridge R` (default `1e-3`) is the `R` in `S + R I`. It is validated as
positive and finite and it is recorded in the fingerprint, but it does **not** move the
protected direction: every positive ridge returns the same unit `a'` to float64 rounding
(asserted for 1e-6 through 1.0 in `tests/test_nullspace_leace.py`). The proof is identity
1 again -- `S`'s eigenbasis leaves `span(B)` invariant, so the conjugation cancels for any
`R`.

What it does change:

* the **scale** of the whitened diagnostics (`whitened_norm_retained`,
  `mahalanobis_norm_ratio`), which is why they are reported with the ridge beside them;
* the **numerical conditioning** of the round trip, because the whitening multiplies the
  off-span part of a direction by `1/sqrt(R)`. In float32 on the fixture, the leace
  direction's error against the float64 reference is:

  | ridge | 1e-9 | 1e-6 | 1e-3 | 1e-1 |
  |---|---:|---:|---:|---:|
  | max abs error | 3.6e-3 | 1.3e-4 | 3.4e-6 | 4.3e-7 |

  The default `1e-3` keeps the error at ~1e-6 of a unit direction on activations of order
  1. A ridge of 1e-9 starts to whiten the capture's own float32 rounding and is not a
  better protection -- it is the same protection with noisier arithmetic.

So: leave the ridge at its default unless you are diagnosing conditioning. Do not read a
smaller ridge as "stronger".

## Costs and refusals

* **Alignment cost.** `leace` protects a superset of the span mode's subspace, so
  `mean_cos_retained` is lower by construction (0.78-0.79 vs 0.94-0.97 on the fixture).
  The fit re-optimises inside the protected manifold, so this is the cost of the wider
  constraint, not a bug -- and the equal-alignment table above is the reward side.
* **Capture.** `leace` captures the whole corpus (up to 96 tokens) instead of `N`: one
  hooked forward over those positions, and the stored `H` is `[in, 96]` per target instead
  of `[in, N]`. The positions are the same slice the KL term already reads, so nothing is
  decoded twice.
* **Refusals.** A ridge that is not positive and finite (`0`, negative, `NaN`, `inf`), a
  capture of one position (no covariance to estimate), non-finite writes, and a capture
  whose position count differs between targets all raise. A target whose writes are
  all-zero is degenerate: the direction is returned UNCHANGED and named in
  `null_space['degenerate_targets']` -- never renormalised, which would claim a
  protection that does not exist.

## Reading the fingerprint

`span` keeps exactly the block it always wrote, so a span fit stays byte-identical:

    "null_space": {"enabled": true, "tokens": 32, "targets": 48,
                   "mean_cos_retained": 0.94, "rank_min": 30, "rank_max": 32}

`leace` adds the facts that name the mode and its sample:

    "null_space": {"enabled": true, "mode": "leace", "ridge": 0.001,
                   "tokens": 32, "covariance_samples": 96, "targets": 48,
                   "mean_cos_retained": 0.79,
                   "mean_whitened_norm_retained": 0.006,
                   "rank_min": 95, "rank_max": 95}

`mean_whitened_norm_retained` is the mean of `||S^{1/2} a'|| / ||S^{1/2} a||`: the
fraction of the direction's expected keep-write (`E[(a^T b)^2] = ||S^{1/2} a||^2`) the
protection leaves. `rank_min`/`rank_max` are the protected ranks (the whitened span),
which is why they are near the capture length rather than near `tokens`.

## Running it

    # the committed operator, unchanged
    jdewitt rdo-pt fit --suite s.jsonl --corpus keep.txt --null-space 32 --out axis.pt

    # the covariance mode (same command otherwise)
    jdewitt rdo-pt fit --suite s.jsonl --corpus keep.txt --null-space 32 \
        --null-space-mode leace --out axis.pt

    # the same fit through the module front door
    python -m jdewitt.rdo_per_target fit --suite s.jsonl --corpus keep.txt \
        --null-space 32 --null-space-mode leace --out axis.pt

Both front doors share `rdo_per_target.fit_command`, so the flags cannot drift; a test
parses both parsers and pins the defaults (`span`, `1e-3`).

## What would falsify this

* If `leace` and `span` disagreed at the same sample by more than float64 rounding, the
  conjugation would be wrong (a sign error, a projector in the wrong coordinates, or a
  missing ridge on the complement fails this first).
* If the fixture's `leace` direction were not orthogonal to every captured write, the
  guarantee would not survive the whitening.
* If the ridge moved the direction, the invariance claim in this document would be false.
* If `leace` did not beat `span` at equal alignment *on this fixture*, the wider sample
  would not be buying anything and the mode should not be shipped.
