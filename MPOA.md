# MPOA and biprojected projection modes

Two more options on the rank-k / RDO apply path, next to the four in `MODES.md`. **Both
are off by default**; a flags-off run is byte-identical to the base commit (`8239a6e`),
measured against a pristine tree (§6). Module: `jdewitt/projections.py`. Check script:
`scripts/mpoa_check.py` (23 checks). Tests: `tests/test_mpoa_projection.py` (21).

| flag | meaning |
|---|---|
| `--mpoa row` \| `tensor` | magnitude-preserving orthogonal ablation (§1) |
| `--biproject-basis PATH` | two-sided projection, second basis supplied: `.npy`/`.pt` `(m, width)`, or `.npz` whose array names are the other-side widths (`{"256": ..., "512": ...}`) (§2) |
| `--biproject-derive` | two-sided projection, second basis derived from the weight (§2.2) |
| `--biproject-key` | key inside the basis file |

Available on `jdewitt edit` and `jdewitt edit-quantized`; `--roundtrip-check` covers the new
modes unchanged. Library: `ProjectionModes(mpoa=..., biproject=...)`.

Notation: `W` is `(out, in)`; `D` is the fitted `(k, width)` row-orthonormal block;
`P = D^T D`; `s` is `--scale`. Output-space edits project the left (`P_L W`), input-space
edits the right (`W P_R`).

## 0. Provenance — what is published, what is mine

Sourced (fetched and read, not recalled):

* **MPOA, rank-1, per row.** Jim Lai (grimjim), *Norm-Preserving Biprojected Abliteration*,
  HF blog, 2025-11-06 (huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration;
  code github.com/jim-plus/llm-abliteration). The blog's code splits `W` into per-output-row
  norm and unit direction, ablates the direction, renormalises, recombines. The name
  "Magnitude-Preserving Orthogonal Ablation" is Lai's own (ORBA post, 2026-03-24) and is
  what Heretic calls it. Heretic (p-e-w/heretic, `modifiers/abliteration.py`,
  `row_normalization=full`, contributed in PR #52) implements it as: take the row norms;
  `F.normalize` the rows; `W += -w v (v^T W)`; `F.normalize` again; multiply by the original
  row norms; **approximate the resulting delta by a rank-3 LoRA** (it is not rank 1 once
  the per-row rescale is applied).
* **Projected abliteration** (Lai, Oct 2025): `r_proj = r - (r . mu) mu / ||mu||^2`, the
  refusal direction orthogonalised against the harmless mean.
* **"Biprojected"** in Lai's sense is that direction step applied when a direction measured
  at one layer is used at another: the target layer's harmless component is removed from
  the direction. It is a **direction-space** operation.

Not published, mine — say so wherever these are quoted:

* **Two-sided weight biprojection** `(I - sP_L) W (I - sP_R)` (the form the task named).
  Lai's "biprojection" is *not* this. I found no published definition of a two-sided weight
  projection under that name. It is a well-defined linear operation and the formula is
  checked (§2), but the name and the claim that it helps capability are **unsourced**.
* The `readout` derivation of the second basis (§2.2).
* **Rank-k MPOA** (`k > 1`). Lai and Heretic are rank-1; applying `I - D^T D` to unit rows
  is my generalisation, consistent with the rank-1 case (checked: k=1 and k=3 both restore
  every row norm).
* The `tensor` variant. The blog's code is per-row. A Frobenius form appears in a third-party
  survey (`OBLITERATUSc/docs/RESEARCH_SURVEY.md`), which I could not match to a primary
  source; it is included because the task asked for a per-tensor variant, and §1 shows it is
  the existing `--norm-preserve frobenius`.
* Lai's direction-space biprojection needs no new code: it is `--protect-basis` with the
  harmless mean as a one-row basis, rank 1. `test_grimjim_direction_biprojection_is_the_existing_protect_mode`
  pins that identity numerically.

Nothing here depends on proprietary code. I have not seen any competitor's closed source;
if one ships a variant beyond the above (for example a different rank-k MPOA, or a
different second basis), its definition is unpublished to me and not reproduced.

## 1. MPOA

```
row:     Wh_i  = W_i / ||W_i||_2                       (zero rows stay zero)
         Wh'   = (I - s P_L) Wh (I - s P_R)             (only the requested side(s))
         W'_i  = ||W_i||_2 * Wh'_i / ||Wh'_i||_2
tensor:  same with the scalar ||W||_F in place of every ||W_i||
```

Differences from what is already in the repo, all measured (synthetic 48x32, seeded):

* **Row MPOA is not `--norm-preserve row`.** `norm-preserve row` rescales `W - P W`; MPOA
  projects `W_i / ||W_i||`, so every output row contributes equally to the projection
  coefficient `D Wh`. In **input space** the two are identical (the projection is linear
  within a row): max |difference| = 0.0. In **output space** the deltas differ by 14.95 %
  (relative, rank 3; cos 0.9888).
* **Tensor MPOA is `--norm-preserve frobenius`.** Everything before the last rescale is
  linear. Max |difference| = 0.0. It is exposed because it was asked for, not because it
  is new.
* **Norms.** Plain removal moves worst-row norm by 0.137 / 0.161 / 0.147 (output rank 1,
  output rank 3, input rank 2). MPOA row: 1.96e-9 / 2.68e-9 / 2.53e-9 before the float32
  cast, 1.2e-7 after. Tolerance gate: `--norm-tolerance` (default 1e-3), refused with
  `NORM_TOLERANCE` if missed; `1e-12` is refused (float32 cast cannot hold it).
* **Orthogonality is exact only in some cases.** `||D W'|| / ||D W||` of the shipped tensor:

  | variant | residual |
  |---|---|
  | unit-row projection, before the rescale | 2.2e-16 (max abs `D Wh'`) |
  | output space, tensor | 8.0e-9 |
  | input space, row | 8.2e-9 |
  | input space, tensor | 1.1e-8 |
  | **output space, row** | **0.1227** |
  | (reference: output space, `norm-preserve row`) | 0.0636 |

  Output-space row MPOA cannot be both: `D` mixes rows and the rescale is per row, so the
  shipped tensor keeps a residual of the removed direction (12 % on the synthetic tensor,
  4.6 % worst tensor on the loop fixture). This is the same approximation Heretic makes
  explicit with its LoRA rank. It is reported per tensor as
  `projection_modes.leakage.shipped.left_residual`, never hidden.
* **Degenerate rows.** A row whose whole direction was the removed one (projected length
  < 1e-6 of unit, i.e. float32 noise) cannot be rescaled. It is left as noise, counted in
  `mpoa.degenerate_rows`, and excluded from the norm claim; the report says how many.
* **Refusals (`INPUT_ERROR`).** `--mpoa` with `--norm-preserve` (would rescale twice),
  `--protect-basis` or `--winsor-quantile` (the rescale re-injects the protected readout /
  invalidates the clipped delta). Same geometry argument as `row` + `protect` in `MODES.md`.

## 2. Biprojection

```
W' = (I - s P_L) W (I - s P_R) = W - sP_L W - sW P_R + s^2 P_L W P_R     (s = 1: W - aa^T W - W bb^T + aa^T W bb^T)
```

Checked against the four-term expansion computed independently: max |gap| 5.2e-8 (float32).
The projectors act on different axes, so they commute. `s = 0` is a no-op (delta exactly 0);
`s = 0.5` matches the `(I - 0.5P)` form to 2.6e-8.

### 2.1 Supplied second basis
`--biproject-basis` carries `B` on the **other** side (`(m, in)` for output-space edits,
`(m, out)` for input-space). Widths differ per tensor kind in a real model (the loop fixture
has attention-out at 256 and FFN-down at 512), so a `.npz` named by width is accepted; a
missing or wrong width raises, it does not guess.

### 2.2 Derived second basis (`--biproject-derive`)
`B` = orthonormal row space of the fitted block's readout, `D W` (output space) or
`(W D^T)^T` (input space). Consequence, proved and checked (gap 5.8e-8): since the rows of
`D W` lie in `span(B)`, `P_L W P_R = P_L W`, and the four terms collapse to
`W' = W (I - P_B)`. A derived biprojection is therefore a **one-sided removal of the readout
from every row**, which is a larger edit than the plain one (energy ratio 1.44x on the
synthetic tensor). Use it knowing that; a supplied basis is the safer reading of "second side".

### 2.3 Leakage, measured
For the shipped (float32) tensor and, side by side, the plain one-sided edit:
`left_residual = ||P_L W'|| / ||P_L W||`, `right_residual` likewise (0 = removed, 1 = untouched),
`*_energy_fraction = ||P delta|| / ||delta||`, plus `edit_energy_ratio` and `cos_to_one_sided_plain`.

| 48x32, rank 3 + supplied rank-2 `B` | left residual | right residual |
|---|---|---|
| biprojected edit | 2.5e-8 | 3.0e-8 |
| one-sided plain edit | 0.0 | **0.965** |

The 0.965 is the point of the metric: a one-sided edit leaves ~97 % of the `B` side in place.
A control (`leakage_metric_sees_unprojected_side`) confirms the metric reads 0.978 on an
unrelated basis, so it is not a rubber stamp. `MPOA + biproject` composes: row norms 5.3e-9,
right residual 1.2e-8, left residual 0.117 (the same per-row-rescale caveat as §1).

## 3. Round trip: quantize / dequantize

`roundtrip_by_codec(weight, axes, ...)` encodes the edited float tensor with the real codec,
decodes it, and reports `cos(stored - original, intended delta)` for the mode and for the
plain removal. 256x256 seeded Gaussian, rank 3, `edit - original` in float32:

| mode | Q8_0 | Q6_K | Q4_K |
|---|---|---|---|
| plain | 0.998844 | 0.987548 | 0.84144 |
| mpoa row | 0.998826 | 0.987335 | 0.838595 |
| mpoa tensor | 0.998834 | 0.987434 | 0.840049 |
| biproject (supplied) | 0.999304 | 0.992401 | 0.895064 |
| biproject (derived) | 0.999426 | 0.993727 | 0.911363 |
| mpoa row + biproject | 0.999291 | 0.99227 | 0.893635 |

MPOA costs 0.00002-0.003 of cos against plain at every codec: its delta is not smaller, the
rescale just spreads it across rows. Biprojection's higher cos is a **signal-to-noise
effect** (a larger delta over a fixed quantisation floor), not evidence the edit is better.
On the real apply path (loop fixture, `--roundtrip-check`, q8_0, 4 tensors): flags off
0.998123, `--mpoa row` 0.998118, `--mpoa tensor` 0.998112, biproject supplied 0.998713,
derived 0.998773; `writer_max_deviation` is 0.0 in every case (the shipped bytes equal the
checker's own re-encode).

## 4. Fixture apply path (shipped 2-layer loop fixture, 4 edited tensors, 2 untouched)

| run | norm worst rel. dev. | left res. max | right res. max | untouched bytes moved |
|---|---|---|---|---|
| flags off | - | - | - | 0 |
| `--mpoa row` | 9.5e-9 | 0.0465 | - | 0 |
| `--mpoa tensor` | 2.2e-10 | 2.7e-8 | - | 0 |
| `--biproject-basis` (npz) | (plain drop 7.9e-3, no claim made) | 2.6e-8 | 2.9e-8 | 0 |
| `--biproject-derive` | (plain drop 7.8e-3, no claim made) | 2.6e-8 | 1.9e-8 | 0 |
| `--mpoa row --biproject-basis` | 9.0e-9 | 0.0464 | 2.8e-8 | 0 |

## 5. Falsifiers (the checks can fail)

The plain projection fails the row-norm check (dev 0.161); a deliberately rank-short kernel
fails the orthogonality check (residual 0.589); the unrescaled unit-row projection fails the
row-norm check (0.158). The check script asserts all three fail, so a green run is not
vacuous.

## 6. Flags off is unchanged

* `project_with_modes(..., ProjectionModes())` and `modes=None` return `axis_delta` bit for bit.
* `modes_from_args` returns `None` when no flag is set (old and new flags alike).
* `ProjectionModes.to_json()` omits the `mpoa` / `biproject` keys unless set, so runs using
  only the older modes serialise as before.
* The same `edit-quantized` command, run by this tree and by a pristine copy of master at
  `8239a6e`, produced identical output files: sha256 `d9b5cbaa34bdadd8...` both, 397408 bytes
  (`JDEWITT_MPOA_BASELINE=<pristine tree> python scripts/mpoa_check.py`; with it unset the
  check fails rather than comparing the tree with itself).
* The pre-existing `scripts/projection_modes_check.py`: 28 passed, 0 failed, unchanged.

## 7. Limits

* MPOA's benefit (Lai's UGI/NatInt numbers on Gemma-3-12B) is a single community-leaderboard
  result; this repo has **no** capability or refusal measurement of MPOA, and none was run
  (no model, no GPU). What is verified is the arithmetic, the norm and orthogonality
  claims, and the codec round trip.
* Heretic's maintainer argues magnitude preservation may not be correct in general (a
  harmful/harmless magnitude difference is part of the signal); the mode is opt-in for that
  reason.
* The per-row rescale touches every row, so the MPOA edit is dense (not rank-k); LoRA export
  (`LORA.md`) of an MPOA delta is not exact at rank k. I did not touch the LoRA path.
