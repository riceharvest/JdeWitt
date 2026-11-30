# Quant-aware rounding for edited tensors (`--round-error-diffuse`, `--keep-block-scale`)

Status: two opt-in modes, mutually exclusive, implemented in a copy of `jdewitt` at master
`8239a6e`, **default unchanged** (byte-compared against a pristine `git archive 8239a6e`, below).
`--keep-block-scale` was added after the diffusion measurements showed it was the larger
practical win on a real file; its section is §1b, its numbers §5b. No model, no GPU. Measured on the repo's loop fixture
and on a real public Q4_K_M GGUF (SmolLM2-135M-Instruct, bartowski, rev `09816acd`,
sha256 `2e8040ce…68c2d`).

**Short version of `--keep-block-scale`.** Re-encode each edited block on its *original* scale/min
bytes with plain nearest rounding; refit (the codec's ordinary encode of that block, never a
clip) only where the edited values do not fit. On SmolLM2 at δ ≈ 0.03 step it cuts total error
energy 28.7 → 1.94 (15×) and max absolute error 0.161 → 0.0105, and at larger deltas it costs at
most +0.9% energy (loop fixture, scales 1 and 4; +0.4% on SmolLM2 at 16). It is **not** a way to store a sub-step delta (cos 0.035 at that
scale: the dead zone is still there), and the 15× is a property of the file, not the delta: on
the loop fixture, whose scales this repo's own quantizer wrote, it is 14%. It only applies when
the tensor is re-encoded at its own type.

**Read this first for `--round-error-diffuse` — what the measurements say.** Error diffusion is not a free win on the
metric this repo gates on. It beats nearest rounding on cos(realized, intended) only when the
intended delta is deep sub-step (δ-rms ≲ 0.1 of a grid step), and even there it reaches cos
0.2–0.3, nowhere near a 0.95 floor. From δ-rms ≈ 0.2 step upward nearest rounding has the higher
cos, and nearest rounding always has the lower total L2 error energy (it minimises it per
element; shaping the error cannot go below it). What diffusion does buy at every scale is
**local-sum fidelity**: the per-block sum of the realized delta is 3–20× closer to the intended
sum, i.e. the low-frequency content along the row that nearest rounding throws away in the dead
zone. Whether that moves model behaviour is a model-level question this task could not run
(no GPU). So: it stays opt-in, it does not replace the `--edit-type` ladder, and it is not a way
to clear `--min-cos`. The per-tensor report prints both roundings so the choice is never blind.

## 1. What it is

The edited tensor is re-encoded with the codec's ordinary quantizer; its scale/min bytes are
the grid. Error diffusion then re-chooses only the integer **codes**:

* **Grid.** `value = a·q + b` per element, `a`/`b` read from the block's own bytes
  (`jdewitt/rounding.py` carries a bit-location table per codec: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
  Q4_K, Q5_K, Q6_K; each is checked against the codec's own decoder, exact, in
  `layouts_exact`).
* **Which scale bytes.** When the tensor is re-encoded at its **own** codec (in-place and copy
  writers; a rewrite to the same type) a block keeps its **original** scale/min bytes if the
  edited values fit that grid (every value within half a step of the code range, no zero
  scale). The original weights are then exactly on the grid, so the only error left is the
  rounding of the delta itself. Blocks that do not fit, and every block when the type changes
  (the ladder's Q4_K → q8_0/q6_k), use the codec's refit scales — the same bytes the default
  path ships. The report counts `base_scale_blocks` vs `refit_blocks`.
* **Scan.** Per row (the tensor's last logical dimension), first-order error feedback:
  `x' = x + clip(carry, ±0.5·step)`, `q = clip(round((x' − b)/a))`, `carry = x' − (a·q + b)`.
  This is Floyd–Steinberg restricted to the right-hand neighbour with weight 1.0. Odd rows run
  right-to-left (serpentine), so there is no one-directional drift. The scan is along the row
  because `y = W·x` sums over the row: an error cancelled along the row is cancelled in the
  quantity the model computes. Rows are independent, which is also what lets the scan
  vectorise across rows. Cost on top of the ordinary encode (which it also runs, for the scale bytes and the
  `plain` column), measured on a 4.2M-element tensor: Q8_0 0.84 s total vs 0.06 s plain; Q6_K 3.0 s vs 1.4 s; Q4_K
  4.7 s vs 2.6 s. Working set is row-aligned 4M-element tiles, so an embedding-sized tensor stays bounded.
* **What does not change.** Block structure, byte size, tensor offsets, every untouched tensor
  (verified: same file size and same offsets for in-place pairs; untouched tensors
  byte-identical). A *rewrite* additionally records the policy in its `jdewitt.fingerprint`
  key, so that file's header may grow by one alignment unit (256 B on the loop fixture); tensor
  sizes, qtypes and offsets relative to the data section are identical, and the check asserts
  `Δ file size == Δ data_base`.
* **Not applied (and said so).** F16/BF16/F32, Q2_K/Q3_K and IQ* have no uniform affine code
  grid: the ordinary encode is used and the report says `applied: false` with a reason. In the
  `--edit-type auto` ladder the F16 rung is therefore always the ordinary encode. Per-expert
  (`--moe-axes`), bank and `--delta-gguf` edits refuse the flag with `INPUT_ERROR` instead of
  silently ignoring it.

## 1b. `--keep-block-scale`

* **Rule.** For each block: if the edited values fit the block's original grid (nonzero scale on
  every element and every code `(x − b)/a` within `[qmin − ½, qmax + ½]`), ship the block's
  **original scale/min bytes** plus nearest codes on that grid. Otherwise ship the codec's
  ordinary encode of that block byte for byte (refit). There is no clipping path: a value outside
  the range sends its whole block to refit. `test_a_value_outside_the_kept_grid_refits_its_block_
  instead_of_clipping` builds a block with one element at 3× its largest value: rounding on the
  kept grid would have missed it by many steps, the shipped block equals the codec's own bytes and
  stores the value within half of *its* step.
* **Why it helps.** The default re-fits every block's scale to the edited values. When the stored
  scale is not the one the quantizer's search would pick (a file quantized by another search or
  with an importance matrix), the refit re-rounds the whole base onto a different grid before the
  delta is even considered. Keeping the stored scale re-rounds nothing. The test
  `test_keep_cuts_the_default_paths_rerounding_noise_when_the_stored_scale_is_not_the_refit_scale`
  builds exactly that file.
* **When it applies.** It needs the tensor's own bytes at the same codec: the in-place and copy
  writers, and a rewrite whose `--edit-type` equals the tensor's type or is `preserve`. Across a type
  change (the Q4_K → q6_k/q8_0/f16 ladder) there are no original bytes; the report says
  `applied: false` and the ordinary encode ships. For a Q4_K_M artifact use `--edit-type preserve`.
* **Exclusive** with `--round-error-diffuse` (an argparse group, and a `ValueError` for API
  callers). `--round-max-dev` is refused with it: nearest rounding is within ½ step on a kept block
  by construction, so there is nothing to bound. No revert path is required.
* **Report.** `rounding.{plain, keep_block_scale, grid.{base_scale_blocks, refit_blocks}}` per
  tensor, `rounding.{applied, not_applied}` per write, `compare_edit(rounding=KEEP)` gives
  `shipped_matches ∈ {keep-block-scale, nearest, neither}`, and a rewrite's fingerprint carries
  `rounding: {"mode": "keep-block-scale"}`.

## 2. The guard

After diffusion every element's deviation from its **unquantized** edited value is measured in
that element's own grid steps. The writer refuses with **`ROUND_DEVIATION`** if any element is
further than `--round-max-dev` (default **1.0**, the construction bound: 0.5 carry + 0.5
rounding) *and* further than plain rounding left it. The second clause matters on real data:
Q4_K's scale search clips outliers, and plain rounding already deviates by up to 1.4 steps there
(SmolLM2 in-place at scale 4: nearest 1.368 → diffused 1.368); an element the codec saturated is
judged against that, so diffusion can never make it worse but a clipped outlier cannot make a
healthy tensor refuse.

Refusal is before any byte moves: the copy and rewrite writers raise before the output exists;
the in-place writer raises on the first offending tensor, **rolls back** every earlier tensor
from the pre-write revert log, deletes the sidecar, and leaves the artifact byte-identical
(`guard_refuses`: sha256 unchanged, no sidecar). The in-place writer **requires** a revert
path under this flag (`INPUT_ERROR` otherwise): a guard that cannot roll back is a claim.
`jdewitt edit` also evaluates the guard on the plan's preview and marks the method not ready
(`reason: ROUND_DEVIATION`) so the plan says so before `--apply`.

## 3. The measurement (per tensor, plain vs diffused)

`rounding.Measure`, streamed tile by tile; `realized = decode(new bytes) − base`,
`intended = unquantized edit − base`, `err = realized − intended`:

| field | meaning |
|---|---|
| `cos` | cos(realized, intended) |
| `error_energy` | Σ err² |
| `rel_l2_error` | ‖err‖ / ‖intended‖ |
| `max_rel_delta_error`, `mean_rel_delta_error` | max / mean \|err\| ÷ rms(intended) |
| `max_abs_error` | max \|err\| |
| `block_sum_rel_error` | ‖Σ_block err‖ / ‖Σ_block intended‖ over codec blocks (local-sum fidelity) |
| `norm_ratio` | ‖realized‖ / ‖intended‖ |
| `max_dev_steps` | worst deviation from the unquantized value, in grid steps |

It appears as `rounding.{plain, error_diffuse, nearest_on_base_scales, grid, guard,
delta_rms_steps}` on the in-place and copy writers' per-tensor rows, on `rewrite_with_edits`
rows (`edited[*].rounding`) and as a summary block (`rounding.{applied, not_applied}`), and
with `compare_edit(..., rounding=policy)` for a shipped file (`shipped`, both counterfactuals,
and `shipped_matches ∈ {error-diffuse, nearest, neither}` — a byte comparison, not a cosine).
`nearest_on_base_scales` is the control that separates "kept the original scale bytes" from
"diffused the error". The `plain` column is not a model of the default path: it equals the
default writer's own `delivered_cos` (checked, max difference 1e-5; the writer accumulates in
float32).

## 4. Wiring

| surface | how |
|---|---|
| `jdewitt edit` / `edit-quantized` | `--round-error-diffuse` (+ `--round-max-dev STEPS`) **xor** `--keep-block-scale`; plan report gains `rounding` only when on; printed `--apply` command carries the flags |
| `ggufio.preview_edit(rounding=…)` | previews the chosen encode (`--edit-type preserve` reads as the tensor's own type); for diffusion the sample becomes whole **rows** (`stratified-golden-rows`, same block budget) because the scan runs along a row; reports, never raises |
| `ggufio.compare_edit(rounding=…)` | shipped vs both roundings (above) |
| `ggufio.project_tensors_inplace` / `edit_tensors_inplace` / `edit_tensors` | `rounding=` |
| `rewrite.rewrite_with_edits` / `write_with_floor` | `rounding=`; the full-footprint read-back gate is unchanged, so a diffused write must clear the same `--min-cos` |
| default | `rounding=None` ⇒ no new keys in any report, no change in any byte (below) |

Not wired (unchanged, default only): `bank-apply`, `plan-apply`, `tune`, `space_edit`, the route
gate, the vocabulary writers.

## 5. Evidence

Reproduce: `python scripts/rounding_check.py --human --reference-tree <pristine 8239a6e tree> \
--real <SmolLM2-135M-Instruct-Q4_K_M.gguf>` — 23 checks (13 diffusion/default + 10 keep), exit 0. Outputs are in
`rounding-deliverables/` (`check-loop-fixture-and-smollm2.{txt,json}`).

The same fixed delta is written per scale: one seeded unit axis projected out of
`attn_output` and `ffn_down` of layers {0,1} (loop fixture: 4 tensors, Q4_K) and {0,14,29}
(SmolLM2: 6 tensors, Q4_K/Q5_0/Q6_K), at strengths 0.1 … 16. `δ/step` is the mean over tensors of
rms(intended delta) ÷ mean grid step — it is the number that decides everything below.
"n → d" is nearest → error-diffused. cos is min over tensors / mean over tensors.

### Loop fixture (Q4_K_M, in-place, original scale bytes kept where they fit)

| scale | δ/step | cos min n → d | cos mean n → d | max rel err n → d | energy d/n | block-sum err n → d | max dev (steps) n → d |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.023 | 0.028 → 0.052 | 0.043 → 0.143 | 13.9 → 72.9 | 9.3 | 20.84 → 0.97 | 0.43 → 1.00 |
| 0.25 | 0.057 | 0.093 → 0.280 | 0.135 → 0.299 | 9.6 → 33.3 | 6.3 | 14.54 → 0.77 | 0.66 → 1.00 |
| 1 | 0.230 | 0.736 → 0.596 | 0.749 → 0.613 | 3.6 → 7.2 | 3.1 | 4.16 → 0.31 | 0.85 → 1.00 |
| 4 | 0.906 | 0.966 → 0.922 | 0.968 → 0.927 | 1.06 → 1.86 | 2.4 | 0.90 → 0.10 | 1.00 → 1.00 |
| 16 | 2.79 | 0.995 → 0.989 | 0.995 → 0.990 | 0.60 → 1.05 | 2.3 | 0.29 → 0.03 | 0.94 → 1.00 |

### SmolLM2-135M-Instruct Q4_K_M (real, in-place)

| scale | δ/step | cos min n → d | cos mean n → d | max rel err n → d | energy d/n | block-sum err n → d | max dev (steps) n → d |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.028 | 0.010 → 0.137 | 0.068 → 0.202 | 180.5 → 131.7 | 1.15 | 9.60 → 1.14 | 1.01 → 1.00 |
| 0.25 | 0.070 | 0.044 → 0.234 | 0.191 → 0.326 | 72.2 → 71.9 | 2.73 | 4.39 → 0.64 | 1.01 → 1.00 |
| 1 | 0.281 | 0.529 → 0.478 | 0.684 → 0.616 | 17.8 → 25.8 | 3.02 | 1.31 → 0.20 | 1.20 → 1.00 |
| 4 | 1.11 | 0.930 → 0.851 | 0.958 → 0.912 | 4.5 → 13.2 | 2.44 | 0.33 → 0.056 | 1.37 → 1.37 |
| 16 | 3.88 | 0.992 → 0.981 | 0.995 → 0.990 | 1.78 → 3.26 | 2.29 | 0.091 → 0.017 | 1.19 → 1.19 |

(Max rel err is max\|err\| ÷ rms(delta), so it is huge when the delta itself is a few percent of
a step: the codec step dominates. "max dev" equal on both sides means plain rounding already
exceeded the limit on a saturated element and diffusion did not worsen it.)

### Ladder re-encode (Q4_K source → q8_0, refit scales), the case the 0.5-space demo hit

| artifact | scale | δ/step | cos mean n → d | block-sum err n → d | energy d/n |
|---|---|---|---|---|---|
| SmolLM2 | 0.1 | 0.21 | 0.574 → 0.448 | 1.60 → 0.34 | 2.02 |
| SmolLM2 | 1 | 2.12 | 0.990 → 0.980 | 0.145 → 0.034 | 2.00 |
| SmolLM2 | 4 | 8.39 | 0.9993 → 0.9987 | 0.036 → 0.0086 | 2.00 |
| loop fixture | 1 | 3.47 | 0.9965 → 0.9930 | 0.100 → 0.024 | 2.00 |

Here the grid is finer than the source's, δ is already ≥ 0.2 step and nearest rounding wins on
cos at every scale. Diffusion does not change which type clears a cosine floor.

### Reading the two columns together

* `δ/step ≲ 0.1` (scales 0.1 and 0.25 in-place): nearest rounding returns most of the delta to zero
  (mean cos 0.04–0.19; min cos 0.01–0.09). Diffusion lifts mean cos 1.7–3.3× (0.04–0.19 → 0.14–0.33; min
  cos 0.01–0.09 → 0.05–0.28) and brings the block-sum error from 4.4–20.8 (the refit grid's re-rounding
  noise swamps the delta's sums) to 0.6–1.1. cos stays ≤ 0.33, far below any floor.
* `δ/step ≳ 0.2`: nearest has higher cos, lower energy (diffused 2.3–3.1× in-place; 2.0× on a refit grid:
  first-order noise shaping doubles noise power) and lower max error. Diffusion keeps 3–20× better
  block sums (e.g. SmolLM2 in-place scale 1: 1.31 → 0.20; scale 16: 0.091 → 0.017).
* Two effects are separable, and the control row shows it. On SmolLM2 at scale 0.1 the default path's
  total error energy is 28.7 against **1.9** for plain nearest rounding *on the original scale
  bytes*: most of the default path's error at tiny deltas is the base being re-rounded onto refit
  scales, which has nothing to do with the delta. Keeping the original scales removes that without any
  diffusion (and loses the sub-step delta: cos 0.035). That is `--keep-block-scale` (§1b, §5b),
  a separate option from diffusion.

## 5b. `--keep-block-scale` vs default refit vs diffusion

Same fixed delta, same scales, in place (the `rewrite-preserve` rows of the JSON are identical to
the in-place rows by construction and are not repeated). `n / k / d` = nearest-refit /
keep-block-scale / error-diffused. "kept / refit" counts blocks that kept their scale bytes vs
were refit.

### SmolLM2-135M-Instruct Q4_K_M (real, 6 tensors)

| scale | δ/step | kept / refit | cos mean n / k / d | total error energy n / k / d | max abs err n / k / d | max rel err n / k / d |
|---|---|---|---|---|---|---|
| 0.1 | 0.028 | 41,448 / 24 | 0.068 / 0.035 / 0.202 | 28.65 / **1.94** / 32.9 | 0.161 / **0.0105** / 0.096 | 180.5 / 14.3 / 131.7 |
| 0.25 | 0.070 | 41,058 / 414 | 0.191 / 0.191 / 0.326 | 38.32 / **11.15** / 104.8 | 0.161 / **0.0225** / 0.132 | 72.2 / 11.9 / 71.9 |
| 1 | 0.281 | 37,440 / 4,032 | 0.684 / **0.702** / 0.616 | 127.2 / **106.9** / 384.5 | 0.159 / **0.057** / 0.195 | 17.8 / 7.76 / 25.8 |
| 4 | 1.11 | 26,901 / 14,571 | 0.9575 / 0.9576 / 0.912 | 290.6 / 287.8 / 708.0 | 0.149 / 0.092 / 0.345 | 4.52 / 3.15 / 13.2 |
| 16 | 3.88 | 14,479 / 26,993 | 0.9954 / 0.9953 / 0.990 | 495.9 / 497.8 / 1135 | 0.157 / 0.157 / 0.284 | 1.78 / 1.65 / 3.26 |

Min cos over tensors n / k / d: 0.0098 / 0.0 / 0.137 (0.1), 0.044 / 0.028 / 0.234 (0.25),
0.529 / 0.539 / 0.478 (1), 0.930 / 0.930 / 0.851 (4), 0.9917 / 0.9917 / 0.981 (16).

### Loop fixture (Q4_K, 4 tensors; its scales were written by this repo's own quantizer)

| scale | δ/step | kept / refit | cos mean n / k / d | total error energy n / k / d | max abs err n / k / d |
|---|---|---|---|---|---|
| 0.1 | 0.023 | 1,536 / 0 | 0.043 / 0.0 / 0.143 | 17.92 / 15.47 / 166.7 | 0.098 / 0.071 / 0.445 |
| 0.25 | 0.057 | 1,536 / 0 | 0.135 / 0.088 / 0.299 | 111.5 / 96.4 / 704.2 | 0.146 / 0.149 / 0.505 |
| 1 | 0.230 | 1,242 / 294 | 0.749 / 0.732 / 0.613 | 823.7 / 830.7 / 2529.6 | 0.232 / 0.232 / 0.437 |
| 4 | 0.906 | 428 / 1,108 | 0.9677 / 0.9674 / 0.927 | 1669 / 1683 / 4063 | 0.259 / 0.259 / 0.461 |
| 16 | 2.79 | 113 / 1,423 | 0.99549 / 0.99549 / 0.9896 | 3592 / 3593 / 8294 | 0.594 / 0.594 / 1.025 |

### Reading it

* **It wins where the stored scale is not what the refit would pick.** SmolLM2 (a llama.cpp quant;
  I suspect imatrix-weighted, which I did not verify) is re-rounded so much by the default refit
  that at δ/step 0.03–0.07 the default's error is the *base* being moved, not the delta: energy
  falls 15× and 3.4×, max abs error 15× and 7×. At δ/step 0.28 it is still −16% energy, 2.8× lower
  max abs error, and a *higher* mean cos (0.702 vs 0.684). The loop fixture, quantized by the same
  code that refits it, shows −14% energy at 0.1 and +0.9% at scales 1 and 4.
* **It does not carry a sub-step delta.** At δ/step ≲ 0.03 it zeroes most of it (cos 0.0–0.035, vs
  0.04–0.07 for the default and 0.14–0.20 for diffusion). It removes the *damage*, not the dead
  zone. To land a sub-step delta at all, diffusion is the one that tries; to ship the edit without
  perturbing the rest of the tensor, keep is.
* **Its benefit decays with delta.** Once the delta is a few steps, edited values stop fitting the
  original grid and blocks go to refit (SmolLM2 scale 16: 35% kept), so keep converges to the
  default (+0.4% energy at 16 on SmolLM2, +0.03% on the fixture).
* **Against diffusion:** keep has 2.3–17× lower total error energy and lower max abs error at every
  scale tested on both artifacts, and higher cos from δ/step ≈ 0.28 up; diffusion has higher cos
  below that and 3–20× better block sums (§5).

### Invariants (all pass; `scripts/rounding_check.py`)

| check | what is proven |
|---|---|
| `layouts_exact` | all 8 codec layouts: affine decode equals the codec's own decode (0.0 max error), `pack(unpack(x)) == x` |
| `plain_stat_is_the_default` | 'plain' column == the default writer's delivered cos (≤ 1e-5) over 50 tensor×scale pairs |
| `revert_byte_exact` | 20 in-place patches (plain and diffused, both artifacts): `revert_inplace` ⇒ `byte_exact` and sha256 == original (`a7f5115c…` fixture, `2e8040ce…` SmolLM2) |
| `same_size_same_offsets` | diffused file == plain file in size and tensor offsets (in-place); rewrite differs only by header; untouched tensors byte-identical |
| `shipped_is_diffused` | `compare_edit` ⇒ the diffused file's bytes *are* the diffused encode, the plain file's *are* nearest rounding (30 comparisons) |
| `guard_refuses` | `--round-max-dev 0.55` ⇒ `ROUND_DEVIATION`, artifact sha256 unchanged, no sidecar |
| `default_unchanged` | `rounding=None` ≡ inactive policy, **and** equals the reference tree's own in-place bytes (fixture `be4ae062…`, SmolLM2 `84d07ea3…`), run through an unmodified `git archive 8239a6e` |
| `keep_scale_bytes_identical` | every block of every shipped tensor (50 tensor×scale pairs) is either **byte-identical to the source block in its scale/min bytes** (`layout.scale_bytes`: the block with all code bits zeroed) or equal to the default refit's scale bytes; 0 blocks are neither; kept count ≥ the report's `base_scale_blocks` (fixture 4,855 kept / 2,825 refit; SmolLM2 161,332 / 46,028) |
| `keep_revert_byte_exact` | the 20 keep and default in-place patches of this section revert to the original sha256 |
| `keep_plain_stat_is_the_default` | the keep report's `plain` column == the default writer's delivered cos (≤ 1e-5) |
| `keep_equals_control` | keep's error energy == diffusion's `nearest_on_base_scales` control (max relative difference 3e-6; refit blocks differ only in ship-the-codec's-bytes vs round-on-the-refit-grid) |
| `keep_shipped_is_keep` | `--edit-type preserve` rewrite: `compare_edit` says the keep file's bytes *are* the keep encode and the default file's *are* nearest rounding (20 comparisons) |

## 6. Honest limits

* **No behavioural evidence.** Everything above is weight-space (cos, energy, block sums). Whether
  better local sums change refusal/capability behaviour needs a served-model run (the repo's gates:
  `score-compare`, `certify`) that this task could not do without a GPU.
* **The delta is synthetic.** A seeded axis at stated strengths, so the regime can be controlled. A
  fitted axis has a different delta distribution (heavier tails ⇒ more saturation ⇒ more refit
  blocks); `δ/step` and the `base_scale_blocks/refit_blocks` split are in every report so the regime
  is visible.
* **`--keep-block-scale` limits.** (a) It applies only at the tensor's own type: the default
  Q4_K → q6_k/q8_0/f16 ladder never uses it, so a Q4_K_M artifact needs `--edit-type preserve`, which
  gives up the ladder's cos-driven type choice; (b) the 15× is file-dependent, measured on one real file
  (and 14% on a file this repo quantized itself); (c) the cause, a stored scale the reference search
  would not choose, is inferred from the effect (kept-scale control vs default), not from the file's
  provenance; (d) as with diffusion, no behavioural evidence (no GPU).
* **Saturation falls back to refit.** On real Q4_K data most blocks stop fitting their original grid
  by scale 16 (SmolLM2: 14,479 held vs 26,993 refit), so large deltas get refit scales either way.
* **The variant is one point in a family.** 1-D right-neighbour feedback at gain 1.0, clamp ±0.5 step.
  A 2-D Floyd–Steinberg, a gain below 1 (probed offline on one synthetic Q4_K tensor, not part of the check
  script: trades block-sum fidelity back for cos and still did not beat nearest above 0.2 step), or a cos-optimal sparse threshold (`solve_delta`'s territory) are
  the obvious next variants; none changes the "L2 energy cannot go below nearest" bound.
* **Unverified environment note.** Tests ran on Python 3.12 (a torch 2.15 venv at `/tmp/jw312`)
  without `transformers`/`optuna`. Master: 48 failed / 1552 passed / 15 errors; this tree: 48 failed / 1617
  passed (+65 new) / 15 errors, and the failing/erroring test ids are identical (diffed; one unrelated
  `test_sae_fit` test flaked once under xdist and passed in isolation on both trees). The environment-caused
  failures are not mine to fix here.
