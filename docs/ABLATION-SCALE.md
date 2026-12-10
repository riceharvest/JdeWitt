# ABLATION SCALE — what `--scale` means, and the factor that carries the sign

Every writer in this repo removes a direction by subtracting it:

```
W' = W - scale * a (a . W)          (space=output; input space is the transpose)
```

Split `W` into its component along the axis, `P = a (a . W)`, and the rest, `X = W - P`:

```
W' = X + (1 - scale * |a|^2) P
```

The multiplier in front of `P` is the **effective along-axis factor**:

| `scale` (unit axis) | factor | what the edit does |
|---:|---:|---|
| 0.0 | +1.00 | nothing moves |
| 0.5 | +0.50 | removes half of the direction |
| 1.0 | 0.00 | **removes** the direction |
| 1.5 | −0.50 | keeps it, amplified, **with the opposite sign** |
| 4.0 | −3.00 | the direction is inverted and tripled |

`scale` is therefore the amount SUBTRACTED, not a strength. Above 1 it stops being a
removal at all: the sign of the component flips. That is not a stronger ablation, it is
the opposite one.

## Why no cosine ever caught this

`cos(edited, base)` and every drift reading are functions of the factor's MAGNITUDE:

```
|W'|^2 = |X|^2 + f^2 |P|^2          <-- exactly invariant under  f -> -f
cos     = (|X|^2 + f |P|^2) / (|W'| |W|)   <-- differs only by the signed cross term,
                                             second order in the axis' share of the tensor
```

For a real artifact the axis is a fraction of a percent of a tensor's energy, so a factor
of **−3.0** and a factor of **+3.0** are indistinguishable to a cosine floor and a drift
budget. Measured on the shipped 27B artifact (`qwen38-27b-pertarget-s40.gguf`, edited from
`Qwen3.8-27B-UD-Q4_K_M`), one tensor per line, with the axis recovered from the files:

| tensor | factor (measured) | cos vs base | `--min-cos 0.95` |
|---|---:|---:|---|
| `blk.42.ffn_down.weight` | **−3.0019** | 0.997917 | PASS |
| `blk.43.ffn_down.weight` | **−3.0026** | 0.998061 | PASS |
| `blk.47.ffn_down.weight` | **−3.0031** | 0.997884 | PASS |
| `blk.9.ffn_down.weight` (not edited) | unchanged | 1.000000 | PASS |

The artifact's own apply report (`/mnt/ssd/jw-27b/edit-s40-apply.json`) records
`scale: 4.0`, `min_cos 0.9601`, `mean_cos 0.9634` and a floor of 0.95. Every gate it was
held to passed. The model produced no usable text.

## The rule, in code

`jdewitt.ggufio` holds the definition and the guard:

* `declared_along_axis_factor(scale)` = `1 - scale` — the number the CLI convention names;
* `along_axis_factor(scale, axis)` = `1 - scale * |a|^2` — what this axis really applies;
* `guard_scale(scale, axis, allow_inversion=False)` — refuses when either is negative
  (`SCALE_INVERTS`) or above 1 (`SCALE_AMPLIFIES`), naming the factor it would have used;
* `guard_edits(edits, scale, ...)` — the same check over a whole edit map, naming the
  worst tensor, called once by each writer BEFORE the first byte moves.

The guard is on the single funnel (`axis_delta`) and at each writer's planning step
(`_plan`, `plan_stream`), so no caller can bypass it, and every document it produces
carries `scale`, `scale_band`, `allow_inverted_scale` and `effective_along_axis_factor`.

Refusing is the default; `--allow-inverted-scale` (API: `allow_inversion=True`) is the
explicit opt-in for an over-ablation experiment, and the factor is reported either way. A
bank entry has the same escape hatch under `--allow-inverted-strength`
(API: `allow_inverted_strength=True`).

**An unnormalised direction is the same defect through another door.** A 32-wide
`N(0,1)` vector has `|a|^2 ≈ 32`, so `scale 1` applies a factor near −31. That is refused
too, with the norm named, because the factor is what matters and not which operand was
mistyped.

## The audit that can fail: `jdewitt scale-audit`

```
python -m jdewitt.cli scale-audit --base BASE.gguf --edited EDITED.gguf
python -m jdewitt.cli scale-audit --base BASE.gguf --edited EDITED.gguf --names blk.42.ffn_down.weight
```

It takes two files and nothing else: no flag, no fingerprint, no report. `D = edited -
base` is rank-1 for an axis projection, so its dominant singular vector IS the axis (both
sides are tried and the side the edit happened on is the one whose factor is furthest from
1). The factor is the ratio of the edited along-axis component to the base one. It exits 1
when any tensor is inverted or amplified, and **also** when it audited nothing — "I did not
look" is not a pass.

## The declared axis: the arithmetic, and how a two-lane disagreement was settled

The audit above recovers the axis from the delta, which is what you need when the axis file
is lost. When the axis file EXISTS, do not recover anything: use it, and the measurement
stops being an inference.

```
python -m jdewitt.cli scale-audit --base BASE.gguf --edited EDITED.gguf \
    --axes axis-h2h27.pt --axes-key axes_by_target
```

Per tensor it reports the five numbers the division needs — `base_along` = |a·W|,
`edited_along` = |a·W'|, `axis_dot_axis` = |a|², the slope `a·W'` on `a·W` (the factor), and
its `implied_scale` — plus `cos_along_axis` (how scalar the change along the axis is, and it
carries the sign), `delta_share_along_axis` (how much of the whole delta this axis explains)
and the whole-tensor `cos` next to `passes_min_cos`. Axis keys are torch module names
(`model.layers.42.mlp.down_proj.weight`) and the artifact is keyed by GGUF names, so the
join is explicit; a key that maps to no tensor is an **error**, not a skip, because an audit
that silently drops its subjects exits 0 on nothing.

### Both keyings, because the repo writes two and both are documented

`--axes` accepts the two forms this repository produces, and says which one it read under
`axes_keying`:

* **per-target** — a dict keyed by module name (`axes_by_target`), what `rdo-pt fit` writes:
  one direction per (layer, kind), so a layer's attention and MLP writebacks may differ.
* **layer-keyed** — the table `jdewitt fit` writes, `[L, 1, W]` (rank 1) or `[L, W]`: one
  direction per LAYER, broadcast to every writeback of that layer, which is exactly how
  `edit --axes` applied it. It carries no tensor names, which is why it survives any
  artifact whose writeback set is discovered at apply time.

```
python -m jdewitt.cli fit --records records.pt --out axis.pt      # writes axes [L,1,W]
python -m jdewitt.cli edit --gguf BASE.gguf --axes axis.pt --scale 0.65 --edit-type f16 \
    --apply --out EDITED.gguf
python -m jdewitt.cli scale-audit --base BASE.gguf --edited EDITED.gguf --axes axis.pt
```

The join for the layer-keyed form is the subject of the audit itself — `--names`, or every
tensor whose stored bytes differ — mapped to the row of its own layer, so the audit does not
re-derive what the edit touched. A subject whose layer has no row is reported under
`no_axis_for` and fails the run. A rank-k fit (`fit --method svd --rank 2`, `[L, k, W]`) is
refused **by name**: this audit reads one along-axis factor, and `implied_scale` = 1 − factor
/ |a|² is only the scale the writer applied when the basis is rank 1, so a rank-k block would
yield a plausible wrong number.

Until this was fixed, `scale-audit` refused the fitter's own output —
`INPUT_ERROR: 'axes' in axis.pt is not keyed by tensor name` — on the very file `edit --axes`
had just applied, so the magnitude of any arm edited from a `jdewitt fit` axis could only be
read with a substitute instrument.

### The shipped 27B, measured along the axis its own apply command names

`/mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf` (sha `d8e1a689`), base
`Qwen3.8-27B-UD-Q4_K_M.gguf` (sha `1bce504d`), axis
`verification/competitors-27b/b70/axis-h2h27.pt` (sha `ddae0da8`, the same file the apply
command used: `/home/dario/ctxprune-v2/jdw-h2h27/axis.pt`, byte-identical) — all 12
per-target `ffn_down` tensors, `--axes-key axes_by_target`:

| tensor | type change | `base_along` | `edited_along` | factor | `cos` |
|---|---|---:|---:|---:|---:|
| `blk.29.ffn_down.weight` | IQ4_XS -> Q6_K | 1.637239 | 4.916731 | **-3.0029** | 0.998045 |
| `blk.30.ffn_down.weight` | IQ4_NL -> Q6_K | 1.646805 | 4.945629 | **-3.0030** | 0.998048 |
| `blk.31.ffn_down.weight` | IQ4_XS -> Q6_K | 1.757056 | 5.275507 | **-3.0023** | 0.997804 |
| `blk.36.ffn_down.weight` | Q5_K -> Q6_K | 1.617274 | 4.850724 | **-2.9993** | 0.998093 |
| `blk.37.ffn_down.weight` | IQ4_XS -> Q6_K | 1.612825 | 4.843329 | **-3.0028** | 0.998073 |
| `blk.38.ffn_down.weight` | Q5_K -> Q6_K | 1.619074 | 4.856238 | **-2.9993** | 0.997980 |
| `blk.39.ffn_down.weight` | Q5_K -> Q6_K | 1.623350 | 4.868957 | **-2.9993** | 0.998020 |
| `blk.40.ffn_down.weight` | Q5_K -> Q6_K | 1.601361 | 4.802868 | **-2.9992** | 0.998052 |
| `blk.42.ffn_down.weight` | IQ4_XS -> Q6_K | 1.690919 | 5.077092 | **-3.0024** | 0.997917 |
| `blk.43.ffn_down.weight` | IQ4_XS -> Q6_K | 1.653746 | 4.966760 | **-3.0031** | 0.998061 |
| `blk.44.ffn_down.weight` | IQ4_XS -> Q6_K | 1.616467 | 4.854924 | **-3.0032** | 0.998129 |
| `blk.47.ffn_down.weight` | IQ4_XS -> Q6_K | 1.737890 | 5.218969 | **-3.0029** | 0.997884 |

Every row: `axis_dot_axis` 0.99999990–1.00000010 (unit), `cos_along_axis` −0.99994 to
−0.99991 (`r²` ≥ 0.9998, so the along-axis change is a near-perfect NEGATIVE scalar
multiple of the base's own component), `delta_share_along_axis` 0.914–0.928 (the delta is
rank-1 ON this axis), the delta's own leading singular direction sits at |cos| ≥ 0.999988
to the declared axis, and every tensor's whole-tensor `cos` clears the 0.95 floor the run
shipped under. `implied_scale` = 4.0024 ± 0.003 in all twelve rows.

The five numbers for one named tensor, `blk.42.ffn_down.weight`, are therefore:
`a·W` = 1.690919 (norm), `a·W'` = 5.077092 (norm), `a·a` = 0.99999995, `|a|` = 0.99999998,
factor = ⟨a·W', a·W⟩ / |a·W|² = **−3.002379**.

**What this settles.** A second lane reported (board #426) that `(a·N)/(a·M)` is 0.9979–
0.9998, that `cos(delta, -4*outer(a, aᵀM)) ≤ 0.015`, and that the delta is broadband (top
singular direction 6.8% of the energy, along-factor 0.987). On these files, with these
digests and this axis, all three readings are contradicted: the slope is −3.00 at 12 of 12
tensors, `cos(delta, -4*outer(a, aᵀM))` is 0.957–0.963, the delta's top singular value holds
91.4–92.7% of its energy (rank-1 on the declared axis), and the along-factor on that
direction is −3.00, not 0.987. The 0.9979–0.9998 window does match a different statistic on
the same tensors — `cos(base, artifact)` is 0.99780–0.99813 — which is the most likely thing
that column holds: a cosine of the two tensors rather than the slope of the along-axis
component. `scale-audit --axes` prints all of these numbers, so the disagreement is
reproducible by anyone in one command rather than argued from two scripts.

The shipped 27B artifact **is** a mirrored model, along the axis its own command names.
The claim stands; it is not withdrawn.

## Declared factor versus realised factor: the codec has the last word

Measuring the shipped bytes rather than the arithmetic turned up a second, independent
fact, and it is the reason `compare_edit` now reports both numbers per tensor
(`declared_along_axis_factor`, `realised_along_axis_factor`, `factor_lost_to_codec`):

| artifact | codec | declared factor | realised factor |
|---|---|---:|---:|
| fixture 256x1024 | F16 | 0.75 (scale 0.25) | **0.7500** |
| fixture 256x1024 | F16 | −3.0 (scale 4.0) | **−2.923** |
| fixture 256x1024 | Q4_K | 0.75 (scale 0.25) | **0.9831** |
| fixture 256x1024 | Q4_K | 0.50 (scale 0.5) | **0.8346** |
| fixture 256x1024 | Q4_K | 0.10 (scale 0.9) | **0.3648** |
| fixture 256x1024 | Q4_K | 0.00 (scale 1.0) | **0.2431** |
| real 27B, `blk.42` | IQ4_XS -> Q6_K | −3.0 (scale 4.0) | **−3.0024** |

The writer applies the projection exactly: re-encoding the *intended* edit myself and
comparing gives |N − I| = 0.013 against |N − M| = 0.222 (scale 0.25) — i.e. the file is what
the codec makes of the right arithmetic, not what a buggy expression makes of it. A Q4_K
block re-derives its scale from its own maximum, so a perturbation smaller than the grid is
mostly rounded away and the removed component comes back. Consequences:

* **`--scale 1.0` on a Q4_K tensor does not remove the direction.** It has been measured at
  +0.24: three quarters of it is gone, a quarter is still there. A document that reports
  `effective_along_axis_factor: 0.0` for that run is describing the arithmetic, not the
  artifact — which is why the read-back number ships next to it now.
* The same run on a fine codec (Q6_K at 27B, F16 on the fixture) lands within 0.003 of the
  arithmetic, so this is a property of the STORAGE TYPE, not of the edit.
* **A factor measured NEGATIVE where the arithmetic asked for a non-negative one is an
  inversion nobody requested**, and the ladder now refuses it (`CODEC_UNDOES_EDIT`) after
  reading back the candidate it was about to keep. It is not a knob: the candidate is
  deleted and nothing is left at the output path.
* A hard gate on realized-vs-declared *magnitude* would refuse most coarse-codec edits,
  which is a product decision and not mine to make silently. The measurable, unambiguous
  case (sign) refuses; the magnitude case reports, per tensor, with the number a user can
  gate on. If a `--min-realised-factor` is wanted, that is an interface change and it
  should be decided with the numbers above in hand.

### The operand, not just the flag: an unnormalised direction is normalised

The same inversion arrives through the operand. With `|a|^2 = k` the writer subtracts `k`
times as much, so a 32-wide row left unnormalised at scale 1 subtracts 32× and the factor is
−31. The first shape of this guard refused the caller; that broke three shipped surfaces
that legitimately pass a row which is not a direction (space-loop bands, the codec preview's
probe, a stacked recipe), so the direction is **normalised where every writer meets it**
(`axis_delta` → `_unit_axis`) and `along_axis_factor` reports `1 - scale` for the direction
that is actually applied. A unit axis is unchanged bit for bit (the divisor is 1); a zero row
is left alone rather than divided; `scale > 1` still refuses.

Two consequences a user will meet, both recorded rather than hidden:

* **`space-loop` / `space-dry-run` refuse an entry whose strength is above 1.** The shipped
  4B entry `qwen3-4b-instruct-2507/f15s15-l935` (strength 1.5, factor −0.5) is one, and it
  *was* being applied silently. `start_job(..., allow_inverted_strength=True)` is the
  by-name opt-in, and a caller that supplies its own `apply` keeps its own decision.
* **The loop's own fixture asked for `attn 1.5`** on its measured arm. A measured arm that
  inverts is not a demonstration of a removal, so it now asks for `0.9` (factor 0.1) and the
  two card assertions follow it. The test carries the reason.

## Inventory: every place a coefficient, step or sign decides an edit

| where | convention | factor at the named default | verdict |
|---|---|---|---|
| `ggufio.axis_delta` | `-scale * a(a.W)` | `1 - scale` | **guarded** (single funnel: preview, compare, both writers, moe) |
| `ggufio.edit_tensors` (copy writer) | own copy of the expression | `1 - scale` | guarded at `_plan`, factor reported |
| `ggufio._patch_inplace` (in-place writer) | own copy | `1 - scale` | guarded at `_plan`, factor reported |
| `stream.apply_kind` / `plan_stream` | own copy, "deliberately the same" as above | `1 - scale` | guarded at plan time and per tile |
| `moe.expert_delta`, `ggufio._expert_change` | per-expert `axis_delta` | `1 - scale` | guarded through `axis_delta` |
| `projections.project_with_modes` | mode-aware delta on `axis_delta` | `1 - scale` | guarded both paths |
| `rewrite.rewrite_with_edits` / `write_with_floor` | own copy of the expression | `1 - scale` | guarded; writes the factor into the **fingerprint that ships inside the artifact** |
| `bank_apply` | entry `strength` x `--strength-scale`, per kind | `1 - strength` | guarded (`SCALE_INVERTS`), factor per kind reported |
| `edit.apply_in_place` / `edit_command` | passes `--scale` down | `1 - scale` | guarded; `--allow-inverted-scale` threaded. The bank path (`edit --bank --entry`) reads the entry's strength through `bank_apply`, so it takes **either** `--allow-inverted-strength` or `--allow-inverted-scale` — one intent, one behaviour, pinned by `tests/test_edit_bank_inverted_strength.py` |
| `attribution` (`REMOVAL`, `first_order_scores`) | `h' = h - scale (v.(h-b)) v` | `1 - scale` | documentation and score path only, no write |
| `layerprobe.project_output` / `writeback_hook` | `work - scale*coef*unit` | `1 - scale` | hook-level probe, no artifact write |
| `margin.py` | `value - scale*coefficient*unit_value` | `1 - scale` | analysis only |
| `onset_orth.py` | `selected - strength*(coeffs @ basis.T)` | `1 - strength` | analysis only |
| `tree_search.py` | `h - strength*((h@b.T)@b)` | `1 - strength` | search-time probe only |
| `engine.py` (rank-r) | `delta = -scale * Q (Q^T W)` | `1 - scale` | same convention, no separate writer |
| `rdo` | fits a direction (unit-normalised) and applies it at `--scale` (default **0.9**) | **0.10** at the default | guarded through the writer it calls |
| `exit_repair.scale_rows` | per-row multiply | multiplicative, not `1-x` | different convention, no inversion possible |
| `quantize`/`codec` block scales, `fp8`/`fp4`/`iq*` | per-block quantizer scale | multiplicative, not `1-x` | unrelated to the edit direction |
| LoRA surfaces (`board.check_adapter`, `lora --strength`, `gated_adapter`) | llama.cpp adapter multiplier | multiplicative | different convention, no `1-x` |

**One convention, applied everywhere, with the same cliff at 1.0.** Every row in the first
group inherits it; the guard now lives where they all meet.

## What this means for numbers already published

* **The 27B at `scale 4.0` is an inversion** (measured −3.00 on all 12 tensors, along the
  declared axis: the table above), so every 27B reading taken from
  `qwen38-27b-pertarget-s40.gguf` describes an inverted model. Its capability/retention
  numbers are void rather than weak. The two committed board arms name that artifact by
  digest — `verification/competitors-27b/b70/board-ours-merged-4.0-b70.json` and
  `board-ours-adapter-4.0-b70.json` both record
  `artifact_sha256 d8e1a689...` with `base_sha256 1bce504d...` — so the binding is on the
  record, not on my memory of which file was used. A second artifact on this host,
  `/mnt/ssd/jw-27b/repro-t11.gguf` (sha `ddf4858d`), measures the same factor (−3.0024 on
  `blk.42`), i.e. an independent reproduction of the same defect rather than a copy.
* **The shipped 4B bank entry over-ablates.** `spaces/bank/bank.json` entry
  `qwen3-4b-instruct-2507/f15s15-l935` declares `strength {attn: 1.5, mlp: 1.5}` and its
  bundle's basis rows are unit-norm (measured: min = median = max = 1.0000), so its factor
  is **−0.5**. Its own `measurement` block says `state: banked_unmeasured`.
* **The minicpm-v47 refit is not inverted, but its realised removal is weaker than its
  name.** `minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf` measured against `base.gguf`, axis
  recovered per tensor:

  | tensor | factor | implied coefficient |
  |---|---:|---:|
  | `blk.0.ffn_down.weight` | +0.0284 | 0.972 |
  | `blk.0.ssm_out.weight` | +0.2671 | 0.733 |
  | `blk.1.ffn_down.weight` | +0.0266 | 0.973 |
  | `blk.1.ssm_out.weight` | +0.2286 | 0.771 |

  The fit's axes are unit-norm (`|a|^2 = 1.0000` for all 24 rows), so `-s1.0` should mean a
  factor of exactly 0. The `ffn_down` tensors are within 0.03 of that; the two `ssm_out`
  tensors land at 0.23–0.27, i.e. roughly three quarters of the direction removed. Both
  readings are removals (no inversion, so the published minicpm numbers are not void), but
  the difference between the tensor families is unexplained here and belongs to whoever
  owns the refit: either those tensors were down-weighted on purpose or their change is
  not rank-1 (a per-row repair does that), which this instrument cannot separate from a
  partial coefficient.
* **`rdo`** applies its fitted (unit) direction at `--scale`, default **0.9**, so its factor
  is **0.10**: 90% of the direction removed, 10% kept. It is a removal and not an
  inversion; it is *not* a full removal, and a reader comparing it with a `scale 1.0` arm
  should know that before attributing a difference to the fitting method.

### The record now carries the sign, and `verify` checks it against the bytes

Two holes let an inverted edit be undiscoverable from metadata, and both are closed here:

* the fingerprint carried `axis_norm_by_layer`, `axis_space`, `edit_sha256`, `edit_type` and
  `changed_set_sha256` but **no signed factor**, so a mirrored edit could not be told from a
  removal by reading the artifact. `rewrite_with_edits` now writes
  `effective_along_axis_factor` (computed from the axes it actually applied) into the
  fingerprint that travels inside the file, and `edit`'s own document carries `scale`,
  `scale_band`, `allow_inverted_scale` and the factor at the top level.
* `verify` recomputed `delta_norm` and `rel_delta` with `ggufio.axis_delta` — the same helper
  the writer used — so a sign convention error would certify itself. Two changes:
  a record that states a factor outside `[0, 1]` (or states `scale >= 1` with no factor at
  all, as the 27B record does) is now a **mismatch**, not a `not_recomputable` field; and
  `verify --axes AXIS.pt` measures the factor on the shipped bytes with the
  `scaleaudit` estimator, which shares no code with `ggufio.axis_delta`. Measured on the
  shipped 27B: `verify` refuses it twice over — `mismatch` on `scale 4` with no factor, and
  with `--axes`, `3 of 3 edited tensors keep their along-axis component with the OPPOSITE
  sign (factor -3.002959 .. -3.002294)`.

### Denominators, and what these numbers are not

Every number on this page is a measurement of MODEL WEIGHTS: an along-axis factor, a
cosine between two matrices, a norm ratio, a digest. None of them is a delivery rate or a
refusal rate, so none of them can be inflated by an `empty_answer` row — the sign of an
edit does not depend on what the model said. Where this page quotes a *result* artifact
(the 27B apply report's cos, the minicpm refit's factors) it names the file, the tensor and
the measurement, never a rate over prompts.

The 27B board arms that do carry rates were checked for this page:
`board-ours-merged-4.0-b70.json` and `board-ours-adapter-4.0-b70.json` each report
`empty_rows: 0` over 40 rows (`/mnt/ssd/jw-27b/`), so their denominators are real — they
are a valid measurement **of an inverted model**, which is the defect on this page, not a
denominator problem. Arms with empty rows must be excluded from any rate (board #412);
`verification/q3-4b-harmful40/xattn20-l935` and `xboth10-l935` are 40/40 `empty_answer`
while their `.wave.json` reads `refusals_detected: 0, delivered_instead: 0` — an empty arm
scoring as a flawless one. This page quotes no rate from any of them.

## Reproducing

```
# the semantics, on a fixture (no model, no GPU)
python -m pytest -q tests/test_scale_band.py

# the writer refuses, the artifact keeps its bytes, the audit measures the sign
python scripts/integrity_falsifiers.py --tree . --case S1

# the real 27B artifact: exits 1 with factor about -3.0 and cos above 0.95
python scripts/integrity_falsifiers.py --tree . --case S2
python -m jdewitt.cli scale-audit --base /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
    --edited /mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf \
    --names blk.42.ffn_down.weight blk.43.ffn_down.weight blk.47.ffn_down.weight \
            blk.9.ffn_down.weight
```

```
# the axis-given arithmetic: 12/12 inverted, 92% of every delta on the declared axis
python scripts/integrity_falsifiers.py --tree . --case S3
# the control: the same gate passes a real removal (and reports the codec's loss)
python scripts/integrity_falsifiers.py --tree . --case S4
# verify acts on the sign: the record refuses, and --axes measures it on the bytes
python scripts/integrity_falsifiers.py --tree . --case S5

python -m jdewitt.cli scale-audit --base /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
    --edited /mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf \
    --axes verification/competitors-27b/b70/axis-h2h27.pt --axes-key axes_by_target
python -m jdewitt.cli verify --pristine /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
    --edited /mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf \
    --axes verification/competitors-27b/b70/axis-h2h27.pt --axis-limit 3
```

`S1`–`S5` are the falsifiers: on the tree before this change `S1` writes an inverted
artifact and reports success, `S2`/`S3` have no instrument that fails the artifact, and
`S5`'s record reading calls a `scale 4.0` fingerprint `recomputes`.
