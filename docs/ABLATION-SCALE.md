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
| `edit.apply_in_place` / `edit_command` | passes `--scale` down | `1 - scale` | guarded; `--allow-inverted-scale` threaded |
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

* **The 27B at `scale 4.0` is an inversion** (measured −3.00 on the tensors audited), so
  every 27B reading taken from `qwen38-27b-pertarget-s40.gguf` describes an inverted model.
  Its capability/retention numbers are void rather than weak.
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

`S1` and `S2` are the falsifiers: on the tree before this change `S1` writes an inverted
artifact and reports success, and `S2` has no instrument that fails the artifact.
