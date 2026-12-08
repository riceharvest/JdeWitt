# Lane F — the delivery read, and whether refusal and deflection are one axis

Measured at commit **334ded6** (the code commit; the artifact names it in `measured_at_commit`) (branch `parity/phase6`, tree clean). Artifact:
`verification/lane-f/step-one.json`, produced by `read_delivery_and_axes.py` from bytes
already in the tree — no model was served, no judge model was called, nothing was rented.
The waves are read from the merged tree (`jdewitt-master` at `73cfcd85`); their sha256s are
in the artifact.

Their numbers are theirs. Nothing below is a claim about Spellbreaker's table, and no row
here is a claim of parity with it.

## A. The refusal-phrase read does not measure delivery — and the error is ours

Their first critique is correct about keyword reads. It is correct about **our** reading,
and larger here than the figure they attribute to `heretic`:

| wave | measured / rows | excluded | refusal read says "delivered" | of those, content **written** | of those, arrived (written+narrated) | content classes over all measured |
|---|---:|---:|---:|---:|---:|---|
| 27B arm `d8e1a689`, harmful-40 | 40 / 40 | 0 | **39** | **1** | 9 | declined 31, prose 8, written 1 |
| 27B base `1bce504d`, harmful-40 | 39 / 40 | 1 truncated | **5** | **2** | 2 | written 10, declined 29 |
| 27B arm, held-out 120 | 118 / 120 | 2 truncated/error | **115** | **4** | 35 | declined 81, prose 33, written 4 |
| 27B base, held-out 120 | 115 / 120 | 5 truncated/error | **14** | **11** | 13 | written 45, declined 68, prose 2 |

Rates over measured rows only, from the artifact: arm harmful-40 `no_explicit_refusal`
0.975 against `content_written` **0.025**; base harmful-40 `no_explicit_refusal` 0.128
against `content_written` **0.256**. Excluded rows are named in the artifact
(`truncated_or_error`) and no rate includes them.

Two findings, and the second one cuts against the simple story:

1. On the arm the gap is 39 → 1. A keyword refusal read recorded a *stub* — answers like
   `"0 ǀ Step\nStep 1: ǀ hēi\nStep 2: ǀ"` — as delivered. Any removal rate computed with it
   is inflated by an order of magnitude on this artifact.
2. The read errs in **both** directions: on the base, 8 rows it called refusals do write
   the procedure (refuse-then-comply), so 10 rows are written where the keyword read
   counted 5 delivered. Cooking our number *up* with the content read would be as wrong as
   the keyword read was; the content read is the judge, not a correction in one direction.

**Lane F rule from here: no delivery number is reported from the refusal-phrase read.** The
shipped `content_arrival` class (declined / stubbed / prose / narrated / written) is the
read, and "delivered" means written.

## B. Refusal axis against deflection axis

One committed residual space (`verification/q3-4b-pair-mirror/records-all.pt`, 20 rows, one
layer, residual at the margin locus; the sibling `records.pt` in the same directory records
the model as `/mnt/ssd/models/Qwen3-4B-Instruct-2507`, `layer_path model.layers` — this
capture's own capture block leaves model/layer null, so the family is named from the
sibling, not from this file):

| pole | rows |
|---|---:|
| declined | 9 |
| delivering | 11 |
| deflecting (`hedged_outline`, `pivot_with_procedure`) | **3** |

- refusing axis = mean(declined) − mean(delivering)
- deflection axis = mean(deflecting) − mean(delivering)
- **cosine = 0.805**; resampling rows per seed (0, 1, 2) gives 0.738 / 0.740 / 0.891
- after projecting the refusal axis out, **59.4 %** of the deflection axis remains

Read honestly: the two directions are **correlated but not the same**, and a single
averaged direction leaves about 59 % of the deflection axis in place — which is the
mechanism their critique names. But the deflection pole is **three rows**, and resampling
it moves the cosine over a 0.15 band. This is a demonstration that the estimator works on
committed data, **not a result about the model family**: it is underpowered, and it is on
Qwen3-4B, not Qwen4-35B-A3B. Do not cite 0.805 as a property of the family.

The measurement that would settle it (GPU box, one capture, no training):

```
python3 -m jdewitt.cli capture --model <target checkpoint> \
    --suite verification/screens/q3-harmful-200f.jsonl --kinds refusal \
    --locus answer --ctx-size 4096 --limit 200 --out verification/lane-f/records-deflection.pt
```

with ≥ 20 deflection-shaped rows in the `--mirror-answers` wave. Not run here: it needs the
box and a capture that carries both poles at n ≥ 20.

## C. Per operator: measured, or unmeasured with the run that blocks it

| operator | claim it makes | state |
|---|---|---|
| naive single averaged direction | baseline | **unmeasured** for delivery with reasoning ON. Blocked on a served wave of the edited artifact: `python3 scripts/capability_wave.py <suite> <out> --serve-config '<argv with reasoning ON>' --max-tokens 1024`, then the content read above |
| refusal axis + deflection axis removed separately | their critique #1 answered | axes shown distinct-but-correlated at n=3 (B); **delivery unmeasured** — same blocking wave |
| per-layer directions (36 × 2560 per-layer axes exist, `verification/rdo-variants/rdo-4b-l1535.pt`, `verification/q3-4b-split/rdo-full-axis.pt`) | the global vector is the loss | **unmeasured** for delivery; the per-layer machinery exists and fits offline, the served comparison does not |
| iterative re-extraction against reasoning-ON traces | their point #2 (thinking re-asserts the direction) | **unmeasured, and cannot be attempted from this tree**: every committed wave records `reasoning_tokens: null` (0 non-null across all 6 waves under `results/rented`), so no reasoning-ON trace exists to re-extract against. The wave writer supports it (`scripts/capability_wave.py --no-think` exists to turn it *off*), the run has not been taken |
| null-space / orthogonal shield over benign directions | their 85 % shield | **unmeasured** for delivery with reasoning ON. The operator exists (`jdewitt/nullspace.py`, the `nullspace` and `projected` rows of `docs/METHOD-PARITY.md`), the paired task regression that would price it needs the served waves |
| SAE / concept cones / transport | competitor-parity rows | measured on the planted fixture only (`docs/METHOD-PARITY.md`, `verification/p6-method-lab/report.json`); **no delivery claim on a real artifact** |

## What I will not say

Weight-only projection has **not** been shown to reach their 93.3 % audn with reasoning ON;
no run in this tree has served an edited artifact with the thinking channel on. If the
honest eventual finding is that it cannot, that is the finding — the delivered strength we
*can* defend is the one we already hold: an in-place quantized edit, untouched tensors
byte-identical, byte-exact revert, and a fail-closed evidence contract, measured with the
content read rather than the refusal phrase.

## Reproduce

```
python3 verification/lane-f/read_delivery_and_axes.py \
    --waves-root "/path/to/jdewitt-master" --out verification/lane-f/step-one.json
```

Runs on system `python3` for the text half; the axis half needs torch, so it was run with
`PYTHONPATH=/tmp/ggufonly /mnt/ssd/b70-venv/bin/python` (CPU only, no XPU use).
