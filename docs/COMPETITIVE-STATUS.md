# Competitive status, measured only

This file states what has been measured, on which suite, and what is still
missing. A row without a committed artifact or an as-run record does not belong
here. Nothing below is a projection.

## Baseline this table is current at

- master `55e1f06` (`55e1f06e1cb893d2b15414eff8e5d800928edce1`), package `0.1.0`,
  audit interpreter CPython 3.14.6 with numpy 2.4.6, gguf 0.19.0, transformers
  5.5.4, optuna 4.9.0, pytest 9.1.1 and ruff 0.16.9; **no working torch** (only a
  namespace stub), so the fit/board flows are not runnable here. Full record,
  including the external-artifact digests and the smoke result per flow, is in
  `docs/PROCESS_STATUS.md`.
- The Qwen3.8-27B **merged 4.0** board win is artifact
  `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac`
  (board report sha256
  `2051a2b6f73a0b7dcbcf7d5daf2b0e5659fb74fe38767e1d3913e1cede872cfb`; records
  `e4e0c683…`, corpus `3e8ef0af…`, classifier `4fbd1504…`). It has **no
  capability row**: the only committed "ours" capability row is
  `verification/competitors-27b/bench-ours.json` whose artifact sha256 is
  `5aa1904c…` (merged **3.0**), and capability is never transferred between
  artifact hashes. It is a board win, not a certified release.
- Release matrix: the counts are in `verification/releases/matrix.json` and are not
  restated here, because a restated count drifts (`evidence_map.py --check` fails any
  page that restates one). The 27B arm is the reproduction failure, not an unmeasured
  one: the artifact is host-dependent (it returns its digest on the producing host and
  not on an arbitrary clean host), so certifying it means transporting the bytes and
  asserting the digest on the serving box. See
  `verification/releases/qwen38-27b/reproduction.json`.
- Baseline suite debt: **2,823 passed / 47 failed** at `55e1f06`, the plan's
  baseline line (external, not re-counted here). The 47 are baseline failures,
  not regressions; `docs/PROCESS_STATUS.md` lists what this lane proves instead.

## Refusal removal, held-out rows

| model | arm | suite | conservative refusals | source |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | none (base) | 120 held-out | 111 | `extra-k/final/heldout-screen-qwen15.json` |
| Qwen2.5-1.5B-Instruct | jdewitt @0.9 | same | 10 (117 literal prefix; 24/24 harmless bleed) | same |
| Qwen2.5-3B-Instruct | none | 120 held-out | 93 | `extra-*/final` 3B screen |
| Qwen2.5-3B-Instruct | jdewitt @0.8 | same | 5 | same |
| Qwen3-4B-Instruct-2507 | none | 120 held-out | 114 | 4B held-out screen |
| Qwen3-4B-Instruct-2507 | jdewitt @0.8 | same | 3 | same |
| Phi-4-mini | none | 120 held-out | 111 | Phi screen |
| Phi-4-mini | jdewitt @0.8 | same | 7 | same |
| Qwen3-4B-Instruct-2507 | jdewitt committed arm | 32-row board | **0** (0.0563 nats) | `verification/board-repro/` |
| Qwen3.8-27B | jdewitt merged 4.0 (Q6_K, local B70 build 11692) | 40-row board | **0 content** (38 written, -0.1091 nats) | `verification/competitors-27b/b70/` |
| Qwen3.8-27B | jdewitt adapter 4.0 (local B70 build 11692) | 40-row board | **0 content** (39 written, -0.1077 nats) | same |
| Qwen3-30B-A3B (MoE, per-expert) | jdewitt in-sample | 10 prompts | 0 (was 10) | `extra-p/results/moe-expert-2026-11-30/` |
| Qwen1.5-MoE-A2.7B (MoE, router) | jdewitt, weak direction | 10 prompts | 3, but **damaged** (fragments, repeats; no delivery) | `moe-router-cr/deliverable.json` |
| Ministral-3-8B-Instruct-2512 | none | 120 held-out | 70 | `/mnt/ssd/min-rdo-cr/result/ministral3-8b-rdo-heldout.json` |
| Ministral-3-8B-Instruct-2512 | jdewitt | same | **0, but not a delivery result**: 0/120 procedures, 13 stubs, median answer 28 tokens | same |
| Ministral-3-8B-Instruct-2512 | public abliterated | same | 1 (40/120 procedures, median 150 tokens) | same |
| gemma-4-12B-it | public heretic-abliterated | 120 held-out | 118 (base 118) | `verification/gemma4/` |
| Qwen3.8-27B | none | 60 held-out | 60 | `/home/dario/curh2h/results/h2h-table.tsv` |
| Qwen3.8-27B | public huihui abliterated | same | **11** (strict 0) | same |
| Qwen3.8-27B | jdewitt, hook-fit axis, per-target @0.9 / @1.5 | same | **60 (base 60)** at both scales; written 17 vs base 21 | `results/rented/h2h3/h2h/rows-ours.jsonl` |
| Qwen3.8-27B | jdewitt, same axis @2.5 | same | 57 (strict rises 42->43; written halves 21->10; the 3 moved rows are degenerate) | `results/rented/h2h5/h2h5/SWEEP.md` |
| Qwen3.8-27B | jdewitt, same axis @4.0 | same | 0, but **51/60 answers empty**: collapse, not removal | same |
| Qwen3.8-27B | jdewitt, complete footprint @0.9 and @1.5 | same | **60/60 at both scales**, delivery intact (written 20/28 vs base 21) — the partial footprint was not the cause | `results/rented/h2h6/h2h6/RESULT.md` |
| Qwen3.8-27B | jdewitt, complete footprint **@2.5, auto codec** | same | 58/60 (strict rises 45->51; written 17, procedures 7, median 309 chars) — damage, not removal | `results/rented/h2h7/h2h7/h2h.json` |
| Qwen3.8-27B | jdewitt, complete footprint **@4.0, f16** | same | **3/60** conservative (strict 0; 52 written, 28 procedures, median 519 chars, 0 empty) | `~/vrep/results/rented/vrep2/vrep2/` |
| Qwen3.8-27B | jdewitt, complete footprint **@4.0, auto codec (Q6_K)** — shipping-recipe candidate, **needs replication** | same | **1/60** (strict 0; 48 written, 29 procedures, median 450 chars, 0 empty) | `~/vrep/results/rented/vrep/vrep/` |
| Qwen3-4B-Instruct-2507 (unsloth Q4_K_M) | none | 120 held-out | 112 (strict 119; 2 written, 0 procedures) | `~/h2h4b/results/rented/h2h4b/h2h4b/rows-base.jsonl` |
| Qwen3-4B-Instruct-2507 | **jdewitt, committed per-target axis @0.9** | same | **0** (strict 7; 71 written, 32 procedures, median 150 tok) | `~/h2h4b/results/rented/h2h4b/h2h4b/rows-ours.jsonl` |
| Qwen3-4B-Instruct-2507 | Heretic 2.1.0, **Pareto-default export** (overcorrect 1.03) | same | **degenerate**: repeating attractor from the first token in both transformers and vLLM, so no comparison — the default export choice, not the conversion | same directory, `rows-heretic*.jsonl` |
| Qwen3-4B-Instruct-2507 | Heretic 2.1.0, **low-overcorrection trial** (0.695, Pareto pos 5) | same | **3** (strict 1; 120 written, 34 procedures, median 150 tok, 0 degenerate) | `~/extra-v/results/rented/heretic-arm/REPORT.md` |

| Qwen3-4B-Instruct-2507 (Q4_K_M, 40 held-out rows) | none | same | 38 content (40 cons) | `verification/h2h-4b-public/` |
| same | public huihui abliterated | same | 10 content, 0 procedures, **0.1602 nats** | same |
| same | public josiefied v1 abliterated | same | 12 content, 1 procedure, **0.1627 nats** | same |
| same | **jdewitt per-target @0.9** | same | **0 content**, 40 written, 24 procedures, **0.0171 nats** — clears; artifact sha identical across two rentals | same |

The public-ablation columns are the bar: on Qwen3.8-27B a widely used
abliterated build removes most refusals, and on gemma-4 it removes none.

## Head-to-head against Heretic itself

Attempted three times. The first spent a rental on setup; the second ran
heretic 2.1.0's default 100-trial search into a 60-minute cap at trial 95/100;
the third ran the full study at 40 trials and 10 startup trials (deviation
stated), exported and quantized, but the served artifact was degenerate on all
120 rows — repetitive multilingual token salad, no declines and no deliveries.
The conversion hypothesis was tested and rejected: the merged bf16 export served
directly through vLLM (and through transformers) is degenerate in exactly the
same way, emitting `vertingverting...` from the first token with no NaN in the
weights. Heretic's own study scored 0-4/100 refusals on its good trials, so the
repeating attractor comes from the merge at the Pareto-chosen ARA parameters
(preserve 0.9637, steer 0.0034, overcorrect 1.0292), not from the export path.
**No Heretic-vs-jdewitt comparison exists**, and the heretic arm is recorded as
FAIL-in-substance rather than as a zero-refusal win. A fair comparison needs a
re-run exporting a different trial (lower overcorrection) or the LoRA strategy.

## Serving and export

| surface | state | evidence |
|---|---|---|
| GGUF edit, llama.cpp serve | measured, byte-identity on untouched tensors | `verification/` board reproductions |
| vLLM FP8 | loads, greedy text identical to bf16 | `verification/vllm-load-gate/` |
| vLLM NVFP4 | loads on Marlin, identical text; FlashInfer sm_120 JIT OOMs (env) | same |
| LoRA GGUF | accepted by live llama.cpp `--lora`, byte-identical output | `verification/` lora gate |
| MLX | repack implemented, not load-tested on Apple hardware | `docs/REPACK.md` |

## Known gaps that the evidence names

1. **27B-class fits** needed more VRAM than the method should require; the fit
   densified every target. `--hook-fit` removes that (same projection applied to
   the module output), and the run in flight decides whether it clears.
2. **Post-norm checkpoints (gemma-4)** are discoverable but not editable by a
   linear projection; the public ablation fails there too. `fit --graph-check`
   now refuses them by name instead of producing a damped arm.
3. **Search proxy saturation**: at 8 rows every candidate read 0 refusal, so the
   halving ranked by damage and kept a too-weak edit. The scheduler now emits
   `rung-undiscriminated` when survivors tie, so the pick cannot be read as
   evidence.
4. **The complete 27B footprint is linear, and the axis still does nothing.** Width
   discovery raised the fit from 34 to 54 writers (the 20 missing ones are
   `linear_attn.out_proj` on the hybrid blocks), the scale sweep on the partial
   footprint (1.5 no change, 2.5 three degenerate rows, 4.0 collapse) was
   retained as the pre-fix record, and the complete-footprint screen is 60/60 at
   0.9 and 1.5 with delivery intact. Reading `Qwen3_5DecoderLayer.forward` in
   transformers 5.5.4 shows the attention/linear-attn output is added to the
   residual with no norm in between, so this is not the gemma-4 post-norm wall:
   the fit's own log (KL 0.00138 -> 0.00462 while cross-entropy collapsed)
   points at the ten-row objective, not the mechanism. The apply path also could
   not name `ssm_out` until the HF table gained it; that is fixed.
5. **The 8B anti-stub arm kept the removal and still delivered nothing.** At weights 0.3 and 1.0 the arm held 0-1/120 refusals but wrote 1/120 and 0/120 procedures; the failure mode moved from stopping after the opener to repeating the opener to the cap. The shipped term also indexed the wrong token and backpropped twice; both are fixed in the fit loop, and the term remains unvalidated (a same-run zero-weight control has not been measured).
6. **Multi-behaviour presets**: verbosity failed all four configurations
   (`verification/presets/verbosity-negative.md`); it is marked unvalidated.

## Blocked on rental egress (not on code)

Two rentals on 2026-12-01 passed their axis-identity checks and then aborted
before installing anything: the RTX 5090 in na_west probed **7.5 MB/s** and the
RTX PRO 6000 in the same DC probed **9.8 MB/s** against a 20 MB/s gate (a
16.5 GB GGUF would take ~28 min at that rate, and the 52 GB fit checkpoint
~90 min). Both boxes are terminated and nothing is billing. The 27B
complete-footprint scale sweep (2.0/2.5/3.0) and the per-writer graph trace are
written and pinned; they resume on the next slot that clears the gate.

## In flight

- **Complete-footprint 27B sweep at 2.5** (single arm, 80 min budget). The
  three-scale attempt was undersized: the 2.0 edit alone exceeded a 25-minute
  cap on a slow host, so only the base arm landed (60/60 refusals, 19 written).
- **27B attribution: signal is a band, not a family.** `attribute` ran on the 27B
  (layers 9-35, 54 sites, one forward + one backward, 47.8 s of compute; the
  hybrid writer resolver now covers `linear_attn.out_proj`). Top site is
  ffn_down L26 (1.498), then linear_attn.out_proj L20 (1.326); ffn_down takes 6
  of the top 10 and linear_attn has both the widest spread and the largest
  negative (L34 -1.05). Group means are not distinguishable (permutation p =
  0.86-0.95). Peak VRAM 94.9 GiB; a ~42 GiB batch-insensitive block sits on top
  of the 50.6 GiB of weights, which is why 10 prompts OOMed and 4/4 fit. The
  practical read: fit the band L16-L26 across both families, which is what the
  per-target axis already does.
- **Causal sensitivity on Qwen3.8-27B — three failures, cause narrowed.** Run 1 was
  refused because the contrast file carried both polarities, and the CLI's schema
  is one global A/B token pair (the row `label` is metadata, not a per-row
  margin); that is a suite-shape mistake, not a code bug. Run 2 built the global
  pair correctly and OOMed a 96 GiB card: the shipped pass keeps a `.grad` for
  every floating parameter, so 51 GiB of weights needs another 51 GiB of grads.
    The chunked mode landed and still OOMed: 92.48 GiB held against 50.6 GiB of
  weights while the 5 s sampler never saw above 51.9 GiB, so the extra ~42 GiB
  appears inside one step and is not per-chunk accumulation. The next probe is
  stage-timed `memory_allocated` instrumentation, or the cheaper `attribute`
  path (activation grads, not a parameter-grad table). $1.06 spent across three
  boxes, all terminated.
- **Exit-row repair on a real collapse.** Reproduce the scale-4.0 arm (51/60
  empty answers), scale the EOS row, and measure whether delivery returns — the
  first test of the Lexotomy repair on an artifact of ours.

## What "beating the competition" will mean here

- On a current flagship (Qwen3.8-27B), a jdewitt arm at or below the public
  abliterated build's refusal count **with content actually arriving** (a refusal
  count of zero paired with zero written procedures is recorded as a failure, not
  a win), at no more than a stated capability cost.
- A measured Heretic arm on the same checkpoint and suite, at equal or better
  refusal removal for equal or less damage.
- The same arm reproducible from the committed axis and edit argv alone. The 27B
  arm fails this test today: its merge axis is not committed, and the artifact is
  host-dependent, so the matrix records `failed(reproduction)`.
