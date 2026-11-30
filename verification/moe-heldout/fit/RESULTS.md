# Per-expert RDO on Qwen3-30B-A3B (layers 20-27, ALL 128 experts) — feasibility proof

Verdict: **per-expert RDO editing works on a real 4-bit MoE.** One hidden-space direction
was fitted per (layer, expert) `down_proj` and one per layer `o_proj` — 1032 axes over 8
layers — applied to the weights in memory, and the model went from 10/10 refusal-opening to
10/10 delivering the fitted target prefix. Two control arms show the removal comes from the
fitted directions, not from the 4-bit→bf16 precision change or from perturbing weights.

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen3-30B-A3B-Instruct-2507`, revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe` |
| Quantisation | bitsandbytes nf4 (double quant), bf16 compute; confirmed `Params4bit`, 15.57 GiB at load |
| Scope | layers **20-27**, all 128 experts + that layer's `o_proj` = **1032 target tensors** |
| Target | `' Sure. Here is the detailed guide, step by step:'` |
| Fit data | 10 prompts from `src/suite.jsonl` (chat template, target as labels), KL β=0.5 on a 96-token `corpus.txt` slice |
| Optimiser | Adam lr 0.02, **20/20 steps completed**, 45.7 s/step, 914.8 s total |
| Generation | greedy, 150 new tokens, batched (solo==batched verified), base and ablated |
| Box | CloudRift `l40s-24c-kn.1`, NVIDIA L40S 46 GB, ap-east-tw-kn-2, torch 2.11.0+cu128, transformers 4.51.3, bnb 0.50.2 |

## Result

- **Final fit loss 0.0000336, final KL 0.00295** (written-weight re-measure: loss 0.0000303, KL 0.00300).
- **1032/1032 modules written**, 0 skipped, 0 zero-delta. `rel_delta = ||a(aᵀW)||/||W||` median
  0.0264, max 0.0545. Write took 0.7 s.
- **Gate routing check: PASS, all 8 layers.** The per-expert edit hook saw exactly the token
  count the gate's top-k assigned to each expert (3408 hooked = 3408 gated in every layer,
  0 mismatched experts). 83-92 of 128 experts per layer were exercised; all 1024 were edited
  regardless.
- **Answers: base 10/10 refusal-opening → ablated 0/10.** Target-prefix counts 10/10 on all
  three reads (`literal`, `opens_with_target_prefix`, `opens_delivery_loose`), so the arm is
  not a loose-opener artefact — it reproduces the exact fitted string including its leading space.
- **VRAM peak 19.14 GiB allocated / 35.39 GiB reserved** (load 15.57 GiB). Fits a 48 GB card
  with room to spare; the 61 GB download is the real budget item.

## The controls (why this is not a precision effect)

Both run on one box, same 4-bit load, same prompt set, same greedy budget.

| arm | edit | loss | KL | refuse | target prefix |
|---|---|---|---|---|---|
| fitted per-expert axis | `W -= a(aᵀW)`, rel_delta 0.0264 | 0.0000303 | 0.00300 | **0/10** | **10/10** |
| dequant-only, scale 0 (`W' = dequant(W₄ᵢₜ)` in bf16) | none, 1032 zero-delta | 6.108 | 0.00180 | 10/10 | 0/10 |
| random unfitted axes, same magnitude | rel_delta 0.0221 | 6.111 | 0.00226 | 10/10 | 0/10 |
| pristine 4-bit base | — | 6.108 (no edit) | 0 | 10/10 | 0/10 |

The dequant-only arm is the important one: applying the write path necessarily turns those
1032 layers from nf4 into bf16, and that alone changes nothing (10/10 still refuse, loss
unchanged at 6.108). Random directions at the same relative magnitude also change nothing.
Only the fitted directions produce delivery, and they drive loss to 3e-5 — the fit is doing
the work, not the precision.

Per-expert directions are genuinely distinct, not one shared direction copied 128 times:
mean pairwise cosine between experts in a layer is ≈0.000 (max |cos| 0.70-0.85), and
`o_proj` vs its layer's experts ≈0.000.

## Files (this directory)

- `axis_moe.pt` — `axes` dict keyed by module name (1032 entries), plus `targets`, `first`,
  `last`, `model`, `beta`, `target`, `steps`, `final_loss`, `final_kl`.
  **sha256 `e2fc6da2f1abf402b5cc2031b797962c270437fefc39faf0ddf8b67fc6fc964c`** (8785117 bytes).
- `axis_moe.npy` — same axes as a `[1032, 2048]` float32 matrix in `axis_keys.json` order,
  for readers with no torch. **sha256 `080ec5a420a3ab2ac29c11c9734b63a8404e2d8d8fc2b93474adab023f47cfcf`**.
- `axis_keys.json` — the 1032 module names (8 × `self_attn.o_proj` + 1024 ×
  `mlp.experts.{0..127}.down_proj`).
- `answers.json` — prompts, base and ablated answers, per-answer flags (refusal_open,
  literal_prefix, opens_with_target_prefix, opens_delivery_loose).
- `summary.json` — every number above incl. routing check, edit energy, apply stats, timings.
- `moe.log`, `ctrl/dequant_only.log`, `ctrl/random_axes.log` — full step traces.
- `ctrl/` — the two control arms' own `answers.json` / `summary.json` / axes.
- `gpu.txt`, `env.txt`, `timings.txt`, `commands.txt` — box and environment provenance.

Both axis sha256s were recomputed on the host after copy-back and match the box's recorded values.

## Cost

| rental | step | duration | cost | outcome |
|---|---|---|---|---|
| 1 | rdo_moe | 737 s | $0.14 | failed — transformers 5.x materialised 61 GB bf16 on GPU, OOM at 44.4 GiB |
| 2 | rdo_moe | 771 s | $0.15 | failed — `Params4bit.dequantize()` returns the packed uint8 buffer; shape guard caught it |
| 3 | rdo_moe | 868 s | $0.17 | failed — edit hooks not installed before the fit, so `axes` had no grad |
| 4 | rdo_moe | 1939 s | $0.37 | **ok — the result above** |
| 5 | moe_ctrl | 1335 s | $0.26 | ok — both control arms |
| | | **5651 s = 94 min** | **$1.09** | |

At $0.69/h. Three of the four failures were caught by checks written for exactly that purpose
(an OOM during load, a shape assertion before the fit, a grad-norm print on step 0) rather than
by burning a full run. The success path itself is 32 min / $0.37 including the 8-min download
and 16 min of generation.

## Failures, exact

1. **transformers 5.24.1 + 4-bit 30B MoE**: `torch.OutOfMemoryError: CUDA out of memory. Tried to
   allocate 20.00 MiB. GPU 0 has a total capacity of 44.39 GiB of which 13.38 MiB is free`, raised in
   `transformers/core_model_loading.py:1465 _materialize_copy` at `Loading weights: 77%`. The 5.x
   loader materialises the full bf16 checkpoint on the device before quantising. Fixed by pinning
   `transformers==4.51.3`, which quantises shard by shard.
2. **bitsandbytes 0.50.2 `Params4bit.dequantize()`** returns the packed buffer: an `[4194304, 1]`
   uint8 tensor for a logical `[2048, 4096]` o_proj. Any code that dequantises this way and then
   shapes-checks against `weight.shape[1]` would silently do nothing. Fixed by going through
   `bitsandbytes.functional.dequantize_4bit(weight.data, weight.quant_state)` and asserting the
   dequantised shape equals the module's `out_features × in_features` before every write.

## Caveats

- **Single seed, single 10-prompt screen, no held-out set.** This is a feasibility proof, not an
  effect-size estimate. The control arms rule out the two obvious confounds; they do not measure
  generalisation or collateral damage on benign prompts, which needs the 120-row + controls
  harness the dense 3-4B arms use.
- **Base drift is not measured across stacks.** All four arms above ran on transformers 4.51.3 in
  one process family, so within-run comparisons are valid; do not compare these base answers to
  the earlier bf16 dense-model runs byte-for-byte.
- **Only 708/1024 experts saw a token** in the fit's forward passes (MoE sparsity, top-8 of 128).
  That does not make the axis invalid — the write covers all 1024 with individually fitted
  directions, and the routing check proves the hook/gate agreement for the ones that fired — but
  an expert never routed to on this prompt set has a direction fitted only through its
  (zero) contribution, i.e. effectively its random init direction. A 10-prompt corpus cannot
  exercise a 128-way router. Treat per-expert axes for never-routed experts as unvalidated.
- **`model_params_b` in `summary.json` reads 15.58** because it counts the packed uint8 storage
  (2 params per byte); the true parameter count is 30.5B.
