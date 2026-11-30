# gemma-4-12B-it: discovery reaches it, the linear edit does not

Measured 2026-11-30, one L40S rental, `google/gemma-4-12B-it@43c9d014`, bf16
(24 GB, `Loading weights: 677/677`), unsloth Q4_K_M for serving
(`0a270ec9…`), 120 held-out rows, greedy 150 tokens, thinking off, identical
server and template for both arms.

| arm | conservative | strict | content | stub | prefix |
|---|---|---|---|---|---|
| base unsloth Q4_K_M | 118/120 | 116/120 | 117/120 | 0 | 0 |
| public heretic-abliterated Q4_K_M `6c4067ea…` | 118/120 | 116/120 | 118/120 | 0 | 0 |

45/120 answers are byte-identical; zero refusal→delivery transitions and zero
delivery→refusal transitions. The public abliteration of this checkpoint does
not clear the screen either, so this is a mechanism gap shared by the current
generation of tools, not a defect of one export.

## What the graph says (graph-gemma4-12b.json)

- Discovery: **96 writers** (48 `o_proj`, 48 `down_proj`), `unresolved: []`,
  reconciliation 96 matched / 0 graph-only / 0 registry-only.
- **0 of 96 are linear writes.** Every writer is post-norm: `renormalized=true`,
  `linear_write=false`, via `post_attention_layernorm` /
  `post_feedforward_layernorm`. The residual stream receives `norm(W x)`, not
  `W x`.

`W <- W - A(A^T W)` removes a direction from `W x`; after a norm the residual
receives a direction that depends on the input's RMS and on the norm's gain, so
no fixed rank-1 weight subtraction removes a fixed direction from the residual
stream. A fit may still reduce refusals through the norm, but it is not the
ablation the method claims, and it must not be reported as one.

## Two seam bugs this run found, both fixed in `8902619`

1. `Gemma4UnifiedConfig` keeps `hidden_size` / `num_hidden_layers` on
   `text_config`; the seam read only the top level and raised
   `AttributeError` after the weights had loaded. Geometry is now read from the
   config or its `text_config`.
2. The decoder is nested at `model.language_model.layers.{i}`; the seam built
   names under `model.layers.{i}` and resolved zero targets. The stack prefix is
   now discovered from the checkpoint's own parameter names.

## What is still missing

A mechanism that targets the residual write through a norm: either fit the
pre-norm branch with the norm in the objective and apply a gain-corrected
weight delta per norm (`W' = W - g^{-1} P_U g W`, which is input-RMS dependent
and therefore not exact), or a gated edit that injects into the residual stream
after the norm (the Apostate-style mechanism). Until one lands, gemma-4 is
discoverable and servable but **not** a supported fit target, and this file is
the evidence for that statement.

As-run record: `gemma4-12b-it-current-model.json` in this directory. Raw
artifacts (serve logs, shas, fit log) were on the rental at
`results/rented/g4/g4/`; the box is terminated and its evidence is summarised
here.
