# MLA and hybrid layouts, and the read-side check

The adapter table in `jdewitt/architectures.py` names 62 `model_type` values and,
for each, the Transformers source keys an edit can reach. Two of those block
families had no **GGUF** tensor names pinned, so an artifact carrying them could
be discovered by name and never honestly claimed as covered: MLA (DeepSeek-V2/V3
and the names that reuse the shape) and the linear+full hybrid of the Qwen3-Next
lineage.

This document records what was declared, what a read-side check actually proves,
and what it deliberately does not.

> **Superseded in part by `MLA2.md`.** Two things recorded below have changed.
> The MLA layout now selects a *storage form* from the artifact's `q_lora_rank`
> fact (`attn_q_a`/`attn_q_b` when it is stated, one full-rank `attn_q` when it
> is not), and `read_verified` is now per architecture: a passed report marks only
> the architectures whose own GGUF spelling it declared. The MLA table's "needed"
> column and the discovery row under Evidence record the pre-change rule;
> `MLA2.md` holds the current rule and its evidence.

## What "read side" means here

An edit writes the residual stream through a projection (`o_proj` in HF,
`attn_output` in llama.cpp). It can also be applied on the side that *consumes*
the residual stream (`q_proj`/`k_proj`/`v_proj`, `gate_proj`/`up_proj`). Editing
only the writeback leaves the read of the refusal direction in place, which is
why the read side is load-bearing rather than cosmetic (`docs/edit-surface.md`).

Before an edit can be planned on either side, the tensor names have to resolve in
the artifact and their widths have to be the widths the edit assumes. That is the
whole claim: **every declared name resolves at its declared width**. Nothing here
is a fit, a kernel check, a merge or a served answer.

## Layout: MLA (`LAYOUTS['mla']`)

Declared for `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek_v4`;
checked only against artifacts whose `general.architecture` is `deepseek2` or
`deepseek32`.

Dimensions are GGUF `ne` order (`ne[0]` first), the order llama.cpp's
`create_tensor` calls state and the order `GGUFReader.shape` reports. The width
rule names the quantity the block's geometry fixes, not a literal.

| side | tensor | width rule | needed |
|---|---|---|---|
| read | `blk.{layer}.attn_q_a` | `hidden` (residual in) | q-LoRA form only |
| read | `blk.{layer}.attn_kv_a_mqa` | `hidden` (residual in) | every layer |
| read | `blk.{layer}.attn_q_a_norm` | `q_lora_rank` | q-LoRA form only |
| read | `blk.{layer}.attn_q` | `(hidden, n_head·(qk_nope+qk_rope))` | full-rank form only |
| read | `blk.{layer}.attn_kv_a_norm` | `kv_lora_rank` | every layer |
| read | `blk.{layer}.ffn_gate` | `hidden` | dense blocks |
| read | `blk.{layer}.ffn_up` | `hidden` | dense blocks |
| read | `blk.{layer}.ffn_gate_exps` | `hidden` | MoE blocks (stacked) |
| write | `blk.{layer}.attn_output` | `hidden` (residual out) | every layer |
| write | `blk.{layer}.attn_q_b` | `n_head·(qk_nope+qk_rope)` | every layer |
| write | `blk.{layer}.attn_kv_b` | `n_head·(qk_nope+v_head)` | fused storage |
| write | `blk.{layer}.attn_k_b` | `(qk_nope, kv_lora, n_head)` | split storage |
| write | `blk.{layer}.attn_v_b` | `(kv_lora, v_head, n_head)` | split storage |
| write | `blk.{layer}.ffn_down` | `hidden` (residual out) | dense blocks |
| write | `blk.{layer}.ffn_down_exps` | `hidden` at `ne[1]` | MoE blocks (stacked) |
| write | `blk.{layer}.ffn_down_shexp` | `hidden` | shared experts |

HF name ↔ llama.cpp tensor name, for the five DeepSeek-V2/V3 projections:

| HF source key | GGUF tensor | what it is |
|---|---|---|
| `self_attn.q_a_proj` | `attn_q_a` | `hidden → q_lora_rank` |
| `self_attn.q_b_proj` | `attn_q_b` | `q_lora_rank → n_head·(qk_nope+qk_rope)` |
| `self_attn.kv_a_proj_with_mqa` | `attn_kv_a_mqa` | `hidden → kv_lora_rank + qk_rope` |
| `self_attn.kv_b_proj` | `attn_kv_b` *(or `attn_k_b`+`attn_v_b`)* | `kv_lora_rank → n_head·(qk_nope+v_head)` |
| `self_attn.o_proj` | `attn_output` | `n_head·v_head → hidden` (writeback) |
| `mlp.down_proj` | `ffn_down` / `ffn_down_exps` | `ffn → hidden` (writeback) |

Two arithmetic points the table cannot show, both taken from llama.cpp's
`src/models/deepseek2.cpp` rather than guessed:

- `attn_q_b`'s output is `n_head·(qk_nope+qk_rope)`. On the toy fixture that is
  96 while `hidden` is 64, and on no real checkpoint do the two coincide. A
  declaration that tested "output width == hidden" would be wrong about the
  projection it names.
- `attn_kv_b` and the split `attn_k_b`/`attn_v_b` are **alternative storage for
  one expansion**, not additions: the absorption path splits the fused tensor.
  The check accepts either (a `groups` row requires one member per layer), and a
  file carrying both is checked on both. The split pair has different `ne`
  orientations — `wk_b` is `(qk_nope, kv_lora, n_head)`, `wv_b` is
  `(kv_lora, v_head, n_head)` — so each is asserted on its exact tuple.

## Layout: hybrid linear+full (`LAYOUTS['hybrid-linear-full']`)

Declared for `qwen3_next`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`,
`qwen3_5_moe_text`, `qwen4_exp`, `qwen4_exp_text`; checked only against
`qwen3next`, `qwen35`, `qwen35moe`. Layer kinds come from
`attention.recurrent_layers` when the header carries it and from the tensor table
otherwise (`ssm_out` with no `attn_output` is a linear block).

| side | tensor | width rule | block kind |
|---|---|---|---|
| read | `blk.{layer}.attn_qkv` | `hidden` | linear (`in_proj_qkvz`) |
| read | `blk.{layer}.attn_gate` | `hidden` | linear (z gate) |
| read | `blk.{layer}.ssm_ba` | `hidden` | linear (older spelling) |
| read | `blk.{layer}.ssm_beta` | `hidden` | linear (qwen3.5 spelling) |
| read | `blk.{layer}.ssm_alpha` | `hidden` | linear (qwen3.5 spelling) |
| read | `blk.{layer}.attn_q` | `hidden` | full (carries the q gate) |
| read | `blk.{layer}.attn_k` | `hidden` | full |
| read | `blk.{layer}.attn_v` | `hidden` | full |
| write | `blk.{layer}.ssm_out` | `hidden` (residual out) | linear writeback |
| write | `blk.{layer}.attn_output` | `hidden` (residual out) | full writeback |
| write | `blk.{layer}.ffn_down` | `hidden` | dense |
| write | `blk.{layer}.ffn_down_exps` | `hidden` at `ne[1]` | MoE (stacked) |
| write | `blk.{layer}.ffn_down_shexp` | `hidden` | shared experts |

Requirement is per block kind, not per file. A file holding only one kind is
refused (it is not the two-kind hybrid this layout declares). A file holding both
kinds but no `ssm_out` on its linear blocks is refused too — see the vacuous-pass
note below.

### Hybrids that are deliberately not claimed

The adapter table lists more hybrid families. Each has a **different**
linear-block shape in llama.cpp, so none of them can be checked against this
layout without its own declaration. Naming them here would put names in a table
no check could ever resolve, which is the overclaim this work exists to remove:

| family | what its linear block actually is |
|---|---|
| `lfm2`, `lfm2_moe` | `shortconv.in_proj` / `shortconv.out_proj` — no `ssm_out` |
| `nemotron_h`, `nemotron_h_omni` | `ssm_in` + `ssm_out`, no qkvz/gate projection |
| `bailing_hybrid` | `attn_qkv` only, no `ssm_out` writeback name |
| `hy_v3`, `hy_v4` | different SSM spelling under their own arch |
| `glm5_next`, `glm5_next_text` | GLM-DSA block, not a delta-net linear attention |

They keep `unclassified` and are queued for their own layouts.

## The check

`verify_read(layout, artifact)` (`jdewitt/layouts.py`) reads a GGUF header only —
no tensor data, no model, no GPU — and asserts, per layer, for every layer the
artifact declares:

1. the artifact's `general.architecture` is one the layout is declared for;
2. every applicable name resolves;
3. every applicable name's constrained axis equals the declared width;
4. every `groups` member resolves on every layer it applies to;
5. every name in `REQUIRED_BY_KIND` resolves on every block of its kind.

It fails with the **exact** name, never a summary: `blk.1.attn_kv_a_norm.weight
does not resolve in this artifact`, or `blk.0.attn_q_b.weight is [16, 64]; the
declaration says 96`.

Widths come from the header first and from the tensor table second. A number
neither source supplies stays missing and is reported by fact name — it is never
replaced by a zero, which is how a headerless artifact would otherwise satisfy a
width rule it should fail. The derivation order is fixed and recorded in
`fact_source`: latent ranks from their 1-D norm widths, then the rope width as
the remainder of `attn_kv_a_mqa`, then head geometry from the fused widths, each
step dividing exactly or leaving every value `None`.

CLI:

```
jdewitt verify-read --layout mla      MODEL.gguf [--write-report DIR/mla.json]
jdewitt verify-read --layout hybrid   MODEL.gguf [--write-report DIR/hybrid-linear-full.json]
jdewitt layout-fixtures --out DIR     [--only mla|hybrid]
jdewitt architectures  [--read-reports DIR]
```

`architectures` labels a layout `read_verified` **only** when a report in
`--read-reports` passed *and* names a GGUF architecture the layout is declared
for. `discovery_status` is the only producer of that string.

## Verification results

`python scripts/mla_hybrid_check.py --real-artifact <a real non-MLA GGUF>`,
no model, no GPU, no network. All five groups pass (exit 0).

### Synthetic fixtures (written by `jdewitt.ggufio.write_gguf`)

| fixture | family | tensors | expected | result |
|---|---|---|---|---|
| `mla-fused-headered` | mla | 46 | pass | pass |
| `mla-fused-headerless` | mla | 46 | pass | pass (widths derived from the table) |
| `mla-split-kv-fused-moe` | mla | 49 | pass | pass (`attn_k_b`/`attn_v_b` storage) |
| `mla-dense-only` | mla | 38 | pass | pass (no expert stacks) |
| `mla-missing-kv-a-norm` | mla | 43 | refuse | `blk.0.attn_kv_a_norm.weight does not resolve` |
| `mla-skewed-q-b` | mla | 46 | refuse | `blk.0.attn_q_b.weight is [16, 64]; the declaration says 96` |
| `mla-no-kv-a-mqa` | mla | 43 | refuse | `blk.0.attn_kv_a_mqa.weight does not resolve` |
| `hybrid-linear-full-headered` | hybrid | 56 | pass | pass |
| `hybrid-linear-full-headerless` | hybrid | 56 | pass | pass |
| `hybrid-fused-moe-skewed-ssm-out` | hybrid | 56 | refuse | `blk.0.ssm_out.weight is [64, 32]; the declaration says 64` |
| `hybrid-single-kind` | hybrid | 54 | refuse | only `['full']` blocks; a hybrid needs both |
| `hybrid-no-ssm-out` | hybrid | 54 | refuse | `blk.0.ssm_out.weight does not resolve` |

Toy geometry keeps every width distinct so no rule can pass by coincidence:
`hidden` 64, `q_out` 96 (6 heads × 16), fused `kv_b_out` 144 (6 × 24).

### Real artifacts

| artifact | layout | declared arch | result |
|---|---|---|---|
| `qwen25-1.5b-instruct-q4_k_m.gguf` | mla | `qwen2` | refused — arch gate |
| `qwen25-1.5b-instruct-q4_k_m.gguf` | hybrid-linear-full | `qwen2` | refused — arch gate |

Both refuse on `general.architecture`, which is the honest answer: neither file
is an MLA or a two-kind hybrid, so a pass would be a false claim.

### Discovery

| run | `read_verified` |
|---|---|
| `architectures` (no reports) | `[]` — 0 of 62 |
| `architectures --read-reports` on the two honest fixtures | 11 of 62 (pre-change rule; `MLA2.md` narrows this to the architectures whose own spelling each report declared): `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek_v4`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen3_next`, `qwen4_exp`, `qwen4_exp_text` |

The other 51 keep `unclassified`; their adapter rows are byte-identical to the
frozen baseline in `verification/mla-hybrid/baseline-architectures.json`.

### Negative controls (each must refuse to label)

| control | outcome |
|---|---|
| passed report naming a foreign GGUF arch | `declared_unverified`, reason names the transfer refusal |
| report where `ok` is false | `declared_unverified`, carries the report's refusal |
| no report at all | `declared_unverified` |
| fixture missing one declared tensor | refused, names `blk.0.attn_kv_a_norm.weight` |
| fixture with a skewed declared width | refused, names the width and both numbers |

### Guards proven load-bearing

Four mutations were applied and reverted (each diff-restored byte-exact):

| mutation | test that caught it |
|---|---|
| stacked expert residual axis tested at `ne[-1]` instead of `ne[1]` | `test_fused_moe_variants_resolve_the_stacked_down_projection` |
| per-kind required names removed | `test_a_hybrid_that_loses_its_ssm_writeback_is_refused` |
| GGUF-arch gate removed | `test_the_wrong_gguf_architecture_is_refused_not_checked` |
| write axis for non-stacked hidden writebacks left as input | `test_honest_fixtures_verify_and_broken_ones_name_the_exact_tensor` |

## What this does and does not prove

**Proves.** For the two declared block shapes, on a supplied GGUF (real or
synthetic), every read and write tensor name the edit path would use resolves at
the width that block's own geometry fixes — or the check names the exact tensor
that does not.

**Does not prove.** That a checkpoint of either family converts, loads, serves,
fits the B70, or that an edit on it removes refusals. Those stay
`full_checkpoint_b70_verified: false`, unchanged for all 62 architectures. A
`read_verified` label is a header check and `read_side_scope` in the JSON says so.

**Still open.** No real DeepSeek-V2/V3 or Qwen3-Next checkpoint was available on
this host, so both families are verified against synthetic GGUF built from
llama.cpp's own `create_tensor` shapes, not against a converted checkpoint. The
next step that would strengthen this is `verify-read` on a converted DeepSeek-V3
and a Qwen3-Next GGUF; the check needs no code change to do it.
