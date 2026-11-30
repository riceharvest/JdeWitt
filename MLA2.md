# MLA2: the full-rank query path, and per-architecture `read_verified`

Two defects were found by running `verify-read` on real public GGUFs
(`/home/dario/jw-cr-vr/results/verify-read-real.json`, five artifacts, rented
RTX 4090, header-only, no GPU compute):

1. **MLA could never read-verify DeepSeek-V2-Lite.** The layout required
   `blk.N.attn_q_a` / `blk.N.attn_q_b`, but V2-Lite stores its query full-rank:
   `blk.N.attn_q` at `ne=(2048, 3072)`, no `q_lora_rank` key, no `attn_q_a_norm`.
   The recorded run refused with
   `blk.0.attn_q_a.weight does not resolve in this artifact` and
   `missing_count: 54` (q_a and q_b on each of 27 layers) — a table that cannot
   describe the file, reported as if the file were wrong.
2. **One passed report marked every sibling architecture.** A single
   `qwen35` pass made `architectures` claim all seven architectures the hybrid
   layout is declared for, including `qwen3_5_moe` and `qwen4_exp`, which no
   artifact in the run had ever declared or been checked against.

This document states both fixes, the rule each one enforces, the evidence that
they work, and what is still not verified.

## 1. MLA storage forms (`variants` in `registry/read-side.yaml`)

The declaration now carries two tables under one layout, selected by a fact the
artifact states:

| variant | selected when | query-side rows | required on `mla` blocks |
|---|---|---|---|
| `q-lora` | `q_lora_rank` is stated and non-zero | `attn_q_a` (read, `hidden`), `attn_q_a_norm` (read, `q_lora_rank`), `attn_q_b` (write, `q_out`) | `attn_q_a`, `attn_q_a_norm`, `attn_q_b` |
| `full-rank-query` | `q_lora_rank` is absent or `0` | `attn_q` (read, `q_full`) | `attn_q` |

Both variants share the base table (`attn_kv_a_mqa`, `attn_kv_a_norm`,
`attn_output`, the FFN rows and their groups), and each variant's own
`required_by_kind` is a non-empty list, so neither table can verify a file that
carries none of its storage.

**The selector is the header fact, never the tensor inventory.** A file that
states `q_lora_rank` is held to the q_a table even if `attn_q` happens to be
present; a file that states none is held to the `attn_q` table even with no
`attn_q` in it (it then fails, by name). `q_lora_rank: 0` — llama.cpp's spelling
for the same absence — is normalised to absent in `artifact_facts`, with
`fact_source['q_lora_rank'] = 'header states 0 (no q LoRA)'`.

`artifact_facts` derives the fact from the tensor table when the header is
silent (`attn_q_a_norm` width, then `attn_q_a` out), which is what makes a
headerless q-LoRA artifact still select the q_a table.

**The full-rank width is the tensor's own plane pair.** A new rule `q_full`
resolves to `(hidden, n_head · (qk_nope + qk_rope))` and is compared against the
whole `ne` tuple:

```
blk.N.attn_q.weight  ne = (hidden, n_head·(qk_nope + qk_rope))
```

both numbers come from the artifact's stated head geometry (`embedding_length`,
`head_count`, `key_length_mla`, `rope.dimension_count`) — never from `attn_q`
itself — so a converter that wrote a wrong-width `attn_q` fails instead of
defining its own truth. A headerless full-rank artifact states no head geometry
and carries no `q_b` to solve it from, so it reports `q_full (not stated)` as a
missing fact rather than inventing a width.

A report now names the form it read:

```json
{"layout": "mla", "variant": "full-rank-query", "variant_selector": "no_q_lora_rank",
 "q_lora_rank": null, "gguf_architecture": "deepseek2", "ok": true, ...}
```

and `load_read_reports` keys reports by `layout:variant`, so the two forms of one
layout no longer overwrite each other in a report directory.

## 2. Per-architecture `read_verified`

`registry/read-side.yaml` now binds each GGUF spelling to the architecture names
that spelling **is**:

```yaml
architecture_by_gguf:
  deepseek2: [deepseek_v2, deepseek_v3]
  deepseek32: [deepseek_v32]
  qwen3next: [qwen3_next]
  qwen35: [qwen3_5, qwen3_5_text]
  qwen35moe: [qwen3_5_moe, qwen3_5_moe_text]
```

plus, for layouts with variants, which forms each architecture is declared to
take:

```yaml
variants_by_architecture:
  deepseek_v2: [q-lora, full-rank-query]   # V2 236B is q-LoRA, V2-Lite is full-rank
  deepseek_v3: [q-lora]
  deepseek_v32: [q-lora]
```

**The rule.** A passed report marks an architecture only when

* the report's `gguf_architecture` is one of **that architecture's own** declared
  spellings (not merely one the layout is declared for), **and**
* it covers **every storage form** the declaration gives that architecture.

Everything else stays `declared_unverified` with a reason that names what would
be needed. Consequences, all asserted in the check script:

| situation | result |
|---|---|
| `qwen35` pass → `qwen3_5`, `qwen3_5_text` | `read_verified` |
| `qwen35` pass → `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen3_next`, `qwen4_exp`, `qwen4_exp_text` | `declared_unverified` |
| `qwen3next` pass → `qwen3_5` | `declared_unverified` |
| q-LoRA pass only → `deepseek_v2` | `declared_unverified` (the full-rank form is unchecked) |
| q-LoRA pass only → `deepseek_v3` | `read_verified` (V3 is declared q-LoRA only) |
| `deepseek2` pass → `deepseek_v32` | `declared_unverified` (spelled `deepseek32`) |
| any pass → `deepseek_v4` | `declared_unverified` — no spelling is declared for it |

Layout-level status is still one label, but it now means *every form the layout
declares* has a qualified pass, and each layout row carries
`architectures_read_verified` / `architectures_unverified` so the two claims
cannot be confused. `architecture_by_gguf` may bind one spelling to several
names only when the declaration says they are that spelling (the `*_text` VLM
aliases are the same text backbone and the same GGUF key); it is never inferred
from the layout's architecture list.

## 3. Evidence

### ruff

```console
$ ruff check jdewitt tests scripts
All checks passed!
```

### Tests

```console
$ python -m pytest tests/test_mla_hybrid_layouts.py -q
28 passed in 1.20s          # was 19 before this change
```

New tests: full-rank selection by the absent `q_lora_rank`; the `q_full` width
checked on both planes (a skewed `attn_q` names both numbers); a full-rank file
missing `attn_q` refused by name; a q-LoRA file missing `q_a` *not* re-read as
full-rank; `q_lora_rank: 0` treated as absent; two arch strings where only one
verifies; `deepseek_v2` needing both forms while `deepseek_v3` needs only
q-LoRA; two storage forms staying apart in a report directory.

The full suite shows no new failures against the untouched tree
(`jdewitt-master`, same venv): 76 failed / 919 passed here vs 86 failed / 900
passed there. The failures are missing optional dependencies (`torch`,
`safetensors`, …) plus the same pre-existing judge-harness set. Comparing the
failure lists by name, nothing fails here that passes there; the extra ten
passes are judge/eval-engine tests that fail on the untouched tree in this same
environment, so they are not attributable to this change.

### `scripts/mla_hybrid_check.py`

```console
$ python scripts/mla_hybrid_check.py --work-dir /tmp/mla2-run
ok: true
  baseline-62                true   62/62 adapter rows unchanged
  synthetic-fixtures         true   16 fixtures, each where it declares
  real-artifacts             true   both layouts refuse this host's GGUFs
  discovery-read-verified    true   claimed == [deepseek_v2, deepseek_v3, qwen3_next]
  per-architecture-...       true   11 one-pass/one-architecture cases
  negative-controls          true   5 ways the label must not appear
```

Fixture outcomes (7 pass, 9 refuse, every refusal naming the tensor): the four
pre-existing MLA variants, three hybrid variants and
`mla-full-rank-query` pass; `mla-full-rank-headerless` (missing facts),
`mla-full-rank-missing-attn-q`, `mla-q-lora-missing-q-a` and the nine
pre-existing broken ones refuse.

### `scripts/mla_read_reconcile.py` (recorded real evidence)

Reads the recorded report and asserts the real names/widths against a fixture
written at DeepSeek-V2-Lite's real attention geometry (hidden 2048, 16 heads,
qk_nope 128 + qk_rope 64, v_head 128, kv_lora_rank 512; toy FFN, 2 of the 27
layers):

```console
$ python scripts/mla_read_reconcile.py --work-dir /tmp/mla2-recon
ok: true
  v2lite-recorded            true
  q-lora-variant-synthetic    true
  discovery-per-architecture  true
```

| recorded fact | fixture |
|---|---|
| `general.architecture: deepseek2` | `deepseek2` |
| `kv_lora_rank=512`, no `q_lora_rank` | same |
| `blk.N.attn_q.weight [2048, 3072]` | `blk.0.attn_q.weight (2048, 3072)` |
| present and resolved: `attn_q`, `attn_kv_a_mqa`, `attn_kv_a_norm`, `attn_kv_b` (fused), `attn_output` | all five resolve |
| missing: 54 names, all `attn_q_a`/`attn_q_b` | none carried |
| `verify-read` refused | passes, `variant: full-rank-query` |
| the q-LoRA table on the same names (`exact_error`) | reproduces `blk.0.attn_q_a.weight does not resolve in this artifact` |
| one `qwen35` pass labelled 7 architectures | labels `qwen3_5`, `qwen3_5_text`; the other 5 stay unverified |
| one `qwen3next` pass labelled 7 | labels `qwen3_next` only |

## 4. What is still unverified

* **No q-LoRA real GGUF was read.** The `attn_q_a`/`attn_q_b` path is proven on
  the project's own fixtures only. A real DeepSeek-V3 (or V2 236B) artifact is
  the missing evidence; the check needs no code change to read one.
* **The real V2-Lite was not re-read here.** This workspace has no GPU and no
  download: the reconciliation checks the *recorded* header facts and the one
  width the record states (`[2048, 3072]`). The fixture matches those exactly,
  but its FFN widths are toy and it declares 2 of 27 layers.
* **`deepseek_v32` and `deepseek_v4` are not read_verified.** No `deepseek32`
  artifact was in the run, and no GGUF spelling is declared for `deepseek_v4`
  (the `architectures` JSON says so in `spellings: []`).
* **`qwen3_5_moe`, `qwen3_5_moe_text`, `qwen4_exp`, `qwen4_exp_text` are not
  read_verified.** No artifact declaring `qwen35moe` was in the run, and none
  declaring `qwen4_exp` has been seen at all.
* **`deepseek2` is one spelling for two architectures.** A `deepseek2` pass is
  evidence about `deepseek_v2` and `deepseek_v3` because that is the arch string
  both declare; the variant requirement is what stops a V2-Lite (full-rank) pass
  from labelling V3 (q-LoRA). It cannot tell a V2 236B file from a V3 file.
* **A report written before this change carries no `variant`**, so it cannot
  stand as evidence for a layout that has storage forms: it is kept and shown,
  and the architecture stays `declared_unverified` until a report naming the form
  is taken. Re-running `verify-read` on the same artifacts produces one.
* **Nothing about conversion, loading, serving, fit or the B70.** A
  `read_verified` label remains a header check; `full_checkpoint_b70_verified`
  stays `false` for all 62 architectures.

## 5. Files changed

| file | change |
|---|---|
| `registry/read-side.yaml` | MLA `variants` (q-LoRA / full-rank-query), `architecture_by_gguf`, `variants_by_architecture` |
| `jdewitt/layouts.py` | variant selection, `q_full` rule, `q_lora_rank: 0` handling, per-architecture verdicts, `layout:variant` report keys, variant-aware export |
| `jdewitt/layoutfixtures.py` | `full_rank_query` writer, `V2LITE` real geometry, `header_extra`, 4 new fixtures |
| `jdewitt/assets/layouts.json` | regenerated snapshot (`scripts/export_layouts.py`) |
| `jdewitt/cli.py` | `architectures --read-reports` help states the per-architecture rule |
| `tests/test_mla_hybrid_layouts.py` | 9 new tests; three existing ones read the whole table |
| `scripts/mla_hybrid_check.py` | both MLA forms reported; per-architecture check; exact expected claim |
| `scripts/mla_read_reconcile.py` | new: reconciles the recorded real report against fixtures |
| `MLA-HYBRID.md`, `docs/MLA-HYBRID.md` | superseded-in-part note, MLA table, discovery row |

Reproduce: `python scripts/mla_hybrid_check.py` and
`python scripts/mla_read_reconcile.py` (both write only to a temp dir and print
one JSON; neither loads a model, touches a GPU or reads tensor data).
