# REGISTRY6 — six trace-discovered layouts, reconciled 1:1

<!-- digest-audit: commit 3ddfe44 -->

The graph trace found residual writers for six families the name registry did not
know. This batch adds those six layouts to the declarative registry, adds the
read-side declarations that make `verify-read` able to check them, and holds both
to what the trace actually reported. Nothing here edits master, commits, loads a
GPU or downloads a checkpoint.

* Base: master HEAD **098e4db** = `8239a6e` plus the two pushed fixes
  (`b87fa05` presets/capture, `098e4db` verify-read against five real public GGUFs),
  exported with `git archive` into `/home/dario/registry6-ws`; no `.git`, no master
  edits. `REGISTRY6.diff` applies to a pristine 098e4db tree with `patch -p1`.
* Trace evidence: `/home/dario/trace-ws/verification/graph-trace/` and
  `TRACE.md` (33 tests, torch 2.15.0+cpu, transformers 5.24.1).
* Registry count: **68 = 62 + 6**. The frozen 62 rows are byte-identical
  (`sha256 c2775874…`); the added names are exactly
  `cohere, gpt2, gpt_neox, granitemoe, mixtral, olmoe`
  (`jdewitt.layouts.EXTENSION_LAYOUTS`).

## 1. What the trace found, and what the registry now declares

One probe layer per family was traced; the report below is two layers, so every
family is 4 writers: one attention write and one MLP write per layer. The last
column is the live reconciliation **re-run with this registry**
(`verification/registry6/dump_trace.py` → `trace-writers.json`): every family is
4 matched, 0 graph-only, 0 registry-only, 0 kind disagreements.

| family | trace writers (per layer) | registry write patterns | reconciliation |
|---|---|---|---|
| mixtral | `self_attn.o_proj`, `mlp.experts` | `self_attn.o_proj`, `mlp.experts.down_proj` | 4 / 0 / 0 |
| olmoe | `self_attn.o_proj`, `mlp.experts` | `self_attn.o_proj`, `mlp.experts.down_proj` | 4 / 0 / 0 |
| granitemoe | `self_attn.o_proj`, `block_sparse_moe.experts` | `self_attn.o_proj`, `block_sparse_moe.experts.down_proj` | 4 / 0 / 0 |
| gpt2 | `attn.c_proj`, `mlp.c_proj` | `attn.c_proj`, `mlp.c_proj` | 4 / 0 / 0 |
| gpt_neox | `attention.dense`, `mlp.dense_4h_to_h` | `attention.dense`, `mlp.dense_4h_to_h` | 4 / 0 / 0 |
| cohere | `self_attn.o_proj`, `mlp.down_proj` | `self_attn.o_proj`, `mlp.down_proj` | 4 / 0 / 0 |

The owner rule is the trace's, not a new one. In this transformers version
Mixtral/OLMoE/Granite-MoE store their experts as fused parameters on one module
(`gate_up_proj [experts, 2*ff, hidden]`, `down_proj [experts, hidden, ff]`), so
`down_proj` is a **parameter** target whose owning module `…experts` is the
module the trace names as the writer. `graphtrace.declared_writers` resolves a
parameter target to that owner; the test here applies the same rule to the
module tree recorded in the evidence file.

### Per-family typed tables

Source-side (`registry/layouts/<family>.yaml`); every layout restates its whole
four-group table so the file says what it means.

| family | `layers` | write (`attn`, `mlp`) | read (`attn_in`, `mlp_in`) | `expert_dim` |
|---|---|---|---|---|
| mixtral | `model.layers` | `self_attn.o_proj`; `mlp.experts.down_proj` | `self_attn.q_proj/k_proj/v_proj`; `mlp.experts.gate_up_proj` | −2 |
| olmoe | `model.layers` | `self_attn.o_proj`; `mlp.experts.down_proj` | `self_attn.q_proj/k_proj/v_proj`; `mlp.experts.gate_up_proj` | −2 |
| granitemoe | `model.layers` | `self_attn.o_proj`; `block_sparse_moe.experts.down_proj` | `self_attn.q_proj/k_proj/v_proj`; `block_sparse_moe.experts.gate_up_proj` | −2 |
| gpt2 | `transformer.h` | `attn.c_proj`; `mlp.c_proj` | `attn.c_attn`; `mlp.c_fc` | default (−2, no stack) |
| gpt_neox | `gpt_neox.layers` | `attention.dense`; `mlp.dense_4h_to_h` | `attention.query_key_value`; `mlp.dense_h_to_4h` | default (−2, no stack) |
| cohere | `model.layers` | `self_attn.o_proj`; `mlp.down_proj` | `self_attn.q_proj/k_proj/v_proj`; `mlp.gate_proj`, `mlp.up_proj` | default (−2, no stack) |

`expert_dim: -2` is stated explicitly on the three MoE families because the fused
stack is `[experts, out, in]` and the residual-write axis is `-2`, not the last
axis. The three dense families have no stacked expert tensor, so the resolved
default is recorded but nothing declares otherwise.

Artifact-side (`registry/read-side.yaml`); `blk.{layer}.` is elided.

| layout | GGUF arch | reads | writes | required on full blocks |
|---|---|---|---|---|
| mixtral | `llama` | `attn_q`, `attn_k`, `attn_v`, `ffn_gate_exps`, `ffn_up_exps` | `attn_output`, `ffn_down_exps` | `attn_output`, `ffn_down_exps` |
| olmoe | `olmoe` | same as mixtral | same as mixtral | same as mixtral |
| granitemoe | `granitemoe` | same as mixtral | same as mixtral | same as mixtral |
| gpt2 | `gpt2` | `attn_qkv` (rule `qkv_out`), `ffn_up` | `attn_output`, `ffn_down` | `attn_output`, `attn_qkv`, `ffn_down` |
| gpt_neox | `gptneox` | same as gpt2 | same as gpt2 | same as gpt2 |
| cohere | `command-r` | `attn_q`, `attn_k`, `attn_v`, `ffn_gate`, `ffn_up` | `attn_output`, `ffn_down` | `attn_output`, `ffn_down`, `attn_q` |

Two code changes make those declarations checkable without lying:

* `qkv_out` is a new width rule: `hidden + 2 * head_count_kv * head_dim`, with
  `head_dim = attention.key_length` or `hidden / head_count` when the converter
  omitted it. It is **not** hard-coded `3 * hidden`; a grouped-query model states
  its own width, and a headerless file reports the fact missing instead of
  inventing one (pinned by `test_a_headerless_gpt2_fixture_does_not_invent_head_geometry`).
* `_applies` now decides a fused `attn_qkv` row by the layout's declared block
  kinds: on a `['full']` layout it is a dense q/k/v read (GPT-2/GPT-NeoX), on a
  linear+full hybrid it stays the linear-attention row. Before this, the name was
  skipped as "not applicable" on every dense block and `verify-read` would have
  passed without checking it — a vacuous pass.

## 2. Reconciliation, exactly

`tests/test_registry6.py::test_declared_writers_equal_the_traces_writers_one_to_one`
runs per family and asserts, from `trace-writers.json`:

1. the declared patterns, resolved on the recorded module tree, give **exactly**
   the trace's writer set (same count, 4, same names);
2. each declared module's group equals the trace's kind (`attn`↔`attn`,
   `mlp`↔`mlp`);
3. no gate module (`mlp.gate`, `block_sparse_moe.router`) is in the writer set.

The same file checks the frozen table:

* `len(registry) == 62 + 6 == 68`;
* `sorted(set(registry) - legacy) == EXTENSION_LAYOUTS`;
* all 62 legacy rows canonicalise to the frozen JSON, and their digest is
  `c2775874d7b34aed542d80b63a911e6d34a57cfa01102f7b8d901f1fcd94dda5`. (recorded in `tests/fixtures/legacy-layouts.json`)

The live half — the trace itself running against this registry — is in
`trace-writers.json` under each row's `reconciliation`, and is 4/4 with zeros for
all six families. Provenance: `torch 2.15.0+cpu`, `transformers 5.24.1`,
`graphtrace.py` sha256 `bb67a33b…` (the same module hash as the trace workspace's
final `code-equivalence.txt`), registry source this copy's `registry/layouts`.

## 3. Synthetic fixtures (built with the repo's writer)

`jdewitt/layoutfixtures.py` gains `write_trace` / `trace_tensors` /
`build_trace_all`: one GGUF v3 file per family, written by
`jdewitt.ggufio.write_gguf`, with llama.cpp's tensor names and ne order at hidden
64, head_dim 16, 4 heads (MHA), FFN 96, per-expert FFN 32, 4 experts, 2 layers.

| family | arch in header | verify-read | discovery (writeback per layer) | unmapped hidden-wide |
|---|---|---|---|---|
| gpt2 | `gpt2` | ok, 2 read + 2 write | `attn_output`, `ffn_down` | — |
| gpt_neox | `gptneox` | ok, 2 + 2 | `attn_output`, `ffn_down` | — |
| cohere | `command-r` | ok, 5 + 2 | `attn_output`, `ffn_down` | `attn_q/k/v` |
| mixtral | `llama` | ok, 5 + 2 | `attn_output`, `ffn_down_exps` | `attn_q/k/v` |
| olmoe | `olmoe` | ok, 5 + 2 | `attn_output`, `ffn_down_exps` | `attn_q/k/v` |
| granitemoe | `granitemoe` | ok, 5 + 2 | `attn_output`, `ffn_down_exps` | `attn_q/k/v` |

The `unmapped` column is the point of the discovery check: q/k/v produce a
hidden-wide output on an MHA model, so a pure dimension rule would call them
residual writes. Discovery reports them separately (`unmapped_writeback_width`)
and the test asserts exactly that set; a fused `attn_qkv` is never in either list.

Negative controls, per family, all passing in `tests/test_registry6.py`:

* drop `ffn_down` / `ffn_down_exps` → `verify_read` fails naming
  `blk.N.<name>.weight` for every layer, refusal starts with `blk.0.…`;
* write `attn_output` at `(64, 32)` → both layers land in `width_mismatch`;
* headerless gpt2 → `qkv_out` reported as a missing fact (no invented width).

Reports are committed under `verification/registry6/read-reports/<family>.json`
(`verification/registry6/verify_read.py` reproduces them). Passing them is a
header check on a synthetic file.

## 4. Caveats this batch states rather than hides

* **All six are fixture-only.** No real GGUF of any of these families was
  downloaded or read, so none is a checkpoint claim. A future real file is the
  next verification step, and the read-side check is the command to run on it.
* **gpt2 — source-side edit does not run.** `attn.c_proj`/`mlp.c_proj`/
  `mlp.c_fc`/`attn.c_attn` are `Conv1D` weights `[in, out]`; `discover_targets`
  accepts `nn.Linear` only and raises `Unsupported output weight layout`
  (`test_gpt2_conv1d_storage_is_refused_by_the_source_side_adapter`). The
  registration is a name declaration: GGUF discovery and `verify-read` resolve,
  the source writeback edit does not until the adapter accepts Conv1D.
* **gpt2 — tied head and fused qkv.** `lm_head.weight` is `wte.weight`
  (`tie_word_embeddings`), and it is not a residual writer; `attn.c_attn` is one
  projection producing q,k,v, so its output is `3 * hidden` and it is declared on
  `attn_in` only, never as a writer.
* **Mixtral / OLMoE / Granite-MoE — fused expert read is not editable.** The
  `mlp_in`/`attn` registration is honest about the names, but the editor refuses
  an input-side edit on a fused tensor (`Input-side editing needs a dense Linear`,
  pinned by `test_fused_expert_reads_are_refused_not_silently_skipped`). The
  writeback surface resolves and an `Editor` installs 4 targets (2 layers × attn +
  expert down) on all three.
* **Mixtral's GGUF arch is `llama`.** llama.cpp stores Mixtral as the llama
  architecture with `ffn_*_exps` tensors. The read-side check declares `llama`
  and requires the exps names, so a dense llama-arch file refuses by missing name
  rather than passing a narrower shape.
* **gpt_neox is a parallel residual block.** Attention and MLP are both added to
  the same block input; the trace sees two independent writes per layer, which is
  what the two declared write patterns express. The source `full` surface resolves
  (qkv read + `dense_h_to_4h`), unlike gpt2's Conv1D case.

## 5. Files changed

| file | change |
|---|---|
| `registry/layouts/{mixtral,olmoe,granitemoe,cohere,gpt2,gpt-neox}.yaml` | six new family files, full four-group table + notes |
| `registry/read-side.yaml` | six new read-side layouts (`layer_kinds: ['full']`) |
| `jdewitt/layouts.py` | `LEGACY_LAYOUT_COUNT`/`EXTENSION_LAYOUTS`, `qkv_out` rule, dense `attn_qkv` applicability |
| `jdewitt/layoutfixtures.py` | `write_trace`/`trace_tensors`/`build_trace_all`, `TRACE_*` tables |
| `jdewitt/assets/layouts.json` | regenerated (`scripts/export_layouts.py`), 68 layouts + 6 read-side bodies |
| `tests/test_registry6.py` | 43 tests: count/digest, 1:1 trace, fixtures, negatives |
| `tests/test_registry6_targets.py` | 16 torch tests: real classes, Editor install, refusals |
| `tests/test_layout_registry.py`, `tests/test_mla_hybrid_layouts.py`, `tests/test_recipes.py` | counts 62 → 62+6, legacy subset digest kept |
| `scripts/recipe_check.py` | fidelity on the 62 + a `registry_extensions` check |
| `scripts/mla_hybrid_check.py` | the baseline/discovery checks no longer assume the six are absent |
| `verification/registry6/` | `dump_trace.py`, `verify_read.py`, `trace-writers.json`, `read-reports/`, `check-output.txt` |

## 6. Reproduce

```
cd /home/dario/registry6-ws
ruff check jdewitt tests scripts verification/registry6
PYTHONPATH=. python3 -m pytest tests/test_registry6.py -q -n 0            # 43 passed
PYTHONPATH=. /home/dario/trace-venv/bin/python -m pytest \
    tests/test_registry6_targets.py -q -n 0                             # 16 passed
PYTHONPATH=. python3 scripts/recipe_check.py                            # 16/16 ok
PYTHONPATH=. python3 scripts/mla_hybrid_check.py                        # ok
PYTHONPATH=. python3 verification/registry6/verify_read.py              # 6/6 ok
```

Whole suite, same CPU venv, base tree vs this batch: both **52 failed, 15 errors**
(missing optional deps / pre-existing), passing **1548 → 1607** (+59 = the 43 + 16
new tests), and the failing node ids are identical (`comm` empty both ways).

The trace evidence is regenerated by copying the trace's `graphtrace.py` into the
checkout for one run (the script refuses unless the sha matches the trace
workspace) — see the docstring of `verification/registry6/dump_trace.py`. It is
not part of the diff.
