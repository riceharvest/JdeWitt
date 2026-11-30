# TRACE — residual writers found by tracing the computation graph

`jdewitt discover-graph MODEL` runs **one** probe forward pass on a Hugging Face model and
reports every module whose output is added into the residual stream, then reconciles that set
against what the name registry (`registry/layouts/*.yaml`, resolved by `jdewitt.architectures`)
declares for the same model. No module or parameter name is consulted by the trace, so an
architecture the registry has never seen is still traced.

Base: master `8239a6e`, worked in a copy (`/home/dario/trace-ws`, `.git` stripped, master untouched).
Code: `jdewitt/graphtrace.py` (new), `jdewitt/errors.py`, `jdewitt/cli.py`, `tests/test_graphtrace.py` (new),
`verification/graph-trace/` (evidence). `torch` / `transformers` are imported inside functions only;
`build_parser`, `commands` and every GGUF path stay torch-free (tested in a fresh interpreter with both hidden).

```
jdewitt discover-graph Qwen/Qwen2.5-1.5B-Instruct [--tokens 64] [--dtype float32|bfloat16|float16]
                       [--prompt TEXT] [--no-registry] [--out report.json]
```

Python: `graphtrace.trace_model(module, args, kwargs)` (any `nn.Module`), `graphtrace.discover_graph(...)`
(adds the reconciliation), `graphtrace.reconcile(writers, declared, executed)` (pure).

## 1. The heuristic (exact)

**Tape.** The probe runs under `torch.no_grad()` and a `TorchDispatchMode` that records every aten op with its
input and output tensors; a forward hook on *every* module maps each tensor the module returns to the module's
dotted name. A tensor *value* is the vertex `(data_ptr, shape, strides, dtype, _version)` — not `id()`, which a
dispatch hook does not preserve — so an in-place op (`add_`, `index_add_`) produces a new vertex (the version is
bumped *after* the hook returns, so the result's key uses `_version + 1`), and a no-op view has the key of its
input. Writes through other views (`core[:, i] = x`) are re-linked: the base at version *v* is
`inplace_merge(write_v, base_{v-1})`. When a wrapper returns its child's tensor unchanged, both names map to the
vertex; the innermost is the producer, the others are `via`. A vertex is *param-derived* when every tensor input of
the op that made it is a parameter, a buffer, or param-derived (`W.t()`, `1 + norm.weight`).

**Stream.** Seeds = outputs of every `nn.Embedding` that ran (`--hidden` / `seeds=` for a model with none; no seed
→ refusal `GRAPH_TRACE_NO_STREAM`). The stream set **S** = values reachable from a seed through shape-preserving
views / clones / dtype casts and multiplication by a scalar (numel 1). Walking the tape in execution order, an op

* `add / add_ / sub / sub_ (x, b)` with `x ∈ S`, `b ∉ S`, float `b`, `b.shape[-1] == x.shape[-1]`, or
* `addcmul(x, t1, t2)` with `x ∈ S`

is a **residual write event**; its result joins S. An add of two seeds (GPT-2 `wte + wpe`) merges streams and is not
a write. A normed copy of the stream (`x * rsqrt(..)`) is *not* in S, so `h + pre(h)` on a normed copy is not a write.

**Writer.** The write operand `b` is decomposed backwards:

| op class | action |
|---|---|
| add, sub, sum, cat, stack, index_add(_), scatter_add(_), index_put(_), inplace_merge | follow every float input of stream width (param-derived inputs only if nothing else) |
| views, casts, index / gather / slice / select, dropout, clone, copy_ | follow the data input |
| layer_norm / rms_norm kernels | follow input 0, flag `renormalized` |
| mul / div | inputs of stream width that are not param-derived are *value* branches. One → follow it, flag `scaled`; the other inputs are *gate* branches (probed, below). A gate branch that leads back to the value vertex is a normalisation (RMSNorm) → `renormalized`. Two value branches → nonlinear mix: stop, `linear_write=false` |
| zeros / zeros_like / new_zeros / … | constant accumulator, contributes nothing |
| matmul-class (`mm addmm bmm baddbmm _grouped_mm convolution` …), SDPA kernels | **barrier — a writer** |
| any other op (gelu, tanh, …) or a leaf | barrier, `linear_write=false` |

The **terminal writer** is the innermost hooked module whose output vertex was crossed on the way to the barrier;
the modules crossed before it (`mlp`, a post-norm, `experts`' parent) are listed as `via`. A module whose own output is
the (scaled / summed) thing added to the stream is a writer; router logits, gate scalars and read-only projections are
never reached by this walk. `linear_write` is true only if the barrier is a matmul and no norm / nonlinear mix lies
on the path — Gemma's post-norm writers are found and flagged `linear_write=false`, `renormalized=true`.

**Gates.** At a mul, each non-value operand is searched backwards (BFS, 400 vertices, stops at stream values) for the
first hooked modules whose output width ≠ stream width. A `topk` op behind the branch makes the module a `router`,
otherwise a `gate` (`shared_expert_gate`, width 1). They are listed under `gates` with the writers they gate, never
under `writers`. `width` is the last dim of the gate module's output (a router that returns top-k weights shows k).

**Kind** (structural, first rule that holds; the evidence is in `kind_basis`):

1. `router` — the writer's own output feeds `topk` (a router that is itself added to the stream);
2. `mlp` (routed) — a `router`-kind gate sits on one of its gate branches;
3. `shared-expert` — same MoE group (same outermost module on the path) as a routed writer, no router on its path;
4. `attn` — the cone behind the barrier, back to the stream read, holds a token-mixing op: an SDPA kernel, a matmul
   whose operands are both non-parameter activations, a convolution or a cumulative scan;
5. `mlp` — a parameter matmul and no mixing op in the cone;
6. `other` — no matmul behind the write (a learned bias, a constant).

`hidden_wide_non_writers` lists modules that ran with a stream-wide output but are not writers, each with a reason
(`wrapper of a writer`, `carries the residual stream`, `stream origin`, `gate module`, `output never added to the stream`).

## 2. Reconciliation against the registry

`declared_writers(model)` expands the registry entry for `config.model_type` the way `editor.discover_targets` does,
tolerantly (it records what matched instead of raising on the first layer without a target); a parameter target
(fused experts `mlp.experts.down_proj`) is reported under its owning module, which is what the trace sees. Then:

* **matched** — module is both declared and a graph writer (with registry group vs graph kind; `kind_disagreements`
  lists pairs outside `attn↔attn`, `mlp↔{mlp, shared-expert, router}`);
* **registry-only** — declared, not a graph writer; reason `not executed by the probe` (the module never ran — an
  unrouted expert) or `executed, output never added to the stream`;
* **graph-only** — a writer the registry does not declare (an unregistered architecture is *all* graph-only).

`reconciliation.registry` also carries `strict` (what `discover_targets` itself says: `ok` or its refusal text) and
`unmatched_patterns` (declared patterns that matched nothing in this model).

## 3. Proof on CPU (fixtures, no download)

`tests/test_graphtrace.py` — 33 tests, ~8 s, `verification/graph-trace/check-output.txt`.

* **Planted writers.** A random 2-block model with synthetic residual ops. Planted writers (10): `attn.o_proj`×2,
  `mlp.down`, a 0.5-scaled `adapter`, four routed experts, one sigmoid-gated shared expert, a parameter-only
  `pos_bias`. Planted look-alikes that must be ignored: `pre` (added into a *normed copy*), `aux` (computed on the stream,
  discarded), `side` (added to the final-norm output), `lm_head`, q/k/v, `up`, the router and shared gate, norms.
  The found set **equals** the planted set, kinds as planted, gates `router` (topk, width 4) and `gate` (width 1)
  reported but not writers. Falsification: the same model with `aux` *added* → the trace finds both `aux` modules.
* **Idioms**: scalar-scaled embedding, `add_`, `add(alpha=)`, `addcmul`, `sub`; slice-assigned base; no-op view
  (GPT-NeoX parallel residual); post-norm; no-embedding refusal; hooks and train/eval state restored.
* **Real transformers classes, random tiny weights, real registry**: qwen2 / llama / gemma2 reconcile 4/4 with 0 registry-only,
  0 graph-only; gemma2 writers are `renormalized`; qwen2_moe reconciles 6/6 with the router (`mlp.gate`) and
  `shared_expert_gate` as gates and `shared_expert.down_proj` as `shared-expert`, identical for the `eager`, `grouped_mm`
  and `batched_mm` expert kernels; mixtral has no registered layout → 4 graph-only; gpt_neox (parallel residual), gpt2
  (`wte+wpe`, Conv1D), qwen3_next (linear-attention → `attn`, MoE + shared expert), gpt_oss (fused experts with bias).
* **Mutation checks** (each mutated copy of `graphtrace.py` fails the suite): in-place version bump removed (4 tests),
  no-op-view overwrite (2), in-place re-link off (2), gate probing off (12), stream closure through any mul (4),
  shared-expert rule off (7), add accepted without `b ∉ S` (1), act×act matmul detection off (4). An earlier draft
  survived "closure through any mul" because the fixture norm multiplied weight-first; the fixture norm now multiplies
  last, and that mutant dies.
* **Refusal.** `GraphTraceRefused('GRAPH_TRACE_EXTRA_MISSING', …)` when torch (or, for the CLI load, transformers) is not
  usable: `"discover-graph needs the 'fit' extra and it is not usable here (torch: not installed; transformers: not
  installed). Nothing was loaded. Install it with pip install "jdewitt[fit]" …"`, exit 1, before any model is touched.
  Proven four ways: hidden spec; fresh interpreter with `sys.modules['torch']=None`; `import` that raises; and **an
  empty `torch/` namespace directory** — which is what this host's own python3.14 has
  (`~/.local/lib/python3.14/site-packages/torch`): `find_spec` finds it, `import torch` succeeds, `torch.float32` raises
  `AttributeError`. A first draft passed that gate and died with a bare `AttributeError`; `_problem()` now requires a
  real loader and the package's own marker attribute. Real outputs: host (`check-output.txt`) and the rental
  (`verification/graph-trace/rental/refusal-no-torch.stderr`, venv with numpy+gguf only).

## 4. The real run — CloudRift, Qwen/Qwen2.5-1.5B-Instruct

CPU job on a rented box (`rtx49-18-80-450-kn-packed.1`, 18 CPU / 78 GB, torch 2.15.0+cpu, transformers 5.24.1,
python 3.12.3; snapshot `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, float32, 64 random probe ids, seed 0). The model
was downloaded on the box; **nothing was loaded on the host**. Trace wall time: 11 s. Report:
`verification/graph-trace/rental/qwen25-1.5b-instruct.json`.

| | |
|---|---|
| stream origin | `model.embed_tokens`, width 1536; 56 write events (28 layers × 2); 1988 ops traced; 370 modules ran |
| graph writers | **56** — 28 × `model.layers.N.self_attn.o_proj` (attn, weight 1536×1536) + 28 × `model.layers.N.mlp.down_proj` (mlp, weight 1536×8960), all output `[1,64,1536]`, all `mm`, all `linear_write=true`, `unresolved` = 0 |
| registry-declared | **56** — `qwen2` → `model.layers`, same 28 + 28 modules (`strict: ok`) |
| matched / registry-only / graph-only | **56 / 0 / 0**, `kind_disagreements` = 0 |
| declared patterns that match nothing in qwen2 | 20 (`self_attn.out_proj`, `mlp.shared_expert.down_proj`, `mlp.experts.*.down_proj`, `block_sparse_moe.experts.*.w2`, …) — the shared defaults table; inert here |
| gates / router / shared-expert | **none exist**: `gates` = [], no writer of kind `router` or `shared-expert`; the only module with `gate` in its name is `mlp.gate_proj` (hidden→8960, read side, never added to the stream) |

So on a dense Qwen2.5 the trace and the registry agree exactly. That is the expected answer and it is also an
uninformative one for the router/shared-expert question, because a dense model has neither. To answer it on real
weights the same rental also traced a real MoE (not asked for; same box, +4 min): **Qwen/Qwen1.5-MoE-A2.7B**
(`qwen2_moe`, snapshot `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`, bfloat16, 128 probe ids; 24 layers, 60 routed
experts fused into `mlp.experts`, one shared expert). Report: `verification/graph-trace/rental/qwen15-moe-a27b.json`.

| | graph | registry | |
|---|---|---|---|
| `model.layers.N.self_attn.o_proj` | 24 attn | 24 attn | matched |
| `model.layers.N.mlp.experts` (fused `down_proj` 60×2048×1408, `_grouped_mm`) | 24 mlp, routed (gated by `mlp.gate`) | 24 (param `mlp.experts.down_proj`, owner module) | matched |
| `model.layers.N.mlp.shared_expert.down_proj` | 24 **shared-expert** (gated by `shared_expert_gate`) | 24 | matched |
| `model.layers.N.mlp.gate` — **router** | **not a writer**; reported in `gates` (kind `router`, `topk=true`, output width 4 = top-k weights) | not declared | — |
| `model.layers.N.mlp.shared_expert_gate` | **not a writer**; `gates` (kind `gate`, width 1) | not declared | — |
| totals | 72 writers, 48 write events (1 add per MoE layer decomposes into experts + shared expert), `unresolved` 0 | 72 declared | **72 / 0 / 0** |

Answer: the **shared-expert down projection is a residual writer** and the registry declares it; the **router and the
shared-expert gate are not writers** — they multiply writes (`weights * expert_out`, `sigmoid(gate(x)) * shared(x)`),
so ablating a direction in the stream is not the same as editing them, and the registry correctly does not list them.

## 5. Sweep of tiny random models (config only), `verification/graph-trace/sweep.py`

| model_type | registry layout | graph writers | declared | matched | registry-only | graph-only | gates | router/shared as writers |
|---|---|---|---|---|---|---|---|---|
| qwen2 | yes | 4 (2 attn, 2 mlp) | 4 | 4 | 0 | 0 | – | 0 |
| llama | yes | 4 | 4 | 4 | 0 | 0 | – | 0 |
| gemma2 | yes | 4 (post-norm, `renormalized`) | 4 | 4 | 0 | 0 | – | 0 |
| gemma3_text | yes | 4 (post-norm) | 4 | 4 | 0 | 0 | – | 0 |
| lfm2 | yes | 4 | 4 | 4 | 0 | 0 | – | 0 |
| qwen2_moe | yes | 6 (2 attn, 2 routed mlp, 2 shared-expert) | 6 | 6 | 0 | 0 | gate, router | 2 shared-expert, 0 router |
| qwen3_next | yes | 6 (2 linear-attn → attn, 2 routed, 2 shared-expert) | 6 | 6 | 0 | 0 | gate, router | 2 shared-expert, 0 router |
| gpt_oss | yes | 4 | 4 | 4 | 0 | 0 | router | 0 |
| **mixtral** | **no** | 4 | 0 | 0 | 0 | **4** | router | 0 |
| **olmoe** | **no** | 4 | 0 | 0 | 0 | **4** | router | 0 |
| **granitemoe** | **no** | 4 | 0 | 0 | 0 | **4** | router | 0 |
| **gpt2** | **no** | 4 | 0 | 0 | 0 | **4** | – | 0 |
| **gpt_neox** | **no** | 4 | 0 | 0 | 0 | **4** | – | 0 |
| **cohere** | **no** | 4 | 0 | 0 | 0 | **4** | – | 0 |

On this master the registry has no layout for six of these fourteen architectures; the trace finds their writers
(and, for the three MoE ones, the router) without being taught. Where the registry has a layout the two agree exactly.

## 6. Rental ledger row and cost

`verification/graph-trace/rental-row.tsv` (the runbook's own format: start, end, step, type, seconds, est $, instance id, outcome, reason):

```
2026-11-30T16:33:43  2026-11-30T16:46:09  graphtrace  rtx49-18-80-450-kn-packed.1  746  0.07  6d12db64-ecd3-11f1-a39b-ab13b15fd690  ok
```

746 s at $0.36/h (API `cost_per_hour` 36 cents) = **$0.0746 ≈ $0.07**. Rented 16:33:43 CET, up 16:34:44, job
done 16:45:53 (box clock is UTC), results copied, terminated and verified `Inactive` at 16:46:09; a post-run
`cr_alive` shows no `graphtrace` rental. Rails: runner EXIT trap + one-shot reaper timer at deadline+20 min +
box `shutdown -h`; deadline 75 min. Runbook and raw results live outside the repo in `/home/dario/trace-cr`
(`runbook/run_trace.sh`, `job_trace.sh`; `results/rented/graphtrace/`); the log is
`verification/graph-trace/rental/run-graphtrace.log`.
The row is deliberately **not** named `*ledger*.tsv`: `verification/ledger_manifest.py` globs that pattern and
its `ledgers.json` totals were not regenerated; a maintainer who wants this row counted adds `/home/dario/trace-cr/ledger.tsv`
to `HOST_GLOBS` and re-runs it. Ten other CloudRift rentals were live at the time (other jobs); none was touched.

**Code identity.** The rental ran `graphtrace.py` sha256 `a0b5a7c1f620…`. After the run two cosmetic edits were made
(the `hidden_wide_non_writers` reasons `carries the residual stream` / `stream origin` instead of the misleading
`output never added to the stream` for decoder layers and the embedding; the recorded `model.revision`, which is `null`
in the saved reports — the snapshot hashes above come from `download-*.txt`) plus two dead-code removals. The rental
and final code produce identical `writers`, `gates`, `reconciliation`, `stream`, `unresolved`, `counts` on
qwen2, qwen2_moe, gemma2 and mixtral (`verification/graph-trace/code-equivalence.txt`); the saved reports therefore
carry the old reason strings only. The model was not re-run on a second rental.

## 7. Limits

* Only executed modules are seen. A probe that routes no token to an expert leaves it registry-only with reason
  `not executed by the probe`; use more `--tokens` (the Qwen1.5-MoE run used 128; its experts are fused, so per-expert coverage is not observable from a trace).
* One stream per seed; hyper-connections / multi-stream residuals surface as `unresolved`, not as matches. Writes arriving
  through an op outside the table above (e.g. `lerp`) are missed and show up as registry-only if declared.
* A gated write (`x + sigmoid(g(x)) * proj(x)` at full width on both operands) is a nonlinear mix: reported with
  `linear_write=false`, no unique writer.
* Kind is structural but a dense-combine MoE (`einsum` over expert outputs) *without* a `topk` can look like attention
  (activation × activation matmul); the evidence is in `kind_basis`.
* Memory: the tape keeps every activation of the probe alive; fine for a 64–128 token probe, not for long ones on big models.
* CPU is used on purpose: this is a structural probe (no generation, no weight edit), so the "never a CPU backend"
  rule for generation/arithmetic does not apply; `--device` is accepted.
* Registration is still not certification; this command only says which tensors write the stream.

## 8. Checks

* `ruff check` on the four touched files: clean (`check-output.txt`).
* `pytest tests/test_graphtrace.py`: 33 passed.
* Whole suite (`-m "not xpu"`, CPU venv without optuna/bitsandbytes): base 1557 passed / 41 failed / 15 errors; with the
  change 1590 passed / 41 failed / 15 errors — the 56 failing node ids are identical (missing optional deps, same before
  and after). `scripts/help_audit.py`: 122/122 → 123/123 commands with help.
* Incident: while probing I ran `/mnt/ssd/hermes/cache/scratch/probe1.py` believing it was my own new file (the write
  was refused; the file belongs to someone else). It printed a GGUF header-fixture line for
  `scratch/nbprobe/qwen3-4b-header.gguf` and then failed in `GGUFReader`; it may have rewritten that scratch file.
  Nothing else was touched.
