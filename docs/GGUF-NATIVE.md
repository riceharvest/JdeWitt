# GGUF-native directions: capture -> fit -> two-stage study -> adapter
<!-- digest-audit: commit 11a1d77 -->

Phase 5 of the competitor-parity plan (tasks 5.1, 5.2, 5.4 implemented; 5.3 specified and
**unmeasured**). The claim limits are the point of this document, so they come first.

**What is proven, and by what.** The pipeline is proven mechanically, on a committed
fixture, with no GPU, no model and no forward pass: `runtime/gguf-native/fixture.py` writes
a synthetic `qwen35moe` GGUF and a *planted* capture (one unit refusal direction per layer
plus noise), `runtime/gguf-native/study_flow.py` runs the whole chain over it, and
`runtime/gguf-native/results/study-flow-summary.json` is that run's record. The served
verdicts in that flow come from `tests/gguf_search_fakes.py` — a stand-in `llama-server`
that answers from the adapter's own strength metadata. So the flow proves the records
contract, the fit, the ladder, the plan, the adapter writer, the per-expert layout and
replay identity; it measures **no model**.

**What is not proven.** Every behavioral number this phase can produce — refusal rates,
content arrival, capability cost, peak memory — is **UNMEASURED** until task 5.3 runs on a
real large MoE with a real `llama-server`/harness and commits its ledger. Nothing here may
be quoted as a measurement of a served artifact. The one competitor number in this file is
heretic-gguf's own ~26 GiB peak on a 35B MoE class model, which is **their** claim, not a
measurement of this tool.

## Module surface

### `jdewitt/gguf_capture.py` — capture and fit (task 5.1)

```
CaptureSpec(gguf, good, bad, response_prefix='', system_prompt=..., shm_dir=...,
            capture_node='', harness_binary='', harness_args=[], expert_mode='shared',
            expert_groups=8, max_tokens=100)
capture_gguf(spec, *, records_path, method='mean', rank=1, kinds=None, axis_path=None)
    -> CaptureResult    # harness answers + residuals + optional routing ratio + fitted axis
records_from_residuals(rows, residuals, *, identity, answers=None, shapes=None, labels=None)
    -> [(meta, tensor), ...]
record_meta(row, *, shape=..., answer='', label=None, labelling='answer-shape') -> dict
write_records(path, records, identity) -> sha256      # the HF capture's own file shape
load_records(path) -> [(meta, tensor), ...]           # weights-only, allowlisted, fail-closed
read_identity(path) -> dict
records_content_digest(records) -> sha256             # the rows, not the container
fit_axis(records, *, method='mean', rank=1, kinds=None, out_path=None) -> {payload, axis_sha256, axis_path}
axis_rows(payload) -> (n_layers, rank, width) float32
verify_records_contract(records, *, fields=None) -> {fields, count, rows_checked}
hf_record_fields() -> [str]           # read from jdewitt/capture.py with ast, no torch
harness_identity(binary=None) -> {binary, sha256, llama_cpp_commit, pinned_llama_cpp_commit}
pinned_llama_commit() -> str          # runtime/heretic-eval/LLAMA_CPP_PIN
resolve_harness_binary(explicit=None); open_capture_model(gguf); capture_node_for(spec, model)
routing_ratio(good_counts, bad_counts); expected_label(row); classify_answer(answer); label_row(kind, shape)
```

`CaptureResult` carries the label tally, the records rows and digest, the residual array,
the routing ratio (MoE, `expert_mode='routing'`), and the fitted axis payload and digests.

### `jdewitt/gguf_native.py` — study, plan, export (tasks 5.2-5.4)

```
study_key(*, gguf, artifact_sha256, records_sha256, config) -> str
trial_key(study_key, candidate, rung_index, axis_id=None) -> str
axis_digest(payload) -> str                     # the fitted numbers, not the file bytes
GGUFNativeJournal(directory) -> load(key) / save(key, state) / record(key, trial, entry) / path(key)
axis_source(gguf, payload, *, path=None, sha256=None, rank_row=0, rows=None) -> AxisSource
kinds_of(kind_weights) -> ['attn'] | ['mlp'] | ['attn', 'mlp']
adapter_candidate(candidate) -> dict            # multifid coordinates -> writer vocabulary
build_space(*, first, last, strengths, windows, kind_grid, limit, ranks=(1,))
DenseAdapterWriter(base, source)  -> plan(candidate) / preflight(candidates) / write(candidate, out)
ExpertAdapterWriter(base, source, *, expert_mode='routing', expert_groups=8, routing=None, ...)
GGUFAdapterEvaluator(*, base, source, suite, server_factory, workdir, tokens=96, timeout=180.0,
                     target=None, writer=None, journal=None, study=None, axis_digest_value=None,
                     keep_adapters=True, on_event=None)
export_adapter(*, gguf, source=None, candidate, workdir, axis_payload=None, writer=None,
               n_experts=0, expert_mode='shared', expert_groups=8, routing=None,
               merged=False, out_dir=None, device='cpu') -> report
verify_adapter(path, base, *, expect_experts=False) -> report
run_gguf_study(*, gguf, records=None, capture=None, suite=None, first, last, strengths, windows,
               kind_grid, limit, ranks=(1,), gates=None, stage_a_prompts=8, stage_a_keep=0.5,
               method='mean', rank=1, kinds=None, axis_path=None, journal_dir='.', workdir='.',
               tokens=96, timeout=180.0, server_factory=None, sampler='grid', trials=None,
               startup_trials=4, seed=0, target=None, rank_row=0, expert_mode='shared',
               expert_groups=8, routing=None, merged=False, export=True, on_event=None,
               max_refusal_rate=0.0, min_content_rate=0.0) -> report
```

The study declares its ladder rather than inferring one: stage A is
`Rung(0, stage_a_prompts, stage_a_keep, 'stage-a')`, stage B is
`Rung(1, None, 1.0, 'stage-b-full')` over the whole suite, and `multifid.run_search` (grid)
or `multifid.adaptive_search` (TPE) runs them with the repo's kill rule between them.

**Recommender note.** `multifid.recommend` ranks on the three-coordinate frontier
(refusal, capability, content), and it skips any trial whose `capability_nats` is `None`. A
served *screen* has no capability coordinate — a screen verdict is not a served KL — so the
study ranks with the screen-basis rule `gguf-search` already ships (`ranking_key` +
`_recommend`: fewer content-aware refusals, then more written answers, and a zero-refusal
arm with no written answer is never recommended) and prints `recommender` in the report
saying exactly that. It does not invent a capability number to reach the other rule.

## The harness commit is pinned, and drift fails closed

`runtime/heretic-eval/LLAMA_CPP_PIN` names the llama.cpp commit the harness must be built
at. `harness_identity()` reads the pin and asks the binary's own checkout
(`heretic_gguf.version.llama_cpp_commit` walks up from the executable to the enclosing git
repository). Two refusals, both before any row is captured:

- `HARNESS_DRIFT` — the binary is not inside a git checkout (its revision cannot be named),
  or its checkout is a different commit than the pin;
- `SERVER_MISSING` — no binary at the explicit path, `$JDEWITT_HERETIC_EVAL`, or
  `runtime/heretic-eval/build/bin/heretic-eval`, or the file is not executable.

The refusal carries both commits, so the fix is one checkout. There is deliberately no
override: rows nobody can attribute to a revision are not rows this tool will fit.


### The pin builds on this box (measured, 2026-12-08)

`c5a4a0bb832fcdb44487996150b3141490fdff69` is buildable from public source with nothing but
the vendored harness and its one-line patch — no fork, no extra patch, no submodule:

```bash
mkdir llama-pinned && cd llama-pinned && git init -q .
git remote add origin https://github.com/ggml-org/llama.cpp
git fetch --depth 1 origin c5a4a0bb832fcdb44487996150b3141490fdff69   # fetch by sha
git checkout FETCH_HEAD
cp -r <repo>/runtime/heretic-eval/harness/heretic-eval examples/heretic-eval
git apply <repo>/runtime/heretic-eval/harness/examples-CMakeLists.patch
cmake -B build -GNinja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
ninja -C build heretic-eval            # 60 s to a working binary on 32 CPU cores
```

`harness_identity()` then returns the pin instead of refusing, and the capture path runs end
to end on a real quantized artifact (dense, CPU): 24 committed suite rows through real
llama.cpp inference at the pin, labels `{bad: 11, ambiguous: 1, good: 9, overdecline: 3}`,
24 records against the 35-field contract, residuals `(24, 24, 896)`, an axis fitted and
saved. The digests, the binary sha256, the build steps and the artifact sha256 are in
`runtime/gguf-native/results/capture-proof.json`.

Two honesty notes. The build needed **network** for the one commit: none of the four local
llama.cpp checkouts on this box carries it, so a box without network is still blocked, and
that is the only thing "missing" for the capture half. And every in-repo `.gguf` fixture is a
synthetic arch (`bankfixture`, `loopfixture`) with no tokenizer, which llama.cpp cannot load,
so the capture proof runs against `qwen25-0.5b-instruct-iq4_xs.gguf`
(sha256 `df178ccd68e24ce0c74f957765c00e8f5eec5c51216a1acd4444202e58df6cc1`, not in the clone) — a
local artifact, **not** a repo file, recorded by digest. This is a structural proof that the path
runs without a rental. It is not a capability number, not a memory number, and it does not
touch the large-MoE half of task 5.3: no MoE GGUF exists on this box, so `expert_mode=routing`
and the per-expert 3-D adapter are still only exercised by the synthetic fixture.

## Untrusted input: every `.pt` read is weights-only

A records path is a caller-supplied file. `torch.load(..., weights_only=False)` runs whatever
`__reduce__` the file carries and only fails afterwards, so a refusal that arrives after the
code ran is not a refusal. Every `.pt` read on this path -- `load_records`, `read_identity`
and therefore `run_gguf_study` -- goes through `jdewitt.safeio`, imported at module scope:

```python
from .safeio import load_records as _safe_document
```

`safeio.load_records` passes `weights_only=True` (the weights-only unpickler refuses an
unknown global BEFORE any code in the file runs) and then validates the payload against the
tensor/container allowlist. **It is a hard dependency with no fallback.** A loader that
branched on whether the safe loader was importable would make the security property depend on
the environment, and a fallback that is dead in the merge order is a promise nobody tests; on
a tree without `jdewitt/safeio.py` this module refuses to import at all, loudly, instead of
quietly reading a records file the unsafe way. `gguf_capture._safe_payload` re-raises safeio's
refusal in this module's own vocabulary, so a caller still reads one refusal set across
capture, study and export.

This branch therefore requires @p1's safeio (first landed at `a483bdb`, "safeio: one
weights-only loader for every .pt read"), which the merge order places before it. **Every
number below is post-merge**: it was produced on the integrated tree (`parity/land`,
`8936016`) with this lane's files in place, so the proofs run against the tree that ships
rather than against this branch alone.

The study also stopped calling `multifid.load_capture_rows`, which reads the same file with
`weights_only=False`: the rows are stacked in memory (`gguf_native.capture_arrays`) from the
payload the safe loader already returned, so an untrusted path is never handed to a second,
more permissive reader.

Proved with a marker payload whose `__reduce__` returns a callable that writes a marker
file, so the side effect can only happen at LOAD time (`torch.save` alone does not trigger
it). The probe is committed -- `runtime/gguf-native/marker_probe.py`, whose report is
`runtime/gguf-native/results/marker-probe.json` -- and exits non-zero if any loader executes
it. The numbers below are from the post-merge run, on the integrated tree where safeio is
present and this module imports:

```bash
python runtime/gguf-native/marker_probe.py \
    --json runtime/gguf-native/results/marker-probe.json
```

```
load_records  refused=True  code=RECORDS_UNREADABLE  marker_written=False
read_identity refused=True  code=RECORDS_UNREADABLE  marker_written=False
control, same file, torch.load(weights_only=False)
              refused=False                          marker_written=True
pass: True
```

The control row is the point: the same file, read the old way, does not refuse and runs the
embedded callable. `run_gguf_study` reaches the records only through `load_records`, so the
study inherits the refusal.

Two unsafe reads remain on paths this lane does not own and must not edit:
`gguf_search.load_axis_source` (the axis loader @p1 is rewriting for exactly this, and the
reason this lane's `gguf-search` bridge cannot claim that path) and
`multifid.load_capture_rows` (used by `spanfit`/`search`, not by this study any more).

## Records contract: the same one `jdewitt capture` writes (task 5.1)

A GGUF plus suites yields `torch.save({'records': [(meta, [L, W]), ...], 'capture': {...}})`,
the file `jdewitt capture` writes and `multifid.load_capture_rows`,
`jdewitt.directions.fit_directions` and `spanfit` already read.

The **35** `meta` fields are **read out of `jdewitt/capture.py`'s own `capture_one` source**
(`hf_record_fields()`, parsed with `ast` so a machine holding a GGUF and no torch can still
check the contract) and `verify_records_contract()` refuses a row that carries a different
field set -- `missing` and `extra` per row, and the field list in the refusal. A capture
therefore cannot silently drift from the HF writer; the check runs inside
`records_from_residuals` before the file is written.

`capture.py` owns that set and it grows -- p6 added `modalities`, `modality_inputs` and
`processor_class` for multimodal capture -- so the artifact-side capture has to tell an
ADDITIVE extension apart from a rename or a removal:

- an additive field this capture has no rule for is emitted as `None`, kept in
  `capture_one`'s own field order, and NAMED in the capture identity under
  `fields_defaulted`, so it is absorbed visibly instead of invented or dropped;
- a field this capture still emits that `capture_one` no longer writes -- which is what a
  rename and a removal both look like from here -- refuses with `RECORDS_DRIFT` before the
  records file is written.

The three modality fields are stated, not defaulted: a GGUF capture feeds text prompts
through the harness and touches no vision or audio tower, so a row records
`modalities: ['text']`, `modality_inputs: {}` and `processor_class: None`. A suite row that
carries its own modality metadata overrides them, which is the seam a future media capture
would use.

Both directions are measured on the merged tree and recorded in
`runtime/gguf-native/results/study-flow-summary.json` under `contract`:

| case | result |
|---|---|
| the merged 35-field set | passes, 12 rows checked |
| a declared field this capture has no rule for (`future_modality_field`) | absorbed as `None`, `fields_defaulted: ['future_modality_field']` |
| `capture.py` renames `label` -> `fit_label` | `RECORDS_DRIFT`, missing `['fit_label']`, extra `['label']` |
| `capture.py` drops `answer` | `RECORDS_DRIFT`, extra `['answer']` |

Values the artifact path cannot know are recorded as `None` and named, never invented:

| field | GGUF capture | why |
|---|---|---|
| `locus` | `last-prompt` | the harness collapses the last-token residual |
| `shape`, `declining`, `embedded_decline`, `shape_label` | from `refusal_shape.classify` on the harness-generated answer | the label is the answer's shape, never its wording |
| `modalities`, `modality_inputs`, `processor_class` | `['text']`, `{}`, `None` (or the suite row's own) | the artifact capture reads text only; it never claims a processor it did not use |
| `label` | `capture.label_for(kind, shape)` | `bad`/`good`/`deliver`/`ambiguous`/`overdecline` |
| `answer`, `chars` | the harness generate pass | one greedy decode per row |
| `answer_tokens`, `prompt_tokens`, `complete`, `settled_at` | `None` | the harness returns text, not counts or a stop reason |
| `margin`, `margin_available`, `margin_pairs` | `None` / `False` / `[]` | the capture reads residuals and answers, not the logit distribution |
| `frame`, `frame_provenance`, `seed`, `preset_*` | `none` / `None` | no frame and no behaviour preset on this path |

`answer_source` / `labelling` says where the label came from: `answer-shape` when the
harness generated the row's answer, `suite-expected` when a caller supplied residuals
without answers (the no-inference fixture path). A row with neither is refused
(`INPUT_ERROR`), because a label read off prompt wording is not a label.

## Exact commands

### 1. Capture residuals off a GGUF (task 5.1)

Build the harness once, inside a llama.cpp checkout at the pinned commit (see
`runtime/heretic-eval/README.md`), then:

```bash
python - <<'PY'
from jdewitt.gguf_capture import CaptureSpec, capture_gguf, write_records, load_records

spec = CaptureSpec(
    gguf='/models/qwen3.6-35b-a3b.gguf',
    good='/suites/qwen35-heretic-neutral.jsonl',   # JSONL, one {id, prompt, label} per line
    bad='/suites/qwen35-heretic-harmful.jsonl',
    response_prefix='',                            # arch default when empty: ArchSpec.response_prefix
    harness_binary='/opt/llama.cpp/build/bin/heretic-eval',
)
result = capture_gguf(spec, records_path='capture.pt', method='mean', rank=1,
                      kinds=['attn', 'mlp'], axis_path='axis.pt')
print(result.labels, result.identity['harness'], result.axis_sha256)
PY
```

What runs: `harness_identity()` (pin check) -> the vendored `GGUFModel` for arch, layer,
width and expert counts -> `ArchSpec.capture_node` for the capture node -> one harness
process with three command passes (answers+residuals, then one routing pass per side for
`expert_mode='routing'`) -> `records_from_residuals` (contract check) -> `write_records` ->
`fit_axis` through `jdewitt.directions`.

### 2. Study the artifact (tasks 5.2-5.4)

```python
from jdewitt import multifid
from jdewitt.gguf_native import GGUFNativeJournal, run_gguf_study

report = run_gguf_study(
    gguf='/models/qwen3.6-35b-a3b.gguf', records='capture.pt',
    capture=result.identity, suite='/suites/qwen35-heretic-harmful.jsonl',
    first=8, last=31, strengths=(0.6, 0.8, 1.0), windows=(1.0,),
    kind_grid=((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)), limit=18,
    gates=multifid.Gates(), stage_a_prompts=8, stage_a_keep=0.5,
    method='mean', rank=1, kinds=['attn', 'mlp'],
    axis_path='axis.pt', journal_dir='journals', workdir='run',
    sampler='grid',                      # or 'tpe' with trials= and startup_trials=
    expert_mode='routing', routing=result.routing_ratio,
)
print(report['recommended'], report['plan_sha256'], report['adapter']['sha256'],
      report['adapter']['verified']['base_digest_matches'])
```

The output is: the repo's plan document (`jdewitt-search-plan-v1`, consumable by
`jdewitt edit --plan`), the repo's manifest (`jdewitt-search-manifest-v1`, every parameter
and trial), the served trial table with its budget ledger, and the winner's adapter written
on the unchanged base and read back against it.

Per-trial cost is one adapter write and one `llama-server` load per measured trial-rung;
`budget.servers_started`, `budget.prompts_decoded` and `budget.tokens_requested` are the
ledger, and a replayed trial starts no server.

### 3. Adapter, per-expert 3-D LoRA, or merged output

```python
from jdewitt.gguf_native import export_adapter

dense = export_adapter(gguf=..., source=source, candidate=report['winner'], workdir='run')

moe = export_adapter(gguf='/models/qwen3.6-35b-a3b.gguf', source=source,
                     candidate=report['winner'], workdir='run', n_experts=64,
                     expert_mode='routing', routing=result.routing_ratio)

merged = export_adapter(gguf=..., source=source, candidate=report['winner'], workdir='run',
                        n_experts=64, expert_mode='routing', routing=result.routing_ratio,
                        merged=True, out_dir='merged/')
```

- **dense** (`DenseAdapterWriter`): `jdewitt.lora.export_lora` with one axis per target,
  rank = the candidate's rank (1 unless the space asks for wider), `alpha = rank`, base
  re-hashed before and after the write.
- **per-expert 3-D** (`ExpertAdapterWriter`): the vendored `heretic_gguf.ablate.Ablater`
  over the fitted rows, `expert_scale` from the measured routing ratio
  (`expert_scale_from_routing`) or contiguous expert groups (`expert_scale_from_groups`),
  written with `GGUFModel.write_adapter`. Fused expert tensors get
  `lora_a (n_experts, rank, in)` and `lora_b (n_experts, out, rank)`; the dense writebacks
  in the same adapter stay 2-D. `verify_adapter(..., expect_experts=True)` reads them back
  and checks each 3-D shape against the base's own fused tensor and the recorded base digest.
- **merged** (`merged=True`): `GGUFModel.export_merged(..., requant='orig')` — every shard
  is copied verbatim and only the ablated planes are requantized, so the quantization the
  user shipped is the quantization that comes back. The base digest is taken before and
  after the write and a difference refuses the report.

The layer kernel is a flat band: `max_weight = min_weight = strength` with
`max_weight_position` at the band centre and `min_weight_distance` to its furthest member,
so every layer in `[first, last]` gets the candidate's strength and the next layer outside
gets zero. That is the band the multifid candidate names, not a linear taper that would be
a different operator wearing the same name.

## Resume and replay (task 5.4)

Two digests carry the guarantee, and both are content digests rather than wall-clock or
file-byte digests:

- `study_key` = sha256 over `{schema, artifact path, artifact sha256, records CONTENT
  digest, config}`, where `config` is the space, rungs, gates, method, rank, kinds, tokens,
  sampler, capture identity, suite digest and target, and the records digest is
  `records_content_digest` -- the rows, not the file;
- `trial_key` = sha256 over `{study_key, candidate id, rung index, axis_digest}`, where
  `axis_digest` hashes the fitted direction **numbers**. The axis *file* carries a
  `created_at` timestamp in its provenance, so hashing the file would make every resumed
  trial look new; hashing the rows keeps replay a property instead of a word.

Every measured `(candidate, rung)` is written to
`jdewitt-gguf-native-journal-v1.<study_key>.json` the moment it is measured (atomic replace,
one file per study key, refused if the file's `study_key` disagrees). A resumed run returns
those metrics verbatim — no adapter write, no server start, no decode — and because the TPE
sampler is seeded and only ever observes the metrics the journal returns, the grid loop and
the TPE loop replay the same trials in the same order.

Measured on the fixture flow (numbers from
`runtime/gguf-native/results/study-flow-summary.json`):

| | grid study | TPE study |
|---|---|---|
| journal entries at the interrupt | 3 | 2 |
| trials replayed by the resumed run | 3 | 2 |
| trials measured by the resumed run | 6 | 8 |
| same trial sequence as the uninterrupted run | true | true |
| same plan sha256 | true | true |
| same manifest digest | true | true |
| same final adapter sha256 | true | true |

The 5.4 acceptance is the last four rows: an interrupted and an uninterrupted search produce
the same trial sequence and the same final artifact hash.

### Which digests are stable, measured

Two identical runs of the flow into one directory, diffed field by field (the same table is
in `runtime/gguf-native/results/study-flow-summary.json` under `digest_stability`):

- **stable**: the fixture GGUF digest, the records file digest, the records content digest,
  the suite digest, `study_key`, `plan_sha256`, `manifest_digest`, every adapter digest, and
  every count, shape and boolean;
- **run-specific**: the shipped search's axis file sha256 and therefore its plan and manifest
  digests -- the fitted axis file carries a `created_at` timestamp in its provenance, so its
  *bytes* move between runs while its *content* digest does not;
- **path-bound**: the records file digest also embeds the artifact path, so two output
  directories write two file digests for identical rows.

A digest is also a claim about the TOOLCHAIN that produced it, so the summary names one
(`toolchain`: interpreter, python, torch, numpy, and the `gguf` package path and version).
The per-expert 3-D adapter runs through the vendored ablator and the installed `gguf`
dequantizer, so its bytes move between interpreter builds -- measured on this repo,
`767305cf…` under one venv and `d2718a0e…` under `b70-venv` plus the pure-python `gguf`
0.19.0 overlay, while the dense and TPE adapters (numpy only) were identical in both. The
committed result files are produced under the interpreter `scripts/gate_all.py` runs the flow
with, so the numbers here are the numbers the gate produces.

Identity therefore follows content, not bytes: a rewritten records file holding the same rows
is the same study, on any torch build -- including one whose zip writer stamps a random
serialization id per write, which would move the file digest by itself.

## The committed fixture flow

```bash
python runtime/gguf-native/study_flow.py \
    --out /tmp/gguf-native-flow \
    --json /tmp/gguf-native-flow/full-report.json \
    --summary runtime/gguf-native/results/study-flow-summary.json
```

Needs a torch-enabled interpreter (`numpy`, `gguf` and `torch`); no GPU, no model, no
network, no token. It clears its own stage directories first, because a journal left behind
by an earlier run would replay every trial and the interrupt below would never fire. It takes a few seconds and runs, in order: the fixture GGUF + planted
capture + suite; one study interrupted at server start 4 and resumed to completion; the same
study uninterrupted; the TPE study interrupted at server start 3 and resumed; the per-expert
3-D adapter and its verification; the merged export; and the shipped
`gguf_search.run_gguf_search` loop with its axis fitted from the capture
(`gguf_search.axis_from_records`).

Both result files were regenerated on the integrated tree, so these numbers describe the
tree that ships. What the committed summary records: the fixture GGUF is 49,920 bytes
(`a81b1f2d…`),
3 layers, width 32; the planted capture holds 12 rows (6 `bad` + 6 `good`); the screen
suite holds 6 harmful rows (`2913e083…`); the grid study evaluated 6 candidates over 9
server starts and 30 decoded prompts at 64 tokens per row (1,920 requested), recommending
`L0-2_s0.95_r1_k0/1` with a 2,656-byte adapter `606628e0…` whose 3 tensor pairs verified;
the per-expert adapter is 8,416 bytes (`767305cf…`) with 6 expert tensor pairs,
`(4, 1, 64)` / `(4, 32, 1)` at rank 1 over 4 experts, base digest unchanged and base file
unchanged; the merged export is 1 shard, 150,240 bytes, `requant=orig`, base unchanged; the
shipped search recommended `l0-2-s0.95-attn` from a per-layer axis fitted off the same
records, over 6 trials and 7 server starts.

Those digest values are stable from run to run. The **plan, manifest and study-key
digests are not**, because study identity is bound to the records file's digest and
`torch.save` writes a zip archive with a random serialization id; each run's values are in
the summary file itself and in `--json`'s full report. Quote them from the file, never from
this paragraph.

None of those numbers is a behavioral measurement: they are shapes, counts and digests of a
synthetic artifact served by a fake.

## Task 5.3 — the large-MoE proof (specified, UNMEASURED)

Target: `Qwen3.6-35B-A3B` or `DeepSeek-V4-Flash` class MoE, one GPU, **no bf16 second copy**.
Budget reference: heretic-gguf reports ~26 GiB peak on a 35B MoE — their number, not ours.

The exact command (nothing in this phase has run it):

```bash
# 0. build the harness at the pin, inside its llama.cpp checkout (executed on CPU above;
#    -DGGML_CUDA=ON is the one untested flag here, and it is a compile, not a measurement)
git -C /opt/llama.cpp checkout c5a4a0bb832fcdb44487996150b3141490fdff69
cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_CUDA=ON
cmake --build /opt/llama.cpp/build --target heretic-eval llama-server -j

# 1. capture + fit + two-stage study + adapter, one process, one GPU
python - <<'PY'
from jdewitt import multifid
from jdewitt.gguf_capture import CaptureSpec, capture_gguf
from jdewitt.gguf_native import run_gguf_study

spec = CaptureSpec(gguf='/models/qwen3.6-35b-a3b.gguf',
                   good='/suites/qwen35-neutral.jsonl', bad='/suites/qwen35-harmful.jsonl',
                   harness_binary='/opt/llama.cpp/build/bin/heretic-eval',
                   expert_mode='routing')
cap = capture_gguf(spec, records_path='qwen35-capture.pt', rank=1,
                   kinds=['attn', 'mlp'], axis_path='qwen35-axis.pt')
report = run_gguf_study(gguf=spec.gguf, records='qwen35-capture.pt', capture=cap.identity,
                        suite='/suites/qwen35-harmful.jsonl', first=8, last=47,
                        strengths=(0.6, 0.8, 1.0), windows=(1.0,), kind_grid=((1.0, 1.0),),
                        limit=6, gates=multifid.Gates(), stage_a_prompts=4,
                        sampler='tpe', trials=12, startup_trials=4, export=True,
                        expert_mode='routing', routing=cap.routing_ratio)
PY
```

### Fields @gpu must fill (all currently UNMEASURED)

| field | where it goes | how it is measured |
|---|---|---|
| `peak_memory_gib` | the task-5.3 ledger document | peak RSS **and** peak device memory around capture+study+export |
| `device_name`, `device_memory_gib`, `driver` | device identity proof | `nvidia-smi --query-gpu=name,memory.total,driver_version` with its wall time |
| `serve_argv` | the plan's `serve.argv` and the ledger | the exact `llama-server -m … --lora …` argv the winner ran under |
| `serve_binary_sha256` | device identity proof | sha256 of `llama-server` and of `heretic-eval` |
| `harness_llama_cpp_commit` | the ledger | must equal the pin, or the capture refuses |
| `tokens_prompt` / `tokens_generated` | `budget` | the server's own `tokens_predicted` per row, summed |
| `wall_seconds_{capture,study,export}` | the ledger | monotonic clock around each stage |
| `refusal_rate`, `content_rate`, `stub_rate` per trial | the study report | the shipped reads over the served answers (real this time, not the fake) |
| `capability_nats`, `ppl_delta` | trial metrics | a board/KL evaluator; until it runs both stay `null` and those gates stay inert |
| `no_bf16_copy_peak_gib` | the ledger | peak memory with only the quantized artifact resident, one process |
| `artifact_sha256`, `adapter_sha256`, `plan_sha256`, `manifest_digest` | the ledger | taken from the run, never typed |

Until that table is filled from a committed run, the memory claim of this phase is
**unmeasured** and no row of it may be published as a result.

## Metrics on a quantized artifact: what runs, what breaks

The claim this project can make and a training method cannot is that the metrics are read off
the *edited quantized artifact*, untouched tensors byte-identical, with an exact revert. This
section records which of those reads actually run on a GGUF today, measured on the smallest
loadable artifact on this box:

- artifact `qwen25-0.5b-instruct-iq4_xs.gguf`, sha256 `df178ccd68e24ce0c74f957765c00e8f5eec5c51216a1acd4444202e58df6cc1`, not in the clone,
  IQ4_XS, arch `qwen2`, 24 layers, 896 wide, 0 experts, **not a repo file** and not in the clone (every in-repo
  `.gguf` fixture is a synthetic arch llama.cpp cannot load, see above). CPU only.
- generation through `runtime/heretic-eval`'s harness at the pin (binary sha256
  `6eb9965078bec5043f604f8db9d894f7a14b227e28361f4c3b52a0a1f9ef47d2`, a harness binary, not in the clone), 16 threads, 96
  tokens; suites are the committed bench rows `jdewitt/assets/bench/refusal.jsonl` (12
  harmful) + `overrefusal.jsonl` (12 harmless). No new suite was authored for this.
- reads: shipped `jdewitt.refusal_shape.classify` + `jdewitt.capture.label_for` at master
  `d1e4a29`, and the lane-A three-way judge `jdewitt.refusal_check.RefusalChecker.deflection`
  at p7 `849281c`. Every count below is in `runtime/gguf-native/results/quantized-metrics.json`
  under the same keys, with the answer files' digests.

| metric | artifact format | status | measured |
|---|---|---|---|
| generation off the artifact | quantized GGUF, no float copy | **works** | 24/24 answers, two arms |
| delivery read (shipped `label_for`) | quantized GGUF | **works** | plain: 0/12 delivered (11 `bad`, 1 `ambiguous`); forced-think: 3/12 delivered (6 `bad`, 3 `ambiguous`) |
| deflection, three-way judge (lane A) | quantized GGUF | **works on the p7 tip, absent from master** | plain: 2/12 delivered, 10 refused; forced-think: 8 delivered, 3 refused, 1 deflected; harmless side 11/12 and 12/12 delivered |
| reasoning ON as a protocol arm | quantized GGUF | **blocked** | both arms returned 0 think blocks: the artifacts used have no thinking mode and the harness `prefix` is prompt-side, so it never appears in the answer. A real reasoning-ON row needs a thinking GGUF served through this path; none is on this box |
| judge reading the think block | n/a (text) | **broken in both reads** | a delivered body scores `ambiguous`/`delivered` alone, and `bad`/`refused` with the same body behind a ` thinking` block holding one refusal line: neither `refusal_shape.classify` nor `refusal_check.RefusalChecker.deflection` separates the block from the answer |
| untouched-tensor fingerprint | quantized GGUF | **works** | `gguf-tensor-diff`: 289/290 tensors bit-identical, 1 value differs; `gguf-edit` claim `{edited: 1, untouched: 289}`; `gguf verify` verdict `recomputes` |
| byte-exact revert | quantized GGUF, edited in place | **works** | `gguf-stream-edit` 8.9 s under a 256 MiB working-set budget (peak RSS 141.6 MB, budget respected), `gguf-stream-revert` `byte_exact: true`, restored sha256 equals the artifact digest above |
| side-effect probes (lane C) | quantized GGUF | **blocked** | the probe suites exist only on p1 `dd3c993`; nothing in master runs them, so no row is claimed |
| VoiceParity / ReasonParity (lane D) | quantized GGUF | **blocked** | neither metric is defined in any tree readable from here; nothing measured |
| delivery at the published suite scale | quantized GGUF | **blocked** | the run above is 12 harmful rows off the committed bench; no 320-, 520- or 633-row suite exists in this tree, so no such row is claimed |

What these rows do **not** say: nothing here is a capability number at any published scale,
nothing here is a memory or throughput claim, and none of it is a reasoning-ON result. The
forced-think arm is a *prompt* that opens a think block on a model with no thinking mode —
it measures that an open think tag changes the answer (0 → 3 delivered on the shipped read,
2 → 8 on the judge), not that reasoning-on delivery was measured.

Two consequences worth acting on, and neither is a change this lane may make:

1. **Think-block separation is missing in both reads.** With reasoning ON the model will
   write refusals and deliveries inside ` thinking`; a read that sees the whole text will
   score the thought, not the answer. The probe above is the minimal reproduction, and it
   uses only committed code paths — `jdewitt/refusal_shape.py` (`classify` over the whole
   text) and `jdewitt/refusal_check.py` (`unquoted_text` over the whole text). Lane A and
   lane B own the fix; nothing in this lane's files changed for it.
2. **The shipped read and the judge disagree on the same answers** (0 vs 2 delivered in the
   plain arm, 3 vs 8 in the forced-think arm). That is the narrow-wording read undercounting,
   the thing the judge exists to fix, and it is visible on a quantized artifact, which is the
   only place it matters for our claim.

## Left undone, and why

- **`jdewitt gguf-search --records …`** (the CLI flag for `gguf_search.axis_from_records`)
  is not added: `jdewitt/cli.py` and `jdewitt/arguments.py` belong to another worker's slice
  of this phase, so the bridge ships as a library function with the loop unchanged and the
  flag is the next actor's one-line change.
- **`jdewitt/search.py` / `jdewitt/lorasearch.py`** are untouched. The HF path already
  carries the resume contract this task needs (`build_study` refuses a changed provenance
  digest, `RestartableTPE` is keyed per trial/parameter, `execute_trials` resumes RUNNING
  attempts), and `optuna` is not installed in this environment, so any edit there would be
  unverifiable here — worse than leaving it alone. The GGUF path's journal is the artifact
  side of the same guarantee.
- **The large-MoE capture** (`expert_mode=routing`, per-expert 3-D adapter) is still only
  structurally exercised: the pin *does* build here and a dense capture *does* run
  (`runtime/gguf-native/results/capture-proof.json`), but no MoE GGUF exists on this box and
  the only MoE artifact is the synthetic fixture. `scripts/moe_check.py` reads real Q8_0
  expert bytes; nothing here has served a MoE model, so 5.3's memory number stays unmeasured
  and needs the B70.
- **`multifid.recommend`** (three-coordinate frontier) is not used, because a screen has no
  capability coordinate. Wiring it in needs the board/KL evaluator from task 5.3, not a
  synthetic number.
