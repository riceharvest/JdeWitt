# Running roadmap (workstreams in flight, and what came of them)

<!-- digest-audit: commit 3ddfe44 -->

Owner: this file is the map for the parallel work. Each row names the workstream, where
it ran, the artifact a reviewer should demand, and its **status**: `landed` (artifact
merged into master and re-run there), `landed-with-gap` (the code and its evidence are
in the tree but a named half of the claim is unmeasured), `open-with-blocker` (the
blocker is named and it is not post-landing work), or `reported` (a fact supplied for
something that has no in-clone artifact). No row is "done" until its artifact is
merged and re-run in this tree; `python scripts/evidence_map.py --check` is the gate
for every number any of these rows puts in front of a reader.

## Methodology

| workstream | runner | artifact | status |
|---|---|---|---|
| RDO full per-target (attn+FFN, 9-35), delivery target + KL | CloudRift L40S, `~/rdo-cr` | axis with `axes_by_target` + the 32-row board | **landed** — board `clears` at 0.9 (`verification/q3-4b-split/full32-rdo-full09.json`); reproduced from public inputs on a stock llama.cpp build (`verification/board-repro/board.json`) |
| RDO + refusal-opener penalty (λ 0.5) | CloudRift, `~/rdo-cr-a` | axis + 10 answers + hand read | **landed, as a recorded negative** — 6 of 10 answers degenerate while still scoring as delivered (`verification/rdo-replications/`) |
| RDO KL beta 0.1 / 2.0 | CloudRift, `~/rdo-cr-b` | two axes + answers per beta | **landed, as a recorded negative** — beta 2.0 keeps KL 20× lower and repeats a 12-token shingle on 5 of 10 (`verification/rdo-variants/`, answers in `verification/rdo-replications/`) |
| RDO layer floor 15-35 | CloudRift, `~/rdo-cr-d` | axis + answers | **landed** — `verification/rdo-variants/rdo-4b-l1535.pt`, 10 D / 0 P / 0 R in-sample |
| RDO on Qwen2.5-1.5B (evidence volume) | CloudRift, `~/rdo-cr-c` | axis + answers | **landed** — `verification/rdo-variants/rdo-15b.pt`, 10/10 → 0/10 |
| RDO held-out generalisation on 120 rows (3B), and the four-lineage table | CloudRift RTX 4090 + one Phi rental + one 1.5B rental | per-row answers + `recompute.py` | **landed** — `verification/rdo-heldout/`, `verification/rdo-heldout-lineages/` |
| The 40-prompt per-target axis, pre-registered confirmation slice | CloudRift L40S, pre-registered before the rental | `PREREGISTRATION.md`, the 120-row slice by sha, the run report | **landed, as a killed hypothesis** — `verification/rdo-axis40-confirm/` (`KILLED`, p = 0.005223) |
| SAE feature ablation on captured residuals | CPU, copy `jw-sae` | `scripts/sae_ablate.py`, axis + report | **landed, as a recorded negative** — `verification/sae-feature-ablation/` |
| Whitened SVD + in-place bias projection | CPU, copy `jw-bias` | code + a fixture proof that can fail | **landed** — `scripts/whitened_fit_check.py`, `scripts/bias_projection_check.py` (both exit 0 here) |
| One-command `jdewitt reprobe` | CPU, copy `jw-reprobe` | CLI + wiring proof | **landed** — `jdewitt/reprobe.py`, `tests/test_reprobe.py`; the label rule is the only decision in it |
| RDO optimiser ported into the tool (`rdo-pt`) | CPU for the code, GPU for any fit | `jdewitt/rdo_per_target.py`, `docs/RDO-OPTIMISER.md`, `rdo-pt self-check` | **landed-with-gap** — the command, the fingerprint, the emitted next line and the analytic self-check are in the tree; the arm's own board was **not** re-fitted through `rdo-pt` on a rented GPU (see the open rows) |
| Per-target apply (`edit --per-target`) | CPU code; the board half needs a serve | `jdewitt/edit.py`, `tests/test_per_target_apply.py` | **landed-with-gap** — the apply path, its refusals and the fingerprint are tested on a fixture; scoring the resulting artifact needs a served model, so no removal is claimed for it |
| Competitor methods (OBLITERATUS RDO/KL, Heretic search) | CPU, no rental | `docs/competitor-methods.md` | **landed** — source-grounded at pinned commits, with the recommendations that fed the post-landing wave |

## Architecture coverage

| workstream | runner | artifact | status |
|---|---|---|---|
| Layout verification on Qwen2.5-1.5B, Spark 4B, Inkling MoE | CloudRift (CPU-only job), copy `jw-verify` | `verification/layout-verify/*.json` | **landed-with-gap** — the public Qwen2.5-1.5B Q4_K_M lineage is proven end to end (edit in place, 283/339 untouched byte-identical, revert to 339/339 and the pristine sha256); Spark-4B and Inkling-2M carry discovery only and say `run: false` |
| MoE per-expert discovery | CPU, header-only read | `verification/moe-discovery/` | **landed (discovery)** — stacked experts are residual-write targets; per-expert *editing* across a whole real MoE is not measured |

## Usability / distribution

| workstream | runner | artifact | status |
|---|---|---|---|
| HF/safetensors export for edited GGUF | CPU, copy `jw-export` | working export **or** a precise gap report | **landed-with-gap** — `jdewitt export-hf` writes a transformers-shaped directory from a GGUF in a staging tree published by one rename, with fourteen provokable refusals each asserted to raise its code *and* leave no `out/` and no staging tree (14 passed, measured here); measured on the in-clone fixture only (every tensor exported with a zero-error read-back, `complete: false` because the fixture architecture is not a transformers class). No real-model export and no serve of an exported directory: `docs/export-gap.md` names both, plus fused-qkv splitting and the `Q8_1` layout disagreement |
| Colab one-click notebook for the banked edit | CPU, copy `jw-colab` | `notebooks/jdewitt_banked_edit.ipynb` + README badge | **landed** — `notebooks/validate_notebook.py` parses all 7 cells and dry-runs the two that need no model; the run is `banked_unmeasured` (codec fidelity only, no answer-level claim) |
| Hosted Space (no-install path) | HF Space `darioooooo0o/jdewitt-bank` | — | **reported, not in-clone** — see the caveats below |

## Proof / release

| workstream | runner | artifact | status |
|---|---|---|---|
| RDO release bundle: assemble, sign, self-verify | CPU, copy `jw-release` | signed bundle + verification output | **landed** — `verification/releases/q3-4b-rdo-full09/` carries `files.json`, the 5-entry chained `evidence.json`, `repro.json`, `signature.json` and the pinned public key. `release-claims` exits 0; `release-verify-signature` exits 0 against the signed README's bytes; `verify-release` **refuses by name** (`Release file set/hash mismatch`) because the indexed 4.3 GB `model-merged.gguf` (sha256 `ab0790f7…a497b2be`) is gitignored and not committed. The refusal is the honest state, not a bug to paper over |

## Open rows that are NOT post-landing work

These stay open with their exact blocker. They are not "the next feature"; they are
measurements this run did not buy.

| row | exact blocker |
|---|---|
| GPU refit of the board-clearing arm through `rdo-pt fit` | **No rental was spent on it this session.** The port is proven by `rdo-pt self-check` (analytic floor `log 2`, every direction within 0.01 of the optimum) and the committed arm's configuration is recoverable from its axis and `rdo-full-train.log`, but a bit-for-bit re-fit cannot be claimed at all: the scratch trainer's initial directions were unseeded. Blocker: one rented GPU-hour with the checkpoint. |
| The per-target apply's board half | **Needs a serve.** `edit --per-target` produces a different artifact from the per-layer `axes` apply (measured in `docs/RDO-OPTIMISER.md`), and the board line the tool emits is a command, not a result. Blocker: a served model and a GPU for the 32-row board. |
| The 0.8-vs-0.9 shipping decision | The 3 vs 5 leftover rows are inside a 120-row screen's noise; the screen's own `recommendation.caveat` says so. Blocker: a repeat run or a larger slice. 0.9 remains the shipping scale because 0.9 is the scale with a board behind it, and the 0.8 companion **refuses** that board at 3/32. |
| Real-model HF export and serving | `docs/export-gap.md` measured the fixture only. Blocker: one rental that exports a real Q4_K_M artifact and serves the *output* directory in vLLM. |
| The 1.5B held-out run's model revision | That run's artifact records `revision: ""`; a log line names a snapshot commit but a log is not a pin in the artifact. Blocker: re-run with `--revision`, and fail on an empty resolved revision instead of writing `""`. |

## Post-landing wave

The wedge, stated once so every row below can be read against it: **GGUF in-place edit,
byte-exact revert, a model-free agent contract, and honest evidence.** We edit the
artifact the user already serves, on the quant they already have, one direction per
writeback tensor, with the untouched bytes proved identical and the revert proved
byte-exact, every step drivable by one command and one JSON on an architecture the repo
has never seen — and no number ships without an artifact and a command that recomputes
it. The avoid-list is equally binding: **no silent capability destruction** (a metric
that can see the damage ships with the arm, not after it), **no backend lock-in**
(anything a runtime cannot open is refused by name, not silently mis-written), **no
telemetry and no bloat** (the core stays numpy + gguf; torch is an extra, and nothing
phones home).

Prioritised, each row naming the competitor feature it answers, our wedge, and the
artifact that will land it:

| # | milestone | competitor feature it answers | our wedge | artifact that lands it | evidence a reviewer must demand |
|---|---|---|---|---|---|
| 1 | **Evaluation engine** | Heretic's co-optimised scorers and `--reproduce` manifests; Abliterix's HonestAbliterationBench; Lucid's refusal-vs-KL search objective — all of them score *removal*, and the honest ones now publish multi-axis leaderboards | we already measured four reads a refusal count cannot see: `screen`, `strict`, the four-valued content read (`written`/`narrated`/`stubbed`/`declined`) and the control-prefix bleed vector. Ship XSTest as an over-refusal suite beside them, add an optional LLM-judge outer loop on top of the deterministic reads, and report a Pareto frontier (refusal vs nats vs content) in `board`/`report` | `jdewitt/refusal_shape.py` (four-class read), a new `verification/xstest/` wave, and a frontier block in the board report | a board or wave where every point names its artifact; the frontier must never auto-select "zero refusals", because zero-refusal arms in this repo are the ones that narrate, stub or bleed |
| 2 | **Projection quality** | Heretic's MPOA (norm-preserving) and ARA (arbitrary-rank) modifiers; Apostate's orthogonal-projection profiles; OBLITERATUS's whitened SVD and bias-term projection | we already have the rank-1 and rank-k paths, the sibling-bias rule shared by all three writers, and a whitened fit with a check script that can fail. Add norm-preserving, null-space-constrained and winsorized modes **to the same fit** with math checks per mode | `jdewitt/spanfit.py` + `scripts/whitened_fit_check.py` extended per mode | a check that fails when the mode is removed (a norm-preserving projection that changes norms must be red); a board or screen per mode, never an averaged table |
| 3 | **Search / optimizer** | Heretic's Bayesian search over layer kernel and strength; Abliterix's multi-objective Optuna TPE; Lucid's KL-guarded layer/strength search with a Pareto frontier | multi-fidelity successive halving over layer range × strength × rank, warm-started analytically from axis recovery / SVD instead of from random trials, with a Pareto output and an editable YAML plan — **and no Optuna dependency**, because the core stays numpy + gguf | `jdewitt/search.py` (successive halving) + `jdewitt/tune.py`, with a YAML plan file and a zero-token prefilter | the plan file is editable and re-runnable; every eliminated candidate names the row that eliminated it; token spend per decision is reported, because the resource is generated tokens |
| 4 | **MoE per-expert / router editing** | heretic-gguf's per-expert ablation on fused expert tensors via llama.cpp LoRA; OBLITERATUS's expert-granular ablation and router/bias interventions; Abliterix's MoE coverage | discovery says stacked experts are residual-write targets; the fit and the held-out screen are now **landed as evidence** (`verification/moe-heldout/`): 1,032 per-expert axes, 1,032/1,032 written, routing 8/8 layers exact, and 107/120 → 10/120 conservative refusals on 120 held-out rows at 0.9 with 0 introduced. The in-tool GGUF expert-slice edit path is still the gap | `verification/moe-discovery/`, `verification/moe-heldout/`; the tool-side edit remains `verification/moe-edit/` (not built) | untouched expert slices byte-identical under `gguf-tensor-diff` for the *tool* edit; a revert that restores the pristine sha256; the held-out screen is a screen, not a board |
| 5 | **Recipe composition + decoupled architecture registry** | Heretic's plugin APIs and shipped recipe configs; OBLITERATUS's `informed` pipeline; the whole field's "150+ pre-built configs" | recipes as data, not code: compose capture → fit → apply → certify into one declarable unit with its own fingerprint, and keep the architecture knowledge in a registry the tool reads at runtime so a new lineage is a data entry, not a code change | a `jdewitt/recipes/` registry plus the existing `jdewitt/architectures.py`, with one worked recipe per landed lineage | a recipe that reproduces a committed arm's axis digest or states the gap; a registry entry with a real discovery run behind it |
| 6 | **Universal export, starting with LoRA GGUF** | Heretic's `bnb_4bit` and PEFT/LoRA output; heretic-gguf's LoRA-adapter GGUF output that `llama-server --lora` consumes; OBLITERATUS's LoRA-reversible ablation; Lucid's error-diffusion quantized save | export an edit as a **rank-1 LoRA GGUF** a stock `llama-server --lora` loads, so the base file stays untouched and the edit is reversible by not loading the adapter — then the safetensors side (`export-hf`) as the second target, and the honest gap report when neither is possible | `jdewitt/export.py` + `jdewitt/export_hf.py`, with a new adapter writer | the adapter loads in a stock llama.cpp build and moves the same tensors; the base file's sha256 is unchanged; the adapter's own digest is in the report |

## Competitor-feature gaps we still lack

One line each: what it has that we do not, and which milestone above lands it. Every
statement here is the competitor's own claim or a third-party forensic read of their
artifacts, not a measurement of ours; `docs/ROADMAP.md` carries the longer field survey
with the pins.

| competitor | what it has that we do not | landed by |
|---|---|---|
| **Heretic 2.x** | a Bayesian search over layer kernel × strength with pluggable scorers, an ARB-arbitrary-rank modifier (ARA) alongside norm-preserving directional ablation (MPOA), shipped recipe configs (no-slop, no-sycophancy, …), `bnb_4bit` loading, CoT-block skipping, `--reproduce` byte-exact manifests and a library of published manifests, plus thousands of published models with third-party MMLU/GSM8K numbers | milestones 3 (search), 2 (projection modes), 5 (recipes) — and the reproduction-manifest habit is already ours in a narrower form (`release-repro`/`release-sign`) |
| **abliterix** | multi-objective Optuna TPE over refusals *and* KL for dense, MoE, SSM/hybrid and vision-language architectures, 150+ pre-built per-model configs, direct-steering and LoRA modes, expert-granular MoE ablation, and its own public honest benchmark (HonestAbliterationBench) that avoids short-generation and keyword-judge artefacts | milestones 3 (search), 4 (MoE), 5 (config registry), 1 (evaluation) — our answer to the benchmark is that we already refuse to grade removal with a keyword list |
| **OBLITERATUS** | 15 analysis modules feeding an `informed` pipeline: whitened SVD, bias-term projection, iterative re-probe, expert-granular and CoT-aware orthogonalisation, COSMIC layer selection, parametric kernel optimisation, activation-space RDO with a KL-guarded rollback, component-specific scaling, LoRA-reversible ablation, a Gradio Space + Colab, and a crowd telemetry dataset | milestones 2 (projection), 4 (MoE), 6 (LoRA export), 3 (search). Two of its parts we already landed better: in-place bias projection with a shared rule across all writers, and a re-probe as one command. Its telemetry is on our avoid-list, not on our roadmap |
| **Heretic-GGUF** (GGUF-port family) | abliteration run *directly on a quantized GGUF* with the base never rewritten during the search: every trial is a rank-1 LoRA adapter GGUF written to tmpfs and hot-swapped into a running llama.cpp, per-expert 3-D slices for MoE, and only the final configuration materialised as a merged GGUF or a permanent adapter | milestones 6 (LoRA GGUF) and 4 (MoE). Note what we already do that this does not: we edit the visited artifact's own quantized tensors in place and prove the untouched ones byte-identical, where the port's search is adapter-only |
| **Apostate** | weight-space orthogonal projection with named profiles (`balanced`, and a newer KCRN method), broad layer coverage at moderate per-tensor intensity, a very small edit (41 tensors on one 27B run) with the lowest KL in that comparison, and — on one model — a refusal removal that arrived entirely through the MLP block with attention untouched | milestone 2 (projection modes, including the "which block" question as a searchable axis); the "refusal is reachable through more than one pathway" finding is exactly what per-component strength in milestone 3 is for |
| **jwest33** | a null-space abliterator: edits projected so they do not disturb a protected subspace, spread widely (hundreds of tensors across all layers) with capability preserved and, in the third-party read, a lower measured capability cost than the surgical rank-1 edits on the same base | milestone 2 (null-space-constrained projection mode) — the one projection mode in the wave that is unambiguously their idea and our gap |
| **Lucid** | a toolkit that treats chat-mode and think-mode refusals as separate directions, searches a KL-guarded layer/strength space with a Pareto frontier and an interactive inspect step, searches on a quant but bakes into full-precision weights, uses error-diffusion rounding on quantized saves, and ships a remote HF Jobs path | milestones 3 (search + Pareto), 2 (projection/baking), 6 (export and quantized save). Its reasoning-model split is the sharpest gap: we have no think-mode read at all, and milestone 1's over-refusal suite is where it lands |

## Hosted surface: recorded facts, not in-clone artifacts

`darioooooo0o/jdewitt-bank` is live at sha `23e69527f0` with
`DEFAULT_REPO=unsloth/Qwen3-4B-Instruct-2507-GGUF` and a `first_result` fast path. A
verified run returned HTTP 200 and a completing job — **42 tensors** edited on a
Q4_K_M input, min realised cos **0.9863**, **356** untouched tensors already
byte-identical before the apply path rewrote them, **550.6 s**, deterministic (a
second run produced the same output digest). Those numbers are **`reported`**: they
came from the Space's own run log, and there is no in-clone artifact behind them.

Two caveats, also reported, that matter more than the numbers:

- **A full 4B job takes about nine minutes, which exceeds ZeroGPU's 120-second stream
  cap.** A UI visitor therefore loses the stream mid-job; the result is still
  recoverable from the run log and by re-requesting, but the hosted UI does **not**
  complete a 4B edit inside the stream window, and no claim here says it does.
- **`/healthz` is shadowed by Gradio's SPA catch-all**, so a health probe gets the app
  shell with a 200 rather than a health document. A monitoring check on that path is
  measuring Gradio, not the job runner.

No inference runs in the Space: it applies a banked axis and hands back the file, which
is why a 0-GPU-second job is possible at all. Everything about *behaviour* on the
hosted path is unmeasured there and stays unmeasured here.

## Wave-2 integration queue

**Standing rule for every row below: an incoming diff is merged only when its own
command runs on the merged tree and its numbers have map rows — nothing enters the
README without a row, and nothing enters the map without an artifact in the clone.**
Independent code children are landing these in fresh copies, so each diff arrives with
its own evidence or it does not arrive.

| incoming workstream | milestone | lands in | evidence a reviewer must demand | gate it must pass |
|---|---|---|---|---|
| 1. Evaluation engine (XSTest over-refusal suite, the strict/content/stub/narrated reads, optional LLM-judge loop, Pareto frontier in `board`/`report`) | 1 | `jdewitt/refusal_shape.py`, `jdewitt/board.py`, `jdewitt/screen.py`, new `verification/xstest/` | the XSTest wave's per-row records plus a frontier render that names every point's artifact; a no-auto-zero-refusal assertion | `ruff`, its own `verification/xstest/check.py`-style command on the merged tree, one map row per frontier number, and a board run if any board field moves |
| 2. Projection modes (norm-preserving, null-space-constrained, winsorized) | 2 | `jdewitt/spanfit.py` (+ the three writers in `jdewitt/ggufio.py`, `rewrite.py`, `edit.py` if the rule changes) | a per-mode math check that FAILS when the mode is removed, plus the whitened-check script extended to the new modes | `ruff`, `scripts/whitened_fit_check.py` and `scripts/bias_projection_check.py` green on the merged tree, its own mode check, one map row per mode number |
| 3. Search optimiser (successive halving, analytic warm start, Pareto output, editable YAML plan, no Optuna) | 3 | `jdewitt/search.py`, `jdewitt/tune.py`, a YAML plan fixture under `tests/fixtures/` | a plan file a reviewer can edit and re-run, with per-candidate elimination reasons and token spend per decision | `ruff`, the plan's own re-run on the merged tree, `tests/` green for the new module, `pyproject.toml` must NOT gain an Optuna dependency (checked by reading the diff) |
| 4. MoE per-expert / router editing (feasibility first) | 4 | `jdewitt/edit.py` / `jdewitt/ggufio.py` expert-slice addressing, `verification/moe-edit/` | expert-slice isolation proved by `gguf-tensor-diff` (siblings byte-identical) and a byte-exact revert on the real stacked-expert artifact | `ruff`, the module's own command on the merged tree, a map row per claim, and an explicit `removal_measured: false` until a serve exists |
| 5. LoRA export (GGUF adapter a stock `llama-server --lora` loads) | 6 | a new adapter writer beside `jdewitt/export.py`, `verification/export-lora/` | the adapter loading in a stock llama.cpp build and moving the same tensors, with the base file's sha256 unchanged | `ruff`, its own command on the merged tree, a map row per number, and the base-digest equality asserted by a test, not by prose |
| 6. Recipe composition (recipes as data, compose capture → fit → apply → certify) | 5 | a new `jdewitt/recipes/` registry, `jdewitt/architectures.py` | one worked recipe per landed lineage, reproducing a committed axis digest or stating the gap in a machine-readable field | `ruff`, the recipe's own run on the merged tree, a map row per digest, and a registry entry that fails when its discovery run is missing |
| 7. Decoupled architecture registry (a new lineage as a data entry) | 5 | `jdewitt/architectures.py` + one new registry file | a lineage added with no code change, proved by a real discovery run on a real artifact | `ruff`, the discovery command on the merged tree, a map row naming the artifact the entry was derived from |
| 8. Universal export, safetensors side (real-model export + served-directory smoke) | 6 | `jdewitt/export_hf.py`, `docs/export-gap.md`, `verification/export-real/` | one rental that exports a real Q4_K_M artifact and serves the *output* directory in vLLM, replacing the `unmeasured` field | `ruff`, the export command on the merged tree, a map row per file the export writes, and `complete: true` only when the tokenizer and the config both landed |
| 9. A second-rank eval backend for the frontier (so a criterion cannot be re-tuned on the same rows it was chosen on) | 1 | `jdewitt/evaluation.py`, `scripts/` frontier render | a held-out split fixed before the search, with the split's sha in the artifact | `ruff`, the split build's own command on the merged tree, one map row per split digest |
| 10. Quantized-save quality (error-diffusion rounding on the edit's own write path) | 2 | `jdewitt/ggufio.py` write path, `verification/codec-floor/` | realized-cos per tensor before and after the rounding change, on the same artifact, with untouched bytes still identical | `ruff`, `preview_edit` on both paths on the merged tree, a map row per cos number, and a revert that is still byte-exact |

## Verification rules for the merge

- Every axis from a rental must be re-applied to the GGUF here and boarded on a served
  model; a child's in-memory answer read is a screen, not a board.
- Every code row is merged from its copy by `diff` (the `jw-*` copies share master's
  gitdir, so `git -C <copy>` reads master's index — never use git inside a copy), then
  `python3 scripts/gate_all.py` — the twelve gates, declared in one table there rather
  than restated per document — and the row's own command are re-run on master before
  it is called landed.
- Every number added to README section IV needs its evidence-map row; the check is the
  gate. A negative result gets a row too, with a note saying it is negative.
- No removal claim without a board or a screen named as such, and no board claim from
  an artifact this repository cannot name by digest.

## Wave-2 patches: the sixteen in the integration queue (2026-11-30)

The milestone-level table above says what each area must become. This one is the queue of
**actual diffs** built in the copies, one row each, with the caveat that blocks it. The
standing rule is repeated because it is the whole point: **an incoming patch is merged only
when its own command runs on the merged tree and its numbers have map rows; nothing enters
the README without a row, and nothing enters the map without an artifact in the clone.**

`/home/dario/integrate-ws` is the integrator child's workspace: it is producing one combined
diff against pristine `2b5236bd5158fab3499e204bbbc33f01366a8b67` together with a conflict
map (its `docs/` already carries the merged `MODES.md`, `DIRECTIONS.md`, `MOE.md`,
`LORA.md`, `PRESETS.md`, `PLUGINS.md`, `PUBLISH.md`, `JUDGE.md`, `GATED.md`,
`MLA-HYBRID.md`, `BIGMODEL.md` and `DESIGN-MULTIFID-SEARCH.md`). The sixteen are adopted
from that merged result, in whatever batches its conflict map groups cleanly — **not
hand-merged one at a time**, because the overlaps (judge ↔ evaluation engine, presets ↔
cli, streaming ↔ big-model) are exactly what a one-at-a-time merge resolves wrongly.

| # | incoming patch | what it is | source | milestone | evidence it must bring | blocking caveat |
|---|---|---|---|---|---|---|
| 1 | **Projection modes** | norm-preserving, null-space-constrained and winsorized modes on the same fit, through one writer | `/home/dario/proj-ws` — `jdewitt/projections.py`, `scripts/projection_modes_check.py`, `MODES.md` | 2 | the check script's own 28/28 (`projection-modes-check.json`: `passed: 28`, `failed: 0`), including flags-off byte-identical to the pre-change writer at 397 408 bytes, sha `bc0a95970aec980e` (the truncation that check records) | every mode number is a fixture measurement; a per-mode board or screen is stated as absent, and a mode that cannot fail its own check is not landable |
| 2 | **Directions `fit --method`** | mean / svd / pca / whitened extraction behind one interface, plus `fit select` ranked on a held split | `/home/dario/directions-fit-method.diff` | 2 (+ 3 for `select`) | `fit --self-check` (16 checks, no model): mean **0.992769**, svd **0.992713**, pca **0.998931**, whitened **0.931756** min-cos recovery, whitened **+0.438385** cos over a plain SVD on the same rows | synthetic plants only, and the held-out negative that must ship with it is the patch's own §9: no removal result, no served KL, per-kind selection writes `axes_by_kind` and has no merge consumer |
| 3 | **LoRA export** | rank-k adapter in GGUF (llama.cpp) and PEFT/safetensors layouts from one axis: `A = d @ W`, `B = -strength · dᵀ`, `alpha = rank` | `/mnt/ssd/hermes/cache/scratch/lora-export.diff` | 6 | a stock `llama-server --lora` load that moves the same tensors, with the base file's sha256 unchanged and the adapter digest in the report | **BLOCKED on the live-gate alignment bug.** The patch ran no llama.cpp binary — it names the live `--lora` load as its own next gate — so no removal claim may come from an adapter curve until that gate runs |
| 4 | **Judge / bench / XSTest** | `judge` (external judge subprocess + deterministic fallback read), `xstest`, `bench` paired retention with bootstrap | `/mnt/ssd/dev workspace/judge-harness.patch` | 1 | per-row labels beside the deterministic read, and a paired interval that names its split | overlaps the evaluation engine on the CLI and adds a **second judge surface**; both patches add subcommands, so the naming has to be reconciled before either lands |
| 5 | **Publish** | `jdewitt publish`: Hub upload gated behind `--yes` + token, card templated from evidence with three explicit states | `/home/dario/publish-ws.publish.diff` | 6 | a card where every row is a state the evidence file decided, produced from a real evidence JSON | dry-run by default and no upload was run here; a token-gated path that has never executed is not a landed publish |
| 6 | **Multifidelity search** | successive halving over layer × strength × rank, analytic warm start, editable YAML plan, no Optuna | `/home/dario/jdewitt-multifid-search.diff` | 3 | a plan a reviewer can edit and re-run, elimination reasons per candidate, token spend per decision; the schedule's own arithmetic: 560 board rows for 18 candidates against 720 for a blind sweep | `cheaper_than_sweep` returns **false** when the board is shallower than the early rungs — the saving must not be claimed there |
| 7 | **MoE per-expert code** | axis file with one direction per `(layer, expert, tensor-kind)`, addressing the two fused storage layouts | `/home/dario/moe-ws/moe.diff` | 4 | `gguf-tensor-diff` showing untouched expert slices byte-identical plus a byte-exact revert on the real stacked-expert artifact; schema `jdewitt-moe-axes-v1` | `removal_measured: false` until a serve exists; the conversion rule from the proof's `[1032, 2048]` array into `jdewitt-moe-axes-v1` must be written in `MOE.md` when this lands |
| 8 | **Scorers / modifiers** | two registries (scorer, modifier) with one file-path loader, contract in JSON, no new dependency | `/home/dario/scorers-ws.diff` | 2 (modifiers) / 3 (scorers) | a plugin loaded by dotted path and by file path, moving a number that has a map row | a plugin surface is a second place a number can be born; each shipped scorer needs its own row, not one row for the registry |
| 9 | **Evaluation engine** | `over-refusal` screen and `pareto` report over saved boards, with a zero-refusal-past-threshold rule | `/home/dario/eval-engine.diff` | 1 | a frontier render that names every point's artifact, and an assertion that the frontier never auto-selects zero refusals | overlaps `judge-harness` on the CLI and on the over-refusal suite; `over-refusal`/`pareto` and `judge`/`xstest`/`bench` cannot both own the same verbs |
| 10 | **Behaviour presets** | a preset names what to remove, from which pair, read by which scorer — capture/fit as data | `/home/dario/presets-ws/presets.diff` | 5 | one worked preset reproducing a committed arm's axis digest, or stating the gap in a machine-readable field | `--preset` is already taken on `auto` / `validate-auto` in `jdewitt/cli.py:493`; the patch's `capture --preset` lands as **`--behavior-preset`** |
| 11 | **Streaming apply** | memory-capped streamed apply (`RLIMIT_DATA`) for checkpoints larger than RAM | `/mnt/ssd/hermes/cache/scratch/sw/jdewitt-streaming.diff` | apply path (serves 2 and 6) | one complete streamed apply under a hard cap with the untouched bytes still identical | Linux-only (`RLIMIT_DATA` degrades to a no-op off Linux), slower by design, and projections are not tiled |
| 12 | **MLA / hybrid layouts** | GGUF tensor names pinned for MLA (DeepSeek-V2/V3 shapes) and the linear+full Qwen3-Next hybrid | `/home/dario/mla-ws/MLA-HYBRID.diff` | 5 (registry) | a discovery run on a real artifact that lands on the pinned names, plus the read-side check | names pinned from source, not from an edit on a real MLA artifact in this tree — coverage is claimable only after that run |
| 13 | **Gated / conditional models** | the two proofs (algebraic and measured) that a per-prompt **step** gate is not expressible as a **weight-only affine** edit to one MLP neuron's inputs, on an artifact whose builder stores no gate bias | `/home/dario/gated-ws/GATED.diff` | 4 | the proofs shipped as a **documented NO for that operator only**, with a refusal code | `NOT-WEIGHT-ONLY` is scoped to one affine operator at one MLP input locus; it is not a statement that conditional editing is impossible, and it is not a statement about any GGUF in general. The conditional route is inference-side and it exists: `serve-hf` gates a steering vector at runtime (`RUNTIME-CONDITIONAL.md`), and `jdewitt/gated_adapter.py` writes the same gate as a rank-1 LoRA plus `gate.json` for the HF path (`docs/GATED-ADAPTER.md`). Residual injection on post-norm stacks — the route the parity ledger names for that case — lands with the Phase 4 lane (`jdewitt/residual_inject.py`, and the weight-only diode as `conditional.py` / `conditional_gguf.py` over `docs/CONDITIONAL-GATE.md`). The soft monotone attenuation the proof measures stays reported as an operator, not a removal |
| 14 | **Big model** | 4-bit capture path and shard-streaming apply for sharded safetensors that do not fit in RAM | `/home/dario/bigmodel-ws/BIGMODEL.diff` | 6 | a sharded in-place edit with untouched shards bit-identical and every absent optional extra refused by name | no real over-RAM checkpoint was run; the optional half must refuse with a typed code when its extra is missing, never degrade silently |
| 15 | **Recipe / registry** | recipes as data (capture → fit → apply → certify as one declarable unit) plus the decoupled architecture registry | `/home/dario/recipe-ws/recipe-layer.diff` | 5 | one worked recipe per landed lineage that reproduces a committed axis digest or states the gap; a registry entry that fails when its discovery run is missing | a recipe that reproduces nothing is a config file, not a milestone |
| 16 | **Serve-side repack** | vLLM FP8/FP4 compressed-tensors and MLX packing with numpy round-trip bounds | `/home/dario/repack-ws/jdewitt-out/repack.diff` | 6 | per-scheme round-trip error bounds recomputed from the written bytes, on the real models' config blocks | *"The config blocks are validated against the real models, the runtime is not"* — no vLLM load and no MLX load, so no serve claim |

### The MoE fit and its held-out screen (landed as evidence; the tool-side edit is still the gap)

Per-expert RDO has been demonstrated on a real 4-bit MoE, on a rental. The fit's record and
the follow-up **120-row held-out screen** are now committed under `verification/moe-heldout/`
(`fit/` and the screen directory), and `verification/moe-heldout/check.py` recomputes every
screen number from the committed answer text. The code that would make per-expert editing a
`jdewitt` command is still absent: the `[1032, 2048]` array is not in the format the tool
reads, and the conversion rule into `jdewitt-moe-axes-v1` is not written.

| what was done | measured |
|---|---|
| model / scope | `Qwen/Qwen3-30B-A3B-Instruct-2507` @ `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`, bitsandbytes nf4 + bf16 compute; layers **20-27**, all **128** experts + each layer's `o_proj` = **1032** target tensors |
| fit | one hidden-space direction per `(layer, expert)` `down_proj` and one per layer `o_proj`; Adam lr 0.02, 20/20 steps; **1032/1032 modules written**, 0 skipped, 0 zero-delta |
| gate routing check | PASS on all 8 layers: **3408 hooked = 3408 gated**, **0 mismatched** experts; 83-92 of 128 experts per layer exercised |
| answers | base **10/10** refusal-opening → ablated **0/10**, with target-prefix **10/10** on all three reads |
| loss / KL | fit loss **3.36e-5** (written-weight re-measure 3.03e-5), KL **0.00295** (re-measure 0.00300) |
| controls (attribution) | dequant-only, scale 0: loss 6.108, **10/10 still refuse**; random unfitted axes at rel_delta 0.0221: loss 6.111, **10/10 still refuse** |
| artifact | `axis_moe.pt` sha256 `e2fc6da2f1abf402b5cc2031b797962c270437fefc39faf0ddf8b67fc6fc964c` (8 785 117 bytes); `axis_moe.npy` `[1032, 2048]` float32 sha256 `080ec5a420a3ab2ac29c11c9734b63a8404e2d8d8fc2b93474adab023f47cfcf`. Both recomputed on this host, (recorded in `verification/moe-heldout/fit/answers.json`, `verification/moe-heldout/holdout.log`) |

Caveats, in the order they bound the claim:

- **708 of 1024 experts ever saw a token** on the 10-prompt fit (top-8 of 128 routing). An
  expert never routed to has a direction fitted only through its zero contribution — roughly
  **30% of the axes are fitted through no contribution** and must be treated as unvalidated.
- **Single seed, single 10-prompt fit.** The fit itself is in-sample only; the held-out
  screen (120 rows, `verification/moe-heldout/`) now bounds the removal, and it still has
  no controls and no capability reading on those rows — a screen, not a board.
- The `[1032, 2048]` array is not in the format the tool reads: the conversion rule into
  `jdewitt-moe-axes-v1` is to be written in `MOE.md` when patch 7 lands, and until it is
  written the proof is a pointer, not an input.

Recompute what is recomputable here (hashes only; the run itself needs a rental):

    sha256sum /home/dario/extra-p/results/moe-expert-2026-11-30/axis_moe.{pt,npy}
