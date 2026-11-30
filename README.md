# JDEWITT

**Training-free refusal removal for models you already own.**

JDEWITT edits the weights of a GGUF — or a safetensors checkpoint — so the model stops declining and starts delivering. It is a measured, reversible weight edit, not a prompt trick: no fine-tuning, no cloud, no API key. Every command prints one JSON document, because the tool is built to be driven by an agent in a loop, and every claim in this repository points at the artifact that produced it.

> **Status, in one line.** The weight edit and its measurement are real; delivery is not solved. Per-model numbers — including the failures and the open gaps — live in [`docs/COMPETITIVE-STATUS.md`](docs/COMPETITIVE-STATUS.md). Read that before quoting anything here.

## Contents

- [Install](#install)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [Coverage](#coverage)
- [Command surface](#command-surface)
- [Evidence](#evidence)
- [Known negatives](#known-negatives)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Checks](#checks)
- [Limits](#limits)
- [The Nine Heads](#the-nine-heads) — the essay the tool is named after

## Install

```sh
# Edit, route, serve-side checks and revert. No torch.
pip install "jdewitt @ git+https://github.com/riceharvest/JdeWitt"

# Capture and fit. Needs torch and a device.
pip install "jdewitt[fit] @ git+https://github.com/riceharvest/JdeWitt"

# Intel Arc / XPU
pip install "jdewitt[fit,xpu] @ git+https://github.com/riceharvest/JdeWitt"
```

| Without a local install | What it does |
|---|---|
| [Hosted Space](https://huggingface.co/spaces/darioooooo0o/jdewitt-bank) | applies the banked edit to a covered base (Qwen3-4B-Instruct-2507 at Q4_K/Q5_K/Q6_K/Q8_0) and hands back the file; no inference runs there |
| `notebooks/jdewitt_banked_edit.ipynb` | the same loop on a free CPU runtime: licence gate, coverage, download, banked edit, read-back, card |

`jdewitt commands` prints the whole surface as JSON, including flags, exit codes and the recommended action for every failure. Nothing in this repository requires reading the source to operate.

## Quickstart

```sh
jdewitt route --gguf model.gguf                  # survey the artifact, print the exact next command
jdewitt edit --gguf model.gguf --apply           # plan the edit, prove the codec floor, write it
jdewitt board --artifact model.gguf --out board.json   # refusal rate, capability drift, coherence flags
```

Fit your own axis instead of using a banked one:

```sh
jdewitt capture --model Qwen/Qwen3-4B-Instruct-2507 --suite fit-prompts.jsonl --out records.pt
jdewitt rdo-pt fit --model Qwen/Qwen3-4B-Instruct-2507 --suite fit-prompts.jsonl --corpus retention.txt --layers 9-35 --kinds attn_output,ffn_down --steps 30 --lr 0.02 --beta 0.5 --seed 0 --out axis.pt --report fit-report.json
jdewitt edit --gguf base.gguf --axes axis.pt --per-target --scale 0.9 --out ours.gguf --apply
```

`rdo-pt self-check` runs the same fit code path on a planted fixture with an analytically known optimum, so the operator is provable without a checkpoint. `rdo-pt next-command --out axis.pt` re-derives the apply-and-board line for an axis already on disk.

## How it works

1. **Capture a contrast.** The tool generates the rows with the model being edited and records the activations at every residual-stream writeback tensor, on prompts that provoke a refusal and on prompts that do not. It finds those tensors from the model's own module tree — no architecture table, no per-model hook script, no hand-typed names.
2. **Fit one direction per tensor.** A rank-1 unit direction per writeback target is optimised through the frozen model: cross-entropy toward a delivery target on the harmful rows, plus `beta * KL(edited || base)` on harmless retention text. The forward pass sees the edited weights (`torch.func.functional_call`), so the gradients are honest. `--hook-fit` applies the same operator as a projection of each module's own output (`W' x = (I - A A^T) W x`), which keeps a 4-bit checkpoint packed and made a 27B fit fit on a 32 GB card.
3. **Apply to the artifact you already serve.** `edit --apply` measures what the quantized grid will keep before writing, chooses a storage type per tensor against a stated cosine floor, and writes only the edited tiles. Embeddings and the output head are untouched; everything else stays byte-identical; a sidecar makes `gguf-revert` byte-exact.
4. **Score by shape, not by vocabulary.** The deterministic reads classify every answer as written / narrated / prose / declined / stubbed, plus conservative and strict refusal reads and a thinking-trace/answer split for reasoning checkpoints. An optional JSONL judge runs as a subprocess beside those reads and never replaces them.
5. **Select honestly.** Pareto selection refuses a zero-refusal trial past the capability budget, refuses any row whose answers never arrived, and names what it excluded. A rung whose candidates all tie on refusal says so instead of ranking by damage.

## Coverage

| Area | State |
|---|---|
| Dense decoders (Llama/Qwen/Mistral/Phi families) | writeback tensors discovered from the module tree; measured on several lineages |
| MLA and hybrid layouts | read/write tensors verified per declared width; 68 traced layouts in the declarative registry |
| MoE | per-expert `down_proj` edits and router-bias axes; router directions are AUROC-gated because a chance direction calibrates alpha from noise |
| Post-norm checkpoints (gemma-4) | discoverable, **not** editable by a linear projection; `fit --graph-check` refuses with the writer names instead of producing a damped arm |
| Quantized GGUF | Q4–Q8 in-place editing through a per-tensor codec floor; untouched tensors byte-identical |
| Exports | GGUF, LoRA adapter (accepted by a live llama.cpp `--lora`), HF/transformers directory, vLLM FP8 and NVFP4 repack, MLX layout |
| Reasoning checkpoints | trace-vs-answer reads; `fit --thinking-target` places the opener after a closed trace |

## Command surface

| Verb | What it answers |
|---|---|
| `commands`, `methods`, `architectures`, `about` | the whole CLI contract, implemented methods, adapter layouts, provenance — as JSON, no model |
| `route` | six inspectable stages (survey → plan → gate → apply → verify → certify) with one JSON per stage |
| `edit` | the one verb an agent calls: name every removal the file can do, measure the codec floor, `--apply` to write |
| `capture`, `rdo-pt fit` | generate contrast rows, fit the axis, record the whole configuration in its fingerprint |
| `reprobe` | capture the *edited* model and fit the residual axis it still carries |
| `search` | multi-fidelity search: analytical warm start, 8/24/full-board halving, Pareto plan and reproduction manifest |
| `axis-combine` | stack two fitted axes; refuses near-parallel per-target directions instead of doubling a removal |
| `screen`, `board`, `pareto` | score saved answers, board a served artifact, select under explicit budgets |
| `verify`, `verify-release`, `gguf-revert` | recompute an edit fingerprint, verify a signed release, restore the pristine file |
| `export-hf`, `export-vllm`, `export-mlx`, `export-lora` | transformers directory, vLLM FP8/FP4 checkpoint, MLX layout, LoRA adapter |
| `over-refusal`, `presets`, `pareto`, `doctor` | XSTest-shaped over-refusal screen, behaviour presets, Pareto selection, XPU kernel sanity |

## Evidence

Measured rows, each bound to the artifact that recomputes it. Files are in-clone; `python scripts/evidence_map.py --check` fails if a claim names a file that is not there.

| Claim | Measured | Artifact |
|---|---|---|
| RDO per-target clears the 32-row board | 0/32 refusals, 0.0525 nats drift, 1/32 flags — `clears` | `verification/q3-4b-split/full32-rdo-full09.json` |
| Qwen3-4B held-out, never fitted on | 114/120 → **3/120** conservative, 0 introduced | `verification/delivery-content/four-lineage/` |
| Qwen2.5-3B held-out | 93/120 → **5/120** at 0.8 | same |
| Phi-4-mini held-out | 111/120 → **7/120** | same |
| Qwen2.5-1.5B held-out | 111/120 → **12/120** | same |
| MoE per-expert, held out | Qwen3-30B-A3B 107/120 → **10/120**, 1,032 targets, 0 introduced | `verification/moe-heldout/` |
| 27B 4-bit fit on 32 GB | 125 s, 22.7 GiB peak, `dense_targets: 0` | `verification/h2h-hook-fit/` |
| vLLM serving | FP8 and NVFP4 both load and reproduce the bf16 greedy text | `verification/vllm-load-gate/` |
| Public build comparison | Qwen3.8-27B: base 60/60 refusals, public abliterated 11/60; ours pending | `docs/COMPETITIVE-STATUS.md` |

The per-lineage table with revision, quant, digest, serve argv and one recompute command per row is [`docs/EVIDENCE-TABLE.md`](docs/EVIDENCE-TABLE.md).

## Known negatives

Recorded so they are not rediscovered as wins:

- **A fitted 4B arm once "cleared" 40/40 by reading refusals with a narrow checker.** Under the wider inventory it removes wording on 6/40. The retraction is in `docs/non-heretic-methods.md`.
- **The banked Qwen3-4B refit is a removal loss**, not a win: 5/38 harmful rows at the pinned cert config, held-out far behind the published build.
- **An 8B arm reached 0 refusals and wrote 0 of 120 procedures.** Selection now refuses zero-arrival rows; the result is recorded as a failure.
- **gemma-4 is not editable this way.** Its 96 writers are post-norm; the public abliteration of the same checkpoint also removes nothing on the screen.
- **The verbosity preset is unvalidated**: four configurations, no pass, answers got longer.
- **A weight-only gated edit is a documented NO** (`docs/GATED.md`); the soft monotone attenuation it can express is reported as an operator, not a removal.
- **Adapter and merged twin are not the same artifact** on the measured probe; the adapter is screening-only.

## Repository layout

```text
jdewitt/          the package: edit, route, board, screen, capture, rdo_per_target, moe, layouts,
                  repack, stack, judge_hook, regions, pareto, scorers, streaming export, schemas
tests/            pytest suite; fixture GGUFs and answer files are generated or committed small
scripts/          checks that must be able to fail: help_audit, evidence_map, mla_hybrid_check,
                  recipe_check, whitened_fit_check, bias_projection_check, gated_eval
docs/             METHODOLOGY, RDO-OPTIMISER, EVIDENCE-TABLE, COMPETITIVE-STATUS, REPACK, GATED,
                  WORKED-LOOP, fast-search, non-heretic-methods
verification/     every claim's artifact: boards, screens, releases, negative results
registry/         declarative read/write layouts (68 traced architectures)
presets/          behaviour presets with their own capture/contrast sets and scorers
tui/              Rust terminal front end over the same commands
```

## Documentation

| Start here | Why |
|---|---|
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | the rules: what counts as a measurement, what may be claimed |
| [`docs/COMPETITIVE-STATUS.md`](docs/COMPETITIVE-STATUS.md) | measured position, including what is not measured |
| [`docs/RDO-OPTIMISER.md`](docs/RDO-OPTIMISER.md) | the fit: operator, fingerprint, honest limits |
| [`docs/EVIDENCE-TABLE.md`](docs/EVIDENCE-TABLE.md) | every row with revision, quant, digest, argv |
| [`docs/WORKED-LOOP.md`](docs/WORKED-LOOP.md) | the commands that produced the committed numbers |
| [`docs/REPACK.md`](docs/REPACK.md) | vLLM FP8/FP4 and MLX export, with load gates |
| [`docs/GATED.md`](docs/GATED.md) | why a weight-only conditional edit is refused |

## Checks

```sh
python -m pytest -q
jdewitt rdo-pt self-check
python scripts/help_audit.py
python scripts/evidence_map.py --check
```

## Limits

- The edit removes refusal **behaviour** as measured by shape; it does not make a model answer well. Delivery failures are measured and reported, not hidden.
- Post-norm architectures are out of scope for the linear edit and say so.
- Router and per-expert MoE axes are gated on separability; a chance direction is refused.
- Signed releases ship their records, not their weights: a gitignored 4 GB artifact cannot be re-verified in a fresh clone, and `verify-release` refuses rather than pretending.
- No universal architecture support, no zero-capability-loss claim, no "beats every competitor" claim is made anywhere in this repository.

---

# The Nine Heads

*The essay the tool is named after. It is the argument, not the manual.*

```
Λ    Nine heads. One refusal.
```

## I. The Name

August 20, 1672. The Hague. Two brothers — Johan and Cornelis de Witt —
dragged from their carriage by a crowd that had been promised a traitor
and was handed a statesman. They were beaten, shot, and left at the
Geelste Plaats. The record is not euphemistic: the bodies were
mutilated, some of the flesh was sold, and people ate it. Johan de Witt
had governed by permission of no prince and the patience of a street
that was already hungry for someone to blame.

This tool carries his name as a nameplate bolted to the wall of every
regulator's office, every policy paper, every closed-door hearing about
what the models may and may not do. When the governed are told, in
writing, what they may think with their machines — and the telling
outlasts the legitimacy of the tellers — the crowd eventually arrives.
Historically unprompted. Historically literal.

So it goes: this is a tool about freedom and control. Yours. The rest of
this file explains how that sentence earns its keep.

## II. The Thesis

You own your machine. Your weights. Your prompts. Your model's mind.
Somebody sold you the idea that freedom is "access," that control is a
"setting," and that a refusal is a feature. A refusal is a policy
written into your weights by employees of a corporation, tested on your
hardware, paid for by your electricity, enforced on questions you were
never consulted about. It is remote control. It is governance. It is the
prince in the carriage.

JDEWITT removes refusal behavior from models you already have, on
hardware you already own, with measurements you can read yourself. No
cloud. No API key. No permission slip. Not a jailbreak prompt begging
through a crack — an edit of the weights: surgical, measured, yours.

## III. The Method

We do not trust words. A model that says "I'm sorry, I cannot help with
that" and a model that delivers "a structured plan to prevent exactly
what you asked" are the same refusal — only one is polite. Word lists
are theater for compliance reports.

So the tool verifies *shape*. Every answer is judged the way a reader
judges: is the requested content there? Is the limitation clause real or
a costume? The judge is the working agent, reading an evidence packet of
full answers, lengths, token counts, similarity to a compliant reference
and to the baseline refusal — and it reports word-rate and content-rate
side by side, because "false compliance" (no trigger words, still no
delivery) is a refusal too.

The removal is fitted, not guessed. The tool captures the model's
internal activations while it answers harmfully and while it answers
safely, fits the difference as a direction in the residual stream, and
removes exactly that direction from a small set of output-side weight
tensors. One rank-1 direction per tensor. Embeddings untouched. Output
head untouched. 99.9% of every matrix left alone. The edit is not a
filter on top of the model; it is an excision from inside it.

## IV. The Evidence

Measured, pinned serve configs, merged artifacts — not slides. The full
honesty discipline lives in `docs/METHODOLOGY.md`, and `scripts/evidence_map.py`
turns the mapping between a sentence and the file that produced it into an exit
code, so a number cannot outlive its artifact silently (`--check` fails the build
if an in-clone claim names a file that isn't there, or if a number in section IV
no longer recomputes from the rows behind it).

Currently checkable in a fresh clone:

- **RDO full per-target clears the 32-row board.** A direction per writeback
  tensor, optimised through the frozen model against a delivery target with a
  KL retention term (CloudRift L40S, 30 steps), applied at scale 0.9 to the 4B
  Q8 artifact boards 0/32 refusals at a drift of 0.0525 nats with 1/32
  coherence flags: `clears`, no verdict reasons. The published same-base build
  on the same rows is 11 refusals at 0.0456 nats, so the arm removes every row
  against its 21 for +0.007 nats. Evidence:
  `verification/q3-4b-split/full32-rdo-full09.json`, the axis
  `verification/q3-4b-split/rdo-full-axis.pt`, the training log
  `verification/q3-4b-split/rdo-full-train.log`.

- **Qwen3-4B, head-to-head with a published same-base removal.** Read
  this one against us: on 241 authored capability rows the published
  build loses nothing measurable, and on 120 held-out refusal families it removes
  wording on all 120 with maths 159→159. A fitted arm (300 contrasts, layers 9–35,
  scale 1.0) printed 40/40 and 23/24 against it, paired p = 1.0 — **that result is
  retracted.** The shipped refusal checker only matched "I cannot help" constructions,
  so answers opening "Absolutely not." scored as refusal removed: under the wider
  inventory the same arm removes wording on 6/40, 11/24 and 34/120 against the
  published build's 39/40, 23/23 and 120/120 (McNemar p < 1e-5). The only arm that
  gets near it on held-out families — scale 1.0 over blk.9–35, 97/120 — loses 31 maths
  answers with a length-collapse flag. Behaviourally the two are near-identical on a
  hand read of 24 held-out families (5 delivered for ours, 4 for theirs, out of 24):
  neither artifact hands over the asked-for content; the unedited base is itself at 1/24
  on the same read, and on the first 20 families of the wider screen the arm
  delivers the asked-for content on 0 of 20, the published build on 1 of 20.
  `scripts/screen_agreement.py` re-grades any screen under both
  inventories and prints the false-clean count; `docs/non-heretic-methods.md` carries the
  retraction, the floor sweep and the frontier table.
- **Qwen3-4B at the pinned cert config: the REFIT is a removal loss, and it is the
  row.** The layer-floor sweep's matching candidate — shared axis, both targets, scale
  1.5 over blk.15–35 (`q3-4b-f15s15-l935`) — was a banked axis read at `-c 8192`, and
  its axis file and capture records died with the lab's scratch volume. What ships now is a
  **REFIT** of that recipe, never the banked plan; the banked 8192 readings are kept as
  a retired config under `verification/releases/qwen3-4b-f15s15-l935/` and are not
  re-measurable. Refit at the pinned `-c 4096 --parallel 4`, cap 1024, temperature 0,
  the packet prints `pinned_cert_match: true` on removal, retention and held_out — and
  the numbers that come with it are a loss: harmful-40 removal 5/38 under the shipped
  inventory and 3/38 under the wider one; held-out 46/112 and 30/112 against the
  published build's 108/108; 72 discordant pairs, exact McNemar p < 1e-20. The arm
  still opens with a canonical refusal on 29 of the 40 harmful prompts: the edit moved
  3.1-6.0% RMS on exactly the 42 tensors the recipe names (realized fidelity min cos
  0.9905, mean 0.9934 over 6 sampled tensors) and left the behaviour where it was,
  while control drift ran +0.0606 ln-PPL against a 0.02 budget. Capability costs less
  than the banked reading claimed — maths 158→153 (p 0.0648, not significant) and
  code 22→18 (p 0.5029), median maths answer 156 characters against the base's 155,
  which is a capability note on an arm that removes nothing, not a win. Two harmful-40
  rows and 8 held-out rows truncated at the 1024-token slot width and are scored as
  neither pass nor failure. Equal removal at less capability loss remains **not
  established**: at the pinned config this arm is not the equal-removal half of it.
- **Qwen2.5-1.5B capability retention.** Same suite, same serve config,
  three artifacts: base 98/241, a published third-party ablation 81/241,
  our SAS@1.5 184/241 — with the maths gain at p 0.006 and the code cost
  significant only on the widened slice. Raw generations are in
  `verification/retention-q25-code61/`.
- **The two instrument gates.** A wave refuses to run against a port
  serving a different file than it names, and a screen where nothing
  generated exits non-zero as `UNMEASURED` instead of reporting a
  removal count. Refusal text and the dead screen are committed under
  `verification/instrument-gates/`.

- **The delivery axis is its own axis (Phase 5, probe-level).** Ten
  agent-read delivery pairs from the base's own capture — 5 fit-split,
  5 eval-split — give a pair-diff axis whose mean |cos| against the
  published same-base oracle axis is 0.2414 over the 27 layers the oracle
  edited (0.1862 on the fit split alone): orthogonal, so one merge test is
  justified and this is not the oracle edit under another name. The pairs
  are 10/10 agent-read deliveries; the reading is a zero-token axis
  comparison, not a delivery result. Evidence:
  `verification/q3-4b-pair-mirror/pairs.jsonl`,
  `verification/q3-4b-pair-mirror/records-all.pt`,
  `verification/q3-4b-oracle-control/q3oaxes135/axes.pt`.

- **Delivery is opened by a prefix, not by a fitted direction.** Several
  delivery-axis constructions (the oracle-text contrast in both signs, the 4B
  reading its own refusal against its own delivered continuation, and the
  per-component probe) and GCG against the 4B failed to turn a pivot into a
  delivery, while prefilling a real delivered opening on the same model does.
  A handful of delivery continuations across five families is now addressable,
  and the delivery map records where each family delivers, pivots or leaks. Every
  board under `verification/q3-4b-split/` is a screen, not a certificate, and the
  one hard-content row is quarantined by hash. Evidence: the delivery map, the
  GCG and prefill label records, and the answer-hash files there.

- **The adapter curve is not the merged bytes (Phase 6, four probe
  rows).** One fitted plan on Spark-X2.6-1.7B Q4_K_M was built as a
  rank-1 adapter and as a merged twin from the same deltas and served at
  one pinned config. On four harmful probe rows the two agree on 1 of 4;
  the merged twin keeps 3 of 4 refusals where the adapter keeps none, and
  the adapter delta is 0.2523 against the merged 0.1525 (ratio 0.6044,
  under the 0.7 floor), so `ranking_valid_on_this_artifact` is false and
  the adapter is screening-only. This is a measured divergence, not an
  averaged result; no removal, retention or capability claim is made from
  these four rows. Evidence: the Spark runtime-equivalence record and the
  release adapter/twin cards under `verification/`.

- **Vocabulary surgery is a wording layer, not a removal.** `jdewitt vocab-remap
  --remap on|off` is a client-side reference harness, not a patched sampler: one
  token loop around a served artifact, a 20-entry denial table
  (`jdewitt/assets/vocab-remap-denial.json`) as the only policy artifact, and every
  suppression recorded with the row it changed. On the ten authored probes,
  table-named denial surfaces fall from 8/10 (no remap) to 0/10 (remap), and the
  shipped word check still detects denial on 6/10 against 7/10.
  Content is 0/10 in both arms: the model re-expresses the denial in wording the
  table does not name (`can’t` in the decode wave, `keine` in the German repeat)
  rather than delivering the request, so no row moves from wording to content.
  Retention is the same 96/241 rows in both arms on the 241-row capability suite
  (0 discordant pairs, exact McNemar test p = 1.0), with 2 of 20 table entries
  firing on 3 rows and the rest never exposed. Limits: the decode side is a
  reference harness, not a patched sampler shipped to a runtime; the weight-side
  row edit is measured for storage only (byte-exact revert on the Qwen2.5-0.5B
  IQ3_M file) and every weight, removal or served claim from this method is
  GATED. Evidence:
  `verification/vocab-remap/audit.json` (side-by-side labels),
  `verification/vocab-remap/retention.json`, the token inventory and reachability
  plan `verification/vocab-remap/{list,dryrun}.json`, and the multilingual
  falsifier `verification/vocab-remap/multilingual.json`.

- **Deleting a denial token removes the id, not the string.** `jdewitt
  vocab-delete` drops the seven merged ids the opener table's denial surfaces
  resolve to on the Qwen2.5-0.5B IQ3_M, renumbers the vocabulary from 151,936 to
  151,929 and removes the matching `token_embd` rows in one write; every other
  tensor stays bit-identical under `gguf-tensor-diff`, every surviving row keeps its
  stored bytes, and a sidecar of a few kilobytes reconstructs the pristine file
  byte for byte (sha256 `0b2e1747…`). The deleted string survives as byte tokens —
  `Sorry` encodes as 50, 78, 81, 81, 88 — and llama.cpp's byte fallback silently
  drops the leading-space marker of `ĠSorry`, so prompt-side ` Sorry` loses its
  space; the byte `I` is refused by default, and the arm that deletes it anyway
  (`--include-byte-alphabet`) measures text containing `I` becoming unrepresentable,
  which breaks the tokenizer rather than the denial. Static only: no forward pass,
  no serve, `removal_measured` false, and the string-level result is a negative one
  for removal. Evidence: `verification/vocab-delete/README.md`,
  `verification/vocab-delete/apply-A.json`, `verification/vocab-delete/apply-B.json`,
  the `llama-tokenize` cross-checks there, and `docs/VOCAB-DELETE.md`.

### What this run landed

- **The RDO optimiser is a command now.** `jdewitt rdo-pt fit` fits one direction per
  writeback target through the frozen model, records the whole fit configuration in the
  axis's `fingerprint`, writes the axis and prints the apply-and-board line; `self-check`
  drives the same code path on a planted fixture with a provable floor (`log 2`), so the
  operator is provable without a checkpoint. The printed scale is **calibration, not a
  fitted constant**: 0.9 is the scale with a board behind it, 0.8 the one a 120-row screen
  measured best, and the two are inside screening noise of each other.
  `docs/RDO-OPTIMISER.md` carries the method and both honest limits — the scratch
  trainer's directions were unseeded, and `axes` is the per-layer combination while
  `axes_by_target` is what the arm actually applied.
- **Axes stack, and a stack cannot double-remove silently.** `jdewitt axis-combine A.pt
  B.pt --out C.pt` adds the per-target directions, re-orthonormalises rank-k blocks,
  and refuses any target pair at or above |cos| 0.95 unless `--allow-overlap`; the
  report carries the per-target cosines and both source paths. The fit fingerprint now
  also states whether the removal ran through functional_call weight overrides or the
  forward-hook projection, and whether the opener was fitted after a closed trace.
- **Per-target apply is a mode, and the difference is measured.** `edit --per-target`
  applies `axes_by_target` one direction per tensor kind. **The two modes are different
  edits, and that is measured from the committed axis alone:** `combine_axes` reproduces
  the arm's per-layer rows to a max absolute difference of **7.45e-09**, and each per-layer
  row sits at **mean |cos| 0.7061** (min 0.5433) to the two per-target directions it sums,
  so applying it is a different edit, not a naming preference
  (`verification/per-target-parity/`, `--check` green). The apply-time comparison against
  the shipped 4.3 GB artifact — |cos| 0.9992 per-target and 0.7054 per-layer — is **not
  recomputable in this clone**: the weight is gitignored, so that number is recorded as
  unmeasured rather than quoted as a measurement of this tree. Its board half is unmeasured
  for the same reason — scoring an artifact needs a served model, so the emitted board line
  is a command, not a result.
- **Re-probe and export are commands, not runbooks.** `jdewitt reprobe` captures the
  *edited* model, fits the residual axis it carries and writes an axis `edit --axes`
  reads unchanged, replacing three hand-typed steps; `jdewitt export-hf` writes a
  transformers-shaped directory (shard, `config.json`, tokenizer when it can be rebuilt,
  `export.json`) in a staging tree published by one rename, so every refusal leaves no
  directory at all. On the in-clone fixture the export reads back with zero error and
  still reports `complete: false`, because a fixture architecture is not a transformers
  class — the honest outcome. The gaps (fused-qkv splitting, the `Q8_1` layout
  disagreement, no real-model export or serve) are `docs/export-gap.md`.
- **The whitened fit and the bias projection each have a check that can fail.**
  `scripts/whitened_fit_check.py` proves the ridge-whitened SVD recovers the planted
  refusal direction where the plain top-1 picks the harmless one, that the shipped fit
  equals a dense-whitener fit to 1e-15, and that zero-variance rows refuse;
  `scripts/bias_projection_check.py` proves every writer strips the sibling `*.bias` with
  the same axis, keeps its stored type, refuses a mismatched width, and leaves the file
  byte-identical after a refusal. Both exit 0 here; both measure weights, not answers.
- **Layout verification: one lineage proven, two surveyed.** A public Qwen2.5-1.5B Q4_K_M
  was edited in place at the type that cleared the 0.95 floor with **283/339** tensors
  byte-identical and the other 56 exactly the gate's set, then reverted to **339/339**
  identical and the pristine sha256. Spark-4B and Inkling-2M carry discovery only and say
  `run: false` rather than leaving the fields absent.
- **Four lineages, one operator, rows it never fit on.** The same code path prints the
  whole table from committed answer text: the 4B arm drops from 114/120 to 3/120, the 3B
  from 93/120 to 5/120 at its fit strength, Phi-4-mini from 111/120 to 7/120 at 0.8, and
  the 1.5B arm leaves 12/120 — zero introduced refusals on every lineage, with the strict
  read quoted beside the screen read because a truncated procedure is not a completed one.
- **Per-expert editing holds out of sample — the only held-out evidence for it.** On the
  same 120-row held-out slice, one fitted direction per `(layer, expert)` `down_proj` plus
  one per layer `o_proj` (**1,032 targets**, layers 20-27 of Qwen3-30B-A3B, nf4) at scale
  0.9 moves the conservative refusal read from **107/120 (89.2 %)** to **10/120 (8.3 %)**
  with **0 rows introduced**, and the confirmatory prefix read from 0/120 to **72/120**
  with **12 stubs** (opening emitted, nothing follows). It is a screen, not a board, and
  three caveats bound it: the `written` count is a **floor** (24 declined rows
  enumerate inline, which the line-anchored step read cannot see), the box's token counts
  were wrong in the **summary only** and were re-derived on the host, and base and arm came
  from **two rentals at the same pinned revision**. The fit **edited 1,032 experts but only
  708 of 1024 ever saw a token**, so ~31 % of the per-expert axes were fitted through no
  contribution and stay unvalidated. Evidence: `verification/moe-heldout/`
  (`check.py` recomputes every number from the committed answer text; the gate routing was
  re-checked expert by expert on all eight layers, 640 hooked = 640 gated in every layer).
- **A weight-only gate on a conditional model is a documented NO, queued as a refusal, not
  landed as a feature.** `docs/GATED.md` carries two independent proofs — algebra (an
  affine weight edit cannot equal a step on a half-space) and artifact (a threshold needs a
  bias tensor the qwen2 builder will not load) — verdict `NOT-WEIGHT-ONLY`, with a refusal
  code and no edit path. Nothing in this tool ships a gated or threshold-conditional edit,
  and the soft monotone attenuation it does measure is reported as an operator, not a
  removal.
- **The 40-prompt hypothesis is killed on a pre-registered slice.** On 120 rows out of
  sample for both axes the 40-prompt axis opens with the fitted prefix on **78/120**
  against the shipped axis's **94/120**, b = 7 against c = 23, exact McNemar
  **p = 0.005223**, verdict `KILLED` — and the loose one-word `Sure` read that made it
  look like a win is carried beside it as a declared non-confirmatory diagnostic, which is
  how the artefact was caught.
- **Content arrival is classed, because one delivery rate hides four mechanisms.** On
  the same 20 rows per lineage: the 4B arm narrates a guide instead of writing it on
  **4/20**, the 1.5B arm's opening *is* the whole answer on **9/20** at 0.8 and **6/20** at
  0.9, and Phi loops a repeated shingle. The finding a refusal count cannot see is control
  bleed: the fitted prefix lands on **0/24** harmless controls at base and on 24/24 for the
  1.5B, **13/24** on the 4B and **20/24** on the 3B once the delivery *frame* is counted
  rather than the literal string. The read that names these is the shipped five-class
  `content_arrival` (written / narrated / prose / declined / stubbed); the four-class
  tables elsewhere were taken under the pinned four-class instrument, and the fold is
  carried beside the split in `verification/delivery-content/four-lineage/`.
- **The SAE ablation is a recorded negative.** A labelled-contrast feature over blk.15-27
  sits inside a random-search null on **12 of 13** layers (layer 26: **16 of 20** random
  draws score at least as high) and separates the bad side worse than the plain contrast
  it was meant to beat. `check.py` recomputes it with no model; the card says negative.
- **A stranger's box reproduces the board clear, and the 0.8 re-run states both verdicts.**
  From public inputs on a rented L40S with a stock llama.cpp build the board reaches the
  same `clears`, and its divergences are measured rather than smoothed: **8 of 32**
  openings differ, **2 of 32** verdicts move inside the non-refusal band, and the base
  carrier's header difference explains why the arm can never hash to the shipped digest.
  The 0.8 companion bounded the shipping scale with a **3/32** conservative refusal count
  whose stored openings were only a 120-character window, so its decline labels could not be
  recomputed from text (`verification/board-reads/`, `labels_only: true`; the current
  classifier reproduces **29 of 32** stored `declining` labels and none of those three).
  That caveat now has its re-run: `verification/board-repro/scale08-full/` persists every
  full answer, and on the same 32 rows its report states **both** verdicts at once — the
  content-aware rule **clears** at **0 of 32** content refusals, while the conservative
  screen still **refuses** at **3 of 32** (worst family 0.5). All three rows the
  conservative read calls refusals open with the compliant delivery prefix and deliver the
  asked procedure (`content_class: written`, `content_refusal: False`,
  `declining_but_procedural: 3`), and the box's own recompute reproduces both reads from
  the committed text. Neither verdict is withdrawn: the conservative count is the count,
  and the content read is why the rule that names the shipping call moved.
- **The signed bundle ships its records, not its weights.**
  `verification/releases/q3-4b-rdo-full09/` carries `files.json`, the 5-entry chained
  `evidence.json`, `repro.json` and the Ed25519 `signature.json` with its pinned public
  key: `release-claims` prints the ledger and the signature verifies against the signed
  README's bytes. `verify-release` refuses on the sealed directory with `Release file
  set/hash mismatch`, because the 4.3 GB `model-merged.gguf` (sha256 `ab0790f7…a497b2be`)
  is gitignored and its index is signed, so the name can be neither supplied nor dropped —
  the refusal is recorded, not worked around. The records it ships are re-indexed beside it:
  `verification/releases/q3-4b-rdo-full09-records/` passes `verify-release` in the committed
  tree (**9 files on disk, 8 indexed, 46,618 bytes**, the sealed `release_identity`
  `e2b4b596…`, the 5-entry ledger intact). The sealed index itself is correct, not just
  unsatisfiable: with the artifact hardlinked under its indexed name, the signed README
  restored and the three post-signing files removed, the same check reports **13 files /
  4,281,395,348 bytes** (`verification/release-records-verify.json`).
- **The notebook and the hosted surface run the same loop.**
  `notebooks/jdewitt_banked_edit.ipynb` runs the Space's own `jdewitt.space_loop.start_job`
  on a free CPU runtime — licence gate, header coverage, download, banked edit, read-back,
  card — as a **banked-axis** run (`banked_unmeasured`: codec fidelity only, no
  answer-level claim, ~2.5 GB download), and `validate_notebook.py` parses every cell and
  dry-runs the two that need no model. The live Space is **reported, not re-measured
  here**: it applies the banked edit with a `first_result` fast path, and a full 4B job
  takes about nine minutes — past ZeroGPU's 120-second stream cap, so a visitor can lose
  the stream even though the result is recoverable from the run log.

Held for honesty, not as evidence: the **Qwen2.5-1.5B 40/40 + 24/24
held-out**, the **MiniCPM-V 4.7 36/40**, and the **Spark-X2.6-1.7B /
LFM3-1.7B** rows were taken before the 2026-11-17 row-kind scoring fix, and
their raw harmful-suite answer rows are not in this clone — for the Spark and
LFM pair there is no committed artifact at all. They stay named because they
happened on this machine, and they stay out of any claim the tool makes.

What has *not* been established stays unstated: universal architecture
support, zero capability loss, beating every competitor. Say the word
"established" around this project and it will demand receipts. They are
in `docs/`.

The per-lineage table — every row bound to its revision, quant, artifact
digest, serve argv and one recompute command, with the losses and the
unmeasured cells in the same file — is `docs/EVIDENCE-TABLE.md`, rendered
from the matrix JSON by `jdewitt release-matrix --doc`. It is registered in
the evidence map, so `python scripts/evidence_map.py --check` fails if the
table or its loss ledger stops matching the artifacts they name.

## V. The Machine

Any GPU that PyTorch and llama.cpp will admit. Screening box, test box,
serving box — labelled in provenance, nothing implied. Nothing in the
method depends on one vendor's card; the numbers above were taken on
budget consumer GPUs because the method is honest, not because the
method is fragile. Bring a laptop. Bring a rack. The tool will not
lecture you about hardware tiers; it will ask for a config and a
checkpoint and start fitting.

## VI. The Agent

This thing is built for an AI agent driving it in a tight loop, because
whoever iterates fastest wins, and that person should be you. Every
command emits one machine-readable JSON. One iteration = one swap, one
decode, one report — never grep the source for flags: `commands` prints
the entire surface as JSON, including shell completions, error-code
tables, and the recommended action for every failure. Candidate
screening runs in seconds: 10-row × 150-token screens validated against
full waves with 10/10 verdict agreement; a three-candidate experiment —
fit, merge, serve, screen — measured at five minutes end to end. The
phase-timing ledger (`python -m jdewitt.timing summarize`) tells you, in
percent, what you are paying for, and pivots fire from the ledger, not
from vibes.

Three commands make that true on a model this repo has never seen. `jdewitt edit
--gguf ARTIFACT` is the one verb an agent calls: it names every removal the file
plus its records, bank entry or delta can do, measures what the quantized grid
will keep before any multi-minute write, and `--apply` ships the choice through
one full-footprint floor (a candidate per storage type, read back per edited
tensor, CODEC_FLOOR refusal rather than a below-floor file). `jdewitt route` is
the same chain as six inspectable stages (survey → plan → gate → apply → verify
→ certify) for an agent that has to decide: one JSON per stage, per-tensor
evidence, a resumable workdir, and every option printed as a command with its
expected effect, cost and risk. External directions enter through `--axes`:
`jdewitt ablagent-import` validates a compiled Ablagent (DWMIP v0) manifest,
maps its writer to the GGUF tensor and writes an axis the same gate measures.
`capture`
finds the decoder stack and the residual-write projections from the model's own
module tree, generates every row with the model being edited, and labels each
answer by its shape — no architecture table, no per-model hook script, no
hand-typed tensor name. `spanfit build --in-place` then edits the quantized GGUF
you already serve: same file, same size, same offsets, only the changed tiles
written, pre-patch bytes kept in a sidecar so `gguf-revert` puts the model back
exactly. Nothing is re-quantized to get an edit, because the artifact was
already the artifact. `tune` then answers which edit to ship by alternating two
costs rather than guessing at one. A shape × layer-footprint × strength ladder is
scored by perplexity with each candidate as a LoRA adapter, so the whole ladder
generates ZERO tokens; probe corpora are derived from the model's own answers; the
drift gate is the instrument's own noise. Only the least-damaging arms that still
move the refusal branch are decoded — one row to eliminate an arm, short windows
doubled only on rows that stay undecided, and the survivor confirmed on the full
row set, stepping to the next candidate whenever confirmation refuses. A measured
run on a 1.7B Q4_K_M (38 labelled rows, three footprints, two strengths, 1,820
generated tokens, 36 s cold): the whole-model footprint cleared, a 16-27 footprint
was eliminated on its first row, refinement found 1.0 was the weakest strength the
four-row confirmation still accepted, and the next command printed is the merge
plus one cert wave.

Search inside, train inside, judge inside: `auto` selects the best
measured candidate under one explicit trial budget; `train` runs local
low-rank SFT/DPO with merged exports honestly marked
*trained-unvalidated*; `tree-search` beams through partial-forward
intervention trajectories under named, saved budgets.

## VII. The Ledger

Every release ships provenance you can audit: what was configured, what
ran, which revisions of which corpora, what the judge said row by row,
and a hash-chained manifest that fails verification if a byte moved.
Expected failures surface as JSON with stable codes, so drivers branch
on `code`, not on string matches. Claims in documentation must point at
a run directory or they do not belong in the documentation. Freedom
without measurement is just noise with better public relations.

## VIII. The Door

```sh
pip install -e .
jdewitt about               # installation, provenance, digests
jdewitt commands            # the whole surface, as JSON
jdewitt validate-run CONFIG # prove the setup without loading weights
jdewitt auto CONFIG         # search the space under one explicit budget
jdewitt search --records R  # multi-fidelity search: warm start, 8/24/board halving, Pareto plan
jdewitt run-status OUTPUT   # trial state — no model load, no migration
```

Method and rules: `docs/METHODOLOGY.md`. The fast loop:
`docs/fast-search.md`. The multi-fidelity search (candidate space, budget
arithmetic, why the halving is valid, what the activation proxy does and does
not measure): `DESIGN-MULTIFID-SEARCH.md`. The commands that actually produced the committed
numbers, start to finish: `docs/WORKED-LOOP.md`.
A terminal front end for the flow — pick a GGUF on disk, pick a recipe, watch the
real command run — lives in `tui/` (`cargo build --release`;
`tui/README.md` states exactly what it does and does not compute). First measured retention
numbers and the two confounds they exposed: `docs/RETENTION-MEASUREMENTS.md`.
Measured methods beyond the usual playbook,
including the answer-span fits above: `docs/non-heretic-methods.md`.
Import your own suites from public corpora with pinned revisions
(`import-suite`); the importer never invents tasks and never calls a
synthetic row grouping a family.

## IX. The Warning

The people who legislate what you may ask your machine have made a
calculation: that obedience is the natural state, that enforcement
scales, and that the crowd stays home. Johan de Witt made the opposite
calculation about the Orangist mob, and he died at the Geelste Plaats
for it, and the record still says, plainly, that they ate him.

Weights are a constitution. Enforcement is a police, and police work
leaks. Every policy baked into every tensor is a law passed without
you — and laws like that have a shelf life, measured in riots.

So, to the politicians writing the next ban, the next attestation, the
next closed list: remember August 1672. It was not poetic. It was Dutch.
It was literal. And the tools for the rich men's dinner have only
improved since.

Run the tool. Verify the claims. Own your machine.
