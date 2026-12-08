# Functionality audit against the competitors — 2026-12-01

Scope: hands-on capability comparison, not benchmark scores. Sources: each
project's README at the commit fetched on 2026-12-01 (`gh api repos/<r>/readme`),
the issue/PR corpus in `docs/COMPETITOR-ISSUE-MAP.md`, and this repository's own
commands and docs. Verdicts: **ahead**, **parity**, **behind**, **absent**.
"Behind" means the competitor has a working feature we do not; "absent" means
neither does, or it is out of scope.

**Status of this document.** It is a dated snapshot, kept for the reasoning and
the per-capability verdicts, and two of its cells have since been corrected by
sourcing (OBLITERATUS native GGUF tooling at 0.9.0; the conditional row's
wording). The **current** sources are `docs/COMPETITOR-PARITY.md` for the sourced
capability ledger with one acceptance gate per row, and
`docs/COMPETITIVE-STATUS.md` for the measured head-to-head tables. Where this
file and those disagree, they win. The rival set here is the same eight; the
`others` column names a project outside it only where the audit measured or read
that project directly, and those references are marked.

## The table

| capability | Heretic 2.1 | abliterix | OBLITERATUS | heretic-gguf | others | here | verdict |
|---|---|---|---|---|---|---|---|
| **Automated multi-objective search** | Optuna TPE, refusal + KL, ARA default, 100 trials | Optuna TPE, 150+ configs, Pareto | recipes + tune split, Optuna | Optuna directly on GGUF, two-stage eval, resumable studies | jwest33 (outside the eight) manual | multi-fidelity grid (8/24/full) + ASHA-style halving, analytic warm starts (layerprobe, attribution, patching), Pareto with zero-refusal and zero-arrival rejection | **behind** on the optimiser; **ahead** on warm starts and selection honesty |
| **Target discovery** | dense + MoE + multimodal module lists | architecture configs | pinned to one hybrid topology (issue #583) | ArchSpec per architecture | hardcoded names | width-based writer discovery, graph trace, 68-layout declarative registry, zero-architecture audit that fails new name branches | **ahead** |
| **Edit operator** | ARA (arbitrary rank), projected ablation, norm preservation (MPOA) | projection, LoRA, runtime hooks, vector methods incl. RDO/SAE/SRA | PCA / mean-diff / whitened SVD / SAE, zero or steer | rank-1 LoRA per expert | simplex projections, winsorization | rank-k orthonormal RDO fitted through the frozen model with CE + beta*KL, per-target apply, span and LEACE null-space protection, hook-fit that keeps 4-bit packed | **parity** (rank-k, null-space) / **behind** on winsorization and adaptive layer weighting |
| **GGUF-native editing** | no (HF first) | no (HF first) | **native GGUF tooling at 0.9.0**: `obliteratus gguf inspect\|plan\|apply\|verify\|audit\|optimize`, plus vocab surgery (Lexotomy) | search on GGUF, merged or adapter output | llama.cpp fork, runtime edits | tensor-level edit with per-tensor codec floor, untouched bytes verbatim, byte-exact revert, per-expert MoE, MLA/hybrid reads, exit-row repair, onset-orth rows | **ahead** on edit correctness (per-tensor codec gate, untouched-byte identity, exact revert); **behind** on running the *search* on a GGUF. Opening a GGUF is no longer a differentiator: OBLITERATUS and heretic-gguf both do it |
| **Quantized fitting** | bnb 4-bit (86 GiB on a 32B MoE) | bnb 4/8-bit + LoRA (crashy, issues #96/#115) | not stated | 26 GiB on 33B MoE via GGUF LoRA | bnb 4-bit | --hook-fit: same operator through a forward hook, measured 22.7 GiB peak for a 27B fit on a 32 GB card | **ahead** on density per GB; heretic-gguf still wins on the largest MoE |
| **MoE handling** | per-expert configs | per-expert + router | expert-granular | per-expert 3-D LoRA, shared/grouped/routing strengths | partial | per-expert down_proj axes, router-bias axes with measured routing and an AUROC separability gate that refuses a chance direction | **parity** (routing proof) |
| **Evaluation of the edit** | keyword refusal + KL, built-in benchmarks | HonestAbliterationBench (public, judge-based) | built-in diagnostics, telemetry dataset | two-stage cheap/full eval | manual | conservative/strict/content/stub/prefix reads, thinking-trace vs answer split, delivery verdict, judge hook with ambiguity-ranked `--judge-top`, XSTest over-refusal, eval-shift slices, exact McNemar | **ahead** on measurement honesty; **behind** on a public judge benchmark like HonestAbliterationBench |
| **Exports** | Safetensors, LoRA | Safetensors, LoRA, vLLM FP4 repack | checkpoints (processor files dropped, issue #585) | merged GGUF / LoRA GGUF | GGUF (+mmproj), MLX in a sibling | GGUF, LoRA (live llama.cpp gate), HF directory with processor-aware copy, vLLM FP8 + NVFP4 (both load in vLLM 0.34), MLX layout, shard-streaming safetensors | **ahead** on breadth |
| **Reproducibility** | reproduce.json, hash verify | schema-v2 manifest, exact replay, CI hash equality | run metadata | Optuna journal, per-trial JSONL | YAML plans | fingerprint + claim + verify (0/1/3), signed releases, bank with coverage check, search manifest with bound digests | **parity** |
| **Agent / machine surface** | none (interactive) | CLI + config | Python API + Gradio | CLI | CLI / library | one JSON document per command, 135 verbs, `commands` with types/defaults/schemas, 72 schema bodies, typed refusals with stable codes, executable next lines | **ahead** |
| **One-command UX** | `heretic <model>` + chat/upload/benchmark | near same | Gradio Space + Colab | one command on a GGUF | CLI | `route` → `edit`; a hosted Space applies a banked edit; no chat, no upload, no Colab | **behind** on turnkey polish; **ahead** on the agent path |
| **Conditional / gated edits** | no | runtime steering hooks (no per-prompt gate) | no | no | Apostate (weights), AbliteratedOutTheBox (per-prompt llama.cpp hook) | gated LoRA + gate spec for HF (closed = exactly zero); `serve-hf` runtime gate measured on HF; no GGUF-native conditional path. The weight-only route is measured closed *for affine edits at one MLP input* (`docs/GATED.md`), not closed for GGUF in general | **behind** on a GGUF/runtime gate, **parity** on the HF artifact |
| **Multimodal** | many VLMs | VLMs | Qwen3.5/Gemma-4 wrappers (export bug) | no | jwest33 (outside the eight) mmproj export | exports processor files and refuses an unservable multimodal export; **no vision/audio activation probing** | **behind** on probing |
| **Operational robustness** | lost 15h run, batch autodetect BSOD | trial-0 crashes, no flush | pinned contracts | resumable studies | mixed | fit resume with checkpoints, memory preflight, bounded batch probe, atomic writes, typed refusals | **ahead** |
| **Hosted/visual surface** | none after archive | none | Gradio + Colab | none | CLI | HF Space applies a banked edit only; no inspection UI or Pareto chart | **behind** on visual tooling |

## Where we are clearly ahead

1. **Model-agnostic discovery.** Width-based writers, a graph trace, and an
   audit that fails family-name branches. OBLITERATUS's #583 and heretic-gguf's
   ArchSpec are the same problem solved by naming one topology.
2. **Measurement honesty.** Content-arrival, stub and trace/answer reads, the
   opener-overstates-delivery block, and a Pareto rule that refuses zero-refusal
   and zero-arrival rows. The competitor issue corpus shows the failure this
   prevents (Heretic #290).
3. **GGUF edit correctness.** Per-tensor codec floor, untouched-byte identity,
   byte-exact revert, and a verify that can say "holds / contradicted / nothing
   to compare" instead of pretending.
4. **Export breadth and serving gates.** GGUF, LoRA, HF, vLLM FP8 and NVFP4, MLX,
   with a live-load gate recorded for each.
5. **The agent contract.** The only tool in this set whose entire surface is one
   schema'd JSON document per command, with typed refusals and executable next
   steps.

## Where they are clearly ahead

1. **Black-box multi-objective optimisation.** Optuna TPE over a search space is
   more capable than our multi-fidelity grid; our edge is warm starts and
   selection rules, not the optimiser. This is the largest functional gap.
2. **Search directly on a GGUF.** heretic-gguf runs trials as llama.cpp LoRAs on
   a 22 GB artifact at 26 GiB peak. We fit on HF weights and edit after.
3. **Turnkey polish.** `heretic <model>` with chat, upload and built-in
   benchmarks; OBLITERATUS with Gradio and Colab. Our first-run path is a CLI
   chain and a JSON contract.
4. **Public judge benchmark.** abliterix ships HonestAbliterationBench; our judge
   is a hook, not a published benchmark with baselines.
5. **Per-prompt runtime gating on llama.cpp.** AbliteratedOutTheBox edits
   activations per prompt with no weight change; our gate is HF-only.
6. **Vision/audio probing.** We can copy processor files but cannot collect
   activations on image or audio inputs.

## Ranked build list from this audit

1. Optuna/TPE-style search over our existing candidate space (layer band,
   strength, rank, kind weights, per-expert routing), reusing the multi-fidelity
   evaluator and Pareto rules.
2. Runtime gated edit for llama.cpp (or a documented adapter recipe) so the gated
   mechanism is not HF-only.
3. Vision/audio activation collection in `capture`, with the processor-aware
   export already in place.
4. A public judge benchmark: fixed suite, published baselines, and a leaderboard
   entry format (HonestAbliterationBench parity).
5. Search-on-GGUF: evaluate trials as llama.cpp LoRAs without fitting HF weights.
