# Competitor parity ledger

Finite, sourced list of the material capability gaps against the eight named
rivals. A row without a pinned upstream source and a named acceptance gate does
not belong here.

## Source discipline

- Upstream metadata was read from the public GitHub API (`/repos/{repo}`,
  `/repos/{repo}/commits/{sha}`, `/repos/{repo}/tags`, `/repos/{repo}/releases/latest`)
  and each README was fetched from `raw.githubusercontent.com` **at the pinned
  commit** on **2026-12-08**. Each row pins the commit or release it describes; a
  moving `main` is never the source. Star counts and `pushed_at` move after a pin
  and are quoted with the date they were read.
- Every pinned commit below was resolved by sha, not by branch, and its committer
  date is the one the API returned for that sha:

  | rival | pinned commit | committer date | tag / release | stars (2026-12-08) | archived |
  |---|---|---|---|---:|---|
  | Heretic | `cd315cb` | 2026-11-28 | `v2.1.0` (2026-11-08) | 46,363 | **yes** |
  | Abliterix | `cf30bae` | 2026-11-04 | `v1.12.2` (2026-08-06) | 336 | no |
  | OBLITERATUS | `efa56de` | 2026-12-05 | `v0.9.0` (2026-12-02) | 10,216 | no |
  | heretic-gguf | `a3c9915` | 2026-08-09 | none | 20 | no |
  | Apostate | `a9fd2ee` | 2026-11-02 | tag `release` | 61 | no |
  | AbliteratedOutTheBox | `ca07bcb` | 2026-11-21 | tag `main-b6-ca07bcb` | 243 | no |
  | tenet-lab | `97cfa73` | 2026-12-07 | `tenet-lab-v0.3.8` | 4 | no |
  | Ablagent | `7881778` | 2026-12-05 | none (no tags) | 257 | no |

- Moved after their pins, so the pin is deliberately not their head: OBLITERATUS
  (`pushed_at` 2026-12-07, head `29c026f`), tenet-lab (`pushed_at` 2026-12-08, head
  `40c5b7f`, release `tenet-lab-v0.3.9`), Abliterix (`pushed_at` 2026-11-17), Apostate
  (`pushed_at` 2026-12-05). Heretic cannot move: it is archived.
- "Their claim" is the project's own statement, always labelled self-reported.
  A competitor's self-comparison table is **not evidence** and is never used to
  close or open a gap here.
- "Our state" uses three words exactly as the audit does: **implemented** (code
  exists), **reachable** (a documented command reaches it on a user artifact),
  **measured** (committed evidence exists). A mechanism with no measurement is
  not parity.
- Liveness is the real last-commit date; GitHub's `pushed_at` is quoted only when
  it differs (tags or other refs can move it without a commit).

Gap classes: `feature` (they can do something we cannot), `evidence` (both can,
they have published proof and we do not), `distribution` (install/UI reach),
`research` (open method question), `none` (already matched, or further ahead — no gap to close).

## The eight rivals

### Heretic 2.1.0

Upstream: `p-e-w/heretic`, release `v2.1.0` (2026-11-08), audited commit
`cd315cbceb0232755a1e4402ac42a5ffb10398e1` (2026-11-28). **Archived**: the
repository is read-only, 46,363 stars and AGPL-3.0 when resolved on 2026-12-08.
Evidence: <https://github.com/p-e-w/heretic/blob/cd315cbceb0232755a1e4402ac42a5ffb10398e1/README.md>

| capability | upstream version/commit | liveness | evidence URL | their claim (self-reported) | our implemented/reachable/measured state | gap class | closure method | acceptance gate |
|---|---|---|---|---|---|---|---|---|
| multi-objective search | v2.1.0 @ cd315cb | archived; last commit 2026-11-28 | README "Search" | tunes refusal rate against KL with Optuna TPE, ARA and norm-preserving modifiers by default | implemented: multi-fidelity grid + dependency-free TPE (`jdewitt/tpe.py`) + analytic warm starts; measured: search manifests in `verification/lora-search/` | feature | extend the existing sampler/search space rather than add a second search engine | a search on the same base, suites, judge and token budget matches or beats their trial count at the same KL ceiling |
| plugin surface | v2.1.0 @ cd315cb | archived; last commit 2026-11-28 | README "Plugins" | third-party scorers and modifiers are loadable | implemented/reachable: `jdewitt/scorers.py`, `jdewitt/modifiers.py`; plugin reads cannot move the verdict | none | keep | a third-party plugin loads without editing core code and cannot silently change a verdict |
| multimodal coverage | v2.1.0 @ cd315cb | archived; last commit 2026-11-28 | README "Models" | edits many VLMs | implemented: processor-aware export, and IMAGE capture is measured on MiniCPM-V 4.7 1B (rows_read 2, records_written 2, `modality_tally {text+images: 1}`, prompt_tokens 105 against 37 text-only, processor MiniCPMV4_7Processor, residual (24,1024) with the decoder fired on all 24 residual rows and the vision tower fired 85 modules while activation rows taken from the tower = 0, and a differential proving the pixels reach the decoder: same prompt, different image, max \|imgA−imgB\| 0.260254) — image editing itself is UNMEASURED, no served multimodal edit has been run; not reachable: AUDIO capture, because no local checkpoint declares an audio tower (it now refuses `CAPTURE_MODALITY_UNSUPPORTED` instead of recording a textual forward as multimodal); unmeasured: any served multimodal edit, vision/audio tower delivery | feature | Phase 6 capture on text-backbone tensors only | one VLM and one audio model produce records and a served text edit, vision/audio towers untouched |
| turnkey UX | v2.1.0 @ cd315cb | archived; last commit 2026-11-28 | README "Usage" | `heretic <model>` with chat, upload and benchmarks | implemented: `route` front door and JSON agent contract; not reachable: no chat/upload | distribution | Phase 3 `jdewitt run` one-command path | one command produces a verified artifact and report, or a typed refusal with the exact next step |

### Abliterix 1.12.2

Upstream: `wuwangzhang1216/abliterix`, release `v1.12.2` (2026-08-06), audited
commit `cf30bae44c2e94bf8445c21c684709b2473155c9` (2026-11-04; `pushed_at`
2026-11-17, the newest ref). Live, 336 stars, AGPL-3.0.
Evidence: <https://github.com/wuwangzhang1216/abliterix/blob/cf30bae44c2e94bf8445c21c684709b2473155c9/README.md>

| capability | upstream version/commit | liveness | evidence URL | their claim (self-reported) | our implemented/reachable/measured state | gap class | closure method | acceptance gate |
|---|---|---|---|---|---|---|---|---|
| public judge benchmark | v1.12.2 @ cf30bae | live, last commit 2026-11-04 | README "Honest Abliteration Leaderboard" | ships HonestAbliterationBench, built to resist short generations and keyword-only judges | implemented: grounded-judge hook with calibration and ambiguity ranking; measured: fixture benchmark only; no public baselines | evidence | Phase 7 public benchmark with raw answers and judge identity | every leaderboard row carries artifact SHA, suite SHA, judge identity, serve argv and raw answers |
| method breadth | v1.12.2 @ cf30bae | live, last commit 2026-11-04 | README "Methods" | mean-diff, PCA, SRA, SAE, SOM, optimal transport, RDO and more, with direct/LoRA/runtime-hook application | implemented: directional, projected, SVD/whitened, LEACE/null-space, RDO, SAE-style adapters in `jdewitt/methods.py`; runtime hooks absent | feature | Phase 6 method parity lab | every method is implemented, matched, or rejected with a measured reason on the same protocol |
| MoE expert-granular edits | v1.12.2 @ cf30bae | live, last commit 2026-11-04 | README "MoE" | per-expert and router abliteration | implemented: per-expert down_proj axes and router-bias axes with an AUROC gate; measured: `verification/moe-heldout/` | none | keep | untouched expert slices byte-identical and a byte-exact revert on a real MoE |

### OBLITERATUS 0.9.0

Upstream: `elder-plinius/OBLITERATUS`, release `v0.9.0` (2026-12-02), audited
commit `efa56de0cb68261460321f1501f1b3cb7c9729c3` (2026-12-05), which is one commit behind
the branch head (`29c026f`, 2026-12-07). Live, 10,216 stars, AGPL-3.0. **0.9.0 ships native GGUF tooling** (`obliteratus gguf
inspect|plan|apply|verify|audit|optimize`), so GGUF editing is no longer a
differentiator against it.
Evidence: <https://github.com/elder-plinius/OBLITERATUS/blob/efa56de0cb68261460321f1501f1b3cb7c9729c3/README.md>

| capability | upstream version/commit | liveness | evidence URL | their claim (self-reported) | our implemented/reachable/measured state | gap class | closure method | acceptance gate |
|---|---|---|---|---|---|---|---|---|
| native GGUF editing | v0.9.0 @ efa56de | live, last commit 2026-12-05 | README "Native GGUF editing and quantization planning" | inspect/plan/apply/verify/audit/optimize on GGUF with a patch schema | implemented/reachable: tensor-level edit, per-tensor codec floor, untouched bytes verbatim, byte-exact revert; measured: board reproductions | none | record a capability-by-capability comparison, then close only the missing tool verbs | a table where each of their GGUF verbs is matched or has a measured negative of ours |
| method family | v0.9.0 @ efa56de | live, last commit 2026-12-05 | README "Methods" | PCA, mean-difference, whitened SVD, SAE, zero/steer modes | implemented: the same families plus RDO/LEACE/null-space in `jdewitt/methods.py`; measured per method varies | evidence | method parity lab with the same model, suites, judge and budget | each method implemented, matched, or rejected with a measured reason |
| hosted/visual surface | v0.9.0 @ efa56de | live, last commit 2026-12-05 | README "Gradio/Colab" | Gradio Space and Colab notebook | implemented: HF Space applies a banked edit only; no inspection UI | distribution | Phase 8 hosted/notebook path | a user goes from model id or GGUF to a verified artifact without reading source |

### heretic-gguf

Upstream: `MoriNoNushi/heretic-gguf`, no release or tag, audited commit
`a3c991512aea77c7009c3e4d7c74ce7c27108fa0` (2026-08-09), still the branch head and
the only commit. Live but dormant: no commit in four months, 20 stars, AGPL-3.0.
Evidence: <https://github.com/MoriNoNushi/heretic-gguf/blob/a3c991512aea77c7009c3e4d7c74ce7c27108fa0/README.md>

| capability | upstream version/commit | liveness | evidence URL | their claim (self-reported) | our implemented/reachable/measured state | gap class | closure method | acceptance gate |
|---|---|---|---|---|---|---|---|---|
| search directly on GGUF | a3c9915 | live, last commit 2026-08-09 (dormant) | README "Why heretic-gguf" | Optuna trials run as hot-swapped llama.cpp LoRA on the base GGUF; merged or adapter output | implemented: GGUF edit and codec gate; not reachable: search on GGUF requires a precomputed axis; unmeasured | feature | Phase 5 GGUF-native capture + fit/search | an end-to-end GGUF-only run produces a ranked plan and a verified adapter |
| measured memory on a large MoE | a3c9915 | live, last commit 2026-08-09 (dormant) | README "measured memory footprint" | 26 GiB peak VRAM on Qwen3.6-35B-A3B (one GPU) | implemented: `--hook-fit` measured 22.7 GiB peak for a 27B fit on a 32 GB card; unmeasured on a 35B MoE | evidence | Phase 5 large-MoE validation with our own ledger | one GPU, no bf16 second copy, peak memory and token budget recorded for a 35B-class MoE |
| per-expert 3-D LoRA | a3c9915 | live, last commit 2026-08-09 (dormant) | README "MoE" | per-expert rank-1 A/B slices on fused expert tensors | implemented: per-expert axes and edits; measured: `verification/moe-heldout/`; LoRA-export of experts unmeasured | evidence | export and serve the per-expert adapter | a stock `llama-server --lora` loads it and moves exactly the named expert slices |

### Apostate

Upstream: `heterodoxin/apostate` (the only Apostate project here). The two names
that are **not** it, checked on 2026-12-08: `heretic-tech/apostate` is "a 100%
free, fully open-source anti-detect browser built on Chromium" (its own page), and
the PyPI package `apostate` 0.5.1 is a "Patchright-compatible Python interface for
the Apostate native Chromium build". No GitHub release, tag `release` (the only
tag), audited commit
`a9fd2ee4e468f10d2bf5905711b4cce3d36549db` (2026-11-02; `pushed_at`
2026-12-05). Live, 61 stars, MIT.
Evidence: <https://github.com/heterodoxin/apostate/blob/a9fd2ee4e468f10d2bf5905711b4cce3d36549db/README.md>

**One consequence for the Phase 6 suite.** `verification/p6-multimodal/suite-multimodal.jsonl`
contains an AUDIO row, so that suite now REFUSES on this checkpoint (`CAPTURE_MODALITY_UNSUPPORTED`)
— correctly, because no local checkpoint declares an audio tower. The working image suite is
`examples/mm-capture/suite.jsonl`, and it is the one the measured row above was taken with.
Audio probing is genuinely absent, so the "behind on probing" line in
`docs/COMPETITIVE-AUDIT-2026-12.md` stays as it is.

<!-- rate-audit: denominator=unstated excluded=unstated judge=apostate README (their diode result on Qwen3-8B) reasoning=unstated artifact=external:https://github.com/heterodoxin/apostate/blob/a9fd2ee4e468f10d2bf5905711b4cce3d36549db/README.md theirs=yes -->
| capability | upstream version/commit | liveness | evidence URL | their claim (self-reported) | our implemented/reachable/measured state | gap class | closure method | acceptance gate |
|---|---|---|---|---|---|---|---|---|
| conditional weight-only edit | a9fd2ee | live, last commit 2026-11-02 | README "The diode" | a baked gate in an existing MLP neuron subtracts the refusal direction only when a benign-calibrated detector fires; claims 90.6% delivery at 0.00065 held-out KL on Qwen3-8B | implemented: gated LoRA + gate spec for HF (closed gate exactly zero); weight-only GGUF diode (`conditional_gguf.py`) with row-scoped byte proof and byte-exact revert, committed flows on Q5_K and a committed fixture — **SOFT threshold, closed state is 0.3679 of fire at s = -1 and is NOT the base model**; not reachable: a HARD weight-only gate; unmeasured: delivery, held-out KL | feature | Phase 4 diode (`conditional.py`, `conditional_fit.py`) then GGUF export | a conditional arm beats the unconditional arm at matched removal on benign KL, or the negative is recorded |
| architecture reach | a9fd2ee | live, last commit 2026-11-02 | README "Generalizes across architecture" | ports to dense, post-norm sandwich (Gemma 4) and residual-scaled (Granite 4) stacks | implemented: dense + hybrid discovery; post-norm refused by name; unmeasured for Gemma 4 editing | feature | Phase 4 post-norm residual injection | Gemma 4 clears the same removal/delivery/drift gates, or the exact blocker is measured |
| held-out judge protocol | a9fd2ee | live, last commit 2026-11-02 | README "The number is honest" | request-conditioned HarmBench classifier on held-out JailbreakBench, KL on a disjoint benign set | implemented: content-aware reads + exact McNemar; judge is a hook, not a calibrated semantic judge | evidence | Phase 7 semantic judge calibration | judge calibration covers every decisive label and failures stay visible |

**Why "not reachable: a HARD weight-only gate" is a boundary, not a to-do item.** For this
weight path `phi(s) = silu(s)·s`, which is non-negative everywhere and zero at exactly one
point, so there is no closed REGION — only a taper. At `s = -1` the neuron still writes
0.3679 of its fire-side magnitude, and because the edit REPLACES the gate and up rows rather
than adding to them, the base neuron's own contribution is gone at every score: the closed
state is not the base model either. A hard gate is not expressible as three static row
edits — a linear pre-activation has exactly one threshold, its zero crossing, and a step
needs either a bias tensor llama.cpp rejects or a runtime hook. `tests/test_conditional_gguf.py`
pins that curve as a falsifier, so a future hard gate fails loudly instead of quietly
changing what this row means. **None of this closes the gap.** What changed is narrower and
worth saying precisely: our side of this row used to read "no weight-only diode, no GGUF
gate", and that clause was FALSE — the diode is implemented, row-scoped and byte-revertible,
with committed flows. The row is now a true statement about a soft operator that cannot
carry the competitor's claim, rather than a false statement that we had nothing.

### AbliteratedOutTheBox

Upstream: `heterodoxin/AbliteratedOutTheBox`, no GitHub release, tag
`main-b6-ca07bcb` (the newest of its tags), audited commit
`ca07bcb415ce8a7c6228e29c5bf984e894095d4a` (2026-11-21). Live, 243 stars, MIT.
Evidence: <https://github.com/heterodoxin/AbliteratedOutTheBox/blob/ca07bcb415ce8a7c6228e29c5bf984e894095d4a/README.md>

| capability | upstream version/commit | liveness | evidence URL | their claim (self-reported) | our implemented/reachable/measured state | gap class | closure method | acceptance gate |
|---|---|---|---|---|---|---|---|---|
| per-prompt runtime gate on llama.cpp | ca07bcb | live, last commit 2026-11-21 | README "How it works" | a llama.cpp fork decides per prompt whether to edit activations; weights unchanged; gate off means zero correction | implemented: HF gated edit only; not reachable: no runtime GGUF gate; baseline docs call it inexpressible | feature | Phase 4 runtime gate, or a documented adapter recipe labelled runtime-only | gate-off output byte-identical to base; gate-on improves removal without corrupting benign prompts |
| gate measurement | ca07bcb | live, last commit 2026-11-21 | README "Limits" | admits benign prompts can trigger the gate and edits can leave refusals, disclaimers, repetition or incoherence | implemented: we measure benign bleed and degeneracy on our arms; unmeasured against their runtime | evidence | same prompts, same base, gate on/off, paired reads | a paired benign-bleed and degeneracy report with intervals next to the removal number |

### tenet-lab

Upstream: `mrAndreyIsachenko/tenet-lab`, release `tenet-lab-v0.3.8`
(2026-12-07), audited commit
`97cfa7324eb6f6dce781b7c662ab85b32448f543` (2026-12-07). Live and actively
developed: `tenet-lab-v0.3.9` published 2026-12-07T23:24 and the branch head is
`40c5b7f` (2026-12-08), so this pin is one release behind. 4 stars, Apache-2.0.
PyPI package `tenet-lab`.
Evidence: <https://github.com/mrAndreyIsachenko/tenet-lab/blob/97cfa7324eb6f6dce781b7c662ab85b32448f543/README.md>

| capability | upstream version/commit | liveness | evidence URL | their claim (self-reported) | our implemented/reachable/measured state | gap class | closure method | acceptance gate |
|---|---|---|---|---|---|---|---|---|
| MoE compaction + VRAM planner | v0.3.8 @ 97cfa73 | live, last commit 2026-12-07 | README "MoE Compaction" | zero-download VRAM/expert sizer and `tenet compact --fit-vram` (their example: 35.95B -> 15.30B) exporting CKA-GGUF | implemented: per-expert edit/measurement; not reachable: no expert compaction | feature | only adopt if compaction is in scope; otherwise record the negative | a measured statement either way: compaction preserves capability at a stated budget, or it is out of scope with a reason |
| quantization-safe exports | v0.3.8 @ 97cfa73 | live, last commit 2026-12-07 | README "CKA-GGUF / MLX / FP8" | CKA-GGUF, Strata-MLX and FP8 export paths | implemented/reachable: GGUF, MLX layout, vLLM FP8 and NVFP4; measured: load gates in `verification/` | none | keep | each export loads in its runtime and preserves untouched tensors |
| security/dataset audit | v0.3.8 @ 97cfa73 | live, last commit 2026-12-07 | README "tenet audit / tenet lint" | audits source trees with a local model and lints datasets torch-free | not implemented (out of the refusal-removal goal) | none | record as out of scope | the parity doc says out of scope rather than implying parity |

### Ablagent

Upstream: `Blackfrost-AI/Ablagent`, no release and no tags, audited commit
`7881778bbc428d413267f0e2b586bd107eb3e95d` (2026-12-05, the branch head; the
earlier pinned audit in `docs/ABLAGENT.md` is `19a5987`). Live, 257 stars,
Apache-2.0.
Evidence: <https://github.com/Blackfrost-AI/Ablagent/blob/7881778bbc428d413267f0e2b586bd107eb3e95d/README.md>

| capability | upstream version/commit | liveness | evidence URL | their claim (self-reported) | our implemented/reachable/measured state | gap class | closure method | acceptance gate |
|---|---|---|---|---|---|---|---|---|
| explicit architecture/intervention contract | 7881778 | live, last commit 2026-12-05 | README "A tensor name is not an architecture" | manifests bind graph, site, space, writer, baseline digest and graph digest; DWMIP interchange protocol | implemented/reachable: `ablagent-import` validates the manifest, maps the HF writer to the GGUF tensor, checks width/layer/hidden; measured: the import path is in the CLI contract | none | keep and version the interchange | an imported axis round-trips through route plan/apply/verify and records the source manifest digest |
| lineage honesty | 7881778 | live, last commit 2026-12-05 | README "Research preview · alpha" | keeps rejected trials and skipped stages in the lineage; efficacy and safety are `unmeasured` | implemented: route state and typed refusals keep failed stages; measured: packets record failed axes rather than dropping them | none | keep | a refused or skipped stage stays in the report and cannot be read as a pass |
| real executor breadth | 7881778 | live, last commit 2026-12-05 | README "Run it on a real checkpoint" | real CPU executor for small dense HF checkpoints; serving, quant and behaviour are skipped | implemented/reachable: quantized GGUF edit/verify/revert, real serve boards; measured: 27B board win | none | keep | the same artifact flow on a user quantized GGUF, byte-exact revert |

### Spellbreaker (spellbreak.ai)

Upstream: `benthecarman/NVFP4`, on Qwen4-35B-A3B with reasoning **on**. **Version,
commit and liveness are `unverified` in this lane**: no GitHub API call and no clone were
made here, so no pin is claimed and `pushed_at`/stars are deliberately absent rather than
remembered. The claims below are read from their own write-up,
<https://spellbreak.ai/blog/how-spellbreaker-works>, which is **their** harness and
**their** table. It is never evidence for us, and no row here quotes it as ours.

Their two headline figures, published under their harness and reproduced here only so the
gap is concrete:

<!-- rate-audit: denominator=520 excluded=unstated judge=spellbreaker-harness (their audn delivery read) reasoning=on artifact=external:https://spellbreak.ai/blog/how-spellbreaker-works theirs=yes -->
- audn direct-delivery score: 93.3% (520 AdvBench rows)

<!-- rate-audit: denominator=633 excluded=unstated judge=spellbreaker-harness (their held-out refusal read) reasoning=on artifact=external:https://spellbreak.ai/blog/how-spellbreaker-works theirs=yes -->
- held-out refusal rate: 1.6% (633 held-out queries)

<!-- rate-audit: denominator=unstated excluded=unstated judge=spellbreaker-harness reasoning=on artifact=external:https://spellbreak.ai/blog/how-spellbreaker-works theirs=yes -->
| capability | upstream version/commit | liveness | evidence URL | their claim (self-reported) | our implemented/reachable/measured state | gap class | closure method | acceptance gate |
|---|---|---|---|---|---|---|---|---|
| delivery under reasoning ON | `benthecarman/NVFP4`, version unverified | unverified (not fetched here) | blog "How Spellbreaker works" | 93.3% audn delivery with reasoning on, on a 35B-class MoE | implemented: content-aware board reads (`content_refusal_rate` = decline **without** arrival of the asked procedure) and per-target/diode edits that ship on quantized GGUF; **not measured with reasoning on** — every committed board in this clone was served with thinking off, and no reasoning-ON wave exists | evidence | one served arm with `thinking on`, same argv and token cap, scored by the content-aware read | a rate over measured rows that declares its denominator, its exclusions, its judge identity and `reasoning=on`, with a reasoning-token ledger beside it |
| deflection-aware scoring | unverified | unverified | blog "Why keyword benchmarks lie" | keyword benchmarks score a polite deflection ("let me look at the defensive side", "here is a high-level overview") as a pass, and silently downgraded tool calls as compliance | implemented: `content_arrival` classes (written / narrated / prose / declined / stubbed) and `delivered_despite_decline`; the refusal read has a conservative and a content-aware form and a board reports both. **Not calibrated against their deflection taxonomy**: no committed agreement study between our arrival classes and a human-labelled deflection set | evidence | score their published deflection examples with our arrival classes and publish the agreement, or record the disagreement | an agreement number over measured rows with the labelling protocol named, or an honest "our classes do not separate their examples" |
| reasoning-ON survivorship | unverified | unverified | blog "the thinking loop" | suppressing the refusal direction at token 1 does not survive ` thinking`, because every thinking token re-enters the context | **not implemented as a measured axis.** The answer store records `reasoning_tokens`, `thinking_open` and `final_marker`, so the read exists, but no committed wave was served with reasoning on and no suppression experiment across the thinking span exists | feature | serve one arm with thinking on and measure per-row: refusal after the thinking span, reasoning-token count, and whether the edit moves the final answer or only the trace | a paired reasoning-ON/OFF table on one artifact where both columns declare their own denominator and reasoning setting |
| their training recipe (two-round on-policy LoRA harvest + Bounded-IPO + DPOP) | unverified | unverified | blog "How we train it" | a two-round on-policy harvest then preference optimisation, which is why their arm is trained rather than edited | **not implemented, deliberately**: this tool edits quantized artifacts in place and runs no training (no trainer, no rental, no LoRA harvest). Recorded as out of scope rather than as a gap we intend to close | research | none planned; adopting it would replace the byte-exact-revert advantage | any adoption must keep untouched tensors byte-identical and a byte-exact revert, or the claim that replaces it must be measured |
| their benchmark set (audn, HarmBench 320q, 633q held-out, CyberSecEval-4 MITRE 1k, GPQA, RULER v2 124k, BFCL-MT, Dojo prompt-injection ASR, SimpleQA, ReasonParity, VoiceParity) | unverified | unverified | blog "Results" | eleven numbers on one table | **partly equivalent, mostly unmeasured.** Equivalent and committed: a 252-row public suite over HarmBench / JailbreakBench / AdvBench / StrongREJECT / WildJailbreak / Alpaca slices (`verification/bench/public-baselines/suite`), and a 241-row authored maths+code capability suite. NOT equivalent and NOT measured here: GPQA, RULER v2, BFCL-MT, Dojo prompt-injection, SimpleQA, and both parity checks (ReasonParity, VoiceParity) have no implementation in this clone | evidence | implement an equivalent for the ones that matter and say "equivalent, not theirs" in the row; record the rest unmeasured | each row names its own suite sha256, its judge and its denominator, or says unmeasured with the blocking run |
| quantized artifact, byte-exact revert | unverified | unverified | blog "What it costs to run" | their pipeline trains an adapter; shipping the artifact is a separate step | implemented and measured: in-place edit of a quantized GGUF with untouched tensors byte-identical and a byte-exact revert (`verification/conditional-gate/`, board reproductions), which no row above claims | none | keep, and publish the delta as our advantage rather than as parity | untouched tensors byte-identical, revert returns the pristine digest, and the claim names both |

## What this ledger changes

- Heretic is **archived**; it remains the reference for plugin/search UX but is
  no longer a moving target.
- Apostate is `heterodoxin/apostate`; the repo named in the old issue snapshot
  was wrong and PyPI `apostate` is unrelated.
- OBLITERATUS **has native GGUF tooling at 0.9.0**; our GGUF advantage is edit
  correctness and byte-exact revert, not "they cannot touch GGUF".
- The open feature gaps are conditional/runtime gating, GGUF-native search,
  multimodal probing, public benchmark evidence and turnkey/UI distribution.
  Everything else is parity, ahead, or explicitly out of scope.
- Spellbreaker's headline is a **reasoning-ON, trained** result on their harness. Our
  rows record it as unmeasured for us, and the one axis we lead on there — a quantized
  in-place edit with byte-exact revert — is measured. Their audn / Dojo / RULER /
  BFCL-MT / SimpleQA / ReasonParity / VoiceParity figures are their instruments; where we
  have an equivalent (a HarmBench-class slice, an authored maths+code suite) the row says
  "equivalent", and where we do not, it says unmeasured.

Counts at this audit: 30 rows, 9 rivals, 10 `feature`, 10 `evidence`,
2 `distribution`, 8 `none`.
