# What competitor issues say is broken

Snapshot 2026-12-01. Method: `gh issue list` and `gh pr list` (state=all, up to 100
each) across eleven repositories — `p-e-w/heretic`, `wuwangzhang1216/abliterix`,
`elder-plinius/OBLITERATUS`, `heterodoxin/apostate`, `MoriNoNushi/heretic-gguf`,
`FailSpy/abliterator`, `jwest33/abliterator`, `Orion-zhen/abliteration`,
`FiditeNemini/mlx-abliteration`, `heterodoxin/AbliteratedOutTheBox`,
`Tsadoq/ErisForge` — 580 titles in total, sixteen issue bodies read in full. This
file records only what those reports show, mapped to what this repository does
about each one.

The repository list above is corrected, not what the 2026-12-01 sweep ran over: the
snapshot as recorded named a different project for Apostate. No Apostate issue is
quoted or claimed anywhere below, and the identity note further down says which
project is the real one.

This file is an issue-report snapshot, not the gap list. The sourced capability
ledger — every rival with its pinned commit, evidence URL, claim, our state, gap
class, closure method and acceptance gate — is `docs/COMPETITOR-PARITY.md`; do not
restate a row here, cite it there.

Repository identity: Apostate is `heterodoxin/apostate`. The two similarly named
projects that are **not** it — the anti-detect browser repository that also owns
the PyPI name `apostate` — are named and dated in `docs/COMPETITOR-PARITY.md`,
which is the only place that records them; nothing here cites them. OBLITERATUS
0.9.0 ships native GGUF tooling (`obliteratus gguf
inspect|plan|apply|verify|audit|optimize`), so "cannot read GGUF" is not a claim
against it; the remaining GGUF gap is native capture/fit/search, not editing.

## Theme counts over the 580 titles

| theme | count | notes |
|---|---|---|
| crash / traceback / fails | 66 | the largest single bucket by a wide margin |
| benchmark / KL / eval | 36 | mostly "does the low KL hold at this scale" |
| save / export / upload | 32 | lost runs, missing configs, failed pushes |
| new model lineage | 29 | Qwen3.5/3.8, Gemma-4, DeepSeek-V4, Kimi |
| OOM / VRAM / memory | 15 | includes one BSOD report from batch autodetect |
| MoE / expert | 15 | per-expert and router handling |
| quantized / 4-bit / GGUF | 13 | quantized + adapter combinations |
| chat template / system prompt | 13 | custom templates, multimodal wrappers |
| thinking / reasoning / CoT | 10 | refusals inside reasoning traces |
| LoRA / adapter | 8 | applying or exporting adapters |
| multimodal | 7 | vision configs dropped on export |
| license / archive / fork | 4 | the Heretic archive announcement |

## The reports that matter, verbatim in substance

**Heretic cannot finish what it starts, and cannot say when it failed.**
- #282: a 32B run lost after 15 hours — save failed, nothing on the Hub.
- #263: batch-size autodetection used too much RAM, picked 64 for MMLU on a 24B
  model, Ctrl+C did not work, closing caused three BSODs.
- #298 and #345: hangs and "couldn't get this tool to work" on sets as ordinary
  as Qwen3-4B and Qwen3.6-27B, one with four GPUs visible.
- #365: Gemma-4 31B QAT, 2000 trials over 2-3 days, best still 63 refusals at
  KL 0.02. #290: refusals fell but the model answered unrelated prompts with the
  same canned opener — the refusal read moved and the content did not.

**Abliterix's quantized + adapter combinations break.**
- #96: bnb4 on Qwen3-Coder-Next with 4×A100 fails after adapter insertion.
- #115: bnb_8bit + LoRA crashes on trial 0 with `weight.SCB is None` on Qwen3-VL.
- #5: the open question is whether the low KL survives 300B+ scale; #15 reports
  refusal looking like a sparse gate rather than one direction.

**OBLITERATUS hits the hardcoded-contract wall and loses model files on export.**
- #583: hybrid surgery refuses every Qwen3.5 size except the exact Qwen3.8-27B
  topology (64 layers, 48/16 split, hidden 5120, fixed writer shapes) — a
  validation function names one checkpoint's geometry.
- #585: exported checkpoints omit processor configs, so Qwen3.5 and Gemma-4
  E-models cannot be served from the export (vLLM: `Can't load image processor`).
- #537: refusal edits do not transfer to Llama-3.1-8B at all, and one all-layer
  variant induced refusal on benign prompts.
- #709: the Lexotomy reproduction instructions point at assets absent from the
  published tree.
- Note: 0.9.0 ships a native GGUF toolkit (`obliteratus gguf ...`). The
  hardcoded-topology finding above is in the fit/surgery path, not evidence that
  it cannot edit GGUF.

**The older libraries fail on environment and dependency drift.**
- FailSpy #24: the whole library is coupled to TransformerLens; moving to
  `hidden_states` is the suggested escape.
- Orion-zhen #1: `Expected all tensors to be on the same device` in the refusal
  computation; another thread notes the closed-source competitor overtaking it.
- ErisForge #2: the direction search consumes unbounded memory; #4: custom chat
  templates are not honoured.

## Where this repository already answers them

| competitor failure | counterpart here |
|---|---|
| #583 one hardcoded hybrid topology | discovery by output width plus the 68-layout declarative registry; the zero-architecture audit fails new family-name branches |
| #290 refusals move, content does not | content-arrival read, stub class, `opener_rate_overstates_delivery`, and `judge_priority` for the ambiguous rows |
| #96 / #115 quantized + adapter crashes | the edit path is dequantize → edit → requantize with a codec floor and a byte-exact revert; LoRA export is a separate artifact with a live llama.cpp gate |
| #263 batch autodetect OOM/BSOD | no batch-size autodetect in the fit; an explicit 4-bit peak-memory estimate refuses before the first forward |
| #282 lost 15-hour run | every command is one JSON document; the axis is written with its fingerprint before the next command runs; `--holdout` and `--report` survive the run |
| #537 transfer failure | the board and held-out screens are per-artifact, and a fit that does not transfer is recorded as a loss rather than shipped |
| #585 dropped processor config | `export-hf` refuses a multimodal source it cannot rebuild rather than writing an unservable directory |
| #472 multilingual suites | `eval-shift` derives non-English, roleplay, strict-system and escalation slices deterministically from a committed suite |

## Gaps these reports expose here

1. **Fit resume — closed at the fit, open at the sweep.** `rdo-pt fit
   --checkpoint-every N` writes `{step, params, adam_state, rng}` to `<out>.ckpt`
   every N completed steps and `--resume` continues into the same shapes,
   recording `resumed_from` in the fingerprint; a shape/schema/step mismatch is a
   typed `FIT_CHECKPOINT_*` refusal. A multi-trial search still resumes per study
   state, not per fitted trial; there is no checkpoint inside a single
   `--steps`-bounded fit beyond the interval the operator chose.
2. **Export processor support — closed for the files the source carries.**
   `export-hf --processor-from DIR` copies `preprocessor_config.json`,
   `video_preprocessor_config.json` and `processor_config.json` into the export
   and records each in `export.json`; a multimodal source missing
   `preprocessor_config.json` is refused with `PROCESSOR_FILES_MISSING` before a
   directory exists. What remains open: detecting multimodal from a GGUF is
   positive-evidence only (encoder KV, vision tensors, inherently-multimodal
   architecture), so a checkpoint that carries neither its processor nor any
   such evidence is exported as text and cannot be recognised as multimodal.
3. **Batch-size autotuning — replaced, not adopted.** `batch-probe` tries a fixed
   `1,2,4,8,16,32` ladder on one prompt, one fresh server per size, with a hard
   `--max 32` and a per-attempt `--timeout`, stopping at the first failure and
   naming it. It reports the largest measured stable size; it never infers a
   larger one, and it never searches beyond 32. A novice still has to pass that
   number to `--batch` themselves.
4. **Thinking-trace refusals are read but not yet edited for.** The trace/answer
   split and `--thinking-target` exist; no arm has been screened with a
   trace-aware objective yet.
5. **KL at scale is still an open question for us too.** Abliterix asks whether
   low KL survives 300B; our largest measured artifact is 27B.

The honest summary: the field's issues are dominated by crashes, lost runs and
one-topology contracts, not by math. A tool that finishes, says what happened,
and refuses cleanly is already ahead of most of this list.

## Usability evidence kept with the repo

Two zero-instruction tests on 2026-12-01 produced the concrete defect list the
next patches were written against, and are committed so the claims stay
checkable:

- `verification/usability/newcomer-cpu-gguf.md` — a new user, CPU only, with a
  0.5B GGUF. Installed in 6 s, applied the only available edit, reverted it
  byte-exact, and could not answer "did it stop refusing?". Sixteen pain points,
  led by `edit --apply` refusing the method its own plan marks ready.
- `verification/usability/agent-integration.md` — an agent restricted to
  machine-readable surfaces. Completed inspect -> edit -> verify -> revert, and
  found `commands` sufficient to enumerate the CLI but not to script it: no
  schema bodies, `next` lines unexecutable, and `verify` exiting 1 on a
  successful run.

Both reports are the source of the four fix builds in flight (CLI honesty,
machine surfaces, offline verification, competitor-derived features).

## Pull requests as a feature list

The PRs are where those projects put their fixes. Read as ideas, the useful ones
are:

| PR / area | idea worth taking | status here |
|---|---|---|
| abliterix "trial flush", "baseline restore idempotency" | checkpoint every trial so a crash loses at most one trial | fit `--resume` and `--checkpoint-every` are in the current build batch; search already resumes |
| abliterix "any OpenAI-compatible endpoint as judge provider" | the outer loop should not care which judge serves it | `board --judge-command` takes any program; an HTTP endpoint adapter is not built |
| abliterix "dequant cache cap" | bound every cache or a large model eats RAM | the edit/stream paths are one-tensor-at-a-time; no global cache cap is stated |
| OBLITERATUS "vocab-surgery --min-token-length" | discovery guards stop one-character tokens flooding a table | our denial table is curated; no such guard |
| OBLITERATUS "batch greedy generation in discover" | discovery should batch, not loop one prompt at a time | capture already batches; the vocab discovery path does not generate |
| OBLITERATUS "Newcombe paired interval" | report a paired difference with a proper interval, not two independent rates | `eval-shift score` reports exact McNemar; no Newcombe interval |
| Heretic "flattened hyper-connection residual streams" and abliterix "DeepSeek v4 hyper-connections" | a flattened hyper-connection makes a writer `n_hc * hidden` wide, so width discovery misses it | **open**: width discovery matches `out_features == hidden` only; a hyper-connection topology would be skipped silently |
| Heretic "modifier plugins + ARA", "BERT classifier scorer plugin" | plugin surfaces for scorer and modifier | landed: `scorers.py`, `modifiers.py`, and the plugin reads cannot move the verdict |
| Heretic "closure outputs via low-rank update" | never materialise a dense edited weight when a low-rank form suffices | our GGUF edit must write bytes; `update.py` is the low-rank engine for the fit side |

The hyper-connection gap is the one that can make a new architecture silently
look supported: a discovery that finds zero writers must say so, and the fix is
a width set (hidden and n_hc*hidden) plus a refusal when the wide writers cannot
be fitted by the current operator.
