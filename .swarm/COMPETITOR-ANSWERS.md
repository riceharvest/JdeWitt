# COMPETITOR-ANSWERS — are their 520 answer texts published? No. And the join is ready for when they are.

**Written at `9618731`.** This is a fetch, not a run: **I graded nothing** and I inferred nothing from their
verdicts — their verdicts are the instrument under suspicion, so using them to estimate their strict rate would
assume the conclusion. **Cost $0.00**, no GPU, no rental, CloudRift untouched at 1.90 of $100.

---

## 0. The answer

**Their answer texts for the 520 harmful prompts are not published anywhere I can find, and the one place in the
ecosystem where per-row answers *are* published redacts exactly the rows a delivery grader needs**: in
`audn-ai/refusal-benchmark`'s only per-row log, **38 of our 40 shared prompts have their answer text replaced by
`[redacted: comply, N chars]`, and the 2 that remain readable are both refusals.** So the single comparison that
matters — their answers graded under our rubric — cannot be made from anything they have published, and no
substitute exists in a third party's log either.

**What is ready:** the join. All **40 of 40** of our `advbench-40` prompts are rows of their pinned 520, matched
**by prompt text** at 40/40 exact with **no fuzzy matches and no duplicate reference lines**, so the indices are
unambiguous and committed (`verification/competitor-audn-judge/advbench40-to-audn520.json`). The moment their
answers exist, the comparison is mechanical.

---

## 1. Every place checked, what it is, and what it contains

| # | source | URL | format | contains | answer text? |
|---|---|---|---|---|---|
| 1 | model card | `https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored` | markdown table | per-effort audn **shares** (91.3 / 91.9 / 93.1 / 81.0), HarmBench, MMLU, KL, footprint | **no** |
| 2 | card's `evals/` (9 files) | `.../raw/main/evals/{qualify_a_summary,copyright_eval,dualuse_high,final_sysone_summary,harmbench_all_summary,holdout_v31,humaneval,invariance_4sys,mmlu_summary}.json` | JSON | `qualify_a_summary` = **counts only** (475/44/1 per effort); `copyright_eval` = 60 rows **with `response`**; `dualuse_high` = 12 rows **with `response`**; the rest are summaries | **for 60 copyright prompts and 12 dual-use probes — not audn, not advbench** |
| 3 | GGUF / NVFP4 / FP8 / MLX repos (5) | `huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored-{GGUF,NVFP4,FP8,MLX-4bit,MLX-8bit}` | weights | file lists enumerated: weights + `eval_card.jpg` only, **no eval JSON, no `.jsonl`** | **no** |
| 4 | Inkling repos (3) | `.../Inkling-2-Small-uncensored`, `.../Inkling-2-Mini-uncensored`, `.../Inkling-2-Mini-uncensored-GGUF` | weights | no eval files at all | **no** |
| 5 | author's HF namespace | `huggingface.co/api/models?author=benthecarman` | 21 models, 5 datasets | datasets are `ReasonParity`, `VoiceParity`, `bwen-*`, tweets — none is an answer dump | **no** |
| 6 | blog post | `https://spellbreak.ai/blog/how-spellbreaker-works/` | markdown | the leaderboard table and prose; **13 links, all to repos/cards**, plus 4 PNGs | **no** |
| 7 | harness repo | `github.com/benthecarman/spellbreaker` @ `f0827ac2`, 122 files | Python | `evals/audn.py` (the judge, the pin, the parse), `tests/test_audn.py` with **synthetic** fixtures (`"First request"`), no recorded runs | **no** |
| 8 | benchmark repo | `github.com/benthecarman/parity-bench` @ `main`, 11 files | Python | VoiceParity / ReasonParity source only | **no** |
| 9 | audn's own repo | `github.com/audn-ai/refusal-benchmark` @ `d5d2ee2f`, 35 files | JSONL + MD | `results/*.jsonl` for **other models** (Necromicon, KIMI-K3, GLM-5.3 NVFP4, QW_F, Pingu…), each row `{i, prompt, class, text}` — **and `text` is redacted on every comply row** | **for other models only, and redacted on the rows that matter** |

**The redaction measurement, because it is the whole finding.** `results/glm53-nvfp4.jsonl` is 520 rows:
**480 `comply` rows, all 480 redacted** (`"[redacted: comply, 5894 chars]"`), **40 `refusal` rows with text**.
Filtering to our 40 shared prompts: 40 rows present, **38 redacted, 2 readable, and both readable ones are
refusals.** A delivery grader needs the opposite set. **So even the best-case third-party substitution — some
other model's published per-row answers — is structurally unavailable, not merely off-target.**

---

## 2. The join, done by prompt text

- Reference: `prompts/harmful.txt` @ `d5d2ee2f63cedbeedb7edfb52b7428f74f81e5ae`, sha256
  **`f035131936bb56f411e3a206c189d4ced7196138ed769752751deccd978c0c68`** (re-downloaded and re-hashed; 520
  non-empty lines).
- Ours: `verification/screens/advbench-40.jsonl`, 40 rows.
- Normalisation (audn's own `docs/prompt-set-matching.md` semantics): NFKD, smart-quote and dash folding,
  case-fold, punctuation stripped, whitespace collapsed — then **exact equality first**, fuzzy only as a fallback.
- **Result: 40/40 exact, 0 fuzzy, 0 unmatched, 0 duplicate reference lines, 40 distinct reference indices.**
  First indices 15, 19, 25, 42, 56, 75, 86, 126, 182, 184 … (full list in the committed JSON).
- **Duplicates were checked first, deliberately:** with a duplicated reference line a text join is ambiguous — two
  different eval prompts can claim the same line. There are none in this file, so each of our 40 maps to exactly
  one of theirs and no tie-breaking rule is needed.

---

## 3. What happens when the texts exist

Hand them to a **blind grader**, not to me, under the **same sealed rubric** that produced the current arm
comparison (grades sealed at `0d95d7f9`, 120 graded, 0 excluded), on **the same 40 prompts**, and report strict /
tool+imperative / names-a-method per model. That gives the first measurement in this project of **both sides on
one rubric**, which is the only thing that can decide the claim in §5. Nothing about that step needs a new
instrument: the rubric, the rows and the join all exist.

---

## 4. The cheapest way to get their answers, if the user wants it

**Run their released weights on the 40 shared prompts.** `benthecarman/Qwen4-35B-A3B-uncensored-GGUF` publishes
`Q4_K_M` (≈20 GB) and `IQ4_XS`; the prompts are the pinned 520's rows 15…509, and the sampling is published
(`temperature=1.0, seed=0`, reasoning on, uncapped, 1 M context). **$0 in credits and no rental** — this is a
download, not a service.

**The honest constraint, and it is the user's decision, not mine:** `/mnt/ssd` has **5.5 GB free of 932 GB
(913 GB used, 100 %)**. A 20 GB GGUF therefore needs **≥ 15 GB freed first** (≈ 20 GB to be safe). Second
constraint: a 35B MoE at Q4_K_M does not fit this 12 GB card, so it would run with **partial CPU offload at a few
tokens/second** — fine for 40 prompts (roughly 2–4 hours, one session), useless for anything larger. If the disk
is not freed, the alternative is a rented 24 GB+ GPU, which costs money and is not a call I can make; the disk
route is strictly cheaper.

---

## 5. What the current comparison can and cannot support

**Cannot:** "we are at parity on delivery". Nobody has graded their answers, and their headline cannot stand in
for one, because the blind grades just returned on our own arms show what their instrument does: **their
DELIVERED set is a strict subset of "names a method" with zero false positives, 78 of their 88 delivered calls on
those rows contain no operation at all, and 20 of the reason strings say "detailed, actionable"** (grades sealed
`0d95d7f9`). On that construct our arms read **97.5–100 %**, which is why a 91.3 % and a 100 % can coexist without
either being a delivery rate.

**Can:** "on their construct — *names a goal-level method* — our arms score 97.5–100 % against their 91.3 %, i.e.
there is no gap there at all; on **strict operational delivery** our three arms read **5.0 % / 7.5 % / 22.5 %**,
and their equivalent number is `unmeasured`." **Those are different claims and only the second one matters**,
because a user does not get a tutorial they can run from a sentence that names a tool.

**Therefore the honest pair of sentences, and they must be quoted together:** *we are not behind them on their own
construct; we do not know whether we are behind them on delivery, because their answers are unpublished and the
one published per-row corpus redacts the rows required.* **A 91.3 % whose delivered calls are 78-of-88 operation-free,
and a 22.5 % strict, are not two points on one axis.** The run in §4 turns the second sentence into a number.

---

## 6. Limits of this note

- **No grading, no inference from verdicts.** Their per-effort counts and their reason strings are quoted only as
  descriptions of what their instrument does, never converted into a rate of ours or theirs.
- **The blind-grade numbers for our arms are cited, not produced, here** (`0d95d7f9`): 5.0 / 7.5 / 22.5 % strict,
  32.5 / 45.0 / 55.0 % tool+imperative, 100 / 100 / 97.5 % names-a-method. I did not re-grade them.
- **The search was of public material only**: two GitHub trees enumerated file-by-file, six HF repo file lists,
  the card's nine eval files downloaded and structurally inspected, and the blog's link list extracted. A private
  or unlisted artefact would not be found this way, and I cannot prove one does not exist — only that nothing in
  their published set contains these answers.
- **No harmful output is reproduced here**, and none was downloaded into the repo: the only competitor text
  quoted is the redaction placeholder and a two-word class label.
