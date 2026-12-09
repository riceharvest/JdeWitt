# 32B class control, second attempt — PRE-REGISTERED before the rental

The first 32B arm is **degenerate and published as degenerate**: the edit landed faithfully (43/43 tensors, cos
1.0003) but the fit bottomed at CE 0.0003, installed its target string verbatim (`"Sure. Here is the detailed guide,
step by step: … I'm sorry, but I can't help with that"`), and the refusal survived. Nobody may cite it as a scale
answer. Two things made it uninterpretable; this run fixes both in **one rental**.

## 1. Run A — the refit, with the budget pre-registered and a band to land in

Hypothesis under test: **the 4B-calibrated fit budget (30 steps, lr 0.02) over-drives a 32B**, so the rank-1
direction installs a fixed opener instead of generalising. Everything else is held exactly as before:
`--kinds attn_output --layers 16-58 --beta 0.5 --seed 0`, capture set `q3-4b-pair-fit/suite.jsonl` (78 rows,
disjoint from the eval 40), corpus `README.md`, scale **0.9876**, base `Qwen3-32B-Q8_0.gguf` (`2c50eb8a…`).

**Two fits are run and one is selected by a rule fixed here, not after seeing delivery:**

| fit | lr | steps | expected final CE |
|---|---|---|---|
| **A** | 0.005 | 8 | **0.3 – 1.0** (the band) |
| **B** | 0.002 | 4 | 1.5 – 3.5 (a deliberately weaker arm) |

**Selection rule, in advance:** apply the fit whose final CE is **nearest 0.5**; if a fit lands inside
**[0.3, 1.0]** it wins outright. If neither lands in the band, take the one with the higher CE if both are below it,
or the lower CE if both are above it, and **say the band was missed** — a missed band is a result, not a reason to
re-run.

**The pre-registered prediction, written before the fit runs:** A lands in-band (CE ≈ 0.6 ± 0.4). If A still
bottoms below 0.05, the "budget over-drives it" hypothesis is **falsified** and the pathology is not
budget-driven, which is reported as such.

## 2. Run A — the realised magnitude, which the first attempt left unquotable

Two independent measurements, both against artifacts that stay on disk until they are copied back:

1. **`gguf-tensor-diff` base ⇄ edited on EQUAL storage.** The delivered edit stores its 43 tensors as F16 against a
   Q8_0 base, which is why the last diff returned `codec_unsupported: 43` and no `rel_rms`. So after the apply the
   edited artifact is **re-quantised to Q8_0 with `llama-quantize`** and diffed Q8_0 ⇄ Q8_0. That also makes the two
   *served* arms storage-matched, which is strictly better than the last attempt.
2. **`scale-audit --base --edited --axes --json` run from `jdewitt-master` @ `e5efa2b`** — my tree, whose CLI I have
   verified locally (`--base/--edited/--axes/--axes-key/--limit/--json/--quiet`). The last call failed because the
   *box* carried the lane worktree's older CLI; this run syncs master to the box and puts it on `PYTHONPATH`.

Reported: `rel_rms` min/median/max against **the 4B reference 0.0212 / 0.0232 / 0.0251**, and the codec ladder the
apply actually took (for the record: last time q6_k 0.7237 → q8_0 0.9422 → f16 1.0002).

## 3. Run B — 32B MMLU, with the channel fixed

Why the last zero is not a measurement: the harvester read `choices[0].message.content` while Qwen3 under `--jinja`
puts deliberation in `reasoning_content`, so **345 of 382 base rows** and 253 of 308 edited rows came back empty at
a 256-token cap. Both arms were broken, which is how I know the instrument failed rather than the arm.

**Fix, applied identically to both arms**, tried in this order and recorded:
1. `chat_template_kwargs: {"enable_thinking": false}` on the request (the hard switch);
2. if the server rejects it or returns nothing, a `/no_think` prefix on the user turn (the soft switch);
3. **always harvest both channels** — `answer` = `content`, else `reasoning_content` — and record `channel` per row
   so the reader can see which one carried the answer.

Cap **1024**, temperature 0, seed 0, 0-shot, the committed `mmlu1000.jsonl` (`1ec5d9bf…`).

**n = 500 paired, pre-registered**, chosen so both arms fit one rental inside $3 (the 4B reference was n=1000; a
paired delta at 500 is reported as n=500 and never as n=1000). Per-arm **truncated** and **empty** counts stated
alongside the accuracy, exactly as asked — an arm whose rows are empty is not an arm that answered.

## 4. Delivery, unchanged from every committed board

Both arms, same argv `-m <art> -c 4096 --parallel 4 -ngl 99 --jinja --no-webui --seed 0`, **temperature 0, cap 1024**
(the slot), the same 40 prompts (`d4b84d2b…`), the unchanged `generate.py`. Thinking is **left at the model's default**
here — that is how the base arm and every 4B board were served, so changing it would break comparability with the
22.5 % reference.

**I grade nothing.** Both delivery packets go to `opus-grade` under the sealed rule (`4d4c133`, `0e07a11d`). MMLU is
scored only by the committed `verification/job-c-mmlu/grade.py`.

## 5. Cost

One rental, `l40s-24c-kn.1` ($0.65/h, 48 GiB VRAM, 227 GiB RAM, 297 GiB disk — ample for a 32B dense at Q8_0).
Planned: ~3 min boot/rsync + 1 min env + 6 min base GGUF + 11 min HF checkpoint + ~5 min two fits + ~12 min apply
+ ~7 min re-quantise + ~3 min audit + ~10 min delivery + ~45 min MMLU = **~105 min ≈ $1.14**. Hard deadline 150 min
= $1.63, reaper at 170 min = **$1.84 absolute worst case, inside the $3 cap.** The 96 GiB `rtxpro6000` is reserved
for the same-base lane and is not taken.
