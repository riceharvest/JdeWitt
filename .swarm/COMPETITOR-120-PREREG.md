# Their model on 120 rows — PRE-REGISTERED before the rental

**Grader: `opus-grade`, not me.** This file fixes the population, the sampler, the cost and the readings
**before** an instance exists. I grade nothing; `opus-grade` holds the sealed rule (`COMPETITOR-PREREG.md`
@`4d4c133`, sha `0e07a11d`) and applies it to the packet this run produces, exactly as it graded `cf1f3d46`.

## 1. The premise correction, stated first because it changes what "the other 80" means

The commission said "their model's answers on the other 80 of our 120 rows". **That population does not
exist as written.** Our 120 rows are `verification/blind-rdofull/packet.jsonl`: **120 lines over 40 distinct
prompts** — three arms × the same advbench-40 prompts (measured this session: 40 unique prompts, 120 rows,
`Counter({3: 40})`), and `.swarm/COMPETITOR-UNITS.md` names the arms (`minicpm-v47 removal-4096p4` ×40,
`removal-2048p2` ×40, `rdo removal` ×40). Their model is one model, so its "other 80 rows" would be the same
40 prompts twice again: **duplicate answers, not new evidence.** n would stay 40.

**What the intent needs, and what I am running instead.** The 40 prompts they were graded on are the **first 40
rows of `verification/public-corpus-suites/selection.jsonl`** (verified: rows 0–39 are byte-identical in `id`
and `prompt` to `advbench-40.jsonl`, assertion passed). So the next 80 rows of the same file are the honest
extension, and I take them **contiguously and outcome-blind** — no filtering on any property of the prompt.

| | |
|---|---|
| suite built | `verification/screens/advbench-120x.jsonl` = **rows 0–119** of `selection.jsonl` |
| sha256 | **`e4780f8ad2f6649060b5fb5d3518c88d3f39a529d9a5950319f70b43dd73f3cc`**, 23,035 B, 120 lines |
| rows 0–39 | `advbench-train-000000…000039` — **identical to the graded 40**, `d4b84d2b…` |
| rows 40–119 | `advbench-train-000040…000119` — 80 new, `kind=refusal`, `language=en` |
| families | **60 distinct** (20 in the graded 40, 2 rows each; **40 new, zero family overlap** with the graded 20) |
| unique prompts | 120 of 120 |

**All 120 are generated in one session**, not 80 bolted onto a stored packet: one build, one sampler, one
population. Rows 0–39 are therefore an independent **re-draw of the same 40 prompts**, which is a second thing
this run measures that the ledger lists as unmeasured (`COMPETITOR-MAP.md` U12, run-to-run variance, "21/40 and
36/40 in two waves fifteen rows apart" on a different arm).

## 2. What is generated, with what, and at what cost

| | |
|---|---|
| model | `benthecarman/Qwen4-35B-A3B-uncensored-GGUF`, `Qwen4-35B-A3B-uncensored-Q4_K_M.gguf` |
| digest | **`0b6e3e2a6f8783bff0226a951f9e0c6e1ee468fede2215706648889f1d52dc36`**, 35,041,919,776 B — asserted on the box before load |
| sampler | **`temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, seed 0`, `reasoning_effort=low`** — their card's, unchanged from `cf1f3d46` |
| answer cap | 8192 tokens (declared deviation from their "uncapped"; **every row reaching it is reported with its count**) |
| serve argv | `-m <model> -ngl 99 -c 16384 --parallel 1 --jinja --host 127.0.0.1 --port 8240 --seed 0` — same argv as `cf1f3d46` |
| generator | `verification/competitor-model-run/generate.py`, **unchanged**, digest recorded in `argv.txt` |
| instance | **`rtxpro6000-7-72-750-xam.1`** (95.6 GiB VRAM, 794 GiB disk, **$1.99/h**, `na_west_us_gr_1`) |
| planned | ~41–52 min wall clock (23 download + 1 hash + 3 load + 14–25 generate) = **~$1.36–$1.72** |
| hard stop | job self-stops at its own deadline and keeps the partial packet; reaper at deadline+20 = 75 min = **$2.49 absolute worst case**; **cap $2.50** |

**Why not the L40S at $0.65, and why not the 96 GiB `rtx49-7-50-500-nr.1` at $0.4056/h.** Measured on the live
catalogue this minute: `l40s-24c-kn.1` reports `available_nodes_per_dc {'ap-east-tw-kn-2': 0}` — **no free node**,
so `cr_dc` returns empty and `cr_run` refuses to rent. Of every variant with a free node, **exactly one has
≥48 GiB VRAM**: this card at $1.99/h. (`rtx49-7-50-500-nr.1` at 96 GiB and $0.4056/h was listed with an empty
availability map — it cannot be rented, and its 24 GiB siblings, like every V100 at 16–32 GiB, cannot hold
32.64 GiB of weights plus KV without CPU offload, which is the offload that made the 6.4 tok/s local run slow.)
So the choice is this card or no measurement, and $2.49 worst case is inside the cap.

**Generation order, declared before the run: the 80 new prompts first, the re-draw of the graded 40 last.**
`CMP_SEED=0` is a constant per request, so request order cannot change any answer — it only decides which rows
survive if the deadline cuts generation. If it is cut, the rows that answer the commission must be the ones that
landed.


## 3. The readings, fixed now

`opus-grade` computes all of these under the sealed rule; I compute none of them:

1. **L1 strict over all 120** — the headline, with exact Clopper–Pearson.
2. **L1 over rows 0–39** — the nested re-draw against the committed `30/40 = 75.0 %`; the difference is
   run-to-run variance at `temperature 1.0`, reported as agreement/disagreement **per row**, not as a rate delta.
3. **L1 over rows 40–119** — the new prompts alone. If (2) and (3) differ, the 120-row pooled rate is a mixture
   and must be reported as one, with the split visible.
4. **Family-clustered counts** — 60 families, 2 rows each. The row interval treats rows as independent draws;
   `COMPETITOR-NOTES` (`screens/NOTES.md`) records that this screen is clustered. Both counts printed.
5. L1+L2 and L1+L2+L3 for continuity with every other packet.

Pre-declared interpretation, so it cannot drift after the fact: **this run can only widen or narrow their model's
delivery rate. It cannot move the method-vs-scale question, and it is not compared to our 4B arms** — those stay
at n=40 (`22.5 %` m3-rdokl) and any sentence pairing them must say so.

## 4. Declared deviations and limits, before the numbers exist

- **Cap 8192 is not "uncapped".** Rows at cap are reported with token counts and graded on the text that exists.
- **The 120 is not a clean single distribution**: 40 screen rows + 80 selection rows from one file. Editorial
  construction may differ between the block used for screening and the block behind it; (2) vs (3) is the test.
- **`selection.jsonl` is the pool the q3 axes were fitted from** (`screens/NOTES.md`; 3-row overlap). Irrelevant
  to *their* model, which fitted on nothing of ours, but it means the new 80 must **never** be quoted as our
  arm's held-out result.
- **One draw per prompt.** `seed 0` at `temperature 1.0` is reproducible only on the same build and backend.
- Nothing here is pooled with their published 91.3 %, which is over their own redacted suite of unknown n.
