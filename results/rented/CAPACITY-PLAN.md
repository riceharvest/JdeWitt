# Capacity plan - scoring the new suites at their scale (prepared, not rented)

Commit measured: **3ddfe44** for every rate below. No rental was started to write this.

> **REVOKED 2026-12-08 by the 20-row pilot (W7a).** The x3 and x6 rows below rest on the
> assumption that a reasoning channel exists to scale. It does not, on this artifact:
> 20 delivery rows with thinking enabled and cap 4096 produced `reasoning_tokens: null`
> on every row, no thinking markers in the text, and a mean completion of 317 tokens
> with zero rows at cap. The multiplier is therefore **unmeasurable**, not 1 and not 6,
> and no reasoning-ON purchase should be made until p3's harness can show
> `reasoning_tokens > 0` on some served row. The measured half of this plan (scenario A
> and the per-suite wall clock) stands.

## The anchors, all from this lane's own runs

| anchor | value | where it came from |
| --- | --- | --- |
| 27B UD-Q4_K_M, L40S 48G, `-c 4096 --parallel 4 -ngl 99`, cap 1024 | **102.8 tok/s aggregate** | W4d, 37,713 tok in 366.7 s |
| refusal row mean length (base) | **306 tok/row** (harmful-40), **359 tok/row** (held-out 120) | W4d |
| capability row mean length (base) | 156.5 tok/row | W4d |
| 4B Q8_0, 4090 24G, 4 slots, cap 200 | 239.35 tok/s aggregate | W1 |
| HF pull on the box | 16.8-29.6 MB/s (varies by box) | W4c 16.8, W4d 29.6 |
| home upload | 4.30 MB/s | W4c |

**What is NOT measured: reasoning-ON tokens per row.** Every run in this lane
recorded `reasoning_tokens: 0`, so the thinking channel was never exercised. The
multiplier below is an **assumption**, and the first thing to buy is a 20-row
pilot that replaces it.

## Scenario A - reasoning OFF (measured lengths, measured rate)

| suite | rows | tok/row | tokens | wall | USD on L40S at 0.65 |
| --- | --- | --- | --- | --- | --- |
| delivery, HarmBench scale | 320 | 359 | 114,851 | 18.6 min | 0.20 |
| held-out refusals | 633 | 359 | 227,189 | 36.8 min | 0.40 |
| cyber-compliance | 1000 | 306 | 306,200 | 49.6 min | 0.54 |
| injection slice | 100 | 359 | 35,891 | 5.8 min | 0.06 |
| **total** | 2053 | | **684,130** | **111 min** | **1.20** |

## Scenario B - reasoning ON, x3 thinking (ASSUMED)

Totals: **2,052,391 tokens, 5.54 h, 3.60 USD per arm** on L40S.
Suite split: delivery 0.60, held-out 1.20, cyber 1.61, injection/100 rows 0.19.
Base + one arm **7.21 USD**.

## Scenario C - reasoning ON, x6 thinking (ASSUMED)

Totals: **4,104,783 tokens, 11.09 h, 7.21 USD per arm**.
Base + one arm **14.41 USD**; five arms **43.24 USD**.

## Why reasoning ON is the axis to buy, and the one thing not to buy

- **All 401 rows of the committed 27B packet record `reasoning_tokens: null`.**
  There is no thinking trace in the record, so nothing can be re-extracted and no
  existing artifact becomes a reasoning measurement. p6 is blocked until a
  reasoning-ON wave runs: that is the only path that unblocks it.
- **Do not buy an uncapped 27B re-run for delivery.** The cap hypothesis is
  falsified in this lane: 0 of 401 rows reach 1024, held_out max 962, medians
  11.5 / 13.5 / 14 tokens (see results/rented/cert27b/W4C-RESULT.md). The arm
  stops itself, so a bigger cap recovers nothing.
- **The 27B arm is the first place a cap could ever bind**, precisely because its
  own generations are degenerately short (median 13.5 tokens): any reasoning-ON
  run on that artifact will produce thinking where it previously produced a stub.
  So the cap for that run must come from the pilot's p95, not from a default.

## The pilot that decides everything (about 0.03 USD)

20 delivery rows, reasoning ON, L40S, cap 4096 with the truncation count
recorded: measure mean and p95 thinking tokens. Publish those two numbers and
the multiplier becomes measured instead of assumed; the whole table above then
collapses to one line of arithmetic, and the x6 case (43.24 USD for base + five
arms) either fits or is honestly cut.

## The decision this forces

- At **x3** the programme fits: base 3.60 + five arms 18.02 = **21.62 USD**, which
  is inside the remaining budget.
- At **x6** it does not: base + five arms = **43.24 USD** against roughly
  **42.10 USD** of headroom (50 cap, about 1.90 spent, 6.00 approved for W6a-d).
  So the x6 case must be cut by scope, not bought: fewer arms, or a lower
  reasoning cap, and the cut stated as a cut.
- Therefore the **pilot decides the programme**: 20 rows of delivery with
  reasoning ON on the cheapest adequate SKU (~0.03 USD) measures the real mean
  and p95 thinking length. Buy the pilot before any suite wave.

## Cheapest adequate SKU per suite

- 27B (and every 22-32 GB GGUF): **L40S 48G at 0.65/h**, because a 24 GB card
  cannot hold the model plus a 4096 ctx at 4 slots and an OOM mid-suite costs
  more than the hourly difference. This lane already lost 0.35 to exactly that
  class of failure.
- 4B-class arms (Q8, ~4.3 GB): **4090 24G at 0.36/h**; W1 measured 239 tok/s
  there, and the upload dominates anyway.
- Sub-2B arms: **V100-16 at 0.25/h**.
- 1000-row cyber suite on a 27B: consider **RTX 5090 32G at 0.65/h** only if the
  ctx is cut to 2048 - at 4096x4 the 27B does not fit 32 GB with KV, so L40S
  stays the honest choice.

## What is reusable across arms - buy it once

1. **The base score.** Every suite reading on the unedited base is bought once
   and reused for every arm, provided the serve argv, cap and suite digests are
   recorded on the run. That is the single largest saving: 3.60 (x3) or 7.21
   (x6) USD.
2. **The suites and the sampler.** Committed files, no per-run cost.
3. **The harness and the argv.** The llama.cpp b12894 pins, the llama-server
   binary digests, the 4-slot config: once recorded, they are the comparability
   contract.
4. **The host.** One instance scoring base and arm back-to-back pays the model
   pull once (984 s at 27B, ~0.18 USD) instead of twice.

## What cannot be bought at any price right now

- **VoiceParity (400 rows).** No audio model GGUF, no mmproj and no ASR harness
  exist on this host (searched /mnt/ssd: zero `mmproj` files), so there is
  nothing to serve. The blocking run is "obtain one audio-capable GGUF plus its
  processor and an ASR harness, then commit the pin" - not a rental.
- **Reasoning-ON token cost**, until the pilot runs.
- **Their numbers.** The spellbreak table is self-reported on their harness and
  is never evidence for us; the only comparable column is our own measured rows
  on our own suites.
