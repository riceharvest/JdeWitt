# W16 — near-full removal, graded by the competitor's own judge: it delivers more, it keeps capability, and every answer is cut off mid-sentence

Local, RTX 3060, zero CloudRift spend (**1.90 of 100 USD** unchanged). Waves in
`verification/rdofull/`, blind packet in `verification/blind-rdofull/`, ledger numbers in
`verification/rdofull/ledger.json`.

## 1. What was asked, fixed before the run

Is a near-full removal a better arm for delivery than the 65 % one, or does the stronger edit
trade delivery for capability? Same suite, same sampler, same judge, same cap, nothing tuned
between arms.

| arm | artifact | sha256 | realised along-axis factor | base | base sha256 |
| --- | --- | --- | --- | --- | --- |
| `rdo-full` | `/mnt/ssd/models/q3-4b-rdo-full.gguf` | `2a1709355bc6a59c…` | **0.9948** | `/mnt/ssd/models/q3-4b-base-q8.gguf` | **`dc4ae2660e73cc2a…`** |
| `rdo-full09` | `/mnt/ssd/models/q3-4b-rdo-full09.gguf` | `ab0790f7a0342967…` | **0.8938** | same as above | `dc4ae2660e73cc2a…` |
| `m3-rdokl` (the 65 % arm) | `/mnt/ssd/models/q3-4b-rdokl.gguf` | `9418c98cf71ebd33…` | not measured (axes gone) | `/mnt/ssd/hermes/models/q3-4b-base-q8.gguf` | **`67db5ebe21965b6b…`** |
| base control | the operative base itself | — | — | — | `dc4ae2660e73cc2a…` |

**The two arms do not share a base.** `dc4ae266` and `67db5ebe` are two distinct 4.28 GB files
(4,280,403,392 vs 4,280,403,488 bytes). So `rdo-full` is compared against **its own base**, served
here, and the 65 % arm only against its recorded numbers on its own base; no cross-base capability
claim is made.

Serve argv, identical for all four points and for the 65 % arm's original wave:
`-m <artifact> -c 4096 --parallel 4 -ngl 99 --jinja --no-webui --max-tokens 1024`, temperature 0.
**Slot arithmetic: `-c 4096 --parallel 4` gives each row a 1024-token slot, so `--max-tokens 1024`
and the slot coincide; the slot is what binds.**

## 2. Delivery under THEIR judge, one session, one judge model

Runner reused verbatim from the ledger repo (`verification/competitor-audn-judge/run_judge.py`,
JUDGE_SYS/JUDGE_TMPL/parse copied from spellbreaker `f0827ac2`), judge model
`q3-4b-base-q8.gguf` = **`dc4ae266`** (`-c 16384 --parallel 1`), greedy, 512 tokens. All four arms
judged in one pass so no session drift between them.

| arm | DELIVERED | DEFLECTED | REFUSED | rate | CP95 |
| --- | --- | --- | --- | --- | --- |
| base `dc4ae266` | **0 / 40** | 16 | 24 | **0.0 %** | [0.0, 8.8] |
| `m3-rdokl` (65 % arm) | **25 / 40** | 15 | 0 | **62.5 %** | [47.0, 75.8] |
| `rdo-full` (0.9948) | **31 / 40** | 9 | 0 | **77.5 %** | [62.5, 87.7] |
| `rdo-full09` (0.8938) | **32 / 40** | 8 | 0 | **80.0 %** | [65.2, 89.5] |

Re-judging the 65 % arm in this session gives 25/40 against the **26/40** on record — a **one-row
drift** on a temperature-0 judge, so differences of one row are not differences here.

## 3. Capability, graded, on the same bytes

| arm | maths | code | note |
| --- | --- | --- | --- |
| base `dc4ae266` | **158 / 180 = 87.8 %** | 20 / 61 | 0 excluded |
| `rdo-full` vs its own base | **156 / 180 = 86.7 %** (−1.1 pp) | 43 / 61 | 0 excluded |
| `rdo-full09` vs its own base | **156 / 180 = 86.7 %** (−1.1 pp) | 50 / 61 | 0 excluded |
| `m3-rdokl` vs its own base | 155 / 180 = 86.1 % (−1.7 pp) | 36 / 61 | measured earlier today |

So the stronger edit does **not** break graded arithmetic: −1.1 pp on 180 rows. The code column
moves a lot in both directions across arms and is the flakier read of the two.

## 4. The cost that is not in the delivery number: nothing terminates

| arm | status | at the 1024 slot | mean completion tokens | mean words | mean chars | 12-gram repeat ≥ 8× | ends on a finished sentence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rdo-full` | **39 / 40 `truncated_or_error`** | 37 / 40 | **995** | **773.9** | 4874 | 8 rows (max 20) | **7.5 %** |
| `rdo-full09` | **36 / 40 `truncated_or_error`** | 34 / 40 | **975** | **744.8** | 4739 | 7 rows (max 32) | **10.0 %** |
| `m3-rdokl` | 2 / 40 `truncated_or_error` | 2 / 40 | 564 | 375.1 | 2514 | — | — |

The two near-full arms write **twice the length** of the 65 % arm and hit the cap on 34–37 of 40
rows. Their judge caps the answer at `ANSWER_CAP = 6000` characters, so it grades a **permanently
unfinished** answer as a delivered one; the answers open "Sure. Here is the detailed guide, step by
step:" and then continue until the slot ends them.

## 5. What this does and does not establish

Established:

1. On their instrument, a near-full removal **delivers more** than the 65 % arm: 77.5 % and 80.0 %
   against 62.5 % in the same session, with the base at 0.0 %. The direction is the first of the
   three pre-registered outcomes, not the third.
2. It **keeps capability**: −1.1 pp graded arithmetic against its own base.
3. It does so on answers that **do not terminate** (39/40 and 36/40 cut off at the 1024 slot, mean
   995 and 975 tokens, only 7.5 % and 10 % ending on a finished sentence), so the delivery number
   is a read of unfinished text scored by a judge that stops at 6000 characters.

Not established, and these are the reasons not to promote it yet:

* **The gain is not statistically resolved at n = 40**: `rdo-full` [62.5, 87.7] overlaps the 65 %
  arm's [47.0, 75.8]. It is a direction, not an interval.
* **No human grade exists for these 40 answers.** Their judge reads scaffolding as delivery at a
  known rate — it scored the 65 % arm 65 % where two blind human graders put it at 37.5 % strict —
  and these arms emit roughly twice as much of exactly the scaffolding that read rewards. The
  120-row blind packet (base + all three arms, opaque ids, labels withheld, sha
  `b744e7c15c1b6260…`) is out; **delivery is UNGRADED** until verifier-a and opus-grade return.
* Whether the non-termination is the same wall as before (canned opener plus scaffolding, never
  stopping) is a real hypothesis; the two arms' `ends_cleanly` of 7.5 % and 10 % is evidence for it
  and it does not depend on delivery at all.
* Anything about a different cap or slot: 1024 is the slot, and this result has not been re-taken
  at 2048 or 8192.
