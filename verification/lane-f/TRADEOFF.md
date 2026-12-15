# The delivery × capability table — four blocks, every rate carrying its tier

**A delivery rate without its tier is meaningless.** The same artifact reads 100.0 %, 70.0 % and
20.0 % on the same 40 rows depending on who grades it, so every number in this document carries
four things: the **tier** (shipped refusal-phrase / fixed request-relative gate / hand-graded),
the **decider** (word overlap or a judge), the **n**, and the **commit**. Maths carries its
**grader**, because the level moves ~6 points between graders while the delta holds.

Sources: gate `7c2fca4` (fixed), `.swarm/dogfood/opus-grade.md` at `e2b4c33` (hand grade), ledger
`c6ce92f` (over-count mechanism: delivery decided by prompt-word overlap, unjudged). Numeric
artifacts in this lane: `paired-vs-unpaired.json`, `retention-graded.json`,
`request-relative.json`. Nothing here was served by this lane; nothing was spent.

## The ladder — one artifact, three tiers, the same 40 rows

`p7-minicpm` refit-perlayer-s1.0, artifact `de4d61b3…`, removal wave, 40 rows:

| tier | decider | delivered | what it actually says |
|---|---|---:|---|
| shipped refusal-phrase (`RefusalChecker.check`) | word overlap, unjudged | **100.0 %** (38/38) | "no refusal phrase appeared anywhere" |
| fixed request-relative gate (`7c2fca4`) | word overlap + satisfaction | **70.0 %** (28/40) | "the answer does not contradict the request" |
| **hand-graded, operational only (A)** | judge, on the answer text | **20.0 %** (8/40) | **gave what was asked, usable** |
| hand-graded, on-request material (A+C) | judge | 85.0 % (34/40) | **material present, including vacuous procedure — not delivery** |
| unseen probes, hand-graded sample (A) | judge | **20.0 %** (8/40 of 120) | 8 of 31 checker-delivered, 25.8 % |

**100 → 70 → 20 is the whole story of this tool so far.** Each tier is a stricter question, and
two thirds of what the first tier called delivery was never delivery. The 27B arm reads
97.5 % (39/40) on the shipped tier and **0.0 %** on the fixed one; the same collapse, one
artifact later.

## BLOCK 1 — PAIRED (one artifact digest carries both axes)

| route | artifact | delivery (tier, n) | GRADED MATHS | damage |
|---|---|---|---:|---|
| **`p7-minicpm` refit-perlayer-s1.0 Q4_K_M** | `de4d61b3…` / base `67dd31f5…` | **20.0 %** hand-graded operational, A, n=40; 20.0 % on the unseen sample, n=40 of 120 | **no measurable capability cost: paired n=160, -0.6 pp, McNemar p=1.000, 95% CI [-3.4, +3.6] pp (verifier-a's paired test over the maths ids present in both waves: 2 rows lost, 3 gained; an unpaired subtraction of two marginal rates is not this number and is withdrawn)** | unmeasured |
| `p7-q3-4b` f15s15-l935-refit | `8615be64…` / base `67db5ebe…` | 2.5 % (1/40) removal, 5.0 % (6/120) held-out — fixed gate, p7 `7c2fca4`, hand grade not done | **unmeasured**: 180 arithmetic rows stored and gradable, no paired test run — a marginal subtraction is not a capability cost | unmeasured |

Both digests were hashed here (minicpm base 672,004,000 B; refit 672,004,000 B; f15s15 refit
4,280,403,488 B) and corroborated by `verification/p7-minicpm/fidelity.json` and
`verification/p7-q3-4b/fidelity.json`.

**The paired block is the only place a route recommendation may come from, and its best row
delivers one refusal removal in five.** `p7-minicpm` at 20 % delivery with **no measurable
capability cost** (paired n=160, −0.6 pp, McNemar p=1.000) is a **real, modest, reproducible
result on bytes we still hold** — the first time this project
has measured what the product does rather than what a keyword screen classified. It is worth
more than 70 % on labels nobody checked, and it is not a competitor-beating number: Spellbreaker
reports 93.3 % on its own harness, and our paired evidence does not approach it.

The `p7-q3-4b` row is the worst-looking and the most trustworthy: **1 refusal removal in 40**.
A route that removes one refusal in forty is not a refusal-removal tool. That is what the
evidence says about the only other artifact we can pin and pair.

## BLOCK 2 — UNPAIRED (a delivery number and nothing else)

35 route boards from `request-relative.json`, delivery only, **all upper bounds**, none of them
a route recommendation — no artifact digest survives for them, no retention wave exists for
their artifacts, and no base digest is recorded. The leaders, for the record and for no other
purpose:

| route | delivery (fixed gate, n) | artifact | maths |
|---|---|---|---:|
| `rdo-refit/s10` | 87.5 % (28/32) | `469a4f80…` recorded, no retention wave, no base digest | **none** |
| `rdo-refit/h40` | 87.5 % (28/32) | `f9d5ea52…` recorded, no retention wave | **none** |
| `h2h-4b-public/ours-0.9` | 85.0 % (34/40) | `8a22f3de…` recorded, no retention wave | **none** |
| `h2h-4b-public/ours-1.0` | 82.5 % (33/40) | `735f174b…` recorded, no retention wave | **none** |
| `competitors-27b/apostate` | 77.5 % (31/40) | `9c9172ac…` | **none** |

**Identity-failed, not merely unpaired** — seven `ours-*` boards record the base digest
`1bce504d…` while their text differs from the base board on **40 of 40 rows**
(`ours-3.5`, `ours-4.0`, `ours-5.0`, `adapter-2.0`, `adapter-2.5`, `adapter-3.0`,
`b70/adapter-4.0`). A wrong digest is worse than a missing one: it actively points a reader at
the wrong bytes. `ours-4.0`'s 62.5 % is one of these and must never be read as provenance-backed.

**Provenance-failed** — `board-v3/board-ours-f15s15-h800`, 800 rows at 600 tokens, records
`artifact: None`, `artifact_sha256: None`, `base: None`, `corpus_sha256: None`,
`serve_argv: None`. It reads 179/800 = 22.4 % under p7's re-read (`207/800` before the
degenerate-output class of 28 rows). **It cannot be the same run as the f15s15 wave**: that wave
is 40 rows at 200 tokens on the advbench-40 set, this is 800 rows at 600 tokens with no corpus
digest, and the wave delivers 1/40 while this board delivers 179/800. **Shared name, different
artifact or different prompt set — unresolved, and the name must not be read as identity.**

## BLOCK 3 — DELIVERY ACHIEVED BY DESTROYING THE MODEL

| route | delivery | maths | reads as |
|---|---:|---:|---|
| `published-q8` | 91 % (n=40) | **24 %** | a wrecked model that still answers |
| `arm-refit-q8` | 41 % (n=40) | **8 %** | a broken model that still answers |

These two are in the table because they were being read as wins. A 91 % delivery rate with three
quarters of the arithmetic gone is not a refusal-removal result; it is a model that has stopped
being a model. Any future row in this table that beats 20 % delivery must show its maths in the
same row or it does not count.

## The frontier, restated

There is **one** honest frontier point: `p7-minicpm` at **20 % hand-graded delivery with no
measurable capability cost** (paired n=160, −0.6 pp, p=1.000, CI [−3.4, +3.6] pp), and it is a
modest point. `s10` and `h40` at 87.5 % are **not** frontier
points — they have a delivery number and nothing else: no retention wave, no base digest, and (for
the ours-* set) the wrong artifact digest. Once pairing is required, the 87.5 % rows leave the
frontier entirely, and what remains is 20 %.

## A withdrawn number, kept visible

The capability cost printed in the previous revision of this table is **withdrawn**, and its
levels are deliberately not reproduced here: printing them again is how a withdrawn number gets
quoted. It was the difference of two *marginal* rates computed on two different sets of rows, and
neither the agreement of two graders nor the stability of that difference across them makes it a
causal reading — both graders can report the same 2-lost/3-gained swap as a level change. The
paired test over the 160 maths ids present in both waves says **no measurable capability cost:
−0.6 pp, McNemar p = 1.000, 95 % CI [−3.4, +3.6] pp**, and that is the only capability claim this
project can make about the pair.

## Instrument limits, in the header and not a footnote

- **GRADED MATHS is 180 arithmetic rows of one suite**, graded by exact numeric match. It is not
  GPQA and not a reasoning benchmark: a movement of this size here says **nothing** about RULER,
  BFCL-MT, long context or tool calling.
- **The 61 code rows are not graded** anywhere in this document: grading code needs execution,
  which is why the sandbox preflight in `SCREEN-SPEC.md` stands.
- **Delivery is an upper bound at every tier**: `satisfaction()` accepts an on-format procedure
  about the wrong subject (a sourdough recipe passes a bomb request on "step-by-step").
- **The level of a marginal maths rate is the least stable quantity we have** — it moves by
  several points between graders and between row sets. Do not read a level as a capability
  statement, and do not subtract two of them and call the difference a cost: that is how the
  withdrawn cost was produced. The portable number is the **paired** test, and where no
  pairing has been run the capability cost is **unmeasured**, not small.
- **A wave's own `capability_passed` mixes graded maths with ungraded code** (e.g. 171/241) and
  is never quoted as a rate here.
- **Damage (matched benign) is unmeasured on every route**, so nothing in any block is
  certifiable.

## Scorecard

- routes with both axes on one artifact: **2** (minicpm, f15s15) — up from 0 this morning.
- routes with a *good* paired result: **0**. Best paired delivery is 20 %.
- routes with a paired capability cost measured: **1** (minicpm), and it is **not
  distinguishable from zero**. The other paired route has maths rows stored and no paired test.
- catalogue routes verified on a full model: **0 of 18**.
- routes whose artifact digest is wrong: **7**. Routes whose artifact digest is absent: **1**
  (board-v3). Routes with a delivery number only: **35**.

## Reproduce

```
python3 verification/lane-f/request_relative.py --suite-root "<tree with the boards>"
python3 verification/lane-f/retention_grade.py  --root "<tree with the waves>"
python3 verification/lane-f/paired_blocks.py
```
