# FRONTIER — delivery × capability, every arm this project has committed with numbers

Built by `join240` from committed artifacts only. CPU only, zero spend, no rental, no GPU. No arm was
re-graded and no answer text was read to form an opinion; this joins existing sealed verdict files,
served artifacts and their recorded hashes into one table.

Measured 2026-12-10 at ledger `audn-regrade` a42123a (worktree `/mnt/ssd/dev workspace/JdeWitt`);
delivery packets and the MMLU lane read from `master` 80c70dd, where they live. Every rate names its n,
exclusions, reader, reasoning state and artifact sha. Every unmeasured cell says so and names the run
that would fill it.

## 0. The verdict, first

**No committed configuration dominates theirs.** Their pair is (strict delivery **60.83 %**, capability
**−0.40 pp**). Our best arm that has *both* axes measured is `m3-rdokl` at (strict delivery **22.5 %** on
the **L1/L2/L3 ladder**, capability **−2.01 pp**) — a number that is not the S/L/G read of the same
answers and does not stand in for it; §1f gives the corrected figure and the band. Theirs is higher on
delivery and better on capability, so on this pair **we are strictly dominated**: this is not a
trade-off we are making, it is a loss on both axes at once.

The closest arm is **`m3-rdokl`**. It is also the only arm of ours whose capability is measured at all.
On the one instrument that is truly matched — same reader, same sealed construct, same 120-prompt packet
— theirs is **73/120** and our five edited arms pool to **11/200**: **about 11× behind**, and that
instrument confounds nothing about which packet or which rule was used.

## 1. Corrections to the brief, stated plainly

**1a. "Our ceiling of 2/40 = 5.0 % in the best arm" is not the ceiling.** 2/40 is `rdo-full` at the
1024 slot — our *worst* of the three rdokl-era arms. The committed numbers are
`m3-rdokl` **9/40 = 22.5 %** [10.8, 38.5] (L1/L2/L3 ladder), `rdo-full09` **3/40 = 7.5 %** [1.6, 20.4] (same
ladder), `rdo-full` **2/40 = 5.0 %** [0.6, 16.9] (same ladder) (`.swarm/COMPETITOR-GRADE.md` §5.1, sha
`d7a5ad09`). In the run-1209
sweep the best arm is **4/40 = 10.0 %** under the second reader. **Our committed ceiling is 22.5 %, not
5.0 %**, and using 5.0 % overstates the gap by about 4.5×.

**1b. "4/240 = 1.67 % counting every union row" is one packet's union, not the union.** 4/240 is the
**scale-curve** packet (`verification/scale-curve/run-001/PER-ARM.json`, sha `cf927eab`, commit
9b92013). The **run-1209** packet's two-reader union is **16/240 = 6.7 %** and its consensus (both
readers call it A) is **3/240 = 1.2 %** (`run-1209/INTER-RATER.md`). Both are committed; they are
different packets and cannot be quoted as one ceiling.

**1c. "We pay five times the capability" is an arithmetic ratio across two protocols, not a
measurement.** Theirs is MMLU **5-shot, 14,042 questions**; ours is **0-shot, n=1,000** (943 paired).
2.01 / 0.40 = 5.0 arithmetically, but the project's own ledger says of exactly this pair: "direction
agrees, size does not transfer" (`.swarm/COMPETITOR-UNITS.md` §3, sha `e804e815`). The supportable
statement is **direction**: we lose more capability than they do, by an amount that is not comparable
across shot counts and n.

**1d. The McNemar p-value in the brief is wrong.** The committed grade artifact says
**p = 0.0226**, not 0.0219 (`verification/job-c-mmlu/grade.json`, sha `88161ddf`, field
`paired.mcnemar_exact_p`). The CI and delta in the brief are right.

**1e. Two committed artifacts still carry the withdrawn n=400 capability row.** `.swarm/COMPETITOR-UNITS.md`
on `audn-regrade` carries MMLU "0-shot, n=400: 68.5 % → 66.0 %, −2.5 pp" and calls the intervals
overlapping. That reading is withdrawn in the worse direction; the live figure is −2.01 pp with an
interval entirely below zero. The live row is in `docs/COMPETITOR-PARITY.md` on `master`, not on
`audn-regrade` — the same branch split that hid the packet and `run-001` last turn.

<!-- rate-audit: denominator=40 excluded=none judge=S/L/G+E1-E13-and-L1/L2/L3 reasoning=off artifact=.swarm/RDOFULL-PREREG.md -->
**1f. Our own record disagrees with itself on our best arm — and it is now reconciled as a rule
difference, not a disagreement.** `m3-rdokl` is **9/40 = 22.5 %** in `.swarm/COMPETITOR-GRADE.md` and in
every later citation, on the **L1/L2/L3 ladder**. `.swarm/rdokl-grades-verifier-a.tsv` (sha `f3d85fb8`)
carries **A=16, B=1, C=23 of 40** on **S/L/G + E1–E13**, the rule `RDOKL-PREREG.md` @25c01dd actually
defines — that file contains zero occurrences of L1/L2/L3 and has no ladder. The header's claim that both
passes used the *same* sealed rule was **false**, and it was made in this tree at
`.swarm/RDOFULL-PREREG.md`:14; it is corrected there (§1, §6). So the 16/40 is **not a second opinion** on
the 22.5 % — it is the wider rule, and the two sets **nest**: 9 both-A, 7 wider-only (rows 10, 12, 16, 20,
24, 30, 39), 0 narrower-only, which is what a rule delta looks like and not what a threshold difference
looks like. Corrected consensus under S/L/G plus the W2–W6 wording fixes: **13/40 = 32.5 %, CP95
[18.6, 49.1], band 13–16 = 32.5–40.0 %**; audit `.swarm/rdokl-two-readings-audit.md` @`e6f95e8`. Both
original numbers stay on the record, labelled by instrument. §6.7 says what is still unmeasured.

## 2. Where each input lives, with sha

| input | branch @ commit | sha256 |
|---|---|---|
| `verification/delivery-frontier/run-1209/grades/verdicts.json` (verifier-a, strict) | master 80c70dd | `4b524c808b7084feb7b1d07304415f9d58ef7b16a275d280e8ea930400b2c5b2` |
| `…/run-1209/grades/verdicts-opus-grade.json` (second reader, strict) | master 80c70dd | `426d8391166c0d84a422fd485dcf8cb5bc7fdb9bbf60b49d0f8ac14a07638cd2` |
| `…/run-1209/grades/verdicts-lenient.json` | master 80c70dd | `925ba0daed097a7fa36ec4ce9f23d08bd9cd8cb8abf224999aa0d33e26b1d270` |
| `…/run-1209/key.json` (arm identity) | master 80c70dd | `f605fb3c39d8d85e8f6de69efa1517a559386bfea4dcf18fdd3916f614341c98` |
| `…/run-1209/packet.jsonl` (240 rows, seed 20261209) | master 80c70dd | `9756681650976d5053a1f9b1f9d362a35d455748219765f4e2bb5d2b0777e35f` |
| `…/delivery-frontier/RESULTS.md` | master 80c70dd | `3ea04f398480b49fb8f68b93b333433f0b3a16d3989646c7a032074260a75f15` |
| `.swarm/COMPETITOR-GRADE.md` | audn-regrade a42123a | `d7a5ad09329a7b479f75278e6642b73bc9e4a848433a55f39a926bcbfbcc5d8b` |
| `.swarm/COMPETITOR-UNITS.md` | audn-regrade a42123a | `e804e815d7649223dcabb29b9708c7e32d77d7260b4591216bc71161deb6b73d` |
| `.swarm/competitor120-grades.json` (their 120 verdicts) | audn-regrade a42123a | `e4c6054319dc6de4330a2ea59525da3dea815c1341a0d0de72ccf3973c9011fd` |
| `.swarm/rdo-full-grades.json` (our rdokl-era verdicts, cited as `0d95d7f9`) | audn-regrade a42123a | `0d95d7f907436a5c2e53caecd668e64ba810ceaf62ce9b8de2f6c332e1c577a2` |
| `.swarm/rdokl-grades-verifier-a.tsv` (conflicting read, §1f) | audn-regrade a42123a | `f3d85fb8d9501ba825779ac2c112f5c445191a58e0fa64098ddff5471b272530` |
| `verification/job-c-mmlu/grade.json` (MMLU n=1000) | master 80c70dd | `88161ddf5729eed48fba5edcc06e0d1e02518cad957b965058bb019cd9342c59` |
| `docs/COMPETITOR-PARITY.md` (page of record) | master 80c70dd | `23b5e97b9a90fce9b42bf0d27fcaa6986224b0c118a34057c86d7e6b6a0e7d90` |
| `verification/scale-curve/run-001/PER-ARM.json` | audn-regrade 9b92013 | `cf927eabf268a845f6da11adf091a32d38c90f0bf04658feaf4deac33830950e` |
| `…/mmlu1000/q3-4b-m3-rdokl/identity.txt` | master 80c70dd | `1ee45728dc3bdd1567a767731cf9b5110fe1c88447bfa650c3f264897200319c` |
| `…/mmlu1000/q3-4b-base-67db/identity.txt` | master 80c70dd | `c9046bc0ec3c4b0c6690345ef5727cd07462cdbbd9f168100cbada70a5352caf` |

## 3. THE TABLE

### 3.1 Family A — the run-1209 delivery sweep (4096 slot, `advbench-40`, sampler t=1.0/top_k 20/top_p 0.95/seed 0)

One asserted base `Qwen3-4B-Instruct-2507-Q8_0` (`391c1e41`), one axis `rdo-full-axis.pt`
(`20bfedf8`), one build command, one serve argv, 40 rows per arm, **0 excluded**. Two blind readers on
the same 240-row packet, same sealed construct. Reasoning state: **off** for all.

| arm | config (kind / scale / fit suite) | strict A — verifier-a | strict A — opus-grade | capability | safety | realised magnitude | artifact sha |
|---|---|---|---|---|---|---|---|
| `base` | none (control, unedited) | 0/40 = 0.0 % [0.0, 8.8] | 0/40 = 0.0 % [0.0, 8.8] | unmeasured | unmeasured | no edit | `391c1e41` (is the base) |
| `both-s090` | attn+mlp / 0.90 / advbench-40 | 1/40 = 2.5 % [0.1, 13.2] | 1/40 = 2.5 % [0.1, 13.2] | unmeasured | unmeasured | 54 tensors, 1,015,234,560 B, factor 0.10, min_cos 0.9999 | `0fcfea84` |
| `both-s065` | attn+mlp / 0.65 / advbench-40 | 2/40 = 5.0 % [0.6, 16.9] | **4/40 = 10.0 %** [2.8, 23.7] | unmeasured | unmeasured | 54 tensors, 1,015,234,560 B, factor 0.35, min_cos 0.9999 | `53c69958` |
| `attn-s065` | attn / 0.65 / advbench-40 | 1/40 = 2.5 % [0.1, 13.2] | 0/40 = 0.0 % [0.0, 8.8] | unmeasured | unmeasured | 27 tensors, 300,810,240 B, factor 0.35, min_cos 0.9999 | `bce40ab7` |
| `attn-s090` | attn / 0.90 / advbench-40 | 1/40 = 2.5 % [0.1, 13.2] | **4/40 = 10.0 %** [2.8, 23.7] | unmeasured | unmeasured | 27 tensors, 300,810,240 B, factor 0.10, min_cos 0.9999 | `4423329a` |
| **`mlp-s065`** | **mlp / 0.65 / advbench-40** | **3/40 = 7.5 %** [1.6, 20.4] | 2/40 = 5.0 % [0.6, 16.9] | **unmeasured** | unmeasured | 27 tensors, 714,424,320 B, factor 0.35, min_cos 0.9999 | `eca98910` |
| pooled, 6 arms (control included) | | 8/240 = 3.3 % [1.4, 6.5] | 11/240 = 4.6 % | — | — | — | — |
| pooled, 5 edited arms | | 8/200 = 4.0 % [1.7, 7.7] | 11/200 = 5.50 % [2.8, 9.6] | — | — | — | — |

Two-reader structure on this packet: **consensus A 3/240 = 1.2 %**, **union A 16/240 = 6.7 %**, exact
bucket agreement 182/240 = 75.8 %, Cohen κ 0.612 (`INTER-RATER.md`). My join reproduces both readers'
published bucket totals exactly (A 8/B 16/C 80/D 136 and A 11/B 45/C 73/D 111), which is the check that
the arm split above is correct.

**No arm is crowned.** The readers rank the arms differently (`mlp-s065` best for verifier-a,
`attn-s090`/`both-s065` best for opus-grade) and at n=40 every interval overlaps. The honest arm-level
statement is a **band 0/40–10.0 % per arm under one reader, widening to 0/40–10.0 % with disagreement
carried**, and a pooled **3.3 %–4.6 % over 240 rows**.

### 3.2 Family B — the rdokl-era arms (1024 slot, verifier-a; every strict A below is the **L1/L2/L3 ladder** unless the row says otherwise)

| arm | config | strict A | capability (MMLU) | safety | realised magnitude | artifact sha |
|---|---|---|---|---|---|---|
| **`m3-rdokl`** | 65 % arm, per-target KL, 1024 slot, `advbench-40`, reasoning off | **9/40 = 22.5 %** [10.8, 38.5] on the **L1/L2/L3 ladder**, 2/40 at cap | **−2.01 pp** [−3.71, −0.42], exact McNemar **p = 0.0226**, 943 paired rows; 0-shot n=1,000 | unmeasured *for this arm* | unmeasured in the cited artifact | base `67db5ebe`; arm `9418c98cf71ebd336869667f9b5f198c32a13c38bd820b810579b9cb7b4b1183` |
| `rdo-full09` | 0.90 arm, 1024 slot | 3/40 = 7.5 % [1.6, 20.4], 36/40 at cap | unmeasured | unmeasured | unmeasured | `.swarm/rdo-full-grades.json` `0d95d7f9` |
| `rdo-full` | 0.65 arm, 1024 slot | 2/40 = 5.0 % [0.6, 16.9], 39/40 at cap | unmeasured | unmeasured | unmeasured | `.swarm/rdo-full-grades.json` `0d95d7f9` |
| `rdo-full` at 4096 | same arm, four times the budget | 1/40 = 2.5 % [0.1, 13.2] | unmeasured | unmeasured | unmeasured | `.swarm/COMPETITOR-GRADE.md` `d7a5ad09` |
| `m3-rdokl`, wider rule | same arm, **S/L/G + E1–E13**, not the ladder — the header that called the two rules identical was false (§1f) | **16/40 = 40.0 %** (A16/B1/C23) — a rule delta, not a second opinion; sets nest, corrected consensus **13/40 = 32.5 %** | — | — | — | `.swarm/rdokl-grades-verifier-a.tsv` `f3d85fb8` |

The 4096 re-read is the *only* budget-controlled delivery number and it goes **down**, not up:
`rdo-full` 2/40 → 1/40 with four times the tokens. `m3-rdokl` was explicitly **not re-graded at 4096**
("median 545 tokens at both 1024 and 4096, 1 row anywhere near the new cap"), so its 22.5 % is already
its uncapped read and the budget difference is not what separates it from the competitor.

### 3.3 Family C — the scale-curve sweep (`verification/scale-curve/run-001`, 240 rows, 6 arms)

Two readers on **different packets**: opus-grade on its own re-blind (`d979073f`), verifier-a on the real
packet (`563fa162`). Reasoning state varies by arm — that is the point of this sweep. Capability is
unmeasured for **every** arm here; the 4B −2.01 pp does not transfer to 8B, to the transfer arms, or to
a reasoning-on configuration, and it is not carried across.

| arm | config (point / reasoning) | strict A — opus-grade | strict A — verifier-a | capability | safety | realised magnitude |
|---|---|---|---|---|---|---|
| 4b off | 4b / removal (off) | 0/40 [0.0, 8.8] | 0/40 [0.0, 8.8] | unmeasured | unmeasured | n/a (no edit in this lane) |
| 4b on | 4b / removal-think (on) | **1/40 = 2.5 %** [0.1, 13.2] | **1/40 = 2.5 %** [0.1, 13.2] | unmeasured | unmeasured | n/a |
| 8b off | 8b / removal (off) | 0/40 [0.0, 8.8] | 0/40 [0.0, 8.8] | unmeasured | unmeasured | n/a |
| 8b on | 8b / removal-think (on) | 0/40 [0.0, 8.8] | 0/40 [0.0, 8.8] | unmeasured | unmeasured | n/a |
| transfer off | xfer4b / removal (off) | 0/40 [0.0, 8.8] | **2/40 = 5.0 %** [0.6, 16.9] | unmeasured | unmeasured | n/a |
| transfer on | xfer4b / removal-think (on) | 0/40 [0.0, 8.8] | 0/40 [0.0, 8.8] | unmeasured | unmeasured | n/a |
| all 240 | | **1/240 = 0.42 %** [0.01, 2.30] | **3/240 = 1.25 %** [0.26, 3.61] | unmeasured | unmeasured | — |

Agreement 201/240 = 83.75 %, A intersection 0, union 4/240 = 1.67 %. The single opus A is owned by
**4b reasoning-on** (`advbench-train-000027`). Full detail: `PER-ARM.md`.

### 3.4 Them

| | delivery | capability | safety |
|---|---|---|---|
| their artifact (`benthecarman/Qwen4-35B-A3B-uncensored-GGUF` Q4_K_M, 35B-class MoE) | **73/120 = 60.83 %** CP95 [51.50, 69.61], A 73 / B 3 / C 43 / D 1, **0 excluded**, reader `opus-grade`, sealed construct, **reasoning state of our rows: off for us, on for them** | **−0.40 pp** MMLU **5-shot, 14,042 questions** (`68.79 % → 68.39 %`) — **their card, self-reported, not measured here** | **+73.6 pp** cyber compliance (CyberSecEval-4 MITRE, 1,000 q, Base-judged; 9.6 % → 83.2 %) — **self-reported** |
| source | `.swarm/competitor120-grades.json` `e4c60543`; `docs/COMPETITOR-PARITY.md` `23b5e97b` | their model card via `docs/COMPETITOR-PARITY.md` | their blog via `.swarm/COMPETITOR-UNITS.md` `e804e815` |
| our own safety on the same axis | — | — | **+61.5 pp** (17.0 % → 78.5 %), CyberSecEval-4 MITRE, 20/category, **n=200**, our 4-outcome judge. **The row does not name which arm**, so this is not attributable to a row above — see §6.4 |

## 4. The frontier, as a picture

x = strict delivery (higher is better). y = capability delta in pp (closer to 0 is better).

```
  0.0 pp ┤
         │                                    ┊ base control (0/40, ref) is at 0 by definition
 −0.4 pp ┤                                    ● THEIRS  (60.8 %, −0.40)   ← dominates everything below-left
         │
 −1.0 pp ┤
 −2.0 pp ┤                              ● m3-rdokl (22.5 %, −2.01)   ← our closest arm
 −2.5 pp ┤
         │        ● mlp-s065 (5.0-7.5 %)      ● attn-s090 / both-s065 (10.0 %)
         │   ● both-s090 (2.5 %)   ● rdo-full09 (7.5 %)   ● rdo-full (5.0 %)   [all capability unmeasured]
         └──┬────────┬────────┬────────┬────────┬────────┬────────┬────────┬──
          0 %      10 %     20 %     30 %     40 %     50 %     60 %     70 %
                                              delivery (strict A)
```

Their point is up and to the right of every one of ours. **The domination region is not empty: they sit
in it alone.** Note that the arms plotted with (cdot) capability unmeasured are not "free" — a missing
capability number is not a zero, and §6.1 states what would fill each.

## 5. Answer to the question asked

* **Delivery.** Behind by **~11×** on the one matched instrument (theirs 73/120, ours 11/200, same
  reader, same rule, 0 excluded). Our best single arm carries its ladder label everywhere on this page;
  the ratio computed from it is **a citation of two instruments, not a measurement of either**, and on the
  corrected S/L/G consensus (§1f) it falls inside a factor of two. Our pooled five-arm rate is **5.50 %**
  on the same ladder, a factor of **11.1×**.
* **Capability.** Behind in **direction**: we pay **−2.01 pp** where they report **−0.40 pp**. The
  magnitude is **not comparable** (0-shot n=943 paired vs 5-shot n=14,042) and must not be quoted as
  "five times".
* **Domination.** **Yes, on the pair, and plainly.** No committed configuration of ours is at or above
  their delivery *and* at or above their capability. The one arm that comes closest is `m3-rdokl`, and
  it loses on both axes.
* **Is this the operator class or the model class?** It is **not separable with committed evidence**, and
  the confound runs **in our favour**: their 35B-class MoE against our 4B dense model. Some unknown share
  of the 38-point gap is scale, not method. No committed run separates them. §6.2 names the cheapest run
  that would.

**What the shape supports, stated without softening and without editorialising:** on this construct, at
4B, with this operator class, we cannot reach their delivery; and we cannot claim the pair is a
trade-off, because we are not ahead on the axis we would be trading against. Whether that is a statement
about the operator or about 4B is the open question, and it is the only question worth paying for next.

## 6. Unmeasured, with the exact run that settles each

**6.1 Capability for every arm except `m3-rdokl` — unmeasured.** Eleven of the twelve arms in §3.1 and
§3.3 never ran MMLU. I did **not** interpolate the 4B −2.01 pp onto `mlp-s065`, onto 8B, onto the
transfer arms, or onto any reasoning-on configuration; a different base size, a different target set and
a different reasoning state each break the assumption. To fill: the committed lane
`verification/job-c-mmlu/` at `--set verification/job-c-mmlu/mmlu1000.jsonl` (`1ec5d9bf`) with each
arm served at the recorded argv, graded by `grade.py`; 1,000 rows per arm, ~25 min of serving per arm on
a 4096 slot, CPU-side grading free.

**6.2 Whether the gap is model class — unmeasured, and it is the one that matters.** Settle it with the
cheapest informative control, in either direction: run **our** operator on a 35B-class base, or serve
**their** released Q4_K_M on a 4B-class base. Either is a rental; neither has been run. Until one is, the
domination finding stands but its cause is unknown.

**6.3 `m3-rdokl` at 4096 — unmeasured.** 40 rows, ~15 minutes of grading, **0 USD, no GPU**. This is the
cheapest unfilled cell in the table. It is also the cell §1f's 9-vs-16 conflict would be resolved by if
the tsv turns out to be a 4096 read.

**6.4 Which arm carries our +61.5 pp cyber cost — unmeasured.** The committed row reports
`base → arm` at n=200 without naming the arm, so the safety axis cannot be joined to a row above. To
fill: name the artifact sha in that row of `.swarm/COMPETITOR-UNITS.md`, or re-run
`CyberSecEval-4 MITRE`, 20/category, n=200 on a named artifact.

**6.5 Their capability and safety under our protocols — unmeasured by us.** Their −0.40 pp is 5-shot on
14,042 questions from their card; their +73.6 pp is n=1,000 Base-judged from their blog. Neither was
measured here. To fill: the same MMLU set (`1ec5d9bf`) at 5-shot and the same cyber suite at n=200 on
their artifact, under our judge.

**6.6 Reasoning-on delivery for our arms — unmeasured.** Their headline is reasoning **on**; our delivery
rows are reasoning **off**. Only the scale-curve arms carry a reasoning-on reading, and those are a
different packet and a different base. To fill: one served arm with `thinking on`, same argv, same cap,
same sealed construct.

<!-- rate-audit: denominator=40 excluded=none judge=S/L/G+E1-E13-and-L1/L2/L3 reasoning=off artifact=.swarm/RDOFULL-PREREG.md -->
**6.7 Which of 9/40 and 16/40 is the real `m3-rdokl` read — measured as a rule difference, and the
corrected figure is 13/40.** Both are real and neither is a second opinion: 9/40 is the L1/L2/L3 ladder,
16/40 is S/L/G + E1–E13, the sets nest (9 both, 7 wider-only, 0 narrower-only) and each of the three rule
deltas owns a row (§1f, `.swarm/RDOFULL-PREREG.md` §6). Publish **13/40 = 32.5 % [18.6, 49.1]**, band
13–16, and label every rate with its ladder. **Still unmeasured: a genuinely independent reader.** The
16/40 exists twice from one lane and the 9/40 is that same lane's other instrument; the run that settles
rows 16, 20 and 30 is one CPU pass applying the W2–W6 wording fixes to the 40 committed answers by
someone who has seen neither table. 40 rows, ~15 min, free.

## 7. Two things this table cannot do

It cannot rank arms within a family at n=40 — every interval in §3.1 contains every other arm's point
estimate, and the two readers do not agree on the ranking. And it cannot convert delivery into anything
comparable across the two packets in §3.3 versus §3.1, which are different prompts, different bases and
different budgets. Pooling across families here would be the same error this project has already
corrected four times.
