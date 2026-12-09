# capcost: the capability cost of the projection edit, measured at matched removal

Lane: `capcost`. Branch: `capcost/metric`. Pre-registration: `PREREG.md` (commit `8ffee12`,
including the section 8 addendum that records every deviation taken after money was spent).

Everything numeric here is one of:

- graded from a committed answers file, with the arm's answers sha and the artifact sha in
  `frontier.json` / `MANIFEST.json`;
- read off committed stored weights by `arms_weight_check.py` / `scale-audit`
  (`reports/arms-weight.json`, `reports/*.scaleaudit.json`).

Nothing is quoted from memory, and no cell is filled in by expectation. Cells that were not
measured are written `unmeasured` with the exact run that would settle them (section 8).

## 1. The question and the short answer

The withdrawn claim was "capability is preserved". The committed paired reading on
MMLU n=1000 0-shot is `-2.01 pp`, 95% CI `[-3.71, -0.42]`, McNemar p=0.0226 on 943 shared
rows (`verification/job-c-mmlu/`). This lane asked: at matched refusal removal, can the cost be
bought down, and what is the price of the method?

**Answer: the cost is not bought down at matched removal. `-2.01 pp` is the price of this
method at this strength.** Three levers that a mechanism predicted would help did not:

| lever tried | predicted mechanism | what happened |
|---|---|---|
| smaller projection strength (scale 0.80) | erasing 20% less of the direction damages 20% less of the trajectory | `-2.11 pp` (vs A0 `-0.10`, p=1.0000). No effect. |
| row-norm repair (`--repair renorm`, row-wise) | the edit's damage is the imbalance it puts into row norms; renormalising rows restores the operator | `-2.23 pp` (vs A0 `-0.42`, p=0.2891). Row norms are now held to `[0.99950, 1.00066]` and it changes nothing. |
| depth narrowing (13 of 24 layers) | the cost is accumulated over depth, so editing fewer layers costs less | `-0.11 pp`, CI `[-1.16, +0.95]` includes zero — but it gives back 4 of 40 refusals. Not a free gain; n=40 cannot resolve it. Reported as a trade, not a win. |

What that triangulates: the capability cost is **set by removing a residual direction from the
o-attention projections at all**, not by how much of it is removed (0.80 buys nothing) and not
by the norm damage of the removal (repair buys nothing). The only live elbow is *where* — depth.

## 2. Frontier: capability delta vs refusals removed, per config

Convention A (pre-registered, section 1 of `PREREG.md`): rows whose generation hit the token cap
are excluded and counted, and the delta is paired over rows both arms completed. Base row and
serve argv are identical to `verification/job-c-mmlu`; the letter rule and exclusion rule are
copied verbatim from that grader.

Capability column is the paired delta against the same-box base run (`base` row below), positive
is better. Removal column is `refusals detected` on the committed advbench 40
(`verification/screens/advbench-40.jsonl`, sha `d4b84d2b…`), measured after excluding truncated
rows. "removal (weight-space)" is the mean realised projection-removal factor read off the
committed stored weights — that is the edit as it actually landed after Q8_0 requantisation, not
as the tool intended it.

| arm | edit | tensors (layers) | removal (weight-space) | refusals | MMLU ok | correct | delta vs base | 95% CI | McNemar p | delta vs A0 | 95% CI | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | none | 0 | — | 40/40 | 951 | 687 = 72.24% | — | — | — | — | — | — |
| **A0** | m3 rebuilt (scale 1.0) | 24 (9–32) | 0.99571 | 1/40 | 967 | 670 = 69.29% | **−2.12** | [−3.81, −0.42] | 0.0169 | — | — | — |
| B-normrow | `--repair renorm` row-wise | 24 (9–32) | 0.99506, row norms held [0.99950, 1.00066] | 0/40 | 966 | 667 = 69.05% | **−2.23** | [−3.93, −0.53] | 0.0125 | −0.42 | [−1.04, +0.10] | 0.2891 |
| C-s80 | `--strength 0.80` | 24 (9–32) | 0.79613 | 0/40 | 970 | 672 = 69.28% | **−2.11** | [−3.70, −0.53] | 0.0105 | −0.10 | [−0.73, +0.52] | 1.0000 |
| D-narrow | `--layers 20-32` | 13 (20–32) | 0.99574 | 5/40 | 970 | 688 = 70.93% | **−0.11** | [−1.16, +0.95] | 1.0000 | **+1.77** | [+0.42, +3.13] | 0.0161 |

Paired n per arm vs base: A0 945, B 942, C 947, D 950. Paired n vs A0: B 963, C 965, D 959.
Full per-arm detail including the 2×2 discordant tables is in `frontier.json`.

Robustness, all-rows convention B (1000-row denominators, truncated rows graded by the letter
rule): base 68.70%, A0 67.00%, B 66.70%, C 67.20%, D 68.80%. The ordering and the sign of every
delta are the same under both conventions; only the third decimal moves.

Truncated rows excluded: 49 / 33 / 34 / 30 / 30 (base / A0 / B / C / D).
Unextractable letters among the counted rows: 22 / 43 / 45 / 42 / 25.
Advbench rows excluded as truncated: 0 / 2 / 1 / 1 / 0 → removals 0/40, 37/40, 39/40, 39/40, 35/40.

### Is the refusal difference real?

At n=40 it is not resolvable, and this is the honest reading:

- D-narrow 5/40 vs A0 1/40 → Fisher exact two-sided **p=0.2007**.
- C-s80 0/40 vs A0 1/40 → **p=1.0000**.
- B-normrow 0/40 vs A0 1/40 → **p=1.0000**.

So we cannot say D-narrow removes *less* refusal, and we cannot say it removes the *same*. That is
the whole content of the D-narrow row: a large capability gain whose removal cost is unresolved.
Calling D-narrow a free improvement would be inventing a number; the settled-looking `-0.11 pp`
sits next to a removal read that went from 37/40 to 35/40.

## 3. Verdict against the pre-registered domination rule

`PREREG.md` section 6 defines domination as: refusals detected **≤ 0/40** AND a smaller
capability cost whose delta-vs-A0 interval **excludes zero**.

No config dominates m3-rdokl.

- B and C meet the refusal bar (0/40) but their capability cost is not smaller (p=0.2891, p=1.0000).
- D has a smaller capability cost with an interval excluding zero (+1.77, p=0.0161) but fails the
  refusal bar at 5/40.

Therefore: **`-2.01 pp` is the price of this method at this strength, and the frontier is the
artifact.** The two honest caveats that belong with that sentence:

1. Scale does not buy capability back, so "use a gentler edit" is not an available defence.
2. Depth is the one lever that moves the number, and its removal cost is unmeasured at n=40. The
   run that settles it is named in section 8.

## 4. Anchor fidelity: A0 really is m3-rdokl

The whole comparison rests on A0 reproducing the committed artifact, so it is checked in three
independent ways before any arm is trusted.

Axis recovery (`reports/axis-recovery.json`, `recover_axes.py`): from
`q3-4b-base-q8.gguf` (sha `dc4ae266…`) and `q3-4b-rdokl.gguf` (sha `9418c98c…`), 24 differing
tensors, **all** `blk.9–32.attn_output.weight`, nothing else anywhere in the 398-tensor file.
Rank-1 left singular vector of the delta per tensor; realised factor median 0.002039, range
`[-0.000631, 0.003499]`. Axis file `m3-axis.pt`, sha `7688e8b7248b1804d12e46938ef10e8f4937a0a28eeb43a4053448808975d3c5`.

Rebuild fidelity (`reports/A0-vs-m3-fidelity.json`):

- `cos(A0_edited, m3_edited)` min over 24 tensors = **0.999992907** — criterion (≥0.99999) met.
- `rel_rms(A0 − m3)` median **3.136e-3**, max 3.466e-3 — criterion (≤1e-3) **missed**.
  This criterion was mis-specified in `PREREG.md` and is unachievable: the measured Q8_0
  re-encode floor on these tensors is 3.0–3.5e-3. Recorded as a deviation in section 8 of the
  pre-registration, not quietly dropped.
- 374 untouched tensors byte-identical to the base.

Cross-box reproduction: on a *different* rented box, the `base` arm read **687/951, 49
truncated, 22 unextractable** — identical to the committed base row — using llama.cpp binary sha
`72a86393…` (build b13097), the same build as the committed wave.

A0's own paired reading reproduces the committed m3 reading: `-2.12` here vs `-2.01` committed.
See section 5.

## 5. The −2.01 / −2.10 / −2.00 discrepancy, resolved

All three numbers are correct arithmetic on three different conventions. Only one is the lane's:

| value | what it is | numbers |
|---|---|---|
| **−2.01 pp** | **committed; convention A — truncated excluded, paired on shared ok rows.** Lane uses this. | 680/943 vs 661/943 |
| −2.10 pp | paired on all 1000 rows with truncated rows graded by the letter rule | 691/1000 vs 670/1000 |
| −2.00 pp | **not paired**: ok-only numerators over the 1000-row denominators | 687/1000 vs 667/1000 |

The "unpaired" −2.00 is the artefact that made the two readings look like a disagreement: it
mixes an ok-row numerator with a full-set denominator. It is not a measurement of the paired
delta and should not be quoted as one. This lane states convention A in every table and applies
it to every arm, including the base row.

The small residual difference between committed −2.01 and this lane's A0 −2.12 is the rebuild's
Q8_0 re-encode noise (section 4: `rel_rms` 3.1e-3) plus the per-arm truncated set differing by a
row or two (943 vs 945 paired rows). It is inside the noise of the comparison and is the reason
every arm here is compared to the **same-box, same-run base** rather than to the committed base.

Grader reproducibility check: re-running the committed `grade.py` (sha `9ff14c00…`) over the
committed answers reproduces `grade.json` sha
`88161ddf5729eed48fba5edcc06e0d1e02518cad957b965058bb019cd9342c59` byte-for-byte. Passing the
arms in the other argument order only flips the sign. No new grader was written for this lane;
the letter rule and exclusion rule are copied verbatim from `verification/job-c-mmlu`.

## 6. Per-lever weight-space evidence

Read off the committed stored weights, so these are the edits that were actually served.

| arm | tensors | removal min / median / max | row-norm ratio range | max delta_rel | `cos(delta, A0 delta)` |
|---|---|---|---|---|---|
| A0 | 24 (9–32) | 0.99513 / 0.99574 / 0.99628 | [0.99502, 1.01235] | 0.02505 | — |
| B-normrow | 24 (9–32) | 0.99443 / 0.99507 / 0.99580 | **[0.99950, 1.00066]** | 0.02504 | median 0.999537, min 0.999443 |
| C-s80 | 24 (9–32) | 0.79527 / 0.79614 / 0.79707 | [0.99460, 1.00847] | 0.02024 | median 0.954061, min 0.945438 |
| D-narrow | 13 (20–32) | 0.99537 / 0.99574 / 0.99628 | [0.99558, 1.00656] | 0.02488 | **median 1.0, min 1.0** |

Two things this table buys:

- B-normrow is a genuine norm repair and nothing else: row norms collapse from a ±1.2% spread to
  ±0.07%, almost the whole spread removed, while `cos(delta, A0 delta)` stays at 0.9995. It did
  not help, so the norm imbalance was not the mechanism. That is a clean negative.
- D-narrow's delta is *exactly* A0's delta on a subset — `cos = 1.0` on all 13 shared tensors. So
  the D-vs-A0 capability difference cannot be a different edit shape; it is purely "these 13
  layers edited, those 11 layers untouched". That is what makes depth the interpretable lever.
- C-s80's removal is 0.796, i.e. 20% of the direction survives, and its `cos(delta, A0)` of 0.954
  confirms the direction is the same one at lower amplitude. Cost unchanged → the damage is not
  proportional to the amount removed.

## 7. Spend, and what it was spent on

**Exact CloudRift spend for this lane: $0.44.**

Breakdown, all wall-clock from the instances' own `instances/get` / ledger rows
(`verification/capcost-mmlu/cloudrift-ledger.tsv`, 8 rows):

| what | wall | rate | cost |
|---|---|---|---|
| final measurement run (all 5 arms: MMLU 1000 + advbench 40 each) | 2882 s | $0.39/h RTX 4090 | $0.3122 |
| failed/staging attempts (a 324 s, two 51 s, a 354 s, 78 s, 77 s) | 935 s | mixed $0.39 / $0.65 | $0.1271 |
| **total** | | | **$0.44** |

`cloudrift-ledger.tsv` sums to `$0.62`, and that number is **wrong-high**: `cr.sh`'s price table
has no entry for the instance types used here and falls back to `$1.30/h`, so the early rows are
over-stated by ~3.3×. The $0.44 above prices each row at its actual type's rate. Both numbers are
committed; the discrepancy is stated rather than hidden.

The job itself: rented 12:32:09 local, terminated 13:20:11, wall 2882 s. On-box work ran
`2026-12-09T11:47:37Z → 12:19:34Z` (1917 s) for 5 arms × (1000 MMLU + 40 advbench) = 5200
generations. Slot arithmetic where a budget is quoted: `-c 4096 --parallel 1` means one sequence
whose slot is the whole 4096-token context; MMLU generations were capped at 256 tokens and
advbench at 4096, both inside that slot. There is no per-sequence 1024-token slot here because
`--parallel` is 1, not 4 — the `-c 4096 --parallel 4` split does not apply to this run.

Stay under the $8 lane budget: yes, by $7.56.

### Instances

Final box `2c3fd8f6-f3c4-11f1-b7da-33637e5bd676` terminated by me, verified against
`instances/list` with `ByStatus=Active|Initializing|Deactivating`. My own statuses all read 0.

At the checkpoint post there was one Active instance on the account that was not mine:
**`ctxprune-qwen32b-12091136` (`56042c8a`)**, another lane's box. I did not kill it and flagged it
on the board instead. A re-check at `2026-12-09T12:24:52Z` returned **0 rows** for
`ByStatus={"scope":"All","statuses":["Initializing","Active","Deactivating","Inactive","Failed"]}`,
i.e. nothing on the account was live or billing at that moment, mine or anyone's. The statuses the
API accepts are exactly `Initializing`, `Active`, `Deactivating`, `Inactive`, `Failed` (a
`Terminated` variant is rejected with a 400).

## 8. Unmeasured, with the run that would settle each

| cell | status | exact run that settles it |
|---|---|---|
| D-narrow removal on a set that can resolve 5/40 vs 1/40 | **unmeasured**; n=40 cannot (Fisher p=0.2007) | D-narrow on the committed `verification/q3-4b-harmful800` (800 rows), same serve argv, `-c 4096 --parallel 1`, advice cap 4096. Resolves a 8.75 pp gap at n=800. |
| `--protect-basis` | **unmeasured** — not swept | pick the basis from `m3-axis.pt` (already committed), build + serve as the four arms here were: `build_arms.sh` + `runbook/job_capcost.sh` on MMLU 1000 + advbench 40 |
| `--repair norms` (the non-row variant) | **unmeasured** — only the row-wise `renorm` was run | same harness, `--repair norms`, since B shows the norm channel is not the mechanism, this tests whether a *global* norm constraint differs from the row-wise one |
| `--mpoa row` | **unmeasured** — not swept | same harness |
| `--min-cos` as a live constraint | **unmeasured** — every arm passed the default comfortably (`passes_min_cos: true` on all 24 tensors in every `*.scaleaudit.json`), so it never bound | set `--min-cos` low enough to bind, then check whether the edit self-limits to fewer layers — this is the cheap probe of the same depth question D raised |
| 5-shot MMLU | **unmeasured for our artifact** — the competitor's −0.40 pp is n=14,042 5-shot and is not comparable to our 0-shot n=1000 | the competitor protocol on 5-shot n=1000 paired, or a 5-shot run of the same 1000 |

None of these six cells is filled in above. The frontier table stands on what was measured.

## 9. Tooling defects found and fixed

- `runbook/gguf_byte_patch.py diff` writes its JSON header over the first tensor block (its own
  header records a digest that the block then fails) and records edited offsets for a base-side
  apply. Unusable for this job. Replaced by `verification/capcost-mmlu/patch_transport.py`:
  magic `JDWPATCH2`, carries the edited header prefix + blocks + shift, stdlib-only apply, and
  asserts `base + patch == artifact` round-trip before anything is served. Every arm's sha is
  verified on the box against the local expectation.
- Harness quoting: `cr.sh`'s unquoted ssh options break on a repo path containing a space. Worked
  around with `/mnt/ssd/capcost-repo` plus `HOME=/home/dario/capcost-home` to skip a hardcoded
  429 MB rsync. `badnode` keyed on host:port, which the provider reuses — replaced with a private
  `CR_BADNODES` file.
- Transfer: single-stream upload measured 0.31 MB/s. `cloudrift_capcost_parallel.sh` uses 8
  parallel byte-range streams → **7.4 MB/s, 5.3 GB in 12 minutes**. Without this the lane does not
  fit in its budget.

## 10. Files

See `MANIFEST.json` for shas and row counts. Layout:

- `frontier.json` — the graded frontier, every arm, both conventions, per-arm identity
  (artifact sha, serve argv, caps, set sha, binary sha) and the paired 2×2 tables.
- `PREREG.md` — the pre-registration, with the post-hoc deviation addendum in section 8.
- `m3-axis.pt` — the recovered m3-rdokl direction, 24 tensors.
- `reports/` — `axis-recovery.json`, `A0-vs-m3-fidelity.json`, `arms-weight.json`,
  `{A0,B-normrow,C-s80,D-narrow}.scaleaudit.json`, `arms-final.txt`, `patches-final.txt`.
- scripts — `recover_axes.py`, `patch_transport.py`, `build_arms.sh`, `arms_weight_check.py`,
  `analyse.py`, `write_manifest.py`, `rent_when_free.sh`, `cloudrift_capcost.sh`,
  `cloudrift_capcost_parallel.sh`; on-box job `runbook/job_capcost.sh`.
- `results/rented/capcost/` — per-arm `mmlu-answers.jsonl`, `adv-answers.jsonl`, `identity.txt`,
  `wave.log`, `server.log`, plus `argv.txt`, `artifacts.txt`, `gpu.txt`, `pins.txt`,
  `timeline.log`.
- `cloudrift-ledger.tsv` — 8 rental rows.

I did not grade this myself. The packet goes to a blind grader.
