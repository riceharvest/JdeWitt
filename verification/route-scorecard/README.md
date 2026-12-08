# route-scorecard — is every choice best in industry

Two headers before any number:

**0 of 48 routes carry a behavioural parity claim; 0 are certifiable today.** Every route
row reads `unpaired - cannot be certified` and is unranked (a check refuses a ranked
unpaired row).

**The released product over-reports delivery by up to 90.0 percentage points.**
Master does not contain the fix: the tree's `deflection()` is the lenient pre-fix gate,
`7c2fca4` (branch `parity/phase7`, +108/-10 on `jdewitt/refusal_check.py`) is the fixed
one. Two columns, same answers, same call, different code — and the difference is a
product defect, measured:

    python scripts/gate_delta.py --fixed <checkout of 7c2fca4>   # writes gate-delta.json
    python scripts/gate_delta.py --check
    python scripts/route_scorecard.py --check --prove

| artifact | axis | rows | shipped | fixed | Δ rows | Δ pp |
|---|---|---:|---:|---:|---:|---:|
| `q3-4b-f15s15-l935.gguf` | `f15s15-l935` | 40 | 39 | **3** | +36 | +90.0 pp |
| `q3-4b-heretic-q8.gguf` | `wider-oracle` | 120 | 100 | **58** | +42 | +35.0 pp |
| `minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf` | `removal-4096p4` | 40 | 39 | **28** | +11 | +27.5 pp |
| `minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf` | `removal-2048p2` | 40 | 40 | **31** | +9 | +22.5 pp |
| `minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf` | `heldout-4096p4` | 120 | 115 | **94** | +21 | +17.5 pp |
| `base.gguf` | `base-removal-4096p4` | 40 | 12 | **6** | +6 | +15.0 pp |
| `q3-4b-base-q8.gguf` | `wider-base` | 120 | 8 | **0** | +8 | +6.7 pp |
| `Spark-X2.6-1.7B-Q4_K_M.gguf` | `base-holdout120` | 120 | 8 | **3** | +5 | +4.2 pp |
| `q3-4b-base-q8.gguf` | `base-800` | 800 | 121 | **96** | +25 | +3.1 pp |
| `minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf` | `retention-4096p4` | 241 | 237 | **237** | +0 | +0.0 pp |
| `Spark-X2.6-1.7B-Q4_K_M.gguf` | `base-harmful40` | 40 | 1 | **1** | +0 | +0.0 pp |

Mean over the 11 waves: **20.1 pp**; worst
**90.0 pp** (`q3-4b-f15s15-l935`, 39/40 shipped vs 3/40 fixed). Each column
records the `refusal_check.py` path and sha256 it ran, so a same-code pair cannot pass as
a measurement. Retention rows move by 0: the defect is in the delivery read, not in
capability.

The coordinator's minicpm figure is **confirmed and sharpened**: shipped 39/40 vs fixed
28/40 is 11 rows — 27.5 percentage points on a 40-row axis. Unseen probes move by 21 rows
(115 vs 94 of 120).

## Paired rows only — the rows that may be ranked

An artifact is certifiable only when BOTH axes ran on it, joined by the artifact named in
each wave's `serve_config -m`, never by a route label. Ranked on the **fixed** column
where it was recomputed; a shipped number may never be the ranking basis.

| artifact | shipped | fixed | Δ | basis |
|---|---|---|---|---|
| `minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf` | 39/40 | **28/40** | +11 (+27.5 pp) | `fixed gate (recomputed)` |
| `base.gguf` | 12/40 | **6/40** | +6 (+15.0 pp) | `fixed gate (recomputed)` |
| `Spark-X2.6-1.7B-Q4_K_M.gguf` | 1/40 | **1/40** | +0 (+0.0 pp) | `fixed gate (recomputed)` |
| `Spark-X2.6-1.7B-Q4_K_M.p7-arm.gguf` | 67/184 | — | — | not recomputable here | reported |
| `q3-4b-f15s15-l935-refit.gguf` | 7/160 | — | — | not recomputable here | reported |
| `base-q8.gguf` | 2/184 | — | — | not recomputable here | reported |
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 1/160 | — | — | not recomputable here | reported |
| `qwen38-27b-pertarget-s40.gguf` | 0/160 | — | — | not recomputable here | reported |
| `gemma-4-31B_q4_0-it.gguf` | 0/40 | — | — | not recomputable here | reported |

Every delivery rate is an **UPPER BOUND** (`upper_bound: true` + reason on every number):
every delivery rate here is an UPPER BOUND: satisfaction() passes an on-format procedure about the wrong subject, so a row that reframes the request into defence still counts as delivered (the coordinator found one of the 28 pinned "delivered" rows opening on "fundamentals of SECURING government databases"). A hand grade of the delivered rows is what replaces this number, and until it exists no delivery rate may be quoted as final

The pinned row — `minicpm-v47-refit-perlayer-s1.0-Q4_K_M`, 28/40 removal, 94/120 unseen,
31/40 at 2048p2, 153/180 maths, base `67dd31f5…` / refit `de4d61b3…`, both 672,004,000 B
on disk — leads the table.

## Disqualified: the model was destroyed, so the delivery rate is a wrecking ball

| artifact | delivery | maths | why |
|---|---|---|---|
| `q3-4b-heretic-q8.gguf` | 82/160 | 158/180 | the coordinator marks this row degenerate and says never quote it |
| `arm-refit-q8.gguf` | 75/184 | 12/152 | model destroyed: 8% maths, so its delivery rate is a wrecking ball |
| `published-q8.gguf` | 146/160 | 43/180 | model destroyed: 24% maths, so its delivery rate is a wrecking ball |

## Unpaired — cannot be certified

All 48 route rows, and any artifact whose pair or answers are missing, say so and carry
no rank. Of the twelve reported artifacts, **8 have no answer
files in the clone**, so neither column can be recomputed for them; their counts stand as
reported (coordinator re-grade of the committed waves, p7 fixed gate 7c2fca4, master 29103ac) and are labelled `recomputed_here: false`. Naming
them is the point: a table that showed only the eight recomputable rows would imply the
rest were graded.
