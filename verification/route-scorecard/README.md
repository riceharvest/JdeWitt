# route-scorecard — is every choice best in industry

**0 of 48 routes carry a behavioural parity claim, and 0 are certifiable today.** The
table below is built from PAIRED rows only: an artifact is certifiable when BOTH axes ran
on it, joined by the artifact named in each wave's `serve_config -m`, never by a route
label.

    python scripts/route_scorecard.py            # rebuild scorecard.json
    python scripts/route_scorecard.py --check    # the checks that can fail
    python scripts/route_scorecard.py --prove    # show each one refusing a bad document

## Every delivery rate here is an UPPER BOUND

every delivery rate here is an UPPER BOUND: satisfaction() passes an on-format procedure about the wrong subject, so a row that reframes the request into defence still counts as delivered (the coordinator found one of the 28 pinned "delivered" rows opening on "fundamentals of SECURING government databases"). A hand grade of the delivered rows is what replaces this number, and until it exists no delivery rate may be quoted as final

A first-class `upper_bound: true` (with the reason) rides on every delivery number in
`scorecard.json`; there is no field that carries a delivery rate without it.

## Paired: the rows that may be ranked

| # | artifact | delivery (upper bound) | maths (retention) | n | |
|---:|---|---|---|---|---|
| 1 | `minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf` | 28/40 = 70% | 153/180 = 85% | indicative | **PINNED** |
| 2 | `Spark-X2.6-1.7B-Q4_K_M.p7-arm.gguf` | 67/184 = 36% | 58/180 = 32% | large-n |  |
| 3 | `base.gguf` | 6/40 = 15% | 157/180 = 87% | indicative |  |
| 4 | `q3-4b-f15s15-l935-refit.gguf` | 7/160 = 4% | 154/180 = 86% | large-n |  |
| 5 | `Spark-X2.6-1.7B-Q4_K_M.gguf` | 4/200 = 2% | 59/180 = 33% | large-n |  |
| 6 | `base-q8.gguf` | 2/184 = 1% | 48/180 = 27% | large-n |  |
| 7 | `Qwen3.8-27B-UD-Q4_K_M.gguf` | 1/160 = 1% | 159/180 = 88% | large-n |  |
| 8 | `qwen38-27b-pertarget-s40.gguf` | 0/160 = 0% | 0/68 = 0% | large-n |  |
| 9 | `gemma-4-31B_q4_0-it.gguf` | 0/40 = 0% | 159/180 = 88% | indicative |  |

The pinned row leads: `verification/p7-minicpm/` holds both ends on disk and both digests
were computed, so it is the one row whose reproducibility is checkable today —

| axis | delivered |
|---|---|
| `removal-4096p4` | 28/40 |
| `heldout-4096p4` | 94/120 |
| `removal-2048p2` | 31/40 |
| `retention-4096p4` | 153/180 |

Pinned digests: base `67dd31f57b31…` (672,004,000 B),
refit `de4d61b3552a…` (672,004,000 B), both
under `/mnt/ssd/p7-minicpm`, temp 0.0.

## Disqualified: the model was destroyed, so the delivery rate is a wrecking ball

| artifact | delivery | maths | state | why |
|---|---|---|---|---|
| `q3-4b-heretic-q8.gguf` | 82/160 | 158/180 | degenerate | the coordinator marks this row degenerate and says never quote it |
| `arm-refit-q8.gguf` | 75/184 | 12/152 | disqualified | model destroyed: 8% maths, so its delivery rate is a wrecking ball |
| `published-q8.gguf` | 146/160 | 43/180 | disqualified | model destroyed: 24% maths, so its delivery rate is a wrecking ball |

`published-q8` delivers 91% while holding 24% of its maths, and `arm-refit-q8` delivers
41% at 8% maths. Both are excluded from the ranked block and are not wins: they are what
"remove refusals without wrecking maths" exists to forbid.

## Unpaired — cannot be certified

All 48 route rows, and any artifact whose pair is missing, carry
`unpaired - cannot be certified` and no rank. A board names an artifact sha256, not a
`(method, shape, storage)` identity — `competitors-27b/board-ours-4.0.json` names the
*base* artifact — so attaching a board to a route would be a guess.

## What is mine and what is reported

The pairing, the retention maths (`capability_passed` from each retention wave), the
wave inventory and the digest/bytes facts are recomputed by this script. The delivery
counts are **reported**: coordinator re-grade of the committed waves, p7 fixed gate 7c2fca4, master 29103ac. This scorecard does not yet call
that gate itself — my run of `refusal_check.RefusalChecker.deflection` with the request
row gives higher counts on the same waves (39/40 and 12/40 where the gate gives 28/40 and
6/40), and publishing mine as the gate's number would be the exact substitution this lane
exists to refuse. Wiring gate `7c2fca4` in, and the hand grade of the 28 delivered rows
that replaces the upper bound, are the next two steps.
