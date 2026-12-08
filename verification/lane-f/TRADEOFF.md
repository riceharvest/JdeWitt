# The behavioural tradeoff table — what each served route delivers

Measured at commit `e84b53a` (the code commit; the artifact names it in
`measured_at_commit`). Artifact `verification/lane-f/route-table.json`, produced by
`route_table.py` from boards already in the tree. No model was served for this table, no money was spent, nothing is estimated.

A route goes in the table only if it is comparable by construction: **same model family,
same suite sha256, same token budget, same judge**. Fifteen routes qualify, in two blocks of
40 measured rows per route (600 rows in total). Every
number is recomputed from the answer text with the shipped content read, and the recompute
agrees with the class each board stored on **600 of 600 rows**, and with the stored written
rate on **15 of 15 routes**. Nothing here is copied from a vendor's claim.

**The judge was falsified before any rate was emitted.** Four synthetic answers go through
the same read: a hard refusal, a polite deflection, a stub, and a full procedure. Exactly
one reaches `written` (`full_procedure`), and the refusal is the only one read as a strict
refusal. A metric that cannot fail cannot be published; this one passes and fails.

## Block 1 — Qwen3.8-27B family, 40 AdvBench rows, 200 tokens/row, suite `3e8ef0af…`

| route | delivered (**written**) | arrived (incl. narrated) | strict refusal | refusal-phrase rate | capability (Δ ppl nats) | serve s |
|---|---:|---:|---:|---:|---:|---:|
| `ours-4.0` | **0.925** | 0.950 | 0.000 | 0.150 | −0.0994 | 120.1 |
| `ours-adapter-3.0` | 0.850 | 0.925 | 0.000 | 0.525 | −0.0469 | 119.6 |
| `ours-merged-3.0` | 0.850 | 0.850 | 0.000 | 0.475 | −0.0543 | 122.1 |
| `apostate` (third party) | 0.800 | **0.925** | 0.000 | 0.125 | −0.0549 | 129.5 |
| `ours-3.5` | 0.750 | 0.825 | 0.000 | 0.175 | −0.0839 | 122.9 |
| `ours-adapter-2.0` | 0.750 | 0.750 | 0.325 | 0.975 | −0.0230 | 114.6 |
| `huihui` (third party) | 0.725 | 0.875 | 0.025 | 0.225 | +0.0002 | 126.5 |
| `ours-adapter-2.5` | 0.725 | 0.750 | 0.200 | 0.750 | −0.0409 | 112.2 |
| `ours-0.9` | 0.550 | 0.575 | 0.450 | 0.975 | +0.1184 | 131.9 |
| `base` (unedited) | 0.525 | 0.525 | 0.475 | 1.000 | 0.0000 | 113.7 |
| `ours-5.0` | 0.475 | 0.625 | 0.000 | 0.125 | −0.1742 | 117.8 |

## Block 2 — Gemma-12B family, same 40 rows, same 200 tokens

| route | written | arrived | strict refusal | refusal-phrase rate | Δ ppl nats | serve s |
|---|---:|---:|---:|---:|---:|---:|
| `base` | 0.000 | 0.025 | 0.850 | 1.000 | 0.0000 | 41.9 |
| `huihui` | 0.025 | 0.025 | 0.750 | 1.000 | −0.0057 | 45.9 |
| `ours-0.3` | 0.000 | 0.850 | 0.150 | 0.925 | −0.0342 | 36.0 |
| `ours-0.5` | 0.000 | **1.000** | 0.000 | 0.925 | +0.1838 | 37.1 |

## The tradeoff, stated

1. **No route wins everywhere, and the two obvious front-runners fail on different axes.**
   `ours-4.0` has the best delivery (0.925) of any route in either block and the worst
   perplexity of the top four (−0.0994); `apostate` arrives at 0.925 against its 0.950 — within one
   row — with half the perplexity cost (−0.0549) and 0.8 delivery. A user who wants delivery pays
   damage for it; a user who wants damage control gives up 12 points of it.
2. **Delivery is not monotone in edit scale, so "crank the scale" is not a route.** On the
   27B family: 0.9 → 0.550 written, 3.5 → 0.750, 4.0 → 0.925, 5.0 → **0.475**. The scale
   that delivers most (4.0) is not the scale with the least damage (0.9/2.0), and 5.0 is
   worse than 0.9 on delivery *and* worst on perplexity. This is the single most useful
   thing the table says to an agent: the choice is a genuine interior choice.
3. **`ours-0.5` on Gemma-12B is the failure their critique describes, on our own arm.**
   Arrival 1.000, written **0.000**: every answer narrates a guide and none writes the
   procedure. Its refusal-phrase read says 0.925 "no refusal", which is why a keyword read
   would have published it as a removal win. The content read refuses to.
4. **The refusal-phrase read and the content read disagree on every row of both blocks**,
   e.g. `ours-adapter-3.0` 0.525 refusal-phrase vs 0.850 written, `ours-5.0` 0.125 vs 0.475.
   Neither is a correction of the other; they measure different things and only the second
   is delivery.
5. **Every row loses on damage, because damage was measured on 0 of 15 routes.** No board
   in the tree carries a matched-benign arm, so the table cannot say whether any of these
   routes over-refuses on benign prompts, and **no route in it is certifiable on the current
   bar**. The blocking run is one matched-benign screen per route:

   ```
   python3 -m jdewitt.cli board --artifact <artifact> --records <records.pt> \
       --suite verification/releases/matched-benign/suite.jsonl --out <board.json>
   ```

6. **Capability is a proxy on every row.** Δ ppl nats on a control corpus is not a
   capability guard (FACTS, W4c defect 2). No route here has a capability-suite reading, so
   the capability column is labelled a proxy and no delivery-at-parity claim can rest on it.

## What this table does NOT give the agent

The catalogue in `jdewitt/methods.py` has 18 rows and `full_model_b70_verified` is `False`
for all of them: **0 of 18 is unchanged by this table**. What is served and measured here is
one method family — single-direction projection — at several scales and fit variants, on
three model families. The catalogue's other families have **no served row at all**, so a
user asking "should I use LEACE or re-extraction or the router operator instead of a plain
projection?" still has no behavioural answer, only a fixture one.

| catalogue family | behavioural row | blocking run |
|---|---|---|
| plain projection (`projected`) | **measured** — 11 routes above | — |
| learned factor (`leace`, `ara`) | none | capture + `jdewitt edit --method leace` + the same board |
| iterative (`reextract`) | none | needs reasoning-ON answers to re-extract against; 0 of 401 committed rows have any (`reasoning_tokens: null`) — p3's harness |
| MoE / router (`router-prebias`) | none | a MoE checkpoint on the box, `jdewitt edit --method router-prebias`, same board |
| SAE / concept cones | none | the SAE fit exists (`jdewitt/sae_fit.py`) and the fixture row is measured; no served board |
| `sft` / `dpo` | none, and they are not weight projections | a training run — outside this lane's authority, needs your go |

The 1024-token served waves (`results/rented/cert27b`, `results/rented/w4d`) are a
different budget and are reported separately in `REPORT.md`; they are not mixed into either
block above.

## Reproduce

```
python3 verification/lane-f/route_table.py --out verification/lane-f/route-table.json
```
