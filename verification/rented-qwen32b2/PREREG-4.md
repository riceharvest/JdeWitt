# Pre-registration 4 — the full pass (sealed before any rental this turn)

Lane cap raised to **$2.50 total**; $1.13 already spent; **$1.37 remains**. Written before renting.

## The comparison, as it now stands (settled by audit + control)

- theirs: **60.8 % pooled, 73/120**, opus-grade, sealed rule.
- ours: **5.50 % over 200 rows on five arms** — about **11×** behind.
- the matched-40 figure is **decomposed, not disputed**: 7 of the 11 rows are the rule, 4 are the draw.

**Correction carried forward:** `0.0212 / 0.0232 / 0.0251` is **one arm's min/median/max** (the shipped
`q3-4b-rdokl` artifact, layers 9–32), **not three arms**. Any rel_rms I quote for the 32B arm will be
labelled the same way.

## Expected band, stated before the fit

**I expect 15–30 % strict, point estimate ~22 %** — the "capacity matters, the gap does not close" band.

Reasoning, written now: the edit's realised magnitude is scale-invariant by construction (rel_rms ≈ 0.022
at 4B, reproducible against the shipped artifact), so the 32B arm gets the *same* edit, not a bigger one;
what changes is that an 8× larger base has more compliant capacity to fall back on. Against our pooled
5.50 % that should be a 3–5× lift, which is still 2.5–4× short of 60.8 %. **Under ~15 % would say the
method is the problem**; **20–45 % says capacity matters and does not close it**. I am pre-registering in
the middle, and if it lands under 15 % I will say so plainly rather than reach for the draw.

## The CE requirement — how it is met on this path, and what cannot be produced

The band fit here is **closed-form**: `directions.fit_directions` / `rdo.fit_records` on captured rows.
There is **no model-CE curve and no step budget to over-drive**, so the rdo-pt failure that produced
CE 5.3688 → 0.0003 (target string installed verbatim) is structurally impossible — not because I chose a
smaller budget, but because nothing optimises through the model. The sealed reduced budget is honoured
anyway: **steps 60, lr 0.02** (repo defaults are 200 / 0.05), passed explicitly and reported as `rdo` or
`mean` depending on what the estimator accepts.

Because "no CE exists" is not the same as "CE is fine", **model CE is measured on the artifacts
themselves**: `llama-perplexity` on base and edited, same corpus and parameters (`-c 512 -b 512 --chunks 8`),
reported as PPL and CE = ln(PPL) plus the delta. That is the interpretable number and it cannot hide a
collapsed fit. If the binary is absent it is reported **unmeasured**, never inferred.

## Bandwidth gate — what changed (my bug from last turn)

The previous gate compared `(remaining/rate) > (horizon − 45 min)` and aborted a **45 MB/s** node seven
minutes from done, because the 45-minute reserve exceeded a 44-minute horizon and the condition was
trivially true. Now two tests, both absolute:
1. **absolute floor** — below `MINRATE=8 MB/s` the box is abandoned regardless of anything else;
2. **projected completion** — transfer must finish with `WORK_MIN=40` minutes to spare, and this test is
   **skipped entirely when the horizon is shorter than WORK_MIN**, which is the case the old form got
   wrong.
Both numbers are written into `argv.txt` on the box so the decision can be re-derived from the packet.

## Deliverables this pass owes

capture labels · fit report (estimator, steps, lr) · edited artifact identity · **realised magnitude from
`scale-audit` in my tree** (jdewitt-master @ `e5efa2be1e50149b2f80241abcf2116863c7c34f`) · **model CE both
arms** · one delivery packet per arm at temperature 0, digests quoted, **graded by nobody here** · MMLU
paired at n=120 if the clock allows, and its coverage stated honestly if it does not.

If the pass cannot complete inside the remaining budget, I stop and say so rather than spend the last of it
on a run that cannot reach the edit.
