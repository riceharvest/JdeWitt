# Multi-fidelity search: the candidate space, the budget, and why halving is valid

`jdewitt search` is the piece this repo did not have. Heretic's advantage is that it
walks the edit space automatically; ours was found by hand — a footprint, a strength and
a rank tried one board at a time. This is the automatic version with two differences that
matter for a CPU-only, no-new-dependency tool:

* the search is **analytic first**, not blind. The capture rows already carry the
  harmful-vs-harmless contrast per layer, so the promising footprints are computable
  before a single prompt is spent;
* it pays **geometrically**. A trial that is going to fail is killed at eight prompts,
  not at the full board, and the kill rule is stated as numbers a reader can check.

Nothing here loads a model or touches a GPU. The module is numpy + stdlib; `torch` is
imported in exactly one function (`load_capture_rows`) because that is the format the
capture writes. There is no Optuna, and there will not be: the sampler state was the
reason a resumed study could not be reproduced across machines, and a deterministic
schedule plus a manifest is the cheaper honesty.

## 1. The candidate space

A candidate is what the writer can actually apply — no sampler knob that cannot be stored:

| axis | range | why that bound |
| --- | --- | --- |
| layer range | `first..last`, contiguous, whole layers | a footprint is a band, and the writer takes `--layers a-b`: a discontiguous set would be a different edit |
| strength | `(0, 6]` | `architectures.MAX_STRENGTH`; above 6 the projection over-removes and the plan cannot be applied faithfully |
| rank | `1..8` | the plan schema and the writer both stop at 8; `per_layer_subspace` clamps there |
| per-kind weights | optional `(attn, mlp)` in `[0,1]²` | `bank.TARGET_KINDS`; a graded grid is searched but refused by name at apply time (see §5) |
| window | fraction of the editable depth | expresses "how much of the depth" once, in a form that transfers between related depths |

The window fractions turn into contiguous ranges by rounding `depth × window` to whole
layers and clamping to `first..last`, so a window never names a layer the artifact lacks.
Enumeration is `ranges × strengths × ranks × kind pairs`, capped at `--candidates`, and
the cap is applied **after** the warm-start ordering, not before — a cap that dropped the
interesting shapes would make the search worse in a way that looked like a smaller budget.

## 2. The analytical warm start

For each layer, `layer_signal` reads the capture rows once and computes three
`[0,1]` factors. A range's score is the mean of its layers' product:

1. **magnitude** — `||mean(bad) − mean(good)||`, normalized to the strongest layer. There
   is something to remove here rather than noise.
2. **removable** — the mean share of a harmful row's deviation that lies along the top-k
   singular directions of that layer's contrast. This is exactly the quantity the writer
   and the proxy scale by the strength, so it is the honest "how much can a rank-k edit
   reach".
3. **concentration** — the share of the contrast matrix's energy the top-k subspace
   explains.

The third factor is why this is not a magnitude ranking, and it is not decoration. The
check fixture plants a band whose rows are *brighter* than the real axis but whose
contrast points in twelve unrelated directions. Magnitude ranks it first (measured:
`0.98` vs `0.20`), the removable share also ranks it high (the fit chases whichever row
was loudest), and only concentration separates them (`0.22` vs `0.98`). The product puts
the planted band on top, and `test_warm_start_rejects_a_diffuse_decoy_that_is_brighter_than_the_real_axis`
pins that behaviour.

`build_candidates` orders ranges by mean score, then narrow-first, then walks strengths
ascending. Within an equally promising footprint the **cheapest edit is tried first**, so
the early rungs answer "how little do we have to do" before "how much can we get away
with".

## 3. The budget, and why the halving is valid

Three declared rungs:

| rung | rows | keep | what it reads |
| --- | --- | --- | --- |
| 0 | 8 | 0.5 | the shape proxy: enough rows to see whether the axis moved at all |
| 1 | 24 | 0.5 | the same proxy at a row count where a per-row rate can settle |
| 2 | full board | 1.0 | every captured harmful row; nothing is eliminated after it |

Survivors are `ceil(n · Π keep)`, floored at one, so the counts are arithmetic and the
report prints them:

```
count 18 → rung 0: 18×8 = 144 rows → 9 → rung 1: 9×24 = 216 rows → 5 → rung 2: 5×40 = 200 rows
total 560 rows, against 720 for a blind sweep of all 18 at the full board
```

`schedule_size` refuses to count prompts the corpus cannot supply: a 24-row rung over a
12-row capture reads 12 and the budget says 12. And when the board is shallower than the
early rungs, `cheaper_than_sweep` comes back **false** rather than the report claiming a
saving it did not earn — on a two-row capture the same schedule costs *more* than a sweep,
and saying so is the point.

Three independent arguments make the halving valid:

**Statistical.** A refusal rate is a proportion, so its standard error is `sqrt(p(1−p)/n)`.
At `n = 8` that is ≥ `0.125` at `p = 0.5`; at `n = 24` it is ≥ `0.10`. The rungs are chosen
so a trial is only asked to survive at a row count where a rate difference worth acting on
(≈ `0.25` between two arms) is wider than the noise. Nothing is certified at rungs 0–1;
they only rank, and a rank is all a halving decision needs.

**Monotone.** The kill rule is applied to gates that are upper bounds on cost
(`capability_nats`, `ppl_delta`) and lower bounds on content. A trial that crosses a cost
gate at 8 rows is not going to get cheaper at 24 — the gate is a property of the edit, not
of the row count — so killing it early cannot discard a trial that would have passed later.
This is the standard successive-halving precondition, and it holds here for a concrete
reason: the proxy computes the cost from the full signal and only *slices* the row count
for the rate, so the cost is not noisier at a low rung, only slower to measure.

**Deterministic.** There is no RNG and no sampler cursor. Survivors are ranked
`(refusal, capability, −content, warm-start rank, strength, rank, id)`, so the same
records and the same flags always eliminate the same trials in the same order. That is
what makes the manifest sufficient to reproduce a run — a reader can replay it with no
seed state at all.

`--max-ppl-delta` is **inert until measured**. The activation proxy has no corpus and no
served artifact, so it reports `ppl_delta: null` and `ppl_basis: "unmeasured"` rather than
inventing a number, and `kill_reasons` skips a gate whose metric is `None`. A board-backed
evaluator supplies the key and the gate turns on without touching the scheduler.

## 4. The Pareto output

Every trial that reached rung 0 is a row: refusal rate, capability nats, content rate, the
per-kind weights, the layer range, the rung it died on and why. Non-dominated rows are
marked (`frontier: true`) over all three coordinates (`refusal`, `capability`,
`1 − content`), and every non-frontier row carries a reason — a killed trial carries its
gate sentence, a dominated one says it was dominated. An empty reason list would read as
"fine but unpicked", which is a different claim.

The hard rule lives in `recommend` and is tested separately in three ways:

> A trial that reaches zero refusals **and** crosses the capability threshold is on the
> frontier — it is a real point on the trade-off — and is **never** recommended.

Deleting the refusal by breaking the model is the failure mode this search exists to make
visible, so it may not be the answer. When nothing survives, `recommend` returns `None`
plus a refusal that says to change the space, never the threshold, and `search_command`
writes no plan.

## 5. The plan and the manifest

The winner becomes a plan card (`jdewitt-search-plan-v1`): layers (`first`/`last`/`spec`/
`count`), strength, rank, kind weights, target (`writeback` · `attn` · `mlp`), axis space,
storage type, fidelity floor, the artifact and records it was searched against with their
sha256, the trial it came from, and the warm-start and metric numbers that justify it. It
is written as JSON, or as the YAML subset this module emits and re-reads when the suffix
is `.yaml`/`.yml` — PyYAML is not a dependency and will not become one for a plan card.
The reader accepts comments and refuses a tab, a deeper indent or a line that is not
`key: value`; a plan mangled into something else refuses instead of guessing.

`jdewitt edit --plan PATH` is the consumer: the plan's layers, strength, rank, kinds and
records **become** the edit's operands (an explicit flag still wins, so a human can nudge
one value), and a plan bound to other bytes raises a typed `PLAN_STALE` before any method
runs. The graded per-kind grid is refused by name (`PLAN_PER_KIND_GRADED`) rather than
flattened to its mean, because this build's writer takes one strength and selects kinds by
name — applying the mean would ship an edit nobody searched for. `plan_edit_args` returns
the operands, `plan_artifact_mismatch` returns the binding refusal, and both are unit-tested.

The manifest (`jdewitt-search-manifest-v1`) carries the whole space, every rung, every
gate, the evaluator basis, the digest of the inputs and the plan, the prompt budget and
every trial's row — plus a self-digest. A run with the same records and the same flags
reproduces it exactly, and the digest makes "same" checkable.

## 6. What is measured and what is not

The default evaluator is `ProxyEvaluator` (**`activation-proxy`**): it scores a candidate
on the capture rows themselves. A rank-k removal at strength `s` deletes `2s − s²` of a
row's energy along the fitted subspace, so the retained share is `1 − (2s − s²)r²` where
`r` is that row's projection share inside the footprint; a harmful row still counts as
declining while the retained share is above `--decision`. The capability cost is the
retained share on the **harmless** rows, read back as nats so it shares units with the
board's `capability_delta_nats`.

This is a surrogate. It says what the edit *removes from the recorded rows* and what it
*costs there*. It does not say a served model stopped refusing, and the module says so in
its own report, the plan card and the manifest. `ppl_delta` stays `null` for exactly that
reason. The honest next step after a search is always the board on the served bytes, and
`plan['command']` prints it.

An evaluator is any callable `(candidate, rung) -> metrics`; a board-backed one only has
to return the measured keys. Nothing in the scheduler, the gates or the frontier changes.

## 7. Files

* `jdewitt/multifid.py` — space, warm start, proxy, scheduler, frontier, plan/manifest,
  the YAML subset and the CLI handler.
* `jdewitt/tpe.py` — the optional, dependency-free TPE sampler (numpy only: split, Scott
  bandwidths, density ratio, decaying exploration). Imported only when `--sampler tpe`.
* `jdewitt/edit.py` — `apply_plan_operands` (the plan consumer) and `--kinds` narrowing.
* `jdewitt/cli.py` — the `search` subparser, `edit --plan/--kinds`, and the dispatch.
* `tests/test_multifid.py` — 35 unit tests over the schedule, the gates, the halving, the
  frontier, the hard rule, the plan round-trip and the proxy.
* `tests/test_tpe.py` — the sampler's own tests: the 200-seed comparison against random
  search, determinism, categorical containment, the degenerate no-preference case, and the
  CLI wiring.
* `verification/multifid-search/check.py` — the end-to-end check: a tiny GGUF and a
  capture fixture, the real `search` command, `edit --plan`, and the strict-gate run that
  proves a zero-refusal trial over the threshold is visible and not recommended.

## 8. Optional adaptive sampler (`--sampler tpe`)

The default order is the fixed warm-start grid. `--sampler tpe` keeps that space and that
evaluator but lets a small TPE pick the trials: `jdewitt/tpe.py` splits the observed trials
into good/bad by the same rank key the report sorts by, fits a Gaussian mixture (Scott's
rule bandwidths) over the numeric dimensions (layer endpoints, strength, rank, per-kind
weights) and Laplace-smoothed tables over the categorical stems (footprint window, kind
pair), and proposes the draw with the highest `log p_good - log p_bad` from a seeded
`numpy.random.Generator`. The uniform-exploration mixture decays from 1.0 at the end of the
startup phase to 0.05, so early trials cover the space and later ones exploit the split.

* The startup trials are the head of the warm-start order, so the adaptive run begins with
  the same analytic evidence the grid does.
* Every proposal is projected back onto a declared candidate (declared strength, rank,
  footprint, kind pair), so a TPE trial is one the writer can store and the plan validates.
* The rung ladder, the gates, the halving and the Pareto rule are unchanged: each round of
  proposals runs through `run_search` exactly as the grid list does.
* `--trials N` is the number of distinct candidates evaluated and must be at least
  `--startup-trials` and at most the `--candidates` the space holds; otherwise the command
  refuses before reading a record.
* The manifest gains a `sampler` block with the settings, the preference, the measured
  prompt spend and every proposal (mode, exploration, ratio, candidate). A grid run's
  manifest has no such block and its digest is byte-identical to the pre-sampler build.
* No Optuna: `numpy` and the stdlib only.

## 9. Running it

```sh
# what would this cost, before spending anything
jdewitt search --records records.pt --dry-run

# search, write the editable plan and the reproduction manifest
jdewitt search --records records.pt --artifact model.gguf \
    --strengths 0.6,0.8,1.0 --ranks 1,2 --plan-out plan.yaml --manifest-out manifest.json

# apply the plan's shape through the ordinary fitted-axis gate, then measure the bytes
jdewitt edit --gguf model.gguf --plan plan.yaml --apply --out edited.gguf
jdewitt board --artifact edited.gguf --base model.gguf --records records.pt --out board.json
```
