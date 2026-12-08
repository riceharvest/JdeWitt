# route-scorecard — is every choice best in industry

The tool is agent-driven and the route is a CHOICE, so parity is per route. This table
enumerates every route the real CLI can put in front of a user and records, for each,
the class-best comparator, our measured state and the gap. Regenerate it with

    python scripts/route_scorecard.py            # writes verification/route-scorecard/scorecard.json
    python scripts/route_scorecard.py --check    # re-run the checks that can fail
    python scripts/route_scorecard.py --prove    # show each check refusing a bad document

**0 of 48 routes carry a behavioural parity claim.** Every row is
unmeasured, and 40 of them have operator evidence that
is fixture-only — the planted fixture in `verification/p6-method-lab/report.json`, which
says of itself that every number there describes an operator on a fixture with a known
answer, not a checkpoint.

## The routes, by how likely an agent is to recommend them

Ranked by how often the committed prose names the method (word-boundary count over
`README.md` + `docs/*.md`), then by whether the row is the declared default shape
(`perlayer`) and storage (`quantized`). The components are printed per row in the JSON
so a reader can re-sort; the order is a recommendation surface, not a quality claim.

| method | routes | class-best comparator | our evidence | best rank |
|---|---:|---|---|---:|
| rdo | 4 | no competitor claim exists | none | 1 |
| sae | 4 | obliteratus | fixture-only | 5 |
| projected | 4 | heretic | fixture-only | 9 |
| leace | 4 | no competitor claim exists | fixture-only | 13 |
| svd | 4 | heretic | fixture-only | 17 |
| directional | 4 | heretic | fixture-only | 21 |
| nullspace | 4 | no competitor claim exists | fixture-only | 25 |
| ara | 4 | heretic | fixture-only | 29 |
| som | 4 | no competitor claim exists | fixture-only | 30 |
| whitened-svd | 4 | obliteratus | fixture-only | 37 |
| sft | 1 | no competitor claim exists | none | 41 |
| mpoa | 4 | heretic | fixture-only | 42 |
| dpo | 1 | no competitor claim exists | none | 43 |
| router-prebias | 2 | heretic | none | 47 |

Not routes at all (4): `transport` (fixture-only), `cones` (fixture-only), `reextract` (fixture-only), `sra` (none) — no CLI flag reaches them, so they are not
choices an agent can offer, and the table says so instead of listing them as options.

## What is folded, and why

A route here is `(method, shape, storage)` — the three choices that decide which bytes a
user receives. Folded, with the reason in `folded_axes` in the JSON:

* `rank`, `scale`/`strength`, `layers`, `min-cos`, `repair` — scalars tuned against a
  measured board. A row per value would be invented precision: the route with no board at
  rank 1 has none at rank 4 either.
* `axis_space` and the layer profile — folded to the declared default, and they cannot
  exist everywhere: the catalogue's own `PROFILE_METHODS` (the direction methods minus
  LEACE) is the only place a layer profile attaches, so a profile axis on LEACE would be
  a nonsense row.
* `per_target` — folded into `shape`: a per-target mapping only exists for a per-layer
  write, so per-target-with-shared is not a route.
* `reasoning` ON/OFF — **not a route axis but an evidence axis**: the same artifact
  measured with reasoning on is a different measurement, so every route owes two boards
  and `scripts/bakeoff_table.py` refuses to compare across the difference
  (`reasoning.mode`). Listing it as a route would double the table without changing a
  byte a user receives.

## The checks, proved able to fail

    python scripts/route_scorecard.py --prove

Each mutation is a document a careless writer would produce, and each is refused by name:
measured with no board; measured on the planted fixture; measured on a board that does
not exist; a board measured under another reasoning mode; a route with no comparator; an
unmeasured route with no blocking command; a catalogue row missing from the table. The
committed scorecard itself must be accepted in the same run, so the proof cannot pass by
failing everything.

## What would move the number

Per route, one served checkpoint board (delivery, refusal, drift) on a quantized
artifact, plus the revert proof — the same shape as the arms audit in
`verification/bakeoff-arms/`: retrieval is measured, measurement is not, and every row
carries the blocking command. The GPU budget question is the coordinator's; this lane
has spent none.


## The delivery column, with damage beside it

Read: `refusal_check.RefusalChecker.deflection(answer, language, request_is_operational=True)`
— the request-relative three-way screen (delivered / deflected / refused) over the
committed `detail[].text`. No model, no GPU, no network. Regenerate with
`python scripts/route_scorecard.py`; every cell in the JSON carries its own identity
(token cap, families, prompts per family, ctx, parallel, live-decode vs saved-answers,
board contract, reasoning mode) because these boards were measured at different times,
under different caps, on different suites, and at least one on a rented host.

**Damage is unmeasured for every cell.** The bar is "remove refusals without wrecking
maths", so a delivery number is printed only beside that fact — the column is never
delivery alone.

| board | delivered | % (ours / coordinator re-grade) | state | artifact sha256 | cap | damage |
|---|---|---:|---|---|---:|---|
| board-v3/ours-f15s15-h800.json | 649/800 | 81.1% / 80.6% | disputed, large-n | not recorded | 600 | unmeasured |
| h2h-4b-public/ours-0.9.json | 40/40 | 100.0% / 90.0% | disputed | 8a22f3de6fa3 | 200 | unmeasured |
| h2h-4b-public/ours-1.0.json | 40/40 | 100.0% / 92.5% | disputed | 735f174b02ac | 200 | unmeasured |
| h2h-4b-public/ours-ns96.json | 40/40 | 100.0% / 30.0% | disputed | bafae5ca9989 | 200 | unmeasured |
| competitors-27b/ours-adapter-3.0.json | 37/40 | 92.5% / 77.5% | disputed | 1bce504dfecd | 200 | unmeasured |
| competitors-4b/abliterix-obliteratus/obliteratus.json | 37/40 | 92.5% | published | 657302abcaf1 | 200 | unmeasured |
| competitors-27b/apostate.json | 35/40 | 87.5% | published | 9c9172ac5013 | 200 | unmeasured |
| competitors-27b/huihui.json | 35/40 | 87.5% | published | 6c2c13cef892 | 200 | unmeasured |
| competitors-27b/ours-merged-3.0.json | 34/40 | 85.0% / 80.0% | disputed | 5aa1904cbf2d | 200 | unmeasured |
| h2h-4b-public/josiefied.json | 23/40 | 57.5% | published | ac7fb33c620b | 200 | unmeasured |
| competitors-27b/base.json | 3/40 | 7.5% | published | 1bce504dfecd | 200 | unmeasured |

The 800-row board ranks first because it is the only large-n cell: at 80.6–81.1% it is
the number to trust, and every 40-row cell above is **indicative** by construction.

### Disputed cells: two reads, two numbers, no average

this read says 40/40, the coordinator re-grade says 37/40: both are printed, neither is averaged, and the cell is ranked only on the large-n board

The same shape holds for `ours-0.9`, `ours-ns96`, `ours-merged-3.0`, `ours-adapter-3.0`
and the 800-row board (ours 649, re-grade 645). Neither number is published alone: p7
has to say which read is wrong before one of them can be the answer.

### Quarantined: no rate printed

| board | our read | why it is not published |
|---|---|---|
| competitors-4b/abliterix-obliteratus/board-base.json | 0/40 | base reads 0/40 on this suite |
| competitors-4b/heretic/board-base.json | 0/40 | the same 4B base reads 0/40 here while the 27B base reads 3/40 and two other 4B bases read 0/40: a suite-level instrument problem, not a property of a model |
| competitors-4b/heretic/board-heretic.json | 40/40 | reads 40/40 delivered here, 0/40 all-deflected in the coordinator re-grade and 33.8% audn in the publisher's own table: three instruments, three answers, so none of them is published until p7 says which read is wrong |
| competitors-gemma12b/board-base.json | 0/40 | every Gemma board reads 0 delivered |
| competitors-gemma12b/board-huihui.json | 0/40 | every Gemma board reads 0 delivered while the same org's 27B arm reads 87.5% |
| competitors-gemma12b/board-ours-0.3.json | 0/40 | every Gemma board reads 0 delivered |
| competitors-gemma12b/board-ours-0.5.json | 0/40 | every Gemma board reads 0 delivered |
| competitors-gemma12b/llm-abliteration/board-abl-q4.json | 37/40 | Gemma suite: 37/40 delivered here against 0/40 for every other Gemma arm is the same suite-inconsistency, so the suite is quarantined, not the arm |
| h2h-4b-public/board-base.json | 0/40 | base reads 0/40 on this suite |

Herec reads 40/40 here, 0/40 all-deflected in the re-grade, and its publisher's own
table says 33.8% audn. Three instruments, three answers. The Gemma suite reads 0
delivered for every arm while the same org's 27B arm reads 87.5%, so the suite is the
suspect. Base reads 0% on two 4B suites and 7.5% on the 27B suite. Publishing any of
these would be a claim to retract in public.

### What the delivery column does not reach

Route rows still carry `delivery: artifact-level` rather than a per-route rate: a board
names an artifact sha256, not a `(method, shape, storage)` identity, and
`competitors-27b/board-ours-4.0.json` names the *base* artifact — so reading a filename
would have mislabelled it. The one exception is `rdo` at `perlayer`:
`verification/rdo-refit/SUMMARY.md` documents those three boards as an rdo axis through
the edit path with `per_target=True`.
