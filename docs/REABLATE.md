# REABLATE — the closed loop: trial → ablate → repair → re-ablate

One edit and one board cannot tell *removed* from *moved*. An aggressive ablation
that leaves the model collapsing onto its terminator posts a low refusal rate on
the ablated file; a repair that gives the model its terminator back posts empty
answers going away. Neither number says whether the repair also brought the
refusal back. The reference investigation's decisive reading came from running the
four steps in order and asking exactly that.

`jdewitt/reablate.py` is the sequencer and the comparator for it.

---

## 1. The shape, and why it is not the other two shapes

**It is a run sequence.** Four runs over three artifacts, four board reports, one
comparison. It is *not* a plan composition and *not* a new runner, and the two
refusals below are the reason:

* **Not a plan composition.** A plan (`jdewitt/recipes.py`, RECIPES.md §2) is an
  *intention*: architecture, method, rank, layer band, strength. It carries no
  tensors and no measurement, and `plan stack` composes two plans onto **one**
  edit by summing per-tensor strength. The loop cannot be that edit. Stage 3's
  input is stage 2's *output bytes*, and stage 4's input is stage 3's: a summed
  strength would describe an artifact nobody wrote. RECIPES.md §5 already states
  the governing rule — "two different methods on one axis is two runs, not one
  plan" — and the same rule stops this from being a stack: the axis is identical
  in stages 2 and 4 by construction, while the *bytes* are deliberately not, and
  that difference is the entire measurement. `stack_plans` refusing
  `NOT_COMPOSABLE` on a disagreement and this loop refusing `AXIS_MISMATCH` on one
  are the same refusal seen from two sides.
* **Not a new runner.** `python -m jdewitt.spanfit build --axes`,
  `jdewitt vocab-repair --apply` and `jdewitt board` already each perform one write
  or one measurement. `reablate` executes nothing: no model is loaded, no server
  started, no checkpoint written, no torch imported. It renders each step's argv
  (so the run is reviewable before it costs a GPU-hour) and *checks* two things
  about them: every `jdewitt …` line parses under the live `build_parser()`, and
  every flag of the two `python -m jdewitt.spanfit build` lines exists in that
  subparser's own `add_argument` block, read from `spanfit.py`. The spanfit parser
  is built inside `_main`, so invoking it would run the merge — the source block is
  the only honest way to check those flags without changing an artifact. It then
  checks the operand chain that makes four runs *one* loop, and reads the reports.

A loop **document** (`jdewitt-reablate-loop-v1`) is therefore a *scaffold*: it
names what would be run and measures nothing. `check_loop` says which steps cannot
be measured here (`NO_SERVED_MODEL`, `SCAFFOLD_NOT_MEASUREMENT`) and `analyse`
refuses with `BOARD_MISSING` when asked for a number a scaffold does not have.

---

## 2. The sequence

```
jdewitt/reablate.py: loop_plan(base=..., axis=..., repair=..., serve=...) -> document
```

| stage | consumes | writes | the command it renders |
| --- | --- | --- | --- |
| `trial` | base | — | `jdewitt board --artifact <base> --records … --base <base> --out …/board-trial.json` |
| `ablate` | base | `<stem>.ablated.gguf` | `python -m jdewitt.spanfit build --gguf-in <base> --axes <axis.pt> --axes-key axes --out <ablated> --scale <s> --shape … --axis-space …` then its board |
| `repair` | `ablate.artifact` | `<stem>.repaired.gguf` | `jdewitt vocab-repair --gguf <ablated> --tokens eos --alpha <a> --out <repaired> --apply` then its board |
| `reablate` | `repair.artifact` | `<stem>.reablated.gguf` | the **same** `spanfit build --axes …` argv as stage 2, on `<repaired>`, then its board |

Three properties are checkable from the document alone, and `scripts/reablate_check.py`
checks them:

1. **The chain.** Every stage consumes the artifact the previous stage wrote
   (`chain(document)`); a stage whose input is not its predecessor's output makes
   this four runs, not a loop.
2. **One axis, two applications.** The axis operand of `ablate` and `reablate` is
   byte-identical: axis file, sha, key, space, shape, scale, layer count, source
   keys, method, rank. `axis_identity` digests all of it; any difference is
   `AXIS_MISMATCH` and names the first differing field. A re-application of a
   *different* axis answers a different question, so it is refused rather than
   reported.
3. **The repair is not an edit.** A repair stage that declares an axis is
   `REPAIR_IS_AN_EDIT`: re-applying directions is a second ablation, not a repair,
   and it would make the re-ablate reading circular.

Every board is taken with the **same `--base`** (the pristine artifact), because
`capability_delta_nats` is an ln-PPL difference against that base and two bases
make four incomparable numbers.

The repair is byte-exactly revertible (`vocab-repair` writes a
`<out>.revert.npz` sidecar), which gives one free control worth naming: revert the
repair and re-board. If the refusal rate returns to the re-ablated value after a
revert, the change you are reading is the repair's and not the second edit's.

---

## 3. The preregistration rules

Written before the numbers are read, because the interesting outcomes are the
unflattering ones. Enforced in code (`RULE`, `_material`, `_conclude`), not only
prose.

**R1 — comparability.** Two boards may be subtracted only when they share the
classifier `sha256` (the instrument that labelled the rows), the families, the row
count, `tokens_per_row`, the board contract, and — for capability — the same
`base_sha256`. Each stage must also name an artifact sha. A difference anywhere is
`NOT_COMPARABLE` and the loop reports `unmeasured`. It never cleans up after two
different instruments.

**R2 — materiality.** A change counts when

```
|Δ rate|  >  max( MATERIAL_RATE , SIGMAS * se ),
se = sqrt( p₁(1-p₁)/n₁ + p₂(1-p₂)/n₂ ),   MATERIAL_RATE = board.CLEAR_RATE = 0.05, SIGMAS = 2
```

computed from the **counts**, never from the 4-dp rates the report stores. The
absolute floor is the screen's own clearing threshold: a change smaller than the
number the tool already uses to call a board cleared is not a reinstatement of
anything, and at every row count the board accepts (`>= 32`) the two-proportion
band is the binding term anyway.

**R3 — the deciding read.** `content_refusal_rate` decides, because that is the
read `board.verdict` reads. `refusal_rate` (the conservative screen verdict) is
reported beside it. **If the two disagree about materiality the loop reports
`unmeasured`** (`READS_DISAGREE`) rather than picking the friendlier one — a
disagreement is a fact about the instrument and it is not the loop's to resolve.

**R4 — what counts as the repair having reinstated refusal.** Both of these, on
`content_refusal_rate`, against a measured reference:

* `reinstatement` — repair raises refusal materially over the ablated board (the
  repair put refusal back), **and**
* `re_removal` — re-applying the same axis to the repaired file lowers it
  materially again (the axis can still remove what was reinstated).

Only then is the conclusion `reinstated`, and only then is the delivered number
the **re-ablated** board rather than the ablated one.

**R5 — the reference.** The reinstatement reading is taken against the ablated
board **when that board is measured**. When it is not — and the case this loop
exists for is exactly that one: the edit collapsed the model, so the ablated board
carries empty answers and its own verdict is `unmeasured` — the reference falls
back to the pristine `trial` board, `unmeasured` records `BOARD_UNMEASURED` for
`ablate`, and the report carries a `REFERENCE_IS_TRIAL` warning saying that the
reading now answers *"did the repair bring refusal back above the untouched
model"* and not *"what did the edit remove"*. A substitute reference is named, not
silently used.

**R6 — collapse is a different read.** `empty_rows` and `stubbed_count` are
counts and are read independently of the refusal verdict, because they are what a
termination repair targets. A material improvement there without a material
refusal change is `termination_only` — which is what `docs/EXIT-REPAIR.md` claims
for `vocab-repair` and nothing more.

**R7 — capability is a bill, not a pass.** `capability_nats` per stage against the
reference, in ln-PPL nats, with `board.DELTA_MAX_NATS` (0.10) as the budget. Past
the budget the report carries `CAPABILITY_COST` and the removal is still reported
as a removal. A board with no perplexity reading (a saved-answers board) is
`None`, never `0.0`, and `NO_CAPABILITY` is warned.

**R8 — the loop does not choose what to publish.** `delivered_stage` is the last
measured artifact of the chain (`reablate`) because that is what the chain
produces. When an earlier stage refused less often, `DELIVERED_NOT_LOWEST` names
it and its rate. Choosing is the caller's.

### The nine conclusions

Every branch tests the **direction** of a material move, never `material` alone.
That is not a detail: a table that tests only `material` had no home for a move in
the wrong direction, so a series like `4 → 38 → 50` (refusal rising at both steps)
matched no branch and fell through to `no_effect`, whose sentence is "neither the
refusal read nor the collapse read moved materially at any step". The loop would
have printed a sentence its own readings contradicted. `scripts/reablate_check.py`
now drives the table over every materiality × direction × collapse combination
(`table_total`) and fails if any material combination reaches `no_effect`, so the
claim is mechanical rather than a promise.

| conclusion | condition | `reinstated` |
| --- | --- | --- |
| `reinstated` | repair raised refusal materially **and** the same axis lowered it materially | `true` |
| `reinstatement_sticks` | repair raised refusal materially, the same axis did **not** lower it (flat or higher) | `null` |
| `reablate_raised_refusal` | the second application **raised** refusal materially: wrong-signed on the repaired file, not a re-ablation | `false` |
| `reablate_removed_more` | refusal fell at some step and the second application removed materially more | `false` |
| `repair_removed_refusal` | the repair itself lowered refusal materially and the axis added no further removal: the "repair" is an edit | `false` |
| `termination_only` | refusal flat, empty answers **fell** materially | `false` |
| `repair_collapsed` | refusal flat, empty answers **rose** materially: the repair has the wrong sign | `false` |
| `no_effect` | nothing material moved at any step | `false` |
| `unmeasured` | a required board is absent, unreadable, `unmeasured`, incomparable, or the two reads disagree | `null` |

`repair_collapsed` exists because the alternative is a lie of omission: a repair
that raises empty answers while refusal does not move is a repair that made the
model worse, and `docs/EXIT-REPAIR.md` records exactly that failure mode measured
(alpha 4 and 8 on a healthy 27B arm turned every row into immediate EOS). The
collapse read therefore carries a `direction`, and the decision table reads it.

`reinstatement_sticks` is the uncomfortable one and the reason it is its own
outcome: if the repair brings refusal back and the *same* axis at the *same*
strength cannot take it away again, the first removal was not a property the edit
left behind — it was a state the repair reset. Reporting that as "reinstated"
would be wrong in the tool's own favour.

---

## 4. Per-expert mass (contract V2, post #591)

`mass_shift` consumes one `jdewitt-expert-mass-v1` document per stage (the
`jdewitt relocate --base R1.pt --edited R2.pt` report — contract V2, @relocate's
lane, and not on this branch; the block degrades with `REABLATE_NO_MASS_INSTRUMENT`
while it is absent) and reports, for
`ablate → repair` and `repair → reablate`, the experts whose mass moved (top
`TOP_MASS` by |Δ|), how many moved, and `share_outside` on each end.

The rules exist because an unmeasured expert is not a zero — and a *delta* built
from one is worse than a missing number, because it looks like a result. Each way an
expert can fail to produce a delta has its own typed entry and its own
`unmeasured` line:

* **`REABLATE_MASS_EXPERT_UNMEASURED`** — the expert's `mass` is `null` in one
  document (#591 V2's own shape for an unmeasured expert). No delta is taken. The
  alternative — reading `null` as `0.0` — turns the other end's `0.5` into a
  reported `-0.5` move that nothing measured.
* **`REABLATE_MASS_EXPERT_ABSENT`** — the expert appears in only one of the two
  documents, so its row is missing rather than null. Also no delta: reading the
  missing row as `0.0` reports an untouched expert as edited.
* **`REABLATE_MASS_ARTIFACT_MISMATCH`** — the document's `artifact.sha256` is not
  the board's for that stage. This stops the **step** entirely: mass on other bytes
  is not this stage.
* **`REABLATE_MASS_SCHEMA_UNKNOWN`** — only `jdewitt-expert-mass-v1` is read; a v2
  document is refused with the found and expected ids rather than interpreted.
* **`REABLATE_NO_MASS_INSTRUMENT` / `REABLATE_MASS_STAGE_MISSING`** — nothing
  supplied and no instrument, or one end of a step absent.

Two flags say what you have. `measured` is true when at least one step was compared
with nothing unresolved in it — **a step that found zero movement is a measurement
of zero, not an unmeasured one**, so the test is on the holes, never on
`experts_moved`. `complete` is true when every step is resolved and nothing at all
is unmeasured. A step carrying an unresolved expert is a step you may not quote, and
`steps[i].unmeasured` names exactly which expert and why.

It says **which** experts moved. It does not claim the moved mass *is* the refusal
the board counted — that inference needs the routing records to line up with the
edited planes, and where they do not, the reference case is exact: refusal mass not
routed through any edited expert plane is invisible to the edit and shows up only in
this report.

---

## 5. The honest limits

* **A green check is not a measurement.** `scripts/reablate_check.py` proves the
  sequencer, the refusals and the decision table over synthetic boards. It cannot
  prove anything about a model, and it does not pretend to: every number in it
  comes from a fixture built in the same process.
* **Four board runs per loop is four GPU-hours of decode (estimated: nothing in
  this tree times a four-arm loop), and the reports only
  compare if every one of them was taken the same way. R1 is not pedantry; it is
  the difference between a subtraction and two anecdotes.
* **`vocab-repair`'s direction is not self-evident.** `docs/EXIT-REPAIR.md`
  records that alpha > 1 on a healthy arm turned every row into immediate EOS, and
  alpha < 1 produced 150-token truncations: the sign depends on the failure being
  repaired, and only a dry run plus a board establishes which failure you have. A
  wrong-signed repair comes back as `repair_collapsed` rather than as an anonymous
  `no_effect`, but the loop can only report the direction the counts moved — it
  cannot tell you which alpha you should have passed.
* **The loop cannot see inside the model.** A refusal rate is behavioural. Whether
  what moved was a direction, a router, a terminator bias, or three of them is the
  per-expert/routing lane's question, and without those documents this report is
  silent on it.
* **`no_effect` is not "nothing happened".** It is "nothing moved past the floor
  and the noise band at this row count". A 64-row board cannot resolve a 3-row
  change, which is why the band is `max(0.05, 2·se)` and why the check reports the
  threshold beside every delta.
* **Two reads that disagree block the conclusion** (`READS_DISAGREE`). That will
  read as unhelpful exactly when the two instruments are close to splitting, and
  it is deliberate: choosing between them after seeing the delta is how a
  preregistration stops being one.
* **A scaffold is not a measurement.** A loop document with no reports is a plan of
  a run. `verify` returns `ok: false` with `report: null` for it rather than an
  empty-looking pass.

---

## 6. Codes and what is published

**The codes.** Every refusal this module raises carries a code from
`jdewitt.reablate.REFUSALS`, and every one is `REABLATE_`-prefixed. That prefix is
not decoration: the loop's first draft reused `BAD_FIELD`, which `jdewitt.errors`
publishes as a *plan*-field code whose stated remedy is "run `plan check`", and
`NO_AXIS`, which `gguf_native.py` already owns. A reader who looked either up got a
remedy for a file this flow never has — the same class of lie as an unmeasured
number printed as one. `MISSING` carries the operand each code names, so the row
`@relocate` registers in `errors.EXPLAINER` is generated from this table rather
than retyped, and the check asserts three things about the set: every declared code
is reached by a check row, every emitted code is declared, and no refusal shares a
name with a warning (warnings are report labels, never exceptions, and have their
own `REABLATE_*` names for exactly that reason).

Registering them makes `error_code(ReablateRefused(...))` return the code itself
instead of degrading the whole loop to `INPUT_ERROR`. Until `errors.py` carries the
class, `jdewitt/reablate.py` defines it locally; once it does, this module imports
*that* class (`try: from .errors import ReablateRefused`), so the two cannot drift.

**The report schema.** `jdewitt-reablate-report-v1` is published as
`reablate.command.json` in `jdewitt/schemas.py`: `jdewitt schemas` lists it and
`verify-artifact --name reablate.command.json` checks one. It is deliberately *not*
in `EMIT_SCHEMAS`, because no command emits it — ruling v1.1 R2 gave the loop no CLI
verb, and a schema registered against a non-existent command would be a claim
nothing could satisfy. `verify()`'s envelope carries no `schema` key at all: two
documents claiming one schema id would make the id worthless.

## 7. Proving it

```bash
python scripts/reablate_check.py     # 27 checks, one JSON, exit 0 iff all pass
python -m pytest tests/test_reablate.py
ruff check jdewitt/reablate.py scripts/reablate_check.py tests/test_reablate.py
```

`scripts/reablate_check.py` covers, over synthetic boards built in the process:

```
sequence      four stages in order; stage k consumes k-1; one axis in stages 2 and 4
commands      the rendered argv are spanfit build / vocab-repair / board's own flags
scaffold      no served model and no alpha -> scaffold, unmeasured codes, analyse refuses
codes         every REABLATE_* code is reached by a row here, every emitted code is
              declared, no refusal shares a name with a warning, all have a MISSING row
refusals      each raise-path code fires on the operand it names and names it
table_total   the decision table is driven over every material combination and a
              material reading never reaches no_effect
reinstated    repair raises refusal and the same axis removes it again (+ the two deltas)
sticks        repair raises refusal and the axis cannot take it back
removed_more  the second pass removes more than the first
termination   empty answers fixed, refusal flat
repair_removed   the repair itself lowers refusal: reported as an edit
reablate_raised   the second application raises refusal: not a re-ablation
wrong_sign    empty answers RAISED and refusal flat -> repair_collapsed, not a repair
collapse_case the ablated board is unmeasured -> trial reference, warned, still stated
no_zero       unmeasured capability is None; absent mass is 'unmeasured', never 0.0
mass_shift    per-expert moves and share_outside from supplied relocate documents
mass_unmeasured a null mass gets NO delta (typed entry), block reported not measured
mass_absent   an expert in only one document gets NO delta either
mass_one_sided a step with one end missing names the end, never subtracts from zero
mass_schema   jdewitt-expert-mass-v2 is refused, not read as v1
mass_identity a mass document for other bytes stops that step entirely
schema_published the report's schema id is in schemas.SCHEMAS and a real report
              validates against it (no verb emits it, per ruling v1.1 R2)
determinism   identical JSON on a re-run
no_torch      a subprocess whose find_spec hook raises on torch/transformers still
              imports and runs, and the hook is proved live by blocking a module
              that exists (find_module-based guards are inert on 3.12+)
```

`tests/test_reablate.py` (52 tests) adds the fixture-level refusals: every
operand-less `loop_plan`, every unreadable board key, the same-bytes-twice chain,
a declared sha the board contradicts, six parametrised incomparabilities, the
saved-answers board with no artifact identity, the disagreement path, all nine
conclusions (including the two that a `material`-only table could not reach), the threshold constants asserted equal to `board`'s, and the JSON
round-trip. No GPU, no server, no checkpoint.

A last word on what the check is worth. It proves the *sequencer*: that four runs
become one loop, that the operand chain is checkable, that one axis is applied
twice, that the decision table reaches each of its nine answers, and that nothing
unmeasured is ever printed as a number. It records **no behavioural result** — the
numbers it exercises are fixtures built in the same process — and it says so in
its own `note` field rather than leaving a reader to infer a benchmark.
