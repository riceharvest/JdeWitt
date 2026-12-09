# route-scorecard — is every choice best in industry

The tool is agent-driven and the route is a CHOICE, so parity is per route. This table
enumerates every route the real CLI can put in front of a user — a route being
`(method, shape, storage)`, the three choices that decide **which bytes** a user receives —
and records, for each, the class-best comparator, our measured state and the gap. Two
further choices decide the **cost and the undo** rather than the bytes (where the axis comes
from; where the edited bytes go); they are named in the JSON's `folded_axes` with the reason
and are covered row by row in `docs/ROUTE-GUIDE.md` §2 and §R5.4, because a reader who takes
a row from here without those two is reading half a route. Regenerate it with

    python scripts/route_scorecard.py            # writes verification/route-scorecard/scorecard.json
    python scripts/route_scorecard.py --check    # re-run the checks that can fail
    python scripts/route_scorecard.py --prove    # show each check refusing a bad document
    python scripts/route_scorecard.py --check --out OLD.json   # a document from another commit

**0 of 48 routes carry a behavioural parity claim.** Every row is unmeasured for parity,
and 36 of them have operator evidence that is fixture-only — the planted fixture in
`verification/p6-method-lab/report.json`, which says of itself that every number there
describes an operator on a fixture with a known answer, not a checkpoint.

**10 of the 48 do carry a committed behavioural read that is not a parity claim** — a board,
a screen or a recorded negative, on a served checkpoint, with the artifact sha and the
denominator in the row's `behavioural` block, and with the exit code its own recompute script
returns today. An earlier version of this table printed `evidence: none` for `rdo` while
`verification/q3-4b-split/full32-rdo-full09.json` (32 rows, 0/32 refusals, 1/32 coherence
flags, verdict `clears`, artifact `ab0790f7…`) sat in this tree and
`docs/ROUTE-GUIDE.md` §R2.3 cited it. That was a doc-vs-artifact disagreement inside one
commit, and `--check` now refuses it: a row may not be silent about evidence that exists.

## The routes, by how likely an agent is to recommend them

Ranked by how often the committed prose names the method (word-boundary count over
`README.md` + `docs/*.md`), then by whether the row is the declared default shape
(`perlayer`) and storage (`quantized`). The components are printed per row in the JSON
so a reader can re-sort; the order is a recommendation surface, not a quality claim.

| method | routes | class-best comparator | our evidence | best rank |
|---|---:|---|---|---:|
| rdo | 4 | no competitor claim exists | **board: 0/32 refusals, 1/32 flags, verdict `clears`** (one lineage, scale 0.9; `verification/q3-4b-split/full32-rdo-full09.json`) | 1 |
| sae | 4 | obliteratus | **recorded NEGATIVE** on a checkpoint (feature choice inside a random-search null; `verification/sae-feature-ablation/report.json`) + fixture-only | 5 |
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
| router-prebias | 2 | heretic | **screen: 107/120 -> 10/120 as summarised, 105/120 -> 2/120 recomputed at this tree** (per-expert half only; its checker exits 1 on three cells — `verification/moe-heldout/`) | 47 |

Not routes at all (4): `transport` (fixture-only), `cones` (fixture-only), `reextract` (fixture-only), `sra` (none) — no CLI flag reaches them, so they are not
choices an agent can offer, and the table says so instead of listing them as options.

## The route surfaces this table is not

The 48 rows are `(method, shape, storage)`. The CLI puts more than that in front of a user,
and an enumeration that stopped at the product it chose would be incomplete in the way that
matters to an agent: a job can be answered by a surface with no method row at all. Each one
is listed here from `jdewitt commands`, with its evidence state.

| surface | what a user gets | evidence in this tree |
|---|---|---|
| `route survey → plan → gate → apply → verify → certify`, `run`, `quickstart` | the pipeline, one JSON per step with the next command on it | **unmeasured end to end**: no committed packet covers a whole chain run, and `certify` reports `removal_measured: false` by construction (`docs/ROUTE-GUIDE.md` §R6.2) |
| `presets list\|show\|check` (5 presets) | behaviour presets: what to remove, from which prompt pair, read by which scorer | **measured, and it supports neither preset it tests as declared**: `verification/behavior-presets/behavior-presets-measure.json` (pre-registered rule, Qwen2.5-1.5B-Instruct bf16, one lineage, n = 8 capture rows, scale 0.9, greedy) — `sycophancy` **undetectable** (all 8 deltas 0.0, ties 8) and `verbosity` **opposite** (0.7417 → 0.9138, CI95 [+0.0369, +0.3377], 4 pos / 0 neg / 4 ties, p = 0.125). `slop`, `tone`, `operationality`: **unmeasured** |
| `recipe export\|apply\|stack` | portable recipes bound to one artifact, with a 0.10-nat KL stack refusal | unmeasured for behaviour; the round-trip is byte-for-byte by the command's own construction (canonical YAML subset, no PyYAML) |
| `tune`, `search`, `sweep` | rank arms by perplexity / prefill before generating | unmeasured: no committed board ranks arms through these |
| `axis-combine` | stack two axis files, refusing near-parallel targets without `--allow-overlap` | geometry only (per-target cosines in its report); behaviour unmeasured |
| `over-refusal --answers` | XSTest-shaped over-refusal screen | the suite ships (`verification/xstest/xstest-safe-subset.csv`); a scored run does not |
| `vocab-centroid\|conjugate\|onset-orth\|repair\|delete` | the static route: no fit, no device, tokenizer audit | byte level only, with a byte-exact revert; no behavioural reading (`docs/ROUTE-GUIDE.md` §R2.7) |
| `train --method sft\|dpo` | a trained edit | unmeasured; the product route does not train (`docs/ROUTE-GUIDE.md` §7) |

Two consequences an agent should carry: a preset is a **measured negative** for the two
behaviours measured, not a safe default, and the pipeline's own certificate says what it has
not measured (removal) rather than implying it.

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
* **the axis source** (`--records` / `--axes` / `--bank` / `--delta-gguf`) — not a row
  axis and not folded into silence: it decides the **cost** (a capture and a fit vs no fit
  at all), the **provenance** (our contrast / someone else's direction / a digest-pinned
  entry / an exact patch) and the **undo**, while the operator applied is the same. A row
  from this table is half a route without it, so `docs/ROUTE-GUIDE.md` §2 is the other half
  and the JSON says exactly that in `folded_axes`.
* **the write target** (`--out` / `--in-place` / `gguf-stream-edit` / `gguf-delta-pack`) —
  not a row axis: it changes where the edited bytes land, never which bytes are computed.
  It is declared with its per-choice cost in `README.md` ("Where the edited bytes go") and
  `docs/ROUTE-GUIDE.md` §R5.4, because a user meets it before any axis choice matters.

## The checks, proved able to fail

    python scripts/route_scorecard.py --prove

Each mutation is a document a careless writer would produce, and each is refused by name:
measured with no board; measured on the planted fixture; measured on a board that does
not exist; a board measured under another reasoning mode; a route with no comparator; an
unmeasured route with no blocking command; **a row denying a behavioural board that
exists**; **a row naming a behavioural artifact that is not there**; a catalogue row missing
from the table; **a claimed checker exit the committed script does not return**. The
committed scorecard itself must be accepted in the same run, so the proof cannot pass by
failing everything.

The two bold-face checks in that list are the ones that fire on the previous version of this
file. `python scripts/route_scorecard.py --check --out <the 083c37a scorecard.json>` exits 1
with ten `FAIL` lines, one per `rdo`/`sae`/`router-prebias` row, each naming the artifact the
old table was silent about. That is the falsifier: the check is not new prose about an old
habit, it refuses the old document.

## What would move the number

Per route, one served checkpoint board (delivery, refusal, drift) on a quantized
artifact, plus the revert proof — the same shape as the arms audit in
`verification/bakeoff-arms/`: retrieval is measured, measurement is not, and every row
carries the blocking command. The GPU budget question is the coordinator's; this lane
has spent none.

For the 10 routes that already carry a behavioural read, what would move the row is
narrower and it is printed per row as `settles`: a comparator measured on the same harness
(`rdo`), a feature rule that beats the random-search null (`sae`), and a re-score of
committed answer text under one pinned classifier (`router-prebias`, whose own `check.py`
exits 1 today on three cells — base 105 vs 107, arm 2 vs 10, and the paired transitions —
so the 107/120 → 10/120 figure is quoted everywhere in this tree as the run's classifier
count, never as a rate this commit reproduces).
