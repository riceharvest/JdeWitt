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
