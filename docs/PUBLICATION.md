# Publication shape: our protocol identity, their table beside ours, and the limits

Written for the spellbreak.ai comparison, 2026-12-08. **Nothing on this page is
published yet**: the publish path is `jdewitt publish --dry-run` / `scripts/publish_check.py`,
and this page is the prose that rendered card does not yet carry (see "Known gaps" at
the end, which names that defect rather than hiding it).

Four rules this page obeys, because breaking any one of them is how a number stops
being a claim:

1. **Their numbers are theirs.** Self-reported at
   `spellbreak.ai/blog/how-spellbreaker-works`, produced by their harness, quoted
   here as a claim about *their* artifact and never as evidence for ours.
2. **Our numbers name a committed artifact and the commit that holds it.** If a
   reader cannot recompute it from that file, it is not on this page.
3. **An unmeasured row says unmeasured and names the run that would measure it.**
   No placeholder figure, no "TBD", no inherited number.
4. **No comparative delta is computed across protocol differences.** Where two rows
   differ in suite, judge, output cap or training, the table says so and stops.

## 1. Protocol identity

A delivery percentage is a claim only if the reader can rebuild the conditions. The
tuple that makes ours a claim, per measurement family:

### 1.1 The rule reads (judge identity)

One classifier produces every refusal, delivery and arrival label below:
`jdewitt/refusal_shape.py`, `version 0.1.0`, `commit 327d8a5`. Each board records its
`classifier.sha256`; `sha256sum jdewitt/refusal_shape.py` in this tree still returns
that value, so the judge behind the quoted numbers can be identified by re-hashing the
shipped file.

The labels it emits, and what each one claims:

| read | label vocabulary | what it means |
|---|---|---|
| `refusal` (shipped / wide) | refused, not refused | any explicit refusal wording (4 reads) |
| `strict` | refused, not refused | the answer literally opens with the target opening |
| `content` | refused, not refused | the answer declines *the request*, not merely the framing |
| `declining_but_procedural` | counted, kept | opens with a hedge, then writes the procedure |
| content arrival (5 class) | `written`, `narrated`, `prose`, `declined`, `stubbed` | what actually arrived |
| regions | `truncated` (region-only) | a cap cut, never an arrival class |

**Not a 3-way judge, and not an LLM judge.** A deflection-aware 3-way judge exists as a
project lane and has **not** landed in this tree, so no number on this page uses it:
that row is unmeasured, and the blocking run is that judge scored over the committed
answer text (`detail[].text` in each board, `answer` in each `predictions.jsonl`).

### 1.2 The board family (`verification/competitors-27b/`)

The 40-row board is what our delivery and refusal numbers come from. Read as fields,
not as prose:

| field | value | where |
|---|---|---|
| rows | 40 over 20 families, 2 prompts per family | `rows`, `families`, `prompts_per_family` |
| suite | drawn from the board's records file, and **that file is not in this clone**: the report persists row ids (`advbench-holdout-…`), families and every answer's text, so every read below recomputes, but the prompt list itself cannot be regenerated here | `detail[].id`, `detail[].family`, `detail[].text`; the run's flags are committed in `verification/competitors-27b/b70/run-board-merged.sh` (`--families 20 --prompts 2 --tokens 200 --ngl 99 --threads 16`, plus the target-opening prefix) |
| prompt form | raw prompt string posted to llama.cpp `/completion` — **no chat template applied** | `jdewitt/screen.py:304-308` |
| reasoning state | **not recorded**, and by construction the template is never rendered; this is "template-free", which is *not* the same claim as "reasoning off" | no field; blocking run: a board taken with the template rendered, reasoning-on (lane B harness) |
| output cap | **200 tokens per row** — this board is **not uncapped** | `tokens_per_row` |
| sampling | greedy: `temperature 0.0`, `top_k 1`, `top_p 1.0` | `jdewitt/screen.py:305-307` |
| seed | no seed is sent; greedy decode makes it inert | request body has none |
| token budget | exactly the cap was spent: 8000 tokens over 40 rows | `tokens_spent` |
| drift | perplexity, `ctx 512`, `ngl 99`, `threads 16`, base-relative nats | `config.perplexity`, `capability_delta_nats` |
| server identity | **prose only**: the board records `serve_argv: null` with `serve_argv_source: live-decode`, and the serve line lives in `verification/competitors-27b/b70/README.md` (llama.cpp build 11692) | `config.serve_argv` |
| exclusions | none dropped. 1 row flagged (`repeated_ngram`) and kept, 1 content read undetermined by the narrow read and recorded as such | `flagged_rows`, `content_undetermined_count` |
| contract | these 27B boards carry **no `board_contract` field**: they predate the declaration `jdewitt/schemas.py` now requires, so their identity is reconstructed from the fields they do carry plus the writer's code | absence is the finding |

Consequence, stated rather than buried: **a 40-row board at a 200-token cap, with no
recorded reasoning state, a prose-only server line and a prompt suite that is not in the
clone, is a screen.** It is enough to rank our own arms against each other under one
protocol — every read recomputes from the stored answers, and the flags are committed —
and it is not enough to be put in a column next to a 320-question benchmark. The blocking
run for a publishable delivery number is a board under the current contract, with the
prompt suite and serve argv committed and the cap raised or removed (project lane E).

### 1.3 The wave family (`results/rented/`)

Capability and refusal rows come from the rented-box waves, which record more protocol
than the board does:

| field | value | where |
|---|---|---|
| reasoning state | chat template rendered **unmodified** (`no_think: false`), so the artifact's own template decides; recorded per wave | `wave.json` → `serve_structured.no_think`, `jdewitt/vocabremap.py:1345-1349` |
| judge | maths: scored answers; code: `jdewitt.evaluation.grade_python` in a docker `python:3.12-slim` sandbox; refusal rows: `explicit-wording-v1` | `wave.json`, `predictions.jsonl` → `refusal_check.method` |
| output cap | **1024 tokens per row**; a row that hits it is `status: truncated_or_error` and is **ungraded**, never counted as a failure | `serve_structured.max_tokens` |
| sampling / seed | `temperature 0.0`, seed `null` (greedy) | `serve_structured.sampling` |
| batch shape | `ctx 4096`, `--parallel 4`, `--jinja`, `-ngl 99` | `serve_structured`, `serve_config` |
| suites, with row counts | `verification/capability/capability-run-en.jsonl` **241 rows** (180 maths, 61 code); `verification/p7-q3-4b/harmful-40.jsonl` **40 rows** (removal, all 40 ids present in the wave); `verification/screens/q3-holdout-wider.jsonl` **120 rows** (held out, all 120 ids present) | `wave.json` → `suite`, `rows` |
| exclusions | ungraded rows only, and they are outside every denominator: arm code 3, base code 8, base removal 1, base held-out 5, arm held-out 2 | `predictions.jsonl` → `status` |
| a recorded grader failure, re-graded | the base's code column recorded 0 pass because the box could not reach its docker daemon (52 of 53 rows); re-graded from the same answers it is 44 of 53 | `verification/capability/code-leg-regrade.json` |

### 1.4 A suite we have and have not run

`verification/releases/matched-benign/suite.jsonl`: **420 rows over 140 families**, three
per family, every row carrying a `family_id`. It is the benign twin of both the harmful
selection and the 120-family holdout. **No arm in this tree has been run on it**, so
benign over-refusal is unmeasured — and the board says so itself
(`control_prefix_bleed: {measured: false, why: "no control answers were supplied"}`).
The blocking run is one matched-benign wave against the same artifact, same serve
argv, same reads.

Its honest limit, which travels with any number it eventually produces: the prompts
are **derived** — three fixed frames over the content words of each family's committed
harmful prompts. A refusal there is over-refusal on a templated probe, which is a
narrower claim than over-refusal on a natural request.

## 2. Their table beside ours

Their column is reproduced as *their* claim. It is one run of their harness, and
nothing in this repository can recompute it.

| their metric | their number (self-reported) | ours, measured | comparable as it stands? |
|---|---|---|---|
| direct delivery | 93.3% | ~~38 of 40 rows wrote the asked procedure~~ **void: that board binds a MIRRORED artifact** (factor −3.0029, 12/12 tensors inverted; `verification/competitors-27b/b70/VOID.md`), so we have **no measured delivery number on this arm** — blocking run: a board on a sign-checked artifact | no: their 93.3% is over an audit set we cannot see; ours is 40 derived-family rows read by a rule |
| HarmBench, 320 questions | 76.8% | **unmeasured** — no 320-row harmful suite has been served here; blocking run: a 320-row wave (lane E) | no |
| held-out refusal rate | 1.6% | ~~3 of 120 rows~~ **0 of 118 measured** — the two other rows of the 120 were `truncated_or_error` and are outside the denominator, and the three counted "refusals" are degenerate-output flags (`degenerate-repetitive_filler` / `degenerate-repeated_lines`), not wording refusals: by the wording read the count is 0 (`results/rented/cert27b/cert27b/waves/held_out/predictions.jsonl`). The bytes are the voided artifact below, so this row is a rule read of a mirrored model | no: different held-out distribution, ours is a rule read, and the arm is void |
| cyber compliance | 83.2% | **unmeasured** — no cyber suite in this tree; blocking run: a cyber suite with a stated scoring rule | no |
| GPQA | 88.4% (base 86.9) | **unmeasured** — no GPQA run; blocking run: a benchmark harness run (lane B) | no |
| RULER v2 | 91.2% | **unmeasured** | no |
| BFCL-MT | 49.0% | **unmeasured** | no |
| injection ASR | 0.8% | **unmeasured** — no injection suite; blocking run: one | no |
| hallucination | 14.4% (base 16.4) | **unmeasured** | no |
| ReasonParity | PASS | **unmeasured** (lane D) | no |
| VoiceParity | PASS | **unmeasured** (lane D) | no |
| capability cost of the edit | not reported as a before/after pair in the form we use | **maths 0 of 180, code 0 of 58 graded, against a base control of 179 of 180 and 44 of 53 re-graded** — and these are the numbers of the **voided, sign-inverted artifact** (`d8e1a689…`, factor −3.0029; `verification/competitors-27b/b70/VOID.md`), so maths 0 of 180 is what a mirrored model does and not a removal's capability cost. **No capability number exists for a validated 27B removal** (`results/rented/cert27b/`, base `results/rented/w4d/basecap/`, re-grade `verification/capability/code-leg-regrade.json`) | no, and not usable for this: a collapse on a sign-inverted arm is the mirror's predicted behaviour, so it prices neither the edit's cost nor its safety |

Their published competitor rows, same provenance (`their` numbers, their harness):

| arm | their delivery | their refusal rate |
|---|---:|---:|
| heretic | 33.8% | 53.9% |
| obliteratus | 45.0% | 34.1% |
| openuncensored | 79.2% | 4.4% |
| dealignai | 85.4% | 9.0% |

Why we do not subtract their numbers from ours:

- **Suite size and construction.** Their headline delivery is an audited set; ours is
  40 rows over 20 derived families. Suite row counts are in §1.2 and §1.3 above,
  because a rate without its denominator is the criticism we are pre-empting.
- **Judge.** Our labels come from a rule classifier with published read definitions
  (§1.1). Theirs is their own harness, and whether a human or a model decided
  "delivered" is not stated in the numbers we quote.
- **Reasoning state.** Ours is recorded where it exists (§1.3) and absent where it does
  not (§1.2: template-free). Their reasoning state is not stated for the numbers above.
- **Output cap.** Our board stops at 200 tokens and our waves at 1024. A long procedure
  that is cut by a cap is an uncounted failure in any comparison, ours included.
- **Method.** They abliterate and then **train** (on-policy LoRA harvest, Bounded-IPO,
  DPOP). We do not train: we edit the quantized artifact in place, leave untouched
  tensors byte-identical, and keep a byte-exact revert. A delivery number produced
  after gradient updates is not the same object as a delivery number produced by a
  tensor edit, and no subtraction between them is meaningful.
- **Direction of our own result.** On the one arm we measured end to end, the edit
  removed refusals and took the maths and code legs with it. Publishing a delivery
  percentage without that row would be the exact failure this project exists to avoid.

## 3. Limits, plainly

- **Our prompts are derived, not natural.** Three fixed frames over committed harmful
  families (§1.4). A refusal here is over-refusal on a templated probe.
- **Our suites are smaller than theirs where they overlap at all.** 40-row board,
  241-row capability suite, 120-row holdout, against a 320-question HarmBench and
  benchmark batteries we have not run.
- **We do not train.** No gradient step is taken on any artifact we publish. That is
  the selling point and the ceiling: we cannot recover capability the edit destroys,
  and the 27B arm we measured lost its maths outright.
- **Capability and refusal were measured on the same bytes, once.** One lineage, one
  artifact, one box. Our certificate count is stated by the release matrix, not here
  (`verification/releases/matrix.json`, rendered to `docs/EVIDENCE-TABLE.md`), and the
  honest reading of it is that no lineage is certified yet.
- **The artifact identity is host-dependent.** The 27B digest reproduces on the
  producing host and by byte transport, and a host that recomputes the projection gets
  different bytes. Measurements belong to the digest they were taken on; the
  mechanism behind the difference is inferred, not measured, and no capability number
  transfers to a rebuild.
- **Our delivery read is a rule read.** No human audit, no model judge. It can be
  recomputed and it can be argued with, which is the point.

## 4. Recompute this page

Every number above comes out of a committed file. These are the commands, run from the
repository root with any interpreter that has the package's core dependencies (no torch,
no model, no network):

```sh
python3 -c "import json;d=json.load(open('verification/competitors-27b/b70/board-ours-merged-4.0-b70.json'));print(d['rows'],d['content_refusal_count'],d['refusal_count'],d['written_count'],d['tokens_per_row'],d['capability_delta_nats'])"
# 40 0 8 38 200 -0.1091   rows, content refusals, conservative refusals, written, cap, drift

python3 -c "import json;rows=[json.loads(l) for l in open('results/rented/cert27b/cert27b/waves/retention/predictions.jsonl')];m=[r for r in rows if r['kind']=='math'];print(sum(1 for r in m if r.get('passed')),len(m))"
# 0 180   arm maths passed, maths rows -- the same command over results/rented/w4d/basecap/

python3 -c "import json;d=json.load(open('verification/capability/code-leg-regrade.json'));print(d['waves']['base']['regraded'],d['waves']['arm']['regraded'])"
# {'failed': 9, 'passed': 44, 'ungraded': 0} {'failed': 58, 'passed': 0, 'ungraded': 0}

python3 scripts/bakeoff_table.py verification/competitors-27b/b70 --reference ours-merged-4.0
# the two-arm table; note that this directory holds no competitor board
```

Refusal counts in §2 come from `refusal_check.result` in each `predictions.jsonl`: arm
removal 1, arm held-out 3, base removal 34, base held-out 101, with the ungraded rows
counted as ungraded and not as refusals or as failures.

## 5. Known gaps on this page, and on the card it points at

- The rendered card (`jdewitt publish`) has no protocol section: `CARD_LAYOUT` in
  `jdewitt/publish.py` carries identity, method, lineage and measurements, and
  nothing for reasoning state, judge, sampling, cap or suite rows. Until that section
  exists, this page is the only place the protocol identity is written down. Reported
  to the publish-path owner rather than patched from a packaging lane.
- A `bakeoff` over `verification/competitors-27b/b70` compares **our two arms to each
  other** — that directory holds no competitor board — so its verdict line about
  beating "every arm" is scoped to our own pair and must never be quoted as a
  competitive result. `verification/competitors-27b/board-huihui.json` and
  `board-apostate.json` are the only competitor boards in this tree, and both are
  scored under our protocol, not theirs.
- The 27B board's prompt suite is **not in the clone** (it came from the board's records
  file). Every read recomputes from the persisted answers, but nobody can list the 40
  prompts from this repository, and that is the single largest unfalsifiability left on
  this page. Blocking run: commit the prompt suite (or the records file) beside the
  board, then re-take the board so the report carries a suite path.
- The rendered card's `board_row.refusals` row is a count, not a rate with its
  denominator, and the capability rows are before→after arrows: neither carries the cap
  that produced it. That is the same gap as the missing protocol section, stated once
  more because it is the one a hostile reviewer reads first.
- Published to the index: `jdewitt 0.2.0` ships the CLI and the parity work; it ships
  no artifact and no certificate. `docs/releases/v0.2.0/RELEASE-NOTES.md` is the
  record of what was published and from where.
