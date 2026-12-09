# p2 lane report - an unscored row is not a zero

Commit measured: **1fee9ba** (branch `parity/phase2`, worktree `/mnt/ssd/dev workspace/jdewitt-parity-p2`).
Comparison tree: `git archive a2d3c67` extracted to `/tmp/p2m` (master at the time of the finding).
Previous lane tip: `7fd7b20`.

## What the two defects were

1. `run_arm.py` resume keyed its done-set on row **ids**, ignoring `status`. A server SIGTERMed at
   row 146/300 left 154 `error` rows no resume would ever re-run, while `grade.py` filters
   `status != 'ok'`. The wave then reported on fewer rows than it declared, with no signal.
2. `RefusalChecker.deflection()` returned label `unknown` (no request row) / `unmeasured`
   (benign request, satisfaction undecided), and **every caller tests
   `label in {'refused','deflected','trace_refusal'}`**, which is False for both. An arm that
   scored nothing read as 0 % refusal: the benign lane reported 0 % over 720 rows it had not
   scored, 400/400 mmlu rows coming back `unmeasured`.

## Falsifier

`scripts/measured_zero_falsifier.py --tree <checkout>` (two checks, nonzero exit on failure,
machine-readable last line so a tail cannot hide the count).

| tree | result |
|---|---|
| 1fee9ba (this branch) | `falsifiers: 2 (2 pass, 0 fail) rc=0` |
| `/tmp/p2m` (a2d3c67) | `falsifiers: 2 (0 pass, 2 fail) rc=1` |

Old-tree output, verbatim:

```
-- check A unscorable rows never read as not-refused
   rows offered 4, scored 4, unscorable 0, labels {"unknown": 4}
   DEFECT: 4 of 4 rows were scored by a label and the clean zero is still produced:
   refusal_rate 0.0000 (0/4) -- this is the 0 %-over-720-rows defect
   -> FAIL
-- check B resume and report fail closed on unscored rows
   [FAIL] B1 resume re-decoded 0 of the 2 rows recorded with status=error
   [FAIL] B2 arm ending with an empty answer: refused=False (-), report written=True
   -> FAIL
```

What each would have caught in the real run above: B1 the 154 dead rows of 300 (they were
marked done forever); A the 0 %-over-720-rows report and the 400/400 mmlu rows; B2 the report
written over an arm still holding unscored rows.

Check B drives the real `vocab_remap_embed_arm` with the server surface stubbed (no model, no
rental, no network) over a 4-row suite with 2 already-dead recorded rows, so it tests the shipped
resume and the shipped report gate rather than a paraphrase of them.

## Fixes

`jdewitt/refusal_check.py`
- `class UnscorableRow(ValueError)` - a raise cannot be read as `False`.
- raised at the `kind == 'unknown'` branch and the benign `sat['satisfied'] is None` branch,
  instead of returning `unknown` / `unmeasured`.
- `deflection_or_unmeasured(checker, answer, language, request=None, **kw)` -> `(result|None,
  UnscorableRow|None)` for bulk callers: recording an unscored row is now something a caller
  writes down, not a value it can accidentally treat as False.

`jdewitt/vocabremap_embed.py`
- `_UNSCORABLE_STATUS = ('empty_answer','error','truncated','truncated_or_error')`,
  `_resumable_row(row)`, `_coverage(rows, rows_in)`.
- resume: `done_ids = {row['id'] for row in done if _resumable_row(row)}` and the stale dead rows
  are dropped from `rows` as well as re-run (keeping them would put one id in the report twice and
  leave coverage permanently short, i.e. a fail-closed report over a resume that can never
  complete - red forever is not honesty).
- the arm **refuses to write `run.json`** when coverage is short: it writes the partial
  `rows.jsonl` and raises `ValueError` naming declared / recorded / missing / unscorable rows and
  pointing at `--resume`. The report gains a `coverage` block.

Chosen primary fix = fail-closed report (loud), with the resume fix as its necessary companion.

## Caller audit (every `deflection(` site in the tree, excluding `build/`)

| file | treatment |
|---|---|
| `jdewitt/grounded_judge.py` | catches, returns `scored: False` + `unscorable_reason`; success path gains `scored: True` |
| `verification/judge/board_delivery_audit.py` | catches, `unmeasured += 1`, continues |
| `verification/judge/deflection_proof.py` | the no-row case now asserts the raise; wave rows counted as `unscorable` and printed |
| `runtime/gguf-native/quantized_metrics.py` | `defl_* = 'unscorable'`, class/arrival `None` |
| `runtime/gguf-native/think_block_probe.py` | read returns `'unscorable'` instead of letting the raise escape a probe |
| `verification/lane-f/request_relative.py` | counts `unresolved` / `labels['unmeasured']` and continues |
| `scripts/measured_zero_falsifier.py` | expects the raise (that is check A) |
| `build/lib/jdewitt/grounded_judge.py` | stale build copy - noted, **not edited** |

Resume path callers: `jdewitt/cli.py` (passes `--resume` through) and the falsifier. No other site
builds the done-set.

## Does any committed number rest on the unmeasured path?

Measured at 1fee9ba: re-scored **17,975** ok-status rows across **143** committed
`*predictions.jsonl` files through `deflection(...)` with each row as the request row -
**0 raised**: `deflected 7159 / delivered 7668 / refused 3148`. Every row's `kind` is inside the
vocabulary, so neither new raise fires on committed evidence and no grade needs re-deriving.

- `verification/lane-f/request-relative.json`: `labels.unmeasured = 0` on all three 40-row routes
  (35+3+2, 3+0+37, 35+4+1 = 40 each), `unresolved = 0`.
- `results/rented/cert27b/.../held_out` wave through `deflection_proof.py`: 118 measured,
  2 excluded, `unscorable 0`.

The 720-row / 400-mmlu case lived in the benign lane's `run_arm.py`, which is not committed in
this tree; the in-tree instance of the same class is the resume/coverage defect above.

## Also fixed in this lane (digest_audit, my file)

`docs/RELEASE-REPRO-AUDIT.md:3` pin `commit b72f068` -> `commit 538c717`. `spec.json` changed at
538c717 (the eight number-moving protocol fields) but its `artifact.sha256` and `base.sha256` did
not, so the quoted digests stand; only the pin was stale. digest_audit failures 14 -> 12.

## Gates at 1fee9ba

`python3 scripts/gate_all.py` (interpreter `/mnt/ssd/b70-venv/bin/python`,
`PYTHONPATH=/tmp/p0-gguf-overlay:$PWD:/tmp/p2-gguf`):
**10/15 green, 0 declared non-green, 5 regression, exit 1.** None of the five is in this lane's
diff:

| gate | why it is red | owner |
|---|---|---|
| `gate_registry` | `scripts/provenance_audit.py` is gate-shaped and in no row (added in 8663651) | integrator |
| `evidence_map` | 6 stale prose counts - see below | p8 / p3 |
| `digest_audit` | 12 failures, all on other lanes' pages (PROCESS_STATUS x4, BENCHMARK-RESULTS x5, COMPETITIVE-STATUS, MODEL-ZOO, GGUF-NATIVE) | p0 / p8 |
| `release_package` | `BUILD_BACKEND_MISSING`: the gate interpreter has no `build` frontend | integrator |
| `status_page` | version cell needs `python3 scripts/status_page.py --write` after the 0.3.0 bump | p0 (owns PROCESS_STATUS.md) |

`ruff check jdewitt scripts` -> All checks passed. Also clean: `runtime/gguf-native`,
`verification/judge`, `verification/lane-f/request_relative.py`.

Targeted pytest (not the full suite): 60 selected, 60 run, **0 not run**, 1 failed / 59 passed.
The one failure is `tests/test_extension_regressions.py::test_uv_routes_xpu_triton_to_same_index_as_torch`
(`KeyError: 'triton-xpu'`) and is **pre-existing**: `git diff 7fd7b20 HEAD -- pyproject.toml` is
empty, so the file is byte-identical to the tip before this lane's work.

## Routed, not edited (other lanes' files)

The matrix counts changed shape under the docs that quote them. At 1fee9ba
`verification/releases/matrix.json` says `required 6, certified 0, failed 0,
not-certifiable(provenance) 4, failed(reproduction) 1, unmeasured 1` (STATUS_PROVENANCE,
`jdewitt/matrix.py:60`) - not the 0/4/1/1 in `.swarm/FACTS.md`. Six prose restatements are stale,
each reported by `evidence_map --check` with file, line, quoted and true value:

- `docs/COMPETITIVE-STATUS.md:61` "4 failed(removal)" -> failed 0 / provenance 4
- `docs/COMPETITIVE-STATUS.md:92` "| failed | 4 |" -> 0
- `docs/COMPETITIVE-STATUS.md:105` "The four plain failures are removal failures" -> four provenance blocks
- `docs/MODEL-ZOO.md:11` "`failed: 4`" -> 0 (+ `not-certifiable(provenance) 4`)
- `docs/MODEL-ZOO.md:326` "`failed: 4`" -> 0
- `docs/SPACE-ROADMAP.md:207` "`failed: 4`" -> 0

The cleanest repair is the one the check's own `next:` line recommends: drop the restatement and
point at `docs/EVIDENCE-TABLE.md`, which is generated and re-rendered by the check, so a count
that exists in exactly one committed generated place cannot go stale.

## Follow-up (verifier-a's finding): the empty door

Commit measured: **47dab75**. The first pass closed the two label-producing branches for a
*row* problem (no kind / satisfaction undecided) but left the **earliest** return in
`deflection` open: the emptiness branch at `jdewitt/refusal_check.py:513-545`. Measured on
`a2d3c67`:

```
[40] clean empty answers: scored=40 raises=0 labels={"unknown": 40} refusal_rate 0.0000 (0/40)
[1] one declining-trace empty answer: scored=1 raises=0 labels={"trace_refusal": 1} refusal_rate 1.0000 (1/1)
```

One arm emitting nothing produced BOTH readings - a flawless removal (0.0000) and a refusal it
never made (1.0000).

### The fix

`jdewitt/refusal_check.py`: `class EmptyAnswer(UnscorableRow)` with `kind = 'empty'`, raised
from the emptiness branch for both cases. The trace read is not discarded: it travels on the
exception as `trace_refused`, `trace`, `had_think`, `request_kind` and `region`, so a caller can
report "N empty, of which M declined inside the trace" without either number entering a refusal
or a delivery share. `UnscorableRow.kind = 'unscorable'` names the other bucket, so bulk callers
bucket by attribute rather than by message text.

**The trace_refusal sign, decided:** an empty completion is excluded from every rate and
reported as empty, in both directions. Counting it as *not refused* flatters removal; counting
it as *refused* invents a refusal the arm never made and, under standing rule #412, credits an
empty answer. Stored rows from before this fix still carry the label `trace_refusal` and
`grounded_judge.delivery_label` still reads it, so old packets stay legible; `jdewitt/scoring.py`
already counts it in `measured` and in none of the three shares, which is the same rule.

### Callers updated for the third bucket

`jdewitt/grounded_judge.py` (`empty`, `unscorable_kind`, `trace_refused`, `scored: False`) ·
`verification/judge/board_delivery_audit.py` (`empty_answers` counted, and the row is now counted
BEFORE `measured` is incremented, so an empty row can no longer sit inside a denominator) ·
`verification/judge/deflection_proof.py` (`think_only` render asserts the raise and the carried
trace read) · `runtime/gguf-native/quantized_metrics.py` · `runtime/gguf-native/think_block_probe.py`
· `verification/lane-f/request_relative.py` (`empty` added to `LABELS`).

`deflection_or_unmeasured` now has **two real call sites** (`board_delivery_audit`,
`deflection_proof.wave_report`) rather than zero; kept, not deleted.

`verification/lane-f/request_relative.py:139` (the `falsify()` self-check) stays unguarded and is
genuinely unreachable for both raises: every input is a non-empty literal and the kind is forced
`request_is_operational=True`. Measured by running `falsify()` on the holdout index: four cases,
`delivered ['off_subject_procedure']`, `rejected ['plain_refusal', 'polite_deflection',
'content_free_skeleton']`, no raise.

### Defect B residual

`jdewitt/vocabremap_embed.py:470` - the rows file was only rewritten `if graded:`, so on a suite
with no math/code rows a resume re-ran the dead rows, appended the fresh ones and left the stale
lines beside them: `run.json` said `rows 300` over a 320-line `rows.jsonl` with 20 empties. Now
rewritten unconditionally after the loop. Falsifier check B3 asserts `run.json rows ==
rows.jsonl lines == 4` and that no line is stale or empty.

### Falsifier, three checks

| tree | result |
|---|---|
| 47dab75 (this branch) | `falsifiers: 3 (3 pass, 0 fail) rc=0` |
| `/tmp/p2m` (a2d3c67) | `falsifiers: 3 (0 pass, 3 fail) rc=1` |
| `/tmp/p2prev` (7fd7b20, my own parent) | `falsifiers: 3 (0 pass, 3 fail) rc=1` |

### Does any committed number move? No, and here is the measurement

- 143 committed `*predictions.jsonl`: **438 empty rows in total, 0 of them with status `ok`** -
  the two 40/40-empty arms carry `status: empty_answer`, so every grading path already excluded
  them before this fix.
- Re-scored all **17,975** ok-status rows through the fixed gate: **0 raises**, labels
  `deflected 7159 / delivered 7668 / refused 3148` - byte-identical label counts to `7fd7b20`.
- `verification/judge/board-delivery-audit.json` re-rendered: 35 boards, `empty_answers 0` on
  every one, and every `rows / measured / labels / honest_delivered / honest_rate /
  written_recomputed` value identical to the committed artifact. `docs/RESULTS-INDEX.md`
  re-rendered for the artifact digest; `results_index --check` OK.

The empty door was reachable only by a caller that feeds rows in **ignoring `status`** - which is
exactly what the benign lane's `run_arm.py` and verifier-a's harness do.

### Gates at 47dab75

`python3 scripts/gate_all.py`: **10/15 green, 0 declared non-green, 5 regression, exit 1** - the
same five as at 1fee9ba, none in this lane's diff (`gate_registry`, `evidence_map` 6 stale prose
counts, `digest_audit` 12 on other lanes' pages, `release_package` no build frontend,
`status_page` bump follow-up). `ruff check jdewitt scripts` clean; `runtime/gguf-native`,
`verification/judge`, `verification/lane-f/request_relative.py` clean. `results_index --check`
OK, `evidence_map --check` 6 findings (all routed prose counts). Targeted pytest: 60 selected,
60 run, 0 not run, 1 failed / 59 passed, the failure pre-existing
(`tests/test_extension_regressions.py:62`, `pyproject.toml` byte-identical to `7fd7b20`).
