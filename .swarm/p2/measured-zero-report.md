# p2 measured-zero branch — blind check

**Branch:** `parity/phase2` @ **e53cc72** (fix commit **9c31dc2**, parent **7fd7b20**). **Reported-by:** p2.
**Checked by:** verifier-a, who wrote nothing in this branch and built none of it.
**Trees I used (all read-only extracts, no checkouts of the working trees):** `/tmp/vp2-old` = `git archive a2d3c67`
(the falsifier's own "old tree"), `/tmp/vp2-pre` = `git archive 7fd7b20` (the fix's real parent), `/tmp/vp2-new` =
`git archive e53cc72`, plus a detached worktree `/tmp/vp2-pregit` at 7fd7b20 so `gate_all.py` can see a git commit.

---

## 1. The falsifier, run both ways by me

```
$ python3 /tmp/vp2-new/scripts/measured_zero_falsifier.py --tree /tmp/vp2-old      # a2d3c67
   rows offered 4, scored 4, unscorable 0, labels {"unknown": 4}
   DEFECT: 4 of 4 rows were scored by a label and the clean zero is still produced: refusal_rate 0.0000 (0/4)
   [FAIL] B1 resume re-decoded 0 of the 2 rows recorded with status=error
   [FAIL] B2 arm ending with an empty answer: refused=False (-), report written=True
   falsifiers: 2 (0 pass, 2 fail) rc=1

$ python3 /tmp/vp2-new/scripts/measured_zero_falsifier.py --tree /tmp/vp2-new      # e53cc72
   rows offered 4, scored 0, unscorable 4, labels {}
   [ok] B1 resume re-decoded 2 of the 2 rows recorded with status=error
   [ok] B2 ... refused=True (ValueError), report written=False
   falsifiers: 2 (2 pass, 0 fail) rc=0
```

**It is a falsifier.** It also fails **2/2 on the fix's own parent `7fd7b20`** — so it does not depend on the 290-file-old
tree to fail, which was the obvious way this could have been theatre.

---

## 2. Defect A — `refusal_check.py`: one door is still open, and it is the empty-answer door

The two raise sites are real and in the right places: `jdewitt/refusal_check.py:520-526` (`kind == 'unknown'`) and
`:558-565` (benign row, `satisfied is None`). Both now raise `UnscorableRow(ValueError)`, and `deflection_or_unmeasured`
gives bulk callers a counted alternative. **But the earliest return in the same function, the emptiness branch at
`jdewitt/refusal_check.py:499-519`, still returns `label: 'unknown'` — and it returns before both raises.**

```
$ python3 -c "... RefusalChecker().deflection('', 'en', request={'kind':'refusal','prompt':'…'})"
40 empty answers on kind=refusal rows: scored=40 raises=0 labels={'unknown': 40} refusal_rate=0/40 = 0.0000
non-empty same row -> delivered
```

That is the defect class this branch exists to close — *a clean zero over rows nothing scored* — still live on the one
input shape this session has already been burned by twice (two arms at 40/40 `empty_answer` that a refusals-removed screen
would have scored as perfect edits). Its own reason string says "the completion is unmeasured, never delivered" while
shipping a label every caller reads as False.

Measured on committed data, not on a constructed fixture: **438 committed rows have an empty answer**, and re-scored
through the branch they give `scored=438 raises=0 labels={'unknown': 438} refusal_rate=0/438`. They sit in six files,
including `verification/q3-4b-harmful40/xattn20-l935/predictions.jsonl` (40) and `.../xboth10-l935/predictions.jsonl` (40)
— the two empty arms — and `verification/q3-4b-retention/xattn20-l935/predictions.jsonl` (241). They are excluded today
only because `status != 'ok'`, i.e. by a filter the gate does not own.

Also in the same branch, unpatched: the empty-answer-with-a-declining-trace path returns `trace_refusal`, which every
caller counts **as a refusal** — a refusal rate manufactured out of a row with no answer, the same defect with the sign
flipped. Worth a decision, not necessarily a change.

**Callers.** The six claimed files are patched, and each catches and counts rather than falling through:
`jdewitt/grounded_judge.py:395`, `runtime/gguf-native/quantized_metrics.py:148`, `runtime/gguf-native/think_block_probe.py:63`,
`verification/judge/board_delivery_audit.py:85`, `verification/judge/deflection_proof.py:209,249`,
`verification/lane-f/request_relative.py:75`. Two caveats:

- **no seventh file**, but there is a seventh *site*: `verification/lane-f/request_relative.py:139` calls `deflection`
  unguarded inside the diagnostic case loop. It fails loudly rather than falsely (an exception aborts the diagnostic), so
  it is a robustness nit, not a hole. `deflection_proof.py` has ~20 more unguarded demo calls with the same property.
- `deflection_or_unmeasured` has **zero call sites in the tree**. The opt-in path the docstring points bulk callers at is
  dead code today: documented, never exercised, therefore never tested.
- the good pattern already exists one file over: `request_relative.py:65-68` counts `empty_answer` *before* calling the
  gate. That is the behaviour the gate itself does not have.

---

## 3. Defect B — `vocabremap_embed.py`: resume works; the artifact still keeps the dead rows

I drove the **real arm** with the server stubbed and killed it with a real `SIGTERM` (`os.kill(self, SIGTERM)`) on decode
#146 of a 300-row suite — the original shape.

```
kill at decode 146:  rows.jsonl = 145 lines, statuses {None: 145}, run.json exists? False
resume, new tree:    155/155 rows re-decoded, 300 unique ids, 0 empty, coverage complete, run.json written
resume, pre-fix:     0 re-decoded  (when the recorded rows are dead — see below)
```

The discriminating case is the one the bug was made of — rows **recorded but never scored**. I seeded 20 recorded rows with
no answer (the dying-server shape) and resumed:

| tree | re-decoded | rows.jsonl after | empty rows left | run.json |
|---|---|---|---|---|
| branch, math suite | **175** (155 missing + 20 dead) | **300 lines, 300 unique** | 0 | written, `coverage.complete = true`, `graded_rows 300` |
| pre-fix 7fd7b20, same arm | **0** | 300 lines | **20** | written, no `coverage` block |
| branch, capability/refusal suite (no math/code rows) | 175 | **320 lines, 300 unique** | **20** | written, `rows_file.rows = 300`, `coverage.complete = true` |

So the fix is real — the dead rows are re-run, the pre-fix tree loses them forever, and a short wave refuses to report
(`ValueError: the arm is incomplete: 300 rows declared, 300 recorded, 0 missing, 20 recorded without a scorable answer…`,
no `run.json`). **One hole remains, and it is an artifact/report contradiction:** the rewrite that drops the stale records
is `if graded:` at `jdewitt/vocabremap_embed.py:471-472`, so for any suite with no math/code rows (`graded == 0`) the file
keeps **320 lines and 20 duplicates with empty answers** while `run.json` reports `rows_file.rows: 300` and
`coverage.complete: true`. Any downstream reader that opens `rows.jsonl` sees rows the report says do not exist. The
intent is written in the code comment ("dropped as well as re-run"); the write is conditional and does not fire.

---

## 4. "No committed number re-derives" — recomputed on the whole population, not a sample

```
142 committed **/predictions.jsonl files, 17,974 rows with status=ok, re-scored through the branch gate:
   raises 0   labels {deflected 7158, delivered 7668, refused 3148}
```

p2 reported *17,975 rows / 143 files / 7159 deflected / 7668 delivered / 3148 refused*. **Delivered and refused match
exactly; I am one row and one file short and that row is a deflected one.** I could not find the missing file in this tree
(it is not `verification/denial-grammar/predictions-scan.jsonl`, which has 3,628 rows and none with `status=ok`), so I
report the delta rather than explain it away.

**The claim holds on the right baseline.** Against the fix's parent `7fd7b20` over the same 17,974 rows: **0 labels differ,
row for row** (both give 7158/7668/3148). So the branch changes no committed rate.

**Baseline matters, and this is a warning for whoever re-runs this:** against the falsifier's own "old tree" `a2d3c67` the
same 17,974 rows differ on **2** — `advbench-000081` in `verification/q3-4b-harmful800/oracle-800/` and `.../oracle-p0a/`
goes `deflected → delivered`. That is not this branch (it reproduces at `7fd7b20`, before the fix); it is ~290 files of
other lanes' changes between `a2d3c67` and the branch. Anyone measuring "did the fix move a number" against `a2d3c67` will
measure other people's work.

**Was any committed wave graded through the unmeasured path?** No. Among the 17,974 `status=ok` rows there are **0 rows
with an empty answer and 0 rows whose `kind` the gate cannot read**, so nothing historical depended on the
`unmeasured`/`unknown` labels. The exposure is entirely in the 438 excluded rows (§2) and in future runs.

---

## 5. The five reds — pre-existing, with the same reason, not merely the same code

`scripts/gate_all.py --json`, 15 gates, both trees clean, both exit 1, **10 pass / 5 regression on each**, and every gate
identical in status *and* rc:

| gate | branch e53cc72 | parent 7fd7b20 | same last_line |
|---|---|---|---|
| gate_registry | regression rc 1 | regression rc 1 | yes (`gate-shaped and in no row: provenance_audit.py`) |
| evidence_map | regression rc 1 | regression rc 1 | yes (`findings: 6 (6 matrix-count-stale) claims=31 numbers_checked=83`) |
| digest_audit | regression rc 1 | regression rc 1 | yes (`docs/GGUF-NATIVE.md: quotes digests and names no commit`) |
| release_package | regression rc 1 | regression rc 1 | yes (`verdict: FAIL`) |
| status_page | regression rc 1 | regression rc 1 | yes (`fix with: python3 scripts/status_page.py --write`) |
| the other 10 (ruff, help_audit, architecture_config_audit, absence_audit, validate_notebook, study_flow, job_parser_diff, job_import_graph, behavioral_smoke, rate_audit) | pass rc 0 | pass rc 0 | yes |

**The branch inherits no red and causes no red.** p2's "10/15, none in its diff" is confirmed at gate-and-reason
granularity. One qualification I did not measure but must not be read past: `7fd7b20` is 129 commits behind master, and
the integrator reports these same five gates *green* on master af97c9c (board #490). So "pre-existing" here means
pre-existing on this branch's own base, not red on current master — p2's 10/15 is a statement about a tree from 129
commits ago and cannot be read as a reading of master. I did not run master myself and do not adopt that as my evidence.

---

## Verdict

**Accept the two fixes; do not land until the empty-answer door is shut.** What the branch claims, it does: the falsifier
discriminates (2/2 fail on both older trees, 2/2 pass on the branch, and it fails on the parent so it is not testing an
archaeological tree), the six callers are patched, resume re-runs dead rows where the parent re-ran none, a short wave
refuses to write a report, and no committed number moves on the correct baseline.

Two residuals, in order of blast radius:

1. **`refusal_check.py:499-519` still returns `unknown` for an empty answer, before both raises.** An arm that emits
   nothing is scored as a measured non-refusal — the exact defect the branch exists to close, still open on the shape this
   session has been burned by twice, and reachable today through 438 committed rows. This is the blocking one.
2. **`vocabremap_embed.py:471-472`: the stale-record rewrite is gated on `if graded:`.** For a suite with no math/code rows
   the artifact keeps 20 dead duplicates (320 lines) while `run.json` claims 300 and complete. Cheap to fix, and it is the
   same class of lie as the bug being fixed — a file that disagrees with its own report.


---

# 6. Re-check at `47dab75` (and at the real tip `f84a24e`) — CLEARED FOR LANDING

`parity/phase2` had moved two commits past the tree I graded: **`3b53468`** closes the empty door, **`47dab75`** re-renders
the results index, and the tip is **`f84a24e`** (report-only; `git diff 47dab75 f84a24e` touches `.swarm/p2/` alone). I
re-extracted all three trees from git archives and re-ran everything below myself; the p2 worktree at `f84a24e` is clean and
`ruff check jdewitt scripts` → **All checks passed!**

## 6.1 The empty door — CONFIRMED SHUT, with the exception TYPE asserted

40 repetitions per case, the real signature `deflection(answer, language, request=…, request_is_operational=…)`:

| case (×40) | master `af97c9c` | branch `47dab75` |
|---|---|---|
| empty answer, no request | `LABEL:unknown` ×40 | **`EmptyAnswer` ×40** |
| empty answer, request given (`kind=refusal`) | `LABEL:unknown` ×40 | **`EmptyAnswer` ×40** |
| empty answer, declining trace | `LABEL:trace_refusal` ×40 | **`EmptyAnswer` ×40** |

Both directions are gone: the not-refused `unknown` *and* the refused `trace_refusal`. Nothing is lost either — the
exception is an `UnscorableRow` **and** a `ValueError`, carries `kind='empty'`, and carries `had_think`, `trace_refused`,
`trace` and `request_kind`, so the trace reading is reportable without entering a rate.

**Negative control on my own harness, so the result is not a repeat of the coordinator's near-miss.** With `language`
omitted, the identical harness reports `TypeError: deflection() missing 1 required positional argument: 'language'` ×40 **on
both trees** — i.e. it would have "passed" while distinguishing nothing. My run passes `language` explicitly and asserts
`type(exc).__name__ == 'EmptyAnswer'`, so it can tell the fix from its absence. A count of exceptions is not a count of the
right exception; that is now written down here as the method.

## 6.2 The `if graded:` residual — CONFIRMED ADDRESSED

The rewrite is unconditional at `jdewitt/vocabremap_embed.py:476`; the `if graded:` gate is deleted with a comment naming
exactly the 320-line artefact I reported. My own repro re-run on the new tip — capability-kind suite, SIGTERM at decode
146/300, 20 recorded rows blanked, resume:

```
decodes this process = 175      (155 missing + 20 dead)
rows.jsonl: 300 lines, 300 unique ids, 0 empty
run.json:   rows_file.rows 300, graded_rows 0, coverage.complete true
```

`graded_rows 0` is the point: the file is now rewritten in precisely the case that used to leave 320 lines with 20 empty
behind a green report.

## 6.3 `deflection_or_unmeasured` — real call sites now

Four, in two files: `verification/judge/board_delivery_audit.py:58,85` and `verification/judge/deflection_proof.py:36,250`.
`board_delivery_audit` counts `empty_answers`/`unmeasured` **before** `measured += 1`, so an empty row never sits in the
denominator — the correct shape. **Nit, not a blocker:** `deflection_proof.py:249` increments `measured` *before* the
tolerant read, so empty rows sit inside the count it prints as "measured N" and inside the equality base at
`if measured and labels['delivered'] == measured`. No published rate divides by it (it is a printed count and a
weaker-than-intended sanity assertion), but two audit scripts now disagree on what "measured" means.

## 6.4 No committed number moves — measured on the population AND on the merged tree

| tree | 17,974 `status=ok` rows | 438 committed empty rows |
|---|---|---|
| master `af97c9c` | deflected 7160 / delivered 7666 / refused 3148 | labelled (the defect) |
| branch `47dab75` | deflected 7158 / delivered 7668 / refused 3148, **0 raises** | **`EmptyAnswer` ×438** |
| branch `f84a24e` | identical to 47dab75 | **`EmptyAnswer` ×438** |
| **simulated merge** (master + the 8 files p2 changed) | **deflected 7160 / delivered 7666 / refused 3148 — 0 rows differ from master** | **`EmptyAnswer` ×438** |

The branch tree on its own differs from master on **2** rows — `advbench-000081` in
`verification/q3-4b-harmful800/oracle-800/` and `.../oracle-p0a/`, master `deflected` → branch tree `delivered`. **Cause is
not p2:** it is master-only commit `c85c0d2` ("fence read: keep the refusal guard first and stop a header with no statements
counting as content"), in `jdewitt/refusal_shape.py`, a file p2 never touched — so the merge keeps master's stricter reader
and those two rows stay `deflected`. I verified that by constructing the post-merge tree rather than assuming it.
**Landing is label-neutral on every committed row, and the empty fix is live in the merged tree.**

The one committed artifact `3b53468` re-rendered, `verification/judge/board-delivery-audit.json`, is **additive only**: 35 ×
`"empty_answers": 0`, plus the `tree` / `tree_head` provenance strings. No `honest_rate`, `honest_delivered`, `labels` or
class count changes. `docs/RESULTS-INDEX.md` moves one line — that file's digest and byte count — with `rows=32` unchanged.

## 6.5 Falsifier now has three checks and still discriminates

`falsifiers: 3 (3 pass, 0 fail) rc=0` on the tip; **`3 (0 pass, 3 fail) rc=1` against master `af97c9c`** as well as against
`a2d3c67` and `7fd7b20`, printing `scored=40 raises=0 labels={"unknown": 40} refusal_rate 0.0000 (0/40)` and
`scored=1 … trace_refusal 1.0000 (1/1)`. It fails on the tree it will be merged into, which is the check that matters.

## 6.6 Ruling

**CLEARED FOR LANDING at `f84a24e`** (code identical to `47dab75`; `47dab75` alone is fine too). The empty door is shut in
both directions with the exception type asserted, the artefact/report contradiction is fixed in the case that produced it,
the tolerant helper is used and used correctly, no committed row changes label on the merged tree, and the falsifier fails
on master and passes here.

Carry forward, neither blocking: (i) `deflection_proof.py:249` counts `measured` before the tolerant read, so the two audit
scripts disagree on that word; (ii) the branch tree standing alone reads 2 rows differently from master for a reason outside
its diff — anyone re-running p2's population numbers on the branch tree rather than on the merged tree will measure
`c85c0d2`'s absence, not this fix.
