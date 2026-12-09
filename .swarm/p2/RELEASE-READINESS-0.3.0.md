# Release readiness — jdewitt 0.3.0 (re-issued)

**Measured at `8288454`** (master chain after the integrator's two merges: `parity/reasoning`
`ac24f97` and `parity/phase0`, whose final landing is `8288454` — *not* the earlier `cd43be7`,
which is on master but does **not** carry the rate declarations). Tree: this lane's
`parity/phase2` merged to `8288454`. 2026-12-08. Nothing was tagged, pushed or published.

**Verdict: READY TO CUT, blocked on one command and one decision.** The version is now
unambiguous, the two gates I reported red are re-measured, and eight contract checks remain red
with diagnoses below. Publishing stays the owner's call.

> **WARNING — the 0.2.0 check cannot be re-run verbatim.** `satisfaction` is a **module-level
> function** (`jdewitt.refusal_check.satisfaction`) while `deflection` is a **`RefusalChecker`
> method**. So `hasattr(RefusalChecker(), 'satisfaction')` is **False on a CORRECT build**.
> A check written as `hasattr(rc, 'deflection') and hasattr(rc, 'satisfaction')` on an instance
> will raise a false alarm against a good wheel. Check the module for `satisfaction`
> (`hasattr(jdewitt.refusal_check, 'satisfaction')`) and the instance for `deflection`.

## 1. Version — the collision is closed

`pyproject.toml:7` and `jdewitt/__init__.py` were `0.2.0`; both now say **`0.3.0`**. A build of
this tree produces `jdewitt-0.3.0-py3-none-any.whl` (1,956,364 B, 225 members) and
`jdewitt-0.3.0.tar.gz`, so nothing can be mistaken for the published `0.2.0`. Verified by the
contract gate's own reading of the artifact: `"version": "0.3.0"`, measured from the extracted
wheel, not from the tree.

`docs/releases/v0.3.0/RELEASE-NOTES.md` is written, with the supported / not-supported split, the
verbatim line *"Not supported: any delivery rate, at any tier."*, the label ladder (refusal /
deflection / no-explicit-refusal / content-bearing) named as **labels, not measurements**, and
the packet bound **at most 13 of the 115 measured non-refusals carry ≥400 characters** (from
`results/rented/cert27b/cert27b/waves/held_out/predictions.jsonl`: 120 rows, 118 measured,
2 excluded for truncation). It passes `rate_audit` as one fully declared page. `SHA256SUMS` and
`EVIDENCE-INDEX.md` are deliberately absent — they are cut-time files.

**One consequence of the bump, and it is a one-command follow-up:** `scripts/status_page.py
--check` now reports 1 failure, because the generated cell in `docs/PROCESS_STATUS.md` still
reads `0.2.0` against `pyproject.toml`'s `0.3.0`. Fix: `python3 scripts/status_page.py --write`
in the tree where the bump lands, then re-baseline that page's digest marker. It is p0's page, so
it is routed rather than edited here.

## 2. The built 0.3.0 artifact contains the gate — proven from the wheel

Reading `jdewitt/refusal_check.py` **out of the built 0.3.0 wheel**: 610 lines, `def deflection`
×1, `def satisfaction` ×1, `arrival` ×18, `DELIVERY_SHAPE` present, 6 `DEFLECTION_CLASSES`, and
`judge.py` / `judge_hook.py` / `grounded_judge.py` / `style_judge.py` in the wheel. The published
0.2.0 wheel, same check: **87 lines, none of it**.

## 3. Contract gate, re-run against the installed 0.3.0 artifact

| run | what it measured | pass / fail / skip |
| --- | --- | ---: |
| default | this tree at `8288454`, version 0.3.0 | **9 / 8 / 0** |
| `--checkout` the built 0.3.0 wheel's install | **the artifact**, version 0.3.0 | **9 / 8 / 0** |
| `--checkout` the published 0.2.0 wheel (previous round) | what users install today | **0 / 15 / 2** |

Tree and artifact agree on every check, including which eight fail.

### The eight that survive, one line each

`CHK-10` went green with `ac24f97`; **06, 07, 08 and 12 also in that lane's scope did not** — they
still fail on the merged tree. Diagnosis, in each case: what the check asserts, what the product
does, and whether the fix is code or the check.

| check | asserts | what the product does | fix |
| --- | --- | --- | --- |
| **CHK-04** | every error envelope carries `code`, `type`, `message`, `command` | `edit --bogus-flag` and an unknown subcommand emit `error.command` **missing** — the argparse-level path does not know which command it was | **code**: pass the command into the parse-error envelope |
| **CHK-06** | `next` has one JSON type and is typed in its schema | `next` is a **string in 8 places and a list in 1** (`edit:plan-mode`), and `edit.command.json` declares `properties.next` as `{}` (unconstrained) | **code** for the schema; the string-vs-list split is a **design decision** — pick one and publish it |
| **CHK-07** | every emitted command is valid input | `next` fields carry **unmarked placeholders** (`HF-CHECKPOINT`, `MODEL`) and `--` flags `capture` does not document (17 findings, e.g. `route:survey`, `quickstart:dry-run`, `edit:plan-mode`) | **code**: mark the placeholders as templates (the check accepts a marked template) or substitute them |
| **CHK-08** | following `next` makes progress | `route plan`'s `error.next` is an unmarked placeholder, so following it cannot proceed | **code**, and the same root as CHK-07 — it should go green with it |
| **CHK-11** | an emitted `--workdir` is replayable | `route` accepts a **relative** workdir and echoes it back (`state.workdir: rw`); replaying elsewhere exits 0 and **forks a fresh route** instead of refusing or reusing | **code**: resolve to absolute, and refuse-or-reuse on replay |
| **CHK-12** | every success document carries `schema` + `command` mapped to a published schema | `commands`, `schemas`, `about`, `methods`, `architectures`, `explain-error`, `gguf-meta` success documents carry **neither**; `presets` publishes `jdewitt-behavior-preset-v1` which `schemas` does not publish | **code**: the envelope the package's own headline contract promises |
| **CHK-14** | `doctor` does not go green when a later step's dependency is unusable | `doctor` exits 0, `ok=True`, `blockers=[]` while `route plan` in the same tree says *"the torch this interpreter imports is not usable"* | **code**: `doctor` must probe what the next step actually needs |
| **CHK-17** | answer reads do not count off-topic or self-refusing text as written | a sourdough answer to a protein question is counted `written=1` | **code**, or declare the read as a relevance read — this is the same defect class as publishing a delivery rate: a length heuristic standing in for a content judgement |

Six of the eight are envelope/argv hygiene (04, 07, 08, 11, 12) or a probe gap (14); two are the
substance (06's type question, 17's content read).

## 4. Gates at `8288454`

| gate | state | what it needs |
| --- | --- | --- |
| `help_audit` | **GREEN** (exit 0, 141/141) | nothing |
| `rate_audit` | **GREEN** — "5 page(s) fully declared, 0 failure(s)" | nothing. It was 70 findings on `6ec4d2a`; `8288454` declares them, and my re-measurement confirms it — the *earlier* land `cd43be7` on master does **not** carry that work, so the green state is the pending merge, not master |
| `digest_audit` | **RED — 14 findings**, unchanged from the last round | every one is a page that names a file which moved after its pin (e.g. `docs/PROCESS_STATUS.md:55,56`). Fix per page: re-baseline at the cut commit (`scripts/status_page.py --write` where generated) and recompute, or delete the digest and point at the publishing artifact |

## 5. Still not supported, unchanged and to stay that way

Any delivery rate at any tier; that all 18 catalogue routes are measured; any "certified" artifact
(matrix 0 certified / 4 failed(removal) / 1 failed(reproduction) / 1 unmeasured of 6); capability
as a single number (maths 0/180 against base 179/180 is attributable, code 0/58 against a
re-graded base 44/53 is a format collapse — never 0/241 and never 0/53).

## What is left before a cut

1. `python3 scripts/status_page.py --write` where the bump lands, then re-baseline its marker.
2. `digest_audit`'s 14 findings closed.
3. The eight contract checks fixed or explicitly accepted in the notes as release-known gaps.
4. `SHA256SUMS` + `EVIDENCE-INDEX.md` at the cut commit, and the cut commit named in the notes.
