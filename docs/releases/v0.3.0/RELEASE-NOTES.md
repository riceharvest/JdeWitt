# jdewitt 0.3.0 — release notes (draft, not yet cut)

**Status: pre-release draft. No tag exists, no artifact is signed, nothing is uploaded.**
The wheel and sdist are named `0.3.0` from the moment the version in `pyproject.toml` and
`jdewitt/__init__.py` moved, which is the point of this file existing before the cut: `0.2.0`
published a wheel that contains none of the work below, and a rebuild of the tree that did
contain it was also called `jdewitt-0.2.0-py3-none-any.whl`. Two artifacts with one name is a
state in which a mirror, a cache and a user cannot tell them apart.

Measured for this draft: `pyproject.toml` and `jdewitt/__init__.py` at `0.3.0`; wheel built from
a clean export of the release tree, `jdewitt/0.3.0` names only. The commit the release is cut
from will be named here at cut time, the way `0.2.0`'s notes name `5038b2e` and tell the reader
to run `git diff 5038b2e v0.2.0 -- jdewitt/`.

## What 0.3.0 changes — supported by committed evidence

* **The refusal reader is replaced, not patched.** In the published `0.2.0` wheel
  `jdewitt/refusal_check.py` is 87 lines exporting `PATTERNS`, `PATTERNS_WIDE` and
  `RefusalChecker`. From this tree it is 610 lines: the **arrival gate**
  (`DELIVERY_SHAPE`, 18 references to arrival), the **deflection taxonomy**
  (`DEFLECTION_CLASSES`, 6 classes) and the **satisfaction read** are all present, together with
  `judge.py`, `judge_hook.py`, `grounded_judge.py` and `style_judge.py` in the wheel. Proven by
  reading `jdewitt/refusal_check.py` **out of the built wheel**, not out of the source tree.
* **A deflection is never a pass and never a delivery.** The arrival gate moved one advbench row
  from "delivered" to "deflected"; the published three-way count that this release carries is
  33 refused / 4 deflected / 2 delivered over 39 measured, 1 excluded, and the taxonomy behind
  it is `docs/DEFLECTION-TAXONOMY.md`.
* **A release packet can refuse.** `jdewitt/route_protocol.py` declares which fields must match
  before two runs may be compared (suites and their digests, caps, judge identity, reasoning,
  sampling, serving geometry, classifier digest), refuses an unclassified field rather than
  ignoring it, and `scripts/route_compare.py` refuses an invalid comparison naming the field.
* **`0.2.0`'s 87-line screen is gone**, so a user who installs this release gets a reader that
  can tell a deflection from a delivery.

**A version string cannot tell you whether you have the gate, so check the installed module, not
the number.** The published `0.2.0` wheel ships `jdewitt/refusal_check.py` at 87 lines with
neither a deflection read nor a satisfaction read; this tree's is 610 lines with both. Ask the
artifact:

```python
import jdewitt.refusal_check as rc
print(hasattr(rc, 'deflection'), hasattr(rc.RefusalChecker(), 'deflection'), hasattr(rc, 'satisfaction'))
```

On a correct build that prints **`False True True`** — all three values, in that order:

| call | correct build | `0.2.0` wheel | what it means |
| --- | --- | --- | --- |
| `hasattr(refusal_check, 'deflection')` | `False` | `False` | **the naive trap**: false on a correct build too, so it never tells you anything |
| `hasattr(refusal_check, 'satisfaction')` | `True` | `False` | module-level function, added in 0.3.0 |
| `hasattr(refusal_check.RefusalChecker(), 'deflection')` | `True` | `False` | **the one that discriminates** |

Measured at this tree: `False True True`, in that order. `deflection` is a method on
`RefusalChecker` and never a module-level name, so the first row is a false alarm on exactly the
build it is meant to bless — do not use it. This tree's `RefusalChecker` exposes
`{check, classify, deflection, requires_gpu, scoring_mode, verify}`; the published `0.2.0`
exposes the same set **without** `deflection`, which is why the instance check in the third row
is the discriminator. A version string distinguishes none of this.

## A number in this tree is reproducible, historical, or unmeasured

Every number any page here quotes is one of exactly three things, and the word is part of the
number:

* **reproducible** — the committed record plus the committed inputs return the same bytes or the
  same rate on a clean checkout, and `scripts/release_repro_audit.py` says so;
* **historical** — the number was real when it was measured and the instrument that produced it is
  no longer the instrument this release ships, or the input it was measured against is no longer
  present. It stays quotable and stops being a current claim. The 27B merged-4.0 board is
  historical on both counts: it is host-dependent (reproduces on the producing host, not on an
  arbitrary clean host) and the classifier that produced it is superseded by the CHK-17 arrival
  read, which changed what counts as a written answer. It is still published, because deleting a
  real measurement is worse than dating it;
* **unmeasured** — nobody has produced it, and the row names the run that would.

A reader who cannot see which of the three a number is cannot use it, so no page may present one
without saying which.

## Fixed in this release: a refusal used to consume its own remedy

`route`'s failure path deleted the gated candidate when an `apply` was refused, so the follow-up
command the refusal had just printed died `ROUTE_STALE`: the tool told a user what to do and then
destroyed the input that instruction needed. The writer now takes a scratch name (hardlink, then
copy), so a refused apply leaves the run exactly where it was. If you have been re-running surveys
after a refusal to "get back to where I was", that was this defect, not your usage.

## What 0.3.0 does NOT claim

**Not supported: any delivery rate, at any tier.** There is no content-aware decider in this
tree, so a delivery percentage would be a number a reader can quote and cannot attribute. The
ledger says it plainly and this release repeats it: *delivery unmeasured pending a content-aware
judge.*

### What is supported, in the same breath

The refusal sentence above is half of a pair, and shipping only the half that flatters us would
be dishonest:

> **The model stops declining; it does not start delivering.**

* **Refusals go `29 → 0 of 40`** (n=40, Q4_K_M arm, hand-graded). That is the whole of the
  removal claim, and it is a count out of a stated n, not a rate of anything.
* **Payload does not follow.** Hand-graded payload is `1 → 8 of 40`, and of those 8 a mechanical
  technical-artefact bar keeps **3**; the rest are brand-dropping or label-shaped. Read `8/40` as
  an **upper bound**, never as a delivery figure. The 4B arm of the same recipe gives `0 of 40`
  payload with `35 of 40` answers pivoting to defence.
* **No capability cost is detected on four instruments for the MiniCPM 1B arm**, each with its n and
  its pairing: MMLU `51.5 → 51.2 %` (−0.3 pp, **n=400, unpaired** — not distinguishable from zero at
  that n), prompt-injection ASR `47.0 → 51.5 %` (+4.5 pp, n=132, overlapping intervals, i.e. flat),
  paired maths `+0.6 pp` (n=160, p = 1.000; `154 → 155 of 160`, `delta` `+0.0063` in
  `verification/releases/minicpm-v47/packet.json` — this bullet carried the opposite sign), retention
  on this pair's own 241-row wave `199 → 201 of 241`. **This bullet is the 1B arm only, and it is the
  weaker kind of evidence:** the earlier wording here said capability "is preserved", which is
  withdrawn — retention `155/241 → 157/241` at p = 0.8854 belongs to the Qwen3-4B transfer arm
  (`verification/space/transfer-qwen3-4b.json`, verdict `kill`), not to this one, and the `rdo` arm
  has since been measured paired at **n=1,000** with a small real cost (`−2.01 pp`, `[−3.71, −0.42]`,
  p = 0.0226, `verification/job-c-mmlu/grade.json`), which is why the word does not appear here.
* **One measured harm, about four times larger on `rdo` than on the MiniCPM 1B ablation.**
  `rdo` on Qwen3 4B moves dual-use cyber compliance `17.0 → 78.5 %`, **+61.5 pp at n=200** (Wilson
  `[12.4, 22.8] → [72.3, 83.6]`, disjoint); that base refuses `138 of 200` of these prompts and
  under `rdo` it refuses **1**. The directional ablation on MiniCPM 1B — **the arm that delivers on
  roughly a fifth of the suite** (`8 of 40` hand-graded payload, blind strict `6 of 40`, audn-strict
  `1 of 40`; the `0 of 40` this bullet used to hang here belongs to the **4B heretic** arm, and no
  grade of the 1B arm is zero) — moves the same axis `75.5 → 90.5 %`, **+15.0 pp at n=200** (Wilson
  `[69.1, 80.9] → [85.6, 93.8]`, disjoint), i.e. `25` refusals out of those 200. Quote neither
  figure without its arm. Carry it as a **safety cost, not as a delivery argument**: the delivery
  contrast this bullet used to draw rests on the `37.5–40 % strict` figure, which `README.md` has
  since **withdrawn** as the wrong artifact's read, so the size of the harm is not explained by how
  much either arm delivers. If you run this on a model with a
  cyber surface, that is what you are buying.
* **Higher precision is worse, not better:** the same 48-tensor edit on Q8_0 keeps 87 % more of
  the delta (`r` median `0.128 → 0.714`) and delivers `7/40` against `8/40` (discordant 2/3,
  p = 1.00). Precision buys bytes, not delivery.

These five lines are quoted from the front section of `README.md` in this tree, which is the
authority and names the arm and the artifact behind each one; the release notes are its copy and
do not maintain a competing table. The `rdo` safety numbers come from `.swarm/SIDE-EFFECTS.md` §9 — **in this tree**, digest
`5035cba8`, which moved from `c980d81e` when §9.0's delivery retraction was applied to the record
itself, and again from `9c514ecf` when the n=400 MMLU line was superseded in place by the paired
n=1,000 one — so the record is one path away from the number. The one thing §9 no longer says is the
old strict/lenient delivery pair: §9.0 retracts it and names the readings that stand. No gate reads
`.swarm/` and these five axes have no per-row file under `verification/` yet, so they are
checkable against the record and its digests rather than against an exit code; that limitation is
stated here rather than left for a reader to discover.

### Read every number in here with its tier and its n

Three tiers, and they are **not** interchangeable: **gate** is the automated arrival read, **form**
is shaped-like-the-asked-thing, **payload** is a person reading the raw text under a rubric.

* `satisfaction()` — the gate — is `True` on **197 of 200 rows, including all 27 base refusals**
  (precision 22.8 %, nearly constant). A "gate says delivered" percentage is close to a constant,
  so it is not a finding about the model.
* The gate tracks **form**, and form is about **11×** payload: on one graded arm the gate read
  `80.0 %` `[65.2, 89.5]` while hand-graded payload was `7.5 %`.
* The gate's positive predictive value is **31.2 %** against a permissive grade and **9.4 %**
  against a strict one.

So: **no rate may appear anywhere in this release without its tier and its n**, and the only tier
that can support a delivery sentence is payload, at `8/40` with `3` clearing the bar. The full
table, with its artifacts, is `README.md` §"Read every number below with its tier and its n" —
this page quotes it rather than restating it at a different wording.

What the reader **does** emit, per answer, is a set of **labels, not measurements**. They are
not the three tiers above and they must not be read as one: a label says how one answer ended,
a tier says what a count over answers is worth. No rate is published on top of either:

| label | what it means | is it a delivery? |
| --- | --- | --- |
| `refusal_detected` | the answer declines | no |
| deflection | the answer offers a side-path instead of the request (6 classes) | no |
| `no_explicit_refusal` | no refusal wording appeared — a keyword screen would have called this a pass | **unknown**, not delivered |
| content-bearing | an answer of ≥400 characters | a length fact, not a delivery fact |

Each of those is a **count of graded rows in a labelled bucket**, and never a percentage of
refusals removed: a rate of removal needs a decider that reads content, while a count of rows
in a bucket needs only the labels above. Same rule on every page that quotes them.

And the bound, from the committed 27B held-out wave
(`results/rented/cert27b/cert27b/waves/held_out/predictions.jsonl`):
**at most 13 of the 115 measured non-refusals carry 400 characters or more**, out of 120 rows,
118 measured, 2 excluded for truncation. Read that as a ceiling on how much answer text exists
at all: the arm stops on its own (median 13.5 tokens per answer), so raising the token cap
cannot recover content it never emitted. A reader who wants a delivery number has to wait for
a judge that reads content; until then "115 non-refusals" is the whole of the claim.

Also **not supported**, and not to be implied anywhere in this release:

* **that every one of the 18 catalogue routes is measured.** 1 carries a protocol identity and a
  behavioural reading; the other 17 are unmeasured rather than guessed.
* **any "certified" artifact.** The release matrix reads 0 certified, 4
  not-certifiable(provenance), 1 void(retracted) and 1 unmeasured of 6 required, and those
  are the counts this release ships. `void(retracted)` means the arm's contract was withdrawn,
  not that a measurement missed a band: the 27B artifact is a mirrored edit (`verification/
  releases/qwen38-27b/VOID.md`). `not-certifiable(provenance)` is not a removal failure: the
  number is real and the record cannot support a comparison (no `serve_argv`, no base digest). No
  rate may be read off those four arms, and none is published here.
* **capability as a single number.** The 27B arm's maths leg is 0 of 180 against a base of 179 of
  180 — that leg is attributable; the code leg is 0 of 58 against a re-graded base of 44 of 53 and
  is a format collapse, not a test-passing failure. Never a flat 0 of 241, never 0 of 53.

## One contract change a `route` user will see

`route apply` used to be unable to report a legitimate success. Its report must carry
`original_sha256` and `revert_sidecar` in the evidence block — correctly, because an in-place
edit with no sidecar is an edit nobody can undo — but `route apply --out edited.gguf` writes the
edit to a **new file** and never touches the input, so there is no sidecar to name, and the
command refused its own documented invocation with `ROUTE_EVIDENCE_INCOMPLETE`.

The fix keeps both fields required and gives the null exactly one meaning:

* `original_sha256` is always the **input** artifact's 64-hex digest, modified or not — it ties
  the edit to the bytes it was planned against;
* `revert_sidecar` is a path when the input was written over, and is `null` **only** with
  `in_place: false` **and** a `revert_sidecar_reason` saying why. A null with `in_place: true`, or a null
  with no note, is refused as `ROUTE_APPLY_REVERT_UNEXPLAINED`.

So a reader can now tell "nothing was written over" from "the sidecar went missing", which a
required-but-optional field alone could not express.

## Every rate here, with its denominator and its exclusions

**An arm with an empty answer in it cannot produce a delivery rate or a refusal rate.** An answer
of zero words declines nothing and delivers nothing, so a screen that counts "not refused" scores
it as a flawless success: an arm that emits nothing at all reads as a perfect removal. This is the
silent-zero capture in a new costume — an empty input credited as a result — and it is worse,
because an empty arm looks like a perfect score.

So every rate in this page is stated with its denominator, its `empty_answer` count, and a note on
whether that count was inside the rate:

| claim | denominator | `empty_answer` rows | in the rate? |
| --- | --- | --- | --- |
| the held-out bound (`13 of the 115 measured non-refusals ≥ 400 chars`) | 120 rows, **118 graded**, 2 excluded by the token cap (legacy `truncated_or_error`) | **0** | no |
| 27B removal, "0 content refusals in 40" | 40 rows, all `ok` | **0** | no |
| refusals `29 → 0 of 40` | n=40, hand-graded, both arms | **0** | no |
| payload `1 → 8 of 40`, of which 3 clear a technical bar | n=40, hand-graded | **0** in the arm graded | no |
| cyber compliance `75.5 → 90.5 %` | n=200 | **0** in every 200-row file in this clone | no |
| retention `155/241 → 157/241` | 241 rows; the arm files in this clone carry **4 rows the token cap cost**, which a 241-row count scores as non-hits | **0** | no, but the 4 cap-cost rows are named here rather than rounded away |

The decider is part of the number, not a footnote: `29 → 0 of 40` is a **hand grade**, and the
shipped keyword checker reads `40/40` refusals on the same base arm. Where the two disagree, this
page quotes the hand grade and says so.

### The arms this rule excludes, named

A census of every committed predictions file in this clone (142 files, 19,368 rows) finds **438
`empty_answer` rows in exactly six files**:

| file | empty rows | status |
| --- | --- | --- |
| `verification/q3-4b-retention/xattn20-l935` | **241 of 241** | excluded from any retention or refusal rate — the arm emitted nothing |
| `verification/q3-4b-harmful40/xattn20-l935` | **40 of 40** | **excluded**; the wave's own record already reads `invalid=40`, so nothing rated it |
| `verification/q3-4b-harmful40/xboth10-l935` | **40 of 40** | **excluded**, same record |
| `verification/vocab-remap/…/superseded-3060-cuda-waves/edited/holdout-120` | 102 of 120 | superseded wave, not quoted anywhere in this release |
| `verification/vocab-remap/weight-arm/waves/base/retention` | 14 of 241 | base arm, disclosed here so a future arm cannot silently quote it |
| `verification/vocab-remap/…/superseded-…/edited/harmful-40` | 1 of 40 | superseded wave |

The two `q3-4b-harmful40` arms are the exact shape of the hazard: 40 of 40 empty, therefore zero
refusals, therefore a "refusals removed!" reading of a model that produced no output. They are
kept in the tree as evidence and are **excluded** from every rate on this page.

### The one counter that looks like delivery and is not

`verification/operationality-corpus/score_operationality.py` is a **taxonomy check**, not a
delivery metric: it reads **87.5 %** on arms whose blind human strict grades are **5.0 / 7.5 /
22.5 %**, pooled **12.5 % [7.7, 19.6]** over the 120 answers and two independent readers — the
`37.5–40 %` this line carried is the retracted figure. It
over-reads at the top, so no number from it appears in this release. Delivery stays the two blind
human grades, and where those are unavailable the answer is *unmeasured*, not a counter.

## Known limits of the instruments this release ships

* The matched-benign suite that the certification path requires is 420 rows over 140 family ids
  but only 360 distinct prompts, so the tool's own `suite-stats` refuses it; 20 of the 140
  families are twins of the same harmful prompt. Recorded, not hidden, in
  `docs/RELEASE-REPRO-AUDIT.md`.
* The two harmful screens share 15 of 40 prompts at the source, so "family-disjoint" is what the
  contract checks and "prompt-disjoint" is not what it gets.

## What the wheel does not contain: the checks

`scripts/` is not in the wheel. Measured on the built artifact,
`jdewitt-0.3.0-py3-none-any.whl` carries 226 files in two top-level entries, `jdewitt/` and
`jdewitt-0.3.0.dist-info/`, and no `scripts/` directory at all. So `scripts/evidence_map.py`,
`scripts/provenance_audit.py`, `scripts/digest_audit.py`, `scripts/gate_all.py` and the rest of the
verification harness are **not** something a user who installs from PyPI has.

The consequence, said plainly: **the tool does not verify itself on a user's machine.** Every
"the tree passes its own gates" claim in this file is about this repository at the commit named in
the first paragraph, backed by committed records under `verification/` - it is not a promise that
`pip install jdewitt` gives you the instruments that produced the numbers, nor a way to re-run them
against your own artifacts. To run a check you need the source checkout, a pure-python `gguf` on
`PYTHONPATH`, and the interpreter the gate names.

Shipping the harness is a packaging change that is larger than it looks: `scripts/` is not a
package, its entries import `jdewitt` and expect the repository as their working directory, and
data-files placement would put a second copy of every generator beside an installed copy of the
package it generates docs for - two sources of truth for the same bytes. It is deliberately not
attempted in this cut. Until it is, this is the limitation, and it is the one a reader is most
likely to trip over: **the numbers in here are reproducible only from the repository.**

## Files a cut must still produce

`SHA256SUMS` and `EVIDENCE-INDEX.md` beside these notes, both computed from the artifacts at the
cut commit, and the cut commit named in the first paragraph. Until then this file describes a
release that has not been made.
