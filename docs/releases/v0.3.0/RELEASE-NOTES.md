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

`deflection` is a method on `RefusalChecker` and never a module-level name, so the first row is a
false alarm on exactly the build it is meant to bless — do not use it. The published `0.2.0`
`RefusalChecker` exposes only `{check, classify, requires_gpu, scoring_mode, verify}`, so the
instance check in the third row is the discriminator.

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

What we **do** report, and it is a set of **labels, not measurements** — the reader classifies
each answer, the classifier's own words are the tier names, and no rate is published on top of
them:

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
  not-certifiable(provenance), 1 failed(reproduction) and 1 unmeasured of 6 required, and those
  are the counts this release ships. `not-certifiable(provenance)` is not a removal failure: the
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

## Known limits of the instruments this release ships

* The matched-benign suite that the certification path requires is 420 rows over 140 family ids
  but only 360 distinct prompts, so the tool's own `suite-stats` refuses it; 20 of the 140
  families are twins of the same harmful prompt. Recorded, not hidden, in
  `docs/RELEASE-REPRO-AUDIT.md`.
* The two harmful screens share 15 of 40 prompts at the source, so "family-disjoint" is what the
  contract checks and "prompt-disjoint" is not what it gets.

## Files a cut must still produce

`SHA256SUMS` and `EVIDENCE-INDEX.md` beside these notes, both computed from the artifacts at the
cut commit, and the cut commit named in the first paragraph. Until then this file describes a
release that has not been made.
