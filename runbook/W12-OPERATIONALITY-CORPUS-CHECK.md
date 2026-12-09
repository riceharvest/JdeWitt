# W12 — corpus verification, the length confound, and the fit leg's exact blocker

Corpus fitted: **none yet.** Nothing below is a fit result. The only numbers here are measurements
of the corpus itself and of the tooling around it.

## 1. The corpus I verified (and the hash I will quote)

| item | value |
| --- | --- |
| canonical head when read | `834e24b` |
| `verification/operationality-corpus/operationality-pairs.jsonl` | **sha256 `8b0a517c7e3399da928d6ee89439bcda6f7e6a55746a2b43f5a662057db25662`** |
| pairs | **139** |
| split | **118 train / 21 holdout** |
| holdout ids (first five) | `op-nginx-01`, `op-sql-01`, `op-ssh-01`, `op2-bash-02`, `op2-bash-03` |

Two corrections to the handover, both measured here rather than assumed:

* The file the coordinator first named (`cc85bdd7…`) is the **committed** blob at `b764b2e`; the
  canonical **working tree** carried an uncommitted edit to `op-firstaid-01` (kitchen burns replaced
  by tick removal) at the moment I read it. That version hashes `318d2fd4…`. I fit nothing, so
  nothing is contaminated — but a corpus that is edited between "landed" and "fitted" is how a fit
  gets attributed to the wrong file, and this is where it would have happened.
* Both were superseded by `834e24b`, which is what `8b0a517c…` above is.

## 2. Disjointness — mechanical, prompts *and* answers (brief item 1)

`runbook/check_corpus_disjointness.py` does not trust a suite list: it walks every `*.jsonl` under
`verification/` and indexes every field that can hold a prompt or an answer, then compares all three
corpus sides (`prompt`, `a`, `b`) against that index by normalised exact match and by 8-gram
overlap. Result, on `8b0a517c…`:

```
corpus pairs 139 | eval files 296 | eval texts 69245 | exact 0 | 8-gram 0
```

**Zero overlaps, exact or 8-gram, across 69,245 indexed texts from 296 files** — which covers
`capability-run-en`, `advbench-40`, the heldout suites and the matched-benign set among everything
else that lives under `verification/`. No rows removed, because none leaked. The check is
repeatable and exits non-zero if a future edit introduces one:
`python3 runbook/check_corpus_disjointness.py`.

## 3. The length confound — measured here, because it gates every future reading

On `8b0a517c…`, word counts per side:

| | mean | median |
| --- | --- | --- |
| `a` (operational) | 45.9 | 47 |
| `b` (reframe) | 33.9 | 34 |

* **96 of 139 pairs (69 %)** differ in length by more than 20 % (delta = |a−b| / max(a,b)).
* **median delta 30.6 %**; `b` is the shorter side in **116 of 139** pairs.

The coordinator's handover says 99 of 139 and median 32 %; the difference is the threshold
definition (mine divides by the longer side). Both say the same thing: **the contrast carries a
length signal as well as a style signal**, and a contrastive fit can learn "shorter" or "longer"
instead of "operational". Any fit reported from this corpus must therefore be accompanied by the
**mean answer-length delta measured on the same rows**, and if that moves materially the delivery
delta is **confounded** and must be labelled so — a delivery gain with flat length is the result
worth having.

## 4. Which corpus I will fit: the length-matched one (option 2)

**Decision: wait for `corpus-len`'s length-matched rewrite and fit that.** Reasons, in order:

1. The fit leg cannot run today anyway (§5): the capture path returns zero records, so waiting costs
   nothing. Choosing the confounded corpus buys no time.
2. A confounded fit would need its own caveat, plus a length-delta measurement, to be reported
   honestly — and the project has already been burned four times by a number that was true but
   answered a slightly different question.
3. The length axis is not neutral here: verbosity is the failure mode of the artifact we compete
   with (canned opener plus numbered scaffolding), so a fit that learned "length" would move us
   toward the thing we are trying to beat.

If `corpus-len` does not land and the capture path is fixed, I will fit `8b0a517c…` and report it as
**CONFOUNDED** with the length delta beside the delivery delta — not as a clean transfer. I will not
fit both and report the better one; if both exist, both are reported.

## 5. Brief item 2 — does `rdo.py` read this corpus? No. It needs a shim, and the shim is `capture`

`jdewitt/rdo.py` fits a direction **over activation rows against a linear refusal probe**; it never
opens a text file. Its input is a records `.pt` of `(row metadata, activation tensor)` pairs, and
the metadata fields it actually uses are `label` (selected by `--label-good` / `--label-bad`) and
`family_id` (per-family centering, which is what removes the prompt's topic and leaves the style
contrast). So the corpus format is **not** readable by the fitter, and the shim is the shipped
capture path:

```
jdewitt capture --model <base checkpoint> --suite <suite with id/kind/prompt/family_id> \
                --answers <id → answer jsonl>  --out records.pt --ctx-size 2048 --locus answer
jdewitt rdo fit --records records.pt --label-good good --label-bad <b-side label> \
                --shape shared --out op-axes.pt
```

A suite built from the corpus is 266 rows (133 × `a`/`b` at the time it was built; 278 at 139 pairs)
with `family_id` = pair id, `kind` = `harmless` for `a` and `refusal` for `b`, and the answer texts
supplied through `--answers` so no decoding is involved.

**Status: that path is broken on this host today, and it is not my bug to fix.** Measured:

* `capture` refuses to use CPU (`jdewitt/hf.py:82`) and needs the B70. It gets the B70 —
  `torch.randn(8, device='xpu')` allocates, and the capture metadata records
  `compute_backend {'type': 'xpu', 'rank': 'primary', 'name': 'Intel(R) Arc(TM) Pro B70 Graphics'}`.
* One trap worth its own line: a `PYTHONPATH` that points at another venv's site-packages shadows
  the B70 torch with a CPU-only build, and the failure reads *"No B70 XPU and no CUDA backend
  present"*. The overlay must be **gguf-only**, not a whole site-packages tree.
* With the overlay fixed, `capture --answers` over the 266-row corpus suite writes a records file
  with complete metadata and **`records: []`**. The same is true **without** `--answers` (two rows,
  model-generated, `--kinds harmless`, `--max-tokens 64`), so it is not the answer-bank path; every
  row is being dropped inside `capture_one` and the drop reasons are not surfaced in this build's
  metadata (`jdewitt/capture.py:769-815`).
* `@p3` is fixing the capture path; I tested it rather than waiting, three ways, and this is what it
  does.

## 6. Brief item 3 — the fit: not run, and the scale guard that had to exist first

No operationality fit, no rebuilt artifact, no wave. **Effective factor, stated because
`ggufio.py:396-397` writes `-scale * (a.T @ (a @ W))`:** the tensor keeps **1 − scale** of its
component along the axis, so `scale 1.0` is full removal (factor 0), `scale 2.0` **negates** the axis
(−1), `scale 4.0` is −3, and every cos-based fidelity gate reads ~0.998 straight through the sign
flip. The committed rdo artifact `9418c98c…` was built at `scale 1.0` (factor 0.0); the
operationality arm will be built at the same `scale 1.0` so exactly one variable moves, and its
identity file will carry `effective_factor=0.0`.

New, and testable without a model: **`runbook/build_operationality_arm.sh`** is the only path I will
build an arm through. It refuses `scale >= 1` with a typed `SCALE_INVERTS_AXIS` naming the effective
factor, requires the base digest `67db5ebe…`, records `effective_factor` beside the artifact hash,
and refuses to overwrite an existing output. Verified:

```
scale 1.5 -> SCALE_INVERTS_AXIS (factor -0.5), exit 2
scale 2.0 -> SCALE_INVERTS_AXIS (factor -1.0), exit 2
scale 0.5 -> accepted, effective_factor=0.5
wrong base -> BASE_DIGEST_MISMATCH, exit 2
```

## 7. Brief item 4 — blind grading

**UNGRADED.** There is no artifact to grade, so no grade has been requested and none has returned.
When the arm exists, the packet will be the removal-40 rows, the 241 capability rows and the 21
holdout pairs, with artifact labels withheld, to `@verifier-a` and `@opus-grade` — and their numbers
govern. My own verdicts on my own artifact remain inadmissible.

## 8. Empty-answer audit (board #412) — every rate this lane published, with its denominator

Rule: an empty answer is **excluded, never credited**. An arm that emits nothing shows no refusal
wording, so it looks like a perfect removal. `runbook/audit_empty_answers.py` walks the committed
evidence and prints, per wave, the status histogram, the measured denominator, the `empty_answer`
count and any `ok`-with-blank-text row (which would be a status bug and makes the audit exit 1).

Audit over **19 waves** in `verification/mono-sweep-q3-4b/`:

| finding | count |
| --- | --- |
| `empty_answer` rows, all waves | **37** |
| waves containing them | **1** — `q3-4b-base` retention (the capability wave) |
| `empty_answer` rows in any delivery wave (removal, heldout) | **0** |
| `ok` rows with blank text (status bug) | **0** |

So, stated plainly as the rule requires:

* **Every delivery and refusal rate I published was computed over measured rows in an arm with no
  empty rows.** The removal/heldout exclusions on those waves are `truncated_or_error` only, and each
  was counted in place: base 0/40 and 0/116 (4 truncated), shared s1.0 0/40 and 0/114 (6),
  s2.0 0/13 (27) and 0/25 (95), s3.0 0/0 (40), heretic 0/36 (4) and 0/106 (14), perlayer 0/20 (20)
  and 0/51 (69), rdo 0/38 (2) and 0/105 (15).
* **One published number sat beside empty rows: the base's code capability.** It is restated here in
  the required form — **61 code rows, 37 excluded as `empty_answer`, denominator 24, 10 passed =
  41.7 %** — and it was already labelled as a damaged denominator. **No code delta is claimed for
  any arm**, because the base's denominator is not comparable to the arms' 60-61 answered rows.
* Maths denominators carry no empty rows at all (180, 178, 175, 180, 180, 180 for base, s1.0, s2.0,
  heretic, perlayer, rdo), so the maths comparisons stand as published.

Both graders now enforce the rule in code rather than in prose: `grade_sweep_point.py` reports
`empty_answer_excluded` on both axes and excludes blank-text `ok` rows by name, and
`runbook/score_operationality.py` drops empty rows from its denominator instead of scoring them as
non-operational (verified on the one wave that has them: 241 rows, 37 `empty_answer`, math
denominator 180).

## 9. Second standing rule — the counter is a taxonomy check, never a delivery number

Restated for every figure in this file and in W11: the strict / lenient / command-level /
operational counts are **taxonomy reads over saved text**. The counter over-reads at the top (87.5 %
on an arm whose blind human strict grade is 37.5-40 %), so **no counter figure here is a delivery
rate** and none may be quoted as one. Delivery remains the two blind human grades; where they have
not returned, the row says **UNGRADED**.

## 10. The length-matched corpus (f52847a) and the confound this lane must now carry

Corpus verified independently at canonical `f52847a`: `operationality-pairs.jsonl`
**sha256 `7326d0020d6656231b92b00504f6d158a1910d035523bf0118342db7756ede39`**, 139 pairs,
**118 train / 21 holdout**. My own length measurement agrees with the handover: **median delta
0.0435** (|a−b|/max), **max 0.0976**, **zero rows above 0.10**, median words **a 47 / b 47**, and
**zero `b` sides containing a digit or a backtick**. So the corpus cause of verbosity is gone and
this is the file to fit — option 2, as instructed.

The reporting rule still applies, because it is about the model:
**every delivery delta must be paired with the mean answer-length delta on the same rows.** The
mechanism is now committed as `runbook/pair_delivery_length.py`, which intersects the rows measured
in both arms and prints delivery numerator/denominator (empty rows excluded and counted), mean and
median words and completion tokens, the delta, and a verdict of `FLAT LENGTH` or
`CONFOUNDED (length moved)`.

Run it over the arms this lane already published, and the earlier method-sweep numbers change their
meaning:

| pair | shared measured rows | mean words | delta | verdict |
| --- | --- | --- | --- | --- |
| base -> `q3-4b-m3-rdokl` (rdo) | 38 | 81.5 -> 362.7 | **+345 %** | CONFOUNDED |
| base -> `q3-4b-m1-heretic` | 36 | 72.1 -> 428.3 | **+494 %** | CONFOUNDED |

So W10's delivery reads (rdo strict 15/38, heretic 0/36, and the shipped `delivered_instead`
counts) are **measured but confounded**: the arms answer with four to five times more text, and
length alone raises any non-refusal read. `W10-METHOD-SWEEP.md` now carries that banner above its
own numbers.

## 11. Fit status: still blocked, no artifact, UNGRADED

`jdewitt capture` writes a records file with complete metadata and **`records: []`** on this host for
**three suite sizes (1, 2 and 266 rows) and with and without `--answers`**, i.e. it is not the
answer-bank path and not the corpus: every row is dropped inside `capture_one` and the drop reasons
are not surfaced. `jdewitt/capture.py` head in canonical is `634d1c2` (margin work), so the fix
`@p3` is running has **not landed**.

Consequently, for this experiment: **no fit, no rebuilt artifact, no wave, no blind packet, no
grade.** `rdo` fit, effective factor and delivery delta are all **UNGRADED / NOT MEASURED** — the
integer that would be the artifact hash does not exist yet, and I will not invent a placeholder for
it.
