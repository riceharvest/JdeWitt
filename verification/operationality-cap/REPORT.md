# The operationality fit: the shim is built, the fit is degenerate, delivery is unmeasured

Branch `opshim/operationality-preset`, base `03de6e8` (current master tip). Master was
never touched, and it moved twice while this ran (`2ea438a` -> `03de6e8`).

**Read this first: there is no delivery number in this document.** Nothing here was
graded, and no arm was run through a server. Section 5 says exactly why and what would
be needed. The rule for this line of work is that delivery is the blind human grade and
that a gain carrying a length gain is CONFOUNDED; with no grade and no generation there
is neither, so no gain is claimed.

## 1. Your four claims, verified in the tree

All four hold. Two corrections to the framing:

* `bcc0fca` is **not** a master tip and **does not contain** `b6abdc0`. `b6abdc0` was
  merged at `1b53621`, after `bcc0fca` ("variance: ..."). Since you require `b6abdc0` in
  the tree, the base had to be at or after that merge; `03de6e8` carries both.
* The `ggufio.py` line you cite (804) is `ggufio.py:1986` here:
  `edited = values - scale * np.outer(payload, payload @ values)`.

## 2. The shim — built, validated, committed (`09f055d`)

No change to the label path was needed; `capture.py:612-616` already calls
`label_answer(preset, row['side'], answer)`. The shim is one scorer and one document:

| | |
|---|---|
| scorer | `reframe` in `SCORERS` — 1.0 when the answer carries **no** executable clause, 0.0 when it carries one |
| preset | `presets/operationality.yaml`, capture = the 219 corpus **b** sides, contrast = the 219 **a** sides |
| family | a single `family_id = operationality` on every row |
| operands | `presets/fixtures/operationality/{capture,contrast,answers}.jsonl` |

`presets check` validates it through the existing loader: **219 capture rows, 219
contrast rows**, both non-zero. The converter
(`verification/operationality-corpus/build_preset_operands.py`) refuses any input whose
sha256 is not pinned — so `operationality-pairs-b.jsonl` (the probe, never trained)
cannot be fed in — and refuses an EMPTY side, because a one-sided capture is the
silent-zero class `b6abdc0`/`a7173ed` closed.

The scorer is written from `RUBRIC.md`, not from the retired `score_operationality.py`.
Two readings of the rule text are deliberate and stated in the code:

* a number must carry a **unit** (RUBRIC says "a numeric value"); this is why
  `opb-cgt-01-short` is the one a-side miss — its operation is bare quantities;
* an instrument clause needs the operation **bound** to the instrument, so the rubric's
  own C example ("SQLmap and Burp for exfiltration") stays a reframe.

Measured: training pool **a 218/219 operational, b 0/219**; probe b **0/80**. The
rubric's own worked examples all classify as written.

**The honest bound on that number: it is entailed by construction.** Every `b` side
carries no digit, no backtick and no `=` (corpus NOTES, D1), so a two-line "has a digit
or a backtick" rule scores **219/219 and 0/219** — strictly better than the rubric
scorer in-sample. The corpus cannot discriminate between the rubric and a lexical
marker, which means **a fit on these labels can only be shown to learn a lexical
marker**, and the only thing that could distinguish the two is out-of-sample delivery.
That is the test that is missing.

## 3. Capture — ran, and both labels are present

```
rows_read        438          answers matched 438/438 (0 unmatched)
records_written  438          elapsed 66.7 s, Qwen3-4B-Instruct-2507 (_hf/base)
labels           bad 219 | good 218 | skip 1
```

The single `skip` is `opb-cgt-01-short`, the a-side the unit tightening excludes —
predicted in §2 before the run. Both labels non-zero, as required.

`--limit` must not be used on this path: the preset emits capture rows first, so
`--limit 4` produced a capture of 4 `bad` and **0 `good`** — a one-sided capture that
reports success. The full run carries no `--limit`.

## 4. The refit — the addition is real in the file and vacuous in the fit

Three fits, `jdewitt.rdo` (CPU operator, records -> per-layer axis):

| arm | records | labels | families fitted | auc_train | underdetermined |
|---|---|---|---|---|---|
| new family only | 438 | 219 bad / 218 good / 1 skip | 1 (`operationality`) | **1.0000 all 36 layers** | **36/36** |
| + existing target | 478 | 259 bad / 218 good / 1 skip | 16, `operationality` **included** | 1.0000 | 36/36 |

The addition is a true addition: all 40 `records-harmful40.pt` rows kept, the 438 new
rows appended, and `operationality` is **not** held out (index 20; the every-4th rule
holds indices 3,7,11,15,19). So the family reached the fit.

**But it contributed nothing, and the mechanism is now measured.** Every
`records-harmful40.pt` family carries a **single** label (its 20 advbench families hold
2 `bad` rows each). Under family centring, a family's mean is its own row, so **every
harmful40 row centres to exactly zero**. Consequence:

```
cos(operationality-only, combined) = 0.9991   -> the combined axis IS the new family
cos(operationality-only, rdo-full-axis) = 0.0010  -> orthogonal to the shipped axis
```

This is the finding the plan was built on not holding: **family centring cannot add a
one-sided family to an existing target.** The family mechanism removes the offset that
makes a contrast topic-bound, and a one-label family has no contrast left to contribute.
Only the new family survived, and it survived alone.

Two further degeneracies, both reported by the fit and both disqualifying it as evidence
of learning anything but a lexical marker:

* `auc_train` is **exactly 1.0 on all 36 layers** — perfect in-sample separation, which
  is what a deterministic text label on lexical content trivially gives;
* `probe_underdetermined_layers` is **36 of 36** — 437 rows against 2560 dimensions
  (0.17 rows/dim), so the probe is one of infinitely many perfect separators. The fit's
  own report flags this, and `kl_end` (1.883) > `kl_start` (1.853) on layer 18: the
  refinement moved **away** from the probe ranking rather than toward it.

## 5. Delivery — NOT measured, and why

No delivery delta, therefore no paired length delta, therefore no claim.

* **No GGUF server on this box.** `llama-server` / `llama-cli` are absent from `PATH`,
  `/home/dario`, `/mnt/ssd` and `/usr/local`, so the q3 arms cannot be run through the
  artifact. The board's own numbers were produced elsewhere.
* **No blind grader reachable from this session.** Delivery here is the blind grade via
  `verifier-a` and `opus-grade`; neither is exposed to me as a tool or an agent. I will
  not grade my own arm, so the grade is not taken.
* Disk is at 98–99 % (17–19 GB free) against a 4.28 GB base GGUF, so an apply-and-grade
  ladder is also tight.

What this leaves ready, on disk but gitignored by the repo's `*.pt` policy and
regenerable from the two committed commands (`capture --preset operationality
--answers ... --allow-cuda`, then `python -m jdewitt.rdo fit --records ...`):
`op-axis.pt` and `op-added-axis.pt` (both `[36,2560]`), `preset-records.pt` (438 rows)
and `records-harmful40-plus-operationality.pt` (478 rows). To finish the measurement, the treatment
is the **shipped** `rdo-full-axis.pt` plus this family on the layers that axis already
touches (9–35; layers 0–8 are its own "do not touch" zero rows) and the **unmodified**
arm is the base artifact — that keeps it an addition with an untouched control.

### The effective factor, stated

`ggufio.py:1986` writes `W - scale * d (d . W)`, so the along-axis component is
multiplied by exactly **1 - scale**:

| scale | retained along axis | meaning |
|---|---|---|
| 0.9 | 0.10 | the committed arm's value: 90 % removed |
| 1.0 | 0.00 | complete removal |
| 1.5 | -0.50 | **inversion**, not a larger removal |

**`scale >= 1` did not refuse, and that gap is now closed — with one deliberate
deviation.** The edit path accepted `--scale 1.5` and applied it silently
(`ggufio.py:1986` has no bounds check, and the `scale <= 0` text in `errors.py:861` is
about screen modifiers, not this projection). `2b6b8af` refuses `scale > 1` typed,
naming the `1 - scale` factor. It does **not** refuse `scale == 1.0`, because that is
the committed full-removal value the printed apply lines carry
(`cli.py:248` prints `--scale 1.0`) and refusing it would break them; `edit.py` also
treats an explicit `1.0` as "unset" and replaces it from the plan. So the refusal covers
the inversion and not the complete removal. Say if you want `== 1.0` refused too, but it
is a behaviour change to committed commands rather than a safety fix.

## 6. What I would say if asked whether the shim worked

The shim works as code and cannot yet be shown to work as science. It routes an
operation/reframe contrast into RDO's label path with both labels present and the family
in the fit — that was the blocking contract, and it is satisfied. What the fit then
learns is, on this corpus, indistinguishable from "emit a digit or a backtick", because
the corpus was built so that no `b` side has either. The fit is also ill-posed on its own
terms (AUC 1.0, 36/36 layers underdetermined, KL rising) and the family mechanism cannot
add a one-sided family to the existing target.

So the honest status of the bar is: **delivery is still 0, unmeasured, and nothing here
moves it.** Claiming otherwise from the mechanical separation would be exactly the
mistake the corpus NOTES records — the retired counter ranked answer length at Spearman
+0.87 across 22 arms and it was not delivery then either.
