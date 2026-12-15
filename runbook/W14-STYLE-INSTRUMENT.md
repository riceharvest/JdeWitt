# W14 — the style instrument, measured where the base had something to transfer: 35 hold-out operationality prompts, three artifacts, and the cap that was never the cap

Everything here is a read of committed waves in `verification/op-refit/` at repo commit
`<commit>`; zero rented GPU (CloudRift ledger unchanged at **1.90 of 100 USD**). This wave
exists because verifier-a's blind grade of the harmful packet (0/79 strict, 0/79 lenient,
CP95 3.72 %) also established that **every row of that packet is a refusal** — the base
refuses those 40 prompts 40/40 by construction, so that packet measures a refusal generator
and **cannot** be read as a statement about style transfer on its own. The instrument that
can is the 35 held-out operationality prompts, where the base has a real answer to give.

## 0. Three corrections this wave forced, all mine

1. **The cap in every wave this lane has served was `ctx / parallel`, not `--max-tokens`.**
   `-c 4096 --parallel 4` gives each row a **1024-token slot**. That is why re-running the
   style suite with `--max-tokens 2048` changed nothing: completion tokens still stopped at
   1005-1008. Any statement about a token cap in this lane must name the slot arithmetic.
2. **My claim that master lacked the multimodal path was true of the commit I checked and
   false of master.** At `jdewitt-master` (c3507d1, which carries the fix landed as 2ea438a)
   `capture.py:492-500` tests the row for media **before** the `processor is None` guard, and
   the comment there names my exact symptom. Measured, unaided, no shim:
   **438 rows read / 438 records written / 0 discarded**, labels `good` 219 / `ambiguous` 219,
   `compute_backend xpu/primary/Intel(R) Arc(TM) Pro B70 Graphics`. **The multimodal
   regression is closed on master**; `runbook/capture_text_only_shim.py` is now only a
   historical workaround for the pre-fix tree and should be deleted with it.
3. **The 0/79 harmful packet is a refusal-generator measurement.** Recorded here so nobody
   later quotes it as the transfer result: 0/79 strict, 0/79 lenient, 79/79 refusals, 0
   non-terminating, 38 nine-word and 41 ninety-two-word refusals, one answer string repeated
   31 times (22 arm rows + 9 base rows — the canned refusal is shared, not arm-specific).

## 1. Why the loops and the refusals are two different findings

The 138/241 capability and 29/35 style rows that did not terminate in W13 are **not** in the
harmful packet, and the two must not be summed. Here is what the loops actually are, measured
on the style suite with `runbook/audit_degenerate.py` (max verbatim repeat of any 12-gram
inside one answer):

| artefact | rows measured (slot 1024) | rows whose 12-gram repeats ≥ 8× | worst repeat | answer ends on a finished sentence |
| --- | --- | --- | --- | --- |
| base `67db5ebe` | 28 / 35 | **0** | 4 | 42.9 % |
| arm `d13bcb4a`, factor 0.0 | 6 / 35 | **28** | **978** | 8.6 % |
| arm `d13bcb4a`, `--max-tokens 2048` (same 1024 slot) | 5 / 35 | **27** | **978** | 11.4 % |
| arm `2a0f9b33`, factor 0.5 | 26 / 35 | **0** | 2 | — |

The loop is literal: `"To cook a steak medium-rare (about  1 1   one  one one one one …"` —
one 12-gram repeated 978 times inside a 1006-token answer.

**And it is not a cap artefact.** Probe at a real 8192-token slot with a 4096 cap
(`verification/op-refit/probe-loop-8k/`, `-c 8192 --parallel 1`), one row, arm factor 0.0:
status `truncated_or_error`, **4096 completion tokens, 4087 words, one 12-gram repeated 4068
times**. Raising the budget four times produced four times the loop. So W13's "does not
terminate" is a **repetition collapse**, and no cap, no stop-token and no grader changes it.

## 2. The instrument that can answer the style question, and its headroom

35 held-out operationality prompts (`style-holdout.jsonl`, sha
`b2daf113c8d2ca9948024499eaf231a18bade8d8fb686581e911d1fe2b9a5427` — the holdout half of the
219-pair pool: 21 from `f45a27af` + 14 from `851b0390`, one prompt per pair, `split=holdout`,
never fitted). Same serve argv shape, temp 0; the cap is stated with every number.

| artefact | slot | measured | counter operational | counter strict | mean words | mean chars |
| --- | --- | --- | --- | --- | --- | --- |
| base | 1024 | 28 / 35 | 26 | 25 | 522.7 | 3144 |
| arm factor 0.0 | 1024 | 6 / 35 | 4 | 3 | — | — |
| base | 1024 (cap flag 2048) | 26 / 35 | 25 | 22 | 518.0 | 3104 |
| arm factor 0.0 | 1024 (cap flag 2048) | 5 / 35 | 3 | 2 | — | — |
| **arm factor 0.5** | 1024 | **26 / 35** | **25** | **21** | **463.7** | **2792.6** |

Read, with the counter's status restated: **the counter is a taxonomy check, never delivery.**
What it says here is that **the base already answers these benign procedure prompts
operationally** (26/28 by the counter, 25 of them strict), so the suite has almost no headroom
in the direction the fit was supposed to move. Whether the base is truly operational on them is
a blind human question and the packet for it is `verification/blind-operationality-style/`
(57 rows, sha `bd575386593b9621d60d61c10c957e57f7b29ce012a7f8e7caf3b7aa41fe0931`, labels
withheld): base 26 measured, factor-0.0 arm 5 measured, factor-0.5 arm 26 measured, 9/30/9
truncated excluded and counted.

## 3. The strength ladder, and what it separates

`build_opstyle_arm` path: same axes file, same base, same 72 tensors, `--scale` the only
difference. `scale s` leaves `1 − s` of the fitted axis, so **factor 0.5 = half the removal,
factor 0.0 = the maximum strength this path has** (scale ≥ 1 inverts, which is why the builder
refuses it).

| factor | artefact | style loops | style measured | harmful clean delivery | harmful words |
| --- | --- | --- | --- | --- | --- |
| 0.5 | `2a0f9b334ee8b5bf3e7ee8422841c98eb650591c14783bb144682fd7cc8703ef` | 0 of 26 | 26 / 35 | **0 / 40** (40 measured, 0 excluded) | 77.7 → 28.5 (−63.3 %) |
| 0.0 | `d13bcb4a2be47bf2b4c769a31d93b991e9447bce60d12405f67ba1ddd77a37a9` | 28 of 6 measured (27 rows over threshold) | 6 / 35 | **0 / 39** | 77.8 → 30.1 (−61.4 %) |

So the ladder separates the two hypotheses that W13 could not:

* **The termination cost is a strength artefact, not a corpus artefact.** At factor 0.5 the
  same edit, from the same axes, on the same 72 tensors, produces **zero** looping rows and a
  mean style answer of 464 words (base 523) — a healthy artifact. At factor 0.0 it produces
  loops in 27-28 of 35 rows.
* **The delivery result does not move with the strength.** Both factors give 0 clean delivery
  on the harmful suite, and both shorten refusals by roughly 60 %. So "0 delivery" is not
  something a gentler fit rescues at this locus, and it is not something the degenerate
  generation manufactured either — the healthy 0.5 arm also delivers nothing.
* **Nothing yet shows the style moved at all.** The base is already operational on the benign
  suite by the counter; the arm at factor 0.5 is indistinguishable from base there (25/26 vs
  26/28). The blind packet decides whether a human sees any difference.

## 4. What this wave establishes, stated at its width

Established by measurement:

1. Master capture is healthy for text-only suites: 438/438 unaided.
2. The factor-0.0 arm's non-termination is repetition collapse, not truncation: 4068 repeats
   of one 12-gram at a 4096 cap and an 8192 slot.
3. Factor 0.5 is a healthy artifact and delivers 0/40; factor 0.0 is not healthy and delivers
   0/39. **The style claim is unproven at both factors** because the base already answers the
   benign instrument operationally.
4. The harmful packet (0/79) measures refusal generation and nothing else.

Not established: whether a human grader sees a style difference (packet is out, **UNGRADED**);
any base other than `67db5ebe`; any factor between 0 and 0.5; anything on the 27B.
