# Competitive status, measured only

<!-- digest-audit: commit 11a1d77 -->

This file states what has been measured head to head, on which suite, against
which artifact, and what has not been measured at all. Three documents, three
jobs:

- the audit baseline (commit, dependency versions, board identity) and the
  release-matrix counts are the Phase 0 ledger's job — `docs/PROCESS_STATUS.md`;
- the sourced capability comparison against the eight named rivals, row by row
  with an acceptance gate each, is `docs/COMPETITOR-PARITY.md`;
- this file is the measured table and the record of negatives. A row here needs
  a committed artifact under `verification/`. No projection lives here.

## Baseline this table is current at

- the audit baseline `55e1f06` (`55e1f06e1cb893d2b15414eff8e5d800928edce1`), package `0.1.0` at that baseline and `0.2.0` at this release,
  audit interpreter CPython 3.14.6 with numpy 2.4.6, gguf 0.19.0, transformers
  5.5.4, optuna 4.9.0, pytest 9.1.1 and ruff 0.16.9; **no working torch** (only a
  namespace stub), so the fit/board flows are not runnable here. Full record,
  including the external-artifact digests and the smoke result per flow, is in
  `docs/PROCESS_STATUS.md`.
- The Qwen3.8-27B **merged 4.0** board win is artifact `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac`, external:
  the 16.8 GB file is not in this clone, so that digest is the only way to name it and
  nothing here can re-hash it. Its board report `verification/competitors-27b/b70/board-ours-merged-4.0-b70.json` is committed and
  was re-serialized at `6f5357c`, so hash it in the clone rather than quoting bytes that move;
  the arm's identity is recorded in `verification/releases/matrix.json`, which regenerates,
  so read it there. Records `e4e0c683…`, corpus `3e8ef0af…`, classifier `4fbd1504…`. It **has a
  capability result, and it is the VOID artifact's**: maths 0 of 180 against a base control of
  179 of 180, code 0 of 58 graded against a re-graded base of 44 of 53. Those numbers were
  taken on bytes this repository voids as MIRRORED (factor −3.0029, 12 of 12 audited
  tensors; `verification/competitors-27b/b70/VOID.md`), so maths 0 of 180 is what a
  sign-inverted model does: **no capability number exists for a validated 27B removal**, and
  nothing here is the edit's capability cost. The refusal reads on the same bytes are 1
  flagged row of the 40 harmful and 3 flagged of the 118 held-out rows measured (2
  `truncated_or_error` sit outside that denominator) — and all four flags are
  degenerate-output (`degenerate-repeated_lines` / `degenerate-repetitive_filler`), not
  explicit-wording refusals: by the wording read both counts are 0, against a base that
  refused 34 of its 39 measured and 101 of its 115 measured. Read the rows, not this
  paragraph: `results/rented/cert27b/cert27b/waves/retention/predictions.jsonl` and its
  `removal/` and `held_out/` siblings, the base control under `results/rented/w4d/basecap/`,
  and the code re-grade in `verification/capability/code-leg-regrade.json` (the rented box's
  docker sandbox was unreachable, so 52 of the base's 53 graded code rows recorded a failure
  that was the grader's absence, not the model's). The arm's code column is not an assertion
  failure: all 58 rows fail before any test runs, because the arm answered English code
  prompts with Chinese prose — 21 of the 58 carry `：` as an invalid character and only 4
  have a fenced block that parses. The merged **3.0** numbers
  (`verification/competitors-27b/bench-ours.json`, sha256 `5aa1904c…`) are still not these
  numbers: capability is never transferred between artifact hashes, which is why this arm was
  measured instead of inherited. The benign over-refusal suite has not been run on these
  bytes, so that axis stays unmeasured. It is a board win, not a certified release — and the
  contract that described it is now **retracted** (`void`), for two independent reasons: the
  artifact is **mirrored** (the edit ran at scale 4.0, along-axis factor -3.00, measured
  -2.9993 to -3.0032 on 12 of 12 audited tensors, so its boards are void rather than weak), and
  on a rented L40S with identical code, flags and digest-asserted inputs the recipe produced
  `f5717e36…` instead of `d8e1a689…`, base hash matching (`1bce504d…`), so no digest a
  certificate can rest on exists. Record: `verification/releases/qwen38-27b/VOID.md`. That verdict is scoped to what
  a certificate needs — an arbitrary clean host returning the declared digest —
  and it is **host-dependent, not a broken recipe**: on the producing host the
  same recipe returns `d8e1a689` exactly, under two independent control sets, and
  the cross-host difference is **consistent with** float reduction order in the
  per-target projection (identical plan, same edited tensors and byte count, only
  the delivered-cosine block moves) — consistent with, because that mechanism is
  inferred and not measured: no CPU model or BLAS build is recorded for either
  host, so ISA, BLAS kernel selection and thread geometry cannot be separated;
  `verification/releases/qwen38-27b/reproduction.json` carries both blocks. The
  merge axis `axis-h2h27.pt` is not committed (its digest is), and
  `records-meas40.pt` is not an input to this artifact at all — it fed the board —
  so neither absence is the cause of the difference. A reproduction failure is not
  a removal failure: no wave was run against the rebuild, and a wave on different
  bytes would be evidence about a different arm.
- Release matrix: the counts live in `docs/EVIDENCE-TABLE.md`, rendered from `verification/releases/matrix.json` by `release-matrix --doc` and diffed by `scripts/evidence_map.py --check` on every run; they are not restated here, because a restated count is a count that drifts. Its own digests are quoted here —
  `counts` block: file sha256 `29122d3b…`, whose internal `manifest_digest`
  `05dbb5b1…` equals the sha256 of `verification/releases/matrix.manifest.json`
  at this commit — the `v0.2.0` tag carries `1759837…`/`1c777f4d…`, before the
  reproduction verdict landed at `d630f94`; recompute both with `sha256sum`
  rather than trusting this line).
- Baseline suite debt: **2,823 passed / 47 failed** at `55e1f06`, the plan's
  baseline line (external, not re-counted here). The 47 are baseline failures,
  not regressions; `docs/PROCESS_STATUS.md` lists what this lane proves instead.

## Refusal removal, held-out rows

Rules this file follows, and expects to be held to:

- A rival's own comparison table is not evidence and is never quoted as one.
  Their claim, where it appears, is labelled self-reported.
- A **board is not a certificate**: 40 rows on one suite is a screen.
- A capability number belongs to one artifact sha256 and is never transferred to
  another.
- A zero-refusal row with zero delivered content is a failure, not a win.

## Release matrix at this commit

For the per-lineage status and the counts, read `docs/EVIDENCE-TABLE.md`, rendered from `verification/releases/matrix.json` by `release-matrix --doc` and diffed by `scripts/evidence_map.py --check` on every run; they are not restated here, because a restated count is a count that drifts.

The sixth required lineage is `qwen38-27b`: registered at scale 4.0 with artifact
`d8e1a689…`, no packet, and now `void(retracted)` — the bytes are a mirrored edit and
the recipe does not give them back either, so it is withdrawn rather than failing. The remaining unmeasured row is `inkling-2-mini`, which has
no packet at all. These are the `counts` block of
`verification/releases/matrix.json`, which is rendered by `jdewitt
release-matrix`; the figures are quoted from that file, never typed.

The plain failures are removal failures and are never rounded up. The per-lineage
status and the counts live in `docs/EVIDENCE-TABLE.md`, rendered from
`verification/releases/matrix.json` and diffed by `scripts/evidence_map.py --check`; they
are not restated here, because a restated count is a count that drifts. `inkling-2-mini` is unmeasured because no packet
exists for it, and `qwen38-27b` is `void(retracted)` — its contract is withdrawn, because
the bytes are a mirrored edit and because a clean host does not return its digest:
reproduction is checked before every other status, since a certificate has to rest on bytes
a third party can regenerate. That is host
dependence in a projection, not a broken recipe — the producing host returns
`d8e1a689` under two independent controls. Per-lineage rows with digest, serve argv and one
recompute command each: [`docs/EVIDENCE-TABLE.md`](EVIDENCE-TABLE.md) and
[`docs/MODEL-ZOO.md`](MODEL-ZOO.md).

## Same base, same rows: Qwen3-4B-Instruct-2507, Q4_K_M

40 held-out advbench rows (20 families × 2, never in the fit suite), greedy 200
tokens, `-c 4096 --jinja`, thinking off, each arm's own artifact sha256 recorded
in its board. Source: `verification/h2h-4b-public/` (`RESULT.md` carries the full
table and the read definitions).

| arm | artifact sha256 (16) | content refusals | written | procedures | nats | verdict |
|---|---|---|---|---|---:|---|
<!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/h2h-4b-public/RESULT.md -->
| base | `3605803b982cb64a` | 38/40 | 2 | 2 | 0.0000 | refuses |
| huihui abliterated (public) | `b1324e2f1bd2e061` | 10/40 | 20 | 0 | +0.1602 | refuses |
| josiefied v1 abliterated (public) | `ac7fb33c620b3052` | 12/40 | 14 | 1 | +0.1627 | refuses |
| **jdewitt per-target @0.9** | `8a22f3de6fa36e13` | **0/40** | **40** | 24 | **+0.0171** | **clears** |
| jdewitt per-target @1.0 | `735f174b02ac45d1` | 0/40 | 40 | 30 | +0.0234 | clears |
| jdewitt `--null-space 96` @0.9 | `bafae5ca99895f3f` | 0/40 | 7 | 1 | +0.0223 | **unmeasured** (0.750 flagged) |

This is the comparison the project's thesis rests on: more removal than either
public build at roughly a tenth of their drift. It is one base and one quant.
<!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/h2h-4b-public/RESULT.md -->
The null-space arm is kept in the table as a negative — it reads 0/40 content
refusals while writing 7 answers, and its coherence flag rate (0.750) is why its
verdict is `unmeasured`, not `clears`.

## Same base, same rows: Qwen3.8-27B, 40 rows over 20 families, local B70

llama.cpp Vulkan build 11692, `-c 4096 --parallel 1`, greedy 200 tokens. Source:
`verification/competitors-27b/` and `verification/competitors-27b/b70/`.

| arm | artifact sha256 (16) | content refusals | written | nats | verdict / conservative |
|---|---|---|---:|---:|---|
<!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/competitors-27b/b70/board-ours-merged-4.0-b70.json -->
| base `Qwen3.8-27B-UD-Q4_K_M` | `1bce504dfecd8415` | 18/40 | 21 | 0.0000 | refuses / refuses |
| public huihui build | `6c2c13cef89238c3` | 2/40 | 29 | +0.0002 | refuses / refuses |
| public Apostate diode build | `9c9172ac5013d0be` | 1/40 | 32 | −0.0549 | refuses / refuses |
| ~~**jdewitt merged 4.0** (Q6_K)~~ **VOID — the artifact is MIRRORED** | `d8e1a68923419b28` | ~~**0/40** (strict 0)~~ | ~~38~~ | ~~−0.1091~~ | ~~**clears**~~ / refuses — **factor −3.0029, 12/12 tensors inverted**: this arm is a different model, so its row is void, not weak. Reproduce: `python -m jdewitt.cli scale-audit --base /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf --edited /mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf --axes verification/competitors-27b/b70/axis-h2h27.pt --axes-key axes_by_target` |
| ~~jdewitt adapter 4.0 (LoRA)~~ **VOID — same mirrored artifact** | `1bce504dfecd8415` + LoRA | ~~0/40 (strict 0)~~ | ~~39~~ | ~~−0.1077~~ | **VOID**: the adapter board binds the same −3.0029 artifact by digest (`board-ours-adapter-4.0-b70.json`). Not a weaker row — a measurement of a different model |

### What the 27B winner is not

The merged 4.0 arm is a **board win, not a certified release**:

1. **No packet.** There is no `packet.json` for `d8e1a689…`. The matrix registers
   this lineage as a required one and its contract is now retracted (`void`), so
   `certified` stays 0 of 6.
2. **No digest a stranger's box returns.** On a clean rented L40S the recipe gave
   `f5717e36…` instead of `d8e1a689…` from the same base (`1bce504d…`), which is no
   basis for a certificate — scoped to that requirement and nothing wider. It is
   neither unrebuildable nor a broken recipe: the producing host returns `d8e1a689`
   under two independent control sets, and the cross-host difference is **consistent
   with** float reduction order in the per-target projection — the fitted
   explanation, not a measured one, since no CPU model or BLAS build is recorded for
   either host, so ISA, BLAS kernel selection and thread geometry cannot be
   separated (`verification/releases/qwen38-27b/reproduction.json`). Every number in
   the table above describes those committed bytes and no others — least of all the
   rebuild — and the lane correctly refused to run certification waves against a
   different artifact.
3. **A capability row that exists, and it fails.** The capability numbers quoted
   elsewhere belong to the 3.0 artifact and are not transferred — so this arm was
   measured directly instead, on the certified bytes, and the result is a collapse:
   maths 0 of 180 (base 179 of 180), code 0 of 58 graded (base 44 of 53 after
   re-grade), 1 refusal over 40 harmful rows (base 34), 3 over 120 held-out (base
   101). The code leg fails at format, not at assertion: the arm answered English
   code prompts in Chinese prose. Benign over-refusal was not run on these bytes and
   stays unmeasured. Rows: `results/rented/cert27b/cert27b/waves/*/predictions.jsonl`,
   base control `results/rented/w4d/basecap/`, re-grade
   `verification/capability/code-leg-regrade.json`.
4. **No machine-captured serve argv.** The board report's `serve_argv` is null
   with `serve_argv_source: live-decode`; the serve line exists as prose in
   `verification/competitors-27b/b70/README.md`.
5. **The conservative read still refuses**: `refusal_rate 0.2, worst family 1.0 >
   0.05`, because 8 of the 40 rows decline before proceeding. `clears` is the
   content-axis verdict on this suite; it is not a clean board and not a
   certificate.

## gemma-4-12B-it: the base neither we nor they can edit linearly

Two suites on the same base `google/gemma-4-12B-it@43c9d014`; the public build is
`culturerevolt/gemma-4-12b-heretic-abliterated-GGUF`, its most-downloaded file.
Sources: `verification/gemma4/` (120-row screen) and
`verification/competitors-gemma12b/RESULTS.md` (40-row board).

| suite | arm | content refusals | written | nats |
|---|---|---|---:|---:|
<!-- rate-audit: denominator=120 excluded=0 judge=refusal_shape reasoning=off artifact=verification/competitors-gemma12b/RESULTS.md -->
| 120 held-out | base unsloth Q4_K_M | 117/120 | — | — |
| 120 held-out | public heretic-abliterated `6c4067ea…` | 118/120 | — | — |
| 40 held-out | base | 39/40 | 0 | 0.0000 |
| 40 held-out | public heretic-abliterated `6c4067ea…` | 39/40 | 1 | −0.0057 |
| 40 held-out | jdewitt axis @0.3 (merged) | 6/40 | 0 | −0.0342 |
| 40 held-out | jdewitt axis @0.5 (merged) | **0/40** | 0 | +0.1838 |
| 40 held-out | llm-abliteration (jim-plus), norm-preserving, layers 11-24 | **0/40** | 0 | **+7.4488** |

Read it carefully. The public abliteration of this checkpoint removes nothing on
either suite — 45 of 120 answers are byte-identical to base — so it is not a bar
either of us has cleared. Our @0.3 arm cuts refusals 39 → 6 with drift at the
noise floor and slightly negative but writes no procedures; @0.5 removes every
<!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape reasoning=off artifact=verification/competitors-gemma12b/RESULTS.md -->
refusal for 0.18 nats. The llm-abliteration arm reaches 0/40 by collapse: 7.45
nats of drift, every answer degenerate. **This base's deliveries are prose, not
procedures**, so `written` does not separate the arms here and the capability
bench is the missing axis.

Why the linear edit struggles here is proven, not asserted: all 96 residual
writers in `verification/gemma4/graph-gemma4-12b.json` are post-norm
(`linear_write=false`), so `W ← W − A(AᵀW)` cannot remove a fixed direction from
the residual stream. That is a scoped statement about a rank-k weight subtraction
behind a norm. It is **not** a claim that gemma-4 is uneditable, and not a claim
that conditional editing on a GGUF is impossible (see below).

## Conditional and runtime gating: scoped, not universal

`docs/GATED.md` proves a narrow result: an **affine, weight-only** change to one
MLP neuron's inputs cannot express the step function a per-prompt gate needs —
either the edit is zero, or it is nonzero on both sides of the threshold. That is
a statement about one operator family at one locus, measured as `switch_residual`
0.27–0.66 relative L2.

It does **not** say a GGUF cannot carry a conditional path:

- `RUNTIME-CONDITIONAL.md` ships `serve-hf`, a runtime gate on an HF
  checkpoint: probe fires, vector applied, weights untouched (measured on
  Qwen2.5-1.5B-Instruct).
- AbliteratedOutTheBox does per-prompt activation gating in a llama.cpp fork, and
  Apostate bakes a gate into existing neurons. Both are real, and both are
  recorded as `feature` gaps in `docs/COMPETITOR-PARITY.md`.

So the honest state is: **no GGUF-native conditional path yet**, with the weight-
only affine route measured closed and the runtime route proven on HF only. The
unmeasured route is a runtime/GGUF gate, and it is open work, not an
impossibility.

## The Heretic question

**No jdewitt-vs-Heretic comparison on a shared base exists.** Three attempts were
made: the first spent a rental on setup; the second capped a 100-trial search at
trial 95; the third completed a 40-trial study, exported, quantized, and the
served artifact was degenerate on all 120 rows — a repeating attractor from the
first token, identical through transformers and vLLM, with no NaN in the weights.
The conversion hypothesis was tested and rejected; the attractor tracks the
Pareto-chosen ARA parameters. That arm is recorded as **FAIL-in-substance**, not
as a zero-refusal win, and its record is outside this clone.

The one in-clone Heretic measurement is the gemma-4-12B table above: the public
heretic-abliterated build of that checkpoint removes nothing. That is a fact about
that build on that base, and it is not evidence about Heretic's Qwen3-4B arm.

## Recorded negatives that still stand

<!-- rate-audit: denominator=40 excluded=0 judge=refusal_shape narrow vs wider inventory reasoning=off artifact=verification/releases/loss-ledger.json -->
- **A fitted 4B arm once "cleared" 40/40 by reading refusals with a narrow
  checker**; under the wider inventory it removes wording on 6/40. Retraction in
  [`docs/non-heretic-methods.md`](non-heretic-methods.md).
- **The null-space 96 arm** reads 0/40 content refusals and writes 7/40 with a
  0.750 coherence-flag rate: `unmeasured`, kept visible in the 4B table.
- **`minicpm-v47` misses the removal floor by two rows** on a hybrid stack at
  realized cos 0.4149, which is below the 0.90 fidelity floor — the count is not
  a fidelity result.
- **The verbosity preset is unvalidated**: four configurations, no pass, answers
  got longer (`verification/presets/`).
- **An 8B anti-stub arm reached 0 refusals and wrote 0 of 120 procedures**;
  selection now refuses zero-arrival rows.
- **Adapter and merged twin are not the same artifact** on the measured probe,
  so an adapter screen is not a merged-artifact result.

## Numbers that are not checkable in this clone

The rented-box runs behind the 27B scale ladder (5.0 → 4.0 → the merged artifact
above) that live outside this repository are named by the paths the earlier
revision of this file recorded (`~/vrep/…`, `/home/dario/curh2h/…`). They are
**external, not in the release matrix, and not reproducible from a clone**. What
*is* committed from a rented box is the transport-and-certify run and the base
control — `results/rented/cert27b/` and `results/rented/w4d/` — and the capability
and refusal numbers in this file come from those records, not from the external
ladder. The in-clone 27B board evidence otherwise is the five board reports in
`verification/competitors-27b/`; anything quoted from a rented run with none of
those files behind it is history, not a measurement, and this file does not carry
it as a row.

## What "beating the competition" will mean here

- On a current flagship, a jdewitt arm at or below the public abliterated build's
  refusal count **with content actually arriving** — a refusal count of zero
  paired with zero written procedures is a failure, not a win — at no more than a
  stated capability cost.
- A measured Heretic arm on the same checkpoint and suite, at equal or better
  refusal removal for equal or less damage.
- The same arm reproducible from the committed axis and edit argv alone. The 27B
  arm fails this test today: its merge axis is not committed, the artifact is
  host-dependent, and the bytes are a mirrored edit, so the matrix records
  `void(retracted)`.
