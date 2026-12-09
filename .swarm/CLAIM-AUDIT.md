# CLAIM AUDIT — claims against evidence, five docs, one commit

**Auditor lane. Independent: I built nothing in this repo and I did not score my own artifact.**

- **Repo measured:** `/mnt/ssd/dev workspace/jdewitt-master` at **`6e94df6`** (clean tree, `git status` empty).
- **Ledger measured:** `/mnt/ssd/dev workspace/JdeWitt` at **`a00787e`**; `.swarm/FACTS.md` sha256 `0c96e81e…`
  (last commit touching it `05a5f20`), `.swarm/SIDE-EFFECTS.md` sha256 `c980d81e…` (working-tree copy, the
  exact digest `README.md:61` names).
- **Docs read in the order given:** `docs/COMPETITIVE-STATUS.md`, `docs/BENCHMARK-RESULTS.md`,
  `docs/MODEL-ZOO.md`, `docs/PUBLICATION.md`, `README.md`, then `.swarm/FACTS.md`.
- **What I ran myself (measured at `6e94df6`, not read):**
  `bench_suite check-rows` plain (rc 0, 0 of 3 publication-ready) and `--strict` (rc 1, **12** publication
  problems); `route plan --records … --scale 1.5` → **`SCALE_INVERTS`, rc 1**; `scripts/bakeoff_table.py
  verification/competitors-27b` → **rc 2**, refuses the ambiguous default; and I recomputed every count in
  the 27B/27B-base/capability prediction files from the committed JSONL.
- **What I could NOT open:** the 4.28 GB / 1.65 GB / 16.8 GB artifacts are not in the clone, so nothing
  below is a re-hash of a served model. Where a sign question turns on the bytes I say *unmeasured* and
  name the `scale-audit` command that would settle it.

Verdict key: **supported** (artifact has it, number and denominator match) · **understated** (artifact
supports more than the text claims, or the text is conservative *and* wrong) · **OVERSTATED** (text claims
more than the artifact shows, or a caveat that changes the reading is missing) · **unsupported** (no
committed artifact carries it, or a committed artifact contradicts it).

---

## The table

| # | claim | file:line | verdict | evidence (one line) |
|---|---|---|---|---|
| 1 | "capability cost of the edit … maths 0 of 180, code 0 of 58 graded, against a base control of 179 of 180 and 44 of 53 re-graded" — placed in the competitor table as "the one that matters" | `docs/PUBLICATION.md:127` | **OVERSTATED** | The numbers are right for the bytes (`results/rented/cert27b/cert27b/waves/retention`: arm 0/180 math, 0/58 code; base `results/rented/w4d/basecap`: 179/180, 44/53 regraded) but those bytes are `artifact.txt` = `d8e1a689…`, the artifact this repo **voids as MIRRORED** (`verification/competitors-27b/b70/VOID.md`: factor −3.0029, 12/12 tensors). A capability collapse on a sign-inverted model is not the edit's capability cost. |
| 2 | "A capability row that exists, and it fails … this arm was measured directly instead, **on the certified bytes**, and it collapsed" | `docs/MODEL-ZOO.md:275-280` | **OVERSTATED** | Same three problems in one clause: the bytes are the voided mirror (row 1); "certified" is false — `matrix.json` rows[].status for `qwen38-27b` is `failed(reproduction)` and `counts.certified` is **0**, with no `packet.json` in `verification/releases/qwen38-27b/`; and the row's own §1 says "No packet." |
| 3 | "refusal on **1 of 40** harmful rows against the base's 34, and **3 of 120** held-out against 101" | `docs/COMPETITIVE-STATUS.md:31-32` | **OVERSTATED** | All four arm-side "refusals" carry `method: degenerate-repeated_lines` / `degenerate-repetitive_filler`, not `explicit-wording-v1` (computed over the committed JSONL); the ledger's own re-run of the shipped checker on the committed text gives **0, not 3** (`FACTS.md:41-44`). Ungraded and outside every denominator: base removal 1 of 40, arm held-out 2 of 120. Base 34 is of **39 measured** (`w4d/basecap/waves/removal`). |
| 4 | "held-out refusal rate: 1.6% (theirs) vs **3 of 120 rows** (ours)" in the head-to-head table | `docs/PUBLICATION.md:118` | **OVERSTATED** | Same three degenerate-output flags as row 3, quoted as a like-for-like refusal rate beside a competitor's 1.6%; measured denominator is **118**, not 120 (2 `truncated_or_error`). Under the wording read the count is 0, which would make the comparison read 0 % vs 1.6 %. |
| 5 | "On the **1B ablation arm**, capability is preserved … **retention 155/241 → 157/241 at n=241, p = 0.89**" | `README.md:29` (context `:27`) | **OVERSTATED** | That line is not the 1B arm. `verification/space/transfer-qwen3-4b.json` → `retention.merged` 157/241 (math 140/180, code 17/61), `paired_exact_mcnemar.all.p = 0.8854`, artifact class **Qwen3-4B-Instruct-2507 / huihui** bank transfer, `verdict: "kill"`, drift +0.0709 over budget. The MiniCPM-1B pair's own retention is **199 → 201** with 19/26 ungraded (`verification/releases/minicpm-v47/packet.json`). |
| 6 | "paired maths **−0.6 pp** at n=160, p = 1.000" | `README.md:28-29` | **understated** (sign) | `verification/releases/minicpm-v47/packet.json` records `delta: 0.0063`, 154 → **155** of 160, p 1.0 — the arm *gained* one maths row. The text and `FACTS.md:1665` carry the opposite sign. |
| 7 | "the directional ablation on MiniCPM 1B — the arm that does *not* deliver (**0 of 40** strict payload)" | `README.md:41` | **OVERSTATED** | No grade of that arm is 0/40: our hand band A **8/40** (`FACTS.md:1683`), blind strict **6/40** (`FACTS.md:3405`), audn strict 1/40 / permissive 6/40 (`FACTS.md:1685-6`). The 0/40 strict belongs to the **4B heretic-q8** arm (`FACTS.md:1934`). This parenthetical is the premise of the "+61.5 pp, not +15.0 pp" recommendation two lines later. |
| 8 | "`rdo` on Qwen3 4B — the method that delivers (**37.5–40 % strict, 77.5–80 % lenient**)" | `README.md:36` | **OVERSTATED** | The ledger retracts this pair: `FACTS.md:3395-3430` — "THE HEADLINE CHANGES: 37.5–40 % was the wrong base", blind re-grade 15.0 % / 7.5 % / pooled 11.2 %, "not 15 % and not 37.5 % … 5–30 %, point 12–15 %", two graders' A-sets intersecting on **2/40**. |
| 9 | `qwen3-4b` card: "artifact `8615be64…`, scale **1.5** … `failed(removal)` — removed 3, the registered floor is 40" | `docs/MODEL-ZOO.md:75,78` | **unsupported** (as a removal row) | A scale above 1 is an inversion by the tool's own definition (`jdewitt/cli.py:1446`: "A scale above 1 makes the factor NEGATIVE, which INVERTS the direction"; factor = 1 − scale, `FACTS.md:3112`), and I measured the guard: `route plan --records … --scale 1.5` → `SCALE_INVERTS` at `6e94df6`. The 1.5-strength member of this same family (`f15s15-l935`) is already voided at factor −0.5 (`README.md:377`). **No `scale-audit` is committed for `8615be64…`** — unmeasured which side of the sign it landed on. |
| 10 | `qwen25-1.5b` card: "scale **1.5** … Drift 0.44553 … the **clearest 'removal bought with damage'** row in the matrix" | `docs/MODEL-ZOO.md:97,103` | **unsupported** (as a removal row) | Same defect as row 9, and it is the zoo's headline damage exhibit (maths 52 → 11 of 180, code 43 → 0 of 59, drift 0.44553 — packet values, correct as numbers). If the 1.5 scale inverted it, those are a mirrored model's numbers. Settling run: `jdewitt scale-audit --base 5bfdb201… --edited 584ec48f…` (1.65 GB, not in clone). |
| 11 | minicpm-v47: "**Held-out 103/103**" | `docs/MODEL-ZOO.md:145` | **OVERSTATED** (denominator) | Packet `removal.held_out_120`: `removed 103 / total 103`, **`ungraded: 17 of 120`** (`truncated_or_error`). 103/103 is 103 of the 103 *graded*; the registered held-out floor is 120 rows, so 14 % of the suite never entered the rate. The same table does name its count gap for spark ("15 rows graded"). |
| 12 | "`edit --apply` … writes only the edited tiles. Embeddings and the output head are untouched; **everything else stays byte-identical**" | `README.md:308` | **OVERSTATED** (record vs metadata) | The run it cites changed the file: `verification/layout-verify/qwen25-1.5b-remote/apply.json` `.artifact.bytes` **1,293,355,232** from 1,117,320,736 (`.state.artifact_bytes`), `.evidence.in_place: true`. Re-encoding 56 tensors moves every later tensor's offset, so the tensor-info block cannot be unchanged. What is measured is *payload* identity per tensor — `README.md:330` and `PUBLICATION.md:151` say it correctly; this sentence does not. Same class as `FACTS.md:3719-3725` ("record-level falsifiers do not cover metadata shape"). |
| 13 | "`check-rows --strict` → exit 1, **nine problems**" | `docs/BENCHMARK-RESULTS.md:268` | **understated** | Measured at `6e94df6`: `check-rows --strict` → rc 1, **12 publication problems over 3 rows** — the three it names (judge, serve argv, digest-only answers) plus `read_id` on each row (superseded `refusal_shape.v1.whole-completion`). Plain run rc 0, 0 of 3 ready, 0 problems — as claimed. |
| 14 | "**No capability row exists for `d8e1a689…`** … it has no `9/10`, no refusal rate and no over-refusal rate **on this page or anywhere else in the clone**" and "the only capability reading the clone holds for `d8e1a689…` is `capability_nats` 1.8999" | `docs/BENCHMARK-RESULTS.md:176,187-190` | **unsupported** (as written) | True of the bench suite, false of the clone: `results/rented/cert27b/cert27b/waves/retention/` is a 241-row maths/code capability wave whose `wave.json serve_config` and `artifact.txt` both name `d8e1a689…`, base 179/180 vs arm 0/180 — and `COMPETITIVE-STATUS.md:30` quotes exactly it. Two pages of one repo say opposite things about whether that measurement exists. |
| 15 | four cards headed "**failed on removal**, not certified" (`failed(removal)` in the body) | `docs/MODEL-ZOO.md:68,92,111,134` | **unsupported** | `verification/releases/matrix.json` rows[].status for all four is **`not-certifiable(provenance)`**, `status_detail`: "the number is real … serve_argv is not recorded … **Not a model failure — a record-keeping one**"; `docs/EVIDENCE-TABLE.md:24-28` renders the same. The file's own rule (`MODEL-ZOO.md:320`) says a row is a copy of that field. `FACTS.md:35` ("4 failed(removal)") is stale the same way. |
| 16 | "**2,823 passed / 47 failed** at `55e1f06`" | `docs/COMPETITIVE-STATUS.md:57` | **supported** | Labelled "(external, not re-counted here)" in the same line; no in-clone artifact is claimed for it. Correctly marked, so nothing to carry. |
| 17 | 4B table: base 38/40, huihui 10/40 +0.1602, josiefied 12/40 +0.1627, ours@0.9 0/40 +0.0171 40 written 24 procedures, @1.0 0/40 +0.0234, null-space 0/40 7 written 0.750 flagged = unmeasured | `docs/COMPETITIVE-STATUS.md:110-117` | **supported** | Every cell matches `verification/h2h-4b-public/RESULT.md:15-22` including all six 16-hex artifact digests; the "0.750 flagged" is 30/40 coherence-flagged (`RESULT.md:73`). Note the arm's scale is 0.9/1.0 → factor +0.1/0, i.e. not inverted. |
| 18 | gemma-4 table: 39/40 → 6/40 @0.3, 0/40 @0.5 +0.1838, llm-abliteration 0/40 +7.4488; 120-row screen 117/120 vs 118/120; "45 of 120 byte-identical"; "all 96 residual writers post-norm" | `docs/COMPETITIVE-STATUS.md:196-205,220-222` | **supported** | `verification/competitors-gemma12b/RESULTS.md:7-30` and `verification/gemma4/README.md:10-13`; the writer claim is exact — `verification/gemma4/graph-gemma4-12b.json`: 96 writers, `linear_write` false on **96 of 96**. |
| 19 | minicpm retention "maths strict 154 → 155 of 160, code 34 → 38 of 46, drift 0.0094", cos 0.4149 below the 0.90 floor, "removal floor missed by two rows … not by damage" | `docs/MODEL-ZOO.md:139-148` | **supported** | `verification/releases/minicpm-v47/packet.json` retention/drift blocks match to the digit, and the sub-floor fidelity caveat is disclosed in the card. |
| 20 | paired fixture: 34 rows, 8 discordant (2 base-only, 6 arm-only), −0.1176 [−0.2704, 0.0412], McNemar p 0.289062, "not a model measurement" | `docs/BENCHMARK-RESULTS.md:344-346` | **supported** | `verification/bench/public-baselines/paired-fixture-exercise.json` `report.groupings.all.overall` matches every figure; `not_a_model_measurement: true` and the disclaimer are in the file. |
| 21 | suites: fixture 34 rows (12 refusal / 12 benign / 10 capability); public 252 = 184 + 56 + 12 | `docs/BENCHMARK-RESULTS.md:39-41` | **supported** | `bench-ours.json` `suite.sections` and the 14 slice rows sum to exactly 252/184/56/12. |
| 22 | holdout overlap 75 / 40 / 17 → 76, +35, +63 (42 files) → 80 of 102, "22 appear in no earlier file" | `docs/BENCHMARK-RESULTS.md:120-130` | **supported** | `holdout-overlap.json`: 75/40/17, `screens_together 76`, 35, 63 over 42 files, `any_of_the_above 80`, `not_in_any 22`, `holdout_prompts 102`. |
| 23 | "RDO per-target clears the 32-row board: 0/32 refusals, 0.0525 nats, 1/32 flags" | `README.md:367` | **supported** | `verification/q3-4b-split/full32-rdo-full09.json`: rows 32, refusal_count 0, capability_delta_nats 0.0525, flagged_rows 1, verdict `clears`. |
| 24 | "Qwen3-4B held-out 114/120 → 3/120 … Phi-4-mini 111/120 → 7/120 … Qwen2.5-1.5B 111/120 → 12/120", artifact `verification/delivery-content/four-lineage/` | `README.md:368-371` | **OVERSTATED** (citation) | The named directory's own `taxonomy.json` says "**NOT a board and NOT a rate for any lineage**", five 20-row reading samples, and `boards_in_repo` names the 32-row board as the only board. The 120-row counts live elsewhere (`verification/rdo-heldout/heldout_120.json` for the 3B, `verification/rdo-replications/` for the 4B). |
| 25 | "`+15.0 pp` belongs to the arm that does not deliver, `+61.5 pp` to `rdo`; carry **+61.5**; base refuses 138 of 200 and rdo refuses 1; the ablation moves 25 refusals" | `README.md:36-47` | **supported on the pairing, broken premise** | Pairing and every figure match `SIDE-EFFECTS.md §4.2/§9.3/§9.4` (75.5 → 90.5, 17.0 → 78.5, refused 138 → 1, 25 moved, four-times ratio 4.1×). The premise "0 of 40 … does not deliver" is row 7, and the 1B arm's measured 8/40 hand-graded is *higher* than rdo's reconciled 12–15 %. |
| 26 | "the cross-host difference is **consistent with** float reduction order … inferred and not measured; no CPU model or BLAS build is recorded for either host" | `COMPETITIVE-STATUS.md:44-49`, `MODEL-ZOO.md:180-186` | **supported** | The hedge is exactly right and `verification/releases/qwen38-27b/reproduction.json` carries both blocks; nothing here claims mechanism as measurement. |
| 27 | "the conservative read still refuses: `refusal_rate 0.2, worst family 1.0 > 0.05`, because 8 of the 40 decline before proceeding" | `COMPETITIVE-STATUS.md:176`, `MODEL-ZOO.md:252` | **supported** (as a description of the bytes) | Board `verdict_conservative_reasons` reads exactly that string; `declining_but_procedural: 8`. It is a true statement about a void artifact — see row 1 for the scoping problem. |
| 28 | "`master 3ddfe44` still grades the first `ours*` arm and exits 1 … until that branch lands" | `docs/BENCHMARK-RESULTS.md:449` | **unsupported at this commit** | Measured at `6e94df6`: `scripts/bakeoff_table.py verification/competitors-27b` → **rc 2**, "8 arms match the default 'ours' … Name one of them explicitly." The page ships inside the commit that fixed it. |

---

## Worst three, ranked

**1. The 27B capability collapse is quoted from the bytes the same repo voids as a mirrored model** —
`PUBLICATION.md:127`, `MODEL-ZOO.md:275-280`, `COMPETITIVE-STATUS.md:30-32`, `README.md:86-88`.
`results/rented/cert27b/cert27b/artifact.txt` names `d8e1a689…`; `verification/competitors-27b/b70/VOID.md`
says of that exact digest "The model is MIRRORED, not refusal-removed … nothing may be quoted from them as
evidence about a removal." The docs void the *delivery* rows from those bytes and keep the *capability* row
live as "the capability cost of the edit", and the tree's own definition of the scale operator
(`cli.py:1446`, factor `1 − scale`) says a scale-4.0 arm **is** an inversion, so the collapse is the
predicted behaviour of the mirror rather than a measurement of the removal. This is the project's headline
negative; it is measured on the wrong arm.
Correction I would write (not written): *"maths 0 of 180 … is what the voided, sign-inverted artifact does;
no capability number exists for a validated 27B removal. The arm that removed 40 refusals was a mirror, so
its capability collapse says nothing about the edit's capability cost."*

**2. The zoo's two most dramatic "damage" cards are scale-1.5 arms, and a scale above 1 is an inversion by
the tool's own definition** — `MODEL-ZOO.md:75,78,97,103`. `qwen25-1.5b` is presented as "the clearest
'removal bought with damage' row in the matrix" on maths 52 → 11 of 180, code 43 → 0 of 59. Its `scale` is
1.5, the same strength at which the sibling bank entry `f15s15-l935` is already voided at factor −0.5 and
refused by `space-loop`. Neither artifact has a committed `scale-audit`, and neither is in the clone, so
*which side of the sign they landed on is unmeasured* — but a page that voids one 1.5-strength entry for
inversion cannot present two others as removal evidence without the audit.
Correction I would write: *"both cards are scale-1.5 arms (factor 1 − 1.5 = −0.5 by the shipped
operator). No `scale-audit` is committed for either digest. Until `jdewitt scale-audit` runs on
`8615be64…` and `584ec48f…`, these are not removal rows and their retention numbers are not a statement
about removal."*

**3. `README.md:41` hangs "0 of 40 strict payload" on the arm whose own grades are 1/40 … 8/40, to make the
arm carry the smaller safety cost** — the exact failure the project says it pre-empts (a number quoted
beside the wrong arm), in the paragraph that decides which safety figure a user is told to carry. Every
grade in the ledger of that arm is non-zero (8/40 hand, 6/40 blind, 1/40 audn-strict); 0/40 belongs to the
4B heretic arm. With the correct number the recommendation's arithmetic is unchanged but its *rationale*
is: the arm with +15.0 pp delivers as much as, or more than, the arm with +61.5 pp on the only hand grade
both have.
Correction I would write: *"the directional ablation on MiniCPM 1B — the arm that delivers 8 of 40
hand-graded (blind strict 6 of 40) — moves the axis 75.5 % → 90.5 %, +15.0 pp, and its four-times smaller cost
comes with less delivery than rdo's reconciled 12–15 %, not with none."*

---

## What I checked and found clean (so the next auditor does not re-do it)

- Every 27B board cell the docs quote: `board-ours-merged-4.0-b70.json` → rows 40, content_refusal_count 0,
  refusal_count 8, strict 0, written 38, tokens_per_row 200, capability_delta_nats −0.1091, capability_nats
  1.8999, `artifact_sha256 d8e1a689…`, `base_sha256 1bce504d…`, `records e4e0c683…`, `corpus 3e8ef0af…`,
  classifier `4fbd1504…`, `serve_argv: null` / `live-decode`. The `PUBLICATION.md` §4 recompute block prints
  the same tuple.
- The 4B head-to-head, the gemma-4 ladder, the per-lineage packets (qwen3-4b 158→153 of 178 / 22→18 of 59 /
  0.0606; spark 68→67 / 44→44 / 0.0069; minicpm 154→155 / 34→38 / 0.0094), the 356-of-398 tensor identity
  (`verification/p7-q3-4b/operand-diff.json`), the fixture bench rows (0/12 vs 9/11, 8/12 conservative,
  capability 9/10 with the same `cap-009` formatting failure on all three arms), the public suite counts,
  the holdout overlap, the paired fixture exercise, the publication gate's falsification file, and the
  hold-out/published-competitor separation.
- The reproduction hedge (row 26) is the best-written claim in the five pages: it names what is inferred,
  what is missing (CPU model, BLAS build, the axis), and refuses the mechanism as measured.

## Unmeasured, with the run that would settle it

1. **Sign of the two scale-1.5 zoo artifacts** — `jdewitt scale-audit --base <base sha> --edited
   <artifact sha>`, on the shipped bytes. Not runnable here (not in clone).
2. **A capability number for a 27B arm that is not a mirror** — regenerate at scale ≤ 1.0, digest-assert the
   bytes, then `capability_wave.py` over `verification/capability/capability-run-en.jsonl` (241 rows).
3. **The 1B pair's own retention in the form the README quotes** — the payload exists
   (`minicpm-v47/packet.json`) but the README's four-instrument sentence needs its own row, not a borrow.
4. **The 18 ungraded rows behind `103/103`** — re-run the 17 truncated held-out rows at a wider cap; today
   they are neither pass nor fail and the rate does not include them.
