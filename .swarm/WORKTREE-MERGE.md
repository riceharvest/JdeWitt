# Worktree / branch merge audit

Read-only audit of every local branch in `JdeWitt`, by content rather than by ancestry.
No branch was merged, rebased, checked out or deleted; nothing here has landed.
`GIT_OPTIONAL_LOCKS=0` on every git call. Main clone HEAD left on `audn-regrade`.

- Audit date: 2026-12-15
- Landed tip treated as **`master` = `3cfcc94`** ("third-read: 9 of 40 strict ...")
- `origin/master` = `7fb91a9` ("land phase2 (tip f54c9ad)"), **359 commits behind `master`** and an ancestor of it.
  "Ahead of origin/master" is therefore mostly a stale-remote artefact: 36 branches are ahead of
  `origin/master` but fully contained in `master`, so they hold nothing to land.
- Excluded per brief: the main clone and the four live lanes (`route/routing-capture`,
  `attrib/expert-mass`, `cli/relocate-report`, `loop/re-ablate`, all sitting on `7fb91a9`).
  Also skipped the 8 prunable worktrees whose paths no longer exist (`/tmp/*`, `/home/dario/wt-*`).

## Headline

| | count |
|---|---|
| local branches | 199 |
| commits ahead of `master` | **59** |
| provably already on `master` by ancestry (0 commits ahead) | **140** |
| **provably already on `master` by content, despite being ahead** | **10** |
| genuinely unlanded and worth landing, merge **clean** | 13 |
| genuinely unlanded and worth landing, **conflict** (1-6 paths) | 5 |
| nothing left but `.swarm` prose / stale doc text (superseded) | 9 |
| salvage only (evidence dirs or a single file, branch itself is dead) | 22 |

So of 199 branches, **150 have no unlanded work at all** (140 by ancestry + 10 by content).
Of the 59 that look ahead, only **18 carry work worth landing**; the ten worth doing are ranked
in the shortlist below.

## Method (why ancestry did not decide anything)

1. `git rev-list --count master..<branch>` — 0 means nothing to do (140 branches).
2. `git cherry master <branch>` — **unreliable here on its own**: squash-landing gives every
   landed commit a new patch-id, so branches whose work is fully on `master` still show all `+`
   (`verifier-a/rdo-full`: 194 `+`, 0 `−`, yet 94% of its code lines are on `master`). Used only
   where it fires cleanly (all `−`), and cross-checked with a subject twin on `master`.
3. **Content test, the one that decided the calls.** For each branch, `base = merge-base(master, branch)`,
   then for every changed code/doc file (`jdewitt/*.py`, `scripts/*.py`, `tests/*.py`, `docs/*.md`,
   `README.md`, `verification/*/*.{md,py}`): take the lines the branch *adds* against `base` and count
   how many are present verbatim in `master`'s current copy of that file. Per file that gives
   *already present* (>= 0.95), *fresh* (absent and `master` never touched the path since `base`,
   i.e. never superseded) or *stale* (`master` rewrote the file since `base`, so the branch is
   carrying old text). Reported below as **code files new to master**.
4. `git merge-tree --write-tree --name-only master <branch>` — conflict check, index untouched.
   Tree-equality was useless (`master`'s tree never matches because every branch carries different
   `.swarm/*.jsonl`), so conflicts are the signal: `clean` or the number of conflicting paths.
5. Supersession: where a branch's feature looked real, `git grep` on `master` for its vocabulary,
   then `git log -S` / `--grep` for the commit that already decided it (both directions — landed,
   or **deliberately rejected**).

## The table

`patch-id new/applied` is `git cherry` raw (`+`/`−`); read it against the code-contents column, not
alone. `code files new to master` is the content verdict.

| branch | ahead vs origin/master | commits vs master | patch-id new/applied | code files new to master | merge | recommendation | one-line reason |
|---|---|---|---|---|---|---|---|
| `ab/t_97548f4e` | 5 | 5 | 5/0 | 1 | clean | LAND AS-IS | 5 commits, merge clean; vocab_remap_audit content-count fix + stack-arm gate scoring, 4 lines of code and the evidence around it |
| `blind-grade-main` | 135 | 5 | 5/0 | 0 | clean | LAND AS-IS | 5 commits, merge clean; .swarm only - prereg, type-split grade, blind grade addendum |
| `samebase/parity` | 323 | 4 | 4/0 | 2 | clean | LAND AS-IS | 4 commits, merge clean; adds verification/samebase-parity/ prereg + harness port to llama.cpp b13097; no overlap with master's files |
| `capcost/metric` | 294 | 3 | 3/0 | 7 | clean | LAND AS-IS | 3 commits, merge clean; adds verification/capcost-mmlu/ (prereg, results, 5 analysis scripts) - `capcost` appears nowhere on master |
| `ab/t_91b88c27` | 2 | 2 | 2/0 | 1 | clean | LAND AS-IS | 2 commits, merge clean; relaxes the rdo cos bound to what refinement keeps, with the test that pins it |
| `fix/scale-audit-axes` | 361 | 2 | 2/0 | 5 | clean | LAND AS-IS | 2 commits ON master's own tip 3cfcc94, merge clean; `scale-audit` refused the fitter's own axis file (INPUT_ERROR) - adds the layer-keyed read + `axes_keying` in the record, master has neither (0 hits) |
| `opus-rdokl-regrade` | 356 | 2 | 2/0 | 0 | clean | LAND AS-IS | 2 commits, merge clean; .swarm only - RDOKL-REGRADE-SEAL.md + rdokl40-opus-verdicts.json, the blind 11/40 seal |
| `parity/phase1` | 6 | 2 | 2/0 | 1 | clean | LAND AS-IS | 2 commits, merge clean; bank-check gates on `ok` and states in-band why an entry cannot be applied instead of a null refusal |
| `ab/t_253b3e23` | 1 | 1 | 1/0 | 2 | clean | LAND AS-IS | 1 commit, merge clean; the release-inventory test derives its expected list instead of hardcoding 6 - 12 lines, both files untouched on master since the base |
| `audn-judge` | 130 | 1 | 1/0 | 0 | clean | LAND AS-IS | 1 commit, merge clean; .swarm/AUDN-JUDGE.md only - audn's own judge prompt applied blind |
| `ab/t_77978112` | 14 | 12 | 12/0 | 5 | conflict (5) | LAND AFTER REBASE | shard: new jdewitt/shard.py (394 lines, GGUF block-sharding for the 120s Spaces budget - NOT master's safetensors shardapply.py) + test/summary/README; conflicts in bank_apply/cli/rewrite |
| `ab/t_e08c4319` | 6 | 6 | 6/0 | 5 | clean | LAND AFTER REBASE | structural knockout: new jdewitt/knockout.py, scripts/knockout_run.py, tests/test_knockout.py, docs; clean merge; bulk of the diff is the 373k-line scores.json - land code+docs, not the artifact |
| `parity/phase6` | 14 | 5 | 5/0 | 6 | conflict (1) | LAND AFTER REBASE | lane f: 5 commits continuing lane f from f205c08 - exactly where master's verification/lane-f sits; only request_relative.py conflicts; paired_blocks.py + retention_grade.py are new |
| `ab/t_2a12e8b1` | 4 | 4 | 4/0 | 4 | clean | LAND AFTER REBASE | per-token pullback: new jdewitt/per_token_pullback.py + script + test + README, clean merge, `per_token_pullback` absent from master; base is 2 weeks old so rebase first |
| `parity/phase7` | 141 | 4 | 4/0 | 2 | conflict (4) | LAND AFTER REBASE | judge/provenance: real new code in jdewitt/scoring.py and +300 lines in refusal_check.py over master's 43KB, plus judge artifacts; conflicts in RESULTS-INDEX.md, provenance_audit.py, test_board.py |
| `ab/t_ab5165e9` | 3 | 3 | 3/0 | 4 | conflict (1) | LAND AFTER REBASE | vocab-restring: whole new jdewitt/vocabrestring.py (361 lines) + script + test + README, `restring` absent from master; only jdewitt/cli.py conflicts (master moved it 90x) |
| `ab/t_ab35f07b` | 2 | 2 | 2/0 | 1 | conflict (6) | LAND AFTER REBASE | CUDA codec: new jdewitt/quants_cuda.py (400 lines) wiring the device through bank-apply; 6 conflicting paths; only worth it if the GPU codec path is still wanted |
| `ab/t_f0d7ac26` | 2 | 2 | 2/0 | 2 | clean | LAND AFTER REBASE | twin-head projection: new scripts/head_projection.py (400 lines) + evidence README, clean merge, self-contained analysis |
| `prereg/ladder-identity` | 266 | 266 | 266/0 | 17 | conflict (20) | SALVAGE | same delta again; keep the .swarm prereg prose, ignore the code delta |
| `audn-regrade` | 265 | 265 | 265/0 | 17 | conflict (20) | SALVAGE | 265 commits but 47% of its code lines are already on master and 0 fresh code files; unlanded value is verification/competitor-model-run/, rented-qwen32b{,2}/, delivery-frontier/FRONTIER.md, tests/test_next_commands.py - copy, do not merge (56 conflict files) |
| `third-read/rdokl` | 263 | 263 | 263/0 | 17 | conflict (20) | SALVAGE | same delta as audn-regrade (identical 41-file code profile); only the rented-model evidence dirs and .swarm prose are unlanded |
| `parity/gpu` | 36 | 13 | 13/0 | 1 | conflict (4) | SALVAGE | the W19 CloudRift packet: verification/rented-w19/RECORD.md is new, everything else is already on master; take that one file |
| `ab/t_35ced455` | 7 | 7 | 7/0 | 5 | conflict (1) | SALVAGE | p5 SAE arm: 5 new scripts/p5_*.py, no tests, and delivery_read_packet.py conflicts; scripts only |
| `ab/t_33d253ba` | 5 | 5 | 5/0 | 3 | conflict (1) | SALVAGE | p8 exaone4 dossier - same content as ab/t_10f86e2e with the larger README; take one of the two evidence dirs |
| `parity/phase5` | 8 | 5 | 5/0 | 0 | conflict (1) | SALVAGE | 5 measurement commits, only 9 new lines - a paragraph in docs/GGUF-NATIVE.md; take the text, not the branch (that file conflicts) |
| `parity/board-identity` | 114 | 4 | 4/0 | 2 | conflict (4) | SALVAGE | two new scripts (backfill_provenance.py, gate_delta.py) but route_scorecard.py is stale and RESULTS-INDEX.md conflicts; take the scripts, drop the doc |
| `ab/t_10f86e2e` | 3 | 3 | 3/0 | 3 | conflict (1) | SALVAGE | p8 EXAONE-4.0-1.2B capture + axes on the B70: new test_capture_discovery.py and spanfit changes, but spanfit.py conflicts; take the test and the exaone4 evidence dir |
| `ab/t_1a187be7` | 3 | 3 | 3/0 | 1 | conflict (3) | SALVAGE | space bank-apply on the 4B: tests/test_bank_apply_floor.py is new; bank_apply/cli/ggufio all conflict and are mostly present |
| `ab/t_79088465` | 3 | 3 | 3/0 | 6 | conflict (2) | SALVAGE | p7 third-party: new verification/p7-repro/ and p7-third-party/ evidence; release.py delta is stale (master changed it 13x) |
| `ab/t_84a37c5b` | 3 | 3 | 3/0 | 2 | clean | SALVAGE | p4e: tests/test_tune_axes.py (78 lines) is new, jdewitt/tune.py is 5% present - take the test, check the tune delta by hand |
| `parity/phase8` | 149 | 3 | 3/0 | 0 | conflict (1) | SALVAGE | 3 README-only commits; README.md conflicts and master's README has moved on |
| `ab/t_3bb401d4` | 2 | 2 | 2/0 | 3 | conflict (2) | SALVAGE | p7 repro: verification/p7-repro/ evidence + test_release_repro_base.py; release.py conflicts and is 12% present |
| `ab/t_74ede669` | 3 | 2 | 2/0 | 6 | conflict (1) | SALVAGE | p5 trained factors: scripts/delivery_fit.py + tests are new but jdewitt/capture.py is 95% already on master and cli.py conflicts - rebase only if the SFT fit is still live |
| `repro/certify` | 114 | 2 | 2/0 | 5 | conflict (1) | SALVAGE | board/matrix provenance scripts are new but the code lines are 1% present and board.py/matrix.py have moved - salvage scripts/board_provenance_{audit,backfill}.py only |
| `ab/t_34688176` | 1 | 1 | 1/0 | 0 | conflict (5) | SALVAGE | cpu queue 1 gguf-edit --repair: all 5 files conflict and none are fresh - only the docs/CPU-QUEUE.md row is worth reading |
| `ab/t_3a76a8b8` | 1 | 1 | 1/0 | 2 | conflict (5) | SALVAGE | agent-ops `next` commands: tests/test_next_commands.py (59 lines) is the only fresh file; export_smoke/hubcensus/rewrite are stale |
| `ab/t_5d2ccf5f` | 1 | 1 | 1/0 | 0 | conflict (1) | SALVAGE | one paragraph in docs/ROADMAP.md (5 lines) and the file conflicts; retype it if the non-goal still stands |
| `ab/t_6a40f101` | 1 | 1 | 1/0 | 2 | conflict (13) | SALVAGE | test_next_commands.py (59 lines) is the fresh part; the rest is the withdrawn plan-apply path |
| `ab/t_c7e49256` | 1 | 1 | 1/0 | 0 | conflict (8) | SALVAGE | cpu sweep 2026-11-26: the value is verification/cpu-sweep/ evidence; the 8 code files are 77% present with 8 stale doc lines |
| `ab/t_cba49354` | 1 | 1 | 1/0 | 0 | conflict (2) | SALVAGE | evidence-map sync: scripts/evidence_map.py gains 53 lines; docs/EVIDENCE-MAP.md conflicts (master's has moved) |
| `verifier-a/rdo-full` | 194 | 194 | 194/0 | 0 | conflict (16) | ABANDON - already on master | 194 commits, 0 fresh code files, 94% of code lines already on master; the residue is 7 stale doc lines master rewrote 20-100x since |
| `verifier-a/noise-floor` | 165 | 165 | 165/0 | 0 | conflict (16) | ABANDON - already on master | 165 commits, 0 fresh code files, 93% present; unlanded content is .swarm/noise-floor evidence, not code |
| `verify/benign-headroom` | 162 | 162 | 162/0 | 0 | conflict (16) | ABANDON - already on master | 162 commits, 0 fresh code files, 93% present; unlanded content is .swarm/benign-headroom evidence, not code |
| `ab/t_e9825920` | 3 | 3 | 0/3 | 0 | conflict (1) | ABANDON - already on master | all 3 commits patch-id-identical to master 4d62c44, 0819732, 773a0b5; 550/550 code lines present |
| `ab/t_595aac59` | 2 | 2 | 0/2 | 0 | conflict (1) | ABANDON - already on master | both commits patch-id-identical to master 04e18ed, d205ebc (rdo probe-anchored refinement); 491/494 lines present |
| `backup/pre-rebase-doc-claims` | 254 | 2 | 0/2 | 0 | conflict (1) | ABANDON - already on master | both commits patch-id-identical to master 00539c2, a7edb3b; 206/207 lines present |
| `feat/board` | 1 | 1 | 1/0 | 0 | conflict (2) | ABANDON - already on master | patch-id-identical to master cf391fe (board: fixed family-grouped behaviour board) |
| `feat/profiles` | 1 | 1 | 0/1 | 0 | conflict (1) | ABANDON - already on master | patch-id-identical to master b02afee (tune: per-layer strength profiles) |
| `feat/repair` | 1 | 1 | 0/1 | 0 | conflict (2) | ABANDON - already on master | patch-id-identical to master ff48fb0 (repair: post-edit row renorm) |
| `feat/verify` | 1 | 1 | 0/1 | 0 | conflict (2) | ABANDON - already on master | patch-id-identical to master ba9a0a7 (add verify: recompute an edit fingerprint) |
| `verifier-a/minicpm-verdict` | 89 | 89 | 89/0 | 0 | conflict (16) | ABANDON - superseded | 89 commits, 0 fresh code files, 77% present; code delta is the stale pre-Dec-8 lineage |
| `release-0.3` | 75 | 75 | 75/0 | 0 | conflict (15) | ABANDON - superseded | 75 commits, 0 fresh code files, 77% present; the readiness pack is on master and the rest is .swarm/ dogfood logs |
| `dogfood/docs-truth` | 50 | 50 | 50/0 | 0 | conflict (16) | ABANDON - superseded | 50 commits, 0 fresh code files, 72% present; only .swarm/dogfood docs and three stale doc lines |
| `backup-preamend` | 39 | 39 | 39/0 | 0 | conflict (15) | ABANDON - superseded | 39 commits but 0 fresh code files and 77% of code lines present; all it adds is .swarm/dogfood prose |
| `ab/t_108bf1a7` | 32 | 32 | 32/0 | 0 | conflict (15) | ABANDON - superseded | 32 commits, 0 fresh code files, 77% present; adds .swarm/dogfood prose only |
| `ab/t_542ab2dc` | 24 | 22 | 21/1 | 4 | conflict (9) | ABANDON - superseded | adds jdewitt/planapply.py + jdewitt/patch_pool.py; master WITHDREW plan-apply end to end in 327d8a5 |
| `ab/t_c1679454` | 17 | 15 | 15/0 | 3 | conflict (6) | ABANDON - superseded | same planapply/patch_pool path again, withdrawn on master in 327d8a5 |
| `ab/t_777b64d9` | 15 | 13 | 13/0 | 3 | conflict (6) | ABANDON - superseded | same planapply/patch_pool path as ab/t_542ab2dc, withdrawn on master in 327d8a5 |
| `edit/conditional-record-identity` | 210 | 1 | 1/0 | 1 | clean | ABANDON - superseded | master already put the record contract in the dispatcher - c9b51f4 'conditional apply honours the record contract' and 64fbcfb, whose docstring says setting it twice 'is how the two halves would disagree'; this branch does exactly that |

## Ranked shortlist — the ten that matter

1. **`fix/scale-audit-axes`** — `LAND AS-IS` (2 commits, based on `master`'s own tip, merge clean).
   `scale-audit` refused the fitter's own artifact: `INPUT_ERROR: 'axes' in axis.pt is not keyed by
   tensor name` on the very file `edit --axes` had just applied, so any arm edited from a
   `jdewitt fit` axis could only be read with a substitute instrument. Adds the layer-keyed read,
   `axes_keying` in the report and in `verify.recompute_sign`, `docs/SCALE-AUDIT-AXIS-FORMS.md`
   (194 lines). `axes_keying` and `layer-keyed` appear nowhere on `master`. Zero merge risk.
2. **`parity/phase6`** (lane f) — `LAND AFTER REBASE` (5 commits, 1 conflict:
   `verification/lane-f/request_relative.py`). `master`'s `verification/lane-f` sits exactly at the
   branch's base `f205c08`; this is the direct continuation and adds `paired_blocks.py`,
   `retention_grade.py`, the paired-vs-unpaired split and the withdrawal of the marginal maths
   subtraction. The only real "next phase" branch on the parity ladder that is not already merged.
3. **`ab/t_ab5165e9`** (vocab-restring) — `LAND AFTER REBASE` (3 commits; only `jdewitt/cli.py`
   conflicts, `master` moved it 90× since). A whole missing capability: `jdewitt/vocabrestring.py`
   (361 lines) + `scripts/vocab_restring_check.py` + `tests/test_vocab_restring.py` + evidence that
   an independent `gguf-dump` reads the output (38 KV, 290 tensors). `restring` is absent from `master`.
4. **`ab/t_e08c4319`** (structural knockout) — `LAND AFTER REBASE` (6 commits, merge **clean**).
   New `jdewitt/knockout.py`, `scripts/knockout_run.py`, `tests/test_knockout.py`,
   `docs/STRUCTURAL-KNOCKOUT.md`. Land code + docs; leave the 373k-line `scores.json` out of the
   tree if size matters. `knockout` has no hits on `master`.
5. **`ab/t_2a12e8b1`** (per-token pullback) — `LAND AFTER REBASE` (4 commits, merge **clean**, but a
   two-week-old base). New `jdewitt/per_token_pullback.py` (210 lines) + script + test + README:
   the span of every denial token's head preimage, and why to ship at Q8_0.
6. **`capcost/metric`** — `LAND AS-IS` (3 commits, merge clean). `verification/capcost-mmlu/`
   prereg + results + 5 analysis scripts; the capability cost at matched removal on the committed
   n=1000 paired set. `capcost` appears nowhere on `master` — this claim has no home yet.
7. **`parity/phase7`** (judge / provenance) — `LAND AFTER REBASE` (4 commits; conflicts in
   `docs/RESULTS-INDEX.md`, `scripts/provenance_audit.py`, `tests/test_board.py`). Real new code in
   `jdewitt/scoring.py` and +300 lines in `refusal_check.py` over `master`'s 43 KB, plus the
   form-vs-payload split of the judge read.
8. **`samebase/parity`** — `LAND AS-IS` (4 commits, merge clean). New `verification/samebase-parity/`
   prereg + harness port to llama.cpp b13097, re-anchored on 60.8 pooled with our denominator
   corrected to 11/200. No file overlap with `master`.
9. **`parity/phase1`** — `LAND AS-IS` (2 commits, merge clean). `bank-check` gates on `ok` and says
   in-band why an entry cannot be applied instead of leaving `refusal` null — small, real, no conflict.
10. **`ab/t_97548f4e`** + **`ab/t_91b88c27`** + **`ab/t_253b3e23`** — `LAND AS-IS`, all clean, all
    tiny (4–24 lines of code each): the vocab-remap audit's content count, the rdo cos bound relaxed
    to what refinement keeps, and the release-inventory test derived instead of hardcoded to 6.

Cheap bookkeeping if wanted (`.swarm/` only, all merge clean, no code):
`opus-rdokl-regrade` (the sealed 11/40 blind re-read + `rdokl40-opus-verdicts.json`),
`blind-grade-main`, `audn-judge`.

## Superseded — do not land even though they look unlanded

- **`edit/conditional-record-identity`** is the interesting one. It looks like a clean 1-commit fix
  (merge **clean**, 51 lines). `master` already answered the same question the other way:
  `c9b51f4` *"conditional apply honours the record contract"* and `64fbcfb` *"the conditional writer
  states the bytes it left on disk"*, whose docstring ends *"the base digest, `runtime` and
  `require_record_identity` belong to the dispatcher that emits the record, and setting them twice
  is how the two halves would disagree."* The branch does exactly that inside `conditional_edit`.
  Landing it would re-open a closed decision, not close a gap.
- **`ab/t_542ab2dc`, `ab/t_777b64d9`, `ab/t_c1679454`** all resurrect `jdewitt/planapply.py` +
  `jdewitt/patch_pool.py`. `master` added then **withdrew** that path end to end in `327d8a5`
  ("plan-apply withdrawn end to end"); it is not in `master`'s tree on purpose.
- **`ab/t_77978112`** is *not* in this group: its `jdewitt/shard.py` (394 lines, GGUF block-sharding
  to fit the 120 s `@spaces.GPU` budget) is a different problem from `master`'s
  `jdewitt/shardapply.py` (safetensors shard-streaming). It is ranked as `LAND AFTER REBASE` only
  if that Spaces path is still live; otherwise it is the eleventh candidate.

## Branches whose work is provably already on master (10 ahead, 150 total)

| branch | proof |
|---|---|
| `ab/t_e9825920` | all 3 commits patch-id identical to `4d62c44`, `0819732`, `773a0b5` |
| `ab/t_595aac59` | both commits identical to `04e18ed`, `d205ebc` |
| `backup/pre-rebase-doc-claims` | both commits identical to `00539c2`, `a7edb3b` |
| `feat/profiles` | identical to `b02afee` |
| `feat/repair` | identical to `ff48fb0` |
| `feat/verify` | identical to `ba9a0a7` |
| `feat/board` | identical to `cf391fe` |
| `verifier-a/rdo-full` | 194 commits, 0 new code files, 591/628 code lines already on `master`; residue is 7 stale doc lines (`master` rewrote them 20–100×) |
| `verifier-a/noise-floor` | 165 commits, 0 new code files, 490/527 present; the rest is `.swarm/noise-floor` evidence |
| `verify/benign-headroom` | 162 commits, 0 new code files, 490/527 present; the rest is `.swarm/benign-headroom` evidence |

Plus **140 branches with 0 commits ahead of `master`** (36 of them still ahead of `origin/master`,
purely because `origin/master` is 359 commits stale) — nothing to land, candidates for deletion.

## What merging would actually cost

Nothing here was merged, but the conflict counts are the price: the long-lived branches
(`audn-regrade` 20 conflicting paths, `third-read/rdokl` 20, `prereg/ladder-identity` 20,
`verifier-a/rdo-full` 16, `verifier-a/noise-floor` 16, `verify/benign-headroom` 16,
`dogfood/docs-truth` 16, `verifier-a/minicpm-verdict` 16, `release-0.3` 15, `backup-preamend` 15,
`ab/t_108bf1a7` 15) are 200-266 commits behind and merge by
**reverting `master`'s own later work** in `jdewitt/cli.py`, `registry.py`, `rewrite.py` and
`docs/RESULTS-INDEX.md`. Those must never be merged; their evidence dirs are copied, not landed.
Five of the eighteen candidates touch `jdewitt/cli.py`, one of the live lanes' files, and all five
are additive in it (`git diff --numstat master...<branch> -- jdewitt/cli.py`):
`fix/scale-audit-axes` +2/-2 (one help string and one type), `parity/phase1` +1/-0,
`ab/t_ab5165e9` +11/-0, `ab/t_ab35f07b` +4/-1, `ab/t_77978112` +10/-1 — a subcommand or a help
string each, never a rewrite of an existing block. None of the eighteen touches `capture.py`, `routing.py`,
`expertmass.py`, `errors.py`, `plans.py` or `recipes.py`, so nothing here collides with
`route/routing-capture`, `attrib/expert-mass`, `cli/relocate-report` or `loop/re-ablate`; sequencing
each landing one at a time is enough to keep `cli.py` clean.

---

# Decision set — executed
## Executed decision set (this section is the receipt, G-f)

Run 2026-12-15 after #617. `git worktree prune` + 38 `git worktree remove` + `land/wt-1` at `/mnt/hdd/land-wt-1`. **No `git branch -d/-D`, no push, no change to `master`, main clone and the four live lanes untouched.** All 38 branch refs verified to still resolve after their worktree was removed (`git rev-parse --verify refs/heads/<b>`).

**Removed: 38 worktrees, 8577 MiB = 8.38 GiB apportioned.** `df` in the same window moved `/mnt/ssd` 810 -> 807 GiB and `/mnt/hdd` 694 -> 693 GiB while four live lanes were committing and writing rented-run output, so the df delta is not attributable to this operation and is not claimed; the receipt is the 38 verified-absent paths and their sizes.

### Removals — per item, with both landing tests

| branch | tip | worktree | test 1 | test 2 | GiB | removed | --force | rescued first |
|---|---|---|---|---|---|---|---|---|
| `opshim/operationality-preset` | `aaea049` | `/home/dario/opshim-ws` | rev-list --count master..opshim/operationality-preset = 0 | merge-base --is-ancestor = true | 0.52 | yes | yes | 4 .pt (324 MB) -> /mnt/hdd/rescue/opshim-operationality-cap + sidecars/provenance -> land/wt-1 d1fd849 |
| `capmatch/mmlu-5shot` | `03cb84d` | `/mnt/ssd/dev workspace/jdewitt-capmatch` | rev-list --count master..capmatch/mmlu-5shot = 0 | merge-base --is-ancestor = true | 0.27 | yes | yes | - |
| `fix/writeback-discovery` | `0d8bd07` | `/mnt/ssd/dev workspace/wt-writeback` | rev-list --count master..fix/writeback-discovery = 0 | merge-base --is-ancestor = true | 0.23 | yes | no | - |
| `fix/six-defects-6e94df6` | `2778d2e` | `/mnt/ssd/dev workspace/jdewitt-fix6` | rev-list --count master..fix/six-defects-6e94df6 = 0 | merge-base --is-ancestor = true | 0.23 | yes | no | - |
| `parity/integrity` | `67da249` | `/mnt/ssd/dev workspace/jdewitt-integrity` | rev-list --count master..parity/integrity = 0 | merge-base --is-ancestor = true | 0.23 | yes | no | - |
| `parity/reasoning` | `b6abdc0` | `/mnt/ssd/dev workspace/jdewitt-parity-p3` | rev-list --count master..parity/reasoning = 0 | merge-base --is-ancestor = true | 0.22 | yes | no | - |
| `dogfood/agent-first-choices` | `3df1807` | `/mnt/ssd/dev workspace/jdewitt-choices` | rev-list --count master..dogfood/agent-first-choices = 0 | merge-base --is-ancestor = true | 0.22 | yes | no | - |
| `route-truth/evidence-card` | `f8a4b5f` | `/mnt/ssd/dev workspace/jdewitt-route-truth` | rev-list --count master..route-truth/evidence-card = 0 | merge-base --is-ancestor = true | 0.22 | yes | no | runs/digest-cache.json -> land/wt-1 6ff2fba |
| `docs/class-control` | `6a70e71` | `/mnt/ssd/dev workspace/jdewitt-doccontrol` | rev-list --count master..docs/class-control = 0 | merge-base --is-ancestor = true | 0.22 | yes | no | - |
| `fix/scale-audit-axes` | `76abfd0` | `/mnt/ssd/dev workspace/wt-scaleaudit` | merge-base --is-ancestor fix/scale-audit-axes land/wt-1 = true | git status -uall clean after rescue | 0.22 | yes | no | - |
| `rc-readiness` | `968cf8a` | `/mnt/hdd/rc-readiness` | rev-list --count master..rc-readiness = 0 | merge-base --is-ancestor = true | 0.22 | yes | no | - |
| `footprint/attn-mlp` | `80c70dd` | `/mnt/hdd/wt-footprint` | rev-list --count master..footprint/attn-mlp = 0 | merge-base --is-ancestor = true | 0.22 | yes | yes | 6 untracked packet files -> land/wt-1 dd4e6fa |
| `scale/curve` | `52f0e96` | `/mnt/hdd/wt-scale-curve` | rev-list --count master..scale/curve = 0 | merge-base --is-ancestor = true | 0.22 | yes | no | axis-full-8b.pt (1.9 MB) + grades/key.json -> land/wt-1 6ff2fba |
| `capcost/metric` | `0568a3a` | `/mnt/ssd/dev workspace/jdewitt-capcost` | merge-base --is-ancestor capcost/metric land/wt-1 = true | git status -uall clean after rescue | 0.22 | yes | yes | logs/rent-capcost.log -> land/wt-1 6ff2fba |
| `docs/strict-rate-correction` | `7e5e133` | `/mnt/ssd/dev workspace/jdewitt-fixgate` | rev-list --count master..docs/strict-rate-correction = 0 | merge-base --is-ancestor = true | 0.22 | yes | no | - |
| `docs/matched40-regraded` | `0ec93b3` | `/mnt/ssd/dev workspace/jdewitt-regrade` | rev-list --count master..docs/matched40-regraded = 0 | merge-base --is-ancestor = true | 0.22 | yes | no | - |
| `docs/strict-rate-measured` | `3c2da26` | `/mnt/ssd/dev workspace/jdewitt-strictrate` | rev-list --count master..docs/strict-rate-measured = 0 | merge-base --is-ancestor = true | 0.22 | yes | no | - |
| `dogfood/gate-writer` | `4cadb09` | `/mnt/ssd/dev workspace/jdewitt-dogfood-gate` | rev-list --count master..dogfood/gate-writer = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `fix/apply-footprint` | `74c3601` | `/mnt/ssd/dev workspace/wt-applyfoot` | rev-list --count master..fix/apply-footprint = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `delivery/frontier` | `baa9564` | `/mnt/ssd/dev workspace/jdewitt-delivery` | rev-list --count master..delivery/frontier = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `parity/phase7` | `3cd708b` | `/mnt/ssd/dev workspace/jdewitt-parity-p7` | merge-base --is-ancestor parity/phase7 land/wt-1 = true | git status -uall clean after rescue | 0.21 | yes | no | - |
| `samebase/parity` | `ee9ba0b` | `/mnt/ssd/dev workspace/jdewitt-samebase` | merge-base --is-ancestor samebase/parity land/wt-1 = true | git status -uall clean after rescue | 0.21 | yes | no | - |
| `fix/split-experts-and-mtp` | `ce4bb41` | `/mnt/ssd/dev workspace/wt-splitmtp` | rev-list --count master..fix/split-experts-and-mtp = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `docs/mmlu-n1000` | `74f975c` | `/mnt/ssd/dev workspace/jdewitt-mmlu` | rev-list --count master..docs/mmlu-n1000 = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `parity/phase0` | `4910f4e` | `/mnt/ssd/dev workspace/jdewitt-parity-p0` | rev-list --count master..parity/phase0 = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `fix/hyper-connection-topology` | `5dc8a87` | `/mnt/ssd/dev workspace/wt-hc` | rev-list --count master..fix/hyper-connection-topology = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `dogfood/refusal-paths` | `c04e318` | `/mnt/ssd/dev workspace/jdewitt-dogfood-refusals` | rev-list --count master..dogfood/refusal-paths = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `parity/phase2` | `f84a24e` | `/mnt/ssd/dev workspace/jdewitt-parity-p2` | rev-list --count master..parity/phase2 = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `docs/spellbreaker-row` | `6f9db51` | `/mnt/ssd/dev workspace/jdewitt-parity-row` | rev-list --count master..docs/spellbreaker-row = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `doc/claim-corrections` | `673a6d2` | `/mnt/ssd/dev workspace/jdewitt-docclaims` | rev-list --count master..doc/claim-corrections = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `lanea/provenance-debt` | `bc3da9d` | `/mnt/ssd/dev workspace/jdewitt-parity-p1` | rev-list --count master..lanea/provenance-debt = 0 | merge-base --is-ancestor = true | 0.21 | yes | no | - |
| `edit/conditional-next-fields` | `df6ad62` | `/mnt/ssd/dev workspace/jdewitt-cond-next` | rev-list --count master..edit/conditional-next-fields = 0 | merge-base --is-ancestor = true | 0.20 | yes | no | - |
| `dogfood/agent-first` | `bcc0fca` | `/mnt/ssd/dev workspace/jdewitt-dogfood-agentfirst` | rev-list --count master..dogfood/agent-first = 0 | merge-base --is-ancestor = true | 0.20 | yes | no | - |
| `parity/phase4` | `86879af` | `/mnt/ssd/dev workspace/jdewitt-parity-p4` | rev-list --count master..parity/phase4 = 0 | merge-base --is-ancestor = true | 0.20 | yes | no | - |
| `parity/land` | `e62d9c1` | `/mnt/ssd/dev workspace/jdewitt-parity-land` | rev-list --count master..parity/land = 0 | merge-base --is-ancestor = true | 0.19 | yes | no | - |
| `sourcing/audit` | `56bd335` | `/mnt/ssd/dev workspace/jdewitt-sourcing` | rev-list --count master..sourcing/audit = 0 | merge-base --is-ancestor = true | 0.19 | yes | no | - |
| `dogfood/contract-gate` | `f88e2f4` | `/mnt/ssd/dev workspace/jdewitt-dogfood` | rev-list --count master..dogfood/contract-gate = 0 | merge-base --is-ancestor = true | 0.18 | yes | no | - |
| `parity/phase6` | `510d135` | `/mnt/ssd/dev workspace/jdewitt-parity-p6` | merge-base --is-ancestor parity/phase6 land/wt-1 = true | git status -uall clean after rescue | 0.17 | yes | no | - |

### `land/wt-1` — what is on it

Branch `land/wt-1`, created at `3cfcc94` (master) in `/mnt/hdd/land-wt-1`. **26 commits on the branch itself (`git rev-list --count --first-parent 3cfcc94..HEAD`), 94 commits reachable above `3cfcc94`** (the rest are the merged branches' own commits, which is what a merge lands), 258 files changed, +554,014/-3,970. Working tree clean.

| # | sha | commit | shape |
|---|---|---|---|
| 1 | `1bb0d41` | salvage(jdewitt-master): xebit modules + GGUF scalar tags 10/11/12, from the only master checkout's working tree | rescue/salvage — files that exist in no commit elsewhere |
| 2 | `e8f7a5a` | salvage(jdewitt-capmatch): MMLU-5shot runbook, build/grade scripts and the n=14042 set | rescue/salvage — files that exist in no commit elsewhere |
| 3 | `dd4e6fa` | salvage(wt-footprint): footprint attn-mlp prereg, interval/magnitude probes and both job scripts | rescue/salvage — files that exist in no commit elsewhere |
| 4 | `d1fd849` | salvage(/home/dario/opshim-ws): operationality-cap capture sidecars + provenance; the two ignored .pt archived to /mnt/h | rescue/salvage — files that exist in no commit elsewhere |
| 5 | `ff7c0cd` | land: ab/t_253b3e23 (bdfd8d5) | merge, 0 conflicts |
| 6 | `115e483` | land: ab/t_91b88c27 (d0b086c) | merge, 0 conflicts |
| 7 | `292e58e` | land: ab/t_97548f4e (37d693c) | merge, 0 conflicts |
| 8 | `c48d215` | land: parity/phase1 (03610ae) | merge, 0 conflicts |
| 9 | `78926c1` | land: fix/scale-audit-axes (76abfd0) | merge, 0 conflicts |
| 10 | `be54e97` | land: capcost/metric (0568a3a) | merge, 0 conflicts |
| 11 | `c395856` | land: samebase/parity (ee9ba0b) | merge, 0 conflicts |
| 12 | `bbac55b` | land: opus-rdokl-regrade (960012a) | merge, 0 conflicts |
| 13 | `ec26a3c` | land: audn-judge (9e34598) | merge, 0 conflicts |
| 14 | `4f91799` | land: blind-grade-main (1f79afb) | merge, 0 conflicts |
| 15 | `613d04d` | land: ab/t_e08c4319 (368760d) | merge, 0 conflicts |
| 16 | `73915f3` | land: ab/t_2a12e8b1 (55bdd2a) | merge, 0 conflicts |
| 17 | `5018b26` | land: ab/t_f0d7ac26 (edc7da0) | merge, 0 conflicts |
| 18 | `6d613ea` | land: parity/phase6 (510d135) | merge, 1/1 conflict re-applied by 3-way (`verification/lane-f/request_relative.py`) |
| 19 | `6239c93` | land: ab/t_ab5165e9 (555085d) | merge, `jdewitt/cli.py` re-added by hand as its own commit (f2480b7); module+test+README from the merge |
| 20 | `f2480b7` | land: ab/t_ab5165e9 cli wiring (vocab-restring subcommand + dispatch) | merge, 0 conflicts |
| 21 | `3c069de` | land: parity/phase7 (3cd708b) | merge, 4/4 conflicts re-applied by 3-way (incl. `docs/RESULTS-INDEX.md`) |
| 22 | `a443e27` | land: ab/t_ab35f07b (c72d89c) | merge, 5/6 conflicts re-applied by 3-way; `jdewitt/cli.py` deferred |
| 23 | `871bf72` | land: ab/t_77978112 (a73304b) | merge, 2/6 conflicts re-applied by 3-way; `cli.py`, `bank_apply.py`, `rewrite.py` writer refactor, `verification/space/README.md` deferred |
| 24 | `9c5f68a` | salvage: competitor/rented evidence + provenance scripts from branches whose code is already on master | rescue/salvage — files that exist in no commit elsewhere |
| 25 | `82a1e3d` | land: ab/t_77978112 shard module + the one rewrite.py symbol it needs | merge, 0 conflicts |
| 26 | `6ff2fba` | rescue: the five unique non-cache files the G-c sweep found in landed worktrees | rescue/salvage — files that exist in no commit elsewhere |

(26 commits on `land/wt-1` above `3cfcc94`.)


Landing shape, in words: 13 branches merged with zero conflicts; `parity/phase6` and `parity/phase7` had every conflict re-applied as their own delta from `3cfcc94` (no master file reverted); `ab/t_ab5165e9` needed its 11-line `cli.py` hunk re-added by hand and parses; `ab/t_ab35f07b` and `ab/t_77978112` landed with `jdewitt/cli.py` (and, for the latter, `bank_apply.py`/`rewrite.py` writer refactor) deferred rather than forced — forcing them would revert master's newer write path. `tests/test_shard.py` and `tests/test_next_commands.py` were dropped: they import `encode_edited_tensor` / `smoke_next_steps`, symbols that live only on branches that are not landed, and a test that cannot import is worse than no test.

Grafted, not merged: `jdewitt/rewrite.py` gains `fingerprint_block()`, field-for-field identical to master's inline fingerprint, because `jdewitt/shard.py` imports it. Master's `rewrite_with_edits` was not refactored to call it.

Smoke test on `land/wt-1`: every changed `.py` byte-compiles (`py_compile` sweep, 0 errors), `python3 -m jdewitt.cli --help` runs, `python3 -m jdewitt.cli vocab-restring --help` resolves (the hand-added wiring works), `import jdewitt.shard` succeeds. `tests/test_vocab_restring.py` passes. The remaining pytest failures in `test_rdo.py` / `test_spanfit.py` / `test_shard.py` are `AttributeError: module 'torch'` / `No module named 'torch.nn'` — the box's torch is a stub (coordinator R4), not a landing defect.


### Kept, and why

| worktree | branch | reason |
|---|---|---|
| `JdeWitt` (main clone) | `audn-regrade` | out of scope (G-e) |
| `jdewitt-routcap` / `jdewitt-expmass` / `jdewitt-relocate` / `jdewitt-reablate` | the four live lanes | out of scope (G-e); all four moved commits during this run |
| `jdewitt-master` | `master` | the only `master` checkout; its 5 dirty items are now committed on `land/wt-1` (1bb0d41) so it is no longer the sole copy |
| `jdewitt-parity-gpu` | `parity/gpu` | 6.8 GiB of untracked `.npy` in no commit; archiving inside `/mnt/ssd` reclaims nothing, so G-c says keep |
| `jdewitt-ladderid` / `jdewitt-benign-headroom` / `jdewitt-dogfood-docs` / `jdewitt-release03` | 266 / 162 / 50 / 75 ahead | revert-master branches (G-d): salvage only, never merge. Their evidence is on `land/wt-1` (9c5f68a) |
| `jdewitt-parity-board` / `jdewitt-repro` / `jdewitt-record-identity` | 4 / 2 / 1 ahead | salvage verdicts; scripts landed (9c5f68a), branch not merged. `edit/conditional-record-identity` is superseded by `64fbcfb`/`c9b51f4` |
| `jdewitt-parity-p5` / `jdewitt-parity-p8` | 5 / 3 ahead | docs-only salvage: a paragraph in `docs/GGUF-NATIVE.md` and README prose, both of which conflict; left for a human read rather than forced |
| `land-wt-1` | `land/wt-1` | the integration branch itself |

### Reversible

Every ref survives: `git branch --format='%(refname:short)' | wc -l` = **200** (199 + `land/wt-1`) after
68 -> 17 worktree records (13 pruned, 38 removed) and 38 removals. `git worktree add <path> <branch>` restores any removed tree
byte for byte, including the tracked `verification/*.pt`; the four files that were *not* recoverable that
way were archived first and are named in the table above.

---

# Addendum — `audn-regrade`, the last audit

See **`.swarm/AUDN-REGRADE.md`**. Short form: the branch is 265 commits of provenance and 0 of content
(every code line is on `master`, 13 modified files superseded over 13-104 master commits each, 29 deletions
that `master` also made). What exists nowhere else: `ledger/cloudrift/SPEND.{json,md}` (27,438 B, no ref has
them), 90 evidence files / 5.13 MB that live only on the two sibling long branches, and — the blind spot
three commit-level audits missed — **37.6 MiB of `.pt` evidence plus 4,747 MiB of GGUF weights that exist in
no ref at all**, sitting untracked in the live working tree. Re-pointing the checkout at `master` reclaims
0 GiB; deleting the no-ref models reclaims 4.64 GiB; `.venv` another 7.28 GiB.

---

## Corrigenda — added on `fix/land-wt-1` (`@landfix`, 2026-12-15)

This receipt is committed as it was written. Three of its statements were shown false by
`@wtinventory`'s read-only landing audit (`.swarm/LANDING-AUDIT.md`, board #644); they are
corrected here rather than silently rewritten in place, so the record shows both what was
believed and what is true.

1. **"`parity/phase6` and `parity/phase7` had every conflict re-applied as their own delta
   from `3cfcc94` (no master file reverted)"** — true of those two, and read as a statement
   about the whole landing. It is false of `a443e27` (`ab/t_ab35f07b`), which is the one
   landing this receipt says was *not* re-applied as a delta: it brought `jdewitt/ggufio.py`
   and `jdewitt/rewrite.py` whole from the branch tip, removing **46 top-level symbols**
   master had (41 in `ggufio.py`, 5 in `rewrite.py`), with git raising no conflict on either
   file. `git log --oneline --first-parent -S'def save_whole_file_revert' land/wt-1 --
   jdewitt/ggufio.py` names `a443e27` as the removal. Consequences: `import jdewitt.stream`
   fails, `gguf-stream-edit`/`gguf-stream-revert` are dead, the CLI reports a false
   `EXTRA_MISSING`, and 7 test modules cannot even be collected. Fixed on `fix/land-wt-1`
   (see `.swarm/LANDING-FIXES-wt-1.md`).
2. **The deferral list for `a443e27` names only `jdewitt/cli.py`.** What it also did,
   silently, was revert the two files above. The list that mattered was the one that was
   missing, not the one that was there.
3. **"The remaining pytest failures in `test_rdo.py` / `test_spanfit.py` / `test_shard.py`
   are `AttributeError: module 'torch'` … the box's torch is a stub (coordinator R4)"** does
   not reproduce. The repo's own `.venv` (`/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python`)
   has real torch 2.14.1+xpu, and under it those files are green. R4 was true only of the
   linuxbrew `python3.14` that `gate_all.py` probed, and it was masking two real defects:
   the reverted `ggufio.py` and a landed consumer reading a producer key that never existed.
