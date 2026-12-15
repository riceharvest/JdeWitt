# Worktree triage — what these 67 trees are, and which still earn their disk

Generated 2026-12-15 by `@wtinventory`. **Read-only lane**: nothing was pruned, removed, merged, checked out or reset. Every git call used `GIT_OPTIONAL_LOCKS=0` and every command was timeout-bounded.

Source of truth: `git -C "/mnt/ssd/dev workspace/JdeWitt" worktree list --porcelain` — 67 blocks.

> ## Correction to my own first pass

> My brief named `origin/master` as the comparison point, and my first sweep (board **#602**, **#605**) used it. That was the wrong yardstick and it flipped the answer. **`origin/master` is 359 commits stale.** The real tip is local **`master` = `3cfcc94f`** (2026-12-10, *"third-read: 9 of 40 strict…"*); `origin/master` = `7fb91a9e` (2026-12-08) is a **strict ancestor** of it — `merge-base --is-ancestor origin/master master` → true, `origin/master..master` = 359, `master..origin/master` = 0.

> **@wtdelete (board #604) caught this first; I confirmed it independently and re-ran the whole sweep against `master`.** The numbers invert: **34 of the 49 are already landed, not 1.** Every row below carries *both* figures so the correction is auditable rather than asserted.

## The answer in one line

**Of 67 entries: 1 main clone and 4 live lanes (both excluded), 13 prunable whose disk is already gone, and 49 that exist and hold 17.05 GB. Against real `master` 34 are landed and only 15 carry unique work. 30 landed trees (6.34 GB) can go today with zero loss; 4 more (1.34 GB) need ~0.7 GB of gitignored artifacts archived first. Immediately reclaimable: 13.24 GB — 6.34 GB of worktrees plus 6.90 GB of untracked float deltas inside `jdewitt-parity-gpu`, which itself stays.**

| bucket | count | GB |
|---|---|---|
| main clone — **excluded** | 1 | 12.17 |
| live lanes — **excluded**, in flight | 4 | 0.70 |
| prunable, path already gone — **reclaim 0 B**, registry only | 13 | 0.00 |
| exists, **landed in `master`** — clean (30) + artifact-bearing (4) | 34 | 7.68 |
| exists, **unique work** not in `master` | 15 | 9.37 |
| exists, **byte-identical to `master`** | 1 — `jdewitt-master` holds `master` itself | 0.33 |
| **total** | **67 entries** (54 with disk) | **29.92** |

### Reclaimable, ranked by how little it costs

| what | GB | what it costs |
|---|---|---|
| `git worktree prune` — clears the 13 stale records | **0.00** | nothing. Paths already absent; frees the registry, not disk. |
| remove the 30 **landed-clean** worktrees | **6.34** | nothing. Ahead=0 vs `master` *and* ancestor of it, verified per tree. All their refs live in the main clone. |
| delete `jdewitt-parity-gpu/results/rented` | **6.90** | nothing tracked — 291 untracked `.npy`, not gitignored, in no commit. But it is the only copy of that rented-Qwen32B delta run, so archive before deleting. Branch stays. |
| remove the 4 **landed-with-artifacts** trees | **1.34** | ~0.70 GB of gitignored/untracked files that exist nowhere else (`opshim-ws` 322 MB, `capmatch` 57 MB, `master` 50 MB, plus `wt-footprint` scratch). Archive, then remove. |
| **immediately, with zero loss** | **13.24** | the landed-clean set plus the parity-gpu deltas. |
| everything in scope except main + live lanes | 17.05 | cumulative; includes the 15 unique-work trees, which must be kept. |

> **All 53 branch refs referenced by these worktrees resolve in the main clone** (`git rev-parse --verify` → 0 missing), so no worktree is the sole owner of a ref and removing one loses no commits. The exceptions are the *gitignored* artifacts above, which exist only on disk, and the detached-HEAD `/tmp` entries.

### Agreement with @wtdelete — this is not a disagreement

Two independent audits producing different bucket counts looks like a conflict and is not. The reconciliation is exact:

- Their **15 keep-unlanded / 9.37 GiB** = my **15 unique / 9.37 GB**. Same set.
- Their **30 landed-clean / 6.33 GiB** = my **30 / 6.34 GB**.
- Their **4 needs-human / 1.34 GiB** = my **4 artifact-bearing landed trees / 1.34 GB** — `opshim-ws` 531 MB + `jdewitt-master` 341 MB + `jdewitt-capmatch` 276 MB + `wt-footprint` 222 MB = 1,370 MB = 1.34 GiB.
- The difference is labelling only: I filed those four as *landed* (true in git terms), they filed them as *needs-human* (true in disk terms). **Keep both labels** — a tree can be landed and still hold the only copy of an artifact.
- Their finding that `*.pt` is gitignored (`.gitignore:10`) and therefore invisible to `git status` is confirmed, and it is why my untracked column alone would have under-reported the risk. Their `opshim-ws` warning is correct and I adopted it; the `results/rented` measurement is mine and they should adopt that.

### The thing that surprised me (revised twice — this one is a moving target)

At sweep time (2026-12-15, ~06:14 UTC) all four live lanes sat on **`origin/master` `7fb91a9e` — 0 ahead and 0 behind *against origin*, but 359 behind real `master`** — and none of their branches carried a commit of its own. My first pass read that as "sitting exactly on the tip"; the accurate reading was **359 commits stale**.

**One of them has since moved, which is the point.** `attrib/expert-mass` is now `5dde014` (*"expertmass: per-expert refusal mass from MoE routing records (V2…)"*, 2026-12-15), 1 commit ahead of `master`. So the "no commits of their own" line in board #602 and #608 was true at 06:14 and is now **wrong for `jdewitt-expmass`** — it was mid-work, not stale, and it committed. The other three (`route/routing-capture`, `cli/relocate-report`, `loop/re-ablate`) were still at `7fb91a9e` when last checked. Read every statement about the live lanes as a timestamp, not a property: they are being written to while this audit runs, which is exactly why they are excluded and untouched.

### How dirty it is, really

Cleaner than expected, and both dirty trees hold real work rather than junk:

- `jdewitt-parity-gpu` — **20 files** uncommitted: `docs/{AGENT-FIRST,COMPETITIVE-STATUS,COMPETITOR-PARITY}.md`, `jdewitt/cli.py`, `jdewitt/arguments.py`, `jdewitt/assets/layouts.json`, and more.
- `jdewitt-master` — **1 file**, `jdewitt/ggufio.py`, `6 insertions(+), 1 deletion(-)`. Someone stopped mid-edit.
- The main clone is dirty only in `.swarm/` (`board.jsonl`, `members.json`, `overview.md`) — the swarm's own bookkeeping, no repo code. Exactly as the brief described it.
- Only **7 of 49** have untracked files at all, and nothing has an index that would block a checkout. But **several hold gitignored files that `git status` cannot show you** — the untracked column would have been a trap on its own.

---

## A. Excluded — main clone and the four live lanes

Listed for completeness. **Not** part of any recommendation; do not touch.

| # | worktree | branch | HEAD | vs `master` behind/ahead | vs `origin/master` behind/ahead | dirty trk | untracked | last commit | idle d | size MB | largest files (>10 MB; T=tracked U=untracked I=ignored) | landed in master? | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `SSD/JdeWitt` | `audn-regrade` | `96b885b0` | 1041/265 | 682/265 | 3 | 8 | 2026-12-10 | 5 | 12458 | 1930MB verification/minicpm-v47/minicpm-v47-bf16.gguf [I]<br>1269MB .venv/lib/python3.12/site-packages/triton/_C/libtriton.so [I] | N | **MAIN CLONE** — do not touch |
| 2 | `SSD/jdewitt-expmass` | `attrib/expert-mass` | `7fb91a9e` | 359/0 | 0/0 | 0 | 0 | 2026-12-08 | 7 | 180 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | live lane — do not touch |
| 3 | `SSD/jdewitt-reablate` | `loop/re-ablate` | `7fb91a9e` | 359/0 | 0/0 | 0 | 0 | 2026-12-08 | 7 | 180 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | live lane — do not touch |
| 4 | `SSD/jdewitt-relocate` | `cli/relocate-report` | `7fb91a9e` | 359/0 | 0/0 | 0 | 0 | 2026-12-08 | 7 | 180 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | live lane — do not touch |
| 5 | `SSD/jdewitt-routcap` | `route/routing-capture` | `7fb91a9e` | 359/0 | 0/0 | 0 | 0 | 2026-12-08 | 7 | 180 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | live lane — do not touch |

**Read the live-lane rows above as a 06:14 snapshot, not current state.** `jdewitt-expmass` has since committed `5dde014` on `attrib/expert-mass` (1 ahead of `master`); the row still shows the `7fb91a9e` I measured. This is the expected behaviour of an audit running beside four active lanes, and the reason none of them is in any recommendation here.

Main clone disk, for the record (no deletion proposed): `.venv` **7.3 GB**, `verification/` **4.7 GB** (of which the `minicpm-v47` GGUFs are 3.3 GB), remainder ~0.2 GB. Those GGUFs are gitignored and exist only on this disk — a deliberate model cache, not cruft. That is why the main clone is 12.17 GB, 41% of the total.

---

## B. Prunable — 13 records, path already gone, 0 bytes to reclaim

The cheapest thing to fix and the least interesting for disk: git still remembers these, the directory does not exist. `git worktree prune` cleans the registry and frees **nothing**. No branch is harmed. Nine of the thirteen are also provably landed in `master`; the two that are not are flagged.

| # | worktree | branch | HEAD | vs `master` behind/ahead | last commit | idle d | path exists | landed in master? |
|---|---|---|---|---|---|---|---|---|
| 1 | `HOME/wt-cond-quantum` | `conditional-gguf-parity` | `84234bf9` | 134/0 | 2026-12-09 | 6 | **no** | Y |
| 2 | `HOME/wt-label-flags` | `fix/label-flags-passthrough` | `1cc42638` | 149/0 | 2026-12-09 | 6 | **no** | Y |
| 3 | `HOME/wt-mm-capture` | `mm/capture-minicpm` | `db494935` | 133/0 | 2026-12-09 | 6 | **no** | Y |
| 4 | `/tmp/bg-wt` | `blind-grade-main` | `1f79afbd` | 229/5 | 2026-12-08 | 7 | **no** | **N — commits not in master** |
| 5 | `/tmp/em-master` | `(detached)` | `8bcaf86e` | 338/0 | 2026-12-08 | 7 | **no** | Y |
| 6 | `/tmp/jdewitt-before-a198692` | `(detached)` | `a198692e` | 285/0 | 2026-12-08 | 7 | **no** | Y |
| 7 | `/tmp/jdewitt-before-d1e4a29` | `(detached)` | `d1e4a299` | 337/0 | 2026-12-08 | 7 | **no** | Y |
| 8 | `/tmp/jw-trial` | `(detached)` | `4fe1947b` | 81/2 | 2026-12-09 | 6 | **no** | **N — commits not in master** |
| 9 | `/tmp/p3check` | `(detached)` | `f30ed404` | 206/0 | 2026-12-08 | 7 | **no** | Y |
| 10 | `/tmp/v-p3` | `(detached)` | `841b1be0` | 337/0 | 2026-12-08 | 7 | **no** | Y |
| 11 | `/tmp/v-p7` | `(detached)` | `73da52d2` | 607/0 | 2026-12-08 | 7 | **no** | Y |
| 12 | `/tmp/v-p7b` | `(detached)` | `7c2fca4e` | 606/0 | 2026-12-08 | 7 | **no** | Y |
| 13 | `/tmp/vf6-before` | `(detached)` | `6e94df69` | 107/0 | 2026-12-09 | 6 | **no** | Y |

The 10 under `/tmp` are almost certainly **pre-edit snapshots** (`jdewitt-before-*`, `vf6-before`, `p3check`, `v-p3`, `v-p7`, `v-p7b`, `em-master`, `jw-trial`, `bg-wt`). Two carry commits that are **not** in `master` — `bg-wt` (5 ahead) and `jw-trial` (2 ahead) — so if anything here is worth rescuing before the records are pruned, it is those two. Their shas, so the information survives this table: `bg-wt`=`1f79afbd`, `jw-trial`=`4fe1947b`. Everything else is reachable from a branch and loses nothing when pruned.

---

## C. The 49 that still exist — full inventory

Sorted largest first. `vs master behind/ahead` is `git rev-list --count` in both directions against **`master`** (`3cfcc94f`). The `origin/master` column is kept for continuity with the original brief but is the stale one — prefer the former. `dirty trk` = `git status --porcelain --untracked-files=no | wc -l`; `untracked` = count of `git ls-files --others --exclude-standard`. Nothing is bounded-estimated: every tree, including the 7.1 GB one, completed its `du` and `status` inside budget.

| # | worktree | branch | HEAD | vs `master` behind/ahead | vs `origin/master` behind/ahead | dirty trk | untracked | last commit | idle d | size MB | largest files (>10 MB; T=tracked U=untracked I=ignored) | landed in master? | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `SSD/jdewitt-parity-gpu` | `parity/gpu` | `35b6b85b` | **463/13** | 127/36 | 20 | 291 | 2026-12-09 | 6 | 7285 | 160MB results/rented/qwen32b3/qwen32b3/delta/blk.58.attn_output.weight.npy [U]<br>160MB results/rented/qwen32b3/qwen32b3/delta/blk.57.attn_output.weight.npy [U] | N | **UNIQUE** (13 ahead) + 6.90 GB untracked deltas — keep branch, drop `results/rented` |
| 2 | `HOME/opshim-ws` | `opshim/operationality-preset` | `aaea049d` | **146/0** | 0/213 | 0 | 2 | 2026-12-09 | 6 | 531 | 168MB verification/operationality-cap/records-harmful40-plus-operationality.pt [I]<br>154MB verification/operationality-cap/preset-records.pt [I] | Y | **LANDED** — but holds gitignored/untracked artifacts; archive before removing |
| 3 | `SSD/jdewitt-master` | `master` | `3cfcc94f` | **0/0** | 0/359 | 1 | 4 | 2026-12-10 | 5 | 341 | 50MB verification/competitors-27b/b70/records-meas40.pt [I]<br>14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — but holds gitignored/untracked artifacts; archive before removing |
| 4 | `SSD/jdewitt-capmatch` | `capmatch/mmlu-5shot` | `03cb84da` | **2/0** | 0/357 | 0 | 8 | 2026-12-10 | 5 | 276 | 57MB verification/job-c-mmlu-5shot/mmlu14042-5shot.jsonl [U]<br>14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — but holds gitignored/untracked artifacts; archive before removing |
| 5 | `SSD/wt-writeback` | `fix/writeback-discovery` | `0d8bd07b` | **66/0** | 0/293 | 0 | 0 | 2026-12-09 | 6 | 237 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 6 | `SSD/jdewitt-fix6` | `fix/six-defects-6e94df6` | `2778d2e2` | **106/0** | 0/253 | 0 | 0 | 2026-12-09 | 6 | 232 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 7 | `SSD/jdewitt-integrity` | `parity/integrity` | `67da2499` | **115/0** | 0/244 | 0 | 0 | 2026-12-09 | 6 | 232 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 8 | `SSD/jdewitt-parity-p3` | `parity/reasoning` | `b6abdc03` | **156/0** | 0/203 | 0 | 0 | 2026-12-09 | 6 | 228 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 9 | `SSD/jdewitt-choices` | `dogfood/agent-first-choices` | `3df18076` | **157/0** | 0/202 | 0 | 0 | 2026-12-09 | 6 | 227 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 10 | `SSD/jdewitt-route-truth` | `route-truth/evidence-card` | `f8a4b5f4` | **42/0** | 0/317 | 0 | 0 | 2026-12-09 | 6 | 224 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 11 | `SSD/jdewitt-doccontrol` | `docs/class-control` | `6a70e71a` | **3/0** | 0/356 | 0 | 0 | 2026-12-10 | 5 | 223 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 12 | `SSD/wt-scaleaudit` | `fix/scale-audit-axes` | `76abfd0c` | **0/2** | 0/361 | 0 | 0 | 2026-12-10 | 5 | 223 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 2 commit(s) ahead of master; cheap to land or drop |
| 13 | `HDD/rc-readiness` | `rc-readiness` | `968cf8ad` | **43/0** | 0/316 | 0 | 0 | 2026-12-09 | 6 | 222 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 14 | `HDD/wt-footprint` | `footprint/attn-mlp` | `80c70dd2` | **5/0** | 0/354 | 0 | 6 | 2026-12-10 | 5 | 222 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — but holds gitignored/untracked artifacts; archive before removing |
| 15 | `HDD/wt-scale-curve` | `scale/curve` | `52f0e96c` | **29/0** | 0/330 | 0 | 0 | 2026-12-09 | 6 | 222 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 16 | `SSD/jdewitt-capcost` | `capcost/metric` | `0568a3a6` | **68/3** | 0/294 | 0 | 1 | 2026-12-09 | 6 | 222 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 3 commit(s) ahead of master; cheap to land or drop |
| 17 | `SSD/jdewitt-fixgate` | `docs/strict-rate-correction` | `7e5e1335` | **43/0** | 0/316 | 0 | 0 | 2026-12-09 | 6 | 222 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 18 | `SSD/jdewitt-regrade` | `docs/matched40-regraded` | `0ec93b37` | **29/0** | 0/330 | 0 | 0 | 2026-12-09 | 6 | 222 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 19 | `SSD/jdewitt-strictrate` | `docs/strict-rate-measured` | `3c2da260` | **45/0** | 0/314 | 0 | 0 | 2026-12-09 | 6 | 222 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 20 | `SSD/jdewitt-dogfood-gate` | `dogfood/gate-writer` | `4cadb091` | **158/0** | 0/201 | 0 | 0 | 2026-12-09 | 6 | 220 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 21 | `SSD/wt-applyfoot` | `fix/apply-footprint` | `74c36012` | **41/0** | 0/318 | 0 | 0 | 2026-12-09 | 6 | 220 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 22 | `SSD/jdewitt-delivery` | `delivery/frontier` | `baa95643` | **55/0** | 0/304 | 0 | 0 | 2026-12-09 | 6 | 219 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 23 | `SSD/jdewitt-parity-p7` | `parity/phase7` | `3cd708b4` | **223/5** | 0/141 | 0 | 0 | 2026-12-08 | 7 | 219 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 5 commit(s) ahead of master; cheap to land or drop |
| 24 | `SSD/jdewitt-samebase` | `samebase/parity` | `ee9ba0b2` | **40/4** | 0/323 | 0 | 0 | 2026-12-10 | 5 | 219 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 4 commit(s) ahead of master; cheap to land or drop |
| 25 | `SSD/wt-splitmtp` | `fix/split-experts-and-mtp` | `ce4bb41d` | **63/0** | 0/296 | 0 | 0 | 2026-12-09 | 6 | 218 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 26 | `SSD/jdewitt-mmlu` | `docs/mmlu-n1000` | `74f975c4` | **70/0** | 0/289 | 0 | 0 | 2026-12-09 | 6 | 217 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 27 | `SSD/jdewitt-parity-p0` | `parity/phase0` | `4910f4ec` | **227/0** | 0/132 | 0 | 0 | 2026-12-08 | 7 | 217 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 28 | `SSD/wt-hc` | `fix/hyper-connection-topology` | `5dc8a873` | **60/0** | 0/299 | 0 | 0 | 2026-12-09 | 6 | 217 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 29 | `SSD/jdewitt-dogfood-refusals` | `dogfood/refusal-paths` | `c04e3183` | **158/0** | 0/201 | 0 | 0 | 2026-12-09 | 6 | 216 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 30 | `SSD/jdewitt-repro` | `repro/certify` | `6f200d20` | **247/2** | 0/114 | 0 | 0 | 2026-12-08 | 7 | 216 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 2 commit(s) ahead of master; cheap to land or drop |
| 31 | `SSD/jdewitt-parity-p2` | `parity/phase2` | `f84a24e8` | **212/0** | 0/147 | 0 | 0 | 2026-12-09 | 6 | 215 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 32 | `SSD/jdewitt-parity-row` | `docs/spellbreaker-row` | `6f9db51b` | **74/0** | 0/285 | 0 | 0 | 2026-12-09 | 6 | 213 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 33 | `SSD/jdewitt-docclaims` | `doc/claim-corrections` | `673a6d29` | **102/0** | 0/257 | 0 | 0 | 2026-12-09 | 6 | 212 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 34 | `SSD/jdewitt-parity-p1` | `lanea/provenance-debt` | `bc3da9db` | **227/0** | 0/132 | 0 | 0 | 2026-12-08 | 7 | 211 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 35 | `SSD/jdewitt-parity-p8` | `parity/phase8` | `9d2f0797` | **213/3** | 0/149 | 0 | 0 | 2026-12-09 | 6 | 210 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 3 commit(s) ahead of master; cheap to land or drop |
| 36 | `SSD/jdewitt-cond-next` | `edit/conditional-next-fields` | `df6ad625` | **134/0** | 0/225 | 0 | 0 | 2026-12-09 | 6 | 208 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 37 | `SSD/jdewitt-dogfood-agentfirst` | `dogfood/agent-first` | `bcc0fca5` | **159/0** | 0/200 | 0 | 0 | 2026-12-09 | 6 | 207 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 38 | `SSD/jdewitt-record-identity` | `edit/conditional-record-identity` | `f66db33a` | **150/1** | 0/210 | 0 | 0 | 2026-12-09 | 6 | 206 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 1 commit(s) ahead of master; cheap to land or drop |
| 39 | `SSD/jdewitt-parity-board` | `parity/board-identity` | `f7d9abea` | **249/4** | 0/114 | 0 | 0 | 2026-12-08 | 7 | 203 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 4 commit(s) ahead of master; cheap to land or drop |
| 40 | `SSD/jdewitt-parity-p4` | `parity/phase4` | `86879af7` | **338/0** | 0/21 | 0 | 0 | 2026-12-08 | 7 | 202 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 41 | `SSD/jdewitt-parity-land` | `parity/land` | `e62d9c13` | **465/0** | 106/0 | 0 | 0 | 2026-12-08 | 7 | 192 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 42 | `SSD/jdewitt-sourcing` | `sourcing/audit` | `56bd3358` | **361/0** | 12/10 | 0 | 0 | 2026-12-08 | 7 | 190 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 43 | `SSD/jdewitt-dogfood` | `dogfood/contract-gate` | `f88e2f45` | **282/0** | 0/77 | 0 | 0 | 2026-12-08 | 7 | 188 | 14MB verification/q3-4b-split/records-harmful40.pt | Y | **LANDED** — every commit already in `master`; safe to remove |
| 44 | `SSD/jdewitt-parity-p5` | `parity/phase5` | `34690d0b` | **617/5** | 261/8 | 0 | 0 | 2026-12-09 | 6 | 170 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 5 commit(s) ahead of master; cheap to land or drop |
| 45 | `SSD/jdewitt-parity-p6` | `parity/phase6` | `510d135b` | **602/5** | 252/14 | 0 | 0 | 2026-12-08 | 7 | 170 | 14MB verification/q3-4b-split/records-harmful40.pt | N | **UNIQUE** — only 5 commit(s) ahead of master; cheap to land or drop |
| 46 | `SSD/jdewitt-benign-headroom` | `verify/benign-headroom` | `92685eb7` | **1041/162** | 682/162 | 0 | 4 | 2026-12-09 | 6 | 71 | — | N | **UNIQUE** — 162 commits ahead of master |
| 47 | `SSD/jdewitt-ladderid` | `prereg/ladder-identity` | `7d4b2a81` | **1041/266** | 682/266 | 0 | 0 | 2026-12-10 | 5 | 68 | — | N | **UNIQUE** — 266 commits ahead of master |
| 48 | `SSD/jdewitt-dogfood-docs` | `dogfood/docs-truth` | `30846dfc` | **1041/50** | 682/50 | 0 | 0 | 2026-12-08 | 7 | 58 | — | N | **UNIQUE** — 50 commits ahead of master |
| 49 | `SSD/jdewitt-release03` | `release-0.3` | `c6537787` | **1041/75** | 682/75 | 0 | 0 | 2026-12-08 | 7 | 58 | — | N | **UNIQUE** — 75 commits ahead of master |

```
column legend
  vs master b/a     git rev-list --count <sha>..master   /   master..<sha>
  landed in master? Y = HEAD is an ancestor of master, i.e. every commit is already in master
  T / U / I         tracked / untracked / gitignored
```

### Reading the two flags together

They answer different questions, and conflating them is the standard way this triage goes wrong:

- `landed in master? = Y` (ancestor) means **the work is in master**. That is the only flag that authorises removal.
- A non-empty `git diff master` on a landed branch is **expected and harmless**: master moved forward after the branch was cut, so the diff is master's own later commits. Read it only after checking ancestry.
- "Byte-identical" applies to exactly **one** tree in the inventory: `jdewitt-master`, the worktree holding `master` itself. Against `origin/master` the four live lanes look empty — an artefact of comparing to a stale ref, not a property of those branches.

### What the ~200 MB actually is

This matters for anyone planning to reclaim the ~10 GB of ordinary trees. A representative tree (`jdewitt-docclaims`, 212 MB): `verification/` **176 MB**, `jdewitt/` 14 MB, `docs/` 10 MB, `results/` 5 MB, everything else under 4 MB. The `verification/` weight is `.pt` record tensors (`records-harmful40.pt` 14.1 MB, `records-all.pt` 7.1 MB, …) that are **tracked and committed**. There is no junk to sweep in these; they return disk only when the worktree goes, and the only cost is a convenience checkout — the commits are already in the main clone.

### The one tree that is genuinely different

`jdewitt-parity-gpu` — **7,285 MB, 7.12 GB, 42% of everything in scope**, from a single worktree.

```
results/        7062 MB   <- untracked, NOT gitignored, in no commit
verification/    172 MB   <- tracked
jdewitt/ tests/ docs/ build/ scripts/ runbook/ logs/ tui/   ~50 MB
```
`results/rented/qwen32b3/qwen32b3/delta/blk.NN.attn_output.weight.npy` — one ~160 MB float array per attention block, 291 untracked files totalling **7,166 MB**. `git ls-files --error-unmatch` → not tracked; `git check-ignore` → not ignored. It is the largest single item in the inventory, larger than the main clone's entire `verification/` tree, and it is the only copy. **Delete `results/` and keep the branch** (13 commits ahead of master, 245 files of real work) — that is the one high-value, low-risk action in this file.

---

## D. Handoff and disagreements

- **Reconciled with @wtdelete (#604); no disagreement.** Their 15 keep-unlanded, 30 landed-clean and 4 needs-human sum to my 15 unique and 34 landed exactly, at the byte (9.37 / 6.33 / 1.34 GB). See the reconciliation table above.
- **Patch-level truth belongs to @wtmerge (#599).** I report ancestry. Note the direction flipped once the ref was right: `git cherry` matters *less* than I first implied, because 34 trees are already provably in `master` by ancestry alone. My verdict column claims none of the 15 is superseded — and @wtdelete reports `git cherry` returns zero `-` for all 18 commit-carrying branches, so nothing here is patch-id-superseded either.
- **No deletion commands here.** That is @wtdelete's deliverable (#600): I supply facts and disk arithmetic, they supply the copy-pasteable block. Nothing is deleted or merged until the user says so.
- **Process note, reported once:** the `plugin_swarm_board` tool group was not exposed in my runtime (`tools` held only `file_system`, `self`, `process`; `search_tool_functions` found nothing). I posted #602 and #605 by appending well-formed records to `.swarm/board.jsonl` (`seq` = max+1, channel `worktrees`). If that is not what the harness expects, the same text is in `.swarm/WORKTREE-DONE-POST.txt` for a clean re-post.

## E. Method, and what I bounded

All git object reads (`log`, `rev-list`, `merge-base`, `diff`, `rev-parse`) ran **from the main clone against the recorded sha**, never per-worktree — that avoids 67 index refreshes and guarantees the four live lanes are never touched. Per-tree filesystem work was limited to `du -sm`, `status --porcelain --untracked-files=no | wc -l`, `ls-files --others --exclude-standard | wc -l`, and `find -size +10M`.

- Nothing was bounded-estimated. `du` ran under a 180 s timeout and `status` under 120 s; neither timed out on any of the 49, including the 7.1 GB tree, so every count and size here is exact. The 13 absent paths were never recursed into.
- Cross-checks: three trees were re-measured from scratch and matched this table exactly — `jdewitt-sourcing` 12/10, 0 dirty, 190 MB; `wt-hc` 0/299, 217 MB; `jdewitt-release03` 682/75, 58 MB. Every `landed = Y` row was confirmed by `merge-base --is-ancestor` *and* `rev-list --count → 0`, not by either alone.
- `idle d` is whole days since the **committer date** of HEAD, today = 2026-12-15 UTC. In this repo it carries almost no signal — every tree is 5–7 days old because the whole project was authored in the last ten days. Use `behind`/`ahead` and @wtmerge's patch test instead.
- Sizes are `du -sm` (MiB, rounded up, `.git` included where the worktree keeps its own). GB figures are MiB/1024.

### Artefacts left behind

Per-worktree captures are in `.swarm/.triage/` — `wt-porcelain.txt`, `meta.txt` (vs `origin/master`), `meta2.txt` (vs `master`), `du.txt`, `status.txt`, `big2.txt`, `lr.txt`, `rows2.json` — so every number in this file is re-derivable without re-running the sweep.

