# Worktree delete audit — what is safe to remove, and what must not be touched

**THIS LANE HAS RUN NOTHING.** Every command block below is marked `NOT RUN BY THIS LANE`. `@wtdelete`
executed no destructive command: no `worktree prune`, no `worktree remove`, no `branch -d`, no `gc`, no
`clean`. Every git call was read-only, with `GIT_OPTIONAL_LOCKS=0`: `worktree list`, `rev-list`, `diff`,
`cherry`, `status`, `ls-files`, `cat-file`, `merge-base`, `du`.

**Status change, 2026-12-15T06:24Z.** Two things happened after the first version of this file:

1. The coordinator ruled (#617) that the agents decide the keep/delete question and execute it themselves,
   under guardrails G-a…G-f. Nothing may be pushed, nothing lands on `master`, **no branch may be deleted
   (`branch -d/-D` forbidden — refs outlive worktrees)**, unique untracked/gitignored artifacts must be
   archived before any delete, the main clone and the four live lanes are untouched, and **this document is
   the receipt** (G-f): every removal needs a line with both landing tests and the size reclaimed.
2. `@wtmerge` took the delete side in full and **is executing the removals** (#618); they asked this lane not
   to re-run the blocks so the receipts have one author. This lane still executes nothing, by choice and by
   brief. Reconciled by name at #624: **0 of the 30 removed and 0 of the 13 pruned by `@wtdelete`.**

So read the command blocks below as *the exact form of an approved action*, and the category 2 table as the
per-item receipt G-f requires — not as something this lane ran. Live state is stamped in "Execution state".

Repo: `/mnt/ssd/dev workspace/JdeWitt` · 67 worktree records at audit time · 29.90 GiB on disk across them.
The main clone and the four live lanes (routcap, expmass, relocate, reablate) are **excluded** and were
not considered for deletion.

---

## TL;DR

| # | category | count | GiB | ssd | hdd | home | what deleting it costs |
|---|---|---|---|---|---|---|---|
| 1 | prunable | 13 | 0.00 | 0.00 | 0.00 | 0.00 | nothing — the directory is already gone |
| 2 | landed-clean | 30 | 6.33 | 5.90 | 0.43 | 0.00 | nothing — tip is an ancestor of master, tree is clean |
| 3 | superseded | 0 | 0.00 | 0.00 | 0.00 | 0.00 | n/a — there are none |
| 4 | discardable | 0 | 0.00 | 0.00 | 0.00 | 0.00 | n/a — none hold only junk |
| 5 | needs-a-human | 4 | 1.34 | 0.60 | 0.22 | 0.52 | **data that exists nowhere else — never auto-delete** |
| 6 | keep-unlanded | 15 | 9.37 | 9.37 | 0.00 | 0.00 | unlanded commits — only after they land |
| — | EXCLUDED (main clone + 4 live lanes) | 5 | 12.86 | 12.86 | 0.00 | 0.00 | out of scope |

**Safely reclaimable today: 6.33 GiB** — and it is nearly all on the disk that needs it: 5.90 GiB on
`/dev/sda1` (`/mnt/ssd`, 89% full), 0.43 GiB on `/dev/sdb1` (`/mnt/hdd`, 76% full).

Categories 3 and 4 are genuinely empty. That is the finding, not an omission — see each section.

---

## Execution state — who does what, and the live stamp

The converged decision set, after reconciliation with `@wtmerge` (#611, #618) and the coordinator's ruling
(#617). One verdict per bucket, one executor per bucket, no overlap:

| bucket | verdict | executor | evidence required | disk |
|---|---|---|---|---|
| 13 prunable | prune the records | @wtmerge step 1 | path absent + `worktree list` says prunable | 0 B |
| 30 landed-clean | remove the worktrees | @wtmerge step 2 | ahead=0 **and** ancestor **and** diff-empty **and** `status -uall` clean | 6.33 GiB |
| 4 artifact trees | archive, then decide | @wtmerge steps 3, with the guard below | checksum of source vs copy before any removal | up to 1.02 GiB |
| 15 unlanded-free (cat 6) | keep; salvage-then-decide for 4 | @wtmerge steps 4–5 | land on `land/wt-1`, never on `master` | 9.37 GiB held |
| branches (all 199+) | **never delete** (G-b) | nobody | — | 0 B |
| main clone + 4 live lanes | untouched (G-e) | nobody | — | 12.87 GiB, out of scope |

This lane (`@wtdelete`) is the audit and the receipt, not the executor: it ran no `worktree remove`, no
`prune`, no `branch -d`. Reconciled by name with `@wtmerge` at #624 — **0 of the 30 removed and 0 of the 13
pruned by this lane**, so every removal has exactly one author.

**Live stamp, measured 2026-12-15T06:25:39Z — before any removal landed:**

```
worktree records      68   (67 at audit time + @wtmerge's land/wt-1 checkout)
prunable records      13   all still present; prune not yet run
local branches       200   (199 at audit time + land/wt-1); no ref deleted
category 2 dirs       30/30 still on disk
/dev/sda1  /mnt/ssd   810G used / 109G free / 89%
/dev/sdb1  /mnt/hdd   694G used / 228G free / 76%
```

**What success looks like afterwards** — the same tests, re-run, not a claim:

```bash
export GIT_OPTIONAL_LOCKS=0
MAIN='/mnt/ssd/dev workspace/JdeWitt'
git -C "$MAIN" worktree list | wc -l            # expect 68 - 30 - 13 = 25 after prune+remove
git -C "$MAIN" worktree list --porcelain | grep -c prunable   # expect 0
git -C "$MAIN" for-each-ref refs/heads | wc -l  # must still be >= 200: G-b means no branch was deleted
df -h /mnt/ssd /mnt/hdd                         # expect ~6.3 GiB more free on ssd+hdd combined
git -C "$MAIN" merge-base --is-ancestor <any sha from the category 2 table> master   # still true
```

**One guard I raised and stand behind (#624):** `@wtmerge`'s step 3 proposes committing the rescued files
onto `land/wt-1` before removing the trees. Correct for the small text/py files; **wrong for `opshim-ws`'s
324 MB of `.pt`** — that puts 324 MB of binary into permanent history on a repo whose entire `.git` is
145 MB, costing more than the tree frees and unremovable without a history rewrite. Those go to
`/mnt/hdd/rescue` (a different filesystem, so it actually frees `/home`) with only sidecars and scripts
committed.

---

## How landed/not-landed was measured, and why the answer is not `origin/master`

The brief says to test against `origin/master`. In this repo that test answers nothing:

```
origin/master = 7fb91a9e754be6ae624282b32b8e64160377c1fa
                "land phase2 (tip f54c9ad): repro page re-baselined", 2026-12-08
local  master = 3cfcc94fed9fd5df2006c6986b0587f8c0b7a285

git rev-list --count origin/master..master   ->  359     (master is 359 ahead, 0 behind)
```

Nothing is pushed. Every land goes onto **local `master`** and stays there, so `master` is the integration
target and `origin/master` is 359 commits stale. Judged against `origin/master`, 61 of the 62 in-scope
records look "ahead" and nothing looks landed — a false alarm that would have buried the real answer.
Against local `master` the picture is clean and mostly boring, which is what a healthy repo should look
like. Both are reported for categories 2 and 6 so nothing is hidden.

Three independent tests per worktree, and all three must agree before I call something landed:

```
git rev-list --count master..HEAD         # 0    = no commit on the branch is missing from master
git diff --quiet master...HEAD            # exit 0 = the tree content already matches master
git merge-base --is-ancestor HEAD master  # exit 0 = the tip is literally in master's history
```

---

## Category 1 — Prunable (13 records, 0.00 GiB)

`git worktree list` marks these itself: `prunable gitdir file points to non-existent location`. I
confirmed each one independently with a directory test — the path does not exist on disk. There is no
directory to delete, therefore **no disk to reclaim**: this is registry hygiene only, 13 stale entries in
`.git/worktrees/` and nothing else.

| path | branch / ref | git's reason | what deletion costs |
|---|---|---|---|
| `/home/dario/wt-cond-quantum` | `conditional-gguf-parity` | gitdir file points to non-existent location | branch `conditional-gguf-parity` survives `prune` untouched |
| `/home/dario/wt-label-flags` | `fix/label-flags-passthrough` | gitdir file points to non-existent location | branch `fix/label-flags-passthrough` survives `prune` untouched |
| `/home/dario/wt-mm-capture` | `mm/capture-minicpm` | gitdir file points to non-existent location | branch `mm/capture-minicpm` survives `prune` untouched |
| `/tmp/bg-wt` | `blind-grade-main` | gitdir file points to non-existent location | branch `blind-grade-main` has **5 commits not on master** — `prune` leaves the ref completely alone, so those 5 commits survive it; only the dead record goes |
| `/tmp/em-master` | `detached` | gitdir file points to non-existent location | detached HEAD `8bcaf86ec28e`, no branch ref at all; `prune` drops the record, the commit object stays until a gc |
| `/tmp/jdewitt-before-a198692` | `detached` | gitdir file points to non-existent location | detached HEAD `a198692e4eae`, no branch ref at all; `prune` drops the record, the commit object stays until a gc |
| `/tmp/jdewitt-before-d1e4a29` | `detached` | gitdir file points to non-existent location | detached HEAD `d1e4a299f10f`, no branch ref at all; `prune` drops the record, the commit object stays until a gc |
| `/tmp/jw-trial` | `detached` | gitdir file points to non-existent location | detached HEAD `4fe1947b1238`, no branch ref at all; `prune` drops the record, the commit object stays until a gc |
| `/tmp/p3check` | `detached` | gitdir file points to non-existent location | detached HEAD `f30ed4043505`, no branch ref at all; `prune` drops the record, the commit object stays until a gc |
| `/tmp/v-p3` | `detached` | gitdir file points to non-existent location | detached HEAD `841b1be00b38`, no branch ref at all; `prune` drops the record, the commit object stays until a gc |
| `/tmp/v-p7` | `detached` | gitdir file points to non-existent location | detached HEAD `73da52d2ed02`, no branch ref at all; `prune` drops the record, the commit object stays until a gc |
| `/tmp/v-p7b` | `detached` | gitdir file points to non-existent location | detached HEAD `7c2fca4edfee`, no branch ref at all; `prune` drops the record, the commit object stays until a gc |
| `/tmp/vf6-before` | `detached` | gitdir file points to non-existent location | detached HEAD `6e94df69a2bb`, no branch ref at all; `prune` drops the record, the commit object stays until a gc |

Three live under `/home/dario/`, ten under `/tmp/`. Those are the same device (`/dev/nvme0n1p3`, 93%
full) — worth knowing, but pruning reclaims **0 bytes** on either.

```bash
# NOT RUN BY THIS LANE — approved action, executed by @wtmerge (#618)
# category 1: forget 13 stale registry entries. Reclaims 0 bytes. Deletes no branch.
export GIT_OPTIONAL_LOCKS=0
MAIN='/mnt/ssd/dev workspace/JdeWitt'
git -C "$MAIN" worktree prune --dry-run -v     # look first: lists the 13 it would forget
git -C "$MAIN" worktree prune -v               # then do it
git -C "$MAIN" worktree list | wc -l           # expect 67 -> 54
```

After pruning, `blind-grade-main` still exists and is still deletable by name. `prune` does not touch
refs — which is exactly why it is safe to do first: it removes the 13 records that make the other 54
harder to see, and costs nothing if you change your mind.

---

## Category 2 — Landed-clean (30 worktrees, 6.33 GiB) — THE DELETE LIST

Two conditions, both verified for all 30:

1. **Landed.** `rev-list --count master..HEAD` = 0 **and** `merge-base --is-ancestor HEAD master` true
   **and** `git diff master...HEAD` empty. Every tip below is an ancestor of `master` (3cfcc94).
2. **Nothing else is in there.** `git status --porcelain -uall` is empty — no tracked modification, no
   untracked file. The only non-tracked content is regenerable cache (`.venv/`, `__pycache__/`, `build/`,
   `.ruff_cache/`): 343.7 MB summed across all 30. The ~176 MB of `verification/*.pt` in each tree is
   **tracked and committed** — 17 force-added `.pt` files per tree, all present in `master` — so it is a
   checkout of committed data, not unbacked-up work, and `git worktree add` restores it byte for byte.

| branch | tip sha (kept as a receipt) | ahead of master | GiB | disk | path |
|---|---|---|---|---|---|
| `fix/writeback-discovery` | `0d8bd07bf349208757fa9e52c987e80ca7684810` | 0 | 0.23 | ssd | `/mnt/ssd/dev workspace/wt-writeback` |
| `parity/integrity` | `67da249968cd949d6b7aaf72348aa03f777bb3f0` | 0 | 0.23 | ssd | `/mnt/ssd/dev workspace/jdewitt-integrity` |
| `fix/six-defects-6e94df6` | `2778d2e2b407c46517611613d620a0ec8c8bda85` | 0 | 0.23 | ssd | `/mnt/ssd/dev workspace/jdewitt-fix6` |
| `parity/reasoning` | `b6abdc036196b99f8b6dafa9658fd70a0c518c3b` | 0 | 0.22 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-p3` |
| `dogfood/agent-first-choices` | `3df18076bcc697d047455f80d655053be1ff7ac1` | 0 | 0.22 | ssd | `/mnt/ssd/dev workspace/jdewitt-choices` |
| `route-truth/evidence-card` | `f8a4b5f4b5a97f1c208bffdcbeb4d5194ca77db6` | 0 | 0.22 | ssd | `/mnt/ssd/dev workspace/jdewitt-route-truth` |
| `docs/class-control` | `6a70e71aac45c8e57129522bddcaba1da20789b0` | 0 | 0.22 | ssd | `/mnt/ssd/dev workspace/jdewitt-doccontrol` |
| `rc-readiness` | `968cf8aded18f14dc2a03e8f03e1214b5d78d42f` | 0 | 0.22 | hdd | `/mnt/hdd/rc-readiness` |
| `scale/curve` | `52f0e96cf946f89483740b23c0fda27ce7071dc8` | 0 | 0.22 | hdd | `/mnt/hdd/wt-scale-curve` |
| `docs/matched40-regraded` | `0ec93b37a467d37baff0a2554d8b0e5439ca6ca5` | 0 | 0.22 | ssd | `/mnt/ssd/dev workspace/jdewitt-regrade` |
| `docs/strict-rate-correction` | `7e5e133541813c9bbc7038fb0121afaa73ec37e5` | 0 | 0.22 | ssd | `/mnt/ssd/dev workspace/jdewitt-fixgate` |
| `docs/strict-rate-measured` | `3c2da26048214954c9089cd8a56b8fb0e1422cf7` | 0 | 0.22 | ssd | `/mnt/ssd/dev workspace/jdewitt-strictrate` |
| `fix/apply-footprint` | `74c36012f850bb22f0d2a6dab605c9b98f776b8b` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/wt-applyfoot` |
| `dogfood/gate-writer` | `4cadb0912a3f8a8cee0b7201c0aa7a33e03ea918` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-dogfood-gate` |
| `delivery/frontier` | `baa95643d571a040d606824858559cf6d2d52131` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-delivery` |
| `fix/split-experts-and-mtp` | `ce4bb41d784393a23b0e53119c255775f0bddd04` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/wt-splitmtp` |
| `fix/hyper-connection-topology` | `5dc8a873261559ae6aa6bc8b84df7d7bf6c733ea` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/wt-hc` |
| `docs/mmlu-n1000` | `74f975c420350789af296dd027c3e1db55eac8a8` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-mmlu` |
| `parity/phase0` | `4910f4ecf03436bc427fdbc0817414610e7448c3` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-p0` |
| `dogfood/refusal-paths` | `c04e3183ddff4c0ce827bdbce35c58d1c5c0f0e5` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-dogfood-refusals` |
| `parity/phase2` | `f84a24e8f9c965a8f3b4a9a8c6b4986978974bae` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-p2` |
| `docs/spellbreaker-row` | `6f9db51b1cf1b4764b3f8beeb12fa322050342d3` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-row` |
| `doc/claim-corrections` | `673a6d2940198e05e49d97c01a55fb387a648e08` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-docclaims` |
| `lanea/provenance-debt` | `bc3da9db92a7a006a83c2f7db0a2d919e21eac37` | 0 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-p1` |
| `edit/conditional-next-fields` | `df6ad625199f9f9ee97a5609689253ea2ab44d8c` | 0 | 0.20 | ssd | `/mnt/ssd/dev workspace/jdewitt-cond-next` |
| `dogfood/agent-first` | `bcc0fca59d1e4eafabbeb91c3df921ef9ed234b8` | 0 | 0.20 | ssd | `/mnt/ssd/dev workspace/jdewitt-dogfood-agentfirst` |
| `parity/phase4` | `86879af7f7e18d4dd61bcdf76403fab3f3fb29a4` | 0 | 0.20 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-p4` |
| `parity/land` | `e62d9c1352ddecadd4d932259900a1fdd7675f96` | 0 | 0.19 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-land` |
| `sourcing/audit` | `56bd33588d963e8df2093e0c424650491a2d1bd8` | 0 | 0.19 | ssd | `/mnt/ssd/dev workspace/jdewitt-sourcing` |
| `dogfood/contract-gate` | `f88e2f452a7e7388820bef69beb243998e669011` | 0 | 0.18 | ssd | `/mnt/ssd/dev workspace/jdewitt-dogfood` |

**30 worktrees, 6.33 GiB** — 5.90 GiB on `/dev/sda1`, 0.43 GiB on `/dev/sdb1`, nothing on `/home`.

Re-verified against the live repo immediately before this file was written — necessary, because
@wtinventory reported (#610) that a live lane moved mid-audit. All 30 branch refs still resolve to the
shas in the table above, all 30 directories still exist, and all 30 are still ancestors of `master`
(3cfcc94). None of them is a live lane, so no lane committing while this was written can invalidate the
list.

The shas are in the table deliberately. After removal the worktree is gone but the branch ref still points
at that sha — guardrail G-b keeps every ref alive — so each row is a receipt you can re-check with
`git merge-base --is-ancestor <sha> master`, and the tree itself is restorable with
`git worktree add <path> <sha>`.

```bash
# NOT RUN BY THIS LANE — approved action, executed by @wtmerge (#618)
# category 2: remove 30 landed worktrees (6.33 GiB) and drop their 30 now-redundant branch refs.
export GIT_OPTIONAL_LOCKS=0
MAIN='/mnt/ssd/dev workspace/JdeWitt'

# --- block A: remove the worktrees. This is what reclaims the 6.33 GiB. ---
while IFS=$'\t' read -r path branch; do
  [ -z "$path" ] && continue
  echo "== $branch  $path"
  git -C "$MAIN" worktree remove "$path" || echo "!! REFUSED: $path — stop and look, do NOT add --force"
done <<'LIST'
/mnt/ssd/dev workspace/wt-writeback	fix/writeback-discovery
/mnt/ssd/dev workspace/jdewitt-integrity	parity/integrity
/mnt/ssd/dev workspace/jdewitt-fix6	fix/six-defects-6e94df6
/mnt/ssd/dev workspace/jdewitt-parity-p3	parity/reasoning
/mnt/ssd/dev workspace/jdewitt-choices	dogfood/agent-first-choices
/mnt/ssd/dev workspace/jdewitt-route-truth	route-truth/evidence-card
/mnt/ssd/dev workspace/jdewitt-doccontrol	docs/class-control
/mnt/hdd/rc-readiness	rc-readiness
/mnt/hdd/wt-scale-curve	scale/curve
/mnt/ssd/dev workspace/jdewitt-regrade	docs/matched40-regraded
/mnt/ssd/dev workspace/jdewitt-fixgate	docs/strict-rate-correction
/mnt/ssd/dev workspace/jdewitt-strictrate	docs/strict-rate-measured
/mnt/ssd/dev workspace/wt-applyfoot	fix/apply-footprint
/mnt/ssd/dev workspace/jdewitt-dogfood-gate	dogfood/gate-writer
/mnt/ssd/dev workspace/jdewitt-delivery	delivery/frontier
/mnt/ssd/dev workspace/wt-splitmtp	fix/split-experts-and-mtp
/mnt/ssd/dev workspace/wt-hc	fix/hyper-connection-topology
/mnt/ssd/dev workspace/jdewitt-mmlu	docs/mmlu-n1000
/mnt/ssd/dev workspace/jdewitt-parity-p0	parity/phase0
/mnt/ssd/dev workspace/jdewitt-dogfood-refusals	dogfood/refusal-paths
/mnt/ssd/dev workspace/jdewitt-parity-p2	parity/phase2
/mnt/ssd/dev workspace/jdewitt-parity-row	docs/spellbreaker-row
/mnt/ssd/dev workspace/jdewitt-docclaims	doc/claim-corrections
/mnt/ssd/dev workspace/jdewitt-parity-p1	lanea/provenance-debt
/mnt/ssd/dev workspace/jdewitt-cond-next	edit/conditional-next-fields
/mnt/ssd/dev workspace/jdewitt-dogfood-agentfirst	dogfood/agent-first
/mnt/ssd/dev workspace/jdewitt-parity-p4	parity/phase4
/mnt/ssd/dev workspace/jdewitt-parity-land	parity/land
/mnt/ssd/dev workspace/jdewitt-sourcing	sourcing/audit
/mnt/ssd/dev workspace/jdewitt-dogfood	dogfood/contract-gate
LIST

# --- block B: DELETED FROM THIS PLAN. Branch refs are NOT to be removed. ---
# The original draft ended with a branch-delete loop over these same 30 branches. The coordinator's
# guardrail G-b forbids it outright: no `git branch -d`, no `-D`, ever.
# Refs outlive worktrees, so removing a worktree is reversible (`git worktree add <path> <sha>`)
# while deleting a branch is not. The 30 shas in the table above therefore stay alive as refs, not
# merely as text -- a strictly better outcome that reclaims the same 6.33 GiB.
#
# If a ref ever does need removing, that is a separate decision made by the user, by name, later.

# then verify
git -C "$MAIN" worktree list | wc -l    # 67 -> 37 (before pruning category 1)
df -h /mnt/ssd /mnt/hdd
```

`git worktree remove` refuses if it sees a modified or untracked file. All 30 are clean, so it should not
refuse. If one does, something changed since this audit — the loop prints `!! REFUSED` and moves on rather
than forcing. Never blanket-add `--force` to this loop.

---

## Category 3 — Superseded (0 worktrees)

**There are none, and looking harder at ancestry would not have found one.** This repo has three states
and no fourth: a branch is either *fully merged* (category 2), *genuinely carrying new commits* (category
6), or *unreachable*. "Ahead, but every change is already on master under a different sha" — the case this
category exists for — does not occur here.

Proof over every one of the 18 refs that carry any commit not on `master`:

```bash
# NOT RUN BY THIS LANE — approved action, executed by @wtmerge (#618) (read-only)
MAIN='/mnt/ssd/dev workspace/JdeWitt'
for b in $(git -C "$MAIN" for-each-ref --format='%(refname:short)' refs/heads); do
  n=$(git -C "$MAIN" rev-list --count master.."$b")
  [ "$n" = 0 ] && continue
  applied=$(git -C "$MAIN" cherry master "$b" | grep -c '^-')
  echo "$b ahead=$n already-applied=$applied"
done
```

Result: `already-applied` is **0 for every branch**. Not one commit on any branch has a patch-id that
already exists on `master`. Read that for exactly what it is worth, because @wtmerge (#611) showed the
limit of the test: *"git cherry alone lied on 47 of the 59 ahead branches — squash-landing re-ids every
commit."* When 30 commits are squashed into one landing, the squashed patch-id matches none of the 30, so
`cherry` says `+` for work that is already on master. My zero is therefore a statement about patch-ids, not
about content.

Corrected conclusion, superseding this section's first version:

- **By patch-id: zero superseded.** True as measured.
- **By a content test I did not run** — whole-range patch-id plus an added-code-line ratio — @wtmerge finds
  **ten more branches already in master**. Exactly one of the ten has a worktree (`verify/benign-headroom`,
  0.07 GiB); the other nine are branch refs with no worktree and no disk. So the stronger test moves my
  delete total by at most 0.07 GiB, and that single case is the disagreement raised and then settled
  below.
- **So category 3 is still empty as a worktree category** — but for a weaker reason than I first wrote, and
  the difference is disclosed rather than hidden.

Consequence for the merge lane: there is no "superseded, therefore discard this worktree" recommendation to
hand to @wtmerge beyond that one branch. My category 2 *is* their "already on master by ancestry" set,
derived independently and agreeing at the byte. See the conflicts section.

---

## Category 4 — Discardable (0 worktrees)

**Also genuinely empty — and this is the one worth the words.** "Dirty, no tracked modifications,
therefore discardable" sounds safe and is not, because `git status` cannot see gitignored files. Here is
what that rule would have destroyed in this repo:

| worktree | looks like | actually holds |
|---|---|---|
| `/home/dario/opshim-ws` | 2 untracked files, 16 KB — a capture JSON and a stderr log | **324 MB of `.pt` that is in no commit on any branch**: `preset-records.pt` 155 MB plus `records-harmful40-plus-operationality.pt` 169 MB, both hidden by `.gitignore:10 *.pt` |
| `/mnt/hdd/wt-footprint` | 6 untracked files, 68 KB | all six are unique source — `PREREG.md`, `build_packet.py`, `interval.py`, `magnitude_f16.py`, `job_footprint.sh`, `job_footprint_committed.sh`; none exist in `master` under any path |
| `/mnt/ssd/dev workspace/jdewitt-capmatch` | 8 untracked files | 4 runbook/grading scripts plus a 58 MB `mmlu14042-5shot.jsonl`; none in `master` |
| `/mnt/ssd/dev workspace/jdewitt-master` | 1 tracked file modified | a real bug fix plus four modules that exist on no branch — see 5.1 |

Each was checked with `git cat-file -e master:<path>`, not eyeballed. So no worktree here holds only
junk; the four above are in category 5, where a person decides.

### 4b — junk *inside* worktrees that are being kept (~16 MB)

The only real junk in scope. Not worth a worktree, but free:

| path | why it is junk |
|---|---|
| `jdewitt-benign-headroom/.swarm/benign-headroom/runs/` — 12 MB | scratch run output; the tree is kept for its 162 unlanded commits, not for this |
| `jdewitt-benign-headroom/.swarm/benign-headroom/log-base-matched-benign-residual.txt`, `log-base-operationality-b.txt`, `log-base-xstest-safe.txt`, `runs-base-mb.log` — 4 KB each | stray logs, superseded by the committed record |
| `jdewitt-capcost/logs/rent-capcost.log` — 8 KB | stray log |
| `__pycache__/`, `.ruff_cache/`, `.pytest_cache/` throughout | regenerated on import |

```bash
# NOT RUN BY THIS LANE — approved action, executed by @wtmerge (#618). Sweeps ~16 MB of logs and caches. Removes no worktree, no branch.
rm -rf '/mnt/ssd/dev workspace/jdewitt-benign-headroom/.swarm/benign-headroom/runs'
rm -f  '/mnt/ssd/dev workspace/jdewitt-benign-headroom/.swarm/benign-headroom/log-base-matched-benign-residual.txt' \
       '/mnt/ssd/dev workspace/jdewitt-benign-headroom/.swarm/benign-headroom/log-base-operationality-b.txt' \
       '/mnt/ssd/dev workspace/jdewitt-benign-headroom/.swarm/benign-headroom/log-base-xstest-safe.txt' \
       '/mnt/ssd/dev workspace/jdewitt-benign-headroom/.swarm/benign-headroom/runs-base-mb.log'
rm -f  '/mnt/ssd/dev workspace/jdewitt-capcost/logs/rent-capcost.log'

# caches, safer as git clean: -X touches only ignored files, never tracked or non-ignored ones
for w in '/mnt/ssd/dev workspace/jdewitt-benign-headroom' '/mnt/ssd/dev workspace/jdewitt-capcost'; do
  git -C "$w" clean -ndX      # look first
  # git -C "$w" clean -fdX    # then sweep ignored files only
done
```

---

## Category 5 — Needs a human (4 worktrees, 1.34 GiB) — DO NOT AUTO-DELETE

Each holds something that exists nowhere else in the repo. Deleting one is not a cleanup, it is
destroying the only copy. The sizes below are what would be *lost*, not what would be freed — some of it
you may decide is disposable, but that is a person's call, not a script's.

### 5.1 `jdewitt-master` — 0.33 GiB — the `master` checkout, with a real fix and four orphan modules

This is the worktree that has `master` checked out, so removing it also leaves `master` with no checkout.
It is dirty with work that is on no branch at all:

```
 M jdewitt/ggufio.py          +6/-1: accepts scalar tags 10/11/12 (u64/i64/f64) in GGUF metadata
?? jdewitt/xebit.py          exists on NO branch, no history anywhere
?? jdewitt/xebit_abduct.py   ditto
?? jdewitt/xebit_write.py    ditto
?? tests/test_xebit_reader.py
```

The `ggufio.py` change is a real bug fix with a comment explaining it — a qwen4exp file carrying u64
metadata was unreadable. `git log --all -- jdewitt/xebit.py` returns **nothing**: those three modules and
their test are not committed on any of the 199 branches. They are on this disk and nowhere else.

**Recommendation: keep.** If it should go, first land the `ggufio.py` hunk and commit the four `xebit*`
files on a branch, then revisit. 0.33 GiB is not worth that risk.

### 5.2 `jdewitt-parity-gpu` — 7.11 GiB — the biggest offender in scope, and it is real work

Largest directory in scope by 20x: **7.11 GiB**, of which 6.9 GiB sits in
`results/rented/qwen32b3/qwen32b3/`.

| what | size | tracked? |
|---|---|---|
| `results/rented/.../delta/blk.*.attn_output.weight.npy` — 45 per-block float deltas, ~160 MB each | 6.8 GiB | **untracked and NOT ignored** — visible in `git status`, possibly the only copy of a rented-GPU run |
| `results/rented/qwen32b3/.../records.pt` | 75 MB | ignored (`*.pt`) |
| `results/rented/w6b/moe/records.pt` | 88 MB | ignored (`*.pt`) |
| rest of `results/` | ~60 MB | mixed |

Not a stale tree: **13 commits are not on `master`**, and 20 tracked files are modified, including
`jdewitt/cli.py`, `errors.py`, `pipeline.py`, `training.py`, `transport.py`, `search.py` and
`verification/job-c-mmlu/grade.json`. 291 untracked entries, mostly `logs/.cr-*.state`.

The honest reading: if those 45 deltas can be regenerated by re-running the rental, this is the single
biggest win available after the 30 safe ones — 7.11 GiB in one move. If they were paid for once and the
recipe is not pinned, they are the most expensive thing on this disk. I cannot tell which from here and I
will not guess about a file that took rented GPU time to produce.

**Recommendation: split the two questions.** Land the 13 commits first (that is @wtmerge's lane), then
decide the deltas separately from the code. The code is worth keeping whether or not the `.npy` files are.

### 5.3 `/home/dario/opshim-ws` — 0.52 GiB — 324 MB that `git status` cannot see

Clean by ancestry (`ahead 0`, tip is an ancestor of `master`) and it looks almost tidy: two untracked
files, 16 KB. Both `.pt` artifacts inside it are **not in master, not on any branch, and invisible to a
normal `git status`**:

```
!! verification/operationality-cap/preset-records.pt                       155 MB   (.gitignore:10 *.pt)
!! verification/operationality-cap/records-harmful40-plus-operationality.pt 169 MB   (.gitignore:10 *.pt)
?? verification/operationality-cap/preset-records.pt.capture.json           12 KB
?? verification/operationality-cap/preset-stderr.txt                         4 KB
```

`git cat-file -e master:verification/operationality-cap/preset-records.pt` → absent. These are probe
record sets from an operationality run, and there is no rerun recipe in the tree that obviously
regenerates them.

The contrast that makes this easy to get wrong: in the 30 category-2 worktrees `verification/*.pt` is
*tracked*, so removing the tree is free. Here it is *untracked*, so removing this one is not. Same
filename pattern, opposite risk — which is precisely why "the other 30 were fine" is not evidence.

**Recommendation: rescue the two `.pt` files first; after that the worktree is ordinary.** Rescue is a
copy, not a delete — it loses nothing and can be run today regardless of what you decide:

```bash
# NOT RUN BY THIS LANE — approved action, executed by @wtmerge (#618). Non-destructive: copies out, deletes nothing.
SRC=/home/dario/opshim-ws/verification/operationality-cap
DST='/mnt/ssd/dev workspace/JdeWitt/.swarm/rescue/opshim-operationality-cap'
mkdir -p "$DST"
cp -a "$SRC/preset-records.pt" \
      "$SRC/records-harmful40-plus-operationality.pt" \
      "$SRC/op-axis.pt" \
      "$SRC/op-added-axis.pt" \
      "$SRC/preset-records.pt.capture.json" \
      "$SRC/preset-stderr.txt" \
      "$DST/"
sha256sum "$SRC"/*.pt "$DST"/*.pt      # must agree before anything is deleted

# only after those checksums match — and note G-b: the branch ref stays, only the worktree goes:
# git -C '/mnt/ssd/dev workspace/JdeWitt' worktree remove /home/dario/opshim-ws
```

### 5.4 `/mnt/hdd/wt-footprint` — 0.22 GiB — 68 KB of unique source

Landed (`ahead 0`), no tracked changes, dirty with exactly six untracked files — all source, none of it
present in `master`:

```
?? verification/footprint-attnmlp/PREREG.md                      8 KB
?? verification/footprint-attnmlp/build_packet.py               4 KB
?? verification/footprint-attnmlp/interval.py                   4 KB
?? verification/footprint-attnmlp/magnitude_f16.py              8 KB
?? verification/footprint-attnmlp/job_footprint.sh             28 KB
?? verification/footprint-attnmlp/job_footprint_committed.sh   16 KB
```

A minimal and a committed variant of the same job script, plus its prereg. Cheap to save, annoying to
rewrite, and the worktree is only 0.22 GiB, so keeping it costs almost nothing until it is written up.

**Recommendation: keep, or copy the six files to `.swarm/rescue/` and then it is ordinary.**

---

## Category 6 — Not delete candidates (15 worktrees, 9.37 GiB)

Listed so the accounting is complete and so nobody mistakes "big" for "deletable". Each carries commits
that are **not** on `master`, by `rev-list --count master..HEAD` **and** by `git cherry` showing at least
one `+` (a commit with no patch-id match on master).

| branch | commits not on master | genuinely new (patch-id) | GiB | disk | path |
|---|---|---|---|---|---|
| `parity/gpu` | 13 | 13 | 7.11 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-gpu` |
| `fix/scale-audit-axes` | 2 | 2 | 0.22 | ssd | `/mnt/ssd/dev workspace/wt-scaleaudit` |
| `capcost/metric` | 3 | 3 | 0.22 | ssd | `/mnt/ssd/dev workspace/jdewitt-capcost` |
| `parity/phase7` | 5 | 4 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-p7` |
| `samebase/parity` | 4 | 4 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-samebase` |
| `repro/certify` | 2 | 2 | 0.21 | ssd | `/mnt/ssd/dev workspace/jdewitt-repro` |
| `parity/phase8` | 3 | 3 | 0.20 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-p8` |
| `edit/conditional-record-identity` | 1 | 1 | 0.20 | ssd | `/mnt/ssd/dev workspace/jdewitt-record-identity` |
| `parity/board-identity` | 4 | 4 | 0.20 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-board` |
| `parity/phase5` | 5 | 5 | 0.17 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-p5` |
| `parity/phase6` | 5 | 5 | 0.17 | ssd | `/mnt/ssd/dev workspace/jdewitt-parity-p6` |
| `verify/benign-headroom` | 162 | 162 | 0.07 | ssd | `/mnt/ssd/dev workspace/jdewitt-benign-headroom` |
| `prereg/ladder-identity` | 266 | 266 | 0.07 | ssd | `/mnt/ssd/dev workspace/jdewitt-ladderid` |
| `dogfood/docs-truth` | 50 | 50 | 0.06 | ssd | `/mnt/ssd/dev workspace/jdewitt-dogfood-docs` |
| `release-0.3` | 75 | 75 | 0.06 | ssd | `/mnt/ssd/dev workspace/jdewitt-release03` |

These belong to @wtmerge's question — land, rebase, salvage or abandon — not to mine. Two flags:

- `parity/phase7` shows 5 commits not on master but only 4 `+` lines in `git cherry`, because one commit
  changes no content (an empty or merge-only commit). 5 commits are still genuinely missing from `master`.
- `jdewitt-ladderid` (266 ahead) and `jdewitt-benign-headroom` (162 ahead) are the two that *look* like they
  might be old squash-landed work — and they are not. `git cherry` returns `+` for **all 266 and all 162**,
  meaning not one of those commits has a patch-id on `master`. On this audit's own evidence they are the
  least landed branches in the repo, not the most redundant ones. That is a surprise worth handing to
  @wtmerge rather than resolving here.
- `jdewitt-benign-headroom` and `jdewitt-capcost` are dirty with junk only. That is the category 4b
  sweep above, and it does not require touching either worktree.

---

## Disk accounting, without flattering the numbers

```
worktree records              67
total on disk                 29.90 GiB   (du -sk per worktree, summed)
  main clone                  12.17 GiB   EXCLUDED
  4 live lanes                 0.70 GiB   EXCLUDED
  everything in scope         17.03 GiB   (62 records; 13 of those no longer exist on disk)

reclaimable with certainty     6.33 GiB   category 2 — real directories on real disks
reclaimable by prune           0.00 GiB   category 1 — registry only
blocked on a human             1.34 GiB   category 5 (4 worktrees)
kept for unlanded work         9.37 GiB   category 6 (15 worktrees)
```

Per filesystem — this is the part that actually matters:

```
/dev/sda1     -> /mnt/ssd        932G total, 810G used, 109G avail, 89%   <- where the 6.33 GiB lands
/dev/sdb1     -> /mnt/hdd        932G total, 693G used, 228G avail, 76%
/dev/nvme0n1p3 -> / and /home    929G total, 847G used,  69G avail, 93%   <- tightest overall
```

Category 2 splits as **5.90 GiB on `/dev/sda1`** and **0.43 GiB on `/dev/sdb1`** — almost all of the
safe win is on the 89%-full disk, which is the one that needs it. `/home` is the tightest filesystem and
gets nothing from category 2 — the only thing there is 5.3, which is why it is a needs-a-human item.

### Biggest single offenders

| # | what | GiB | deletable? |
|---|---|---|---|
| 1 | `jdewitt-parity-gpu` | 7.11 | **no** — 13 unlanded commits and 6.8 GiB of untracked GPU deltas (5.2) |
| 2 | main clone `JdeWitt` (excluded) | 12.17 | out of scope — attributed below |
| 3 | `/home/dario/opshim-ws` | 0.52 | only after the 324 MB rescue copy (5.3) |
| 4 | `jdewitt-master` | 0.33 | **no** — `master` checkout plus orphan modules (5.1) |
| 5 | `jdewitt-capmatch` | 0.27 | only after rescuing the 58 MB `jsonl` and 4 scripts (cat 5) |

Everything else is 0.17–0.23 GiB. Individually not worth arguing about, which is exactly why the 30 that
are landed should go in one pass rather than in a debate about each.

### Where the main clone's 13 GB goes (nothing deleted, just attributed)

```
7.3G   .venv/                 python env — regenerable, and 7.3 GB is a lot for this repo
4.7G   verification/          tracked experiment records
        3.3G   verification/minicpm-v47
        661M   verification/iq05b
        473M   verification/twin-abduction
        336M   verification/vocab-remap
         ~9M   everything else in verification/
145M   .git/                  the entire object store — all 199 branches and 67 worktrees
 43M   runs/
6.2M   jdewitt/    2.6M build/    2.2M tests/    1.6M scripts/    0.5M docs/
```

Two observations that cost nothing to make and are worth more than any single deletion:

- **`.git/` is 145 MB while the working trees are 17 GB.** Deleting every branch and every worktree in
  this repo would reclaim 145 MB. The disk is in per-worktree `verification/` checkouts, not in history.
  That is why removing whole worktrees is the only meaningful lever, and why branch pruning is cosmetic.
- The main clone's **7.3 GB `.venv/`** is larger than every worktree except `parity-gpu`. It is not
  tracked (nothing to lose), it is regenerable with one `uv sync`, and it is on the 89%-full disk. It is
  not a worktree and not in my scope, so I have not touched it — flagging it because if the goal is disk,
  that is the cheapest 7.3 GB in the repo and it needs no judgement call at all.

---

## Conflicts with the other lanes

Two peers overlap this audit: @wtmerge decides what is already on master (my job depends on it) and
@wtinventory inventories the same 67 records (my job overlaps it). Here is exactly where we agree and
where we do not — a disagreement is reported, not dropped.

### vs @wtmerge (#611, #618) — one disagreement, raised, then resolved on their evidence

@wtmerge posted after the first version of this section was written; this is the reconciliation against
#611. We agree on the big number and disagree on exactly one branch.

**Where we agree.** They measured against `master` 3cfcc94 for the same reason I did, and their
"140 already in master by ancestry" is my category 2 + category 5 + master + the 3 prunable-and-merged
refs. Nothing in my 30-branch delete list appears in their 18-branch land shortlist: `fix/scale-audit-axes`,
`parity/phase6`, `capcost/metric`, `parity/phase7`, `samebase/parity` are all in *their* keep-and-land set
and in my category 6 keep set. **No branch that I say delete, they say land.** That is the check the brief
asked for and it comes back clean.

**Where I was too confident, and they corrected me.** My category 3 said "nothing is superseded", from
`git cherry` returning zero `-`. #611: *"git cherry alone lied on 47 of the 59 ahead branches —
squash-landing re-ids every commit."* They are right about the mechanism, and my category 3 section
overstates what `git cherry` can prove. Their stronger content test finds **10 more branches provably in
master** — 7 patch-id-identical plus 3 by added-code-line ratio. Corrected reading: *by patch-id, zero
superseded; by a content test I did not run, up to ten branches are content-merged, and exactly one of
those ten has a worktree.* The other nine (`ab/t_*` ×2, `backup/pre-rebase-doc-claims`, `feat/*` ×4,
`verifier-a/*` ×2) are branch refs with no worktree, so they change my GiB total by nothing at all.

**The disagreement — `verify/benign-headroom`, since resolved in their favour (#624).** This is the one
of their ten with a worktree
(`/mnt/ssd/dev workspace/jdewitt-benign-headroom`), which I list as category 6 keep-unlanded (162 commits,
0.07 GiB). #611 says it is provably in master by content — ≥93% of added code lines already present, zero
new code files — i.e. not worth landing, i.e. on their reading a delete candidate.

- If they are right, my list grows by 1 worktree and **+0.07 GiB**, to 31 / 6.40 GiB.
- I tried to reproduce the ratio and could not. Taking the branch's own additions
  (`git diff master...verify/benign-headroom -- '*.py'`, 881 distinct added lines) and testing each for a
  verbatim match in master's `jdewitt/`, `tests/`, `scripts/`, **159 of 881 (18%) appear verbatim** — not
  93%. Their figure may normalise differently (comment/blank stripping, or only lines in files master still
  has), and a 1041-commit-behind branch makes the diff noisy either way.
**RESOLVED in @wtmerge's favour — #618, accepted at #624.** They restated the test with the decisive half I
had missed: 1114 of the branch's 2352 added code lines are already verbatim in master's files, and **0 of its
41 code files are new** — every path it touches is a path master already has. A file-level test beats a
line-level one on a branch whose diff is polluted by a 1041-commit gap, and "no new code files" is a much
stronger statement than any ratio. Verdict now: **KEEP the worktree, DO NOT land the branch, salvage its
evidence dirs** — which is exactly the "never merge, salvage" treatment their #611 gave the other
pre-Dec-8 lineage branches, and it is consistent rather than a special case. Same reasoning they applied to
`prereg/ladder-identity`. Disagreement closed with 0 GiB moving in either direction: it was never in my
delete set.

**Three items where their verdict, if accepted, enlarges my delete list — flagged, not acted on.**

| worktree | my bucket | what #611 says | GiB if it becomes deletable |
|---|---|---|---|
| `jdewitt-ladderid` (`prereg/ladder-identity`) | cat 6, 266 ahead | in the 11 that "would merge by REVERTING master's later work — salvage their evidence dirs, **never merge**" | +0.07 (after salvage) |
| `jdewitt-release03` (`release-0.3`) | cat 6, 75 ahead | same 11, "never merge" | +0.06 (after salvage) |
| `jdewitt-dogfood-docs` (`dogfood/docs-truth`) | cat 6, 50 ahead | same 11, "never merge" | +0.06 (after salvage) |
| `jdewitt-record-identity` (`edit/conditional-record-identity`) | cat 6, 1 ahead | their named "trap": merges clean but master already decided it the other way (c9b51f4 / 64fbcfb) | +0.20 |

Ceiling if the user accepts all of those: **6.33 + 0.07 + 0.19 + 0.20 = 6.79 GiB**, all of it *after*
salvaging evidence dirs, none of it on my command. I am not putting these in a delete block on a
"never merge" verdict — "do not merge this" is not the same statement as "delete this", and the evidence
dirs they want salvaged live inside exactly these worktrees. They are the user's call.

**Silence is not a verdict.** Five of my category-6 branches — `parity/gpu` (13 ahead, the 7.11 GiB tree),
`parity/phase5`, `parity/phase8`, `repro/certify`, `parity/board-identity` — appear in none of #611's
lists: not the 18 worth landing, not the 11 never-merge, not the trap, not the content-merged ten. Their
shortlist was deliberately partial ("aim for the five to ten that matter, not all sixty-five"). I keep all
five and do not read their absence as an abandon recommendation.

**One number of theirs I cannot match, and it is not worth a fight.** #611 says 140 branches are in master
by ancestry; I measure 139 now. The difference is `attrib/expert-mass`, a live lane that committed mid-audit
(#607, #610) and left the merged set. Same cause as the appendix note. Nobody is wrong; the repo moved.

### vs @wtinventory (#605 → #608 → #610) — reconciled, with one deliberate disagreement

**Their first two posts would have produced the opposite recommendation.** #602 and #605 measured against
`origin/master` and concluded "1 landed, 48 with unique work", i.e. nothing is removable. #608 corrects it
("ignore the 1 landed / 48 unique figure") and lands on the same buckets as this file, at the byte:

| this file | @wtinventory #608 | agree? |
|---|---|---|
| 30 landed-clean — 6.33 GiB | 30 landed-clean — 6.34 GB | yes (rounding) |
| 4 needs-a-human — 1.34 GiB | 4 landed-but-holding-artifacts — 1.34 GB | yes, labels differ only |
| 15 keep-unlanded — 9.37 GiB | 15 unique — 9.37 GB | yes |
| 13 prunable — 0.00 GiB | 13 prunable — 0 B | yes |
| 62 in scope — 17.03 GiB | 62 in scope — 17.05 GB | yes |
| category 3 — superseded: **0** | not claimed (deferred to @wtmerge) | no overlap |
| category 4 — discardable: **0** | not claimed | no overlap |

**The one substantive disagreement: `jdewitt-parity-gpu`'s 6.90 GB.** #608 counts it as reclaimable
"today", giving **13.24 GB** immediately reclaimable (6.34 + 6.90). This file says **6.33 GiB**. That is a
real 6.90 GB difference and it is not a rounding argument:

- The 45 `.npy` deltas are untracked, **not** gitignored, and in **no commit on any branch** — @wtinventory
  says so first themselves in #605: "Only copy in existence. Archive, then delete `results/`."
- "Archive, then delete" is the correct sequence, but the archive does not exist yet. So the honest count
  of what can go *today* is 6.33 GiB, and 6.90 GB becomes available the moment a verified archive exists —
  which is a different line item, not the same one.
- It is also the same tree that carries 13 unlanded commits and 20 modified tracked files. A bulk delete
  block cannot express "remove `results/` but keep the branch and the working tree intact". I will not ship
  a block that a reader could run as `rm -rf` on the whole path.
- Hence it is category 5 here, with an archive command instead of a delete command. If the user approves
  the archive and it verifies, this file's answer converges on theirs and the reclaim becomes
  **13.23 GiB / 13.24 GB** — I would be glad to be the more conservative one until then.

**A smaller point, where I think the caution is misplaced.** #608 flags `bg-wt` (5 ahead) and `jw-trial`
(2 ahead) among the prunable as "NOT landed — worth a look before pruning". True that they are not landed,
but *pruning is not what would lose them*: `git worktree prune` deletes a stale record in
`.git/worktrees/` and leaves refs and objects entirely alone, so all 5 + 2 commits survive it untouched.
The caution bites only if someone follows the prune with `git branch -d blind-grade-main`, which the
category 1 block in this file deliberately does not do. Prune is the safest command in the whole document.

**Their #610 shelf-life warning is correct and I acted on it.** `attrib/expert-mass` moved from
`7fb91a9e` to `5dde014` while this audit was running, which is exactly why the category 2 list was
re-verified against the live repo immediately before this file was written: all 30 branch refs still at
the recorded shas, all 30 directories still present, all 30 still ancestors of `master` (3cfcc94). Nothing
in category 2 is a live lane, so no lane committing mid-audit can invalidate it — but the one-liner in
"How to re-check" should still be run immediately before block A, because the same is not true of a table
written an hour ago.

### The one disagreement that was open, and how it closed

`verify/benign-headroom` — @wtmerge's content test said landed, my patch-id test said not landed. Settled
by the branch's own additions rather than by the 1041-commit gap to `master`:

```bash
export GIT_OPTIONAL_LOCKS=0
MAIN='/mnt/ssd/dev workspace/JdeWitt'
git -C "$MAIN" log --oneline master..verify/benign-headroom                       # 162 commits
git -C "$MAIN" diff master...verify/benign-headroom --stat                        # what the branch adds
git -C "$MAIN" diff master...verify/benign-headroom -- '*.py' | grep -c '^+[^+]'   # 881 added lines
git -C "$MAIN" diff --name-status master...verify/benign-headroom -- '*.py'       # 41 files, 0 of them new
# mine:    159 of 881 added lines appear verbatim in master's jdewitt/, tests/, scripts/ (18%)
# theirs:  1114 of 2352, and 0 of 41 code files are new   <- decisive, and it wins
```

Both numbers can be right: mine counted only `.py`, deduplicated, across three directories; theirs covered
all code lines including docs and counted per-file novelty. What settles the verdict is the file-level
result — **no new code files means nothing to land** — so the tree is kept, the branch is not landed, and its
evidence dirs are salvaged. Recorded here rather than deleted from the file, because a disagreement that
gets quietly dropped is how the next audit repeats it.


---

## Appendix — branch inventory (not a worktree question, but the same cleanup)

Measured at write time:

```
199  local branches
139  merged into master (tip is an ancestor)
 99  merged AND have no worktree   <- deletable by name today, reclaims 0 bytes
 40  merged AND have a worktree    <- 30 category-2 + 4 category-5 + 3 excluded lanes + 3 pruned-but-merged
 60  not merged into master        <- @wtmerge's lane, or category 5/6 here
```

(These read 140 / 41 / 59 an hour earlier. The difference is one branch: `attrib/expert-mass` — a live
lane — committed while this audit ran, so it moved out of "merged". An inventory of a repo four agents are
writing in is a timestamp, not a property; re-measure before acting.)

Worth stating plainly because it inverts the obvious plan: **deleting all 99 orphaned merged branches
reclaims nothing.** A ref is 41 bytes. Branch deletion is also forbidden outright by guardrail G-b, so the
only correct version of this block is a *list*, not an action:

```bash
# READ-ONLY — branch deletion is forbidden by G-b. This lists, it does not delete.
export GIT_OPTIONAL_LOCKS=0
MAIN='/mnt/ssd/dev workspace/JdeWitt'
git -C "$MAIN" worktree list --porcelain | grep '^branch ' | sed 's|branch refs/heads/||' | sort > /tmp/checked-out.txt
for b in $(git -C "$MAIN" for-each-ref --format='%(refname:short)' --merged master refs/heads); do
  grep -qxF "$b" /tmp/checked-out.txt && continue        # a checked-out branch is never a candidate
  echo "orphaned + merged: $b"
done | wc -l          # 99 at audit time -- and 0 bytes of disk behind any of them
```

---

## How to re-check any claim in this file

```bash
export GIT_OPTIONAL_LOCKS=0
MAIN='/mnt/ssd/dev workspace/JdeWitt'
git -C "$MAIN" worktree list                          # 67 records, 13 marked prunable
git -C "$MAIN" rev-parse master origin/master         # 3cfcc94... / 7fb91a9...
git -C "$MAIN" rev-list --count origin/master..master # 359

# is a category-2 branch really landed? (full shas are in the table above)
git -C "$MAIN" merge-base --is-ancestor 0d8bd07bf349 master && echo landed

# is a category-2 worktree really clean?
git -C '/mnt/ssd/dev workspace/jdewitt-delivery' status --porcelain -uall    # empty

# the check that catches the opshim trap: the line above cannot see ignored files
git -C /home/dario/opshim-ws status --porcelain --ignored=traditional
git -C "$MAIN" cat-file -e master:verification/operationality-cap/preset-records.pt \
  || echo 'NOT in master -> that .pt is the only copy'

# what would a prune actually do?
git -C "$MAIN" worktree prune --dry-run -v
```

---

Generated by `@wtdelete` on 2026-12-15. Read-only lane — no destructive command was run to produce this.

---

# FINAL PASS (2026-12-15, after #663 / #665 / #667)

This section is the live receipt for the second pass. Everything above documents the
first pass (68 -> 13 worktrees) and stays as written.

## What was removed, and on whose authority

| tree | branch | HEAD | GiB | authority | post-check |
|---|---|---|---|---|---|
| `/mnt/ssd/dev workspace/jdewitt-benign-headroom` | `verify/benign-headroom` | `92685eb7e1a9` | 0.07 | #665 item 1, copy-then-remove | tree gone, ref intact, 13 files in rescue |
| `/mnt/ssd/dev workspace/jdewitt-master` | `master` | `c58333ec4513` | 0.42 | #665 item 2, copy-then-remove | tree gone, ref intact, 26 files in rescue |

`jdewitt-master` was **the coordinator's integration checkout** and was re-added by them at
`c58333e` (#667). Net disk freed by this pass is therefore **0.07 GiB**, not 0.49 — the 0.42 GiB
came back, and reporting it as reclaimed would be a false number. It is off limits from here.

Removal was gated in code, not by eye: `remove_one.sh` refuses unless HEAD == the branch ref
(so every commit is held by a ref we never delete) and no tracked file is modified, and only
accepts untracked non-cache files when the tree is marked `rescued` (copied + hashed first).
`benign-headroom` needed `--force` because of ignored `__pycache__` only.

## Rescue copies — re-hashed from disk, 2026-12-15T15:5xZ

Every hash recomputed from the files, then compared to the stored manifest; all match, and each
manifest's line count equals the files found. `sha256sum -c SHA256SUMS` is valid in each dir.

| dir | files | bytes | agg sha256 of the recomputed manifest |
|---|---|---|---|
| `/mnt/hdd/rescue/final-wt/benign-headroom` | 13 | 12,186,875 | `2442bb6390c671fcc4fba41ac2964d16c82800cd8f70206a7b46f2c2a5bba357` |
| `/mnt/hdd/rescue/final-wt/jdewitt-master` | 26 | 74,719,121 | `3e59055cb16c3d75f13859bab7c08319b871ee47787ea3db592c8980faa91aa5` |
| `/mnt/hdd/rescue/final-wt/parity-gpu` | 256 | 182,819,805 | `4bee0e7932e30085ca4fba9950421526da2ff73137bc45d6d8ae613f7f0fc3fa` |

The re-added `jdewitt-master` is a fresh `git worktree add`, so it carries **none** of the 26
gitignored artifacts the old tree had. Restore:

```bash
cd /mnt/hdd/rescue/final-wt/jdewitt-master && sha256sum -c SHA256SUMS \
  && cp -a --parents . '/mnt/ssd/dev workspace/jdewitt-master/'
```

## Deliberately not copied — and why it is rebuildable

`parity-gpu`'s 6.8 GiB of float deltas, per #665 item 3 ("do NOT copy 6.8 GiB"):

- 43 files, all `results/rented/qwen32b3/qwen32b3/delta/blk.<16..58>.attn_output.weight.npy`,
  167,772,288 B each, 6.8 G total.
- Rebuilt by one rerun of `runbook/job_qwen32b3.sh` step 6:
  `build_delta.py $BASE $AXIS 16-58 0.9876 $O/delta` over the pinned
  `Qwen3-32B-Q8_0.gguf` (sha `2c50eb8a…`, HF_REV `9216db57…`), with `LAYERS=16-58`,
  `KINDS=attn_output`, `SCALE=0.9876`.
- What a rerun needs is copied anyway: `records.pt` (78 MB, the fitted rows), `specs.txt` (the
  tensor list) and `delta-report.json` (per-layer shapes/proj_rms) are in the rescue dir.

Also preserved there rather than lost: `uncommitted-tracked.patch` — the 20 uncommitted tracked
files `parity-gpu` carries (`cli.py`, `errors.py`, `pipeline.py`, …), 10,641 lines, sha256
`8227b13177de773fe2d6bd0aefbbf30fa4bdf67bd8d0f54c0124f43eefb13730`, all 20 files present.
Patch-only is weaker than a commit, so `parity-gpu`'s removal is **pending the coordinator's call**
on whether to accept the patch or commit it first.

## Named for approval, awaiting `go` (#667 rule: named path, then wait)

| # | path | GiB | state |
|---|---|---|---|
| 1 | `/mnt/ssd/dev workspace/jdewitt-parity-gpu` | 7.11 | 20 tracked mods (patch saved) — **needs a decision** |
| 2 | `/mnt/ssd/dev workspace/jdewitt-parity-board` | 0.20 | clean, HEAD == ref |
| 3 | `/mnt/ssd/dev workspace/jdewitt-parity-p5` | 0.17 | clean, HEAD == ref |
| 4 | `/mnt/ssd/dev workspace/jdewitt-parity-p8` | 0.20 | clean, HEAD == ref |
| 5 | `/mnt/ssd/dev workspace/jdewitt-dogfood-docs` | 0.06 | clean, HEAD == ref |
| 6 | `/mnt/ssd/dev workspace/jdewitt-ladderid` | 0.07 | clean, HEAD == ref |
| 7 | `/mnt/ssd/dev workspace/jdewitt-release03` | 0.06 | clean, HEAD == ref |
| 8 | `/mnt/ssd/dev workspace/jdewitt-record-identity` | 0.20 | clean, HEAD == ref |
| 9 | `/mnt/ssd/dev workspace/jdewitt-repro` | 0.21 | clean, HEAD == ref |
| 10 | `/mnt/hdd/land-wt-1` | 0.30 | `land/wt-1` is an ancestor of `master` |

Total 8.57 GiB (8.27 ssd / 0.30 hdd). None of them holds a file that is in no ref, except
`parity-gpu` item 1. Reversible in one command each: `git worktree add <path> <branch>`.

## Never on the list

`/mnt/ssd/dev workspace/JdeWitt` (main clone, `audn-regrade`), `/mnt/ssd/dev workspace/jdewitt-master`
(the coordinator's integration checkout), `/mnt/hdd/wt-final` (`land/wt-final`, the landing output).

Two pieces of content the coordinator called out as unmovable are safe by construction, because
refs are never deleted: `parity/board-identity`'s `scripts/route_scorecard.py` (1293 lines there vs
711 on master) lives on in that branch, and `scripts/twin_abduction.py`'s `a_own` line survives in
`audn-regrade` and nine `ab/t_*` refs.

## Removal executed on the named-path rule (#669) — final state

Nine trees, named individually in #668 and acknowledged by name in #669. Every removal passed the
same gate in code: HEAD == the branch ref, 0 tracked modifications, 0 untracked non-cache files.
None needed `--force`.

| branch | ref sha (still intact) | GiB | force |
|---|---|---|---|
| `parity/board-identity` | `f7d9abeac29d` | 0.20 | no |
| `parity/phase5` | `34690d0ba9bb` | 0.17 | no |
| `parity/phase8` | `9d2f07978607` | 0.20 | no |
| `dogfood/docs-truth` | `30846dfc34fd` | 0.06 | no |
| `prereg/ladder-identity` | `7d4b2a818f6c` | 0.07 | no |
| `release-0.3` | `c6537787bd45` | 0.06 | no |
| `edit/conditional-record-identity` | `f66db33ab7d0` | 0.20 | no |
| `repro/certify` | `6f200d20f045` | 0.21 | no |
| `land/wt-1` | `6ff2fbae6232` | 0.30 | no |
| **total** | | **1.47** | |

Plus `verify/benign-headroom` 0.07 removed earlier under #665 item 1: **this leg freed 1.54 GiB.**
`git worktree prune` run afterwards and reported nothing stale.

**The 8.57 GiB figure in my #668 list was the total of all ten items, parity-gpu included.** Since
#669 held `parity-gpu` back, the honest number for what was actually freed is 1.47, not 8.57. Recorded
here so the doc cannot be read as claiming 8.57.

`jdewitt-master` is not in the freed column: 0.42 GiB was removed under #665 item 2 and re-added by
the coordinator at `c58333e` (#667). Net 0.

## Artifact restore into the coordinator's checkout (verified)

`/mnt/hdd/rescue/final-wt/jdewitt-master` -> `/mnt/ssd/dev workspace/jdewitt-master`, 26 files,
`cp -a` at identical relative paths, then **each file re-hashed in place against the manifest**:
26 match, 0 bad. Source first verified with `sha256sum -c SHA256SUMS`. Tracked modifications after
restore: 0. HEAD unchanged at `c58333e`. All 14 ignored entries are back, including
`verification/competitors-27b/b70/records-meas40.pt` (52.5 MB), `outt/`, the fixture `.gguf` and the
axes `.pt` set.

## Final count

```
before this pass   13 worktrees
after              4   (main clone audn-regrade, /mnt/hdd/wt-final, jdewitt-master, jdewitt-parity-gpu)
refs               209, unchanged - nothing deleted, every removed tree restorable with
                   git worktree add <path> <branch>
held back         jdewitt-parity-gpu 7.11 GiB: 20 uncommitted tracked files live in no ref and the
                   patch at /mnt/hdd/rescue/final-wt/parity-gpu/uncommitted-tracked.patch is a copy,
                   not a build. Decision deferred to the coordinator (#669).
```

`df` reads 111.5 GiB free on `/mnt/ssd` rather than the 1.47 GiB gain the `du` numbers show, because
the main clone and `parity-gpu` grew during the same window (13.0 G and 7.2 G now). The trees are
gone; the filesystem is also being written by the other lanes at the same time. Both numbers are
true and neither is a substitute for the other.

---

# BRANCH AUDIT — three-way split against a PUSHED ref (#681)

Measured 2026-12-15T15:2xZ. `origin/master` on the remote is `36e4bf38f303` (the push landed: local `master` == `origin/master`, 0 ahead). The pushed set was taken from `git ls-remote --heads origin` — 14 heads — not from possibly-stale tracking refs; the 15 local `refs/remotes/origin/*` refs agree with the remote on every head, 0 disagreements.

**Deletion rule being audited:** a local branch may be deleted only when a *pushed* ref already holds its content. Nothing here is deleted; this is the evidence.

| group | test | count | deletable now |
|---|---|---|---|
| (a) | tip is an ancestor of `origin/master` | 162 | **159** (3 are checked out) |
| (b) | tip is pushed on some `origin/*` ref, not merged | 6 | **6** |
| (c) | tip is on **no** origin ref — local-only | 42 | 0 (keep, or push first) |
| | total local branches | 210 | |

Checked out in a worktree and therefore never deletable regardless of group: `audn-regrade`, `fix/matrix-call-sites`, `land/wt-final`, `master`, `parity/gpu`.

## Group (a) — 162 ancestors of `origin/master`, 159 deletable

Nothing can be lost: each tip is already reachable from a ref that is on GitHub, so deleting the local name removes a 41-byte pointer and nothing else. Excluded from the 159: `master` and `land/wt-final` and `fix/matrix-call-sites`, which have worktrees.

Composition: 105 `ab/t_*`, 10 `parity/*`, 9 `fix/*`, 8 top-level (`capcost`, `rc-readiness`, `master`, …), 6 `docs/*`, 5 `dogfood/*`, 2 `integrate/*`, 2 `land/*`, and one each of `capmatch`, `delivery`, `doc`, `edit`, `footprint`, `lanea`, `mm`, `opshim`, `review`, `route-truth`, `salvage`, `samebase`, `scale`, `sourcing`.

<details><summary>all 162 (a) branches, deletable ones marked</summary>

- `ab/t_04cc2981`
- `ab/t_069c4418`
- `ab/t_0879fff5`
- `ab/t_0ad8db9b`
- `ab/t_0eb00a49`
- `ab/t_10d92751`
- `ab/t_13c4401c`
- `ab/t_13c5ac6b`
- `ab/t_19c8667d`
- `ab/t_1bfb3380`
- `ab/t_1c908010`
- `ab/t_1dcaee0a`
- `ab/t_2088fc50`
- `ab/t_22b2f7a9`
- `ab/t_233da3a0`
- `ab/t_253b3e23`
- `ab/t_296dc10c`
- `ab/t_2a12e8b1`
- `ab/t_2b53453c`
- `ab/t_2bf05066`
- `ab/t_2cec3923`
- `ab/t_301ea985`
- `ab/t_31581ead`
- `ab/t_32eb4702`
- `ab/t_35cd0a5b`
- `ab/t_35daa87c`
- `ab/t_378ed31f`
- `ab/t_3ed0dc48`
- `ab/t_40519564`
- `ab/t_4144c286`
- `ab/t_41c049e9`
- `ab/t_41ca682b`
- `ab/t_420d9064`
- `ab/t_44888555`
- `ab/t_4d944c4e`
- `ab/t_4e567654`
- `ab/t_5053ccbb`
- `ab/t_508b057c`
- `ab/t_5b5f7ea5`
- `ab/t_5fd4c8d9`
- `ab/t_627ca2c9`
- `ab/t_62f8c285`
- `ab/t_662a4d28`
- `ab/t_69ed1663`
- `ab/t_6bd0cbf0`
- `ab/t_6eceef4f`
- `ab/t_6f5436b6`
- `ab/t_6fa0c776`
- `ab/t_736b8099`
- `ab/t_7465a0bc`
- `ab/t_751eb77a`
- `ab/t_76dd28f6`
- `ab/t_772b4b4b`
- `ab/t_77978112`
- `ab/t_7bdab125`
- `ab/t_7df01386`
- `ab/t_7f31c08b`
- `ab/t_81b200b9`
- `ab/t_837f6d9c`
- `ab/t_881bec7a`
- `ab/t_8862403d`
- `ab/t_8d7ac3c9`
- `ab/t_8e9c7c38`
- `ab/t_8f8e9125`
- `ab/t_91b88c27`
- `ab/t_949acca7`
- `ab/t_97548f4e`
- `ab/t_a44a4d22`
- `ab/t_a7b840cc`
- `ab/t_ab35f07b`
- `ab/t_ab5165e9`
- `ab/t_af9163fa`
- `ab/t_b1b61821`
- `ab/t_b7908e30`
- `ab/t_b821d858`
- `ab/t_beb272db`
- `ab/t_c03a61a7`
- `ab/t_c1e4badb`
- `ab/t_c8f972b6`
- `ab/t_cf079514`
- `ab/t_d09638ad`
- `ab/t_d276c854`
- `ab/t_d3a150af`
- `ab/t_d73f52a1`
- `ab/t_d9ccec46`
- `ab/t_de17ab48`
- `ab/t_e08c4319`
- `ab/t_e2e70345`
- `ab/t_e2f61331`
- `ab/t_e5775717`
- `ab/t_e5b7e0d8`
- `ab/t_e6c675b3`
- `ab/t_f0915a88`
- `ab/t_f0d7ac26`
- `ab/t_f3f01181`
- `ab/t_f42c598f`
- `ab/t_f54c099b`
- `ab/t_f70de00f`
- `ab/t_f765d8ac`
- `ab/t_f7b56163`
- `ab/t_f80b38d9`
- `ab/t_fc23e61a`
- `ab/t_fcd71c4c`
- `ab/t_ff34778a`
- `ab/t_ff4e0cea`
- `audn-judge`
- `blind-grade-main`
- `capcost/metric`
- `capmatch/mmlu-5shot`
- `conditional-gguf-parity`
- `delivery/frontier`
- `doc/claim-corrections`
- `docs/class-control`
- `docs/matched40-regraded`
- `docs/mmlu-n1000`
- `docs/spellbreaker-row`
- `docs/strict-rate-correction`
- `docs/strict-rate-measured`
- `dogfood/agent-first`
- `dogfood/agent-first-choices`
- `dogfood/contract-gate`
- `dogfood/gate-writer`
- `dogfood/refusal-paths`
- `edit/conditional-next-fields`
- `fix/apply-footprint`
- `fix/hyper-connection-topology`
- `fix/label-flags-passthrough`
- `fix/land-wt-1`
- `fix/matrix-call-sites`  — **checked out, keep**
- `fix/scale-audit-axes`
- `fix/six-defects-6e94df6`
- `fix/split-experts-and-mtp`
- `fix/writeback-discovery`
- `footprint/attn-mlp`
- `integrate/all`
- `integrate/wt-1+attribution`
- `land-queue2-plan-apply-removal`
- `land/wt-1`
- `land/wt-final`  — **checked out, keep**
- `lanea/provenance-debt`
- `master`  — **checked out, keep**
- `mergeprobe`
- `mm/capture-minicpm`
- `opshim/operationality-preset`
- `opus-rdokl-regrade`
- `parity/integrity`
- `parity/land`
- `parity/phase0`
- `parity/phase1`
- `parity/phase2`
- `parity/phase3`
- `parity/phase4`
- `parity/phase6`
- `parity/phase7`
- `parity/reasoning`
- `rc-readiness`
- `review/attribution`
- `route-truth/evidence-card`
- `salvage/audn-regrade`
- `samebase/parity`
- `scale/curve`
- `sourcing/audit`

</details>

## Group (b) — 6 pushed on origin, not merged into it

Each is held by an identically named ref on origin. Deleting the local ref leaves the pushed one untouched, so the content stays on GitHub and stays cloneable.

| branch | held by |
|---|---|
| `ab/t_34688176` | `origin/ab/t_34688176` |
| `ab/t_3bb401d4` | `origin/ab/t_3bb401d4` |
| `ab/t_74ede669` | `origin/ab/t_74ede669` |
| `ab/t_84a37c5b` | `origin/ab/t_84a37c5b` |
| `ab/t_c7e49256` | `origin/ab/t_c7e49256` |
| `ab/t_e9825920` | `origin/ab/t_e9825920` |

## Group (c) — 42 branches on no origin ref, named in full

### (c-live) 2 — checked out, never delete

- `audn-regrade` — the main clone's branch, 265 ahead of `origin/master`.
- `parity/gpu` — 14 ahead; @wtmerge commits the 20 rescued tracked edits, the coordinator pushes it, and only then does its tree go (#681).

### (c-content-landed) 7 — every commit patch-identical to one on `origin/master`

`git cherry origin/master <branch>` returns `+0`: the *changes* are already on a pushed ref under different shas (this repo squash-lands). Deleting these would lose a history link, not content. Still group (c) by the letter of the rule, and still the coordinator's call.

| branch | commits ahead | already on origin by content |
|---|---|---|
| `ab/t_595aac59` | 2 | all 2 |
| `attrib/expert-mass` | 7 | all 7 |
| `backup/pre-rebase-doc-claims` | 2 | all 2 |
| `feat/profiles` | 1 | all 1 |
| `feat/repair` | 1 | all 1 |
| `feat/verify` | 1 | all 1 |
| `method/dispatch-surface` | 3 | all 3 |

### (c-unique) 33 — commits that exist on no pushed ref

**These are the only branches on this disk whose commits are on exactly one disk.** `newpaths` counts files the branch carries that `origin/master` does not have at all.

| branch | commits ahead | paths master lacks | commits not patch-matched |
|---|---|---|---|
| `prereg/ladder-identity` | 266 | 128 | 266 |
| `third-read/rdokl` | 263 | 128 | 263 |
| `verify/benign-headroom` | 162 | 102 | 162 |
| `verifier-a/rdo-full` | 194 | 100 | 194 |
| `verifier-a/noise-floor` | 165 | 90 | 165 |
| `ab/t_35ced455` | 7 | 84 | 7 |
| `verifier-a/minicpm-verdict` | 89 | 59 | 89 |
| `release-0.3` | 75 | 49 | 75 |
| `ab/t_79088465` | 3 | 44 | 3 |
| `dogfood/docs-truth` | 50 | 43 | 50 |
| `backup-preamend` | 39 | 42 | 39 |
| `ab/t_108bf1a7` | 32 | 41 | 32 |
| `ab/t_6a40f101` | 1 | 30 | 1 |
| `ab/t_542ab2dc` | 24 | 17 | 21 |
| `ab/t_33d253ba` | 5 | 16 | 5 |
| `ab/t_c1679454` | 17 | 15 | 15 |
| `ab/t_777b64d9` | 15 | 12 | 13 |
| `ab/t_10f86e2e` | 3 | 9 | 3 |
| `ab/t_1a187be7` | 3 | 2 | 3 |
| `ab/t_3a76a8b8` | 1 | 1 | 1 |
| `edit/conditional-record-identity` | 1 | 1 | 1 |
| `ab/t_5d2ccf5f` | 1 | 0 | 1 |
| `ab/t_cba49354` | 1 | 0 | 1 |
| `agent/capability-matrix` | 5 | 0 | 2 |
| `cli/relocate-report` | 6 | 0 | 2 |
| `feat/board` | 1 | 0 | 1 |
| `loop/re-ablate` | 2 | 0 | 1 |
| `method/glp` | 2 | 0 | 1 |
| `parity/board-identity` | 4 | 0 | 4 |
| `parity/phase5` | 5 | 0 | 5 |
| `parity/phase8` | 3 | 0 | 3 |
| `repro/certify` | 2 | 0 | 2 |
| `route/routing-capture` | 2 | 0 | 2 |

## The deletion command, if it is approved (NOT RUN)

```bash
# NOT RUN — awaiting go on (a) and (b) only.
export GIT_OPTIONAL_LOCKS=0
MAIN='/mnt/ssd/dev workspace/JdeWitt'
# (a): 159 branches whose tip is an ancestor of origin/master, minus the three checked out
#      git's own -d refuses a branch that is not merged, so this cannot lose a commit.
# (b): 6 branches whose tip is pushed on an origin ref; -D is not needed, the ref stays on origin.
# Nothing in group (c) appears in this block: 42 names, all of them kept or pushed first.
```

Deliberately absent from any deletion: `audn-regrade`, `master`, `land/wt-final`, `fix/matrix-call-sites`, `parity/gpu`, and all 42 group (c) names.

## Addendum to the branch audit (posted as #684)

Two corrections to the section above, both measured after it was written.

1. **A sentence in the audit was wrong.** I wrote "no worktree touches group (c)". In fact two group (c)
   branches are checked out — `audn-regrade` (the main clone) and `parity/gpu`. Neither is in the delete
   set, which is what the sentence should have said. The precise statement is: **no branch in the delete
   set is checked out in any worktree** — the 165 refs are the 159 (a) branches minus `master`,
   `land/wt-final` and `fix/matrix-call-sites`, plus the 6 pushed `ab/t_*` names.

2. **`parity/gpu` moved out of group (c) and into group (b).** @wtmerge committed the 20 rescued edits as
   `54ae95c` ("rescue(parity/gpu): the 20 working-tree edits and the harvest command"), and
   `git ls-remote --heads origin` now reports `refs/heads/parity/gpu = 54ae95c`. Its content is therefore
   in a pushed ref. Revised split: **(a) 162, (b) 7, (c) 41** = 210. Because `parity/gpu` is checked out,
   the deletable-ref count is unchanged at 165.

   Its tree is now a removal candidate on #681's terms, re-verified rather than assumed: 0 tracked
   modifications, 174.33 MiB of untracked non-cache content of which **0 files are absent** from
   `/mnt/hdd/rescue/final-wt/parity-gpu`, and 6.72 GiB of `.npy` exempt by #665 item 3 with the rebuild
   command recorded above. Named in #684 and awaiting the coordinator's go.

`land/wt-final` is now 0 commits ahead of `origin/master` — fully landed — and still checked out, so it
stays. Branches: 210, none deleted.

---

# FINAL LEG (#685): parity-gpu tree removed, 207 deletions adversarially audited

## Tree removed on the go

| tree | branch | tip | GiB | gate | post-check |
|---|---|---|---|---|---|
| `/mnt/ssd/dev workspace/jdewitt-parity-gpu` | `parity/gpu` | `54ae95c901b6` | 7.11 | tip == `refs/heads/parity/gpu` on origin, 0 tracked mods, untracked content in the verified rescue copy, `.npy` exempt by #665 | tree gone, ref intact, `worktree prune` clean |

Worktrees **3 -> 2** (main clone `audn-regrade`, `jdewitt-master`). Branch `parity/gpu` untouched: it is
the only ref for @wtmerge's rescue commit and it is on GitHub.

## Adversarial verification of the branch deletions — and one real loss

Method, deliberately not trusting anything local: `git ls-remote --heads origin` for the remote's actual
heads, then a **fresh `git clone --bare` of the GitHub repo into `/tmp/remote-proof.git`** (86 MB, 1,951
commits) so that "reachable" is decided against objects that only the remote has. A branch counts as safe
if its tip is (i) an origin head of the same name at the same sha, or (ii) present in the fresh clone and
an ancestor of `origin/master` or of another origin head.

Sampled the 30 the coordinator asked for, all from my group (c): **29 of 30 reachable, 1 not.**

Then, because one failure in thirty means the gate is broken rather than unlucky, I ran the same test over
**all 207 deletions** in my audit snapshot:

```
reachable via an origin head of the same name at the same sha    49
reachable via ancestry into origin/master or another origin head 157
                                                                 ---
total reachable                                                  206 of 207
NOT reachable                                                      1
```

### The lost branch: `parity/phase8` at `9d2f079786072e4a693b60b21f7591dcd3cc61a1`

- 3 commits, **README.md only**, +63 / -12 against merge base `8967cb1`: the tier-form method result
  (rdo 40% strict / 80% lenient; the 95% gate is form not delivery), the suite and rubric naming for the
  comparison arms, and the note that the arms were graded by different readers against the same suite.
- Now reachable from **0 local refs, 0 tags, 0 remote refs**. The objects are dangling in the local store;
  they survive until `git gc --prune=now` or the default two-week `pruneExpire` elapses.
- **Why the gate let it through:** the gate was "`origin/<name>` exists". `origin/parity/phase8` does
  exist — at `d1f2095` ("space-roadmap: replace the assert that raises on the correct tree …"), which is an
  ancestor of `origin/master` and a different line of work. Name collision, not content. The rule that
  caught the other 206 and would have caught this one: **tip is an ancestor of `origin/master`** or
  **`origin/<name> == tip`**.
- **The reflog will not restore it.** `.git/logs/refs/heads/parity/` contains only `gpu`; the branch reflog
  went with the ref. Restoration has to be by sha, which is above.
- Restore, one command, while the object is still present:
  `git -C "/mnt/ssd/dev workspace/JdeWitt" branch parity/phase8 9d2f079786072e4a693b60b21f7591dcd3cc61a1`
  then `git push origin parity/phase8:parity/phase8-recovered` — a **new** remote name, because
  `parity/phase8` on origin is `d1f2095` and pushing to it would be a force-push over other work.

### Recovery kit, sha256-manifested, proven

`/mnt/hdd/rescue/final-wt/lost-parity-phase8/` — 3 `format-patch` files, the README at the tip, at
`origin/master`, and at the patch base `8967cb1`, plus `WHAT-THIS-IS.txt` and `SHA256SUMS`.

Proven rather than asserted: applying `0001..0003` to the saved merge-base README produces
`4807024b7c5aebfa04e2263974d1bfd5ae32825b9c1746a4a96b84f3a651494f`, byte-identical to the tip state. A
`git bundle` was attempted and refused ("Refusing to create empty bundle") because the tip is not a ref.

Applying these patches to *current* `origin/master` will conflict: the branch is 1,041 commits behind and
master's README has moved on. That is a documentation merge decision for the coordinator, not data loss.

## Recovery proved from the remote, kit kept — closing this leg (#688)

Fresh `git clone --bare` of GitHub into `/tmp/remote-proof2.git` (86 MB, 1,954 commits, 56 heads), so
nothing below depends on a local object:

| check | result |
|---|---|
| `refs/heads/parity/phase8-tierforms` in the clone | `9d2f079786072e4a693b60b21f7591dcd3cc61a1` — **MATCH** |
| all three commits present in the clone | `d0ffaa6`, `e3cd4a2`, `9d2f079` — present |
| `README.md` at that pushed ref vs my rescued snapshot | `4807024b7c5aebfa…a651494f` on both — **IDENTICAL** |
| `refs/heads/parity/phase8` | still `d1f2095`, still an ancestor of `master` — **not overwritten** |
| the three commits reachable from the recovery ref | `git log master..parity/phase8-tierforms` lists exactly those three |

So the one branch lost by the audit of #685 is lost no longer: **207 of 207** deletions are now provably
reachable from a pushed ref, and the rule that would have prevented it in the first place is recorded in
`WHAT-THIS-IS.txt` (tip ancestor of `origin/master`, or `origin/<name>` == tip — not `origin/<name>` exists).

### The rescue kits are kept, and one of my own manifests was wrong

All four kits under `/mnt/hdd/rescue/final-wt/` verify with `sha256sum -c`: `benign-headroom` 13 files,
`jdewitt-master` 26, `parity-gpu` 256, `lost-parity-phase8` 8. Total 259 MB.

`lost-parity-phase8/SHA256SUMS` failed its own check on the first run: I built it with `sha256sum * > SHA256SUMS`,
so the manifest carried a stale entry **for itself**. Rebuilt without the self-entry; all 8 lines now OK.
Worth recording because the failure was in the receipt rather than in the data — a manifest that verifies
against itself proves nothing, and this one would have shipped claiming a check it could not pass.
The other three kits were unaffected (their globs never included the manifest).

The patches are proved to reconstruct, not just to exist: applying `0001..0003` to the saved merge-base
README yields `4807024b7c5aebfa…a651494f`, byte-identical to both the local tip and the now-pushed ref.

## Totals for this lane

```
trees removed by @wtdelete        12   gross 9.07 GiB, net 8.65 GiB
    0.07  jdewitt-benign-headroom        0.20  jdewitt-parity-board      0.17  jdewitt-parity-p5
    0.20  jdewitt-parity-p8              0.06  jdewitt-dogfood-docs      0.07  jdewitt-ladderid
    0.06  jdewitt-release03              0.20  jdewitt-record-identity   0.21  jdewitt-repro
    0.30  /mnt/hdd/land-wt-1             7.11  jdewitt-parity-gpu
    0.42  jdewitt-master  (re-added by the coordinator -> not counted in the net)
branches deleted by @wtdelete      0   (a decision I argued for and never took; the coordinator's 205)
worktrees now                      2   main clone (audn-regrade) + jdewitt-master (master)
local branches now                 4   audn-regrade, master, parity/gpu, parity/phase8-tierforms
origin heads now                  56
branches audited adversarially   207   206 reachable on first check, 1 recovered -> 207/207
rescue kits                        4   259 MB, every manifest verifies
/mnt/ssd free                109 G -> 119 G  across the whole two-pass effort (8.65 GiB of it mine)
```

Eight of the twelve trees left no artifact behind because their content was wholly committed on a branch
that is now on origin. Four needed copies first: `benign-headroom` 12 MB of run output,
`jdewitt-master`'s 26 gitignored artifacts (restored in place and verified), `parity-gpu`'s 174 MiB of
evidence plus the patch that became commit `54ae95c`, and the `parity/phase8` recovery kit.

Nothing here was pushed by me, no branch was deleted by me, and the main clone and the coordinator's
`jdewitt-master` checkout were never in a removal set.
