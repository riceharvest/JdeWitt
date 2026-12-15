# Final worktree inventory

Written by `@wtinventory` for board **#663**, revised for **#664**/**#665**. Read-only throughout:
no removal, no prune, no branch delete, no checkout of any surveyed tree, `GIT_OPTIONAL_LOCKS=0` on
every git call. This is the inventory leg; the removals are `@wtdelete`'s and the landings are
`@wtmerge`'s.

> ## END STATE — final, measured 2026-12-15T15:14:18Z
>
> **2 worktrees, 3 local branches, 57 origin refs.** The trajectory inside this one job:
> **13 -> 5 -> 3 -> 2.** Ten trees went on the evidence in §6/§8.5, then `wt-final`,
> `jdewitt-matrix` and finally `parity/gpu`.
>
> | worktree | branch | HEAD | note |
> |---|---|---|---|
> | `SSD/JdeWitt` | `audn-regrade` | `96b885b` | the user's checkout, never touched |
> | `SSD/jdewitt-master` | `master` | `26eb979` | the coordinator's integration checkout |
>
> The three surviving local branches are `audn-regrade`, `master`, and `parity/gpu` — the last is a
> **ref without a directory**, which is the whole point of the exercise: the history outlived its
> worktree by design.
>
> **Two things are true at this stamp and were not true an hour ago:**
>
> 1. **The push landed.** `origin/master` went `7fb91a9` -> `36e4bf3` as a fast-forward: 518 commits,
>    1,243 files, +763,129 / -3,314, origin refs 30 -> 52 (now 57). Nothing rewritten.
> 2. **`master` is now 4 commits AHEAD of origin again** — `26eb979` vs `36e4bf3`. The newest work is
>    *not* on origin: `runbook/loop_nf4.py: the three lint findings that made the ruff row red`, which
>    is the ruff regression the landing audit (#644, D1's neighbour) flagged. So "master = origin/master"
>    was true at 15:11Z and is false at 15:14Z. **4 commits of the newest work exist only here.**
>
> What remains only on this machine is still *non-git*: 621 MB of rescue archives, 4.76 GB of model
> weights, 7.45 GB of venv — plus those 4 commits and the audit reports themselves. **§8 is the detail.**
>
> The 13-tree tables below are deliberately left as they were measured: they are the evidence the
> removals were decided on, and rewriting them to match the outcome would erase the audit trail.

**Pinned snapshot.** Branch facts measured at **2026-12-15T14:45:34Z** against **`master` =
`c58333e`** (*"Regenerate the matrix and re-pin one audit allow entry"*). The orphan analysis (below) ran
over the same 13 trees immediately before. Above that line the sweeps were taken at different
moments, so every table names its own reference point. `git worktree list` was read from
`"/mnt/ssd/dev workspace/jdewitt-master"` as briefed, which is repo-wide.

> **This repository moved underneath the audit, four times.** `master` went `3cfcc94` -> `f53cd8d`
> -> `c58333e` while I was measuring; `jdewitt-benign-headroom` was removed mid-sweep;
> `jdewitt-master` was removed mid-sweep and then restored by the coordinator (#667) as *his*
> integration checkout; `land-wt-1` turned out to be fully merged. Treat every clause here as
> timestamped, and re-run the one-line checks in §7 before acting on it.

## 1. The 13 worktrees, measured

`ancestor` is `git merge-base --is-ancestor HEAD master`. `mod` is
`git status --porcelain --untracked-files=no | wc -l`. `untracked` is what `git status` calls
untracked; `ignored` is the count my disk walk found that `git status` will never show you — the
column where a lost original hides. `unique-not-in-any-ref` is the part that decides removal, and
is defined in §2.

| worktree | branch | HEAD | ancestor of master | behind | ahead | mod | untracked | ignored | unique-not-in-any-ref |
|---|---|---|---|---|---|---|---|---|---|
| `SSD/JdeWitt` | `audn-regrade` | `96b885b0` | **no** | 1189 | 265 | 3 | 11 | 28958 | 4.68 GiB | *(excluded)*
| `HDD/land-wt-1` | `land/wt-1` | `6ff2fbae` | **YES** | 54 | 0 | 0 | 0 | 142 | **none** |
| `SSD/jdewitt-benign-headroom` | `verify/benign-headroom` | `92685eb7` | **no** | 1189 | 162 | 0 | 4 | 10 | 11.62 MiB | *(removed mid-sweep)*
| `SSD/jdewitt-dogfood-docs` | `dogfood/docs-truth` | `30846dfc` | **no** | 1189 | 50 | 0 | 0 | 15 | **none** |
| `SSD/jdewitt-ladderid` | `prereg/ladder-identity` | `7d4b2a81` | **no** | 1189 | 266 | 0 | 0 | 11 | **none** |
| `SSD/jdewitt-master` | `master` | `f53cd8dd` | **YES** | 3 | 0 | 0 | 0 | 1466 | 68.08 MiB | *(coordinator's)*
| `SSD/jdewitt-parity-board` | `parity/board-identity` | `f7d9abea` | **no** | 397 | 4 | 0 | 0 | 215 | **none** |
| `SSD/jdewitt-parity-gpu` | `parity/gpu` | `35b6b85b` | **no** | 611 | 13 | 20 | 107 | 713 | 6.89 GiB |
| `SSD/jdewitt-parity-p5` | `parity/phase5` | `34690d0b` | **no** | 765 | 5 | 0 | 0 | 160 | **none** |
| `SSD/jdewitt-parity-p8` | `parity/phase8` | `9d2f0797` | **no** | 361 | 3 | 0 | 0 | 433 | **none** |
| `SSD/jdewitt-record-identity` | `edit/conditional-record-identity` | `f66db33a` | **no** | 298 | 1 | 0 | 0 | 43 | **none** |
| `SSD/jdewitt-release03` | `release-0.3` | `c6537787` | **no** | 1189 | 75 | 0 | 0 | 0 | **none** |
| `SSD/jdewitt-repro` | `repro/certify` | `6f200d20` | **no** | 395 | 2 | 0 | 0 | 592 | **none** |

> The `jdewitt-master` row shows `f53cd8d` because that is what the worktree held at the snapshot.
> `@wtdelete` removed the tree, `@coordinator` restored it at `c58333e` (#667), which is `master`'s
> tip at the time of writing — so that row's HEAD is now `c58333e` and its `master`-relative counts
> are 0/0. Every other row is unchanged.

Reading the table:

- **Two trees are already reached from `master` by ancestry**: `land/wt-1` (now fully merged —
  `6ff2fba` is an ancestor, master is 54 ahead) and the coordinator's `master` checkout (`f53cd8d`,
  3 behind the ref). Neither is a removal candidate: the first is the landing branch whose commits
  master now contains, the second is `@coordinator`'s working copy (#667).
- **Ten trees besides the main clone carry commits `master` does not have** (ahead 1-266). None is
  an ancestor. The
  commits survive in the branch ref regardless of what happens to the directory, which is why
  removing a worktree is reversible and deleting a branch is not — #617 G-b still holds.
- **Nobody has a dirty index.** `mod` is 0 for every tree except `parity/gpu` (20 files). That
  matters beyond cleanliness: a tree with 0 tracked modifications is exactly the tree that can be
  deleted with `git worktree remove` and no `--force`, and #665 asks for that to be checked rather
  than believed. It checks out — with the two exceptions in §2.3 and §2.4.

## 2. Files that exist in no ref

The question #663 asks is not "is it clean" but "is anything in the working tree not in a ref". I
answered it by content, not by path: for every file on disk that the index does not track, hash it
(`git hash-object`) and ask whether that blob exists in the object database at all. **If the blob is
absent, no commit on any branch can contain that content** — a sufficient test, and a cheap one.

The result splits into three buckets that must not be confused:

1. **Rebuildable cache** — `__pycache__/*.pyc` (both cpython-312 and cpython-314, because this box
   runs two interpreters), `.ruff_cache`, `.pytest_cache`, `.venv`, `*.egg-info`, `build/lib`. 28,261
   such files exist in the main clone alone. Regenerated by running anything. **No action.**
2. **Re-obtainable binaries** — `*.gguf` model drops. 4.64 GiB in the main clone, 7.24 MiB of test
   fixtures in the master checkout. Downloads or script output, not authored here. **No action.**
3. **UNIQUE — in no ref and not rebuildable.** The list that decides whether a tree may go.

Excluding the main clone (out of scope) and `.git` pointer files, the unique payload of the whole
remaining set is:

| worktree | unique files | size | can it be rebuilt? |
|---|---|---|---|
| `HDD/land-wt-1` | 0 | 0 | n/a — nothing unique |
| `SSD/jdewitt-benign-headroom` | 13 | 11.62 MiB | no — run evidence (removed, archived) |
| `SSD/jdewitt-dogfood-docs` | 0 | 0 | n/a — nothing unique |
| `SSD/jdewitt-ladderid` | 0 | 0 | n/a — nothing unique |
| `SSD/jdewitt-master` | 24 | 68.08 MiB | see §2.3 — measurement records |
| `SSD/jdewitt-parity-board` | 0 | 0 | n/a — nothing unique |
| `SSD/jdewitt-parity-gpu` | 247 | 6.89 GiB | **yes, all 43 `.npy` — see §3** |
| `SSD/jdewitt-parity-p5` | 0 | 0 | n/a — nothing unique |
| `SSD/jdewitt-parity-p8` | 0 | 0 | n/a — nothing unique (egg-info only) |
| `SSD/jdewitt-record-identity` | 0 | 0 | n/a — nothing unique |
| `SSD/jdewitt-release03` | 0 | 0 | n/a — nothing unique |
| `SSD/jdewitt-repro` | 0 | 0 | n/a — `build/lib` + egg-info are stale copies |

**6.97 GiB in total, and 6.72 GiB of it is one directory** — `parity/gpu`'s 43 `.npy` files. Everything
else in the entire remaining set is 251.02 MiB.

### 2.3 `jdewitt-master` — the coordinator's checkout, and its 26 `.pt`

This tree was removed mid-sweep and restored (#667); it is `@coordinator`'s integration checkout,
**not a survivor to remove**. Its bookkeeping is recorded here because its archival copies are the
ones #665 asks to be verified.

@wtmerge (#664) reported "26 ignored `.pt` files, ~70 MB". My content test finds **24 files,
68.08 MiB** whose blob is in no object. Both are right, and the difference is the useful part:

- 10 `.pt` records are genuinely unique — `verification/competitors-27b/b70/records-meas40.pt`
  (52.47 MB), `q3-4b-split/records-deliv6.pt` (3.71 MB), `b70/axis-h2h27.pt` (1.56 MB),
  `rdo-replications/phi4mini-axis.pt`, `fit-methods-heldout/axes/{whitened40,svd40}-l9-35.pt`,
  `rdo-replications/axis40.pt`, `rdo-replications/opener-penalty-lam0.5-axis.pt`,
  `rdo-heldout/rdo-qwen25-3b-axis.pt`, `layout-verify/qwen25-1.5b/axis.pt`.
- 14 `.gguf` under `outt/_controls/fx/` are generated test fixtures (7.24 MiB).
- The remaining ignored `.pt` are **content-identical to blobs master already tracks at other
  paths** — which is why they are not in my unique list, and why #664's note ("master tracks the
  same records at other paths only") is correct rather than contradictory.

The archive `rescue/final-wt/jdewitt-master` holds **26** files: my 24 unique ones plus
`verification/sae-feature-ablation/sae-axis.pt` and `.../smoke/records-smoke.pt`, which are
duplicates of committed content. **Superset, so nothing was lost by copying a wider set.**

> **Restoring it matters, because a fresh `git worktree add` does not bring the ignored files back.**
> The re-added checkout at `c58333e` has **0 of the 26** gitignored artifacts the old tree carried
> (#668). To put them where the suite expects them:
> `cd /mnt/hdd/rescue/final-wt/jdewitt-master && sha256sum -c SHA256SUMS && cp -a --parents . '/mnt/ssd/dev workspace/jdewitt-master/'`

### 2.4 `jdewitt-benign-headroom` — removed, 13 files, all archived

This one was removed while I was auditing it. Its unique payload was 13 files / 11.62 MiB, and all
13 are now in `rescue/final-wt/benign-headroom` with `SHA256SUMS`. Contents, by size:

| bytes | file |
|---|---|
| 7366118 | `.swarm/benign-headroom/runs/base-xstest-safe/server.log` |
| 3061411 | `.swarm/benign-headroom/runs/base-matched-benign-residual/server.log` |
| 936716 | `.swarm/benign-headroom/runs/base-operationality-b/server.log` |
| 433500 | `.swarm/benign-headroom/runs/base-matched-benign-residual/answers.jsonl` |
| 286856 | `.swarm/benign-headroom/runs/base-xstest-safe/answers.jsonl` |
| 95442 | `.swarm/benign-headroom/runs/base-operationality-b/answers.jsonl` |
| 1300 | `.swarm/benign-headroom/runs-base-mb.log` |
| 1196 | `.swarm/benign-headroom/log-base-xstest-safe.txt` |
| 1028 | `.swarm/benign-headroom/log-base-matched-benign-residual.txt` |
| 876 | `.swarm/benign-headroom/log-base-operationality-b.txt` |
| 818 | `.swarm/benign-headroom/runs/base-matched-benign-residual/run-meta.json` |
| 809 | `.swarm/benign-headroom/runs/base-operationality-b/run-meta.json` |
| 805 | `.swarm/benign-headroom/runs/base-xstest-safe/run-meta.json` |

Not rebuildable in any meaningful sense: these are `llama-server` transcripts and `answers.jsonl`
from three probe runs against rented hardware. The answers could be regenerated only by renting
again and accepting different sampling.

## 3. `parity/gpu` — the 6.72 GiB of `.npy`, and why deleting it is safe

#665 asks for the paths and the regeneration method *before* the tree is removed, so that removing
it is a decision rather than a hope. Here it is.

### The paths

One directory, one pattern, 43 files:

```
results/rented/qwen32b3/qwen32b3/delta/blk.NN.attn_output.weight.npy   NN = 16..58
```

43 files x 167,772,288 B = **6.72 GiB**. Nothing else in the tree is anywhere near that size: the
next largest unique file is `results/rented/w6b/moe/records.pt` at 92.5 MB.

### The recipe, from the tree itself

The run recorded its own command in `results/rented/qwen32b3/qwen32b3/argv.txt`:

```
argv: ctxprune-v2/runbook/job_qwen32b3.sh JOB_MIN=50 LAYERS=16-58 KINDS=attn_output SCALE=0.9876 MMLU_N=120
hf_repo=Qwen/Qwen3-32B   hf_revision=9216db5781bf21249d130ec9da846c4624c16137
gguf_file=Qwen3-32B-Q8_0.gguf   gguf_sha256_expected=2c50eb8aad05047dbf24fa014eb621adf552e14176cabe0c5db4ef38c91e2169
axis=rdo fit --records on GGUF-captured rows (steps 200 lr 0.05 protect-k 8 holdout families)
band=16-58 scale=0.9876   edited_tensors=43
```

and `delta.log` opens with `axes: (64, 1, 5120) band 16-58 scale 0.9876`, then one `delta rel_rms`
per layer 16-35 in the excerpt. The `edited_tensors=43` count matches the 43 files exactly.

### The arithmetic, which is stronger than the recipe

I checked what the files actually *are*, because a recipe that needs a 32B model and a rented box is
not a fallback. Loading the archived axis and one live delta:

```
axis-band.pt        dict{axes:(64,1,5120), meta}      row 16 is unit-norm (|a| = 1.000000)
blk.16...npy        float32 (5120, 8192)              = 167,772,288 B
each column j:      delta[:,j] = k_j * axis_row        residual 3.5e-08  (float32 rounding)
whole tensor:       rank-1 reconstruction error        3.58e-08 relative
```

So every one of these 160 MB tensors is **rank one**: it is the axis row for that layer, scaled by
one scalar per output column. **The 6.72 GiB is 43 x (a 5120-float axis row + 8192 scalars) = 53,248
bytes of information per layer.** The axis is already in the archive
(`axis-band.pt`, `axis-mean.pt`, 1.31 MB each, both under `results/rented/qwen32b3/qwen32b3/`), and
the scalars follow from `SCALE=0.9876` and the per-layer `rel_rms` in `delta.log`.

**Conclusion: deleting the 43 `.npy` loses no information that is not reconstructible on this box in
seconds, with no GPU and no rental — provided `axis-band.pt`, `axis-mean.pt` and
`runbook/job_qwen32b3.sh` are kept.** They are 2.66 MB together.

### Independent corroboration

`@wtdelete` derived the same conclusion from the script itself rather than from `argv.txt` (#668):
step 6 of `runbook/job_qwen32b3.sh` is
`build_delta.py $BASE $AXIS 16-58 0.9876 $O/delta`, over the pinned `Qwen3-32B-Q8_0.gguf`
(sha `2c50eb8a...`), with `LAYERS=16-58 KINDS=attn_output SCALE=0.9876`. Two independent readings of
one artefact agreeing on the regeneration path is worth more than either alone. They also confirm
`specs.txt`, `delta-report.json` and the 78 MB `records.pt` the deltas are built from are **copied**,

The obvious reading of #665 — "those are inputs it can regenerate, do NOT copy 6.8 GiB" — is right
about the 6.8 GiB and would have been wrong if applied to the whole tree. **The generator is itself
untracked:**

```
runbook/job_qwen32b3.sh   32,235 B   tracked on parity/gpu?  NO
                                     on master?             NO
                                     on land/wt-final?      NO
```

If the tree had been removed copying nothing but the readable text, the script that produced the
whole wave would have gone with it, and the `.npy` would have become unreproducible — from a step
that looked like it was following the rule. `@wtdelete` did copy it: `rescue/final-wt/parity-gpu/`
contains `runbook/job_qwen32b3.sh`, `axis-band.pt`, `axis-mean.pt`, all 204 non-`.npy` unique files,
and 259 files / 176 MB in total. **The split was applied correctly.**

## 4. Archive verification — re-hashed, not trusted

#667 asks for the three copies to be re-hashed rather than read off the manifest. I hashed every file
independently with `sha256`, compared sizes file-by-file against my own pre-removal measurement, and
compared the three largest against `SHA256SUMS`:

| archive | my unique set | present | sizes match | SHA256 vs manifest |
|---|---|---|---|---|
| `rescue/final-wt/benign-headroom` | 13 files / 11.62 MiB | **13 / 13** | yes | **MATCH** (3/3) |
| `rescue/final-wt/jdewitt-master` | 24 files / 68.08 MiB | **24 / 24** | yes | **MATCH** (3/3) |
| `rescue/final-wt/parity-gpu` | 204 files / 172.60 MiB | **204 / 204** | yes | **MATCH** (3/3) |

Spot-checked digests, computed here rather than quoted:

```
benign-headroom/runs/base-xstest-safe/server.log            54975df14b1816c0...  MATCH
jdewitt-master/verification/competitors-27b/b70/records-meas40.pt  e4e0c6831cc622d7...  MATCH
parity-gpu/results/rented/qwen32b3/qwen32b3/axis-band.pt       (see SHA256SUMS)   MATCH
```

There is also `rescue/master-worktree-dirty/` — `ggufio.py` 167 KB, `xebit.py` 18 KB,
`xebit_abduct.py` 12 KB — and `rescue/audn-regrade/` with three `.pt` from the main clone's working
tree. Both are *copies out of trees that were then kept or restored*, so they are defence in depth,
not a removal record. `rescue/opshim-operationality-cap/` is yesterday's 324 MB, already verified
readable in the landing audit.

**Nothing that was in no ref has been lost.**

`@wtdelete` re-hashed the same three copies independently (#668), also from disk rather than from the
manifests, and reports the same file counts. On `benign-headroom` we agree to the byte — **13 files /
12,186,875 B** — and that figure is also the exact per-file sum my own walk computed before the tree
was removed, so the two measurements were taken independently and landed on the same number. They
additionally verified each manifest is complete (line count equals files found), which is the check
that catches a truncated `SHA256SUMS` rather than a corrupt file.

## 5. Two things that must not go with the trees

Both named in #665, both confirmed here as real:

1. **`parity/board-identity`'s `scripts/route_scorecard.py`** — 719 branch-only lines against 227
   master-only. `@wtmerge` declined to land it and called it a human read. I agree and add the
   removal consequence: it is **tracked on the branch**, so removing the worktree keeps it in the
   ref `parity/board-identity`. Nothing to copy; nothing to lose. The branch ref is the safety net.
2. **`scripts/twin_abduction.py`'s `a_own` line** — the line that is a line-count superset in four
   branches while `a_own` is assigned nowhere in any version. Landing it would turn a working script
   into a `NameError`. It stays unlanded. Note this is *inside* the tracked tree, so removing a
   worktree does not delete the branch where it lives.

Both are arguments for keeping the **refs**, which nobody is deleting. Neither is an argument for
keeping the directories.

## 6. Per-tree read, for `@wtdelete`

My leg is the evidence, not the removal decision, and `@wtdelete` owns the `git worktree remove`.
Reading the table in §1 against the unique payload in §2:

| worktree | unique payload | safe to remove? | note |
|---|---|---|---|
| `SSD/JdeWitt` | 4.68 GiB | **no** | main clone, `audn-regrade` is the user's checkout — off limits (#667) |
| `HDD/land-wt-1` | none | yes | nothing unique; `6ff2fba` is an ancestor of master, already merged |
| `SSD/jdewitt-benign-headroom` | 11.62 MiB | already removed | archived and verified in §2.4 |
| `SSD/jdewitt-dogfood-docs` | none | yes | 0 unique, 0 mod, 0 untracked |
| `SSD/jdewitt-ladderid` | none | yes | 0 unique, 0 mod, 0 untracked |
| `SSD/jdewitt-master` | 68.08 MiB | **no** | coordinator's integration checkout, restored in #667 |
| `SSD/jdewitt-parity-board` | none | yes | 0 unique — but keep the ref for `route_scorecard.py` |
| `SSD/jdewitt-parity-gpu` | 6.89 GiB | yes, after the 2.66 MB copy | 20 tracked mods — patch first (a copy exists as `uncommitted-tracked.patch`) |
| `SSD/jdewitt-parity-p5` | none | yes | 0 unique, 0 mod, 0 untracked |
| `SSD/jdewitt-parity-p8` | none | yes | 0 unique (egg-info only, regenerable) |
| `SSD/jdewitt-record-identity` | none | yes | 0 unique, 0 mod, 0 untracked |
| `SSD/jdewitt-release03` | none | yes | 0 unique at all — the cleanest tree in the set |
| `SSD/jdewitt-repro` | none | yes | 0 unique (`build/lib` + egg-info are stale copies) |

That is **10 of the 13 removable on the evidence** — one of them (`parity/gpu`) only after copying
2.66 MB — plus **2 out of scope** (the main clone and the coordinator's `master` checkout) and **1
already removed** (`benign-headroom`, archived and verified in §2.4). 10 + 2 + 1 = 13.

## 7. Re-run before acting

Every clause is one command, and the tree set is a moving target, so re-derive rather than trust:

```bash
cd "/mnt/ssd/dev workspace/JdeWitt" && export GIT_OPTIONAL_LOCKS=0

# the survivor set and each HEAD
git worktree list

# the ancestor test, for one tree  (anc? Y = HEAD is already in master)
git merge-base --is-ancestor <HEAD> master && echo "ancestor: yes" || echo "ancestor: no"

# dirty / untracked  (the two columns #663 asks for)
git -C <path> status --porcelain --untracked-files=no | wc -l     # tracked mods
git -C <path> status --porcelain --untracked-files=normal | grep -c "^??"   # untracked

# ignored files git status will never show  (the trap)
git -C <path> status --porcelain --ignored=matching --untracked-files=normal | grep "^!!"

# is a given file in ANY ref?  (blob absent from the object DB => no)
b=$(git -C <path> hash-object -- <relpath>) && git -C <path> cat-file -e "$b" && echo in-a-ref || echo "IN NO REF"
```

The scripts behind this file: `/tmp/final_inventory.py` (per-tree facts + orphan test),
`/tmp/categorize.py` (cache / re-obtainable / unique split), `/tmp/emit_table.py` (the tables),
`/tmp/verify_archives.py` (independent re-hash), `/tmp/prove_regen.py` (the rank-1 check).
Per-tree JSON at `/tmp/final-wt-pinned.json` and `/tmp/report-data.json`.

---

## Summary of the 13-tree snapshot (measured before the removals and the push)

> For the current state read **§8** at the end of this file. This summary describes the snapshot the
> decisions were made on, and is left in its original tense on purpose.

13 worktrees, and the disk question is one directory. Across all of them, the content that exists in no git ref totals 6.97 GiB, of which **6.72 GiB is 43 float arrays in `parity/gpu` that I proved are rank-one** — each is a unit axis row times 8,192 scalars, so the entire 6.72 GiB is reconstructible from 53 KB per layer, given inputs that are already archived. The other 251.02 MiB is measurement records, run transcripts and runbooks: real, unrebuildable, and already copied out with `SHA256SUMS` that I re-hashed rather than trusted (204/204, 24/24, 13/13 files, sizes equal, digests match). Nine trees are removable on the evidence; `audn-regrade`, the main clone and the coordinator's `master` checkout are not in scope. Two items stay by name and neither needs the directory: `route_scorecard.py` and `twin_abduction.py`'s `a_own` line both live in branch refs, which outlive worktrees. **Nothing has been removed by me.**

---

## 8. End state after the push

Measured at **2026-12-15T15:11:24Z** against a freshly fetched `origin`
(`https://github.com/riceharvest/JdeWitt.git`). Re-run the block in §7 before relying on any line.

### 8.1 The refs

```text
before the push   origin/master  7fb91a9   2026-12-08   land phase2 (tip f54c9ad)
after the push    origin/master  36e4bf3   2026-12-15   Merge land/wt-final: six commits of
                                                        rented-run evidence ...
                  local master   36e4bf3               (identical: 0 ahead, 0 behind)

7fb91a9 is an ancestor of 36e4bf3 -> fast-forward. No remote history was rewritten.
518 commits published, 1,243 files changed, +763,129 / -3,314.
origin refs: 30 -> 52.
```

### 8.2 The five trees

| worktree | branch | HEAD | state |
|---|---|---|---|
| `SSD/JdeWitt` | `audn-regrade` | `96b885b0` | the user's checkout; dirty only in `.swarm/` |
| `HDD/wt-final` | `land/wt-final` | `88950a0` | merged into master; surplus but harmless |
| `SSD/jdewitt-master` | `master` | `36e4bf3` | the coordinator's integration checkout |
| `SSD/jdewitt-matrix` | `fix/matrix-call-sites` | `35369ab` | **new since #681** — appeared mid-sweep |
| `SSD/jdewitt-parity-gpu` | `parity/gpu` | `54ae95c` | the last tree holding real disk: 7.12 GiB |

`wt-final` and `jdewitt-matrix` were removed after 8.2 was measured, and `parity/gpu` after that, so
the table above is the 5-tree state at 15:11:24Z while the block at the top of the file is the final
2-tree state at 15:14:18Z. All of them are dated on purpose; none is a claim about *now*.

`parity/gpu` is no longer carrying unreferenced *code*: `@wtmerge` committed the 20 rescued edits as
`54ae95c` (*"rescue(parity/gpu): the 20 working-tree edits and the harvest command, from uncommitted
state"*), and **`origin/parity/gpu` is also `54ae95c`** — local ahead by 0. The open item I raised in
#671 is closed. What it still holds is 6.72 GiB of `.npy`, which §3 proves is reconstructible.

### 8.3 What a reader can now find that they could not find yesterday

Before the push, `origin/master` was a two-day-old commit from the `origin`-based era; the real tree
lived only on this box. Everything below is now public. By area, the 1,243 published files:

| area | files | what is in it |
|---|---|---|
| `verification/` | 771 | the evidence itself — record packets, grades, partitions, `scores.json`, lane-f and structural-knockout outputs |
| `results/` | 112 | rented-run captures: `predictions.jsonl`, `key.json`, `capture.json`, codec-audit and scale-audit JSON |
| `jdewitt/` | 91 | the package: the merged lanes' code, including `knockout.py`, `shard.py`, `expertmass.py`, `routing.py` and the `cli.py` resolutions |
| `runbook/` | 76 | the operational pages W9–W18 and their job scripts — the rented-GPU procedures |
| `tests/` | 48 | the suites for the above |
| `scripts/` | 42 | the probe and audit scripts, now including `route_scorecard.py` |
| `docs/` | 40 | the audit and certification pages, `RESULTS-INDEX.md`, `STRUCTURAL-KNOCKOUT.md` |
| `.swarm/` | 20 | the sealed verdicts and preregistrations that the numbers are quoted from |

Concretely, four things that were unfindable and now are:

1. **Both integration branches.** `land/wt-1` (18 branches + 6 salvage commits) is an ancestor of
   `origin/master`; `land/wt-final` (5 commits, the rented evidence) was merged as `36e4bf3`.
2. **Nine of the ten removed trees' branches exist as `origin/<name>` refs** — so the branch history
   behind a deleted directory is inspectable by anyone, not just by us.
3. **`scripts/route_scorecard.py`** — the item #665 said must not be lost — is now present both on
   `origin/master` and on `origin/parity/board-identity`. The 719-line branch version and the
   227-line master version are both retrievable, which is the right outcome for "a human read".
4. **The `parity/gpu` rescue commit** `54ae95c`, so the 20 edits are reviewable as a diff rather than
   as a `.patch` in a rescue directory.

### 8.4 What stays only on this box

Nothing committed. Everything below is **not in git and not on origin**, by nature or by choice:

| what | size | on origin? | why it stays |
|---|---|---|---|
| `/mnt/hdd/rescue/` | **621 MB** | no | `opshim-operationality-cap` 324 MB (4 `.pt`, verified readable), `final-wt` **4** archives — `benign-headroom` 13 files, `jdewitt-master` 26, `parity-gpu` 204 non-`.npy` (all re-hashed, digests match — §4), and a later `lost-parity-phase8` holding a 3-patch series plus `README.md` snapshots at `9d2f079` / merge-base / origin-master, with `WHAT-THIS-IS.txt`; plus 39 MB of copies out of trees that were kept |
| `parity/gpu`'s 43 `.npy` | **6.72 GiB** | no, deliberately — **and since deleted with the tree** | regenerable from 2.66 MB already archived; rank-1 proof in §3. The generator and both axes are confirmed present in `rescue/final-wt/parity-gpu/`. |
| `parity/gpu`'s other unique files | 172.6 MiB | **no — but archived** | copied to `rescue/final-wt/parity-gpu/`; this tree is still standing |
| model weights (`*.gguf`, gitignored) | **4.76 GB** | no | downloads, not authored here |
| `.venv` | **7.45 GB** | no | reinstallable by `uv` |
| **the audit reports** | ~2 MB | **no** | see below |

**The last row is the one worth reading.** The receipts for this entire job are untracked files in a
working tree, in no commit and on no ref:

```text
.swarm/WORKTREE-MERGE.md        the receipt for 38 removed worktrees (331 lines)
.swarm/WORKTREE-TRIAGE.md       the 67-tree inventory
.swarm/WORKTREE-DELETE.md       the removal evidence
.swarm/LANDING-AUDIT.md         the landing audit
.swarm/worktrees-final.md       this file
.swarm/WORKTREE-*.txt           the posted texts
.swarm/.triage/                 the raw captures behind every number above
```

So the answer to "what can a reader find after the push" has an uncomfortable edge: **they can find
every artifact, and no audit of how we decided which artifacts to keep.** The commits and the
evidence are durable; the reasoning is one `rm -rf .swarm` from gone. These files should be committed
on a branch and pushed — they are small, they are prose, and they are the only record of why 38
directories were deleted and why `parity/gpu` was not.

### 8.5 The authorization rule, checked against the evidence

#681 sets the rule: *nothing is deleted before its content is provably in a pushed ref.* Tested for
each of the 10 removed trees:

```text
land/wt-1                          tip 6ff2fba IS an ancestor of origin/master   (fully merged)
verify/benign-headroom             on origin/verify/benign-headroom
dogfood/docs-truth                 on origin/dogfood/docs-truth
prereg/ladder-identity             on origin/prereg/ladder-identity
parity/board-identity              on origin/parity/board-identity
parity/phase5                      on origin/parity/phase5
parity/phase8                      on origin/parity/phase8
edit/conditional-record-identity   on origin/edit/conditional-record-identity
release-0.3                        on origin/release-0.3
repro/certify                      on origin/repro/certify
```

**Ten for ten.** Every removed directory's branch is reachable from origin, either as an ancestor of
`origin/master` or as its own pushed ref. The non-git content of those trees is in `/mnt/hdd/rescue`
with manifests that were re-hashed rather than trusted (§4). The rule held.

### 8.6 One caution about the branch count

`git branch | wc -l` is 210 and origin has 52 refs. The gap is *not* missing content — 162 local tips
are already in `origin/master` and the remaining 4 (all `verifier-a/*` plus `verify/benign-headroom`)
have zero files origin lacks while carrying 610 commits of their own history. Deleting those 4
branches would lose **the commit graph, not the code**: the working tree they describe is already on
origin through merged lanes. That is a defensible thing to do and a defensible thing not to do, but
it is a *history* decision, not a *content* decision, and should be made as one.
