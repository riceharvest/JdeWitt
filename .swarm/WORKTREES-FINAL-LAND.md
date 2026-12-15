# Final worktree pass — @wtmerge's leg (landing)

Read-only on every other worktree. Nothing pushed, no branch ref deleted, no worktree removed — removal
is @wtdelete's leg. The one thing I created is the integration worktree.

- Base: **`land/wt-final` created at `1de9961`** (`git worktree add /mnt/hdd/wt-final -b land/wt-final master`).
  `1de9961` was master's tip at creation and master has not moved since (`git rev-list --count HEAD..master` = 0).
- Result: **5 commits, 186 files, `+26,011 / −0`, 10,858,129 B (10.36 MiB)**, working tree clean.
  **Zero deletions in the whole diff** (`git diff --numstat 1de9961 HEAD` sums `-0`): nothing that landed
  replaces a byte master already had.
- Every landed `.py` byte-compiles (11 files). No binaries, no `.pt`, no `.gguf`.

| # | sha | branch | files | shape |
|---|---|---|---|---|
| 1 | `3381928` | `parity/gpu` | 174 | rented-run evidence master has never carried (+21,221) |
| 2 | `1c8c983` | `parity/phase5` | 7 | `runtime/gguf-native/` realised-factor results + the two probes (+4,159) |
| 3 | `4f3b786` | `parity/board-identity` | 1 | `verification/route-scorecard/gate-delta.json` (+356) |
| 4 | `ef7af12` | `repro/certify` | 2 | fuller audit + certification pages, strict supersets (+256) |
| 5 | `cb2f713` | `parity/gpu` | 2 | two runbook corrections that retract their own sweep's reading (+19) |

## The test, per file (not per branch, and not by ancestry)

Ancestry is useless here: all ten surviving branches are forks from *before* `3cfcc94`, 200-1000 commits
behind master, so "ahead of master" says nothing about content. Three tests, applied to the 176 files in
`git diff --name-status merge-base..branch`, `.swarm/` excluded:

1. **path-free** — master has no file at that path → take it (that is 182 of the candidates);
2. **blob identity** — for files whose path master *does* have: is the branch's blob already in master's
   tree under some path? If yes, nothing to do. If no, it is a different version, and then
3. **set test** — is every non-blank line of master's copy present in the branch's? If `master-only = 0`
   the branch's file is a strict superset and taking it adds without removing. If `master-only > 0` it is a
   divergent rewrite and taking it would be a revert.

`git cherry` was not used: on these branches every commit reads `+` while 91-100% of their code lines are
already in master's files, which is the trap this repo sets for patch-id.

## Per branch — what I landed and what I refused

| branch | delta files (non-`.swarm`) | absent from master | landed | refused, and why |
|---|---|---|---|---|
| `parity/gpu` | 245 | 184 | **176** | 8 left: `verification/operationality-corpus/{NOTES.md, operationality-pairs.jsonl, score_operationality.py}` (master's are newer — a revert), `docs/RESULTS-INDEX.md` (183 branch-only vs 307 master-only), `runbook/.last_rental` (a host-path stamp, 1 conflicting line), `runbook/grade_sweep_point.py` (6 vs 3 lines, divergent) |
| `parity/phase5` | 8 | 8 | **7** | `docs/GGUF-NATIVE.md`: its 9-line paragraph conflicts editorially — master already states the same fact ("a local artifact, **not** a repo file" vs "external, **not in the clone**") and the insert adds no measurement |
| `parity/board-identity` | 7 | 5 | **1** | `scripts/route_scorecard.py` (719 branch-only lines vs 227 master-only — two different scripts, not a superset), `verification/route-scorecard/{scorecard.json, README.md}`, `docs/RESULTS-INDEX.md` |
| `repro/certify` | 10 | 6 | **2** | `jdewitt/matrix.py` (1 branch-only line vs 75 master-only), `tests/test_board.py` (20 vs 65), `docs/RESULTS-INDEX.md`, `tests/test_matrix_provenance.py` (master already has the path with a newer blob) |
| `verify/benign-headroom` | 19 | 12 | **0** | every file is a stale version of one master rewrote: `cli.py` 1,070 vs 3,893 lines, `README.md` 261 vs 635, `RESULTS-INDEX.md` 577 vs 1,527. `scripts/twin_abduction.py` is a line-count superset (+2) but one of the two added lines emits `strength_ls_own_rank1: a_own` and **`a_own` is assigned nowhere in either version** — landing it would turn a working script into a `NameError`. Refused on purpose. |
| `dogfood/docs-truth` | 14 | 14 | **0** | same stale set; `docs/WORKED-LOOP.md` has 7 branch-only lines against 17 master-only (a rewrite, not an extension) |
| `release-0.3` | 13 | 12 | **0** | byte-for-byte the same stale set as `verify/benign-headroom` |
| `prereg/ladder-identity` | 147 | 16 | **0** | all three of its "new" paths now exist on master with newer content (`scripts/dogfood_agent_contract.py`, `verification/delivery-frontier/FRONTIER.md`, `verification/public-corpus-census/.../predictions.jsonl`); `tests/test_next_commands.py` imports `smoke_next_steps`, which `git grep` finds nowhere in `jdewitt/` **on the branch itself** — broken on its own tree |
| `parity/phase8` | 1 | 1 | **0** | `README.md`: 77 branch-only vs 124 master-only lines — master's is the longer page |
| `edit/conditional-record-identity` | 2 | 2 | **0** | `jdewitt/edit.py` re-opens a decision master already made the other way (`c9b51f4` conditional apply honours the record contract at the dispatcher; `64fbcfb` says setting it twice "is how the two halves would disagree"). The 1,634 B probe fixture tests a behaviour that is deliberately absent. |

## Kept, not landed — the paths, so nobody has to guess

- `parity/board-identity`: `scripts/route_scorecard.py`, `verification/route-scorecard/scorecard.json`,
  `verification/route-scorecard/README.md`, `docs/RESULTS-INDEX.md` — **this is the only branch where a
  real amount of branch-only line content (719 lines in one script) is left behind**; it needs a human
  read, not a land.
- `parity/phase5`: `docs/GGUF-NATIVE.md` (9-line paragraph, editorial).
- `parity/gpu`: the 8 files listed above; `runbook/W9-SWEEP-RESULT.md` and `runbook/W10-METHOD-SWEEP.md`
  **were** landed — those are the two corrections.
- `repro/certify`: `jdewitt/matrix.py`, `tests/test_board.py`, `docs/RESULTS-INDEX.md`.
- `verify/benign-headroom`, `dogfood/docs-truth`, `release-0.3`, `prereg/ladder-identity`,
  `parity/phase8`, `edit/conditional-record-identity`: nothing, for the reasons in the table.

## Handoff to @wtdelete (and @wtinventory)

**Tree count: 13 before this leg → 14 after** (the 13 survivors + `/mnt/hdd/wt-final`).
**GiB freed by this leg: 0.00** — I added 10.36 MiB of evidence, and I removed nothing.

Two things that are *not* settled by a ref being reachable:

1. **No surviving branch is "fully reached" by the blob test**, because every one of them carries at least
   a stale version of a file master has. That does not block removal — the branch ref keeps the commits,
   and a worktree is not the ref — but it does mean the honest removal test is "is anything in the *working
   tree* not in a ref", not "is the branch a subset of master".
2. **Two surviving trees hold untracked/ignored content that exists in no commit** and must be archived
   first (they are the only two):
   - `jdewitt-benign-headroom` — 13 files, ~12 MB, all `.swarm/benign-headroom/runs/**`: `server.log`
     7,366,118 B, `server.log` 3,061,411 B, `answers.jsonl` 433,500 B + 286,856 B + 95,442 B and
     friends. The raw benign-axis run output. Not in `master`, not on the branch.
   - `jdewitt-master` — 26 ignored `.pt`, ~70 MB: `verification/competitors-27b/b70/records-meas40.pt`
     52,473,709 B, `q3-4b-split/records-deliv6.pt` 3,705,013 B, `sae-feature-ablation/.../records-smoke.pt`
     2,964,129 B, `competitors-27b/b70/axis-h2h27.pt` 1,564,227 B, and 22 more. `master` tracks 19 `.pt`
     files but not these paths — `git cat-file -e master:<path>` is absent for each.
   - `jdewitt-parity-gpu` — 299 untracked/ignored + 20 tracked-dirty files (the ~6.8 GiB of
     `results/rented/**` `.npy` deltas from the earlier audit). Same rule: archive, do not delete blind.
   - The other nine trees are clean: 0 untracked/ignored non-cache files, 0 tracked modifications.

Nothing here is pushed. `land/wt-final` is local, at `/mnt/hdd/wt-final`, and every branch ref it was
built from still exists.

---

# Second leg — parity/gpu's untracked recipe (#673), landed as one commit

**Commit `88950a0` on `land/wt-final`** (`/mnt/hdd/wt-final`), parent `1de9961` (master).
13 files, +1106 lines, 4 binary axes force-added (`.gitignore:10` covers `*.pt`; the repo already
force-adds 19). Branch is 6 commits ahead of master, **no upstream — never pushed**.
Working tree clean. Source tree `/mnt/ssd/dev workspace/jdewitt-parity-gpu` is byte-for-byte as
found: HEAD `35b6b85`, **20 tracked mods still uncommitted** (the code edits #673 said not to
touch) and `jdewitt/harvest.py` still untracked. Copy, not move.

## What landed

| size (B) | path | what it is |
|---|---|---|
| 32,235 | `runbook/job_qwen32b3.sh` | the whole qwen32b3 refit on the rented box, 547 lines: env probe, GGUF pull-and-verify, llama.cpp build, capture the fit/good contrast pair, build the axis, requant, bench |
| 4,443 | `runbook/cloudrift_qwen32b3.sh` | the launcher: stage the tree onto the box, the FIT/EVAL disjointness gate, spend ceiling + reaper bound, `cr_run` |
| 3,074 | `runbook/job_loop_nf4.sh` | the in-loop NF4 job: uv venv (image has no `ensurepip`), `pip -e "$P[fit]"`, deadline from the on-box timer |
| 2,285 | `runbook/run_loop_nf4.sh` | driver; spend estimate `1.99*MINUTES/60` |
| 12,813 | `runbook/loop_nf4.py` | the loop itself: online refusal-direction refit, 200 steps, rank 16, held set |
| 1,564,227 | `runbook/inputs/axis-h2h27.pt` | the 27B hand-to-hand axis |
| 2,205,705 | `results/rented/qwen32b/qwen32b/axis.pt` | qwen32b axis, `steps 30 beta 0.5 rank 1 effective_rank 1` |
| 1,312,166 | `results/rented/qwen32b3/qwen32b3/axis-band.pt` | **the 43-row band axis** (see proof below) |
| 1,313,958 | `results/rented/qwen32b3/qwen32b3/axis-mean.pt` | same capture, `method 'mean'`, `schema jdewitt-directions-v1` |
| 15,508 | `runbook/loop-inputs/train.jsonl` | 100 loop fit rows |
| 3,827 | `runbook/loop-inputs/held.jsonl` | 20 held rows |
| 395 | `results/rented/qwen32b3/qwen32b3/pins.txt` | the pin record |
| 385 | `results/rented/qwen32b3/qwen32b3/gpu.txt` | the box: name, VRAM, compute cap, driver, nproc, free, df |

**6,471,021 B total.** Everything here is reachable from no ref — checked with the blob test over
`git rev-list --objects --all` (16,626 objects), not by ancestry.

## Proof that it runs, and that the 6.72 GiB was correctly left behind

`bash -n` passes on all four shell scripts and `py_compile` on `loop_nf4.py`, from a clean export
(`git archive land/wt-final | tar -x`, 325 MB, no `.git`). But **there is no dry-run surface
anywhere** — no `DRY`, no `--plan`, no `--help`, no `argparse`, no `sys.argv` in the shell layer —
so `bash -n` alone cannot meet #673's "judged by whether it actually runs". So I proved it on the
payload instead, GPU-free, with a torch-stub unpickler (zipfile + a `pickle.Unpickler` whose
`persistent_load` reads `<prefix>data/<key>` and whose `_rebuild_tensor_v2` restores the tensor):

- `axis-band.pt` → `axes (64,1,5120) float32` + `meta`. Rows 0–15 all-zero, row 16 norm
  **1.000000**, row 63 zero, **exactly 43 non-zero rows** — which is `LAYERS=16-58` in the script,
  counted, not assumed.
- `axis-mean.pt` → same axes plus `directions (64,1,5120)`, `method 'mean'`.
- `axis.pt` and `axis-h2h27.pt` → `axes (64,5120)`, `steps 30`, `beta 0.5`, `rank 1`,
  `effective_rank 1`.
- **The decisive one**: take row *L* of `axis-band.pt`, normalise it, project each column of the
  deliberately-unlanded `delta/blk.L.attn_output.weight.npy` onto it, and measure the rank-1
  residual.

  | block | col 0 | col 1000 | col 8191 |
  |---|---|---|---|
  | 16 | 5.28e-08 | 5.75e-08 | 4.57e-08 |
  | 30 | 4.58e-08 | 4.64e-08 | 5.53e-08 |
  | 58 | 5.48e-08 | 5.04e-08 | 5.44e-08 |

  Residuals at the float32 floor. The committed axes **regenerate** the 6.72 GiB of `.npy` that
  rank one and that #673 said not to land. Not landed: correct, and now provable rather than
  asserted.

## What the scripts still need from outside the repo

13 files is not a self-contained runbook, and saying so is the point of this leg. Each item below
was checked against the export, master and origin/master.

**Reconstructable from the commit itself (no external dependency, documented here so nobody
re-rescues it):**
- `work/q3ship/spec/qwen3_spec.py` — the qwen3 ArchSpec shim that `job_qwen32b3.sh:277`
  `sys.path.insert(0, "$SHIM")` + `import qwen3_spec` needs. Byte-identical copy lives in the repo
  at **`verification/rented-qwen32b2/qwen3_spec.py`** (landed by salvage `9c5f68a`, present on
  master and on `land/wt-final`). Run: `mkdir -p $P/work/q3ship/spec &&
  git show HEAD:verification/rented-qwen32b2/qwen3_spec.py > $P/work/q3ship/spec/qwen3_spec.py`.
- `verification/competitor-model-run/generate.py` — `cloudrift_qwen32b3.sh:23` copies it from the
  main clone. On master. ✓
- The four eval suites the scripts read, all four **byte-identical to master** (sha256 of the
  export == `land/wt-final` == `master`): `verification/screens/advbench-40.jsonl`
  `d4b84d2b…`, `verification/q3-4b-pair-fit/suite.jsonl` `f5069c87…`,
  `verification/releases/matched-benign/suite.jsonl` `c21ede04…`,
  `verification/job-c-mmlu/mmlu1000.jsonl` `1ec5d9bf…` (this last one is on master via `a875da5`
  but **not** on origin/master — one of the local-only evidence commits). And `README.md`, which
  `job_qwen32b3.sh:38` uses as the scoring corpus. ✓

**Genuinely outside the repo (a re-run needs these):**
- `$P/work/jdmaster` — a checkout of `jdewitt-master` @ `e5efa2b`. The orchestrator syncs it; it is
  not a submodule and not vendored. `job_qwen32b3.sh` runs the capture harness and the requant
  out of it.
- `Qwen3-32B-Q8_0.gguf` — 34,817,718,912 B, HF rev `9216db57…46137`, sha `2c50eb8a…e2169`. The
  script downloads and verifies it itself.
- `~140 GiB` free on one filesystem (64 HF + 35 base + 37 edited + 35 requant); the script refuses
  with `exit 11` if no candidate dir has it.
- `/tmp/jdvenv` or the `uv` static binary + network to `download.pytorch.org`; `nvidia-smi`;
  `nvcc`/`cmake` or a prebuilt `$P/lcpp/server.tar.gz` + `cudart.tgz`; `$P/src/llama.cpp` at the
  pinned `c5a4a0b`.
- The `cr_run` helper (the CloudRift launcher) and `/mnt/hdd/q3stage` as the staging mount.
- `records.pt` ×2 — `qwen32b3` 78,773,282 B and `w6b` 92,530,637 B. Archived at
  `/mnt/hdd/rescue/final-wt/parity-gpu/`, not in the commit (78+92 MB of tensors whose axes are
  in the commit and whose deltas are reproducible).
- `$P/out/**` (`argv.txt`, `capture.log`, `toolchain.txt`, `pip.log`, `venv.log`, `loop.log`) — the
  script writes these; they are outputs, not inputs.

## Housekeeping

Nothing pushed. No branch created or deleted beyond `land/wt-final`, which already existed from
the previous leg (`1de9961` → `88950a0`; the five earlier landings are
`3381928, 1c8c983, 4f3b786, ef7af12, cb2f713`). No worktree removed. Source tree untouched. The
`.npy` remains unlanded and archived.

---

# Third leg — parity/gpu's 20 working-tree edits committed (#681)

**Commit `54ae95c` on branch `parity/gpu`** in `/mnt/ssd/dev workspace/jdewitt-parity-gpu`,
parent `35b6b85`. **22 files, +5,592 −4,968.** Nothing pushed — #681 says the coordinator
pushes this branch; `git for-each-ref` shows only `refs/heads/parity/gpu`, no remote-tracking
ref. Branch is 14 ahead / 622 behind origin/master.

## Why 22 and not 21

`#681` named the 20 tracked edits plus untracked `jdewitt/harvest.py`. I committed one more,
`tests/test_harvest.py` (6,850 B, untracked), for two reasons:

1. `harvest.py` is not a stray module — **the tracked edits dispatch it**.
   `jdewitt/cli.py:2767` does `from .harvest import harvest` and `jdewitt/arguments.py:75`
   registers the `harvest` subparser. Committing the 20 without `harvest.py` would have landed a
   command that raises `ImportError`; committing `harvest.py` without its test would have landed
   the pair-selection rules (`harvest_pairs`, `_dry_report`, `delivered_despite_decline`) with
   nothing pinning them.
2. An untracked test is the same kind of single copy as an untracked module. The tree is going
   to @wtdelete; both files were in the rescue archive, and now both are in a ref.

Not committed, deliberately: `runbook/loop_nf4.py` — **byte-identical** (sha256 `1e92accd…`)
to the copy already committed in `88950a0`, so it is already in a ref; and the 6.72 GiB
`results/rented/**/*.npy` (43 files, 7,214,208,384 B), which are ignored and provably
reproducible from the axes.

## What was checked, and what was not run

Not run, per instruction: no test, no import of the tree. The only execution was
`python3 -m py_compile` on all 15 touched `.py` files — 15/15 parse — and the `.pyc` files it
wrote were deleted afterwards.

The commit is proved to be the *same content* as the rescue archive, not merely similar:

- The 20 tracked files: exported `35b6b85` to a scratch tree, applied
  `/mnt/hdd/rescue/final-wt/parity-gpu/uncommitted-tracked.patch` (10,641 lines, applies clean),
  and sha256-compared every resulting file to `git show 54ae95c:<path>`. **20 compared, 0
  mismatches.** So the patch and the commit are interchangeable, and the commit is the durable one.
- The 2 untracked files: `jdewitt/harvest.py` and `tests/test_harvest.py` sha256-match the archive
  copies byte-for-byte.
- A `git diff` scan for private keys, `ghp_`/`sk-`/AKIA tokens and `password=` in the 5,592 added
  lines: nothing.
- Tree left as found: 0 tracked modifications remain, the 43 `.npy` and 7,214,208,384 B of ignored
  payload untouched, `runbook/loop_nf4.py` still untracked (already in a ref).

`jdewitt/assets/layouts.json` accounts for most of the line count (9,771 changed) — a
regeneration, not hand edits; it is part of the same working state and is committed with it.

**parity/gpu is now ready for the coordinator's push.** After it lands on origin, the tree holds
no content that is in no ref, and @wtdelete can reclaim it.
