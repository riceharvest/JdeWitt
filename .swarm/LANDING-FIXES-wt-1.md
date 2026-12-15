# `land/wt-1` — fixes, and what is still not fixed

`fix/land-wt-1`, cut from `land/wt-1` @ `6ff2fba`. The audit this answers is
`.swarm/LANDING-AUDIT.md` (`@wtinventory`, board #644, verdict **DO NOT MERGE**).
Nothing here is pushed; `master` was not touched; `/mnt/hdd/land-wt-1` was not used.

Interpreter for every number below: `/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python`
(`3.12.12`, `torch 2.14.1+xpu`) — not the linuxbrew `3.14` that `gate_all.py` probes and
that produced the "torch is a stub" excuse the audit retired.

---

## The shape of all of it

Every defect the audit found, and two more it did not, are one failure mode: **a consumer
landed, its producer did not.** D1 is that shape with the polarity reversed — the landing
shipped the *branch's* old file whole and thereby deleted master's producers.

The audit's D1 named `jdewitt/ggufio.py`. A symbol-level sweep of *every* `.py` master
ships, against this branch, found **three** files reverted this way, not one:

| file | symbols master had and the landing lost | reverting commit |
|---|---:|---|
| `jdewitt/ggufio.py` | 41 | `a443e27` (`ab/t_ab35f07b`) |
| `jdewitt/rewrite.py` | 5 | `a443e27` |
| `scripts/provenance_audit.py` | 2 (`CHECKED_FIELDS`, `declared_gaps`) | `3c069de` (`parity/phase7`) |

plus two **signatures** narrowed in place, which no symbol sweep can see:

| file | what was dropped | by |
|---|---|---|
| `jdewitt/bank_apply.py` | `allow_inverted_strength` (and `_build_edits`' `factors`, the SCALE_INVERTS gate) | `a443e27` |
| `jdewitt/space_loop.py` | `allow_inverted_strength` on `start_job` / `_run_job` | `871bf72` (`ab/t_77978112`) |

---

## D1 — the silent revert of master. **FIXED**

`a443e27` brought `jdewitt/ggufio.py` (+211/−1937) and `jdewitt/rewrite.py` (+50/−283)
whole from branch tip `c72d89c`, with git raising no conflict on either. Effect: 46
top-level symbols gone, `import jdewitt.stream` fails, `gguf-stream-edit` /
`gguf-stream-revert` are dead, the CLI converts the breakage into a false
`EXTRA_MISSING` telling users to `pip install jdewitt.ggufio` (no extra provides it),
`absence_audit` fails on `sibling_bias_edits`, and — not in the audit, found here —
**7 test modules cannot be collected at all**, so `pytest` could not run on the branch:

```
ImportError: cannot import name 'reader_logical_shapes' from 'jdewitt.ggufio'  → test_bias_projection
ImportError: cannot import name 'save_whole_file_revert'  → test_codec_floor, test_twin_transplant
ImportError: cannot import name 'REVERT_LOG_ENTRY'        → test_moe_router_shared
ImportError: cannot import name 'REVERT_LOG_END'          → test_refusal_paths, test_revert_integrity, test_stream_apply
```

**How it was fixed.** Not by reverting the branch. Each file is now master's version with
that branch's *own* delta re-applied on top, derived from the branch tip against the
branch's own merge-base (so it is the branch's contribution and nothing else):

* `ggufio.py` — base `master:jdewitt/ggufio.py` (3,102 lines), then
  `git diff 6b0c7ea c72d89c -- jdewitt/ggufio.py` three-way applied and the seven
  genuine conflicts resolved by hand: master's newer `preview_edit`/`compare_edit` keep
  their stratified sampling and rounding, and gain the branch's `device=` codec path,
  `_READER_CACHE`/`_reader(path)` and the `codec_name` re-encode. Result vs master:
  **+69/−19, all of it the branch's contribution; 41/41 lost symbols restored, 0 master
  symbols missing** (AST diff of top-level names).
* `rewrite.py` — master's file, branch delta applied (same `device=` plumbing), plus
  `fingerprint_block()` restored from the `82a1e3d` graft (24 lines, field for field).
  **5/5 symbols restored**, +39/−2 vs master.

Proof of provenance, not assertion:

```
git log --oneline --first-parent -S'def save_whole_file_revert' land/wt-1 -- jdewitt/ggufio.py
  a443e27 land: ab/t_ab35f07b (c72d89c)          ← the removal
  bd44916 merge ab/t_41ca682b: …                 ← the addition, on master
git log -S'def sibling_bias_edits'  master -- jdewitt/ggufio.py   → ab41594 (2026-11-30)
git log -S'def guard_edits'         master -- jdewitt/ggufio.py   → 224a79c (2026-12-09)
git log -S'def save_whole_file_revert' master -- jdewitt/ggufio.py → 7a1f1a1 (2026-11-26)
```

None of `ab41594`, `224a79c`, `7a1f1a1` is an ancestor of the branch base `6b0c7ea`
(checked with `git merge-base --is-ancestor`), which is exactly why the branch's copy
could not contain them and why taking it whole deleted them.

Checks: `import jdewitt.stream` → OK; `jdewitt gguf-stream-edit --help` → rc=0;
`scripts/absence_audit.py` → rc=0 (it names `sibling_bias_edits` when it is missing).

## D3 — `bank_apply` read a key its producer never set. **FIXED**

`bank_apply.py:302`/`:516` emitted `bank.bundle.verified` from `resolved['bundle']`.
`bank.resolve()` returns `registry.bundle_report()`, whose field for that claim is
`digest_verified` (and which raises on a mismatch long before those lines). `verified`
was the pre-rename key from `ab/t_77978112`, whose `bank.py` the landing did not take.

Both sites now read `resolved['bundle']['digest_verified']` **by name**. Not `.get()`:
a falsy default would report an unverified bundle instead of failing, which is the one
thing that field may not do. The emitted key stays `verified` because
`verification/space/cpu-proxy-2vcpu/make_report.py:210` reads it.

Restoring master's `ggufio.py` also restored `guard_scale`, which `bank_apply` had lost
along with `allow_inverted_strength` — the shipped 4B entry (strength 1.5, unit basis,
along-axis factor −0.5) then refused in the *codec probe*. So master's plumbing came
back with it: `_build_edits` returns `factors` again, `bank_apply` refuses `SCALE_INVERTS`
before the probe and the writer unless the caller says otherwise, `_select_edit_type`,
`rewrite_with_edits` and `compare_edit` all get `allow_inversion`, and the report carries
`entry.effective_along_axis_factor` and `entry.allow_inverted_strength`. That also fixed
a live break nobody had run: `cli.py:2499` passes `args.allow_inverted_strength`
(positionally, into what was then `codec_device`), and `edit.py:1856` passes it by
keyword — **`jdewitt bank-apply --allow-inverted-strength` raised `TypeError`/`AttributeError`
on the landing.** `tests/test_bank_apply.py` got master's `_apply` helper (the explicit
over-ablation declaration) and master's `test_an_over_ablating_entry_refuses_and_names_the_factor`
back, keeping the branch's own new test.

## D2 — three files from the unlanded `repro/certify`. **FIXED by landing the producer**

`tests/test_matrix_provenance.py`, `scripts/board_provenance_audit.py`,
`scripts/board_provenance_backfill.py` were salvaged by `9c5f68a` from `repro/certify`,
which was never landed (`git merge-base --is-ancestor` → false). Their producers existed
on no ref in this tree.

**Decision: land the producer, not drop the consumer.** The 11 tests are real and they
test committed artifacts, so dropping them would have deleted the only coverage of a rule
the tree already documents. Landed from `repro/certify` (its own delta, base `3b4c2af`):

* `jdewitt/matrix.py` — `_provenance_problems`, `_argv_fields_ok`, `FULL_SHA256` and the
  `problems.extend(...)` call in `_row` (+57).
* `jdewitt/board.py` — `provenance_reasons` and its `verdict_for` integration, plus the
  `RULE` text (+90). This is a **behaviour change**: a board that cannot name its base
  bytes and its serve argv is now `unmeasured` before any count is read.
* `tests/test_board.py` — the two fixtures certify had to amend for that rule (+55).
* `verification/competitors-27b/b70/base-provenance.json` — the digest sidecar, without
  which `test_the_b70_adapter_board_is_refused_once_its_base_is_pinned` returned early
  and passed vacuously.

One test needed a correction beyond the port, and it is worth naming because it is the
salvage's own defect: certify asserts `adapter_sha256 absent` on
`board-ours-adapter-4.0-b70.json`, but that board was backfilled with its adapter digest
at `6f5357c`, so the assertion describes a file that no longer exists. The leg is now
pinned against the same document with the field removed, and the record that is really
there is asserted for what it does say (`artifact_sha256 == base`), so the test cannot
rot into a tautology. Now: `scripts/board_provenance_audit.py` and
`board_provenance_backfill.py` **run** (they died at import), `test_matrix_provenance.py`
**12 passed**.

## Also fixed, same sweep, same shape

* `scripts/provenance_audit.py` — `3c069de` (parity/phase7) silently reverted master's
  version: `declared_gaps()` (a record may declare its own gap in `evidence_gaps`) and
  the whole `status: void` / retracted branch, 70/−78 lines. Master's both, phase7's
  `audit` record kind and `classified` register kept. The gate now reports
  `200 records, 0 failures, 152 in the register, 1 retracted` — identical to master —
  instead of failing a void packet for the gaps its own retraction declares.
* `job_import_graph.py` — `quants_cuda` (new at `a443e27`) imports torch at module scope
  and was not in `EXTRAS`, so the gate failed. Declared.
* `help_audit.py` — `bank_apply.py` (×2) and `vocabrestring.py` hand back
  `f'jdewitt gguf-inspect …'` instead of `cli_line(...)`, which is exit 127 in a source
  checkout; the gate names all three. Restored to `cli_line`. Gate rc=0.
* `evidence_map` — `docs/RESULTS-INDEX.md` was stale (1285 vs 1486 evidence files);
  re-rendered with the command the gate names.
* `gate_registry` — `board_provenance_audit.py` and `vocab_restring_check.py` were
  gate-shaped and in no row. Both now named in `KNOWN_UNREGISTERED` with the reason
  (`board_provenance_audit --check` is red on 37 of 42 committed boards — a data state,
  not a code defect; adding the row and re-recording the boards is one act, not two).
* ruff: 3 new `E741`s (`runbook/drive_mmlu5.py` ×2, `tests/test_rdo.py`) renamed;
  `ruff check jdewitt scripts runbook` → **All checks passed** (master's own state).
  17 further findings remain in `verification/**.py`, which the project's ruff row does
  not lint and which this branch does not touch (listed at the bottom).
* `notebooks/validate_notebook.py` — the pinned `start_job` signature was never moved
  with the shard kwargs; re-recorded deliberately, with the reason at the pin.

## Receipts

* `.swarm/WORKTREE-MERGE.md` — the 331-line receipt for 38 irreversible worktree removals
  was untracked in the main clone, so the evidence for 38 deletions was not on the branch
  it justifies. Committed **verbatim** (byte-identical, `f88aefb5…`) with a corrigenda
  section naming the three statements this audit showed false — its "no master file
  reverted" line, its incomplete deferral list for `a443e27`, and its attribution of red
  tests to a "torch stub".
* `.swarm/rescue/opshim-operationality-cap/PROVENANCE.md` — line 17 claimed `op-axis.pt`
  and `op-added-axis.pt` "were tracked on the branch and survive in the ref
  `opshim/operationality-preset`". False, and exactly the shape that loses an original:
  `.gitignore:10` is `*.pt`, `git cat-file -e` finds neither on that ref (the ref holds
  `REPORT.md` and the three fit reports), and `/mnt/hdd/rescue` holds the only copies.
  Corrected, the table now carries all four archived files with byte counts and digest
  prefixes (verified on disk: 862d554b284e57d3 / 1414ace81add4000).

---

## Verification

Every number on this branch, `.venv` interpreter, `pytest -o addopts=''`.

**Before (`land/wt-1` @ `6ff2fba`)**

| | count |
|---|---|
| full suite | **cannot run** — 7 modules uncollectable (`ImportError` from `ggufio`) |
| the audit's 12 touched test files | **36 failed, 170 passed, 1 skipped, 7 errors** |
| — D3 (`bank_apply` `KeyError: 'verified'`) | 8 in `test_bank_apply`, 5 + 7 errors in `test_space_loop` |
| — D2 (`repro/certify` symbols) | 11 in `test_matrix_provenance` |
| — pre-existing on master | 12 in `test_space_stage` |

**After (this branch)**

| | count |
|---|---|
| the audit's same 12 files | **12 failed, 203 passed, 1 skipped, 0 errors** |
| — landing-attributable | **0** |
| — pre-existing `test_space_stage` | 12, byte-identical failures on `master` |
| full suite, direct | **97 failed, 2,998 passed, 3 skipped, 0 errors** (268 s) |
| full suite, `pytest_ratchet`'s archive | 93 failing — against **94 on `master` @ `3cfcc94`** by the same measure |
| landing-attributable failures in the full suite | **0** — for all 31 failing test files, the per-file failure count is identical to `master` (97 vs 97 summed), so every remaining red is pre-existing and named |
| `ruff check jdewitt scripts runbook` | All checks passed |
| changed modules | 22/22 import; `scripts/board_provenance_audit.py` and `board_provenance_backfill.py` run |

`scripts/gate_all.py` @ this commit: **18/21 green, 2 declared non-green, 1 regression.**
Before: 8/22 green, 2 declared, 12 regression. The single remaining regression is
**`pytest_ratchet`, and it is red on master already**: `master` @ `3cfcc94` reports
`94 failing exceeds the ratchet of 83 by 11`; this branch reports `93 failing ... by 10`
— one fewer failing test than the tree it would merge into. Re-recording the ratchet (or fixing those
94) is a separate decision, not a landing defect, and re-recording it here would hide
exactly the sort of growth the gate exists to stop.

## What is NOT fixed, and why

1. **`scripts/space_shard_run.py` cannot run.** It calls
   `bank_apply(..., shards=, call=, shard_seconds_cap=, spend_budget=)` — the shard writer
   API from `ab/t_77978112`, which was deferred and never landed (`shard.write_sharded`'s
   call surface does not exist; only `space_loop.start_job` takes those kwargs, and it
   passes them to the runner). So `verification/space/shard-run.json` describes a run this
   tree cannot reproduce. Fixing it means porting the writer refactor, which is a feature,
   not a defect fix. **Named, not papered over.**
2. **`verification/**.py` lint debt** — 17 ruff findings across 9 files under
   `verification/` (E401/E702/E741/F401/F841). Outside the project's ruff row, untouched
   by this branch, and fixing them changes committed measurement scripts. Left alone
   deliberately.
3. **`test_space_stage.py`'s 12 failures** — pre-existing on `master`, identical failures,
   root cause `scripts/space_stage.py:151` prefixes the package name twice when resolving
   `jdewitt.__version__`. The landing neither caused nor fixed it; touching it here would
   mix an unrelated bug into a landing fix.
4. **`.gitignore:10` (`*.pt`) vs the two force-added `.pt` files** — still inconsistent.
   Changing the rule or the files is a repo-policy decision.
5. **The 60 MB JSONL / 9.7 MB `scores.json` in history** — a decision to make *before*
   merge, not by a fix branch. It is history the moment it merges.
6. **`docs/RESULTS-INDEX.md` was regenerated** (227 insertions): that is the gate's own
   remedy, but it is a generated doc, so it is called out here rather than buried.
