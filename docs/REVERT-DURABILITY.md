# REVERT DURABILITY — what "byte-exact revert" is allowed to mean

The tool's differentiating claim is that an in-place edit can be undone **byte-exactly**
and that every other tensor was never touched. A training-based competitor cannot offer
that at all, so this page is the one that must not overstate: it states what the undo
path guarantees, what it refuses, and how each refusal is checked.

Everything here is enforced by `jdewitt/integrity.py` (the one reader and writer of both
sidecar formats), `jdewitt/locks.py` (the two advisory locks), and proved by
`tests/test_revert_integrity.py` plus `scripts/integrity_falsifiers.py`.

## The rule the whole page rests on

**A verification flag the tool computes is acted on.** If a restore does not reproduce
the digest the sidecar recorded, the command must

1. not write (the artifact keeps its bytes),
2. exit non-zero,
3. keep the sidecar, and
4. name the invariant that failed.

Before this rule was enforced, the worst instance read: one flipped byte in the saved
data → exit 0, the artifact overwritten with the corrupted bytes, `byte_exact: false`
printed by the tool itself, and the sidecar deleted. `gguf-inspect` then reported the
corrupt model as structurally fine, because it is.

## Both sidecar formats, one reader

| format | written by | shape |
|---|---|---|
| `npz-tiles` | `save_whole_file_revert` (an in-place edit that moved the byte layout), legacy tile lists | `offsets`, `lengths`, `data`, `sha256` (patched), `original_sha256`, `truncate_to`, optional `fingerprint` / `previous_sidecar` |
| `jdewitt-revert-log-v1` (`JWREVERT2`) | `_patch_inplace` / `gguf-stream-edit` | frames: magic, pre-edit digest, optional `JWMX` record, `JWRE` regions, closing `JWEN` + patched digest |

`scan_sidecar` validates the container **before** parsing it and answers four distinct
input states, because they need four different repairs:

| state | code | what the user is told |
|---|---|---|
| the path is not there | `SIDECAR_MISSING` | a successful revert consumes its sidecar, so this is also the after-revert state |
| the path is a directory or special file | `SIDECAR_NOT_A_FILE` | reported as itself, never as "does not exist" |
| a file that is not a sidecar of either format | `SIDECAR_UNREADABLE` | names the first bytes it found; never advises `allow_pickle` |
| a writer was interrupted (no zip central directory, a log that ends mid-entry) | `SIDECAR_INCOMPLETE` | names the byte count and says the artifact was not modified |

## `gguf-revert <artifact> <sidecar>`

Options (they did not exist; the command had two positionals and no flags):

| flag | effect |
|---|---|
| `--dry-run` | assemble and verify the restore in a temp file, print the digest it would reach, then delete it. The artifact, the sidecar **and** the next command all stay available. This is the cheap way to ask "is this sidecar still good". |
| `--force` | restore even when the artifact matches neither digest the sidecar records (a partly reverted or foreign file). It bypasses only the *precondition*: the restored bytes must still reproduce the recorded pre-edit digest before they land, so `--force` can produce a byte-exact result or a refusal, never an unverified write. |
| `--keep-sidecar` | do not consume the sidecar even on a proven byte-exact restore. |
| `--lock-timeout SECONDS` | wait this long for another process holding this sidecar (default 600; `0` refuses immediately with `WORKDIR_LOCKED`). |

### The three artifact states

The sidecar records two digests: the pre-edit file (`original_sha256` / `pristine`) and
the file the patch left (`sha256` / `patched`). The artifact is classified against both:

* **patched** — the file the sidecar was written for. The regions are restored.
* **pre_patch** — the artifact *is* already the pre-edit file. Nothing is written, nothing
  is unlinked; the report says `already_reverted: true`. Consuming the sidecar here is
  what used to make an interrupted revert unrepeatable.
* **unknown** — neither. This is a partly reverted file (an older build's half-revert),
  a file edited after the sidecar was written, or a foreign file. Refused as
  `SIDECAR_MISMATCH`, which names both recorded digests and offers `--force`.

### Atomicity and inode semantics

The restore is assembled in a temp file beside the artifact, hashed, and only then
renamed over the artifact (`os.replace` + directory `fsync`). Two consequences, both
measured:

* an interrupted revert — `ENOSPC`, `EFBIG`, a full disk, `SIGKILL` — leaves the artifact
  with the bytes it already had. There is no half-reverted model, and the same command
  finishes the job once there is room. The failure is `RESOURCE_EXHAUSTED` with
  `need_bytes`/`free_bytes`, not a bare `IO_ERROR`;
* the revert now replaces the inode, exactly as the apply direction already did. A
  process holding the old inode (`llama-server` mmaps the GGUF; an eval has it open)
  keeps serving **one consistent file** instead of a mix of edited and pre-edit bytes.

The cost is stated rather than hidden: an atomic restore needs room beside the artifact
for one copy of it. When the volume cannot hold that, the refusal names the bytes needed,
the bytes free and the `--dry-run` that verifies the same sidecar without the room.

### What a successful revert reports

`ok`, `byte_exact`, `artifact_state`, `tiles_restored`, `restored_sha256`,
`original_sha256`, `patched_sha256`, `sidecar_consumed`, `sidecar_kept`,
`atomic_replace`, `bytes_copied`, `checks[]` (one row per invariant with its outcome),
`risks[]`, `notes[]`, `next[]`, and `already_reverted` / `forced` / `dry_run`.
`ok` — and the exit code — follow `byte_exact`. The document is validated against
`gguf-revert.command.json` before it is printed.

## Writing a sidecar is atomic, and never destroys another edit's undo trail

* Both formats are created through a temp file, `fsync` and a rename, and the parent
  directory is fsynced. A writer killed mid-sidecar therefore leaves **no** sidecar
  rather than a 394-byte stub that every consumer traceback on and that looks, in a
  directory listing, exactly like a recovery copy. (Leftovers at 394 B and 67,109,444 B
  were measured before this.)
* The sidecar path is per artifact, so a **second in-place edit** finds the first edit's
  sidecar there. It is refused (`REVERT_SIDECAR_EXISTS`) unless the edit passes
  `--replace-revert-sidecar`, because overwriting it destroys the only copy of the bytes
  that undo the first edit; one revert afterwards landed on the intermediate edit and
  reported `complete: true, byte_exact: true` while the pristine model was gone.
  With the flag the old sidecar is **renamed** to `<sidecar>.1` and named in the report
  (`revert_sidecar_replaced`), so both reverts stay possible: revert with the new sidecar
  first, then with `.1`.
* Replacing a sidecar that describes the artifact's *current* bytes is allowed without a
  flag: the pre-edit bytes are the same, so nothing is lost.

## Streamed apply: resume is idempotent, and a torn journal is not a life sentence

`gguf-stream-edit` writes `<artifact>.stream.journal` (JSONL, chained digests) and
`<artifact>.stream.revert` (the sparse `JWREVERT2` backup).

* A journal carrying a `final` record means the run **finished**. Re-running it —
  `--resume`, a plain re-run or `--no-resume` — reports `already_applied: true`,
  `wrote_nothing: true`, `tensors_edited: 0` and the recorded digests, and touches
  nothing. Before this, `--resume` restored every backed-up range (its "in-flight
  tensor" base was the log header, because the last record is the final one) and
  silently **undid the edit**, then refused with a schema violation in its own output
  document; a plain re-run and `--no-resume` both answered `STREAM_JOURNAL_MISMATCH`, and
  only deleting the journal by hand recovered.
* A journal whose last line is torn (a killed append) drops that one record and says so
  (`torn_tail`) instead of refusing forever. The dropped record belongs to the tensor
  that was in flight, whose ranges the resume rolls back anyway.
* Resumed report rows carry the tile layout from the journal header and the measured
  `rms_delta`/`relative_rms_delta` from the record, so a resumed run's document satisfies
  its own schema. A journal written before those fields existed reports
  `rms_delta: null, measured: false` rather than inventing a number.
* **The revert log is written before the journal that names it.** The journal header
  states `revert_base`, so the log has to exist and be `fsync`ed first; written the other
  way round, a `SIGKILL` in the window between the two left a journal claiming
  `revert_base: 42` with no log behind it, and every later run refused with "the pre-edit
  bytes ... are gone" — false, because nothing had been written — and named no move.
* **A journal that describes no written byte is cleared, not refused.** When the journal
  has no finished tensor and the artifact still hashes to the digest the journal recorded
  as pre-edit (also the state after a revert consumed the sidecar, or after a run
  finished and was reverted), re-running the same command starts a fresh edit and reports
  `stale_journal_discarded` with both digests and the reason. That state used to be a
  dead end only a hand-deleted journal could clear. When bytes WERE written and the log
  is gone, the refusal says so, names the tensors whose pre-edit bytes are lost, and
  hands back the read that identifies the file.
* Every `STREAM_JOURNAL_MISMATCH` carries a `next`: a journal of its own
  (`--journal <path>.new`) for a foreign, torn or edited journal, the revert for a
  finished run whose bytes moved, and `gguf-inspect` for a file whose backup is gone.

## Concurrency

`route survey|plan|gate|apply|verify|certify` take `<workdir>/.jdewitt-route.lock`
(`flock`, released by the kernel when the holder dies) and **wait** for it. Two
concurrent `route gate` on one workdir used to collide on `candidates/<type>.gguf` — one
saw "already exists", the other saw its own file disappear — and then *both* exited 0
with a `CODEC_FLOOR` headline for a measurement that never ran. They now queue and each
one's verdict describes bytes it really wrote. A wait longer than `--lock-timeout`
(default 600 s) refuses with `WORKDIR_LOCKED`, naming the holder pid.

Revert and sidecar writes take a per-sidecar lock (`flock` on a key in the lock
directory, so nothing is left beside the model).

## Reproducing the evidence

```
# against the tree the defects were measured at: every case must FAIL
python3 scripts/integrity_falsifiers.py --tree "<old tree>" --json verification/integrity/before.json
# against this tree: every case must PASS
python3 scripts/integrity_falsifiers.py --tree . --json verification/integrity/after.json
```

Each case prints the exact argv it ran, its exit code, the digests before and after, and
PASS/FAIL per property. A case that passes on the unfixed tree is not a falsifier.

## Honest limits

* An atomic revert needs one copy's worth of free space beside the artifact. There is no
  in-place-write mode: a mode that writes the artifact's own inode cannot be both
  interruptible and consistent, and shipping one "for small disks" would put the R2/R3
  failures back behind a flag.
* The `npz` format is read into memory per region for the *legacy tile list*; the
  `JWREVERT2` log and a whole-file npz are streamed, so a 27 GB revert does not need
  27 GB of RAM.
* `route apply --in-place` reaches the same sidecar guard: a second in-place apply on one
  artifact now refuses `REVERT_SIDECAR_EXISTS` instead of destroying the first edit's
  undo trail. Chaining is available on `edit --in-place` via
  `--replace-revert-sidecar`; the route step does not pass that flag through yet.
