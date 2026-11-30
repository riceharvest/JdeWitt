# Streaming GGUF apply: editing an artifact larger than the host's memory

`jdewitt gguf-stream-edit` applies a delta to a quantized GGUF **in place** under a
declared working-set bound, with a resume journal and a byte-exact revert. It exists
for the case the other two writers cannot serve: a model whose single tensors are
larger than the RAM available to the process.

`jdewitt/ggufio.py` already had two writers, and both are bounded by the tensor:

| writer | what it holds | fails when |
|---|---|---|
| `edit_tensors` (copy) | one requantized tensor, then copies the whole file | one tensor + its float32 decode exceeds RAM; also doubles disk |
| `edit_tensors_inplace` / `_patch_inplace` | one whole planned tensor read into RAM, plus `edited`, `flat`, `new_raw` | one tensor's float32 decode exceeds RAM (7-19 B per element for a K-quant) |
| **`jdewitt.stream.stream_apply`** | **one row-aligned tile, its decode, and the codec scratch** | **only if a single row cannot fit the budget — refused by name and size** |

Nothing in the new path is approximate: the emitted bytes are identical to
`_patch_inplace`'s, which `tests/test_stream_apply.py` pins by hashing both writers'
output on the same fixture rather than by reading the code.

## The bound

Stated before the first byte moves, and reported afterwards:

```
peak working set  <=  budget
budget            =   FIXED_WORK_BYTES
                    + max over planned tensors of (tile_elements * WORK_BYTES_PER_ELEMENT[dtype])
```

* `tile_elements` is chosen so that `tile_elements * WORK_BYTES_PER_ELEMENT[dtype]
  <= budget - FIXED_WORK_BYTES`, rounded down to a whole number of codec blocks and of
  rows. It is therefore a function of the budget, **not of the tensor**, which is why
  the peak does not grow with the artifact (section 2 of the check output below).
* `WORK_BYTES_PER_ELEMENT` is measured, not guessed — see the table.
* `FIXED_WORK_BYTES` (320 KiB) is the measured size-independent term: interpreter and
  scratch bookkeeping every tensor pays once. A bound that omits it is wrong for small
  tensors.

Two forms cost differently, and the difference is a property of the operator, not of
this implementation:

* **delta** (`{name: float32 array}`) — the delta at row *r* needs only row *r*, so the
  tensor streams in row tiles. Peak = one tile.
* **projection** (`{name: (axis, space)}`) — the delta at row *r* is `-s·aᵀ(aW)` and
  reads **every** row of *W*. The smallest unit that can be edited is therefore the
  whole tensor, and the bound is one tensor + scratch. That is reported per tensor as
  `whole_tensor: true`, and it is why a projection can be refused at a budget a delta
  of the same tensor would fit.

A tensor whose *smallest unit* does not fit is refused before planning completes:

```
TENSOR_EXCEEDS_BUDGET: 1 of 1 planned tensors cannot be edited inside the 8388608-byte
budget: blk.0.attn_output.weight (Q4_K, 147456 stored bytes, 262144 elements) needs at
least 11075584 bytes to edit one tensor. Nothing was written.
```

The artifact is untouched, no journal and no backup are written, and the message names
the tensor, its stored size, its element count and the smallest figure that would work.

### Measured `WORK_BYTES_PER_ELEMENT`

Peak heap per logical element for the exact sequence `_stream_delta` runs
(`frombuffer().copy()` → dequantize → add delta → requantize → compare), by
`tracemalloc` on the real code path at 65,536 / 131,072 / 262,144 elements per tensor,
taking the slope between the extremes so the fixed term cancels. Reproduce with:

```
python3 scripts/stream_measure_constants.py
```

Output on this host (Python 3.14.8, numpy 2.4.6):

```
streaming working set per element — measured by tracemalloc on the real path
sizes: 65,536, 131,072, 262,144 elements; 1024 columns
fixed term in module: 327,680 bytes (the intercepts below should be a similar order)

codec   measured  constant  holds?  intercept
Q4_K        40.0        41     yes    144,002
Q6_K        55.9        56     yes    138,462
Q8_0        26.4        27     yes    134,931
Q4_0        26.2        27     yes    134,001
F32         13.0        13     yes    133,650
F16         16.0        16     yes    133,785
BF16        24.0        24     yes    132,993
```

| codec | measured B/element | constant used | constant ≥ measured |
|---|---|---|---|
| Q2_K | 44.5 | 45 | yes |
| Q3_K | 35.0 | 35 | yes |
| Q4_0 | 26.2 | 27 | yes |
| Q4_1 | 22.3 | 23 | yes |
| Q4_K | 40.0 | 41 | yes |
| Q5_0 | 42.0 | 42 | yes |
| Q5_1 | 38.0 | 38 | yes |
| Q5_K | 40.2 | 41 | yes |
| Q6_K | 55.9 | 56 | yes |
| Q8_0 | 26.4 | 27 | yes |
| Q8_K | 21.2 | 22 | yes |
| F32 | 13.0 | 13 | yes |
| F16 | 16.0 | 16 | yes |
| BF16 | 24.0 | 24 | yes |
| F64 | 33.0 | 33 | yes |
| I8 / I16 / I32 / I64 | 25.0 / 26.0 / 28.0 / 32.0 | 25 / 26 / 28 / 32 | yes |

Every constant is the measured slope **rounded up**, so a tile sized from it cannot
overrun, and `stream_measure_constants.py` prints `NO` and a warning if any constant
ever falls below its measurement. A codec with no measurement gets
`DEFAULT_WORK_BYTES_PER_ELEMENT = 64`, so an unknown type is slower to edit, never over
budget.

The measured intercepts (~134 KB) sit under `FIXED_WORK_BYTES` (320 KiB), so the fixed
term is an upper bound on the measured one with roughly 2x headroom — deliberately, since
the intercept is the noisiest number in the fit and it is the one that has to cover a
tiny tensor.

Note F32/F16/BF16/F64 cost *more* per element than a K-quant: their blocks are single
elements, so the codec widens each one to float32 and the working copy is a multiple of
the stored bytes. That is exactly the kind of thing a single flat constant per tensor
would get wrong.

### Why the cap is `RLIMIT_DATA` and the measurement is `/proc`

`MemoryCap` sets `RLIMIT_DATA` to `VmData + budget + INTERPRETER_PROCESS_ALLOWANCE`, so
an allocation that would exceed the bound is refused **by the kernel** with
`MemoryError` instead of quietly succeeding on a machine with page cache to spare.
That is what makes the proof load-bearing:
`test_a_whole_tensor_writer_cannot_survive_the_same_cap` runs `_patch_inplace` under the
same limit and asserts it dies of `MemoryError`, so "it completed under a cap" cannot be
satisfied by a roomy cap.

Two instruments, and they answer different questions:

* **resident growth** (`VmRSS` minus its start value) — reported as
  `peak_working_set_bytes`, and gated against `budget + INTERPRETER_PROCESS_ALLOWANCE`.
* **traced allocation** (`tracemalloc`, `measure_allocations=True`) — reported as
  `traced_peak_bytes`. This is the writer's own allocations and is what the constants
  were measured with.

`tracemalloc` cannot be on during production runs: it allocates a trace record per
allocation, in the same data segment `RLIMIT_DATA` caps, so enabling it inside a tight
cap would measure the tracer and then die of it (that failure was observed during
development). It is therefore a diagnostic-only switch, and `MemoryCap` refuses to
install the cap while tracing.

`INTERPRETER_PROCESS_ALLOWANCE` (16 MiB) is the part of resident growth this writer does
not control — lazily imported modules, allocator arenas never returned to the OS. It is
reported separately (`interpreter_allowance_bytes`) so a reader can subtract it, and the
verdict is stated against `bound_with_allowance_bytes`, not against the bound alone.

## The three recoveries

### Journal — what has been done

`<artifact>.stream.journal` is JSONL: one header line, then one record per finished
tensor.

```json
{"seq":0,"tensor":"blk.0.w.weight","offset":352,"n_bytes":147456,"dtype":"Q4_K",
 "mode":"delta","patched_sha256":"…","pristine_sha256":"…","revert_log_bytes":147510,
 "changed_blocks":1024,"bytes_written":147456,"chain":"…"}
```

* A record is appended **only after** the tensor's bytes are on disk (`fsync`) and
  hashed, so "the journal says done" and "the bytes are there" are one fact.
* `chain` is a sha256 over the previous record's chain and this record's canonical
  JSON, seeded from the header line. Editing any record breaks every later digest and
  `read_journal` refuses with `STREAM_JOURNAL_MISMATCH`.
* `plan_digest` in the header is a digest over *what* is applied (offsets, sizes, names,
  dtypes, element counts, axis bytes), not over how it is tiled. Two runs of the same
  edit agree at any budget; two runs of different edits cannot. A resume against a
  different edit refuses.
* Every recorded tensor is re-hashed on resume. A tensor whose bytes no longer match the
  digest the journal recorded means the artifact moved under the journal, and resuming
  would skip a tensor that is not edited — so it refuses.

### Sparse backup — how to get back

`<artifact>.stream.revert` is the pre-edit bytes of the tiles that actually change,
appended in the existing `JWREVERT2` format, so `jdewitt gguf-revert` reads it
unchanged. Properties that matter:

* Written **before** the write it protects, and the handle is opened **unbuffered**
  (`buffering=0`) with an `fsync` per tensor. A buffered append loses those bytes with
  the process, and a `SIGKILL` between the tile write and the journal record is exactly
  the case the backup exists for. This was a real bug found by
  `test_a_kill_inside_a_tensor_does_not_double_apply_the_delta`.
* Tile-granular, so the backup is the edit's footprint. On the check fixture: 522,942
  bytes of backup for a 523,136-byte artifact with every tensor edited — the honest worst
  case. Edit one tensor of many and it is that tensor's size.

### Tail rollback — not applying a delta twice

Ranges appended after the last journal record belong to the tensor that was in flight.
On resume the writer:

1. restores those ranges from the backup (undoing the partial write),
2. truncates the log back to the last recorded `revert_log_bytes`,
3. redoes that tensor from pristine bytes.

Without step 1 the resumed tile would be quantized from already-edited values and the
delta would land twice. `resume_tail_restored_ranges` in the report is that count, and
it is nonzero exactly when the kill landed mid-tensor.

## The check output

`python3 scripts/stream_check.py` — this run on Python 3.14.8 / numpy 2.4.6, no GPU:

```
jdewitt stream check — python 3.14.8, numpy 2.4.6
rss at start: 39813120 bytes

1. a complete streamed apply under a hard RLIMIT_DATA
-----------------------------------------------------
artifact                 523,136 bytes
largest tensor         1,048,576 bytes (reconstructed float32)
budget                 8,388,608 bytes
stated bound           8,388,608 bytes (fixed term + largest tile)
measured peak RSS      6,447,104 bytes growth
  + allowance         16,777,216 bytes (interpreter, not the writer)
  bound + allowance   25,165,824 bytes
bound holds         True
budget respected    True
bound / largest tensor: 8.0

tensor                       dtype   tile_elts  tile_bytes  whole  changed   written
blk.0.attn_output.weight     Q4_K      196,608   8,060,928  False    1,024   147,456
blk.1.ffn_down.weight        Q6_K      143,360   8,028,160  False      768   161,280
blk.2.attn_output.weight     Q8_0      131,072   3,538,944   True    4,096   139,264
blk.3.ffn_down.weight        Q4_0      131,072   3,538,944   True    4,096    73,728
blk.0.attn_output.bias       F32           256       3,328   True      256     1,024

2. the peak does not follow the artifact
----------------------------------------
 artifact bytes  largest tensor  stated bound   peak (RSS) peak (traced)  rss/tensor
        523,136       1,048,576     8,388,608    5,234,688     8,158,680      4.9922
      2,088,320       4,194,304     8,388,608    2,367,488     8,160,272      0.5645
      8,349,056      16,777,216     8,388,608    8,355,840     8,011,081       0.498
largest tensor grew 15,728,640 bytes
  RSS peak moved   5,988,352 bytes
  traced peak moved 149,191 bytes (the writer's own allocations; the RSS figure also carries the interpreter)

3. refusing a tensor that cannot be edited under the cap
--------------------------------------------------------
code: TENSOR_EXCEEDS_BUDGET
1 of 1 planned tensors cannot be edited inside the 8388608-byte budget: blk.0.attn_output.weight (Q4_K, 147456 stored bytes, 262144 elements) needs at least 11075584 bytes to edit one tensor. Nothing was written. Raise --budget above the largest figure above, or edit this artifact on a host with more RAM.
artifact untouched True, no journal True, no backup True

4. byte-exact revert, proven by re-reading
------------------------------------------
backup bytes             522,942 of an artifact of 523,136 bytes
ranges restored                7 (each read back and compared: 7)
pristine sha256     4dd7a90812351476732318c1e292dd2829d91a032f8b9731ee7f6228c20b2f5b
sha after revert    4dd7a90812351476732318c1e292dd2829d91a032f8b9731ee7f6228c20b2f5b
byte_exact          True
refusal on outside change: {'code': 'STREAM_REVERT_NOT_EXACT', 'backup_kept': True}

5. SIGKILL, then resume
-----------------------
between two tensors: killed rc -9, 2 journaled before the kill, 2 skipped on resume, 3 edited
  finished tensors not redone: True
  equals an uninterrupted run: True
inside one tensor:   killed rc -9, 0 journaled, 1 ranges rolled back, equals an uninterrupted run True
  revert byte-exact after the resume: True

verdict
-------
PASS  edit_completed
PASS  rlimit_was_enforced
PASS  bound_holds
PASS  budget_respected
PASS  bound_within_budget
PASS  peak_does_not_track_artifact
PASS  refusal_names_tensor_and_size
PASS  refusal_left_artifact_untouched
PASS  revert_byte_exact
PASS  revert_refuses_outside_change
PASS  kill_between_tensors_resumes
PASS  kill_inside_tensor_does_not_double_apply

ok: every proof held
```

Reading the numbers:

* **bound 8,388,608 = the budget**, because at this budget the tile is the whole
  per-element allowance. `bound_within_budget` checks that the promise cannot exceed the
  flag.
* **measured RSS 6,447,104 < bound 8,388,608.** The RSS growth is *smaller* than the
  bound, which is what an upper bound looks like when the codec under-fills it: Q4_K's
  measured slope is 40.0 and the constant is 41, and the tile does not reach the budget
  exactly because it must be a whole number of rows.
* **section 2 is the load-bearing one.** The largest tensor grows 15.7 MB (16×) while
  the traced peak moves 149 KB and the RSS peak moves 6 MB of interpreter noise. If the
  writer held a tensor, `traced_peak_bytes` would track the tensor.
* **section 2's first row has a high `rss/tensor`** because a 1 MiB tensor is smaller
  than the interpreter's first-call growth; that is what the warm-up and the
  `interpreter_allowance_bytes` column are for, and why the traced column is the one
  that answers the question.

## Tests

`python3 -m pytest tests/test_stream_apply.py` — 24 tests, no model, no GPU, no
download. The ones that are evidence rather than shape checks:

| test | what it would catch |
|---|---|
| `test_a_whole_tensor_writer_cannot_survive_the_same_cap` | a cap so roomy the streaming proof is vacuous |
| `test_a_killed_run_resumes_without_redoing_finished_tensors` | a resume that redoes finished work (compares `patched_sha256` per tensor) |
| `test_a_kill_inside_a_tensor_does_not_double_apply_the_delta` | a missing tail rollback (compares the resumed artifact to an uninterrupted one) |
| `test_stream_path_matches_the_inplace_writer_byte_for_byte` | any drift between this writer's arithmetic and the shipped one |
| `test_stream_path_matches_the_inplace_writer_for_a_projection` | the same for the projection branch |
| `test_a_smaller_budget_yields_smaller_tiles_and_the_same_artifact` | a codec that carries state across a block, or a delta split off a block boundary |
| `test_revert_refuses_when_the_artifact_changed_after_the_edit` | a revert that claims byte-exactness without re-reading |
| `test_an_edited_journal_is_detected_and_refused` | a resume that trusts a doctored journal |

The kill tests are real `SIGKILL`s to a child process, delivered from the module's own
seams (`_after_tensor` between tensors, `_after_tile` inside one), so no `except`,
`finally` or `atexit` in the writer can run.

### The tests were mutation-checked

Each of these edits to `jdewitt/stream.py` was applied, the relevant test run, and the
file restored. A test that does not fail here is not guarding anything:

| mutation | caught by |
|---|---|
| drop the tail rollback (`ranges = {}`) | `test_a_kill_inside_a_tensor_does_not_double_apply_the_delta` |
| open the backup buffered (`buffering=0` removed) | `test_a_kill_inside_a_tensor_does_not_double_apply_the_delta` |
| skip the journal append | `test_a_killed_run_resumes_without_redoing_finished_tensors` |

## CLI

```
jdewitt gguf-stream-edit ARTIFACT --tensor NAME=DELTA.NPY [--tensor …]
                                [--budget BYTES]   default 256 MiB, floor 8 MiB
                                [--journal PATH]   default <artifact>.stream.journal
                                [--revert PATH]    default <artifact>.stream.revert
                                [--resume | --no-resume]
                                [--scale FLOAT] [--renormalize]

jdewitt gguf-stream-revert ARTIFACT SIDECAR [--journal PATH]
```

Both print one JSON report, both are `schema_enforced` (a drifting writer fails its own
command), both keep their `--help` path free of `torch`/`transformers`/`bitsandbytes`
(`scripts/help_audit.py`: 106/106 subparsers, zero model imports), and both refusal
codes survive `errors.error_code` so the envelope carries `TENSOR_EXCEEDS_BUDGET` /
`STREAM_JOURNAL_MISMATCH` / `STREAM_REVERT_NOT_EXACT` rather than a generic
`INPUT_ERROR`.

`--budget` below `MIN_BUDGET_BYTES` (8 MiB) is an `INPUT_ERROR`: at that size one decoded
row plus its scratch already refuses, so nothing could be measured. The default is
`DEFAULT_BUDGET_BYTES` (256 MiB) — streaming is the default path, not an opt-in.

## What this does not claim

* **A projection is not tiled.** The bound for a projected tensor is one tensor plus
  scratch, and the tool says so per tensor (`whole_tensor: true`). Making that a tile
  would require an accumulator over the whole tensor, i.e. the tensor, so it is not a
  missing optimization — it is the operator.
* **`RLIMIT_DATA` is Linux.** Off Linux the cap degrades to a no-op and only the tile
  sizing bounds the allocation; `rlimit_data_enforced` reports `false` so a reader knows
  which regime a run was in.
* **The backup is not compressed.** A quantized artifact is high-entropy; compression
  costs CPU and saves almost nothing, which is the same call
  `save_whole_file_revert` already made.
* **No speed claim.** This path is slower per tensor than the whole-tensor one: it
  dequantizes and requantizes tile by tile and fsyncs per tensor. The trade is memory
  for time, deliberately, and only for artifacts that do not fit.
