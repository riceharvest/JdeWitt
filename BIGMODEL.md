# Large checkpoints: the 4-bit capture path and the shard-streaming apply

Two gaps stood between this tool and a checkpoint that does not fit in RAM: the capture
half could only load full precision, and there was no way to edit a sharded safetensors
checkpoint in place at all (only one tensor pair inside one file, in `nf4-edit` /
`fp8-edit` / `fp4-edit`). Both are closed here, both are optional in the dependency
sense, and neither can silently degrade: every way the optional half can be unavailable
is a typed refusal whose message names the extra.

Everything below is measured on synthetic safetensors fixtures by
`scripts/bigmodel_check.py` and asserted by `tests/test_shardapply.py` (34 tests). No
GPU, no model load, no real checkpoint: a real multi-GB run is **unmeasured** and is
called out as such at the end.

```
$ python scripts/bigmodel_check.py
{ "schema": "jdewitt-bigmodel-check-v1", "ok": true, "checks": [ ... ], "failures": [] }
```

## 1. `--load-4bit`: the capture/fit half, optional and guarded

`jdewitt capture --load-4bit` (and `reprobe --load-4bit`, which passes through) loads the
checkpoint's weights as bitsandbytes NF4 with `--dtype` as the **compute** dtype — bf16 by
default. The flag is declared in `jdewitt/cli.py`, the guard is `jdewitt/quantload.py`,
and the wiring is three lines in `capture.capture_command` plus an `extra_kwargs` seam on
`capture.load_generating_model`.

Why it is a separate module: `torch`, `transformers` and `bitsandbytes` are the `fit`
extra, never core dependencies. `import jdewitt.quantload` imports `importlib.util` and
nothing else, so a help path or a GGUF edit never wakes torch. Measured:

```
$ python -c "import sys, importlib.abc; ... block torch/transformers/bitsandbytes ...
             import jdewitt.quantload, jdewitt.shardapply; print('ok')"
ok
```

### The guard behaviour, as four codes

| situation | code | what the operator sees |
|---|---|---|
| bitsandbytes or transformers not installed | `LOAD_4BIT_EXTRA_MISSING` | `--load-4bit needs the 'fit' extra: not installed: bitsandbytes (the 'fit' extra: pip install "jdewitt[fit]")` |
| installed, but the import raises (broken .so) | `LOAD_4BIT_UNUSABLE` | `bitsandbytes is installed but failed to import (ImportError: libfoo.so); reinstall the 'fit' extra: pip install "jdewitt[fit]"` |
| installed, but no `nn.Linear4bit` / `functional.dequantize_4bit` | `LOAD_4BIT_UNUSABLE` | names the missing attribute and the version it found |
| installed, but no `transformers.BitsAndBytesConfig` | `LOAD_4BIT_UNUSABLE` | `4-bit loading needs transformers >= 4.30` |
| `--load-4bit` together with `--apply-axis` | `LOAD_4BIT_INCOMPATIBLE` | a dense rank-1 projection has no float matrix to subtract from uint8 packed NF4 codes |
| quant type outside `{nf4, fp4}` / compute dtype outside `{bf16, f16}` | `LOAD_4BIT_INCOMPATIBLE` | names the accepted set |

Two properties are deliberate:

* **No silent fall back.** A run either loaded 4-bit or refused. `quantload.kwargs()`
  returns `{}` only when `load_4bit` is false; when it is true and the runtime is
  unusable, it raises. A capture labelled `4-bit` therefore ran 4-bit.
* **The refusal happens before the load.** `capture_command` resolves the kwargs before
  entering `compatible_source` and before any factory runs, so a missing extra fails in
  under a second instead of after a long checkpoint read.

The capture's identity record carries the whole path:

```json
"quantization": {"enabled": true, "quant_type": "nf4", "compute_dtype": "bfloat16",
                 "double_quant": true, "storage": "uint8 packed NF4 with fp32/fp16 absmax",
                 "bitsandbytes": "0.50.2", "transformers": "5.20.0",
                 "config": "BitsAndBytesConfig", "extra": "fit", "note": "weights load at 4
                 bits; activations and compute stay at the declared compute dtype, so a
                 captured residual is the 4-bit model's own and is not a bf16 capture"}
```

and the report gains a note saying the same thing in prose, because "which model was
this residual read from" is the one question a downstream fit cannot recover.

### Measured on this box (bnb 0.50.2, torch 2.14.1+xpu, transformers 5.20.0, CPU path)

* `quantload.quantization_config('bfloat16', 'nf4', True)` returns a real
  `BitsAndBytesConfig` with `load_in_4bit=True`, `bnb_4bit_quant_type='nf4'`,
  `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.bfloat16`.
* A real `bnb.nn.Linear4bit(64, 32)` **after quantization** (`.to('cpu')`) holds
  `torch.uint8` weights with `quant_state.blocksize == 64`, and 32×64 elements pack into
  ≤ 1024 uint8 values (two codes per byte), with a bf16 forward pass that is finite.
  The freshly *constructed* module still holds float32 — that is bitsandbytes' lazy
  quantization, not a 4-bit failure, and the test asserts the post-quantization dtype.
* The missing-extra path is proved by hiding the module spec, so the test holds on a box
  that *does* have bitsandbytes (this one) and on one that does not.

## 2. `safetensors-apply`: sharded checkpoint, one tensor at a time

```
jdewitt safetensors-apply --source DIR_or_index.json --edits edits.json --out NEW_DIR
jdewitt safetensors-apply --out DIR --status       # journal summary, nothing read from --source
jdewitt safetensors-apply --out DIR --revert       # restore, proving each shard byte-exact
```

`--source` is a checkpoint directory, its `*.safetensors.index.json`, or one shard file
(a single-file checkpoint has no index and needs none). `--edits` is

```json
{"edits": {"model.layers.0.self_attn.o_proj.weight": "delta.npy",
           "model.layers.4.mlp.down_proj.weight": {"delta": "d4.npy", "scale": 1.5}}}
```

with float32 `.npy` deltas resolved against the document's own directory. A delta may
also be a float32 array (or `{"values": array, "scale": s}`) when calling the API
directly; the CLI path always uses `.npy` files, which are memory-mapped.

### The RSS bound, as one expression

`shardapply.rss_bound()` returns, and the report prints as `rss_bound_bytes`:

```
2 * ROW_BLOCK + 3 * COPY_CHUNK  =  2 * 4 MiB + 3 * 8 MiB  =  32 MiB
```

* `2 * ROW_BLOCK` — the delta rows and the decoded rows of the tensor being edited are
  the only two large buffers that exist at once; the re-encoded bytes replace the decode.
* `3 * COPY_CHUNK` — the streaming copy holds one block read from the source, one written
  to the destination, and one written to the sparse backup.
* Neither term depends on the tensor size, the checkpoint size, or
  `--max-tensor-bytes`. A `.npy` delta is opened with `mmap_mode='r'`, so a model-sized
  edit set is paged in rows, never resident; a delta passed as an array is the caller's
  own object and is not copied.
* `--max-tensor-bytes` (default 64 MiB) is a *different* bound: how much of one tensor
  this tool will rewrite and verify in one piece. A tensor over it is refused with its
  exact id and byte size (see below) rather than paged in pieces, because a partially
  rewritten tensor cannot be verified.

**Measured** — 192 MiB checkpoint, 8 shards, 3 tensors edited, cap 32 MiB:

| quantity | value |
|---|---|
| checkpoint bytes | 201 327 360 (192.0 MiB), **6.0× the cap** |
| stated bound (`rss_bound_bytes`) | 33 554 432 (32.0 MiB) |
| tracemalloc growth over the run (`apply`) | 25 179 191 (24.0 MiB) → **under the bound** |
| `ru_maxrss` delta over the process | 28.1 MiB |
| shards written / untouched-and-identical | 3 / 5 |

tracemalloc is the number that matters: it counts Python-language allocations, so it is
the tool's own working set. `ru_maxrss` can only grow and includes the fixture arrays the
check script itself allocated. `scripts/bigmodel_check.py` asserts
`growth <= rss_bound_bytes` and `rss_bound_bytes == 2*ROW_BLOCK + 3*COPY_CHUNK`.

The bound was first written as `2 * --max-tensor-bytes + 3 * COPY_CHUNK` (94 MiB at the
32 MiB cap) on the theory that a whole tensor would be live at once. The measurement
refuted it: at a 32 MiB cap the run peaked at 120 MiB, because the plan held *every*
delta resident on top of the tensor being edited. Two fixes followed, and both are
design changes rather than a relaxed claim — patch tensors in `ROW_BLOCK` row blocks, and
memory-map a `.npy` delta instead of loading it — after which the same run measured
24 MiB, and the bound no longer mentions the tensor or checkpoint size at all. This is
recorded because the interesting number is the one that changed the code.

### What an edit guarantees, measured

* **Byte-verbatim outside the edit.** Every shard is copied byte-for-byte through an
  8 MiB buffer, then only the edited tensor's own byte range is overwritten, one row block
  at a time, at the tensor's own storage dtype (F32, F16 or BF16 — the storage never
  widens). The safetensors header does not move, so no offset changes. Measured: for each
  edited shard, every tensor's byte range other than the edited ones is identical to the
  source, and the header base offset is unchanged.
* **Untouched shards are the source bytes.** Measured: for a mixed 3-shard fixture, both
  untouched shards hash equal to the source; for the 8-shard fixture, 5 of 8 shards are
  untouched and `untouched_shards_identical == 5`.
* **The value is `decode(stored) + delta*scale`, re-encoded at the stored dtype.** Measured
  with `np.testing.assert_allclose` at `atol=1e-6` for F32, and at the dtype's own bound
  for F16 (`2**-9`) and BF16 (`2**-6`).
* **A delta that changes no byte is reported, not hidden.** `tensors_byte_unchanged` lists
  it, and its shard still gets a journal record and a backup, so revert stays honest.

### Resume after a kill, measured

The proof seam is `shardapply._HALT_HOOK`, which raises a `BaseException` after a shard
commits — as abrupt as a SIGKILL, and not catchable by `except Exception`:

```
kill_resume:
  committed_before_kill:            ["model-00001-of-00003.safetensors"]
  reused_on_resume:                 ["model-00001-of-00003.safetensors"]
  written_on_resume:                ["model-00002-...", "model-00003-..."]
  identical_to_uninterrupted:       true
  committed_shards_not_rewritten:   true
```

`identical_to_uninterrupted` compares every shard digest against a separate,
uninterrupted reference run from an identical source tree. `not_rewritten` matters
because re-copying a committed shard would silently *undo* its edit — the journal is
consulted before the copy, and the committed shard is skipped.

The journal (`.shardapply/journal.jsonl`, one fsynced JSON line per record) is written
**after** the shard and its backup are fsynced, so its prefix is always a true history. A
kill between backup and journal is harmless: the backup re-reads the same source bytes.

Resume is identity-checked and never guesses:

| situation | code |
|---|---|
| journal from a different source, edit set, or cap (plan-digest mismatch) | `JOURNAL_INVALID` |
| `--no-resume` over an existing journal | `JOURNAL_INVALID` |
| a committed shard whose bytes changed since (digest mismatch) | `SHARD_CHANGED` |
| `--out` holds safetensors but no journal of this tool's | `OUTPUT_EXISTS` |
| `--out` is the source directory | `SOURCE_IS_OUTPUT` |

### Revert, proved per shard

The sparse backup holds **only** the original bytes of each edited range — measured at
exactly `sum(tensor.nbytes for edited tensors)`, never a whole shard. Revert writes them
back and then compares each restored shard's sha256 against the source shard's digest
recorded at plan time. Equality is the proof; it is reported per shard
(`restored[i].byte_exact`) and in the journal's `reverted` record. Measured: all three
shards byte-exact against the source, and a second revert is idempotent and still proves
equality. A corrupted backup refuses `REVERT_REFUSED` naming the tensor whose recorded
digest no longer matches.

## 3. Refusals, all of them typed and all before any write

`SafetensorsApplyRefused.code` is in the JSON envelope, so a caller branches on the code
and never on prose. Every one of these refuses **before** `out` exists (asserted for
`TENSOR_OVER_CAP` and `TENSOR_NOT_FOUND` by `not out.exists()`):

| code | provocation |
|---|---|
| `INDEX_INVALID` | a directory with 2+ shards and no index; no shards at all; a weight map that disagrees with a shard header |
| `TENSOR_NOT_FOUND` | an edit names a tensor the index lacks; the message lists the same-suffix names it does carry |
| `TENSOR_DTYPE_UNSUPPORTED` | an edit against `U8`/packed storage; the message points at `nf4-edit` / `fp8-edit` / `fp4-edit` |
| `TENSOR_OVER_CAP` | one tensor over `--max-tensor-bytes`; the message carries the exact tensor id and its byte size |
| `DELTA_INVALID` | wrong element count, non-float32, or non-finite values (checked blockwise) |
| `SOURCE_IS_OUTPUT` / `OUTPUT_EXISTS` / `SHARD_CHANGED` / `JOURNAL_INVALID` / `REVERT_REFUSED` | as tabled above |

Measured `TENSOR_OVER_CAP` message, verbatim:

```
TENSOR_OVER_CAP: tensor layers.0.weight is 262144 bytes in model-00001-of-00003.safetensors,
over the 262140-byte cap --max-tensor-bytes; a rewrite of that footprint would exceed the
stated per-tensor cap. Raise --max-tensor-bytes to at least 262144, or drop this edit
```

## 4. Mutation resistance: the tests can fail

Twelve hand-written mutations of `jdewitt/shardapply.py`, each a small edit that removes
one guarantee, run against `tests/test_shardapply.py`. All twelve fail the suite, so no
claim in this document rests on an assertion that cannot go red:

| mutation | caught by |
|---|---|
| `if shard in done:` → `if False and shard in done:` (committed shards re-applied) | `test_simulated_kill_then_resume...` |
| backup source replaced with `/dev/null` | `test_revert_is_byte_exact_from_a_sparse_backup` |
| `elif after != expected:` → `elif False:` (revert proof off) | `test_revert_refuses_when_the_restored_bytes_disagree...` |
| plan-digest comparison off | `test_resume_refuses_a_journal_from_a_different_edit_set` |
| cap check off | `test_tensor_over_the_cap_is_refused...` |
| dtype guard off | `test_packed_dtype_is_refused...` |
| finiteness check off | `test_a_non_finite_delta_is_refused...` |
| source-equals-out guard off | `test_out_equal_to_source_is_refused` |
| committed shard re-copied | `test_simulated_kill_then_resume...` |
| row block widened to the whole tensor | `test_a_multi_block_tensor_edit_touches_every_block` |
| revert backup digest check off | `test_revert_refuses_when_a_backup_is_corrupted` |
| per-block read-back verification off | `test_every_block_writes_its_own_bytes...` |

Three of them **survived the first run** — the revert proof, the finiteness check and the
block loop had no test that could fail. That is exactly what a mutation probe is for: the
tests were added (`test_revert_refuses_when_the_restored_bytes_disagree...`,
`test_a_non_finite_delta_is_refused...`, `test_a_multi_block_tensor_edit_touches...`) and
the re-run killed all twelve.

## 5. Surface wiring

* `capture --load-4bit` and `--quant-type`; the same two flags on `reprobe`, passed
  through `_capture_args` (the reprobe module's documented one-line passthrough rule).
* `safetensors-apply` is a real subparser with `--source/--edits/--out/--revert/--status/
  --max-tensor-bytes/--no-verify/--no-resume`. Its report is schema-enforced at emit time
  (`EMIT_SCHEMAS['safetensors-apply'] -> safetensors-apply.command.json`), covering all
  three actions (`apply`, `revert`, `status`).
* `scripts/help_audit.py`: **105 of 105** subparsers have a model-free `--help`, `commands`
  covers all 105, no model import is attempted on any help path.
* The two new modules are import-clean with torch blocked; `capture` is the token step and
  imports torch by design, which is why the probe excludes it and why `quantload` must
  not (and does not) live inside it.

## 6. The honest limits — what is *not* measured

- **No real checkpoint was edited.** Every number above is a synthetic numpy fixture
  (192 MiB at the largest). Whether a multi-GB Qwen/Llama shard set applies at the same
  bound and reverts byte-exactly is a rental job; the design says it should, and the
  bound is written as an expression precisely so the claim is checkable, but it is
  **unmeasured**.
- **The 4-bit path was never used to capture a real model.** The guard, the config and
  the packed-uint8 storage are measured; a 4-bit capture's *residuals* are not, and no
  claim is made that a 4-bit capture fits as well as a bf16 one.
- **`--load-4bit` is CPU-measured.** bitsandbytes' XPU/CUDA kernels were not exercised:
  the quantization test runs `.to('cpu')`, which is bitsandbytes' CPU path. A B70 4-bit
  load is a GPU job this change does not run.
- **The sparse backup is not compressed.** It is exactly the edited byte ranges; for a
  large edit set over a large checkpoint that is real disk. Nothing here bounds disk.
- **Resume is per shard, not per tensor.** A kill *inside* a shard loses that shard's
  partial work and redoes it from the source; a half-patched shard is never journaled as
  committed, so this is safe, but it is not finer-grained than the shard.
- **`--no-verify` skips the read-back and the untouched-shard digest count.** The revert
  proof is still computed. It exists for speed, and it is the only flag that weakens a
  check.
