# GGUF -> HF safetensors export: what is proven, and what it cannot claim

`jdewitt.export_hf.export_hf(gguf, out, dtype='f32', tokenizer_from=None,
max_shard_bytes=1_000_000_000)` turns one quantized GGUF into a directory a
transformers runtime can open: decoded tensors in `model.safetensors` (or sharded +
`model.safetensors.index.json`), a `config.json` from the artifact's own metadata,
tokenizer files when they can be rebuilt or copied, and an `export.json` report.

It runs on CPU with numpy and `safetensors` — no torch, no device, no model load, no
network. One tensor is decoded at a time; one shard is held as float32 for its
read-back comparison.

The command is registered: `jdewitt export-hf --gguf <file> --out <dir>` is a
subparser of `jdewitt/cli.py`, listed by `jdewitt commands`, and its report is
schema-enforced at emit time (`EMIT_SCHEMAS['export-hf']` -> `export-hf.command.json`),
so a drifting writer fails its own command instead of emitting a shape nobody
declared. `jdewitt export-hf --help` exits 0 with no model runtime imported (the
property `scripts/help_audit.py` checks for every subparser). The module front door
`from jdewitt.export_hf import export_hf, export_hf_command` is still the API, and
both it and the CLI call the same function.

## What it does, in order

Steps 1-4 run before `out` is created, so those refusals leave no directory at all.
**Every** refusal leaves no directory — that rule is total, not a list: the export
is built in a staging tree (`.{out.name}.<uuid>.staging`, a sibling of `out`) and
published onto `out` by one `os.replace` only after `export.json` is written. So a
refusal raised at the tokenizer stage, a dtype overflow found while encoding a later
tensor, or a shard that reads back wrong all leave the filesystem exactly as it was,
and the corrected retry starts from a clean path instead of dying on `OUT_EXISTS`.
Measured: attempt with a typo'd `--tokenizer-from` -> `TOKENIZER_SOURCE_MISSING`, no
`out/`; rerun with the right directory -> the export completes
(`tokenizer.status: copied`, `complete: true`). Because `export.json` is written into
the staging tree *before* the publish rename, a published directory always carries
its report: "`out/` exists" and "the export succeeded" are now the same fact, and a
caller no longer has to distinguish a good directory from the debris of a failed one.

1. Reads the GGUF header with gguf-py. No `general.architecture` ->
   `NO_ARCHITECTURE`; no tensors -> `NO_TENSORS`; unparseable file -> `INPUT_ERROR`;
   an existing `--out` -> `OUT_EXISTS`.
2. Refuses any tensor whose quant type has no dequantizer in this build
   (`UNSUPPORTED_TENSOR_TYPE`), before the output directory exists.
3. Maps every GGUF tensor name to an HF module path through one explicit suffix
   table (`attn_q` -> `self_attn.q_proj`, `ffn_down` -> `mlp.down_proj`, ...). An
   unmapped suffix is `UNMAPPED_TENSOR`; two source names claiming one HF name is
   `FUSED_TENSOR`. Nothing is guessed.
4. For a transformers `model_type` (llama, qwen2, qwen3, mistral) refuses a
   checkpoint missing `token_embd.weight` or `output_norm.weight`
   (`INCOMPLETE_CHECKPOINT`), because the class it would name cannot load it, and a
   config missing a required hyperparameter is `INCOMPLETE_CONFIG`. For any other
   architecture it writes `config.json` with `architectures: []` and says
   `AutoConfig` will refuse the directory.
5. `config.json` fields come from `<arch>.*` KV entries, falling back to tensor
   shapes for `hidden_size`/`intermediate_size`/`vocab_size`. Keys it had to default
   are listed in `config.defaulted`; keys it read from the KV are not.
6. Tokenizer: a gpt2 vocabulary is rebuilt from `tokenizer.ggml.tokens` + `merges`
   + chat template; `--tokenizer-from` copies files from a source HF directory with a
   vocabulary-size check (`TOKENIZER_MISMATCH`). A SentencePiece/Unigram vocabulary
   is reported `TOKENIZER_NOT_RECONSTRUCTIBLE`, never faked.
7. Writes shards, reopening each with `safetensors.safe_open` for the key set /
   dtype / shape, then decoding the shard's stored bytes and comparing them against
   the float32 decode. `max_abs_error` is measured, so an f16/bf16 export reports its
   own round-trip (0.0 at f32). A mismatch that survives to the last shard raises
   `SHARD_VERIFY_FAILED`, the staging tree is discarded, and no directory (and so no
   `export.json`) is left behind — the message carries the disagreement instead.

## Measured, on the repo fixture

Artifact: `verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q4_K_M.gguf`
— 295 488 bytes, 6 tensors, all `Q4_K`, `general.architecture: loopfixture`.

Command — this reruns every number in this document (both tables), and nothing here
is quoted from memory:

```bash
S=/mnt/ssd/hermes/teamwork/runs/20261130T000636Z-b9f50b9f/.agents/teamwork/worker_m1_export
cd "/mnt/ssd/dev workspace/jdewitt-master"
PYTHONPATH=. /mnt/ssd/dev\ workspace/JdeWitt/.venv/bin/python "$S/measure_fixture.py"
```

Its output for this artifact, verbatim:

```
=== repo: model-Q4_K_M.gguf (295488 bytes)
  f32  tensors  6  checked  6  max_abs_error 0.0           bytes 2097152  problems []
  f16  tensors  6  checked  6  max_abs_error 0.001953125   bytes 1048576  problems []
  bf16 tensors  6  checked  6  max_abs_error 0.01531982421875  bytes 1048576  problems []
  codecs {'Q4_K': 6} | config.state partial | complete False
  independent f32 cross-check, worst max_abs_error: 0.0
```

The "independent" line is a different decoder (gguf-py's `dequantize`, not
`jdewitt.quants`) reading the same source bytes.

| dtype | tensors written | tensors checked | `max_abs_error` | shard bytes |
|---|---|---|---|---|
| f32   | 6 | 6 | **0.0**                | 2 097 152 |
| f16   | 6 | 6 | **0.001953125**        | 1 048 576 |
| bf16  | 6 | 6 | **0.01531982421875**   | 1 048 576 |

`verification.problems: []` at all three; `config.state: partial` (because
`loopfixture` is not a transformers architecture); `tokenizer.status: not-written`
with code `TOKENIZER_NOT_RECONSTRUCTIBLE` (the fixture carries no
`tokenizer.ggml.model`). `config.defaulted`:
`["max_position_embeddings", "num_key_value_heads", "rms_norm_eps", "rope_theta"]`.
`report.complete` is `false` at every dtype, correctly: the tokenizer was not written.

Cross-check independent of the exporter's own verify path: every f32 shard tensor
was diffed against `jdewitt.ggufio.decode_values` on the same GGUF read fresh, and
the worst `max_abs_error` was **0.0** over all 6 tensors — the export adds no error
of its own.

## Measured, on the test fixture (`tests/test_export_hf.py`)

Measured by `measure_fixture.py` in this worker's state folder, which imports the
test module's own fixture builders — so these are the suite's numbers, not a
copy-paste. 11 tensors, 7 `F32` + 4 real `Q8_0` blocks (built with
`quants.quantize_q8_0`),
vocab 6 / hidden 32 / intermediate 64 / one layer, `general.architecture: llama`,
GGUF 28 032 bytes. Hidden 32 is deliberate: a `Q8_0` row must be a whole 32-element
block, so a 4-wide fixture cannot carry a real Q8_0 tensor. Vocab 6 is asymmetric on
purpose so a reversed axis is a visible failure rather than a symmetric no-op.

| dtype | tensors checked | `max_abs_error` | shard bytes |
|---|---|---|---|
| f32  | 11 | **0.0**                 | 42 112 |
| f16  | 11 | **0.000244140625**      | 21 056 |
| bf16 | 11 | **0.0019477605819702148** | 21 056 |

The bf16 number is bounded, not asserted. The bound is per tensor from its own
exponent, `2**(frexp_exponent - 9)`: the largest is 2^-9 = 0.001953125 (for
`blk.0.attn_k`, max |value| 0.9529457). The measured 0.0019478 sits just under it —
round-to-nearest, not truncation (truncation would go to 2^-8). The test asserts
`bound/2 < measured <= bound`, so a bf16 path that silently widened, truncated or
returned the input unchanged fails.

On the repo fixture, all 6 Q4_K tensors land on f16 `max_abs_error` of **exactly**
2^-9 (asserted as `== 2.0 ** -9` on a separate probe), which is consistent with a
max |value| of 4.9405 stored in f16 — not a decode disagreement.

Refusal codes actually raised by the suite. **Every** row leaves no `out/` directory
— the parametrised matrix in `test_every_refusal_leaves_no_output_directory` asserts
the code *and* `not out.exists()` for each of the fourteen provokable refusals, so a
new raise site added below the staging tree without cleanup fails a test. The rows
below say how each file provokes its code:

| assertion | code | how the file provokes it |
|---|---|---|
| unmapped suffix | `UNMAPPED_TENSOR` | `blk.0.attn_weird.weight` |
| two names, one HF path | `FUSED_TENSOR` | `blk.0.attn_q` + `blk.00.attn_q` |
| incomplete llama | `INCOMPLETE_CHECKPOINT` | only `token_embd.weight`, no `output_norm.weight` |
| incomplete config | `INCOMPLETE_CONFIG` | llama with no `attention.head_count` and no tensor to derive it from |
| undecodable type, pre-write | `UNSUPPORTED_TENSOR_TYPE` | real Q8_0 artifact, `_decodable_types` narrowed to `{'F32'}` |
| undecodable type, at decode | `UNSUPPORTED_TENSOR_TYPE` | a tensor claiming `Q9_NOT_A_TYPE` |
| type id gguf-py cannot name | `INPUT_ERROR` | raw type id 43 — `GGUFReader` refuses first |
| 40-byte `Q8_1` layout | `UNSUPPORTED_TENSOR_TYPE` | parses, but the codec cannot read that block size |
| shard reads back wrong | `SHARD_VERIFY_FAILED` | read-back perturbed: the staging tree is discarded |
| no architecture | `NO_ARCHITECTURE` | metadata with no `general.architecture` |
| no tensors | `NO_TENSORS` | an empty container |
| existing output | `OUT_EXISTS` | `out/` pre-created (the one case that must leave it alone) |
| bad `--dtype` / `--max-shard-bytes` | `INPUT_ERROR` | `dtype='int4'`, `max_shard_bytes=0` |
| f16 overflow | `DTYPE_NOT_REPRESENTABLE` | finite 1e30 weights stored as f16 |
| tokenizer source | `TOKENIZER_SOURCE_MISSING` | a path that is a file; a directory that is absent; a directory with no `tokenizer*`/`vocab*`/`merges*` file |
| tokenizer size | `TOKENIZER_MISMATCH` | supplied tokenizer with 1 entry, artifact 6; or `tokenizer.ggml.tokens` with 3 entries |

Mutation check: 19 hand-written mutations of `jdewitt/export_hf.py` (shape reversal
dropped, pre-write type guard off, pre-write decode preflight off, unmapped names
skipped, fused check off, bf16 storage widened to f32, `defaulted` not reported,
incomplete-checkpoint guard off, tokenizer size check off, overflow guard off,
shard read-back comparison a no-op, the f32-exactness check off, `OUT_EXISTS` off,
`context_length` ignored, synthetic arch claiming a class, geometry fallback off,
`NO_ARCHITECTURE` off, `complete` ignoring the tokenizer, shard index unwritten) were
each applied to a scratch copy and run against the suite. Re-measured after the
staging change: the three whose mutation text the re-indent moved were re-applied at
the current indentation and all **19/19 fail the suite** (7/7 in this worker's
`mutation_probe.py`, which carries the four fix mutations plus those three). Probes
live in the workers' state folders and exit 1 if any mutation survives. Four of them
exist specifically because the staging tree made "no `out/`" true of every refusal:
the preflight is now pinned by its *ordering* (it must refuse before `_tokenizer`
runs), not by the absence of a directory.

## The honest limitations — measured gaps, not prose hedges

- **The fixture is fake.** `loopfixture` is six tensors: two `attn_q`, two
  `attn_output`, two `ffn_down`. Its export is a faithful tensor dump and a geometry
  record, **not** a loadable HF model. `config.json` names no class for it and the
  report says `AutoConfig` will refuse it. A loadable export needs a real
  architecture with every tensor a class reads; the exporter proves the directory
  *looks* like that, never that a runtime *serves* it.
- **No `FUSED_TENSOR` from a real fused tensor.** The prose says a fused `attn_qkv`
  is refused as `FUSED_TENSOR`; measured, a fused name has no table row, so it hits
  `UNMAPPED_TENSOR` first. `FUSED_TENSOR` is reachable and asserted only via two
  names that alias one layer (`blk.0` / `blk.00`), which only a hand-built file
  produces. So: *the code path is proven, the real-world trigger is not.* Splitting a
  fused qkv is not implemented. **Open.**
- **No `UNSUPPORTED_TENSOR_TYPE` from a real undecodable artifact.** This build
  decodes **34 of 34** GGML types the installed gguf-py can name (`CODECS` ∪
  `RAW_CODECS` ∪ `_type_traits`), so no file gguf-py parses can provoke it. The
  pre-write guard is asserted by narrowing `_decodable_types` in the test, and the
  decode-level guard by a synthetic tensor. A raw type id gguf-py has no enum for
  (measured: 42, 43, 99) is refused by `GGUFReader` as `INPUT_ERROR`, *not* as
  `UNSUPPORTED_TENSOR_TYPE` — measured, documented, not fixed. **Open.**
- **`Q8_1` is refused, so a `Q8_1` artifact cannot be exported at all.** gguf-py
  0.19's `GGML_QUANT_SIZES` says `Q8_1` is 40 bytes/block (the pre-f16 layout) while
  `jdewitt.quants.CODECS` says 36 (2×f16 + 32×i8). Measured both ways through
  `export_hf`:
  - 36 bytes/block: `GGUFReader` itself raises `cannot reshape array of size 72 into
    shape (1,80)`, so the exporter returns `INPUT_ERROR`, `out/` not created.
  - 40 bytes/block: the file parses (an 80-byte view for 2 blocks), the name check
    used to pass, and the codec then raised **after `out/` existed**. That was a real
    defect in the first draft of this exporter and it is now fixed: `_check_types`
    decodes the smallest tensor of each distinct type before `mkdir`, so this case is
    `UNSUPPORTED_TENSOR_TYPE` with `out/` not created. `test_a_type_whose_stored_layout_
    does_not_match_the_codec_refuses_before_writing` asserts exactly that, and
    removing the preflight is one of the 19 mutations the suite catches.
  - Consequence to state plainly: **no `Q8_1` artifact exports today**, at either block
    size. gguf-py has no `Q8_1` dequantizer ("Dequantization for Q8_1 is not yet
    implemented") and our 36-byte codec disagrees with gguf-py's 40-byte table, so the
    two layouts cannot both be right. Which is authoritative is undecided. The
    exporter refuses rather than writing wrong numbers. **Open, pre-existing.**
- **`bf16` cannot be read back through `get_tensor`.** numpy has no bfloat16 dtype,
  so this build's safetensors raises `TypeError: data type 'bfloat16' not understood`
  on `safe_open(...).get_tensor(key)` for a `BF16` shard. The exporter therefore
  writes bf16 through `TensorSpec(dtype='bfloat16')` and verifies it by decoding the
  stored bytes with `quants.dequantize_bf16`. The test asserts the `TypeError` so the
  claim stays true; there is **no `ml_dtypes` dependency** (it is not installed in
  this venv, and the first draft that imported it failed).
- **The config is a translation, not a reconstruction.** Keys the artifact does not
  carry (`rope_scaling`, sliding window, attention-bias flags, `attention.head_count`
  per-layer variants) keep runtime defaults. `head_dim`, `num_key_value_heads` and
  `vocab_size` are derived and flagged; there is no per-architecture KV map beyond the
  8 fields in `CONFIG_FIELDS`.
- **Values are the codec's decode.** An artifact edited at Q8_0 exports at Q8_0
  precision; `--dtype` chooses storage, it cannot recover pre-quantization weights.
- **The tokenizer is not rendered.** The chat template is copied into
  `tokenizer_config.json`; no renderer was run and no id was round-tripped. A
  SentencePiece artifact stays `not-written` and `report.complete` stays `false`.
- **Serving is unmeasured.** `jdewitt export-smoke` serves the *source GGUF*; it does
  not serve this directory. `unmeasured` in `export.json` names that gap.
- **Memory.** Peak RAM is one shard as float32 (shard budget × 4 / dtype bytes) plus
  one tensor. At the 1 GB default budget a real model peaks at ~2 GB of float32 hold
  plus the shard; it never holds the whole checkpoint. This is a design statement, not
  a measurement — no real-model export was run (see next).
- **No real-model export was run, and cannot be on this host.** R3 confines GPU jobs,
  model loads and large-artifact edits to CloudRift. The 295 KB fixture and a 28 KB
  test fixture are the entire measured surface. Whether a multi-GB Q4_K_M Qwen/Llama
  export produces a directory vLLM or SGLang serves is **unmeasured**. That is a
  rental job with an `export-smoke` on the *output directory*, which does not exist
  yet.

## What would close the gap for real models

1. A per-architecture tensor table covering every name that architecture's class
   reads, including the fused qkv split and `output.bias` — then `FUSED_TENSOR`
   becomes a real path with a split, not a refusal.
2. A config translator for the KV keys `CONFIG_FIELDS` skips, so `config.json` is a
   record rather than a best effort.
3. One CloudRift run: export a real Q4_K_M artifact at bf16, then serve the *output*
   directory in vLLM and replace `unmeasured`. Until that exists, no claim about
   serving is made.
4. Reconcile `CODECS['Q8_1']` (36 bytes) with gguf-py's 40 and decide which is the
   authority. Not done here: the exporter must not silently pick one, and a 36-byte
   file never reaches the exporter (`GGUFReader` refuses it first).

None of 1-4 is proven here. What is proven is in the tables above, and the code that
produced them is `jdewitt/export_hf.py` on this tree.
