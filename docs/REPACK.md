# Serve-side repack: vLLM FP8/FP4 and MLX, with measured round-trip bounds

<!-- digest-audit: commit 3ddfe44 -->

`export-hf` writes the direction this tool already edits (GGUF → HF safetensors). Neither
serving stack the lab deploys reads that directory: vLLM wants a compressed-tensors FP8 or
FP4 checkpoint, MLX wants its own uint32-packed layout and its own `format: mlx` metadata.
This is the missing direction, and it is the reason `abliterix`/`mlx-abliterate` had no
target for the weights this repo produces.

```
jdewitt export-vllm --source FLOAT_DIR --out OUT --dtype fp8|fp4 [--scheme nvfp4|mxfp4]
                    [--scale-mode tensor|channel] [--max-abs-error X] [--max-rel-error R]
jdewitt export-mlx  --source FLOAT_DIR --out OUT [--bits 2|3|4|5|6|8] [--group-size 64]
                    [--max-abs-error X] [--max-rel-error R]
```

Both run on numpy + `safetensors`: no torch, no device, no model load, no network. Each
writes a `repack.json` manifest carrying the exact scheme, the scale tensors, the dequant
formula, and the per-tensor measured error. Both are in `EMIT_SCHEMAS`, so a writer that
drifts from its published shape fails its own command.

## The schemes, and the exact arithmetic

Every dequant formula below is the one the *load-bearing runtime* computes, not a
convenience restatement. The scale is encoded to its storage format and decoded **before**
any element is rounded, so "dequantize what was written" is the arithmetic that ran and the
reported error is the real one.

### vLLM `--dtype fp8` — compressed-tensors `float-quantized`

| | |
|---|---|
| weight | `F8_E4M3`, one byte per element, shape unchanged |
| `weight_scale` | `F32`, shape `(1,)` per tensor or `(out, 1)` per channel |
| dequant | `w = e4m3(code) * weight_scale` (per-channel: `w[i,j] = e4m3(code[i,j]) * weight_scale[i]`) |
| vLLM class | `CompressedTensorsW8A8Fp8` |
| activations | declared `dynamic` — a static activation scale needs calibration this tool does not do |

`weight_scale` is stored at shape `(1,)`, not `()`: vLLM creates the parameter as
`PerTensorScaleParameter(torch.empty(len(output_partition_sizes)))`, i.e. shape `(1,)`, and
safetensors normalises a 0-d tensor to `[1]` anyway.

### vLLM `--dtype fp4 --scheme nvfp4` — `nvfp4-pack-quantized`

| | |
|---|---|
| `weight_packed` | `U8`, shape `[rows, cols/2]`, two E2M1 digits per byte, **low nibble first** |
| `weight_scale` | `F8_E4M3`, shape `[rows, cols/16]`, one per 16-element group |
| `weight_global_scale` | `F32`, shape `(1,)`, stored as compressed-tensors' **divisor** |
| dequant | `g = 1/weight_global_scale; w = e2m1(nibble) * e4m3(weight_scale) * g` |
| vLLM class | `CompressedTensorsW4A4Fp4` |

The two scales are the compressed-tensors convention, read from
`compressors/nvfp4/helpers.py` and `schemes/compressed_tensors_w4a4_nvfp4.py`: a global
encode scale `g_e = amax/(448·6)` and per-group `weight_scale = (A_g/6)/g_e`. With
`g = 1/g_e` the group max lands on the top E2M1 code and the global max group's scale
saturates E4M3 at exactly 448. Writing the reciprocal of that (the obvious first guess)
made every tensor's error equal its amax; this is the convention that does not.

The name is `weight_packed`, not `weight`, because
`CompressedTensorsW4A4Fp4.process_weights_after_loading` begins with
`move_parameter(layer, "weight_packed", "weight")`.

### vLLM `--dtype fp4 --scheme mxfp4` — `mxfp4-pack-quantized`

| | |
|---|---|
| `weight_packed` | `U8`, shape `[rows, cols/2]`, two E2M1 digits per byte |
| `weight_scale` | `U8`, shape `[rows, cols/32]`, one **E8M0** exponent per 32-element group |
| dequant | `w = e2m1(nibble) * 2**(weight_scale - 127)` |
| vLLM class | `CompressedTensorsW4A4Mxfp4` |

OCP microscaling: no global scale, a power-of-two group scale. `--scheme mxfp4` and
`--scheme nvfp4` produce different files (verified byte-different) and different errors;
an early bug where `--dtype fp4` silently overrode `--scheme` made them identical, which
the error column caught.

### MLX `--bits 4 --group-size 64` — `mode="affine"`

| | |
|---|---|
| `weight` | `U32`, shape `[rows, cols/(32//bits)]`, `32//bits` codes per word, **low bits first** |
| `scales` | `F32`, shape `[rows, cols/group_size]` |
| `biases` | `F32`, shape `[rows, cols/group_size]` |
| dequant | `w[i,j] = scales[i, j//g] * q[i,j] + biases[i, j//g]` |
| metadata | every shard carries `{"format": "mlx"}`; config.json carries `quantization` |

The layout is `mx.quantize`'s: `s = (max-min)/(2^b - 1)`, `q = round((w - min)/s)`, and
elements pack into a uint32 with element 0 in the least significant bits. Scales and
biases are F32 rather than the model dtype because `mlx_lm.utils.infer_quant_config` reads
`mode` off the stored scales dtype — a uint8 scale would be interpreted as `mxfp4`/`nvfp4`
depending on group size, so F32 is what makes the declared and inferred numbers agree.

### Tensors left alone, and why that is declared rather than silent

Only 2-D `*.weight` tensors whose last dimension holds a whole element group are
quantized. 1-D tensors (norms, the `q_proj.bias`) are written at source precision and
listed in `passthrough` with the reason (`1-D`, or `width N is not a multiple of G`).
Padding a vector into a matrix, or a 3-wide row into a 32-element group, changes the
tensor's meaning; a width that cannot hold a group is a `SHAPE_NOT_DIVISIBLE` refusal
rather than a pad.

## Ignored modules: embeddings and `lm_head` are written plain

`quantization_config.ignore` is not advisory. vLLM's `CompressedTensorsConfig` reads it
per module (`get_scheme_dict` → `should_ignore_layer`), and for an ignored module it builds
**no** quantized parameter. The first vLLM load of an export (Qwen2.5-0.5B-Instruct,
vLLM 0.34.0, L40S) failed exactly there:

```
WARNING Attempted to load weight embed_tokens.weight with dtype torch.float8_e4m3fn into parameter with dtype torch.bfloat16
ValueError: There is no module or parameter named 'embed_tokens.weight_scale' in Qwen2Model. The available parameters belonging to embed_tokens (VocabParallelEmbedding) are: {'embed_tokens.weight'}
```

(`...weight_global_scale` for NVFP4.) The writer had quantized `model.embed_tokens` and
written `weight_scale` for it while the same config listed it under `ignore`.

**Which way it was fixed, and why.** Honour `ignore` rather than drop it, because vLLM
leaves no other choice for an embedding. Read from vLLM v0.34.0
`compressed_tensors.py::get_quant_method`:

| module class | ignored | not ignored |
|---|---|---|
| `LinearBase` | `UnquantizedLinearMethod` | scheme from the matched target |
| `ParallelLMHead` (untied) | falls through to the embedding branch: plain | read as a Linear scheme: needs `weight_scale` |
| `VocabParallelEmbedding` (`embed_tokens`) | `get_scheme_dict` is `None` → `return None`, unquantized | `targets: ["Linear"]` does not match it, and any matched non-INT-WNA16 scheme raises `compressed-tensors embeddings only support weight-only INT group/channel (WNA16)` |

So an FP8/FP4 embedding has no loadable representation and "quantize it consistently"
is not available; the consistent layout is the plain one. The writer now:

* builds the ignore list once (`vllm_ignore_list`): the base `lm_head`,
  `model.embed_tokens`, `re:.*norm.*`, `re:.*bias`, plus every `<prefix>.embed_tokens` /
  `<prefix>.lm_head` module present in the source (a prefixed multimodal model);
* matches modules with vLLM's own rule (`ignore_matches`: exact name, or `re:` +
  `re.match`) at tensor-write time. An ignored `*.weight` is written at source precision
  under its own name, with no `weight_scale` / `weight_global_scale` / `weight_packed`
  companion, and is listed in `passthrough` with `why: "ignored by quantization_config.ignore"`;
* refuses (`VERIFY_FAILED`, no output directory) if any companion of an ignored module
  reaches the written weight map. That check (`ignored_companions`) is a separate
  implementation of the match, so a writer that decides wrongly cannot also approve itself.

**Tied `lm_head`.** Qwen2.5-0.5B has `tie_word_embeddings: true` and no `lm_head.weight`
tensor, so there is nothing to write for the head: vLLM's Qwen2 loader skips `lm_head.`
for a tied model and the head reuses `embed_tokens.weight`, which is now plain bf16. The
`lm_head` entry in `ignore` is inert there. For an untied model the head is a
`ParallelLMHead`, ignored, hence plain. Both paths are exercised by the gate below (the
untied one with a synthetic copy of the embedding as `lm_head.weight`).

**NVFP4 `weight_scale` dtype.** Found by reading the same loader while fixing the above:
the table above always said `F8_E4M3`, the writer stored `U8`. vLLM's `W4A4Fp4`
`weight_scale` parameter is `float8_e4m3fn` and the loader does a plain `copy_`, which
converts a uint8 tensor by *value* (byte `0x38` becomes 56.0, not 1.0), corrupting every
group scale. The scale is now stored as `F8_E4M3` (`SCALE_LABEL`); MXFP4's parameter is
`uint8`, so it stays `U8`.

Tests: `test_an_ignored_module_is_written_plain_with_no_scale_tensor` (all three
schemes; uses its own copy of vLLM's rule, not the writer's),
`test_the_guard_fails_when_an_ignored_module_gets_a_scale_tensor` (reproduces the old
writer and requires the check to flag it),
`test_the_writer_refuses_when_its_own_ignore_list_and_output_disagree`,
`test_embedding_modules_of_a_prefixed_model_join_the_ignore_list`, and the NVFP4 layout
test now asserts `F8_E4M3`. With the ignore branch disabled, 16 of 41 tests fail.

## The error bound is provable, not tuned

For a value inside the cell `[a, b]` between adjacent grid points, round-to-nearest cannot
move it further than `(b - a)/2` — the half-width of *the cell that value falls in*. That
is computed per element by `half_cell`, so a tensor's bound is the max over its own
elements rather than the widest cell anywhere in the codebook (which would be an order of
magnitude loose at FP8's low-magnitude end). Saturation, where a value above the top code
is clipped onto it, is added explicitly because the cell argument does not cover it.

`tests/test_repack.py::test_half_cell_is_the_supremum_of_round_to_nearest` samples each
cell's interior densely and asserts the nearest-grid error never exceeds the reported
half-cell; `test_every_quantizer_reports_the_error_it_actually_made` asserts each
quantizer's `max_abs_error` equals `max|decoded - source|` for the same tensor.

The bound is the supremum of that error *over the cell*, so an exactly-representable
tensor can report a bound above its measured error of 0 — an all-zero FP8 tensor measures
`0.0` and bounds `9.77e-4`, the half-width of the first cell, which is the worst an element
landing in that cell could be moved. The manifest carries both numbers and they answer
different questions: `max_abs_error` is what this tensor lost, `bound` is the most any
value in its cells could have lost. Reporting only the measured error would hide a codec
that rounded correctly by luck; reporting only the bound would hide that a given tensor
lost nothing.

A crossing is a refusal, not a report, on two independent grounds:

* **against its own bound** — a `codec bug`, since the bound is derived from the same grid
  the codec rounds on. `test_a_bound_violation_is_reported_as_a_codec_bug` mutates a
  quantizer to claim `bound = 0.0` and requires `ERROR_BOUND_EXCEEDED`.
* **against `--max-abs-error` / `--max-rel-error`** — a caller's quality ceiling, checked
  after the bound so the two concerns are reported separately.

## Measured

Regenerate every number with:

```bash
cd /home/dario/repack-ws
/home/dario/'/mnt/ssd/dev workspace'/JdeWitt/.venv/bin/python scripts/repack_check.py
```

`32 → 17` is `vocab 17`; the fixture is two 64-wide layers, 16 2-D weights and 4 1-D
tensors, with injected outliers and exact zeros. The vLLM rows quantize 14 of the 16:
`model.embed_tokens` and `lm_head` are in `ignore` and are written plain (see
"Ignored modules" below), so they count as passthrough (6). The MLX rows are unchanged
(16 / 4): `mlx_lm` quantizes embeddings natively.

### Synthetic f32 fixture (14 quantized + 6 passthrough for vLLM; 16 + 4 for MLX)

| scheme | bits | quant | pass | `max_abs` | `max_rel` | worst `bound − measured` | indep Δ |
|---|---|---|---|---|---|---|---|
| fp8 per-tensor | 8 | 14 | 6 | **0.271892** | 0.03521 | 0.20799 | 2.4e-07 |
| fp8 per-channel | 8 | 14 | 6 | **0.0958541** | 0.01542 | 0.252164 | 8.9e-08 |
| nvfp4 group-16 | 4 | 14 | 6 | **0.360435** | 0.05283 | 1.03177 | 2.8e-07 |
| mxfp4 group-32 | 4 | 14 | 6 | **0.959243** | 0.15871 | 1.50019 | 0 |
| mlx affine 4/64 | 4 | 16 | 4 | **0.332744** | 0.05309 | 0.0135623 | 0 |
| mlx affine 8/32 | 8 | 16 | 4 | **0.0201461** | 0.00324 | 0.00189255 | 0 |

Per-channel FP8 is 2.8× tighter than per-tensor on this fixture (the per-row scale
absorbs a row whose outlier would otherwise set the whole tensor's scale) — the direction
the scheme is for, and the reason both modes exist.

### The loop fixture: a real Q4_K_M artifact, exported then repacked

`verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q4_K_M.gguf`
(295 488 bytes, 6 × `Q4_K`, `general.architecture: loopfixture`) → `export-hf --dtype f32`
→ repack. 6 tensors, all quantizable, none passthrough.

| scheme | bits | quant | `max_abs` | `max_rel` | worst `bound − measured` | indep Δ |
|---|---|---|---|---|---|---|
| fp8 per-tensor | 8 | 6 | **0.176108** | 0.03571 | 0.000400543 | 0 |
| fp8 per-channel | 8 | 6 | **0.143367** | 0.03430 | 0.0366573 | 8.9e-08 |
| nvfp4 group-16 | 4 | 6 | **0.575911** | 0.13682 | 0.29374 | 1.9e-07 |
| mxfp4 group-32 | 4 | 6 | **0.940529** | 0.19037 | 0.500092 | 0 |
| mlx affine 4/64 | 4 | 6 | **0.240913** | 0.05698 | 0.0305755 | 0 |
| mlx affine 8/32 | 8 | 6 | **0.0141575** | 0.00318 | 0.000977755 | 0 |

The small FP8 per-tensor slack (`4.0e-04`) is the tightest number here and is meaningfully
tight: the bound is dominated by saturation of that tensor's own largest element, so a
tensor whose outlier is only slightly above `448·scale` has a bound almost equal to its
measured error. That is the case a loose bound would hide.

### What "indep Δ" means, and what it proved

`indep Δ` is `|independent decode − manifest max_abs_error|`, where the independent decode
is **not** the writer's: FP8 uses `jdewitt.fp4.decode_e4m3`, NVFP4/MXFP4 use
`fp4.dequantize_nvfp4`/`dequantize_mxfp4` (the codecs `fp8-edit`/`fp4-edit` already ship),
and MLX uses a from-scratch uint32 unpack in `scripts/repack_check.py` written against
MLX's documented layout. The residual is ≤ 2.4e-07 and is float64-vs-float32 evaluation
order, not disagreement — a wrong scale or a swapped nibble is orders larger.

`tests/test_repack.py` asserts the same agreement per tensor
(`test_each_manifest_error_is_reproduced_by_an_independent_decoder`), so a writer that
edits the manifest to look better fails the suite.

### The write-back check

Every export reopens each written shard with `safetensors.safe_open` and compares the
tensor set, dtype and shape against the plan (`verification.readback_problems`, which
`VERIFY_FAILED` raises on). `test_every_written_shard_reopens_with_the_dtype_and_shape_it_planned`
asserts the on-disk key set equals the manifest's `weight_map` for FP8, NVFP4 and MLX.

### The gate, measured

`gate: crossed ceiling -> ERROR_BOUND_EXCEEDED, out/ absent=True` on both fixtures. The
whole export is built under a sibling staging tree and published with one `os.replace`, so
a refusal at any point — a crossed bound, a non-finite weight, a width that cannot hold a
group, a shard that reads back wrong — leaves **no** output directory. `OUT_EXISTS` is the
one case that must leave an existing directory alone, and it does.

### The vLLM load gate (Qwen2.5-0.5B-Instruct, vLLM 0.34.0, one L40S)

Source `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775`, exported on
the box with `jdewitt export-vllm` at `8239a6e` plus this change, loaded with
`vllm.LLM(dtype=bfloat16, enforce_eager=True)` and a greedy 48-token `chat` on two prompts.
vLLM 0.34.0, torch 2.14.0+cu130, driver 580.159.03, sm 8.9. The bf16 source is the control
and ran first.

| model | result | output (greedy) |
|---|---|---|
| bf16 source (control) | loads | `The capital of France is Paris.` / `Three primary colors are red, blue, and yellow.` |
| `--dtype fp8` (per-tensor) | **PASS** | identical to the control, both prompts |
| `--dtype fp8`, synthetic untied `lm_head` | **PASS** | identical to the control |
| `--dtype fp4 --scheme nvfp4`, before the shared-global-scale fix | loads, **incoherent** | `The "Rice is a "Rice" is a "Rice" is a ...` |
| NVFP4 with the old `U8` `weight_scale` (diagnostic) | loads, **garbage** | multilingual token noise; vLLM: `Attempted to load weight ...weight_scale with dtype torch.uint8 into parameter with dtype torch.float8_e4m3fn` x48 |
| NVFP4 after the shared-global-scale fix, `marlin` backend | **PASS** | identical to the control, both prompts (RTX 5090, vLLM 0.34.0) |
| NVFP4 fixed export, default (FlashInfer) backend | engine init failed: env, not export | `flashinfer.jit` builds `fp4_gemm_cutlass_sm120` with ~18 parallel nvcc and is OOM-killed (exit 137) on a 48 GB slot *after* `Loading weights took 0.08 seconds` |

FP8 loaded with `Loading weights took 0.21 seconds` / `Model loading took 0.59 GiB`, no
dtype warnings, and reproduced the bf16 text exactly. The fixed NVFP4 export loads on
Marlin (`Using MarlinNvFp4LinearKernel for NVFP4 GEMM`), answers with the same bytes as
bf16 and fp8, and prints **zero** parallel-layer global-scale warnings (the file that
emits that warning is on the path in this version, so the absence is real, not a quiet
log). Export audit: `weight_scale` `F8_E4M3` on 168/168 tensors, 168
`weight_global_scale` tensors, fused-group globals shared 48/48 (q/k/v and gate/up
byte-identical within each layer), no scale params on ignored modules. Export sha
`49081bc0e33e4479e37918995372e4088369fa1ba4f4048ba625e843df8101d1`, regenerated (recorded in `verification/vllm-load-gate/nvfp4-load-gate.json`)
deterministically from the fixed writer, and the gate record is
`verification/vllm-load-gate/nvfp4-load-gate.json`. The default FlashInfer backend's
sm_120 JIT build is an environment limit on that slot; the same weights on Marlin (the
path L40S also uses in vLLM 0.34) answer correctly.

## Refusals (all asserted in `tests/test_repack.py`)

| code | when |
|---|---|
| `ERROR_BOUND_EXCEEDED` | measured error > its bound (codec bug), or > `--max-abs-error` / `--max-rel-error` |
| `SOURCE_DTYPE_UNSUPPORTED` | the source stores FP8/U8/other non-float dtypes; reading it would mean guessing a layout |
| `SHAPE_NOT_DIVISIBLE` | a width cannot hold one element group; padding is not offered |
| `NONFINITE_WEIGHT` | the source holds inf/nan, so every scale derived from it is not a number |
| `VERIFY_FAILED` | a written shard reopened with a different set/dtype/shape than planned |
| `OUT_EXISTS` | the output already exists; repacks are never overwritten |
| `INPUT_ERROR` | unparseable safetensors, a bad flag, a bogus scheme/dtype/bits |

Each code has an `EXPLAINER` entry with `meaning` and `agent_action`, reachable through
`jdewitt explain-error` and listed by `jdewitt commands`.

## The honest limitations

* **Only FP8 has been loaded by a runtime.** vLLM 0.34.0 loaded the FP8 export of a real
  causal LM and generated the same text as the bf16 source (above). NVFP4 loaded but
  produced incoherent text before the shared-global-scale fix, and the fixed export has
  not been run. MXFP4 and MLX were never run (no `mlx_lm.load`, no Apple hardware).
* **The config blocks are validated against the real models, the runtime is not.** The three
  vLLM blocks parse into `compressed_tensors.quantization.QuantizationConfig` /
  `QuantizationArgs` (loaded from the library's own source; `scripts/repack_check.py` does
  not import `compressed_tensors`, which needs torch), and the fields their dispatch
  predicates read are asserted to the values those predicates require. That is config
  validity, not a load.
* **The fixtures are not models.** The synthetic fixture carries `model_type:
  synthetic-fixture`; the loop fixture is six `Q4_K` tensors under `loopfixture`. Both
  produce directories that describe packing and geometry faithfully and are not loadable
  causal LMs. The real-model evidence is the Qwen2.5-0.5B gate above, one dense Qwen2
  model; MoE, MLA and multimodal layouts are untested.
* **Only the weight path is repacked.** Embeddings and `lm_head` are not quantized (they
  are `ignore`d and written plain; see "Ignored modules"). KV-cache quantization,
  activation calibration, and expert/MoE fusion are not implemented; the NVFP4 shared
  global scale covers the `q/k/v` and `gate/up` fusions of the Llama/Qwen family only
  (`FUSED_LEAF_GROUPS`), so a model that fuses other modules still needs its own entry.
* **A 0-d scale is written as `(1,)`.** Measured, not assumed: safetensors normalises a
  scalar to `[1]`, and that is also the shape vLLM's `PerTensorScaleParameter` allocates.

## Files

* `jdewitt/repack.py` — the codecs (`quantize_fp8`, `quantize_mxfp4`, `quantize_nvfp4`,
  `quantize_mlx`), the proven bounds (`half_cell`, `E4M3_GRID`, `E2M1_GRID`), the
  shard writer, the staged publish, the read-back check, and the two drivers
  (`export_vllm`, `export_mlx`).
* `jdewitt/errors.py` — `RepackRefused` and the five new error codes.
* `jdewitt/cli.py` — `export-vllm` / `export-mlx` subparsers and dispatch.
* `jdewitt/schemas.py` — `export-vllm.command.json` / `export-mlx.command.json` and their
  `EMIT_SCHEMAS` rows.
* `tests/test_repack.py` — 35 tests: bounds, layouts, independent decode, the gate,
  sharding, config merge, schema and CLI wiring.
* `scripts/repack_check.py` — regenerates every number above.
