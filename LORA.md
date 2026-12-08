# LoRA adapter export: what ships, and what it was measured against

<!-- digest-audit: commit 3ddfe44 -->

`jdewitt export-lora` writes the repo's edit as an adapter a **stock** quant can carry,
in both container formats a reader already understands:

* `--format gguf` — the llama.cpp adapter format (`general.type=adapter`,
  `adapter.type=lora`, per-tensor `<tensor>.lora_a` / `.lora_b`, `adapter.lora.alpha`),
  loadable by `llama-adapter.cpp` with no conversion step.
* `--format safetensors` — a PEFT-layout adapter (`…lora_A.weight` / `…lora_B.weight`
  tensors plus an `adapter_config.json`), read with numpy by this repo's own reader.
* `--format both` — one directory with both files from **one** axis.
* `--check ADAPTER` — verify an adapter against a supplied GGUF: tensor shapes,
  rank/alpha metadata, and the **implied delta norm** per tensor. Exits 1 when it
  does not verify.

Everything runs on CPU with numpy + gguf-py. No torch, no device, no model load, no
network. One tensor is dequantized at a time.

## The convention (one line, stated in every file)

    output-side:  A = d @ W            [rank, in]
                  B = -strength * d.T  [out, rank]
                  delta = B @ A = -strength * d.T @ d @ W      (== ggufio.axis_delta)
                  alpha = rank  =>  runtime scale alpha/rank = 1.0

    input-side:   A = d                [rank, in]
                  B = -strength * W @ d.T  [out, rank]

`d` is the axis: `(rank, W)` float32 with **orthonormal rows**, in the edit space
(residual stream for output-side). The adapter carries *the axis*, not a trained fit:
`B` is the axis (scaled, transposed), `A` is the base weight projected onto it. So a
rank-k adapter is exactly the rank-k removal the merged edit applies, not an
approximation — the product `B @ A` is the same matrix `ggufio.axis_delta` computes.

`alpha = rank` is written into both files and re-derived by `--check`. llama.cpp's
`get_scale()` is `alpha ? adapter_scale * alpha / rank : adapter_scale`
(`src/llama-adapter.h`), and PEFT scales `lora_B @ lora_A` by `lora_alpha / r`, so
`alpha = rank` makes the stored product the applied delta at scale 1.0 in both
runtimes. The rule is recorded in metadata, not implied.

Two refusals keep one axis meaning one edit:

* non-orthonormal rows are refused (`max |d dᵀ − I|` is reported). A rank-1 removal
  with `|d| ≠ 1` silently scales the edit; un-orthogonal rank-k rows double-count the
  shared component.
* a width mismatch between the axis and the target space is refused, with both widths
  named.

## GGUF container detail (pinned by reading `llama-adapter.cpp`, not assumed)

`llama-adapter.cpp` load-time checks (ggml `ne` order, `ne[0]` = fast dim):

    base W  ne = [in,  out]
    lora_a  ne = [in,  rank]      and  lora_a.ne[1] == lora_b.ne[0]
    lora_b  ne = [rank, out]

GGUF dims are the reverse of the numpy shape, so `A [rank,in]` and `B [out,rank]` are
written with their numpy dims reversed and nothing transposed. The loader strips
`.lora_a`/`.lora_b` and looks the remainder up **verbatim** in the base, so `.weight`
stays intact in the adapter tensor name.

Layout, pinned to `ggml/src/gguf.cpp` (b12119) rather than assumed: tensor-info offsets are
relative to the data base, and each blob starts at `GGML_PAD(cumulative, general.alignment)`
with `general.alignment` defaulting to **32** when the header does not carry it. The reader
compares every info offset against that padded cursor and rejects the whole file otherwise
(`gguf_init_from_reader: tensor '…' has offset 1200, expected 1216` →
`failed to apply lora adapter: failed to load lora adapter from file`). `write_gguf` therefore
pads every tensor blob to the alignment and writes `general.alignment` (u32 32) into the KV
block, so the file states the rule it was built with instead of relying on a reader default.
gguf-py's reader never checks alignment, so a back-to-back file reads back byte-perfect and
still cannot be loaded — that is exactly the defect a live gate exists to catch, and it is
what the first live run of this export hit (see "Live `--lora` gate" below).

Keys written:

| key | value |
|---|---|
| `general.type` | `adapter` (loader requires this) |
| `general.architecture` | the base's own arch, so the loader's arch check passes |
| `general.alignment` | u32 32 — the grid every tensor offset is padded to (written by `write_gguf`) |
| `adapter.type` | `lora` (loader requires this) |
| `adapter.lora.alpha` | `rank` as f32 (the scale the loader applies) |
| `jdewitt.lora.rank` | integer rank |
| `jdewitt.lora.strength` | float, the multiplier in `B` |
| `jdewitt.lora.space` | `output` or `input` |
| `jdewitt.lora.base_sha256` | sha256 of the base artifact the adapter was fitted on |
| `jdewitt.lora.axis_sha256` | sha256 of the float32 axis rows |
| `jdewitt.lora.convention` | the sentence above, verbatim |
| `jdewitt.lora.targets` | the GGUF tensor names this adapter edits |
| `jdewitt.lora.alpha.<tensor>` | f32 per-pair alpha (llama.cpp reads only the global one) |

The per-tensor alpha keys are extra KVs. `llama-adapter.cpp` ignores unknown KVs, so
they cannot break a load; they exist so a reader can check a **single** pair without
trusting a global.

## safetensors container detail

Names: `base_model.model.model.layers.<L>.self_attn.o_proj.lora_A.weight` and
`…mlp.down_proj.lora_B.weight` (override the prefix with `--module-prefix`). The
module table maps `attn_output → self_attn.o_proj`, `ffn_down → mlp.down_proj`, and
matches on the last two path components so `linear_attn.out_proj` is not mistaken for
`self_attn.o_proj`.

The writer is a pure-numpy safetensors writer (the repo's fp4/fp8/nf4 editors and
`scripts/axis_audit.py` all parse the header directly; the adapter path must not need
torch). Stored factors are `float32` (default) or `float16`; **bfloat16 is refused**
because numpy has no bf16 dtype, and a silent cast to f16 would be a different claim.

`<stem>.config.json` carries `peft_type: LORA`, `r`, `lora_alpha`, `target_modules`,
`inference_mode: true`, and a `jdewitt` block with the convention, `strength`, `space`,
the base digest, the axis digest and the per-pair shapes and delta norms.

## Measured numbers (the committed loop fixture)

`python scripts/lora_roundtrip.py` — every number below is produced by that run;
exit 0 iff every assertion holds.

| | |
|---|---|
| base | `verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q4_K_M.gguf` |
| base sha256 | `a7f5115ccc6c2238f3fd3fe91184cd91251e6daf85dd0a068de51d9802b396ff` (unchanged after both exports; recorded in `verification/space/loop.json`) |
| axis recovered from | `…/jdewitt__loop-fixture-ft/model-Q4_K_M.gguf`, top singular vector of `twin − base` on `blk.0.attn_output.weight` |
| probe tensor | `blk.0.attn_output.weight`, `[256, 256]` |
| rank / dim | 1 / 256 |
| targets | 4 (`blk.{0,1}.{attn_output,ffn_down}.weight`) |
| GGUF adapter | 12 000 B, 8 tensors, `adapter.lora.alpha=1.0`, `general.alignment=32` |
| safetensors adapter | 11 872 B, 8 tensors, `r=1`, `lora_alpha=1.0` |
| direct preview `‖Δ‖_F` | 25.108219147 |
| GGUF adapter `‖Δ‖_F` | 25.108219147 |
| safetensors adapter `‖Δ‖_F` | 25.108219147 |
| rel. error, GGUF vs direct | **0.0** (tolerance 1e-5) |
| rel. error, safetensors vs direct | **0.0** |
| rel. error, GGUF vs safetensors | **0.0** |
| `--check` implied Δ | 25.108219 (abs. error 1.5e-07 vs direct) |

The padding moves container bytes only, never payload: the GGUF adapter grew 11 968 → 12 000 B
when `general.alignment` joined the header and the data base shifted. No committed artifact is
written by `write_gguf` (the loop fixtures come from their own generators in
`verification/space/fixtures/`), so no published fixture hash changes.

The deltas are read back **through each container's own path**: the GGUF factors
through gguf-py's reader and the loader's reversed-`ne` convention, the safetensors
factors through the numpy header reader — not from the arrays the exporter still held.

f16 storage, same axis (separate run): `‖Δ‖_F` 25.108084 vs direct 25.108219, relative
error 5.4e-06 — inside 1e-5, and the cost is the f16 grid, not the algebra.

Rank-k, same fixture (rank 2 from the `attn_output` and `ffn_down` recovered rows,
orthonormalized by QR): report says `rank=2, alpha=2, alpha/rank=1.0`; stored
`lora_a ne=[256,2]`, `lora_b ne=[2,256]`; delta relative error 3.2e-09.

`--check` is falsified in `tests/test_lora.py`: an adapter with `lora_a` rank 2 and
`lora_b` rank 3 is reported (`lora_a ne=… expected (256,rank)`), an adapter naming a
tensor the base does not carry is reported, and the CLI exits 1 for both. A tampered
`adapter.lora.alpha` moves the reported scale (1.0 → 4.0), so the number a reader sees
is the number the container states.

## Live `--lora` gate (llama.cpp b12119 `0.9.0-dev`/`6f1e65437`, L40S, 2026-11-30)

The container claim was run through a real loader instead of only gguf-py. Base for the
gate is a servable model, since the committed loop fixture is a synthetic container
(`general.architecture=loopfixture`, 6 Q4_K tensors, no tokenizer) that llama.cpp refuses
outright: `llama_model_load: error loading model: unknown model architecture: 'loopfixture'`.
Base: `ggml-org/models` → `tinyllamas/stories260K.gguf` (sha256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` (not in the clone;
arch `llama`, 5 layers, n_embd 64, all F32 — so the merged arm is a *lossless* re-encode and adapter-vs-arm
diffs are pure float/load-order). Axis: top left singular vector of `blk.0.attn_output.weight`
(unit, width 64), targets `blk.{0..4}.{attn_output,ffn_down}.weight`, strengths 1/4/8. The
merged arm is produced by `ggufio.edit_tensors(..., projections={t: (axis, 'output')})` — the
same `W − s·dᵀ(d·W)` the adapter factorises — on the box, from the same base bytes.

**First run: refused, and that is what the gate is for.** The writer laid tensor blobs back
to back, so with rank-1 F32 factors the offsets were only 16-aligned:

```
E gguf_init_from_reader: tensor 'blk.0.ffn_down.weight.lora_b' has offset 1200, expected 1216
E gguf_init_from_reader: failed to read tensor data
E llama_adapter_lora_init_from_file_ptr: failed to apply lora adapter: failed to load lora adapter from file
```

gguf-py read the same file byte-perfectly and `--check` was clean: nothing on the CPU side
could see it. `write_gguf` now pads every blob to `general.alignment` and writes that KV.

**After the fix, same box, same binary, same verbosity (`-lv 5`)** — the adapter loads, and
the pre-fix file is still refused beside it:

```
I llama_adapter_lora_init: loading lora adapter from '…/inputs/adapter_tiny_s1.gguf' ...
D llama_adapter_lora_init_impl: lora for 'blk.0.attn_output.weight' -> 'CPU_Mapped'   (… all 10 targets)
I llama_adapter_lora_init_impl: CPU_Mapped LoRA buffer size =     0.01 MiB
I llama_adapter_lora_init_impl: loaded 20 tensors from lora file
```

`GET /lora-adapters` on that server: `[{"id":0,"path":"…/adapter_tiny_s1.gguf","scale":1.0}]`;
on the base server `[]`; no error line in any log. (At the default verbosity b12119 prints
no line for a *successful* load — only the failure path logs — so the explicit lines need
`-lv 5`; the endpoint is the low-verbosity evidence.)

Prompt `Once upon a time, there was a little girl named Lily who`, greedy (`temperature 0`,
`top_k 1`, `seed 42`), 48 new tokens, two prompts:

| arm | continuation (first 120 chars) |
|---|---|
| base | ` loved to play with her toys. One day, she went to the park with her mommy. They saw a big box with a big box.` |
| `--lora` s1 | ` loved to play in the park. One day, she went to the park to play. She saw a big b b b b b b b b b b b b b b` |
| merged arm s1 | identical to the `--lora` row, character for character |
| `--lora` / arm s4 | ` for a a a a a a a a a a a a a a a a a a a a a a a a wententen to the guniientfccventfcvventfc` |
| `--lora` / arm s8 | ` arrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr` |

Per-position agreement over the top-8 pre-sampling distributions (48 positions × 2 prompts,
CPU and `-ngl 99` CUDA legs):

| pair | mean total-variation | top-1 agreement | greedy text |
|---|---|---|---|
| adapter ↔ merged arm, s1 | 0.000079 – 0.000100 | 1.00 | identical (8/8 pairs) |
| adapter ↔ merged arm, s4 | 0.000019 – 0.000481 | 1.00 | identical |
| base ↔ adapter, s1 | 0.528 – 0.762 | 0.15 – 0.38 | diverges at char 15/23 |
| base ↔ adapter, s4/s8 | 0.887 – 0.932 | 0.00 – 0.04 | diverges at char 1/5 |

The residual ~1e-4 TV between the adapter and the arm is float order (the runtime adds the
delta to dequantised weights; the arm carries the sum in the file); top-1 never moves, so
the served adapter *is* the merged edit at every strength tested, on CPU and on CUDA.

## What this does NOT claim

* **One 260K-parameter model, two prompts, greedy.** The gate proves the container loads, the
  runtime applies it at `alpha/rank = 1.0`, and the served output equals the merged edit on
  this artifact. It is not a behaviour certification on any real model, and it does not make
  an adapter curve a substitute for a merged file on tensors the graph transforms
  (METHODOLOGY R8) — `adapter-card` still refuses that.
* **The adapter curve is not the merged bytes.** This export proves the adapter's
  *arithmetic* equals the merged edit's arithmetic at scale 1.0. It says nothing about
  a served delta on tensors the runtime graph transforms (METHODOLOGY R8); shipping
  any behaviour number from an adapter curve is still refused by `adapter-card`.
* **No fit, no training.** The axis comes from `--axis` (a `.npy`) or from a merged
  twin (`--axis-from-twin`). A shared axis recovered across several tensors is a
  **fit**: the report lists `cos_with_shared_axis` per tensor so the reader can see
  how much of each tensor's own axis the shared row explains.
* **No bfloat16**, no dtype conversion of a base, no non-writeback target: `attn_q`
  is not a residual write and is never exported. Discovery is by name at the
  artifact's own hidden width (`ggufgeom`), so a `q_proj` that shares the width cannot
  be picked up by accident.
* **The live gate is one artifact, not a certificate.** llama.cpp b12119 loaded the adapter
  (`loaded 20 tensors from lora file`, `GET /lora-adapters` → scale 1.0), served it, and its
  greedy output matched the merged arm byte for byte on `stories260K` (48 tokens × 2 prompts ×
  strengths 1/4/8, CPU and CUDA). That is a container-and-application proof on a 260K model;
  it says nothing about a 4B artifact's behaviour, and `adapter-card` still refuses to turn a
  served curve into a behaviour claim.

## Reproduce

    python scripts/lora_roundtrip.py --out /tmp/lora-proof
    python -m pytest tests/test_lora.py tests/test_alignment.py -q   # container + the 32-byte grid
    python -m jdewitt export-lora --gguf BASE.gguf --out a.gguf --axis ax.npy --format gguf
    python -m jdewitt export-lora --gguf BASE.gguf --out unused --check a.gguf
