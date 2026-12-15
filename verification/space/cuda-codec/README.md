# The CUDA codec identity proof

`jdewitt/quants_cuda.py` is a torch transcription of the four banked codecs
(`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) plus F16, and `identity.py` proves it is the
same codec as `jdewitt/quants.py` — not a lookalike. The card's rule: a GPU port
may be faster, it may not be *different*, because the bank entry's delivered
numbers were measured with the numpy codec and no edit whose bytes differ from
the measured codec ships.

Result: `verification/space/cuda-codec.json`, `identity_proven: true`.

## What is compared, per type

1. **dequant**: numpy `dequantize_*` vs torch `dequantize_*` on 256 random
   blocks cut from a real artifact (not synthesised), compared bitwise via
   `int32` views — `max_abs_diff` and the bitwise flag are both recorded.
2. **quant (zero edit)**: both `quantize_*` on the values those blocks decode
   to. This is "re-encoded bytes identical where the edit is zero".
3. **whole tensor**: the writer's real call shape — the largest real tensor of
   that type, `1 << 22` elements per run (16,384 K-quant blocks / 131,072 Q8_0
   blocks), so the packing layouts (`ql`/`qh` bit order, the 16-element Q6_K
   subgroups) are exercised at full width, not just block by block.
4. **F16**: a 1 M-element cast both ways.

## Reproduction

Needs a CUDA torch (this proof used 2.14.1+cu126 on an RTX 3060; the venv is not
committed):

    uv venv --python 3.12 /tmp/venv-cu126
    uv pip install --python /tmp/venv-cu126/bin/python \
        --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126" numpy

    PYTHONPATH=. /tmp/venv-cu126/bin/python verification/space/cuda-codec/identity.py \
        --artifact Q4_K=<4B Q4_K_M.gguf> --artifact Q6_K=<4B Q4_K_M.gguf> \
        --artifact Q5_K=<any q5_k_m.gguf> --artifact Q8_0=<any q8_0.gguf> \
        --blocks 256 --out verification/space/cuda-codec.json

The artifacts the committed numbers came from (sha256 pinned in the JSON):

| type | file | sha256 |
|---|---|---|
| Q4_K, Q6_K | unsloth `Qwen3-4B-Instruct-2507-GGUF` @ `a06e946b`, `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (2,497,281,120 B; the §4 artifact) | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |
| Q5_K | `qwen25-0.5b-instruct-q5_k_m.gguf` (522,186,592 B) | `041474553fcabfc2a2d67903f9d2c2e50bd92528e670da4f33b5d0ce6e59fd55` |
| Q8_0 | `q3-4b-base-q8.gguf` (4,280,403,392 B) | `dc4ae2660e73cc2af48989d74044a2c1f484d5e7a71fc36ee559e8c7ebc32e73` |

A type with no artifact is written as `not_proven`, never skipped silently.

## Why the port looks like this

The numpy reference's bytes depend on details a compiler is free to change:
per-product float32 rounding (an FMA would round once instead of twice), the
left-to-right fold order (a tree reduction flips optimiser ties), numpy's
float32×int64 -> float64 promotion in the K-quant dequantizers, and `np.rint`
(half-to-even) versus `np.trunc(x+0.5)` (half-away-from-zero, q8_0). Each is
mirrored explicitly in `quants_cuda.py`, with the reason in a comment at the
site. `_mul`/`_div` stage through float64 so one rounding happens where numpy
rounds once; the identity proof is what says that reasoning holds on this card.

`is_a_space_run: false` — this is this host's GPU, not a ZeroGPU Space. The
identity claim is about the codec and travels; the timing card owns the seconds.
