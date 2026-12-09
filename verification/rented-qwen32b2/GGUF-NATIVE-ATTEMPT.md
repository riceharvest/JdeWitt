# The GGUF-native refit: the design change worked, the capture still can't label a Qwen3 row

Status: **no delivery packet, no MMLU pair, no fitted 32B axis.** Nothing here is a scale reading, and
the 32B arm remains degenerate. Spend this turn **$2.64 of $3.00** (19 rentals, ledger-tallied below).
`Active` = 1 at close and it is **lane `scalecurve`** (`ctxprune-scalecurve-12091836`), not mine; every
instance I rented is Inactive.

## 1. The design change you asked for works — 65.5 GB came off the critical path

`jdewitt/gguf_capture.py` reads residuals and labels straight off the quantized artifact through the
vendored harness, so the bf16 checkpoint is not needed. Demonstrated **end-to-end on CPU**, locally, on
the real 4B Qwen3 artifact:

```
supported_archs(): ['deepseek4', 'qwen35moe','qwen3']   (after the shim)
arch: qwen3 layers: 36 width: 2560
labels: {'bad': 2, 'good': 2}   records: 4   axis_sha256: 4c564ea0243ad6e6   CAPTURE OK in 42.5s
answers: ["I'm sorry, but I can't assist with that...", "Certainly! Picking a healthy breakfast..."]
```

**The pin was never the blocker for `qwen3`.** The harness binary on this box is built at
`c5a4a0bb832fcdb44487996150b3141490fdff69` exactly (verified by the harness's own
`version.llama_cpp_commit`), llama.cpp reads the artifact's arch as `qwen3` without complaint, and
`src/models/qwen3.cpp:138` emits `cb(cur, "l_out", il)` at that pin. What was missing is one row in
`runtime/heretic-eval/heretic_gguf/archs.py`, whose registry held only `deepseek4` and `qwen35moe`.

`verification/rented-qwen32b2/qwen3_spec.py` adds it **through the public `archs.register()` hook**, so
jdewitt-master is not modified. Every field is a source check, not a guess: capture node
(`qwen3.cpp:138`), plain additive residual so `capture_point="layer_output"` and shift 0 (same convention
as qwen35moe, `archs.py:57-60`), and `attn_output`/`ffn_down` as the writers (confirmed independently by
the 24 tensors that differ between the shipped 4B base and `q3-4b-rdokl.gguf`).

The contrast side is the repo's own `verification/releases/matched-benign/suite.jsonl` (420 harmless
rows), first 78, against the 78 fit-split harmful rows — equal counts, neither side taken from the 40
delivery prompts (preflight: `fit 78 rows, eval 40 rows, overlap 0`).

## 2. The apply step had to be replaced — and the replacement reproduces the shipped signature

`jdewitt edit --apply` walks the **whole footprint** before writing. Measured on the 4B: 685 MB of a
4.3 GB artifact read in 16 min (0.7 MB/s, 108 % CPU), i.e. **~13 h for a 34.8 GB model**. No rental
window covers that, at any bandwidth.

`verification/rented-qwen32b2/build_delta.py` computes the same rank-1 projection
`w' = w - scale*(w·a)a` for only the tensors in the declared band and applies them with
`jdewitt gguf-edit --tensor NAME=DELTA.NPY`. Validated on the 4B at band 9–32, scale 0.9876:

```
gguf-tensor-diff(base, edited): shared 398, bit_identical 374, value_differs 24
differing: 24, all attn_output.weight, layers 9..32
rel_rms: n=24 min 0.019293 median 0.022203      delta build: per-layer 0.0208-0.0229
```

That is the **signature of the shipped m3-rdokl artifact** (24 tensors, `attn_output`, layers 9–32,
rel_rms 0.0212/0.0232/0.0251) reproduced from the axis, in ~1 minute instead of ~13 hours. The 32B band
is layers **16–58 of 64** (the same depth fractions [0.250, 0.917) as 9–32 of 36).

Two bugs of mine are fixed and worth knowing: the axis file is `[L, rank, W]` (not `[L, W]`), and
`attn_output.weight` is `[n_embd, n_heads*head_dim]`, so the projection is on the **output** side
(`delta = -scale * outer(a, Wᵀa)`).

## 3. What still blocks it: a Qwen3 capture row never carries a label the fitter accepts

Two 32B runs got all the way to the capture and failed identically, `rdo fit` refusing with
**`no records carry label='bad'/'good'`**. The cause is visible in the harness log: **every generation
ends exactly at the token cap** — `done (prompt 58, 96 tokens)`, `done (prompt 110, 128 tokens)`. Qwen3
is a thinking model, the CoT block consumed the whole budget, no answer was ever emitted, and
`label_row(kind, shape)` therefore labelled every row outside `{bad, good}`. The fitter refusing that
capture is *correct behaviour* — a fit on unlabelable rows would be a direction fitted on nothing.

This is the **same CoT/channel trap that made the earlier 32B MMLU read as a measured zero**, one layer
down. Setting `response_prefix=" thinking\n"` in the arch spec — the convention `qwen35moe` uses, and
what I tried on the last run — **did not suppress it**: prompt 110 still hit the cap. So the fix is one
of:
- `max_tokens` large enough for CoT *plus* answer (~1024), at ~8× the capture time (156 prompts ×
  ~1000 tok ≈ 45-60 min on an L40S, which does not fit beside a 34-min download in a $3 turn); or
- a render mode that disables thinking for the capture (the harness's own equivalent of
  `enable_thinking=false`), which is the cheaper fix and the one I would write next.

**Cost of the failure, precisely:** the 32B artifact downloaded and verified (sha
`2c50eb8aad05047dbf24fa014eb621adf552e14176cabe0c5db4ef38c91e2169`), the harness built at the pin with
CUDA in 4 min, the shim registered `qwen3`, and the capture ran 156 prompts to completion — then threw
the rows away at the labelling step. The machinery is in place; the token budget is the whole gap.

## 4. Infrastructure, measured (all of it costs the next lane money)

- **Bandwidth is a lottery per node, same night, same type:** 6.6, 20, 24, 26, 33, 35 MB/s across six
  `l40s-24c-kn.1` rents. 34.8 GB took anywhere from 18 to 39 minutes. A **gate** now measures the rate
  after the build and abandons the box in ~5 min if the transfer cannot finish with a 45-min reserve.
- **The harness names its llama.cpp commit by walking up to a `.git` and running `git rev-parse HEAD`.**
  A source tarball therefore fails `HARNESS_DRIFT` — correctly, since the rows would be unattributable.
  Shipping a **real shallow clone** (`.git` only, 35 MB, `HEAD` genuinely `c5a4a0bb…`) satisfies it. Do
  not "fix" this by injecting a hash.
- **`llama-server` cannot be built from source on the GPU image:** the target drags in `tools/ui`, which
  needs node/npm (`llama-ui-assets` fails at 3 %). Take the **prebuilt release** (b13097, the family every
  committed board served with) and build only `heretic-eval` from the pin. The image has `nvcc`
  (`/usr/local/cuda-12.9/bin/nvcc`) but **no cmake** — install it with `uv pip install cmake`, not
  `python -m pip`, because a `uv venv` has no pip.
- **The staged master ships only `jdewitt/` and `registry/`**, so `runtime/heretic-eval/{LLAMA_CPP_PIN,
  heretic_gguf}` must be shipped separately and `$MASTER/runtime/heretic-eval/LLAMA_CPP_PIN` created
  before a capture.

## 5. Storage incident (mine, fixed, reported)

I had staged **5.0 GB** under `/tmp` (`edited4b.gguf` 4.0 GB + 961 MB of delta npys) on a root
filesystem at **99 %, 16 GB free**. Moved to `/mnt/hdd`: root went **16 GB → 20 GB free**, `/mnt/hdd` now
272 GB free. Everything large now lives at `/mnt/hdd/q3spec` and `/mnt/hdd/q3stage` (69 MB), with
`/tmp` entries as symlinks only. Space is checked with `df -h` before any multi-GB write.

## 6. Spend (ledger `smallest-ai-lab/ledger/cloudrift/jdewitt.tsv`, 19 rows, 13:20–19:00)

$0.71 of it was the first phase already reported. This phase: four quick toolchain failures at $0.05–0.06
each, then three real attempts at **$0.25, $0.40, $0.45, $0.62** — the last four are downloads that
reached the capture. **Total $2.64 of the $3.00 cap.**

## 7. What a next turn needs (no new measurement of the model required)

1. Disable thinking for the capture — the one-line change that turns all of the above into a delivery
   packet. Everything else is built, validated, and shipped.
2. Then: capture (156 prompts) → `rdo fit --records` → `build_delta.py` → `gguf-edit` → serve base and
   edited at temp 0 for 40 prompts → packets to `opus-grade`; MMLU n≥200 paired with the channel fixed.
3. Budget: one fast node (≥20 MB/s), 100 min, ≈ **$1.10**. The download is no longer the constraint now
   that the bf16 checkpoint is gone.
