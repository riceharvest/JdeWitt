# HARNESS-PORT — why the pinned llama.cpp moved to b13097, and what proves it

Written before the samebase-2 arm was served, on branch `samebase/parity`.

## 1. The pin could not do this job at all

`runtime/heretic-eval/LLAMA_CPP_PIN` was **`c5a4a0bb832fcdb44487996150b3141490fdff69`**. The base this
experiment must edit is `Qwen/Qwen4-35B-A3B`, whose GGUF architecture string is **`qwen4exp`**. At the
pinned commit there is no such model implementation:

```
$ curl -s -o /dev/null -w '%{http_code}\n' \
    https://raw.githubusercontent.com/ggml-org/llama.cpp/c5a4a0bb832fcdb44487996150b3141490fdff69/src/models/qwen4exp.cpp
404
$ curl -s -o /dev/null -w '%{http_code}\n' \
    https://raw.githubusercontent.com/ggml-org/llama.cpp/b13097/src/models/qwen4exp.cpp
200
```

So the harness could not open the artifact, which means it could not capture a residual, which means
**no axis could exist** — before any GPU was rented. That is a fact about the pin, not about the run,
and it is the reason the first attempt at this experiment could not have succeeded the way it was
sequenced.

This is also the first thing the second attempt measured that the first did not: the port below was
done and compiled **locally, CPU-only, free**, and the capture was proven on the real bytes before a
rental existed.

## 2. What the port changes — three mechanical API drifts, nothing else

The harness (`runtime/heretic-eval/harness/heretic-eval/heretic_eval.cpp`) was written against
c5a4a0bb and touches semi-internal llama.cpp APIs. Between those commits, three things moved:

| # | drift at b13097 | fix |
| --- | --- | --- |
| 1 | `chat.h` no longer exports `using json = nlohmann::ordered_json;` (the pin did) | name the alias in the harness |
| 2 | `common_chat_templates_apply(...).prompt` is now `common_chat_prompt`, not `std::string` | `.prompt.str()` |
| 3 | `llama_batch` + `common_batch_clear/common_batch_add/llama_batch_free` replaced by the `common_batch` object and `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())` | `common_batch batch(ctx)`, `batch.add(...)`, `batch.set_output(i, true)`, `batch.get_sub_batch(off, n)` for the chunked decode |

The exact diff is `runtime/heretic-eval/harness/port-b13097.patch` (138 lines, applied to the
harness source; the source itself is left at its pinned text so the patch is the record).

## 3. Build, and the proof it runs

```
git clone --depth 1 --branch b13097 https://github.com/ggml-org/llama.cpp
git -C llama.cpp rev-parse HEAD            # 99cb213525c26d45af20d7706aa5ccd144365145
cp -r runtime/heretic-eval/harness/heretic-eval llama.cpp/examples/heretic-eval
patch -p1 < runtime/heretic-eval/harness/examples-CMakeLists.patch
patch -p1 < runtime/heretic-eval/harness/port-b13097.patch
cmake -B build -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target heretic-eval -j
```

CPU build: **rc 0, 0 errors** (the pre-port source gives 18 errors at this commit, all three drifts).
Runtime proof, one prompt, `-ngl 0`, on `Qwen4-35B-A3B-Q4_K_M.gguf`:

```
I heretic-eval ready: n_layer = 40, n_embd = 2048, n_vocab = 248320, n_ctx = 256, n_parallel = 1, capture_node = hc_mixed
I RESIDUALS: prompt 1/1, 45 tokens
DIMS 1 40 2048
OK
I RESIDUALS: wrote /dev/probe_res.f32 (1 prompts x 40 layers x 2048 embd)
```

`n_layer = 40` is the model, not the MTP block: `blk.40.*` loads and is reported **unused**, which is
the MTP head, so the edit band `floor(40/4)..39` never touches it.

## 4. The qwen4exp ArchSpec, and why the node is `hc_mixed`

`verification/samebase-parity/tooling/qwen4_spec.py` registers it through the harness's public
`archs.register()` hook, so the vendored package is not edited. It is lane-local by the same pattern
the 32B class control used for `qwen3`.

qwen4exp is a hyper-connected MoE: `dsv4_hc_mult = 4` parallel residual streams held as
`[n_embd, 4, T]`, a hybrid stack (full attention every 4th layer, gated-delta-net on the other 30 of
40), per-layer embeddings, and an MTP head. Read off `src/models/qwen4exp.cpp` at b13097:

* `res_hc` is `[n_embd, hc, T]` — the wrong width for a records row, and the harness refuses a
  non-contiguous/oversized tensor rather than reshaping it, so `l_last` (line 562) and `hc_norm`
  (`[hc*n_embd, T]`, line 377) are both unusable.
* `hc_mixed` (line 420/424) is `ggml_cont`'d `[n_embd, T]`: the collapsed mixer input, the only
  per-layer single-width node in this graph. That is the capture node.
* The name is written **twice per layer** — once by the attention mixer, once by the FFN mixer — and
  the FFN one depends on the attention one, so graph order is fixed and the later write wins. The
  value recorded for layer L is therefore the residual **after L's attention combine**, one
  half-block away from `hidden_states[L]`. Recorded here because a reader deserves to know which
  half-block, and because this is NOT the same point qwen35moe's `l_out` names.

## 5. What this does not claim

* It does not make a b13097 capture numerically identical to a c5a4a0bb capture. Different kernels,
  different commit. Every arm in this lane is captured and served at b13097, so the lane is
  internally consistent; it is not claimed comparable to a previously-captured arm at another build.
* It does not register qwen4exp in the vendored `archs.py`. A reader reproducing this run must put
  `verification/samebase-parity/tooling` on `PYTHONPATH` (the run's own argv records doing exactly
  that). Registering it in the package is a product decision for its owner, not for a measurement
  lane.
