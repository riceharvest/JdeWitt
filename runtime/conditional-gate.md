# In-graph conditional gate for llama.cpp — design note, NOT APPLIED

Status: **not implemented, not compiled, not tested.** No patch is shipped against any
llama.cpp commit. Nothing in this repository should be read as claiming the behaviour
described below exists.

The shipped runtime path is the adapter router in `jdewitt/runtime_gate.py`, labelled
`runtime-only` because the gate lives in the router rather than in the artifact. This note
exists so the difference is legible and so a future patch has a specification to fail
against.

## Why a patch is the only in-graph form

`docs/GATED.md` §2 shows an affine weight edit cannot produce the exact step indicator
`1[s(h) > theta]`. A branch is therefore the only way to get *byte identity on unfired
prompts*: the unfired path must not execute the edit at all. `jdewitt/conditional.py` is
the weight-only compromise — the neuron carries `phi(s) = silu(s) * s`, small and decaying
on the off side but not zero, and its base contribution is gone.

Exactly where the branch would go, for `LLM_FFN_PAR` + `LLM_FFN_SILU` (what qwen2/qwen3
build), in `build_ffn` (`src/llama-graph.cpp`):

```
gate = build_lora_mm(model.layers[il].ffn_gate, cur);       // [n_tok, n_ff]
gate = ggml_silu(ctx0, gate);
gate = ggml_mul(ctx0, gate, up);                            // per-neuron product
cur  = build_lora_mm(model.layers[il].ffn_down, gate);
```

The gate would read the layer's *input* `cur` before the first projection, compute
`s = dot(D, cur) - theta * dot(c, cur)`, and scale neuron `j`'s row of the product by a
mask. That requires `D`, `c`, `theta` and `j` at graph-build time.

## What the patch would have to carry

| item | where | why |
|---|---|---|
| `jdewitt.conditional.layer` | GGUF KV, `uint32` | which block |
| `jdewitt.conditional.neuron` | GGUF KV, `uint32` | which row of `ffn_gate`/`ffn_up` |
| `jdewitt.conditional.theta` | GGUF KV, `float32` | the folded threshold |
| `jdewitt.conditional.detector` | GGUF KV, `float32[hidden]` | `D`, residual-wide |
| `jdewitt.conditional.constant` | GGUF KV, `float32[hidden]` | `c`, residual-wide |
| nothing | tensors | the diode already lives in the weights |

A `general.architecture` loader that does not know these keys must ignore them and load
the file as the ordinary edited artifact it already is — which is exactly what happens
today, and is why the current export is safe to ship before the patch exists.

## What it would have to prove before shipping

1. **Gate-off bit identity.** The unfired path must produce token-for-token the same
   output as the unedited file, on the same binary, at the same seed and batch size.
2. **Batching and KV-cache separation.** A fired sequence must not leak a fired state into
   another sequence sharing a batch or a prompt cache. This is the failure mode that makes
   a per-sequence flag unsafe in a server.
3. **Quantized kernels.** `dot(D, cur)` on a quantized activation path: which type, which
   accumulation, and whether the score is stable enough for a hard comparison at `theta`.
   A threshold on a rescaling kernel is a threshold on the kernel, not on the model.
4. **Cost.** One extra `hidden`-wide dot per layer per token, measured, not estimated.
5. **Load-time refusal** for a spec whose layer/neuron does not exist in the file, rather
   than a silent no-op gate.

Every one of those is a measurement on a pinned build with a device and a ledger. This
worktree has no GPU allocation, no pinned llama.cpp source and no compilers in scope, so a
patch here would be text asserting behaviour nobody ran — the fabricated positive the
project rejects outright.

## The fallback that ships

`jdewitt/runtime_gate.py` — `RuntimeGateRouter`, a two-endpoint adapter:

- gate off → base endpoint, response bytes forwarded undecoded, so identity is structural;
- gate on → edited endpoint;
- no detector signal → base (fail closed).

Its limits are in `adapter_recipe()` and repeated in `RUNTIME-CONDITIONAL.md`: routing is
per request rather than per token, a probe costs a second forward pass, and a deployment
that copies the GGUF and drops the router has no gate at all. `verify_gate_off_identity()`
is what a user runs to check the first property on their own endpoints.
