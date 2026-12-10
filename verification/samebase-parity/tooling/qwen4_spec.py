"""qwen4exp ArchSpec for the vendored heretic-eval harness — LANE-LOCAL shim.

The repo ships `deepseek4` and `qwen35moe` only. `qwen4exp` (Qwen4-35B-A3B) is a
hyper-connected MoE: `dsv4_hc_mult` parallel residual streams [n_embd, hc, T] in place of
layer norms, a hybrid stack (full attention every 4th layer, gated-delta-net on the rest),
per-layer embeddings, and an MTP head block (blk.<n_layer>).

Every claim below was read off llama.cpp b13097 `src/models/qwen4exp.cpp`, the source this
binary is built from:

* capture node. The per-layer residual is held as `res_hc` [n_embd, hc, T] and the only
  per-layer node that is a SINGLE-width [n_embd, T] contiguous vector is the collapsed
  mixer input produced inside build_hc_mix():
      xn    = rms_norm(res_hc) * hc gamma ; reshape [hc*n_embd, T] ; cb(xn, "hc_norm", il)
      mixed = mean over the hc streams of (xn * sigmoid(gate))  [n_embd, T]
      cb(mixed, "hc_mixed", il)
  so `hc_mixed-<il>` is a block INPUT (the mixer's input, pre-matmul), width n_embd.
  `l_last-<il>` is [n_embd, hc, T] and `hc_norm-<il>` is [hc*n_embd, T]: both are the wrong
  width for the records contract and would be refused, not silently reshaped.

* the same name is used TWICE per layer (once by the attention mixer, once by the FFN
  mixer, qwen4exp.cpp:420,424 order). `capture_cb_eval` matches on the runtime name, so both
  fire and the later one wins: the value recorded for layer il is the FFN mixer's input,
  i.e. the residual AFTER layer il's attention combine. This is deterministic (the FFN
  combine depends on the attention combine, so graph order is fixed), and it is recorded
  here because it is one half-attention-block away from `hidden_states[il]`.

* tensors. Layer il is full-attention iff (il+1) % 4 == 0 (10 of 40 layers carry
  attn_q/k/v/output; the other 30 carry attn_qkv_gate + ssm_out), which is the same
  hybrid shape qwen35moe declares. attn_output and ssm_out are both the projection whose
  output lands in residual space, so both are COMPONENT_ATTN_OUT — the mapping qwen35moe
  already documents for this stack shape.
"""
from heretic_gguf.archs import (
    COMPONENT_ATTN_OUT,
    COMPONENT_MLP_DOWN,
    COMPONENT_MLP_DOWN_SHARED,
    ArchSpec,
    register,
)

FULL_ATTENTION_INTERVAL = 4  # qwen4exp.cpp: (il+1) % 4 == 0 is a full-attention layer


def _attn_out(layer: int) -> str:
    if (layer + 1) % FULL_ATTENTION_INTERVAL == 0:
        return "blk.{layer}.attn_output.weight"
    return "blk.{layer}.ssm_out.weight"


_QWEN4EXP = ArchSpec(
    arch="qwen4exp",
    capture_node="hc_mixed",
    capture_point="block_input",
    tensors={
        COMPONENT_ATTN_OUT: _attn_out,
        COMPONENT_MLP_DOWN: "blk.{layer}.ffn_down_exps.weight",
        COMPONENT_MLP_DOWN_SHARED: "blk.{layer}.ffn_down_shexp.weight",
    },
    notes=("hyper-connections: hc parallel residual streams, collapsed by a sigmoid-gated mean. "
           "capture is the mixer input (hc_mixed-<il>), width n_embd, last-wins = the FFN "
           "mixer's input (post-attention residual); no node holds a single-width whole-block "
           "output, so this is not hidden_states[il] and per-layer scope is self-consistent "
           "per layer rather than Heretic-exact."),
)

register("qwen4exp", lambda model: _QWEN4EXP)
