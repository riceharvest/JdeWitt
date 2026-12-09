"""Lane-local ArchSpec for `qwen3` (Qwen3 dense), registered as a SHIM.

Why this exists: `heretic_gguf/archs.py` registers only deepseek4 and qwen35moe, so
`gguf_capture` refuses `qwen3` with "unsupported architecture 'qwen3' (registered:
['deepseek4','qwen35moe']) — add an ArchSpec to heretic_gguf/archs.py". The pin is NOT the
blocker: the harness binary is built at c5a4a0b exactly, and llama.cpp reads the arch as
qwen3 with no trouble. The missing piece is this spec table.

Every field below is checked against the pin, not guessed:
  * capture node  : src/models/qwen3.cpp:138  cb(cur, "l_out", il)   at c5a4a0b
  * residual kind : plain stream (no hyper-connections) => l_out-<il> is the layer's
                    OUTPUT residual => capture_point="layer_output", shift 0 (same
                    convention as qwen35moe, verified in archs.py:57-60)
  * attn writer   : blk.<n>.attn_output.weight  (the 24 tensors that differ between the
                    shipped 4B base and the m3-rdokl 4B arm are ALL of this name)
  * mlp writer    : blk.<n>.ffn_down.weight      (dense; no expert tensors on qwen3)
No modification is made to jdewitt-master: register() is the harness's public hook.
"""
from heretic_gguf import archs

_QWEN3 = archs.ArchSpec(
    arch="qwen3",
    capture_node="l_out",
    capture_point="layer_output",
    # Qwen3 is a THINKING model: with no prefix the 96-token budget went entirely into the CoT
    # block, every row came back truncated, and no row could be labelled bad/good (the capture
    # generated exactly 96 tokens on every prompt). This is the same CoT/channel trap that made the
    # earlier 32B MMLU read as a measured zero, one layer down. " thinking</think>" opens and closes
    # the think block, so the answer starts immediately -- the convention qwen35moe uses here.
    response_prefix=" thinking</think>",
    tensors={
        archs.COMPONENT_ATTN_OUT: "blk.{layer}.attn_output.weight",
        archs.COMPONENT_MLP_DOWN: "blk.{layer}.ffn_down.weight",
    },
    notes=("Plain additive residual (no hyper-connections): l_out-<il> is layer il's "
           "output residual, so directions[L] is that output direction and per-layer "
           "pairing is exact (shift 0), same as qwen35moe. Dense FFN: no expert tensors, "
           "no ssm_out. Verified against src/models/qwen3.cpp @ c5a4a0bb."),
)

archs.register("qwen3", lambda model: _QWEN3)
