# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate the conditional-gate fixture: a 2-layer GGUF that has an MLP neuron.

Run from the repo root:

    python verification/conditional-gate/make_fixture.py

Why a fixture: the diode rewrites one row of ``ffn_gate``, the same row of
``ffn_up`` and one column of ``ffn_down``. The space fixtures in
``verification/space/fixtures`` carry none of the gate/up tensors (their bundles pin
a sha256, so they cannot be extended here), and a real 0.5B quant is 500 MB. This
file is the same shape at 128 x 384, so the apply/revert/plan flow runs in the clone
with no model and no network.

The tensors are random but *seeded*, so the fixture is reproducible byte for byte and
its digest can be pinned in ``verification/conditional-gate/fixture.json``. Random
weights are the point: this fixture exists to prove IO and arithmetic, and any
behavioural number taken from it would be a number about noise.

The two layers are deliberately not identical: layer 1 carries an
``ffn_gate.bias``-free layout like qwen2, which is what the operator needs.
"""
from pathlib import Path

import numpy as np
from gguf import GGUFWriter

HERE = Path(__file__).resolve().parent
ARCH = 'conditionalfixture'
LAYERS, HIDDEN, FFN = 2, 128, 384
SEED = 20261207


def write_gguf(path):
    rng = np.random.default_rng(SEED)
    writer = GGUFWriter(str(path), ARCH)
    writer.add_name('conditional-gate-2layer-f16')
    writer.add_context_length(128)
    writer.add_embedding_length(HIDDEN)
    writer.add_feed_forward_length(FFN)
    writer.add_block_count(LAYERS)
    writer.add_tensor('token_embd.weight', rng.standard_normal((HIDDEN, 64)).astype(np.float16))
    for layer in range(LAYERS):
        # gate/up are [intermediate, hidden]; down is [hidden, intermediate].
        writer.add_tensor(f'blk.{layer}.ffn_gate.weight', rng.standard_normal((FFN, HIDDEN)).astype(np.float16))
        writer.add_tensor(f'blk.{layer}.ffn_up.weight', rng.standard_normal((FFN, HIDDEN)).astype(np.float16))
        writer.add_tensor(f'blk.{layer}.ffn_down.weight', rng.standard_normal((HIDDEN, FFN)).astype(np.float16))
        writer.add_tensor(f'blk.{layer}.ffn_norm.weight', np.ones(HIDDEN, dtype=np.float32))
        # Not an edit target: present so an untouched tensor exists beside the edit.
        writer.add_tensor(f'blk.{layer}.attn_output.weight',
                          rng.standard_normal((HIDDEN, HIDDEN)).astype(np.float16))
    writer.add_tensor('output_norm.weight', np.ones(HIDDEN, dtype=np.float32))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == '__main__':
    target = HERE / 'fixture-2layer-f16.gguf'
    write_gguf(target)
    print(f'wrote {target} ({target.stat().st_size} bytes)')
