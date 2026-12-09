# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate the MLP-geometry conditional fixture: hidden 256, intermediate 512.

Run from the repo root:

    python verification/conditional-gate/make_mlp_fixture.py

Why a second fixture. ``fixture-2layer-f16.gguf`` beside this file is hidden 128 /
intermediate 384. The artifact the rest of ``verification/space`` is written against is
hidden 256 / intermediate 512, and ``verification/space/fixtures/fixture-2layer-f16.gguf``
carries no ``ffn_gate`` and no ``ffn_up`` at all, so the diode path could not be exercised
at the geometry those fixtures use. This file is that geometry. It is one layer rather than
two on purpose: the payload below is the *minimum* for the three tensors the operator
rewrites, and a second MLP layer would add 768 KiB to prove something one layer already
proves (that the writer touches three tensors and no others).

Size accounting, so nobody has to guess why it is not smaller. At F16 (2 bytes a value,
one value a block) the three tensors the diode rewrites cost:

    ffn_gate  512 x 256 x 2 = 262,144
    ffn_up    512 x 256 x 2 = 262,144
    ffn_down  256 x 512 x 2 = 262,144
                             ---------
                             786,432 bytes = 768 KiB

That is the floor at this geometry and codec. "A few hundred KB" is not reachable: it is
the three tensors, not the padding, that cost the space. The only ways under it are a
narrower ``intermediate`` (which would no longer be the space-fixture geometry) or a
lossy codec (which would make the row-identity assertion below a statement about the
codec instead of about the writer). Neither is worth it, so the fixture ships at 786 KiB
and says why.

Every weight is seeded, so the file is reproducible byte for byte; ``DIGEST`` below is what
the committed artifact hashes to and the falsifier in ``tests/test_conditional_gguf.py``
pins it.

.. note::
   This fixture is **structural**. It carries the KV metadata a reader needs to interpret
   the tensors (``context_length``, ``embedding_length``, ``feed_forward_length``,
   ``block_count``) under a fixture architecture name, so ``llama-cli`` will not load it:
   llama.cpp only loads architectures it knows. ``export_and_verify`` already reports that
   as ``gate_unmeasured: llama_cpp_load``, and only a real artifact can answer it -- a
   loadable model at these widths needs the attention stack as well, which is several
   megabytes. Claiming a load here would be the error this fixture exists to avoid.
"""
from pathlib import Path

import numpy as np
from gguf import GGUFWriter

HERE = Path(__file__).resolve().parent
ARCH = 'conditionalfixture'
LAYERS, HIDDEN, FFN = 1, 256, 512
SEED = 20261211
NAME = 'conditional-mlp-h256-i512-f16'
DIGEST = 'afc88d91ab5a17fec070da45da3ff8e464b1105b634e49dab166f977b1290575'

TARGET = HERE / 'fixture-mlp-h256-i512-f16.gguf'


def write_gguf(path):
    """Write the fixture. ``numpy`` shapes are logical: gate/up (intermediate, hidden)."""
    rng = np.random.default_rng(SEED)
    writer = GGUFWriter(str(path), ARCH)
    writer.add_name(NAME)
    writer.add_context_length(128)
    writer.add_embedding_length(HIDDEN)
    writer.add_feed_forward_length(FFN)
    writer.add_block_count(LAYERS)
    # Residual-wide embedding is not an edit target; it is here as an untouched tensor of
    # its own kind, so a scope check has something to be right about besides norms.
    writer.add_tensor('token_embd.weight', rng.standard_normal((32, HIDDEN)).astype(np.float16))
    for layer in range(LAYERS):
        # gate [512, 256] and up [512, 256]: intermediate rows of hidden width.
        writer.add_tensor(f'blk.{layer}.ffn_gate.weight',
                          rng.standard_normal((FFN, HIDDEN)).astype(np.float16))
        writer.add_tensor(f'blk.{layer}.ffn_up.weight',
                          rng.standard_normal((FFN, HIDDEN)).astype(np.float16))
        # down [256, 512]: hidden rows of intermediate width.
        writer.add_tensor(f'blk.{layer}.ffn_down.weight',
                          rng.standard_normal((HIDDEN, FFN)).astype(np.float16))
        writer.add_tensor(f'blk.{layer}.ffn_norm.weight', np.ones(HIDDEN, dtype=np.float32))
    writer.add_tensor('output_norm.weight', np.ones(HIDDEN, dtype=np.float32))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    import hashlib

    write_gguf(TARGET)
    digest = hashlib.sha256(TARGET.read_bytes()).hexdigest()
    print(f'wrote {TARGET} ({TARGET.stat().st_size} bytes)')
    print(f'sha256 {digest}')
    if DIGEST != 'PLACEHOLDER' and digest != DIGEST:
        raise SystemExit(f'digest {digest} != pinned {DIGEST}: the fixture is not reproducible')
    if DIGEST == 'PLACEHOLDER':
        print(f'DIGEST is not pinned yet; set it to {digest!r} in this file')


if __name__ == '__main__':
    main()
