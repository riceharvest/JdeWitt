# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate the explicit-delta fixture: a GGUF delta for the 2-layer fixture.

Run from the repo root:

    python verification/space/fixtures/make_delta_fixture.py

Why a fixture at all: `edit --delta-gguf` is a separate writer from the fitted axis
and it had its own silently-dropped operand (`--layers`, F15). Proving that a layer
confinement is applied - and that a confinement naming no layer refuses instead of
writing a byte-identical file - needs a delta whose tensors are named exactly like
the target's, at the target's shape, and small enough to commit.

It packs two float32 deltas for `fixture-2layer-f16.gguf` through the same
`gguf-delta-pack` writer the CLI uses, so the fixture is the format the reader is
asked to accept and not a hand-built approximation. The rng seed is fixed, so the
file is byte-reproducible: regenerating it must leave the committed bytes alone.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / 'fixture-2layer-delta.gguf'
SEED = 20261208
LAYERS, HIDDEN = 2, 256
TARGET = 'blk.{layer}.attn_output.weight'


def main():
    sys.path.insert(0, str(REPO))
    from jdewitt.agent import gguf_delta_pack

    rng = np.random.default_rng(SEED)
    specs = []
    for layer in range(LAYERS):
        values = (rng.standard_normal((HIDDEN, HIDDEN)) * 0.05).astype(np.float32)
        npy = HERE / f'.delta-layer{layer}.npy'
        np.save(npy, values)
        specs.append(f'{TARGET.format(layer=layer)}={npy}')
    # write_gguf refuses to clobber: regenerating is the point, so remove first and
    # let the byte comparison against the committed file be the check.
    OUT.unlink(missing_ok=True)
    try:
        report = gguf_delta_pack(OUT, specs)
    finally:
        for spec in specs:
            Path(spec.partition('=')[2]).unlink(missing_ok=True)
    print(f'wrote {OUT} ({report["file_size"]} bytes, {report["tensors"]} tensors)')


if __name__ == '__main__':
    main()
