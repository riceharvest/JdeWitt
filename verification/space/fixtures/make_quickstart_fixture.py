#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write the capture that makes the README quickstart runnable on the committed GGUF.

``fixture-2layer-f16.gguf`` is a 2-layer, 256-wide artifact; a route needs a
capture from the SAME model, so this writes ``records.pt`` with that geometry and
two labels. Nothing here is a measurement: the rows are a fixed seeded generator
with a planted contrast so the fit has something to remove and the plan has
something to say. Do not cite any number derived from this file as a result.

Run: ``python3 verification/space/fixtures/make_quickstart_fixture.py``
(needs torch: the capture payload is a ``.pt`` of tensors, which is what
``jdewitt capture`` writes; use an interpreter that has it).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'quickstart'
LAYERS, WIDTH = 2, 256
BAD, GOOD = 6, 4


def main() -> int:
    import numpy as np
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260101)
    # One planted direction per layer, carried only by the labelled-harmful rows.
    direction = np.zeros((LAYERS, WIDTH), dtype=np.float32)
    for layer in range(LAYERS):
        axis = rng.normal(size=WIDTH).astype(np.float32)
        direction[layer] = axis / np.linalg.norm(axis)
    records = []
    for index in range(BAD):
        row = rng.normal(scale=0.1, size=(LAYERS, WIDTH)).astype(np.float32)
        row += 2.0 * direction
        records.append(({'label': 'bad', 'id': f'bad-{index}'}, torch.from_numpy(row)))
    for index in range(GOOD):
        row = rng.normal(scale=0.1, size=(LAYERS, WIDTH)).astype(np.float32)
        records.append(({'label': 'good', 'id': f'good-{index}'}, torch.from_numpy(row)))
    torch.save({'records': records,
                'capture': {'fixture': 'readme-quickstart', 'measured': False,
                            'layers': LAYERS, 'width': WIDTH,
                            'artifact': 'fixture-2layer-f16.gguf'}}, str(OUT / 'records.pt'))
    print(f'wrote {OUT / "records.pt"} ({BAD} bad + {GOOD} good rows, {LAYERS}x{WIDTH})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
