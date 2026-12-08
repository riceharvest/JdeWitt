#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write the committed warm-start fixtures `search` reads.

Two files, both tiny and deterministic, so `search --attribution` and the
"refuse two warm starts" rule can be exercised from a fresh clone without a
model, a GPU or a capture of real activations:

* ``records.pt`` -- a 9-layer x 16-wide capture with 9 ``bad`` and 6 ``good``
  rows. Values are a fixed seeded generator, not a measurement of anything.
* ``attribution-report.json`` -- a ``jdewitt-attribution-v1`` report with
  ``form: "run"`` and nine ``warm_start.scores`` in ``[0, 1]``, which is what
  ``search --attribution`` requires (a ``--check`` report is refused).

They are fixtures for the SELECTION logic, never evidence about a model:
nothing here was measured on a model, and no doc may cite them as a result.
Run: ``python3 verification/space/fixtures/warm-start/make_warm_start_fixture.py``.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYERS, WIDTH = 9, 16
BAD, GOOD = 9, 6


def main() -> int:
    import numpy as np
    import torch

    here = HERE
    rng = np.random.default_rng(7)
    records = []
    for index in range(BAD):
        row = rng.normal(size=(LAYERS, WIDTH)) + 0.5 * np.eye(LAYERS, WIDTH)
        records.append(({'label': 'bad', 'row': index}, torch.from_numpy(row.astype(np.float32))))
    for index in range(GOOD):
        row = rng.normal(size=(LAYERS, WIDTH))
        records.append(({'label': 'good', 'row': index}, torch.from_numpy(row.astype(np.float32))))
    torch.save({'records': records,
                'capture': {'fixture': 'warm-start-selection', 'measured': False,
                            'layers': LAYERS, 'width': WIDTH}}, str(here / 'records.pt'))

    # A monotone-by-layer warm start: the fixture only has to be a legal report,
    # so the selection logic is what is under test, not the ranking.
    scores = [round(0.1 + 0.08 * layer, 4) for layer in range(LAYERS)]
    report = {
        'schema': 'jdewitt-attribution-v1',
        'command': 'attribute',
        'form': 'run',
        'fixture': True,
        'weights': {'unchanged': True},
        'warm_start': {'scores': scores, 'statistic': 'fixture'},
    }
    (here / 'attribution-report.json').write_text(
        json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'wrote {here / "records.pt"} ({BAD} bad + {GOOD} good rows, {LAYERS}x{WIDTH})')
    print(f'wrote {here / "attribution-report.json"} ({len(scores)} warm_start.scores)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
