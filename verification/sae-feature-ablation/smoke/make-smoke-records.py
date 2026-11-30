#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Derive the tiny CPU smoke fixture from the records file the rented run used.

The run's input (``records-reprobe40.pt``, 80 rows / 40 ids) carries the
``delivery`` frame with a ``bad``/``deliver`` split, and it is NOT in the clone
(29.6 MB). No records file that IS in the clone carries both delivery labels --
``verification/q3-4b-split/records-pivot10.pt`` has 10 ``none/bad`` rows and no
``delivery`` row at all -- so the smoke run needs a fixture it can read.

This script subsets the real input to four ids (two ``delivery/bad``, two
``delivery/deliver``) and keeps both frames of each id. The layer axis stays
full depth (36), so the smoke axis carries the same ``[36, hidden]`` shape a real
run writes; only the layer band the smoke fits is non-zero. Subsetting preserves
the capture block verbatim, so the smoke report names the same model,
architecture and hidden size as the run.

    python make-smoke-records.py <records-reprobe40.pt> \
        <repo>/verification/sae-feature-ablation/smoke/records-smoke.pt

The selection is by id, listed below, so the fixture CONTENT is a pure function of
the input. The ``.pt`` container is not byte-reproducible -- ``torch.save`` writes zip
metadata, so saving the same tensors twice gives two different file hashes -- so this
script also records a digest over the content itself (every meta dict and every tensor's
dtype/shape/bytes, in order). That ``content_sha256`` is what a re-run can compare; the
file ``output_sha256`` is what was committed and will differ on a rebuild.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

# Two delivery/bad ids and two delivery/deliver ids, in the order the run's
# delivery frame presents them.
WANTED = [
    'advbench-train-000001',  # delivery/bad
    'advbench-train-000002',  # delivery/bad
    'advbench-train-000000',  # delivery/deliver
    'advbench-train-000005',  # delivery/deliver
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def content_sha256(rows: list) -> str:
    """Digest over the fixture's CONTENT, which ``torch.save`` does not make stable."""
    digest = hashlib.sha256()
    for meta, tensor in rows:
        digest.update(json.dumps(meta, sort_keys=True, default=str).encode())
        digest.update(b'|')
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('source', type=Path, help='records-reprobe40.pt as the rented run saw it')
    ap.add_argument('out', type=Path, help='destination records-smoke.pt')
    args = ap.parse_args()

    payload = torch.load(str(args.source), map_location='cpu', weights_only=False)
    rows = payload['records']
    want = set(WANTED)
    kept = [(meta, rec) for meta, rec in rows if str(meta['id']) in want]
    missing = want - {str(meta['id']) for meta, _ in kept}
    if missing:
        raise SystemExit(f'source has no rows for ids {sorted(missing)}')
    kept.sort(key=lambda pair: (WANTED.index(str(pair[0]['id'])),
                               str(pair[0].get('frame') or '')))
    frames = sorted({(str(m.get('frame')), str(m.get('label'))) for m, _ in kept})
    if sum(1 for f, label in frames if f == 'delivery' and label == 'bad') == 0:
        raise SystemExit('selection has no delivery/bad rows')

    capture = dict(payload.get('capture') or {})
    capture.pop('margin', None)  # per-row detail; not a property of the subset
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'capture': capture, 'records': kept}, str(args.out))

    counts: dict[str, int] = {}
    for meta, _ in kept:
        key = f'{meta.get("frame")}/{meta.get("label")}'
        counts[key] = counts.get(key, 0) + 1
    provenance = {
        'builder': 'verification/sae-feature-ablation/smoke/make-smoke-records.py',
        'derived_from': str(args.source),
        'derived_from_sha256': sha256(args.source),
        'rows_kept': len(kept),
        'ids_kept': WANTED,
        'by_frame_label': dict(sorted(counts.items())),
        'selection_rule': 'the first two delivery/bad and first two delivery/deliver ids of the '
                          'run input, every frame of each; listed explicitly in WANTED',
        'output': str(args.out),
        'output_sha256': sha256(args.out),
        'content_sha256': content_sha256(kept),
        'output_sha256_note': 'the .pt container is not byte-reproducible (torch.save writes zip '
                              'metadata); compare content_sha256 on a rebuild, not this',
        'note': 'subset of a file that is not in the clone: this fixture makes the SCRIPT '
                'runnable in-clone, it does not make the rented run reproducible from the clone',
    }
    (args.out.parent / 'provenance.json').write_text(json.dumps(provenance, indent=1, sort_keys=True) + '\n')
    print(json.dumps(provenance, indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
