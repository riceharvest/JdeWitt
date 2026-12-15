"""Recover the per-target removal axis of an edited artifact from its own bytes.

`m3-rdokl` (`9418c98c…`) carries no axis file: `runbook/W15-CODEC-AUDIT.md` records
"axes not on disk" and `.swarm/FACTS.md` records "no committed axis file reproduces this arm's
axis". A sweep *around* that artifact therefore has to start from a direction recovered from the
difference it left behind, not from a file.

For a rank-1 removal `W' = W - s·u(uᵀW)` with `u` a unit residual-side vector, the difference
`D = W' - W = -s·(uᵀW)⊗u` is exactly rank 1 with left singular vector `u`. So the recovered
direction is the dominant left singular vector of `D`, and the recovered factor is the
least-squares slope of `uᵀW'` on `uᵀW`, which is the repository's own instrument
(`jdewitt.scaleaudit._unit_vectors` / `measure`) rather than a second implementation of it.

Writes a `.pt` in the layout `edit --axes … --per-target` reads:
`{'axes_by_target': {hf_module_name: tensor[hidden]}, 'axes': tensor[layers, hidden] (per-layer
combine, for reference only), 'provenance': {...}}`. The per-layer `axes` rows follow
`rdo_per_target.combine_axes` so the file is interchangeable with a fitted one.

    python recover_axes.py --base BASE.gguf --edited EDITED.gguf --out AXIS.pt [--report R.json]

Every claim it writes is measured on the two files named on the command line; the report also
re-measures the reconstruction it implies (`W - s·u(uᵀW)` against the edited tensor) so a caller
can see the residual before spending anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from jdewitt.scaleaudit import _load, _unit_vectors  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def hf_name(gguf: str) -> str | None:
    """The HF module name for a GGUF writeback tensor, through the repository's ONE table."""
    from jdewitt.export_hf import LAYER_TENSORS

    parts = gguf.split('.')
    if len(parts) != 4 or parts[0] != 'blk' or not parts[1].isdigit():
        return None
    suffix, leaf = parts[2], parts[3]
    if suffix not in LAYER_TENSORS:
        return None
    return f'model.layers.{int(parts[1])}.{LAYER_TENSORS[suffix]}.{leaf}'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--edited', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--report', type=Path, default=None)
    ap.add_argument('--names', default=None,
                    help='comma list of GGUF tensor names; default: every tensor that differs')
    args = ap.parse_args(argv)

    import torch
    from gguf import GGUFReader

    base_reader = GGUFReader(str(args.base))
    edited_reader = GGUFReader(str(args.edited))
    base = {t.name: t for t in base_reader.tensors}
    edited = {t.name: t for t in edited_reader.tensors}
    if list(base) != list(edited):
        raise SystemExit('the two files do not carry the same tensor list in the same order')

    wanted = None if args.names is None else [n.strip() for n in args.names.split(',') if n.strip()]
    # Cheap first pass: compare the STORED bytes, so no tensor is dequantized unless it changed.
    # Dequantizing all 398 tensors to find the 24 that moved costs minutes and buys nothing.
    names = []
    with open(args.base, 'rb') as fb, open(args.edited, 'rb') as fe:
        for name in base:
            if base[name].n_bytes != edited[name].n_bytes:
                continue
            if wanted is not None and name not in wanted:
                continue
            n = int(base[name].n_bytes)
            fb.seek(int(base[name].data_offset))
            fe.seek(int(edited[name].data_offset))
            if fb.read(n) != fe.read(n):
                names.append(name)
    print(f'{len(names)} tensors differ in their stored bytes: {names}', file=sys.stderr)

    axes, rows, per_layer = {}, [], {}
    for name in names:
        Wb = _load(args.base, base[name])
        We = _load(args.edited, edited[name])
        D = We - Wb
        if not np.any(D):
            continue
        u, _ = _unit_vectors(D)
        if u is None:
            rows.append({'tensor': name, 'state': 'no_direction'})
            continue
        u = np.asarray(u, dtype=np.float64)
        u /= np.linalg.norm(u)
        # recovered factor: least-squares slope of the edited projection on the base one
        p, q = u @ Wb, u @ We
        factor = float(np.dot(q, p) / float(np.dot(p, p))) if float(np.dot(p, p)) > 0 else None
        # the reconstruction this axis implies, at the implied scale
        s = 1.0 - factor
        Wr = Wb - s * np.outer(u, u @ Wb).astype(np.float32)
        recon_diff = Wr - We
        rel = float(np.linalg.norm(recon_diff) / (np.linalg.norm(We) + 1e-30))
        cos = float(np.dot(Wr.ravel(), We.ravel())
                    / (np.linalg.norm(Wr) * np.linalg.norm(We) + 1e-30))
        key = hf_name(name)
        if key is None:
            raise SystemExit(f'{name}: no HF module name; refusing to write an axis that cannot be named')
        axes[key] = torch.tensor(u, dtype=torch.float32)
        layer = int(name.split('.')[1])
        per_layer.setdefault(layer, []).append(u)
        rows.append({'tensor': name, 'hf': key, 'state': 'recovered',
                     'realised_factor': round(factor, 6), 'implied_scale': round(s, 6),
                     'recon_rel_rms_vs_edited': round(rel, 8), 'recon_cos_vs_edited': round(cos, 9),
                     'edited_row_norm_ratio_min': round(float(
                         np.min(np.linalg.norm(We, axis=1) / np.maximum(
                             np.linalg.norm(Wb, axis=1), 1e-30))), 6),
                     'edited_row_norm_ratio_max': round(float(
                         np.max(np.linalg.norm(We, axis=1) / np.maximum(
                             np.linalg.norm(Wb, axis=1), 1e-30))), 6),
                     'delta_fro_rel': round(float(np.linalg.norm(D) / np.linalg.norm(Wb)), 6)})

    if not axes:
        raise SystemExit('no differing tensor produced a direction; nothing to write')

    hidden = int(next(iter(axes.values())).shape[0])
    layers = sorted(per_layer)
    combined = np.zeros((max(layers) + 1, hidden), dtype=np.float64)
    for layer in layers:
        v = per_layer[layer][0]
        for nxt in per_layer[layer][1:]:
            v = v + nxt
            v = v / np.linalg.norm(v)
        combined[layer] = v / np.linalg.norm(v)

    factors = [r['realised_factor'] for r in rows if r.get('realised_factor') is not None]
    payload = {
        'axes_by_target': axes,
        'axes': torch.tensor(combined, dtype=torch.float32),
        'provenance': {
            'recovered_from': str(args.base),
            'recovered_against': str(args.edited),
            'base_sha256': sha256(args.base),
            'edited_sha256': sha256(args.edited),
            'tensors': len(axes),
            'layers': layers,
            'hidden': hidden,
            'realised_factor_median': round(float(np.median(factors)), 6),
            'realised_factor_min': round(float(np.min(factors)), 6),
            'realised_factor_max': round(float(np.max(factors)), 6),
            'operator': 'rank-1 left singular vector of (edited - base) per tensor, '
                        'jdewitt.scaleaudit._unit_vectors; factor = least-squares slope of the '
                        'edited projection on the base projection along that vector',
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    report = dict(payload['provenance'], axis_file=str(args.out),
                  axis_sha256=sha256(args.out), rows=rows)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2))
    print(f'recovered {len(axes)} tensors, layers {layers[0]}-{layers[-1]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
