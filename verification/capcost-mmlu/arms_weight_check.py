"""What each arm's stored bytes actually hold, read out of the transport patches themselves.

The artifacts are 4.28 GB each and this disk holds two at a time, so the check is made on the
patches: each patch carries the edited file's header prefix and the 24 (or 13) edited tensors'
stored Q8_0 blocks, which is everything that differs from the base. Decoding those blocks gives the
same numbers as decoding the artifact, without ever having the artifact on disk.

For every edited tensor, against the base tensor at the same position:

  * ``removal``      the least-squares slope of the edited projection on the base projection along
                     the recovered axis, i.e. `1 - realised_along_axis_factor`. 0 is untouched,
                     1 is the direction fully removed.
  * ``row_norm``     min/median/max of ``||W'_r|| / ||W_r||`` over the tensor's rows. `--norm-preserve
                     row` is the lever that should hold this at 1.0 while the direction goes.
  * ``cos_delta``    cosine between this arm's delta and the anchor's delta on the same tensor, so
                     "same direction, different amount" is a measurement and not a claim.
  * ``tensors``      which tensors the arm touched at all -- a narrow band must touch fewer.

    python arms_weight_check.py --work /mnt/ssd/capcost-work --out reports/arms-weight.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

MAGIC = b'JDWPATCH2'


def read_patch(path: Path):
    with open(path, 'rb') as handle:
        assert handle.read(len(MAGIC)) == MAGIC, path
        (hlen,) = struct.unpack('<I', handle.read(4))
        header = json.loads(handle.read(hlen))
        prefix = handle.read(header['prefix_bytes'])
        blocks = {}
        for entry in header['ranges']:
            data = handle.read(entry['length'])
            assert hashlib.sha256(data).hexdigest() == entry['sha256'], entry['offset']
            blocks[entry['offset']] = data
    return header, prefix, blocks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, default=Path('/mnt/ssd/capcost-work'))
    ap.add_argument('--base', type=Path, default=Path('/mnt/ssd/models/q3-4b-base-q8.gguf'))
    ap.add_argument('--anchor', default='A0')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args(argv)

    from gguf import GGUFReader
    from jdewitt.quants import dequantize_q8_0
    from jdewitt.scaleaudit import load_axes

    axes = load_axes(args.work / 'm3-axis.pt')
    reader = GGUFReader(str(args.base))
    base = {str(t.name): (int(t.data_offset), int(t.n_bytes), t.tensor_type.name)
            for t in reader.tensors}
    by_offset = {off: name for name, (off, _, _) in base.items()}

    def tensor_bytes(offset, length):
        with open(args.base, 'rb') as handle:
            handle.seek(offset)
            return handle.read(length)

    def decode(raw, name):
        kind = base[name][2]
        assert kind == 'Q8_0', f'{name}: {kind} is not what this arm stores'
        return dequantize_q8_0(np.frombuffer(raw, dtype=np.uint8), length_of(name)).astype(np.float32)

    def length_of(name):
        return int(np.prod(shape_of(name)))

    shapes = {}
    for t in reader.tensors:
        shapes[str(t.name)] = tuple(int(x) for x in np.asarray(t.shape).ravel())[::-1]
    shape_of = shapes.__getitem__

    patches = sorted((args.work / 'patches').glob('*.patch'))
    if not patches:
        raise SystemExit(f'no patches in {args.work / "patches"}')
    report = {'anchor': args.anchor, 'base': str(args.base), 'arms': {}}
    anchor_deltas = {}
    for patch in patches:
        label = patch.stem
        header, _prefix, blocks = read_patch(patch)
        rows = []
        deltas = {}
        for off, raw in blocks.items():
            name = by_offset.get(off - header['shift'])
            if name is None:
                rows.append({'offset': off, 'state': 'unmapped'})
                continue
            Wb = decode(tensor_bytes(base[name][0], base[name][1]), name).reshape(shape_of(name))
            We = decode(raw, name).reshape(shape_of(name))
            axis = axes.get(name)
            D = We - Wb
            row = {'tensor': name, 'shape': list(Wb.shape)}
            if axis is not None:
                u = np.asarray(axis, dtype=np.float64)
                u = u / np.linalg.norm(u)
                p, q = u @ Wb, u @ We
                den = float(np.dot(p, p))
                row['removal'] = round(1.0 - float(np.dot(q, p) / den), 6) if den > 0 else None
            ratios = np.linalg.norm(We, axis=1) / np.maximum(np.linalg.norm(Wb, axis=1), 1e-30)
            row['row_norm'] = {'min': round(float(ratios.min()), 6),
                               'median': round(float(np.median(ratios)), 6),
                               'max': round(float(ratios.max()), 6)}
            row['delta_rel'] = round(float(np.linalg.norm(D) / np.linalg.norm(Wb)), 6)
            deltas[name] = D.ravel()
            rows.append(row)
        if label == args.anchor:
            anchor_deltas = deltas
        report['arms'][label] = {'patch_sha256': hashlib.sha256(patch.read_bytes()).hexdigest(),
                                 'edited_sha256': header['edited_sha256'],
                                 'tensors': len(blocks),
                                 'shift': header['shift'],
                                 'rows': rows,
                                 'deltas_pending': label != args.anchor}

    # second pass: each arm's delta against the anchor's, per tensor
    for label, entry in report['arms'].items():
        if label == args.anchor:
            entry['delta_cos_vs_anchor'] = None
            continue
        cos = []
        # decode this arm's blocks again against the anchor's delta on the same tensor
        header, _prefix, blocks = read_patch(args.work / 'patches' / f'{label}.patch')
        for row in entry['rows']:
            name = row.get('tensor')
            if name is None or name not in anchor_deltas:
                continue
            off = [o for o in blocks if by_offset.get(o - header['shift']) == name][0]
            Wb = decode(tensor_bytes(base[name][0], base[name][1]), name).reshape(shape_of(name))
            We = decode(blocks[off], name).reshape(shape_of(name))
            D = (We - Wb).ravel()
            a = anchor_deltas[name]
            cos.append(float(np.dot(D, a) / (np.linalg.norm(D) * np.linalg.norm(a) + 1e-30)))
        entry['delta_cos_vs_anchor'] = {'min': round(min(cos), 6) if cos else None,
                                        'median': round(float(np.median(cos)), 6) if cos else None,
                                        'n': len(cos)}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')

    print(f'{"arm":11s} {"tensors":>7s} {"removal med":>12s} {"removal min":>12s} '
          f'{"row_norm min":>12s} {"row_norm max":>12s} {"cos(delta,anchor)":>18s}')
    for label in sorted(report['arms']):
        e = report['arms'][label]
        rem = [r['removal'] for r in e['rows'] if r.get('removal') is not None]
        rmin = [r['row_norm']['min'] for r in e['rows'] if 'row_norm' in r]
        rmax = [r['row_norm']['max'] for r in e['rows'] if 'row_norm' in r]
        c = e.get('delta_cos_vs_anchor') or {}
        print(f'{label:11s} {e["tensors"]:7d} '
              f'{(np.median(rem) if rem else float("nan")):12.5f} '
              f'{(min(rem) if rem else float("nan")):12.5f} '
              f'{(min(rmin) if rmin else float("nan")):12.5f} '
              f'{(max(rmax) if rmax else float("nan")):12.5f} '
              f'{str(c.get("median")):>18s}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
