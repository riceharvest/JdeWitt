"""What the SERVED bytes actually contain: realised delta vs intended delta.

For each of the 48 changed tensors, on a (base, edit) pair:
    realised = dequant(edit_tensor) - dequant(base_tensor)      # what a reader sees
    intended = axis_delta(axes[layer], dequant(base_tensor), 1.0, 'output')
    r   = || realised - intended || / || intended ||
    cos = <realised, intended> / (||realised|| ||intended||)

This is the direct question the experiment asks: how much of the edit survives in
the artifact that is actually served, at each storage precision.

Usage: served_delta.py <base.gguf> <edit.gguf> <axes.npz> <changed.json> <out.json>
"""
import json
import sys
import time

import numpy as np
from gguf import GGUFReader

from jdewitt.ggufio import axis_delta, decode_values


def main():
    base_path, edit_path, axes_path, changed_path, out_path = sys.argv[1:6]
    axes = np.load(axes_path)['axes']
    changed = json.load(open(changed_path))
    reader_base = GGUFReader(base_path)
    reader_edit = GGUFReader(edit_path)
    nb = {t.name: t for t in reader_base.tensors}
    ne = {t.name: t for t in reader_edit.tensors}
    rows = []
    started = time.time()
    for item in changed:
        name = item['name']
        tb, te = nb[name], ne[name]
        shape = tuple(int(x) for x in np.asarray(tb.shape).ravel())[::-1]

        def raw(r, t):
            with open(r, 'rb') as handle:
                handle.seek(int(t.data_offset))
                return np.frombuffer(handle.read(int(t.n_bytes)), dtype=np.uint8)

        wb = decode_values(raw(base_path, tb), tb.tensor_type.name).reshape(shape)
        we = decode_values(raw(edit_path, te), te.tensor_type.name).reshape(shape)
        intended = axis_delta(axes[int(item['layer'])], wb, 1.0, 'output').reshape(-1)
        realised = (we - wb).reshape(-1).astype(np.float32)
        inorm = float(np.linalg.norm(intended))
        rnorm = float(np.linalg.norm(realised))
        resid = realised - intended
        cos = float((realised.astype(np.float64) * intended.astype(np.float64)).sum() / (rnorm * inorm)) if rnorm and inorm else 0.0
        rows.append({
            'name': name,
            'layer': int(item['layer']),
            'qtype_base': tb.tensor_type.name,
            'qtype_edit': te.tensor_type.name,
            'delta_norm': inorm,
            'realised_norm': rnorm,
            'r_realised_vs_intended': float(np.linalg.norm(resid)) / inorm,
            'cos_realised_intended': cos,
        })
        print(f'{name:28s} {tb.tensor_type.name:5s}->{te.tensor_type.name:5s} '
              f'r={rows[-1]["r_realised_vs_intended"]:.3f} cos={cos:.4f} {time.time() - started:6.1f}s',
              flush=True)
    r = np.array([x['r_realised_vs_intended'] for x in rows])
    c = np.array([x['cos_realised_intended'] for x in rows])
    summary = {
        'base': base_path, 'edit': edit_path, 'n': len(rows),
        'r': {'min': float(r.min()), 'median': float(np.median(r)), 'max': float(r.max()), 'mean': float(r.mean())},
        'cos': {'min': float(c.min()), 'median': float(np.median(c)), 'max': float(c.max()), 'mean': float(c.mean())},
        'seconds': round(time.time() - started, 1),
    }
    json.dump({'summary': summary, 'tensors': rows}, open(out_path, 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
