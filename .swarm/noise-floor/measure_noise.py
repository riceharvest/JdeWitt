"""Per-tensor noise floor: how much of the intended edit does a codec destroy?

For each of the 48 tensors the refit actually changed, this measures

    r(T)   = || dequant(quant_T(W + delta)) - (W + delta) || / || delta ||
    cos(T) = < dequant(quant_T(W+d)) - W , delta > / (|| RT(W+d) - W || || delta ||)

i.e. the fraction of the intended delta that the storage type destroys, and how
much of the *realised* change (what the served file contains) still points along
the intended direction. Three bases, four target types, no fitting.

Usage: measure_noise.py <base.gguf> <axes.npz> <changed.json> <out.json> [--limit-tensors N]
"""
import json
import sys
import time

import numpy as np
from gguf import GGUFReader

from jdewitt.ggufio import axis_delta, decode_values
from jdewitt.quants import CODECS

TARGETS = ['Q4_K', 'Q6_K', 'Q8_0', 'F16']


def read_raw(path, offset, n_bytes):
    with open(path, 'rb') as handle:
        handle.seek(offset)
        return np.frombuffer(handle.read(n_bytes), dtype=np.uint8)


def main():
    base_path, axes_path, changed_path, out_path = sys.argv[1:5]
    limit = None
    for extra in sys.argv[5:]:
        if extra.startswith('--limit-tensors'):
            limit = int(extra.split('=')[1])
    axes = np.load(axes_path)['axes']
    changed = json.load(open(changed_path))
    if limit:
        changed = changed[:limit]
    reader = GGUFReader(base_path)
    by_name = {t.name: t for t in reader.tensors}

    rows = []
    started = time.time()
    for item in changed:
        name = item['name']
        tensor = by_name[name]
        qtype = tensor.tensor_type.name
        offset = int(tensor.data_offset)
        n_bytes = int(tensor.n_bytes)
        shape = tuple(int(x) for x in np.asarray(tensor.shape).ravel())[::-1]
        raw = read_raw(base_path, offset, n_bytes)
        w = decode_values(raw, qtype).reshape(shape)
        layer = int(item['layer'])
        delta = axis_delta(axes[layer], w, 1.0, 'output')
        wanted = (w + delta).reshape(-1).astype(np.float32)
        dflat = delta.reshape(-1)
        dnorm = float(np.linalg.norm(dflat))
        wnorm = float(np.linalg.norm(w.reshape(-1)))
        row = {
            'name': name,
            'layer': layer,
            'family': item.get('family'),
            'base_qtype': qtype,
            'logical_shape': list(shape),
            'n_values': int(w.size),
            'delta_norm': dnorm,
            'base_norm': wnorm,
            'delta_rel': dnorm / wnorm,
        }
        for tt in TARGETS:
            block_bytes, block_els, encode, decode = CODECS[tt]
            filled = wanted.size // block_els * block_els
            enc = encode(wanted[:filled].copy())
            dec = decode(enc, filled).astype(np.float32)
            resid = dec - wanted[:filled]
            realised = dec - w.reshape(-1)[:filled]
            r = float(np.linalg.norm(resid)) / dnorm
            denom = float(np.linalg.norm(realised)) * dnorm
            cos = float((realised.astype(np.float64) * dflat[:filled].astype(np.float64)).sum() / denom) if denom > 0 else 0.0
            row[f'r_{tt}'] = r
            row[f'cos_{tt}'] = cos
            # codec noise relative to the tensor's own norm, for scale
            row[f'codec_rel_{tt}'] = float(np.linalg.norm(resid)) / wnorm
        rows.append(row)
        print(f'{name:28s} {qtype:5s} r4={row["r_Q4_K"]:.3f} r6={row["r_Q6_K"]:.3f} '
              f'r8={row["r_Q8_0"]:.3f} r16={row["r_F16"]:.5f}  {time.time() - started:7.1f}s',
              flush=True)
    summary = {
        'base': base_path,
        'axes': axes_path,
        'n_tensors': len(rows),
        'targets': TARGETS,
        'seconds': round(time.time() - started, 1),
    }
    for tt in TARGETS:
        vals = np.array([row[f'r_{tt}'] for row in rows])
        coss = np.array([row[f'cos_{tt}'] for row in rows])
        summary[f'r_{tt}'] = {
            'min': float(vals.min()), 'median': float(np.median(vals)), 'max': float(vals.max()),
            'mean': float(vals.mean()),
        }
        summary[f'cos_{tt}'] = {
            'min': float(coss.min()), 'median': float(np.median(coss)), 'max': float(coss.max()),
            'mean': float(coss.mean()),
        }
    json.dump({'summary': summary, 'tensors': rows}, open(out_path, 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
