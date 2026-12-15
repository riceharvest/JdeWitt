"""Rank-1 test with no prior axis, plus the along-axis factor against any claimed axis.

`D = M_artifact - M_base` for one tensor; the exact spectrum from `eigh(D D^T)` on the out side;
the top left singular vector `u` is the direction the edit actually used, so the prior-free
realised factor is `1 - median((u^T N) / (u^T M))`. `cos(u, axis)` and the factor along each
named axis are reported beside it, because a wrong axis reads as a weak or absent edit -- that
is the artefact this test exists to avoid.

    JW_BASE, JW_ARTIFACT, JW_AXES='label=path[,...]', JW_TENSORS='name[,...]', JW_OUT

Torch is needed only to read the `.pt` axis files (weights_only=True).
"""

import hashlib
import json
import os
from pathlib import Path

import gguf
import numpy as np
import torch
from torch.torch_version import TorchVersion

BASE = os.environ['JW_BASE']
ART = os.environ['JW_ARTIFACT']
AXES = [(spec.split('=', 1)[0], spec.split('=', 1)[1])
        for spec in os.environ['JW_AXES'].split(',') if spec.strip()]
NAMES = [n.strip() for n in os.environ['JW_TENSORS'].split(',') if n.strip()]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 23), b''):
            h.update(block)
    return h.hexdigest()


class Reader:
    def __init__(self, path):
        self.reader = gguf.GGUFReader(path)
        self.by_name = {t.name: t for t in self.reader.tensors}

    def mat(self, name):
        tensor = self.by_name[name]
        dims = [int(v) for v in tensor.shape]
        _, type_bytes = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
        values = np.asarray(gguf.quants.dequantize(np.asarray(tensor.data).reshape(-1, type_bytes),
                                                   tensor.tensor_type), dtype=np.float32)
        return values.reshape(dims[::-1]), tensor.tensor_type.name


torch.serialization.add_safe_globals([TorchVersion])
axes = {}
for label, path in AXES:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    axes[label] = ({k: np.asarray(v.numpy(), dtype=np.float32).reshape(-1)
                    for k, v in (payload.get('axes_by_target') or {}).items()},
                   np.asarray(payload['axes'], dtype=np.float32), path)

base, art = Reader(BASE), Reader(ART)
out = {'base': BASE, 'base_sha256': sha(BASE), 'artifact': ART, 'artifact_sha256': sha(ART),
       'axes': {k: {'path': v[2], 'sha256': sha(v[2]), 'per_target_count': len(v[0]),
                    'per_layer_shape': list(v[1].shape)} for k, v in axes.items()},
       'tensors': {}}
for name in NAMES:
    M, type_m = base.mat(name)
    N, type_n = art.mat(name)
    layer = int(name.split('.')[1])
    D = N - M
    gram = D @ D.T
    w, V = np.linalg.eigh(gram)
    order = np.argsort(w)[::-1]
    s = np.sqrt(np.clip(w[order], 0, None))
    u = V[:, order[0]]
    energy = float(np.sum(s ** 2))
    row = {'ggml_dims': list(M.shape), 'base_type': type_m, 'artifact_type': type_n,
           'dequant_identical': bool(np.array_equal(M, N)),
           'sigma_top6': [round(float(x), 6) for x in s[:6]],
           'top1_energy_fraction': round(s[0] ** 2 / energy, 6) if energy else None,
           'fro_norm_delta': round(float(np.sqrt(energy)), 6), 'prior_free': {}, 'vs_axes': {}}
    if energy:
        cp, cn = u @ M, u @ N
        keep = np.abs(cp) > 1e-3 * np.abs(cp).max()
        r = cn[keep] / cp[keep]
        row['prior_free'] = {'ratio_median': round(float(np.median(r)), 6),
                             'realised_factor': round(1 - float(np.median(r)), 6),
                             'ratio_p05': round(float(np.percentile(r, 5)), 6),
                             'ratio_p95': round(float(np.percentile(r, 95)), 6),
                             'cols': int(keep.sum())}
    hf = {'ffn_down': f'model.layers.{layer}.mlp.down_proj.weight',
          'attn_output': f'model.layers.{layer}.self_attn.o_proj.weight'}
    key = 'ffn_down' if 'ffn_down' in name else ('attn_output' if 'attn_output' in name else None)
    for label, (by_target, per_layer, _path) in axes.items():
        cands = {}
        if key:
            cands['per_target'] = by_target.get(hf[key])
        if per_layer.shape[0] > layer:
            cands['per_layer'] = per_layer[layer]
        for kind, axis in cands.items():
            if axis is None or axis.size != M.shape[0]:
                continue
            norm = float(np.linalg.norm(axis)) or 1.0
            cp, cn = axis @ M, axis @ N
            keep = np.abs(cp) > 1e-3 * np.abs(cp).max()
            r = cn[keep] / cp[keep]
            row['vs_axes'][f'{label}:{kind}'] = {
                'cos_top_left': round(float(abs(u @ axis) / norm), 6),
                'along_axis_ratio_median': round(float(np.median(r)), 6),
                'along_axis_realised_factor': round(1 - float(np.median(r)), 6)}
    out['tensors'][name] = row
    print(json.dumps({'tensor': name, **{k: row[k] for k in ('sigma_top6', 'top1_energy_fraction',
                                                             'dequant_identical', 'prior_free')},
                      'vs_axes': row['vs_axes']}, default=float), flush=True)
    del M, N, D, gram, V
Path(os.environ['JW_OUT']).write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')
print('DONE')
