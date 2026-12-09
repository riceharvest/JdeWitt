"""Decisive test: is the rdo artifact's delta a rank-1 removal along the claimed axis?

For one ffn_down and one attn_output tensor: D = M_artifact - M_base (logical out x in),
the exact singular spectrum of D from its (out x out) Gram matrix, and cos(top left singular
vector, axis). A pure output-space removal at any scale is D = -s u (u^T M): rank 1, top
left singular vector exactly u, and the along-axis ratio (u.N)/(u.M) = 1 - s.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import gguf
import torch
from torch.torch_version import TorchVersion

BASE = '/mnt/ssd/models/q3-4b-base-q8.gguf'
ARTIFACTS = ['/mnt/ssd/models/q3-4b-rdo-full.gguf', '/mnt/ssd/models/q3-4b-rdo-full09.gguf']
SPLIT = Path('/mnt/ssd/p5-verify/verification/q3-4b-split')
AXES = {'rdo-full-axis.pt': SPLIT / 'rdo-full-axis.pt', 'rdo-4b-axis.pt': SPLIT / 'rdo-4b-axis.pt'}
TENSORS = {'blk.20.ffn_down.weight': 'model.layers.20.mlp.down_proj.weight',
           'blk.20.attn_output.weight': 'model.layers.20.self_attn.o_proj.weight'}
LAYER = 20


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def load(path, name):
    reader = gguf.GGUFReader(path)
    tensor = next(t for t in reader.tensors if t.name == name)
    ggml_dims = [int(v) for v in tensor.shape]
    block_elems, type_bytes = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
    blocks = np.asarray(tensor.data).reshape(-1, type_bytes)
    values = np.asarray(gguf.quants.dequantize(blocks, tensor.tensor_type), dtype=np.float32)
    return values.reshape(ggml_dims[::-1]), ggml_dims[::-1], tensor.tensor_type.name


torch.serialization.add_safe_globals([TorchVersion])
axes = {}
for label, path in AXES.items():
    payload = torch.load(path, map_location='cpu', weights_only=True)
    axes[label] = {
        'per_target': {k: np.asarray(v.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
                       for k, v in (payload.get('axes_by_target') or {}).items()},
        'per_layer': np.asarray(payload['axes'].detach().cpu().numpy(), dtype=np.float32),
        'meta': {k: payload[k] for k in ('rank', 'effective_rank', 'beta', 'steps') if k in payload},
    }

report = {'base': BASE, 'base_sha256': sha(BASE), 'artifacts': {}, 'tensors': list(TENSORS),
          'layer': LAYER,
          'axes_files': {k: {'path': str(v), 'sha256': sha(v),
                             'meta': axes[k]['meta'],
                             'per_target_count': len(axes[k]['per_target']),
                             'per_layer_shape': list(axes[k]['per_layer'].shape)}
                         for k, v in AXES.items()}}
for artifact in ARTIFACTS:
    entry = {'path': artifact, 'sha256': sha(artifact), 'tensors': {}}
    for name, hf_name in TENSORS.items():
        M, shape, type_m = load(BASE, name)
        N, shape_n, type_n = load(artifact, name)
        assert shape == shape_n
        D = N - M
        gram = D @ D.T
        eigenvalues, vectors = np.linalg.eigh(gram)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        vectors = vectors[:, order]
        sigma = np.sqrt(np.clip(eigenvalues, 0, None))
        energy = float(np.sum(sigma ** 2))
        u_top = vectors[:, 0]
        row = {'ggml_dims': list(shape), 'dtype_base': type_m, 'dtype_artifact': type_n,
               'sigma_top6': [round(float(v), 6) for v in sigma[:6]],
               'top1_energy_fraction': round(float(sigma[0] ** 2 / energy), 6) if energy else None,
               'top6_energy_fraction': round(float(np.sum(sigma[:6] ** 2) / energy), 6) if energy else None,
               'fro_norm_delta': round(float(np.sqrt(energy)), 6),
               'cos_top_left_vs_axes': {}}
        for label, payload in axes.items():
            for kind in ('per_target', 'per_layer'):
                if kind == 'per_target':
                    u = payload['per_target'].get(hf_name)
                else:
                    u = payload['per_layer'][LAYER] if payload['per_layer'].shape[0] > LAYER else None
                if u is None or u.size != shape[0]:
                    continue
                u = np.asarray(u, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(u)) or 1.0
                c_proj = u @ M
                c_new = u @ N
                keep = np.abs(c_proj) > 1e-3 * np.abs(c_proj).max()
                ratio = c_new[keep] / c_proj[keep]
                row['cos_top_left_vs_axes'][f'{label}:{kind}'] = {
                    'cos': round(float(abs(u_top @ u) / norm), 6),
                    'along_axis_ratio_median': round(float(np.median(ratio)), 6),
                    'implied_scale': round(float((1 - np.median(ratio)) / (norm ** 2)), 6)}
        entry['tensors'][name] = row
        print(json.dumps({'artifact': Path(artifact).name, 'tensor': name,
                          'sigma_top6': row['sigma_top6'],
                          'top1_energy_fraction': row['top1_energy_fraction'],
                          'cos_and_factor': row['cos_top_left_vs_axes']}), flush=True)
        del M, N, D, gram
    report['artifacts'][Path(artifact).name] = entry
Path('/tmp/rdo/svd_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
print(json.dumps({'base_sha256': report['base_sha256'],
                  'artifacts': {k: v['sha256'] for k, v in report['artifacts'].items()}}, indent=1))
