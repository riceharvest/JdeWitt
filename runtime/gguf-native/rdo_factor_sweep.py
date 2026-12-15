"""Per-target realised factor for a GGUF edit pair.

`ratio = (u^T N) / (u^T M)` on the along-axis projection, per column of the matrix, and
`realised factor = 1 - median(ratio)`. The axis lives on the residual (output) side of a
projection matrix, so the projection is `u @ M` -- a 1-D `@` on the wrong side of a GGUF
tensor (which stores ggml dims `[in, out]`, i.e. logical `(out, in)`) silently reads ~1.0,
i.e. "no edit". Unedited tensors are the requantisation noise-floor control.

Paths come from the environment so the same committed script measures any pair:

    JW_BASE        base GGUF                     (default q3-4b-base-q8 path below)
    JW_ARTIFACTS   name=path[,name=path]          (default the two rdo artifacts)
    JW_AXES        s=path[,...], where the s=<path> FORMATS are:
                     <path>*1   axes_by_target keyed by HF target, plus a per-layer matrix
                     <path>*0   per-layer matrix only
    JW_RATIO_TARGETS  comma list of ggml tensor names to report (default: all axis targets)

The default paths are the pair that produced
runtime/gguf-native/results/rdo-realised-factor.json, whose per-target ratios they reproduce exactly.
"""
import hashlib
import json
import os
from pathlib import Path

import gguf
import numpy as np
import torch
from torch.torch_version import TorchVersion

DEFAULT_BASE = '/mnt/ssd/models/q3-4b-base-q8.gguf'
DEFAULT_ARTS = ('q3-4b-rdo-full.gguf=/mnt/ssd/models/q3-4b-rdo-full.gguf,'
                'q3-4b-rdo-full09.gguf=/mnt/ssd/models/q3-4b-rdo-full09.gguf')
DEFAULT_AXES = 'rdo-full-axis.pt=/mnt/ssd/p5-verify/verification/q3-4b-split/rdo-full-axis.pt'
CONTROLS = ['blk.20.ffn_up.weight', 'blk.20.attn_q.weight', 'blk.20.ffn_gate.weight']
CLASSES = {'mlp.down_proj.weight': ('ffn_down', 'blk.{layer}.ffn_down.weight'),
           'self_attn.o_proj.weight': ('attn_output', 'blk.{layer}.attn_output.weight')}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def pairs(text):
    text = text.strip()
    if '=' in text:
        return [tuple(item.split('=', 1)) for item in text.split(',') if item.strip()]
    return [(Path(item).stem, item) for item in text.split(',') if item.strip()]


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

base_path = os.environ.get('JW_BASE', DEFAULT_BASE)
arts = pairs(os.environ.get('JW_ARTIFACTS', DEFAULT_ARTS))
axes_entries = []
for spec in os.environ.get('JW_AXES', DEFAULT_AXES).split(','):
    spec = spec.strip()
    if not spec:
        continue
    label, path = tuple(spec.split('=', 1)) if '=' in spec else (Path(spec).stem, spec)
    if label.endswith('*0'):
        label = label[:-2]
    payload = torch.load(path, map_location='cpu', weights_only=True)
    axes_entries.append({'label': label, 'path': path, 'sha256': sha(path),
                         'axes': np.asarray(payload['axes'], dtype=np.float32),
                         'by_target': {k: np.asarray(v.numpy(), dtype=np.float32).reshape(-1)
                                       for k, v in (payload.get('axes_by_target') or {}).items()}})
only = {t.strip() for t in os.environ.get('JW_RATIO_TARGETS', '').split(',') if t.strip()}

base = Reader(base_path)
out = {'base': base_path, 'base_sha256': sha(base_path),
       'axes_files': [{'label': a['label'], 'path': a['path'], 'sha256': a['sha256'],
                       'per_target_count': len(a['by_target']),
                       'per_layer_shape': list(a['axes'].shape)} for a in axes_entries],
       'artifacts': {}}

for art, path in arts:
    reader = Reader(path)
    rows, ctrl = [], []
    work = []
    for entry in axes_entries:
        for target, axis in entry['by_target'].items():
            layer = int(target.split('.')[2])
            for suffix, (cls, ggml_name) in CLASSES.items():
                if target.endswith(suffix):
                    work.append((ggml_name.format(layer=layer), cls, axis, entry['label']))
    control_axis = None
    for entry in axes_entries:
        for axis in entry['by_target'].values():
            if axis.size == 2560:
                control_axis = axis
                break
        if control_axis is not None:
            break
    if control_axis is not None:
        work += [(c, 'control', control_axis, axes_entries[0]['label']) for c in CONTROLS
                 if c in reader.by_name and c in base.by_name]
    seen = set()
    for name, cls, axis, axis_label in work:
        if only and name not in only:
            continue
        if (name, axis_label) in seen or name not in reader.by_name or name not in base.by_name:
            continue
        seen.add((name, axis_label))
        M, type_m = base.mat(name)
        N, type_n = reader.mat(name)
        if M.shape != N.shape:
            rows.append({'target': name, 'class': cls, 'error': 'shape mismatch'})
            continue
        if axis.size == M.shape[0]:
            proj_m, proj_n, side = axis @ M, axis @ N, 'out_side'
        elif axis.size == M.shape[1]:
            proj_m, proj_n, side = axis @ M.T, axis @ N.T, 'in_side'
        else:
            rows.append({'target': name, 'class': cls,
                         'error': f'axis {axis.size} matches neither side of {M.shape}'})
            continue
        keep = np.abs(proj_m) > 1e-3 * np.abs(proj_m).max()
        ratio = proj_n[keep] / proj_m[keep]
        med = float(np.median(ratio))
        row = {'target': name, 'class': cls, 'axis_file': axis_label,
               'dtype_base': type_m, 'dtype_artifact': type_n,
               'dequant_identical': bool(np.array_equal(M, N)),
               'ratio_median': round(med, 6), 'realised_factor': round(1 - med, 6),
               'ratio_p05': round(float(np.percentile(ratio, 5)), 6),
               'ratio_p95': round(float(np.percentile(ratio, 95)), 6),
               'axis_side': side, 'ratio_min': round(float(ratio.min()), 6),
               'ratio_max': round(float(ratio.max()), 6),
               'cols_edited_gt_half': round(float(np.mean(np.abs(1 - ratio) > 0.5)), 4),
               'cols': int(keep.sum())}
        if cls == 'control':
            del row['axis_file']
            ctrl.append(row)
        else:
            rows.append(row)
        print(json.dumps(row), flush=True)
        del M, N
    out['artifacts'][art] = {'path': path, 'sha256': sha(path), 'targets': rows, 'controls': ctrl}
    for cls in ('ffn_down', 'attn_output'):
        sel = sorted(r['realised_factor'] for r in rows if r.get('class') == cls and 'realised_factor' in r)
        if sel:
            print(json.dumps({'artifact': art, 'class': cls, 'n': len(sel),
                              'realised_factor_median': round(float(np.median(sel)), 4),
                              'min': round(sel[0], 4), 'max': round(sel[-1], 4)}), flush=True)
    del reader

Path(os.environ.get('JW_OUT', '/tmp/rdo/sweep_report.json')).write_text(
    json.dumps(out, indent=1), encoding='utf-8')
print('DONE')
