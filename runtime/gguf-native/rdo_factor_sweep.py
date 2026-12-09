"""Per-target realised factor: one reader per file (cached), ratio (u.N)/(u.M) along each
claimed per-target axis; unedited tensors give the requantisation noise-floor control."""
import hashlib
import json
from pathlib import Path
import gguf
import numpy as np
import torch
from torch.torch_version import TorchVersion

BASE = '/mnt/ssd/models/q3-4b-base-q8.gguf'
ARTS = {'q3-4b-rdo-full.gguf': '/mnt/ssd/models/q3-4b-rdo-full.gguf',
        'q3-4b-rdo-full09.gguf': '/mnt/ssd/models/q3-4b-rdo-full09.gguf'}
AXIS = Path('/mnt/ssd/p5-verify/verification/q3-4b-split/rdo-full-axis.pt')
CONTROLS = ['blk.20.ffn_up.weight', 'blk.20.attn_q.weight', 'blk.20.ffn_gate.weight']

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()

class Reader:
    def __init__(self, path):
        self.r = gguf.GGUFReader(path)
        self.by = {t.name: t for t in self.r.tensors}
    def mat(self, name):
        t = self.by[name]
        dims = [int(v) for v in t.shape]
        _, tb = gguf.GGML_QUANT_SIZES[t.tensor_type]
        v = np.asarray(gguf.quants.dequantize(np.asarray(t.data).reshape(-1, tb), t.tensor_type), dtype=np.float32)
        return v.reshape(dims[::-1]), t.tensor_type.name

torch.serialization.add_safe_globals([TorchVersion])
payload = torch.load(AXIS, map_location='cpu', weights_only=True)
by_target = {k: np.asarray(v.numpy(), dtype=np.float32).reshape(-1) for k, v in payload['axes_by_target'].items()}

base = Reader(BASE)
out = {'base': BASE, 'base_sha256': sha(BASE), 'axis_file': str(AXIS), 'axis_sha256': sha(AXIS),
       'artifacts': {}}
for art, path in ARTS.items():
    R = Reader(path)
    rows, ctrl = [], []
    work = []
    for tgt, u in by_target.items():
        layer = int(tgt.split('.')[2])
        if tgt.endswith('mlp.down_proj.weight'):
            work.append((f'blk.{layer}.ffn_down.weight', 'ffn_down', u))
        elif tgt.endswith('self_attn.o_proj.weight'):
            work.append((f'blk.{layer}.attn_output.weight', 'attn_output', u))
    cu = next(u for u in by_target.values() if u.size == 2560)
    work += [(c, 'control', cu) for c in CONTROLS]
    for name, cls, u in work:
        M, tm = base.mat(name)
        N, tn = R.mat(name)
        if u.size == M.shape[0]:
            cp, cn, side = u @ M, u @ N, 'out_side'
        elif u.size == M.shape[1]:
            cp, cn, side = u @ M.T, u @ N.T, 'in_side'
        else:
            raise SystemExit(f'axis {u.size} matches neither side of {name} {M.shape}')
        keep = np.abs(cp) > 1e-3 * np.abs(cp).max()
        r = cn[keep] / cp[keep]
        med = float(np.median(r))
        row = {'target': name, 'class': cls, 'dtype_base': tm, 'dtype_artifact': tn,
               'ratio_median': round(med, 6), 'realised_factor': round(1 - med, 6),
               'ratio_p05': round(float(np.percentile(r, 5)), 6), 'ratio_p95': round(float(np.percentile(r, 95)), 6),
               'axis_side': side, 'ratio_min': round(float(r.min()), 6), 'ratio_max': round(float(r.max()), 6),
               'cols_edited_gt_half': round(float(np.mean(np.abs(1 - r) > 0.5)), 4), 'cols': int(keep.sum())}
        (ctrl if cls == 'control' else rows).append(row)
        print(json.dumps(row), flush=True)
        del M, N
    out['artifacts'][art] = {'sha256': sha(path), 'targets': rows, 'controls': ctrl}
    for cls in ('ffn_down', 'attn_output'):
        sel = sorted(r['realised_factor'] for r in rows if r['class'] == cls)
        print(json.dumps({'artifact': art, 'class': cls, 'n': len(sel),
                          'realised_factor_median': round(float(np.median(sel)), 4),
                          'min': round(sel[0], 4), 'max': round(sel[-1], 4),
                          'ratio_median_range': [round(min(r['ratio_median'] for r in rows if r['class'] == cls), 4),
                                                 round(max(r['ratio_median'] for r in rows if r['class'] == cls), 4)]}), flush=True)
    del R
Path('/tmp/rdo/sweep_report.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print('DONE')
