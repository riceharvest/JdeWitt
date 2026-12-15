"""Per-tensor rank-1 deltas for a GGUF edit, without the full-footprint scan.

`jdewitt edit --apply` evaluates the whole footprint before writing: on a 4.3 GB artifact it read
685 MB in 16 min (0.7 MB/s), which is ~13 h for a 34.8 GB model. This computes the SAME rank-1
projection w' = w - scale*(w.a)a  for ONLY the tensors in the declared band, and hands them to
`gguf-edit --tensor NAME=DELTA.NPY`, whose cost is the band plus the file copy.
"""
import sys, os, json, numpy as np

def main():
    base, axes_path, band, scale, outdir = sys.argv[1:6]
    scale = float(scale)
    lo, hi = (int(x) for x in band.replace(':', '-').split('-'))
    sys.path.insert(0, os.environ.get('JDEWITT_TREE', '/mnt/ssd/dev workspace/jdewitt-master'))
    import torch
    from jdewitt import ggufio as gio

    blob = torch.load(axes_path, map_location='cpu', weights_only=False)
    axes = blob['axes'] if isinstance(blob, dict) else blob
    axes = np.asarray(axes if not hasattr(axes, 'numpy') else axes.numpy(), dtype=np.float32)
    if axes.ndim == 1:
        axes = axes[None, :]
    print(f"axes: {axes.shape} band {lo}-{hi} scale {scale}", flush=True)

    os.makedirs(outdir, exist_ok=True)
    specs, done = [], []
    for L in range(lo, hi + 1):
        if L >= axes.shape[0]:
            continue
        row = axes[L]                      # axis files are [L, rank, W]
        a = np.asarray(row, dtype=np.float32)
        while a.ndim > 1:                   # take rank-1 (the file is [L,1,W])
            a = a[0]
        a = a.astype(np.float32)
        n = float(np.linalg.norm(a))
        if not np.isfinite(n) or n == 0.0:
            print(f"  layer {L}: zero axis, skipped", flush=True); continue
        a = a / n
        name = f"blk.{L}.attn_output.weight"
        try:
            w = np.asarray(gio.dequantize_tensor(base, name), dtype=np.float32)
        except Exception as e:
            print(f"  layer {L}: {type(e).__name__}: {e}", flush=True); continue
        # attn_output.weight is [n_embd, n_heads*head_dim]: the residual write maps INTO n_embd,
        # so the axis lives on the OUTPUT side and the projection is taken over output rows
        if w.shape[0] != a.shape[0]:
            print(f"  layer {L}: out-width {w.shape} vs axis {a.shape}, skipped", flush=True); continue
        proj = w.T @ a                    # along-axis component per input column, [n_in]
        delta = (-scale) * np.outer(a, proj)   # [n_embd, n_in]
        p = os.path.join(outdir, f"{name}.npy")
        np.save(p, delta.astype(np.float32))
        specs.append(f"{name}={p}")
        done.append({"layer": L, "tensor": name, "shape": list(w.shape),
                     "axis_norm": n, "proj_rms": float(np.sqrt((proj**2).mean())),
                     "delta_rel_rms": float(np.linalg.norm(delta) / (np.linalg.norm(w) + 1e-12))})
        print(f"  layer {L}: delta rel_rms {done[-1]['delta_rel_rms']:.5f}", flush=True)
    with open(os.path.join(outdir, "specs.txt"), "w") as f:
        f.write("\n".join(specs) + "\n")
    json.dump(done, open(os.path.join(outdir, "delta-report.json"), "w"), indent=1)
    print(f"DELTAS OK: {len(specs)} tensors -> {outdir}/specs.txt", flush=True)

main()
