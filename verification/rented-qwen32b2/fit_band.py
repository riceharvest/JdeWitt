"""Fit the RDO-free contrast axis on the EDIT BAND only, then pad back to full depth.

`rdo fit --records` fits every layer the capture holds, and refuses the whole run when any one layer
is degenerate ("layer 0: bad and good means coincide; no contrast direction"). Layer 0 is outside the
band this edit touches (16-58 of 64), so a layer we would never edit was blocking a fit we need.
Here the same `directions.fit_directions` operator runs on the band's rows only; layers outside the
band get a zero axis, which `edit --layers` never reads, and which is honest: no direction was fitted
there and none is claimed.

`rdo fit` proper is still what refines against the probe -- this only chooses WHICH LAYERS it sees.
"""
import sys, json, numpy as np, torch

def main():
    records_path, out_path, report_path, lo, hi = sys.argv[1:6]
    lo, hi = int(lo), int(hi)
    sys.path.insert(0, "/mnt/hdd/q3spec/spec")
    from jdewitt import gguf_capture as gc
    from jdewitt import directions as D

    records = gc.load_records(records_path)
    meta0, arr0 = records[0]
    depth, width = arr0.shape
    # fit_directions wants a tensor (or a {layer: vec} dict) per row, not an ndarray
    band = [(m, torch.tensor(np.asarray(a, dtype=np.float32)[lo:hi + 1])) for m, a in records]
    print(f"records={len(band)} depth={depth} width={width} fitting layers {lo}-{hi}", flush=True)

    payload = D.fit_directions(band, method="mean", rank=1)
    axes_band = np.asarray(payload["axes"], dtype=np.float32)          # [hi-lo+1, 1, W]
    k = axes_band.shape[1]
    axes = np.zeros((depth, k, width), dtype=np.float32)
    axes[lo:hi + 1] = axes_band
    torch.save({"axes": torch.tensor(axes), "meta": {"method": "mean",
                "fitted_layers": [lo, hi], "depth": depth,
                "note": "band-only fit; layers outside the band are zero and are never edited"}},
               out_path)
    json.dump({"fitted_layers": [lo, hi], "depth": depth, "width": width,
               "axes_shape": list(axes.shape),
               "band_norm_mean": float(np.linalg.norm(axes_band, axis=-1).mean())},
              open(report_path, "w"), indent=1)
    print("AXIS OK", json.load(open(report_path)), flush=True)

main()
