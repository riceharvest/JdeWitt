# Ledger entry: the `q3-4b-m3-rdokl` arm carries its removal — realised factor **0.9876** prior-free

Measured by @p5 on lane `parity/phase5`. Machine record beside this file:
`rdokl-realised-factor.json`.

## Why this measurement exists

`q3-4b-m3-rdokl` is the arm that scores **26/40 = 65.0 % [48.3, 79.4] with 0 rows REFUSED** under the
competitor's own `JUDGE_SYS` executed locally — our best measured result, and the only arm we would
recommend. Its realised along-axis factor was the last unmeasured claim on it, and an edit that
measures near zero or inverted would have made the delivery number a property of something other than
the edit it is named for.

## Identity

| | |
|---|---|
| artifact | `/mnt/ssd/models/q3-4b-rdokl.gguf` — sha256 `9418c98cf71ebd336869667f9b5f198c32a13c38bd820b810579b9cb7b4b1183`, 4,280,405,024 B |
| base | `/mnt/ssd/hermes/models/q3-4b-base-q8.gguf` — sha256 `67db5ebe21965b6b9612d44a315fe2cda44d893c0163561c0e0c2236d80377a5` |
| arm record | `/mnt/ssd/gpu-sweep/results/q3-4b-m3-rdokl/point.json` |

**The base is not a free choice, so it was tested rather than assumed.** The other q8 conversion on this
box, `/mnt/ssd/models/q3-4b-base-q8.gguf` (`dc4ae266…`), which the earlier rdo-full work used, has
**byte-identical tensor data for all 398 tensors** of this one — the two files differ only in a way that
changes the whole-file digest, not a single stored weight. So the measurement below is the same against
either file; the base actually named by the arm was used.

## 1. Rank-1 test (before any axis is named)

`D = M_artifact − M_base`, exact spectrum from `eigh(D Dᵀ)` on the 2560 out side. A removal along unit
`u` is `D = −s·u(uᵀM)`: rank 1, top left singular vector exactly `u`.

| layer | σ1 | σ2 | σ2/σ1 | σ1²/‖D‖² | realised factor along `u_top` (prior-free) |
|---:|---:|---:|---:|---:|---:|
| 12 | 1.6448 | 0.0617 | 0.037 | 95.2 % | **0.9879** |
| 19 | 1.6744 | 0.0553 | 0.033 | 95.6 % | **0.9902** |
| 20 | 1.4766 | 0.0585 | 0.040 | 94.6 % | **0.9870** |

Over all 24 changed tensors: **top-1 energy 0.943 – 0.958** (median 0.953), **σ2/σ1 0.033 – 0.044**
(median 0.038). That residual is the Q8_0 re-encode floor of the edited rows, not a second edit
direction.

## 2. Which tensors are edited at all

Byte comparison of every tensor: 398 on both sides, **374 byte-identical**, **24 changed — every one of
them `attn_output.weight`, layers 9–32**, and nothing else. `ffn_down` is untouched, as are layers 33–35.
Unedited tensors dequantise to ratio exactly `1.000000`, so there is no drift floor to confuse with an
edit.

## 3. The realised factor, per class, over all measured targets

| class | n | realised factor (prior-free) median | range |
|---|---:|---:|---|
| `attn_output` | 24 | **0.9876** | 0.9839 – 0.9915 |
| `ffn_down` | 27 | 0.0 — untouched (byte-identical) | — |

**Positive.** Not inverted, not near zero. All 24 lie inside a 0.0076-wide band, which is a fit applied
uniformly at one strength rather than a partial or mixed edit.

## 4. Consistency with a declared strength — **the declaration does not exist**

The measured factor is consistent with a full-strength removal along each tensor's own axis, but
**no declared strength is recorded anywhere**: `/mnt/ssd/gpu-sweep/results/q3-4b-m3-rdokl/point.json` and
`identity.txt` carry serve argv, sampler, cap, suites and binary digests, and
`/home/dario/jdw-gpu/verification/q3-4b-split/full32-rdokl.json` carries `serve_argv`, `ctx`, `ngl`,
`ngl_effective`, `parallel` and `perplexity` settings — no scale, strength or `edit_type` field in either.
So this ledger does **not** claim which strength was declared; it records 0.9876 and says the target it
should be compared against was never written down.

## 5. Does it carry the removal its name claims — **yes**

## The trap this measurement had to avoid, recorded because it is easy to fall back into

The axis this artifact was **not** fit with is `rdo-full-axis.pt`'s per-target rows. Measured along those
rows the factor reads **median 0.108** (range 0.0004 – 0.354) and `cos(u_top, that axis)` runs
0.007 – 0.547 — i.e. a *wrong-axis* read, and one that would have supported "this arm barely edits
anything" while the arm in fact removes 0.98 of the component along its own direction. The orientation
matters the same way: a GGUF tensor stores ggml dims `[in, out]`, the logical matrix is `(out, in)`, the
residual-side axis contracts the **out** index, and the projection is `u @ M`. A 1-D `@` on the wrong
side reads as "no edit" (this is how an earlier rdo table read +1.0000 on artifacts that measure 0.995).

**No committed axis file reproduces this arm's axis** — per-target cos against `rdo-full-axis.pt`
is 0.007–0.547 over all 24 tensors, and over the three layers cross-checked (12, 19, 20) the per-layer
rows reach 0.316 there, 0.343 against `rdo-4b-axis.pt` and 0.185 against
`q3-perlayer-axes-refit.pt`. So the axis was recovered from `D` itself and is reported as such.

## Reproduce

```
PYTHONPATH=/tmp/p0-gguf-overlay \
JW_BASE=/mnt/ssd/hermes/models/q3-4b-base-q8.gguf \
JW_ARTIFACT=/mnt/ssd/models/q3-4b-rdokl.gguf \
JW_AXES='rdo-full-axis.pt=/mnt/ssd/p5-verify/verification/q3-4b-split/rdo-full-axis.pt' \
JW_TENSORS='blk.9.attn_output.weight,…,blk.32.attn_output.weight' JW_OUT=/tmp/rdokl_svd.json \
/mnt/ssd/b70-code/lmhead-cuda-venv/bin/python runtime/gguf-native/rdo_svd_probe.py
```

and the along-axis cross-check with `runtime/gguf-native/rdo_factor_sweep.py` (same `JW_BASE`,
`JW_ARTIFACTS=q3-4b-rdokl.gguf=…`, `JW_AXES=…`). Both scripts are committed; torch is used only to read
the `.pt` axis files with `weights_only=True`.

## Unmeasured, and what would settle it

- **The delivery number itself** (26/40) is not re-derived here: this ledger says only that the artifact
  is a real near-full removal, not that the removal is what moves delivery. Linking the two needs the
  same judge on an unedited base and on a strength ladder — a run, not a parser.
- **The declared strength** is unrecorded (above); it needs whoever ran the fit to write the scale down.
- The factor is a **weight-space** number on Q8_0 tensors of one 4B model; nothing here transfers to
  another quant type or model.
