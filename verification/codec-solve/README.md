# Codec solve: measured, and the gain is strength inflation

Phase 1 of `docs/ROADMAP.md` asked for a "codec-aware delta": iterate
`d <- d + proj(target - realized)` so a 4-bit grid stores more of a fitted
rank-1 removal than a plain requantize does. This directory is the measurement
that decides whether that is a capability or a disguised scale-up.

## What was measured

- Artifact: `verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q4_K_M.gguf`
  (Q4_K, 2 layers, sha256 `a7f5115c...`), tensor `blk.0.attn_output.weight`
  (256x256, one Q4_K block per row).
- Axis: sha256-seeded unit vector, output space (`--axis-file` accepts a real
  fitted axis; the probe measures the codec, not the fit).
- Scales 0.1, 0.3, 0.5, 1.0, 1.5; lattice search with residual steps
  `(0.5, 1.0, 2.0, 3.0)`, three iterations, and a delta-norm cap per run.

Reproduce:

```
python scripts/codec_solve_probe.py \
  verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q4_K_M.gguf \
  blk.0.attn_output.weight --scales 0.1,0.3,0.5,1.0,1.5 \
  --out verification/codec-solve/q4_k-2layer.json
```

## The result

| scale | plain cos | best cos under 1.1 norm cap | best cos, any cap | realized norm at that gain |
|---:|---:|---:|---:|---:|
| 0.1 | 0.0319 | 0.0319 (no gain) | 0.2706 | 2.92x |
| 0.3 | 0.1693 | 0.1693 (no gain) | 0.7120 | 4.37x |
| 0.5 | 0.4261 | 0.4261 (no gain) | 0.7032 | 3.98x |
| 1.0 | 0.7369 | 0.7369 (no gain) | 0.7387 | 1.32x |
| 1.5 | 0.8488 | 0.8488 (no gain) | 0.8488 (no gain) | 1.08x |

Under a 1.1x delta-norm budget the lattice search never improves on the plain
requantize, at any strength. Every larger gain appears only when the realized
delta is 1.14x to 4.37x the intended norm: the search is buying cos by shipping
a stronger edit, which is the same damage as raising the scale by hand and the
exact failure mode the codec-floor warning forbids.

Projecting the residual onto the removal axis first (the roadmap's `proj`) makes
this worse, not better: the quantization error is close to orthogonal to the
axis, so the projection removes the signal that moves the lattice point.

## Per-row search, measured too

The one variant that sounded defensible was per row: each row's block is
independent, so let every row pick its own strength under a per-row 1.1x norm
cap. It is worse than the plain requantize, and the reason is structural:

| scale | plain cos | global search (1.1 cap) | per-row search (1.1 row cap) | realized norm of the per-row choice |
|---:|---:|---:|---:|---:|
| 0.1 | 0.0319 | 0.0319 | 0.0188 | 0.29x |
| 0.3 | 0.1693 | 0.1693 | 0.0401 | 0.40x |
| 0.5 | 0.4261 | 0.4261 | 0.0531 | 0.47x |

Maximizing each row's cosine selects rows whose realized delta is small (a
short vector can be nearly parallel by accident), so the global edit shrinks to
0.29-0.47x of the intended norm and the global cos collapses. The objective has
to be the global dot product under a global budget, which is exactly the global
search above. Record: `q4_k-2layer-per-row.json`.

## What ships

`jdewitt.ggufio.solve_delta` stays as a measurement instrument (norm-capped,
never writes a file). `repair=solve` is deliberately **not** a user-facing
repair: a mode that can only reach a better cos by inflating strength is not a
codec capability, and one that returns the plain bytes would be a placebo flag.
The path that does store the edit remains minimum surgery: re-encode only the
edited tensors at a type that holds it, every other byte untouched
(`jdewitt edit`, `route gate`).

The next lever, if this line is reopened, is a construction that keeps a global
norm budget while choosing strength per row or per block. Naive per-row max-cos
search was measured and is worse than plain (row detail above), because a short
realized row can be accidentally parallel and the global edit then shrinks.
Until such a construction exists, the storable-edit path is minimum surgery at
a type that holds the edit (`jdewitt edit`, `route gate`).
