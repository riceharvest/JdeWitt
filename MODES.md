# Projection modes: norm-preserving, null-space, winsorized, round-trip checked

Four options on the rank-k / RDO apply path, each proven on a synthetic tensor and on the
repo's shipped loop fixture. **All four are off by default, and a flags-off run is
byte-identical to the base commit** — measured, not asserted (see §5).

Two further opt-in modes — **MPOA** (`--mpoa`) and **biprojection** (`--biproject-basis`,
`--biproject-derive`) — are specified in `MPOA.md`.

Module: `jdewitt/projections.py`. Check script: `scripts/projection_modes_check.py`
(28 checks, 0 failures). No model, no GPU, no network: the numbers below come from numpy,
the repo's own quant codecs, and `verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q4_K_M.gguf`.

```
$ JDEWITT_MODES_BASELINE=/path/to/base python scripts/projection_modes_check.py --human
28 passed, 0 failed
$ ruff check jdewitt scripts
All checks passed!
```

The byte-identity check needs the pre-change tree named, and refuses to run without it
(a gate that cannot fail is not a gate):

```
$ JDEWITT_MODES_BASELINE=/path/to/base-checkout python scripts/projection_modes_check.py
$ JDEWITT_MODES_BASELINE_REF=2b5236b python scripts/projection_modes_check.py
```

With neither set the check reports `identical: null` and **fails**; comparing against `HEAD`
would compare the change with itself and pass vacuously. Run against the base tree, the
result is 28 passed, 0 failed.

## Flag names (exact)

| flag | values | module option |
|---|---|---|
| `--norm-preserve` | `frobenius` \| `row` | `ProjectionModes(norm_preserve=...)` |
| `--norm-tolerance` | float in (0,1), default `1e-3` | `norm_tolerance` |
| `--protect-basis` | path to `.npy` or `.pt`, `(p, width)` row-orthonormal | `protect` |
| `--protect-key` | key inside a `.pt` basis file | — |
| `--winsor-quantile` | float in (0,1], e.g. `0.9` | `winsor_quantile` |
| `--roundtrip-check` | store_true | `projections.roundtrip_report(...)` |
| `--axis-space` | `output` (default) \| `input` — which side the protected basis lives on | — |

Available on both `jdewitt edit` and `jdewitt edit-quantized`. Omitting all of them passes
`modes=None` to the writer, which takes the *literal* pre-existing code path
(`ggufio.axis_delta`) and emits no `projection_modes` key at all.

One combination is refused by design: `--norm-preserve row` together with `--protect-basis`
(see §1).

## 1. Norm-preserving (`--norm-preserve`)

The plain removal is `W <- W - D^T D W`. It shortens every row it touches, so the tensor's
Frobenius norm drops — measured at **8.574e-3 relative** on a seeded 48×32 tensor.

`--norm-preserve frobenius` restores `||W||` to the stated tolerance; `--norm-preserve row`
restores each row's norm.

| quantity | synthetic 48×32 | loop fixture (4 weight tensors, Q6_K) |
|---|---|---|
| plain relative norm drop | 8.574e-3 | — |
| preserved relative deviation | **5.332e-8** (tol 1e-3) | **2.230e-10** (tol 1e-3) |
| worst per-row deviation (`row` mode, 48 rows, rank 3) | **2.869e-9** | — |
| removal retained vs plain (`‖δ‖` ratio) | 1.0022 | — |

The tolerance is a **gate, not a label**: `--norm-tolerance 1e-12` — which the float32
cast cannot hold — raises `NORM_TOLERANCE` and nothing is written.

**`row` and `--protect-basis` are refused together** (`NORM_TOLERANCE`). That is geometry,
not a tuning failure: an output-space subspace `Q` mixes rows (`QW` combines all 48 output
rows into 3), so rescaling row *i* by `f_i` moves `Q·edited` by `(f_i − 1)·Q·W[i]` for every
row — measured **1.18e-2 relative** with an orthogonal `Q`. No per-row factor keeps the
protected readout fixed, so the pair cannot hold its own tolerance. `frobenius` is the
combination that works, because it is one scalar and inside the complement it leaves the
readout exactly unchanged.

### The one non-obvious correction, and why

Rescaling the whole edited tensor by `f = ||W||/||W+δ||` **cannot coexist with the
null-space constraint**. It makes `δ' = fδ + (f−1)W`, and `(f−1)Q W ≠ 0` for any `f ≠ 1`,
so the rescale re-injects exactly the leakage the constraint just removed — measured at
**6.7e-2 absolute** on the combined-mode synthetic case.

Nor does scaling the delta alone work: the other root of `‖W + aδ‖ = ‖W‖` is
`a = -2⟨W,δ⟩/‖δ‖²`, which restores the norm by **reversing** the removal. That is not a
removal.

The correction that holds both claims is a rescale **inside the protected complement**:
with `Qδ = 0`, `Q·edited = QW`, so scaling only `P_perp(edited)` up to `‖P_perp W‖` gives

```
‖QW‖² + s²‖P_perp(edited)‖² = ‖QW‖² + ‖P_perp W‖² = ‖W‖²
```

The direction is still zeroed; only the surviving complement's scale moves. Combined-mode
result: relative norm deviation **5.330e-8** with protected leakage **2.195e-8 absolute**.

## 2. Null-space constraint (`--protect-basis`)

Given an orthonormal `Q` (p, width) — e.g. the top-p SVD directions of a capability
corpus — the removal basis loses its protected component and is re-orthonormalised:

```
A_perp = orthonormalise( A - (A Qᵀ) Q )
δ      = -s · A_perpᵀ (A_perp W)
```

Leakage is measured **both ways**, so the number is a comparison and not a claim:

| quantity | plain removal | constrained | reduction |
|---|---|---|---|
| protected energy, absolute (`‖Qδ‖`, 48×32, axis 3 % inside `Q`) | 0.153067 | **3.177e-8** | 4.818e+06× |
| protected energy fraction of `δ` | 0.030000 | **0.0** | — |
| protected readout change (`‖Qδ‖ / ‖QW‖`) | 0.020010 | **0.0** | — |
| input-space variant (`‖δQᵀ‖`) | 0.242745 | **3.655e-8** | 6.64e+06× |
| removal energy kept vs plain | 1.0 | **1.0023** | — |

Refusals (each with a stable `code`, so a caller branches on the code and not on text):

* `PROTECT_CANCELS_EDIT` — the removal basis lies inside `Q` (retained length below
  `1e-3`). A protected subspace that contains the direction means the constraints
  contradict; shipping an empty edit that claims removal is the failure this refuses.
* The retained fraction and the number of dropped directions are reported
  (**0.9995 retained, 0 dropped, 3 kept** on the rank-3 case), so a partial cancellation
  is visible rather than rounded into "rank k".

Trap found while building this: a *relative* SVD rank test cannot see a fully-cancelled
block — its largest singular value is its own rounding noise. The module uses a
Frobenius retained-length ratio for the gate and an absolute singular-value floor
(`SPAN_FLOOR`) for the survivor rank, which is why the contradiction case refuses.

## 3. Winsorisation (`--winsor-quantile`)

The fitted delta's outlier coordinates are clipped at the stated quantile of `|δ|` before
the writer sees them.

| quantity | synthetic 48×32, q = 0.9 |
|---|---|
| clip fraction | **0.10026** (expected 1 − q = 0.1) |
| threshold | 0.447182 |
| max `|δ|` after clipping | 0.447182 (= threshold) |
| `cos(clipped, raw)` | **0.9730** |
| delta norm ratio | 0.84902 |

On the fixture, all four tensors clip **0.100006** of coordinates — the quantile is
honoured per tensor.

Two honesty points:

* The clip fraction describes the **winsoriser**; the shipped delta may differ, because
  clipping is not aware of the protected subspace and leaks back into it. With `--protect-basis`
  active the clipped delta is **re-projected** onto the complement, and the report says so
  (`reprojected_after_clip: true`). Without that, combined mode leaked **6.7e-2**.
* `cos(clipped, raw)` is reported because winsorising that changed the *direction* would be
  a different edit, not a safer one.

## 4. Quantization round-trip (`--roundtrip-check`)

After `--apply`, re-read the shipped file, re-encode the intended float tensor with **the
codec the shipped file actually stores**, decode it, and report two separate things:

* `max_abs_error` / `cos` / `cos_change` / `snr` — the **codec's** loss.
* `writer_max_deviation` — shipped bytes against that same re-encode. **0.0 when the
  writer landed exactly the edit this checker recomputed**, which is the field that
  indicts the writer rather than the grid.

| quantity | synthetic (Q8_0) | synthetic (Q4_0) | loop fixture (Q6_K) |
|---|---|---|---|
| max abs error | 0.012556 | 0.271018 | **0.075952** |
| rms error | 0.005109 | — | — |
| cos(realized δ, intended δ) | **0.999746** | 0.940534 | **0.969345** (min) |
| cos change | 2.540e-4 | — | **0.030655** (max) |
| `writer_max_deviation` | — | — | **0.0** |

The coarse-codec check is the falsifier: Q4_0 reports a *worse* cos and a *larger* error
than Q8_0 on the same edit, so the instrument can see a codec losing an edit.

`--roundtrip-check` on the apply path also **refuses to ship** when
`writer_max_deviation > 1e-4`, deleting the candidate. The floor is deliberately on the
writer, not on the codec: a floor on `max_abs_error` would reject every coarse type for
being coarse (Q6_K lands 7.6e-2 from the float value on this fixture) and force an edit
nobody measured.

## 5. Default behaviour is unchanged — proven, not asserted

| check | result |
|---|---|
| `project_with_modes(..., ProjectionModes())` vs `ggufio.axis_delta` | **bitwise equal** |
| `modes=None` vs `axis_delta`, and the input tensor not mutated | **bitwise equal, unchanged** |
| flags-off run emits any `projection_modes` key | **0 of 4 tensors** |
| flags-off artifact vs the **base commit's own writer** (detached worktree) | **byte identical**, 397 408 bytes, sha `bc0a95970aec980e` |
| untouched tensors, flags-off | **2 checked, 0 moved** |
| untouched tensors, modes on | **2 checked, 0 moved** |
| same codec, modes off vs on | **4 of 6 tensors differ** (the mode arithmetic is the only cause) |
| protect = whole fitted row space (via the CLI) | **`PROTECT_CANCELS_EDIT`, no file on disk** |

The base-commit comparison is the load-bearing one: a same-tree re-run would only prove
determinism. It rebuilds the identical edit with the pre-change writer in a `git worktree`
and diffs the bytes.

## Order of operations (fixed)

```
protect  ->  delta  ->  winsorise  ->  norm-preserve
```

Norm preservation runs **last** because it is the mode with an exactness claim, and a claim
made before the last mutation is not a claim about the shipped tensor. Every mode composes;
the arithmetic is float64 internally and returns float32.

## Verified on the real command path

Both apply paths were exercised through the actual CLI, not only through the module:

```
$ python -m jdewitt.cli edit-quantized --gguf <loop-fixture> --records <fit.pt> --rank 2 \
    --norm-preserve frobenius --protect-basis <top4.npy> --winsor-quantile 0.9 \
    --roundtrip-check --out <edited>.gguf
```

produces `roundtrip.writer_max_deviation = 0.0`, `roundtrip.min_cos = 0.969551`,
per-tensor `norm.relative_deviation = 1.38e-10`, `leakage.energy_fraction_constrained = 0.0`,
`winsor.clip_fraction = 0.100006`, and `untouched.verified = true` (2 tensors checked).

## Limits, stated plainly

* The loop fixture is seeded Gaussian noise (hidden 256, 2 layers), so its 6-bit codec is
  the binding constraint on delivered cos (0.9799 flags-off), not the axis. These numbers
  prove the **apply path and the arithmetic**; they say nothing about refusal removal or
  capability retention, which need the gated model runs.
* The protected basis in the fixture check is a random orthonormal block of the artifact's
  width, not a real capability-corpus SVD. The constraint's arithmetic and its measurement
  are what is proven; whether top-p of a given corpus is the right subspace is a separate,
  model-side question.
* 1-D tensors (a sibling bias) always take the plain projection — a bias has one axis, and
  the report says so per tensor (`plain_projection`) rather than silently applying a
  subspace that cannot exist.
* `--repair renorm` and `--norm-preserve` are the same claim made two ways. When a norm
  mode is active the mode wins and `repair` does not rescale on top, which would break the
  tolerance the mode just certified.
