# Direction extraction: `fit --method`, per-kind selection, and `fit select`

Competitors (OBLITERATUS) ship mean-difference, contrast SVD, PCA and whitened
extraction as four named, documented methods over captured activations; jdewitt's fit
path had the math (`spanfit.per_layer_axes`, `per_layer_subspace`,
`per_layer_subspace_whitened`) but the methods, the per-kind split and the selection step
were not a stable interface. `jdewitt fit` is that interface: one command, four methods,
per-target kinds, one axis file with provenance, and `fit select` to rank directions by
their measured effect on a held split of the same capture.

Nothing here needs a model, a GPU or a served token. Every number below comes from a
synthetic capture with a planted answer, or from the repository's loop fixture GGUF
(`verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q4_K_M.gguf`,
2 blocks, width 256, Q4_K).

## 1. The interface

```sh
# fit an axis (default: the published rank-1 mean difference)
jdewitt fit --records records.pt --out axis.pt

# one of the four methods, rank-k
jdewitt fit --records records.pt --out axis.pt --method whitened --rank 2 --shrinkage 0.05

# per-kind fit (only when the capture tags rows with a module kind)
jdewitt fit --records records.pt --out axis.pt --method svd --rank 2 --kinds attn,mlp

# rank the fitted directions by measured effect on a held split, write the chosen subset
jdewitt fit select --axis axis.pt --records records.pt --out chosen.pt \
    --held-fraction 0.3 --target-share 0.9

# then the published merge path consumes either file unchanged
jdewitt spanfit build --gguf-in art.gguf --in-place --axes chosen.pt --gguf-targets auto
```

`python -m jdewitt.directions fit ...` is the same command through a second front door (the
parser is registered once in `jdewitt/directions.py::add_parser`).

Options that change the fit: `--method`, `--rank`, `--shrinkage` (whitened), `--epsilon`
(whitened), `--max-condition` (whitened), `--label-bad`, `--label-good`, `--kinds`.
`--gguf` only shapes the printed `next` line; it never loads the artifact.

## 2. The math

Let `B_L` be the `[n_bad, W]` block of refusal rows at layer `L` and `G_L` the
`[n_good, W]` block of harmless rows. `m_b = mean(B_L)`, `m_g = mean(G_L)`.

**`mean`** — the published axis.

```
d = (m_b - m_g) / ||m_b - m_g||,           one direction per layer
```

Implementation is `_fit_block(method="mean")`; a test asserts it equals
`spanfit.per_layer_axes` bit for bit (max abs diff `0.0`).

**`svd`** — top-k right singular vectors of the contrast matrix, each sign-aligned to the
layer's mean difference so removing the row reduces the refusal side:

```
X = B_L - m_g                              [n_bad, W]
X = U S Vᵀ                                 economy SVD
D = Vᵀ[:k],  row_i ← -row_i  when  row_i · mean(X) < 0
```

`singular_values[L] = S[:k]`. Maximises the *variance of the contrast*.

**`pca`** — top-k right singular vectors of the mean-centred **refusal cloud**. No harmless
row enters, so it is the principal subspace of what refusal activations *are*:

```
X = B_L - m_b
D = Vᵀ[:k] from X = U S Vᵀ,  sign-aligned to m_b
```

**`whitened`** — the good-side covariance becomes the metric:

```
C       = (1 - s) · cov(G_L) + s · (trace(C)/W) · I          s = --shrinkage
C^{-1/2} from the thin SVD of the centred good rows (no [W, W] operator is formed)
X_w     = X · C^{-1/2},   X = B_L - m_g
D_raw   = C^{-1/2} · Vᵀ[:k]                        (map the chosen span back)
D       = modified Gram-Schmidt(D_raw)             (orthonormal in the ORIGINAL space)
```

Whitening rescales each axis by its own harmless spread, so a direction the good side
wanders along is discounted instead of outranking the refusal direction. The basis is
orthogonal in whitened space, not in the original space, and removal subtracts in the
original space — hence the explicit Gram-Schmidt. Rows are then unit-normalised and
sign-aligned to `mean(X)`.

**Epsilon and the condition number.** `C^{-1/2}` has no upper bound: a direction the good
rows never use has eigenvalue 0. Two floors lift the spectrum before the inverse square
root, exactly as the published whitened fit does (`spanfit._whitener`, reused here, not
re-implemented):

```
floor_abs = max( λ_max · ε_rel ,  (trace(C)/W) / 2² ,  1e-30 )
           = max( λ_max · --epsilon , gain-cap bound , 1e-30 )

C^{-1/2} acts as  (λ_i + floor_abs)^{-1/2}  on each right singular direction,
           and as  (λ_flat + floor_abs)^{-1/2}  on the orthogonal complement,
           λ_flat = s · trace(C)/W
```

`--epsilon` (default `1e-6`) is the *relative* floor; the second term is the gain cap the
published fit already applies (`_WHITEN_GAIN_CAP = 2.0`, so a dead column is amplified at
most twice as hard as a direction of average variance). The axis file records, per layer:

| field | meaning |
|---|---|
| `epsilon_rel` | the `--epsilon` value |
| `epsilon_abs` | the floor actually added (the max above) |
| `lambda_max`, `lambda_min` | shrunk covariance spectrum ends (`lambda_min` is the flat value) |
| `kappa` | condition number `(λ_max + floor) / (λ_flat + floor)`; above `--max-condition` (default `1e12`) the layer **refuses** |
| `eigengain_min`, `eigengain_max` | `(λ + floor)^{-1/2}` on the extreme eigendirections |
| `gain_min`, `gain_max`, `gain_spread` | the realised gain of each standard-basis row, computed without forming `[W, W]` |

The gain spread is the same quantity `spanfit`'s diagnostic probes with `apply(eye)`, derived
algebraically: `||A e_i|| = sqrt(inv_flat² + Σ_j V[j,i]² (inv_j - inv_flat)²)`.

**Reused guards, not new ones.** Every method runs `spanfit._refuse_degenerate_contrast`
first: a layer whose `m_b - m_g` does not clear `1e-3 ×` the sides' pooled per-coordinate
spread raises `DirectionRejected` naming the layer, the measured norm and the floor. A
contrast fitted from noise unit-normalises to a vector structurally indistinguishable from a
real axis, and then gets written; the guard is the difference between a refusal and a
silently fabricated direction.

**Rank.** `--rank` is clamped to the geometry (`min(n_bad, W)`; `min(n_bad - 1, W)` for PCA,
whose centred cloud has one fewer degree of freedom) and the clamp is reported as
`provenance.rank.requested / .effective / .clamped`. `--rank < 1` refuses.

## 3. Per-kind selection (attn / mlp)

`--kinds attn,mlp` says which residual-write projections the axis will be applied to. A
separate block is fitted **only when the capture's rows carry a matching module kind**
(`meta['module_kind']`, `meta['module']`, or a `meta['kind']` that names one):

* rows tagged → `directions_by_kind = {"attn": [L,k,W], "mlp": [L,k,W]}` and
  `provenance.kind_source = "records"`;
* rows untagged → one shared `axes` block and `kind_source = "shared"`. A capture with no
  kind provenance is *not* split on a guess: the split would be a different fit wearing the
  same name.

A spanfit/capture row labels its suite kind (`refusal`/`harmless`), which is not a
residual-write kind, so an ordinary capture is always the shared case. The two kinds are
fitted independently and are not the same fit: on the check fixture the planted attn and mlp
directions are recovered to cos `0.9995` / `0.9990` and the two fitted blocks differ by
`0.723` (max abs).

## 4. `fit select`: rank by measured effect on a held split

The capture is split deterministically — `sha256(seed:key)` against `--held-fraction`, key
`prompt_id` else row index — so the same capture and seed always produce the same file. If
the hash split would empty one side of a label, the split falls back to alternating rows per
label and the report says `balance_fallback: true`. Both sides must hold both labels or the
selection refuses.

On the **held** rows only, for each candidate direction `u` of each layer:

```
projection_share = ((m_b - m_g) · u)² / ||m_b - m_g||²        fraction of the label separation along u
kl_proxy         = max(0, KL(N(μ_b,σ_b) ‖ N(μ_g,σ_g)))        over the scalar projections on u
energy_share     = Σ z_b² / Σ ||x_b||²                        harmful energy the removal deletes
score            = kl_proxy · projection_share                the ranking key
```

Directions are taken greedily by descending score until the cumulative `projection_share`
reaches `--target-share` (default 0.9) or `--max-per-layer` binds. The chosen payload keeps
the input shape `[L,k,W]`, with unselected rows zero — the repository's "do not edit this
layer" convention, which `spanfit.build_merged` skips by name. A per-kind selection has no
single tensor, so it writes `axes_by_kind` and **withholds** `axes` rather than pretending
one of the two kinds is the whole set.

Claim limit, in the repository's terms: a selector ranks, the gates decide (METHODOLOGY
R2/R6). `fit select` measures a proxy on held capture rows. It does not serve a model,
generate a token or compute a served-model KL.

## 5. The axis file

```python
{
  'schema': 'jdewitt-directions-v1',
  'axes': tensor[L, k, W],          # the published merge shape (`spanfit build --axes`)
  'directions': same tensor,        # alias, for readers that name it this way
  'method': 'mean' | 'svd' | 'pca' | 'whitened',
  'ranks': [k, ...],
  'singular_values': [[s0, s1, ...], ...],   # per layer; the mean fit's is the contrast norm
  'kind_source': 'shared' | 'records',
  'directions_by_kind' / 'kind_ranks' / 'kind_singular_values':  # per-kind fits only
  'provenance': {
      'schema', 'method', 'definition', 'labels', 'rows' (bad, good, layers, width, total),
      'rank' (requested, effective, limit, clamped), 'kinds', 'kind_source',
      'shrinkage', 'epsilon' (relative + meaning), 'condition' (per-layer table above),
      'records_digest' (sha256 over every label/kind/prompt-id/float64 row),
      'created_at' (jdewitt.clock, JDEWITT_CLOCK pins it), 'clock',
      'consumes' ('spanfit build --axes ...'), 'claim_limit',
  },
}
```

`fit select` adds `'selection': {schema, method, criterion, split, held_digest, labels,
by_kind, claim_limit, created_at}`. Save returns the sha256 of the bytes written, so the
report names exactly the file it produced.

## 6. Measured recovery numbers

From `jdewitt fit --self-check` (16 checks, all pass; ~1.2 s, no records file, no model):

| check | measured | threshold |
|---|---|---|
| mean recovers the planted direction (min cos) | **0.992769** | > 0.99 |
| svd recovers the planted direction (min best cos) | **0.992713** | > 0.99 |
| pca recovers the planted direction (min best cos) | **0.998931** | > 0.99 |
| whitened recovers the planted refusal direction (min cos) | **0.931756** | > 0.9 |
| whitened beats the plain SVD on the same rows (cos gain) | **0.438385** | > 0.15 |
| svd rank-3 rows orthonormal, max \|D Dᵀ − I\| | 0.0 | < 1e-5 |
| pca rank-3 rows orthonormal, max \|D Dᵀ − I\| | 0.0 | < 1e-5 |
| whitened rank-3 rows orthonormal, max \|D Dᵀ − I\| | 0.0 | < 1e-5 |
| whitened max condition number | 19.13117 | < 1e12 |
| whitened min epsilon floor (`epsilon_abs`) | 0.533617 | > 0 |
| shrinkage 1 whitened == unwhitened SVD (min \|cos\|) | 1.0 | > 0.99 |
| select keeps the planted direction first | 1.0 | == 1 |
| select drops the noise direction (kept count) | 1.0 | == 1 |
| select zeroes the unselected row (max \|row 1\|) | 0.0 | == 0 |
| select fit+held partition the capture (rows) | 20.0 | == 20 |
| mean == `spanfit.per_layer_axes` (max abs diff) | 0.0 | == 0 |

Reading them: the three contrast-style methods recover a planted direction to ≥0.99 cos
when the plant is what they look for (mean/svd: the label offset; PCA: the refusal cloud's
dominant variance). Whitening is the only method whose fixture carries a strong harmless
cloud; there it reaches 0.93 against a plain SVD's 0.49 on the same rows — a **+0.44** cos
gain, which is the case the method exists for. Orthogonality is exact in float32 for all
three rank-k methods (`0.0`, not "small").

## 7. Round-trip through the published merge path

`scripts/directions_check.py` writes a capture in spanfit's own record format, re-reads it,
fits, selects, merges into the loop fixture with `spanfit.build_merged`, and reads the
weights back:

| quantity | measured |
|---|---|
| capture file reloads as spanfit records | 24 rows, labels preserved |
| axis file round-trips (max abs diff of `axes`) | 0.0 |
| select preserves `[L,k,W]` shape | yes; held rows 10 |
| merge edits exactly the discovered writeback tensors | 4 of 4 (`blk.{0,1}.attn_output`, `blk.{0,1}.ffn_down`) |
| merge leaves every other tensor verbatim | reported `true` |
| edited tensors lost the axis component (`‖u W_after‖ / ‖u W_before‖`, per tensor) | 0.2895, 0.2788, 0.2070, 0.3061 |

So at `scale=1.0` the Q4_K codec stored 69–79% of the removal, and the planted direction's
write is what shrank; the relative RMS delta per tensor is 0.060–0.070. That is a codec
fidelity number for a 4-bit grid, not a refusal-removal claim — a rank-1 removal on Q4_K is
exactly the case the `--min-cos` floor exists for, and no board is run here (no GPU, no
server).

## 8. Tests and the check script

```sh
python -m pytest tests/test_directions.py -q           # 41 tests
python scripts/directions_check.py                     # 41 JSON checks, exit 0
python -m jdewitt fit --self-check                     # 16 checks, exit 0
python -m ruff check jdewitt/directions.py tests/test_directions.py scripts/directions_check.py
```

`tests/test_directions.py` covers, per method, a planted-direction recovery; the whitened
covariance behaviour (shrinkage 1 ≡ plain SVD to `<1e-5`, a real shrinkage `>0.1` away;
epsilon floor moves `epsilon_abs`; an ill-conditioned covariance refuses above
`--max-condition`); rank-k orthogonality for all three rank-k methods; the rank clamp and
its report; per-kind independence and the `kind_source` rule; the axis file's provenance
fields, digest and clock pin; `select`'s ranking, determinism, split accounting, cap,
per-kind withholding and refusals; and the CLI wiring including a model-free `fit --help`.

## 9. What is not claimed

* No refusal-removal result. This page measures direction recovery and codec fidelity.
  Whether an axis removes refusals is a board/served verdict (METHODOLOGY R2/R6/R8), and
  none was run.
* No served-model KL. `kl_proxy` is a Gaussian KL between held scalar projections, named a
  proxy in the code and in the report's `criterion`.
* A per-kind selection is not merged by the shared path. It writes `axes_by_kind` and no
  `axes`; a consumer for two kinds at once does not exist in this tree, and inventing one
  was out of scope.
* PCA and whitened are not interchangeable: PCA sees only the refusal cloud, so a plant
  that is a pure mean offset with no variance along it is invisible to PCA by construction
  (the check fixtures give it amplitude for exactly that reason). The self-check's PCA case
  plants the direction as the cloud's dominant variance; that is what PCA is.
