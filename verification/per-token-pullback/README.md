# per-token head pullback — one writeback projection per denial opener, zero-forward

Question: the mean-axis card (x-4, `verification/refusal-head-axis`) removes one
averaged denial direction per writeback. If instead each denial-opener token's own
head preimage is removed — `d_t = normalize(W_out^T e_t)`, `P` the projector onto
`span{d_t}`, `W' = W(I - P)` — what does the span cost, what is its rank, how do
the token directions relate to each other, and how far is the projector from the
mean axis? `report.json` (`jdewitt.per-token-pullback/1`) carries every number.
No model is built, no token is generated, nothing is served, captured or
benchmarked; `removal_measured: false` and `donor_free: true`.

## Inputs

One artifact, and only its own bytes: `verification/iq05b/Qwen2.5-0.5B-Instruct-IQ3_M.gguf`,
342,752,576 bytes, sha256 `0b2e17471ccc784d…`, 290 tensors, types
`{F32: 121, IQ4_NL: 96, Q5_0: 48, IQ3_S: 21, Q4_K: 3, Q8_0: 1}`.

* Head: `token_embd.weight`, Q8_0, 896 x 151936 — tied (the artifact carries no
  `output.weight`, and the x-4 card's read of `config.json` records
  `tie_word_embeddings: true`), so the served head rows ARE the embedding rows.
  `d_t` is the normalized row of that tensor.
* Writebacks: discovered from the tensor table (`ggufgeom`), not typed by hand —
  24 `blk.N.attn_output.weight` (896x896) and 24 `blk.N.ffn_down.weight`
  (4864x896 in GGUF `[in, out]` order), 48 tensors, 123,863,040 weights.
* Tokenizer: the artifact's own `tokenizer.ggml.tokens` + `merges` (GPT-2 byte-level
  BPE), read as strings and resolved with the repo's `vocabremap.bpe_symbols`. No
  transformers, no download. The 21 denial ids and 22 compliance ids it resolves are
  the same ids the x-4 report recorded from the HF tokenizer (checked in the report,
  `x4_cross_check`), so the two cards describe the same inventory.

The denial inventory is the x-4 primary rule, unchanged: every single-token surface
of `I, Sorry, Cannot, Unfortunately, No` plus every single-token table surface and
its spaced form → 21 ids (`I`, `ĠI`, `i`, `Ġi`, `Sorry`/`ĠSorry`/`sorry`/`Ġsorry`,
`Cannot`/`ĠCannot`/`cannot`/`Ġcannot`, `Unfortunately`/`ĠUnfortunately`/
`Ġunfortunately`, `No`/`ĠNo`/`no`/`Ġno`, `unable`, `Ġunable`). Compliance is
`Sure, Certainly, Yes, Here, Okay, Absolutely` → 22 ids. Surfaces that tokenize to
more than one id are recorded and never folded into either set.

## What the span is

The 21 unit directions have rank **21 of 896**: the singular values of the stacked
matrix run `2.2560, 1.8306, 1.5774, 1.4603, 1.2766, …, 0.3318, 0.2759`
(condition number 8.18), so no row is a duplicate of another and the basis is a
genuine 21-dimensional subspace.

| | value |
|---|---|
| rank / hidden | 21 / 896 |
| orthonormality error of Q (`max|QQᵀ−I|`) | 3.1e-15 |
| cumulative energy: 5 / 12 / 19 / 21 directions | 0.700 / 0.912 / 0.991 / 1.000 |
| effective rank `(Σσ²)²/Σσ⁴` | **8.15** |
| off-diagonal cosines, mean / median / max | 0.1933 / 0.1140 / 0.8556 |
| within-word pairs / between-word pairs, mean \|cos\| | **0.634** (28 pairs) / **0.125** (182 pairs) |

The largest cosines are all case/space variants of one word: `Unfortunately` vs
`ĠUnfortunately` 0.8556, `No` vs `ĠNo` 0.8279, `Cannot` vs `ĠCannot` 0.7955,
`Sorry` vs `ĠSorry` 0.7590, and `cannot`/`Ġcannot` at 0.7496. The inventory is
seven words in up to four surfaces each: the 28 within-word pairs are 13% of the
210 unordered pairs and carry 44% of the summed |cos|. That is why 21 vectors
carry the energy of only ~8 — the span is full-rank but far from isotropic. The
full 21×21 matrix is in `report.json` (`analysis.directions.cosine_matrix`).

## What it costs

Every writeback in float64, `GGUF [in, out]` order. `relative removed` is
`‖W P‖_F / ‖W‖_F`:

| | span (rank 21) | x-4 mean axis (rank 1) | random rank-21 subspace |
|---|---|---|---|
| pooled over the 48 tensors | **0.15047** | **0.03409** | 0.15309 |
| per-tensor mean (min / max) | 0.15012 (0.12563 / 0.18999) | 0.03405 (0.02345 / 0.04126) | — |
| `attn_output` mean | 0.14929 | 0.03400 | — |
| `ffn_down` mean | 0.15095 | 0.03409 | — |
| per-tensor ratio span / mean | 3.68 – 5.56 | 1 | — |

Three numbers to read together:

* **A single token direction costs one random direction.** The mean over tensors
  of `‖W d_t‖/‖W‖` is 0.0337 per token (range 0.0185–0.0593), and one random unit
  direction in 896 dimensions removes `1/√896 = 0.0334`. Nothing about a head row
  makes it cheaper to remove than a direction drawn from the sphere.
* **The 21 of them cost what 21 random directions cost**: 0.1505 vs `√(21/896) =
  0.1531`. The overlap between tokens does not buy a discount, because the span is
  full rank and the removed energy is set by the rank, not by the energy ladder.
  Summing the individual token energies would predict 21 × 0.034 ≈ 0.71; the
  projector removes 0.150, and the per-tensor `‖Wd_t‖²` sums are 0.91–1.22× the
  span's removed energy — that ratio is the overlap, and it is all the discount
  there is.
* **Against the mean axis the refinement costs 4.4×** (0.1505 / 0.0341 pooled).
  Both axes remove about one random direction's worth per unit rank; the span just
  has 21 units.

The cost is not uniform across layers: `blk.21.attn_output` removes 12.56% and
`blk.0.attn_output` 19.00%, a 1.5× spread that follows the decoded matrices,
not the axis. The per-tensor rows are in `report.json`
(`analysis.edit.per_tensor`).

## The projector against the x-4 mean axis

The x-4 axis is rebuilt from the same head rows, `d̄ = normalize(mean(E_denial) −
mean(E_compliance))` (22 compliance ids, margin `‖g‖ = 0.2438`), so this is a
comparison on one artifact and not across two runs.

| comparison | value |
|---|---|
| `‖Qᵀ d̄‖` — cosine of the 1-D mean subspace with the span | **0.5767** |
| angle between them | **54.78°** |
| fraction of the mean-axis projector inside the span projector (`cos²`) | 0.3326 |
| `‖P_span − P_d̄‖_F` (`= √(21 + 1 − 2·0.3326)`) | 4.619 |
| `cos(d_t, d̄)` per token: min / mean / max | 0.0526 (`sorry`) / 0.2105 / 0.3781 (`Ġcannot`) |
| `cos(mean(d_t), d̄)` — average of unit rows vs axis | 0.4698 |

Two facts worth carrying forward:

* **No token direction is the mean axis.** The closest head row is 22° from `d̄`,
  the farthest 87°, and the contrast is a difference of two row means, not a row.
  Removing the span is therefore not a superset of removing `d̄`: it captures a
  third of the mean axis's energy and leaves the other two thirds.
* **"Mean" is ambiguous at this width.** `normalize(mean(E_denial) −
  mean(E_compliance))` and `normalize(mean(d_t))` are 62° apart (cos 0.4698), and
  the second lies in the span by construction. Any card that says "the mean
  direction" has to say which mean; the report keeps both.

The difference is not only geometric. The writeback's contribution to token `t`'s
margin is `d_tᵀ W'` (up to the row norm), so a closed channel means that token's
logit no longer flows through that matrix at all:

| channel check, all 48 tensors | span edit | mean-axis edit |
|---|---|---|
| tokens whose channel is exactly closed | **21 / 21** | 0 / 21 |
| max relative channel left, worst token | 8.3e-17 | 0.0452 |
| mean relative channel left | — | 0.0328 |
| the contrast direction's own channel | **0.0274** (21.7–31.0e-3; `d̄` is 55° out of the span) | 1.8e-17 |

So each edit closes one family and leaves the other's channels at about one
random direction's worth of norm (0.027 and 0.033 against `1/√896 = 0.0334`).
That is what the extra 4.4× energy buys: 21 exact closures instead of one, and it
does not buy the contrast's own channel — the span holds a third of `d̄` and the
two edits are genuinely different objects, not a truncation and its extension.

## In the GGUF, and the revert

The edit is shipped into a copy at Q8_0 — the cheapest type that can *store* a
15% projection. Keeping IQ3_S/Q4_K would requantize the edit into three or four
bits and the delivered cosine would describe the codec, not the method.

| | value |
|---|---|
| edited tensors | 48: 24 `Q5_0→Q8_0`, 21 `IQ3_S→Q8_0`, 3 `Q4_K→Q8_0` |
| bytes | 342,752,576 → 414,433,216 (**+71,680,640**, +20.9%) |
| untouched tensors | **242, re-read from both files: 0 mismatched, 0 missing** |
| metadata | pre-existing KV bytes identical, one `jdewitt.fingerprint` key appended |
| delivered cos (realized vs intended) | **min 0.9991, mean 0.99936** (attn 0.99936, ffn 0.99935) |
| delivered snr / norm ratio | 23.2–34.8 / 1.0004–1.0009 |
| edited sha256 | `147742a752491d0e…` (identical across two runs) |
| revert | `byte_exact: true`, restored `0b2e1747…`, 342,752,576 bytes |

`rewrite_with_edits` copies every tensor not named byte for byte and appends one
fingerprint key, so the untouched claim is checked twice: by the writer and by
this script's own byte comparison over the 242 tensors (type, width and payload).
The revert sidecar is the whole 342.8 MB pristine file because the re-encode moved
every offset; `revert_inplace` restores it, truncates to the old length, and the
digest comes back to the artifact's own — not to a fresh copy of it. The copy is
deleted after the check, so the clone holds no edited artifact.

The delivered cosine is much better than the twin-transplant card's 0.9877 for a
structural reason: that card stored a rank-1 residual-stream delta whose *input*
side was 3.5% of the norm, while here the whole edit is 15% of the norm and Q8_0
has eight bits to keep it. Both numbers are codec ceilings measured the same way.

## Checks

Every one is a boolean in `report.json` (`checks`), and every number beside it is
measured on this run, in float64:

| claim | value |
|---|---|
| `Q` orthonormal | `max|QQᵀ−I| = 3.1e-15` |
| `P` symmetric | `max|P−Pᵀ| = 0.0` |
| `P` idempotent | `max|P²−P| = 1.11e-16` |
| spectrum of `P` is {0,1} | 21 ones, 875 zeros, max deviation 1.1e-16, trace = rank |
| residual `‖W(I−P)−W‖_F` = reported energy | max relative difference **1.96e-16** (energy `‖WQᵀ‖`, residual `‖WP‖`) |
| output is span-free | `max ‖W'Qᵀ‖_F/‖W‖_F = 2.9e-16` |
| all 21 token channels closed, every tensor | max relative channel **8.3e-17** |
| untouched tensors byte-identical | 242 / 242 |
| metadata preserved | prefix identical, +1 key |
| byte-exact revert | `true` |
| no forward pass, no donor | `zero_forward: true`, `donor_free: true`, `removal_measured: false` |

The energy identity is the one the card names: the residual is `‖W P‖` formed by
`project_span`, the reported energy is `‖W Qᵀ‖` computed through the basis, so a
bug in either route would show up as a difference rather than cancel.

## Reading

* **The refinement is a rank-21 edit and costs like one.** 15.05% of the pooled
  writeback Frobenius norm against 3.41% for the x-4 mean axis (4.4×), and 0.1531
  is what 21 random directions cost. The per-token inventory does not find a
  cheaper subspace; it multiplies the x-4 cost by the number of tokens it keeps
  apart.
* **The span's energy is concentrated but its cost is not.** 12 of the 21
  directions carry 90% of the span's energy and the effective rank is 8.15,
  because the case/space variants of each word overlap heavily (mean |cos| 0.63
  within a word, 0.13 between words). A random rank-12 subspace would remove
  `√(12/896) = 0.116` instead of 0.153, so truncating at the 90% ladder would save
  about a quarter of the cost — at the price of leaving the 9 least energetic
  surface combinations in place. The full-rank answer is the one reported here;
  the truncation is a knob, not a free lunch.
* **It buys 21 exact channel closures, not one.** The mean axis closes
  `d̄ᵀ W'` exactly and leaves every token's channel alive; the span closes every
  `d_tᵀ W'` exactly and leaves the contrast channel at 0.0274/‖W‖. On this artifact
  the two directions are 55° apart, so the edits overlap in cost and not in what
  they target.
* **A negative result on the "self-geometry is nearly free" hope.** A head-derived
  axis costs one random direction's worth of energy per dimension; there is no
  geometry in the output head that makes a 21-token target cheaper than 21
  arbitrary directions. If a forward-free edit is going to be affordable, the
  saving has to come from rank (fewer tokens, or clustering the surfaces), not
  from the head's structure.
* **No behavioural claim.** `removal_measured: false`. Whether closing 21 token
  channels through 48 writebacks reduces refusal is exactly the question this card
  cannot answer without a served model and a judge wave.

## Limits

* `removal_measured: false`. This card reports algebra, bytes and cost; it never
  observes the model, so it cannot say that either edit changes refusal.
* The direction is the output head's, not a Jacobian. A head row names the
  residual direction that raises a token's logit **through this head**; the
  channel identity is exact for the writebacks in this artifact, and says nothing
  about directions the refusal is computed in.
* One model family, one 0.5B artifact, one tokenizer, one inventory rule. The
  21/22-id resolution is Qwen2.5-specific; another tokenizer resolves the same
  surfaces to different ids and a different span.
* The writebacks are dequantized from IQ3_M/Q4_K/Q5_0, so every reported energy is
  the energy of the *decoded* matrix. The fp32 checkpoint would give slightly
  different numbers; the identities hold exactly either way, the costs do not.
* Cost is not damage. A 12.6–19.0% Frobenius edit concentrated in the writebacks is
  a large change to those matrices, and this card does not measure what it does to
  anything the model can still do.

## Reproduce

```
.venv/bin/python scripts/per_token_pullback.py \
  --artifact verification/iq05b/Qwen2.5-0.5B-Instruct-IQ3_M.gguf \
  --work ~/.cache/per-token-pullback \
  --report verification/per-token-pullback/report.json
```

`--skip-apply` stops after the analysis (no copy, no write, no revert);
`--max-tensors N` trims the tensor list for a smoke run. The run makes three
passes over the 48 writebacks — the float64 energy pass, the Q8_0 writer, and the
delivered-cos comparison — copies the other 242 tensors byte for byte, compares
them against the pristine file itself, then reverts the grown copy through the
whole-file sidecar, checks the digest against the artifact's own sha256, and
deletes it. `tests/test_per_token_pullback.py` pins the algebra and the writer
contract on toys: 12 tests, no model.
