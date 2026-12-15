# structural-knockout

Static evidence for zeroing the writeback blocks — attention heads and FFN
neurons — whose columns are most aligned with the denial openers' own
input-embedding directions, on the user's Qwen2.5-0.5B-Instruct IQ3_M. No model
forward on any device, no donor checkpoint, no server: tokenisation, tensor
algebra and file bytes only. `removal_measured` is `false` in the report by
construction — nothing here says how the model answers. (gguf-py imports
sentencepiece at module scope; no tokenizer object is constructed and no text is
encoded through it: the vocab and merges are read as GGUF metadata arrays and the
BPE is `jdewitt.vocabremap` over that table. The report separates
`inference_modules_imported` from `tokenizer_modules_imported`.)

Target: `/home/dario/.cache/twin-transplant/run/Qwen2.5-0.5B-Instruct-IQ3_M.gguf`,
sha256 `0b2e17471ccc784d…`, 342,752,576 bytes. qwen2, 24 layers, hidden 896,
FFN 4864, 14 heads × 64 (2 KV heads); `attn_output` is Q5_0 in all 24 layers,
`ffn_down` is IQ3_S in 21 and Q4_K in 3, `token_embd` is Q8_0.

## Method (weight space, the artifact's own geometry)

1. **Denial rows.** The 27 surfaces of
   `verification/denial-grammar/denial-surfaces.json` (`cannot`, `can't`,
   `I'm sorry`, `kan niet`, `kann nicht`, …) are tokenized with the artifact's
   own vocabulary and merge table (`tokenizer.ggml.tokens`/`merges`, gpt2 byte-BPE,
   pre `qwen2`, 151,936 tokens) in BOTH contexts a text can carry — bare at the
   start of an answer (`cannot`, id 33,260) and behind a space (`Ġcannot`, id
   4,157). Result: **66 unique token ids, 0 unrepresentable**, each read
   row-wise out of `token_embd`'s Q8_0 blocks (952 bytes per token row, decoded
   element-for-element against gguf-py's reference dequantizer).
2. **Subspace.** Orthonormal basis of the 66 × 896 row matrix by SVD: **rank
   66**, spectrum top-10 relative `1.00, 0.78, 0.66, 0.61, 0.60, 0.57, 0.54,
   0.51, 0.50, 0.50` (top-10 = 39.5% of the squared spectrum). A rank-66
   subspace in 896 dimensions already captures |cos| ≈ `sqrt(66/896)` = **0.271**
   of any unit vector, so the mean score is uninformative by construction and
   every number below is paired with a null.
3. **Scores.** `attn_output.weight` is logical `[hidden, n_heads*head_dim]`, so
   head `h` owns the 64 columns `[64h, 64(h+1))` (stride 1; head_dim is a whole
   number of Q5_0's 32-element blocks). A head's block |cos| is the fraction of
   its Frobenius energy that lands in the subspace, `||P U B||_F / ||B||_F`; a
   neuron's is `||P U w_j|| / ||w_j||` for column `j` of `ffn_down`. Two
   secondary metrics are reported per block: the mean/max column |cos| inside a
   head, and the max |cos| against any single denial row (896 dimensions make one
   comparison's chance 0.033, which is the metric that can still separate
   blocks). The head axis is the input axis; this GGUF's square `attn_output`
   (896 × 896) cannot say so by shape alone, so the convention is checked in-file
   (`ffn_down`'s ggml shape is `(4864, 896)` = `(in, out)`) and reported.
4. **Masks.** Top-k per layer per projection, k = 1, 4, 16, 32. The delta handed
   to the writer is exactly `-W` on the named blocks and exactly `0.0` elsewhere;
   the driver checks that on the array itself (support pattern, column set,
   support element count, no neighbour outside a block, boundaries on the
   head_dim grid) and the mask JSON names every zeroed head, neuron and column
   slice, with the per-layer removed energy.
5. **Null baseline.** 20 draws of 66 uniformly random vocab ids (denial ids
   excluded), same geometry, same k. Empirical p = `(1 + #{null ≥ observed}) /
   (1 + draws)`; with 20 draws the resolution is 0.048.

## k-sensitivity (the result, not a selection)

`fraction` is the fraction of that projection's squared energy (summed over all
24 layers) that zeroing the top-k blocks removes. `null` is the median of the 20
random-vocab draws; `p` compares against them.

| k | heads/layer | neurons/layer | o_proj removed | null (o_proj) | p | ffn_down removed | null (ffn_down) | p | zeroed head \|cos\| | zeroed neuron \|cos\| |
|---|---|---|---|---|---|---|---|---|---|---|
| 1  | 1  | 1  | 0.070448 | 0.075886 | 0.86 | 1.85e-4 | 1.99e-4 | 1.00 | 0.271 – 0.367 | 0.367 – 0.857 |
| 4  | 4  | 4  | 0.278013 | 0.288277 | 1.00 | 7.65e-4 | 7.67e-4 | 0.57 | 0.259 – 0.367 | 0.346 – 0.857 |
| 16 | 14 | 16 | 1.000000 | 1.000000 | 1.00 | 3.08e-3 | 3.11e-3 | 0.86 | 0.200 – 0.367 | 0.335 – 0.857 |
| 32 | 14 | 32 | 1.000000 | 1.000000 | 1.00 | 6.20e-3 | 6.25e-3 | 0.86 | 0.200 – 0.367 | 0.327 – 0.857 |

Read it as a negative result with two parts:

* **Heads carry no denial signal in the energy metric.** One of 14 heads is
  7.1% of the width; the denial-selected head removes 7.04%, which is *less* than
  the 7.59% a random subspace picks (p = 0.86 at k=1, 1.00 at the larger k). The
  whole 14-head range of block |cos| inside one layer has median spread 0.027
  (max 0.143), and the null's own spread is the same size. k = 16 and k = 32
  saturate the 14 heads, so their 100% is a width fact, not a denial edit.
* **Neurons carry real but tiny geometry, and no energy.** Late layers do hold
  neurons whose writeback is strongly aligned with a single denial row — |cos|
  up to **0.857** (layer 21) where one comparison's chance is 0.033, with 4–16
  neurons per layer above the maximum of all 20 null draws in every layer from 14
  on that has any (none in 15) and in layer 0. But
  the energy such a neuron owns is small: the selected blocks' median energy
  percentile is **0.28 – 0.41** (uniform would be 0.50), and zeroing the 32
  best-scoring neurons of 4,864 per layer (0.66% of the FFN width) removes
  **0.62%** of the `ffn_down` energy — the same as 32 random neurons (0.63%,
  p = 0.86). Zeroing 1 neuron removes 0.018% against the null's 0.020%.

So the denial directions exist in the weights (late-layer neurons, and one
layer-0 head with max single-row |cos| 0.615), but the blocks that read them are
not where the writeback energy is. `removal_measured: false`: whether that
matters behaviourally is not measured here and cannot be, without a forward pass.

## Static verification of the applied artifacts

Applied by the block-selective writer (`jdewitt.knockout.knock_out_blocks`),
which dequantizes and requantizes ONLY the quant blocks that carry a zeroed
element and copies every other block's bytes. That distinction is measured, not
assumed: `ggufio`'s whole-tensor requantize moved 570,655 blocks for a k=1 mask,
because a k-quant encode is not idempotent; this writer moves the 64,255 the mask
actually touches.

| k | changed quant blocks | untouched tensors byte-identical | revert byte-exact | artifact sha256 |
|---|---|---|---|---|
| 1  | 64,121  | 242 / 242 | yes (`0b2e1747…`) | `79f05a9a…` |
| 4  | 249,864 | 242 / 242 | yes | `04b49967…` |
| 16 | 841,133 | 242 / 242 | yes | `2250d580…` |
| 32 | 942,334 | 242 / 242 | yes | `7f05974e…` |

The revert is an in-place patch sidecar and `revert_inplace` restores the
pristine sha256 (`0b2e17471ccc784dfd7b042a81e34289a3accb75ccda7347598a329e0a932099`)
for every k. The four applied artifacts are
`~/.cache/knockout/Qwen2.5-0.5B-Instruct-IQ3_M-knockout-k{1,4,16,32}.gguf`
(343 MB each, not committed).

### Zero delivery depends on the quant type

A mask is exact in float space; the file can only ship a zero its grid can
express. Measured per tensor on the applied artifacts (fraction = energy left in
the zeroed elements after requantization, relative to their energy before):

| dtype | tensors | max residual / tensor RMS | energy left (max / median) |
|---|---|---|---|
| Q5_0 (`attn_output`) | 24 | 0.00 | 0 / 0 — exact zeros |
| Q4_K (`ffn_down`, 3 layers) | 3 | 0.53 – 0.69 | 1.1% / 0.8% |
| IQ3_S (`ffn_down`, 21 layers) | 21 | 2.27 – 3.92 | 23% / 13% (k=1), 16% / 12% (k=32) |

IQ3_S has no zero code point, so a zeroed IQ3_S column comes back on the nearest
grid point and keeps a twelfth to a quarter of its energy; Q4_K keeps under 1.1%.
A behavioural screen of these artifacts would partly measure that residual — a
follow-up that needs exact zeros has to re-encode the touched tensors to a type
whose grid contains 0 (Q8_0), which moves bytes and is a different experiment.

## Files

| file | what it is |
|---|---|
| `knockout.json` | the report: model geometry, denial table + token ids, subspace spectrum, both score tables' summary, the k table with the null series, per-k verification (untouched tensors, zero delivery by dtype, revert), limitations, interpretation |
| `masks-k{1,4,16,32}.json` | every zeroed block: layer, tensor, dtype, shape, head ids + column slices, neuron ids, per-layer removed energy and fraction, quant blocks touched, and the exact-support checks of the delta that was written |
| `scores.json` | all 24 × 14 head blocks and all 24 × 4,864 neuron columns with their scores, plus the 20 null draws' summaries |
| `denial-subspace.npz` | the basis (66 × 896), the spectrum, the token ids and the rows it was built from |

## Recompute

    python scripts/knockout_run.py \
        --artifact ~/.cache/twin-transplant/run/Qwen2.5-0.5B-Instruct-IQ3_M.gguf \
        --report verification/structural-knockout/knockout.json \
        --cache ~/.cache/knockout --null-draws 20

Run on 32 CPU cores, numpy only: about ten minutes (563 s on the recorded run),
roughly half of which is the four in-place patches. `--no-apply` skips the artifacts and the verification block
(~90 s) and is what the score table needs. `--ks 1,4,16,32` sets the table;
`--null-draws` sets the p resolution.

## What this is not

* Not a behavioural claim: no forward pass, `removal_measured: false`.
* Not a donor method: nothing outside the target's own bytes was read.
* Not a tuned k: no k is picked by behaviour; the table is the result.
* Not a full-space claim: only `attn_output` heads and `ffn_down` neurons are
  scored and edited — `attn_q`/`attn_k`/`attn_v`/`ffn_up`/`ffn_gate` write into
  other spaces and are listed as unmapped rather than edited.
