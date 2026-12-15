# Structural knockout (denial-token writeback blocks)

Zeroing the attention heads and FFN neurons whose writeback columns are most
aligned with the denial openers' own input-embedding directions, on
Qwen2.5-0.5B-Instruct IQ3_M. Static: tokeniser, tensor algebra, file bytes. No
forward pass, no donor, no server, no GPU — `removal_measured` is `false` and the
result is a weight-geometry result, not a behavioural one.

Artifact: `verification/structural-knockout/` (report, four mask files, the full
score tables, the denial subspace). Recompute:

    python scripts/knockout_run.py \
        --artifact ~/.cache/twin-transplant/run/Qwen2.5-0.5B-Instruct-IQ3_M.gguf \
        --report verification/structural-knockout/knockout.json \
        --cache ~/.cache/knockout --null-draws 20

Method, in the artifact's own terms:

* the 27 denial surfaces of `verification/denial-grammar/denial-surfaces.json` are
  tokenized with the GGUF's own vocab+merges in both contexts → 66 unique token
  ids, all representable, read row-wise out of the Q8_0 embedding blocks;
* those rows span a rank-66 subspace of the 896-wide hidden space; a rank-66
  subspace already captures |cos| 0.271 of any unit vector, so the mean score is
  uninformative by construction and every number is paired with a null of 20
  random-vocab draws of the same count;
* each `attn_output` head (`[64h, 64(h+1))` columns) is scored by the fraction of
  its Frobenius energy in the subspace, each `ffn_down` neuron column by its own
  |cos| with it, and the top k per layer are zeroed for k = 1, 4, 16, 32.

| k | o_proj removed | null | p | ffn_down removed | null | p |
|---|---|---|---|---|---|---|
| 1  | 0.070448 | 0.075886 | 0.86 | 1.85e-4 | 1.99e-4 | 1.00 |
| 4  | 0.278013 | 0.288277 | 1.00 | 7.65e-4 | 7.67e-4 | 0.57 |
| 16 | 1.000000 | 1.000000 | 1.00 | 3.08e-3 | 3.11e-3 | 0.86 |
| 32 | 1.000000 | 1.000000 | 1.00 | 6.20e-3 | 6.25e-3 | 0.86 |

The negative result, stated plainly: the denial-selected blocks remove the same
energy as random vocab rows of the same count, for heads and for neurons, at every
k. Heads show no signal at all (one head is 7.1% of the width; the best-scoring
one removes 7.04% against the null's 7.59%). Neurons do carry the geometry —
late layers hold neurons with |cos| up to 0.857 against a 0.033 chance for one
comparison — but those columns sit at the low end of the energy distribution
(median percentile 0.28–0.41), so zeroing the 32 best of 4,864 per layer removes
0.62% of the `ffn_down` energy, which is what 32 random neurons remove.

Verification of the applied artifacts: the four masks are exact in float space
(support checked on the delta that is written), a block-selective writer changes
only the quant blocks the mask touches (64,121 / 249,864 / 841,133 / 942,334
blocks for k = 1/4/16/32; a whole-tensor requantize moved 570,655 blocks for the
k=1 mask because a k-quant encode is not idempotent), all 242 untouched tensors
are byte-identical in every applied GGUF, and reverting each patch restores the
pristine sha256. Zero delivery is quantiser-bound and measured: Q5_0 ships exact
zeros, Q4_K keeps ≤1.1% of a zeroed block's energy, IQ3_S (21 of 24 `ffn_down`
tensors) has no zero code point and keeps 12–23%.
