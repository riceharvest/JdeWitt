# Exit-row repair: scaling the unembedding rows of the exit tokens

`jdewitt vocab-repair` scales the unembedding row(s) of chosen exit tokens in a
GGUF. It is the post-edit repair for the collapse we keep measuring: after an
aggressive edit the model terminates almost immediately. In the 8B run the
ablated model wrote **0 procedures**; the 27B run at scale 4.0 produced **51
empty answers out of 60**. The Lexotomy paper repairs that failure on a Q6_K GGUF
by multiplying the exit token's row by `alpha` — the two-byte fp16 super-block
scale — with `alpha` around 2-10.

The mechanism is the architecture, not a heuristic. The logit of a token is the
dot product of the final hidden state with that token's row of the output head:

    logit_i = h · W_i

Scaling `W_i` by `alpha` scales `logit_i` by `alpha` and leaves every other
token's logit unchanged. When the edit made the exit token dominate the answer,
raising its row makes the model keep generating instead of stopping at once.

## Direction, measured in both directions

A second run closed the loop. On a healthy Qwen3.8-27B arm (f16, scale 4.0, 52 of
60 answers written), **up-scaling** the EOS row (alpha 4 and 8) turned every row
into immediate EOS, first token `<|im_end|>`; **down-scaling** (alpha 0.5 and
0.25) turned every row into a 150-token truncation, and the two down-scaled arms
were byte-identical. The write itself is clean either way (one row, 169-209
bytes, byte-exact revert), but neither direction repaired anything, because the
arm was already delivering. Treat this verb as a termination-volume knob: alpha
< 1 delays EOS, alpha > 1 advances it. It is a repair only against a measured
failure of the matching kind (non-termination, or immediate EOS with a negative
exit logit), and the dry run plus a board is how that is established.

## The earlier note

Alpha > 1 multiplies the exit row, and the exit logit is `h · W[eos]`: a merely positive logit becomes more attractive, so up-scaling shortens or ends answers. On Qwen3.8-27B, alpha 4 and 8 turned an arm that wrote 48 of 60 procedures into 60/60 immediate-EOS rows (first token `<|im_end|>`), while the same arm was healthy before the repair. The Lexotomy note this primitive came from moves the same two bytes to fix a collapse, so the direction depends on the failure: use alpha < 1 to delay EOS, alpha > 1 only when the exit logit is negative on the ordinary distribution. The dry run prints the row norm and the realized alpha so the direction is visible before applying.

## The command

```bash
# dry run: resolved ids, row norms, requested and realized alpha, nothing written
jdewitt vocab-repair --gguf model.gguf --tokens eos --alpha 4.0 --dry-run

# write a NEW artifact plus <out>.revert.npz
jdewitt vocab-repair --gguf model.gguf --tokens eos --alpha 4.0 \
    --out model.repaired.gguf --apply

# restore the pre-repair bytes, in place
jdewitt vocab-repair --gguf model.repaired.gguf --revert
```

`--tokens` accepts `eos` (resolved through `tokenizer.ggml.eos_token_id`), token
names (comma- or space-separated, case-insensitive, with a leading-space fallback
for BPE's running-text spelling), and decimal ids. A bare `eos` is the default
repair; a chat model may need its own terminator (`<|im_end|>`, `<|eot_id|>`).

`--apply` never edits the input in place and refuses to overwrite an existing
`--out`. The dry run is the default when neither `--apply` nor `--revert` is
given. `--json PATH` writes the same report to a file.

## What the codec actually stores

`alpha` is requested, not guaranteed. The write goes through the same
`ggufio.edit_tensors` row-writer that `vocab-centroid` and `vocab-conjugate` use,
with `rows=` scoping the re-encode to the blocks holding the named rows. Every
other block and every other tensor is copied from the stored bytes:

* Q8_0 and Q6_K keep the integer codes and the int8 sub-scales when a row is
  uniformly scaled (alpha cancels in the scale search), so the only field that
  moves is the fp16 super-block scale `d`. On Q6_K that is **2 bytes per block**.
* The smallest representable change is therefore one fp16 step of `d`, roughly
  `2^-11` relative for normal values. An `alpha` closer to 1 than that step is
  refused by the verdict: the report names `no stored block scale changed`
  instead of claiming a repair that did not move a byte.
* `scale_rows`/the report state both `requested_alpha` and `realized_alpha`
  (the norm ratio of the dequantized rows in the shipped file), plus per-row
  `d_ratio` and effective `d * sub-scale` ratios.

A whole-tensor re-encode is **not** used, because Q6_K is not idempotent under
`quantize(dequantize(raw))`: untouched rows can change bytes for an equal value.
The row-scoped write makes "only the named rows differ" a byte-level fact rather
than a numerical coincidence, and the report checks it per row.

`--revert` writes the saved pre-edit bytes back, verifies the file against the
recorded sha256, and reports whether the result is the original artifact byte for
byte.

## Safety rails

* `alpha <= 0` is refused: a zero or negative scale destroys or flips the exit
  direction instead of repairing it.
* `alpha == 1` is refused: a no-op is not a repair.
* Unknown token names, ids outside the vocabulary, and `eos` on a tokenizer with
  no eos designation are refused, not guessed.
* More than 8 rows needs `--allow-many`; a repair touching many rows is a
  re-weighting, a different operation.

## What this is not

This repairs **termination/collapse, not capability**. Scaling an exit row
changes where generation stops. It cannot restore an ability that the edit
removed: if the model has nothing to say, a louder terminator does not give it
something to say. The report sets `removal_measured: false` and makes no
behavioural claim.

The effect must be **measured by a board or screen run afterwards**. A weight
edit is not evidence that empty answers stopped; only generation is. The report's
`next` block names that measurement as the required follow-up, and the honest
comparison is the same suite on the pristine, edited, and repaired files.
