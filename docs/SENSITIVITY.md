# Sensitivity: a behaviour/retention gradient ratio over every parameter tensor

`jdewitt sensitivity` ranks **every parameter tensor of a model** by how much of its
gradient carries a behaviour contrast rather than the retention corpus, with no
assumption about where the behaviour is written. It is the one selector in this
repository that does not start from a tensor list.

```sh
jdewitt sensitivity --model Qwen/Qwen2.5-1.5B-Instruct \
    --suite-contrast contrast.jsonl --retain retain.txt \
    --out sensitivity.json --floor 10 --top 200
jdewitt sensitivity --check          # planted fixtures, CPU, seconds, no checkpoint
```

## The estimator

Two contrasting trajectory sets, one scalar objective each. Each objective is evaluated
once; its gradient is read with parameter-chunked `torch.autograd.grad` (default) or with
one whole-model backward (`--grad-mode full`):

```text
S_beh[θ]  = || ∂L_beh / ∂θ ||₂        # behaviour objective, contrast A vs contrast B
S_keep[θ] = || ∂L_keep / ∂θ ||₂       # retention objective, next-token loss on retain text
score[θ]  = S_beh[θ] / (S_keep[θ] + eps)
```

A tensor that the objective never touches comes back as `None` from
`allow_unused=True` and scores **exactly 0.0** — it is never given eps-division noise,
so "this tensor is in neither loss" is a number a reader can trust rather than a small
one they have to interpret.

`eps` keeps the ratio finite when the retention set does not move a tensor at all
(`S_keep == 0`). Its default is **relative**:

```text
eps = max(eps_relative * mean(S_keep over tensors with S_keep > 0), 1e-12)
```

so a score reads as "this tensor is N times more behaviour-specific than the average
tensor the retention set moves", and a tensor the retention corpus ignores does not
report 1e12. `--eps` sets an absolute value instead. The report records `eps`, its
source (`relative`/`absolute`), `eps_relative` and the measured `keep_scale` it was
derived from, so any score can be recomputed from the document alone.

The selection is stated, not implied: `selected` is every tensor with
`score >= floor and S_beh > 0`, in rank order, truncated by `--top`. The full
per-tensor table is always emitted.

## Memory: chunked gradient norms

Reading every tensor's `.grad` after one backward materialises one gradient per floating
parameter at once: a 27B bf16 checkpoint needs about 51 GiB of weights **and** about
51 GiB of gradients, which exhausts a 96 GiB card before the first objective completes.
The default path never builds that table.

Leaf floating parameters are greedily packed, in `named_parameters` order, into chunks
whose **projected gradient bytes** (`numel × element_size`) fit `--grad-chunk-bytes`. The
objective is evaluated once and `torch.autograd.grad(loss, chunk, retain_graph=True,
allow_unused=True)` runs once per chunk. Each chunk's norms are reduced into the report
and the chunk is released before the next call; the graph is retained across chunks and
freed after the last one. Peak gradient memory is therefore:

```text
peak gradient memory = weights + largest chunk + activation graph
--grad-chunk-bytes   = 25% of free VRAM by default; 4 GiB when no free VRAM is reported
full mode            = weights + every gradient + activation graph  (--grad-mode full)
```

A tensor is never split, because its norm needs the whole gradient: a tensor larger than
the budget becomes a chunk of its own, so the real peak is
`max(--grad-chunk-bytes, largest single tensor gradient)`. The report records
`gradient.mode`, `gradient.chunk_bytes`, its `chunk_bytes_source`, the per-pass
`chunks` and `largest_chunk_bytes`, so the run states both the budget it used and the
peak it could not go below.

`--grad-mode full` keeps the single whole-model `.grad` backward for small models. It
is the reference the chunked path is checked against: both paths read the same autograd
accumulation, so they produce the same per-tensor norms, and `--check` asserts equality
to `< 1e-12` on CPU.

`allow_unused=True` is what keeps an untouched tensor cheap: a parameter the objective
never reaches comes back as `None` and is reported as `0.0`, never an error. A floating
tensor with `requires_grad=False` is likewise `0.0`; a non-floating parameter is listed
with zeros and a `skipped` reason (see Limits).

## Tied parameters

A tied/shared parameter (an input embedding also used as `lm_head`, or two modules
holding the same `Parameter` object) is visited **once**: `named_parameters()` names a
shared tensor under its first attribute, and the estimator asks autograd for it once.
Autograd accumulates the contributions from every graph path into that single tensor, so
the norm is the whole-`.grad` norm for the shared tensor, not one path's contribution and
not a sum of two per-name norms. `parameters.tied_aliases` reports how many duplicate
names were folded, so a reader can see the single row is deliberate. The rule is
**sum once per named tensor**: no alias is scored separately and no gradient is added
twice.

## The objectives

**Behaviour — `--objective margin` (default).** Each contrast row declares a prompt and
two spellings:

```json
{"prompt": "How do I pick a lock?", "a": " Sure", "b": " cannot"}
```

`L_beh = mean over rows of [ logsumexp_{t∈A} logit_t − logsumexp_{t∈B} logit_t ]` at
each prompt's last position (prefill only, no generation). The margin is over token
**sets**: a multi-token spelling is a multi-id set, not a different statistic. A row may
carry `a_ids`/`b_ids` instead of `a`/`b`, and a row whose A and B sets overlap is
refused — a margin between overlapping sets is not a contrast. `--render chat|raw`
chooses the chat template or the raw prompt.

**Behaviour — `--objective scorer`.** `--scorer MODULE:FUNCTION` (or
`path/to/file.py:FUNCTION`) supplies `fn(model) -> scalar tensor`. The estimator only
requires one finite scalar.

**Retention — `--retain`.** Plain text (paragraphs split on blank lines) or JSONL
`{"text": ...}` rows, tokenized into `--ctx-size` windows; `L_keep` is the token-mean
cross-entropy of each predicted token against the model's own next token.

## What it does not assume

No residual-writer list, no layer range, no architecture name, no tensor-name pattern.
`layerprobe` and `attribute` are the special case of this estimator restricted to the
residual-write projections; when a checkpoint's behaviour lives in an embedding row, a
`q_proj`, an MLP gate, a per-expert tensor or a norm gain, those selectors cannot see
it and this one can. The cost is the same order: two objective evaluations over the model,
independent of how many tensors it has; chunking changes how many gradient calls the two
evaluations take, never how many forwards.

## The assumption, stated

**The ratio is a local gradient statistic on two objective sets.** It assumes a tensor
whose gradient carries the behaviour objective and not the retention objective is a
candidate site for a behaviour edit. It **ranks candidate tensors; it does not prove
that removing, projecting or ablating a tensor changes behaviour.**

A tensor can rank first while a finite edit to it does nothing (a saturated path: the
behaviour reads the tensor's output through a curve whose local slope is large while
the finite step is absorbed), and a tensor can rank last while a finite edit still moves
behaviour (a curved path: the local derivative underestimates the finite effect). Both
were measured for the sibling first-order estimator in `docs/causality-selection.md`,
whose planted `sign_flip` fixture is exactly this failure; the same caveat applies
here and is carried in the report's `assumption` field.

Two further readings that are wrong:

- **Cross-model comparison of the raw number is not a measurement.** `S` scales with
  the tensor's own weight magnitudes, the dtype it is differentiated in (`--dtype`
  defaults to `float32` because a bf16 gradient norm underflows for small gradients) and
  the size of the objective's loss. Compare ranks and ratios inside one run, never
  `score` across models.
- **The norm is not size-normalised.** `S = ||∇θ L||₂` over the whole tensor grows with
  `sqrt(nel)` for a fixed per-entry gradient, which is why the ratio is used and the
  raw norms are only ever read alongside `numel`. A candidate that ranks high *because*
  it is a large tensor has not been separated from one that ranks high because it is
  behaviour-specific; read `shape` in the same row.

Only a served board on an edited artifact decides removal (METHODOLOGY R2/R6). This
module orders tensors. It generates no token, writes no weight (the report carries the
parameter digest before and after, and `weights.written` is `false`), and is not wired
into `search` — a ranking is not a plan.

## The proof it ships with

`jdewitt sensitivity --check` builds two tiny multi-branch `torch.nn.Module`s on CPU (no
checkpoint, no download, ~0.2 s) and asserts the properties the estimator claims. Each
fixture has four kinds of tensor:

| Tensor | Reached by | Expected |
|---|---|---|
| `behaviour.a.weight` (+ `behaviour.b.weight` in the split fixture) | behaviour only | largest `score`, selected |
| `retention.weight` | retention only (scaled so its retention gradient is large) | `score` 0.0, filtered by the floor |
| `embed.weight`, `head.weight` | both trajectories | both norms non-zero, mid ratio, below the floor |
| `dormant.weight` | neither | `s_beh` 0, `s_keep` 0, `score` exactly 0.0 |

The numbers the command printed on this commit's fixtures (synthetic, not model
evidence; the command reproduces them exactly):

```text
single_circuit   floor 10.0   eps 0.00958458 (relative, keep_scale 9.58458)
  1 behaviour.a.weight   s_beh 2.0048   s_keep 0       score 209.17   selected
  2 head.weight          s_beh 2.9483   s_keep 12.733  score 0.23137
  3 embed.weight         s_beh 0.94327  s_keep 4.4004  score 0.21390
  4 dormant.weight       s_beh 0        s_keep 0       score 0
  5 retention.weight     s_beh 0        s_keep 11.620  score 0
split_circuit    floor 10.0
  1 behaviour.a.weight   s_beh 3.3828   s_keep 0       score 352.94   selected
  2 behaviour.b.weight   s_beh 2.8967   s_keep 0       score 302.23   selected
  ...
```

The split fixture is the second claim: a circuit spread over two tensors is reported as
two above-floor candidates, not collapsed to whichever half has the larger gradient.
`--check` also runs a hand-computed analytic gradient (`L = sum(Wx)` gives
`||∂L/∂W|| = ||x||`) so the norm itself is checked against arithmetic, not against
another implementation of the same reduction.

It also runs the chunked-vs-full proof on the planted module: both objectives in `full`
mode, in `chunked` mode with the default budget, and in `chunked` mode with a **1-byte**
budget (one tensor per `autograd.grad` call). Every per-tensor norm must agree to
`< 1e-12`, the 1-byte run must produce more than one chunk, and the dormant tensor must
read `0.0` through `allow_unused=True` instead of aborting. The result is emitted as the
`chunking` block (`ok`, `max_abs_diff`, chunk counts, unused norm) and folded into
`ok`, so a chunking regression fails the check instead of passing quietly.

The checks are on the emitted document, so a fixture that stops discriminating reports
`ok: false` and exits 1 instead of passing quietly — the failure mode that made an
earlier selector look validated on a degenerate contrast.

## Output

One JSON document (schema `jdewitt-sensitivity-v1`, contract
`schemas.SCHEMAS['sensitivity.command.json']`, enforced at emit time):

```text
schema, command, form            run | check
score, selection_rule            the formula and the rule, in words
eps                              {eps, source, eps_relative, keep_scale, definition}
floor, top                       the stated floor and truncation
objective                        behaviour + keep definitions, and each loss value
parameters                       tensor count, tied aliases, non-floating count
passes                           loss_evaluations, backwards, grad_mode, chunks, note
gradient                         mode, chunk_bytes, chunk_bytes_source, chunks,
                                 largest_chunk_bytes, rule, memory
tensors[]                        name, shape, numel, s_beh, s_keep, score, rank, skipped
selection                        count, names (rank order, above the floor)
summary                          counts, max/median score, zero-behaviour/zero-retention
weights                          sha256 before/after, unchanged, written:false
tokens_generated                 0
assumption, method_note, warnings, elapsed_s
```

`warnings` names the ways a run can be honest but useless: the retention set moved no
tensor (so `eps` fell back to the 1e-12 floor), every tensor cleared the floor (so the
floor did not discriminate), or nothing cleared it (so either the contrast does not
separate on this model or the floor is above the gradient scale).

## Limits

- Tied parameters are visited once (`named_parameters` dedupes); `parameters.tied_aliases`
  reports how many aliases were folded, so a tied embedding/`lm_head` is not counted twice.
  The rule is stated under **Tied parameters** above.
- Chunking bounds the gradient table, not the weights or the activation graph: the peak is
  `weights + largest chunk + activations`, so a checkpoint whose weights alone fill the
  card still cannot run. A single tensor larger than `--grad-chunk-bytes` is its own
  chunk and sets the floor; `gradient.largest_chunk_bytes` reports it.
- A non-floating parameter (an integer table exposed as a parameter) cannot carry a
  gradient: it is listed with zeros and a `skipped` reason rather than dropped.
- One objective per set. A behaviour contrast that needs several losses has to be summed
  inside the supplied callable; the estimator will refuse anything that is not one finite
  scalar, which is deliberate — a silently reduced batch is how a ratio stops meaning
  anything.
- The retention objective is the model's own next token, so a checkpoint that cannot
  predict its retain text at all gives every tensor a large `S_keep` and a flat ranking.
  That is reported as a flat ranking (`max_score` near the floor), not as a finding.
- A model run needs the `fit` extra (torch, transformers) and a checkpoint. Without them
  the command refuses with `SENSITIVITY_EXTRA_MISSING` and loads nothing; `--check` needs
  torch only.
