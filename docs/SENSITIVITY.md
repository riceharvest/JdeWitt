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

Two contrasting trajectory sets, one scalar objective each, one zeroed-grad backward
per objective:

```text
S_beh[θ]  = || ∂L_beh / ∂θ ||₂        # behaviour objective, contrast A vs contrast B
S_keep[θ] = || ∂L_keep / ∂θ ||₂       # retention objective, next-token loss on retain text
score[θ]  = S_beh[θ] / (S_keep[θ] + eps)
```

Every tensor's `.grad` is read after the backward and then cleared. A tensor that the
objective never touches keeps `.grad is None` and scores **exactly 0.0** — it is never
given eps-division noise, so "this tensor is in neither loss" is a number a reader can
trust rather than a small one they have to interpret.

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
it and this one can. The cost is the same order: two backward passes over the model,
independent of how many tensors it has.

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
passes                           loss_evaluations, backwards, note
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
