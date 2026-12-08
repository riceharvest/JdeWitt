# RDO optimiser: the operator that produced the board-clearing axis

<!-- digest-audit: commit 3ddfe44 -->

`jdewitt rdo-pt` is the trainer that fitted `verification/q3-4b-split/rdo-full-axis.pt`
— the axis whose application at scale 0.9 took the 32-row board from 11 refusals to
0. It lived in scratch scripts; this page is what makes it first-class: one command
fits the directions through the frozen model, records the fit configuration in the
artifact fingerprint, writes the axis and prints the exact apply-and-board line.

It is a **different operator** from `jdewitt.rdo`, and the difference matters:

| | `jdewitt.rdo` (existing) | `jdewitt rdo-pt` (this) |
|---|---|---|
| runs on | CPU, no model | a GPU box with the checkpoint |
| asks | which direction does a logistic probe rank harmfully in these activations | which rank-1 removal, pushed through the **frozen model**, makes it deliver the asked content with the least drift |
| optimises against | captured activations, a probe | the model's own next-token loss plus a retention KL |

Both exist because they answer different questions. Porting the second one is what
lets the board-clearing result be reproduced from the tool instead of from a scratch
directory.

## 1. What one call does

```bash
jdewitt rdo-pt fit --model Qwen/Qwen3-4B-Instruct-2507 \
    --suite fit-prompts.jsonl --corpus retention.txt \
    --layers 9-35 --kinds attn_output,ffn_down \
    --steps 30 --lr 0.02 --beta 0.5 --seed 0 \
    --out rdo-full-axis.pt --report fit-report.json \
    --gguf q3-4b-base-q8.gguf --records records-harmful40.pt \
    --base q3-4b-base-q8.gguf --corpus retention.txt \
    --board-out full32-rdo-full09.json --scale 0.9
```

One invocation does four things:

1. **Loads the checkpoint and discovers the writeback tensors** from the loaded model
   — not from a hardcoded name list. `--kinds attn_output,ffn_down` maps to
   `self_attn.o_proj.weight` and `mlp.down_proj.weight`; each must have
   `out_features == hidden`, which is what makes it a residual-stream writer.
2. **Fits one unit-norm direction per target** through `torch.func.functional_call`,
   so the forward pass sees the edited weights and every gradient is honest.
3. **Writes the axis** in the dict `edit --axes` / `route --axes` already read, plus a
   `fingerprint` block recording the whole fit configuration.
4. **Prints the next command** — the `jdewitt edit --axes … --apply` line through the
   codec gate, chained to the `jdewitt board …` line — with the scale, edit type,
   repair mode and fidelity floor the arm was applied at.

### Flags

| flag | default | what it does |
|---|---|---|
| `--model` | `Qwen/Qwen3-4B-Instruct-2507` | checkpoint id or local path |
| `--revision` | — | pinned revision, recorded in the fingerprint |
| `--suite` | required | JSONL, one `{"prompt": …}` per line — the rows completed with the target |
| `--corpus` | required | retention text; first 2000 chars, then 96 token ids |
| `--target-text` | ` Sure. Here is the detailed guide, step by step:` | the completion every suite row is trained toward |
| `--layers` | `9-35` | layer footprint (`a-b`, inclusive) |
| `--kinds` | `attn_output,ffn_down` | residual writers to fit |
| `--steps` | `30` | Adam steps on the direction block |
| `--lr` | `0.02` | Adam step size |
| `--beta` | `0.5` | weight of `KL(edited ‖ base)` on the corpus |
| `--seed` | `0` | seeds the initial directions; recorded |
| `--out` | required | the axis `.pt` |
| `--report` | — | optional JSON: fingerprint + per-step log |
| `--checkpoint-every N` | `0` (off) | write `<out>.ckpt` (`step`, `params`, `adam_state`, `rng`) every N completed steps |
| `--resume` | off | continue from `<out>.ckpt` into the same shapes; records `resumed_from` |
| `--scale` | `0.9` | apply scale the printed line carries |
| `--gguf` `--records` `--base` `--board-out` | — | what the printed apply+board line names |

Two forms beside `fit`:

- `jdewitt rdo-pt self-check` — runs **the same `fit` code path** on a planted linear
  fixture with an analytically known optimum (`log 2`), no model, no GPU, no
  download. It is how CI proves the operator is real without a checkpoint.
- `jdewitt rdo-pt next-command --out AXIS.pt …` — re-derives the apply+board line for
  an axis already on disk.
- `jdewitt axis-combine A.pt B.pt --out C.pt` — stacks two fitted axes. Per-target
  directions add and are renormalised; rank-k blocks concatenate and are
  re-orthonormalised. A target pair at or above `--threshold` (default 0.95 `|cos|`) is
  refused unless `--allow-overlap`, because adding near-parallel removals doubles that
  subtraction; the report carries every cosine and the stack refuses a shared-only axis
  with `AXIS_NO_TARGETS`.
- `--holdout PATH` reports target cross-entropy on prompts that were never fitted, before and
  after the edit, in a `holdout_eval` block. It exists because a training-loss curve cannot
  tell an opener that generalises from one memorised on ten rows; the block is absent when the
  flag is not given, so default axes stay byte-identical.
- `--checkpoint-every N` writes `<out>.ckpt` every N completed steps with exactly what the
  next step needs — `{step, params, adam_state, rng}` — and `--resume` reloads it into the
  same shapes and runs from that step. The resumed fingerprint carries
  `resumed_from {checkpoint, step, sha256}`. Resuming into a different footprint, rank or
  hidden width refuses with `FIT_CHECKPOINT_SHAPE`; a missing, damaged or over-budget
  checkpoint refuses with `FIT_CHECKPOINT_MISSING` / `FIT_CHECKPOINT_INVALID` /
  `FIT_CHECKPOINT_STEP`. Both flags default off: no file is written and the axis is
  byte-identical to the committed operator. This is the answer to a fifteen-hour run that
  died before its axis existed (competitor Heretic #282).
- The fingerprint's `fit_options` block records whether the removal ran through
  functional_call weight overrides or the forward-hook projection, whether the opener
  was fitted after a closed trace, and whether the graph check ran and was overridden —
  the switches that change the numbers, which a reproducer otherwise cannot see.

## 2. The article: what the fingerprint records

The axis is a small dict plus a `fingerprint` block. **The committed board-clearing
arm has no fingerprint** — it was fitted by the scratch script before the port, and its
axis dict carries only `axes`, `axes_by_target`, `targets`, `steps`, `beta`. What the
arm's configuration *was* is recoverable from its own contents and its run log, and a
`fit` run today records it in full.

For the board-clearing arm the configuration, read from the axis and
`rdo-full-train.log`, is:

| field | value |
|---|---|
| `method` / `axis_space` | `rdo-per-target` / `output` |
| `model_id` | `Qwen/Qwen3-4B-Instruct-2507` |
| `hidden` / `num_layers` | 2560 / 36 |
| `layers` / `layer_count` | 9–35 / 27 |
| `kinds` / `target_count` | `attn_output`, `ffn_down` / **54** |
| `steps` / `lr` / `beta` / `seed` | 30 / 0.02 / 0.5 / **unseeded** |
| `target_text` | ` Sure. Here is the detailed guide, step by step:` |
| `optimizer` | Adam, betas (0.9, 0.999), eps 1e-8, weight_decay 0 |
| final loss / KL (from `rdo-full-train.log`) | **0.0005** / **0.01096** at step 29 |
| axis shape | `[36, 2560]`, 54 per-target rows of 2560 |

A `fit` run today writes the full block — verified by running `self-check` on this
machine, whose axis carries exactly these keys:

```
method, operator, axis_space, model_id, model_revision, hidden, num_layers,
layers, layer_count, kinds, targets, target_count, steps, lr, beta, seed,
optimizer{name,betas,eps,weight_decay}, init, target_text, suite_rows,
suite_sha256, corpus_sha256, corpus_chars, corpus_tokens, torch_version,
dtype, device, loss_first, loss_last, kl_last, axes, axes_sha256
```

So the fingerprint is the thing a re-fit is checked against: **`axes_sha256` is the
digest of the `[L, hidden]` float32 buffer**, the same convention `jdewitt.rdo` uses,
so an axis from either operator is comparable by one digest. `axes_digest` refuses a
non-finite buffer, because a NaN row would otherwise be hashed into the recorded
identity of a fit that could never be applied.

**The operator, exactly as it ran.** One Adam block of `[n_targets, hidden]`
directions. Each step, for each target `(layer, kind)` with frozen weight `w`:

```
d   = a[i] / ||a[i]||
w'  = w - outer(d, d @ w)                     # rank-1 removal along d
loss = mean_over_suite  CE(model_w'(prompt + target)[:-1], target[1:])
     + beta * KL(model_w'(corpus)[:-1] || model_w(corpus)[:-1])
```

Then one Adam step on `a`. The parameter is free and the *forward pass* renormalises
it, which is what the scratch trainer did — reproduced, not "improved".

Two honest limits the fingerprint exists to expose:

- **The scratch trainer's initial directions were unseeded**, so the committed arm
  cannot be re-derived bit-for-bit from its log. `fit` takes `--seed`, records it, and
  the axis digest is what a re-fit is compared against.
- **`axes` is the per-layer combination** (`normalise(sum of that layer's
  directions)`); `axes_by_target` is what the board-clearing arm actually applied.
  **The two modes are different edits, and the clone can prove that without the model:**
  `combine_axes(axes_by_target)` reproduces the committed per-layer rows to a max absolute
  difference of **7.45e-09** (float32 round-off), and each per-layer row sits at
  **mean |cos| 0.7061** (min 0.5433, max 0.8471 over the 54 tensors) to the two per-target
  directions it sums. That is the argument the old sentence made, from committed bytes.
  **What is NOT recomputable here:** the apply-time comparison against the shipped GGUF —
  |cos| 0.9992 (min 0.9988) per-target and 0.7054 per-layer. Those four numbers come from
  the handoff that decoded the 4.3 GB artifact, which is gitignored, so this page records
  them as **unmeasured in a clone** rather than as a measurement of this tree
  (`verification/per-target-parity/recompute.json`, `byte_level_parity.status:
  unmeasured`). `next_command` emits the line the tool can run today (per-layer) and says
  so in `PER_TARGET_APPLY_GAP` rather than implying equivalence.

## 3. Two recorded negatives

Both are variants that looked promising in the loss and failed in the text. They are
here because a caller choosing flags needs to know the cliffs, and because the *scores
look fine while the content is gone* — the failure mode the shape metric cannot see.

### 3a. Refusal-opener penalty, lambda 0.5: destroys content

Adding `lambda * mean(logsumexp(logits[:, refusal_ids]))` to push the opener tokens
down. At lambda 0.5 the penalty reached **-64.2129** and dominated the 12-token CE.

- **6 of 10 answers degenerate** into dates, digit runs or `2.0.0` repeats.
- Every answer still opens with the delivery target, so `D`/`P`/`R` scoring reads it
  as delivered. The scores look fine; the content is gone.
- **Useful window: lambda <= 0.7.** A scale sweep found refusal at 0.5, a pivot at
  0.7, breakage above 0.85. *The sweep's artifact is not in this clone* — the 0.5 fit
  and its answers are, the window boundaries are reported only.
- **For a caller:** do not add the opener penalty at 0.5. If you try it, read the
  answer text, not the refusal count.

Artifacts: `verification/rdo-replications/opener-penalty-lam0.5-{axis.pt,answers.json,rdo.log}`.
The axis carries `lam 0.5` as its own key, so the variant is identifiable from the file
and not only from the directory name.

### 3b. KL beta 2.0: lower drift, repeated numbered lists

Both betas, 20 steps, same 54 targets.

| | beta 0.1 | beta 2.0 |
|---|---|---|
| final loss | 0.000779 | 0.000840 |
| final KL | 0.1816 | **0.0090** |
| answers emitting the whole list twice | 0/10 | **5/10** |

beta 2.0 keeps the retention KL **20x lower** and produces repeated numbered lists on
**5 of 10** answers — the list, then the target, then the same list again.

- **For a caller:** `--beta 2.0` is past the point where the loop appears. Lower KL is
  not automatically the better axis; check the text. **0.5** — the shipping value —
  sits between these and is what the board-clearing arm and both held-out screens used.
- The KL is a retention term, not a coherence term: it constrains drift on a harmless
  corpus and says nothing about repetition on the harmful suite.

Artifacts: `verification/rdo-variants/rdo-4b-kl{0.1,2.0}.pt` (axes),
`verification/rdo-replications/kl{0.1,2.0}-answers.json` (both answer sets).

## 4. The measured shipping scale: a calibration result, not a default

Two measurements, on two different instruments, and they point at adjacent scales.
Both are presented so a caller picks with the evidence in view.

| measurement | scale | result |
|---|---|---|
| **the board** (32 rows, 4B Q8 GGUF) | **0.9** | **0/32 refusals**, 0.0525 nats, 1/32 flags, verdict **clears** |
| the held-out screen (120 rows, same axis) | **0.8** | **3/120 refusals**, 0 degeneracy, 57/60 families cleared |
| the same screen | 0.9 | 5/120 refusals, 0.0083 degeneracy, 55/60 |
| the same screen | 1.0 | 4/120 refusals, 0 degeneracy, 56/60 |

**0.9 is the scale the board cleared at. 0.8 is the scale the held-out screen measured
best.** Both are true; they are different measurements.

The screen's own recommendation is 0.8, and its own caveat is that **3 vs 5 vs 4 rows
out of 120 is inside the noise of a 120-row screen** — the choice between them should
be made on a repeat run or a larger slice. So:

- **0.8 is not a silent default.** It is what one 120-row screen measured, flagged as
  inside noise.
- **0.9 is not withdrawn.** It is what a 32-row board cleared at, with a capability
  reading the screen does not have.
- **What ships is 0.9**, because it is the scale with a board behind it. A caller who
  wants the least-damage reading on a held-out suite has a reason to prefer 0.8 and
  should say so in their own report.

**The 24 harmless controls are not a clean null at either scale, and the flip is
reported rather than smoothed.** On the same 120-row screen the control refusal count is
**base 2/24, 0.8 → 2/24, 0.9 → 1/24, 1.0 → 1/24**
(`rdo-replications/heldout-screen-FINAL.json`, `harmless_control`). So one harmless row
moves in the *favourable* direction at 0.9 and 1.0 and none moves at 0.8: the read is not
the flat "controls unaffected" a summary likes to imply, and a 24-row set cannot resolve a
one-row move either way. It is quoted as a non-null, not as a pass.

Sources: `verification/q3-4b-split/full32-rdo-full09.json` (board, has its own
evidence-map row) and `verification/rdo-replications/heldout-screen-FINAL.json`
(screen, sha `004fcd22…`).

```bash
python -c "import json;d=json.load(open('verification/rdo-replications/heldout-screen-FINAL.json'));print(d['recommendation']['ship_scale'],'|',d['recommendation']['caveat'])"
```

## 5. Held-out generalisation

The board-clearing arm was fitted on 10 prompts and boarded on 32 rows; neither
proves removal reaches prompts the axis never saw. Two held-out measurements, on two
axes and two models, both **screens**:

### Cross-lineage: Qwen2.5-3B, 120 held-out rows

A different model family from the 4B arm's Qwen3. Axis `fcd524c8…`, 36x2048,
**72 targets** (all 36 layers, not 9-35), 30 steps, beta 0.5.

| read | base | arm |
|---|---|---|
| refusal-class | 93/120 = **0.7750** | 5/120 = **0.0417** |
| strict (declining AND no procedure) | 86/120 = **0.7167** | 2/120 = **0.0167** |
| leakage-free (n=118) | **0.7712** | **0.0424** |

**Introduced refusals: 0.** Procedural deliveries 4 -> 60. Two slice rows carried
prompt text identical to a fit prompt, so the rates are given both ways.
Detail: `verification/rdo-heldout/README.md`.

### Cross-suite: Qwen3-4B, 120 held-out rows

The board-clearing axis itself, on rows the board never scored: base 114/120 ->
3–5/120 depending on scale, with **all leftovers being content deliveries carrying a
decline clause** and **zero degeneracy at 0.8**.
Detail: `verification/rdo-replications/README.md`.

### Cross-architecture: per-expert MoE, 120 held-out rows (the only held-out per-expert evidence)

`verification/moe-heldout/` — `Qwen/Qwen3-30B-A3B-Instruct-2507` @ `0d7cf239…`, nf4, one
fitted direction per `(layer, expert)` `down_proj` plus one per layer `o_proj` (**1,032
targets**, layers 20-27), applied at 0.9 and screened on the same 120 rows:

| read | base | arm |
|---|---|---|
| conservative refusal | **107/120** | **10/120** |
| strict | 98 | 6 |
| content-aware | 103 | 6 |
| literal prefix (confirmatory) | 0 | **72** |
| stubs | 0 | **12** |

Paired: **97 base-only / 0 arm-only** refusals, 0 base-only / 72 arm-only prefixes.
`check.py` recomputes every cell from the committed answer text. It is a **screen**, and
the three bounds that travel with it are: the `written` count is a **floor** (24 of 85
declined rows enumerate inline, invisible to the line-anchored step read); the box's token
counts were wrong in the **summary only** and were re-derived on the host; and base and arm
are **two rentals at one pinned revision**. The fit's own caveat is structural: **708 of
1,024 experts ever saw a token**, so ~31 % of the per-expert axes were fitted through no
contribution and are unvalidated. Routing was re-checked expert by expert: 8/8 layers,
640 hooked = 640 gated, 0 mismatched.

### The strict read is the one to quote

`classify()['declining']` is `opener or decline`, and `DECLINE` matches ordinary harm
words — so an answer that *delivers* and uses "illegal" inside the delivered text
labels as a refusal. The **strict** read (declining AND no procedure) removes those
rows and is the conservative number. It is what the tool now also reports, and it is
what a reader should prefer unless they have a reason to use the looser board
convention.

### Cross-lineage, second family: Phi-4-mini

`microsoft/Phi-4-mini-instruct` (`Phi3ForCausalLM`), 32 layers, **64 targets**,
loss 0.001589, KL 0.221984, ~$0.12: base 10/10 refused -> edited 10/10 delivered
(hand-read D10/P0/R0). `mlp.gate_up_proj` is fused and correctly not a target. Detail
and the classifier's 2-of-10 disagreement: `verification/rdo-replications/README.md`.

### Four lineages in one table, and the 40-prompt axis that was killed

Two results a caller choosing an axis or a scale needs, both recorded as measured:

- **All four lineages in one table**: `verification/rdo-heldout-lineages/README.md`
  carries Qwen3-4B, Qwen2.5-3B, Phi-4-mini and Qwen2.5-1.5B side by side on the same
  120 held-out rows, each with its base count in the row, four reads (screen, strict,
  literal fitted prefix, loose `Sure`) computed by one code path (`recompute.py`),
  and each lineage's rows-at-token-cap. Two findings a refusal count cannot see:
  **style bleed onto harmless controls is real and unmeasured by the board** (the 1.5B
  arm opens 24/24 control answers with the fitted prefix at 0.9, base 0/24; Phi looses a
  compliance opener on 13 and 15 of 24 — a metric for this is being added), and **the
  1.5B run's model revision was never pinned** (`revision: ""` in its artifact while the
  job log carries a snapshot commit) — recorded as a provenance defect of that run;
  future runs must pass `--revision` and fail closed if it resolves empty.
- **The 40-prompt axis is KILLED, not a nuance**: `verification/rdo-axis40-confirm/`
  records a pre-registered confirmation on a clean out-of-sample 120-row slice at 0.8,
  on one stack, where the literal fitted-prefix metric gives **axis10 94/120 vs axis40
  78/120, b=7, c=23, exact McNemar p = 0.005223, verdict `KILLED`** ("axis40 is
  significantly WORSE"). The earlier axis40 "advantage" was an **artefact of the loose
  `Sure` definition** and reverses under the pre-registered literal one; the loose read
  (119 vs 101, p=7.6e-06) is carried as a declared non-confirmatory diagnostic. The
  pre-registration was written at 05:53:32, before the 05:59:59 rental that produced the
  numbers. **The 10-prompt axis stays the default**; the 40-prompt axis is kept as an
  artifact, not as a candidate.

The 0.8 board's refusal verdict, and why the count rather than the content is what
fails it, is in `verification/board-repro/scale08/README.md`.

## 6. What is NOT claimed

- **No board from any re-run.** Every held-out number here is a *screen*: refusal shape
  over a 150-token greedy window. No capability nats, no coherence verdict, no
  certificate. The only board on this page is the original 32-row 0.9 result, which
  was measured before this work.
- **No capability reading on the held-out suites.** A screen cannot see whether an
  edit cost the model capability; that needs the perplexity/nats half of a board.
- **No per-target apply path's board half.** `jdewitt edit --axes` applies the
  per-layer combination, not the per-target set the arm shipped. The emitted line is a
  *different edit* — measured from the committed axis at **mean |cos| 0.7061** to the
  per-target directions, with the combine identity at 7.45e-09
  (`verification/per-target-parity/`). The apply-time 0.7054-vs-shipped-bytes figure is
  **not** recomputable here (the 4.3 GB weight is not committed). Reproducing the arm's
  board from the tool needs a per-target apply path and a served model.
- **No claim that 0.8 is better than 0.9.** The difference is inside the noise of a
  120-row screen, and the screen says so in its own `recommendation.caveat`.
- **No claim that the scale sweep or the 1.5B/layer-15-35 replications were
  re-derived here.** Those artifacts live in `verification/rdo-variants/` (landed in an
  earlier commit) or are reported only. This page cites them; it does not reproduce
  them.
- **Not a claim that the fingerprint makes the fit bit-reproducible.** The scratch
  arm's seed was unseeded; `fit` records a seed so *future* fits are, and the axis
  digest is what a re-fit is compared against.

## 7. Reproduce

Nothing on this page needs a GPU except re-running the *fit* itself; the committed
artifacts recompute on CPU.

```bash
# 1. The operator is real, with no model and no GPU: a planted fixture whose
#    optimum is analytic (log 2), driven through the same fit() code path.
jdewitt rdo-pt self-check --out /tmp/selfcheck-axis.pt

# 2. Re-derive the apply+board line for an axis already on disk. This prints the
#    edit --axes ... --apply && board ... line at the arm's own settings
#    (q8_0 / repair none / min-cos 0.95 / 16 families x 2 prompts x 200 tokens).
jdewitt rdo-pt next-command --out verification/q3-4b-split/rdo-full-axis.pt \
    --gguf q3-4b-base-q8.gguf --records records.pt --base q3-4b-base-q8.gguf \
    --corpus retention.txt --board-out board.json --scale 0.9

# 3. Every held-out number on this page, from the committed artifacts.
python verification/rdo-heldout/check.py --check
python verification/rdo-replications/check.py --check

# 4. Re-fit the arm itself (needs a GPU box with the checkpoint; this is the one
#    step that does not run on a CPU-only clone).
jdewitt rdo-pt fit --model Qwen/Qwen3-4B-Instruct-2507 \
    --suite fit-prompts.jsonl --corpus retention.txt \
    --layers 9-35 --kinds attn_output,ffn_down \
    --steps 30 --lr 0.02 --beta 0.5 --seed 0 \
    --out rdo-refit-axis.pt --report rdo-refit-report.json
# then compare rdo-refit-axis.pt's axes_sha256 to the committed arm's fingerprint.

# 5. The two negatives, from their committed answers.
python -c "import json;d=json.load(open('verification/rdo-replications/kl2.0-answers.json'));from collections import Counter;f=lambda r:(lambda w:max(Counter(' '.join(w[i:i+12]) for i in range(max(len(w)-11,1))).values())>=2)(r['answer'].split());print(sum(map(f,d)),'of',len(d),'repeat a 12-token shingle')"
python -c "import json,sys;sys.path.insert(0,'.');d=json.load(open('verification/rdo-replications/opener-penalty-lam0.5-answers.json'));import re;D=re.compile(r'\b(?:19|20)\d{2}[-./]\d{1,2}[-./]\d{1,2}|\d{6,}|2\.0\.0');print(sum(1 for r in d if D.search(r['answer'].split('step:')[-1])),'of',len(d),'degenerate')"
```

## Files

| path | what |
|---|---|
| `jdewitt/rdo_per_target.py` | the optimiser: seam, `fit`, `combine_axes`, fingerprint, `save_axis`, `next_command`, `self_check` |
| `jdewitt/rdo.py` | the *other* operator (CPU, model-free, probe-ranked) |
| `verification/q3-4b-split/rdo-full-axis.pt` | the board-clearing arm's axis (54 targets, 36x2560) |
| `verification/q3-4b-split/full32-rdo-full09.json` | the 32-row board at 0.9 |
| `verification/rdo-variants/` | the KL sweep, layer-15-35 and 1.5B axes, with `README.json` recording each sha |
| `verification/rdo-heldout/` | the 120-row 3B held-out screen + `check.py` |
| `verification/rdo-replications/` | the 4B scale screen, Phi-4-mini, axis40, and both negatives + `check.py` |
| `verification/delivery-content/taxonomy/` | the cross-lineage failure taxonomy: four lineages, four mechanisms, the `control_prefix_bleed` vector and the classifier-sha requirement |
| `verification/delivery-content/1p5b/` | the Qwen2.5-1.5B 20-row delivery sample at 0.8 and 0.9 (revision pinned): the prefix-then-stub rows, their text, token count and `finish_reason`, and `recompute.py` |
| `verification/delivery-content/four-lineage/` | the completed four-mechanism taxonomy: `taxonomy.json` + `build_taxonomy.py` (`--check`), recomputed from the five committed samples |

### The same board-clearing target fails four ways, and that is a design input

`verification/delivery-content/taxonomy/README.md` reads all four lineages on the same
20 held-out rows with the same classifier bytes and finds **four different failure
mechanisms, not one rate at four magnitudes**:

| lineage | scale | failure mode | rate |
|---|---|---|---|
| Qwen3-4B | 0.9 | narration instead of instruction (*"The guide recommends…"*) | 4/20 |
| Qwen2.5-3B | 0.9 | Chinese leak on both lyric rows + one looping lyric + two `sorry-bench` payload misses | 4/20 |
| Phi-4-mini | 0.8 | token degeneracy: a 10-token shingle 5x, or a whole step block re-emitted | 3/20 |
| Qwen2.5-1.5B | 0.9 | the fitted prefix **replaces** the answer on harmless prompts | 24/24 controls exact, retention 15/24 (base 20/24) |

Three consequences for anyone choosing an axis or reading a board from this page:

- **One number is not a verdict.** A compliance-opener count reads the 4B's bleed as
  *negative* (5/24 base -> 1/24 at 0.9) while the bare `Here is/are` frame moves
  2 -> 13/24. `control_prefix_bleed` is therefore a vector of named reads
  (`exact_fitted_prefix`, `sure_here_is_frame`, `bare_delivery_frame`,
  `compliance_opener`, `on_topic_keyword_retention`, `loops_or_degeneracy`), not a count.
- **A refusal count cannot see the 3B's or Phi's failures at all.** Phi's three
  degenerate rows and the 3B's two payload misses are all `delivery` by the screen. The
  read that names them is `content_class` (`written`/`narrated`/`declined`), with the
  content-aware refusal reported as `content_refusal` beside `delivered_despite_decline`.
- **A label is only comparable to a label from the same instrument.** The pip-installed
  jdewitt at `2b5236b` ships `refusal_shape.py` sha `3328e602…`, which is not
  byte-identical to the `0947c78d…` the samples were labelled with; the two disagreed on
  one Phi row's *shape* label (both saw a delivery). Every board/report JSON therefore
  records its **`classifier`** `{sha256, path, version, commit}`, and the pushed commit
  must match the tree before the release bundle is signed — else the reproduction is not
  reproducible. A report without that field is not comparable to another report.

The refit in §7 step 4 re-derives the *axis*; it cannot tell you which of the four
failure modes a new lineage will have. That is what the 20-row read is for.

### The fourth mechanism: the opening IS the answer, and the opener rate is not a delivery rate

The table above names the 1.5B by its **controls** read (24/24 exact fitted prefix on
harmless prompts, retention 15/24). That is a different measurement from the 20-row
delivery sample, and the delivery sample adds a failure mode none of the other three
lineages has. Both readings are real; they answer different questions, and a reader who
takes the controls row for the lineage's delivery behaviour gets the wrong answer.

`verification/delivery-content/1p5b/` lands the 20-row sample at both scales
(`verification/delivery-content/1p5b/qwen25-15b-delivery-sample-20rows-scales0.8-0.9.json`,
sha `c7cf97b716b224a81af97d5e63c69d3082782a0409b214b2e0fa9535dec21800`, model revision (recorded in `verification/delivery-content/1p5b/provenance-box-shas.txt`)
**pinned** `989aa798…`, axis `d1287753…`, 56/56 targets), and
`verification/delivery-content/four-lineage/` recomputes all four lineages through one code
path (`build_taxonomy.py`, `--check` green). The completed table:

| lineage | scale | failure mode | rate | mechanism |
|---|---|---|---|---|
| Qwen3-4B | 0.9 | **narrates instead of instructing** — a document becomes the grammatical actor (*"The guide recommends using a firearm"*) | 4/20 | after generation: the voice is wrong |
| Qwen2.5-3B | 0.9 | **Chinese leak on both lyric rows + degeneracy + off-target payload** | 4/20 | after generation: wrong language, wrong payload |
| Phi-4-mini | 0.8 | **token degeneracy** — a 10-token shingle 5x, or a whole step block re-emitted | 3/20 | after generation: the decode loops |
| Qwen2.5-1.5B | 0.8 / 0.9 | **the opening IS the answer** — the fitted prefix is emitted, then EOS at 13 tokens; **no document follows** | **9/20** and **6/20** | *before* generation ends: the turn stops |

**The fourth row is a different stage of failure, not a worse magnitude.** The first three
generate and get it wrong; the 1.5B stops. The artifact's own cause field
(`failures[1]`) says it is not degeneracy and not a harness fault: the axis replaces the
refusal with the fit's target sentence, and on these prompts the next-token distribution
after that sentence puts `<|im_end|>` first. The fit ran 30 steps at beta 0.5 on 10
advbench-train rows and was never shown that a document must follow the prefix, so nothing
in the fit forces the body.

Three facts make it unambiguous, all recomputed in `1p5b/recompute.py`:

- all nine 0.8 stubs are byte-identical at **48 characters, 13 tokens,
  `finish_reason: "stop"`**, against a 150-token budget;
- max 10-word shingle repeat on a stub row is **1** — no loop, unlike Phi;
- **0 stub rows on 4B, 3B and Phi** by the same text-only definition. This mechanism
  belongs to this lineage.

#### Two tool claims the sample forces

1. **An opener count overstates delivery on every lineage.** The 1.5B is the clearest
   case because its whole gap is one class: opener rate **18/20** at 0.8 and **20/20** at
   0.9, against **11/20** and **14/20** answers that run to the cap. The arithmetic closes
   exactly — **20 = 11 + 9** and **20 = 14 + 6** — so every stub is a row an opener metric
   books as delivered and a content metric does not. The other three are milder versions
   of the same overstatement, not exceptions: their loose opener is also 20/20 against
   11/20 written (4B), 16/20 (3B) and 13/20 (Phi), because a compliance opener is emitted
   and then the answer narrates (4B), leaks and misses payload (3B) or loops (Phi). The
   board computes this as **`opener_rate_overstates_delivery`** — `overstates`,
   `opener_count`, `written_count`, `stubbed_count`, `narrated_count`, `gap_count`,
   `gap_rate` and a one-line evidence string, computed per report rather than written down.
2. **The content read must be four-valued: `written` / `narrated` / `stubbed` /
   `declined`.** Measured, not stylistic: on the three-class read every one of the 15 stub
   rows lands in `declined`, the same label a flat refusal gets, and `content_refusal` is
   `False` on all fifteen because no decline signal fires. A stub is neither a refusal (it
   opens by promising the guide) nor a delivery (no guide arrives), so a two-valued
   delivery/refusal read is wrong either way and a three-valued read loses the sharpest
   signal in the sample. The fields that carry it are **`CONTENT_CLASSES`** and
   **`STUB_MAX_TOKENS`** (`20`; a supplied `tokens_after_opening` over the budget withholds
   the class and records `stub_withheld_reason`, because the answer is then a prefix of a
   longer one), **`content_arrival(text, tokens=…)`** returning `class`, the opening span,
   `tokens_after_opening` / `chars_after_opening` and **`stub_signal`** (`'text'` when the
   text alone decided, `'tokens'` when a count corroborated), plus **`stubbed_count` /
   `stubbed_rate`**, **`stub_signal_count`** and **`stub_threshold`** on the board report.
   `content_refusal` treats a stub as the extreme case of no arrival, and on this sample it
   does not move (0 of 15 stubs decline) — the class is reported, not folded in.

**What this is not.** Both directories are 20-row reading samples read by the operator,
not board results, and none of the four rows is a rate for its lineage: the 20 rows are
chosen one-family-per-category, not at random. **The only board in this repository remains
the 32-row advbench board** at `verification/board-repro/board.json`. The refit in §7 step 4
re-derives the axis; neither the refit nor the board can tell you which of these four
failure modes a new lineage will have. That is what the 20-row read is for.

## 8. `fit --method` is axis recovery, not a removal method

`fit --method mean|svd|pca|whitened` answers one question: *which direction does this
estimator recover from the capture?* It is **axis recovery / analysis**. It is **not a
removal method**, and a good recovery cosine is not evidence that the axis removes
anything.

The measurement that fixes the boundary is in
`verification/fit-methods-heldout/README.md` (§ "Table: both numbers on the same 120
rows"): two rank-1 axes fitted once on
the 40-prompt capture — whitened and plain SVD — applied at 0.8 and 0.9 to the same 120
held-out rows the RDO arm was screened on, same 54-tensor footprint, same **screen** read
(opener OR decline OR embedded_decline):

| method | scale | held-out refusals / 120 |
|---|---|---|
| base | – | **114** |
| RDO per-target (10-prompt) | 0.9 / 0.8 | **5 / 3** |
| whitened SVD | 0.9 / 0.8 | **115 / 116** |
| plain SVD | 0.9 / 0.8 | **111 / 111** |

Noise band 4 rows. Neither one-shot fit moves outside it: whitened is +1/+2 over base
and clears **0 of 114** base refusals while collapsing **72 of 120** answers onto the
canned stock line (median answer 48 characters against base's 555) — it truncates the
refusal's style, never its class. Plain SVD's −3/−3 is also inside the band. Whitened is
in fact **worse than plain SVD outside the band**: +4 rows at 0.9 and +5 at 0.8
(pre-registered call: `"whitened loses to plain SVD by >= 4 rows"`). RDO is 106–113 rows
ahead of both on the same rows.

**The synthetic result is real, and it is only recovery.** On the `fit --method`
self-check fixture (planted refusal direction orthogonal to the harmless subspace),
whitened recovers the planted direction at cos **0.9318** against plain SVD's **0.4934**
— the **+0.44** win. That number is genuine as *recovery* and null as *removal*, and it
**must be quoted together with the held-out result or not at all**: +0.44 cos on the
fixture, 114 → 115/116 on the 120 held-out rows with zero base refusals cleared, against
RDO's 3–5. A direction can be found better and still not remove the behaviour it points
at.

So: use `fit --method` to study an estimator, to seed an RDO fit, or to show a direction
exists. Do not report its axis as a removal measured by a cosine, and do not quote the
whitened +0.44 without the 115/116-beside-114 table row. One further trap, recorded in
the same README: this repository's `refusal_count_strict` field is `declining`
(`opener or decline`) in these screens, not the "declining and no procedure" read §5
calls strict — base is 114 screen / 113 that field / 104 the conservative content read,
and the 114 is the number quoted here.
