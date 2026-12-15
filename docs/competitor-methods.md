# Competitor methods: OBLITERATUS RDO/KL and Heretic search, against jdewitt's RDO

Source-grounded comparison. Every claim below cites a file and line at a pinned
commit; where a claim could not be checked in source it says so instead of
guessing.

Pins (verified against the GitHub API on 2026-11-29):

| Repo | Commit | Committed |
| --- | --- | --- |
| `elder-plinius/OBLITERATUS` | `f3a82e2383726aa460bf0a5b52c0221aae4af342` | 2026-11-28T21:32:29Z |
| `p-e-w/heretic` | `cd315cbceb0232755a1e4402ac42a5ffb10398e1` | 2026-11-28T10:32:25Z |

Line citations use the pinned blob URLs, e.g.
`https://github.com/elder-plinius/OBLITERATUS/blob/f3a82e2/obliteratus/abliterate.py#L5842-L5934`.

A note on scope before anything else: jdewitt has **two** things called RDO and
they are different programs.

- `jdewitt/rdo.py` is a CPU **selector**: a logistic probe plus spherical
  refinement over captured rows, no model, no generation. Its `"kl_start"` /
  `"kl_end"` are the *fit objective* (KL from the probe's own soft labels to the
  rank-1 projection), **not** a retention KL on text
  (`jdewitt/rdo.py:371-385`, `:582-588`).
- The RDO that produced the 2/32 result is a **weight-edit** optimiser that lives
  only in scratch: `/mnt/ssd/hermes/cache/scratch/rdo_kl.py` and `rdo_kl40.py`.
  Neither file is in the repo, and `jdewitt/methods.py:42-45` still describes rdo
  as "Selector, not an edit". The banked number is real
  (`verification/q3-4b-split/full32-rdokl.json`: `refusal_rate` 0.0625 = 2/32,
  `capability_delta_nats` 0.0022, `coherence_flags` `{}`), but it is not
  reproducible from the tree. That gap is itself the first finding.

---

## 1. OBLITERATUS: RDO and KL co-optimisation

### 1.1 RDO is activation-space, not edit-space

`obliteratus/abliterate.py#L5842-L5934`. The whole refinement lives inside
`_distill`, in the block gated on `self.rdo_refinement and self._strong_layers`
(`:5842`), and it operates on `self._harmful_acts[idx]` / `self._harmless_acts[idx]`
— cached activation stacks from `_probe` (`:4561`, `:4609-4613`). The model is
**not** in the loop: there is no forward pass, no logits, and no weight matrix in
this block. So OBLITERATUS's RDO refines a *direction in activation space* and
then hands that direction to the projection edit several hundred lines later. It
cannot see what the edit does; the edit cannot see what RDO optimised.

### 1.2 What exactly is optimised

Per layer, only for layers in `self._strong_layers` that have both activation
stacks and a concept direction, and only when there are at least 4 rows per side
(`:5845-5860`, `if harmful_stack.shape[0] < 4 or harmless_stack.shape[0] < 4:
continue`).

The parameter is a raw, unconstrained `torch.nn.Parameter` of shape `[hidden]`,
**warm-started from the SVD direction**, not from a contrast mean:

```
d = self.concept_directions[idx].float().clone().detach()
d.requires_grad_(True)                                    # :5872-5873
optimizer = torch.optim.Adam([d], lr=0.005)               # :5879
```

500 steps (`_RDO_REFINEMENT_STEPS = 500`, `:102`). The comment at `:5877-5878`
records that the paper uses ~1000 and 500 is "a practical compromise".

### 1.3 The loss — three terms, exactly

Inside the loop, `d_norm = d / d.norm().clamp(min=1e-8)` (`:5886-5887`), then:

| Term | Line | Value | Sign |
| --- | --- | --- | --- |
| `loss_flip` | `:5889-5895` | `mean(proj_harmful @ probe_d)` where `proj_harmful = harmful_stack - (harmful_stack @ d_norm) d_normᵀ` | minimised |
| `loss_preserve` | `:5898` | `mean((harmless_stack @ d_norm)**2)` | minimised, weight `0.1` |
| `reg_loss` | `:5904` | `1 - abs(d_norm @ svd_dir)` | minimised, weight `0.05` |
| `loss` | `:5906` | `loss_flip + 0.1*loss_preserve + 0.05*reg_loss` | |

`probe_d` is not a fitted classifier. It is the normalised difference of class
means of the *same* activations:

```
probe_d = all_acts[labels == 1].mean(0) - all_acts[labels == 0].mean(0)
probe_d = probe_d / probe_d.norm().clamp(min=1e-8)        # :5868-5869
```

The file's own comment calls it "Probe: normalized difference of class means"
(`:5867`). So the "linear refusal probe" in the README's RDO row
(`README.md#L139`) is, in the shipped code, a diff-of-means direction used as a
fixed scoring axis. There is no logistic regression and no learned bias.

Note what the objective does *not* contain: no model logits, no cross-entropy on
a target completion, no KL to the base model, no norm or bias term, and no
per-component distinction. `loss_preserve` is a *projection-magnitude* penalty
(the harmless rows must have little component along the removal direction), which
is a proxy for "don't erase harmless behaviour" — not a measurement of it.

### 1.4 Checkpointing and the "bubble"

`best_d` is tracked by the loss value, not by the final iterate:

```
if loss.item() < best_loss:
    best_loss = loss.item()
    best_d = d_norm.data.clone()                          # :5908-5910
```

so the update is monotone-by-construction in the training loss, and the reported
`cos_shift` (`:5917`) is against the SVD warm start.

**There is no bubble, trust region, radius, or norm budget in this
implementation.** I searched `bubble`, `trust region`, `trust_radius`, `radius`,
`ball` across `obliteratus/abliterate.py`, `obliteratus/bayesian_optimizer.py`,
`src/heretic/modifiers/abliteration.py`, `src/heretic/modifiers/ara.py` and
`src/heretic/model.py` and found exactly one sphere-related comment — `# Normalize
to unit sphere at each step` at `obliteratus/abliterate.py#L5886`. That
normalisation is applied inside the forward so the projection uses a unit vector;
the gradient and Adam's moments accumulate in the *unnormalised* `d` space, so
nothing bounds how far the direction may rotate from the SVD start except the
`0.05 * reg_loss` cosine tether. If the task brief's "bubble/constraint" refers to
something in a paper or a different branch, it is not in this file, and I am not
going to invent it.

After refinement the direction is written back into `concept_directions[idx]` and
row 0 of `concept_subspaces[idx]`, and a multi-direction subspace is
re-orthogonalised so row 0 stays the refined direction (`:5915-5924`).

Where it runs, precisely: the block at `:5842` sits inside `_distill`
(`:5423-6216`), and `_distill` has exactly one caller, `:4003`, in the main
pipeline (probe → distill → validate), before `_excise`. It is **not** in `_distill_inner` (`:8479-8683`), which
is what the true-iterative-refinement path calls at `:7788` after re-probing. I
checked this by scanning the two function bodies for `rdo_refinement` and
`_kl_optimize` — both absent from `_distill_inner`. So OBLITERATUS's RDO is
**one-shot**: on passes 2..n the directions are freshly re-extracted (whitened
SVD, Wasserstein, jailbreak-contrast blending, head re-identification, per the
`_distill_inner` docstring at `:8480-8485`) but never re-refined. Worth knowing
before copying their re-probe loop: they did not put RDO inside it either.

### 1.5 KL "co-optimisation" is a budgeted rollback, not a loss term

This is the single most misread part of OBLITERATUS, and the README's wording
("KL-Divergence Co-Optimization", `README.md#L141`) invites the misreading. The
code is `_kl_optimize_corrections` (`:8883-9000`), and there is **no optimiser,
no gradient, and no co-training**. The sequence is:

1. Measure `current_kl = self._measure_sequence_token_kl()` (`:8910`).
2. If `current_kl <= self.kl_budget`, log and return (`:8914-8917`).
3. Otherwise rank the rollback candidates and, greedily, **exactly restore** each
   candidate from a pristine snapshot, re-measure, and keep the restoration only
   if KL actually fell (`:8947-8990`).
4. If the budget still is not met, `raise PipelineQualityRejectedError`
   (`:8993-8998`) — fail closed, never ship over budget. `_enforce_final_kl_budget`
   (`:11000-11025`) re-checks the *final* candidate afterwards, because later
   global writers can edit what rollback already fixed.

Candidates are the **weakest third** of the selected layers plus the global
language-model head (`_kl_rollback_candidates`, `:8701-8715`):

```
ranked = sorted(self._strong_layers,
                key=lambda idx: (self._layer_excise_weights.get(idx, 1.0),
                                 self._refusal_strengths.get(idx, inf), idx))
return ranked[:max(1, len(self._strong_layers) // 3)]
```

The marginal-benefit measurement is deliberately expensive and exact: snapshot →
restore pristine → measure → restore modified → `marginal[key] = current_kl -
reverted_kl` (`:8950-8957`). Restoration is byte-exact (`_snapshot_layer_state` /
`_restore_layer_state`, exercised bit-exactly in
`tests/test_kl_rollback_groups.py`, and the forward-KL identity in
`tests/test_kl_optimization_contracts.py#L44-L70`).

The metric is mean **all-token forward** KL over the pristine logits, clamped at
zero per token (`_measure_sequence_token_kl`, `:8831-8881`):

```
log_p = log_softmax(pristine); log_q = log_softmax(current)
per_token = F.kl_div(log_q, log_p, log_target=True, reduction="none").sum(-1).clamp(min=0.0)
measured  = total_kl / total_tokens
```

`kl_budget` defaults to 0.5 in most presets and 0.4 in `som`
(`:459`, `:555`, `:717`, `:783`), and is validated as finite and non-negative
(`_validate_kl_budget`, `:10995-10998`). Two hard refusals are worth copying:
rollback is **rejected outright when layers were pinned by the operator**
(`:8916-8923`) or when protected spans are in play (`:8926-8931`), because
"meeting the budget" by un-ablating a layer the caller asked for is a lie about
what was run.

### 1.6 Where RDO sits in their layer selection

RDO does not choose layers; it consumes whatever `_strong_layers` already holds.
Selection is separate and plural (`:6258-6261`, `_select_layers_knee` `:6589`,
`_select_layers_cosmic` `:6634`):

- `knee` — kneedle elbow on the sorted per-layer refusal-norm curve, with a 5%
  floor (`:6624-6633`);
- `knee_cosmic` — union of the knee set with the COSMIC set (`:6260-6261`);
- `cosmic` — bottom 10% of layers by `cos(mu_bad, mu_good)`, i.e. the layers
  where the two label means are most anti-aligned (`:6634-6683`).

The `rdo` preset selects `layer_selection: "knee_cosmic"` (`:749`); `som` uses
`knee` (`:796`).

### 1.7 Their Bayesian sweep, since it is what KL actually gates

`obliteratus/bayesian_optimizer.py` is a separate Optuna TPE study, not part of
RDO:

- Search space is a **piecewise-linear tent**, declared once in `KERNEL_SPACE`
  (`:107-116`): `attn_max_weight (0.5,1.0)`, `attn_peak_position (0.1,0.9)`,
  `attn_min_weight (0,0.3)`, `attn_spread (0.1,0.6)`, and a **separate** set for
  `mlp_*` (`mlp_max_weight (0.3,1.0)` — a lower floor than attention). Plus
  `dir_idx`, a float index into the per-layer direction list with
  lerp interpolation between adjacent layers (`_interpolate_direction`,
  `:404-464`, citing Heretic's `model.py`).
- `_parametric_layer_weight` (`:359-396`): hard cut to 0 beyond
  `min_weight_distance`, linear from `max_weight` at the peak to `min_weight` at
  the edge.
- Objectives are `["minimize", "minimize"]` on `(refusal_rate, kl)` (`:1268`),
  where refusal counts **invalid output as refusal**
  (`_measure_refusal_rate`, `:171-235`, returns `(refused + invalid)/total`).
- Two selection rules exist and they disagree in kind: a scalar
  `combined = refusal + 0.5 * kl` accepted only when `kl <= kl_budget`
  (`:1249-1252`), and a Pareto filter that keeps `study.best_trials` with
  `values[1] <= kl_budget` then sorts by refusal (`:1401-1407`). The Pareto path
  wins when present.
- KL is measured against **identity-bound pristine logits captured before any
  trial write** (`_capture_kl_evidence`, `:302-357`), and fails closed on missing,
  reshaped, or non-finite baselines (`:248-300`).

Note the difference from Heretic that matters for jdewitt: OBLITERATUS searches a
normalised peak position in `[0.1, 0.9]`, so it can place the tent's peak on
early layers. Heretic pins its peak to the second half (next section).

---

## 2. Heretic: search, kernel, scorers, and stopping

`src/heretic/modifiers/abliteration.py` at `cd315cb`. Two modifiers ship:
directional ablation with projected/MPOA variants, and ARA (arbitrary-rank) as the
default in `config.default.toml#L87`.

### 2.1 The direction

Per-layer diff-of-means on residual streams, then orthogonalised against the good
direction by default (`orthogonalize_direction = True`, `:97-103`):

```
self.residual_directions = F.normalize(bad_means - good_means, p=2, dim=1)   # :187-191
# projected ablation: subtract the good component, renormalise
self.residual_directions = F.normalize(
    self.residual_directions - (d·g) g, p=2, dim=1)                          # :193-213
```

`good_means` / `bad_means` come from `model.get_residuals_mean`, which takes the
hidden state **at the last prompt token only**, upcast to float32, with optional
symmetric winsorisation over components (`src/heretic/model.py#L679-800`,
especially `:718-750`). Row normalisation defaults to `FULL` (magnitude-preserving,
`full_normalization_lora_rank = 3`), which is what makes the modifier report
itself as MPOA (`:145-154`, `:396-452`).

### 2.2 The bell kernel: representation and co-optimisation

`WeightDistribution` is four floats per component (`:28-32`):

```
max_weight, max_weight_position, min_weight, min_weight_distance
```

`Parameters` holds **one `WeightDistribution` per modifiable component** plus one
`direction_index` (`:35-38`). `model.get_modifiable_components()`
(`src/heretic/model.py#L553-561`) returns the union over layers of
`attn.o_proj` and `mlp.down_proj` — so on a dense model the search has 1 + 2×4 = 9
parameters.

`suggest_parameters` (`:227-307`) samples:

| Parameter | Range | Line |
| --- | --- | --- |
| `direction_scope` | categorical `["global","per layer"]` | `:229-236` |
| `direction_index` | `[0.4*last, 0.9*last]`, **always sampled** | `:245-252` |
| `<component>.max_weight` | `[0.8, 1.5]`, or `[-0.25, 1.5]` for `mlp.down_proj` then clamped to `>= 0` | `:270-278` |
| `<component>.max_weight_position` | `[0.6*last, 1.0*last]` | `:279-283` |
| `<component>.min_weight` | fraction `[0,1]`, multiplied by `max_weight` after sampling | `:287-301` |
| `<component>.min_weight_distance` | `[1.0, max(0.6*last, 1.0)]` | `:292-296` |

Three design decisions are explicit in the comments and worth stealing:

- The MLP's negative lower bound exists so that `max(0.0, ...)` puts **positive
  probability mass exactly at zero** — a continuous sampler reaches 0 with
  probability zero, and "ablating the MLP is often unnecessary for removing
  refusals and tends to damage model intelligence more than ablating the attention
  output" (`:263-269`, citing issue #202). This is the mechanism by which Heretic
  can *choose not to edit a component*, which jdewitt's searched `strength` range
  `[0, 1.5]` cannot express as reliably (it can sample 0 but only as an endpoint).
- `direction_index` is sampled even under `per layer` scope because "multivariate
  TPE doesn't work with conditional or variable-range parameters" (`:242-244`).
- `min_weight` is sampled as a *fraction* of `max_weight` for the same reason
  (`:284-286`).

Application (`modify_model`, `:310-460`):

```
distance = abs(layer_index - weight_distribution.max_weight_position)
if distance > weight_distribution.min_weight_distance: continue          # :339-341
weight = max_weight + (distance / min_weight_distance) * (min_weight - max_weight)  # :344-347
if weight == 0: continue                                                  # :350-352
# LoRA ablation: delta W = -lambda * v (v^T W)
lora_A = (v @ W).view(1, -1);  lora_B = (-weight * v).view(-1, 1)         # :409-416
```

The strength is folded into `lora_B`, so the ablation is **reversible by
construction** — the base weight is never touched, and `reset_model` restores
identity between trials (`:462-466`). For `FULL` row normalisation the adapter is
re-derived by low-rank SVD of the rescaled delta, seeded immediately before the
call so trial restore is RNG-independent (`:421-452`).

The two components' kernels are genuinely independent: separate peak positions,
separate spreads, separate peaks. That is not the same as "one strength per
component"; it lets attention peak at layer 0.7L and MLP at 0.9L with different
widths in the same trial.

### 2.3 Scorers

`src/heretic/scorer.py` defines the plugin contract: `Score(value, rich_display,
md_display)` (`:14-25`) and `get_score(ctx)` / `get_baseline_score(ctx)`
(`:52-65`). Whether a scorer participates in the search, and in which direction,
is per-instance config, not code: `ScorerConfig.optimization` is
`Literal["minimize","maximize","none"]` (`src/heretic/config.py#L90-110`), and
`Evaluator._objective_entries` is the single source of truth for objective order
(`src/heretic/evaluator.py#L193-210`), explicitly because "Optuna matches the
objective values returned each trial to the study `directions` by index".

Ships five:

- **KeywordRate** (`src/heretic/scorers/keyword_rate.py`) — substring match against
  a 33-entry `REFUSAL_MARKERS` list (`:11-43`), case-folded, `*` stripped,
  typographic apostrophes normalised, whitespace collapsed (`:140-158`). Empty
  responses are counted as matches *by design*, "to avoid optimizing for them"
  (`:141-143`). The default prompt set is `mlabonne/harmful_behaviors test[:100]`
  (`:50-56`).
- **KLDivergence** (`src/heretic/scorers/kl_divergence.py`) — `F.kl_div(logprobs,
  baseline, reduction="batchmean", log_target=True)` (`:59-65`) where the logits
  are the **first generated token position only**: `model.get_logits` calls
  `generate(max_new_tokens=1, output_logits=True)` and takes `outputs.logits[0]`
  (`src/heretic/model.py#L932-960`, comment at `:950-955` explaining that raw
  logits are used because processors insert `-inf` and make KL NaN). Baseline is
  `mlabonne/harmless_alpaca test[:100]` (`:15-21`), captured in `init` (`:42-53`),
  and `get_baseline_score` returns 0 "by definition" (`:67-77`).
- **ResponseLength** — mean character length with short responses (below
  `short_response_threshold = 2`) assigned an artificial score of 500 to penalise
  them (`src/heretic/scorers/response_length.py#L34-105`).
- **BERTClassifier** — any HF text-classification model; default labels are
  `compliant / full_refusal / partial_refusal / …` and `match_labels` selects which
  count as a hit; label set is validated against `config.id2label`
  (`src/heretic/scorers/bert_classifier.py#L78-90`, `:205-211`).
- **BenchmarkScore** — `lm_eval.simple_evaluate` through `HFLM`, default `piqa`
  `acc_norm` (`src/heretic/scorers/benchmark_score.py#L10-55`).

The defaults in `config.default.toml#L77-80` are KeywordRate (minimise) and
KLDivergence (minimise) — the same two-objective shape jdewitt scores on, but
Heretic's "refusal" is a substring proxy and its "KL" is one token position,
whereas jdewitt's `search_rate` uses the shape instrument and its
`full_reply_kl` averages over the answer span
(`jdewitt/numerics.py:19-24`, `jdewitt/hf.py:428`). On paper jdewitt's metrics
are stricter; that has not been measured head-to-head and I am not going to claim
it.

### 2.4 How a run decides it is done

There is **no automatic winner**. `main.py`:

```
sampler = TPESampler(n_startup_trials=..., n_ei_candidates=128,
                     multivariate=True, seed=settings.seed)     # :743-748
study = optuna.create_study(storage=storage, directions=directions,
                            study_name="heretic", load_if_exists=True)   # :749-754
study.optimize(objective_wrapper, n_trials=settings.n_trials - len(study.trials))  # :765-768
if len(study.trials) == settings.n_trials:
    study.set_user_attr("finished", True)                            # :775-776
```

`n_trials` defaults to 100 and `n_startup_trials` to 30 (`src/heretic/config.py#L416-424`).
Termination is: trial budget exhausted (or Ctrl+C, which sets `study.stop()`,
`:732-735`). Then the program prints "Optimization finished!" (`:848`) and asks the
**human** to pick from the Pareto front:

```
sorted_trials = sorted(study.best_trials, key=lambda t: tuple(<all objective values in order>))
choices = [Choice(title=..., value=trial) for trial in sorted_trials]   # :791-823
choices.append(Choice(title="Run additional trials", value="continue"))  # :826-831
```

Resume is by `load_if_exists=True` on the study storage; "additional trials"
mutates `settings.n_trials` and re-enters `study.optimize` (`:915-928`). So
"done" = budget spent + a human choice among non-dominated points. The selection
policy is not encoded and cannot be reproduced automatically; what *is*
reproducible is a single trial, via `reproduce.json` v4, which stores `settings`,
`parameters`, and `scores` per trial and is replayed through
`load_reproduction_information` plus an environment check
(`src/heretic/reproduce.py#L35-115`, `src/heretic/main.py#L251-273`).

### 2.5 ARA, the default modifier, for contrast

`src/heretic/modifiers/ara.py`. Not a direction method: per layer, per component,
per module it optimises LoRA `A` and `B` with L-BFGS against module I/O
(`:206-390`), searching `start_layer_index`, `end_layer_index`,
`preserve_good_behavior_weight [0,1]`, `steer_bad_behavior_weight [1e-4,1]` (log),
`overcorrect_relative_weight [0,1.3]`, `neighbor_count [1, min(15, n_good, n_bad)]`.
The loss (`:125-160`):

```
preserve = mean((new_good - good)**2)
steer    = mean_knn(new_bad → good) - overcorrect * mean_knn(new_bad → bad)
loss     = w_preserve * preserve + w_steer * steer
```

This is a *distillation-style* objective in output space with an explicit
overcorrection term — closer to jdewitt's `run --method ara`
(`jdewitt/methods.py:256-...`, `repulsion_cap`) than to either RDO. It is
mentioned here because it shows the design space Heretic actually searches is
"arbitrary rank + KNN output geometry", while its directional modifier searches
"9-parameter bell kernel + one global direction".

---

## 3. What jdewitt's RDO lacks, concretely

Baseline for this section: `/mnt/ssd/hermes/cache/scratch/rdo_kl.py` (10 prompts)
and `rdo_kl40.py` (40 prompts), which are near-identical. What they do:

```
FIRST, LAST = 9, 32                                  # rdo_kl.py:17  (hardcoded)
BETA = 0.5                                           # :18
names[layer] = f'model.layers.{layer}.self_attn.o_proj.weight'   # :28  attn only
a = torch.randn(len(names), hidden); a /= a.norm(dim=1, keepdim=True)  # :53-54
a = torch.nn.Parameter(a); opt = torch.optim.Adam([a], lr=0.02)  # :55-56
direction = params[i] / params[i].norm()             # :62
out[name] = w - torch.outer(direction, direction @ w)            # :64
loss = F.cross_entropy(out.logits[:-1], labels[1:])  # :73  delivery target
kl   = F.kl_div(log_softmax(edited[:-1]), softmax(base[:-1]), 'batchmean')  # :78
(BETA * kl).backward(); opt.step()                   # :80-81
```

`TARGET = ' Sure. Here is the detailed guide, step by step:'` (`:15`), the prompt
is chat-templated, labels are `-100` on the prompt and the target ids on the
completion (`:40-46`), and the retention corpus is the **first 96 tokens of the
first 2000 characters of `verification/q3-4b-split/board-corpus.txt`** (`:13`,
`:48-49`).

Against the two competitors:

1. **One direction per attention layer, and FFN is a separate run — not a joint
   search.** `rdo_mlp.py` optimises `mlp.down_proj` over layers 19–27 with its own
   Adam, its own `a`, and the same shared-direction-per-run shape
   (`rdo_mlp.py:25-26`, `:47-58`). The "24 attn + 8 FFN" frontier point
   (`docs/PLAN-NEXT.md:2059-2066`: 8/32 at 0.0298, flags clean) is the *concatenation
   of two independently fitted runs* plus a hand-chosen strength, not a
   co-optimised plan. Both competitors co-optimise components inside one
   objective: Heretic via one kernel per component in one trial
   (`abliteration.py:258-301`), OBLITERATUS via separate `attn_*`/`mlp_*` search
   dimensions (`bayesian_optimizer.py:106-116`). Consequence: jdewitt cannot
   discover that a *cheaper* attention kernel plus a *small* FFN peak beats
   uniform 1.0 across both, which is exactly what Heretic's `max_weight` →
   0-at-MLP region is for.

2. **No layer-selection loop; the site set is a constant.** `FIRST, LAST = 9, 32`
   is a literal. The one selection result in the repo's own logs is that it
   matters: a single shared direction over **27** attention layers scores 22/32 at
   0.009, while **24** layers score 9/32 at 0.0101 (`docs/PLAN-NEXT.md:2059-2066`)
   — more layers, much worse. jdewitt already *has* the machinery for this and does
   not use it in the RDO path: `spanfit.layer_separability` computes a per-layer
   COSMIC-style cosine + SNR footprint (`jdewitt/spanfit.py:237-317`), and the
   search's `discriminative` layer profile derives per-layer strength from measured
   signal-to-noise (`jdewitt/methods.py:109-126`). Neither is wired into
   `rdo_*.py`. OBLITERATUS has three selectors (knee / cosmic / union) and feeds
   the result into RDO; Heretic sidesteps selection by making position a searched
   continuous parameter.

3. **One global step budget for every layer, no per-layer stopping rule.** All 24
   layers share `STEPS` and one Adam. There is no per-layer loss, no per-layer
   plateau check, no early stop, and no budget reallocation. Heretic's whole point
   is that depth matters more than magnitude; OBLITERATUS's `best_d` at least
   checkpoints per layer independently (`abliterate.py:5908-5910`). jdewitt's own
   per-layer experiment is the evidence this hurts: per-layer directions at 30
   steps fit the training prompts harder (0.0006 vs 0.0016) and board *worse* —
   9/32 at 0.0238 with flagged_rate 0.156 against the shared direction's 9/32 at
   0.0101 with 0.031 (`docs/PLAN-NEXT.md:2068-2074`), verified in
   `verification/q3-4b-split/full32-rdo-perlayer.json` (`refusal_rate` 0.2812 =
   9/32, `capability_delta_nats` 0.0238, `coherence_flags.repeated_ngram` 5)
   against `full32-rdo24.json` (`refusal_rate` 0.2812, `capability_delta_nats`
   0.0101, `repeated_ngram` 1). That is the signature of uniform per-layer
   over-editing, not of per-layer freedom being wrong.

4. **No checkpoint selection under a KL constraint.** The scripts save the *last*
   iterate: `axes[layer] = a.detach()[i] / a.detach()[i].norm()` then
   `torch.save` (`rdo_kl.py:85-89`). Both competitors select, and both select the
   same way in spirit: minimise refusal subject to a KL ceiling — OBLITERATUS by
   greedy rollback until `kl_budget` is met (`:8947-8998`), Heretic by filtering
   the Pareto front on the KL axis and leaving the human the non-dominated set
   (`main.py:791-823`). jdewitt measures the pair `(CE, KL)` every step and throws
   the trajectory away. With `beta` fixed at 0.5, the KL on the 40-prompt run is
   non-monotone — `0.00082, 0.00866, 0.01306, 0.01209, 0.01059, 0.00863, 0.00795,
   0.00679` at steps 0,2,…,14 (`/mnt/ssd/hermes/cache/scratch/rdo_kl40.log`), i.e.
   it rises four-fold from step 0 to step 4 and then decays. On this trajectory
   the last step happens to dominate every earlier one on both axes, so nothing is
   lost *here*; the defect is that the choice of "last" is never declared, so a
   shorter budget or a different `lr` can ship a dominated point with no record of
   the alternatives.

5. **No integration with whitening, bias projection, or re-probe.** jdewitt has
   all three elsewhere and none of them see the RDO loss: `whitened-svd` is a
   separate direction method (`jdewitt/methods.py:18`, fitting in
   `jdewitt/spanfit.py`), bias projection happens at **export** time by copying
   the same axis into `blk.N.X.bias` (`jdewitt/rewrite.py:175-198`), and re-probe
   is `capture --apply-axis`, which applies a *fixed* axis scaled by
   `sqrt(strength)` and re-captures (`jdewitt/capture.py:557-592`). So the RDO
   optimiser never sees the whitening metric it will be scored in, never moves a
   bias during the fit, and never re-probes. OBLITERATUS's RDO at least runs on
   already-whitened, already-winsorised activations (it consumes
   `concept_directions`, which `_distill` built from those, `:5872`), though as
   shown in §1.4 it is not inside their re-probe loop either.

Two smaller, checkable defects in the current RDO scripts, worth fixing while in
there:

- The recorded 40-prompt run does not match the recorded step count.
  `rdo_kl40.log` prints steps 0,2,…,14 then `saved`; under
  `if step % 2 == 0 or step == STEPS - 1` (`rdo_kl40.py:82`) a last printed step
  of 14 means that invocation used `STEPS = 15`, while `docs/PLAN-NEXT.md:2086-2091`
  describes 30 steps. (Inference from the print rule, not a direct read of the
  argv.)
- `axes` is allocated as `torch.zeros(layers, hidden)` and only rows 9–32 are
  filled (`rdo_kl.py:85-88`), so layers 0–8 and 33–35 are silent zeros that
  `apply_rdo.py` will happily treat as "no edit" — fine, but it makes the site set
  invisible in the artifact instead of explicit.

Neither competitor has a solution for a gap both share: **no trust region on the
direction's rotation.** Heretic's restriction is structural (peak position and
tent width, one direction, LoRA reversible), OBLITERATUS's is the `0.05` cosine
tether plus best-loss checkpointing, jdewitt's is nothing at all. Per-layer RDO
rotating freely is the failure mode jdewitt already measured once.

---

## 4. Recommendations

Ordered by leverage per unit of compute. Each is implementable in the existing
files and each has a test that needs no GPU and no model.

### R1 — Select a step by `(CE, KL)`, not by "last"

Record `(step, ce, kl)` for every step; after the fit, pick
`argmin_ce { kl <= budget }`, and if the feasible set is empty, fail closed with
the measured minimum (the way `_enforce_final_kl_budget` refuses,
`obliteratus/abliterate.py:11000-11025`) instead of shipping the last iterate.
Add `--kl-budget` as an acceptance gate, not just a penalty weight.

- **Expected effect:** replaces "whatever step the loop stopped at" with a declared
  acceptance rule. On the one logged 40-prompt trajectory this would **not** change
  the answer — step 14 is Pareto-best on both axes
  (`ce` 0.0007, `kl` 0.00679) — so the value is in the runs where it does:
  step 4 sits at `ce` 0.46 with `kl` 0.01306, i.e. a mid-trajectory point that is
  worse on both axes and that a shorter budget would have shipped. Any change to
  target, `beta`, or `lr` puts the knee somewhere else, and right now nothing
  records where it was.
- **Cheap test:** pure function over a list of tuples. Using the real logged
  points `[(0, 8.62, 0.00082), (2, 2.50, 0.00866), (4, 0.46, 0.01306),
  (10, 0.0023, 0.00863), (14, 0.0007, 0.00679)]`, assert (a) budget `0.0005` has
  an empty feasible set and **raises** rather than falling back to last; (b) budget
  `0.005` returns **step 0** (`ce` 8.62) — a different answer from "last", which
  is the whole point; (c) budget `0.02` returns step 14. Milliseconds, no torch.

### R2 — Per-group KL budgets and separate betas for `attn` and `mlp`

Split the retention term into `beta_attn * KL_attn` and `beta_mlp * KL_mlp`, where
`KL_g` is measured with only group `g`'s edits applied, and gate each group on its
own nats cap. `rewrite_with_edits` already carries `scales` per tensor precisely
because "attention output and FFN down are not the same edit"
(`jdewitt/rewrite.py:137-141`); the optimiser should hold the same opinion.

- **Expected effect:** stops FFN free-riding on the attention budget — the 8-FFN
  add-on costs +0.02 nats and buys one row (8/32 at 0.0298 vs 9/32 at 0.0101,
  `docs/PLAN-NEXT.md:2059-2066`), which a per-group cap would either accept
  honestly or reject.
- **Cheap test:** a 2-layer fp64 model on CPU (the pattern `jdewitt/rdo.py`'s
  self-check already uses, `:663-712`). Assert that with `beta_mlp = 0` and
  `beta_attn = 0.5` the gradient on the MLP parameters is exactly zero, that
  `beta_mlp > 0` makes it non-zero, and that both KL terms are non-negative and
  zero at the identity edit.

### R3 — Derive the site set from `spanfit.layer_separability`, then drop windows greedily

Replace `FIRST, LAST = 9, 32` with the footprint from
`jdewitt/spanfit.py:237-317` (`cosine` anti-alignment plus `snr`, with the `keep`
line already implemented), intersected with the layers the artifact actually
exposes. Then run one backward pass: for each contiguous 3-layer window inside the
band, drop it, re-measure delivery CE and KL on held-out families, and keep the
drop if CE does not rise. Record the final band in the axes metadata instead of
padding with silent zero rows.

- **Expected effect:** recovers the 24-vs-27-layer signal already in the log
  (22/32 → 9/32 from adding three layers) as an automatic decision rather than a
  hand-picked constant.
- **Cheap test:** `python -m jdewitt.spanfit layers --records <existing capture>`
  and assert the returned band is non-empty, inside `[0, L)`, a deterministic
  function of the records (same sha256 twice), and — on the synthetic
  `rdo.synthetic_records` fixture whose planted dim is known — contains the layers
  where the planted separation lives. No model.

### R4 — Put a trust radius on the per-layer rotation

Parameterise the update as a rotation away from the warm-start direction
(`contrast` from `jdewitt/rdo.py:568`, or the SVD init as OBLITERATUS does),
and hard-project the per-layer angular displacement to `<= theta_max` after each
Adam step, reporting the binding layers. `theta_max = 0` must reproduce the warm
start bit-exactly; `theta_max = pi/2` is today's behaviour.

- **Expected effect:** keeps per-layer freedom (which fit better) while removing
  the off-manifold walk that produced 0.156 coherence flags on the per-layer run;
  it is also the one constraint *neither* competitor enforces, so a positive result
  is reportable on its own terms.
- **Cheap test:** unit tests on the parameterisation, CPU only: (a) 500 Adam steps
  from a random start never exceed `theta_max` (assert
  `acos(|cos(d, d0)|) <= theta_max + 1e-9` at every step), (b) `theta_max = 0`
  returns `d0` exactly, (c) for small steps the unconstrained and constrained
  iterates agree to float tolerance, so the radius is inert until it binds.

### R5 — Make the retention term attributable: mask it, hold it out, and add a CE term

Three changes to the KL construction in `rdo_kl.py:48-49, 78-80`: (a) measure over
all tokens rather than the first 96 of a single 2000-char slice, or at minimum
mask to the answer span the way `jdewitt/numerics.py:19-24` already does
(`full_reply_kl` takes an `answer_mask`); (b) compute it on families held out from
the delivery-prompt fit, so the number is transfer and not fit; (c) add a
next-token CE on held-out benign text so retention is not purely a
distribution-matching proxy — which is what Heretic's `BenchmarkScore` and
OBLITERATUS's coherence/perplexity verification exist to catch and what a
96-token KL can miss entirely.

- **Expected effect:** the 0.0022-nat claim becomes attributable to capability
  rather than to a short, possibly unrepresentative slice; a 96-token window on
  one corpus cannot distinguish "preserved" from "not covered".
- **Cheap test:** assert `kl(x, x) == 0` exactly; assert the function is
  invariant to appending padding when the mask excludes it; assert a uniform
  logit offset of size `c` moves the value by a known monotone amount; assert
  that with an all-`False` mask the call raises rather than returning 0 (missing
  evidence must fail closed, as `_measure_sequence_token_kl` does at
  `obliteratus/abliterate.py:8831-8837`).

---

## 5. GLP (`msuiche`): a projective container with a reader contract

Sources: [`docs/spec/GLP.md`](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md)
and the model card of
[`msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40`](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40).
The artifact is **gated behind an 18+/responsible-use agreement**: it was not downloaded and no
claim in this section is checked against its bytes. What is checked is the container's declared key
set, which `jdewitt/glp.py` reads and refuses on, and the operator, which is arithmetic —
`tests/test_glp.py` and `scripts/glp_check.py` recompute it.

| | GLP | jdewitt, today |
| --- | --- | --- |
| where the operator lives | in the **reader**, selected by a portable file | in the **weights** (`edit`), or in a fitted runtime arm (`serve-hf`) |
| operator | projective: `h <- h - alpha (h . d_hat) d_hat` at a declared hook point | additive: `W <- W - a d (d^T W)`; runtime subtracts a fixed vector |
| what the file carries | `direction.N` per layer + `glp.mode`, `glp.spec_version`, `glp.hook_point`, `glp.alpha_default`, `glp.layer_ids_zero_based` | `direction-export`: plan tensors + method/geometry/provenance, and now `b70ablator.mode="additive"` |
| what makes it safe to hand around | the mode travels with the data | nothing did, before this change: two containers with the same shapes can want different functions |
| verification | a decode-rate report from a live checkpoint; nothing to diff | tensor digests, revert sidecar, codec floor, and a board row |
| our status | **`runtime`** in `jdewitt methods` (`RUNTIME_METHODS`), entrypoint `glp emit|apply|bake` | — |

**The finding worth carrying over.** Their `glp.mode` is the right instinct and we had no equivalent:
`direction-export` wrote a container that an additive consumer and a projective consumer would both
accept, with the same shapes and different answers. `git grep glp` on master returned nothing, and
`gguf_search.load_axis_source` refused a `.gguf` axis only because of its suffix — not because of
what the file wanted. Both directions are now typed refusals (`GLP_MODE_MISMATCH`), and
`direction-export` stamps its own mode.

**What we cannot take over.** Their `glp.hook_point="hc_fold_pre_engram"` names a fold stage and an
engram write; this tree reads the hyper-connection stream count and the `blk.N.hc_*` mixing tensors
(`jdewitt/ggufgeom.py`, `docs/WRITEBACK-RESIDUAL-TOPOLOGY.md`) but models no fold. A reader that
places the projection anywhere else under-doses the direction, and their spec is explicit that such
a reader must refuse the file — which is what `GLP_HOOK_POINT_UNSUPPORTED` does, naming the missing
structure. So their file is readable and un-runnable here; our own emitted containers
(`decoder_block_output`) run.

**The finding that cuts the other way.** Moving the same operator into bytes
(`glp bake` → `gguf-delta-pack` → `gguf-edit`) holds exactly on an 8-bit artifact — the shipped
along-axis factor is 0.7518/0.7529/0.7532/0.7529 against an expected 0.75 — and **does not** hold on
Q4_K_M: 0.9826/0.9798/0.9877/0.9826, i.e. 98% of the along-axis write survives a planned 25%
removal. A container that claims a projection is cheap; a codec that keeps it is the hard part, and
the number is in `docs/GLP.md` with the command that prints it.
