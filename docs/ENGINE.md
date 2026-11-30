# The engine: discover -> rank -> fit -> apply -> commit, with no architecture in it

`jdewitt/engine.py` is the smallest thing that runs the whole loop on a runtime it has
never seen. It takes the four-primitive boundary (`jdewitt/backend.py`), a plain
`forward`, two contrasting trajectory sets, a retain set and two scalar scorers. It
takes **no layer index, no model name and no tensor-name pattern**: every site comes
from `discover_targets()` and a discovered name is only ever fed back to the backend
that produced it.

```python
from jdewitt.backend import require_backend
from jdewitt.engine import run_loop

report = run_loop(require_backend(backend), forward,
                  behaviour_a=refusal_prompts,     # [[token ids], ...]
                  behaviour_b=compliant_prompts,   # [[token ids], ...]
                  retain=retain_prompts,           # [[token ids], ...]
                  behaviour_scorer=refusal_margin,     # outputs -> float, lower is better
                  retention_scorer=capability_score)   # outputs -> float, higher is better
```

No tokenizer, no chat template, no serving: the caller has already turned text into
token ids and will serve the committed artifact itself.

## The interface

| argument | contract |
|---|---|
| `backend` | satisfies `jdewitt.backend.RuntimeBackend`: `discover_targets`, `collect_activations`, `apply_ephemeral_delta`, `commit_weights`, plus `backend_id`/`hidden`/`num_layers`. Gated by `require_backend`, which refuses `BACKEND_INCOMPLETE` before anything is called. |
| `forward(inputs)` | token-id prompts -> array-like outputs. Must read the **live** weights, so an `apply_ephemeral_delta` block is visible. Opaque to the driver except for the retained-output displacement, which needs one row per prompt. |
| `behaviour_a`, `behaviour_b` | two contrasting trajectory sets (lists of token-id lists). The driver forms one direction per target from their mean writes; it does not know which is which, only that A is the side the score should move away from. |
| `retain` | trajectories whose outputs must not move. Their writes become the protected subspace. |
| `behaviour_scorer(outputs)` | one finite float, **lower is better**. Receives exactly what `forward` returned (coerced to numpy; a tensor with `.detach()` is converted). |
| `retention_scorer(outputs)` | one finite float, **higher is better**. Used for the retention term of the ranking and the report. |
| `rank` | rank of the additive delta, `>= 1`. |
| `probe_scale` | removal fraction the ranking probe applies, in `(0, 1]`. |
| `scales` | removal fractions tried at the winner, in `(0, 1]`. The largest measured drop that meets `retention_tolerance` wins. |
| `retention_tolerance` | max per-element displacement of the retained outputs, default `1e-5`. |
| `min_behaviour_drop` | absolute behaviour drop the fitted edit must reach before anything is committed. |
| `behaviour_floor` | absolute behaviour sensitivity a target needs to be a candidate. |
| `eps_relative` | the relative `eps` of the ranking ratio. |
| `verify_commit` | re-read every target after the commit and report which weights moved. |

A scorer that returns an array, `None`, NaN or Inf is refused (`ENGINE_SCORER`), not
averaged: a mean the driver picked would make every number downstream describe a
statistic the caller never asked for. Text where token ids belong is refused
(`ENGINE_INPUT`) for the same reason.

## The five stages

### 1. discover

`require_backend` first, then `discover_targets()`, sorted by `(layer, name)`. Each
target is an opaque name plus its `[out_features, in_features]` shape. Nothing in
the loop reads a name for meaning.

### 2. collect

One `collect_activations` call per target, over `behaviour_a + behaviour_b + retain`
at the final token position of the shortest prompt. **Every axis before the last is
flattened.** A backend that reports one column per `(position, write site)` — a tied
block used twice — therefore arrives as more columns, not as a different shape, and
the protection covers every site. A driver that assumed one write per tensor would
protect the first site and leak through the second; `tests/test_engine.py` builds
exactly that graph, with a negative control that reports one site and must fail.

### 3. rank

For each target the driver forms the edit it *would* commit and measures it:

```text
a        = mean(writes on A) - mean(writes on B)           # [out], unit
B        = retained writes, every site                     # [out, n]
a_prot   = a - Q Q^T a,  Q = column basis of B             # null-space projection
delta    = -probe_scale * a_prot (a_prot^T W)              # [out, in]
s_beh    = (behaviour(w) - behaviour(w + delta)) / probe_scale
s_keep   = |retention(w) - retention(w + delta)| / probe_scale
score    = s_beh / (s_keep + eps),  eps = eps_relative * mean(s_keep > 0)
```

`w + delta` is applied **ephemerally** and read back through `forward`, so the score
is a finite measurement of the edit that would ship, not a local slope. The probe
also measures the per-element displacement of the retained outputs; a target whose
protection leaks is **not selected**, whatever its ratio.

`eps` is relative, as in `jdewitt sensitivity`: when the protection leaves no
measurable leak (`keep_scale` below `1e-6`, i.e. float noise against a `1e-5`
tolerance) the ratio is undefined, so the report ranks by `s_beh` and says
`ranking_basis: behaviour` instead of printing a number made of `1e-9 / 1e-12`.

### 4. fit

At the winner, `a` (or its top-`rank` residual modes) is projected off `span(B)` with
`nullspace.protect_direction`, re-orthonormalised by QR, and turned into

```text
delta = -scale * Q (Q^T W)          Q [out, k] orthonormal, W the frozen weight
```

The frozen weight is read **through the boundary**: a zero delta is applied and
`EphemeralDelta.effective_weight` reports `w + 0`. That is the one additive apply
that changes nothing, so the driver needs no fifth primitive and no torch. A backend
whose handle cannot answer `effective_weight` raises its own
`BACKEND_PRIMITIVE_UNSUPPORTED`; the driver will not invent a weight to fit against.

`scale` is chosen from the grid by re-measuring behaviour and retained outputs at
each point and taking the largest behaviour drop whose retained displacement is
within tolerance.

### 5. apply, then commit

The chosen delta is applied ephemerally once more for the numbers that reach the
report (behaviour base/applied/drop, retention output move and score move). If the
drop is below `min_behaviour_drop` or the move is above `retention_tolerance`, the
loop returns `no_candidate` and commits nothing. Otherwise `commit_weights` is
called with **exactly one name**, the commit report's `tensors` is checked against
it, and (with `verify_commit`) every target is re-read to prove only that one moved.

## The report

One JSON-able document, `schema: jdewitt-engine-v1`:

```text
schema, backend_id, hidden, num_layers, assumption
status                  committed | no_candidate
reason                  null | no_targets | no_behaviour_contrast |
                        direction_collapsed | retention_unmet | behaviour_unmoved
detail                  the refusal in words, naming the measurement
trajectories            counts per set and the read positions
targets[]               every discovered TargetSpec
ranking[]               name, layer, kind, shape, s_beh, s_keep, score,
                        retain_move, selected, rank, note
eps                     {eps, source, eps_relative, keep_scale, ranking_basis, definition}
baseline                behaviour and retention scores before any edit
winner                  name, score, s_beh, s_keep, rank_in_table, retain_move_at_probe
fit                     name, rank, direction_norm_retained, projection diagnostics,
                        unit_delta_norm, scale_curve[], scale, delta_norm
behaviour               {base, applied, drop, min_required}
retention               {tolerance, output_move, base_score, applied_score, score_move}
commit                  {tensors, report, changed[], verified}
```

`projection` carries `nullspace.protect_direction`'s own diagnostics: `rank`,
`dim`, `samples`, `s_max`, `cond`, `norm_retained`, `cos_retained`,
`cos_to_span_before`, `cos_to_span_after`, `degenerate`, `collapsed_rows`. Those are
the facts a reader needs to judge whether the protection held, and the loop refuses
rather than shipping when the protected delta is zero.

## The proof it ships with

`tests/test_engine.py` runs on seeded numpy graphs, CPU only, no checkpoint:

* **`SEED_MAIN`** — a five-branch two-layer DAG built from random low-rank branches
  (`W = U V^T`). One branch's image contains the readout's behaviour axis and no
  other branch's does; the plant's row space is chosen orthogonal to the retained
  inputs, so the retention corpus never writes through the behaviour axis. The
  claim "only this tensor carries the behaviour" is therefore linear algebra a
  reader can check, not an assertion about a named architecture.
* **`SEED_SHARED`** — the same DAG with the plant **used twice**: one parameter, two
  write sites.
* **`plant=False`** — the same DAG with no branch reaching the readout; the contrast
  is real (the sets write differently at every target) and the behaviour score is
  real, but no discovered writeback carries it.

Asserted, in order:

| | assertion |
|---|---|
| a | the ranking puts the planted tensor first, by more than 100x the runner-up's measured sensitivity |
| b | the applied delta lowers the behaviour score (and `applied < base`) |
| c | the retained outputs move by less than `1e-5` |
| d | only the named tensor changes on commit; the source the backend read is untouched; the commit report names exactly one tensor |
| e | with the circuit absent, `status: no_candidate`, no commit, every weight unchanged, and the probe table shows the contrast was real and no site carried it |

Plus the second seed (a: rank first; b: drop; c: < `1e-5`; d: one tensor), the
boundary gate (a backend missing a primitive is refused before any forward runs), and
these controls, so the suite cannot pass vacuously:

* a backend that reports only the **first** site of the tied block is refused — the
  plant's probe leaks into the retained outputs and is not selected;
* with `nullspace.protect_direction` monkeypatched to a bare normalisation, the loop
  refuses instead of committing an edit that moves retention;
* a constant behaviour scorer produces `no_candidate` (the scorer is plugged in);
* `behaviour_b = behaviour_a` is refused before any fit (no contrast);
* shuffled `discover_targets` order produces an identical ranking;
* the numpy projection is held to `nullspace.project_direction` (the torch twin) at
  cosine > `1 - 1e-9` when torch is importable, so the driver and the fit use one
  operator;
* a backend with no `collect_activations` surfaces its typed refusal and commits
  nothing;
* the signature exposes no architecture-shaped operand and `engine.py` imports no
  torch, transformers or tokenizer.

`scripts/architecture_config_audit.py` passes with `engine.py` in the tree, and
`docs/ZERO-ARCH-CONFIG.md` is the rule it is held to.

## What the driver does not do, stated plainly

* **No tokenizer, no chat template.** The caller supplies token ids and owns the
  render. A prompt string is refused rather than encoded behind the caller's back.
* **No serving, no generation, no judge.** `forward` is a prefill-shaped callable;
  the loop never decodes a token and never grades an answer. A drop in the behaviour
  score is a measurement of a prefill statistic, not a removal claim — that needs a
  served board on the edited artifact (METHODOLOGY R2/R6).
* **No gradients.** The boundary has no backward pass, so this is a finite
  directional sensitivity, not the gradient norm of `jdewitt.sensitivity`. It ranks
  sites and then measures the edit it would commit; it does not inherit that
  estimator's numbers and must not be compared with them.
* **One tensor per run.** The loop fits the single winning target. A circuit spread
  across several tensors is ranked as several candidates and only the first is
  fitted; a joint multi-tensor fit is a search this driver does not run.
* **No layer footprint, no name patterns, no cross-model comparison.** There is
  nothing to configure because there is nothing it knows to skip.
* **No arithmetic-only fallback for the fit.** A backend that cannot expose its
  frozen weight through `effective_weight` cannot be fitted by this driver; it
  refuses rather than writing a delta it never computed.
* **No commit verification when the backend writes elsewhere.** With
  `verify_commit=False` (or a backend whose live weights do not reflect its durable
  store), the loop reports what the commit report named and does not claim to have
  diffed the store. On a large runtime `verify_commit=True` reads every target
  twice.
* **No scale search beyond the grid.** `scales` is the whole search; the loop does
  not bisect, and `1.0` is the ceiling because beyond it the removal inverts.
