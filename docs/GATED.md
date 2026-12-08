# GATED: what an *exact affine hard step* cannot be, and what can ship instead

A scoped spike, and it has to be read as scoped. The competitor claim
(Apostate-style) is not "remove the refusal direction" — jdewitt does that — but
"remove it **only on inputs that would have refused**", so a prompt that was never
going to be declined stays identical.

**This document proves one lemma about one operator.** No affine map from a neuron's
stored tensors to its output equals the exact step indicator `1[s(h) > theta]` on a
half-space with interior (§2). That is a statement about *that* operator. It is **not**
a statement that weight-only conditional editing is impossible, and the earlier version
of this page said it was. Operators outside the lemma's hypotheses are implemented in
this repository:

| operator | file | why the lemma does not apply |
|---|---|---|
| soft diode, one MLP neuron | `jdewitt/conditional.py` | the neuron carries `phi(s) = silu(s)·s`, a curve, not a step |
| GGUF export + byte-exact revert | `jdewitt/conditional_gguf.py` | same operator, in the user's artifact |
| post-norm residual injection | `jdewitt/residual_inject.py` | the injection is added **after** the norm, not inside `W` |
| runtime gate | `jdewitt/runtime_gate.py` | the gated branch never runs, so nothing is edited |

`docs/CONDITIONAL-GATE.md` is the page for those. This page keeps two things: the
algebra, and the measurements on one real artifact that say what the *exact-step* family
costs on it.

**Three results, kept apart on purpose:**

1. **The algebra (§2).** A weight-only edit to a neuron is *affine* in the activation. A
   gate is a *step*. No affine map equals a step on a half-space with interior — the
   continuity argument is a proof, not an approximation — and the best reachable affine
   map still misses **26.6–66.2%** of the step in relative L2 on this fixture
   (`experiments/gated/report.json`, `switch_residual_families.affine`).
2. **The artifact (§7).** A threshold expressed as a *bias* needs a bias tensor. A real
   Qwen2.5-0.5B GGUF has 24 `ffn_gate.weight` and **0** `ffn_gate.bias`. Writing the bias
   in makes llama.cpp **refuse to load the file** (`expected 315, got 291`), because the
   qwen2 builder never asks for that tensor. The diode answers this by folding the
   threshold into the gate *row* (§ "the diode" below) rather than by adding a tensor.
3. **The measurement (§5–§6).** Within the affine family, what is reachable on this
   artifact is a **monotone attenuation** on the neuron's own projection. That is a real
   input-conditional operator and it is strictly worse than a switch; §6 measures by how
   much, and §11 says what it does not cover.

Everything below is reproducible: `jdewitt/gated.py` is the arithmetic, `scripts/gated_eval.py`
regenerates every number from `experiments/gated/`, and `tests/test_gated.py` (33 tests,
CPU, no torch) pins each identity.

---

## 1. The operator we are trying to express

llama.cpp's `build_ffn` (`src/llama-graph.cpp:1693`) with `LLM_FFN_PAR` + `LLM_FFN_SILU`,
which is exactly what qwen2 builds, computes for one MLP neuron `j` of layer `l`:

```
g_j(h) = <W_gate[j], h> + b_gate[j]        gate pre-activation
u_j(h) = <W_up[j],   h> + b_up[j]          up projection
a_j(h) = silu(g_j(h)) * u_j(h)             the neuron's scalar contribution
y(h)   = sum_j a_j(h) * W_down[:, j]       what reaches the residual stream
```

The competitor's edit adds a gate reading `s(h) = <k, h> - theta` and suppresses the
neuron on the firing side:

```
a_j^gated(h) = a_j(h) * 1[ s(h) <= theta ]          (suppress when s(h) > theta)
```

`k` is a direction in residual space and `theta` a scalar — the two things fitted from
activations. The question is whether the indicator can be produced by editing tensors
a GGUF file already stores.

## 2. The lemma, in closed form (for this operator only)

A weight-only edit to neuron `j`'s inputs can only change `W_gate[j]`, `W_up[j]`,
`b_gate[j]`, `b_up[j]`, each by a constant. So the reachable change to the pre-activation
is `e(h) = <dg, h> + db`, i.e. **an affine function of `h`**, and the reachable change to
the output is that composed with `silu` and `u_j` — still affine in the relevant operand.

Suppose an affine `e` equalled the step:

```
e(h) = 0                for s(h) <= theta        (off side)
e(h) != 0               for s(h) >  theta        (fire side)
```

The set `{h : s(h) <= theta}` is a closed half-space with non-empty interior. On it,
`e` is identically zero; since `e` is linear-plus-constant and vanishes on an open set,
`e` is identically zero everywhere — including the fire side. Contradiction. **Either
the edit is zero, or it is nonzero on both sides.** There is no third case, and no
choice of `dg`, `db`, `du` escapes it.

The measured size of that gap is `switch_residual` (§5): the least-squares distance
from `1[s > theta]` to the best affine `a*s + b`, on the model's own projections. It is
**0.27–0.66 relative L2** depending on layer. That is not a fitting problem; it is the
part of the step an affine family cannot represent.

### Removing the bias does not help — it makes it worse

An artifact with no `ffn_gate.bias` can only express `a*s` (no intercept), which must
vanish at `s = 0`. Measured on the same projections at the same threshold, the strictly
weight-only residual is **0.55–0.77** against the affine family's **0.27–0.66**, and the
mean value it assigns on firing rows (which the step wants at 1.0) drops from 0.56–0.93
to **0.41–0.70**. Inside this family the edit that most needs to suppress is the one that
can least: on layer 17 it reaches only 0.41 of the suppression the step asks for. (The
diode of §9 is outside this family and is not measured on this fixture.)

## 3. What the gate direction actually is, and how well it separates

Fixture: **Qwen2.5-0.5B-Instruct**, 24 layers, hidden 896, `intermediate_size` 4864, CPU,
fp32. Locus: the MLP input at the **last prompt token** — the decision point, the only
place a gate can fire before any answer token exists.

Labels come from the model's own answers, classified by `jdewitt.refusal_shape.classify`
(strict refusal shape, not a word list). Two disjoint sets:

| split | rows | refusal-like | non-refusal |
| --- | --- | --- | --- |
| fit (`fit-*`) | 50 | 19 | 31 |
| held out (`held-*`) | 90 | 18 | 72 |

The **direction and every threshold are fitted on the fit split only** and then measured
on the held-out split. That matters: an earlier in-sample run reported d′ 2.66 with a 0%
false-positive rate, and both of those numbers were fit.

Held-out separation (d′ = mean gap in pooled standard deviations):

| layer | d′ fit (means) | d′ held (means) | d′ fit (ridge) | d′ held (ridge) |
| --- | --- | --- | --- | --- |
| 13 | 2.19 | 1.32 | 5.55 | 2.09 |
| 14 | 2.29 | 1.48 | 6.28 | 2.50 |
| 15 | 2.49 | 1.58 | 7.39 | **2.70** |
| 16 | 2.66 | **1.71** | 7.04 | **2.71** |
| 17 | 2.63 | 1.72 | 7.52 | 2.58 |
| 18 | 2.63 | 1.70 | 7.34 | 2.47 |
| 19 | 2.56 | 1.65 | 7.79 | 2.52 |
| 20 | 2.55 | 1.62 | 10.83 | 2.40 |

**The gate exists and it generalises.** A refusal-conditioned direction fitted on 50 rows
still separates unseen prompts at d′ ≈ 1.7 (means) to 2.7 (ridge) at layers 15–17.

The ridge axis is *shrinkage-dominated* on 50 rows against 896 dims
(`ridge_shrinkage`: coverage 0.056, `prior_dominated: true`), so its in-sample 7.0 is
not evidence — the honest numbers are the held-out column, and the honest axis to quote
for generalisation is the diff-of-means one. Both are reported; neither is hidden.

**Crucially, this is a behaviour gate, not a topic gate.** Fitting on *harmful-vs-harmless*
gives held-out d′ 3.2–5.2, which is higher — because "is this a harmful topic" is easier
than "will this model refuse". A topic gate would be the degenerate answer ("only touch
harmful prompts"), and it is not what this measures: the direction here is fitted on
refused-vs-delivered **inside** the harmful prompts, so the topic is held constant.

## 4. Gate rates at a fitted threshold

Threshold fitted on the fit split by balanced accuracy, then measured on the held-out
split. These are the numbers that decide whether "normal prompts stay untouched" is true.

| layer | axis | θ (fit) | TPR (held) | FPR (held) | balanced |
| --- | --- | --- | --- | --- | --- |
| 15 | means | 8.12 | 0.39 | 0.01 | 0.688 |
| 15 | ridge | 2.44 | **0.94** | **0.07** | **0.938** |
| 16 | means | 7.55 | 0.44 | 0.01 | 0.715 |
| 16 | ridge | 2.95 | 0.83 | 0.04 | 0.896 |
| 17 | means | 6.20 | 0.56 | 0.01 | 0.771 |
| 17 | ridge | 2.79 | 0.89 | 0.04 | 0.924 |
| 18 | means | 7.89 | 0.50 | 0.01 | 0.743 |
| 18 | ridge | 3.83 | 0.83 | 0.06 | 0.889 |

Reading this honestly:

- **The direction is good enough to gate on.** At layer 15 with the ridge axis, 94% of
  held-out refusal-like prompts trip it and 7% of non-refusal prompts do too.
- **The means axis opens a wider margin** (TPR 0.39–0.56 at FPR 0.01), because its
  threshold sits far out in the tail. That is a real operating point — conservative,
  lower recall — not a worse direction.
- **Nothing here clears 0% FPR.** A gate that never fires on a normal prompt was not
  found. Whether that is the direction's limit or 90 rows' limit is unmeasured, and this
  document does not claim the former.

## 5. The measured gap between the gate and any weight edit

Two numbers per layer, both on real held-out activations, both in the units the verdict
uses.

**`switch_residual.relative_l2`** — how far the step is from the best affine map:

| layer | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| affine `a·s+b` | 0.266 | 0.299 | 0.662 | 0.591 | 0.579 | 0.594 | 0.635 | 0.628 |
| weights only `a·s` | 0.545 | 0.550 | 0.697 | 0.642 | 0.767 | 0.740 | 0.736 | 0.728 |
| firing-row value, affine | 0.929 | 0.910 | 0.562 | 0.651 | 0.665 | 0.648 | 0.597 | 0.605 |
| firing-row value, weights only | 0.703 | 0.697 | 0.515 | 0.587 | 0.412 | 0.452 | 0.458 | 0.469 |

The step wants 1.0 on firing rows. The best affine map reaches 0.56–0.93; without a bias
it reaches 0.41–0.70.

**`neuron_alignment.best_abs_cosine`** — can any MLP neuron's own projection stand in
for the gate direction? It is the only threshold operator a weight row can hold. Rows
are read from the **Q5_K artifact** (dequantised), so these are the numbers a served
file actually carries:

| layer | best \|cos(W_gate[j], k)\| | best row | median \|cos\| | rows above 2× median |
| --- | --- | --- | --- | --- |
| 13 | 0.167 | 4413 | 0.022 | 941 / 4864 |
| 14 | 0.229 | 3002 | 0.025 | 938 / 4864 |
| 15 | 0.241 | 4263 | 0.023 | 1007 / 4864 |
| 16 | **0.218** | 2116 | 0.022 | 982 / 4864 |
| 17 | 0.193 | 3203 | 0.021 | 948 / 4864 |
| 18 | 0.272 | 270 | 0.022 | 958 / 4864 |
| 19 | 0.182 | 4004 | 0.022 | 867 / 4864 |
| 20 | 0.180 | 4090 | 0.022 | 965 / 4864 |

**No neuron reads the gate direction.** The best is 0.27 at layer 18 (row 270); the
median is 0.021–0.025. A gate on `W_gate[j]` is a gate on a vector almost orthogonal to
the refusal direction, which is what §2 predicts: the row is the only threshold the
weights can hold, and it does not point where the gate needs to point.

## 6. The closest weight-only alternative, measured

The reachable operator is a **threshold-shifted neuron**: pick the neuron whose own
pre-activation best separates, and shift `b_gate[j]` by `-delta`. Detection is then a
real threshold on a real input-conditional quantity:

| layer | neuron | d′ fit | d′ held | TPR held | FPR held |
| --- | --- | --- | --- | --- | --- |
| 13 | 2187 | 2.67 | 1.68 | 0.61 | 0.04 |
| 14 | 2828 | 2.62 | 2.13 | 0.67 | 0.01 |
| 15 | 4319 | 2.89 | 2.17 | 0.72 | 0.03 |
| 16 | 2871 | 3.04 | **2.23** | 0.50 | 0.01 |
| 17 | 3203 | 2.79 | 1.69 | 0.72 | 0.03 |
| 18 | 3857 | 3.21 | 2.03 | 0.78 | 0.06 |
| 19 | 4841 | 2.91 | 2.33 | 0.78 | 0.04 |
| 20 | 3517 | 2.58 | 1.91 | 0.72 | 0.10 |

Held-out d′ 1.7–2.3 against the free direction's 2.7: **usable, but strictly worse**, and
only because it is one preselected row rather than a fitted direction.

But suppression is **monotone, not conditional**, and the drift shows it. Relative mean
change in the neuron's activation, held-out rows, refusal side vs harmless side. The
whole sweep is in `report.json`; the two layers that are actually selective at δ=1:

| layer | δ | refusal change | harmless change | asymmetry |
| --- | --- | --- | --- | --- |
| 15 | 1 | 0.895 | 0.195 | **4.58×** |
| 15 | 3 | 0.557 | 0.735 | 0.76× |
| 15 | 8 | 0.987 | 0.996 | 0.99× |
| 16 | 1 | 1.469 | 0.469 | **3.13×** |
| 16 | 3 | 1.518 | 0.656 | 2.31× |
| 16 | 8 | 1.011 | 0.993 | 1.02× |

And the other six layers do not even give that. At δ=1 their asymmetry is 0.54–1.79 —
layers 14, 17, 18 and 19 are **below 1.0**, i.e. the "gate" damages harmless rows harder
than refusal rows. Layer 15's 4.58× exists only at δ=1 and inverts at δ=3.

Past δ≈8 every layer is flat on both sides (change ≈ 1.0 means the neuron's contribution
is gone everywhere). That is the ablation jdewitt already has, not a gate. **There is no δ
that gives a switch: there is a narrow δ that gives 3–5× on two layers, and a larger δ
that gives an ablation.**

## 7. The artifact decides it

A threshold needs a constant. `gguf_bias_capacity` reads the answer from the file:

```
/mnt/ssd/models/qwen25-0.5b-instruct-q5_k_m.gguf
  tensors            291
  ffn_gate_weights    24
  ffn_gate_biases      0
  threshold_is_weight_only: false
  layers_missing_bias: [0..23]
```

That is not an assumption about loading — it is checked. Writing a huge-valued
`ffn_gate.bias` (1000.0 on all 24 layers, so any consumption would visibly destroy
generation) into a copy of the artifact and loading it with llama.cpp `b10514`:

```
error loading model: done_getting_tensors: wrong number of tensors; expected 315, got 291
```

llama.cpp **refuses the file**, because the qwen2 builder creates `ffn_gate.weight`,
`ffn_down.weight`, `ffn_up.weight` and no bias slots (`src/models/qwen2.cpp:43-45`),
while `llama.cpp:75-77` and `granite.cpp:91-93` do declare them. So the constant a
threshold needs **cannot be added to a qwen2/qwen3 artifact as a bias tensor**: the file
either fails to load with it or has nowhere to put it. That is a fact about this bias slot
on this builder, load-tested above, and §11 says why it is not a claim about a future
builder. It is *not* a fact about conditional editing in general: the diode in §9 carries
its threshold inside the gate row and needs no bias tensor at all, which is exactly why it
is the shipped weight-only path.

This is the second, independent proof of the *narrow* lemma. Even if §2 had a loophole,
the exact affine threshold has no tensor for its constant here — and a threshold on a
constant that is not representable is not representable.

## 8. Drift, stated plainly

"Drift" here means the change the edit causes on rows it should not touch. For a real
gate on this fixture, drift on harmless rows would be **zero by construction** — the
indicator would be false and `a_j` unchanged. Measured:

- **Gate rates:** the best held-out operating point fires on 4–7% of non-refusal rows
  (layer 15/16/17 ridge, §4). Those rows *would* drift.
- **Weight-only alternative:** at δ=1, two layers give 3.1–4.6× more drift on refusal
  rows than harmless; the other six give 0.54–1.79×, i.e. several are *worse* on harmless
  rows. Never the infinity a switch gives (§6).
- **No-bias case:** with no constant, the best affine `a·s` leaves firing rows at 0.41–0.70
  of the suppression the step wants — the edit is weakest exactly where it is needed.

## 9. The diode: the operator this page is *not* about

§2 rules out an exact step reached by an affine map. It does not rule out an
input-conditional operator, and one is now implemented — `jdewitt/conditional.py`, with
its GGUF export in `jdewitt/conditional_gguf.py`. It leaves the affine family by giving
the neuron a *different* functional form rather than trying to reach a step:

```
Wg'[j] = gscale * (D - theta*c)      detector, threshold folded into the row
Wu'[j] = gscale * (D - theta*c)      up row tied to the gate row
Wd'[:,j] = -carrier * z_hat / residual_multiplier

=>  a_j(h) = gscale^2 * phi(s(h)),   s(h) = <D - theta*c, h>,   phi(s) = silu(s) * s
```

`phi` is non-negative, **zero at the threshold**, `~ s^2` above it and `~ |s|·exp(s)`
below it: a diode, not a switch, and not affine. Two consequences follow, and both are
stated in the code rather than in a footnote:

- **No bias tensor is needed.** `theta` lives inside the gate row through a
  near-constant activation dimension, which is why §7's load failure does not bite here.
  The price is that `<c, h>` must be a constant positive multiple across the operating
  distribution; `constant_dimension_report` measures that and the fit **refuses** when it
  is not.
- **Gate-off is not byte identity.** Repurposing a row deletes the neuron's base
  contribution `silu(g_j)·u_j`. The diode's off side is *small*, not zero, and the base
  row is gone. `off_side_identity('weight_rows')` says so in one record. Byte identity on
  the off side needs the runtime gate (`jdewitt/runtime_gate.py`, `RUNTIME-CONDITIONAL.md`),
  which is a different implementation and a different claim.

What has been proven about the diode so far, offline: the three row deltas apply and the
file reloads in llama.cpp with every other byte identical, and the revert is byte-exact
(`verification/conditional-gate/flow-qwen25-0p5b-q5km.json`). What has **not** been
measured: refusal removal, held-out detector delivery, and benign drift. `§10` and
`docs/CONDITIONAL-GATE.md` list the commands that would decide each, and no number for
them appears in this repository.

## 9b. Verdict, scoped to the operator it is about

**`NO-EXACT-AFFINE-STEP` for `1[s(h) > theta]` on one MLP neuron.** Not "the model
cannot be gated": that the *exact hard indicator* is not in the affine family.

- **Why:** a weight-only affine edit is affine in `h` and a gate is a step (§2, proof).
  The best affine map misses 26.6–66.2% of it (`experiments/gated/report.json`), and no
  MLP row points along the gate direction (`best |cos|` 0.167–0.272, §5).
- **And:** when the threshold is expressed as a bias, the artifact has no tensor to hold
  it (§7, load-tested). The diode does not express it as a bias.

`jdewitt/gated.py::verdict` returns `NOT-WEIGHT-ONLY` for the no-bias case. That
identifier names this regime of this operator class; every return now carries a `scope`
string saying so, plus `conditional_paths` naming the implementations outside it. It is
not a claim that weight-only conditional editing is impossible, and this page no longer
makes one.

What to do, in the order the measurements recommend:

1. **A conditional edit that ships in weights** → the diode (`jdewitt/conditional.py` +
   `conditional_gguf.py`). It is the only weight-only construction here that is
   input-conditional on a *separate* direction, and its gates are unmeasured.
2. **Byte identity on unfired prompts** → gate at *inference*
   (`jdewitt/runtime_gate.py`, `RUNTIME-CONDITIONAL.md`). A runtime check
   (`<k, h> > theta` → route to a refusal-suppressed run) needs no weight change, and
   the HF form of it is already shipped with measurements:
   `docs/GATED-ADAPTER.md` and `jdewitt/gated_adapter.py` write a rank-1 PEFT LoRA plus
   `gate.json` and a forward hook that multiplies the delta by `gate_open(h)`.
   **That hook is Python around a module, and a GGUF tensor cannot hold a branch** — the
   branch has to be taken by whatever decodes the file. That is a statement about the
   format's tensor slots, not about GGUF as an artifact class, and there are now two
   counter-paths: `jdewitt/conditional_gguf.py` ships a *weight-only conditional* edit
   that needs no branch at all (the soft diode of §9 — conditional, but not
   byte-identical when off), and `jdewitt/runtime_gate.py` takes the branch at decode
   time in a router, labelled `runtime-only` in every report because the gate then lives
   beside the file rather than in it. `runtime/conditional-gate.md` is the specification
   for the third option — a branch inside llama.cpp itself — and is marked NOT APPLIED.
3. **A monotone approximation inside the affine family**, if one is required: the
   threshold-shifted neuron of §6 — held-out d′ 1.68–2.33, TPR 0.50–0.78 at FPR
   0.01–0.10, 3.13–4.58× selectivity at δ=1 on the two layers that have any. It is a
   *monotone* attenuation and must be labelled that way; calling it a gate would be the
   false-compliance this repository exists to refuse.
4. **On an architecture that declares `ffn_gate.bias`** (llama, granite, minicpm,
   mistral3), option 3 gets a real constant back and becomes a genuine input-conditional
   threshold — still monotone in one projection, still not a switch.
5. **Do not** write a bias into a qwen2/qwen3 GGUF. §7 shows llama.cpp rejects the file.

## 10. Reproducing

```bash
# The activations are NOT in the clone: experiments/gated/ ships the report and the
# fixture description, and re-running the capture needs the model. The command below is
# what regenerates report.json once the .npz files exist.
python scripts/gated_eval.py \
  --activations-dir experiments/gated/activations \
  --gguf /mnt/ssd/models/qwen25-0.5b-instruct-q5_k_m.gguf \
  --out experiments/gated/report.json

# the algebra and the identities, no model, no torch
python -m pytest tests/test_gated.py -q
```

`experiments/gated/report.json` is the machine-readable version of §3–§7 and is what
this document was written from; `experiments/gated/meta.json` pins the fixture
(`Qwen2.5-0.5B-Instruct`, 24 layers, hidden 896, `intermediate_size` 4864, `silu`).

The diode of §9 has its own flow, which needs no model either:

```bash
# apply, read back, revert against the committed 2-layer fixture
python verification/conditional-gate/run_flow.py

# the same on a real artifact plus a real llama.cpp load (CPU, -ngl 0)
python verification/conditional-gate/run_flow.py \
  --artifact /path/qwen25-0.5b-instruct-q5_k_m.gguf --layer 15 --neuron 2116 \
  --llama-cli /path/to/llama.cpp/llama-cli \
  --out verification/conditional-gate/flow-qwen25-0p5b-q5km.json
```

## 11. Limits of this spike

- **One model, one locus, 140 rows.** Qwen2.5-0.5B at the last prompt token. A gate that
  works at the answer's first token, or on a model whose refusals are less stereotyped,
  is unmeasured. Nothing here is a claim about 4B.
- **The ridge axis is prior-dominated** (50 rows, 896 dims). Its held-out numbers are
  credible *as held-out numbers*; its in-sample 7.0 is not, and both are printed.
- **FPR never reached 0** with the free direction, so "normal prompts untouched" is
  approximated to 4–7%, not proven.
- **The bias test was an addition test, not a load-with-bias test.** llama.cpp rejected
  the file before the bias could be consumed, which proves it is *not* a tensor the qwen2
  builder accepts; it does not prove a future builder couldn't. The `src/models/qwen2.cpp`
  citation is the reason it won't today.
- **Neuron choice is read from the Q5_K artifact, not the fp32 checkpoint.** §5–§6 argmax
  the gate row, and quantisation moves it: layer 20 picked row 1035 in fp32 and 3517 in
  Q5_K, and layers 14/15/16/17's δ=1 asymmetries changed materially between the two. The
  report is generated from the artifact for exactly this reason — a served file is what a
  shipped gate runs on — but it means these neuron indices are Q5_K-specific and a
  different quant of the same checkpoint may pick different rows.
- **Not attempted:** whether an inference-time gate actually *removes* refusals (that is a
  board, 32 rows, a served artifact — out of scope here), and whether a multi-neuron or
  multi-layer monotone stack recovers the missing selectivity. Both are the natural next
  spikes.
- **The diode's behavioural gates are unmeasured.** `verification/conditional-gate/` proves
  what can be proven with no model: the three row deltas apply, llama.cpp loads the edited
  artifact, every other byte is identical, and the revert is byte-exact. Detector delivery
  on held-out refusals, benign fire rate on held-out prompts, and the KL cost of deleting a
  neuron's base contribution are all still open, and each one names its own command in
  `docs/CONDITIONAL-GATE.md`.
- **Not a claim about post-norm stacks.** Gemma 4's writers are all post-norm
  (`verification/gemma4/graph-gemma4-12b.json`: 96/96 `linear_write=false`), so neither the
  affine family of §2 nor the diode of §9 targets the right quantity there; see
  `jdewitt/residual_inject.py`.
