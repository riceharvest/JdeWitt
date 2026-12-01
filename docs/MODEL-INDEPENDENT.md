# The model-independent core

What this repository does to a model — find the tensors whose state controls a
behaviour, recover the subspace that carries it, edit that subspace while leaving a
retain set alone, and refuse to guess when a tensor has more than one use — never
needs to know what the model is called. It needs a graph of tensors, a forward
function, and two batches of inputs. This document states that as five invariants and
points at the harness that falsifies them: `jdewitt/graph_fuzz.py` and
`tests/test_graph_fuzz.py`.

Everything below is measured, not asserted. The numbers come from 56 seeded random
graphs (`python -m jdewitt.graph_fuzz --graphs 56`, about a second on CPU). No model,
no download, no LLM, no hypothesis service.

## The object

A graph is a DAG of nodes. Each node has one operation, a list of input nodes (or none,
which means the graph input), a `residual` flag, and parameter tensors. Activations
carry a trailing channel axis with 2-D `(batch, C)`, 3-D `(batch, time, C)` and 4-D
`(batch, heads, time, C)` layouts; every op broadcasts over the leading axes, so none
of them encodes "this is attention" or "this is an MLP".

| op | what it is | why it is here |
|---|---|---|
| `linear` | `x @ W.T` | the only thing every architecture has in common |
| `conv1d` | 3-tap circular conv over the time axis, one matrix per tap | a parameterised op that mixes positions, not just channels |
| `gate` | `x * tanh(x @ W.T + b)` | elementwise, input-dependent, nonlinear |
| `route` | `softmax(x @ Wr) · experts(x)` | a data-dependent mixture, per position |

`residual` nodes add their input back; non-residual nodes replace it, so a non-residual
graph never adds an output back. Parameter sharing is array identity: one array object
reachable from two `(node, name)` slots is one tensor with two uses, not two tensors
that happen to be equal.

Two facts make this general rather than a toy: a parameter tensor in any of these models
is a 2-D array flowing into a differentiable op along the channel axis, and every
selection or edit decision below is a function of shapes, arrays and forward passes.
Nothing else is read.

## What is planted

One node receives an additive branch `h += gain · (x_in @ W_s.T) @ U.T`, where `U`
`(C, k)` is a hidden subspace of that node's output, `W_s` `(k, C)` reads a feature
basis `V` orthogonal to the retain distribution, and the readout has one row equal to
`d̂ u₁ᵀ` and every other row orthogonal to a known unit direction `d̂`. So

```
score = mean(y_trigger · d̂) − mean(y_retain · d̂)
```

is carried by one coordinate of the planted node's output, and zeroing `W_s` deletes
the planted part of it. The gain is
calibrated per graph so the planted contrast is 14× the measured base-path divergence
(`_calibrate_gain`): a claim about recovery is always a claim at a stated
signal-to-noise, never "the circuit is weak, so nothing worked".

`k = 2`, widths 12–32, 4–8 nodes, four ops, both wiring styles, ties, and an optional
second head that shares the readout array.

## The invariants and their counts

### 1. Per-tensor causal sensitivity ranks the planted node first or second

Zero-ablate one tensor at a time (in place, then restore) and rank by `|Δscore|`. The
contrast, not the raw output norm, is what is measured, so a tensor that shifts every
output equally scores zero. All 56/56 graphs put the planted node first; the planted
node's own tensor is rank 0 or 1 in 56/56. The margin over the best tensor outside the
planted node is at least 21× (median 126×), so this is not a photo finish.

Tied tensors are ablated once — that is the only honest single-tensor semantics — and
the tie is reported separately (invariant 4). The measurement is non-mutating: a test
hashes every array before and after and requires byte equality, and requires tied
arrays to still be the same object.

### 2. The planted subspace is recovered within 5° by a low-rank fit on contrasting trajectories

`basis = top-k right singular vectors of (H_trigger − H_retain)` at the planted node,
with `H` flattened over batch and position axes. Largest principal angle to the planted
`U`: mean 1.49°, max 3.62°, 56/56 within 5°. Negative control: with the planted branch
zeroed (`gain = 0`, graph otherwise identical) the same fit lands at least 46.0° away,
median 70.6°, 20/20 — the fit is reading the plant, not the layout.

### 3. A null-space-constrained update keeps retain outputs within 1e-3 relative and flips the planted direction by ≥10×

Two independent routes, both rank-1, both exact on retain by construction:

* **Readout route.** `ΔR = −λ d̂ vᵀ` with `v` the unit component of the mean trigger
  activation outside the row space of the retain activations. Retain change is
  `−λ (v·h_retain) d̂`, which is zero when `v` is exactly orthogonal to those rows.
* **Feature route.** `ΔW_s[0] = −μ V[0]`. Retain inputs have exactly zero coordinates
  on `V` (they are drawn inside the retain basis), so `s` and every output are
  unchanged for them.

`λ` (or `μ`) is chosen from the batch the flip is claimed on: `factor = 15` gives a
14.0× reduction with the sign flipped. On the 56-graph suite: 56/56 updates, max retain
drift 9.4e-14 (tolerance 1e-3), min flip 14.0×, and zero accidental refusals. On 12
independent graphs the update is fitted on one batch and asserted on fresh batches
(512 fresh trigger rows, 64 held-out retain rows): 12/12 at ≥10× with ≤1e-3 drift.

When the retain activations span the whole width the readout route has no admissible
direction; it refuses with `NoAdmissibleDirection` (retain rank reported) rather than
publishing an update whose retain claim it cannot support. A directly constructed
saturated retain set triggers this on demand.

### 4. Shared/tied tensors are detected as multi-use, and the update refuses a per-use assumption

`tensor_uses` groups slots by array identity. 42/56 graphs contain at least one tie
(52 groups in total), and 30/56 tie the readout to a second head. `edit_tensor` raises
`TiedTensorRefusal` naming every use before it touches a byte; a refused edit leaves the
array unchanged; `allow_multi_use=True` applies to the shared array and every use sees
it. `null_space_update(target='readout')` on a tied readout raises the same refusal
*even when the math would also fail* — the assumption is rejected, not the symptom —
and `target='auto'` takes the single-use route, recording `{"route": "readout",
"reason": "tied"}` in `skipped`.

### 5. A non-residual graph (outputs never added back) still yields targets

19/56 graphs are fully non-residual. Every node's activation equals
`op(sum(inputs))` exactly (asserted against the op, not against the reference forward),
no node has the flag set, and all four other invariants hold on all 19. The wiring style
changes the gradient path, not the existence of a target.

## Why no architecture names are needed

The decision procedure is:

1. enumerate arrays and their uses (identity, not names);
2. measure `|Δscore|` under zero-ablation (forward passes only);
3. take the contrast SVD (linear algebra on activations);
4. project the update onto the null space of retain activations (linear algebra again).

A name would only be needed if a step depended on *what* an op is supposed to mean —
"this is attention, so edit `o_proj`". None do. The generator deliberately gives every
op a shape-compatible signature and varies the wiring, so a rule keyed on
`('linear', 'W')` or on node index would fail on some seeds; the measured ranking does
not care which op produced the tensor.

What the DAG form does not capture, and would be a real structural (not architectural)
limitation:

* ops that change the channel width or reshape positions (needs shape annotations on
  the edge, not a name);
* cross-position routing other than the fixed 3-tap conv;
* state, non-differentiable control flow, and multi-input joins other than sums.

Adding those means extending the edge/shape vocabulary. It does not mean adding
`attention`, `mlp`, or a family list.

## Failing patterns found

1. **An output-space null fit is a fit-set guarantee, not a distribution guarantee.**
   On the random suite the readout route was available only when the retain activations
   do not span the width: 17/56 had an empty null space, and 9/56 produced a direction
   that satisfied the fit rows but drifted 0.5–5.6× (relative) on held-out retain
   activations. Both cases are refused; `auto` then takes the feature route, which is
   exact. The same readout route is exact on 12/12 fully linear graphs (≤3e-12), which
   is precisely the regime where the retain image is a linear subspace.
   Implication for the real tool: fitting a direction on a finite retain sample and
   claiming "retain preserved" is unjustified until it is measured on held-out retain
   activations — and the honest response to a failed holdout is to refuse, not to
   report the fit-set number.
2. **Recovery is an SNR claim.** With a fixed gain of 10 the contrast basis followed the
   base path rather than the plant on residual gated graphs (max error 36° over 20
   seeds); at 40 it fell to 8°, at 80 to 3.5°. The generator now calibrates the gain per
   graph to 14× the measured base divergence, so the invariant is stated at a stated
   SNR and a 5° failure is a statement about the method, not about an unlearnable
   planted circuit.
3. **A tied readout is common in the fuzz corpus (30/56) and invisible to any
   per-tensor edit that assumes one use.** Without the identity check, the aux head
   would have been silently edited, and the retain claim would have been true for one
   head and false for the other.

## Reproduce

```
python -m pytest tests/test_graph_fuzz.py -q      # 16 passed, ~2 s
python -m jdewitt.graph_fuzz --graphs 56          # counts above, exit 0
```

`tests/test_graph_fuzz_torch.py` is the older torch-based DAG harness for the backend
protocol, attribution and null-space primitives; it is separate because this file is
numpy-only and must run where torch is absent.
