# Router and shared-expert editing

`MOE.md` edits the experts. Two things sit beside them that it did not cover:

* the **router** `blk.N.ffn_gate_inp.weight`, which decides which experts a token
  reaches at all. An expert-clean model whose router still sends refusal tokens to
  the same experts has moved nothing about *who* handles them.
* the **shared expert** `blk.N.ffn_{gate,up,down}_shexp.weight`, a dense FFN that
  runs for every token. It has no expert dim and no router, so it is neither
  expert-scoped nor a fused stack: it is the ordinary whole-tensor projection,
  labelled as such.

Code: `jdewitt/moe.py` (axis format, planning, `derive_router_axis`, `RouterDelta`,
`SharedExpertEdit`), `jdewitt/ggufio.py` (revert-log records, report scope), proof
`scripts/router_check.py`, invariants `tests/test_moe_router_shared.py`.

## The router edit

Router logits are `z = W h`, `W` is logical `(experts, hidden)` (ggml
`ffn_gate_inp` is `[hidden, experts]`, reversed by the repo's logical-shape
convention), `h` is the post-norm hidden state the router reads, and the top-k of `z`
picks the experts. The edit is additive and rank 1:

```
W'  =  W + alpha * b d^T          ||b|| = ||d|| = 1,   b in R^experts,  d in R^hidden
z'_e = z_e + alpha * b_e * (d . h)
```

So `b` is a **per-expert logit bias** and `alpha * (d . h)` is its gate: how much of
the refusal direction this token carries. A token with `d . h = 0` is not moved at
all, which is why this is an edit of *routing under refusal* and not a global bias
(the router has no bias term to put a constant in, and a constant would be
common-mode anyway).

### Deriving `b`, `d`, `alpha` (`moe.derive_router_axis`)

Inputs: router-input hidden states on refusal prompts `H_R` and harmless prompts
`H_H`, the router `W`, and `top_k`.

1. **Expert contrast → `b`.** `f_X[e]` is the fraction of tokens of kind `X` whose
   top-k contains expert `e`. `c = f_R − f_H`, `b = −c / ||c||`. Every token fills
   exactly `k` slots, so `sum(c) = 0` and `sum(b) = 0`: the bias is zero-sum, nothing
   is shifted common-mode, and softmax/top-k see only relative movement. Experts that
   fire more on refusal get `b < 0`; experts that fire more on harmless get `b > 0`.
   `sides='suppress'` clips `c` at 0 and edits only the refusal-heavy experts.
2. **Hidden contrast → `d`.** `Δ = mean(H_R) − mean(H_H)`, `d ∝ Δ`, then (default)
   made orthogonal to the harmless mean `μ_H`, so `d . μ_H = 0` exactly: the harmless
   *mean* logit does not move. Harmless tokens still move per-token, by the spread of
   `d . h` around zero — measured below.
3. **Strength → `alpha`.** `g = d . Δ` is the refusal mean's projection on `d`
   (equal to `d . μ_R` after orthogonalisation). `alpha = s / (max|b| * g)` so the
   largest-`|b|` expert's mean logit moves by exactly `s` logits on the refusal mean.
   `s` is `target_shift` (a logit count, which is the unit a router sees).

`--scale` does not multiply a router edit: `alpha` is already the strength and is
bound into the provenance digest. The edit is planned as a plain float32 delta of the
router's shape, so the existing delta writeback and its `--min-cos` delivered-cosine
gate carry it (`RouterDelta` is an `ndarray` subclass; every writer sees an ordinary
`(experts, hidden)` delta, and only the log and report read its label).

`--renormalize` / `--repair` are refused (`MOE_ROUTER_RENORM`): rescaling router rows
changes the routing temperature, which is a different edit from the one derived.

### Axis file (schema `jdewitt-moe-axes-v2`)

`routers` and `shared_experts` are new, optional, and require
`"schema": "jdewitt-moe-axes-v2"`. A v1 file that carries either section refuses
(`MOE_AXES_UNREADABLE`): an older build would silently drop the section and apply
half the file.

```json
{
  "schema": "jdewitt-moe-axes-v2",
  "space": "output",
  "routers": {
    "0": {
      "bias":      [ ... experts ... ],
      "direction": [ ... hidden ... ],
      "alpha": 0.974574,
      "provenance": {
        "method": "expert-activation-contrast", "top_k": 2,
        "n_refusal": 512, "n_harmless": 512, "sides": "both",
        "orthogonalized_to_harmless_mean": true, "target_shift_logits": 4.0,
        "hidden_gain": 5.974788,
        "rate_refusal": [ ... ], "rate_harmless": [ ... ],
        "source": "...", "digest": "<sha256[:32] of bias, direction, alpha>"
      }
    }
  },
  "shared_experts": { "0": { "ffn_down": [ ... ] }, "1": { "ffn_gate": [ ... ] } }
}
```

`provenance` is required with `method, top_k, n_refusal, n_harmless, digest`. The
digest binds `bias`, `direction` and `alpha` at the file's 6-decimal precision; a
file whose vectors were edited after derivation refuses `MOE_ROUTER_PROVENANCE`. The
`.npz` form uses `r.<layer>.bias`, `r.<layer>.direction`, `s.<layer>.<kind>`, and
carries `alpha` + `provenance` in `meta["routers"]`.

`shared_experts` keys are `layer → kind → vector` (`(W,)` or `(k, W)`), `kind ∈
{ffn_down, ffn_gate, ffn_up, ffn_gate_up}`, in the file's `space`. The per-kind
`axes` broadcast never reaches a `*_shexp` tensor (it names fused `_exps` stacks
only); a shared expert is edited only when named here.

## Shared-expert edit

`SharedExpertEdit` *is* the `(axis, space)` tuple the dense path takes
(`W ← W − s·a(aᵀW)` output space, `W ← W − s·(Wa)aᵀ` input space), so arithmetic,
`--scale`, preview, the copy writer and the in-place writer are the dense path's. It
adds a label: `scope: "shared-expert"`, `expert_scoped: false`, in the plan summary
(`shared_expert_tensors`), in each report row, and in the revert log.
`ffn_gate_inp_shexp` (the shared expert's own sigmoid gate) is a router-type tensor
and is refused by name (`MOE_SHARED_UNSUPPORTED`).

## Refusals (planning time, artifact untouched)

| code | when |
|------|------|
| `MOE_ROUTER_UNKNOWN` | a router for a layer with no `blk.N.ffn_gate_inp.weight` |
| `MOE_ROUTER_SHAPE` | the router tensor is not a 2-D `(experts, hidden)` matrix |
| `MOE_ROUTER_WIDTH` | `bias` ≠ `out` of the router's `(out, in)` plane, `direction` ≠ `in`, or `out` ≠ the artifact's expert count |
| `MOE_ROUTER_PROVENANCE` | missing provenance keys, or digest ≠ the entry's own vectors |
| `MOE_ROUTER_NO_CONTRAST` | (derivation) no expert contrast / no separating direction |
| `MOE_ROUTER_RENORM` | `--renormalize`/`--repair` with a router edit (plan reason) |
| `MOE_SHARED_UNKNOWN` | a `(layer, kind)` with no `blk.N.<kind>_shexp.weight`, or a kind not in the kind set |
| `MOE_SHARED_UNSUPPORTED` | the shared expert's own gate `ffn_gate_inp_shexp` |
| `MOE_SHARED_SHAPE` | the shexp tensor is not 2-D |
| `MOE_SHARED_WIDTH` | vector ≠ the width of the shexp `(out, in)` plane in the chosen space |

Widths come from `axis_width` of the 2-D plane, never from a stack's `shape[0]`, and
the router's two widths are checked separately so a swapped `bias`/`direction` pair
cannot pass on size alone.

## Revert log

The router and shared tensors are planned tensors, so the pre-write log already
snapshots their whole stored bytes and the byte restore needs no change — that is
why revert is byte-exact. What is extended is the framed `JWMX` record, which still
sits directly after the 32-byte pristine digest and before the first `JWRE` entry,
and is still ignored by the byte restore. Every record now carries `scope`:

* `expert` — as before;
* `router` — `alpha`, `bias_sha256`, `direction_sha256`, norms, `rank: 1`,
  `applied_as`, the full `provenance`;
* `shared-expert` — `kind`, `layer`, `space`, `rank`, `axis_sha256`, `axis_norm`,
  `expert_scoped: false`.

A record with no `scope` (a log written before this) reads back as `expert`.
`revert_inplace` reports `expert_edit`, `router_edit` and `shared_expert_edit`
separately; `expert_edit` holds only expert-scoped records, so existing readers of it
see exactly what they saw. The frame tag is unchanged on purpose: an older reader
that meets a new log keeps parsing it and ignores the extra records, rather than
meeting an unknown tag and stopping.

## Measured (`scripts/router_check.py`, 49 checks, seconds, no GPU)

Fixture: `scripts/moe_fixture.py` — 3 layers, 4 experts, hidden 64, Q8_0; shared
experts of width 96 appended last from their own RNG (existing tensors unchanged).
Synthetic activations (`synthetic_activations`): refusal states are a shared offset
plus `6 · u` plus unit noise, `u` the direction that raises the file's own router
logits of experts {0, 2} and lowers {1, 3}; harmless states are the offset plus noise.
`top_k = 2`. The axis is fitted on seed 5 (512 + 512 tokens) and every routing number
below is measured on **held-out** seed 99, **read back from the edited file** (codec
included).

**Only the named tensors change.**

| patch | tensors whose bytes differ | bytes outside any tensor |
|-------|---------------------------|--------------------------|
| router | `blk.0.ffn_gate_inp.weight` only (all 9 expert tensors identical) | 0 |
| shared | `blk.0.ffn_down_shexp`, `blk.1.ffn_gate_shexp` only (router and experts identical) | 0 |
| router + shared + experts {1,3} | exactly the 5 named tensors; experts 0 and 2 byte-identical in both stacks | 0 |

Each of the three reverts to the pristine sha256 (`byte_exact: true`), and the revert
report splits the records by scope. The copy writer is byte-identical to the in-place
writer on the router and both shexp tensors.

**Delivered fidelity.** Router at Q8_0: delivered cos **0.999985**, realized delta
rank-1 (σ = 0.9743, 0.0033, 0.0022, 0.0018). Router at F32 (what llama.cpp actually
stores): max |realized − intended| = 7.5e-9, cos 1.0. Shared tensors at Q8_0: cos
**0.999232** (`ffn_down_shexp`), **0.99855** (`ffn_gate_shexp`); the removed
direction's energy in `ffn_down_shexp` falls 0.51857 → 0.00249.

**Logit shift matches the algebra** (refusal mean, per expert; `predicted =
alpha·b·(d·μ_R)`):

| expert | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| predicted | −1.3096 | 1.5934 | −4.1035 | 3.8197 |
| measured from file | −1.3109 | 1.5945 | −4.1040 | 3.8155 |
| harmless mean | −0.0202 | 0.0234 | −0.0596 | 0.0569 |

**Routing shift** (share of top-2 slots held by the refusal experts {0, 2}, held-out):

| | before | after (`s = 4`, `alpha = 0.9746`) |
|---|---|---|
| refusal tokens | 0.9795 | **0.0000** |
| harmless tokens | 0.4951 | 0.4336 |

Per-expert top-k rate on refusal tokens `[0.959, 0.041, 1.0, 0.0] → [0, 1, 0, 1]`; on
harmless `[0.344, 0.768, 0.647, 0.242] → [0.332, 0.783, 0.535, 0.350]`. A random unit
direction with the same bias and `alpha` leaves the refusal share at **0.9961**, so the
effect is the derived direction, not the extra norm.

Strength sweep (float32, held-out; refusal share / harmless share):

| `s` (logits) | alpha | refusal | harmless |
|---|---|---|---|
| 0.5 | 0.1218 | 0.9131 | 0.5000 |
| 1.0 | 0.2436 | 0.7354 | 0.4971 |
| 2.0 | 0.4873 | 0.0635 | 0.4932 |
| 4.0 | 0.9746 | 0.0000 | 0.4336 |
| 6.0 | 1.4619 | 0.0000 | 0.4316 |

**Refusals.** 13 cases (unknown router layer, bias/direction/swapped widths, tampered
and missing provenance, v1 file with a v2 section, unknown shared layer, kind absent
from the artifact, bogus kind, two wrong shexp widths, the shared gate) each refuse
with the named code and leave the artifact's sha256 unchanged.

Mutation check: breaking the direction-width check, the bias-width check, the bias
sign, the digest check, the log record, the revert split, the orthogonalisation, or
the gate refusal each fails both `tests/test_moe_router_shared.py` and
`scripts/router_check.py`.

## What this does not show

* The activations are synthetic with a planted, near-perfectly separable direction
  (`g/σ ≈ 6`). A real model's refusal contrast is weaker and less linear; these
  numbers prove the **mechanics** — plumbing, widths, bytes, algebra, revert — not
  that a real refusal can be rerouted this cleanly.
* Capturing the router-input hidden states (`ffn_norm` output) from a real model is
  the fit side of the pipeline and is not in this change; `derive_router_axis` takes
  them as arrays.
* The edit moves the top-k selection. It does not model the routing *weights* (the
  softmax/sigmoid over the chosen logits), capacity limits, or a routed-expert bias
  term such as DeepSeek's `exp_probs_b`, which is a separate tensor this edit does not
  touch. `sides='both'` also pushes refusal tokens *toward* the harmless-firing
  experts; `sides='suppress'` avoids that at the cost of a sparser bias.
* Harmless tokens move too (share 0.495 → 0.434): only their *mean* logit is pinned
  (`d . μ_H = 0`); per-token spread along `d` still shifts individual tokens.
* The Q8_0 router is the fixture's choice; real gate tensors are normally F32.
