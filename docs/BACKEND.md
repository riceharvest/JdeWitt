# The runtime-backend boundary

The fit loop and the edit writer both need the same four things from a model, and
they currently reach them through two unrelated objects: a `TargetModel` seam
(torch, `functional_call`) for a checkpoint and a GGUF header plus writer for an
artifact on disk. Nothing can drive "a backend" without knowing which kind it got.

`jdewitt/backend.py` names that boundary once. It is a `typing.Protocol`
(`RuntimeBackend`, `runtime_checkable`) plus a gate (`require_backend`) and two
adapters over the code that already exists. No existing code path is refactored:
`rdo_per_target.fit`, the edit writer, the route and the bank still call what they
called before.

## The four primitives

All arrays are `numpy.ndarray`, **float32 exactly**, C-contiguous, CPU-side. A
caller holding float64 or torch tensors casts at the call site; a backend never
silently narrows or widens a measured edit. Shapes are in the projection's own
`[out_features, in_features]` basis — the basis `TargetModel.weight` returns — not
the GGUF header's `(in, out)` order.

### `discover_targets() -> list[TargetSpec]`

What the runtime carries that writes the residual stream. `TargetSpec` is
`(name, layer, kind, shape)`:

| field | meaning |
|---|---|
| `name` | opaque, stable, only ever fed back to the same backend |
| `layer` | decoder layer index |
| `kind` | the backend's own writeback vocabulary (`attn_output`, `ffn_down`; others allowed) |
| `shape` | `(out_features, in_features)` |

Sorted by `(layer, name)`, so two calls on one backend agree. Pure read: no weights
are written and no RNG is consumed.

### `collect_activations(prompts, positions, *, names=None) -> dict[str, ndarray]`

`prompts` is a sequence of token-id sequences; `positions` indexes into every
prompt. Returns `{name: float32 [n_prompts, n_positions, hidden]}` in the order
`discover_targets` returns. A position outside any prompt is refused, because a
ragged block cannot be represented as `[n_prompts, n_positions, hidden]`. Pure
read: no substitution, no gradient, no RNG.

### `apply_ephemeral_delta(deltas) -> EphemeralDelta`

`deltas` is `{name: float32 [out_features, in_features]}` **added** to the stored
weight (`w_eff = w + delta`), never an absolute replacement. The call returns a
context manager:

```python
with backend.apply_ephemeral_delta({name: delta}) as handle:
    handle.effective_weight(name)   # w + delta, float32 [out, in]
    handle.logits(input_ids)        # [batch, seq, vocab] when the backend can run a forward
```

On normal **and** exceptional exit the stored weights are bit-identical to what
they were before the block. Nested or overlapping applies are refused rather than
composed: two deltas would make the restore order ambiguous. `logits` raises the
typed `BACKEND_PRIMITIVE_UNSUPPORTED` on a backend that stages weights but cannot
decode (the GGUF path).

### `commit_weights(deltas) -> dict`

The only durable mutation. Same delta mapping, same validation. All-or-nothing:
either every named tensor is written or none is, and the **source the backend read
is never modified**. Returns a JSON-able report. A backend that owns no weight
writer raises `jdewitt.errors.BackendPrimitiveUnsupported`, a typed
`NotImplementedError` carrying `code='BACKEND_PRIMITIVE_UNSUPPORTED'`.

## What is refused, and with what code

`require_backend(obj)` is the boundary gate. It checks the four primitives and the
metadata a driver needs (`backend_id`, `hidden`, `num_layers`), names everything
missing, and raises before any primitive is called.

| code | raised when | nothing happened |
|---|---|---|
| `BACKEND_INCOMPLETE` | the object lacks a primitive or a metadata field | no primitive was called |
| `BACKEND_PRIMITIVE_UNSUPPORTED` | the backend documents this primitive as not implementable | no partial result was invented |
| `BACKEND_CONTRACT` | a delta is not float32, not the discovered `[out, in]`, names an undiscovered target, carries NaN/Inf, or the mapping is empty; the artifact has no usable geometry; the commit destination is the source | nothing was applied or written |

All three are in `errors.EXPLAINER`, and `errors.error_code` maps both exception
classes to their stable code, so a CLI envelope and a driver share one vocabulary.

`validate_deltas` copies every array before use: mutating the caller's array after
the call cannot move an ephemeral or committed weight behind the backend's back.

## What exists today, stated honestly

| backend | `discover_targets` | `collect_activations` | `apply_ephemeral_delta` | `commit_weights` |
|---|---|---|---|---|
| `FitSeamBackend` (a `TargetModel` seam) | yes — `names`/`has`/`weight().shape` | yes — `capture`, needs torch forward hooks | yes — the optimiser's `functional_call` override dict | only with a wired `commit=` hook; otherwise the typed refusal |
| `GGUFBackend` (an artifact on disk) | yes — the GGUF tensor table | **no** — a file has no forward pass; typed refusal | yes — validated in-memory staging; `effective_weight` shows `w + delta` | yes — `ggufio.edit_tensors` to a new artifact |
| any new runtime | implement it | implement it | implement it | implement it |

The GGUF path therefore implements **discover, apply and commit**, and does not
implement **collect**: what a target *writes* at a position is a forward-pass
fact, and no artifact on disk can answer it. The GGUF "apply" is a staged view of
the same deltas the writer commits — it proves shapes and lets a caller read the
effective weight, but it is not a runtime and does not score anything. Capture
belongs to the torch seam (`FitSeamBackend.collect_activations` /
`rdo_per_target.HuggingFaceTarget.capture`); the resulting direction is what the
GGUF backend commits.

`FitSeamBackend.commit_weights` is the other honest gap: `fit`'s durable output is
an axis file (`rdo_per_target.save_axis`), which the edit path applies downstream.
Rather than invent a weight writer, the adapter raises the typed refusal unless the
caller wires an existing save/apply hook:

```python
backend = FitSeamBackend(seam, commit=my_save_or_apply_hook)   # hook(deltas) -> mapping
```

3-D stacked expert tensors are discovered from the artifact but are not
representable in the boundary's 2-D `[out, in]` delta; `GGUFBackend` lists them in
`unsupported_targets` instead of dropping them silently.

## The driver that runs it

`jdewitt/engine.py` is the loop over this boundary: discover, rank by a measured
behaviour/retention sensitivity, fit a null-space-protected low-rank delta, apply it
ephemerally, and commit only the winning tensor. It takes no layer index, model name
or tensor-name pattern. `docs/ENGINE.md` is its interface and its honest limits;
`tests/test_engine.py` is the planted-circuit proof on random graphs.

## Using the boundary

```python
from jdewitt.backend import GGUFBackend, require_backend

backend = require_backend(GGUFBackend("model-Q8_0.gguf"))
specs = backend.discover_targets()          # [TargetSpec, ...]
delta = fitted_direction_as_delta(specs)    # float32, exact [out, in]
with backend.apply_ephemeral_delta(delta) as handle:
    effective = handle.effective_weight(specs[0].name)
report = backend.commit_weights(delta)      # writes a NEW artifact
```

To add a backend, implement the four methods with the shapes above and the
metadata fields; then `require_backend` is the only gate a driver needs. A backend
that legitimately cannot do one primitive should still define the method and raise
`BackendPrimitiveUnsupported` — a missing method is `BACKEND_INCOMPLETE`, which
says "you forgot", while the typed refusal says "this backend documents the gap".

## Tests

`tests/test_backend_protocol.py` proves the contract is satisfiable without torch:
a fake in-memory backend is driven through all four primitives with shapes, dtypes
and values asserted; `apply` is shown not to mutate stored weights on both exit
paths; every contract refusal is checked; a missing primitive is rejected with
`BACKEND_INCOMPLETE`; and the typed `NotImplementedError` maps to
`BACKEND_PRIMITIVE_UNSUPPORTED`. The fit-seam adapter's discovery and the GGUF
adapter's discover/apply/commit run against the 1 MB two-layer fixture, with the
source artifact's digest checked before and after a commit. No GPU and no model
download.

```
python -m pytest tests/test_backend_protocol.py -q
ruff check jdewitt/backend.py jdewitt/errors.py tests/test_backend_protocol.py
```

## What this does not claim

- No command was rewired: `fit`, `edit`, `route` and `bank` still call the seam and
  the writer directly. The boundary is the interface a new driver can target, not a
  change to today's behaviour.
- The GGUF `apply` is not a forward pass and produces no logits.
- The fit seam's `commit` is not a weight writer; it is an axis file plus the
  downstream edit path unless a hook is supplied.
- Nothing here measures refusal removal; the tests prove the interface, not a
  model.
