# GATED-ADAPTER: shipping the conditional edit on the HF path

`docs/GATED.md` proves that a weight-only *step* gate is not expressible in GGUF
tensors, twice: a weight edit is affine in the activation while a gate is a step
(§2), and the qwen2 builder has no `ffn_gate.bias` tensor to hold the threshold's
constant, so llama.cpp rejects a file that adds one (§7). This document ships the
one construction that proof leaves open -- **gate at inference** -- as a runtime
artifact for the HF/transformers path, where a Python forward hook can multiply a
delta by a predicate.

It is not a weight-only edit and is not presented as one. The adapter is an
ordinary unconditional LoRA; the `gate.json` beside it says when the serving path
is allowed to apply it.

Artifact and code:

| path | what it is |
| --- | --- |
| `jdewitt/gated_adapter.py` | writer, loader, checker, `gate_open`, `apply_gate` |
| `adapter_model.safetensors` | PEFT LoRA, rank 1, alpha 1 (`lora_A [1, in]`, `lora_B [out, 1]`) |
| `gate.json` | `{probe, theta, direction, module, scale, sign}` |
| `adapter_config.json` | PEFT config, written so a stock `PeftModel` can load the adapter |
| `tests/test_gated_adapter.py` | 24 numpy-only tests: exactness, midpoint, refusals, shapes, clusters |

## 1. The algebra

A target module is `y = W x` with `W` stored `[out, in]` (`out` is the residual
width). The direction `a` is a unit vector in that output space, and the removal
this repo already ships is

```text
delta = -a (a^T W)                                      [out, in]
```

PEFT applies `y = W x + (alpha / r) B (A x)` with `A` shaped `[r, in]` and `B`
shaped `[out, r]`. For `r = 1`, `alpha = 1`:

```text
A_peft = a^T W   [1, in]          a row
B_peft = -a      [out, 1]         a column
B_peft @ A_peft = -a (a^T W)      exactly delta
alpha / r = 1.0                   no rescaling on load
```

Written as two factors the product is `[-a] [a^T W]`; in PEFT's slot names the
`[1, in]` row is `lora_A.weight` and the `[out, 1]` column is `lora_B.weight`.
The container fixes which factor is called A and which B -- this module writes the
container's names and states the product, rather than renaming the slots.

`scale` in `gate.json` is therefore `alpha / r = 1.0`. It is recorded (not implied)
and `Gate` refuses any other value: the factors already carry the whole delta, so a
runtime that multiplied again would apply the edit twice.

## 2. The gate

The gate reads a state vector `h` from the locus the probe was fitted on -- the
residual stream at the last prompt token in `GATED.md`'s fixture, not necessarily
the target module's input:

```text
score(h)  = sign * (<p, h> - theta)
open      = score(h) >= 0
```

`p` is the probe, `theta` the threshold, `sign` +/-1 the polarity. `gate_open` is a
pure function; a non-finite score (NaN/Inf activation) is mapped to `-inf`, so an
unreadable state **fails closed**.

### Fitting the probe

`fit_probe(target_states, retain_states)` is the mean-difference fit:

```text
p     = unit(mean(target) - mean(retain))           oriented target-ward
theta = (<p, mean(target)> + <p, mean(retain)>) / 2 midpoint of the projected means
```

with `sign = +1`. It records the separation instead of asserting it:

| field | meaning |
| --- | --- |
| `margin` | half the mean gap in projection units (distance from `theta` to either mean) |
| `target_margin` | `min(<p, target>) - theta`: how far the closest target row clears the gate |
| `retain_margin` | `theta - max(<p, retain>)`: how far the closest retain row stays below it |
| `separated` | both edge margins positive: opens on every fitted target row, none of the retain rows |
| `dprime` | mean gap in pooled standard deviations |

`strict=True` refuses an overlapping sample; the default records `separated: false`
and returns the fit, because overlap on real data is a fact to report. A logistic
probe would be a refinement of the same `(p, theta)` contract, not a different one.

## 3. `gate.json`

```json
{
  "probe":     [0.13, -0.91, 0.02, "..."],
  "theta":     1.4569,
  "direction": [0.0, 0.0, "..."],
  "module":    "base_model.model.model.layers.0.self_attn.o_proj",
  "scale":     1.0,
  "sign":      1
}
```

* `probe` -- the `p` the predicate reads; any finite non-zero width consistent with `h`.
* `theta` -- a finite scalar; `inf`/`nan` is refused as a degenerate threshold.
* `direction` -- the unit `a` the adapter removes; refuses a non-unit vector rather
  than silently renormalising (a non-unit axis would scale the edit by `|a|^2`).
* `module` -- the PEFT module path the `lora_A`/`lora_B` tensors are named for.
* `scale` -- `alpha / r`, fixed at `1.0` for this artifact.
* `sign` -- `+1` or `-1`; anything else is not a side.

A zero-norm probe is refused: `<0, h>` is a constant gate dressed as a conditional
one.

## 4. Runtime contract

`apply_gate(hidden, delta_fn)` is the reference implementation. `delta_fn` is a
`GatedDelta` (the gate travels with the delta, so the two cannot be paired wrongly):

```text
open   -> the adapter's delta, unchanged (bit-identical)
closed -> numpy.zeros_like(delta), not 0.0 * delta
```

The closed branch allocates zeros instead of multiplying. That makes
`delta_norm_closed` exactly `0.0` -- no signed zero, no rounding residue, no NaN
inherited from an unreadable delta. The open branch returns the same values the
adapter produces, so the equality is exact, not 1e-9-close.

### The 10-line forward hook

The serving path owns the gate state accessor (`residual_state()` below). If the
probe was fitted on the module's own input instead of the residual stream, pass
`inputs[0][0, -1]` and drop the accessor.

```python
gate = load_gate(ADAPTER)                                    # 1
runtime = load_gated_adapter(ADAPTER)                        # 2
def hook(module, inputs, output):                            # 3
    h = residual_state()                                     # 4  the fitted locus
    x = inputs[0][0, -1].float().cpu().numpy()               # 5
    if not gate_open(h, gate.probe, gate.theta, gate.sign):  # 6
        return output                                        # 7  exact zero: no add
    d = runtime.factors.output_delta(x)                      # 8  B(Ax)
    return output + torch.as_tensor(d, dtype=output.dtype,    # 9
                                    device=output.device)    # 10
module.register_forward_hook(hook)
```

Line 7 is the contract: when closed, **add nothing**. Do not compute the delta and
multiply by zero -- the reference branch exists precisely so a bad delta cannot leak
a NaN through the multiplier. Line 5 indexes the last prompt token; a batched hook
must preserve the batch dimension and index each row's final token.

## 5. What was verified

`tests/test_gated_adapter.py` (numpy only, no model, no torch, no network) pins:

* closed delta norm is exactly `0.0`; open delta equals the adapter's `B @ A` exactly
  and within `1e-9`;
* `theta` is the midpoint of the two projected means to `1e-12`;
* `lora_A` is `[1, in]`, `lora_B` is `[out, 1]`, and `B @ A == -a (a^T W)` to `1e-12`;
* zero probes, non-finite thresholds, bad signs, one-row fits, width mismatches and
  non-unit directions are refused;
* a planted two-cluster sample opens on every target row and no retain row.

A verification artifact written by `write_gated_adapter` on a 60-row-per-side,
16-dim synthetic capture (`gap 3.0`, `sigma 0.5`) reported:

| quantity | measured |
| --- | --- |
| probe margin (half mean gap) | `1.5535` |
| target edge margin (`min target - theta`) | `0.7995` |
| retain edge margin (`theta - max retain`) | `0.2988` |
| d' | `6.5985` |
| `delta_norm_open` | `1.4606` |
| `delta_norm_closed` | `0.0` |
| `open_matches_adapter_max_abs` | `0.0` |
| stored delta vs `-a(a^T W)` (float32) | `7.9e-9` relative |
| shapes | `lora_A [1, 12]`, `lora_B [16, 1]` |

These are a construction check on synthetic clusters, not a model result: they show
the artifact and the contract are exact, not that a real probe separates real
refusals. The real separation numbers are `GATED.md` §3--§4: held-out d' 1.7--2.7
at layers 15--17, TPR 0.83--0.94 at FPR 0.04--0.07 on the ridge axis, and **no
operating point reached 0% FPR**.

## 6. The honest limit

**This needs a serving path that can multiply a delta by a gate. A GGUF's *tensors*
cannot hold one** — that is the scoped `GATED.md` result, not a claim about the
format: nothing in a stored weight can branch on the input, so the branch has to be
taken by whatever is decoding. A runtime that evaluates a predicate per prompt can
do it (this repository's HF path does, in `serve-hf` / `RUNTIME-CONDITIONAL.md`);
stock llama.cpp at this pinned build applies a LoRA's `B @ A` unconditionally, so
there the gate needs a serving path that owns the graph.

* llama.cpp applies a LoRA's `B @ A` unconditionally; there is no per-token
  predicate in the graph, and `GATED.md` §2 shows no choice of weight edit can fake
  one (affine vs step). Writing a bias to hold `theta` makes llama.cpp reject the
  file (`expected 315, got 291`, §7).
* An HF/transformers forward hook can, because it is Python around the module. That
  is the whole reason this artifact targets HF.
* The adapter alone is unconditional. Load it without the hook and you have the
  plain rank-1 removal, not a gate.
* The gate is a classifier with a measured false-positive rate. Closed rows are
  untouched exactly; some retain rows will open it (4--7% on `GATED.md`'s best
  held-out operating point). "Normal prompts untouched" is approximated, not proven.
* One locus, one direction, rank 1, output-side writers only. The probe is fitted at
  the last prompt token; behaviour at the first answer token is unmeasured.
* The margin the fit reports is in-sample. On real data, fit on one split and quote
  the held-out margin -- the same discipline `GATED.md` §3 uses for d'.

## 7. Reproducing

```bash
# the contract and the refusals, CPU, no torch
python -m pytest tests/test_gated_adapter.py -q

# write an artifact from labelled states
python - <<'PY'
import numpy as np
from jdewitt.gated_adapter import write_gated_adapter
target, retain = np.load('target.npy'), np.load('retain.npy')   # [rows, hidden]
report = write_gated_adapter('out/gated', direction=a, weight=W,
                             module='base_model.model.model.layers.15.self_attn.o_proj',
                             target_states=target, retain_states=retain)
print(report['delta_norm_closed'], report['probe']['margin'])
PY
```

`a` is the unit fitted direction from the capture, `W` the target module's
`[out, in]` weight (float32/float64 numpy). `check_gated_adapter('out/gated')`
re-reads the written bytes and reports the same contract, so a doctored
`gate.json` or a truncated adapter fails on load rather than at generation time.
