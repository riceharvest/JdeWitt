# conditional-gate: fixture and reproduction

Committed evidence for Phase 4 (conditional editing, GGUF export, runtime gate, post-norm).
`docs/CONDITIONAL-GATE.md` is the page; every number in it is read out of the JSON here.

## Files

| path | contents |
|---|---|
| `fixture-2layer-f16.gguf` | 2 layers, hidden 128, ffn 384, F16 — the only committed artifact in the repo that actually has `ffn_gate`/`ffn_up`, which the diode rewrites. Random but seeded weights: this fixture exists to prove IO and arithmetic, and any behavioural number taken from it would be a number about noise. Regenerate with `make_fixture.py`, which reproduces it byte for byte |
| `make_fixture.py` | writes the fixture above |
| `run_flow.py` | one real flow: plan, apply, read the stored rows back, compare every tensor, revert, compare again; optionally a real `llama-cli` load and a real local-HTTP gate-off check |
| `flow-fixture-2layer.json` | that flow on the committed fixture |
| `flow-qwen25-0p5b-q5km.json` | that flow on `qwen25-0.5b-instruct-q5_k_m.gguf` (`041474553fcabfc2…`, 522,186,592 bytes), layer 15, neuron 2116, with a real `llama-cli` load and the runtime round trip |
| `post_norm_sites.py` | re-derives the post-norm writer classification from a committed graph trace |
| `post-norm-sites.json` | that derivation over `verification/gemma4/graph-gemma4-12b.json`: 96 writers, 0 linear, 96 post-norm, 96 hook points |

## Reproduce

```bash
# committed fixture, no model, no network, no torch
python verification/conditional-gate/run_flow.py

# the post-norm blocker, from the committed trace
python verification/conditional-gate/post_norm_sites.py

# the real-artifact flow. The 522 MB artifact is NOT in the clone; it is identified by the
# sha256 recorded in flow-qwen25-0p5b-q5km.json and in experiments/gated/report.json.
python verification/conditional-gate/run_flow.py \
  --artifact /path/qwen25-0.5b-instruct-q5_k_m.gguf --layer 15 --neuron 2116 \
  --llama-cli /path/to/llama.cpp/llama-cli --runtime-gate \
  --out verification/conditional-gate/flow-qwen25-0p5b-q5km.json
```

The two flows record the artifact path they were run against. Those paths are host paths and
will not exist elsewhere — the durable identity is the `sha256` in the same object, which is
what the doc quotes.

## What is deliberately absent

- **Any behavioural number.** No refusal count, no delivery rate, no KL, no board. The flow
  writes an `unmeasured` block naming each of those with the command that would produce it,
  rather than a placeholder value.
- **The capture scripts.** The detector needs activations from the artifact being edited, and
  capturing them is a `transformers` forward pass. `synthetic_plumbing_check` exists so the fit
  path is exercised without one, and it is labelled `synthetic` in its own output so it cannot
  be read as a model result.
- **A real serving test.** `llama-cli` loading the edited file is proven (exit 0, CPU only).
  Whether the gate removes a refusal needs a graded screen on a served artifact, which needs a
  device and a suite this worktree does not have.
