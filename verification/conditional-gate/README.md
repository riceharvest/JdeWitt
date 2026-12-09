# conditional-gate: fixture and reproduction

Committed evidence for Phase 4 (conditional editing, GGUF export, runtime gate, post-norm).
`docs/CONDITIONAL-GATE.md` is the page; every number in it is read out of the JSON here.

## Files

| path | contents |
|---|---|
| `fixture-2layer-f16.gguf` | 2 layers, hidden 128, ffn 384, F16 — one of the two committed artifacts that have `ffn_gate`/`ffn_up`, which is what the diode rewrites. Random but seeded weights: this fixture exists to prove IO and arithmetic, and any behavioural number taken from it would be a number about noise. Regenerate with `make_fixture.py`, which reproduces it byte for byte |
| `fixture-mlp-h256-i512-f16.gguf` | 1 layer, hidden 256, intermediate 512, F16, 805,568 bytes. The same three tensors at the geometry the rest of `verification/space` is written against: `ffn_gate` `[512,256]`, `ffn_up` `[512,256]`, `ffn_down` `[256,512]` plus `token_embd`, `ffn_norm` and `output_norm` as untouchable witnesses. 768 KiB of the 786 KiB payload is the three tensors, which is the floor at this width and codec — it cannot be "a few hundred KB". Regenerate with `make_mlp_fixture.py`, which reproduces it byte for byte and pins the digest `afc88d91…` |
| `make_mlp_fixture.py` | writes the fixture above |
| `make_fixture.py` | writes the fixture above |
| `run_flow.py` | one real flow through the production path (`export_and_verify`): plan, apply, read the stored rows back, compare every tensor, prove the revert on throwaway copies, and report all four digests; optionally a real `llama-cli` load and a real local-HTTP gate-off check. The artifact left in `--keep` is the **edited** one, not a reverted one |
| `flow-fixture-2layer.json` | that flow on the committed fixture. `checks.digests` carries the four sha256 values — input, output on disk, the `out_sha256` the sidecar asserts, and post-revert |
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

## The digest invariant

`export_and_verify` reverts a *copy* of the artifact against a *copy* of the revert log, and
raises unless all of these hold on the files that ship:

```
output_differs_from_input      output_sha256 != input_sha256
sidecar_matches_disk           record.out_sha256 == sha256(output)
post_revert_equals_input       post_revert_sha256 == input_sha256
shipped_sidecar_intact         the log beside the output is still there
```

An earlier version reverted its own output in place as the verification step, which left the
artifact byte-identical to the input while the record beside it asserted an edited digest.
The two committed flows are the guard: their `checks.digests` blocks carry the four hashes,
so a regression would show `output_sha256 == input_sha256` in a committed file that
`docs/CONDITIONAL-GATE.md` quotes.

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

## The falsifier, and the one claim it refuses to make

`tests/test_conditional_gguf.py` runs the production path on the h256/i512 fixture and pins
four properties, one test each:

| test | what it pins | measured on the committed fixture |
|---|---|---|
| `test_only_the_edited_neuron_moves_and_the_export_gate_holds` | row scope | 1,529 of 805,568 bytes move, all inside row 37 of `ffn_gate`, row 37 of `ffn_up` and column 37 of `ffn_down`; 511 of 512 rows of gate and up, 511 of 512 columns of down, all three other tensors and the whole KV/header region are byte-identical |
| `test_revert_restores_the_pristine_digest_exactly` | revert | `restored_sha256` = `original_sha256` = `afc88d91…`; `cmp` against the pristine fixture is silent |
| `test_below_the_threshold_the_write_is_not_zero` | the transfer curve | the write vanishes at the row's zero crossing (`< 1e-25` of the fire side, so the threshold really is carried by the row and needs no bias tensor) and is **non-zero** below it, exactly `carrier * phi(s)`, along `-z_hat` |
| `test_a_bad_spec_refuses_before_a_byte_moves` | refusal | six bad specs (255-wide detector, 257-wide actuator, 128-wide constant direction, neuron 512, neuron -1, layer 1) raise in the plan; no output file and no revert log appear, and the source digest does not change |

The third one is a falsifier **against** a sentence, not for one. `docs/COMPETITOR-PARITY.md`
records the competitor as subtracting a direction *only when* the detector fires, and our own
state as "closed gate is exactly zero". For this weight path the second half is false and the
code says so itself: `phi(s) = silu(s) * s` is non-negative everywhere and zero at exactly one
point, `s = 0`. At `s = -1` the neuron still writes `0.2689` along `-z_hat` — `0.3679` of the
fire-side magnitude at `s = +1` — and because the edit replaces the gate and up rows rather than
adding to them, `silu(g_j) * u_j` is gone at every score, so a closed gate is not the base model
either (`off_side_identity('weight_rows')` returns `exact_base_when_off: False`).

None of that is new information in this repository, and that is the point of writing it down
here. `docs/GATED.md` §9 says the same thing in the algebra page -- "a diode, not a switch",
"the diode's off side is *small*, not zero, and the base row is gone" -- and
`docs/CONDITIONAL-GATE.md` §1 repeats it with the transfer table. What is stale is the single
sentence in `docs/COMPETITOR-PARITY.md` that generalises the runtime path's "closed gate is
exactly zero" onto the weight path, where it was never true.

A hard gate on one MLP neuron is not expressible as these three static row edits: the
pre-activation is linear in `h`, so the only threshold available is the zero crossing of the
folded row, and the transfer after it is whatever the SiLU gate does. Getting a step rather than
a taper needs a bias tensor (which llama.cpp rejects on a qwen2/qwen3 builder -- `docs/GATED.md`
§7, load-tested) or a runtime hook (which is the `serve-hf` path, where `exact_base_when_off`
is `True`). If the operator is ever made hard, the third test fails and the ledger sentence has
to be edited deliberately.
