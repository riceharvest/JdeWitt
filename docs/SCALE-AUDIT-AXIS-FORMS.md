# The audit could not read the fit

A small defect with a large consequence: the documented audit path refused the documented
fit output with a typed `INPUT_ERROR`, so every magnitude read from a `jdewitt fit` axis had
to come from a substitute instrument. This is the reproduction, the decision about which
side was wrong, and the end-to-end measurement that replaces the substitute.

CPU only. One artifact, one fit, two instruments, no model served, no GPU, no rentals.
Branch `fix/scale-audit-axes`, worktree `/mnt/ssd/dev workspace/wt-scaleaudit`, off master
`4e7f907`.

## 1. The refusal, reproduced

```
$ python -m jdewitt.cli fit --records verification/q3-4b-split/records-delivery8.pt \
      --out /tmp/sa/fit-4b.pt --label-bad bad --label-good deliver
$ python3 -c "import torch; d=torch.load('/tmp/sa/fit-4b.pt', map_location='cpu'); print(sorted(d), d['axes'].shape)"
['axes', 'directions', 'kind_source', 'method', 'provenance', 'ranks', 'schema', 'singular_values'] torch.Size([36, 1, 2560])
```

The documented fitter writes `axes` = **[36, 1, 2560]** — layer-keyed, no
`axes_by_target`. The documented editor accepted that file:

```
$ python -m jdewitt.cli edit --gguf /mnt/ssd/hermes/models/q3-4b-base-q8.gguf \
      --axes /tmp/sa/fit-4b.pt --scale 0.65 --edit-type f16 --apply --out /mnt/ssd/sa-4b.gguf
chosen imported-axis   tensors 72   bytes 1,353,646,080
floor_met true   min_cos 1.0003   realised along-axis factor 0.34999 … 0.350008
```

and the documented audit refused the same file:

```
$ python -m jdewitt.cli scale-audit --base /mnt/ssd/hermes/models/q3-4b-base-q8.gguf \
      --edited /mnt/ssd/sa-4b.gguf --axes /tmp/sa/fit-4b.pt
{"error": {"code": "INPUT_ERROR", "type": "ValueError",
           "message": "'axes' in /tmp/sa/fit-4b.pt is not keyed by tensor name",
           "command": "scale-audit"}}
rc=1
```

The shape it objected to is the tensor it found: `axes` is a `[36, 1, 2560]` torch tensor,
not a dict, so `load_axes` had nothing to map through `gguf_name`.

**No flag rescues it.** Every spelling of the field refuses: `--axes-key axes` gives the
message above, `--axes-key axes_by_target` says the field is absent, `--axes-key directions`
gives the same "not keyed by tensor name". So this is a code defect, not a documentation
one — and the refusal is the *good* outcome, which is why it survived: a typed refusal names
itself, while a silent empty audit would have read as a passing gate.

## 2. Which side was wrong, and why

The audit. The evidence is what each representation can carry:

* The layer-keyed table is **model-agnostic**: one direction per layer from the residual
  rows, broadcast to every writeback tensor of that layer at apply time. It carries no
  tensor names, so it stays valid for any artifact whose writeback set is discovered when
  the edit is made — which is how `edit --axes` consumes it (`_axes_edits` gives every
  discovered target of layer `L` the row `axes[L]`).
* The per-target dict is **richer where it exists**: one direction per (layer, kind), so a
  layer's attention and MLP tensors can be different directions. `rdo-pt fit` writes both,
  and the audit's field default has always preferred it.

Making the fitter emit per-tensor entries would have been the wrong repair: it would force
the fitting step to know the artifact's tensor names (it does not read an artifact at all),
break `spanfit build --axes`, and split one published format into two. Converting in the
audit loses nothing *for this measurement*, because the audit's question is per tensor "what
happened along the axis of my layer", and for a layer-keyed axis that row is the axis the
writer applied — verified below on the bytes rather than assumed.

So: one loader accepts both, and neither representation is duplicated. The join reuses the
audit's own subject set (`--names`, or the tensors whose stored bytes differ — factored into
one `changed_names` used by both audit modes), and maps each subject to the row of its own
layer. There is no third format: a tensor payload is returned as stored, a dict is returned
as before, and the report states which one it read.

## 3. The acceptance test, end to end

Documented fit → documented edit → documented audit, on the real 4.3 GB artifact
(4,280,403,488 B Q8_0, hidden 2560, 36 layers, 398 tensors), at `--scale 0.65`:

```
$ python -m jdewitt.cli scale-audit --base BASE.gguf --edited EDITED.gguf --axes fit-4b.pt
  ... 72 rows ...
{"tensors_audited": 72, "unmeasured": 0, "inverted": [], "ok": true}
```

| reading | value |
|---|---|
| tensors audited | **72** (36 layers × `attn_output` + `ffn_down`), every changed tensor |
| states | all `removal`; 0 unmeasured, 0 inverted |
| realised along-axis factor | min **0.349990**, median **0.350000**, max **0.350008** |
| keying reported | `{"keying": "layer", "rows_shape": [36, 2560], "layers_fitted": 36, "subjects": 72, "joined": 72, "no_row_for": []}` |

`0.350000` is `1 − 0.65`: the number the command asked for, measured on the bytes.

**Independent computation on the same bytes** (a separate script that does not call
`measure_axis`: it removes the axis from both projections, recovers the factor two ways, and
tests the writer's model `W' = W − s a(a·W)` directly):

| check | result |
|---|---|
| audited vs independent factor, per tensor | max difference **4.99e-07** |
| least-squares slope vs norm-ratio estimator | max difference **6.4e-08** |
| ‖W' − (W − s a(a·W))‖ / ‖W‖ (the writer's model on the bytes) | max **2.07e-04** |
| non-collinearity of the two along-axis projections | max **1.83e-07** |
| `delta_share_along_axis` | 0.999720 … 0.999972 |

The last two rows are the ones a substitute instrument cannot give you: the delta lies on
the declared axis and the shipped bytes are the projection the writer says it applied.

## 4. The substitute, as a witness rather than a measurement

The lane's fallback was `gguf-tensor-diff`: rel_rms min 0.013662 / median 0.016334 / max
0.019553 over 43 `attn_output` tensors, 664 of 707 tensors bit-identical. That is a
**different quantity** from the along-axis factor, and the two are related by

    rel_rms = |s| · sqrt(axis_share_of_base),      s = 1 − factor

so a rel_rms alone cannot say what factor an arm carries unless the axis share is known. On
this artifact the relation holds to the digit: `rel_rms / sqrt(share)` over the 72 tensors is
**0.650007 / 0.650055 / 0.650094** against `s = 0.65`, and the audit's own rel_rms spread is
0.012365 / 0.016049 / 0.038804.

Two consequences, stated plainly:

* the substitute's numbers are consistent with **a full-strength removal on a wide matrix**
  (`rel_rms ≈ sqrt(share) ≈ 1/√W`, and 0.0163 implies a width of a few thousand), which is
  what a 32B `attn_output` looks like. Nothing here contradicts it.
* their artifact is not on this box, so this is a **conversion check, not a re-measurement**:
  the substitute can be *checked* against the audit's quantity on the same bytes, and on
  mine the conversion is exact. If their `rel_rms` had been much larger than `sqrt(share)`,
  the edit would not have been a projection on that axis; it is not, and it is.

## 5. The same defect one layer down: 144 headers for 72 tensors

With the join fixed, the 72-tensor audit took **889.67 s** (14.8 min). `measure_axis`
constructed a `GGUFReader` per artifact *per tensor*, and `GGUFReader.__init__` parses the
whole KV section, tokenizer arrays included, in Python — ~6 s on this file. Hoisting the
pair to one per audit:

| | wall clock | factors |
|---|---|---|
| reader per tensor | **889.67 s** | 72 rows |
| one reader pair | **49.36 s** | identical set, identical keying, max factor difference **0.0** |

18× on a measurement whose data read is 1.4 GB. It is the same family as the apply-footprint
defect: not a wrong answer, a needless O(header) per subject.

## 6. Gates

On this branch, at the commit below, with every non-green row and its rc:

* `ruff check jdewitt scripts` — rc **0**, "All checks passed!"
* `python3 scripts/evidence_map.py --check` — rc **0**, findings 0, claims 31, 83 numbers
* `python3 scripts/digest_audit.py` — rc **0**, 19 pages verified, 0 failures
* `/mnt/ssd/b70-venv/bin/python scripts/gate_all.py --fast` — **13/14 green, 1 declared
  non-green, 0 regressions, exit 2**. The declared row is `assemble_packet_check` **rc 3**,
  "No packet may be assembled for a withdrawn arm" — the same row and rc as master. Seven
  core rows are not run by `--fast` (`study_flow`, `job_parser_diff`, `job_import_graph`,
  `behavioral_smoke`, `pytest_ratchet`, `readme_verbatim`, `release_repro_audit`), and an
  unrun gate is not a green gate.
* `scripts/pytest_ratchet.py` — rc **0**: 75 failed, 8 errors, 2907 passed, 2996 collected
  against a baseline of 75 / 8 / 2904 / 2993; the failures are unchanged at the ratchet's
  83, and the three extra passing tests come from the master commits this branch is rebased
  onto, not from this change.
* `tests/test_scale_band.py` — 12 passed (the per-target keying, the inverted-arm falsifier
  and the "unmapped key is an error" case are all in it).

`docs/ABLATION-SCALE.md` was stale against the evidence index at the base commit of this
branch (`4e7f907`): `evidence_map --check` reported one `generated-doc-stale` finding there
with a clean tree, before any edit of mine. Master has since re-rendered
`docs/RESULTS-INDEX.md`, so this branch is rebased onto `3cfcc94` and the row is green.

**Committed numbers and digests that move: none.** No registry YAML, no
`assets/layouts.json`, no test file, no fixture, no release record; the 32B and 4B arms and
their published digests are untouched. The only committed prose this adds is the two doc
sections above plus this file.

## 7. Left undone, and why

* **Rank-k layer blocks** (`fit --rank 2` → `[L, k, W]`) are refused by name rather than
  measured. A subspace removal's realised factor is still a slope, but `implied_scale` = 1 −
  factor/|a|² is only the applied scale for a rank-1 basis, and inventing the rank-k reading
  would be a plausible wrong number in the field a reader quotes. Named, not guessed.
* **The audit still decodes every changed tensor twice** (base and edited). It reads only the
  tensors it names, which is the right footprint; a tile-wise accumulate would halve the
  remaining 49 s and is not a correctness change, so it waits for a round that is about speed.
* **`edit --axes` was not touched.** It already consumed both forms; the defect was the
  reader, and moving the writer to a third keying would have been the bug family this file
  exists to avoid.
* **No new tests.** The evidence is the two commands that did not speak to each other now
  speaking, an independent computation agreeing to 5e-07, a model check on the shipped
  bytes, the three refusals (rank-k, no row, unknown key) and the repo's own gates.
