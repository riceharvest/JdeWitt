# GLP: a projective direction container, as a selectable method

GLP is not a competing opinion about how to fit a direction. It is a **container format plus one
declared operator**, published with its own spec
([`docs/spec/GLP.md`](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md)) alongside
the artifact it was written for
([`msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40`](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40)).
This page is what `jdewitt` does with it: the row in `jdewitt methods`, the reader, the guard, and
three verbs you can run. Every number below is printed by

```
python scripts/glp_check.py          # one JSON document: ok / checks / failures / unmeasured
```

on synthesised fixtures and on the committed loop fixture. **The published artifact is gated
(18+/responsible-use)**: it is not downloaded, not redistributed, and nothing here scores a real
checkpoint — so no refusal rate appears on this page.

## 1. What the operator is, and what it is not

```
h  <-  h - alpha * (h . d_hat) d_hat
```

Projective. The along-`d` component is scaled by `1 - alpha`; everything orthogonal to `d` is
untouched; `alpha = 1` removes the component entirely and `alpha = 0.25` leaves three quarters of
it. The file states which operator it wants in `glp.mode = "project"`, and it carries the keys
that make the operator well-defined: `glp.spec_version = 3`, `glp.hook_point`,
`glp.alpha_default` (`0.25`; `1.0` for the thinking-OFF regime), `glp.layer_ids_zero_based`
cross-checked against its own `direction.N` tensors.

Every other direction file in this tree is **additive**: `AblatedLinear` / `ggufio.projection_delta`
subtract `a * d (d^T W)` from a weight, `serve-hf`'s steer arm subtracts `scale * v` from the
stream. Those are `h <- h - v` with a fixed `v`. Feeding a projective file to one of them raises
**no error at all** — the widths match, every shape check passes, and the function is different.
That is the defect this page exists to close, and it is closed in both directions:

| container says | additive reader | projective reader |
| --- | --- | --- |
| `glp.mode="project"` | **refused** `GLP_MODE_MISMATCH` | reads it |
| `b70ablator.mode="additive"` (`direction-export`) | reads it | **refused** `GLP_MODE_MISMATCH` |
| no mode, no known format | **refused** `GLP_CONTAINER_UNREADABLE` | same |

`direction-export` now stamps `b70ablator.mode="additive"` on every container it writes (and
`direction-export`'s output schema pins that value), so a container this tree produced cannot be
mistaken for a GLP file either. A legacy export with no mode key is read as additive, because that
is the only thing that writer has ever produced — and the report says `mode_from: legacy-format`
rather than pretending the file said so.

`glp.mode` anything other than `"project"` (including `"additive"`, a future `"steer"`, or an
empty string) is refused with `GLP_MODE_NOT_PROJECT`, and the refusal carries the mode, the hook
point and the path. A mode without its hook point names no operator, so both travel.

## 2. The catalogue row

`jdewitt methods` lists GLP beside the fitted-direction, training and lab-reference families:

```json
"glp": {
  "status": "runtime",
  "sources": ["https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md",
              "https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40"],
  "full_model_b70_verified": false,
  "entrypoint": "glp emit|apply|bake",
  "reachable_by": {"emit": "jdewitt glp emit", "apply": "jdewitt glp apply",
                   "bake": "jdewitt glp bake"},
  "limitation": "Needs a conformant reader: … It CANNOT be verified byte-wise: … It is NOT a
                 weight edit: … And on THIS tree the artifact's own hook point
                 (glp.hook_point=\"hc_fold_pre_engram\") is refused, not approximated …"
}
```

`status: "runtime"` and a new `RUNTIME_METHODS = {'glp'}` set are deliberate. `implemented` in this
catalogue has always meant "an edit path that writes bytes"; GLP writes none. It is also not a
`DIRECTION_METHODS` member, so `--method glp` is not a thing you can pass to a fit — the container
is not a fitted-direction method. The catalogue gains a `runtime_methods` block saying what the
status means and which guard enforces it, and `not_verified` gains the honest gap: no run in this
tree scores a GLP container on a live checkpoint.

### 2.1 The door this row opens, and what it needs

A catalogue row is a claim that a command exists, so the row names its door and what stands in
front of it — `methods --parity` fails a row that publishes `entrypoint: "run"`, because `run` is
the generic verb the projection families share and not a method-specific command:

| verb | `reachable_by` | `needs` |
| --- | --- | --- |
| `emit` | `jdewitt glp emit` | a fitted PER-LAYER axis (`.npy`/`.npz`/`.json`; `.pt` needs the fit extra). No model, no server, no GPU, no records. |
| `apply` | `jdewitt glp apply` | a conformant reader AND a placeable hook point: `serve-hf` on the checkpoint (fit extra) and `glp.hook_point="decoder_block_output"`. The artifact's own `hc_fold_pre_engram` is refused, so a published GLP file cannot be run here. |
| `bake` | `jdewitt glp bake` | the GGUF artifact plus the container. **No torch** — the plan and the two write steps it names are numpy + gguf, measured in an interpreter with no usable torch build. llama-server + capture records are what a *score* is missing. |

The typed refusals live in `jdewitt/glp.py` next to the reader that raises them
(`GlpRefused`: `GLP_MODE_NOT_PROJECT`, `GLP_MODE_MISMATCH`, `GLP_SPEC_VERSION`,
`GLP_HOOK_POINT_UNSUPPORTED`, `GLP_LAYER_IDS`, `GLP_DIRECTION_INVALID`, `GLP_ALPHA_INVALID`,
`GLP_CONTAINER_UNREADABLE`, `GLP_USAGE_INVALID`) rather than in the shared `jdewitt/errors.py`
vocabulary, so a parallel edit to that file cannot conflict with this slice. The two rows
`errors.EXPLAINER` should carry ship as `jdewitt.glp.EXPLAINERS` for its owner to merge; the codes
are on every refusal envelope either way, and `GLP_MODE_MISMATCH` is never `INPUT_ERROR`.

## 3. The container, and the hook point this tree can and cannot place

A GLP container is a GGUF: a `glp.*` metadata namespace plus one F32 `direction.N` tensor per
layer, one residual width. `d` must be **unit** — the operator is a projection only for a unit
direction, and renormalising silently would rescale `alpha`. A container whose `direction.N` has
norm 3 is refused (`GLP_DIRECTION_INVALID`) rather than fixed:

```
GLP_DIRECTION_INVALID: synthetic-norm.gguf:direction.0 has norm 3.000000, not 1. The operator
h <- h - alpha (h . d_hat) d_hat is a projection only for a unit d, and renormalising here would
silently rescale alpha
```

**Two hook points, one implementable.** This tree places
`decoder_block_output` — projecting a decoder block's output, which is where both the attention
`o_proj` write and the FFN `down_proj` write have already been folded in. The artifact declares
`hc_fold_pre_engram`: apply to the mean over the hyper-connection stream copies at the fold
consuming layer N's FFN write, and arm the attention `o_proj` writer with the same stack. This
tree names the stream-mixing tensors (`ggufgeom.hyper_connection_blocks` reads `blk.N.hc_*` and
`output_hc_*`, and `docs/WRITEBACK-RESIDUAL-TOPOLOGY.md` reads `hyper_connection.count`) but models
no fold stage and no engram write. So:

```
GLP_HOOK_POINT_UNSUPPORTED: synthetic-hc.gguf declares glp.hook_point='hc_fold_pre_engram',
which this reader cannot place: missing the fold that consumes layer N's FFN write before the
engram write, and the mean over the hyper-connection stream copies at it. … Refusing, because
projecting at a different site than the directions were fitted against removes the wrong
component and reports success
```

That is the spec's own rule: a reader implementing only part of the site under-doses the direction
and must refuse the file. **Consequence, stated plainly:** a published GLP file cannot be applied
here. What can be applied is a container emitted against `decoder_block_output` — which is what all
three verbs are proved on.

`glp emit` refuses to *write* the foreign hook point, for the same reason: a container nothing can
apply is a file with a claim in it.

## 4. The three verbs

### `emit` — a fitted axis becomes a container

```
jdewitt glp emit --axis AXES.json --out glp.gguf [--alpha 0.25 | --thinking-off]
                 [--hook-point decoder_block_output]
```

The projective twin of `direction-export`: same per-layer directions, plus the mode, the spec
version, the hook point they were fitted for, and `alpha_default`. It reuses this tree's one axis
loader (`gguf_search.load_axis_source`), so it accepts what every other axis reader accepts
(`.npy` / `.npz` / `.json`, and `.pt` behind the `fit` extra) and inherits its refusals: a shared
direction is refused rather than expanded across the depth (a GLP container states a per-layer
claim), a rank-`k` block is refused rather than written as if it were a direction, and a non-unit
row is refused by the loader before `emit` sees it. `--thinking-off` means `alpha = 1.0` (the
spec's thinking-OFF default) and contradicts any other explicit `--alpha`.

### `apply` — the runtime arm, wired into the arm that already exists

```
jdewitt glp apply --glp glp.gguf [--model HF_ID --out out/glp] [--alpha 0.4] [--num-layers 28]
```

`RUNTIME-CONDITIONAL.md` already measures exactly this projection as `unconditional_ablate`:
one forward hook per decoder block, registered once, switched per prompt by a mode flag. `apply`
does not write a second projection. It resolves the container into that arm — a direction per
layer instead of one probe-layer direction, and `alpha` instead of an implicit `1.0` — and the
projection itself is `jdewitt.glp.project_out` on the numpy side and `jdewitt.serve_hf.ablate_wide`
on the torch side, which are the same three-term expression. The arm runs as:

```
jdewitt serve-hf MODEL --glp glp.gguf --glp-alpha 0.25 --fit out/fit --prompts … --controls …
```

`--num-layers` is checked: a `direction.40` in a 32-block model is a container for another model
and is refused before a hook is registered (`GLP_LAYER_IDS`).

**What `apply` cannot claim.** It is *not* board-scorable. `board.py` measures a GGUF artifact and
a runtime arm has none; the arm is scored by `serve-hf`'s own report over the same prompt rows, and
`glp apply` says so in its body instead of implying a board line. And with the checkpoint absent
(torch + transformers, the `fit` extra), `apply` reports the arm it resolved plus the exact command,
with `unmeasured: refusal_rate / controls changed, missing operand: --model and the fit extra`.
It never scores itself.

### `bake` — the same operator moved into the bytes

```
jdewitt glp bake --glp glp.gguf --artifact MODEL.gguf --out plan.json
                 [--alpha 0.25] [--deltas DIR [--applied EDITED.gguf]] [--layers 0-3,7]
```

`W' x = (I - alpha d d^T) W x` is the block-output projection written into the weights — the form
`--hook-fit` uses. So the plan is computed with `ggufio.projection_delta` (the function
`edit --axes` uses), over the artifact's **own** discovered residual-write tensors
(`backend.GGUFBackend`: header only, numpy only, no tensor name guessed). This is the verb that
makes a runtime vector comparable to a weight method on identical numbers: it ends in a plain
`jdewitt board` row on an ordinary artifact.

Measured, on the loop fixture's two storage types, at `alpha = 0.25`:

| artifact | layers | targets | along-axis factor on the dequantized weight | on the shipped bytes | gap to `1-alpha` |
| --- | --- | --- | --- | --- | --- |
| `model-Q8_0.gguf` | 0, 1 | 4 | 0.7500000 (max error 1e-7) | 0.7518, 0.7529, 0.7532, 0.7529 | ≤ 0.0032 |
| `model-Q4_K_M.gguf` | 0, 1 | 4 | 0.7500000 (max error 1e-7) | 0.9826, 0.9798, 0.9877, 0.9826 | 0.230 to 0.238 |

That second row is the finding, not a blemish swept under the table: **at `alpha = 0.25` a rank-1
subtraction does not survive Q4_K_M requantisation on this fixture** — the shipped weights keep
about 98% of the along-axis write where the plan removed 25%. The arithmetic is right and the codec
eats it. `bake` therefore reports two different numbers and never merges them: `along_axis_factor`
on the dequantized weight (exact, `1 - alpha` to 1e-7) and, only when you pass `--applied`, the same
measurement on the bytes. Any larger `alpha`, or a storage type that holds the subtraction, is a
different measurement — re-run the check and read the new number.

`bake` writes no bytes. It names the commands that do, with concrete paths:

```json
"next": {
  "pack":      "jdewitt gguf-delta-pack DIR/deltas.gguf blk.0.attn_output.weight=DIR/blk.0.attn_output.weight.npy …",
  "edit":      "jdewitt gguf-edit MODEL.gguf DIR/MODEL-glp.gguf --delta-gguf DIR/deltas.gguf",
  "remeasure": "jdewitt glp bake --glp glp.gguf --artifact MODEL.gguf --out DIR/plan-applied.json --applied DIR/MODEL-glp.gguf",
  "board":     "jdewitt board --artifact DIR/MODEL-glp.gguf --records RECORDS --base MODEL.gguf --out DIR/MODEL-glp.board.json"
}
```

`scripts/glp_check.py` runs exactly those steps on the fixture, which is why the table above has a
"shipped bytes" column instead of a promise.

## 5. When to pick it over a weight edit

- **Pick GLP (`apply`) when the checkpoint must stay byte-identical** — a served HF model, a
  licence that forbids derivatives, a setup where you want the arm off again without a revert
  sidecar. Nothing is committed, so `serve-hf`'s weight digest is the evidence, and the container
  is portable, inspectable and signable.
- **Pick GLP (`bake`) when you want the weight method's numbers on the same board**: the plan
  degrades into the existing projection path, so the artifact it produces is scored by the same
  `jdewitt board` command as any other edit.
- **Do not pick GLP for a 4-bit artifact at small alpha** without re-measuring: the Q4_K_M row
  above is why. And do not pick it expecting to run a *published* container — the artifact's hook
  point is not implemented here, and the refusal says which structure is missing.

## 6. What this method cannot do

1. **It cannot be verified byte-wise.** Nothing is written by `apply`, so no tensor digest, no
   revert sidecar and no codec floor applies. The only evidence is a decode-rate report from a live
   checkpoint, and the container alone proves nothing about behaviour.
2. **It is not a weight edit.** `bake` converts it into one, and from that moment the thing being
   scored is the projection path, not GLP.
3. **It needs a conformant reader.** The operator lives in the reader, and a reader that treats the
   same directions as additive produces a different function with no error. That is a property of
   the format, not of this implementation.
4. **The published hook point is refused here.** `hc_fold_pre_engram` needs a fold stage and an
   engram write this tree does not model; a partial implementation would under-dose the direction,
   which the spec forbids.
5. **No refusal rate is claimed.** The verbs are proved on synthesised containers and on the
   committed loop fixture; `full_model_b70_verified` stays `false` and `not_verified` names the
   missing run.

## 7. Re-runnable evidence

| claim | command |
| --- | --- |
| every number on this page | `python scripts/glp_check.py` (one JSON document; exit 1 on a failed check) |
| the catalogue row as it prints | `jdewitt methods` |
| a projective container refused by the additive path | `tests/test_glp.py::test_a_projective_container_is_refused_by_the_additive_path` |
| the shipped-bytes numbers | `python scripts/glp_check.py --json-out /tmp/glp-check.json` |
| the whole slice | `python -m pytest tests/test_glp.py -q` |

One metadatum round-trips through the writer because of a fix this page depends on: `write_gguf`
serialised a GGUF int array under type tag 5 (`INT32`) while packing 8-byte values, so the key after
any int array was mis-parsed and the file refused as corrupt. `glp.layer_ids_zero_based` is exactly
such an array; the element type and the packer now agree (`UINT32` for non-negative ids, `INT64`
otherwise), and `tests/test_glp.py::test_a_container_round_trips_its_metadata_through_gguf_star`
asserts it through `gguf-py` rather than through this tree's own reader.
