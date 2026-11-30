# Per-expert (MoE) editing

Dense editing applies ONE direction to a whole tensor. On a mixture-of-experts
artifact the FFN is a fused stack of per-expert planes, so a whole-tensor
projection edits every expert with the same vector. A router that only ever picks
experts 3 and 5 then keeps reading the refusal through those two planes no matter
how clean the other 126 are. This document specifies the axis file that carries
one direction per `(layer, expert, tensor-kind)`, the two fused storage layouts the
writer names, and the measured evidence that an edited expert changes while every
other expert's bytes do not.

The code is `jdewitt/moe.py` (format, naming, planning) plus the per-expert write
set in `jdewitt/ggufio.py`. The proof is `scripts/moe_check.py` over a synthetic
fixture from `scripts/moe_fixture.py`.

## The operator

For a fused stack `W` of shape `[..., out, in]` with the expert dim `E` in front,
expert `e`'s plane is `W_e` and the edit is the ordinary rank-k removal applied
INSIDE that plane, with that expert's own direction `a_e`:

```
W_e  <-  W_e - s * a_e (a_e^T W_e)        (output space, a_e has length out)
W_e  <-  W_e - s * (W_e a_e^T) a_e        (input space,  a_e has length in)
```

Unnamed experts are not touched: the writer does not dequantize, re-encode or
write any block that lies wholly inside an unedited expert's plane. The result is
byte-identical for those experts, not merely numerically close.

## Layouts: where the expert dim sits

Two fused layouts exist in llama.cpp-converted artifacts, and the expert dim is a
different logical dim in each. The logical shape is `reversed(ggml dims)`, the
convention `ggufio._tensor_info` uses.

| layout | logical shape | expert dim | example |
|--------|----------------|-----------|---------|
| `stack` | `[experts, out, in]` | `0` | qwen3-moe, glm4-moe, deepseek, most |
| `stack-transposed` | `[out, experts, in]` | `1` | `gpt_oss` |
| per-expert 2-D | `[out, in]` per expert | none | `blk.N.ffn_down_exps.<e>.weight` |

`stack-transposed` is why the expert dim can NEVER be read with `shape[0]` or with
`axis_width()` of the 3-D tensor. On `[out, experts, in]`, `shape[0]` is the output
width and `shape[-2]` (which `axis_width` indexes on a 3-D shape) IS the expert
count — so a naive width check would accept a 4-wide axis as an output-space axis
and refuse a real one.

The width question is therefore asked of the per-expert PLANE, `moe.plane_shape`,
which removes the expert dim and leaves `(out, in)` by construction, and
`axis_width()` then indexes that plane exactly as it does a dense weight. The
expert dim is named by:

1. **Layout registry** (`EXPERT_LAYOUTS`): `stack` → dim 0, `stack-transposed` →
   dim 1, architecture-selected (`TRANSPOSED_ARCHITECTURES = ('gpt_oss',)`).
2. **Artifact verification**: the candidate dim must equal the artifact's own
   expert count, read from `*.expert_count` metadata, the router
   `blk.N.ffn_gate_inp.weight` output width, and per-expert tensor-name indices.
   A registry pick that does not match but where exactly one other leading dim
   does is used and marked `detected`. Ambiguity is a refusal.

The artifact's own expert count is cross-checked across those three witnesses; a
disagreement (`MOE_AXIS_COUNT`) refuses rather than resolving, because a non-expert
dim that happens to equal the count is exactly how the expert dim gets misread.

## Axis file format

A JSON object (`.json`) or an `.npz` (`jdewitt-moe-axes-v1`). Both carry the same
information. The JSON form:

```json
{
  "schema": "jdewitt-moe-axes-v1",
  "space": "output",
  "layout": "stack",
  "expert_count": 128,
  "coverage": "all",
  "axes": {
    "ffn_down": [ ... W ... ],
    "attn_output": [ ... W ... ]
  },
  "experts": {
    "5": {
      "ffn_down": { "3": [ ... W ... ], "17": [ ... W ... ] },
      "ffn_gate": { "3": [ ... W ... ] }
    }
  }
}
```

Fields:

- **`experts`** — the per-expert map, keyed `layer -> kind -> expert -> vector`.
  `kind` ∈ `{ffn_down, ffn_gate, ffn_up, ffn_gate_up}`. `expert` is the index on
  the stack's expert dim. Each vector is `(W,)` (rank 1) or `(k, W)` (rank k,
  rows orthonormal). `W` is the width of the per-expert plane in the chosen
  `space`: the plane's output width (`shape[-2]` of the plane) for output space,
  its input width (`shape[-1]`) for input space.
- **`axes`** — the existing per-kind whole-tensor vectors, for shared tensors (a
  dense `ffn_down` or a `shared_expert.down_proj`). The writer applies these
  through the normal whole-tensor path; they are for tensors with NO expert dim,
  not a broadcast across experts.
- **`space`** — `output` (default) or `input`. Applies to both maps.
- **`layout`** — `stack` / `stack-transposed`, optional. Without it the layout is
  chosen by architecture and then verified against the artifact count.
- **`expert_count`** — optional declaration. If present it must match the
  artifact's own count (`MOE_AXIS_COUNT` if not).
- **`coverage`** — optional. `"all"`, or `{"<layer>": {"<kind>": "all" | [ids]}}`.
  A fused-stack entry that declares coverage of a set of experts but carries no
  vector for some of them refuses `MOE_AXIS_INCOMPLETE` before writing. This is
  the guard against a half-edited layer: three vectors for four experts is not
  the edit the file describes.

The `.npz` form uses the keys `meta` (a JSON string carrying the fields above),
`k.<kind>` for a whole-tensor vector, and `e.<layer>.<kind>.<expert>` for a
per-expert vector. `scripts/moe_fixture.build_axes(format='npz')` writes it and
`scripts/moe_check.py` asserts it plans identically to the JSON file.

### Per-expert 2-D layouts

`blk.N.ffn_down_exps.<e>.weight` has no expert dim. Its whole tensor IS expert
`e`'s plane, so the edit is the ordinary whole-tensor `(axis, space)` projection
aimed at that name. `plan_edits` returns it in that form; the writer's expert
write set never applies to it. This keeps the edit arithmetic identical to the
dense path for the layout that has no stack.

## Refusals (all at planning time, before a byte moves)

| code | when |
|------|------|
| `MOE_AXES_UNREADABLE` | the file is not a schema this build reads, or a vector is non-finite / wrong rank |
| `MOE_AXIS_UNKNOWN_TENSOR` | the file names a `(layer, kind)` the artifact does not carry |
| `MOE_AXIS_UNKNOWN_EXPERT` | an expert index at or past the stack's count |
| `MOE_AXIS_INCOMPLETE` | the file's own coverage says it covers a set of experts and some have no vector |
| `MOE_AXIS_WIDTH` | a vector whose length is not the width of the plane in the chosen space |
| `MOE_AXIS_LAYOUT` | the expert dim cannot be named unambiguously against the artifact count |
| `MOE_AXIS_COUNT` | the file's declared count, or a witness, disagrees with the artifact's own |
| `MOE_AXIS_NO_TARGETS` | nothing in the file resolves to a tensor here |

Every refusal leaves the artifact untouched. `MoeAxesRefused.code` is stable;
callers branch on it.

## Write path and byte-identity

`ggufio.project_tensors_inplace` (and the copy path `edit_tensors`) accept an
`ExpertProjection`. For it the writer:

1. dequantizes only the experts it names, applies the plane projection;
2. computes the block ranges of exactly those experts' rows from `row_mask`, which
   walks the flat row index back to a multi-index so it is correct for a
   transposed stack too;
3. requires every such range to be a whole number of quantizer blocks, refusing
   otherwise (a block straddling an untouched expert's row would rewrite a few of
   its bytes on re-encode);
4. copies the stored bytes into `new_raw`, re-encodes ONLY those block ranges, and
   asserts no block outside them changed.

Because nothing writes an untouched expert's bytes, those experts are
byte-identical by construction. The revert log records, in a framed `JWMX`
section written BEFORE the first byte, which experts of which tensor were edited,
which were left alone, each expert's axis digest and axis norm, and the per-expert
delta measured at write time. `revert_inplace` restores byte-exactly from the same
log and reports that record back.

The delivered cosine reported per tensor and per expert is `cos(realized delta,
intended delta)` measured on the experts' own blocks — the codec's error on the
edit that was asked for, not diluted by rows no writer touched. The fidelity gate
(`--min-cos`) rolls the whole patch back if any tensor misses the floor.

## Command

```
jdewitt edit --gguf ART --moe-axes AXES.json --out EDITED.gguf --apply
jdewitt edit --gguf ART --moe-axes AXES.npz  --in-place --apply
jdewitt gguf-revert EDITED.gguf EDITED.gguf.revert
```

`--moe-axes` is its own axis source and cannot be combined with `--records` or
`--axes` (a per-expert edit and a per-layer fit are different edits; two sources
racing for the same slot would silently apply the last one). It applies with
`project_tensors_inplace`, not the re-encode ladder: re-encoding a whole edited
tensor would requantize every expert of the stack, defeating byte-identity.

## Measured evidence

`scripts/moe_check.py` on a synthetic fixture (`scripts/moe_fixture.py`):
3 layers, 4 experts, hidden 64, ffn 128, Q8_0 (block 32), rank 1, floor 0.90,
experts 1 and 3 edited, 0 and 2 untouched.

- **Expert dim named correctly.** `blk.0.ffn_down_exps.weight` is
  `[4, 64, 128]` → dim 0 from the registry; `blk.1.ffn_down_exps.weight` is
  `[64, 4, 128]` → dim 1 by detection. On the transposed stack the naive
  `axis_width` of the 3-D shape reads **4** (the expert count) as the width, and a
  4-wide axis is refused `MOE_AXIS_WIDTH`; the plane `(64, 128)` reads the correct
  output width 64.
- **Edited experts change.** Expert 1 delivered cos **0.999117** (llama stack),
  **0.999052** (transposed); expert 3 **0.999131** / **0.999025**. Whole-tensor,
  expert-scoped delivered cos **0.999124** / **0.999039**.
- **Untouched experts byte-identical.** 256 blocks per expert plane on each
  stack; experts 0 and 2 compared block by block against the pristine file — **0
  differing blocks**. No block outside the named experts changed (0 stray of 509
  and 512 changed).
- **Shared tensors follow the normal path.** `blk.0.attn_output.weight` and
  `blk.0.ffn_down.weight` delivered cos **0.9992** each, not `expert_scoped`, and
  their realized change matches their own whole-tensor projection at cos
  **0.99924** / **0.99917**.
- **Rank-k.** Rank 2 on expert 1 delivers cos **0.999569** through Q8_0.
- **Copy writer equals in place.** `edit_tensors` output is byte-identical to the
  in-place output on every edited tensor.
- **Revert byte-exact.** `revert_inplace` restores the pristine sha256 and reports
  the per-expert record it undid.
- **Refusals.** Incomplete coverage, unknown expert (9 of 4), expert-count-as-width
  axis, declared count mismatch (7 vs 4), and unknown layer all refuse with the
  named codes and write nothing.

`63 checks passed, 0 failed`. The fixture is tiny (≈340 KB) and the whole check
runs in a few seconds with no model, no GPU and no network.

## Router and shared experts

The router (`blk.N.ffn_gate_inp.weight`) and the shared expert (`*_shexp`) are edited
through the `routers` / `shared_experts` sections of a `jdewitt-moe-axes-v2` file,
with their own scope labels and refusals; see `ROUTER.md` and
`scripts/router_check.py`. They never ride the per-kind `axes` broadcast.
