# RECIPES — declarative layouts, editable plans, composable recipes

Two things change here, and one thing deliberately does not.

The **62 registered layouts** move out of `jdewitt/architectures.py` into small
YAML files under `registry/layouts/`. The resolved table is byte-identical to the
table that was in code (`scripts/recipe_check.py`, `tests/test_layout_registry.py`).

A **plan** becomes a reviewable file. You can write it, read it, diff it in a PR,
validate it against the registry, see the exact tensors it would touch, and stack
two of them into one edit — with the collisions and budget crossings refused
before a byte is written.

What does not change: a plan is an *intention*, never a fitted axis. It names the
strength you are asking for. It does not claim removal, and `plan show` says so in
its own `note`. Fitting the axis is still `jdewitt.methods`; applying it is still
`gguf-edit` / `plan-apply` / `bank-apply`.

---

## 1. The registry

```
registry/layouts/
  _defaults.yaml     the shared four-group pattern table + GGUF suffix table
  llama.yaml         6 layouts, no deltas
  qwen.yaml          15 layouts, no deltas
  gemma.yaml         8 layouts, no deltas
  deepseek.yaml      4 layouts, no deltas
  glm.yaml           5 layouts, no deltas
  lfm2.yaml          3 layouts, no deltas
  muse-glimmer.yaml  2 layouts, no deltas
  misc.yaml          13 single-model families
  muse-spark.yaml    2 layouts, expert bottleneck (post_expert_proj)
  nemotron.yaml      2 layouts, latent expert bottleneck
  gpt-oss.yaml       1 layout, transposed fused experts
  spark.yaml         1 layout, fused q/k/v read side
```

Each file is a family header plus a `layouts:` map of `name -> delta`. A delta may
restate any of `layers, attn, mlp, attn_in, mlp_in, fused_transposed,
mlp_bottleneck_output, mlp_bottleneck_targets, width_source, expert_dim, notes`.
Anything else is a refusal: a key the loader does not understand is never dropped
silently.

```yaml
schema: jdewitt-layout-registry-v1
family: gpt-oss
layouts:
  gpt_oss:
    fused_transposed: true     # experts stored [experts, in, out]
    expert_dim: -1             # so the residual-write width is the LAST axis
```

`_defaults.yaml` also carries the **GGUF side** of the same knowledge — the
llama.cpp tensor suffixes that are residual writes (`attn_output`, `ssm_out`,
`ffn_down`, …) and the read-side suffixes (`attn_q`, `ffn_gate`, …). Discovery
(`jdewitt.ggufgeom.WRITEBACK_TENSOR`) is built from that table, so the layer that
*names* tensors and the layer that *finds* them cannot drift apart.

### Where the table comes from at run time

1. `--layouts DIR` (explicit) or `$JDEWITT_LAYOUTS`
2. `<checkout>/registry/layouts`
3. `jdewitt/assets/layouts.json` — a generated snapshot, so a wheel installs
   without the `registry/` directory. `scripts/export_layouts.py --check` fails
   when it is stale.

### Why bother

- **Reviewable.** A layout change is a two-line diff in one family file, with the
  reason next to it, instead of a five-way edit in a dict plus three `for` loops.
- **Checkable.** `_check_read_write_disjoint` refuses a pattern listed on both the
  write and the read side; a transposed expert flag that contradicts `expert_dim`
  is refused; a duplicate name across two families is refused.
- **Same edit.** `tests/test_layout_registry.py` pins count (62), names and order,
  every pattern list, and a digest of the canonical table against
  `tests/fixtures/legacy-layouts.json`, which was frozen from the code before the
  move.

---

## 2. Plans

A plan is YAML. It carries no tensors, no directions and no model bytes.

```yaml
schema: jdewitt-plan-v1
name: qwen3-4b-attn-heavy
architecture: qwen3              # a registered layout, or what the --gguf declares
target: writeback                # writeback | full
method: directional              # any implemented projection method
rank: 1
row_normalization: none          # none | pre | full
strength: 1.5                    # base scale, 0 .. MAX_STRENGTH (6)
per_kind:                        # weight per edited kind
  attn: 1.0
  mlp: 0.5
layers:
  first: 0
  last: -1                       # -1 = the last layer of the artifact it resolves on
taper:                           # optional layer-relative shape
  center: 0.6
  width: 1.0
  floor: 0.4
per_layer:                       # optional absolute override, replaces the base
  12: 2.0
  13:
    attn: 2.2
    mlp: 1.1
budget:                          # optional; a stack refuses when a measurement crosses it
  kl: 0.02
  ppl: 12.5
notes: attn carries the pressure; mlp is along for retention.
```

Effective strength for one tensor:

```
strength_for(layer, kind) = override(layer, kind) or (strength * taper(layer)) * per_kind[kind]
```

`taper(layer) = 1 - |layer/span - center| / width * (1 - floor)` inside the window
and `0` outside it — the same formula the editor's searched shape uses, so a plan
reads the way a run behaves. `span = max(layer_count - 1, 1)`.

### Commands

```
jdewitt plan write --architecture qwen3 --strength 1.5 --per-kind attn=1.0,mlp=0.5 \
                   --first 0 --last -1 --out plan.yaml [--gguf ART]
jdewitt plan check plan.yaml [--gguf ART] [--json out.json]   # exit 1 when invalid
jdewitt plan show  plan.yaml [--gguf ART] [--json out.json]   # per-layer rows + footprint
jdewitt plan stack --plan a.yaml --plan b.yaml [--gguf ART] [--kl 0.03] [--ppl 12.4] \
                   [--out composed.yaml] [--json out.json]
```

`write` refuses an existing `--out`. `check` exits 1 on an invalid plan and lists
**every** problem, not just the first. `show` prints one row per layer with the
per-kind strength, a per-kind summary, and the footprint with tensor names, shapes
and parameter counts (`resolved: artifact`) or the pattern names (`resolved:
pattern`, shapes `null`).

A **pattern** footprint expands every candidate suffix the layout names for each
kind, so its `footprint_count` is an *upper bound* — a real llama checkpoint has
`o_proj` + `down_proj`, not also `attn_out`/`ssm_out`/`w2`. `footprint_note` says
so. Pass `--gguf` to get the artifact's actual tensor count, shapes and sizes.

Example `show` on the loop fixture:

```json
{"form": "show", "resolved": "artifact", "layer_count": 2, "footprint_count": 4,
 "footprint_parameters": 393216,
 "rows": [{"layer": 0, "kinds": {"attn": 1.5, "mlp": 0.75}},
          {"layer": 1, "kinds": {"attn": 1.5, "mlp": 0.75}}],
 "footprint": [{"layer": 0, "kind": "attn", "side": "output",
                "tensor": "blk.0.attn_output.weight", "strength": 1.5,
                "shape": [256, 256], "parameters": 65536}, ...]}
```

### Validation rules (`plan check`)

| rule | refusal |
| --- | --- |
| `schema` must be `jdewitt-plan-v1` | BAD_FIELD |
| architecture registered, or declared by `--gguf` | NOT_REGISTERED |
| `target` in `writeback, full`; `per_kind` keys inside it | BAD_FIELD |
| `method` implemented **and** a plain per-layer projection (not `ara`) | BAD_FIELD |
| `rank` integer >= 1; `row_normalization` in `none, pre, full` | BAD_FIELD |
| `strength`, weights, taper, per-layer values finite and in range | BAD_FIELD |
| `layers.first/last` inside the artifact's own layer count | LAYERS_UNRESOLVED |
| the layout actually declares every group the target edits | BAD_FIELD |

A layer the artifact does not carry for a requested kind is a **refusal**, not a
silent skip: `resolve_footprint` names the layer and the kind.

---

## 3. Composition

`plan stack` composes two or more plans onto **one** edit.

- **Overlap sums.** A tensor touched by two plans gets the sum of its per-tensor
  strengths, which is what "more pressure on those layers" means for a single
  fitted axis. `overlaps` reports how many tensors were shared, and every
  footprint row carries `from: [plan names]`.
- **Operators cannot disagree.** `target`, `method`, `rank` and
  `row_normalization` must match across the stack — one axis cannot be two
  operators. A mismatch is `NOT_COMPOSABLE` and lists the first shared tensor.
  Two architectures are `ARCHITECTURE_MISMATCH`; there is no common namespace.
- **Strength bound.** If the summed strength on any tensor exceeds
  `MAX_STRENGTH` (6), the stack is `STRENGTH_EXCEEDED` and names the worst tensor.
- **Budget.** A plan may declare `budget.kl` / `budget.ppl`. The stack takes the
  *tightest* declared value across its inputs and checks only a **supplied**
  measurement (`--kl`, `--ppl`). A supplied value past the budget is
  `BUDGET_EXCEEDED`. The budget state is:
  - `within` — every declared axis was measured and is inside;
  - `unverified` — some declared axis was measured, some was not;
  - `unmeasured` — nothing was supplied; the stack carries a limit it cannot
    attest and says so. It never reports `within` on a number it did not see.

`--out` writes the composed plan back as YAML with `per_layer` carrying the summed
strength per layer (a per-kind mapping) and `per_kind: 1.0`, so `plan show` on the
composed file reproduces the stack exactly. `stack_out` in the check script proves
that round-trip.

Stacking is the answer to the case the tool could not express before: *anti-overrefusal
at strength 1.5 on attn plus anti-sycophancy at 0.75 on mlp, both over layers 8-24*,
reviewed as two files and shown as one footprint.

---

## 4. Proving it

```
python scripts/recipe_check.py            # 15 checks, one JSON, exit 0 iff all pass
python scripts/export_layouts.py --check  # packaged snapshot matches the YAML registry
ruff check jdewitt scripts tests
python -m pytest tests/test_layout_registry.py tests/test_recipes.py
```

`scripts/recipe_check.py` covers, against the loop fixture's real GGUF header:

```
registry_fidelity  the 62 layouts and the canonical digest equal the frozen legacy table
registered_names   every name still resolves a spec
snapshot           assets/layouts.json equals the YAML registry
gguf_table         the write-back suffix table is the discovery regex; read/write disjoint
discovery          the fixture resolves to its own tensors from its header alone
plan_round_trip    write -> load -> equal, and no model bytes in the plan
plan_footprint     real tensor names, per-kind weights applied, parameter count
plan_taper         taper formula and per-layer override reproduce exactly
plan_check         valid plan valid; broken plan lists every problem
stack_sum          overlapping tensors sum (1.5+1.0=2.5, .75+1.0=1.75)
stack_conflict     rank disagreement NOT_COMPOSABLE, two architectures ARCHITECTURE_MISMATCH
stack_budget       supplied KL past budget refused; no measurement -> unmeasured
stack_out          the composed YAML reproduces the stack when shown again
cli_surface        four forms in the live parser, help model-free, listed in `commands`
schemas            `plan` is schema-enforced and its reports match plan.command.json
```

The unit matrix (`tests/test_recipes.py`, `tests/test_layout_registry.py`) adds the
loader refusals (unknown key, read/write overlap, contradictory expert axis,
duplicate name, missing defaults, wrong schema), the plan field refusals, the
symbolic-last-layer behaviour, and JSON-serialisability of every report.

## 5. Limits

- A plan is the **requested** edit. It is not removal, not a KL, not a ppl. Only a
  board run on the edited artifact measures those; the budget check trusts the
  number *you* supply.
- `pattern` footprints are the registry's prediction, not an artifact read. They
  are labelled as such and carry no shapes.
- `ara` is excluded from plans: it learns per-module factors and cannot be
  expressed as a per-layer strength. It stays a bundled plan.
- `stack` composes plans that share one operator. Two different methods on one
  axis is two runs, not one plan.

---

## 6. The recipe layer (`jdewitt recipe`)

A **plan** names an architecture and a shape. A **recipe** names *bytes*: the
artifact it belongs to (`id`, `revision`, `sha256`), the axis file that supplies
the directions, the `(kind, layer band, strength)` rules, the `rank`/`beta`/
`scale`/`codec`, and the board numbers the run measured. It is the file you send
someone so they can reproduce one edit without your checkout.

```
jdewitt recipe export plan.json --out recipe.yaml
jdewitt recipe apply BASE.gguf recipe.yaml --out edited.gguf
jdewitt recipe stack a.yaml b.yaml --out c.yaml
```

```yaml
schema: jdewitt-recipe-v1
base:
  id: Qwen/Qwen3-4B-Instruct-2507
  revision: 2507
  sha256: e32bf226...a73b
axis:
  path: axis.npz            # relative to the recipe file
  sha256: null
  key: axes
targets:
  - kind: attn
    layers:
      first: 0
      last: 23
    strength: 1.5
  - kind: mlp
    layers:
      first: 8
      last: 31
    strength: 0.75
rank: 1
beta: 0.5
scale: 1.0
codec: q8_0                 # auto | preserve | an encodable type
kl_nats: 0.04
kl_source: capability_delta_nats
board:
  refusal_rate: 0.05
  capability_delta_nats: 0.04
notes: exported from the loop search; attn carries the pressure.
```

- **`apply` refuses a base whose sha256 is not the recipe's**, before it opens a
  tensor: the directions were fitted through specific bytes. It then runs the
  existing `rewrite.write_with_floor` gate, so the written type is the smallest
  one that clears the realized-edit cosine floor on the full footprint.
- **`stack` refuses a shared `(layer, kind)` at a different strength or rank**
  (`RECIPE_CONFLICT`) and a stack whose recorded divergence costs sum past
  `0.10` nats (`RECIPE_KL_BUDGET`). Equal rules collapse; disjoint bands stay
  separate. No board is measured for the composed edit and the file says so.
- The YAML is the built-in canonical subset (block maps/sequences, plain
  scalars, JSON-quoted strings when needed). It does not import PyYAML, and
  `dumps(loads(text)) == text` byte for byte; comments are read and dropped.

Proving it: `tests/test_recipe.py` (19 tests: byte-stable YAML, export from a
search plan, apply -> edited sha, base-sha refusal, unbound refusal, rank
refusal, disjoint-band stack that then applies, equal-rule merge, strength and
rank conflicts, the KL-budget refusal, two-artifact refusal, CLI/schema wiring,
and every refusal code documented).

