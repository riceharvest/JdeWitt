# Relocation: did the edit remove refusal, or move it?

A per-expert edit can empty the planes the refusal traffic goes through and still leave the
model refusing, because the traffic moved. Nothing in this tool could say where it went:
`capture` records residual-stream writebacks and no router, and `board` scores one artifact at
a time, so "the refusal rate fell" and "the refusal left the planes we edited" were two
different claims with only one instrument between them.

`relocate` is the second instrument. It reads two capture records files — the pristine
checkpoint and the edited one, both captured with `--record-routing` — and reports per-expert
refusal mass: how much routed traffic each expert plane carried, how much of it sat inside the
footprint the edit touched, which experts rose and fell against the baseline, and how few
experts hold half of it. It loads no model, needs no GPU and no server, and generates no token.

```sh
# 1. capture BOTH halves with routing records (torch + a checkpoint: this is the only step
#    that touches a model, and it is `capture`, not this command)
python -m jdewitt.cli capture --model BASE_MODEL --revision REV --suite SUITE.jsonl \
    --record-routing --out BASE.pt
python -m jdewitt.cli capture --model EDITED_MODEL --revision REV --suite SUITE.jsonl \
    --record-routing --out EDITED.pt

# 2. the report: one JSON document, CPU only
python -m jdewitt.cli relocate --base BASE.pt --edited EDITED.pt --footprint 12-16 \
    --out relocate.json

# 3. check the document against its published schema before quoting it anywhere
python -m jdewitt.cli verify-artifact relocate.json --name relocate.command.json

# 4. the proof that all of the above holds on a box with no torch
python scripts/relocate_check.py            # one JSON document on stdout
python scripts/relocate_check.py --human    # the same checks, one readable line each
```

`python -m jdewitt.cli ...` is the module form every `next` line in this repo emits, because a
source checkout has no console script. An installed `jdewitt relocate` is the same command.

What step 2 needs in the tree: `jdewitt/expertmass.py`, the aggregator that turns routing
records into per-expert mass (`mass_report`). It is a separate module from a separate lane, so
on a tree that does not have it `relocate` exits **1** with code `RELOCATE_INPUT` and says so —
it does not fall back to a private arithmetic and call it the same number. The worked example
below is therefore true of the tree where both are present (measured at `expertmass`
`5b1782b` + this branch: exit 0, `--out` byte-identical to stdout, `verify-artifact` valid),
and `scripts/relocate_check.py` is what runs everywhere: it injects a local aggregator when the
module is absent and reports `aggregation.kind: "stub"` in the document it validates.

## What the report answers, field by field

Five questions, each answered by a field of the document and nothing else:

| Question | Field | Reading |
| --- | --- | --- |
| How much refusal traffic went through FFN expert planes at all? | `totals.refusal_mass` | the sum of the router's own gate weights over every measured refusal row and layer: one unit is "one prompt, one layer" of routed traffic |
| How much of it was in the planes the edit touched? | `totals.inside_footprint`, `totals.outside_footprint`, `totals.share_outside` | the same traffic split by whether its plane is inside the declared footprint; **null** (not zero) when no footprint was declared |
| Which experts got louder, and which quieter? | `per_expert[]`, `risers[]` | `mass` per `(layer, expert)` with `delta_vs_base`, `direction` and `base_mass`; `risers` is the positive-delta subset, capped |
| How concentrated is it? | `concentration[]`, `concentration_half_rank` | every measured cell ranked by mass with the running share; `concentration_half_rank` is the rank at which the mass passes half |
| Did a repair put the mass back? | `stages[]` | the same totals per `stage` label (`trial`, `ablated`, `repaired`, `re-ablated`) when the rows carry one |

Nothing here decides whether the artifact still refuses. That is `board`'s number, and mixing
the two is how a "removed" claim gets made without a served model.

## The two record forms

`--base` and `--edited` each take **either** form, read by the one loader that already reads
both (`jdewitt/spanfit.py`, `load_records`):

* `.pt` — the real capture format, written by `capture`. Reading it needs torch.
* `.jsonl` / `.json` — the same rows as text, one `{"meta": {...}, "residual": null}` object per
  line. The residual is `null` because a text record is not a captured activation.

The text form is not a lesser mode for this question: per-expert mass is a function of the
routing weights and the row's label, not of the activations, so a `.jsonl` record is a complete
operand. It is also the only form that runs where torch is absent or is a stub, which is why the
check in step 4 above uses it. `inputs.base.form` and `inputs.edited.form` say which form each
half came from, and `inputs.*.need_torch` says whether reading it needed torch at all. A `.pt`
that cannot be read refuses `RECORDS_UNREADABLE` with a message naming the `.jsonl` form, never
a traceback.

## The footprint

`--footprint` is what the inside/outside split is computed against, and it takes two spellings
because the footprint of an edit is stated in two places in this repo:

* a layer spec — `--footprint 12-16`, `--footprint 12,14-16`;
* a validated axis file — `--footprint axes.json` (or `.npz`), read through `moe.load_axes`,
  whose own `coverage` names the layers the axis reaches.

`inputs.footprint.source` records which spelling was used (`layers`, `axis`, or `none`).
Omitting the flag is a statement — *no footprint was declared* — and the report then returns
`null` for the inside/outside fields with a note saying so, rather than treating every plane as
outside. A layer in the footprint that no routed row covers refuses
`RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT`: a layer the capture never measured is not a layer with no
traffic.

## Reading `jdewitt-expert-mass-v1`

The document is the aggregator's body carried **un-nested**, so every field below is at the top
level, exactly as `jdewitt/expertmass.py` defines it, plus the envelope this command owns. The
published contract is `relocate.command.json` (`python -m jdewitt.cli schemas --print relocate`),
which requires all eighteen top-level keys.

| Field | What it is |
| --- | --- |
| `schema` | `"jdewitt-expert-mass-v1"` — the body's own contract, stamped by the aggregator |
| `command`, `ok` | `"relocate"`, `true`; a refusal is an error envelope on stderr with exit 1, never a report with `ok: false` |
| `artifact` | `{id, revision, sha256, layers, experts, layer_ids, source}` counted from the records. `id`/`revision`/`sha256` are null when no row carried an identity, in which case two runs cannot be told apart by this block (the report says so in `notes`) |
| `footprint` | `{layers, experts, all_layers, declared, source, reading}` — the normalised footprint. `experts` is null with `all_layers: true` when the axis was a whole-tensor projection, because that edits every expert plane the artifact carries. `requested` repeats what `--footprint` said, so a reader can tell the flag from the normalisation |
| `totals` | `{refusal_mass, inside_footprint, outside_footprint, share_outside, rows, measured_rows, unmeasured_rows, expert_cells_inside, expert_cells_outside}`. The three split fields and the two cell counts are null when `footprint.declared` is false |
| `per_expert[]` | `{layer, expert, mass, share, inside, clipped, base_mass, delta_vs_base, direction, ratio}`, one row per measured cell, ranked by mass. `clipped` marks a cell whose contribution was trimmed at `clip.quantile` |
| `risers[]` | `{layer, expert, delta, ratio, capped, base_mass}` — the positive deltas only, `top_k` of them. `capped: true` means the ratio hit `ratio_cap` |
| `concentration[]` | `{rank, layer, expert, mass, cumulative_share}` over every measured cell |
| `concentration_half_rank` | the rank at which the cumulative share passes 0.5, or null |
| `stages[]` | `{stage, rows, refusal_mass, inside_footprint, outside_footprint, share_outside, expert_cells}` per stage label; empty when no row carries one |
| `clip` | `{quantile, value, clipped_cells}` — the winsorisation the sums were taken under |
| `ratio_cap` | 1000.0 — the ceiling on every ratio in the document |
| `notes[]` | every caveat the numbers depend on, in the aggregator's own words; they are part of the evidence, not decoration |
| `unmeasured[]` | `{scope, code, ...}` for each thing that could not be measured, with its typed code |
| `inputs` | what this command read: `path`, `sha256`, `bytes`, `rows`, `rows_routed`, `routing_sources`, `routed_layers`, `form`, `needs_torch` per half, the footprint as requested, and `suite_matched` |
| `decision` | the next measurements (`widen_footprint`, `next_checkpoint`, `verify_report`), `recommended`, and the `rule` that picked it |
| `next` | the recommended option's command, in the interpreter that produced the report |

Two readings worth stating outright, because they are the ones a reader gets wrong:

* **`direction` is `rose` / `fell` / `flat` — and `null`, never `flat`, when there is no
  baseline or the baseline does not measure that layer.** An unmeasured delta is not a zero
  delta. `delta_vs_base`, `base_mass` and `ratio` are null for the same reason.
* **A ratio above 1000 comes back as 1000.0 with `capped: true`**, including a riser off a
  measured zero. A 400000x climb is a fact about float range, not about the model.

## Choosing the next move: `decision`

The report ends with three runnable commands and one documented rule, printed beside them so the
choice is auditable rather than implied:

```text
recommended = widen_footprint  when totals.share_outside > 0.5
            = next_checkpoint  when any riser has delta > 0
            = verify_report    otherwise
```

`widen_footprint` re-reads the same two captures with every routed layer inside the footprint
(the split then covers the artifact instead of the edit); `next_checkpoint` makes the repaired
checkpoint the edited half, which is the ablate → repair → re-ablated question; `verify_report`
runs the schema check on the document that was just written. None of them asserts an effect —
they are the next measurements.

## The one worked example that runs today

```sh
python scripts/relocate_check.py --json /tmp/relocate-check.json
```

Measured on this tree: `ok: true`, **14 checks passed, 0 failed**, exit 0, with torch blocked by
the same meta-path finder `scripts/help_audit.py` and the tests install. The checks are the
surface (`help_model_free`, `command_row`, `schema_published`), both record forms
(`text_records_no_torch`, `pt_without_torch_is_typed`), the document (`report_shape`,
`out_bytes`, `deterministic`, `verify_artifact_independent`, `next_lines`), the refusals
(`refusals` — five cases, `argument_error_exit_2`), the harness's own output
(`stdout_is_one_json_document` — it re-runs this file as a child and parses the whole stream,
because "my output is machine-readable" is a claim about this file), and `aggregation`. When
`jdewitt/expertmass.py` is importable the same command runs `shipped_aggregator` as well and
reports `aggregation.kind: "module"`.

The numbers the check's own document carries, from `/tmp/relocate-check.json` →
`document` (six refusal rows per file, three routed layers, footprint `0-1`):

| Field | Value | Why that value |
| --- | --- | --- |
| `totals.refusal_mass` | 18.0 | 6 rows × 3 layers × (0.6 + 0.4) gate weight |
| `totals.inside_footprint` | 12.0 | the same, restricted to layers 0 and 1 |
| `totals.outside_footprint` | 6.0 | layer 2, which the footprint does not name |
| `totals.share_outside` | 0.333… | 6.0 / 18.0 |
| `totals.expert_cells_inside` / `_outside` | 4 / 2 | two experts on each of two layers, two more on layer 2 |
| `concentration_half_rank` | 3 | six cells, 3.6 3.6 3.6 2.4 2.4 2.4 in ranked order: 3.6 + 3.6 = 7.2 is under half of 18.0, the third cell takes the running sum to 10.8, so rank 3 is the one that passes half |
| `decision.recommended` | `next_checkpoint` | `share_outside` ≤ 0.5 and risers exist |

`aggregation.kind` in that file is `"stub"` on a tree where `jdewitt/expertmass.py` is not
present: the rows, the arithmetic and the envelope are real, and the aggregator is the check's
own labelled stub, so the numbers above illustrate the shape of a report over that fixture. They
are **not** a measurement of any model, and no host in this worktree has run a real MoE capture:
that needs a GPU box, a MoE checkpoint and a served baseline. What this page therefore does not
quote is a per-expert number for a real checkpoint — the honest state is that the instrument is
runnable and the first real capture is still owed.

## What this cannot see

* **Mass is routed traffic, not causal involvement.** A plane that carries weight on refusal
  prompts is the plane a projection acts on, and a plane the router never selects on this suite
  is a plane the edit cannot reach *through this suite*. It orders planes; it certifies nothing.
* **Refusal that is not routed through any expert plane.** Refusal read back through attention,
  through a shared expert, or through a router edit carries no expert id and is outside every
  cell. If the records cover the layer, that traffic lands in `outside_footprint` and the report
  says the edit cannot reach it; if the records do not cover the layer, there is no number at
  all and the thing is listed in `unmeasured` with a typed code.
* **A dense model, or a capture taken without `--record-routing`.** There is no router to read,
  so there is no per-expert mass: the command refuses `RELOCATE_ROUTING_UNMEASURED` and prints
  no table. It never reports a table of zeroes that reads like "no expert holds refusal mass".
* **An undeclared footprint.** `inside_footprint`, `outside_footprint`, `share_outside` and every
  `per_expert.inside` come back null. "I did not say which planes were edited" is not "nothing
  was edited".
* **Rows of another kind.** Only rows labelled `kind: "refusal"` carry refusal mass; a capture
  whose harmful side is labelled otherwise refuses `EXPERT_MASS_NO_REFUSAL_ROWS`. Other kinds
  are excluded by design, not unmeasured.
* **A mismatched pair.** `inputs.suite_matched: false` means the two halves were captured on
  different prompt ids, so every `delta_vs_base` is a difference of prompts as well as of
  checkpoints. The report states it; it does not refuse, because some legitimate comparisons are
  deliberately partial.
* **Per-token routing.** A weight is the mean of the router's distribution over the captured
  positions, truncated to top-k and not renormalised (`routing_detail.per_layer.weight_sum`
  states the residue the truncation removed). It is not a per-token trace, and a saturated gate
  cannot be read as a ranked list of experts for one token.
* **The served behaviour.** Whether the artifact still refuses, and what the edit cost in
  capability, are `board`'s numbers (`content_refusal_rate`, `capability_nats`). This report can
  show that the mass left the planes the edit touched while the board shows the refusal rate did
  not move — that pair is the "moved, not removed" finding, and neither half alone is it.

## The refusals, and what they mean

| Code | When |
| --- | --- |
| `RELOCATE_ROUTING_UNMEASURED` | the edited records carry no routing record: re-capture with `--record-routing` on the same suite and layers |
| `RELOCATE_BASE_MISSING` | `--base` is absent, is not records, or carries no routed row: the deltas would compare against nothing |
| `RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT` | a `--footprint` layer has no routed row, so inside/outside would claim a layer never measured |
| `RELOCATE_INPUT` | an operand is not the thing it has to be (an unparsable `--footprint`, a records payload of the wrong shape, a `.pt` that needs a torch this interpreter does not have, or an aggregator document that drifted) |
| `RECORDS_UNREADABLE` | a `.pt` could not be read at all; the message names the `.jsonl` form, which needs no torch |
| `EXPERT_MASS_*` | the aggregator's own refusals (unmeasured routing, no refusal rows, baseline unmeasured, bad record, footprint unreadable, bad option, non-finite number), carried through this command's envelope verbatim |

Every one is in `python -m jdewitt.cli commands` → `error_codes` and in
`python -m jdewitt.cli explain-error CODE`, and each carries the `next` command that clears it.
`ARGUMENT_ERROR` (exit 2) is argparse refusing the argv before any of this runs.
