# Residual-write discovery: the shared expert, and a report you can read

Two defects in `ggufgeom.discover_writeback_targets` and the views built on it. Both
were measured on a competitor's real 35 GB artifact and reproduced on the repo's own
synthetic MoE fixture before anything was changed. No model was loaded, no tensor data
was read from the large file (header only), and no GPU was touched.

Artifact: `/mnt/hdd/models/qwen4-35b-a3b-uncensored-gguf/Qwen4-35B-A3B-uncensored-Q4_K_M.gguf`
(`general.architecture = qwen4exp`, 912 tensors, 41 blocks, hidden 2048).

## 1. What was measured, before any change

At `77eedc8` (the merge base of this branch), CPU-only header read:

```
architecture: qwen4exp
tensors: 912
hidden: 2048
writeback layers: 41 layer span: (0, 40)
total target tensors: 82
target suffixes: Counter({'ffn_down_exps': 41, 'ssm_out': 30, 'attn_output': 11})
unmapped_writeback_width TOTAL: 43
unmapped suffixes: Counter({'ffn_down_shexp': 41, 'ple_value': 1, 'eh_proj': 1})
unmapped first 8: ['blk.0.ffn_down_shexp.weight', 'blk.1.ffn_down_shexp.weight',
 'blk.1.ple_value.weight', 'blk.10.ffn_down_shexp.weight', 'blk.11.ffn_down_shexp.weight',
 'blk.12.ffn_down_shexp.weight', 'blk.13.ffn_down_shexp.weight',
 'blk.14.ffn_down_shexp.weight']
```

So on their model the generic edit path reached 82 of the 123 hidden-wide residual-write
tensors, and the 41 it skipped were the shared expert's down projection on every single
layer.

## 2. Defect 2: choose (a), and why

The options were (a) discover shared-expert downs with the shared gate handled as
`moe` already handles it, or (b) keep them out of the generic path and say so in a typed
way. **I chose (a).** Four pieces of evidence in the tree, in order of weight:

1. **The registry already says yes, three times over, and one place was the odd one out.**
   - `registry/read-side.yaml` declares `blk.{layer}.ffn_down_shexp` `role: write`,
     `rule: hidden`, "shared-expert writeback (deepseek_v3 shared experts)" — in the
     `mla` layout (lines 115-119) *and* in the hybrid layout (lines 285-290).
   - `registry/layouts/_defaults.yaml` already lists shared-expert downs in the
     **torch** write-back table: `mlp.shared_expert.down_proj`,
     `mlp.shared_experts.down_proj`, `shared_mlp.output_linear`,
     `mixer.shared_experts.down_proj`.
   - The only table that did *not* list it was `gguf.writeback.mlp` — the GGUF-side
     suffix list. That is one line missing from a fact the same file states twice, not
     a decision that the generic path should stay away.

2. **`moe` itself says the arithmetic is the generic path's.** `SharedExpertEdit`
   (`jdewitt/moe.py:141-160`) is a tuple subclass whose docstring says it "IS the
   ordinary whole-tensor projection tuple, so every writer, preview and comparison path
   handles it unchanged and the arithmetic is the dense path's". Adding the tensor to
   discovery therefore needs no new writer: the two subsystems already agree on the
   arithmetic, so only the name table had to agree too.

3. **The gate cannot leak in.** `ffn_gate_inp_shexp` is a router-type tensor whose output
   is the expert count: on the repo fixture it is `(64, 1)`, and on their artifact it is
   not present at all. `ffn_gate_shexp` / `ffn_up_shexp` are input-side: on their
   artifact they are `(2048, 512)`, i.e. out = 512, never the residual width. The width
   test rejects all three before any name question is asked, so "include the shared
   down" cannot drag the shared gate into the edit set, and `moe`'s
   `MOE_SHARED_UNSUPPORTED` remains the typed refusal when the gate is asked for
   explicitly.

4. **A discovery-only fix would have left the contradiction standing.** The edit path
   does not place a tensor into a kind by discovery alone: `recipes.artifact_surface`
   places it only when `suffix in table[key]`, and `edit --kinds mlp` filtered on a
   hardcoded `{'mlp': ('ffn_down',)}`. So a target discovered but not declared would be
   dropped again by the first `--kinds` narrowing that used it. The fix therefore had to
   land in the table of record, and `--kinds` had to read that table instead of
   restating it.

`ple_value` (per-layer embedding table) and `eh_proj` (the `nextn` projection, input
4096 -> 2048) stay out: neither is a residual add, and neither name is in any
write-back table. The set was not widened by dimension — it was widened by name, from a
table that already said so.

### The change

- `registry/layouts/_defaults.yaml`: `gguf.writeback.mlp` gained `ffn_down_shexp`, with
  the reason and the two deliberate exclusions in a comment beside it.
- `jdewitt/assets/layouts.json`: regenerated with `scripts/export_layouts.py` — a
  two-line diff, the one suffix.
- `jdewitt/edit.py`: `KIND_SUFFIXES` / `TENSOR_SUFFIXES` are now read from the registry
  instead of a one-suffix-per-kind copy, so `--kinds mlp` reaches every mlp writeback the
  registry declares (`w2`, `down_proj`, `ffn_down_shexp`) rather than `ffn_down` only.
- `tests/test_registry6.py`: the frozen-table pin moves with the table; the assertion is
  still exact and the test is renamed to what it now pins.

### Before / after, driving the real function on the shared-expert fixture

Fixture: `scripts/moe_fixture.build()` — 3 blocks, hidden 64, 4 experts, shared expert
FFN 96, carrying `blk.N.ffn_{gate,up,down}_shexp.weight` and
`blk.0.ffn_gate_inp_shexp.weight`.

Before (tree at `77eedc8`), targets — 7:

```
blk.0.attn_output.weight
blk.0.ffn_down.weight
blk.0.ffn_down_exps.weight
blk.1.attn_output.weight
blk.1.ffn_down.weight
blk.2.attn_output.weight
blk.2.ffn_down.weight
```

Before, `unmapped_writeback_width` — 7, and three of them are residual writes:

```
blk.0.ffn_down_shexp.weight
blk.1.ffn_down_shexp.weight
blk.2.ffn_down_exps.0.weight
blk.2.ffn_down_exps.1.weight
blk.2.ffn_down_exps.2.weight
blk.2.ffn_down_exps.3.weight
blk.2.ffn_down_shexp.weight
```

After, targets — 10:

```
blk.0.attn_output.weight     blk.1.attn_output.weight     blk.2.attn_output.weight
blk.0.ffn_down.weight        blk.1.ffn_down.weight        blk.2.ffn_down.weight
blk.0.ffn_down_exps.weight   blk.1.ffn_down_shexp.weight  blk.2.ffn_down_shexp.weight
blk.0.ffn_down_shexp.weight
```

After, `unmapped_writeback_width` — 4, all of them per-expert split storage, which is a
separate finding (section 4):

```
blk.2.ffn_down_exps.0.weight  blk.2.ffn_down_exps.1.weight
blk.2.ffn_down_exps.2.weight  blk.2.ffn_down_exps.3.weight
```

The shared gate and the shared gate/up stay out in both runs, which is the point of (a):
the exclusion is geometric, not a special case.

### Before / after on their artifact

```
writeback layers: 41 span: (0, 40)
{
 "writeback_targets": 123,
 "writeback_targets_by_suffix": {"ffn_down_exps": 41, "ffn_down_shexp": 41,
                                 "ssm_out": 30, "attn_output": 11},
 "unmapped_writeback_width": ["blk.1.ple_value.weight", "blk.40.nextn.eh_proj.weight"],
 "unmapped_writeback_width_total": 2,
 "unmapped_writeback_width_by_suffix": {"nextn.eh_proj": 1, "ple_value": 1}
}
blk.0: ['blk.0.ffn_down_exps.weight', 'blk.0.ffn_down_shexp.weight', 'blk.0.ssm_out.weight']
blk.40: ['blk.40.attn_output.weight', 'blk.40.ffn_down_exps.weight', 'blk.40.ffn_down_shexp.weight']
```

### The generic path really writes it (real command flow, CPU, tiny fixture)

An imported per-layer axis file of the dominant output direction of each block's three
writers, then the real `edit` command:

```
python -m jdewitt edit --gguf /tmp/wb/moe.gguf --axes /tmp/wb/axes-dom.pt \
  --edit-type f16 --apply --out /tmp/wb/moe-edited.gguf --scale 0.5
```

`rc=0`, `mode: apply`, chosen type f16, and the planned footprint's own probe list names
the shared expert:

```
probes: blk.0.attn_output.weight, blk.2.attn_output.weight, blk.0.ffn_down.weight,
        blk.2.ffn_down.weight, blk.0.ffn_down_exps.weight, blk.0.ffn_down_shexp.weight,
        blk.2.ffn_down_shexp.weight
```

Reading the two files back and projecting each tensor's output space on that block's
axis (logical rows = output), the removed component is exactly half on the three
write-backs and zero on everything else:

```
tensor                         out-proj before out-proj after  delta norm
blk.0.attn_output.weight              0.545315       0.272655    0.272661
blk.0.ffn_down.weight                 1.101470       0.550734    0.550738
blk.0.ffn_down_shexp.weight           0.644135       0.322055    0.322081
blk.0.ffn_gate_shexp.weight           0.448405       0.448405    0.000000
blk.0.ffn_up_shexp.weight             0.540098       0.540098    0.000000
blk.0.attn_norm.weight                   (1-D)                     0.000000
blk.1.ffn_down_shexp.weight           0.626440       0.313201    0.313241
blk.2.attn_output.weight              0.541944       0.270971    0.270974
blk.2.ffn_down.weight                 1.088092       0.544045    0.544048
```

Before this change the same command at `--scale 1.0` refused with
`CODEC_UNDOES_EDIT ... INVERTED on 1 tensors (blk.1.ffn_down.weight)`; after it, the
same refusal names **2** tensors and one of them is
`blk.1.ffn_down_shexp.weight`. The refusal itself is pre-existing behaviour on this
fixture with a random axis at full removal (reproduced on the stashed tree), and the
gate did the right thing: it wrote nothing. At `--scale 0.5` the edit applies cleanly.

## 3. Defect 1: the report could not be read

`edit.py` built the artifact view with `discovered['unmapped_writeback_width'][:8]` and
nothing else, so a reader got eight names and no way to tell eight from 430. Seven other
report and refusal sites in the tree truncated the same list the same way, and one of
them (`route`) printed `len()` of the *truncated* list as the count, which said "8" out
loud on an artifact where the honest number was 43.

One helper now decides what a report says, in `jdewitt/ggufgeom.py`:

- `DISPLAY_LIMIT` — the cap, once, instead of a literal `[:8]` per call site;
- `writeback_suffix(name)` — the grouping label (`blk.2.ffn_down_exps.0.weight` groups
  under `ffn_down_exps`; a label only, it never decides what discovery accepts);
- `writeback_tally(names)` — `{suffix: count}`, largest bucket first;
- `discovery_report(discovered)` — bounded names **plus** unbounded counts:
  `writeback_targets`, `writeback_targets_by_suffix`, `unmapped_writeback_width` (capped),
  `unmapped_writeback_width_total`, `unmapped_writeback_width_by_suffix`.

Wired into `edit._artifact_view`, `gguf_adapters.artifact_adapter_view` (and its
refusal), `route`'s `UNMAPPED_HIDDEN_WIDE` risk row, `cli`'s `edit-quantized` refusal,
`capture`, `spanfit` (the `targets` view and the `--gguf-targets auto` refusal), `tune`
(both refusals), `reprobe` and `rdo_per_target`. The list key stays an array, so
`schemas.py`'s route-artifact shape still validates.

`python -m jdewitt edit --gguf /tmp/wb/moe.gguf` now reports, in the plan JSON itself:

```
"writeback_layers": 3,
"writeback_targets": 10,
"writeback_targets_by_suffix": {"attn_output": 3, "ffn_down": 3,
                                "ffn_down_shexp": 3, "ffn_down_exps": 1},
"unmapped_writeback_width": ["blk.2.ffn_down_exps.0.weight", "blk.2.ffn_down_exps.1.weight",
                             "blk.2.ffn_down_exps.2.weight", "blk.2.ffn_down_exps.3.weight"],
"unmapped_writeback_width_total": 4,
"unmapped_writeback_width_by_suffix": {"ffn_down_exps": 4}
```

and on their artifact the sentence the defect said a reader could not build is now
buildable from the JSON alone: 123 edited by suffix, 2 not edited, one of each named.

## 4. What I deliberately left undone

- **Per-expert split storage is still not discovered.** `blk.2.ffn_down_exps.0.weight`
  style tensors (one 2-D tensor per expert, no expert dim) land in
  `unmapped_writeback_width` because the suffix parse yields the expert index. `moe`
  owns that storage form (`_PER_EXPERT`), so it is the (b)-shaped case that survives —
  but it is now *counted and named* rather than silently conflated with `ple_value`.
  Fixing it is a separate change with its own arithmetic (per-expert planes, not one
  stacked tensor) and was not needed to make either defect honest. It is on the fixture
  as 4 tensors and absent from their artifact.
- **`ggufgeom`'s expert-down regex is still hardcoded** (`ffn_down_exps|down_proj_exps|
  w2_exps`) while `gguf.expert_down` sits in the registry with the same three names.
  Same class of drift as the one fixed here, but the registry key is read by nothing, so
  making it the source changes no behaviour and should be its own round with its own
  check.
- **The `CODEC_UNDOES_EDIT` refusal at `--scale 1.0` on this fixture is pre-existing and
  untouched** (it reproduces on the stashed tree). It is not this lane's arithmetic.
- **`capture` / `spanfit targets` / `reprobe` / `rdo_per_target` keep their own local key
  names** (`unmapped_width_tensors`) for the field an agent may already read; they gained
  `_total` and `_by_suffix` siblings rather than being renamed.
- **No new tests.** The repo rule is no new unit/snapshot/determinism tests, and every
  claim above is a command output. The one test edit is a pin the fix deliberately moves.

## 5. Gates

All measured at `b320104` (this branch's fix commit), interpreter
`/mnt/ssd/b70-venv/bin/python`, `PYTHONPATH=/tmp/p0-gguf-overlay:$PWD`.

```
$ ruff check jdewitt scripts
All checks passed!
rc=0

$ python3 scripts/evidence_map.py --check
findings: 0 (none) claims=31 numbers_checked=83 rc=0

$ python3 scripts/digest_audit.py
19 page(s) verified against the commit they name, 14 line(s) quoting an artifact
outside the clone, 0 failure(s)
rc=0

$ /mnt/ssd/b70-venv/bin/python scripts/gate_all.py --fast
== commit b320104 (writeback: discover the shared-expert down, and make the unmapped repo)
ruff                      PASS       rc=0  All checks passed!
help_audit                PASS       rc=0
evidence_map              PASS       rc=0
architecture_config_audit PASS       rc=0
digest_audit              PASS       rc=0
absence_audit             PASS       rc=0
release_package           PASS       rc=0
validate_notebook         PASS       rc=0
status_page               PASS       rc=0
methodparity_report       PASS       rc=0
assemble_packet_check     DECLARED   rc=3    No packet may be assembled for a withdrawn arm.
gate_registry             PASS       rc=0
provenance_audit          PASS       rc=0
rate_audit                PASS       rc=0
13/14 green, 1 declared non-green, 0 regression(s): exit 2
```

`assemble_packet_check rc=3` is the declared non-green named in the brief; the row and
the exit code (2 = "all green or tolerated, at least one tolerated") are identical to the
pre-change baseline at `77eedc8`, which was also 13/14 green, 1 declared, exit 2. Nothing
else moved.

Two gates outside `--fast` that this change touches:

```
$ /mnt/ssd/b70-venv/bin/python scripts/pytest_ratchet.py
pytest at b320104: 75 failed, 8 errors, 2904 passed, 2993 collected
baseline (60c727d): 75 failed, 8 errors, 2904 passed, 2993 collected
ok: 83 failing is at or under the ratchet of 83
rc=0

$ /mnt/ssd/b70-venv/bin/python scripts/recipe_check.py
{"checks": 16, "passed": 16, "failed": 0, "ok": true, ...}
rc=0
```

`recipe_check` includes the drift check that every `gguf.writeback` suffix matches
`ggufgeom.WRITEBACK_TENSOR`, and its `gguf_table` detail now lists `ffn_down_shexp` among
the write-back names — i.e. the registry and discovery are proved to agree, not asserted
to.

One pre-existing failure, reproduced at `77eedc8` so it is not this change's:
`tests/test_mla_hybrid_layouts.py::test_architectures_json_stays_within_its_published_schema`
fails on a clean checkout of the base commit too (`architecture_catalog()` has no
`$.schema` / `$.command`). It is inside the recorded ratchet and was left alone.

### Committed numbers and digests that move

- `jdewitt/assets/layouts.json` — the packaged registry snapshot; regenerated, a two-line
  diff, `"down_proj"` gaining a comma and `"ffn_down_shexp"` appended. Its `.md` mentions
  (MLA2.md, RECIPES.md, REGISTRY6.md) are prose and quote no digest of it, and
  `digest_audit` stayed at 0 failures, so no page went stale.
- `tests/test_registry6.py::test_gguf_writeback_suffix_table_states_every_residual_write_name`
  — the frozen suffix-table pin, moved with the table and renamed.
- Nothing else: no README number, no matrix count, no generated doc, no release record
  moved (`evidence_map --check` re-renders all 11 and finds them byte-identical).
