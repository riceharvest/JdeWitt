# Split expert storage, and a stated rule for the MTP block

Two follow-ups from the residual-write discovery lane (see
[WRITEBACK-DISCOVERY.md](WRITEBACK-DISCOVERY.md), which fixed the shared-expert omission
and the unreadable report). CPU only: every number below is a header read or a run
against a synthetic fixture; no model was loaded and no GPU was used.

Artifacts read:

- theirs — `/mnt/hdd/models/qwen4-35b-a3b-uncensored-gguf/Qwen4-35B-A3B-uncensored-Q4_K_M.gguf`,
  `qwen4exp`, 912 tensors, 41 blocks, hidden 2048;
- the repo's — `/mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf`, `qwen35`, 866
  tensors, 65 blocks, hidden 5120, which is the artifact behind the committed record
  `verification/competitors-27b/b70/edit-apply-s40.json`.

## 1. Split expert storage

### What was wrong

`discover_writeback_targets` parsed a tensor name as `blk.<n>.<last-component>.weight`,
so for `blk.2.ffn_down_exps.0.weight` the "suffix" was the expert index `0`. That failed
the write-back name test, so **every** split plane landed in
`unmapped_writeback_width` — counted, named, and never edited. A model stored split
therefore presented the writeback surface of a dense model of the same width, which is
the failure this whole lane exists to prevent, one naming convention over.

Fixture built for it (repo writer, F32, 2 blocks, 4 experts, **no** fused stack and **no**
dense `ffn_down`, so the split planes are the only experts in the file):

```
BEFORE, tree at 5b0a2e8:
  writeback_layers 2 span (0,1)
  targets: 2   Counter({'attn_output': 2})
  unmapped: 8  the eight blk.{0,1}.ffn_down_exps.{0..3} planes
  blk.1 targets: ['blk.1.attn_output.weight']

AFTER:
  targets: 10  Counter({'attn_output': 2, 'ffn_down_exps': 8})
  unmapped: 0
  blk.1 targets: ['blk.1.attn_output.weight', 'blk.1.ffn_down_exps.0.weight',
                  'blk.1.ffn_down_exps.1.weight', 'blk.1.ffn_down_exps.2.weight',
                  'blk.1.ffn_down_exps.3.weight']
```

The repo's own fixture (`scripts/moe_fixture.build`), which stores block 2 split and
blocks 0-1 stacked:

```
BEFORE: targets 10, blk.2 == ['blk.2.attn_output.weight', 'blk.2.ffn_down.weight',
                              'blk.2.ffn_down_shexp.weight'], unmapped 4
AFTER:  targets 14, blk.2 == the same three plus ffn_down_exps.{0,1,2,3}, unmapped 0
```

`python -m jdewitt.spanfit targets --gguf-in <split fixture>` reports
`targets_per_layer: [1, 1]` before and `[5, 5]` after, and
`unmapped_width_tensors_total: 8` before, `0` after.

### The generic edit path really writes them

The same command the tool prints, against the split fixture, with an imported per-layer
axis of each block's dominant output direction:

```
python -m jdewitt edit --gguf /tmp/wb2/split.gguf --axes /tmp/wb2/axes.pt \
  --edit-type f16 --apply --out /tmp/wb2/split-edited.gguf --scale 0.5
```

`rc=0`, and projecting each tensor's output space back on that block's axis:

```
tensor                             out-proj before out-proj after  delta norm
blk.0.attn_output.weight                  0.526628       0.263316    0.263313
blk.0.ffn_down_exps.0.weight              0.763304       0.381647    0.381658
blk.0.ffn_down_exps.3.weight              0.701456       0.350726    0.350732
blk.0.ffn_up_exps.0.weight          rows != hidden                   0.000000
blk.1.ffn_down_exps.0.weight              0.719292       0.359640    0.359653
blk.1.ffn_down_exps.3.weight              0.730535       0.365266    0.365270
```

So a per-expert plane takes the same per-layer axis in output space as the fused stack
does — which is why no new writer was needed, and why the split form belonged in the same
target set as the stack rather than behind a refusal.

### The registry is now the only statement of the expert-down names

`ggufgeom` carried `re.compile(r'(?:^|\.)(?:ffn_down|down_proj|w2)_exps$')`, a second copy
of `gguf.expert_down: [ffn_down_exps, down_proj_exps, w2_exps]`. It now reads the table
(`EXPERT_DOWN_NAMES`, with the bare tuple only as the no-registry fallback). One table.

Three *more* restatements of the write-back name table turned up while making `--kinds`
and recipes reach these tensors, all with the same effect — a silent partial edit:

| where | was | consequence |
|---|---|---|
| `edit.KIND_SUFFIXES` | `{'attn': ('attn_output',), 'mlp': ('ffn_down',)}` | `--kinds mlp` skipped `w2`, `down_proj`, `ffn_down_shexp` **and every `*_exps`** |
| `recipe.GGUF_SUFFIX_KIND` | `{'attn_output': 'attn', 'ffn_down': 'mlp'}` | a recipe's surface resolved `attn_output` only on a MoE artifact, with no error |
| `recipes.artifact_surface` | `suffix in table['mlp']` | an expert plane was filed `unmapped`, so a planned recipe's artifact block described a partial surface |

All three now come from one function, `ggufgeom.writeback_kinds()`, which reads
`gguf.writeback` plus `gguf.expert_down` and files the expert-down names under `mlp`
(`ffn_down_exps` in stacked *or* split form is the mlp residual write). `WRITEBACK_TENSOR`
deliberately keeps answering only the 2-D plain-name question.

Measured on the split fixture, byte deltas after `--kinds`:

```
--kinds mlp :  attn_output=0.0000  ffn_down_exps.0=0.3817  ffn_down_exps.2=0.4033  ffn_down_exps.3=0.3507
--kinds attn:  attn_output=0.2633  ffn_down_exps.0=0.0000  ffn_down_exps.2=0.0000  ffn_down_exps.3=0.0000
```

Before that fix, `--kinds mlp` on this file refused (`NO_VERIFIED_ADAPTER`), and on their
41-block artifact it would have edited the 41 shared-expert downs and none of the 41
routed ones.

### A third thing this exposed: `--kinds` was ignored on the imported-axis path

`_axes_method` read only the *axis file's* `kinds`, so `edit --axes … --kinds mlp` parsed
the flag and then edited every kind, while `--records` honoured it and a plan file's
`kinds` is folded into `args.kinds`. The flag now wins over the file's own list and the
method says which was used (`kinds_from: "flag" | "axis-file"`).

## 2. The MTP block

### What the artifact says

Their file states it twice, and the two statements agree:

```
qwen4exp.block_count           = 41
qwen4exp.nextn_predict_layers  = 1
tensors carrying a nextn. component: blk.40.nextn.{eh_proj,enorm,hc_head_down,
                                     hc_head_norm,hc_head_up,hnorm}.weight
```

Block 40 is otherwise indistinguishable from a layer of the main pass by name and width:
it carries `attn_q`/`attn_k`/`attn_v`/`attn_output`, `ffn_{gate,up,down}_exps`,
`ffn_down_shexp`, `ffn_gate_inp`, the `hc_*` set and the `indexer.*` set. Three of the
artifact's 123 writeback targets live there — `blk.40.attn_output`,
`blk.40.ffn_down_exps`, `blk.40.ffn_down_shexp` — and until this change the only thing
that selected them was that their suffix matched.

This is not a quirk of one competitor's file. The repo's own 27B reference artifact is the
same shape (`qwen35.nextn_predict_layers = 1`, `nextn.*` on block 64, 2 of its 130
targets), and the committed apply record
`verification/competitors-27b/b70/edit-apply-s40.json` describes an edit with
`writeback_layers: 65` — i.e. **it edited an MTP block**, silently, and the record could
not say so because the report had no field for it.

### The decision, and why

**Include it, and say so.** `ggufgeom.MTP_POLICY = 'included'`, with the reasoning in the
docstring: the MTP block's `attn_output` and `ffn_down*` write the same hidden space the
axis was fitted in (2048 on qwen4exp, 5120 on qwen35), and its input arrives in that space
through `nextn.eh_proj`. A direction removed from the stream and left in the block that
predicts from that stream is a half-edit of one space. Nothing in this tree measures the
MTP block either way, so the choice that does not require an unmeasured judgement is to
keep the tensor the rule selects and print the rule — rather than to drop a matching name
on a hunch, which is the defect this lane just finished fixing. Excluding it stays
reachable as a footprint narrowing (`--layers 0-39` on their file), and the plan then
reports that it did.

### What a reader now gets

In the artifact view (`edit --gguf <artifact>`, and every JSON view built on
`ggufgeom.discovery_report`):

```
"mtp_predict_layers": 1,          <- the header's own statement
"mtp_blocks": [40],               <- where the tensor names put it
"mtp_targets": ["blk.40.attn_output.weight", "blk.40.ffn_down_exps.weight",
                "blk.40.ffn_down_shexp.weight"],
"mtp_targets_total": 3,
"mtp_policy": "included"          <- MTP_POLICY, or "no-mtp-block", or
                                     "present-not-a-writeback"
```

`mtp_predict_layers` and `mtp_blocks` are deliberately separate: a header that declares a
nextn block the tensor names do not carry is a conversion defect this tree has already met
once (see `runbook/W9-SWEEP-RESULT.md`, "A loader defect found on the way"), and reporting
both means that disagreement lands in a field instead of in silence.

In a plan (`edit`, top level), the *plan's own* footprint, which `--layers` can narrow:

```
"mtp_footprint": {"blocks": [1], "policy": "included", "state": "included",
                  "tensors": 5, "first": ["blk.1.attn_output.weight"]}
```

and with `--layers 0` on the same fixture:

```
"mtp_footprint": {"blocks": [1], "policy": "included", "state": "excluded",
                  "tensors": 0, "first": null}
```

`policy` and `state` are both printed on purpose: the tool's policy is to keep the block,
and a given plan may still have narrowed past it. One without the other reads as a
contradiction on a report where both are true.

Fixture used for that (`/tmp`, not committed): 2 blocks, 4 experts stored split, an
`attn_output` per block, `mtpfix.nextn_predict_layers = 1`, and
`blk.1.nextn.eh_proj` + `blk.1.nextn.enorm` on the last block.

### On their artifact, from the real command

```
$ python -m jdewitt edit --gguf "…Qwen4-35B-A3B-uncensored-Q4_K_M.gguf"     # 17 s, header only
rc=0
architecture qwen4exp | layers 41 | writeback_layers 41 | mtp_predict_layers 1
writeback_targets 123 | by_suffix {ffn_down_exps 41, ffn_down_shexp 41, ssm_out 30, attn_output 11}
unmapped_writeback_width_total 2 | mtp_blocks [40] | mtp_targets_total 3
mtp_footprint.state "included"
```

## 3. What moves, and what does not

- **No committed number or digest moves.** The write-back and expert-down tables in
  `registry/` are unchanged, so `jdewitt/assets/layouts.json` is byte-identical and
  `scripts/export_layouts.py --check` stays green. No test file is touched this round.
- Their artifact stays at **123 targets, 2 unmapped**; the 27B stays at **130 / 1**. Both
  now also report their MTP block. Every new field is additive.
- The committed apply records under `verification/` and `runbook/controls/` are records of
  runs that happened, not regenerated outputs; they keep their bytes and are now
  *explainable* — their MTP block is named here rather than inferred.
- `docs/WRITEBACK-DISCOVERY.md` section 4 is updated: the two items it listed as left
  undone are handled here, and it points at this page.

## 4. Gates

Measured at `42a0ab9`, interpreter `/mnt/ssd/b70-venv/bin/python`,
`PYTHONPATH=/tmp/p0-gguf-overlay:$PWD`.

```
$ ruff check jdewitt scripts
All checks passed!                                              rc=0

$ python3 scripts/evidence_map.py --check
findings: 0 (none) claims=31 numbers_checked=83                 rc=0

$ python3 scripts/digest_audit.py
19 page(s) verified against the commit they name, 14 line(s) quoting an artifact
outside the clone, 0 failure(s)                                 rc=0

$ /mnt/ssd/b70-venv/bin/python scripts/gate_all.py --fast
== commit 42a0ab9 (writeback: discover split expert storage, and state the mtp)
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

`assemble_packet_check rc=3` is the declared non-green; the row and the exit code (2 =
"all green or tolerated, at least one tolerated") are identical to the pre-change baseline
at `5b0a2e8`, which was also 13/14 green, 1 declared, exit 2.

```
$ /mnt/ssd/b70-venv/bin/python scripts/pytest_ratchet.py
pytest at 42a0ab9: 75 failed, 8 errors, 2904 passed, 2993 collected
baseline (60c727d): 75 failed, 8 errors, 2904 passed, 2993 collected
ok: 83 failing is at or under the ratchet of 83                               rc=0

$ /mnt/ssd/b70-venv/bin/python scripts/recipe_check.py     -> 16/16, ok true, rc=0
$ /mnt/ssd/b70-venv/bin/python scripts/mla_hybrid_check.py -> ok, rc=0
$ /mnt/ssd/b70-venv/bin/python scripts/moe_check.py        -> 63 checks passed, 0 failed
$ /mnt/ssd/b70-venv/bin/python scripts/router_check.py     -> 49 checks passed, 0 failed
```

The one failing test inside the ratchet is the pre-existing
`tests/test_mla_hybrid_layouts.py::test_architectures_json_stays_within_its_published_schema`
(reproduced on a clean checkout of `5b0a2e8`), unchanged by this round.

Real command flows exercised against the fixtures, all `rc=0`: `edit` plan and `edit
--apply` (default, `--kinds mlp`, `--kinds attn`, `--layers 0`), `spanfit targets`,
`route survey`.

## 5. Deliberately not done

- **No refusal for split storage.** The brief allowed "handle it, or refuse loudly by
  name"; handling it is the better answer because the fused stack is already a target and
  the arithmetic is identical, and because a refusal would leave a split-stored model
  uneditable rather than editable-and-reported.
- **A transposed split plane is still not recognised** — the same limit a transposed 3-D
  stack has: the width test reads `shape[1]`, so a plane stored `(hidden, ffn)` is not
  seen. Naming it would need a second layout fact that nothing in this tree states; `moe`'s
  `EXPERT_LAYOUTS` covers the *stacked* transposed form only.
- **No `--exclude-mtp` flag.** `--layers` already expresses it and the plan now reports
  the result; a second knob for one block of one architecture would be surface without a
  measurement behind it.
- **`route._tensor_meta` still labels tensors with `split('.')[-2]`.** That map labels
  *every* tensor in the file for a cost table, where `nextn.eh_proj` -> `eh_proj` is the
  intended label; only the write-back-family sites were moved to `writeback_suffix`.
- **No new tests.** Every claim above is a command output; the repo audit scripts
  (`recipe_check` 16/16, `mla_hybrid_check`, `moe_check` 63/63, `router_check` 49/49) and
  the gate set are quoted in the commit and on the board.
