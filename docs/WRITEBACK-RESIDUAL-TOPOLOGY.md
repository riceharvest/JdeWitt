# The residual stream is not always one stream

Third and last round on residual-write discovery (after
[WRITEBACK-DISCOVERY.md](WRITEBACK-DISCOVERY.md) and
[WRITEBACK-SPLIT-AND-MTP.md](WRITEBACK-SPLIT-AND-MTP.md)). This one is about a fact the
artifact declares and the tool never read, where the fact does not change a single byte of
the edit but does change what the edit can be claimed to have done.

CPU only: header reads and synthetic fixtures. No model loaded, no GPU, no rentals.

## 1. What the artifact states

Read with `jdewitt.gguf_header.open_reader` on
`/mnt/hdd/models/qwen4-35b-a3b-uncensored-gguf/Qwen4-35B-A3B-uncensored-Q4_K_M.gguf`
(`qwen4exp`, 912 tensors, 41 blocks, hidden 2048). Of its 39 `qwen4exp.*` keys, exactly two
are about the residual stream's topology:

```
qwen4exp.hyper_connection.count    = 4
qwen4exp.hyper_connection.low_rank = 256
```

Count 4 alongside hidden 2048 and low_rank 256 is **not four independent streams**. It is
one 4-wide bundle mixed through a rank-256 map: the per-block `blk.N.hc_*` tensors and the
three top-level `output_hc_*` tensors are that mixing (`hc_attn_down_inject` is
`(8192, 260)`, i.e. 4 x 2048 into rank 256 plus a 4-wide bias term). The tensor names are
the second statement of the same fact: 246 block-level `hc_*` tensors across all 41 blocks
plus 3 top-level ones, which agrees with the declared count.

So it is a header read, not an inference. Discovery reports the corroboration beside the
declaration anyway, because a conversion that keeps one statement and drops the other is a
defect this tree has already met (`runbook/W9-SWEEP-RESULT.md`).

### Why this mattered

`discover_writeback_targets` sees `blk.N.attn_output` and `blk.N.ssm_out` at width 2048 and
edits them exactly as it would on a single-stream dense model, which is correct as far as
it goes. What was missing is that the *claim* is weaker here, and nothing in the artifact
view, the edit report or the route survey said so. The registry refusal vocabulary covers
"we have not verified this block shape"; it does not cover "the semantics of this operation
are weaker on this class", and the second is the more important sentence.

The repo already knew: `jdewitt/hf.py:450-454` reads `hc_count` for
`qwen4_exp`/`qwen4_exp_text` and reduces the bundle by **averaging the streams**
(`rows.reshape(rows.shape[0], streams, width).mean(dim=1)`), refusing only on a width that
does not match the adapter, and `docs/upstream-and-architectures.md:15` calls that "Qwen4
stream averaging … an experimental adapter, not a quality guarantee". That knowledge lived
only in the HF capture path.

## 2. Decision: a stated limitation, not a refusal

The brief proposed warn-but-do-not-refuse and I agree, on evidence rather than deference:

1. **The edit is exact and I can prove it.** On a fixture that declares
   `hyper_connection.count`, `edit --axes … --edit-type f16 --apply --scale 0.5` returns
   `rc=0` and halves the residual-write projections to the byte arithmetic
   (`blk.0.attn_output` out-projection 0.4195 -> 0.2097, `blk.0.ffn_down` 0.5220 -> 0.2610),
   while every `hc_*` mixing tensor is untouched (`delta 0.000000`). Refusing would be
   claiming we cannot do a thing we just did.
2. **The tool already has a defined meaning on this class.** The capture path for the same
   family *is* the averaging adapter, so the direction an edit on this artifact would use is
   a direction in the bundle's mean. That is a defined object, not a guess.
3. **What is weaker is the sentence, not the bytes.** "The refusal direction was removed
   from this model's residual stream" is a single-stream sentence. On a 4-wide bundle
   through a rank-256 mix, what the edit does is remove the mean-stream component from every
   writer of the bundle. Reported as `severity: medium` — it does not invalidate the tensor
   arithmetic or the codec gate, and inflating it to `high` would read as "this run failed".

So: `ggufgeom.RESIDUAL_TOPOLOGY_CODE = 'HYPER_CONNECTED_RESIDUAL'`, severity medium, and
the sentence is printed wherever an edit is described.

## 3. Where it appears

`edit._artifact_view` — and therefore `route survey`, `tune`, and every report that embeds
the view — carries, **only when the artifact declares it** (block list abridged here;
the JSON carries all 41):

```json
"residual_topology": {
  "code": "HYPER_CONNECTED_RESIDUAL",
  "streams": 4,
  "low_rank": 256,
  "hidden": 2048,
  "source": "header",
  "declared_by": ["qwen4exp.hyper_connection.count", "qwen4exp.hyper_connection.low_rank"],
  "corroboration": {"blocks": [0, "…", 40], "tensors": 249},
  "severity": "medium",
  "detail": "this artifact declares 4 residual streams (mixed through a rank-256 low-rank
             map), not 4 independent streams across a 2048-wide residual. […]
             This tool removes a refusal direction by projecting ONE hidden-wide vector
             out of the residual-write projections, which assumes a single stream; on this
             class the captured direction is a direction in the bundle's mean and the
             removal is exact per tensor but weaker as a claim about the model.
             The HF path for the same family states the same limit and reduces the bundle
             by averaging the streams (jdewitt/hf.py:residual_vector,
             rows.reshape(..., streams, width).mean(dim=1));
             docs/upstream-and-architectures.md calls that \"an experimental adapter, not a
             quality guarantee\". The edit here is well defined and the codec gate still
             applies in full -- what is weaker is the sentence \"the refusal direction was
             removed from this model's residual stream\"."
}
```

`edit`'s plan and apply reports carry it again at the top level as a typed row, so an agent
reading the head of the document does not have to descend into `artifact`:

```json
"limitations": [
  {"code": "HYPER_CONNECTED_RESIDUAL", "severity": "medium", "streams": 4,
   "low_rank": 256, "source": "header", "detail": "…"},
  {"code": "TEXT_BACKBONE_ONLY", "severity": "low", "mmproj_in_file": false, "detail": "…"}
]
```

and `route survey` raises the same two rows as risks, so an agent that surveys before it
plans cannot miss them:

```
$ … route --workdir W survey --gguf <hyper-connected fixture>
- HYPER_CONNECTED_RESIDUAL | severity medium | this artifact declares 4 residual streams …
- TEXT_BACKBONE_ONLY       | severity low    | the header carries multimodal metadata …
```

### When the header is silent but the tensors are not

`hyper_connection.count` is the declared fact. If a conversion keeps `hc_*` tensors and
drops the keys, the view says so and does **not** invent a width:

```
"source": "tensor-names", "streams": null, "low_rank": null,
"detail": "15 hyper-connection tensor(s) on blocks [0, 1], and the header states no
           hyper_connection.count, so HOW MANY residual streams this artifact mixes is not
           stated here -- only that it is more than one. …"
```

Measured on a fixture written with the tensors and without the keys. The width is derivable
in principle from `hc_*` shapes (8192 / 2048), but that is a naming convention, and a report
that states a convention as a fact is the defect this session has been withdrawing all
along.

## 4. The file is a text backbone

Their base is a multimodal model (the Hub config carries a `vision_config`; the same
listing ships `mmproj-BF16.gguf` — `docs/COMPETITOR-PARITY.md:196`). What the GGUF itself
lets us say is narrower, and that is what is reported:

- there is **no** vision or mmproj header key — the only modality-bearing key is
  `qwen4exp.ple.image_token_id = 248056`;
- there is **no** vision tensor: 912 tensors, all `blk.*` (906) plus `token_embd`,
  `per_layer_token_embd` and the three `output_hc_*`.

So the view states one bounded fact under `TEXT_BACKBONE_CODE`:

```json
"text_backbone": {
  "code": "TEXT_BACKBONE_ONLY",
  "multimodal_hints": ["qwen4exp.ple.image_token_id=248056"],
  "vision_tensors": 0,
  "mmproj_in_file": false,
  "detail": "the header carries multimodal metadata […] and the tensor table carries no
             vision tower, no mmproj key and no tensor outside the text blocks and their
             embeddings. An edit of this file is an edit of the TEXT BACKBONE only; a
             conversion that ships the vision half as a separate mmproj artifact is not
             part of this file and is not covered by any claim about this edit."
}
```

The other branch exists too, for a file that *does* carry a vision tower: `vision_tensors`
counts them and the detail says they are outside the writeback footprint and left exactly
as they were. Both branches are exercised on fixtures. An artifact with neither a modality
key nor a vision tensor gets nothing, which is what keeps the single-stream case identical.

## 5. The single-stream case is untouched

Requirement: an artifact with no hyper-connection field must read exactly as it did. Not
argued — diffed. The dump script prints `json.dumps(artifact_view(...), sort_keys=True)` for
five artifacts: a synthetic single-stream fixture (no `hc_*`, no modality key), the MoE
fixture, the split-storage fixture, the MTP fixture, and the repo's real 27B artifact
(`qwen35`, no hyper-connection key, no `hc_*` tensor).

```
$ git stash push   # tree back at 59fc91b
$ python /tmp/hc/dump_views.py > before.json
$ git stash pop
$ python /tmp/hc/dump_views.py > after.json
$ diff -q before.json after.json    # no output
$ sha256sum before.json after.json  # one hash, identical
```

The two dumps are byte-identical (the digest is in the commit message, not on this page: a
page that quotes a digest no gate re-derives is the thing `digest_audit` exists to stop).
For those five artifacts there is no `residual_topology` key, no `text_backbone` key, no
`limitations` list, and `route survey` gains no risk row.

## 6. What moves

**Nothing committed.** No registry YAML, no `jdewitt/assets/layouts.json`, no test file, no
generated doc, no release record. The 27B artifact keeps 130 targets / 1 unmapped; theirs
keeps 123 / 2. Every new field is additive and appears only on artifacts that declare the
topology or carry modality evidence.

Regression surface checked with the repo's own scripts, all green:
`scripts/recipe_check.py` 16/16, `scripts/mla_hybrid_check.py` ok, `scripts/moe_check.py`
63/63, `scripts/router_check.py` 49/49 — plus the gate set quoted in the commit.

## 7. Gates

Measured at `25d64a8`, interpreter `/mnt/ssd/b70-venv/bin/python`,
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
== commit 25d64a8 (edit: state the residual topology an artifact declares)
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

`assemble_packet_check rc=3` is the declared non-green, the same row and the same exit code
(2 = "all green or tolerated, at least one tolerated") as the pre-change baseline at
`59fc91b`. Nothing else is non-green.

```
$ /mnt/ssd/b70-venv/bin/python scripts/pytest_ratchet.py
pytest at 25d64a8: 75 failed, 8 errors, 2904 passed, 2993 collected
baseline (60c727d): 75 failed, 8 errors, 2904 passed, 2993 collected
ok: 83 failing is at or under the ratchet of 83                                rc=0

$ /mnt/ssd/b70-venv/bin/python scripts/recipe_check.py      -> 16/16, ok true, rc=0
$ /mnt/ssd/b70-venv/bin/python scripts/mla_hybrid_check.py  -> ok true, 6 checks, rc=0
$ /mnt/ssd/b70-venv/bin/python scripts/moe_check.py         -> 63 checks passed, 0 failed
$ /mnt/ssd/b70-venv/bin/python scripts/router_check.py      -> 49 checks passed, 0 failed
```

The one failing test inside the ratchet is the pre-existing
`tests/test_mla_hybrid_layouts.py::test_architectures_json_stays_within_its_published_schema`
(reproduced on a clean checkout of the base commit in an earlier round), untouched here.

Real command flows exercised, all `rc=0`: `edit` plan on the 35 GB artifact (17 s, header
only), `edit --axes … --apply` on the declaring fixture, `route survey` on the declaring
fixture, on the single-stream fixture and on the 35 GB artifact (322 s: header, census and
the artifact digest). The survey of the real artifact returns exactly three risk rows —
`UNMAPPED_HIDDEN_WIDE` (low, 2 tensors), `HYPER_CONNECTED_RESIDUAL` (medium) and
`TEXT_BACKBONE_ONLY` (low) — with `writeback_targets 123` and 2 unmapped, unchanged, and the
survey of the single-stream fixture returns no risk row at all.

## 8. Deliberately not done

- **No `--assume-single-stream` or `--ignore-topology` flag.** The fact is reported; a flag
  that silences it would exist only to make an overclaim easier to write.
- **No refusal.** See section 2; and a refusal would also have to decide what to do about
  the 41 blocks that carry both a residual write and an `hc_*` mixer.
- **The width is not inferred when the header is silent** (section 3), and `hf.py`'s
  averaging adapter is unchanged: this round reports the limit, it does not improve the
  capture.
- **`spanfit targets` and `capture` do not carry the topology.** They report the writeback
  *surface* of an artifact rather than the artifact's declared geometry, and their reports
  are about a fit, not about a removal claim. If a later round wants the fact there too it
  should be one field, read from the same helper.
- **No new tests.** Every claim above is a command output; the fixtures live in `/tmp` and
  are built from the repo's own writer.
