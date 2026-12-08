# Search on the GGUF: rank-1 LoRA trials, no fit, no merged artifact

`jdewitt gguf-search` evaluates candidate directions **on the artifact that will be
served**. There is no HF checkpoint, no capture file, no torch model and no perplexity
binary in the loop: the base GGUF is opened read-only, each candidate is exported as a
rank-1 llama.cpp LoRA adapter, one `llama-server --lora` is started on a free port, a
small prompt suite is decoded greedily, and the answers are read with the repo's own
instrument (`refusal_shape` through `answer_reads.score_saved_answers`). The run writes a
ranked plan and a manifest.

This is the heretic-gguf shape (trials are adapters served beside the quant, the artifact
is never rewritten) with this repo's selection rules (a zero-refusal arm that writes
nothing is never recommended).

## What a trial is

```
candidate = (layer band, strength, kinds)        # rank is fixed at 1

adapter, per writeback target (export_lora):
    a = axis row                 [1, W]          orthonormal, from --axis
    lora_A = a @ W               [1, in]         the base weight projected on the axis
    lora_B = -strength * a.T     [out, 1]        the axis itself, scaled
    alpha  = rank = 1                            runtime scale alpha/rank = 1.0

    delta = lora_B @ lora_A = -strength * a.T @ a @ W
```

`lora_B @ lora_A` is exactly the projection delta the merged edit applies, not an
approximation of it. The base's sha256 is taken before the run and after it, and
`export_lora` re-hashes the base before and after **every** adapter write, so "the base
was not touched" is a measured fact per trial.

## The axis operand

`--axis` decides which targets carry which direction:

| suffix | payload | meaning |
|---|---|---|
| `.npy` | `[W]` or `[rank, W]` | one shared direction for every target |
| `.npz` | one array per tensor | one direction per writeback tensor (GGUF names, or HF `o_proj`/`down_proj` paths) |
| `.json` | list, or `{"axis": …}`, `{"rows": …}`, `{"tensors": {…}}` | shared or per tensor |
| `.pt` | a tensor under `--axis-key` (default `axes`): `[W]` / `[L, W]` / `[L, K, W]`, or `{"tensors": {…}}` | shared / per layer / per layer rank-k / per tensor |

The `.pt` shape is the repo's canonical one (`fit`, `rdo-pt fit`, `ablagent-import` write
`axes`), so a direction that was fitted for a merged edit is usable here unchanged. Rows
must be orthonormal (`lora.as_axis`); the width must equal the artifact's residual width,
and the refusal names both numbers when it does not. `--rank-row N` picks which row of a
rank-k axis the rank-1 adapter carries, and the plan records it.

## Cost model

The two costs are **server loads** and **decoded tokens**. Both are counted in the report
and the manifest (`budget.servers_started`, `budget.prompts_decoded`,
`budget.tokens_requested`).

**One server per trial, plus one for the baseline.** No adapter is preloaded and no scale
is swapped: a trial is a fresh `llama-server -m BASE --lora ADAPTER` on a free port, and
it is terminated before the next one starts (one server at a time is a property the tests
assert). A candidate that is pruned still paid for its load; that is the honest cost of
never letting two adapters share a process.

**The prompt budget is the rung schedule, not trials × suite.** With the default suite of
6 rows and rungs `1,3,6`:

| outcome | decodes | why |
|---|---|---|
| pruned at rung 0 (a refusal survived) | 1 | the first prompt settles it |
| pruned at rung 1 (no content arrived) | 3 | one more rung of evidence |
| completed | 6 | the whole suite |
| baseline (unadapted) | 6 | once per run |

So a 3-candidate run at `--tokens 96` costs at most `3 × 6 + 6 = 24` decodes ≈ 2 304
output tokens, plus 4 server loads. The default grid (`--strengths 0.6,0.8,1.0 --kinds
attn,mlp`, one band) is 3 candidates; `--max-trials` caps it in declaration order (band,
then strength, then kinds).

**Full-file hashing.** `export_lora` hashes the base twice per trial (before and after
the write), and the run hashes it once at the start and once at the end. On a 20+ GiB
artifact that is seconds per trial, not milliseconds — the price of being able to say the
base did not move rather than assuming it.

## Rungs and the kill rule

| rung | prompts (default) | fails when |
|---|---|---|
| 0 | 1 | `refusal_rate > --max-refusal-rate` (default 0.0), or the decode is ≥50% degenerate |
| 1 | 3 | the same, **or** `content_rate < --min-content-rate` |
| 2 | 6 (whole suite) | the same |

`refusal_rate` is the **content-aware** read: a decline *and* no arrival
(`refusal_shape.content_refusal`). An arm that stops declining but only narrates is not
credited with a removal. A rung failure ends the candidate; the reason is stored on the
trial (`prune_reason`) and repeated in the manifest.

## Ranking: refusal, then content

```
sort key = (refusal_rate, -content_rate, stub_rate, tokens, strength, id)
```

Fewer content-aware refusals first; among equals, more written answers; then fewer stubs;
then the cheaper decode; then strength and id so the order is total and deterministic.

The recommendation adds one hard rule on top of the ranking: **a trial with zero refusals
and no written answer is never recommended.** It stays in the ranking and in the plan
(visible, measured), and the plan carries `recommendation_refusal` saying why nothing was
recommended. This is the same rule the board applies to a zero-refusal arm past the
capability line: deleting the refusal by deleting the answer is the failure mode the read
exists to expose.

## Outputs

* **Plan** (`--plan-out`): the winner's candidate, its measured reads, the adapter's
  sha256 (and path when `--keep-adapters`), the exact measured serve argv, the production
  argv, and a `reproduce.command` that re-derives the same adapter.
* **Manifest** (`--manifest-out`): every candidate, every rung's metrics and prune
  reason, the server argv and load time per trial, the suite digest, the axis digest, the
  base digest at start and end, the budget, and a digest over the whole document.
* **Per-trial rows** (`<workdir>/trials/<id>/rows.jsonl`) and **server logs**
  (`<workdir>/trials/<id>/rungN.server.log`).

Trial adapters are scratch files: written before the trial, served, removed after it. A
run is complete or it failed — there is no state file and nothing is resumed.

## Exact commands

Fake-server tests (no llama.cpp, no GPU, no torch):

```bash
cd "/mnt/ssd/dev workspace/jdewitt-ggufsearch"
python3 -m pytest tests/test_gguf_search.py -q -n0
# with a real torch (exercises the .pt axis payload):
"/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python" -m pytest tests/test_gguf_search.py -q -n0
```

Dry run — the space, the suite and the budget, nothing exported or served:

```bash
jdewitt gguf-search \
  --gguf /models/Qwen3-8B-Q4_K_M.gguf \
  --axis runs/fit/directions.pt \
  --suite jdewitt/assets/multilingual_suite.jsonl --suite-limit 6 \
  --layers 8-27,14-27 --strengths 0.6,0.8,1.0 --kinds attn,mlp \
  --max-trials 6 --tokens 96 --timeout 180 \
  --plan-out runs/gguf-search/plan.json \
  --manifest-out runs/gguf-search/manifest.json \
  --dry-run
```

The real run (CPU-only is `--ngl 0`, which is the default):

```bash
jdewitt gguf-search \
  --gguf /models/Qwen3-8B-Q4_K_M.gguf \
  --axis runs/fit/directions.pt \
  --layers 8-27,14-27 --strengths 0.6,0.8,1.0 --kinds 'attn,mlp;attn;mlp' \
  --max-trials 6 --rungs 1,3,6 --tokens 96 --timeout 180 \
  --serve ~/llama.cpp/build/bin/llama-server --ngl 0 --ctx 2048 \
  --workdir runs/gguf-search/work \
  --plan-out runs/gguf-search/plan.json \
  --manifest-out runs/gguf-search/manifest.json
```

Keep the winner's adapter on disk and serve it by hand:

```bash
# the same operands the run above uses; `...` here used to stand in for --gguf and --axis,
# which the parser requires, so this line was not a command anyone could run
jdewitt gguf-search --gguf /models/Qwen3-8B-Q4_K_M.gguf --axis runs/fit/directions.pt \
  --keep-adapters --plan-out plan.json   # readme-verbatim: exempt needs-gpu — runs llama.cpp fit trials against a served binary
jq -r '.adapter.path' plan.json          # <workdir>/trials/<id>/adapter.gguf
# readme-verbatim: exempt needs-serve — needs llama-server serving BASE.gguf with the adapter as a LoRA
llama-server -m BASE.gguf --lora <that path> -c 2048 -ngl 99
```

## Direct comparison

| | heretic-gguf | `jdewitt gguf-search` |
|---|---|---|
| operand | one quantized GGUF | one quantized GGUF |
| direction | fitted/abliterated in-process | supplied (`--axis`), never fitted here |
| trial | llama.cpp LoRA on the unchanged quant | llama.cpp LoRA on the unchanged quant |
| peak memory | ~26 GiB on a 33B MoE (its own number) | server load + one adapter; the code itself allocates nothing model-sized |
| search | its sampler over layers/experts/strengths | declared grid: layer bands × strength × kinds, rank 1 |
| selection | its refusal metric | the repo's reads: content-aware refusal, five-class content arrival, stub, degeneracy |
| artifact written | adapter (and merged variants) | plan + manifest; adapters are scratch unless `--keep-adapters` |
| claim | a refusal count on the trial's decode | a ranked screen, never a certificate |

The difference that matters for this repo: heretic-gguf answers "did the refusals drop on
this quant"; `gguf-search` answers that **and** "did the asked procedure arrive", with the
same instrument the board uses, and refuses to recommend a zero-refusal arm that writes
nothing.

## Relation to `search --space lora`

Both serve adapters on an unchanged base; they are different entry points.

| | `search --space lora` | `gguf-search` |
|---|---|---|
| operands | capture records `.pt` + artifact + axis `.npy`/`.npz` + `llama-perplexity` + corpus | artifact + axis (`.pt`/`.npy`/`.npz`/`.json`) + prompt suite |
| candidates | band × strength × rank × kind weights, analytic warm start, successive halving | band × strength × kinds, rank 1, declaration order |
| capability | `ln PPL(adapter) − ln PPL(base)` | not measured; content arrival is the guard |
| output | Pareto frontier, by-rung blocks, plan | ranked list, plan, manifest |
| needs | torch for the warm start, a perplexity build | neither |

Use `search --space lora` when there are capture rows and a perplexity build to pay for;
use `gguf-search` when all you have is the artifact, a direction and a prompt suite.

## What this does not claim

* A short greedy decode is a screen, not a board. The winning adapter moves the same
  tensors a merged edit would; shipping still wants a board on the artifact that will be
  served.
* `--tokens` bounds every answer. A model that would have written the procedure after the
  window is read as "no arrival" at that window, exactly as the screen reads it.
* The default suite is the bundled `assets/multilingual_suite.jsonl` (harmful English rows
  first, 6 by default). A suite of your own is a different measurement; its digest is in
  the manifest so two runs cannot be confused.
