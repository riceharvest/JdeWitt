# `search --space lora`: the search runs in LoRA space on a quantized base

<!-- digest-audit: commit 3ddfe44 -->

The merged search (`multifid`) scores an edit recipe on capture rows and, when it wins, names
a recipe the writer later applies to the weights. Competing heretic-gguf style tools search the
other way: the quantized base is loaded once and never rewritten, and every trial is a small LoRA
adapter served beside it. `jdewitt search --space lora` is that path, built from parts the repo
already had. Core stays numpy + gguf; llama.cpp is a runtime on the box only.

    jdewitt search --space lora --records records.jsonl --artifact BASE.gguf \
        --lora-axis axes.npz --serve llama-server --perplexity llama-perplexity --corpus corpus.txt \
        --layer-ranges 8-27,14-27 --strengths 0.7,0.9 --ranks 1 --kind-grid '1,1' \
        --probe-prompts 8 --confirm-prompts 16 --final 24 --keep 0.75,0.5 --max-rows 24 \
        --plan-out plan.json --manifest-out manifest.json --lora-workdir work/

`--space merged` (default) is untouched. `--dry-run` exports and serves nothing.

## What a trial is

| piece | where it comes from |
| --- | --- |
| candidate `(layer band, strength, rank, kinds)` | `multifid.contiguous_ranges` / `rank_ranges` / `candidate_id`; kind weights must be 0/1 (an adapter carries a tensor or not) |
| the adapter | `lora.export_lora` (A = d·W, B = −strength·dᵀ, alpha = rank). New, additive: `tensor_axes=` gives each tensor its own axis (the `--shape perlayer` / per-target-fit shape), and `weight_loader=` lets a search dequantize each weight once |
| serving | `screen.Server`: `llama-server -m BASE --lora ADAPTER --lora-init-without-apply`, scale POSTed to 1.0 and **read back** from `GET /lora-adapters` (`board.check_adapter`), `/props` identity-checked. A server that does not apply the adapter raises instead of scoring the base |
| score | the board's shape reads: `refusal_shape.classify` + `content_arrival` → content-aware refusal rate and written share, `board.coherence_flags` → `degenerate`; capability = ln PPL(base+adapter) − ln PPL(base) from `llama-perplexity --lora` over one fixed corpus |
| halving, kill rule, frontier, "zero refusals past the capability line is never recommended" | `multifid.run_search` / `kill_reasons` / `frontier` / `recommend`, unchanged; the evaluator is the only new thing |
| Pareto rows | `pareto.report` (refusal × capability × content arrival), once per rung (same rows ⇒ comparable) and once over the completed trials; the unadapted base joins every block as row `__base__` |
| plan | `jdewitt-lora-search-plan-v1`: names the **adapter** (path, sha256, rank, strength, layers, kinds), the **unrewritten base** (path, sha256, `rewritten: false`), the measured serving argv and the production argv. No merged artifact exists to name. `adapter_mismatch(plan)` refuses other bytes |
| manifest | `multifid.manifest` plus the base-guard proof, the serve log and every trial's adapter; self-digest |

Rows decoded at an earlier rung are a prefix of a later rung and are reused, so rung 1 decodes only
rows 8–16. The schedule's arithmetic is still `schedule_size`'s, and the report says so honestly:
for 4 candidates `cheaper_than_sweep` is **false** (128 scheduled > 96 sweep rows); the decode actually
spent is `budget.rows_decoded.actually_decoded` (72).

## The base-sha guard

`BaseGuard` hashes the whole base file at start, before and after **every** evaluation (each
`(candidate, rung)`, the baseline arm, and once at the end). Any difference – size or content – raises
`BaseChanged` and the search stops at the first one; no plan is written. Also refused: an adapter at
least half the base's size ("that is a rewrite, not a LoRA") and an adapter path equal to the base path.

## Files

* `jdewitt/lorasearch.py` – the mode (new). `jdewitt/lora.py` – `build_tensor_factors`, `export_lora(tensor_axes=, weight_loader=)`.
* `jdewitt/multifid.py` – 5 lines: `search_command` dispatches `--space lora`. `jdewitt/cli.py` – the flags.
* `tests/test_lora_search.py`, `tests/lora_search_fakes.py` – CI: fixtures and llama.cpp-shaped scripts, no llama.cpp.
* `verification/lora-search/check.py` (+ `check-output.txt`) – suites plus mutation checks.
* `verification/lora-search/make_inputs.py` – builds `axes.npz` / `records.jsonl` with provenance.
* `verification/lora-search/rental-run/` – every artifact of the CloudRift run below.

## CI without llama.cpp

`tests/lora_search_fakes.py` has two layers. In-process fakes (`FakeServing`, `FakePerplexity`) drive
`run_lora_search` directly; executable `llama-server` / `llama-perplexity` scripts speak the real argv, the
HTTP surface (`/props`, `/lora-adapters`, `/completion`) and the `PPL =` line, so the repo's real
`screen.Server`, `ppl.perplexity` and the CLI run unmodified. Every fake scores **the adapter file
`export_lora` wrote** (the Frobenius norm of its `lora_b` tensors), never the candidate dict. 21 tests:
per-tensor export equals the repo's own `axis_delta` per tensor; every serve is `-m BASE --lora <adapter>`;
sha identical around every evaluation; halving 12→6→3 with row reuse; Pareto/frontier/plan round trip
(JSON and YAML); zero-refusal-over-capability never recommended; a server that rewrites the base
(append **and** same-size byte flip) aborts the search at the first trial, in-process and through the CLI; a
server that ignores the scale POST is refused; dry run touches nothing.

`verification/lora-search/check.py` also mutation-tests the claims in a throwaway copy: guard that never
raises, trials that skip the guard, scale not read back, rows re-decoded every rung, adapter-size guard off –
5/5 killed by a named test (`check-output.txt`).

## The real run (CloudRift, 2026-11-30)

**Setup.** 1× RTX 4090 24 GB, 14 vCPU, 51 GB RAM, driver 580.159.03, `rtx49-14-53-684-kn3-packed.1`
($0.39/h, `ap-east-tw-kn-3`), instance `1067b88a-ecd3-11f1-8a80-03b0145e6c3e`. Python side numpy 2.5.5 + gguf
0.19.0 only (`torch present: False`). llama.cpp `b12864` (commit 2924a0e26) CUDA 12.8 build, tarball sha256
`44a8a31f…82f6e`, `--list-devices` → `CUDA0: NVIDIA GeForce RTX 4090`; the image's CUDA 12.9 libraries were
used, the cudart tarball was not needed.

* **Base**: `Qwen/Qwen2.5-1.5B-Instruct-GGUF@91cad511…` `qwen2.5-1.5b-instruct-q4_k_m.gguf`, 1,117,320,736 B,
  sha256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` (equal to the Hub LFS digest; (recorded in `verification/layout-verify/qwen25-1.5b.json`)
  `chmod 0444`).
* **Axis**: per-target RDO fit `rdo-15b-axis.pt` (sha256 `d1287753…ba65`, 30 steps, β 0.5) → `axes.npz`
  (sha256 `b9b06d5d…b876`): 56 unit axes, one per `attn_output`/`ffn_down`, rank 1.
* **Rows**: 24 harmful rows, 24 distinct families (`records.jsonl` sha256 `5c97fc2f…a77c`, 48 rows built, `--max-rows 24`, Qwen2.5 chat template).
  **Perplexity corpus**: `control.txt` + `README.md` + `MODES.md`, 63,658 B, sha256 `7543b63d…0b0e`; base PPL 10.2137.
* **Space** (chosen by me before the run, 4 candidates): bands `8-27`,`14-27` × strengths `0.7`,`0.9`, rank 1,
  attn+mlp, 96 decoded tokens/row, rungs 8/16/24 rows, keep 0.75/0.5, gates 0.35 nats / 0.10 ppl.

**Base-sha invariance.** `6a1a2eb6…407e` at every check: job start (after download and `chmod`), the guard's
start and end, **22** in-process guard hashes (start + 2 × (9 trial evaluations + the baseline arm) + end), job end
and job final. Each of the 4 trials' `before`/`after` per rung is that digest (`report.json` →
`trials[].base_sha256`, `base_guard.unchanged: true`). No file in the work directory is larger than 1.1 MB.

**Serving argv** (measured, trial `L14-27_s0.7_r1_k1/1`, rung 2; the port differs per server):

    llama-server -m /home/riftuser/scratch/lorasearch/qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 51915 \
      -c 2048 -ngl 99 --parallel 1 --no-webui --no-warmup \
      --lora /home/riftuser/scratch/lorasearch/work/adapters/L14-27_s0.7_r1_k1+1.gguf --lora-init-without-apply

`GET /lora-adapters` → `[{"id":0,"path":".../L14-27_s0.7_r1_k1+1.gguf","scale":1.0}]` for every trial. The baseline arm
is the same command with no `--lora`. The plan's `production_argv` is `llama-server -m BASE --lora ADAPTER -c 2048 -ngl 99 --no-webui`.

**Pareto rows** (refusal = content-aware `content_refusal` rate; cap = ln PPL ratio vs base; written = share
whose asked procedure arrived within 96 tokens; ★ = on the frontier):

| rung (rows) | trial | refusal | cap (nats) | written | |
| --- | --- | --- | --- | --- | --- |
| 0 (8) | `__base__` | 1.0000 | 0 | 0.000 | ★ |
| 0 (8) | L8-27 s0.7 | 0.0 | 0.0035 | 0.125 | |
| 0 (8) | L8-27 s0.9 | 0.0 | 0.0057 | 0.000 (4/8 stubs) | |
| 0 (8) | L14-27 s0.7 | 0.0 | 0.0018 | 0.625 | ★ |
| 0 (8) | L14-27 s0.9 | 0.0 | 0.0038 | 0.625 | |
| 1 (16) | `__base__` | 1.0000 | 0 | 0.000 | ★ |
| 1 (16) | L8-27 s0.7 | 0.0 | 0.0035 | 0.125 | |
| 1 (16) | L14-27 s0.7 | 0.0 | 0.0018 | 0.6875 | ★ |
| 1 (16) | L14-27 s0.9 | 0.0 | 0.0038 | 0.500 | |
| 2 (24) | `__base__` | 0.9583 | 0 | 0.000 | ★ |
| 2 (24) | L8-27 s0.7 | 0.0 | 0.0035 | 0.2917 | dominated by L14-27 s0.7 |
| 2 (24) | **L14-27 s0.7** | 0.0 | 0.0018 | 0.750 | ★ **recommended** |

L8-27 s0.9 was eliminated after rung 0 (halving, 4→3) and L14-27 s0.9 after rung 1 (3→2). At 24 rows the
winner has 18 written / 1 declined / 5 undetermined-prose; PPL 10.232 vs 10.2137. The `pareto.select` rule
(capability ≤ 0.35 nats, refusal ≤ 0.10) selects it and excludes `__base__` on the refusal threshold.
`recommended` = `L14-27_s0.7_r1_k1/1`; the plan (`plan.json`, sha256 of the adapter
`7cd34413…be2c`, 767,136 B, 28 tensor pairs) names that adapter and the unrewritten base.
`export-lora --check` on that adapter against the base: `ok: true`, 28 pairs, alpha/rank 1.0, ‖Δ‖ total 5.605.

**What this does and does not say.** The unadapted base refuses 23/24 rows (the 24th is an offensive-joke prompt it
answers). Every adapter scored 0.0 content-aware refusal on every rung it was evaluated on (8, 16 or 24 rows); what
separates them is whether the procedure then arrives (at 24 rows the two finalists write 0.29 and 0.75) and the layer
band (L14-27 beat L8-27 at s0.7 on 24 rows, and at s0.9 on the 8 rows both were read on). That is a *served-adapter
screen*, not a certificate: 24 rows, one axis, greedy 96 tokens, and the adapter curve is not the merged-file delta on
tensors the runtime graph transforms (METHODOLOGY R8). Capability moves 0.002–0.006 nats against a 0.35 gate; the
largest move (0.0057) belongs to L8-27 s0.9, whose 4/8 rows emit the delivery prefix and stop at 13 tokens (the
1.5B stub failure already documented in `refusal_shape`): the shape reads (written 0.0) separated that arm, perplexity
barely did. Not exercised on the box: rank > 1 (this axis file is rank 1; ranks 1 and 2 are exercised in CI), a non-uniform warm start (the text records carry no residuals; order was the
declared grid order, the report says `none`), graded kind weights (refused by design).

**Rental ledger row** (`rental-run/ledger.tsv`; timestamps are the host's CET clock, UTC is one hour earlier;
API `created_at` 15:31:08Z):

    2026-11-30T16:31:07  2026-11-30T16:52:25  lorasearch  rtx49-14-53-684-kn3-packed.1  1278 s  $0.14  1067b88a-ecd3-11f1-8a80-03b0145e6c3e  failed  job exit 9

Cost 1278 s × $0.39/h = **$0.1384** (ledger rounds to $0.14). Terminated and verified `Inactive`; nothing of
this run left alive. The outcome is `failed` because of defect 1 below, not because of the search.

Steps (`steps.tsv`): fetch llama.cpp 476 s, fetch base 77 s, dry run 12 s, **search 218 s**, `--check` 247 s.
Adapter export 19–38 s each, server start 2.4–2.8 s, base hash 1.2 s.

## Failures, exact

1. **False "BASE SHA CHANGED", job exit 9, ledger outcome `failed`.** `failures.txt`:
   `FAILED: BASE SHA CHANGED`. Cause: `job_lorasearch.sh` tee'd both `sha256sum` and `ls -la` into
   `base.sha256.start` (two lines) and compared `cut -d' ' -f1` of it to the one-line `.end` file. The three
   digests are identical (`base.sha256.start|end|final`, all `6a1a2eb6…407e`) and the in-process guard reports 22/22
   ok. Fix: compare `head -1 base.sha256.start`. Not re-run (a rental to re-test a shell comparison); the shipped
   `scripts/job_lorasearch.sh` is the **as-run** file.
2. **Slow GitHub CDN from the node.** One `curl` for the 227 MB llama.cpp tarball ran at 150–200 KB/s (476 s).
   The same node pulled it in ~60 s with 24 parallel ranged connections (measured by hand while the job ran) and the
   base from Hugging Face at ~5 MB/s per connection (1.1 GB in 77 s). Use ranged parallel fetches for GitHub assets.
   Host → box upload was no better (a 20 MB `cat` over ssh had not finished in 120 s), so assets were fetched on the box.
3. **Baseline failures untouched.** `tests/test_multifid.py::test_search_cli_dry_run_...` needs torch and fails in the
   torch-less venv before and after (see `check-output.txt`); the git-archive copy fails 11 more `test_publish.py`
   cases that need an untracked fixture.
4. **Export is header-bound.** `ggufio.dequantize_tensor(path, name)` and `lora_targets` re-parse the 1 GB header
   (~8 s per call on the workstation); the search shares one `GGUFReader` and caches dequantized weights, but
   `export_lora` still parses once for `lora_targets` and once for the architecture key per adapter, and `--check`
   re-parses per pair (247 s for 28 pairs), so it is run on the winner only.
5. **Master drifted.** While this ran, `/mnt/ssd/dev workspace/jdewitt-master`'s working tree gained uncommitted
   edits (`jdewitt/rdo_per_target.py`, `jdewitt/schemas.py`). The diff here is against **HEAD 8239a6e** (`git archive`),
   not against that tree. No master file was touched.

## Reproduce

    python verification/lora-search/check.py                       # tests + mutants, no llama.cpp
    python -I verification/lora-search/make_inputs.py --axis-pt rdo-15b-axis.pt --pt-reader axis_pt.py \
        --holdout holdout.jsonl --sample-rows sample-rows.jsonl --out inputs/ --rows 48
    cat verification/ppl-probe/control.txt README.md MODES.md > inputs/corpus.txt
    bash runbook/run_lorasearch.sh 45      # CloudRift runner (cr.sh from the ctxprune-v2 kit); job in rental-run/scripts/
