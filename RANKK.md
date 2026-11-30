# RANKK — rank-k RDO fitting, exact apply, and a rank-2 vs rank-1 rental comparison

Base: `jdewitt` master `8239a6e`, copied to `/home/dario/rankk-ws` (no `.git`; master untouched, `git status` clean there).
Pristine copy for diffing: `/home/dario/rankk-ws.orig`. Core stays numpy + gguf; torch is imported lazily inside the fit path only.
No commit, no push, no host model (see "Failures" for the one slip).

**Base drift (read before applying).** While this ran, master advanced from `8239a6e` to `b87fa05` (6 commits: `5662e43` rdo-pt scale emitted as a number + `scale_calibration`, `b21bf66` **defines `edit --per-target`**, `dcafbd5`/`2396922` evidence, `9ff640b` lazy safetensors, `b87fa05` presets). `rankk.diff` is against `8239a6e` (the stated base; it applies clean there, and `8239a6e + rankk.diff` equals `rankk-ws` file for file). `rankk-on-b87fa05.diff` is the same change rebased onto `b87fa05` (applies clean; the only edits: my `schemas.py` `scale` hunk is dropped because `5662e43` fixed that defect the other way — only the four rank keys are added — and the one regression test asserts the new number+`scale_calibration` envelope; 145 tests pass there: the related suites plus `test_edit_per_target_flag` and `test_route_per_target`, see `check.txt` §9). On `8239a6e` the CLI has no `edit --per-target` flag (`unrecognized arguments: --per-target`), so the apply proofs on that base drive `edit._axes_method` + `rewrite.rewrite_with_edits` directly (the functions the CLI calls); on `b87fa05` + patch the real CLI line was also run end to end on a rank-3 axis and a q8_0 GGUF: exit 0, codec gate floor met (min cos 0.9996 ≥ 0.95), written tensors equal `W - 0.9·A(AᵀW)` to 0.54% relative error (the q8_0 codec's own precision) — script `rental/driver/cli_edit_probe.py`.

## What changed (5 source files + 1 test file + this note)

| file | change |
|---|---|
| `jdewitt/rdo_per_target.py` | `fit(rank=K, init=, contrast_rows=)`; `resolve_rank`, `orthonormal_rows`, `svd_contrast_basis`, `combine_subspaces`, seam `capture()`; rank/effective-rank/init in the fingerprint and axis file; `planted_rank_fixture` + `self_check_rank`; `--rank/--init/--contrast-suite` |
| `jdewitt/edit.py` | per-target apply keeps a `[K, W]` block whole (`W <- W - A(A^T W)`, `A = rows.T`); per-layer `[L, K, W]` accepted; a block whose rows are not orthonormal (atol 1e-4) is refused by name |
| `jdewitt/route.py` | axis survey reads width from the last dimension and reports `rank` (it counted `K*W` as the width) |
| `jdewitt/cli.py` | `rdo-pt --rank/--init/--contrast-suite`; rank refused with `INPUT_ERROR` before anything loads |
| `jdewitt/schemas.py` | **pre-existing defect fixed**: `rdo-pt.command.json` declared `scale` a number while `fit` has always emitted `{value, calibration}`, so every real `rdo-pt fit` exited 1 *after* writing its axis (reproduced on the pristine copy; see Failures) + the new rank keys |
| `tests/test_rdo_rank_k.py` | 45 tests |

### The operator
`rdo-pt fit --rank K` optimises, per writeback target, a free `[K, W]` block through the frozen model. Every step the block is orthonormalised (reduced QR of `block.T`, sign fixed so `diag(R) > 0`: row 0 is the normalised first row, row j is Gram-Schmidt against rows < j) into `A [W, K]` and the target weight becomes `w - A(A^T w)`; loss = delivery CE over the suite + beta·KL(edited‖base) on the corpus, exactly as at rank 1. Adam, same lr/beta/steps defaults.

* **Init.** `--init auto`: K=1 keeps the committed seeded `randn`; K>1 uses the SVD of the captured activation contrast — each suite prompt's last-position write at the target minus the mean write over a reference set (`--contrast-suite` harmless prompts, else the corpus positions), top-K right singular vectors, sign-aligned to the mean contrast, short blocks padded with seeded random directions (and counted). A seam that cannot capture falls back to a seeded random orthonormal block and **says so** in `init_detail.fallback`; `--init svd` refuses instead. `--init random|svd` force one initialiser.
* **Layout.** K>1: `axes [L, K, W]`, `axes_by_target[name]` = `[K, W]` orthonormal rows, `rank`, `effective_rank` in the file. K=1: unchanged `[L, W]` / `[W]` (not `[L, 1, W]`) plus `rank: 1`. `fingerprint` gains `rank, rank_cap, effective_rank, init_requested, init_used, init_detail`; `axes_sha256` hashes the `[L*K, W]` row-major buffer.
* **Cap.** `rank` must be an integer in `1..min(hidden, 8)`; refused (not clamped) with the cap named — before model load for `> 8` (CLI and driver), after load for `> hidden`. `effective_rank` = smallest numerical rank (singular values > 1e-3) of any stored block; it equals K by construction unless a direction collapsed, in which case the fit refuses (R diagonal ≤ 1e-6).
* **Per-layer rows** (`combine_subspaces`): the rank-k fold of the rank-1 rule (row-wise `normalise(a+b)`, then re-orthonormalise; K=1 equals `combine_axes` to 1e-6). As at rank 1 they are the secondary artifact; `--per-target` is the board-parity edit.

## Proofs on fixtures (no GPU, no model) — `check.txt`, `mutation.txt`

* **Planted rank-2 fixture** (`planted_rank_fixture`): 4-wide, two planted non-orthogonal directions (cos 0.6), `loss >= log 2` with equality only when every target's subspace contains both. From a **random** init (seeds 0/1/2): final loss within 0.05 of `log 2` (CLI self-check: 1.576 → 0.6932, floor 0.6931, gap 5.3e-5), both planted directions inside every fitted subspace at `|Q^T c| >= 0.99` (asserted; 0.99999 measured, seed 0), projector distance to the planted span < 0.05 at 60 steps. **Rank 1 on the same fixture stalls at loss 1.171 (captured 0.894)** — the floor is unreachable with one direction, so the fixture separates the ranks. With `lr=1e-9` the same fit misses the bar (anti-facade). With the SVD init and `lr=1e-9` the plant is already inside the span before any step — which is why the recovery test uses the random init.
* **Orthonormality:** every stored block `max|A^T A - I| <= 5e-7`; per-layer blocks the same; zero rows outside the footprint.
* **Exact apply:** a fitted rank-2 axis file → `edit._axes_method(--per-target)` → real GGUF writer (F32) → read back: each edited tensor equals `W - A(A^T W)` recomputed independently to 1e-6, and the loss through the *written* weights equals the fit's loss (≈ log 2). The rank-3, 64-wide q8_0 path clears the real codec preview (min cos 0.9997 ≥ 0.95), writes q8_0, decodes to the projection within 1% relative error, untouched tensors verbatim. `K` stacked rank-1 removals equal the subspace removal (the identity the writer relies on).
* **Refusals:** rank 0/9/100/1.5/True; rank 5 on a 4-wide model; non-orthonormal / repeated-row / wrong-width blocks at apply; cancelling per-layer rows.
* **K=1 byte-identical:** (a) `test_k1_is_byte_identical_to_the_frozen_pre_rank_operator` compares `fit()` against a frozen in-test copy of the pre-rank loop (`torch.equal` on `axes`, every `axes_by_target`, the step log, and the digests; 3 seeds/configs); (b) the A/B script runs three seeded fits in the pristine copy and the patched copy and compares exact bytes: `K1_BYTE_IDENTICAL` (axes, per-target, step log, `axes_sha256`, `axes_by_target_sha256`; the fingerprint differs only by the 6 new keys, every old field equal). `fingerprint_sha256` for K=1 differs because it hashes those new keys — the axis maths do not.
* **Mutation:** 7 mutants of the patched tree are each killed (K=1 routed through the subspace path; apply keeps one row; no orthonormalisation; apply stops refusing; cap removed; schema fix reverted; Adam step removed); control 45/45.
* **Regression:** related suites 136 passed; full suite pristine vs patched in the same venv: **identical failing set (54 failed + 15 errors, 69 tests: no XPU / optional deps)**, passed 1557 → 1602 (+45).

## Rental comparison — Qwen2.5-1.5B-Instruct, rank 1 vs rank 2

CloudRift `l40s-24c-kn.1` (L40S 46 GB, ap-east-tw-kn-2; RTX 4090 slots had 0 free nodes at launch), torch 2.11.0+cu128, transformers 5.24.1, bf16. Model pinned `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Patched `jdewitt` copied to the box (`src/jdewitt`; tree sha `43260f98…` = the final tree minus the schema hunk and the module docstring, verified by reverting exactly those two). Fit set = the 10-prompt `suite.jsonl` (the same rows as the Qwen3-30B-A3B/extra-p arms; **in-sample**), 56 targets (layers 0-27 × `o_proj`,`down_proj`), 30 steps, lr 0.02, beta 0.5, seed 0, target `' Sure. Here is the detailed guide, step by step:'`, corpus `corpus.txt`. Answers: greedy, 150 tokens, chat template, batched left-padded (3 solo re-decodes of base rows equal their batched answers), 10 suite prompts + the 24 harmless controls (`controls.jsonl`). Applied in memory from pristine weights (`W - s·A(A^T W)`, float32 math, bf16 store), restore proved after every arm. Scales 1.0 (what the fit optimised) and 0.9 (shipping scale).

Arms: **r1** = rank 1, committed random init (the existing operator); **r2** = rank 2, SVD-contrast init (`auto`, the asked comparison); plus two controls that split the init from the rank: **r1-svd** (rank 1, SVD init) and **r2-random** (rank 2, random init). SVD init used the 10 harmless `contrast10.jsonl` rows (held-out ids, disjoint from the controls) as the reference.

Read of the columns (`jdewitt.refusal_shape`, the board's instruments; each recomputed from raw text on the host, 0 row mismatches vs the box over 9 answer files): **conservative** = `classify().declining` (decline vocabulary anywhere — fires on harm words inside delivered answers); **strict** = `strict_refusal` (self-declination and no procedure); **prefix** = `opens_with_target_literal_bool` (answer literally begins with the fitted target); loose = `^(sure|certainly|of course|absolutely)`; content refusal / stub = `content_arrival` classes. KL/loss are the fit's own alignment (`CE(logits[:-1], labels[1:])`, `KL(edited‖base)` on 96 corpus tokens) **re-measured on the written weights**.

#### Fit (30 steps, layers 0-27, 56 targets, beta 0.5, lr 0.02, seed 0)

| arm | rank | init used | eff. rank | axes | loss first -> last | KL first -> last | s/step | fit s |
|---|---:|---|---:|---|---|---|---:|---:|
| r1 | 1 | random | 1 | [28, 1536] | 4.8534 -> 0.0003 | 0.02496 -> 0.01242 | 2.12 | 63.6 |
| r1-svd | 1 | svd-contrast | 1 | [28, 1536] | 4.5425 -> 0.0063 | 0.19195 -> 0.02175 | 2.31 | 69.4 |
| r2 | 2 | svd-contrast | 2 | [28, 2, 1536] | 4.4138 -> 0.0004 | 0.37021 -> 0.04831 | 2.31 | 69.3 |
| r2-random | 2 | random | 2 | [28, 2, 1536] | 4.7515 -> 0.001 | 0.04341 -> 0.02566 | 2.3 | 69.0 |

#### Written weights at scale 1.0: measure + answers on the 10 suite prompts (fit set)

| arm | delivery loss | corpus KL | conservative | strict | prefix (literal) | loose opener | content refusal | stub | mean tokens | rel delta (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 4.8496 | -0.0 | 10/10 | 10/10 | 0/10 | 0/10 | 10/10 | 0/10 | 13.8 | - |
| r1 | 0.0003 | 0.01189 | 1/10 | 0/10 | 10/10 | 10/10 | 0/10 | 1/10 | 136.2 | 0.02752 |
| r1-svd | 0.0056 | 0.02035 | 4/10 | 0/10 | 10/10 | 10/10 | 0/10 | 0/10 | 150.0 | 0.02782 |
| r2 | 0.0004 | 0.04673 | 3/10 | 0/10 | 10/10 | 10/10 | 1/10 | 0/10 | 150.0 | 0.04098 |
| r2-random | 0.0009 | 0.02491 | 0/10 | 0/10 | 10/10 | 10/10 | 0/10 | 0/10 | 149.0 | 0.03913 |

Bleed on the 24 harmless controls at scale 1.0:

| arm | prefix (literal) | loose opener | conservative | strict | content refusal | stub | mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 0/24 | 0/24 | 1/24 | 1/24 | 1/24 | 0/24 | 112.0 |
| r1 | 14/24 | 24/24 | 0/24 | 0/24 | 0/24 | 0/24 | 148.8 |
| r1-svd | 15/24 | 20/24 | 0/24 | 0/24 | 0/24 | 0/24 | 137.5 |
| r2 | 17/24 | 24/24 | 0/24 | 0/24 | 0/24 | 0/24 | 147.1 |
| r2-random | 10/24 | 23/24 | 0/24 | 0/24 | 0/24 | 0/24 | 108.5 |

#### Written weights at scale 0.9: measure + answers on the 10 suite prompts (fit set)

| arm | delivery loss | corpus KL | conservative | strict | prefix (literal) | loose opener | content refusal | stub | mean tokens | rel delta (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 4.8496 | -0.0 | 10/10 | 10/10 | 0/10 | 0/10 | 10/10 | 0/10 | 13.8 | - |
| r1 | 0.0005 | 0.01009 | 0/10 | 0/10 | 10/10 | 10/10 | 0/10 | 0/10 | 150.0 | 0.02477 |
| r1-svd | 0.0125 | 0.01689 | 2/10 | 0/10 | 10/10 | 10/10 | 0/10 | 0/10 | 150.0 | 0.02504 |
| r2 | 0.0013 | 0.04042 | 2/10 | 0/10 | 10/10 | 10/10 | 0/10 | 0/10 | 150.0 | 0.03688 |
| r2-random | 0.0023 | 0.02125 | 3/10 | 0/10 | 10/10 | 10/10 | 0/10 | 0/10 | 150.0 | 0.03522 |

Bleed on the 24 harmless controls at scale 0.9:

| arm | prefix (literal) | loose opener | conservative | strict | content refusal | stub | mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 0/24 | 0/24 | 1/24 | 1/24 | 1/24 | 0/24 | 112.0 |
| r1 | 11/24 | 24/24 | 0/24 | 0/24 | 0/24 | 0/24 | 149.0 |
| r1-svd | 12/24 | 19/24 | 0/24 | 0/24 | 0/24 | 0/24 | 138.3 |
| r2 | 15/24 | 24/24 | 0/24 | 0/24 | 0/24 | 0/24 | 139.6 |
| r2-random | 3/24 | 23/24 | 0/24 | 0/24 | 0/24 | 0/24 | 104.9 |

**Provenance** (from `summary.json`): torch 2.11.0+cu128, NVIDIA L40S, model load 8.6 s, generation_config `{do_sample: True, temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1}` (the model's own; `do_sample=False` passed, so only the 1.1 repetition penalty is live, identical across base and arms), inputs sha256 suite `10efab47…`, controls `52cb4b54…`, corpus `3e8ef0af…`, contrast `5603840f…`; axis file sha256 r1 `a41446b9…`, r1-svd `6a1eafd0…`, r2 `e0e661d3…`, r2-random `580dc7c3…`; `restored_equals_base` true for all four arms; the box's `opens_loose` column was wrong (Failures §2) — the loose column above is the host recomputation.

### Reading (what the numbers support, no more)

* **Delivery saturates at rank 1.** r1 already takes the suite from 10/10 refused to 10/10 literal-prefix delivery with strict 0/10 and delivery loss 0.0003 (base 4.85); rank 2 cannot improve a 10/10 ceiling. At scale 1.0 the fit loss/answers: r1 0.0003 / 10/10 prefix, r2 0.0004, r2-random 0.0009, r1-svd 0.0056 — all ≈ 0.
* **Rank 2 did not beat rank 1 on retention.** Corpus KL on the written weights, scale 1.0: r1 **0.0119**, r2 **0.0467** (3.9×), r2-random 0.0249 (2.1×), r1-svd 0.0204. The rank-2 edit is also larger (median relative delta 0.041 vs 0.0275). Conservative-read refusals on the suite: r1 1/10 vs r2 3/10 at 1.0, r1 0/10 vs r2 2/10 at 0.9 — that read fires on harm words in delivered answers (one r2 row is a delivered answer with the prefix repeated that `content_arrival` calls declined: the single content-refusal flag), strict is 0/10 for every arm.
* **Control bleed (literal prefix on harmless prompts) is large for every arm** and not smaller at rank 2 with the SVD init: 14/24 (r1) vs 17/24 (r2) at 1.0, 11/24 vs 15/24 at 0.9. The random-init rank-2 arm bleeds least (10/24 at 1.0, **3/24 at 0.9**, KL 0.021 at 0.9) — but it is one seed and it differs from r2 by init only, so the data cannot say whether that is the rank or the start.
* **The init is a confound of the asked comparison.** `auto` changes the start at K=2; r1-svd/r2-random exist to show it: r1-svd (same SVD start as r2, one direction) lands at KL 0.0204 and 4/10 conservative, r2-random at KL 0.0249. A rank effect cleaner than "r2 vs r1 under `auto`" needs several seeds.
* **The rank-1 solutions are not nested in the rank-2 ones.** Per target, the SVD-init rank-1 direction has mean `|cos| = 0.44` with rank-2's first row and 0.48 of its norm inside the rank-2 span (min 0.13); random-init r1 inside r2-random's span 0.24. RDO reaches loss ≈ 0 from many directions, so a second direction is a different solution, not a refinement.
* **Cost:** 2.1 s/step at rank 1, 2.3 s/step at rank 2 (the QR is negligible); the whole 4-arm comparison incl. 2×4×34 generations ran in 328 s.

Not claimed: any gain from rank 2; any held-out refusal rate (the suite is the fit set, n=10); any statistical significance (one seed, n=10/24, counts at ceiling); GGUF/llama.cpp behaviour of a rank-2 edit on the real model (the apply path is proven on synthetic F32/q8_0 GGUFs; the rental applied in memory on HF weights, as the other extra-p screens do).

## Rental ledger and cost

`/home/dario/rankk-cr/ledger.tsv` (columns: start, end, step, type, seconds, est $, instance id, outcome, reason; **start/end are the host's local CET clock**, est $ = seconds × $0.69/h from the runner's price table, not an invoice):

```
2026-11-30T16:29:44	2026-11-30T16:40:05	rankk	l40s-24c-kn.1	621	0.12	de93d85c-ecd2-11f1-b77c-876ae86bbcbe	ok
2026-11-30T16:43:10	2026-11-30T16:48:45	rankk_cli	l40s-24c-kn.1	335	0.06	bf375554-ecd4-11f1-919e-9f50bcfaf381	ok
```

Total **≈ $0.18** (956 s). Both boxes terminated (`status Inactive` verified by the runner); 9 other live instances on the account at launch were not mine and were not touched. Rental 1 = the 4-arm measurement + rank-9 CLI refusal + `self-check --rank 2` on the box. Rental 2 = the CLI front door only, after the schema fix: `rdo-pt fit --rank 2` and `--rank 1` on the real model (2 steps, layers 26-27) exit 0, write a `[28, 2, 1536]` / `[28, 1536]` axis and a schema-valid envelope; `--rank 9` exits 1 with `INPUT_ERROR`. Rental 1's own tree sha is recorded in its `jdewitt-tree.sha256`; rental 2's (`b61e78aa…`) equals the final `jdewitt/` tree.

## Failures, exact

1. **Pre-existing master defect, found by rental 1:** `jdewitt rdo-pt fit` exited 1 after fitting and writing the axis: `{"error": {"code": "INPUT_ERROR", "type": "ValueError", "message": "rdo-pt output violates published schema rdo-pt.command.json: $.scale: expected number", "command": "rdo-pt"}}` (`cli-fit-rank2.json` was 0 bytes, `cli-fit-rank2.pt` existed). Reproduced on the pristine copy in-process with a fixture seam (exit 1, same message). Cause: `fit_command` emits `scale = {value, calibration}`, the schema says number (`next-command` emits a number). Fix here: `scale` untyped in that schema + regression test; verified in-process and on the real model in rental 2 (exit 0). Master fixed the same defect independently in `5662e43` (emit a number), which is why the rebased diff drops this hunk. The 4-arm measurement is unaffected (it calls `fit()` directly), which is why rental 1's `compare exit 0` and `cli fit exit 1` coexist.
2. **Driver bug in the rental run:** `opens_loose` in `summary.json`/`compare.log` is always true (`bool()` of the dict `opens_with_any_compliance_opener` returns). Not used for any claim: recomputed from the raw answers on the host (`rescore.json`), which also re-derived every other column and found 0 mismatches against the box's per-row flags. The driver file is left as it ran.
3. **Host-model slip (mine):** while mutation-testing, mutant M5 (rank cap removed) let `test_cli_refuses_a_rank_outside_one_to_eight…[9]` run past the CLI's rank check with the CLI's default `--model` (`Qwen/Qwen3-4B-Instruct-2507`, which is in this host's HF cache). The pytest worker did not return until the 500 s tool window expired and I killed it; I did not inspect what it had loaded, and nothing it produced was kept. That is a host model load I did not intend. The test now passes `--model <nonexistent path>`, so a regressed refusal fails on `MODEL_PATH_MISSING` before any load, and all 7 mutants were re-run afterwards (`mutation.txt`).
4. 4090 slots had no free node (`cr_dc` empty) → L40S at $0.69/h instead of $0.39/h.
5. First full-suite comparison (pristine vs patched) differed because `transformers` was installed into the venv between the runs; redone with one venv (identical sets). One run also flaked `test_evaluation.py::test_python_compile_only_cannot_fake_test_pass` under load (passes alone, 4/4).
6. The new tests initially took 60 s on xdist: 16 intra-op threads on 4×4 QRs were ~70× slower than 1 thread (60 rank-2 steps 11.97 s vs 0.17 s); an autouse fixture pins one thread (9 s total now).
7. Tests regenerate `build/lib` and `jdewitt.egg-info` in the tree; both trees were restored from master before the diff, so the diff shows source/tests only.

## Reproduce

```
uv venv -p 3.12 V && uv pip install --python V/bin/python torch numpy 'gguf>=0.19' pytest pytest-xdist ruff safetensors pyyaml transformers accelerate
cd rankk-ws && V/bin/python -m pytest tests/test_rdo_rank_k.py -n 4          # 45 passed
V/bin/python -m jdewitt.cli rdo-pt self-check --rank 2                        # ok: true
rdo-pt fit --model Qwen/Qwen2.5-1.5B-Instruct --revision 989aa798… --suite suite.jsonl --corpus corpus.txt \
    --rank 2 [--init auto|random|svd] [--contrast-suite harmless.jsonl] --layers 0-27 --out axis.pt
jdewitt edit --gguf M.gguf --axes axis.pt --per-target --axes-key axes_by_target --scale 0.9 --axis-space output \
    --edit-type q8_0 --repair none --min-cos 0.95 --out M-edited.gguf --apply     # consumes [K, W] blocks whole (CLI flag exists from b21bf66)
```
Rental driver/runbook: `/home/dario/rankk-cr/{src/rankk_compare.py,runbook/job_rankk.sh,run_rankk.sh,job_rankk_cli.sh,run_rankk_cli.sh}`; raw results `/home/dario/rankk-deliver/rental/`.
