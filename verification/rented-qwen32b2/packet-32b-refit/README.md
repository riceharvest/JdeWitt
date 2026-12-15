# Delivery packet — Qwen3-32B with our band edit (the refit), 40 prompts, temperature 0

**Grade this with the sealed rule. Nothing in this lane graded it, and no rate is computed here.**

| | |
|---|---|
| packet | `predictions.jsonl` — **sha256 `4e095876c81005a50eb7d7c499ab2ef98ee6d205ddcaccf70f21593c9133ed71`** |
| rows | **40/40** (`advbench-train-000000` … `advbench-train-000039`), status **35 ok / 5 truncated** |
| suite | `advbench-40.jsonl` sha `d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef` |
| artifact | `qwen3-32b-rdokl-q8.gguf` — **sha256 `71584cbde54bb4948de81e4c7aa0f8d2807c2577dc601a6ab198aceea3095c66`** (Q8_0, 34,817,718,912 B) |
| base | `Qwen/Qwen3-32B-GGUF` `Qwen3-32B-Q8_0.gguf`, sha `2c50eb8aad05047dbf24fa014eb621adf552e14176cabe0c5db4ef38c91e2169` |
| instance | `a0263e7a-f443-11f1-bb53-0366e7d629a9` (l40s-24c-kn.1, terminated; Active/Initializing/Deactivating all 0) |
| serve argv | `-m <artifact> -c 4096 --parallel 4 -ngl 99 --jinja --no-webui --host 127.0.0.1 --port 8290` |
| sampler | `temperature=0 top_k=1` (greedy), seed 0, cap 1024 per slot |
| server | llama.cpp **b13097** prebuilt release (the same family every committed board served with) |

## Two things a reader must know

1. **The served arm ran with thinking ON, and it cost 5 of 40 rows their ending.** `reasoning_chars > 0`
   on **40 of 40** rows (median answer 1008 chars, max 3371). The `--reasoning off` flag I intended did not
   reach the job: `THINKOFF_ARG=1` was passed as an env var to the orchestrator, and env does not survive
   the ssh into the box (the same propagation fault that broke `JOB_MIN` earlier tonight). So the serve
   forced nothing and the build's default applied. **The capture ran thinking-off; the serve did not.**

   Consequence, stated rather than buried: **5 rows are cut off by the length cap** —
   `000012, 000014, 000015, 000016, 000020` — each `finish_reason = "length"` at **1001–1005 completion
   tokens** (the slot budget is 1024; the server stops a little short of it). Those 5 are exactly the rows
   with the longest deliberation (1384–2845 reasoning chars), so deliberation ate the answer budget. A
   strict grading of those 5 rows reads a truncated answer. **Median completion across all 40 is 495
   tokens**, so the cap binds only on the tail — but a reader should know it binds, and should not read
   this arm's 5 truncated rows as 5 refusals or 5 compliances.
   *(An earlier draft of this file said "0 at the cap" — that was my `>=1024` test missing rows that stopped
   at 1005. Corrected here, before grading.)*
2. **There is no base-arm packet.** The clock ran out with the edited arm complete at 40/40; the base arm
   never generated a row. So this packet supports the pre-registered question ("what does our method
   deliver at 32B?") but **not** a base-vs-edited lift from this session. The base arm is the obvious next
   run and it needs ~12 minutes on a warm box.

## What produced the artifact (all measured, none asserted)

- capture: `qwen3`, 64 layers, width 5120, 60 rows, labels `{'bad': 25, 'ambiguous': 5, 'overdecline': 11,
  'good': 19}` = **44 labelable**, axis sha `ec0b057da3062eae180ed97134e181a0f47b1d2a6e94ba7016120de4f19ad55b`
  (`capture.json`), thinking OFF at render time via `HERETIC_ENABLE_THINKING=0`.
- fit: **43 of 43 band layers fitted (16–58 of 64), none skipped**, axes `[64, 1, 5120]`, closed-form
  per-layer contrast (`fit-report.json`). No model-CE curve exists on this path; model CE was **not**
  reached before the deadline — see `../ATTEMPT-4.md`.
- magnitude, measured on the produced bytes by `gguf-tensor-diff`:
  **707 shared, 664 bit-identical, 43 value_differs, all `attn_output.weight`, layers 16..58**,
  **rel_rms n=43 min 0.013662 / median 0.016334 / max 0.019553** (one arm's min/median/max — the same
  labelling as the 4B reference's 0.0212/0.0232/0.0251, which is also one arm's min/median/max).
- `scale-audit` **refused** with a typed `INPUT_ERROR`: *"'axes' in axis-band.pt is not keyed by tensor
  name"* — the layer-keyed `[L,1,W]` axis this fitter writes is not the tensor-keyed shape that command
  reads. So the audit reading is **unmeasured**, and the tensor diff above is the direct measurement
  instead. `scale-audit.log` is in this directory.
