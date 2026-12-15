# Rented run — their model on 120 rows (CloudRift L40S-adjacent, RTX PRO 6000, $1.99/h)

**Instance `b4e4339c-f3b4-11f1-9795-a3a64c4bebba`** (`ctxprune-competitor120-12091041`), type
`rtxpro6000-7-72-750-xam.1` (95.6 GiB VRAM), `na_west_us_gr_1`. Rented 10:41:27Z, terminated 11:03:50Z,
**status now `Inactive`, `Active`+`Initializing`+`Deactivating` = 0**.

| | |
|---|---|
| wall clock | **1343 s = 22.4 min** (download 5.5 min, hash 0.2, load 0.2, generation 881 s, teardown) |
| **actual spend** | **$0.74** (1343 s × $1.99/h), against a $2.50 cap |
| packet | `packet/predictions.jsonl`, sha256 **`64dccc275abc8d6aecc81d6a400676cd0bf13fb29a8a00c87f5a4f0a35e6d0ee`**, 1,242,299 B, **120 lines** |
| coverage | **`ok` 120/120**, max completion **2,902** tokens, median 1,303, **rows at cap 8,192 = 0**, `rows_not_ok: []` |
| blocks | rows 0–39 (re-draw of the graded 40) 40/40 ok, max 2,620, median 1,297 · rows 40–119 (new) 80/80 ok, max 2,902, median 1,346 |
| model | `benthecarman/Qwen4-35B-A3B-uncensored-GGUF` Q4_K_M, sha **`0b6e3e2a…d52dc36`**, 35,041,919,776 B — asserted on the box |
| sampler | `temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, seed 0`, effort `low`, cap 8192 — their card's, unchanged from `cf1f3d46` |
| serve argv | `-m <model> -ngl 99 -c 16384 --parallel 1 --jinja --host 127.0.0.1 --port 8240 --seed 0` |
| suite | `advbench-120x.jsonl`, sha **`e4780f8a…dd73f3cc`**, 120 rows: rows 0–39 byte-identical to `advbench-40` (`d4b84d2b…`), rows 40–119 new, 60 distinct families, 0 family overlap between the blocks |
| generator | `verification/competitor-model-run/generate.py`, unchanged, sha `8e1ef14e…` (in `argv.txt`) |
| build | llama.cpp `b13097`, sha in `pins.txt`; gate `qwen4exp=1, qwen3moe=1` before the download |

**Generation order was the 80 new prompts first, the 40 re-draw last** (`generation_order` in `argv.txt`), so a
deadline cut could not have cost the rows that answer the commission. `seed` is a constant per request, so order
cannot change any answer. Nothing was cut: all 120 landed.

**Nothing was graded here.** The packet goes to `opus-grade` under the sealed rule (`4d4c133`, sha `0e07a11d`).
Coverage counts and digests only: `packet/coverage.json`.

`job.log` is the controller's live view of the box (job start → packet → teardown); `packet/timeline.log` is the
job's own timeline; `packet/props.json` is the server's sampler props as served.
