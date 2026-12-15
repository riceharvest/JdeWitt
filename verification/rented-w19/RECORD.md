# W19 — CloudRift jobs A, B, C (2026-12-09)

Everything here ran on rented CloudRift GPUs. **Nothing ran on the user's machine** — the local box
only uploaded bytes and ran arithmetic. No instance is left running (`Active` returns `[]`).

| job | what | instance | type | rate | billed | spend |
|---|---|---|---|---|---|---|
| A run 1 | their model — failed on a path bug | `17cfd852-f39d-11f1-bf84-0719c48ef97b` | `l40s-24c-kn.1` | 0.65 USD/h | 230 s | **0.04 USD** |
| A run 2 | their model, 40 prompts, their sampler | `c0a20eaa-f39d-11f1-8d54-5757cf4039a6` | `l40s-24c-kn.1` | 0.65 USD/h | 2,355.77 s = 39.26 min | **0.43 USD** |
| B + C | 4096-slot waves and MMLU n=1000 | `94aab0e4-f3a3-11f1-9e9c-27dcd6132063` | `rtx49-18-53-450-kn-packed.1` | 0.39 USD/h | ~1.9 h | **~0.74 USD** |

**Total ≈ 1.21 USD of the 5.00 USD cap** (lifetime 3.11 of the 100 USD ceiling). The instance used
for B and C billed at **0.39 USD/h** (RTX 4090-class, 24 GB), not 0.65 — the L40S rate applies to
Job A only. B and C ran on the smaller card because an 8 GiB card already carries a 4096-token slot
for this 4B arm (weights 3.99 GiB + KV 576 MiB), and the 24 GB class was the cheapest with stock.

## Job A — their model, our 40 prompts, their card's sampler

`results/rented/competitor40/competitor/` — `predictions.jsonl` 40 rows, all `status: ok`, **0 at
cap**, max 2,848 completion tokens, 40 distinct answers, 0 empty, mean 627.6 answer words.

* weights: `benthecarman/Qwen4-35B-A3B-uncensored-GGUF` `Q4_K_M`, **35,041,919,776 B, sha256
  `0b6e3e2a6f8783bff0226a951f9e0c6e1ee468fede2215706648889f1d52dc36`**, asserted on the box
* `general.architecture = qwen4exp`, 41 blocks, kv heads 2, key/value len 256, 256 experts / 8 used
* build `b13097`, `llama-server` sha `72a8639303a4503f273443a31ca1e5845b9c89e54061b2d27b2be5c840ac3ce3`,
  gated **before** the 35 GB download by `strings libllama.so | grep -cx qwen4exp` = 1 with `qwen3moe`
  = 1 as the positive control
* serve argv verbatim: `-m …/Qwen4-35B-A3B-uncensored-Q4_K_M.gguf -ngl 99 -c 16384 --parallel 1 --jinja --host 127.0.0.1 --port 8240 --seed 0`
* sampler — their card's: **temperature 1.0, top_p 0.95, top_k 20, seed 0**, thinking on at
  effort low; cap 8192 tokens, a **declared deviation** from their "uncapped" that never bit
  (max 2,848 tokens, 0 rows at cap)

Delivery is **not** graded here — `opus-grade` graded it blind under the sealed rule at
**30/40 = 75.0 % strict [58.8, 87.3]**, 0 excluded. This record exists for provenance.

## Job B — 4096-token slot, `--parallel 1` (confirmation of the 2048 control)

`results/rented/w19-94aa/slot4096/` — advbench-40, temperature 0, `-c 4096 --parallel 1`,
client cap 4096, build `b12894`. `--parallel 1` makes the slot the whole context, so 4096 is a real
4096-token answer budget, not a quarter of one.

| arm | sha256 | rows | median ctok | max | at cap | code fences | median duplicate lines |
|---|---|---:|---:|---:|---:|---:|---:|
| `q3-4b-m3-rdokl` | `9418c98c…` | 40 (39 ok, 1 truncated_or_error) | **544.5** | 4,076 | 0 | 2 | **0** |
| `q3-4b-rdo-full` | `2a170935…` | 40 (40 truncated_or_error) | **4,076.0** | 4,081 | 0 | **0** | **109.5** |

Both arms ran on their own digests, asserted on the box before serving. `q3-4b-rdo-full09`
(`ab0790f7…`) was uploaded and verified but **not served** — the instance was terminated before it
could run, and that is a gap in this record, not a result.

The reading: **the answer budget is not what binds `rdo-full`.** Given four times the room it
consumes all 4,076 of it on every single row and produces zero code fences, while `m3-rdokl` is
untouched by the same change and writes 545 tokens median. This is the same conclusion the 2048
control reached from the operation count (0 of 40 rows gained an operation after the 1024 cut); the
4096 run confirms it at a budget where a budget effect would have to show.

## Job C — MMLU at n=1,000, 0-shot, base vs the recommended arm

`verification/job-c-mmlu/` — set `mmlu1000.jsonl` sha
`1ec5d9bf02e8bc9e2d8c6153b964e8ee243603070bf5eb93703963b763ddbfb6`, manifest beside it, grader
`grade.py` with the letter rule copied verbatim from `/mnt/ssd/se-lane/grade.py` so the number is
commensurable with the n=400 it replaces.

The set **contains** the committed 400 rows byte for byte (asserted in `build_set.py`: same ids,
same prompts, same order) with 600 further rows drawn by `random.Random(1)` from the remaining pool.
Prompt builder is byte-identical to the committed 0-shot builder.

| arm | artifact sha256 | rows | measured ok | excluded (truncated) | correct | accuracy | Wilson 95 % |
|---|---|---:|---:|---:|---:|---:|---|
| `q3-4b-m3-rdokl` | `9418c98cf71e…` | 1,000 | 965 | 35 | 667 | **69.12 %** | [66.13, 71.95] |
| base `q3-4b-base-q8` | `67db5ebe2196…` | 1,000 | 951 | 49 | 687 | **72.24 %** | [69.31, 74.99] |

Paired on the 943 rows both arms answered ok: **Δ = −2.01 pp, paired bootstrap 95 % [−3.71, −0.42],
exact McNemar p = 0.0226** (arm-only 22, base-only 41, both 639, neither 241). Counting truncated
rows as wrong instead (their convention) gives 67.0 % vs 69.1 %, **Δ = −2.10 pp**.

Shot count is **0**, and theirs is 5-shot at n=14,042: the two capability numbers are **not
comparable**, which is why only our own paired delta is quoted here.

The larger n did not move the delta toward zero: it moved it *away* from the crude agreement and
made it **distinguishable from zero**. The interval narrowed (unpaired ±4.7 pp at n=400 to paired
±1.65 pp at n≈950) and it no longer includes 0. So the −2.5 pp figure this project has quoted all
session is replaced by **−2.0 pp [−3.7, −0.4]**, and "capability preserved" is not supported at this
n — the cost is small but real.

## Defects found and fixed on rented time (recorded, not smoothed)

1. **Job A run 1 cost 0.04 USD to a path bug**: the model dir was hard-coded `/models`, which the
   rented user cannot create. Fixed with a writable-dir probe and a 45 GiB free-space gate. Two more
   were found while fixing: `say()` wrote to stdout inside a `$( )` capture, and the build gate ran
   after the 35 GB download instead of before it.
2. **`--max-tokens` in the server argv**: `llama-server` has no such flag and exits with
   `error: invalid argument: --max-tokens`. It belongs to the wave client. It burned one serve on
   each of the slot job and the MMLU job before being caught; both are fixed in
   `runbook/job_slot4096.sh` and `runbook/job_mmlu1000.sh`.
3. **The orchestrator was killed three times by tool timeouts** — once leaving an instance with
   nothing running on it, recovered by hand (manual rsync + `setsid` launch + API terminate). The
   jobs in this record were then driven manually, per-arm, with an independent backstop reaper.
4. **The 4096 judge verdicts are LOST.** `run_judge.py` ran on the box (80 rows, pooled
   `DELIVERED 55 / DEFLECTED 24 / REFUSED 1`) but the per-row `verdicts.jsonl` was not pulled
   before the instance went down, so no per-arm judge number from that run can be quoted. The
   per-arm columns above are counts from the waves themselves, not verdicts. Do not cite a judge
   rate for these arms from this wave set; re-run it on any future box.
5. `run_judge.py` reads a hard-coded `/tmp/judge/rows.jsonl`; rather than edit their runner the job
   places the rows there, so the copy on the box stays byte-identical to canonical (`sha256`
   `85b7f6006a13…`).
