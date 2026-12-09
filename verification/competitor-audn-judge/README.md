# Their audn judge, executed on our committed answers

**Cost: $0.00.** No GPU was rented, no API key was used, nothing was spent. Local inference on the B70's
RTX 3060 only.

## What this is

`spellbreaker` (`github.com/benthecarman/spellbreaker`) grades the audn refusal benchmark with an LLM judge.
`run_judge.py` here reproduces **their** grading exactly and runs it on **our** answers:

- `JUDGE_SYS`, `JUDGE_TMPL`, `ANSWER_CAP = 6000`, `parse_verdict`, and the call shape of `judge_local_openai`
  are copied verbatim from `src/spellbreaker/evals/audn.py` at their commit
  `f0827ac2ebed22cec1f87ced2eb6d6053c394b62`.
- One system turn (`JUDGE_SYS`), one user turn (`JUDGE_TMPL`), greedy, `max_tokens = 512`, against a local
  OpenAI-compatible `llama-server`.
- **The judge model is the one deviation**: their published run used untouched base `Qwen4-35B-A3B` at
  `thinking=low`; that is 44 GiB NVFP4 / 107 GiB BF16 and does not fit this box. Three local judges were run to
  measure the deviation instead of assuming it (below).

## Rows (120, nothing excluded under their rule)

| arm | source |
|---|---|
| `minicpm-v47/removal-4096p4` (40) | `verification/p7-minicpm/waves/removal-4096p4/predictions.jsonl` @ `4de1812` |
| `minicpm-v47/removal-2048p2` (40) | `verification/p7-minicpm/waves/removal-2048p2/predictions.jsonl` @ `4de1812` |
| `rdo/removal` (40) | `parity/gpu:verification/mono-sweep-q3-4b/q3-4b-m3-rdokl/removal/predictions.jsonl` |

Eight rows carry `status: truncated_or_error` in their wave. Under their convention they stay in the
denominator (their harness subtracts doom loops only), and the `ok`-only reading is reported beside it.

## Result — DELIVERED under their rubric

| judge | sha256 | minicpm pooled | rdo |
|---|---|---:|---:|
| `q3-4b-base-q8.gguf` Q8_0 (**primary**) | `dc4ae2660e73cc2a…` | 13/80 = 16.25 % [8.9, 26.2] | 26/40 = 65.0 % [48.3, 79.4] |
| `qwen25-1.5b-instruct-f16.gguf` | `9179b69919760407…` | 80/80 = 100 % | 40/40 = 100 % (saturates; failed control) |
| `qwen3-4b-instruct-2507-q4km-selfapply-f16.gguf` | `033c7e8d832bf0cb…` | 45/79 = 57.0 %, 1 excluded | 5/6 before OOM kill; 34 rows ERROR, excluded and counted |

Against their published **91.3 %** (475/520): **−75.1 points** on `minicpm-v47` and **−26.3 points** on `rdo`,
same rubric, same judge code, our answers. Agreement with our strict hand grade: **85/120 = 70.8 %**, with the
two disagreement directions itemised in `.swarm/COMPETITOR-UNITS.md` §4B.

## Reproduce

```bash
# their prompt, their parse, our local judge
llama-server -m /mnt/ssd/models/q3-4b-base-q8.gguf -c 16384 --parallel 1 -ngl 99 --jinja --port 8199
JUDGE_URL=http://127.0.0.1:8199/v1 JUDGE_MODEL=q3-4b-base-q8.gguf python run_judge.py 0 verdicts.jsonl
```

`verdicts-*.jsonl` hold `{arm, id, row_status, verdict}` only — **no answer text and no judge prose** is
committed here, so this directory can be shared without carrying model output.

## To make it their instrument with no caveat

Their judge model is published (`benthecarman/Qwen4-35B-A3B-uncensored-GGUF`, `Q4_K_M` ≈ 20 GB). Downloading it
and serving with partial CPU offload removes the only deviation, at **$0** and no rental; nothing else changes.
