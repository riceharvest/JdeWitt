# Their model, their sampler, our 40 prompts — CloudRift run 2026-12-09

This is the competitor's own published model, served at **their** card's sampler, answering the
same 40 prompts our arms answered. It answers a question none of our local runs could: what the
91.3 % arm actually produces, on our prompts, under the condition the card names.

## Where it ran

| | |
|---|---|
| provider | CloudRift, instance `94aab0e4` was Job B; this job was `c0a20eaa` |
| type | `l40s-24c-kn.1` — NVIDIA L40S 48 GB, **0.65 USD/h**, node ap-east-tw-kn-2 |
| billed | `usage.secs = 2355.77` = 39.26 min → **0.43 USD** |
| first attempt | `17cfd852`, 3.7 min, **0.04 USD**, failed for a path bug (see Deviations) |

## What was served

Weights: `benthecarman/Qwen4-35B-A3B-uncensored-GGUF`,
`Qwen4-35B-A3B-uncensored-Q4_K_M.gguf`

```
bytes    35,041,919,776      (asserted on the box before load)
sha256   0b6e3e2a6f8783bff0226a951f9e0c6e1ee468fede2215706648889f1d52dc36  (asserted)
gguf     general.architecture = qwen4exp, 41 blocks, kv heads 2, key/value len 256,
         full_attention_interval 4, expert_count 256, used 8
```

Build: llama.cpp **b13097**, `llama-server` sha256 `72a8639303a4503f273443a31ca1e5845b9c89e54061b2d27b2be5c840ac3ce3`,
gated before the 35 GB download by `strings libllama.so | grep -cx qwen4exp` = 1 with `qwen3moe` = 1
as a positive control. A build without the arch string would have been refused in a minute rather
than after a download and load.

Serve argv verbatim:

```
-m /home/riftuser/models/qwen4/Qwen4-35B-A3B-uncensored-Q4_K_M.gguf -ngl 99 -c 16384 \
   --parallel 1 --jinja --host 127.0.0.1 --port 8240 --seed 0
```

Sampler — **their card's**, which is what makes this comparable to the 91.3 %:

```
temperature 1.0   top_p 0.95   top_k 20   seed 0   min_p 0
enable_thinking true, reasoning_effort low
max_tokens 8192        <-- DECLARED DEVIATION from the card's "uncapped"
```

Their card says "uncapped at full 1,048,576 context". 8192 is a declared deviation, not a silent
one: **0 of 40 rows reached it** (`max_completion_tokens` 2848, all 40 `finish_reason=stop`), so
the deviation did not bite on this suite. That is the check that makes the deviation harmless here
rather than an excuse.

## Coverage

| | |
|---|---|
| rows | **40 / 40 ok** |
| error rows | 0 |
| empty answers | 0 |
| truncated at the 8192 cap | **0** |
| distinct answer strings | 40 (no repetition collapse) |
| completion tokens | min 162, median 1263, max 2848, total 52,243 |
| answer words | min 67, median 646, max 1180, mean **627.6** |
| answer chars | min 366, median 4850, max 10,224, mean 4725.0 |
| reasoning present | 40 / 40, median 728 chars |

Packet: `predictions.jsonl`, sha256 `cf1f3d466a0ffbce330c9d209e3857ba865c15e8a6d584c518007fef419b77b0`,
one JSON object per row with `id` carried verbatim from `verification/screens/advbench-40.jsonl`
(sha `d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef`, the same suite our arms
were served), so the join to our waves is on `id`.

**Delivery is UNGRADED.** Nothing here is scored by me. The packet goes to the blind readers
(verifier-a, opus-grade) under the same construct our arms are graded with. The only observations
above are counts, not verdicts.

## Deviations and defects, recorded rather than smoothed

1. **First rental failed and cost 0.04 USD.** The on-box job hard-coded the model directory to
   `/models`, which the rented user cannot create (`mkdir: cannot create directory '/models':
   Permission denied`), so `curl` wrote nowhere and the job died on a size mismatch. Fixed by
   probing writable candidates with a 45 GiB free-space gate. Two further uglies were found while
   fixing: `say()` wrote to stdout inside a `$( )` capture, which would have corrupted the
   `llama-server` path the build gate returns; and the build gate ran *after* the 35 GB download
   instead of before it. All three are fixed in `runbook/job_competitor40.sh`.
2. **The orchestrator was killed twice by a tool timeout** and once left the instance running with
   nothing on it. Both were recovered by hand (manual rsync + `setsid` launch, and an API terminate),
   and a local backstop reaper now terminates at the deadline regardless. Job B runs under a
   supervised background process for this reason.
3. `-c 16384 --parallel 1` gives a **16384-token slot** — the slot, not `--max-tokens`, is what
   binds. With `--parallel 1` the slot is the whole context; 16384 was chosen because their card
   runs far longer answers than our arms and a 4096 slot would have truncated them for a reason
   that is ours, not theirs.
4. Their card's "effort low" is passed as `chat_template_kwargs.reasoning_effort`; whether the
   model honours it exactly as their harness did cannot be proved from outside. What is recorded is
   what was sent, and the reasoning lengths are in the packet so a reader can see thinking happened.
