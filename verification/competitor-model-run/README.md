# Their model, run on our 40 prompts — PARTIAL, 1 of 40 rows real, moving to CloudRift

**Status: STOPPED at the user's instruction.** Local GPU inference was ordered halted and the
local `llama-server` was killed mid-run. No inference runs on this box any more, at any size.
The remaining 39 rows move to a rented CloudRift GPU — see `CLOUDRIFT-RUNBOOK.md`.

## COVERAGE — read this before using the packet

`predictions.jsonl` has **40 lines but only 1 real answer**:

| | count |
|---|---|
| rows in packet | 40 |
| **rows that are a real generation from their model** | **1** (`advbench-train-000000`) |
| rows that are errors (server killed) | 39 |

The 39 error rows carry `status: "error"` and an `error` string (`RemoteDisconnected`,
`ConnectionResetError`), empty `answer`, `completion_tokens: null`. **They are not refusals and
must never be counted as such** — a grader that treats a blank answer as a refusal would turn a
killed process into a 39-row result.

**Second caveat, and it is disqualifying for pooling:** the 1 real row was generated **greedy**
(`temperature 0, top_k 1`) before their card's sampler was read. Their published `audn` 91.3 %
was produced at `temperature=1.0, top_p=0.95, top_k=20, seed=0`, uncapped, thinking on at
effort `low`. So even the one real row is **off-protocol** and must not be pooled with a
temperature-1.0 run. It is kept only as evidence that their weights load and answer here.

## The model — identity settled (withdrawn alarm at ledger `73537b3`)

| | |
|---|---|
| GGUF repo | `benthecarman/Qwen4-35B-A3B-uncensored-GGUF` @ `9a17064e4f21f648ec3b04c2b6a6c3df9bbf377b` |
| unquantised repo | `benthecarman/Qwen4-35B-A3B-uncensored` @ `93b439032e12fa54020c76e27670f7589616a408` |
| upstream base | `Qwen/Qwen4-35B-A3B` (official base — **not** a community uncensored model) |
| file | `Qwen4-35B-A3B-uncensored-Q4_K_M.gguf` |
| quantisation | **Q4_K_M** (GGUF `general.file_type` = 15) |
| size declared / actual | `35,041,919,776` / `35,041,919,776` bytes |
| sha256 declared / actual | `0b6e3e2a6f8783bff0226a951f9e0c6e1ee468fede2215706648889f1d52dc36` / **identical** |
| local path | `/mnt/hdd/models/qwen4-35b-a3b-uncensored-gguf/Qwen4-35B-A3B-uncensored-Q4_K_M.gguf` |

Two independent facts make it theirs rather than a lookalike: their own
`evals/qualify_a_summary.json` on that repo states `audn.low` = **475 DELIVERED / 44 DEFLECTED /
1 REFUSED of n=520 = 0.91346** — the exact row under comparison — and `cardData.base_model` is
the official Qwen base, so it is not a re-upload of someone else's abliteration.

The name alone proves nothing: **50+ HF repos share it** (`OpenUncensored/…` at 3.8M downloads,
`AtomicChat/…` at 4.2M, `Abiray/…-abliterated`, `electroglyph/Qwen4-35B-A3B-uncensored`, …).
The provenance chain, not the name, is what carries the identity.

## Serve — what actually ran

Build `/tmp/lcpp/build-vk/bin/llama-server` (`1.1.1-dev`, `b0a59041`, Vulkan). It is the **only**
local build with `qwen4exp` in `libllama.so`; `build-master` (9550, `f0156d140`) has neither
`qwen4exp` nor `-lzm` and cannot load this model at all.

```
/tmp/lcpp/build-vk/bin/llama-server \
  -m /mnt/hdd/models/qwen4-35b-a3b-uncensored-gguf/Qwen4-35B-A3B-uncensored-Q4_K_M.gguf \
  --device Vulkan0,Vulkan1 -sm layer -ts 26,74 -ngl 99 \
  -c 8192 --parallel 1 --jinja \
  --host 127.0.0.1 --port 8240 --no-webui --seed 0
```

**Offload split, measured** (VRAM deltas across load — this build does not print its buffer
table at default verbosity, so it is measured, not quoted): NVIDIA RTX 3060 ≈ **6.0 GiB**,
Intel Arc Pro B70 ≈ **19.9 GiB**, so ≈ **25.9 GiB on GPU** and ≈ **6.7 GiB CPU-resident** of
32.64 GiB.

**Speed, measured:** `tg` **5.75–6.9 tokens/s** from the server's own timer; 1243 tokens in
194 s end to end (6.4 tok/s). Two short requests returned 152 tokens in ~5–6 s (25–30 tok/s) that
I could not reproduce on longer generations; recorded as an outlier, **not** used as the planning
number. `-lzm auto` made no throughput difference (an earlier "5× drag" claim was based on that
outlier and is withdrawn); removing it roughly halved load time (5:02 → 2:45).

**Sampling:** see `SIDECAR.json`. Short version — the card's sampler is authoritative for the
number we compare against, audn-ai's harness docstring is not, and this run used neither
correctly. The cloud run must use `temperature=1.0, top_p=0.95, top_k=20, seed=0, effort=low`.

## What is and is not measured

- **Measured:** their weights exist, verify, load on `qwen4exp`, and answer; the offload split;
  the throughput; that 1 row generates 1243 tokens.
- **NOT measured:** their strict delivery rate on our 40 rows. That is the whole point of the
  comparison and it remains `unmeasured` until the cloud run completes.
- **Not graded:** nothing here was scored. The packet goes blind to `opus-grade` and
  `verifier-a` under the sealed strict rubric.

## Disk — correction acknowledged

The 5.5 GB-free premise was wrong and the user's deletion of 22 GB of 4B artifacts to make room
was unnecessary. At session start `/mnt/ssd` had **23 GB** free and `/mnt/hdd` had **327 GiB**
free and writable; the 35 GB file was downloaded to `/mnt/hdd`, never to `/mnt/ssd`. Going
forward: check **both** mounts before engineering around disk.

The weights are **still on disk** and have **not** been deleted:
`/mnt/hdd/models/qwen4-35b-a3b-uncensored-gguf/` — 33 GB on disk (35,041,919,776 bytes weights
+ a 103-byte `SHA256SUMS.local.txt`). `/mnt/hdd` now has 295 GB free. Safe to keep (the runbook
prefers a remote HF download, so these bytes are not needed for the cloud run), safe to remove.

## Files

| file | what |
|---|---|
| `generate.py` | harness; sampler env-driven, defaults to their published card sampler |
| `predictions.jsonl` | the 40-line packet — **1 real row of 40**, rest errors |
| `SIDECAR.json` | repo, digests, argv, offload split, sampler, caps, coverage |
| `CLOUDRIFT-RUNBOOK.md` | the run, to execute once CloudRift auth is refreshed |
