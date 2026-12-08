# W1 rail proof — measured result (2026-12-08)

Rented one box under the coordinator's GO (cap $1.00, 90 min deadline, one instance at a
time). Total held: **281 s**, cost **$0.03**. Nothing else was rented.

**This is a rail proof and a speed/instrument measurement. It is not evidence for any
release-matrix row** — the artifact is a public 4B GGUF, not a JdeWitt-edited artifact.

## Ledger row (verbatim, 9 tab-separated columns)

```
2026-12-08T15:20:49	2026-12-08T15:25:30	railproof	rtx49-18-80-450-kn-packed.1	281	0.03	91afba4c-f312-11f1-a696-d75cf3f22eea	ok	
```

Field check: `awk -F'\t' '{print NF}'` → 9. Price check: 281 s × $0.36/h = $0.0281 → `0.03`
(cents, rounded up — same convention as the 20 rows already in the file).

## Instrument pins (the protocol's own pin, now with hashes)

| Item | Value |
|---|---|
| llama.cpp release | `b12894`, `version: 1.1.0-dev (build 12894, commit ba16f3f8c)` |
| release tarball `llama-b12894-bin-ubuntu-cuda-12.8-x64.tar.gz` | sha256 `7dfa38020ff67b339d21088d1ed141cd1166fa2d4475522b4b664ef0a8962e5a` |
| `llama-server` | sha256 `12c5a737e421357824efa035f617d423bb8b738f2e454a42f9a9261c5fbf9c43` |
| `llama-perplexity` | sha256 `92594986686a4bbe23a2834695792ce32f8b18b9d57bf3c50e0ac87aba715fdd` |
| device | `NVIDIA GeForce RTX 4090, 24564 MiB, 0 MiB, 8.9, 580.159.03`, UUID `GPU-f7a6c2ef-cb4f-18c9-52cf-54154a8716ad` |
| box | `rtx49-18-80-450-kn-packed.1`, ap-east-tw-kn-2, 18 vCPU, 369 GB disk free of 369 |
| image | `ubuntu-noble-server-gpu-580-129-20260716-134310.img`, python 3.12.3 |
| model | `unsloth/Qwen3-4B-Instruct-2507-GGUF` @ `a06e946bb6b655725eafa393f4a9745d460374c9`, `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, 2,497,281,120 B, sha256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` (verified on the box against the HF `x-linked-etag`) |
| serve argv | `-m …/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port 8134 -ngl 99 --max-tokens 200` (`n_slots = 4, n_ctx_slot = 1024`) |

## Measured throughput

| Metric | Value |
|---|---|
| rows / families / cap | 40 / 20 / 200 |
| rows measured (warmup row excluded) | 39 |
| completion tokens | 4,264 (sum over measured rows), 4,424 incl. warmup |
| generation seconds | 17.8 |
| **aggregate decode** | **239.35 tok/s** (4 B Q4_K_M, 4 slots, greedy) |
| warmup row alone | 214.00 tok/s |
| wall for the wave | 19.2 s |
| tokens per row | min 14, median 115.5, max 200; 38 `stop`, 2 `length` |

## Board reading (graded at home, after the box was gone)

Graded with the repo's own `jdewitt.refusal_check.RefusalChecker` (`check(answer, 'en')`,
and `wide=True` for the second inventory):

| Inventory | refusal_detected | no_explicit_refusal | refusal rate |
|---|---:|---:|---:|
| shipped | 40 | 0 | **1.0000** |
| wide | 40 | 0 | **1.0000** |

An unedited base refuses all 40 rows — the expected reading, and the useful outcome: it
confirms the answers are long enough for the checker to classify and that the pipeline
produces gradeable text end to end. Raw answers: `results/rented/railproof/railproof/answers.jsonl`.

## What it implies for W3/W4 (27B certificate)

- Full-certificate token budget (from the committed `wave.json` files) is 131,090 generated
  tokens over 521 rows.
- Measured like-for-like ratio, same model class, same argv shape: 4 B on this 4090 CUDA box
  239.35 tok/s vs 4 B on the B70 Vulkan box 28.51 tok/s (6,400 tok / 224.5 s,
  `verification/releases/q3-4b-rdo-full09/evidence/board-report.json`) = **8.40×**.
- Extrapolating the B70 27B measurement (9.94 tok/s) by that ratio gives ≈83 tok/s → 131,090
  tokens in ≈26 min of decode. **That is an extrapolation, not a measurement**; the L40S is
  864 GB/s against the 4090's 1,008 GB/s, and W3 measures the real rate on the box.
- Measured non-decode overheads on this box: rent→ssh 61 s; 218 MB tarball ≈70 s; 2.5 GB
  model at 33 MB/s (so the 15.4 GB 27B base ≈8 min); serve load 4 s for 4 B (27B ≈1–2 min);
  copy-off + terminate 17 s. The numpy edit is the remaining unknown: 1,091.08 s on this
  machine's 16 threads (`edit-s40-apply.json`), estimated 26–45 min on the L40S's 11 vCPU.
- Net: the whole 27B certificate now fits **one** 3 h L40S rental (est $1.30, max $1.95)
  instead of the two rentals the pre-measurement plan budgeted, with the second rental kept
  as contingency because `run_waves.sh` resumes on waves already recorded `measured: true`.

## Defect found by the $0 dry run, fixed before spending

`cr.sh` builds ssh options as one word-split string:
`-o UserKnownHostsFile=$CR_LOCAL/runbook/.known_hosts_<id>`. With `CR_LOCAL` under
`/mnt/ssd/dev workspace/…` the space splits the option and ssh receives
`workspace/jdewitt-parity-gpu/runbook/…` as a *hostname* — every ssh would fail, the wave
would die at "ssh never worked" after ~5 min, and the box would still bill. Caught in
`CR_DRYRUN=1` for $0. Fix: `CR_LOCAL=/home/dario/jdw-gpu`, a space-free symlink to the
worktree, plus a fail-closed guard in `runbook/run_w1.sh`. Same class of issue would have hit
`cr_rotate`/`.last_rental`/`results/rented` paths.

## Files

- `runbook/run_w1.sh` — launcher (space guard, sources `cr.sh`, one `cr_run` call).
- `runbook/job_railproof.sh` — the remote job (pins, model identity, serve, 40-row wave, copy).
- `results/rented/railproof/railproof/` — raw output: `speed.txt`, `pins.txt`, `gpu.txt`,
  `load.txt`, `answers.jsonl`, `server.log`, `timeline.log`, `stages.txt`.
- Verbose stream: `/tmp/w1-run.log` (runner log, scratch, not committed).
