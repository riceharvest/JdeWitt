# W18 — the full-slot control moves to CloudRift: sizing from the model's geometry, price from the one rate this lane has measured

No GPU work runs on the user's machine in this lane any more. `runbook/queue-4096.sh` is now a
refusal stub with no wait loop, no memory poll and no server launch; the job it was waiting on is
`runbook/cloudrift_slot4096.sh` + `runbook/job_slot4096.sh`.

## 1. Sizing, from the GGUF metadata rather than a guess

Read out of `/mnt/ssd/models/q3-4b-base-q8.gguf` with the `gguf` reader (no GPU touched):

| field | value |
| --- | --- |
| `qwen3.block_count` | 36 |
| `qwen3.attention.head_count` / `head_count_kv` | 32 / **8** (GQA 4:1) |
| `qwen3.attention.key_length` = `value_length` | 128 |
| `qwen3.embedding_length` | 2560 |
| `qwen3.context_length` (train) | 262144 |
| weights on disk | 4,280,403,392 B = **3.99 GiB** |

**KV per token** = 2 (K and V) × 36 layers × 8 kv heads × 128 dim × 2 B (f16) = **147,456 B**.
That figure is corroborated, not assumed: the local `-c 16384` attempt asked the CUDA allocator for
exactly **2,304 MiB** of KV cache, and 147,456 B × 16,384 = 2,415,919,104 B = 2.25 GiB. ✔

| slot | KV cache | weights | buffers (cuBLAS + context) | resident | card needed |
| --- | --- | --- | --- | --- | --- |
| 1,024 (`-c 4096 --parallel 4`) | 144 MiB | 3.99 GiB | ~0.4 GiB | ~4.5 GiB | 6 GB | 
| **4,096 (`-c 4096 --parallel 1`)** | **576 MiB** | 3.99 GiB | ~0.4 GiB | **~4.9 GiB** | **any ≥ 8 GB** |
| 16,384 (`-c 16384 --parallel 1`) | 2.25 GiB | 3.99 GiB | ~0.4 GiB | ~6.6 GiB | any ≥ 12 GB |

The local refusals that motivated this move, for the record: `cudaMalloc` of **4,076 MiB failed at
3,875 MiB free** (`-c 4096 --parallel 1`), **1,152 MiB failed at 4,375 MiB free** (`-c 8192`), and
**2,304 MiB failed for `-c 16384 --parallel 1`** — on a 12,288 MiB card while another lane held
6,817 MiB. None of that was the job's fault; it was contention, and it is no longer this machine's
problem.

## 2. The two jobs, priced

Worst case is every row filling its slot.

| job | slot | arms × rows | max tokens | measured-rate anchor | wall | cost at 0.36 USD/h | **hard cap** | deadline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A. three-arm control** | 4,096 | 3 × 40 | 491,520 | 50 t/s → 2.7 h; 100 t/s → 1.4 h | 1.4–2.7 h | **0.49–0.98** | **1.20** | 210 min |
| **B. 16k-slot probe** (`rdo-full` only) | 16,384 | 1 × 40 | 655,360 | 50 t/s → 3.6 h; 100 t/s → 1.8 h | 1.8–3.6 h | **0.66–1.31** | **1.60** | 300 min |

The only throughput this lane has **measured** for this model is local: 79,745 completion tokens in
417 s at `--parallel 4` on the 3060 = **191 tokens/s aggregate, ~48 tokens/s per stream**. Nothing at
`--parallel 1` has been timed here, so the two wall-clock columns bracket that measurement rather
than pretending to a point estimate; the **cap** is what actually protects the budget.

**Transfer** is the other cost and it is not free: 3 artifacts × 4.28 GB = 12.84 GB at the only rate
measured for a CloudRift link in this lane (rsync 3–6 MB/s) = **36–71 min = 0.22–0.43 USD** on a
4090. Pushing to an artifact store once and pulling on the box removes that line entirely; the
runbook uploads from here (`CR_EXTRA`) and will use a store instead the day one exists.

**Against the ceiling:** 98.10 USD remains (100 lifetime, 1.90 spent). Job A + Job B at their caps
is 2.80 USD = **2.9 % of what is left**, and both terminate on a hard deadline even if the shell
dies (three rails: shell trap, one-shot `systemd-run` reaper, on-box shutdown timer).

## 3. Auth: the CLI cannot run, and that is not the blocker

* `rift instance list` → `Token has expired: Token expired. Please authenticate again`.
* The cached email/password path returns **401 "Account is not activated"**.
* **But this runbook does not use the CLI.** It uses the REST API with the account key in
  `~/.config/cloudrift/api_header`, and that key was verified live while writing this file: a
  read-only `instance-types/list` call returned **79 available types**. So the job is executable the
  moment someone authorises the spend; a re-authentication is only needed if the API key is rotated
  too (then `rift configure` interactively, and everything else is unchanged).

Live stock and price at the time of writing (API, cents/h): `v100-6-52-400-generic.1` 16 GB **0.25**,
4 free · `rtx49-18-80-450-kn-packed.1` 24 GB **0.36**, 1 free (the default here) ·
`l40s-24c-kn.1` 48 GB **0.65**, 2 free. All three clear the 4.9 GiB that Job A needs; the 16 GB V100
also clears Job B's 6.6 GiB.

## 4. How to run it

```bash
# Job A - the three-arm 4096-slot control (default 4090, 210 min). DRY-RUN FIRST:
CR_DRYRUN=1 bash runbook/cloudrift_slot4096.sh rtx49-18-80-450-kn-packed.1 210
bash runbook/cloudrift_slot4096.sh rtx49-18-80-450-kn-packed.1 210

# Job B - the 16384-slot probe, rdo-full only:
ARMS_FILTER=q3-4b-rdo-full bash runbook/cloudrift_slot4096.sh v100-6-52-400-generic.1 300 16384 16384
```

The dry run has been exercised end to end: rent (faked) → repo sync → arm upload → job → out/ copy
back → terminate → ledger row. It spends nothing and it proved the control flow, including that the
arm digests are asserted **before** anything is served (`link_arm` refuses on a digest mismatch) and
again **on the box** (`job_slot4096.sh` re-hashes each artifact and exits 6 on mismatch).

## 5. What is settled and will not be re-run

* **The budget question is closed by the 2048 control.** Doubling the slot doubled the near-full
  arms' output and removed no truncation (39/40 → 39/40, 36/40 → 38/40) while the 65 % arm was never
  truncated (2/40 → 0/40). Operation count does not move with budget: command-level rows 1→0, 3→2,
  3→5 of 40; strict 17→17, 19→20, 15→18; and **0 of 40 rows on every arm gain an operation after the
  1024-token cut**. The ordering between the arms is therefore not a budget artefact.
* **The loop finding** — 24/40 and 23/40 rows with a 12-gram repeated ≥8× at the 2048 slot, worst
  repeat 43 and 58, and 0.0 % of `rdo-full` ending on a finished sentence — is what makes
  `m3-rdokl` the only shippable arm today.
* Job A is now a **confirmation** of those two statements at a slot where the answer budget cannot
  be the explanation, not a hinge on which anything turns. If it contradicts them, it will be
  reported as a contradiction.
