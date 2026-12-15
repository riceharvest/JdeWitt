# The 32B refit + 32B MMLU did not run: the download alone consumes the $3 cap

Status: **not run — infra/capacity negative, not a scientific one.** No delivery packet, no MMLU pair,
no refit CE trajectory is produced or implied by this file. Nothing here may be cited as a scale answer.
Date 2026-12-09. Spend this turn **$0.71** of the $3.00 cap. `Active` verified **0**.

## The arithmetic that stops it (measured, not assumed)

The design needs two artefacts on one box:

| artefact | size | why |
|---|---|---|
| `unsloth/Qwen3-32B-GGUF` Q8_0 | 34.8 GB | served base arm, storage-matched with the edited arm |
| `Qwen/Qwen3-32B` bf16 checkpoint (17 shards) | 65.5 GB | the fit needs torch weights, not GGUF |
| llama.cpp `b13097` cuda binary tarball | 219 MB | `llama-server` + `llama-quantize` |
| **total** | **~100.3 GB** | |

Throughput measured **on the box that would run it** (L40S, node `ad24b9f2-d92d-11f1-9899-2b0add29545e`):

| sample | rate |
|---|---|
| HF, first 250 MB (`-m 25`) | 33.2 MB/s |
| HF/GGUF mirror, first 250 MB | 18.2 MB/s |
| **HF, sustained 60 s (368.8 MB)** | **6.1 MB/s** |
| GGUF mirror, 25 s in the run proper | 2.8 MB/s |
| GitHub release tarball | 70 KB/s |
| PyPI, 250 MB | 23.0 MB/s |

100.3 GB at the **sustained** 6.1 MB/s = 16,443 s = **4.57 h**. The card is 65.0 c/h and the cap is
$3.00 = **4.6 h**. So the download does not merely eat the budget — it eats *all* of it, leaving zero
minutes to fit, apply, requantise, serve 80 delivery generations, or run 600 MMLU completions. The
219 MB llama.cpp tarball alone is another 52 min at 70 KB/s.

The 33 MB/s figure is a **burst**, not a rate: two of three multi-hundred-MB samples on the same node in
the same 20 minutes came in at 2.8 and 6.1 MB/s. Sizing the run off the burst is exactly the kind of
favourable-but-confounded reading this lane exists to refuse.

## What was tried before stopping (four rentals, all accounted)

| # | instance | node | outcome |
|---|---|---|---|
| 1 | `18bc0eb6` l40s-24c-kn.1 | ad24b9f2 | egress probe github 0 B/s, hf 2.8 KB/s → stopped at 4 min |
| 2 | `b781865c` l40s-24c-kn.1 | ad24b9f2 | same node, auto-classified badbox |
| 3 | `0e4b1b20` l40s-24c-kn.1 | ad24b9f2 | **third** rent, identical node_id: that pool is one physical host |
| 4 | `4f665c22` rtx59-7-50-400-ec.1 | — | ssh never worked (5 min) |
| 5 | `6c9cef12` rtx59-7-50-400-ec.1 | — | ssh never worked (13 min, port 22 open) |
| 6 | `61e16178` rtx59 (diagnostic) | — | **root cause: key never installed** |
| 7 | `fe17ee2c` rtx59 (cloudinit key install) | — | key install via cloudinit also did not take |
| 8 | `4d4fd428` v100-5-85-400-generic.1 | — | ssh never worked (gpup image) |
| 9 | `be91c58c` l40s-24c-kn.1 | ad24b9f2 | **job ran**, downloads measured, stopped for infeasibility |

## Two infrastructure defects worth more than this run

**D1 — `eu-west-uk-lo-4` rents a VM whose SSH key is never installed.** `ssh_key_auth: true`,
`port_mappings: []`, `host_address` = the shared 45.143.122.23. `Permission denied (publickey)` for
`riftuser`, `ubuntu` **and** `root`. Installing the key through `cloudinit_commands` did not take either.
The dependency install therefore cannot start. Reproduce:
`rent rtx59-7-50-400-ec.1` → poll `host_address` → `ssh -i ~/.ssh/cloudrift_ed25519 riftuser@<host> true`.
This is DC-specific: the same image provisions keys fine in `ap-east-tw-kn-2`.

**D2 — the only V100-compatible image is the one that cannot take a key.** `ustx1a_a01` refuses both
`ubuntu-noble-server-gpu-580-129` and `ubuntu-jammy-server-gpu` at **rent time**, typed:
"ships the open NVIDIA kernel modules, which the assigned GPU cannot load". The `gpup` (proprietary)
build boots and loads the driver but does not install the key. So the cheapest card on the board
($0.28/h) is unreachable by this lane's access path.

Also learned, and fixed: `cr.sh`'s boot wait was a hard 30 × 10 s = 5 min — shorter than a cold node's
boot. It is now `CR_BOOT_TRIES` (default 30, unchanged for other lanes). And a bad-node record keyed on
node id will veto a node whose throttle was transient: the record from 13:54 blocked the same slot at
14:40 after it had been **re-measured** at 33 MB/s. Rehabilitation is recorded in
`badnodes-rehab.tsv` and the run is launched with `CR_BADNODE_TTL_H=0` rather than editing history.

## Warning for whoever retries: two of my own errors this turn

1. `if timeout 20 ssh … | head -3` tests **`head`'s** exit status, so it reported "SSH WORKS" on a box
   that was refusing the key. Never pipe an ssh probe into `head` without `set -o pipefail`.
2. `uv pip install torch` from the default index wedged (1.3 GB cached, ~0.4 MB/s, 10 min on one PID).
   `--index-url https://download.pytorch.org/whl/cu121` moved at ~40 MB/s. Note `transformers >=5`
   requires torch >=2.6, so on torch 2.5.1 you must pin `transformers<4.56` (4.55.4 verified:
   `cuda True`). The job now reuses a prewarmed `/tmp/jdvenv` instead of re-resolving.

## What would make this runnable

- A node with sustained >= 30 MB/s to HF (then 100.3 GB is ~56 min and the whole job fits in ~2.5 h ≈ $1.6).
- Or a cheaper download: a fit path that reads the **Q8_0 GGUF** instead of the bf16 checkpoint would cut
  65.5 GB from the critical path and make the $3 cap comfortable.
- Or a DC that installs SSH keys, for the $0.28 V100 (100.3 GB at 6 MB/s = $1.29 — affordable, if reachable).

None of these is a change of method; all three keep the 32B dense / `qwen3` / `attn_output`-band design
intact. **No smaller class was substituted: a 12B or 14B run would not answer the question this asks.**
