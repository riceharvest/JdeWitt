# Artifact pins for the remaining lineage waves (2026-12-08, $0, read-only)

Coordinator's standing note: pin repo revision plus sha256 from HF metadata before renting for
gemma-4-31B and Inkling-2-Mini, or mark the row unmeasurable. Both were resolved without
renting anything. Local hashes were recomputed with `sha256sum`; HF values are the
`x-repo-commit` / `x-linked-etag` headers, which are the content sha256 for LFS files.

| Lineage | Status | Repo | Revision | File | Bytes | sha256 |
|---|---|---|---|---|---|---|
| gemma-4-31B (post-norm, Phase 4.4) | **pinned, measurable** | `google/gemma-4-31B-it-qat-q4_0-gguf` (public, HEAD 200) | `59dde24573e7e61570dba08b18a2e1fe246955ed` | `gemma-4-31B_q4_0-it.gguf` | 17,651,001,568 | `179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b` |
| Inkling-2-Mini (loop/hybrid) | **sha pinned, source not public from this network** | local dir `Inkling-2-Mini-GGUF`; HF metadata commit `e8a2cecf0e78914f07cc27b9be711a9b2c7561d9`; public HEAD on `thinkingmachines/Inkling-2-Mini-GGUF` returns **401** | — | `Inkling-2-Mini-IQ4_NL.gguf` | 17,627,940,768 | `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4` |

Notes that matter for the budget and for honesty:

- **gemma-4-31B**: the local file's sha256 equals the HF `x-linked-etag`, and the byte count
  matches exactly, so the row is reproducible from a public source with no upload. A rented
  box downloads 16.4 GiB in ≈9 min at the 33 MB/s measured in W1
  (`results/rented/railproof/railproof/model.txt`, 2.5 GB in 75 s).
- **Inkling-2-Mini**: `cbdf3fa9dc50a412…` is the same hash the release matrix already carries as
  this lineage's *base* sha256 (`verification/releases/matrix.json`, inkling-2-mini row), so
  the artifact identity is not in doubt — the problem is transport. It cannot be fetched
  publicly from here (401), so its wave needs a 16.4 GiB upload from home, and home upstream
  is still unmeasured. Two honest options, decided before the wave, never mid-wave:
  1. measure home upstream with a small probe and upload if it is fast enough, or
  2. mark the inkling row `unmeasured` with the transport blocker written into the row.
  Renting to find out is exactly what the coordinator ruled out.
- The 27B (base `1bce504d…` + merged-4.0 `d8e1a689…`) and the MoE
  (`ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61`) pins are already in
  `docs/BAKEOFF-PROTOCOL.md`, and the 27B base hash was re-verified against the local file.

## Where these numbers come from (commands, all $0)

```
sha256sum /mnt/ssd/models/gemma-4-31B-it-qat-q4_0/gemma-4-31B_q4_0-it.gguf      # 179cfb99…
sha256sum /mnt/ssd/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf        # cbdf3fa9…
curl -sIL https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf/resolve/main/gemma-4-31B_q4_0-it.gguf
      # 200, x-repo-commit 59dde245…, x-linked-size 17651001568, x-linked-etag 179cfb99…
curl -sIL https://huggingface.co/thinkingmachines/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-IQ4_NL.gguf
      # 401
cat /mnt/ssd/models/Inkling-2-Mini-GGUF/.cache/huggingface/download/*.metadata
      # e8a2cecf…  cbdf3fa9dc50a412…  1795363818.939033
```
