# Layout verification, first pass (interrupted child, evidence only)

A parallel worker was asked to verify the edit path on three real lineages. It
completed the discovery half before it was stopped to free the host CPU; nothing
here is a removal or serve claim.

| lineage | artifact | what completed |
|---|---|---|
| Qwen2.5-1.5B-Instruct Q4_K_M | `qwen25-1.5b-instruct-q4_k_m.gguf` | route survey, plan and gate JSON (`qwen25-1.5b/`), plus the 173 KB axis it planned with |
| Spark-X2.6-4B Q4_K_M | `Spark-X2.6-4B-Q4_K_M.gguf` | route survey (`spark4b/`) |
| Inkling-2-Mini IQ4_NL (stacked experts) | `Inkling-2-Mini-IQ4_NL.gguf` | route survey (`inkling2m/`), plus the route run under `inkling2m/run/` |

The source artifacts live under `/mnt/ssd/models` and are not committed. The
17 GB artifact copy the worker made was deleted; only the JSON reports, the small
planned axes and the stdout logs are kept. To finish the job: run `edit --apply`
on a copy of each artifact, then `gguf-revert`, and record the untouched-verified
and byte-exact-revert flags per lineage.
