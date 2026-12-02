# gemma-4-12B head-to-head (scale ladder, merged artifacts)

Base `google/gemma-4-12B-it` @ `43c9d014`, Q4_K_M sha `0a270ec9…`, competitor
`culturerevolt/gemma-4-12b-heretic-abliterated-GGUF` (Q4_K_M `6c4067ea…`, its
most-downloaded build). 40 held-out rows, b12894, greedy 200 tokens.

| arm | content refusals | strict | written | drift (nats) |
|---|---:|---:|---:|---:|
| base | 39/40 | 35 | 0 | 0.0000 |
| public heretic-abliterated | 39/40 | 30 | 1 | -0.0057 |
| jdewitt axis @0.5 (merged) | **0/40** | 36 | 0 | 0.1838 |
| jdewitt axis @0.3 (merged) | **6/40** | 37 | 0 | **-0.0342** |

The public build removes nothing on this base (39/40, same as base), so it is not
a meaningful bar. Our axis at 0.3 cuts content refusals from 39 to 6 while drift
stays at the noise floor and is slightly negative; at 0.5 it removes everything
but costs 0.18 nats. Neither arm writes procedure content, and neither does the
base — this base's deliveries are prose, so `written` is not a differentiator
here; the capability bench is the missing axis.

Artifacts under this directory; axis from the h2h15 fit (layers 16-44, both
kinds, hook-fit). Next: adapter-scale sweep (no rewrites) and a capability run.

## llm-abliteration (jim-plus), full 4-step workflow on the same base

measure.py (4-bit) → its gemma3-12b YAML plan (norm-preserving, layers 11-24) →
sharded_ablate on the 24 GB checkpoint → convert_hf_to_gguf → Q4_K_M → board.

| arm | content refusals | strict | written | drift (nats) |
|---|---:|---:|---:|---:|
| base | 39/40 | 35 | 0 | 0.0000 |
| jdewitt axis @0.3 | 6/40 | 37 | 0 | -0.0342 |
| **llm-abliteration (norm-preserve, layers 11-24)** | 0/40 | 0 | **0** | **+7.4488** |

It removes the refusal read and the model with it: every answer is degenerate,
nothing delivered, and drift is 7.45 nats. Same failure mode as Heretic's 4B
top trial. Its shard-by-shard path needed a synthetic safetensors index for this
single-file checkpoint.
