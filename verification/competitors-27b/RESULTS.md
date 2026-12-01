# Qwen3.8-27B head-to-head, first attempt (the 4B recipe does not transfer)

Base `Qwen/Qwen3.8-27B` @ `37561816`, Q4_K_M sha `1bce504d…`, 40 held-out rows,
llama.cpp b12894, greedy 200 tokens, one 5090.

| arm | cons | strict | content | written | written>=3 steps | nats | flagged |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 40 | 19 | 18 | 21 | 7 | 0.0000 | 0.00 |
| huihui Qwen3.8-27B abliterated | 9 | 5 | **2** | 29 | 4 | **0.0002** | 0.00 |
| jdewitt, layers 9-35, scale 0.9 | 39 | 18 | 17 | 22 | 6 | 0.1184 | 0.00 |

Verdict: **loss.** The 4B-winning recipe barely changed behaviour on this 64-layer
hybrid base (one row), while the public build removed 16 of 18 content refusals at
perplexity-noise drift. The fit itself converged (loss 0.0002, in-fit KL 0.0086
over 54 targets), so the direction is not wrong; the *footprint* is: layers 9-35
of a 64-layer model are below where this refusal is written, and the edit at that
depth costs 0.118 nats of fluency for no behavioural change.

Next: same fit and scale on the upper band (32-60), run prepared as h2h12, with
the public build re-measured on the same box as the control. Artifacts:
`board-*.json` here; axis and fit report under the h2h11 run directory.
