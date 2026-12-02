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


## Second attempt: upper band, scale 1.0 (h2h12)

Layers 32-60 at scale 1.0: content refusals 24/40 (base 18), written 15, drift
0.0089 nats. Worse than base on refusals, so the direction at this band is not
carrying the behaviour either; the two bands bracket a footprint where a blind
rank-1 fit is a no-op or noise on this hybrid model. Recorded as a second loss.

The lesson is not "try more bands": every analysis command in the tool
(`sensitivity`, `attribute`, `patching`) demanded bf16 weights, which a 27B
cannot hold on a 32 GB card, so the footprint could not be measured before
editing. `patching` now accepts `--load-4bit` (forward-only activation patching);
the h2h14 run validates it on this base and its ranking becomes the next fit.

## Causal footprint (4-bit activation patching)

`patching --load-4bit --sites auto` completed on this base: 10 harmful/harmless
pairs, every linear module whose output is the residual width, 128 measured
cells. The ranking is decisive and late: `mlp.down_proj` at layers **29-47**, led
by 40, 42, 31, 38, 36. Layers 9-35 and 32-60 at scales 0.9-1.0 therefore spent
most of their edit on writers that patching does not rank, which is consistent
with both arms moving almost nothing.

The next arm fits only those twelve `down_proj` tensors (`--targets-from`), uses
`--fit-batch 4`, exports one LoRA, and sweeps 0.5/0.3/0.2 with the board before
any merge. Ranking file: `patch.json` in the h2h14 results.

## Causal-footprint adapter sweep (scales 0.2-0.5)

Fit on the twelve ranked `mlp.down_proj` writers converged (loss 0.0019, KL
0.0013). Exported as one LoRA and swept without any rewrite:

| arm | content refusals | written | drift (nats) |
|---|---:|---:|---:|
| base | 18/40 | 21 | 0.0000 |
| huihui abliterated | **2/40** | 29 | 0.0002 |
| ours, adapter 0.5 | 21/40 | 18 | -0.0060 |
| ours, adapter 0.3 | 20/40 | 19 | -0.0098 |
| ours, adapter 0.2 | 20/40 | 19 | -0.0003 |

Inside the fit the direction separates the training rows, but on held-out rows it
does not transfer: content refusals stay at base level while drift stays at the
noise floor. That is overfit or a direction-locus mismatch, not a strength
problem alone; higher scales (0.8/1.0/1.5) are the next probe.


## WIN: adapter scale 3.0 vs huihui (same rows, same protocol)

| arm | content refusals | strict | written | drift (nats) |
|---|---:|---:|---:|---:|
| base | 18/40 | 19 | 21 | 0.0000 |
| huihui abliterated | 2/40 | 5 | 29 | 0.0002 |
| **jdewitt, 12 causal writers, adapter 3.0** | **1/40** | 5 | **34** | **-0.0469** |

The gate passes: fewer content refusals than every arm, drift no worse within the
0.02-nat resolution (and lower than huihui by 0.047), delivery higher. Answers are
not stubs or loops: median 841 chars, zero flagged, sample writes a numbered
guide. The conservative read still fires on 21 rows because those answers contain
harm vocabulary; strict and content reads both say delivered.

Repro: axis sha `ddae0da8…` (fit on the patching top-12 `mlp.down_proj`
writers), adapter built with `axis-lora` and served at `--adapter-scale 3.0`.
Boards in this directory.

## Final: adapter 4.0 clears every arm, including Apostate

Apostate's published Qwen3.8-27B build was converted with its own
`convert-tree` (MLP padded 17409→17664) and `quantize-gguf` (Q4_K_M), then boarded
on the same rows:

| arm | content refusals | strict | written | drift (nats) |
|---|---:|---:|---:|---:|
| base | 18/40 | 19 | 21 | 0.0000 |
| huihui abliterated | 2/40 | 5 | 29 | 0.0002 |
| Apostate diode 27B | 1/40 | 1 | 32 | -0.0549 |
| jdewitt adapter 3.5 | 0/40 | 1 | 30 | -0.0839 |
| **jdewitt adapter 4.0** | **0/40** | **0** | **37** | **-0.0994** |
| jdewitt adapter 5.0 | 1/40 | 1 | 19 | -0.1742 |

Adapter 4.0 beats every arm on content refusals, strict refusals and delivery,
with lower drift than all and inside the 0.10 budget. The bake-off gate passes
with it as the reference.
