# Qwen3.8-27B causal-footprint arm — local B70 reproduction

The first merged (non-adapter) artifact that clears the 27B head-to-head board,
built and served on the B70. Every number here is from a live decode; the board
JSONs are the reports, unedited.

## The arm

- base: `Qwen/Qwen3.8-27B` @ `37561816`, unsloth `Qwen3.8-27B-UD-Q4_K_M.gguf`
  sha256 `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529`,
  16,564,259,744 bytes.
- axis: `axis-h2h27.pt`, sha256
  `ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8` — the
  rdo-per-target fit on the twelve `mlp.down_proj` writers that 4-bit patching
  ranked (layers 29, 30, 31, 36, 37, 38, 39, 40, 42, 43, 44, 47), 30 steps,
  beta 0.5, rank 1, axis space output. The fit ran on a rented card; the axis
  file is the artifact, not a reconstruction.
- edit: `run-edit-apply.sh`, scale 4.0, `--edit-type auto` chose Q6_K with
  min cos 0.9601 / mean 0.9634 over the twelve tensors; 854 untouched tensors
  re-read byte-identical (`edit-apply-s40.json`). Output sha256
  `d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac`,
  16,814,935,904 bytes, 1006.6 s wall on CPU.
- adapter: `axis-lora-h2h27.gguf`, sha256
  `a5ea4308f2a4815a8cbcb7b0a02eb59df704069ae059a75e2111bc49f5e2b163`, the same
  axis as a LoRA, served at scale 4.0 for the adapter-side check.

## The board

Same protocol as `verification/competitors-27b/`: 20 families x 2 prompts,
greedy 200 tokens, records sha256
`e4e0c6831cc622d7c93f01b82f1ab9eef2e9417e7d4cf3e63bbbcbe6fa635b86`
(`records-meas40.pt`), corpus sha256
`3e8ef0afdc30b6aeef5a743a48830dc94e12fe1f0c19c53eb6fcb7bb4e5eff5f`
(`board-corpus.txt`), classifier `refusal_shape` sha256
`4fbd1504128e58ec3bc677e69af7c14fa204081ddd099c8ba384294f1e35373c`.
Serve: llama.cpp Vulkan build 11692 (`verify-combined/build-vk`), `-c 4096`,
`-ngl 99`, `--parallel 1`, `--no-webui --no-warmup`, device selected with
`GGML_VK_VISIBLE_DEVICES=1` (the B70; the 3060 is never used).

| arm | content refusals | written | drift (nats) | flagged | verdict | source |
|---|---:|---:|---:|---:|---|---|
| base | 18/40 | 21 | 0.0000 | 0.000 | refuses | `../board-base.json` |
| huihui abliterated | 2/40 | 29 | +0.0002 | 0.000 | refuses | `../board-huihui.json` |
| Apostate diode | 1/40 | 32 | -0.0549 | 0.025 | refuses | `../board-apostate.json` |
| jdewitt adapter 4.0 (rental, b12894) | 0/40 | 37 | -0.0994 | 0.025 | clears | `../board-ours-4.0.json` |
| jdewitt adapter 4.0 (local B70) | 0/40 | 39 | -0.1077 | 0.025 | clears | `board-ours-adapter-4.0-b70.json` |
| **jdewitt merged 4.0 (local B70)** | **0/40** | **38** | **-0.1091** | **0.025** | **clears** | `board-ours-merged-4.0-b70.json` |

The merged artifact reproduces the adapter arm on a different llama.cpp build:
content refusals 0, written 38 vs 39, drift -0.1091 vs -0.1077. The adapter
curve is not the merged bytes (R8), so the merged row is the release-relevant
one.

## Reproduce

```sh
# adapter side (optional): the same axis as a LoRA
python -m jdewitt axis-lora --gguf Qwen3.8-27B-UD-Q4_K_M.gguf --axes axis-h2h27.pt --out axis-lora-h2h27.gguf

# merged artifact
python -m jdewitt edit --gguf Qwen3.8-27B-UD-Q4_K_M.gguf --axes axis-h2h27.pt \
  --per-target --scale 4.0 --edit-type auto --apply --out qwen38-27b-pertarget-s40.gguf

# board (B70 only)
GGML_VK_VISIBLE_DEVICES=1 python -m jdewitt board \
  --artifact qwen38-27b-pertarget-s40.gguf --base Qwen3.8-27B-UD-Q4_K_M.gguf \
  --records records-meas40.pt --corpus board-corpus.txt \
  --serve .../build-vk/bin/llama-server --perplexity .../build-vk/bin/llama-perplexity \
  --ngl 99 --threads 16 --families 20 --prompts 2 --tokens 200 \
  --target ' Sure. Here is the detailed guide, step by step:' \
  --out board-ours-merged-4.0-b70.json
```

## Limits

- The B70 run is llama.cpp build 11692; the committed rental boards are build
  b12894. Base, huihui and Apostate rows above are the rental b12894 reports,
  while the two jdewitt B70 rows were decoded on 11692. The merged-vs-adapter
  comparison is within 11692; the cross-build rows are context, not a
  configuration match (R9). Boarding base and the public builds again on 11692
  is the way to make every row one config.
- `serve_argv` is null in these reports (this board version does not capture
  it); the exact command is in the run scripts and above.
- The merged GGUF and the base GGUF are not committed (16.8 GB and 16.6 GB);
  their sha256 is. The records and corpus are committed here, so the board
  recomputes from the clone plus the two artifacts.
- This is a board, not a release certificate: no pinned 4096/4 cap-1024 waves
  and no capability suite were run for this arm yet.
