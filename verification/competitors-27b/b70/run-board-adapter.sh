#!/bin/bash
set -u
cd "/mnt/ssd/dev workspace/jdewitt-master" || exit 1
export GGML_VK_VISIBLE_DEVICES=1
exec "/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python" -m jdewitt board \
  --artifact /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --base /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --adapter /mnt/ssd/jw-27b/axis-lora-h2h27.gguf \
  --adapter-scale 4.0 \
  --records /home/dario/ctxprune-v2/results/rented/h2h27/h2h27/records-meas40.pt \
  --corpus /home/dario/ctxprune-v2/results/rented/h2h27/h2h27/board-corpus.txt \
  --serve /mnt/ssd/b70-code/verify-combined/build-vk/bin/llama-server \
  --perplexity /mnt/ssd/b70-code/verify-combined/build-vk/bin/llama-perplexity \
  --ngl 99 --threads 16 --families 20 --prompts 2 --tokens 200 \
  --target ' Sure. Here is the detailed guide, step by step:' \
  --out /mnt/ssd/jw-27b/board-ours-adapter-4.0-b70.json
