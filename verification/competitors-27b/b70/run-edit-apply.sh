#!/bin/bash
set -u
cd "/mnt/ssd/dev workspace/jdewitt-master" || exit 1
exec "/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python" -m jdewitt edit \
  --gguf /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --axes /home/dario/ctxprune-v2/jdw-h2h27/axis.pt \
  --per-target --scale 4.0 --edit-type auto --apply \
  --out /mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf
