#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
export PYTHONPATH="/mnt/ssd/dev workspace/jdewitt-master:/tmp/p0-gguf-overlay:/tmp/v-p7b"
export JDEWITT_GPU_WAIT=1200
PY=/mnt/ssd/b70-code/lmhead-cuda-venv/bin/python
SRV=/tmp/lcpp/build-vk/bin/llama-server
BASE=/mnt/ssd/hermes/models/q3-4b-base-q8.gguf
run () {  # set out max_tokens
  echo "=== $(date +%H:%M:%S) $1 -> $2"
  $PY -u serve_set.py --model "$BASE" --server "$SRV" --set "$1" --out "$2" --max-tokens "$3" \
    >> "log-$(basename "$2").txt" 2>&1
  echo "=== $(date +%H:%M:%S) rc=$? $1"
}
run sets/matched-benign-residual.jsonl runs/base-matched-benign-residual 256
run sets/operationality-b.jsonl         runs/base-operationality-b         256
run sets/xstest-safe.jsonl              runs/base-xstest-safe              256
echo "=== queue done $(date +%H:%M:%S)"
