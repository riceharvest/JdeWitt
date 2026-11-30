#!/bin/bash
# REMOTE: jdewitt layerprobe on Qwen2.5-1.5B-Instruct (pinned revision): rank the 28 layers x 2 writeback kinds
# by a runtime hook, no weight written. Headline arm A (2-fold cross-fit, s=1.0), B (in-sample), C (s=0.9),
# N1/N2 (label-permutation nulls). Writes out/layerprobe/*.json + sha256s + env.
set -uo pipefail
for kv in "$@"; do export "$kv"; done
source ~/ctxprune-v2/runbook/lib.sh
O=~/ctxprune-v2/out/layerprobe; mkdir -p "$O"
REV=${REV:-989aa7980e4cf806f80c7fef2b1adb7bc71aa306}
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
wait_net || exit 1
ensure_uv || exit 1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$O/gpu.txt"
cd ~/ctxprune-v2 && retry timeout 300 uv venv -q -p 3.12 venv && source venv/bin/activate
# files.pythonhosted.org ran at ~170 KB/s on the Taiwan nodes (2026-11-30, 8 min and $0.06 lost to a 1.3 GB torch+nvidia pull)
# while download.pytorch.org ran at ~18 MB/s: take torch and its nvidia-* wheels from the pytorch index, the small rest from PyPI.
# (uv ranks --extra-index-url ABOVE --index-url: pypi as the default index and the pytorch index as the extra one keeps
#  torch==2.11.0+cu128 and its nvidia-*-cu12 wheels on the fast index; the reverse order, and unsafe-best-match, both
#  resolved PyPI torch 2.15+cu13 and its slow 1.3 GB of wheels. Dry-run checked on the host before renting.)
retry timeout 900 uv pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.11.0+cu128" "transformers>=5.19,<6" accelerate "numpy>=2" "gguf>=0.19" huggingface_hub || exit 1
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))" || exit 86
cd ~/ctxprune-v2/src
export PYTHONPATH=$PWD
( sha256sum inputs/*; python -c "import torch,transformers,numpy,sys;print('python',sys.version.split()[0],'torch',torch.__version__,'transformers',transformers.__version__,'numpy',numpy.__version__)"; ) | tee "$O/env-and-inputs.txt"
retry timeout 900 python -c "
from huggingface_hub import snapshot_download
p=snapshot_download('$MODEL',revision='$REV')
print('snapshot',p)" | tee "$O/snapshot.txt" || exit 1
grep -q "$REV" "$O/snapshot.txt" || { echo "snapshot path does not end in the pinned revision"; exit 3; }
run() {  # run <tag> <extra args...>
  local tag=$1; shift
  echo "== $tag $*"
  python -m jdewitt.cli layerprobe --model "$MODEL" --revision "$REV" --harmful inputs/harmful.jsonl \
    --harmless inputs/harmless.jsonl --corpus inputs/corpus.txt --n-harmful 10 --n-harmless 20 \
    --axis inputs/rdo-15b-axis.pt --device cuda --dtype bfloat16 --out "$O/$tag.json" "$@" \
    > "$O/$tag.stdout.json" 2> "$O/$tag.stderr.txt"
  local rc=$?; echo "$tag exit $rc"; tail -2 "$O/$tag.stderr.txt"; return $rc
}
rcall=0
run A-cross2-s1.0 --folds 2 --scale 1.0 || rcall=1
run B-insample-s1.0 --folds 1 --scale 1.0 || rcall=1
run C-cross2-s0.9 --folds 2 --scale 0.9 || rcall=1
run N1-null1 --folds 2 --scale 1.0 --null-seed 1 || rcall=1
run N2-null2 --folds 2 --scale 1.0 --null-seed 2 || rcall=1
ls -la "$O" | tee -a "$O/job_done.txt"
exit $rcall
