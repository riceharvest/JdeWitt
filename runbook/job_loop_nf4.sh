#!/bin/bash
# On-box: their base model, our loop, in one load. argv: JOB_MIN=<minutes>
#
# Everything runs under the synced repo ($HOME/ctxprune-v2) and writes to
# out/loop-nf4/, which the runner copies home. Nothing here spends beyond the
# rental: no second download, no release artifact.
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-150}
P=$HOME/ctxprune-v2
O=$P/out/loop-nf4; mkdir -p "$O" "$P/work"
T0=$(date +%s)
echo "diag: HOME=$HOME P=$P O=$O cwd=$(pwd) user=$(id -un)" 
ls -ld "$P" "$P/out" "$O" 2>&1
python3 -V; command -v python3 pip3 uv git curl 2>&1 | head -6
touch "$O/write-test" && echo "diag: O writable" || echo "diag: O NOT writable"
el() { echo "[$(date +%T)] $*" | tee -a "$O/timeline.log"; }
mark() { el "== $1 (left $(( (JJ*60 - ($(date +%s) - T0)) / 60 )) min)"; }

echo "argv: $0 $*" > "$O/argv.txt"
mark "job start budget ${JJ} min"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$O/gpu.txt"
df -h "$P" | tail -1 | tee "$O/disk.txt"

mark "venv + fit extra"
# The stock image has no ensurepip, so `python3 -m venv` fails; uv brings its own.
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh 2>>"$O/venv.log" | sh >>"$O/venv.log" 2>&1
fi
PATH="$HOME/.local/bin:$PATH"
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 "$HOME/venv-loop" >>"$O/venv.log" 2>&1 || uv venv "$HOME/venv-loop" >>"$O/venv.log" 2>&1
  UVPIP="uv pip install --python $HOME/venv-loop/bin/python"
else
  python3 -m venv "$HOME/venv-loop" >>"$O/venv.log" 2>&1 || { el "no uv and no venv module; tail:"; tail -5 "$O/venv.log"; exit 3; }
  UVPIP="$HOME/venv-loop/bin/pip install"
fi
[ -x "$HOME/venv-loop/bin/python" ] || { el "no interpreter in the venv"; tail -10 "$O/venv.log"; exit 3; }
$UVPIP --upgrade pip wheel >>"$O/venv.log" 2>&1
# The Qwen4 remote-code tokenizer needs tiktoken and xgrammar; checked locally
# before renting, so the box does not spend 20 minutes downloading to find out.
$UVPIP tiktoken xgrammar >>"$O/venv.log" 2>&1
$UVPIP -e "$P[fit]" >>"$O/venv.log" 2>&1 || {
  el "pip install of the fit extra failed; tail:"; tail -20 "$O/venv.log" | tee -a "$O/timeline.log"; exit 4; }
"$HOME/venv-loop/bin/python" -c "import torch,transformers,bitsandbytes,huggingface_hub;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'bnb',bitsandbytes.__version__)" | tee -a "$O/timeline.log"

export LOOP_WORK="$O"
export LOOP_DEADLINE=$(( T0 + (JJ - 22) * 60 ))
export LOOP_STEPS=${LOOP_STEPS:-200}
export LOOP_RANK=${LOOP_RANK:-16}
export HF_HOME="$HOME/hf-cache"
# A 35B MoE in nf4 still spikes while bnb materialises each BF16 tensor before
# quantising it; the allocator hint and the 96 GiB card are both needed (the
# 44 GiB L40S OOMed at 43.6 GiB allocated on the first load).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mark "loop: pull base, harvest, judge, dpo, eval"
"$HOME/venv-loop/bin/python" "$P/runbook/loop_nf4.py" 2>&1 | tee -a "$O/loop.log"
rc=$?
mark "loop exited rc=$rc"
ls -l "$O" >> "$O/timeline.log"
exit $rc
