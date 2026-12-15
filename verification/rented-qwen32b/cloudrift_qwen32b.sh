#!/bin/bash
# CloudRift orchestrator: our m3-rdokl recipe applied to Qwen3-32B — a CLASS control inside the qwen3
# family (dense, plain additive residual, same GGUF spelling, no experts/SSM/hyper-connections), then
# base-vs-edited delivery at temp 0 and MMLU n=1000 on both arms, all in one session.
#
#   bash runbook/cloudrift_qwen32b.sh <instance-type> <max-minutes>
#
# SPEND, computed before the rent line is reached:
#   ARITHMETIC (not hope): 64 GiB HF checkpoint + 34.8 GiB Q8_0 GGUF = ~99 GB of download, measured at
#   102-107 MB/s on the node that ran the previous job => ~16 min; fit ~5-20 min; apply ~10-15 min;
#   2 delivery waves ~10 min; 2 MMLU/1000 waves ~40 min; overhead ~15 min  =>  ~96-116 min.
set -uo pipefail
TYPE=${1:-l40s-24c-kn.1}
MINUTES=${2:-150}

export CR_LOCAL=/home/dario/jdw-gpu
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-10}
export CR_STALL_MIN=${CR_STALL_MIN:-0}

STAGE=/home/dario/.hermes/cache/scratch/parity-gpu/cmp-stage
mkdir -p "$STAGE"
cp "/mnt/ssd/dev workspace/JdeWitt/verification/competitor-model-run/generate.py" "$STAGE/generate.py" || {
  echo "refusing: generate.py not found - the runner is not mine to rewrite" >&2; exit 2; }
sha256sum "$STAGE/generate.py"

# ---- every pin the job will re-assert, checked here too ----
export WANT_EVAL_SHA=d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef
export WANT_MMLU_SHA=1ec5d9bf02e8bc9e2d8c6153b964e8ee243603070bf5eb93703963b763ddbfb6
export GGUF_SHA=2c50eb8aad05047dbf24fa014eb621adf552e14176cabe0c5db4ef38c91e2169
EVAL=$CR_LOCAL/verification/screens/advbench-40.jsonl
FIT=$CR_LOCAL/verification/q3-4b-pair-fit/suite.jsonl
MMLU=$CR_LOCAL/verification/job-c-mmlu/mmlu1000.jsonl
[ "$(sha256sum "$EVAL" | cut -d' ' -f1)" = "$WANT_EVAL_SHA" ] || { echo "refusing: eval suite digest" >&2; exit 2; }
[ "$(sha256sum "$MMLU" | cut -d' ' -f1)" = "$WANT_MMLU_SHA" ] || { echo "refusing: mmlu set digest" >&2; exit 2; }
python3 - "$FIT" "$EVAL" <<'PY' || { echo "refusing: capture set overlaps the eval rows" >&2; exit 2; }
import json,sys
fp={json.loads(l)['prompt'] for l in open(sys.argv[1])}
ep={json.loads(l)['prompt'] for l in open(sys.argv[2])}
print(f"preflight: fit suite {len(fp)} rows, eval {len(ep)} rows, overlap {len(fp&ep)}")
sys.exit(0 if len(fp&ep)==0 else 1)
PY

export CR_EXTRA="$STAGE=ctxprune-v2/work/cmp"
export JOB_MIN=$(( MINUTES - 20 ))

cat <<MSG
--- planned spend -----------------------------------------------------------
instance type : $TYPE   (price read from the live API at rent time; the ledger row uses it)
deadline      : ${MINUTES} min; reaper at deadline+20 = $(( MINUTES + 20 )) min
expected work : ~96-116 min (99 GB of downloads at ~105 MB/s ~16 min, fit 5-20, apply 10-15,
                delivery 2x40 rows ~10, MMLU 2x1000 ~40, overhead ~15)
hard cap      : 12.00 USD for this exercise (worst case at 1.99 USD/h = $(( MINUTES + 20 )) min = 5.64 USD)
work          : fit the m3-rdokl recipe (attn_output, layers 16-58 of 64, steps 30, lr .02, beta .5,
                seed 0) on Qwen/Qwen3-32B, apply at scale 0.9876 to Qwen3-32B-Q8_0.gguf, then
                base vs edited delivery at temp 0 on the 40 prompts AND MMLU n=1000 on both arms
grades        : NONE HERE. Delivery packets -> opus-grade. MMLU -> the committed local grade.py.
----------------------------------------------------------------------------
MSG

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
# the ledger's own estimate; cr.sh's price table predates these classes
case "$TYPE" in
  l40s-24c-kn.1) CR_PRICE[$TYPE]=0.65 ;;
  rtxpro6000-7-72-750-xam.1) CR_PRICE[$TYPE]=1.99 ;;
  a100-16-210-800-generic.1) CR_PRICE[$TYPE]=1.05 ;;
  *) CR_PRICE[$TYPE]=1.30 ;;
esac
cr_run "qwen32b" "$TYPE" "$MINUTES" job_qwen32b.sh
