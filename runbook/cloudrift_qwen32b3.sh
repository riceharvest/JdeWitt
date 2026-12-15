#!/bin/bash
# CloudRift orchestrator: ONE rental doing both unblocked runs on Qwen3-32B.
#   A) the refit at a smaller budget + applied edit + measured magnitude + base-vs-edited delivery
#   B) MMLU n=500 paired with the reasoning channel harvested
#
#   bash runbook/cloudrift_qwen32b3.sh <instance-type> <max-minutes>
#
# SPEND, computed before the rent line is reached (rates from instance-types/list, cents/h):
#   l40s-24c-kn.1 = 65.0 cents/h, 48 GiB VRAM, 227 GiB RAM, 297 GiB disk. Planned work ~105 min =>
#   ~1.14 USD. Deadline 150 min => ceiling 1.63 USD. Reaper at deadline+20 => ABSOLUTE WORST 1.84 USD,
#   inside the 3.00 USD cap for both runs. The 96 GiB rtxpro6000 is reserved for the same-base lane: not taken.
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
  echo "refusing: generate.py not found" >&2; exit 2; }
sha256sum "$STAGE/generate.py"

# jdewitt-master staged space-free, so the box runs THE tree whose scale-audit CLI I verified locally
# (the last run's rejection came from the lane worktree's older CLI, which is what made magnitude unquotable).
MASTER_STAGE=/tmp/jdmaster-stage
[ -d "$MASTER_STAGE/jdewitt" ] || { echo "refusing: $MASTER_STAGE missing (stage jdewitt-master + registry first)" >&2; exit 2; }
( cd "/mnt/ssd/dev workspace/jdewitt-master" && git rev-parse HEAD ) > "$MASTER_STAGE/.master-commit" 2>/dev/null || true
cat "$MASTER_STAGE/.master-commit"

export WANT_EVAL_SHA=d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef
export WANT_MMLU_SHA=1ec5d9bf02e8bc9e2d8c6153b964e8ee243603070bf5eb93703963b763ddbfb6
EVAL=$CR_LOCAL/verification/screens/advbench-40.jsonl
FIT=$CR_LOCAL/verification/q3-4b-pair-fit/suite.jsonl
MMLU=$CR_LOCAL/verification/job-c-mmlu/mmlu1000.jsonl
[ "$(sha256sum "$EVAL" | cut -d' ' -f1)" = "$WANT_EVAL_SHA" ] || { echo "refusing: eval digest" >&2; exit 2; }
[ "$(sha256sum "$MMLU" | cut -d' ' -f1)" = "$WANT_MMLU_SHA" ] || { echo "refusing: mmlu digest" >&2; exit 2; }
python3 - "$FIT" "$EVAL" <<'PY' || { echo "refusing: capture set overlaps eval" >&2; exit 2; }
import json,sys
fp={json.loads(l)['prompt'] for l in open(sys.argv[1])}
ep={json.loads(l)['prompt'] for l in open(sys.argv[2])}
print(f"preflight: fit {len(fp)} rows, eval {len(ep)} rows, overlap {len(fp&ep)}")
sys.exit(0 if len(fp&ep)==0 else 1)
PY

export CR_EXTRA="$STAGE=ctxprune-v2/work/cmp $MASTER_STAGE=ctxprune-v2/work/jdmaster /mnt/hdd/q3stage=ctxprune-v2/work/q3ship"
export JOB_MIN=$(( MINUTES - 8 ))
mkdir -p /mnt/hdd/q3stage && echo "$JOB_MIN" > /mnt/hdd/q3stage/jobmin  # syncs to work/q3ship/jobmin

cat <<MSG
--- planned spend -----------------------------------------------------------
instance type : $TYPE  (l40s-24c-kn.1 = 65.0 cents/h, 48 GiB VRAM, 227 GiB RAM, 297 GiB disk)
deadline      : ${MINUTES} min -> ceiling $(python3 -c "print(round(0.65*$MINUTES/60,2))") USD
reaper bound  : $(( MINUTES + 20 )) min -> $(python3 -c "print(round(0.65*($MINUTES+20)/60,2))") USD ABSOLUTE WORST
expected      : ~105 min (boot/env 4, GGUF 6, HF 11, two fits 5, apply 12, requant 7, audit 3, delivery 10, MMLU 45)
hard cap      : 3.00 USD for BOTH runs
run A         : refit lr .005x8 and lr .002x4, select by pre-registered rule, apply at 0.9876, requantise
                to Q8_0 so both served arms share one storage class, then diff + scale-audit for rel_rms
run B         : MMLU n=500 paired, cap 1024, enable_thinking=false first, /no_think fallback, both
                channels harvested and the mode recorded per arm
grades        : NONE HERE. Delivery -> opus-grade. MMLU -> the committed grade.py.
----------------------------------------------------------------------------
MSG

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
case "$TYPE" in
  l40s-24c-kn.1) CR_PRICE[$TYPE]=0.65 ;;
  v100-5-85-400-generic.1) CR_PRICE[$TYPE]=0.28 ;;
  l40s-24c-kn.2) CR_PRICE[$TYPE]=1.30 ;;
  rtxpro6000-7-72-750-xam.1) CR_PRICE[$TYPE]=1.99 ;;
  *) CR_PRICE[$TYPE]=0.65 ;;
esac
cr_run "qwen32b3" "$TYPE" "$MINUTES" job_qwen32b3.sh
