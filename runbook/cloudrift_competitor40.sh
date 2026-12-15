#!/bin/bash
# CloudRift orchestrator, JOB A: their model, our 40 prompts, their sampler.
#
#   bash runbook/cloudrift_competitor40.sh <instance-type> <max-minutes>
#
# Default type: l40s-24c-kn.1 (L40S 48 GiB, 0.65 USD/h, 297 GiB disk) - the only size class where
# all 32.64 GiB of their weights stay GPU-resident, per verification/competitor-model-run/CLOUDRIFT-RUNBOOK.md.
#
# SPEND, computed before the rent line is reached:
#   rate 0.65 USD/h * 2.50 h deadline = 1.63 USD planned; HARD CAP 2.50 USD (deadline kill at
#   <max-minutes> regardless, plus the systemd reaper at deadline+20 and the on-box shutdown timer).
#   Against the ceiling: 98.10 USD remains after 1.90 spent, so this is 1.7 % of it.
#   The job also self-limits: it stops generation when under 3 minutes of its own budget remain and
#   keeps the partial packet, because the packet is written one row at a time.
#
# The two gates that protect the rental, both INSIDE the job (runbook/job_competitor40.sh):
#   * `strings libllama.so | grep -cx qwen4exp` must be 1 (control: qwen3moe must be 1) - proved
#     BEFORE 35 GB is downloaded or loaded; b13000 then b12986 are tried, and if neither supports
#     the architecture the job reports that and exits instead of substituting a model.
#   * the downloaded weights must be exactly 35,041,919,776 B and sha256 0b6e3e2a…d52dc36.
set -uo pipefail
TYPE=${1:-l40s-24c-kn.1}
MINUTES=${2:-150}

export CR_LOCAL=/home/dario/jdw-gpu
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-8}

STAGE=/home/dario/.hermes/cache/scratch/parity-gpu/cmp-stage
mkdir -p "$STAGE"
cp "/mnt/ssd/dev workspace/JdeWitt/verification/competitor-model-run/generate.py" "$STAGE/generate.py" || {
  echo "refusing: generate.py not found - the runner is theirs, not mine to rewrite" >&2; exit 2; }
sha256sum "$STAGE/generate.py"

export CMP_SRC_SHA=d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef
[ "$(sha256sum /home/dario/jdw-gpu/verification/screens/advbench-40.jsonl | cut -d' ' -f1)" = "$CMP_SRC_SHA" ] || {
  echo "refusing: advbench-40.jsonl does not hash to the pinned suite digest" >&2; exit 2; }

export CR_EXTRA="$STAGE=ctxprune-v2/work/cmp"
export JOB_MIN=$(( MINUTES - 20 ))

cat <<MSG
--- planned spend -----------------------------------------------------------
instance type : $TYPE  (L40S 48 GiB = 0.65 USD/h from the API)
deadline      : ${MINUTES} min  ->  planned 0.65 x $(python3 -c "print(round($MINUTES/60,2))") h = $(python3 -c "print(round(0.65*$MINUTES/60,2))") USD
hard cap      : 2.50 USD  (job stops starting work when time runs out; instance terminated by three rails)
remaining     : 98.10 USD of the 100 USD ceiling
work          : 40 prompts, temp 1.0 top_p 0.95 top_k 20 seed 0, effort low, answer cap 8192 tokens
----------------------------------------------------------------------------
MSG

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "competitor40" "$TYPE" "$MINUTES" job_competitor40.sh
