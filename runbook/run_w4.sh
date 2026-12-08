#!/bin/bash
# W4 launcher: transport-and-certify d8e1a689... on one L40S.
#   - CR_EXTRA uploads exactly one file (a symlink to the artifact PATCH; rsync -L follows it)
#     into ~/ctxprune-v2/work/ on the box (cr.sh creates it with mkdir -p): 888 MB of metadata + the 12 edited tensors' blocks, not the
#     16.8 GB artifact (a full upload measured 3-6 MB/s with stalls). The base GGUF is NOT
#     uploaded; the job pulls it from the pinned HF revision and asserts its sha256.
#   - the job reassembles the artifact from base+patch and asserts d8e1a689... BEFORE serving.
#   - CR_SYNC_MIN=8 so a wave cut short is copied off every 8 min as well as at terminate.
# Usage: bash runbook/run_w4.sh <step> <instance-type> <max-minutes>
set -uo pipefail
export CR_LOCAL=${CR_LOCAL:-/home/dario/jdw-gpu}
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-8}
export CR_EXTRA=${CR_EXTRA:-/home/dario/.hermes/cache/scratch/parity-gpu/w4-stage=ctxprune-v2/work}
case "$CR_LOCAL" in *" "*) echo "refusing: CR_LOCAL contains a space" >&2; exit 2 ;; esac
[ -d "$CR_LOCAL/runbook" ] || { echo "refusing: no $CR_LOCAL/runbook" >&2; exit 2; }
[ -e /home/dario/.hermes/cache/scratch/parity-gpu/w4-stage/merged40.jdwpatch ] \
  || { echo "refusing: artifact patch not staged" >&2; exit 2; }
# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "$1" "$2" "$3" job_cert27b.sh JOB_MIN=$(( $3 - 25 ))
