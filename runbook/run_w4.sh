#!/bin/bash
# W4 launcher: transport-and-certify d8e1a689... on one L40S.
#   - CR_EXTRA uploads exactly one file (a symlink to the artifact; rsync -L follows it) into
#     ~/work/ on the box. The base GGUF is NOT uploaded; the job pulls it from the pinned HF
#     revision and asserts its sha256, which is 18 min of box time and a verified identity.
#   - CR_SYNC_MIN=8 so a wave cut short is copied off every 8 min as well as at terminate.
# Usage: bash runbook/run_w4.sh <step> <instance-type> <max-minutes>
set -uo pipefail
export CR_LOCAL=${CR_LOCAL:-/home/dario/jdw-gpu}
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-8}
export CR_EXTRA=${CR_EXTRA:-/home/dario/.hermes/cache/scratch/parity-gpu/w4-stage=work}
case "$CR_LOCAL" in *" "*) echo "refusing: CR_LOCAL contains a space" >&2; exit 2 ;; esac
[ -d "$CR_LOCAL/runbook" ] || { echo "refusing: no $CR_LOCAL/runbook" >&2; exit 2; }
[ -e /home/dario/.hermes/cache/scratch/parity-gpu/w4-stage/qwen38-27b-pertarget-s40.gguf ] \
  || { echo "refusing: artifact not staged" >&2; exit 2; }
# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "$1" "$2" "$3" job_cert27b.sh JOB_MIN=$(( $3 - 25 ))
