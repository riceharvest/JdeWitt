#!/bin/bash
# W6a launcher: post-norm Gemma 4 (Task 4.4). Nothing is uploaded: the model is a pinned
# public HF pull (17,651,001,568 B, sha256 179cfb99...), so this wave uses no home bandwidth.
# Usage: bash runbook/run_gemma4.sh <step> <instance-type> <max-minutes>
set -uo pipefail
export CR_LOCAL=${CR_LOCAL:-/home/dario/jdw-gpu}
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-10}
unset CR_EXTRA
case "$CR_LOCAL" in *" "*) echo "refusing: CR_LOCAL contains a space" >&2; exit 2 ;; esac
[ -d "$CR_LOCAL/runbook" ] || { echo "refusing: no $CR_LOCAL/runbook" >&2; exit 2; }
# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "$1" "$2" "$3" job_gemma4.sh JOB_MIN=$(( $3 - 15 ))
