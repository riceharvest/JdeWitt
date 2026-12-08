#!/bin/bash
# W4d launcher: BASE CONTROL for the 27B capability reading (see runbook/job_basecap.sh).
# No upload at all: the base is pulled from HF on the box and asserted before serving, so this
# is the cheapest wave in the lane (pull 984 s + three suites 327 s on the measured rates).
# Usage: bash runbook/run_basecap.sh <step> <instance-type> <max-minutes>
set -uo pipefail
export CR_LOCAL=${CR_LOCAL:-/home/dario/jdw-gpu}
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-5}
unset CR_EXTRA
case "$CR_LOCAL" in *" "*) echo "refusing: CR_LOCAL contains a space" >&2; exit 2 ;; esac
[ -d "$CR_LOCAL/runbook" ] || { echo "refusing: no $CR_LOCAL/runbook" >&2; exit 2; }
# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "$1" "$2" "$3" job_basecap.sh JOB_MIN=$(( $3 - 12 ))
