#!/bin/bash
# W3 launcher: 27B certificate wave on the L40S. One box, raised sync cadence so a wave cut
# short by the deadline is copied off every 10 min as well as by rail 1 at terminate.
# Usage: bash runbook/run_w3.sh <step> <instance-type> <max-minutes>
set -uo pipefail
export CR_LOCAL=${CR_LOCAL:-/home/dario/jdw-gpu}
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-10}
case "$CR_LOCAL" in *" "*) echo "refusing: CR_LOCAL contains a space" >&2; exit 2 ;; esac
[ -d "$CR_LOCAL/runbook" ] || { echo "refusing: no $CR_LOCAL/runbook" >&2; exit 2; }
# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "$1" "$2" "$3" job_cert27.sh JOB_MIN=$(( $3 - 20 ))
