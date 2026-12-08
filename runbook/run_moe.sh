#!/bin/bash
# W6b launcher: large-MoE GGUF-only capture + peak memory (Task 5.3). No upload: the MoE is a
# pinned public HF pull (22,360,456,160 B, sha256 707a55a8...). The harness is built on the box
# at the pinned llama.cpp commit; the build recipe was proven on a rented L40S at $0 first.
# Usage: bash runbook/run_moe.sh <step> <instance-type> <max-minutes>
set -uo pipefail
export CR_LOCAL=${CR_LOCAL:-/home/dario/jdw-gpu}
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-10}
unset CR_EXTRA
case "$CR_LOCAL" in *" "*) echo "refusing: CR_LOCAL contains a space" >&2; exit 2 ;; esac
[ -d "$CR_LOCAL/runbook" ] || { echo "refusing: no $CR_LOCAL/runbook" >&2; exit 2; }
# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "$1" "$2" "$3" job_moe.sh JOB_MIN=$(( $3 - 20 ))
