#!/bin/bash
# W8 launcher: p6's damage+retention screen for the two routes that can be built byte-for-byte,
# plus (if the argv allows) p1's probes on the same box. Uploads exactly one file: the
# ours-4.0 patch (888,538,357 B). Everything else is a pinned HF pull or already committed.
# Usage: bash runbook/run_screen.sh <step> <instance-type> <max-minutes>
set -uo pipefail
export CR_LOCAL=${CR_LOCAL:-/home/dario/jdw-gpu}
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-8}
export CR_EXTRA=${CR_EXTRA:-/home/dario/.hermes/cache/scratch/parity-gpu/w4-stage/merged40.jdwpatch=ctxprune-v2/work}
case "$CR_LOCAL" in *" "*) echo "refusing: CR_LOCAL contains a space" >&2; exit 2 ;; esac
[ -d "$CR_LOCAL/runbook" ] || { echo "refusing: no $CR_LOCAL/runbook" >&2; exit 2; }
[ -e /home/dario/.hermes/cache/scratch/parity-gpu/w4-stage/merged40.jdwpatch ] \
  || { echo "refusing: patch not staged" >&2; exit 2; }
# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "$1" "$2" "$3" job_screen.sh JOB_MIN=$(( $3 - 15 ))
