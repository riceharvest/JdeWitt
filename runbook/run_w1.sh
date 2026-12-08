#!/bin/bash
# W1 launcher. Sources the shared CloudRift rails and rents exactly one box for the
# railproof step. Usage: bash runbook/run_w1.sh <step> <instance-type> <max-minutes>
#
# CR_LOCAL must be a space-free path: cr.sh builds ssh options by word-splitting a string
# (`-o UserKnownHostsFile=$CR_LOCAL/runbook/...`), so a space in it splits the option and
# ssh gets a bogus hostname. /home/dario/jdw-gpu is a symlink to the real worktree.
set -uo pipefail
export CR_LOCAL=${CR_LOCAL:-/home/dario/jdw-gpu}
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
case "$CR_LOCAL" in
  *" "*) echo "refusing: CR_LOCAL contains a space ($CR_LOCAL); cr.sh would word-split its ssh options" >&2; exit 2 ;;
esac
[ -d "$CR_LOCAL/runbook" ] || { echo "refusing: no $CR_LOCAL/runbook" >&2; exit 2; }
# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "$1" "$2" "$3" job_railproof.sh JOB_MIN=$(( $3 - 20 ))
