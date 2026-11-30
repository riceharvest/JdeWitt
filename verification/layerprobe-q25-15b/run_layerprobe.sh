#!/bin/bash
set -euo pipefail
RS_DIR=$(cd "$(dirname "$0")" && pwd); cd "$RS_DIR"
export CR_LOCAL=${CR_LOCAL:-$HOME/layerprobe-cr}
export CR_LOG=${CR_LOG:-$HOME/layerprobe-cr/ledger.tsv}
source ./cr.sh
MAXMIN=${1:-45}
CR_SYNC_CTXPRUNE=0 CR_STALL_MIN=${CR_STALL_MIN:-15} \
CR_EXCLUDE="${CR_EXCLUDE:-logs/ results/ runbook/.known_hosts_* runbook/reap.log venv/}" \
CR_SYNC_MIN=${CR_SYNC_MIN:-5} \
  cr_run layerprobe "${CR_T:-rtx49-18-53-450-kn-packed.1}" "$MAXMIN" job_layerprobe.sh
