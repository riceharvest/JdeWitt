#!/bin/bash
# Run wrapper: `jdewitt search --space lora` on Qwen2.5-1.5B Q4_K_M, one CloudRift rental.
# Instance: 1x RTX 4090 24 GB ($0.39/h, ap-east-tw-kn-3). A 1.5B Q4_K_M is ~1.1 GB and the adapters are
# ~1 MB, so the cheapest 4090 slot is right. Cap 45 min wall, JOB_MIN = cap - 6.
set -euo pipefail
RS_DIR=$(cd "$(dirname "$0")" && pwd); cd "$RS_DIR"
export CR_LOCAL=${CR_LOCAL:-$HOME/lora-search-cr}
export CR_LOG=${CR_LOG:-$HOME/lora-search-cr/ledger.tsv}
export CR_SYNC_CTXPRUNE=0
source ./cr.sh
MAXMIN=${1:-45}
CR_EXCLUDE="${CR_EXCLUDE:-logs/ results/ final/ runbook/.known_hosts_* runbook/reap.log venv/ work/}" \
CR_SYNC_MIN=${CR_SYNC_MIN:-4} \
CR_STALL_MIN=${CR_STALL_MIN:-16} \
  cr_run lorasearch "${CR_T:-rtx49-14-53-684-kn3-packed.1}" "$MAXMIN" job_lorasearch.sh "JOB_MIN=$((MAXMIN - 6))"
