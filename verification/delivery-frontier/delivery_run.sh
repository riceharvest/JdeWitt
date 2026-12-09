#!/bin/bash
# Delivery-frontier runner.
#
#   bash delivery_run.sh <instance-type> <max-minutes>
#
# Why this exists instead of calling cloudrift_delivery.sh directly:
#
# 1. cr.sh rsyncs $HOME/ctxprune/ (429 MB of thousands of small files) on every rental. It is not an
#    input to this job and it saturates the one thing this lane is short of — the home uplink.
#    Measured 2026-12-09 11:20Z while that rsync ran: the sender wrote 1.05 MB in 20 s = **52 KB/s**,
#    and a concurrent 50 MB raw push did not finish inside 120 s. So that one hop is skipped by
#    shadowing `rsync` for that exact source path. Everything else goes through the real rsync with
#    --partial, so a dropped connection resumes a 4.5 GB arm instead of restarting it.
# 2. It measures the uplink on the rented box, with nothing else running, BEFORE paying for 27 GB,
#    and ABORTS (which terminates the box through cr.sh's own trap) when the projection does not
#    fit the deadline. That is the check that was missing on the first two attempts.
#
# Every cr.sh safety rail stays in force: EXIT/INT/TERM trap, one-shot reaper at deadline+20 min,
# on-box `shutdown -h` at deadline+15 min, verified terminate, ledger row.
set -uo pipefail
TYPE=${1:?instance type}
MINUTES=${2:?max minutes}
PAYLOAD=${PAYLOAD:-/mnt/hdd/delivery-upload}
export CR_LOCAL=/home/dario/jdw-deliv
export CR_LOG=${CR_LOG:-$CR_LOCAL/logs/cloudrift-jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-5}
export CR_STALL_MIN=0
mkdir -p "$CR_LOCAL/logs"

# ------------------------------------------------------------------ rsync shadow
PROBE_DONE=0
rsync() {
  case "$*" in
    *"/home/dario/ctxprune/"*)
      echo "[skip] \$HOME/ctxprune/ -> box: 429 MB of small files, not an input to this job" >&2
      return 0 ;;
    *"$PAYLOAD/"*)
      if [ "${PROBE_DONE:-0}" = 0 ]; then
        PROBE_DONE=1
        local t0 t1 secs kbs pj pay
        pay=$(du -smL "$PAYLOAD" 2>/dev/null | cut -f1); pay=${pay:-0}
        t0=$(date +%s)
        if ! dd if=/dev/urandom bs=1M count=20 2>/dev/null | "${CR_SSH[@]}" 'cat > /dev/null'; then
          echo "[uplink] probe FAILED (box refused a 20 MB push)" >&2
        else
          t1=$(date +%s); secs=$(( t1 - t0 )); [ "$secs" -lt 1 ] && secs=1
          kbs=$(( 20 * 1024 / secs ))
          pj=$(( pay * 1024 / kbs * 100 / 70 / 60 ))
          echo "[uplink] 20 MB in ${secs} s = ${kbs} KB/s ($(( kbs / 1024 )) MB/s); payload ${pay} MB -> ${pj} min at 70 %"
          # leave 15 min for the job's own first serve and 10 min of slack
          if [ "$pj" -gt $(( MINUTES - 25 )) ]; then
            echo "[uplink] REFUSING: ${pj} min of transfer does not fit a ${MINUTES} min rental." >&2
            echo "[uplink] a rent that cannot be filled is a rent that must be terminated now." >&2
            return 1
          fi
        fi
      fi ;;
  esac
  command rsync --partial "$@"
}

source /home/dario/ctxprune-v2/runbook/cr.sh
CR_PRICE[$TYPE]=${PRICE:-0.39}

ARMS=$(grep -a '^ARMS=' "$CR_LOCAL/runbook/job_delivery.env" | head -1 | cut -d= -f2- | tr -d "'")
ARMS_SHA=$(grep -a '^ARMS_SHA=' "$CR_LOCAL/runbook/job_delivery.env" | head -1 | cut -d= -f2- | tr -d "'")
export ARMS ARMS_SHA
export CR_EXTRA="$PAYLOAD=ctxprune-v2/work/arms"
export SLOT_CTX=${SLOT:-4096} CAP=${CAP:-4096} JOB_MIN=$(( MINUTES - 40 ))
echo "[run] payload: $(du -smL "$PAYLOAD" 2>/dev/null | cut -f1) MB in $(ls "$PAYLOAD" | wc -l) arms"
echo "[run] arms: $ARMS"

cr_run "delivery" "$TYPE" "$MINUTES" job_delivery.sh ctxprune-v2/runbook/job_delivery.env

echo "=== instances still Active|Initializing|Deactivating (must be empty of delivery) ==="
cr_alive || true
