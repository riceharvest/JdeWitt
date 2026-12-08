#!/bin/bash
# Upload abort rail for W4 (coordinator condition: abort if the transfer holds under 5 MB/s
# after the first GB). Watches the size of ~/work on the box and terminates the runner, which
# ends the wave through cr.sh's rail 1 (copy results, terminate, ledger).
#   usage: bash runbook/w4_upload_monitor.sh [step] [min_mb_s] [after_bytes]
set -uo pipefail
STEP=${1:-cert27b}
MIN_MB=${2:-5}
AFTER=${3:-1000000000}
S=/home/dario/jdw-gpu/logs/.cr-$STEP.state
LOG=/tmp/w4-monitor.log
: > "$LOG"
echo "[monitor] waiting for $S" >> "$LOG"
for _ in $(seq 1 120); do grep -q '^target=' "$S" 2>/dev/null && grep -q '^port=' "$S" 2>/dev/null && break; sleep 5; done
target=$(grep -a '^target=' "$S" | tail -1 | cut -d= -f2-)
port=$(grep -a '^port=' "$S" | tail -1 | cut -d= -f2-)
id=$(grep -a '^id=' "$S" | tail -1 | cut -d= -f2-)
pid=$(grep -a '^pid=' "$S" | tail -1 | cut -d= -f2-)
kh=/home/dario/jdw-gpu/runbook/.known_hosts_$id
[ -n "$target" ] && [ -n "$port" ] || { echo "[monitor] no target/port; nothing to watch" >> "$LOG"; exit 0; }
host=${target#*@}
echo "[monitor] watching $host:$port (instance $id, runner pid $pid) for work/ growth" >> "$LOG"
prev_size=0; prev_t=$(date +%s); hits=0
while kill -0 "${pid:-0}" 2>/dev/null; do
  size=$(ssh -i "$HOME/.ssh/cloudrift_ed25519" -p "$port" -o UserKnownHostsFile="$kh" \
          -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=10 "$target" \
          'du -sb ~/ctxprune-v2/work 2>/dev/null | cut -f1' 2>/dev/null)
  now=$(date +%s)
  if [ -n "$size" ] && [ "$size" -ge "$AFTER" ]; then
    dt=$(( now - prev_t )); ds=$(( size - prev_size ))
    if [ "$dt" -ge 30 ] && [ "$ds" -ge 0 ]; then
      mb=$(awk -v a="$ds" -v b="$dt" 'BEGIN{printf "%.2f", a/1048576/b}')
      echo "[monitor] $(date -u +%T) size=$size rate=${mb} MB/s" >> "$LOG"
      if awk -v r="$mb" -v m="$MIN_MB" 'BEGIN{exit !(r < m)}'; then
        hits=$((hits+1))
        if [ "$hits" -ge 2 ]; then
          echo "[monitor] $(date -u +%T) ABORT: ${mb} MB/s < ${MIN_MB} MB/s after $size bytes; terminating runner $pid and its transfer child" >> "$LOG"
          # bash runs a trap only after the foreground child returns, so the rsync/scp must be
          # signalled as well or the meter keeps running while the runner waits for it
          pkill -TERM -P "$pid" 2>/dev/null
          kill -TERM "$pid" 2>/dev/null
          exit 0
        fi
      else
        hits=0
      fi
      prev_size=$size; prev_t=$now
    fi
  elif [ -n "$size" ]; then
    echo "[monitor] $(date -u +%T) size=$size (not yet past $AFTER)" >> "$LOG"
  fi
  sleep 20
done
echo "[monitor] runner gone; monitor exits" >> "$LOG"
