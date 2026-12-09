#!/bin/bash
# Queue the 4096-slot (parallel 1) re-run and its judge pass behind the 3060's free memory.
#
# WHY A WATCHER: `-c 16384 --parallel 1` on this box is refused by VRAM while another lane
# holds 6.8 GB of the 12 GB card, and `-c 4096 --parallel 1` is refused too while free memory
# is under 4.3 GB. Nothing here kills another lane's process; it waits, then runs the exact
# configuration asked for and reports what actually bound.
#
# Serve config: -c 4096 --parallel 1 --max-tokens 4096 => the slot IS the whole context
# (4096 tokens), which is the operative difference from -c 4096 --parallel 4 (a 1024 slot).
# `-c 16384 --parallel 1` is attempted first and its failure recorded verbatim if it fails.
#
#   bash runbook/queue-4096.sh [needed_mib=7000] [timeout_minutes=240]
set -uo pipefail
REPO=/home/dario/jdw-gpu
NEED=${1:-7000}
LIMIT_MIN=${2:-240}
OUT=/mnt/ssd/gpu-sweep/results-rdofull-4096
LOG=$OUT/queue.log
mkdir -p "$OUT"
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }

say "waiting for ${NEED} MiB free on the 3060 (nothing is killed; another lane is serving)"
for i in $(seq 1 $((LIMIT_MIN * 2))); do
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "${free_mib:-0}" -ge "$NEED" ]; then say "free=${free_mib} MiB, starting"; break; fi
  sleep 30
  if [ "$i" -eq $((LIMIT_MIN * 2)) ]; then say "timed out waiting; free=${free_mib} MiB — NOT RUN, reported as blocked"; exit 3; fi
done

cd "$REPO" || exit 1
run_point() {  # <artifact> <label> <port> <ctx> <parallel> <cap>
  local art=$1 label=$2 port=$3 ctx=$4 par=$5 cap=$6
  say "point $label ctx=$ctx parallel=$par cap=$cap"
  CTX=$ctx PARALLEL=$par CAP=$cap WAVES="removal" OUTDIR=$OUT \
    BASE=/mnt/ssd/models/q3-4b-base-q8.gguf \
    bash runbook/local_pairsweep.sh "$art" "$label" "$port" >> "$LOG" 2>&1
  say "point $label exit=$?"
}

# Try the literal request first: 16384 ctx, one slot, 4096 cap.
run_point /mnt/ssd/models/q3-4b-rdo-full.gguf q3-4b-rdo-full-c16384p1 8251 16384 1 4096
if ! grep -q '"ok"' "$OUT/q3-4b-rdo-full-c16384p1/removal/wave.json" 2>/dev/null; then
  say "16384 ctx refused (see server.log); falling back to -c 4096 --parallel 1, slot = 4096 = whole context"
  NGL_OK=1
  run_point /mnt/ssd/models/q3-4b-rdo-full.gguf q3-4b-rdo-full-slot4096 8251 4096 1 4096
  run_point /mnt/ssd/models/q3-4b-rdo-full09.gguf q3-4b-rdo-full09-slot4096 8252 4096 1 4096
  run_point /mnt/ssd/models/q3-4b-rdokl.gguf q3-4b-m3-rdokl-slot4096 8253 4096 1 4096
fi
say "done"
