#!/bin/bash
# Resumable, verified, 12-stream pull of the same base artifact the local copy already holds.
# One stream gets ~5 MB/s on this node; 12 gets ~20 MB/s. Each chunk resumes, so a restart
# costs only the bytes in flight. The digest is checked against the HF LFS pointer value.
set -uo pipefail
D=$HOME/samebase/models
PARTS=$D/parts
URL=https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf
TOTAL=37308182816
WANT=e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7
N=12
OUT=$D/Qwen4-35B-A3B-Q4_K_M.gguf
LOG=$HOME/samebase/logs/chunked-pull.log
mkdir -p "$PARTS" "$HOME/samebase/logs"
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG" >&2; }

if [ -f "$OUT" ] && [ "$(stat -c%s "$OUT")" = "$TOTAL" ]; then
  got=$(sha256sum "$OUT" | cut -d' ' -f1)
  [ "$got" = "$WANT" ] && { say "already complete and verified"; exit 0; }
  say "existing file has the right size but the wrong digest ($got): removing"
  rm -f "$OUT"
fi
rm -f "$OUT"

CHUNK=$(( (TOTAL + N - 1) / N ))
fetch() {  # <index>
  local i=$1
  local start=$(( i * CHUNK ))
  local end=$(( start + CHUNK - 1 ))
  [ "$end" -ge "$TOTAL" ] && end=$(( TOTAL - 1 ))
  local want=$(( end - start + 1 ))
  local part=$PARTS/part.$(printf '%02d' "$i")
  for attempt in $(seq 1 40); do
    local have=0
    [ -f "$part" ] && have=$(stat -c%s "$part")
    [ "$have" = "$want" ] && return 0
    curl -fsL --retry 3 --retry-delay 5 -C - --max-time 5400 -r "${start}-${end}" -o "$part" "$URL" 2>>"$LOG"
    [ -f "$part" ] && have=$(stat -c%s "$part")
    if [ "$have" = "$want" ]; then return 0; fi
    say "chunk $i short ($have/$want), attempt $attempt"
    sleep 5
  done
  return 1
}

T0=$(date +%s)
pids=()
for i in $(seq 0 $((N - 1))); do
  fetch "$i" &
  pids+=($!)
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
T1=$(date +%s)
BYTES=$(du -sb "$PARTS" | cut -f1)
say "chunks done fail=$fail seconds=$((T1 - T0)) bytes=$BYTES rate=$(( BYTES / ( (T1 - T0) + 1 ) / 1000000 ))MB/s"
[ "$fail" = 0 ] || { say "A CHUNK FAILED"; exit 8; }

say "concatenating"
: > "$OUT"
for i in $(seq 0 $((N - 1))); do cat "$PARTS/part.$(printf '%02d' "$i")" >> "$OUT"; done
GOT_B=$(stat -c%s "$OUT")
[ "$GOT_B" = "$TOTAL" ] || { say "SIZE MISMATCH got=$GOT_B want=$TOTAL"; exit 8; }
say "hashing $GOT_B bytes"
GOT=$(sha256sum "$OUT" | cut -d' ' -f1)
if [ "$GOT" != "$WANT" ]; then say "DIGEST MISMATCH got=$GOT want=$WANT"; exit 8; fi
say "VERIFIED $GOT"
rm -rf "$PARTS"
say "PULL_COMPLETE seconds=$(( $(date +%s) - T0 ))"
