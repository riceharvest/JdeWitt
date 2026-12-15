#!/bin/bash
# Runs ON the rented CloudRift box: MMLU 5-shot at their n, both artifacts, CPU only.
#
# Transport is the lane's own launcher (runbook/capmatch_rent.sh), which rents, uploads this
# file plus the set, the two GGUFs and the pinned llama.cpp CPU asset, runs this under
# setsid/nohup with a hard deadline, copies out/ back and terminates the rental.
#
# Nothing is graded here. Raw answers only, one row at a time and flushed, so a deadline kill
# leaves an honest partial that the committed grader can still read.
set -uo pipefail
P=${P:-$HOME/capmatch}
MIN=${JOB_MIN:-600}
THREADS=${THREADS:-$(nproc)}
PARALLEL=${PARALLEL:-8}
N=${N:-0}
O=$P/out/mmlu5
S=$P/work/mmlu14042-5shot.jsonl
SRV=$P/lcpp/llama-b13097/llama-server
BIN_SHA_WANT=72fd8cda2c7c78d5a766f33bf1efffb0c62bdf61cd871eda3378f70642bfa977
SET_SHA_WANT=$(cat "$P/work/set.sha256")
BASE_SHA_WANT=67db5ebe21965b6b9612d44a315fe2cda44d893c0163561c0e0c2236d80377a5
M3_SHA_WANT=9418c98cf71ebd336869667f9b5f198c32a13c38bd820b810579b9cb7b4b1183
BASE=$P/work/q3-4b-base-q8.gguf
M3=$P/work/q3-4b-m3-rdokl.gguf

mkdir -p "$O"
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$O/wrapper.log" >&2; }

say "df -h before any large write:"; df -h | tee -a "$O/wrapper.log"

# ---- every pinned input is checked before a single token is generated ----
[ -x "$SRV" ] || { say "MISSING pinned llama-server $SRV"; exit 5; }
got=$(sha256sum "$SRV" | cut -d' ' -f1)
[ "$got" = "$BIN_SHA_WANT" ] || { say "BINARY SHA MISMATCH: $got"; exit 5; }
say "llama.cpp b13097 CPU binary verified: $got"
"$SRV" --version 2>&1 | head -2 | tee -a "$O/wrapper.log"

[ -f "$S" ] || { say "MISSING set $S"; exit 4; }
got=$(sha256sum "$S" | cut -d' ' -f1)
[ "$got" = "$SET_SHA_WANT" ] || { say "SET SHA MISMATCH: $got want $SET_SHA_WANT"; exit 4; }
say "set verified: $(wc -l < "$S") rows sha $got"

for pair in "$BASE=$BASE_SHA_WANT" "$M3=$M3_SHA_WANT"; do
  f=${pair%%=*}; want=${pair#*=}
  [ -f "$f" ] || { say "MISSING artifact $f"; exit 6; }
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { say "ARTIFACT SHA MISMATCH $f: $got want $want"; exit 6; }
  say "artifact verified: $f $got"
done

# the exact serve argv and the thinking-off environment are recorded by the driver, which
# prints each arm's argv to timeline.log and writes it into identity.txt on the box.
export HERETIC_ENABLE_THINKING=0
say "HERETIC_ENABLE_THINKING=$HERETIC_ENABLE_THINKING THREADS=$THREADS PARALLEL=$PARALLEL JOB_MIN=$MIN N=$N"

python3 "$P/runbook/drive_mmlu5.py" \
  --set "$S" --out "$O" --server "$SRV" \
  --arms "base=$BASE m3-rdokl=$M3" \
  --minutes "$MIN" --threads "$THREADS" --parallel "$PARALLEL" --n "$N"
rc=$?
say "driver exit $rc"
say "df -h after:"; df -h | tee -a "$O/wrapper.log"
exit $rc
