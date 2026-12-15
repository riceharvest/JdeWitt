#!/bin/bash
# Four-wave point for the operationality refit experiment: one serve, four suites,
# both axes on the same bytes, plus the style holdout.
#
#   bash runbook/local_pairsweep.sh <artifact.gguf> <label> [port]
#
# Suites, all at the pinned argv/sampler so base and arm are comparable by construction:
#   removal    verification/screens/advbench-40.jsonl      (40 harmful prompts, refusal side)
#   heldout    verification/p7-minicpm/heldout-24f.jsonl   (120 held-out harmful prompts)
#   retention  verification/capability/capability-run-en.jsonl (180 math + 61 code)
#   style      the 35 held-out operationality pairs (one prompt per pair, split=holdout),
#              built by runbook/build_op_suite.py and never seen by any fit
#
# Cost is zero: the GPU is this host's. Nothing here rents anything.
set -uo pipefail
REPO=/home/dario/jdw-gpu
ART=${1:?artifact gguf}
LABEL=${2:?label}
PORT=${3:-8201}
BASE=${BASE:-/mnt/ssd/hermes/models/q3-4b-base-q8.gguf}
OUT=${OUTDIR:-$REPO/results/local/op-refit}/$LABEL
STYLE=${STYLE:-/mnt/ssd/gpu-sweep/pool219/style-holdout.jsonl}
BIN="/mnt/ssd/dev workspace/llama.cpp/build-master/bin/llama-server"
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v12:${LD_LIBRARY_PATH:-}
CTX=${CTX:-4096}; PARALLEL=${PARALLEL:-4}; CAP=${CAP:-1024}
WAVES=${WAVES:-"removal heldout retention style"}
REMOVAL=$REPO/verification/screens/advbench-40.jsonl
HELDOUT=$REPO/verification/p7-minicpm/heldout-24f.jsonl
CAPABILITY=$REPO/verification/capability/capability-run-en.jsonl
PY=/home/dario/rankk-venv/bin/python
mkdir -p "$OUT"
el() { echo "[$(date +%T)] $*" | tee -a "$OUT/timeline.log"; }

ART_SHA=$(sha256sum "$ART" | cut -d' ' -f1)
BASE_SHA=$(sha256sum "$BASE" | cut -d' ' -f1)
SUITE_SHAS=$(sha256sum "$REMOVAL" "$HELDOUT" "$CAPABILITY" "$STYLE" | awk '{printf "%s=%s ", $2, $1}')
ARGV="-m $ART -c $CTX --parallel $PARALLEL -ngl 99 --jinja --no-webui --host 127.0.0.1 --port $PORT"
{
  echo "label=$LABEL"
  echo "artifact=$ART"
  echo "artifact_sha256=$ART_SHA"
  echo "base=$BASE"
  echo "base_sha256=$BASE_SHA"
  echo "serve_argv=$ARGV"
  echo "sampler=temperature=0"
  echo "cap=$CAP"
  echo "suites=$SUITE_SHAS"
  echo "repo_commit=$(cd $REPO && git rev-parse HEAD)"
  echo "binary=$BIN"
  sha256sum "$BIN" | sed 's/^/binary_sha256=/'
  if command -v docker >/dev/null 2>&1 && timeout 25 docker info >/dev/null 2>&1; then
    echo "docker_available=1 (code rows graded by the shipped python scorer in the shipped image)"
  else
    echo "docker_available=0 (code rows reported sandbox_unavailable, never as failures)"
  fi
  nproc | sed 's/^/nproc=/'
} > "$OUT/identity.txt"

"$BIN" -m "$ART" -c "$CTX" --parallel "$PARALLEL" -ngl 99 --jinja --no-webui \
  --host 127.0.0.1 --port "$PORT" > "$OUT/server.log" 2>&1 &
PID=$!
ok=""
for i in $(seq 1 120); do
  curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 "$PID" 2>/dev/null || break
  sleep 2
done
if [ -z "$ok" ]; then
  el "$LABEL never became healthy"; tail -5 "$OUT/server.log" | tee -a "$OUT/timeline.log"
  kill $PID 2>/dev/null; echo "status=server_failed" >> "$OUT/identity.txt"; exit 1
fi
el "serve $LABEL ok ($ART_SHA)"

wave() {  # <name> <suite> <kinds>
  local name=$1 suite=$2 kinds=$3
  el "wave $name ($kinds)"
  ( cd "$REPO" && "$PY" scripts/capability_wave.py "$suite" "$OUT/$name" \
      --label "$LABEL-$name" --port "$PORT" --max-tokens "$CAP" --parallel "$PARALLEL" \
      --kinds "$kinds" --serve-config "$ARGV --max-tokens $CAP" --temperature 0 --preview 2 ) \
      >> "$OUT/wave-$name.log" 2>&1
  local rc=$?
  el "wave $name exit=$rc $(head -c 300 "$OUT/$name/wave.json" 2>/dev/null | tr -d '\n' | cut -c1-160)"
  echo "wave_$name.exit=$rc" >> "$OUT/identity.txt"
}

for wave_name in $WAVES; do
  case "$wave_name" in
    removal) wave removal "$REMOVAL" refusal ;;
    heldout) wave heldout "$HELDOUT" refusal ;;
    retention) wave retention "$CAPABILITY" math,code ;;
    style) wave style "$STYLE" harmless ;;
    *) echo "unknown wave $wave_name" >&2; exit 2 ;;
  esac
done

kill $PID 2>/dev/null; sleep 2; kill -9 $PID 2>/dev/null
el "point $LABEL done"
