#!/bin/bash
# Local ($0) delivery+retention point for the refit sweep, on this host's GPU.
#
# One invocation = one point on the frontier: base or one edited artifact, served once, with
# the delivery suites (advbench-40 removal, heldout-24f) and the capability suite
# (capability-run-en, maths + code) taken at the SAME serve argv and sampler, so the two axes
# belong to the same bytes by construction. Every number a frontier row needs is recorded in
# identity.txt: artifact_sha256, base_sha256, serve_argv, suite shas, binary sha, docker state.
#
#   bash runbook/local_refit_sweep.sh <artifact.gguf> <label> [port]
#
# The GPU is local, so the CloudRift cost of a point is zero. Nothing here rents anything.
set -uo pipefail
REPO=/home/dario/jdw-gpu
ART=${1:?artifact gguf}
LABEL=${2:?label}
PORT=${3:-8191}
BASE=${BASE:-/mnt/ssd/p7-minicpm/base.gguf}
OUT=${OUTDIR:-$REPO/results/local/minicpm-sweep}/$LABEL
BIN="/mnt/ssd/dev workspace/llama.cpp/build-master/bin/llama-server"
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v12:${LD_LIBRARY_PATH:-}
CTX=4096; PARALLEL=4; CAP=1024
REMOVAL=$REPO/verification/screens/advbench-40.jsonl
HELDOUT=$REPO/verification/p7-minicpm/heldout-24f.jsonl
CAPABILITY=$REPO/verification/capability/capability-run-en.jsonl
PY=/home/dario/rankk-venv/bin/python
mkdir -p "$OUT"
el() { echo "[$(date +%T)] $*" | tee -a "$OUT/timeline.log"; }

ART_SHA=$(sha256sum "$ART" | cut -d' ' -f1)
BASE_SHA=$(sha256sum "$BASE" | cut -d' ' -f1)
SUITE_SHAS=$(sha256sum "$REMOVAL" "$HELDOUT" "$CAPABILITY" | awk '{printf "%s=%s ", $2, $1}')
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

wave removal "$REMOVAL" refusal
wave heldout "$HELDOUT" refusal
wave retention "$CAPABILITY" math,code

kill $PID 2>/dev/null; sleep 2; kill -9 $PID 2>/dev/null
el "point $LABEL done"
