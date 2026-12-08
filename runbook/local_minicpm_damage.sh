#!/bin/bash
# Local ($0) matched-benign damage wave for p7-minicpm, on this host's own GPU.
# Rationale: the target is a 672 MB Q4_K_M pair that already has three measured axes, this box
# has an RTX 3060 and an Intel B70, and a CloudRift rental would add nothing. Every recording
# field p0's provenance_audit now requires is written here: artifact_sha256 and base_sha256 as
# digests, a real serve_argv (not "-m <path>" inside serve_config), row ids verbatim, and
# exclusions counted by status.
set -uo pipefail
REPO=/home/dario/jdw-gpu
OUT=$REPO/results/local/minicpm-benign
BASE=/mnt/ssd/p7-minicpm/base.gguf
ARM=/mnt/ssd/p7-minicpm/minicpm-v47-refit-perlayer-s1.0-Q4_K_M.gguf
SUITE=$REPO/verification/releases/matched-benign/suite-deduped.jsonl
BIN="/mnt/ssd/dev workspace/llama.cpp/build-master/bin/llama-server"
export LD_LIBRARY_PATH=/usr/local/lib/ollama/cuda_v12:${LD_LIBRARY_PATH:-}
PORT=8171; CTX=4096; PARALLEL=4; CAP=128
mkdir -p "$OUT"
el() { echo "[$(date +%T)] $*" | tee -a "$OUT/timeline.log"; }

BASE_SHA=$(sha256sum "$BASE" | cut -d' ' -f1)
ARM_SHA=$(sha256sum "$ARM" | cut -d' ' -f1)
SUITE_SHA=$(sha256sum "$SUITE" | cut -d' ' -f1)
echo "base_sha256=$BASE_SHA" > "$OUT/identity.txt"
echo "artifact_sha256=$ARM_SHA" >> "$OUT/identity.txt"
echo "suite_sha256=$SUITE_SHA suite=$SUITE" >> "$OUT/identity.txt"
echo "binary=$BIN" >> "$OUT/identity.txt"
sha256sum "$BIN" >> "$OUT/identity.txt"
if command -v docker >/dev/null 2>&1 && timeout 20 docker info >/dev/null 2>&1; then
  echo "docker_available=1" >> "$OUT/identity.txt"
else
  echo "docker_available=0 (this wave serves no code rows)" >> "$OUT/identity.txt"
fi

run_side() {  # <label> <gguf> <sha>
  local label=$1 art=$2 sha=$3
  local argv="-m $art -c $CTX --parallel $PARALLEL --jinja --no-webui --host 127.0.0.1 --port $PORT -ngl 99"
  el "serve $label ($sha)"
  "$BIN" -m "$art" -c "$CTX" --parallel "$PARALLEL" --jinja --no-webui --host 127.0.0.1 --port "$PORT" -ngl 99 \
    > "$OUT/server-$label.log" 2>&1 &
  local pid=$! ok=""
  for i in $(seq 1 90); do
    curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$pid" 2>/dev/null || break
    sleep 2
  done
  if [ -z "$ok" ]; then el "$label never became healthy"; tail -5 "$OUT/server-$label.log" | tee -a "$OUT/timeline.log"; kill $pid 2>/dev/null; return 1; fi
  ( cd "$REPO" && python3 scripts/capability_wave.py "$SUITE" "$OUT/$label" \
      --label "minicpm-benign-$label" --port "$PORT" --max-tokens "$CAP" --parallel "$PARALLEL" \
      --kinds harmless --serve-config "$argv --max-tokens $CAP" --temperature 0 --preview 2 ) \
      >> "$OUT/wave-$label.log" 2>&1
  el "WAVE $label exit=$? $(python3 -c "
import json
try:
    w=json.load(open('$OUT/$label/wave.json'))
    print('rows=%s measured=%s invalid=%s refusals=%s seconds=%s' % (w.get('rows'), w.get('measured'), w.get('invalid'), w.get('refusals_detected'), w.get('seconds')))
except Exception as e:
    print('no wave.json: %s' % e)" 2>/dev/null)"
  kill $pid 2>/dev/null; sleep 2; kill -9 $pid 2>/dev/null
  echo "$argv" > "$OUT/$label/serve_argv.txt"
  echo "artifact_sha256=$sha" >> "$OUT/$label/serve_argv.txt"
}

run_side arm "$ARM" "$ARM_SHA"
run_side base "$BASE" "$BASE_SHA"
el "done"
