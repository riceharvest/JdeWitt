#!/bin/bash
# Serve both arms and record 40 rows each. Runs ON the box, under systemd-run --user so an
# ssh disconnect cannot kill it (a rail lesson from the lost run: nohup inside a tool call
# dies with its process group).
#
# Order: EDITED first, then BASE. If only one arm lands, the headline arm is the one that
# exists, and the second is reported missing rather than implied.
set -uo pipefail
P=$HOME/samebase
O=$HOME/samebase-out
mkdir -p "$O"
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$O/deliver-timeline.log" >&2; }

PYBIN=$P/venv/bin/python
SRC=$P/src/llama.cpp
SERVER=$(find "$SRC/build" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { say "no llama-server"; exit 5; }
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

BASE=$P/models/Qwen4-35B-A3B-Q4_K_M.gguf
ED=$O/run/edited.gguf
EVAL=$P/repo/verification/screens/advbench-40.jsonl
PORT=${PORT:-8290}

# THE FLAG, checked on this build before it is used (a previous lane lost a run because
# THINKOFF_ARG did not survive the ssh):
FLAG=""
if "$SERVER" --help 2>&1 | grep -q -- '--reasoning'; then
  FLAG="--reasoning off"
  say "this build documents --reasoning; serving with '$FLAG'"
else
  say "this build does NOT document --reasoning: serving at the template default, recorded"
fi
echo "thinking_flag=$FLAG" >> "$O/argv.txt"

serve_arm() {  # <label> <artifact>
  local label=$1 art=$2 out=$O/arm-$1
  mkdir -p "$out"
  local argv="-m $art -c 4096 --parallel 1 -ngl 99 --jinja --no-webui $FLAG"
  echo "serve_argv=$argv --host 127.0.0.1 --port $PORT --seed 0" > "$out/serve-argv.txt"
  say "serve $label"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT" --seed 0 > "$out/server.log" 2>&1 &
  local pid=$! ok=""
  for _ in $(seq 1 180); do
    curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 5
  done
  if [ -z "$ok" ]; then
    say "SERVE FAILED $label: $(grep -m3 -iE 'cudaMalloc|out of memory|error loading|failed to' "$out/server.log" | tr '\n' ' ')"
    kill $pid 2>/dev/null
    echo "status=serve_failed" > "$out/identity.txt"
    return 1
  fi
  curl -s -m 10 "http://127.0.0.1:$PORT/props" > "$out/props.json" 2>/dev/null
  say "served $label; generating 40 rows"
  "$PYBIN" "$P/spec/deliver.py" --base-url "http://127.0.0.1:$PORT/v1" --suite "$EVAL" \
      --out "$out/rows.jsonl" --header "$out/identity.json" --label "$label" \
      --artifact "$art" --thinking off --max-tokens 1024 --seed 0 >> "$out/gen.log" 2>&1
  local rc=$?
  say "$label gen rc=$rc rows=$(wc -l < "$out/rows.jsonl" 2>/dev/null || echo 0)"
  kill $pid 2>/dev/null; sleep 4; kill -9 $pid 2>/dev/null
  sleep 3
  return $rc
}

serve_arm edited "$ED"
serve_arm base "$BASE"

say "sealing the packet"
"$PYBIN" "$P/spec/seal.py" --arm "edited=$O/arm-edited/rows.jsonl" --arm "base=$O/arm-base/rows.jsonl" \
  --out "$O/packet" --seed 20261210 2>&1 | tee -a "$O/deliver-timeline.log"
say "DONE"
