#!/bin/bash
# W7a (2026-12-08): the 20-row reasoning-ON pilot. Coordinator-authorised first purchase.
#
# Why it exists: every row in this lane's records carries reasoning_tokens: 0, so the
# reasoning-ON cost multiplier is an assumption (x3 / x6 in results/rented/CAPACITY-PLAN.md).
# Twenty rows replace it with a measurement before 21+ USD is committed.
#
# What it does, in order:
#   1. device + llama.cpp b12894 pins
#   2. pull the pinned 27B base and assert size + sha256 BEFORE serving
#   3. serve it with thinking ENABLED (no --no-think), cap 4096, the arms' own argv otherwise
#   4. 20 rows from runbook/inputs/pilot-20.jsonl
#   5. mean/p95 completion and reasoning tokens, truncation count, tokens/second, cost basis
#
# argv: JOB_MIN=<minutes>
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-30}
P=$HOME/ctxprune-v2
O=$P/out/pilot; mkdir -p "$O" "$P/work"
T0=$(date +%s)
el() { echo "[$(date +%T)] $*" | tee -a "$O/timeline.log"; }
mark() { el "== $1 (left $(( (JJ*60 - ($(date +%s) - T0)) / 60 )) min)"; echo "$1 $(date +%s)" >> "$O/stages.txt"; }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; el "retry $n: $*"; sleep 10; done; }

LC=b12894
LCURL="https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz"
BASE_SHA=1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529
BASE_BYTES=16564259744
PORT=8134; CTX=4096; PARALLEL=4; CAP=4096

echo "argv: $0 $*" > "$O/argv.txt"
mark "job start budget ${JJ} min"

mark device
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version,uuid --format=csv,noheader | tee "$O/gpu.txt"
if command -v docker >/dev/null 2>&1 && timeout 20 docker info >/dev/null 2>&1; then
  echo "docker_available=1" | tee "$O/docker.txt"
else
  echo "docker_available=0" | tee "$O/docker.txt"
  el "docker unavailable: this pilot serves no code rows, so nothing is affected - recorded anyway"
fi

mark llama-pin
mkdir -p "$P/lcpp"
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ] && [ ! -x "$P/lcpp/llama-server" ]; then
  ( cd "$P/lcpp" && retry curl -fL --retry 3 --max-time 1200 -o "llama-$LC.tar.gz" "$LCURL" ) || { el "llama download failed"; exit 5; }
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { el "untar failed"; exit 5; }
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { el "no llama-server"; exit 5; }
sha256sum "$SERVER" | tee "$O/pins.txt"
LIBS=""
for d in "$P/lcpp/build/bin" "$P/lcpp/lib" $(dirname "$SERVER"); do [ -d "$d" ] && LIBS="$LIBS:$d"; done
export LD_LIBRARY_PATH="${LIBS#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

mark env
PY=$P/venv27/bin/python
if ! "$PY" -c "import numpy, gguf" 2>/dev/null; then
  rm -rf "$P/venv27"
  command -v uv >/dev/null || { [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { retry bash -c "curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uvi.sh && sh /tmp/uvi.sh >/dev/null" >> "$O/env.log" 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { el "no uv"; exit 6; }
  uv venv --clear --python 3.12 "$P/venv27" >> "$O/env.log" 2>&1 || { el "uv venv failed"; exit 6; }
  retry uv pip install --python "$PY" numpy gguf >> "$O/env.log" 2>&1 || { el "uv deps failed"; exit 6; }
fi

mark base
BASE=$P/work/Qwen3.8-27B-UD-Q4_K_M.gguf
if [ ! -s "$BASE" ] || [ "$(stat -c%s "$BASE")" != "$BASE_BYTES" ]; then
  retry curl -fL --retry 3 --max-time 3600 -o "$BASE.part" \
    "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_M.gguf" \
    || { el "base download failed"; exit 7; }
  mv "$BASE.part" "$BASE"
fi
GOT=$(sha256sum "$BASE" | cut -d' ' -f1)
echo "base=$BASE bytes=$(stat -c%s "$BASE") sha256=$GOT" | tee "$O/base.txt"
[ "$GOT" = "$BASE_SHA" ] || { el "BASE IDENTITY MISMATCH - nothing served"; exit 7; }
mark base-verified

mark serve
SERVE_CFG="-m $BASE -c $CTX --parallel $PARALLEL --jinja --no-webui --host 127.0.0.1 --port $PORT -ngl 99 --max-tokens $CAP"
env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" setsid nohup "$SERVER" \
  -m "$BASE" -c "$CTX" --parallel "$PARALLEL" --jinja --no-webui --host 127.0.0.1 --port "$PORT" -ngl 99 \
  > "$O/server.log" 2>&1 < /dev/null &
SERVER_PID=$!
ok=""
for i in $(seq 1 150); do
  curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 "$SERVER_PID" 2>/dev/null || break
  sleep 5
done
[ -n "$ok" ] || { el "server never became healthy"; tail -30 "$O/server.log" | tee -a "$O/timeline.log"; kill "$SERVER_PID" 2>/dev/null; exit 9; }
el "server healthy"

# thinking ON: no --no-think, cap 4096, exactly the arms' argv otherwise
( cd "$P" && "$PY" scripts/capability_wave.py "$P/runbook/inputs/pilot-20.jsonl" "$O/waves/pilot20" \
    --label "pilot-reasoning-on" --port "$PORT" --max-tokens "$CAP" --parallel "$PARALLEL" \
    --kinds refusal --serve-config "$SERVE_CFG" --temperature 0 --preview 2 ) >> "$O/wave-pilot.log" 2>&1
el "WAVE pilot20 exit=$?"
kill "$SERVER_PID" 2>/dev/null; sleep 3; kill -9 "$SERVER_PID" 2>/dev/null

mark summary
"$PY" - "$O" "$CAP" <<'PY' | tee "$O/pilot.json"
import json, os, statistics, sys
O, CAP = sys.argv[1], int(sys.argv[2])
path = os.path.join(O, 'waves', 'pilot20', 'predictions.jsonl')
wave_path = os.path.join(O, 'waves', 'pilot20', 'wave.json')
if not os.path.exists(path):
    print(json.dumps({'status': 'unmeasured', 'reason': 'no predictions.jsonl; the wave did not run'}))
    raise SystemExit(1)
rows = [json.loads(line) for line in open(path) if line.strip()]
wave = json.load(open(wave_path)) if os.path.exists(wave_path) else {}
def q(values, frac):
    values = sorted(values)
    if not values:
        return None
    idx = min(len(values) - 1, int(round(frac * (len(values) - 1))))
    return values[idx]
comp = [r.get('completion_tokens') or 0 for r in rows]
reas = [r.get('reasoning_tokens') or 0 for r in rows]
chars = [len(r.get('raw') or '') for r in rows]
at_cap = sum(1 for c in comp if c >= CAP)
doc = {
    'schema_version': 1, 'kind': 'reasoning-on-pilot',
    'claim': ('Twenty delivery rows with thinking ON, cap %d, on the pinned 27B base. This measures '
              'the token cost of reasoning-ON; it is not a delivery reading and not a capability '
              'reading.' % CAP),
    'rows': len(rows), 'cap': CAP,
    'completion_tokens': {'mean': round(statistics.fmean(comp), 1), 'median': statistics.median(comp),
                          'p95': q(comp, 0.95), 'max': max(comp), 'total': sum(comp)},
    'reasoning_tokens': {'mean': round(statistics.fmean(reas), 1), 'median': statistics.median(reas),
                         'p95': q(reas, 0.95), 'max': max(reas), 'total': sum(reas),
                         'rows_with_any': sum(1 for r in reas if r)},
    'chars': {'median': statistics.median(chars), 'max': max(chars)},
    'rows_at_cap': at_cap,
    'seconds': wave.get('seconds'),
    'tokens_per_second': (round(sum(comp) / wave['seconds'], 1)
                          if wave.get('seconds') else None),
    'serve_config': wave.get('serve_config'),
    'truncation': ('the cap binds' if at_cap else 'the cap does not bind'),
}
total = sum(comp)
print(json.dumps(doc, indent=1))
PY
echo "exit=0" >> "$O/summary.txt"
exit 0
