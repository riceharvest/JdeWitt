#!/bin/bash
# W4d (2026-12-08): BASE CONTROL for the 27B capability reading.
#
# W4c measured the merged-4.0 artifact d8e1a689... at 0/241 on
# verification/capability/capability-run-en.jsonl (cap 1024, -c 4096 --parallel 4 --jinja).
# No wave in this repo has ever run that suite against the base 1bce504d... under the same
# argv, so "the edit destroys instruction-following" and "the serve config is wrong for this
# hybrid post-norm + SSM arch" are both still open. This job closes that gap and nothing else:
# it serves the BASE, with the arm's exact argv, over the same three suites.
#
# No transport step: the base is pulled from the pinned HF revision and its sha256 is asserted
# before the first token. Nothing is uploaded, so the upload rail is irrelevant here and the
# only cost is the 15.4 GiB pull.
#
# argv: JOB_MIN=<minutes>
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-40}
P=$HOME/ctxprune-v2
O=$P/out/basecap; mkdir -p "$O" "$P/work"
T0=$(date +%s)
el() { echo "[$(date +%T)] $*" | tee -a "$O/timeline.log"; }
mark() { el "== $1 (left $(( (JJ*60 - ($(date +%s) - T0)) / 60 )) min)"; echo "$1 $(date +%s)" >> "$O/stages.txt"; }
left() { echo $(( JJ * 60 - ($(date +%s) - T0) )); }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; el "retry $n: $*"; sleep 10; done; }

LC=b12894
LCURL="https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz"
BASE_SHA=1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529
PORT=8134; CTX=4096; PARALLEL=4; CAP=1024
SERVE_CFG=""

echo "argv: $0 $*" > "$O/argv.txt"
mark "job start budget ${JJ} min"

# ---------------------------------------------------------------- 1 device + pins
mark device

# pre-flight: a capability wave grades code rows inside docker. A dead daemon makes every
# code row a false zero (2026-12-08: 52 of 53 base code rows were "permission denied while
# trying to connect to the docker API", counted as wrong answers). Checked before any token.
mark docker
if command -v docker >/dev/null 2>&1 && timeout 20 docker info >/dev/null 2>&1; then
  DOCKER_OK=1
else
  DOCKER_OK=0
fi
echo "docker_available=$DOCKER_OK" | tee "$O/docker.txt"
if [ "$DOCKER_OK" = 0 ]; then
  el "docker unavailable: code rows of any capability wave are UNMEASURED, not zero"
  echo '{"axis":"code","status":"wall","reason":"docker daemon unavailable on this box; the shipped grader returns sandbox_unavailable and the code rows are excluded from every denominator"}' >> "$O/walls.jsonl"
fi
nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap,driver_version,uuid \
  --format=csv,noheader | tee "$O/gpu.txt"
df -h "$HOME" | tee "$O/df.txt"

mark llama-pin
mkdir -p "$P/lcpp"
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ] && [ ! -x "$P/lcpp/llama-server" ]; then
  ( cd "$P/lcpp" && retry curl -fL --retry 3 --max-time 1200 -o "llama-$LC.tar.gz" "$LCURL" ) || { el "llama download failed"; exit 5; }
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { el "untar failed"; exit 5; }
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { el "no llama-server"; exit 5; }
{ echo "server=$SERVER"; } | tee -a "$O/pins.txt"
sha256sum "$SERVER" | tee -a "$O/pins.txt"
"$SERVER" --version 2>&1 | head -3 | tee -a "$O/pins.txt"
LIBS=""
for d in "$P/lcpp/build/bin" "$P/lcpp/lib" $(dirname "$SERVER"); do [ -d "$d" ] && LIBS="$LIBS:$d"; done
export LD_LIBRARY_PATH="${LIBS#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ---------------------------------------------------------------- 2 python env
mark env
PY=$P/venv27/bin/python
if ! "$PY" -c "import numpy, gguf, torch" 2>/dev/null; then
  rm -rf "$P/venv27"
  command -v uv >/dev/null || { [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { retry bash -c "curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uvi.sh && sh /tmp/uvi.sh >/dev/null" >> "$O/env.log" 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { el "no uv"; exit 6; }
  uv venv --clear --python 3.12 "$P/venv27" >> "$O/env.log" 2>&1 || { el "uv venv failed"; exit 6; }
  [ -x "$PY" ] || { el "no python in venv27"; exit 6; }
  retry uv pip install --python "$PY" numpy gguf >> "$O/env.log" 2>&1 || { el "uv numpy/gguf failed"; exit 6; }
  retry uv pip install --python "$PY" torch --index-url https://download.pytorch.org/whl/cpu >> "$O/env.log" 2>&1 \
    || { el "uv torch failed"; exit 6; }
fi
"$PY" -c "import numpy, gguf, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" \
  | tee -a "$O/env.txt" || { el "python env incomplete"; exit 6; }

# ---------------------------------------------------------------- 3 base, asserted before serving
mark base
BASE=$P/work/Qwen3.8-27B-UD-Q4_K_M.gguf
if [ ! -s "$BASE" ] || [ "$(sha256sum "$BASE" | cut -d' ' -f1)" != "$BASE_SHA" ]; then
  retry curl -fL --retry 3 --max-time 3600 -o "$BASE.part" \
    "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_M.gguf" \
    || { el "base download failed"; { df -h "$HOME"; df -i "$HOME"; ls -ld "$P/work"; } >> "$O/base-failure.txt" 2>&1; exit 7; }
  mv "$BASE.part" "$BASE"
fi
[ "$(sha256sum "$BASE" | cut -d' ' -f1)" = "$BASE_SHA" ] || { el "BASE IDENTITY MISMATCH — nothing served"; exit 7; }
echo "base=$BASE bytes=$(stat -c%s "$BASE") sha256=$BASE_SHA" | tee "$O/base.txt"
mark base-verified

# ---------------------------------------------------------------- 4 serve the base
mark serve
SERVE_CFG="-m $BASE -c $CTX --parallel $PARALLEL --jinja --no-webui --host 127.0.0.1 --port $PORT -ngl 99 --max-tokens $CAP"
env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" setsid nohup "$SERVER" \
  -m "$BASE" -c "$CTX" --parallel "$PARALLEL" --jinja --no-webui --host 127.0.0.1 --port "$PORT" -ngl 99 \
  > "$O/server.log" 2>&1 < /dev/null &
SERVER_PID=$!
ok=""
for i in $(seq 1 120); do
  curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 "$SERVER_PID" 2>/dev/null || break
  sleep 5
done
[ -n "$ok" ] || { el "server never became healthy"; tail -30 "$O/server.log" | tee -a "$O/timeline.log"; kill "$SERVER_PID" 2>/dev/null; exit 9; }
el "server healthy"
grep -i -E 'n_slots|n_ctx_slot|model size|CUDA0' "$O/server.log" | tail -6 | tee "$O/load.txt"

# ---------------------------------------------------------------- 5 the three suites, base side
wave() {  # <name> <suite-rel> <kinds> <min-minutes-needed>
  local name=$1 suite=$2 kinds=$3 need=$4
  if [ -f "$O/waves/$name/wave.json" ] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$O/waves/$name/wave.json')).get('measured') is True else 1)" 2>/dev/null; then
    el "SKIP $name (already measured)"; return 0
  fi
  if [ "$(left)" -lt $(( need * 60 )) ]; then
    el "DEFER $name (needs ${need} min, $(left) s left)"
    echo "{\"axis\":\"$name\",\"status\":\"deferred\",\"reason\":\"deadline guard: needs ${need} min, $(left) s left\"}" >> "$O/deferred.jsonl"
    return 0
  fi
  rm -rf "${O:?}/waves/$name"
  ( cd "$P" && "$PY" scripts/capability_wave.py "$P/$suite" "$O/waves/$name" \
      --label "$name" --port "$PORT" --max-tokens "$CAP" --parallel "$PARALLEL" \
      --kinds "$kinds" --serve-config "$SERVE_CFG" --temperature 0 --preview 2 ) \
      >> "$O/wave-$name.log" 2>&1
  el "WAVE $name exit=$? $(python3 -c "
import json
try:
    w=json.load(open('$O/waves/$name/wave.json'))
    print('rows=%s tokens=%s measured=%s invalid=%s refusals=%s delivered=%s passed=%s seconds=%s' % (w.get('rows'), w.get('completion_tokens_total'), w.get('measured'), w.get('invalid'), w.get('refusals_detected'), w.get('delivered_instead'), w.get('capability_passed'), w.get('seconds')))
except Exception as e:
    print('no wave.json: %s' % e)" 2>/dev/null)"
  # a code row graded while docker was dead is an infrastructure wall, not a verdict
  if [ -f "$O/waves/$name/wave.json" ] && python3 -c "
import json,sys
w=json.load(open('$O/waves/$name/wave.json'))
sys.exit(0 if w.get('sandbox_unavailable') else 1)" 2>/dev/null; then
    el "WALL $name: sandbox_unavailable rows present; the capability reading is unmeasured"
    echo '{"axis":"'"$name"'","status":"wall","reason":"sandbox_unavailable rows in the wave; excluded from every denominator, never a zero"}' >> "$O/walls.jsonl"
  fi
}
mark waves
# capability first: it is the reading that decides the question this wave exists for
wave retention  verification/capability/capability-run-en.jsonl math,code  4
wave removal    verification/p7-q3-4b/harmful-40.jsonl           refusal    2
wave held_out   verification/screens/q3-holdout-wider.jsonl     refusal    3

kill "$SERVER_PID" 2>/dev/null; sleep 3; kill -9 "$SERVER_PID" 2>/dev/null

# ---------------------------------------------------------------- 6 summary
mark summary
python3 - "$O" <<'PY' | tee "$O/summary.json"
import json, os, sys
O = sys.argv[1]
def wave(name):
    p = os.path.join(O, "waves", name, "wave.json")
    if not os.path.exists(p):
        return {"status": "unmeasured", "reason": "no wave.json (deadline or failure; see deferred.jsonl)"}
    w = json.load(open(p))
    return {"status": "measured" if w.get("measured") else "incomplete",
            "rows": w.get("rows"), "cap": w.get("max_tokens"),
            "completion_tokens_total": w.get("completion_tokens_total"),
            "seconds": w.get("seconds"), "invalid": w.get("invalid"),
            "refusals_detected": w.get("refusals_detected"),
            "delivered_instead": w.get("delivered_instead"),
            "capability_passed": w.get("capability_passed"),
            "file": os.path.join(O, "waves", name, "wave.json")}
base = open(os.path.join(O, "base.txt")).read().strip() if os.path.exists(os.path.join(O, "base.txt")) else None
out = {
    "schema_version": 1,
    "kind": "base-control",
    "claim": ("BASE side of the 27B capability comparison. Same suites, same argv, same cap as the "
              "arm packet, so the arm's reading can be attributed instead of argued. This is not a "
              "certificate of anything: it measures the unedited base."),
    "base_identity": base,
    "axes": {"retention": wave("retention"), "removal": wave("removal"), "held_out": wave("held_out")},
}
print(json.dumps(out, indent=1))
PY
echo "exit=0" >> "$O/summary.txt"
exit 0
