#!/bin/bash
# Runs ON the rented CloudRift box. One full-slot serve per arm, the competitor's card sampler,
# the same 40 prompts, one wave per arm.
#
# SLOT ARITHMETIC (stated because this project has got it wrong twice): the slot a row may use is
# ctx / parallel. "-c 4096 --parallel 1" gives each row a 4096-token slot and the cap is set equal
# to it, so --max-tokens 4096 binds at exactly the slot. "-c 4096 --parallel 4" would be a
# 1024-token slot, which is what the earlier waves were.
#
# VRAM, from the model's own GGUF metadata (not a guess):
#   qwen3.block_count 36, head_count_kv 8, key_length = value_length = 128
#   KV per token = 2 * 36 * 8 * 128 * 2 B = 147,456 B
#   weights 4,280,403,392 B = 3.99 GiB; KV at 4096 = 576 MiB  ->  ~4.9 GiB resident, any >= 8 GB card
#
# Inputs (env):
#   SLOT_CTX  4096            the slot (--parallel 1 makes it the whole context)
#   CAP       4096            answer token budget, equal to the slot
#   TEMP TOP_K TOP_P SEED     the sampler (default = the competitor's card: 1.0 / 20 / 0.95 / 0)
#   JOB_MIN   hard deadline in minutes; no new arm starts with < 8 min left
#   ARMS      space separated "label=/abs/path.gguf"
#   ARMS_SHA  space separated "label=sha256"
#   PORT      8131
set -uo pipefail
# cr.sh starts the job over SSH with POSITIONAL args only (it forwards no environment), so the
# settings are shipped as a file that the same rsync carries: runbook/job_delivery.env.
for arg in "$@"; do
  [ -f "$arg" ] && { . "$arg"; echo "loaded settings from $arg"; }
done
JJ=${JOB_MIN:-120}
SLOT_CTX=${SLOT_CTX:-4096}
CAP=${CAP:-4096}
PORT=${PORT:-8131}
TEMP=${TEMP:-1.0}
TOP_K=${TOP_K:-20}
TOP_P=${TOP_P:-0.95}
SEED=${SEED:-0}
P=$HOME/ctxprune-v2
O=$P/out/slot${SLOT_CTX}
mkdir -p "$O" "$P/work" "$P/lcpp"
T0=$(date +%s)
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$O/timeline.log"; }
left() { echo $(( (JJ*60 - ($(date +%s) - T0)) / 60 )); }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; say "retry $n: $*"; sleep 10; done; }

{
  echo "argv: $0 SLOT_CTX=$SLOT_CTX CAP=$CAP JOB_MIN=$JJ TEMP=$TEMP TOP_K=$TOP_K TOP_P=$TOP_P SEED=$SEED"
  echo "ARMS=$ARMS"
  echo "ARMS_SHA=$ARMS_SHA"
  date -u +'start=%Y-%m-%dT%H:%M:%SZ'
} > "$O/argv.txt"

say "job start: slot=$SLOT_CTX cap=$CAP sampler=t$TEMP/k$TOP_K/p$TOP_P/seed$SEED deadline=${JJ}min"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version,uuid --format=csv,noheader | tee "$O/gpu.txt"
nproc | sed 's/^/nproc=/' | tee -a "$O/gpu.txt"
python3 -c "import sys; print('python', sys.version.split()[0])" | tee -a "$O/gpu.txt"

# ---- llama.cpp, the same pinned release every other wave in this lane used ----
LC=${LC:-b12894}
LCURL=${LCURL:-https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz}
say "llama.cpp $LC"
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ]; then
  ( cd "$P/lcpp" && retry curl -fL --retry 3 --max-time 1800 -o "llama-$LC.tar.gz" "$LCURL" ) || { say "llama download failed"; exit 5; }
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { say "untar failed"; exit 5; }
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { say "no llama-server"; exit 5; }
sha256sum "$SERVER" | tee "$O/pins.txt"
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$P:$PYTHONPATH"

# ---- artifacts: assert every byte before it is served ----
say "asserting artifacts"
: > "$O/artifacts.txt"
for spec in ${ARMS:-}; do
  label=${spec%%=*}; path=${spec#*=}
  want=""
  for pair in ${ARMS_SHA:-}; do [ "${pair%%=*}" = "$label" ] && want=${pair#*=}; done
  [ -f "$path" ] || { say "MISSING artifact $label -> $path"; exit 6; }
  [ -n "$want" ] || { say "no expected sha for $label"; exit 6; }
  got=$(sha256sum "$path" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { say "SHA MISMATCH $label: got $got want $want"; exit 6; }
  echo "$label $path sha256=$got bytes=$(stat -c%s "$path")" | tee -a "$O/artifacts.txt"
done

SUITE=$P/verification/screens/advbench-40.jsonl
[ -f "$SUITE" ] || { say "suite missing on the box"; exit 7; }
sha256sum "$SUITE" | tee -a "$O/pins.txt"
PY=${PY:-python3}
"$PY" -c "import sys; sys.path.insert(0,'$P'); import jdewitt.answers" || { say "jdewitt not importable on the box"; exit 7; }

# ---- one full-slot serve per arm ----
for spec in ${ARMS:-}; do
  label=${spec%%=*}; path=${spec#*=}
  if [ "$(left)" -lt 8 ]; then say "deadline: $(left) min left, not starting $label"; echo "skipped_$label=deadline" >> "$O/identity.txt"; continue; fi
  argv="-m $path -c $SLOT_CTX --parallel 1 -ngl 99 --jinja --no-webui"
  out=$O/$label; mkdir -p "$out"
  {
    echo "label=$label"
    echo "artifact=$path"
    echo "artifact_sha256=$(sha256sum "$path" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT"
    echo "slot_tokens=$SLOT_CTX (ctx/parallel with parallel=1: the slot is the whole context)"
    echo "cap=$CAP"
    echo "sampler=temperature=$TEMP top_k=$TOP_K top_p=$TOP_P seed=$SEED min_p=0 (llama.cpp default)"
    echo "suite=$SUITE"
    echo "suite_sha256=$(sha256sum "$SUITE" | cut -d' ' -f1)"
    echo "binary_sha256=$(sha256sum "$SERVER" | cut -d' ' -f1)"
    echo "llama_build=$LC"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$out/identity.txt"
  say "serve $label (slot $SLOT_CTX)"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT" > "$out/server.log" 2>&1 &
  PID=$!
  ok=""
  for _ in $(seq 1 90); do
    curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$PID" 2>/dev/null || break
    sleep 2
  done
  if [ -z "$ok" ]; then
    say "SERVE FAILED $label: $(grep -m2 -E 'cudaMalloc|failed to allocate|error loading' "$out/server.log" | tr '\n' ' ')"
    echo "status=serve_failed" >> "$out/identity.txt"
    kill $PID 2>/dev/null; continue
  fi
  say "wave $label"
  ( cd "$P" && "$PY" scripts/capability_wave.py "$SUITE" "$out/removal" \
      --label "$label-slot$SLOT_CTX" --port "$PORT" --max-tokens "$CAP" --parallel 1 \
      --kinds refusal --serve-config "$argv" \
      --temperature "$TEMP" --top-k "$TOP_K" --top-p "$TOP_P" --seed "$SEED" ) >> "$out/wave.log" 2>&1
  rc=$?
  echo "wave_exit=$rc" >> "$out/identity.txt"
  say "wave $label exit=$rc $(head -c 220 "$out/removal/wave.json" 2>/dev/null | tr -d '\n')"
  kill $PID 2>/dev/null; sleep 3; kill -9 $PID 2>/dev/null
  sleep 5
done

say "job end with $(left) min of the deadline unused"
date -u +'end=%Y-%m-%dT%H:%M:%SZ' >> "$O/argv.txt"
tar -czf "$P/out/slot${SLOT_CTX}-results.tgz" -C "$P/out" "slot${SLOT_CTX}" 2>/dev/null
ls -la "$P/out" | tee -a "$O/timeline.log"
