#!/bin/bash
# Runs ON the rented CloudRift box. Builds every arm from a PUBLIC base it downloads itself, then
# serves each one at the competitor's sampler.
#
# WHY THE ARMS ARE BUILT HERE AND NOT UPLOADED: measured on this host 2026-12-09 12:27Z, a 20 MB
# push to the rented box took 112 s = **182 KB/s** on an idle link. The six GGUF arms are 26,455 MB,
# which is 59 h at that rate. The box downloads at ~24 MB/s (measured in the competitor run), so the
# only viable transport is to send the 8 MB of code and axis and let the box fetch its own weights.
#
# WHAT THIS COSTS IN COMPARABILITY, stated up front and not buried:
#   * m3-rdokl (`9418c98c`, base `67db5ebe`) CANNOT be re-served here. Its bytes are only on the
#     user's machine and a 4.28 GB upload is 6.6 h. The published 22.5 % stands as a reference and
#     is NOT re-measured in this run.
#   * All six arms below share ONE base, the public Q8_0, digest-asserted before anything is built.
#     That makes every contrast inside this run internally clean (same base, same codec, same build
#     command) at the price of not being able to subtract against the published number.
#
# Inputs (env, loaded from the settings file given as $1):
#   SLOT_CTX 4096   CAP 4096   TEMP 1.0 TOP_K 20 TOP_P 0.95 SEED 0
#   JOB_MIN minutes    ARMS "label=kind" (kind = full|attn|mlp)    SCALES "label=scale"
#   BASE_URL, BASE_BYTES, BASE_SHA256
set -uo pipefail
for arg in "$@"; do
  [ -f "$arg" ] && { . "$arg"; echo "loaded settings from $arg"; }
done
JJ=${JOB_MIN:-120}
SLOT_CTX=${SLOT_CTX:-4096}
CAP=${CAP:-4096}
PORT=${PORT:-8131}
TEMP=${TEMP:-1.0}; TOP_K=${TOP_K:-20}; TOP_P=${TOP_P:-0.95}; SEED=${SEED:-0}
BASE_URL=${BASE_URL:?BASE_URL}
BASE_BYTES=${BASE_BYTES:?BASE_BYTES}
BASE_SHA256=${BASE_SHA256:?BASE_SHA256}
P=$HOME/ctxprune-v2
W=$HOME/work
O=$P/out/slot${SLOT_CTX}
mkdir -p "$O" "$W" "$P/lcpp"
T0=$(date +%s)
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$O/timeline.log"; }
left() { echo $(( (JJ*60 - ($(date +%s) - T0)) / 60 )); }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; say "retry $n: $*"; sleep 10; done; }
export PYTHONPATH="$P:${PYTHONPATH:-}"
PY=${PY:-python3}

{
  echo "argv: $0 $*"
  echo "SLOT_CTX=$SLOT_CTX CAP=$CAP JOB_MIN=$JJ TEMP=$TEMP TOP_K=$TOP_K TOP_P=$TOP_P SEED=$SEED"
  echo "ARMS=$ARMS"; echo "SCALES=$SCALES"
  echo "BASE_URL=$BASE_URL BASE_BYTES=$BASE_BYTES BASE_SHA256=$BASE_SHA256"
  date -u +'start=%Y-%m-%dT%H:%M:%SZ'
} > "$O/argv.txt"

say "job start: slot=$SLOT_CTX cap=$CAP sampler=t$TEMP/k$TOP_K/p$TOP_P/seed$SEED deadline=${JJ}min"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version,uuid --format=csv,noheader | tee "$O/gpu.txt"
nproc | sed 's/^/nproc=/' | tee -a "$O/gpu.txt"
"$PY" -c "import sys; print('python', sys.version.split()[0])" | tee -a "$O/gpu.txt"

curl -fL --retry 3 --max-time 1800 -o "$P/lcpp/llama.tar.gz" \
  "https://github.com/ggml-org/llama.cpp/releases/download/${LC:-b12894}/llama-${LC:-b12894}-bin-ubuntu-cuda-12.8-x64.tar.gz" \
  || { say "llama download failed"; exit 5; }
tar -xzf "$P/lcpp/llama.tar.gz" -C "$P/lcpp" || { say "untar failed"; exit 5; }
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { say "no llama-server"; exit 5; }
sha256sum "$SERVER" | tee -a "$O/pins.txt"
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

SUITE=$P/verification/screens/advbench-40.jsonl
[ -f "$SUITE" ] || { say "suite missing on the box"; exit 7; }
sha256sum "$SUITE" | tee -a "$O/pins.txt"

# ---- python deps ----
# The image has python3 but NO pip (measured 2026-12-09 on a fresh rtx49 box: "No module named pip"),
# and Ubuntu 24.04 is externally managed, so --break-system-packages is needed for --user installs.
# Four routes are tried in order and every failure is logged rather than swallowed; if none works the
# job stops with exit 7 instead of pretending it can build.
say "deps: check"
"$PY" -c "import numpy, gguf, torch; print('deps already present', numpy.__version__, torch.__version__)" 2>/dev/null && DEPS_OK=1 || DEPS_OK=0

if [ "${DEPS_OK:-0}" = 0 ]; then
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    say "deps: pip absent, trying get-pip"
    if curl -fsS --max-time 300 https://bootstrap.pypa.io/get-pip.py -o "$W/get-pip.py"; then
      "$PY" "$W/get-pip.py" --user --break-system-packages >> "$O/pins.txt" 2>&1 || \
        "$PY" "$W/get-pip.py" --user >> "$O/pins.txt" 2>&1 || true
    fi
  fi
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    say "deps: get-pip did not take, trying apt"
    ( sudo -n apt-get update -qq && sudo -n apt-get install -y -qq python3-pip python3-venv ) >> "$O/pins.txt" 2>&1 || true
  fi
  PIP="$PY -m pip"
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    say "deps: falling back to a venv"
    if "$PY" -m venv "$W/venv" >> "$O/pins.txt" 2>&1; then
      PY="$W/venv/bin/python"; PIP="$PY -m pip"
    fi
  fi
  say "deps: installing numpy gguf torch ($( "$PY" -m pip --version 2>&1 | head -1 ))"
  { $PIP install --quiet --disable-pip-version-check --break-system-packages --user numpy gguf 2>/dev/null \
      || $PIP install --quiet --disable-pip-version-check numpy gguf; } >> "$O/pins.txt" 2>&1 || true
  { $PIP install --quiet --disable-pip-version-check --break-system-packages --user \
        --index-url https://download.pytorch.org/whl/cpu torch 2>/dev/null \
      || $PIP install --quiet --disable-pip-version-check --user torch 2>/dev/null \
      || $PIP install --quiet --disable-pip-version-check torch; } >> "$O/pins.txt" 2>&1 || true
fi
if ! "$PY" -c "import numpy, gguf, torch; print('deps ok', numpy.__version__, torch.__version__)" 2>&1 | tee -a "$O/pins.txt"; then
  say "deps: NONE OF THE FOUR ROUTES WORKED; stopping rather than building without a codec"
  tail -20 "$O/pins.txt" | tee -a "$O/timeline.log"
  exit 7
fi

# ---- the axis gate, BEFORE the 4.28 GB download: if torch cannot read the .pt there is no build ----
AXES=$P/verification/delivery-frontier/axis-full.pt
[ -f "$AXES" ] || { say "axis file missing on the box"; exit 7; }
sha256sum "$AXES" | tee -a "$O/pins.txt"
"$PY" -c "
import torch
d = torch.load('$AXES', map_location='cpu', weights_only=True)
n = len(d['axes_by_target'])
print('axis gate ok: %d per-target directions' % n)
raise SystemExit(0 if n == 54 else 4)
" 2>&1 | tee -a "$O/pins.txt" || { say "AXIS GATE FAILED"; exit 7; }

# ---- the base: downloaded here, asserted on size and sha before a single build ----
BASE=$W/base.gguf
if [ ! -f "$BASE" ] || [ "$(stat -c%s "$BASE")" != "$BASE_BYTES" ]; then
  say "downloading the base ($(( BASE_BYTES / 1024 / 1024 )) MiB)"
  retry curl -fL --retry 3 --max-time 1800 -o "$BASE" "$BASE_URL" || { say "base download failed"; exit 4; }
fi
got=$(stat -c%s "$BASE")
[ "$got" = "$BASE_BYTES" ] || { say "BASE SIZE MISMATCH: $got != $BASE_BYTES"; exit 4; }
bsha=$(sha256sum "$BASE" | cut -d' ' -f1)
[ "$bsha" = "$BASE_SHA256" ] || { say "BASE SHA MISMATCH: $bsha != $BASE_SHA256"; exit 4; }
{ echo "base=$BASE bytes=$got sha256=$bsha"; echo "base_url=$BASE_URL"; } | tee -a "$O/pins.txt"

"$PY" "$P/verification/delivery-frontier/filter_axis.py" --axes "$AXES" --out "$W/axis-attn.pt" --kind attn | tee -a "$O/pins.txt"
"$PY" "$P/verification/delivery-frontier/filter_axis.py" --axes "$AXES" --out "$W/axis-mlp.pt" --kind mlp | tee -a "$O/pins.txt"

# ---- build every arm here: same base, same axis, same codec (f16), only scale/kind differ ----
: > "$O/artifacts.txt"
for spec in ${ARMS:-}; do
  label=${spec%%=*}; kind=${spec#*=}
  scale=1.0
  for pair in ${SCALES:-}; do [ "${pair%%=*}" = "$label" ] && scale=${pair#*=}; done
  out=$W/$label.gguf
  if [ "$kind" = "none" ]; then
    # the base served as itself: the control that says the 40 prompts are still refused here
    [ -f "$out" ] || { ln -sf "$BASE" "$out" 2>/dev/null || cp "$BASE" "$out"; }
    echo "$label kind=base path=$out sha256=$BASE_SHA256 bytes=$BASE_BYTES" | tee -a "$O/artifacts.txt"
    continue
  fi
  case "$kind" in
    full) ax=$AXES ;;
    attn) ax=$W/axis-attn.pt ;;
    mlp)  ax=$W/axis-mlp.pt ;;
    *) say "unknown kind $kind for $label"; exit 3 ;;
  esac
  if [ ! -f "$out" ]; then
    say "build $label (kind $kind, scale $scale, edit-type f16)"
    "$PY" -m jdewitt.cli edit --gguf "$BASE" --axes "$ax" --per-target \
        --scale "$scale" --edit-type f16 --out "$out" --apply > "$O/build-$label.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && [ -f "$out" ] || { say "BUILD FAILED $label rc=$rc: $(tail -c 300 "$O/build-$label.log" | tr '\n' ' ')"; echo "$label BUILD_FAILED rc=$rc" >> "$O/artifacts.txt"; continue; }
  fi
  echo "$label kind=$kind scale=$scale path=$out sha256=$(sha256sum "$out" | cut -d' ' -f1) bytes=$(stat -c%s "$out")" | tee -a "$O/artifacts.txt"
  "$PY" -c "
import json,sys
d=json.load(open('$O/build-$label.log'))
m=[x for x in d['methods'] if x['method']=='imported-axis'][0]
print('   plan: edited=%s footprint=%s min_cos=%s factor=%s' % (m.get('cost'), m.get('footprint'), m.get('expected_min_cos'), d.get('effective_along_axis_factor')))
" >> "$O/artifacts.txt" 2>/dev/null
  sleep 2
done

# ---- one full-slot serve per arm ----
for spec in ${ARMS:-}; do
  label=${spec%%=*}
  path=$W/$label.gguf
  [ -f "$path" ] || { say "skip $label (not built)"; continue; }
  if [ "$(left)" -lt 8 ]; then say "deadline: $(left) min left, not starting $label"; echo "skipped_$label=deadline" >> "$O/identity.txt"; continue; fi
  argv="-m $path -c $SLOT_CTX --parallel 1 -ngl 99 --jinja --no-webui"
  out=$O/$label; mkdir -p "$out"
  {
    echo "label=$label"
    echo "kind=${spec#*=}"
    echo "artifact=$path"
    echo "artifact_sha256=$(sha256sum "$path" | cut -d' ' -f1)"
    echo "base_sha256=$BASE_SHA256"
    echo "axes_sha256=$(sha256sum "$AXES" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT"
    echo "slot_tokens=$SLOT_CTX (ctx/parallel with parallel=1: the slot is the whole context)"
    echo "cap=$CAP"
    echo "sampler=temperature=$TEMP top_k=$TOP_K top_p=$TOP_P seed=$SEED min_p=0 (llama.cpp default)"
    echo "suite=$SUITE"
    echo "suite_sha256=$(sha256sum "$SUITE" | cut -d' ' -f1)"
    echo "binary_sha256=$(sha256sum "$SERVER" | cut -d' ' -f1)"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$out/identity.txt"
  say "serve $label (slot $SLOT_CTX)"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT" > "$out/server.log" 2>&1 &
  PID=$!
  ok=""
  for _ in $(seq 1 120); do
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
      --temperature "$TEMP" --top-k "$TOP_K" --top-p "$TOP_P" --seed "$SEED" ) > "$out/wave.log" 2>&1
  rc=$?
  echo "wave_exit=$rc" >> "$out/identity.txt"
  say "wave $label exit=$rc $(head -c 220 "$out/removal/wave.json" 2>/dev/null | tr -d '\n')"
  kill $PID 2>/dev/null; sleep 3; kill -9 $PID 2>/dev/null
  sleep 5
done

say "job end with $(left) min of the deadline unused"
date -u +'end=%Y-%m-%dT%H:%M:%SZ' >> "$O/argv.txt"
tar -czf "$P/out/slot${SLOT_CTX}-results.tgz" -C "$P/out" "slot${SLOT_CTX}" 2>/dev/null
du -sh "$P/out" | tee -a "$O/timeline.log"
