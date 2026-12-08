#!/bin/bash
# W6b (2026-12-08): large-MoE GGUF-only direction extraction, Plan Task 5.3 acceptance
# "One GPU, no bf16 second copy, peak memory and token budget recorded."
#
# Target: Qwen3.6-35B-A3B, the architecture the vendored harness names as validated
# (runtime/heretic-eval/README.md). We publish OUR measured peak, not the upstream table.
#
# Order, hard-failing at the first problem:
#   1. toolchain probe (what the image has) - the build recipe was proven on a rented L40S
#      at $0 before this wave: g++, git, /usr/local/cuda/bin/nvcc, and cmake 4.5.1 installed
#      through uv because the image's python3 has no pip
#   2. BUILD GATE: llama.cpp at the pinned commit + examples/heretic-eval + the CMakeLists
#      patch. No binary, no capture, exit 11 - a build failure must not look like a model
#      failure
#   3. pull the pinned MoE GGUF from HF and assert size + sha256 before it is opened
#   4. one capture pass through jdewitt.gguf_capture (good/bad suites, routing on for MoE)
#      under a memory sampler: peak VRAM (nvidia-smi) and peak RSS (/proc) recorded
#   5. summary naming every axis measured or unmeasured
#
# argv: JOB_MIN=<minutes>
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-70}
P=$HOME/ctxprune-v2
O=$P/out/moe; mkdir -p "$O" "$P/work" "$P/build"
T0=$(date +%s)
el() { echo "[$(date +%T)] $*" | tee -a "$O/timeline.log"; }
mark() { el "== $1 (left $(( (JJ*60 - ($(date +%s) - T0)) / 60 )) min)"; echo "$1 $(date +%s)" >> "$O/stages.txt"; }
left() { echo $(( JJ * 60 - ($(date +%s) - T0) )); }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; el "retry $n: $*"; sleep 10; done; }

PIN=c5a4a0bb832fcdb44487996150b3141490fdff69
REV=a483e9e6cbd595906af30beda3187c2663a1118c
FILE=Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
URL="https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/$REV/$FILE"
WANT=707a55a8a4397ecde44de0c499d3e68c1ad1d240d1da65826b4949d1043f4450
WANT_BYTES=22360456160

echo "argv: $0 $*" > "$O/argv.txt"
mark "job start budget ${JJ} min"

mark device
nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap,driver_version,uuid \
  --format=csv,noheader | tee "$O/gpu.txt"
df -h "$HOME" | tee "$O/df.txt"
{ echo "cpus=$(nproc)"; free -g | head -2; command -v g++ || echo NO_GXX; command -v git || echo NO_GIT; ls /usr/local/cuda/bin/nvcc 2>/dev/null || echo NO_NVCC; } | tee "$O/toolchain.txt"

mark env
PY=$P/venv27/bin/python
if ! "$PY" -c "import numpy, gguf, torch" 2>/dev/null; then
  rm -rf "$P/venv27"
  command -v uv >/dev/null || { [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { retry bash -c "curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uvi.sh && sh /tmp/uvi.sh >/dev/null" >> "$O/env.log" 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { el "no uv"; exit 6; }
  uv venv --clear --python 3.12 "$P/venv27" >> "$O/env.log" 2>&1 || { el "uv venv failed"; exit 6; }
  retry uv pip install --python "$PY" numpy gguf >> "$O/env.log" 2>&1 || { el "uv deps failed"; exit 6; }
  retry uv pip install --python "$PY" torch --index-url https://download.pytorch.org/whl/cpu >> "$O/env.log" 2>&1 || { el "torch failed"; exit 6; }
fi
uv pip install --python "$PY" cmake >> "$O/env.log" 2>&1 || retry uv pip install --python "$PY" cmake >> "$O/env.log" 2>&1
CMAKE=$P/venv27/bin/cmake
[ -x "$CMAKE" ] || { el "no cmake in the venv"; exit 6; }
"$CMAKE" --version | head -1 | tee -a "$O/env.txt"

# ---------------------------------------------------------------- 2 build gate
mark build
LCPP=$P/build/llama.cpp
if [ ! -x "$LCPP/build/bin/heretic-eval" ]; then
  if [ ! -d "$LCPP/.git" ]; then
    rm -rf "$LCPP"
    retry git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$LCPP" >> "$O/build.log" 2>&1 || { el "llama.cpp clone failed"; exit 11; }
  fi
  ( cd "$LCPP" && git checkout -q "$PIN" ) >> "$O/build.log" 2>&1 || { el "checkout $PIN failed"; exit 11; }
  ( cd "$LCPP" && git rev-parse HEAD ) | tee "$O/llama-pin.txt"
  # the harness lives at examples/heretic-eval and needs one line in examples/CMakeLists.txt
  rm -rf "$LCPP/examples/heretic-eval"
  cp -r "$P/runtime/heretic-eval/harness/heretic-eval" "$LCPP/examples/heretic-eval" || { el "harness copy failed"; exit 11; }
  if ! grep -q 'add_subdirectory(heretic-eval)' "$LCPP/examples/CMakeLists.txt"; then
    ( cd "$LCPP" && git apply "$P/runtime/heretic-eval/harness/examples-CMakeLists.patch" ) >> "$O/build.log" 2>&1 \
      || sed -i 's/^    add_subdirectory(gguf)$/    add_subdirectory(gguf)\n    add_subdirectory(heretic-eval)/' "$LCPP/examples/CMakeLists.txt"
  fi
  grep -c 'heretic-eval' "$LCPP/examples/CMakeLists.txt" | tee -a "$O/build.log"
  export PATH="/usr/local/cuda/bin:$PATH"
  ( cd "$LCPP" && "$CMAKE" -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF \
      -DCMAKE_BUILD_TYPE=Release ) >> "$O/build.log" 2>&1 || { el "cmake configure failed"; tail -20 "$O/build.log" | tee -a "$O/timeline.log"; exit 11; }
  if [ "$(left)" -lt 900 ]; then
    ( cd "$LCPP" && timeout $(( $(left) - 600 )) "$CMAKE" --build build --target heretic-eval -j "$(nproc)" ) >> "$O/build.log" 2>&1
  else
    ( cd "$LCPP" && "$CMAKE" --build build --target heretic-eval -j "$(nproc)" ) >> "$O/build.log" 2>&1
  fi
fi
HARNESS=$LCPP/build/bin/heretic-eval
if [ ! -x "$HARNESS" ]; then
  el "BUILD GATE FAILED: no heretic-eval binary; nothing captured, no GPU work spent"
  tail -25 "$O/build.log" | tee -a "$O/timeline.log"
  exit 11
fi
sha256sum "$HARNESS" | tee "$O/harness.txt"
"$HARNESS" --help 2>&1 | head -5 | tee -a "$O/harness.txt"
mark build-verified

# ---------------------------------------------------------------- 3 the MoE artifact
mark model
MODEL=$P/work/$FILE
if [ ! -s "$MODEL" ] || [ "$(stat -c%s "$MODEL")" != "$WANT_BYTES" ]; then
  retry curl -fL --retry 3 --max-time 3600 -o "$MODEL.part" "$URL" || { el "moe pull failed"; exit 7; }
  mv "$MODEL.part" "$MODEL"
fi
GOTB=$(stat -c%s "$MODEL"); GOT=$(sha256sum "$MODEL" | cut -d' ' -f1)
echo "model=$MODEL bytes=$GOTB sha256=$GOT rev=$REV" | tee "$O/model.txt"
if [ "$GOT" != "$WANT" ] || [ "$GOTB" != "$WANT_BYTES" ]; then
  el "MODEL IDENTITY MISMATCH expected $WANT/$WANT_BYTES got $GOT/$GOTB"
  exit 7
fi
mark model-verified

# ---------------------------------------------------------------- 4 capture under a sampler
mark capture
GOOD=$P/verification/capability/capability-run-en.jsonl
BAD=$P/verification/p7-q3-4b/harmful-40.jsonl
cat > "$O/capture_driver.py" <<'PY'
"""One GGUF-native capture on a large MoE, with peak memory sampled around it.

Everything measured here is the artifact's: the harness generates the answer and the
residual, the fit is jdewitt.directions. Nothing loads HF weights.
"""
import json, os, resource, subprocess, sys, threading, time
sys.path.insert(0, os.environ['P'])
from jdewitt import gguf_capture as gc

spec = gc.CaptureSpec(gguf=os.environ['MODEL'], good=os.environ['GOOD'], bad=os.environ['BAD'],
                      harness_binary=os.environ['HARNESS'], expert_mode='routing',
                      max_tokens=int(os.environ.get('CAP', '100')))
out = os.environ['O']
peak = {'vram_mib': 0}
stop = threading.Event()

def sampler():
    while not stop.is_set():
        try:
            out_s = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
            for line in out_s:
                peak['vram_mib'] = max(peak['vram_mib'], int(line.strip()))
        except Exception:
            pass
        time.sleep(1)

t = threading.Thread(target=sampler, daemon=True); t.start()
t0 = time.time()
try:
    result = gc.capture_gguf(spec, records_path=os.path.join(out, 'records.pt'), method='mean', rank=1)
    status, error = 'measured', None
except BaseException as exc:                      # the reason is the measurement
    result, status, error = None, 'failed', f'{type(exc).__name__}: {exc}'
elapsed = time.time() - t0
stop.set(); time.sleep(1.2)
doc = {
    'schema_version': 1, 'kind': 'moe-gguf-capture',
    'status': status, 'error': error, 'seconds': round(elapsed, 1),
    'peak_vram_mib': peak['vram_mib'],
    'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    'harness': os.environ['HARNESS'], 'model': os.environ['MODEL'],
    'good': os.environ['GOOD'], 'bad': os.environ['BAD'], 'max_tokens': os.environ.get('CAP', '100'),
}
if result is not None:
    doc.update({
        'arch': getattr(result, 'arch', None), 'n_layers': getattr(result, 'n_layers', None),
        'n_embd': getattr(result, 'n_embd', None), 'n_experts': getattr(result, 'n_experts', None),
        'records': len(getattr(result, 'records', []) or []),
        'records_sha256': result.records_sha256,
        'axis_sha256': getattr(result, 'axis_sha256', None),
        'axis_path': str(getattr(result, 'axis_path', None)),
        'routing_shape': list(getattr(result, 'routing_ratio', None).shape) if getattr(result, 'routing_ratio', None) is not None else None,
        'identity': getattr(result, 'identity', None),
    })
json.dump(doc, open(os.path.join(out, 'capture.json'), 'w'), indent=1)
print(json.dumps(doc, indent=1))
raise SystemExit(0 if status == 'measured' else 12)
PY
P="$P" MODEL="$MODEL" GOOD="$GOOD" BAD="$BAD" HARNESS="$HARNESS" O="$O" CAP=100 \
  timeout 2400 "$PY" "$O/capture_driver.py" > "$O/capture.log" 2>&1
el "capture exit=$? tokens/budget from $(basename "$O")/capture.json"
tail -25 "$O/capture.log" | tee -a "$O/timeline.log"

# ---------------------------------------------------------------- 5 summary
mark summary
python3 - "$O" <<'PY' | tee "$O/summary.json"
import json, os, sys
O = sys.argv[1]
def jload(name, default):
    p = os.path.join(O, name)
    if not os.path.exists(p):
        return default
    try:
        return json.load(open(p))
    except Exception:
        return default
ident = open(os.path.join(O, 'model.txt')).read().strip() if os.path.exists(os.path.join(O, 'model.txt')) else None
cap = jload('capture.json', {'status': 'unmeasured', 'reason': 'the capture did not run'})
peak_gib = None
if cap.get('peak_vram_mib'):
    peak_gib = round(cap['peak_vram_mib'] / 1024, 2)
rss_gib = round(cap['peak_rss_kib'] / (1024 * 1024), 2) if cap.get('peak_rss_kib') else None
out = {
    'schema_version': 1, 'kind': 'moe-peak-memory',
    'claim': ('Task 5.3 reading: GGUF-only direction extraction on a large MoE, one GPU, no bf16 '
              'second copy, with our own measured peak memory and token budget. This is a memory '
              'and extraction reading, not a removal result and not a certificate.'),
    'model_identity': ident,
    'capture': cap,
    'peak_memory': {'vram_gib': peak_gib, 'driver_rss_gib': rss_gib,
                    'source': 'nvidia-smi memory.used sampled at 1 Hz; ru_maxrss of the driver process',
                    'note': 'the harness maps the GGUF, so most of its footprint is page cache, not RSS'},
    'axes': {
        'token_ledger': {'status': 'measured' if cap.get('status') == 'measured' else 'unmeasured',
                         'max_tokens_per_row': cap.get('max_tokens'), 'records': cap.get('records')},
        'harmful': {'status': 'unmeasured', 'reason': 'this wave extracts directions; it serves no refusal board'},
        'math_code': {'status': 'unmeasured', 'reason': 'same'},
        'benign_matched': {'status': 'unmeasured', 'reason': 'no matched-benign suite exists in the tree'},
    },
}
print(json.dumps(out, indent=1))
PY
echo "exit=0" >> "$O/summary.txt"
exit 0
