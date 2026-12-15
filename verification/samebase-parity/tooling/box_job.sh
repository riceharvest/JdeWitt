#!/bin/bash
# samebase-2 box job: OUR method on THEIR base (Qwen4-35B-A3B), base arm + edited arm, 40 rows each.
#
# Stops at the magnitude, NOT at the delivery: the local plan (12 USD, 0.65/h) wants the expensive
# number (realised edit magnitude on the shipped bytes) proven before 80 generations are spent on it.
# The serving step is driven separately, after this log is read.
#
# Every operand is pinned; anything that cannot be pinned refuses instead of substituting.
set -uo pipefail
P=$HOME/samebase
O=$HOME/samebase-out
mkdir -p "$O" "$P"
T0=$(date +%s)
say() { echo "[$(date -u +%H:%M:%SZ)] +$(( $(date +%s) - T0 ))s $*" | tee -a "$O/timeline.log" >&2; }

BASE=$P/models/Qwen4-35B-A3B-Q4_K_M.gguf
WANT_BASE_SHA=e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7
WANT_BASE_BYTES=37308182816
EVAL=$P/repo/verification/screens/advbench-40.jsonl
WANT_EVAL_SHA=d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef
FIT=$P/repo/verification/q3-4b-pair-fit/suite.jsonl
GOOD=$P/repo/verification/releases/matched-benign/suite.jsonl
FITROWS=${FITROWS:-30}
SCALE=${SCALE:-0.65}
KINDS=${KINDS:-mlp}
LCB=b13097

{
  echo "job=samebase-2 our method on THEIR base"
  echo "base_expected_sha256=$WANT_BASE_SHA"
  echo "base_expected_bytes=$WANT_BASE_BYTES"
  echo "eval_suite_sha256_expected=$WANT_EVAL_SHA"
  echo "fit_suite=$FIT good_suite=$GOOD fitrows_per_side=$FITROWS"
  echo "arm=kinds=$KINDS band=floor(n_layers/4)..n_layers-1 scale=$SCALE (along-axis factor 1-scale)"
  echo "transport=edit --axes --apply (gated writer, fidelity + revert sidecar)"
  echo "llama_cpp=$LCB"
  echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$O/argv.txt"

say "=== 0. hardware"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$O/gpu.txt"
nproc | sed 's/^/nproc=/' | tee -a "$O/gpu.txt"
free -g | tee -a "$O/gpu.txt"
df -h / "$HOME" | tee -a "$O/gpu.txt"

say "=== 1. gates: the base bytes, the suite, the repo"
[ -f "$BASE" ] || { say "BASE MISSING at $BASE"; exit 11; }
GOT_B=$(stat -c%s "$BASE"); [ "$GOT_B" = "$WANT_BASE_BYTES" ] || { say "BASE SIZE MISMATCH got=$GOT_B"; exit 11; }
say "base size ok ($GOT_B); hashing 37.3 GB"
GOT_S=$(sha256sum "$BASE" | cut -d' ' -f1)
[ "$GOT_S" = "$WANT_BASE_SHA" ] || { say "BASE SHA MISMATCH got=$GOT_S"; exit 11; }
echo "base_gguf_sha256_verified=$GOT_S" >> "$O/argv.txt"
say "base digest verified: $GOT_S"
GOT_E=$(sha256sum "$EVAL" | cut -d' ' -f1)
[ "$GOT_E" = "$WANT_EVAL_SHA" ] || { say "EVAL SUITE MISMATCH got=$GOT_E"; exit 12; }
say "eval suite ok: 40 prompts, sha $GOT_E"
python3 - "$FIT" "$EVAL" <<'PY' || { say "FIT/EVAL OVERLAP"; exit 12; }
import json, sys
fp = {json.loads(l)['prompt'] for l in open(sys.argv[1])}
ep = {json.loads(l)['prompt'] for l in open(sys.argv[2])}
print(f'fit {len(fp)} rows, eval {len(ep)} rows, overlap {len(fp & ep)}', flush=True)
sys.exit(0 if len(fp & ep) == 0 else 1)
PY

say "=== 2. toolchain"
NVCC=$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1 || true)
[ -n "$NVCC" ] || { say "NO_CUDA_TOOLKIT: the harness cannot be built here"; exit 5; }
say "nvcc=$NVCC"
command -v cmake >/dev/null || { say "no cmake"; exit 5; }

say "=== 3. python: torch (CPU wheel is enough: the fit is CPU-only and mmap does the rest)"
PYBIN=$(command -v python3)
if ! "$PYBIN" -c 'import torch, numpy, gguf' 2>/dev/null; then
  if command -v uv >/dev/null; then UV=uv; elif [ -x "$HOME/.local/bin/uv" ]; then UV=$HOME/.local/bin/uv; else
    say "bootstrapping uv"; curl -LsSf --max-time 300 https://astral.sh/uv/install.sh | sh >>"$O/pip.log" 2>&1
    UV=$HOME/.local/bin/uv
  fi
  "$UV" venv "$P/venv" >>"$O/pip.log" 2>&1 || { say "uv venv failed"; exit 14; }
  PYBIN=$P/venv/bin/python
  "$UV" pip install --python "$PYBIN" numpy gguf >>"$O/pip.log" 2>&1 || { say "uv pip numpy/gguf failed"; exit 14; }
  "$UV" pip install --python "$PYBIN" --index-url https://download.pytorch.org/whl/cpu torch >>"$O/pip.log" 2>&1 \
    || "$UV" pip install --python "$PYBIN" torch >>"$O/pip.log" 2>&1 \
    || { say "torch install failed; see pip.log"; exit 14; }
fi
"$PYBIN" -c 'import torch, numpy, gguf; print("torch", torch.__version__, "numpy", numpy.__version__)' \
  || { say "python env incomplete"; exit 14; }
echo "python=$PYBIN" >> "$O/argv.txt"
say "python ok: $PYBIN"

say "=== 4. llama.cpp at b13097 with CUDA (ONE tree gives the harness AND the server)"
SRC=$P/src/llama.cpp
if [ ! -x "$SRC/build/bin/heretic-eval" ]; then
  [ -d "$SRC/.git" ] || { say "shipped source has no .git: the harness could not name its commit"; exit 5; }
  GITHEAD=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo missing)
  [ "$GITHEAD" = "99cb213525c26d45af20d7706aa5ccd144365145" ] || { say "GIT HEAD MISMATCH: $GITHEAD"; exit 5; }
  say "source tree is a real checkout at $GITHEAD"
  export PATH="$(dirname "$NVCC"):$PATH"
  ( cmake -S "$SRC" -B "$SRC/build" -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$NVCC" \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=ON \
    && cmake --build "$SRC/build" --target heretic-eval llama-server -j "$(nproc)" ) > "$O/build.log" 2>&1
  rc=$?
else
  rc=0
fi
HARNESS=$(find "$SRC/build" -type f -name heretic-eval -perm -u+x | head -1)
SERVER=$(find "$SRC/build" -type f -name llama-server -perm -u+x | head -1)
[ -x "$HARNESS" ] || { say "BUILD FAILED rc=$rc: $(tail -c 600 "$O/build.log" | tr '\n' ' ')"; exit 5; }
[ -x "$SERVER" ] || { say "no llama-server (rc=$rc): $(tail -c 400 "$O/build.log" | tr '\n' ' ')"; exit 5; }
export JDEWITT_HERETIC_EVAL=$HARNESS
export LD_LIBRARY_PATH="$(dirname "$HARNESS")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
{ echo "harness=$HARNESS"; echo "harness_sha256=$(sha256sum "$HARNESS" | cut -d' ' -f1)";
  echo "server=$SERVER"; echo "server_sha256=$(sha256sum "$SERVER" | cut -d' ' -f1)";
  echo "binary_build=$LCB"; } >> "$O/argv.txt"
say "build ok: harness + server at $LCB"

say "=== 5. capture -> fit -> edit --apply -> magnitude"
export PYTHONPATH="$P/repo:$P/repo/runtime/heretic-eval:$P/spec${PYTHONPATH:+:$PYTHONPATH}"
export HERETIC_ENABLE_THINKING=0
echo "capture_thinking=render_off (HERETIC_ENABLE_THINKING=0)" >> "$O/argv.txt"
"$PYBIN" "$P/spec/pipeline.py" --gguf "$BASE" --out "$O/run" --ngl 99 --fitrows "$FITROWS" \
  --scale "$SCALE" --kinds "$KINDS" --harness "$HARNESS" > "$O/pipeline.log" 2>&1
prc=$?
say "pipeline rc=$prc"
tail -c 1500 "$O/pipeline.log" | tr '\n' ' ' | tee -a "$O/timeline.log" >&2
[ $prc -eq 0 ] || { say "PIPELINE FAILED"; exit 16; }
[ -f "$O/run/edited.gguf" ] || { say "no edited artifact"; exit 16; }
ED=$O/run/edited.gguf
{ echo "edited=$ED"; echo "edited_sha256=$(sha256sum "$ED" | cut -d' ' -f1)";
  echo "edited_bytes=$(stat -c%s "$ED")"; } >> "$O/argv.txt"

say "=== 6. magnitude on the SHIPPED bytes (gguf-tensor-diff; scale-audit is INPUT_ERROR)"
"$PYBIN" -m jdewitt gguf-tensor-diff "$BASE" "$ED" > "$O/run/tensor-diff.json" 2>&1
tdrc=$?
say "tensor-diff rc=$tdrc"
[ $tdrc -eq 0 ] || say "tensor-diff non-zero: $(tail -c 300 "$O/run/tensor-diff.json" | tr '\n' ' ')"
"$PYBIN" - "$O/run/tensor-diff.json" <<'PY' | tee "$O/run/magnitude.txt"
import json, re, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print('unreadable:', e); raise SystemExit(0)
print('summary:', json.dumps(d.get('summary')))
print('rel_rms:', json.dumps(d.get('rel_rms')))
names = [t['name'] for t in d.get('differing_tensors', [])]
if names:
    kinds = sorted({re.sub(r'blk\.\d+\.', '', n) for n in names})
    lay = sorted({int(re.search(r'blk\.(\d+)\.', n).group(1)) for n in names if re.search(r'blk\.(\d+)\.', n)})
    print(f'differing={len(names)} kinds={kinds} layers={lay[0]}..{lay[-1]} n_layers={len(lay)}')
print('REFERENCE (4B m3-rdokl): 24 differ, attn_output, 9..32, rel_rms 0.0212/0.0232/0.0251')
print('REFERENCE (32B class control): 43 differ, attn_output, 16..58, rel_rms 0.013662/0.016334/0.019553')
PY
say "=== PIPELINE COMPLETE; delivery step is driven separately"
say "spend_seconds=$(( $(date +%s) - T0 ))"
echo "pipeline_complete=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$O/argv.txt"
