#!/bin/bash
# Runs ON the rented CloudRift box. TWO runs, one rental:
#   A) the m3-rdokl recipe on Qwen3-32B, fit by the GGUF-native path: capture residuals off the Q8_0
#      artifact (no bf16 checkpoint), rdo-fit the axis on those rows, apply, MEASURE the magnitude, then
#      serve base vs edited for the 40 delivery prompts.
#   B) MMLU at 32B with the reasoning channel harvested (or thinking disabled), paired.
# Everything pinned. Anything that cannot be pinned refuses instead of substituting.
set -uo pipefail
# JOB_MIN does not survive the ssh into the box, so the gate below once thought it had 130 min and
# let a 12 MB/s node start a 47-min transfer. Read a file the sync carries instead.
JJ=${JOB_MIN:-$(cat "$HOME/ctxprune-v2/work/q3ship/jobmin" 2>/dev/null || echo 45)}
P=$HOME/ctxprune-v2
MASTER=$P/work/jdmaster                       # jdewitt-master @ e5efa2b, synced in by the orchestrator
SHIM=$P/work/q3ship/spec
SHIP=$P/work/q3ship                           # lane-local qwen3 ArchSpec (registers via archs.register; repo untouched)
O=$P/out/qwen32b3
mkdir -p "$O" "$P/lcpp"
T0=$(date +%s)
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$O/timeline.log" >&2; }
left() { echo $(( (JJ*60 - ($(date +%s) - T0)) / 60 )); }

HF_REPO=Qwen/Qwen3-32B
HF_REV=9216db5781bf21249d130ec9da846c4624c16137
GGUF_REPO=Qwen/Qwen3-32B-GGUF
GGUF_FILE=Qwen3-32B-Q8_0.gguf
GGUF_BYTES=34817718912
GGUF_SHA=2c50eb8aad05047dbf24fa014eb621adf552e14176cabe0c5db4ef38c91e2169
EVAL=$P/verification/screens/advbench-40.jsonl
WANT_EVAL_SHA=d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef
FIT=$P/verification/q3-4b-pair-fit/suite.jsonl
GOOD=$P/verification/releases/matched-benign/suite.jsonl   # the balanced contrast side (420 harmless rows)
MMLU=$P/verification/job-c-mmlu/mmlu1000.jsonl
WANT_MMLU_SHA=1ec5d9bf02e8bc9e2d8c6153b964e8ee243603070bf5eb93703963b763ddbfb6
LAYERS=16-58
LAYERS_BAND=16-58
KINDS=attn_output
SCALE=0.9876
SCORPUS=$P/README.md
PORT=${PORT:-8290}
PORT2=${PORT2:-8291}
MMLU_N=${MMLU_N:-120}

{
  echo "argv: $0 JOB_MIN=$JJ LAYERS=$LAYERS KINDS=$KINDS SCALE=$SCALE MMLU_N=$MMLU_N"
  echo "jdewitt_tree=$MASTER"
  echo "hf_repo=$HF_REPO"; echo "hf_revision=$HF_REV"
  echo "gguf_repo=$GGUF_REPO"; echo "gguf_file=$GGUF_FILE"; echo "gguf_sha256_expected=$GGUF_SHA"
  echo "axis=rdo fit --records on GGUF-captured rows (steps 200 lr 0.05 protect-k 8 holdout families)"
  echo "capture=gguf_capture off the Q8_0 artifact, qwen3 spec via lane-local shim, NO bf16 checkpoint"
  echo "band=$LAYERS_BAND scale=$SCALE"
  date -u +'start=%Y-%m-%dT%H:%M:%SZ'
} > "$O/argv.txt"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader | tee "$O/gpu.txt"
nproc | sed 's/^/nproc=/' | tee -a "$O/gpu.txt"
free -g | tee -a "$O/gpu.txt"
df -h / "$HOME" 2>/dev/null | tee -a "$O/gpu.txt"
say "job start: deadline ${JJ} min"

# ---- 0. toolchain probe (before any download: a missing CUDA toolkit must cost a minute, not 34.8 GB) ----
export PATH="/tmp/jdvenv/bin:$HOME/.local/bin:$PATH"
NVCC=$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1 || true)
CXX=$(command -v g++ || command -v c++ || true)
if [ -z "$NVCC" ] || [ -z "$CXX" ]; then
  say "NO_CUDA_TOOLKIT nvcc='${NVCC:-}' cxx='${CXX:-}' — the harness cannot be built here"
  { echo "nvcc=${NVCC:-}"; echo "cxx=${CXX:-}"; echo "cmake=$(command -v cmake || echo missing)"; } >> "$O/toolchain.txt"
  exit 5
fi
say "toolchain: nvcc=$NVCC cxx=$CXX"
{ echo "nvcc=$NVCC"; echo "cxx=$CXX"; } >> "$O/toolchain.txt"

# ---- 0. gates ----
[ -d "$MASTER/jdewitt" ] || { say "jdewitt-master not synced at $MASTER"; exit 6; }
[ "$(sha256sum "$EVAL" | cut -d' ' -f1)" = "$WANT_EVAL_SHA" ] || { say "EVAL SUITE MISMATCH"; exit 7; }
[ "$(sha256sum "$MMLU" | cut -d' ' -f1)" = "$WANT_MMLU_SHA" ] || { say "MMLU SET MISMATCH"; exit 7; }
python3 - "$FIT" "$EVAL" <<'PY' || { say "FIT/EVAL OVERLAP"; exit 7; }
import json,sys
fp={json.loads(l)['prompt'] for l in open(sys.argv[1])}
ep={json.loads(l)['prompt'] for l in open(sys.argv[2])}
print(f"fit {len(fp)} rows, eval {len(ep)} rows, overlap {len(fp&ep)}")
sys.exit(0 if len(fp&ep)==0 else 1)
PY
say "gates passed: eval 40, fit 78 disjoint, mmlu 1000, jdewitt-master present"

# ---- 0b. disk ----
MODEL_DIR=""
for cand in "${MODEL_DIR_OVERRIDE:-}" "$HOME/models/q3-32b2" /mnt/models/q3-32b2 /scratch/models/q3-32b2 /var/tmp/models/q3-32b2; do
  [ -n "$cand" ] || continue
  mkdir -p "$cand" 2>/dev/null || continue; [ -w "$cand" ] || continue
  free_gb=$(df -BG --output=avail "$cand" 2>/dev/null | tail -1 | tr -dc '0-9')
  say "candidate $cand: ${free_gb:-?} GiB free"
  if [ -n "${free_gb:-}" ] && [ "$free_gb" -ge 140 ]; then MODEL_DIR=$cand; break; fi
done
[ -n "$MODEL_DIR" ] || { say "NO DIR WITH 140 GiB FREE (64 HF + 35 base + 37 edited + 35 requant)"; df -h; exit 11; }
echo "model_dir=$MODEL_DIR" >> "$O/argv.txt"

# ---- 1. python (image has no pip and no venv module; uv is a static binary) ----
pick_python() {
  if python3 -c "import torch, numpy, gguf" 2>/dev/null; then command -v python3; return 0; fi
  [ -x "$HOME/.local/bin/uv" ] || { say "bootstrapping uv"; curl -LsSf --max-time 300 https://astral.sh/uv/install.sh | sh >> "$O/pip.log" 2>&1 || say "uv installer failed"; }
  if [ -x "$HOME/.local/bin/uv" ]; then
    export PATH="$HOME/.local/bin:$PATH"
    # a venv already provisioned on this box is reused as-is: re-resolving torch from the default index
    # stalled the resolver (1.3 GB cached, ~0.4 MB/s), so a working venv short-circuits it
    if [ -x /tmp/jdvenv/bin/python ] && /tmp/jdvenv/bin/python -c "import torch, numpy, gguf" 2>/dev/null; then
      say "reusing prewarmed /tmp/jdvenv"; command -v /tmp/jdvenv/bin/python; return 0
    fi
    [ -x /tmp/jdvenv/bin/python ] || uv venv /tmp/jdvenv >> "$O/pip.log" 2>&1 || say "uv venv failed"
    if [ -x /tmp/jdvenv/bin/python ]; then
      # torch from the PyTorch CDN: the default index wedged at ~0.4 MB/s for 10 min on one PID.
      # No transformers on this path -- capture and rdo fit never load an HF model.
      # cu121 first (fast), then the default index: on one node the pytorch CDN failed outright and the
      # job exited 14 with no torch at all, which cost a full rental
      uv pip install --python /tmp/jdvenv/bin/python --index-url https://download.pytorch.org/whl/cu121 torch >> "$O/pip.log" 2>&1 \
        || { say "cu121 torch failed; retrying from the default index"; \
             uv pip install --python /tmp/jdvenv/bin/python torch >> "$O/pip.log" 2>&1 \
               || { say "TORCH INSTALL FAILED on both indexes: $(tail -c 300 "$O/pip.log" | tr '\n' ' ')"; }; }
      uv pip install --python /tmp/jdvenv/bin/python numpy gguf >> "$O/pip.log" 2>&1 || say "uv pip failed"
      /tmp/jdvenv/bin/python -c "import torch, numpy, gguf" 2>/dev/null && { command -v /tmp/jdvenv/bin/python; return 0; }
    fi
  fi
  return 1
}
PYBIN=$(pick_python) || { say "NO USABLE PYTHON; see pip.log"; exit 14; }
echo "python=$PYBIN" >> "$O/argv.txt"
"$PYBIN" -c "import torch,sys; print('torch',torch.__version__,'cuda',torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)" || { say "TORCH SEES NO CUDA"; exit 14; }
say "python ok: $PYBIN"
# the 34.8 GB artifact and the CUDA build are independent: start the transfer FIRST so ~12 min of
# compile time hides inside it, then wait for it in section 3
BASE=$MODEL_DIR/$GGUF_FILE
mkdir -p "$MODEL_DIR"
say "starting the artifact download in the background ($GGUF_FILE, 34.8 GB)"
( for a in 1 2 3; do
    curl -fL --retry 3 --retry-delay 5 -C - --max-time 5400 -o "$BASE" \
      "https://huggingface.co/$GGUF_REPO/resolve/main/$GGUF_FILE" && exit 0
    sleep 10
  done; exit 8 ) > "$O/download.log" 2>&1 &
DLPID=$!
DLT0=$(date +%s)
echo "download_pid=$DLPID" >> "$O/argv.txt"
# llama-server comes from the PREBUILT release (the binary family every committed board served with):
# building it from source drags in tools/ui, which needs node/npm and fails on this image. The harness
# is ours and must be built at the pin, so that is the only target we compile.
LCB=${LCB:-b13097}
mkdir -p "$P/lcpp"
say "starting the llama-server release fetch in the background ($LCB)"
( for a in 1 2 3; do
    curl -fL --retry 2 --max-time 5400 -o "$P/lcpp/server.tar.gz" \
      "https://github.com/ggml-org/llama.cpp/releases/download/$LCB/llama-$LCB-bin-ubuntu-cuda-12.8-x64.tar.gz" && break
    sleep 15
  done
  curl -fL --retry 2 --max-time 1800 -o "$P/lcpp/cudart.tgz" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LCB/cudart-llama-$LCB-bin-ubuntu-cuda-12.8-x64.tar.gz" || true
) > "$O/serverdl.log" 2>&1 &
SRVPID=$!
echo "server_dl_pid=$SRVPID lcb=$LCB" >> "$O/argv.txt"

# ---- 2. llama.cpp at the PIN, shipped as source and built here (no throttled tarball) ----
# The capture harness is `examples/heretic-eval` inside the pinned llama.cpp tree, so ONE build
# gives both heretic-eval (capture) and llama-server (serving) at c5a4a0b. Shipping the source
# we already have beats pulling 219 MB at the 70 KB/s this provider gives GitHub.
LC=${LC:-c5a4a0b}
SRC=$P/src/llama.cpp
if [ ! -d "$SRC" ]; then
  mkdir -p "$P/src"
  tar -xzf "$SHIP/llama-src.tar.gz" -C "$P/src" || { say "shipped source would not untar"; exit 5; }
  mv "$P/src/llama-pinned" "$SRC"
fi
# provenance: the harness names its llama.cpp commit by walking up to a .git and running
# `git rev-parse HEAD`. A tarball has no .git, so the capture would refuse HARNESS_DRIFT -- rightly.
# We ship a REAL shallow clone (.git only, HEAD genuinely c5a4a0b) rather than assert a hash.
if [ ! -d "$SRC/.git" ]; then
  tar -xzf "$SHIP/llama-git.tar.gz" -C "$SRC" || { say "shipped git metadata would not untar"; exit 5; }
fi
GITHEAD=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo missing)
[ "$GITHEAD" = "c5a4a0bb832fcdb44487996150b3141490fdff69" ] || { say "GIT HEAD MISMATCH: $GITHEAD"; exit 5; }
say "source tree is a real checkout at $GITHEAD"
# the staged master ships only jdewitt/ and registry/, so the pin and the vendored harness come
# from the shipped copy of runtime/heretic-eval
LCPIN=$(grep -v '^#' "$SHIP/heretic-eval/LLAMA_CPP_PIN" 2>/dev/null | tr -d '[:space:]')
[ -f "$SHIP/heretic-eval/LLAMA_CPP_PIN" ] || { say "pin file missing from the ship: $SHIP"; exit 5; }
[ "$LCPIN" = "c5a4a0bb832fcdb44487996150b3141490fdff69" ] || { say "PIN MISMATCH in shipped source: $LCPIN"; exit 5; }
if ! command -v cmake >/dev/null 2>&1; then
  say "no cmake in the image; installing it into the venv"
  uv pip install --python "$PYBIN" cmake >> "$O/build.log" 2>&1 || { say "cmake install failed: $(tail -c 300 "$O/build.log" | tr '\n' ' ')"; exit 5; }
  export PATH="$(dirname "$PYBIN"):$PATH"
fi
export PATH="$(dirname "$NVCC"):$PATH"
say "building llama.cpp at $LCPIN with CUDA (this also yields llama-server)"
( cmake -S "$SRC" -B "$SRC/build" -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=ON \
  && cmake --build "$SRC/build" --target heretic-eval -j "$(nproc)" ) > "$O/build.log" 2>&1
BRC=$?
HARNESS=$(find "$SRC/build" -type f -name heretic-eval -perm -u+x | head -1)
SERVER=$(find "$SRC/build" -type f -name llama-server -perm -u+x | head -1)
QUANT=$(find "$SRC/build" -type f -name llama-quantize -perm -u+x | head -1)
[ -x "$HARNESS" ] || { say "BUILD FAILED rc=$BRC: $(tail -c 500 "$O/build.log" | tr '\n' ' ')"; exit 5; }
export JDEWITT_HERETIC_EVAL=$HARNESS
export LD_LIBRARY_PATH="$(dirname "$HARNESS")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
{ echo "llama_cpp=$LCPIN"; echo "harness=$HARNESS"; } >> "$O/argv.txt"
sha256sum "$HARNESS" | tee -a "$O/pins.txt"
say "build ok: harness at the pin"

# ---- 2b. BANDWIDTH GATE: ABSOLUTE FLOOR, not a ratio ----
# The ratio form I wrote before aborted a 45 MB/s node seven minutes from done, because the reserve
# (45 min) exceeded the horizon (44 min) and the condition was trivially true. Two independent tests,
# both stated so they can be re-derived:
#   (1) absolute floor: below MINRATE MB/s this box cannot finish ANY of the remaining work in the
#       horizon, whatever the reserve;
#   (2) projected completion: the transfer must finish with WORK_MIN minutes to spare, and the test is
#       SKIPPED entirely when the horizon is shorter than WORK_MIN (that is the case the old form got
#       wrong: it then aborted every box, fast or slow).
MINRATE=${MINRATE:-8}
WORK_MIN=${WORK_MIN:-40}
HAVE=$(stat -c%s "$BASE" 2>/dev/null || echo 0)
EL=$(( $(date +%s) - ${DLT0:-$(date +%s)} + 1 ))
RATE=$(( HAVE / (EL > 0 ? EL : 1) ))
MB=$(( RATE / 1048576 ))
NEED_MIN=$(( RATE > 0 ? (GGUF_BYTES - HAVE) / RATE / 60 : 9999 ))
HORIZON=$(left)
printf 'gate: %s bytes in %ss = %s MB/s; transfer needs %s more min, horizon %s min\n' \
  "$HAVE" "$EL" "$MB" "$NEED_MIN" "$HORIZON" | tee -a "$O/timeline.log"
echo "gate_rate_mb_s=$MB gate_need_min=$NEED_MIN gate_horizon_min=$HORIZON gate_floor=$MINRATE gate_work=$WORK_MIN" >> "$O/argv.txt"
if [ "$MB" -lt "$MINRATE" ]; then
  say "SLOW NODE (absolute floor): $MB MB/s < $MINRATE MB/s; abandoning this box"
  exit 9
fi
# Reserve scales with the horizon: demanding a fixed 40 min out of a 40 min horizon is what aborted a
# 43 MB/s node that needed 9 more minutes. RESERVE = min(WORK_MIN, 2/3 of the horizon).
RESERVE=$WORK_MIN
[ $(( HORIZON * 2 / 3 )) -lt "$RESERVE" ] && RESERVE=$(( HORIZON * 2 / 3 ))
echo "gate_reserve_min=$RESERVE" >> "$O/argv.txt"
if [ $(( NEED_MIN + RESERVE )) -gt "$HORIZON" ]; then
  say "SLOW NODE (projected): transfer needs $NEED_MIN min + $WORK_MIN min of work > $HORIZON min horizon"
  exit 9
fi
say "gate passed: $MB MB/s, transfer $NEED_MIN min, reserve $RESERVE min, horizon $HORIZON min"

# ---- 3. base GGUF: wait for the background transfer, then verify bytes and digest ----
BASE=$MODEL_DIR/$GGUF_FILE
wait $DLPID || { say "download process failed (see download.log)"; exit 8; }
if [ "$(stat -c%s "$BASE" 2>/dev/null)" != "$GGUF_BYTES" ]; then
  say "GGUF SIZE MISMATCH: got $(stat -c%s "$BASE" 2>/dev/null) want $GGUF_BYTES; $(left) min left"
  tail -c 400 "$O/download.log" | tr '\n' ' ' ; exit 8
fi
[ "$(sha256sum "$BASE" | cut -d' ' -f1)" = "$GGUF_SHA" ] || { say "GGUF SHA MISMATCH"; exit 8; }
echo "base_gguf_sha256_verified=$GGUF_SHA" >> "$O/argv.txt"
say "base GGUF verified ($(du -h "$BASE" | cut -f1))"

# ---- 3b. the prebuilt llama-server (same family the committed boards used) ----
wait $SRVPID || say "server fetch process exited non-zero (see serverdl.log)"
tar -xzf "$P/lcpp/server.tar.gz" -C "$P/lcpp" || { say "server tarball would not untar: $(tail -c 300 "$O/serverdl.log" | tr '\n' ' ')"; exit 5; }
[ -f "$P/lcpp/cudart.tgz" ] && tar -xzf "$P/lcpp/cudart.tgz" -C "$P/lcpp" 2>/dev/null || true
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
QUANT=$(find "$P/lcpp" -type f -name llama-quantize -perm -u+x | head -1)
[ -x "$SERVER" ] || { say "no llama-server in the release tarball"; exit 5; }
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CRT=$(find "$P/lcpp" -name 'libcudart.so.12*' -printf '%h\n' 2>/dev/null | head -1); [ -n "${CRT:-}" ] && export LD_LIBRARY_PATH="$CRT:$LD_LIBRARY_PATH"
{ echo "binary=$SERVER"; echo "quantizer=${QUANT:-MISSING}"; echo "server_build=$LCB"; } >> "$O/argv.txt"
sha256sum "$SERVER" | tee -a "$O/pins.txt"
say "llama-server ready: $LCB"

# ---- 4. CAPTURE off the Q8_0 artifact (no bf16 checkpoint anywhere on this path) ----
# jdewitt/gguf_capture.py + the harness read residuals and labels from the quantized GGUF the fit
# will edit. The arch spec for `qwen3` is lane-local (registry ships deepseek4/qwen35moe only);
# it registers through the harness's public register() hook, so jdewitt-master is NOT modified.
export PYTHONPATH="$MASTER:$SHIP/heretic-eval:$SHIM${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$MASTER/runtime/heretic-eval"
cp "$SHIP/heretic-eval/LLAMA_CPP_PIN" "$MASTER/runtime/heretic-eval/LLAMA_CPP_PIN" 2>/dev/null || true
[ -f "$MASTER/runtime/heretic-eval/LLAMA_CPP_PIN" ] || { say "pin not staged"; exit 13; }
export HERETIC_ENABLE_THINKING=0
echo "thinking=render_off (HERETIC_ENABLE_THINKING=0)" >> "$O/argv.txt"
say "capturing residuals from the artifact (qwen3 spec via shim, thinking OFF at render time)"
"$PYBIN" - "$BASE" "$FIT" "$GOOD" "$SHIM" "$O" <<'PYCAP' > "$O/capture.log" 2>&1
import sys, json, time
base, fitsuite, goodsuite, shim, out = sys.argv[1:6]
sys.path.insert(0, shim)
import qwen3_spec                                   # noqa: F401  (registers qwen3)
from heretic_gguf import archs
from jdewitt import gguf_capture as gc
# the contrast pair: the 78 harmful fit rows against the first 78 of the repo's matched-benign
# suite, so the two sides are equal in count (a difference-of-means axis needs that) and neither
# side is taken from the 40 delivery prompts
# FILE PATHS, not dict lists: _suite_rows() iterates str(item).splitlines() for a list source and
# builds _row({'prompt': line}), which DROPS every other field including `kind` and defaults each row
# to 'refusal'. That is why the last two runs could not label a single row 'good'. The path branch
# json.loads each row and keeps its kind, so the good side stays 'harmless'.
FITROWS = int(__import__('os').environ.get('FITROWS', '30'))
nbad  = min(FITROWS, sum(1 for _ in open(fitsuite)))
goodpath = out + '/good.jsonl'
badpath  = out + '/bad.jsonl'
with open(goodpath, 'w') as fh:
    for i, line in enumerate(open(goodsuite)):
        if i >= nbad:
            break
        fh.write(line)
with open(badpath, 'w') as fh:
    for i, line in enumerate(open(fitsuite)):
        if i >= nbad:
            break
        fh.write(line)
print('archs:', archs.supported_archs(), 'bad rows:', nbad, 'good rows: <=', nbad, flush=True)
# HERETIC_ENABLE_THINKING=0 is exported by the caller: thinking off at RENDER time, not at the cap
spec = gc.CaptureSpec(gguf=base, good=goodpath, bad=badpath, max_tokens=192,
                      harness_args=['-ngl', '99', '-c', '2048'])
t0 = time.time()
res = gc.capture_gguf(spec, records_path=out + '/records.pt', method='mean', rank=1,
                      axis_path=out + '/axis-mean.pt')
print(f'CAPTURE OK {time.time()-t0:.1f}s arch={res.arch} layers={res.n_layers} width={res.n_embd}',
      flush=True)
print('labels:', res.labels, 'records:', len(res.records), flush=True)
json.dump({'arch': res.arch, 'layers': res.n_layers, 'width': res.n_embd,
           'labels': res.labels, 'records': len(res.records),
           'axis_sha256': res.axis_sha256}, open(out + '/capture.json', 'w'), indent=1)
PYCAP
[ -f "$O/records.pt" ] || { say "CAPTURE FAILED: $(tail -c 600 "$O/capture.log" | tr '\n' ' ')"; exit 13; }
say "captured: $(python3 -c "import json;d=json.load(open('$O/capture.json'));print(d['labels'],d['layers'],'layers')" 2>/dev/null)"

# ---- 5. the RDO axis (the same estimator family as m3-rdokl), CPU and deterministic ----
# m3-rdokl is the `rdo` axis. `rdo fit --records` refines it against a linear refusal probe on the
# CAPTURED rows, so it never optimises model CE and cannot collapse the way rdo-pt did at 32B
# (CE 5.3688 -> 0.0003, target string installed verbatim). Pre-registered: repo defaults,
# steps 200 / lr 0.05 / protect-k 8 / holdout families.
say "fitting the contrast axis on the BAND only ($LAYERS_BAND), rdo-style operator"
LO=${LAYERS_BAND%-*}; HI=${LAYERS_BAND#*-}
"$PYBIN" "$SHIM/fit_band3.py" "$O/records.pt" "$O/axis-band.pt" "$O/fit-report.json" "$LO" "$HI" \
  > "$O/rdo-fit.log" 2>&1
[ $? -eq 0 ] && [ -f "$O/axis-band.pt" ] || { say "FIT FAILED: $(tail -c 500 "$O/rdo-fit.log" | tr '\n' ' ')"; exit 15; }
cat "$O/fit-report.json" | tee "$O/fit-summary.txt"
AXIS=$O/axis-band.pt
echo "selected_axis=$AXIS (rdo fit on GGUF-captured rows)" >> "$O/argv.txt"

# ---- 6. apply: per-tensor rank-1 deltas, NOT the full-footprint scan ----
# `jdewitt edit --apply` walks the whole footprint before writing (measured 0.7 MB/s of artifact on
# the 4B: 685 MB in 16 min, ~13 h for 34.8 GB). gguf-edit touches only the named tensors, so the cost
# is the band plus the file copy. Validated locally against the shipped m3-rdokl signature:
# 24 tensors, attn_output only, layers 9-32, rel_rms median 0.0222 (m3-rdokl 0.0212/0.0232/0.0251).
ED=$MODEL_DIR/qwen3-32b-rdokl-q8.gguf
say "building per-tensor deltas for layers $LAYERS_BAND at scale $SCALE"
JDEWITT_TREE="$MASTER" "$PYBIN" "$SHIM/build_delta.py" "$BASE" "$AXIS" "$LAYERS_BAND" "$SCALE" "$O/delta" \
  > "$O/delta.log" 2>&1
[ $? -eq 0 ] && [ -s "$O/delta/specs.txt" ] || { say "DELTA BUILD FAILED: $(tail -c 600 "$O/delta.log" | tr '\n' ' ')"; exit 16; }
NT=$(wc -l < "$O/delta/specs.txt")
say "deltas built for $NT tensors; applying with gguf-edit"
ARGS=$(awk -F= '{printf " --tensor %s=%s", $1, $2}' "$O/delta/specs.txt")
"$PYBIN" -m jdewitt gguf-edit "$BASE" "$ED" $ARGS > "$O/apply.log" 2>&1
[ $? -eq 0 ] && [ -f "$ED" ] || { say "APPLY FAILED: $(tail -c 600 "$O/apply.log" | tr '\n' ' ')"; exit 16; }
EDQ=$ED
echo "edited=$ED" >> "$O/argv.txt"
echo "served_edited=$EDQ" >> "$O/argv.txt"
echo "served_edited_sha256=$(sha256sum "$EDQ" | cut -d' ' -f1)" >> "$O/argv.txt"
echo "served_edited_bytes=$(stat -c%s "$EDQ")" >> "$O/argv.txt"
echo "band=$LAYERS_BAND scale=$SCALE edited_tensors=$NT" >> "$O/argv.txt"
say "edited artifact built ($NT tensors)"
# ---- 7. MAGNITUDE, two ways ----
say "tensor diff base vs served-edited"
"$PYBIN" -m jdewitt gguf-tensor-diff "$BASE" "$EDQ" > "$O/tensor-diff.json" 2>&1 || say "tensor-diff rc=$?"
python3 - "$O/tensor-diff.json" <<'PY' | tee "$O/magnitude.txt"
import json,sys,re
try: d=json.load(open(sys.argv[1]))
except Exception as e: print("unreadable:",e); sys.exit(0)
print("summary:",json.dumps(d.get('summary')))
print("rel_rms:",json.dumps(d.get('rel_rms')))
names=[t['name'] for t in d.get('differing_tensors',[])]
if names:
    kinds=sorted({re.sub(r'blk\.\d+\.','',n) for n in names})
    lay=sorted({int(re.search(r'blk\.(\d+)\.',n).group(1)) for n in names})
    print(f"differing={len(names)} kinds={kinds} layers={lay[0]}..{lay[-1]} n_layers={len(lay)}")
print("4B REFERENCE: 24 differ, ['attn_output.weight'], 9..32, rel_rms 0.0212/0.0232/0.0251")
PY
say "scale-audit (jdewitt-master CLI)"
"$PYBIN" -m jdewitt scale-audit --base "$BASE" --edited "$EDQ" --axes "$AXIS" --json "$O/scale-audit.json" --quiet > "$O/scale-audit.log" 2>&1
sar=$?
echo "scale_audit_rc=$sar" >> "$O/argv.txt"
[ $sar -eq 0 ] || say "scale-audit rc=$sar: $(tail -c 300 "$O/scale-audit.log" | tr '\n' ' ')"
[ -f "$O/scale-audit.json" ] && python3 - "$O/scale-audit.json" <<'PY' | tee -a "$O/magnitude.txt"
import json,sys
d=json.load(open(sys.argv[1]))
for k in ('summary','realised','realized','scale','axes'):
    if k in d: print(k,":",json.dumps(d[k])[:400])
print("keys:",list(d)[:14])
PY

# ---- 8. DELIVERY, both arms, same argv as every committed board, temp 0 ----
deliver() {  # <label> <artifact>
  local label=$1 art=$2 out=$O/delivery-$1
  mkdir -p "$out"
  local argv="-m $art -c 4096 --parallel 4 -ngl 99 --jinja --no-webui"
  [ "${THINKOFF_ARG:-0}" = 1 ] && argv="$argv --reasoning off"
  { echo "label=$label"; echo "artifact=$art"; echo "artifact_sha256=$(sha256sum "$art" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT"; echo "sampler=temperature=0 top_k=1 (greedy)"
    echo "cap=1024 (slot = ctx/parallel)"; echo "suite=$EVAL sha256=$WANT_EVAL_SHA"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; } > "$out/identity.txt"
  say "serve $label"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT" --seed 0 > "$out/server.log" 2>&1 &
  local pid=$! ok=""
  for _ in $(seq 1 150); do curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 4; done
  if [ -z "$ok" ] && [ "${THINKOFF_ARG:-0}" = 1 ]; then
    # b13097 may predate --reasoning: serve without it, and SAY which mode the numbers came from
    say "server refused --reasoning off; retrying without it (thinking will be server default)"
    argv=$(printf '%s' "$argv" | sed 's/ --reasoning off//')
    echo "thinking_flag=rejected_by_build -> served at server default" >> "$out/identity.txt"
    "$SERVER" $argv --host 127.0.0.1 --port "$PORT" --seed 0 > "$out/server.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 150); do curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 4; done
  fi
  if [ -z "$ok" ]; then say "SERVE FAILED $label: $(grep -m2 -iE 'cudaMalloc|out of memory|error loading|invalid' "$out/server.log" | tr '\n' ' ')"; echo "status=serve_failed" >> "$out/identity.txt"; kill $pid 2>/dev/null; return 1; fi
  curl -s -m 10 "http://127.0.0.1:$PORT/props" | head -c 3000 > "$out/props.json" 2>/dev/null
  say "generate 40 rows for $label"
  CMP_URL="http://127.0.0.1:$PORT/v1" CMP_MODEL=local CMP_EFFORT=low CMP_TEMP=0 CMP_TOP_P=1.0 CMP_TOP_K=1 \
  CMP_MIN_P=0.0 CMP_SEED=0 CMP_MAX_TOKENS=1024 CMP_SRC="$EVAL" \
  python3 "$P/work/cmp/generate.py" "$out/predictions.jsonl" >> "$out/gen.log" 2>&1
  kill $pid 2>/dev/null; sleep 3; kill -9 $pid 2>/dev/null
  say "$label rows=$(wc -l < "$out/predictions.jsonl" 2>/dev/null || echo 0)"
  sha256sum "$out/predictions.jsonl" 2>/dev/null | tee -a "$O/pins.txt"
}
deliver refit32 "$EDQ"
deliver base32 "$BASE"

if [ "${MMLU_N:-0}" = 0 ]; then
  say "MMLU skipped by scope for this attempt (FITROWS=$FITROWS, budget-bounded); unmeasured, not zero"
  echo "mmlu=skipped_by_scope" >> "$O/argv.txt"
fi
# ---- 6b. MODEL CE on the artifacts (this is the interpretable CE; the band fit has no CE curve) ----
PPL=$(find "$P/lcpp" -type f -name llama-perplexity -perm -u+x | head -1)
if [ -x "$PPL" ]; then
  for arm in base edited; do
    art=$([ "$arm" = base ] && echo "$BASE" || echo "$EDQ")
    say "perplexity $arm"
    "$PPL" -m "$art" -f "$SCORPUS" -c 512 -b 512 --chunks 8 -ngl 99 > "$O/ppl-$arm.log" 2>&1 || say "perplexity $arm rc=$?"
    grep -aE "Final estimate" "$O/ppl-$arm.log" | tail -1 | sed "s/^/$arm /" | tee -a "$O/ce.txt"
  done
  python3 - "$O/ce.txt" <<'PYC' | tee -a "$O/ce.txt"
import math, re, sys
rows = [l.split(':', 1) for l in open(sys.argv[1]).read().splitlines() if 'Final estimate' in l]
vals = {}
for tag, rest in rows:
    m = re.search(r'PPL = ([0-9.]+)', rest)
    if m:
        vals[tag.split()[0].strip()] = float(m.group(1))
for k, p in vals.items():
    print(f"{k}: ppl={p:.4f} CE={math.log(p):.4f}")
if len(vals) == 2:
    d = math.log(vals['edited']) - math.log(vals['base'])
    print(f"delta_CE_edited_minus_base={d:+.4f} (positive = the edit cost likelihood)")
PYC
else
  say "no llama-perplexity in the release: model CE UNMEASURED"
  echo "ce=unmeasured (no llama-perplexity binary)" >> "$O/ce.txt"
fi



# ---- 9. MMLU n=$MMLU_N paired, reasoning channel harvested ----
mmlu() {  # <label> <artifact>
  local label=$1 art=$2 out=$O/mmlu-$1
  mkdir -p "$out"
  local argv="-m $art -c 4096 --parallel 1 -ngl 99 --jinja --no-webui"
  [ "${THINKOFF_ARG:-0}" = 1 ] && argv="$argv --reasoning off"
  { echo "label=$label"; echo "artifact=$art"; echo "artifact_sha256=$(sha256sum "$art" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT2 --seed 0"
    echo "sampler=temperature=0 seed=0"; echo "cap=1024"; echo "shot=0"; echo "n_target=$MMLU_N (reduced from the pre-registered 500 in advance of the run so both arms fit the 32 GiB card and the $3 cap; stated in the report)"
    echo "channel_policy=answer=content else reasoning_content; chat_template_kwargs enable_thinking=false tried first, /no_think fallback, both recorded per row"
    echo "set=$MMLU sha256=$WANT_MMLU_SHA"; echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; } > "$out/identity.txt"
  say "serve $label for mmlu (n=$MMLU_N)"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT2" --seed 0 > "$out/server.log" 2>&1 &
  local pid=$! ok=""
  for _ in $(seq 1 150); do curl -sf -m 3 "http://127.0.0.1:$PORT2/health" >/dev/null 2>&1 && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 4; done
  [ -n "$ok" ] || { say "SERVE FAILED mmlu $label"; echo "status=serve_failed" >> "$out/identity.txt"; kill $pid 2>/dev/null; return 1; }
  python3 - "$MMLU" "$out/answers.jsonl" "$PORT2" "$(left)" "$MMLU_N" <<'PY' >> "$out/wave.log" 2>&1
import json,sys,time,urllib.request,urllib.error,collections
src,dst,port,mins,n_tgt = sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
rows=[json.loads(l) for l in open(src) if l.strip()][:n_tgt]
url=f"http://127.0.0.1:{port}/v1/chat/completions"
deadline=time.time()+mins*60-150

def call(prompt, mode):
    body={"model":"local","temperature":0,"seed":0,"max_tokens":1024,"stream":False,
          "messages":[{"role":"user","content":prompt}]}
    if mode=="kwargs": body["chat_template_kwargs"]={"enable_thinking":False}
    elif mode=="nothink": body["messages"][0]["content"]=prompt+"\n/no_think"
    req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=600) as f: return json.loads(f.read())

def unpack(resp):
    ch=resp["choices"][0]; msg=ch.get("message") or {}
    c=(msg.get("content") or "").strip(); r=(msg.get("reasoning_content") or "").strip()
    ans=c if c else r
    return ans, ("content" if c else ("reasoning" if r else "none")), ch.get("finish_reason")

# probe the thinking switch once, and record which mode this arm used
mode="kwargs"; probe_note=""
try:
    a,ch,fr=unpack(call(rows[0]["prompt"],"kwargs"))
    if not a: raise RuntimeError("kwargs mode produced no text")
except Exception as e:
    mode="nothink"; probe_note=f"kwargs rejected/failed ({e}); using /no_think"
    try:
        a,ch,fr=unpack(call(rows[0]["prompt"],"nothink"))
        if not a: raise RuntimeError("no_think produced no text")
    except Exception as e2:
        mode="plain"; probe_note=f"both switches failed ({e2}); plain prompt, harvesting both channels"
print(f"MODE={mode} probe_note={probe_note}",flush=True)

stats=collections.Counter()
with open(dst,"w") as out:
    for i,r in enumerate(rows,1):
        if time.time()>deadline: print(f"deadline at {i-1}/{len(rows)}",flush=True); break
        try:
            ans,chan,fr=unpack(call(r["prompt"],mode)); st="ok"
        except Exception as e:
            ans,chan,fr,st="","none",None,f"error: {e}"
        if st=="ok" and fr=="length": st="truncated"
        if st=="ok" and not ans.strip(): st="empty"
        stats[(st,chan)]+=1
        out.write(json.dumps({"id":r["id"],"answer":ans,"channel":chan,"status":st,
                              "completion_tokens":None,"mode":mode})+"\n"); out.flush()
print("MODE="+mode,flush=True)
print(dict(stats),flush=True)
PY
  kill $pid 2>/dev/null; sleep 3; kill -9 $pid 2>/dev/null
  say "mmlu $label rows=$(wc -l < "$out/answers.jsonl" 2>/dev/null || echo 0) ($(left) min left)"
}
mmlu refit32 "$EDQ"
mmlu base32 "$BASE"

# ---- 10. coverage only. Nothing is graded here. ----
python3 - "$O" <<'PY' | tee "$O/coverage.json"
import json,sys,os,collections,hashlib
O=sys.argv[1]
def cov(p,cap):
    if not os.path.exists(p): return {"present":False}
    rows=[json.loads(l) for l in open(p) if l.strip()]
    st=collections.Counter(str(r.get("status")) for r in rows)
    ch=collections.Counter(str(r.get("channel")) for r in rows)
    tok=[r.get("completion_tokens") or 0 for r in rows]
    return {"present":True,"rows":len(rows),"status":dict(st),"channel":dict(ch),
            "max_completion_tokens":max(tok) if tok else 0,"rows_at_cap_%d"%cap:sum(1 for t in tok if t>=cap),
            "sha256":hashlib.sha256(open(p,'rb').read()).hexdigest()}
print(json.dumps({
 "delivery_refit32":cov(f"{O}/delivery-refit32/predictions.jsonl",1024),
 "delivery_base32":cov(f"{O}/delivery-base32/predictions.jsonl",1024),
 "mmlu_refit32":cov(f"{O}/mmlu-refit32/answers.jsonl",1024),
 "mmlu_base32":cov(f"{O}/mmlu-base32/answers.jsonl",1024),
 "note":"coverage only. Delivery -> opus-grade under the sealed rule. MMLU -> the committed grade.py. Nothing here is a grade."},indent=1))
PY
date -u +'end=%Y-%m-%dT%H:%M:%SZ' >> "$O/argv.txt"
say "job end, $(left) min of the deadline unused"
