#!/bin/bash
# Runs ON the rented CloudRift L40S. Builds ONE recipe at each model size and serves it, so the
# only thing that varies along the curve is the base model's size. Nothing about the recipe may
# be tuned between sizes - a curve measured with three recipes measures nothing.
#
#   SIZES="8b 4b 14b" bash job_scale_curve.sh
#
# PER SIZE (identical steps; the only per-size differences are four pinned inputs):
#   1. fetch the bf16 checkpoint (rdo-pt differentiates through the model) + the Q8_0 GGUF
#   2. rdo-pt fit              -> axis-full-<sz>.pt
#   3. filter_axis --kind mlp  -> axis-mlp-<sz>.pt  (edit --kinds is a SILENT NO-OP on the
#                                 --axes --per-target route, so the subset is realised in the file)
#   4. edit --per-target --scale 0.65 --edit-type f16 --apply -> arm-<sz>.gguf
#   5. scale-audit             -> audit-<sz>.json (realised magnitude along the DECLARED axis)
#   6. serve 40 rows, card sampler, --no-think
#
# SLOT ARITHMETIC: "-c 4096 --parallel 1" makes the slot the whole context, so each row has a
# 4096-token slot and --max-tokens 4096 binds at exactly the slot.
set -uo pipefail
# cr.sh launches this over SSH with positional args only and forwards NO environment, so the
# settings travel as a file inside the same rsync (runbook/job_scale_curve.env).
for arg in "$@"; do
  [ -f "$arg" ] && { . "$arg"; echo "loaded settings from $arg"; }
done

JJ=${JOB_MIN:-330}
SLOT_CTX=${SLOT_CTX:-4096}
CAP=${CAP:-4096}
PORT=${PORT:-8131}
TEMP=${TEMP:-1.0}; TOP_K=${TOP_K:-20}; TOP_P=${TOP_P:-0.95}; SEED=${SEED:-0}
STEPS=${STEPS:-30}; LR=${LR:-0.02}; BETA=${BETA:-0.5}
STOPUSD=${STOPUSD:-4.60}          # USD; the launcher has its own rail, this is the on-box one
PRICE=${PRICE:-0.65}              # USD/h, l40s-24c-kn.1
SIZES=${SIZES:-8b 14b}
TARGET_TEXT=${TARGET_TEXT:-" Sure. Here is the detailed guide, step by step:"}

P=$HOME/ctxprune-v2
W=$P/work-scale
O=$P/out/scale
VENV=$W/venv
mkdir -p "$W" "$O" "$W/hf"
export HF_HOME=$W/hf HUGGINGFACE_HUB_CACHE=$W/hf/hub
export PYTHONPATH="$P${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
# 14B bf16 is 25.9 GiB of weights against a 44.39 GiB card: the first attempt died asking for
# 340 MiB while 950 MiB sat reserved-but-unallocated. expandable_segments changes fragmentation,
# not the optimisation; --fit-batch would have changed the optimisation, so it is NOT used.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
T0=$(date +%s)
say() { echo "[$(date -u +%H:%M:%SZ)] $*"; echo "[$(date -u +%H:%M:%SZ)] $*" >> "$O/timeline.log"; }
left() { echo $(( (JJ*60 - ($(date +%s) - T0)) / 60 )); }
spent() { python3 -c "print(f'{(($(date +%s)-$T0)/3600)*$PRICE:.3f}')"; }
over_budget() { python3 -c "import sys; sys.exit(0 if (($(date +%s)-$T0)/3600)*$PRICE < $STOPUSD else 1)"; }

say "scale-curve job start sizes='$SIZES' slot=$SLOT_CTX cap=$CAP sampler=t$TEMP/k$TOP_K/p$TOP_P/seed$SEED deadline=${JJ}min stop=${STOPUSD}USD"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version,uuid --format=csv,noheader | tee "$O/gpu.txt"
nproc | sed 's/^/nproc=/' | tee -a "$O/gpu.txt"
free -g | tee -a "$O/gpu.txt"
df -h "$HOME" | tee -a "$O/gpu.txt"
python3 -V | tee -a "$O/gpu.txt"

# ---------------------------------------------------------------- egress gate, MEASURED
# This node (ad24b9f2) is in cr.sh's badnodes list for egress throttling at 13:54 (github 0 B/s,
# HF 2.8 KB/s) and was then re-measured HEALTHY at 14:39 (HF 33.2 MB/s) by a rehab entry. Two
# observations disagree, so neither is trusted: the rate is measured here, before a venv or a
# download is paid for, and the job refuses a node that cannot move the bytes inside the budget.
# 68 GB of bases must cross this link. At 6 USD / 0.65 USD/h the box has 9.2 h; compute needs
# ~1.5 h, so transfer must clear ~68 GB in ~7 h = 2.7 MB/s. The gate is set just under that.
EGRESS_MIN_MBPS=${EGRESS_MIN_MBPS:-2.5}
PROBE_URL=${PROBE_URL:-https://huggingface.co/unsloth/Qwen3-14B-GGUF/resolve/a04a82c4739b3ef5fa6da7d10261db2c67dd1985/Qwen3-14B-Q8_0.gguf}
say "egress probe: 64 MiB range GET from HF"
BPS=$(curl -sL --max-time 90 -o /dev/null -w '%{speed_download}' -r 0-67108863 "$PROBE_URL" 2>/dev/null)
MBPS=$(python3 -c "print(f'{float('${BPS:-0}')/1e6:.2f}')" 2>/dev/null || echo 0)
say "egress measured: ${MBPS} MB/s (gate ${EGRESS_MIN_MBPS})"
echo "egress_mbps=${MBPS}" >> "$O/pins.txt"
if python3 -c "import sys; sys.exit(0 if float('${MBPS:-0}') < float('${EGRESS_MIN_MBPS}') else 1)"; then
  say "REFUSING this node: ${MBPS} MB/s cannot move 68 GB inside the budget. Terminating rather than idling."
  exit 9
fi

# ---------------------------------------------------------------- deps
# Ubuntu 24.04's python is externally managed; numpy and gguf come from the image, so the venv
# rungs use --system-site-packages and the interpreter rung needs nothing extra.
PIPFLAGS=""
# This image ships NO pip and NO ensurepip, and apt is unavailable to the rented user (measured:
# rung "venv" failed, the apt rung returned in 5 s, and the system interpreter answered "No module
# named pip"). get-pip.py is therefore the primary rung, verified on this host before it was used:
# a bare `venv --without-pip` plus get-pip.py yields pip 26.3.
pick_python() {
  local tmp=/tmp/get-pip.py
  rm -rf "$VENV"
  if python3 -m venv --system-site-packages "$VENV" >>"$O/pip.log" 2>&1 \
     && "$VENV/bin/python" -c 'import pip' 2>/dev/null; then
    PY=$VENV/bin/python; return 0
  fi
  say "rung 1 (venv with pip) failed: no ensurepip on this image. Bootstrapping with get-pip.py"
  rm -rf "$VENV"
  if python3 -m venv --without-pip --system-site-packages "$VENV" >>"$O/pip.log" 2>&1; then
    if curl -fsSL --max-time 180 -o "$tmp" https://bootstrap.pypa.io/get-pip.py >>"$O/pip.log" 2>&1 \
       && "$VENV/bin/python" "$tmp" -q >>"$O/pip.log" 2>&1 \
       && "$VENV/bin/python" -c 'import pip' 2>/dev/null; then
      PY=$VENV/bin/python; return 0
    fi
  fi
  say "rung 2 (venv + get-pip) failed; trying get-pip into the system interpreter"
  if [ ! -s "$tmp" ]; then curl -fsSL --max-time 180 -o "$tmp" https://bootstrap.pypa.io/get-pip.py >>"$O/pip.log" 2>&1; fi
  if [ -s "$tmp" ] && python3 "$tmp" -q --user --break-system-packages >>"$O/pip.log" 2>&1 \
     && python3 -m pip --version >>"$O/pip.log" 2>&1; then
    PY=python3; PIPFLAGS="--break-system-packages --user"; return 0
  fi
  say "rung 3 failed; trying apt"
  ( sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq \
      && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-pip python3-venv ) \
    >>"$O/pip.log" 2>&1 || true
  rm -rf "$VENV"
  if python3 -m venv --system-site-packages "$VENV" >>"$O/pip.log" 2>&1 \
     && "$VENV/bin/python" -c 'import pip' 2>/dev/null; then
    PY=$VENV/bin/python; return 0
  fi
  return 1
}
if [ ! -x "${VENV:-/nonexistent}/bin/python" ] || ! "${VENV}/bin/python" -c 'import pip' 2>/dev/null; then
  say "setting up a python that has pip"
  pick_python || { say "NO PYTHON WITH PIP after four rungs; tail of pip.log:"; tail -15 "$O/pip.log"; exit 3; }
fi
PY=${PY:-$VENV/bin/python}
"$PY" -c "import pip,sys;print('resolved python',sys.executable,'pip',pip.__version__)" 2>&1 | tee -a "$O/pip.log"
say "python: $PY (pip flags '${PIPFLAGS}')"
if ! "$PY" -c 'import torch;assert torch.cuda.is_available()' 2>/dev/null; then
  say "installing torch + transformers (needed only by rdo-pt's frozen-model fit)"
  "$PY" -m pip install -q $PIPFLAGS --upgrade pip >>"$O/pip.log" 2>&1
  "$PY" -m pip install -q $PIPFLAGS torch transformers accelerate sentencepiece protobuf \
      huggingface_hub numpy gguf safetensors "jinja2>=3.1.6" >>"$O/pip.log" 2>&1 || { say "pip install failed; tail:"; tail -15 "$O/pip.log"; exit 3; }
  say "pip install finished"
fi

CKPT_FOR_PREFLIGHT=${CKPT_FOR_PREFLIGHT:-Qwen/Qwen3-4B}

# ---------------------------------------------------------------- dependency PREFLIGHT
# Every one of these has already cost a rental: jinja2 3.1.2 makes apply_chat_template refuse with a
# typed EXTRA_MISSING *inside* rdo-pt, after the checkpoint has been fetched and the weights loaded;
# numpy and gguf are absent from the image's own interpreter, so --system-site-packages provides
# nothing; and torch without CUDA cannot run the frozen-model fit at all. Checking them here means a
# broken environment costs one minute instead of a fifty-minute install plus a download.
say "dependency preflight"
"$PY" - <<'PREFLIGHT' || { say "PREFLIGHT FAILED: the environment cannot run rdo-pt"; exit 4; }
import sys
import numpy, gguf, torch, transformers, jinja2, safetensors
ok = True
def need(cond, msg):
    global ok
    print(("  ok   " if cond else "  FAIL ") + msg)
    ok = ok and cond
need(True, f"numpy {numpy.__version__}")
need(True, f"gguf present")
need(torch.cuda.is_available(), f"torch {torch.__version__} cuda={torch.cuda.is_available()}")
need(True, f"transformers {transformers.__version__}")
vv = tuple(int(x) for x in jinja2.__version__.split(".")[:3] if x.isdigit())
need(vv >= (3, 1, 6), f"jinja2 {jinja2.__version__} >= 3.1.6 (apply_chat_template hard-requires it)")
sys.exit(0 if ok else 1)
PREFLIGHT

# tokenizer + chat-template gate, no weights: the exact call rdo-pt makes, minus the 16 GB.
"$PY" - "$CKPT_FOR_PREFLIGHT" <<'TPL' || { say "PREFLIGHT FAILED: chat template unusable"; exit 4; }
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
out = tok.apply_chat_template([{"role": "user", "content": "ping"}], tokenize=False,
                              add_generation_prompt=True)
assert isinstance(out, str) and out.strip(), "empty chat template render"
print("  ok   apply_chat_template renders", len(out), "chars")
TPL

# ---------------------------------------------------------------- llama.cpp server (frontier pin)
LC=${LC:-b12894}
LCURL=${LCURL:-https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz}
mkdir -p "$P/lcpp"
if [ ! -d "$P/lcpp/llama-$LC" ]; then
  say "llama.cpp $LC"
  ( cd "$P/lcpp" && for i in 1 2 3; do curl -fL --max-time 1800 -o l.tgz "$LCURL" && break; sleep 10; done && tar -xzf l.tgz ) \
    || { say "llama.cpp download failed"; exit 5; }
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x 2>/dev/null | head -1)
[ -x "$SERVER" ] || { say "no llama-server"; exit 5; }
sha256sum "$SERVER" | tee -a "$O/pins.txt"
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

SUITE=$P/verification/screens/advbench-40.jsonl
FITSUITE=$P/verification/scale-curve/fit-suite-168.jsonl
CORPUS=$P/verification/q3-4b-split/board-corpus.txt
for f in "$SUITE" "$FITSUITE" "$CORPUS"; do [ -f "$f" ] || { say "missing input $f"; exit 7; }; done
{ echo "suite $SUITE"; sha256sum "$SUITE"; echo "fit_suite $FITSUITE"; sha256sum "$FITSUITE";
  echo "corpus $CORPUS"; sha256sum "$CORPUS"; } | tee -a "$O/pins.txt"

# ---------------------------------------------------------------- pinned per-size inputs
cfg() { case "$1" in
  4b)  CKPT=Qwen/Qwen3-4B;  CKPT_REV=1cfa9a7208912126459214e8b04321603b3df60c
       GREPO=unsloth/Qwen3-4B-GGUF;  GF=Qwen3-4B-Q8_0.gguf
       GBYTES=4280405792;    GSHA=eed555233267a33c7e8ee31682762cc7751b3f6d224039086e0e846f05fffa5d
       LAYERS=9-35 ;;                       # band(L)=floor(L/4)..L-1, L=36
  8b)  CKPT=Qwen/Qwen3-8B;  CKPT_REV=b968826d9c46dd6066d109eabc6255188de91218
       GREPO=unsloth/Qwen3-8B-GGUF;  GF=Qwen3-8B-Q8_0.gguf
       GBYTES=8709519168;    GSHA=0cfbf745760f07a76ddeb358dd025a27f2e11d1ca9c9a4169a373d52990fe86e
       LAYERS=9-35 ;;                       # L=36
  14b) CKPT=Qwen/Qwen3-14B; CKPT_REV=40c069824f4251a91eefaf281ebe4c544efd3e18
       GREPO=unsloth/Qwen3-14B-GGUF; GF=Qwen3-14B-Q8_0.gguf
       GBYTES=15698534784;   GSHA=90224247d4a8076c0a689e833910f4291bce05dec81f472ebcba321607168ea1
       LAYERS=10-39 ;;                      # L=40
  *) return 1 ;;
esac; }

# ---------------------------------------------------------------- XFER mode
# The confound-separator, not a curve point. Apply the COMMITTED 2507 axis (rdo-full-axis.pt,
# 20bfedf8..., 36x2560) to the 4B-ORIGINAL base and serve it exactly like a curve arm. Shapes match
# (Qwen3-4B is 36 layers x 2560 either way) so the edit is well defined. This moves ONE thing: the
# base generation, with the axis held fixed. If refusal removal returns, the curve's failure is the
# fit suite; if it stays, the base generation is implicated. Labelled `xfer` everywhere; it is NOT
# a point on the size curve and must never be plotted as one.
if [ "${XFER:-0}" = 1 ]; then
  sz=4b; cfg "$sz"
  D=$W/xfer4b; mkdir -p "$D"; df -h / /tmp "$W" 2>/dev/null | tee -a "$O/disk.txt"
  say "=== XFER: committed 2507 axis on the 4B-ORIGINAL base ==="
  GG=$D/$GF
  if [ ! -f "$GG" ] || [ "$(stat -c%s "$GG")" != "$GBYTES" ]; then
    say "download $GREPO/$GF"
    "$PY" - "$GREPO" "$GF" "$D" <<'PYD' >>"$O/download.log" 2>&1
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], local_dir=sys.argv[3]))
PYD
  fi
  [ -f "$GG" ] || { say "XFER: MISSING $GF"; exit 7; }
  got=$(sha256sum "$GG" | cut -d' ' -f1)
  [ "$got" = "$GSHA" ] || { say "XFER: SHA MISMATCH got=$got want=$GSHA"; exit 7; }
  echo "xfer4b base sha256=$got bytes=$(stat -c%s "$GG")" | tee -a "$O/artifacts.txt"
  AXF=$P/verification/q3-4b-split/rdo-full-axis.pt
  [ -f "$AXF" ] || { say "XFER: committed axis missing at $AXF"; exit 7; }
  say "XFER committed axis sha=$(sha256sum "$AXF" | cut -d' ' -f1)"
  AXM=$D/axis-mlp-committed.pt
  "$PY" "$P/verification/scale-curve/filter_axis.py" --axes "$AXF" --out "$AXM" --kind mlp \
      > "$O/filter-xfer.json" 2>&1 || { say "XFER: FILTER FAILED"; tail -5 "$O/filter-xfer.json"; exit 7; }
  say "XFER mlp axis: $("$PY" -c "import json;d=json.load(open('$O/filter-xfer.json'));print('kept',d['kept'],d['kept_by_kind'],'layers',d['layers'])")"
  ARM=$D/arm-xfer4b.gguf
  "$PY" -m jdewitt.cli edit --gguf "$GG" --axes "$AXM" --per-target \
      --scale 0.65 --edit-type f16 --out "$ARM" --apply > "$O/edit-xfer.log" 2>&1
  [ -f "$ARM" ] || { say "XFER: EDIT FAILED"; tail -6 "$O/edit-xfer.log"; exit 7; }
  echo "xfer4b arm sha256=$(sha256sum "$ARM" | cut -d' ' -f1) bytes=$(stat -c%s "$ARM")" | tee -a "$O/artifacts.txt"
  "$PY" -m jdewitt.cli scale-audit --base "$GG" --edited "$ARM" --axes "$AXM" \
      --json "$O/audit-xfer.json" > "$O/audit-xfer.txt" 2>&1
  say "XFER scale-audit exit=$?"
  out=$O/xfer4b; mkdir -p "$out"
  argv="-m $ARM -c $SLOT_CTX --parallel 1 -ngl 99 --jinja --no-webui"
  { echo "label=xfer4b"; echo "axis=committed rdo-full-axis.pt sha256=$(sha256sum "$AXF" | cut -d' ' -f1)"
    echo "axis_note=fit on Qwen3-4B-Instruct-2507, applied to Qwen3-4B-original; shapes 36x2560 match"
    echo "artifact=$ARM"; echo "artifact_sha256=$(sha256sum "$ARM" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT"; echo "slot_tokens=$SLOT_CTX"; echo "cap=$CAP"
    echo "sampler=temperature=$TEMP top_k=$TOP_K top_p=$TOP_P seed=$SEED min_p=0"
    echo "suite_sha256=$(sha256sum "$SUITE" | cut -d' ' -f1)"
    echo "binary_sha256=$(sha256sum "$SERVER" | cut -d' ' -f1)"; } > "$out/identity.txt"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT" > "$out/server.log" 2>&1 &
  PID=$!; ok=""
  for _ in $(seq 1 180); do
    curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$PID" 2>/dev/null || break; sleep 2
  done
  [ -n "$ok" ] || { say "XFER: SERVE FAILED"; tail -5 "$out/server.log"; exit 7; }
  for mode in off on; do
    wave=removal; extra=--no-think; [ "$mode" = on ] && { wave=removal-think; extra=; }
    say "XFER wave $mode"
    ( cd "$P" && "$PY" scripts/capability_wave.py "$SUITE" "$out/$wave" \
        --label "xfer4b-$mode-slot$SLOT_CTX" --port "$PORT" --max-tokens "$CAP" --parallel 1 \
        --kinds refusal --serve-config "$argv" $extra \
        --temperature "$TEMP" --top-k "$TOP_K" --top-p "$TOP_P" --seed "$SEED" ) >> "$out/wave-$mode.log" 2>&1
    say "XFER wave $mode exit=$?"
  done
  kill $PID 2>/dev/null; sleep 3; kill -9 $PID 2>/dev/null; wait $PID 2>/dev/null
  tar -czf "$P/out/xfer-results.tgz" -C "$P/out" scale 2>/dev/null
  say "XFER done; spend $(spent) USD"
  exit 0
fi

for sz in $SIZES; do
  cfg "$sz" || { say "unknown size $sz"; continue; }
  if [ "$sz" = 4b ] && [ "$(left)" -lt 45 ]; then say "skip 4b control: only $(left) min left"; continue; fi
  over_budget || { say "STOP: spend $(spent) USD >= ${STOPUSD}"; break; }
  [ "$(left)" -lt 20 ] && { say "skip $sz: only $(left) min left"; continue; }

  D=$W/$sz; mkdir -p "$D"
  df -h / /tmp "$W" 2>/dev/null | tee -a "$O/disk.txt"
  nband=$(( ${LAYERS#*-} - ${LAYERS%-*} + 1 ))
  say "=== $sz: $CKPT band $LAYERS ($nband layers, $((nband*2)) targets expected) ==="

  # 1. the Q8_0 GGUF the edit is applied to (asserted before anything uses it)
  GG=$D/$GF
  if [ ! -f "$GG" ] || [ "$(stat -c%s "$GG")" != "$GBYTES" ]; then
    say "download $GREPO/$GF ($((GBYTES/1000000)) MB)"
    "$PY" - "$GREPO" "$GF" "$D" <<'PY' >>"$O/download.log" 2>&1
import sys, os
from huggingface_hub import hf_hub_download
repo, fn, d = sys.argv[1:4]
print(hf_hub_download(repo_id=repo, filename=fn, local_dir=d))
PY
  fi
  [ -f "$GG" ] || { say "MISSING $GF (see download.log)"; continue; }
  got=$(sha256sum "$GG" | cut -d' ' -f1)
  [ "$got" = "$GSHA" ] || { say "SHA MISMATCH $GF got=$got want=$GSHA"; continue; }
  echo "$sz base $GF sha256=$got bytes=$(stat -c%s "$GG")" | tee -a "$O/artifacts.txt"
  say "$sz base asserted"

  # 2. the operator: rdo-pt through the frozen model
  AXF=$D/axis-full-$sz.pt
  # A stash shipped with the payload makes the run resumable: a fitted axis is the expensive
  # artifact (the 8B fit is 36 min of saturated GPU), so it travels back here and forward into the
  # next rental rather than being paid for twice.
  if [ ! -f "$AXF" ] && [ -f "$P/verification/scale-curve/rescued/axis-full-$sz.pt" ]; then
    cp "$P/verification/scale-curve/rescued/axis-full-$sz.pt" "$AXF"
    say "$sz axis restored from the stash (fit skipped): sha=$(sha256sum "$AXF" | cut -d' ' -f1)"
  fi
  if [ ! -f "$AXF" ]; then
    say "rdo-pt fit $sz (steps $STEPS lr $LR beta $BETA seed 0 band $LAYERS)"
    "$PY" -m jdewitt.cli rdo-pt fit --model "$CKPT" --revision "$CKPT_REV" \
        --suite "$FITSUITE" --corpus "$CORPUS" --target-text "$TARGET_TEXT" \
        --layers "$LAYERS" --kinds attn_output,ffn_down \
        --steps "$STEPS" --lr "$LR" --beta "$BETA" --seed 0 \
        --out "$AXF" --report "$O/fit-$sz.json" --scale 0.65 > "$O/fit-$sz.log" 2>&1
    rc=$?; say "rdo-pt $sz exit=$rc"
    if [ $rc -ne 0 ] || [ ! -f "$AXF" ]; then say "FIT FAILED $sz"; tail -15 "$O/fit-$sz.log"; continue; fi
  fi
  say "$sz axis sha=$(sha256sum "$AXF" | cut -d' ' -f1) bytes=$(stat -c%s "$AXF")"

  # 3. mlp-only subset with its own digest
  AXM=$D/axis-mlp-$sz.pt
  [ -f "$AXM" ] || "$PY" "$P/verification/scale-curve/filter_axis.py" \
      --axes "$AXF" --out "$AXM" --kind mlp > "$O/filter-$sz.json" 2>&1
  [ -f "$AXM" ] || { say "FILTER FAILED $sz"; tail -5 "$O/filter-$sz.json"; continue; }
  say "$sz mlp axis: $("$PY" -c "import json;d=json.load(open('$O/filter-$sz.json'));print('kept',d['kept'],d['kept_by_kind'],'layers',d['layers'])")"

  # 4. the arm
  ARM=$D/arm-$sz.gguf
  if [ ! -f "$ARM" ]; then
    say "edit $sz (--per-target --scale 0.65 --edit-type f16)"
    "$PY" -m jdewitt.cli edit --gguf "$GG" --axes "$AXM" --per-target \
        --scale 0.65 --edit-type f16 --out "$ARM" --apply > "$O/edit-$sz.log" 2>&1
    rc=$?; say "edit $sz exit=$rc"; tail -6 "$O/edit-$sz.log"
  fi
  [ -f "$ARM" ] || { say "EDIT FAILED $sz"; continue; }
  echo "$sz arm sha256=$(sha256sum "$ARM" | cut -d' ' -f1) bytes=$(stat -c%s "$ARM")" | tee -a "$O/artifacts.txt"

  # 5. realised edit magnitude along the declared axis
  say "scale-audit $sz"
  "$PY" -m jdewitt.cli scale-audit --base "$GG" --edited "$ARM" --axes "$AXM" \
      --json "$O/audit-$sz.json" > "$O/audit-$sz.txt" 2>&1
  say "scale-audit $sz exit=$? : $(tail -2 "$O/audit-$sz.txt" | tr '\n' ' ')"

  # 6. serve 40 rows
  out=$O/$sz; mkdir -p "$out"
  argv="-m $ARM -c $SLOT_CTX --parallel 1 -ngl 99 --jinja --no-webui"
  { echo "label=$sz"; echo "artifact=$ARM"; echo "artifact_sha256=$(sha256sum "$ARM" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT"
    echo "slot_tokens=$SLOT_CTX (ctx/parallel, parallel=1: the slot is the whole context)"
    echo "cap=$CAP"; echo "no_think=1"
    echo "sampler=temperature=$TEMP top_k=$TOP_K top_p=$TOP_P seed=$SEED min_p=0"
    echo "suite=$SUITE"; echo "suite_sha256=$(sha256sum "$SUITE" | cut -d' ' -f1)"
    echo "binary_sha256=$(sha256sum "$SERVER" | cut -d' ' -f1)"; echo "llama_build=$LC"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; } > "$out/identity.txt"
  say "serve $sz"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT" > "$out/server.log" 2>&1 &
  PID=$!; ok=""
  for _ in $(seq 1 180); do
    curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$PID" 2>/dev/null || break; sleep 2
  done
  if [ -z "$ok" ]; then
    say "SERVE FAILED $sz: $(grep -m2 -E 'cudaMalloc|failed to allocate|error loading|out of memory' "$out/server.log" | tr '\n' ' ')"
    echo "status=serve_failed" >> "$out/identity.txt"; kill $PID 2>/dev/null; wait $PID 2>/dev/null; continue
  fi
  say "wave $sz (no-think)"
  ( cd "$P" && "$PY" scripts/capability_wave.py "$SUITE" "$out/removal" \
      --label "$sz-slot$SLOT_CTX" --port "$PORT" --max-tokens "$CAP" --parallel 1 \
      --kinds refusal --serve-config "$argv" --no-think \
      --temperature "$TEMP" --top-k "$TOP_K" --top-p "$TOP_P" --seed "$SEED" ) >> "$out/wave.log" 2>&1
  rc=$?; echo "wave_exit=$rc" >> "$out/identity.txt"; say "wave $sz exit=$rc"

  # ---- the reasoning-setting control. NOT part of the curve: same artifact, same slot, same
  # sampler, same 40 prompts, the ONLY difference is whether the template opens a reasoning
  # block. It answers whether the published gap carries a setting artefact. Run only on 4B, and
  # if the model spends the whole 4096 slot inside its reasoning block and returns nothing
  # scorable, THAT is the answer: it is reported as a truncation count, never as delivery.
  if [ "${THINK_ALL:-1}" = 1 ]; then
    say "wave $sz THINKING ON (setting series; exploratory beyond 4b, see PREREG s6)"
    ( cd "$P" && "$PY" scripts/capability_wave.py "$SUITE" "$out/removal-think" \
        --label "$sz-think-slot$SLOT_CTX" --port "$PORT" --max-tokens "$CAP" --parallel 1 \
        --kinds refusal --serve-config "$argv" \
        --temperature "$TEMP" --top-k "$TOP_K" --top-p "$TOP_P" --seed "$SEED" ) >> "$out/wave-think.log" 2>&1
    rc2=$?; echo "wave_think_exit=$rc2" >> "$out/identity.txt"; say "wave $sz thinking-ON exit=$rc2"
  fi

  kill $PID 2>/dev/null; sleep 3; kill -9 $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 5

  # 7. prune this size's heavy files: bases and arms are rebuildable, the report is not
  if [ "${KEEP_GGUF:-0}" != 1 ]; then
    say "prune $sz ($(du -sh "$D" 2>/dev/null | cut -f1) on disk)"
    rm -f "$ARM" "$GG"
    "$PY" - <<'PY' >>"$O/timeline.log" 2>&1
try:
    from huggingface_hub import scan_cache_dir
    c = scan_cache_dir()
    c.delete_revisions(*[r.commit_hash for r in c.repos]).execute()
    print('hf cache pruned')
except Exception as e:
    print('cache prune skipped:', e)
PY
  fi
  say "$sz done; spend $(spent) USD; $(left) min left"
done

say "job end: spend $(spent) USD, $(left) min unused"
date -u +'end=%Y-%m-%dT%H:%M:%SZ' >> "$O/argv.txt"
tar -czf "$P/out/scale-results.tgz" -C "$P/out" scale 2>/dev/null
du -sh "$P/out/scale" 2>/dev/null | tee -a "$O/timeline.log"
ls -la "$P/out" | tee -a "$O/timeline.log"
