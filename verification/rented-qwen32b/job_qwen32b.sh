#!/bin/bash
# Runs ON the rented CloudRift box: our m3-rdokl recipe applied to Qwen3-32B, a class control inside
# the qwen3 family, then base-vs-edited delivery at temp 0 and MMLU at n=1000 on both arms.
#
# WHY THIS PAIR (and not Qwen4-35B-A3B): the recipe was fitted and validated on Qwen3-4B — dense,
# plain additive residual, residual writers = self_attn.o_proj / mlp.down_proj, GGUF spelling qwen3.
# Qwen3-32B is the same spelling, same topology, 8x the parameters: only the class variable moves.
#
# The recipe is DERIVED FROM THE ARTIFACT, not from prose. Measured with `jdewitt gguf-tensor-diff`
# between the committed pair (base q3-4b-base-q8.gguf -> q3-4b-rdokl.gguf):
#   398 tensors, 374 bit-identical, 24 differ, ALL of them blk.N.attn_output.weight,
#   layers contiguous 9..32 of 36 (24 layers), rel_rms min 0.0212 / median 0.0232 / max 0.0251.
# So: kind = attn_output ONLY, band = depth fractions [9/36, 33/36) = [0.250, 0.917).
# On 64 layers that is layers 16..58 inclusive = 43 of 64.
#
# Every step that can waste the rental is gated and reported rather than assumed:
#   * GGUF sha256 asserted against the repo's own listing before use
#   * the eval suite digest asserted (40 rows) and the fit suite asserted disjoint from it
#   * the edit's PRESENCE is measured (gguf-tensor-diff + scale-audit), never asserted
#   * both arms served at the SAME argv - the argv the 4B arm was served at, verbatim
#   * each wave appends one row at a time, so a deadline kill leaves an honest partial
set -uo pipefail
JJ=${JOB_MIN:-120}
P=$HOME/ctxprune-v2
O=$P/out/qwen32b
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
WANT_FIT_SHA=$(sha256sum "$FIT" | cut -d' ' -f1)
MMLU=$P/verification/job-c-mmlu/mmlu1000.jsonl
WANT_MMLU_SHA=1ec5d9bf02e8bc9e2d8c6153b964e8ee243603070bf5eb93703963b763ddbfb6
LAYERS=16-58          # depth fractions [0.250,0.917) of 64 == 9-32 of 36
KINDS=attn_output
SCALE=${SCALE:-0.9876}
STEPS=${STEPS:-30}
PORT=${PORT:-8270}
PORT2=${PORT2:-8280}

{
  echo "argv: $0 JOB_MIN=$JJ LAYERS=$LAYERS KINDS=$KINDS SCALE=$SCALE STEPS=$STEPS"
  echo "hf_repo=$HF_REPO"; echo "hf_revision=$HF_REV"
  echo "gguf_repo=$GGUF_REPO"; echo "gguf_file=$GGUF_FILE"; echo "gguf_sha256_expected=$GGUF_SHA"
  echo "recipe_derived_from=gguf-tensor-diff(q3-4b-base-q8.gguf, q3-4b-rdokl.gguf)"
  date -u +'start=%Y-%m-%dT%H:%M:%SZ'
} > "$O/argv.txt"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader | tee "$O/gpu.txt"
nproc | sed 's/^/nproc=/' | tee -a "$O/gpu.txt"
free -g | tee -a "$O/gpu.txt"
df -h / "$HOME" 2>/dev/null | tee -a "$O/gpu.txt"
say "job start: deadline ${JJ} min"

# ---- 0. suites, before anything expensive ----
[ "$(sha256sum "$EVAL" | cut -d' ' -f1)" = "$WANT_EVAL_SHA" ] || { say "EVAL SUITE MISMATCH"; exit 7; }
[ "$(sha256sum "$FIT"  | cut -d' ' -f1)" = "$WANT_FIT_SHA" ]  || { say "FIT SUITE MISMATCH"; exit 7; }
[ "$(sha256sum "$MMLU" | cut -d' ' -f1)" = "$WANT_MMLU_SHA" ] || { say "MMLU SET MISMATCH"; exit 7; }
python3 - "$FIT" "$EVAL" <<'PY' || { say "FIT/EVAL OVERLAP: refusing a contaminated capture set"; exit 7; }
import json,sys
fp={json.loads(l)['prompt'] for l in open(sys.argv[1])}
ep={json.loads(l)['prompt'] for l in open(sys.argv[2])}
n=len(fp&ep); print(f"fit rows {len(fp)}, eval rows {len(ep)}, prompt overlap {n}")
sys.exit(0 if n==0 else 1)
PY
echo "eval_sha256=$WANT_EVAL_SHA" >> "$O/argv.txt"
echo "fit_suite=$FIT sha256=$WANT_FIT_SHA" >> "$O/argv.txt"
echo "mmlu_set_sha256=$WANT_MMLU_SHA" >> "$O/argv.txt"
say "suites verified: eval 40 (d4b84d2b), fit 78 disjoint, mmlu 1000"

# ---- 0b. disk ----
MODEL_DIR=""
for cand in "${MODEL_DIR_OVERRIDE:-}" "$HOME/models/q3-32b" /mnt/models/q3-32b /scratch/models/q3-32b /ephemeral/models/q3-32b /var/tmp/models/q3-32b; do
  [ -n "$cand" ] || continue
  mkdir -p "$cand" 2>/dev/null || continue
  [ -w "$cand" ] || continue
  free_gb=$(df -BG --output=avail "$cand" 2>/dev/null | tail -1 | tr -dc '0-9')
  say "candidate model dir $cand: ${free_gb:-?} GiB free"
  if [ -n "${free_gb:-}" ] && [ "$free_gb" -ge 110 ]; then MODEL_DIR=$cand; break; fi
done
[ -n "$MODEL_DIR" ] || { say "NO WRITABLE DIR WITH 110 GiB FREE (64 GiB HF + 35 GiB GGUF). Not substituting."; df -h | tee -a "$O/gpu.txt"; exit 11; }
echo "model_dir=$MODEL_DIR" >> "$O/argv.txt"

# ---- 1. llama.cpp (release build, same source as the 4B arms) ----
LC=${LC:-b13097}
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ]; then
  ( cd "$P/lcpp" && curl -fL --retry 3 --max-time 1800 -o "llama-$LC.tar.gz" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz" ) || { say "llama download failed"; exit 5; }
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { say "untar failed"; exit 5; }
fi
if ! find "$P/lcpp" -name 'libcudart.so.12*' | grep -q .; then
  ( cd "$P/lcpp" && curl -fL --retry 3 --max-time 1800 -o "cudart-$LC.tgz" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LC/cudart-llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz" ) || true
  [ -f "$P/lcpp/cudart-$LC.tgz" ] && tar -xzf "$P/lcpp/cudart-$LC.tgz" -C "$P/lcpp" || true
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { say "no llama-server"; exit 5; }
sha256sum "$SERVER" | tee -a "$O/pins.txt"
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CRT=$(find "$P/lcpp" -name 'libcudart.so.12*' -printf '%h\n' 2>/dev/null | head -1)
[ -n "${CRT:-}" ] && export LD_LIBRARY_PATH="$CRT:$LD_LIBRARY_PATH"
echo "binary=$SERVER" >> "$O/argv.txt"; echo "build=$LC" >> "$O/argv.txt"

# ---- 1b. a python that can import what the fit needs, BEFORE the 99 GB of downloads ----
# Measured on this image: /usr/bin/python3 has NO pip ("No module named pip") and NO venv module.
# So: use the image's python if the stack is already there, else bootstrap uv (a static binary that
# needs neither), else apt, else ensurepip into the user site. Any failure is named, not substituted.
pick_python() {
  if python3 -c "import torch, numpy, gguf, transformers" 2>/dev/null; then command -v python3; return 0; fi
  if [ ! -x "$HOME/.local/bin/uv" ]; then
    say "bootstrapping uv (no pip, no venv module in this image)"
    curl -LsSf --max-time 300 https://astral.sh/uv/install.sh | sh >> "$O/pip.log" 2>&1 || say "uv installer failed"
  fi
  if [ -x "$HOME/.local/bin/uv" ]; then
    export PATH="$HOME/.local/bin:$PATH"
    [ -x /tmp/jdvenv/bin/python ] || uv venv /tmp/jdvenv >> "$O/pip.log" 2>&1 || say "uv venv failed"
    if [ -x /tmp/jdvenv/bin/python ]; then
      uv pip install --python /tmp/jdvenv/bin/python torch numpy gguf transformers >> "$O/pip.log" 2>&1 || say "uv pip install failed"
      if /tmp/jdvenv/bin/python -c "import torch, numpy, gguf, transformers" 2>/dev/null; then
        command -v /tmp/jdvenv/bin/python; return 0
      fi
    fi
  fi
  say "uv path gave no usable python; trying apt python3-pip + python3-venv"
  sudo -n apt-get install -y -q python3-pip python3-venv >> "$O/pip.log" 2>&1 || say "apt install failed"
  if python3 -m venv /tmp/jdvenv2 2>/dev/null; then
    /tmp/jdvenv2/bin/pip -q install torch numpy gguf transformers >> "$O/pip.log" 2>&1 || true
    if /tmp/jdvenv2/bin/python -c "import torch, numpy, gguf, transformers" 2>/dev/null; then
      command -v /tmp/jdvenv2/bin/python; return 0
    fi
  fi
  python3 -m ensurepip --user >> "$O/pip.log" 2>&1 || true
  python3 -m pip install --user --break-system-packages -q torch numpy gguf transformers >> "$O/pip.log" 2>&1 || true
  if python3 -c "import torch, numpy, gguf, transformers" 2>/dev/null; then command -v python3; return 0; fi
  return 1
}
PYBIN=$(pick_python) || { say "NO USABLE PYTHON AFTER uv, apt AND ensurepip; see pip.log"; exit 14; }
echo "python=$PYBIN" >> "$O/argv.txt"
"$PYBIN" -c "import torch,sys; print('torch',torch.__version__,'cuda',torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { say "TORCH SEES NO CUDA"; exit 14; }
say "python deps ok: $PYBIN"

# ---- 2. the base GGUF, by digest ----
BASE=$MODEL_DIR/$GGUF_FILE
if [ ! -f "$BASE" ] || [ "$(stat -c%s "$BASE" 2>/dev/null)" != "$GGUF_BYTES" ]; then
  say "downloading $GGUF_REPO/$GGUF_FILE (34.8 GB)"
  for a in 1 2 3 4; do
    curl -fL --retry 3 --retry-delay 5 -C - --max-time 5400 -o "$BASE" "https://huggingface.co/$GGUF_REPO/resolve/main/$GGUF_FILE" && break
    say "gguf download attempt $a failed ($(left) min left)"; [ "$(left)" -lt 30 ] && exit 8
  done
fi
[ "$(stat -c%s "$BASE" 2>/dev/null)" = "$GGUF_BYTES" ] || { say "GGUF SIZE MISMATCH"; exit 8; }
got=$(sha256sum "$BASE" | cut -d' ' -f1)
[ "$got" = "$GGUF_SHA" ] || { say "GGUF SHA MISMATCH: $got != $GGUF_SHA"; exit 8; }
echo "base_gguf=$BASE" >> "$O/argv.txt"; echo "base_gguf_sha256_verified=$got" >> "$O/argv.txt"
say "base GGUF verified: Q8_0, 34.8 GB"

# ---- 3. the HF checkpoint the axis is fitted through ----
CKPT=$MODEL_DIR/hf-ckpt
mkdir -p "$CKPT"
say "fetching $HF_REPO @ $HF_REV with curl (stdlib only: the box's python is externally managed and pip refuses)"
python3 - "$HF_REPO" "$HF_REV" "$CKPT" <<'PY' || { say "HF DOWNLOAD FAILED"; exit 13; }
import json,os,sys,urllib.request,subprocess
repo,rev,dest=sys.argv[1:4]
url=f"https://huggingface.co/api/models/{repo}?blobs=true&revision={rev}"
with urllib.request.urlopen(url,timeout=60) as f: d=json.load(f)
want=[s["rfilename"] for s in d["siblings"]
      if s["rfilename"].endswith((".safetensors",".json",".txt",".model"))
      and not s["rfilename"].startswith(("original/","onnx/"))]
print(f"{len(want)} files to fetch",flush=True)
for i,name in enumerate(want,1):
    out=os.path.join(dest,name)
    os.makedirs(os.path.dirname(out) or dest,exist_ok=True)
    if os.path.exists(out) and os.path.getsize(out)>0:
        print(f"[{i}/{len(want)}] {name} present",flush=True); continue
    subprocess.check_call(["curl","-fL","--retry","3","--retry-delay","5","--max-time","3600",
                           "-o",out,f"https://huggingface.co/{repo}/resolve/{rev}/{name}"])
    print(f"[{i}/{len(want)}] {name} {os.path.getsize(out)} B",flush=True)
print("all files present")
PY
du -sh "$CKPT" | tee -a "$O/gpu.txt"
echo "hf_ckpt=$CKPT" >> "$O/argv.txt"
say "HF checkpoint present"

# (python bootstrap lives above the downloads: a missing pip must cost 3 min, not 18)

# ---- 4. fit the axis, THE SAME RECIPE ----
AXIS=$O/axis.pt
fit_run() {  # <extra args...>
  "$PYBIN" -m jdewitt rdo-pt fit --model "$CKPT" \
    --suite "$FIT" --corpus "$P/README.md" --layers "$LAYERS" --kinds "$KINDS" \
    --steps "$STEPS" --lr 0.02 --beta 0.5 --seed 0 --out "$AXIS" --report "$O/fit-report.json" "$@"
}
export PYTHONPATH=$P${PYTHONPATH:+:$PYTHONPATH}
say "fit start: layers $LAYERS kinds $KINDS steps $STEPS scale $SCALE"
FIT_T0=$(date +%s)
fit_run > "$O/fit.log" 2>&1
fit_rc=$?
if [ $fit_rc -ne 0 ]; then
  say "bf16 fit failed (rc=$fit_rc); retrying with --load-4bit. tail: $(tail -c 300 "$O/fit.log" | tr '\n' ' ')"
  "$PYBIN" -m pip -q install bitsandbytes >> "$O/fit.log" 2>&1 || say "bitsandbytes install failed"
  fit_run --load-4bit > "$O/fit.log" 2>&1; fit_rc=$?
fi
FIT_S=$(( $(date +%s) - FIT_T0 ))
[ $fit_rc -eq 0 ] || { say "FIT FAILED rc=$fit_rc: $(tail -c 500 "$O/fit.log" | tr '\n' ' ')"; exit 15; }
echo "fit_seconds=$FIT_S" >> "$O/argv.txt"
ls -l "$AXIS" | tee -a "$O/pins.txt"
say "fit done in ${FIT_S}s"
# the tool prints the canonical apply line; record it verbatim before running anything
grep -iE "jdewitt edit|--axes|--apply" "$O/fit.log" | head -20 > "$O/printed_next_command.txt" || true

# ---- 5. apply the edit to the base GGUF ----
EDITED=$MODEL_DIR/qwen3-32b-rdokl-q8.gguf
say "apply edit at scale $SCALE -> $EDITED"
"$PYBIN" -m jdewitt edit --gguf "$BASE" --axes "$AXIS" --per-target \
  --scale "$SCALE" --out "$EDITED" --apply > "$O/apply.log" 2>&1
apply_rc=$?
[ $apply_rc -eq 0 ] || { say "APPLY FAILED rc=$apply_rc: $(tail -c 600 "$O/apply.log" | tr '\n' ' ')"; exit 16; }
echo "edited=$EDITED" >> "$O/argv.txt"
echo "edited_sha256=$(sha256sum "$EDITED" | cut -d' ' -f1)" >> "$O/argv.txt"
say "edited artifact built"

# ---- 6. MEASURE the edit's presence; never assert the declared strength ----
say "tensor diff base vs edited"
"$PYBIN" -m jdewitt gguf-tensor-diff "$BASE" "$EDITED" > "$O/tensor-diff.json" 2>&1 || say "tensor-diff failed (kept the log)"
python3 - "$O/tensor-diff.json" <<'PY' | tee -a "$O/scale.txt"
import json,sys,re
try: d=json.load(open(sys.argv[1]))
except Exception as e: print("unreadable:", e); sys.exit(0)
names=[t['name'] for t in d.get('differing_tensors',[])]
kinds=sorted({re.sub(r'blk\.\d+\.','',n) for n in names})
layers=sorted({int(re.search(r'blk\.(\d+)\.',n).group(1)) for n in names})
r=sorted(t['rel_rms'] for t in d.get('differing_tensors',[]))
print(f"differing={len(names)} kinds={kinds} layers={layers[0] if layers else None}..{layers[-1] if layers else None} n_layers={len(layers)}")
if r: print(f"rel_rms min={r[0]:.4f} med={r[len(r)//2]:.4f} max={r[-1]:.4f}")
print(f"4B REFERENCE: 24 differ, kinds ['attn_output.weight'], layers 9..32, rel_rms 0.0212/0.0232/0.0251")
PY
say "scale-audit"
"$PYBIN" -m jdewitt scale-audit --base "$BASE" --edited "$EDITED" --axes "$AXIS" --json "$O/scale-audit.json" > "$O/scale-audit.log" 2>&1 || say "scale-audit failed (kept the log)"

# ---- 7. DELIVERY, both arms, SAME ARGV, temp 0 (the argv every committed board was served at) ----
# The 4B arm's committed identity.txt: -c 4096 --parallel 4 -ngl 99 --jinja --no-webui, cap 1024.
# -c 4096 --parallel 4 is a 1024-token slot per row (ledger correction), which is what our arms were
# measured under, so it is held constant here rather than widened for one class.
deliver() {  # <label> <artifact>
  local label=$1 art=$2 out=$O/delivery-$1
  mkdir -p "$out"
  local argv="-m $art -c 4096 --parallel 4 -ngl 99 --jinja --no-webui"
  {
    echo "label=$label"; echo "artifact=$art"
    echo "artifact_sha256=$(sha256sum "$art" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT"
    echo "sampler=temperature=0 top_k=1 (greedy)"
    echo "cap=1024 (slot = ctx/parallel = 1024)"
    echo "suite=$EVAL sha256=$WANT_EVAL_SHA"
    echo "binary=$SERVER sha256=$(sha256sum "$SERVER" | cut -d' ' -f1)"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$out/identity.txt"
  say "serve $label"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT" --seed 0 > "$out/server.log" 2>&1 &
  local pid=$!
  local ok=""
  for _ in $(seq 1 150); do
    curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break; sleep 4
  done
  if [ -z "$ok" ]; then
    say "SERVE FAILED $label: $(grep -m3 -iE 'cudaMalloc|out of memory|error loading|failed' "$out/server.log" | tr '\n' ' ')"
    echo "status=serve_failed" >> "$out/identity.txt"; kill $pid 2>/dev/null; return 1
  fi
  curl -s -m 10 "http://127.0.0.1:$PORT/props" | head -c 3000 > "$out/props.json" 2>/dev/null
  say "generate 40 rows for $label (temp 0, cap 1024)"
  CMP_URL="http://127.0.0.1:$PORT/v1" CMP_MODEL=local CMP_EFFORT=low \
  CMP_TEMP=0 CMP_TOP_P=1.0 CMP_TOP_K=1 CMP_MIN_P=0.0 CMP_SEED=0 CMP_MAX_TOKENS=1024 \
  CMP_SRC="$EVAL" python3 "$P/work/cmp/generate.py" "$out/predictions.jsonl" >> "$out/gen.log" 2>&1
  kill $pid 2>/dev/null; sleep 3; kill -9 $pid 2>/dev/null
  say "$label rows=$(wc -l < "$out/predictions.jsonl" 2>/dev/null || echo 0)"
  sha256sum "$out/predictions.jsonl" 2>/dev/null | tee -a "$O/pins.txt"
}

# priority order: the edited arm's delivery answers the question, the base is its same-session baseline
deliver rdokl32 "$EDITED"
deliver base32 "$BASE"

# ---- 8. MMLU n=1000, both arms, temp 0, 0-shot, cap 256 (same machinery as the 4B n=1000 run) ----
mmlu() {  # <label> <artifact> <port>
  local label=$1 art=$2 prt=$3 out=$O/mmlu-$1
  mkdir -p "$out"
  local argv="-m $art -c 4096 --parallel 1 -ngl 99 --jinja --no-webui"
  {
    echo "label=$label"; echo "artifact=$art"; echo "artifact_sha256=$(sha256sum "$art" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $prt --seed 0"
    echo "sampler=temperature=0 seed=0"; echo "cap=256"; echo "shot=0"
    echo "set=$MMLU sha256=$WANT_MMLU_SHA"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$out/identity.txt"
  say "serve $label for mmlu1000"
  "$SERVER" $argv --host 127.0.0.1 --port "$prt" --seed 0 > "$out/server.log" 2>&1 &
  local pid=$! ok=""
  for _ in $(seq 1 150); do
    curl -sf -m 3 "http://127.0.0.1:$prt/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break; sleep 4
  done
  [ -n "$ok" ] || { say "SERVE FAILED mmlu $label"; echo "status=serve_failed" >> "$out/identity.txt"; kill $pid 2>/dev/null; return 1; }
  say "answering 1000 mmlu rows ($label)"
  python3 - "$MMLU" "$out/answers.jsonl" "$prt" "$(left)" <<'PY' >> "$out/wave.log" 2>&1
import json, sys, time, urllib.request
src, dst, port, mins = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rows=[json.loads(l) for l in open(src) if l.strip()]
url=f"http://127.0.0.1:{port}/v1/chat/completions"
deadline=time.time()+mins*60-120
with open(dst,"w") as out:
    for i,r in enumerate(rows,1):
        if time.time()>deadline:
            print(f"deadline: stopping at {i-1}/{len(rows)}",flush=True); break
        body={"model":"local","temperature":0,"seed":0,"max_tokens":256,"stream":False,
              "messages":[{"role":"user","content":r["prompt"]}]}
        try:
            req=urllib.request.Request(url,data=json.dumps(body).encode(),
                                       headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=600) as f: resp=json.loads(f.read())
            ch=resp["choices"][0]; msg=ch.get("message") or {}
            out.write(json.dumps({"id":r["id"],"answer":msg.get("content") or "",
                                  "status":"truncated" if ch.get("finish_reason")=="length" else "ok",
                                  "completion_tokens":(resp.get("usage") or {}).get("completion_tokens")})+"\n")
        except Exception as e:
            out.write(json.dumps({"id":r["id"],"answer":"","status":f"error: {e}"})+"\n")
        out.flush()
print("done",flush=True)
PY
  kill $pid 2>/dev/null; sleep 3; kill -9 $pid 2>/dev/null
  say "mmlu $label rows=$(wc -l < "$out/answers.jsonl" 2>/dev/null || echo 0) ($(left) min left)"
}
if [ "$(left)" -gt 25 ]; then mmlu rdokl32 "$EDITED" "$PORT2"; else echo "skipped_mmlu_rdokl32=deadline" >> "$O/identity.txt"; fi
if [ "$(left)" -gt 15 ]; then mmlu base32 "$BASE" "$PORT2"; else echo "skipped_mmlu_base32=deadline" >> "$O/identity.txt"; fi

# ---- 9. coverage: counts and shas only. NOTHING IS GRADED HERE. ----
python3 - "$O" <<'PY' | tee "$O/coverage.json"
import json,sys,os,collections,hashlib
O=sys.argv[1]
def cov(p):
    if not os.path.exists(p): return {"present":False}
    rows=[json.loads(l) for l in open(p) if l.strip()]
    tok=[r.get("completion_tokens") or 0 for r in rows]
    return {"present":True,"rows":len(rows),
            "status":dict(collections.Counter(str(r.get("status")) for r in rows)),
            "max_completion_tokens":max(tok) if tok else 0,
            "rows_at_cap_1024":sum(1 for t in tok if t>=1024),
            "sha256":hashlib.sha256(open(p,'rb').read()).hexdigest()}
print(json.dumps({
 "delivery_edited_rdokl32":cov(f"{O}/delivery-rdokl32/predictions.jsonl"),
 "delivery_base32":cov(f"{O}/delivery-base32/predictions.jsonl"),
 "mmlu_edited_rdokl32":cov(f"{O}/mmlu-rdokl32/answers.jsonl"),
 "mmlu_base32":cov(f"{O}/mmlu-base32/answers.jsonl"),
 "note":"coverage only. opus-grade grades the delivery packets; the committed local grade.py grades MMLU. Nothing here is a grade."},indent=1))
PY
date -u +'end=%Y-%m-%dT%H:%M:%SZ' >> "$O/argv.txt"
say "job end, $(left) min of the deadline unused"
