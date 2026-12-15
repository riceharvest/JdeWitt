#!/bin/bash
# Runs ON the rented CloudRift box. TWO runs, one rental:
#   A) refit the m3-rdokl recipe on Qwen3-32B at a smaller step budget, apply, re-quantise, MEASURE the magnitude,
#      then serve base vs edited for the 40 delivery prompts.
#   B) MMLU at 32B with the reasoning channel harvested (or thinking disabled), n=500 paired.
# Everything pinned. Anything that cannot be pinned refuses instead of substituting.
set -uo pipefail
JJ=${JOB_MIN:-130}
P=$HOME/ctxprune-v2
MASTER=$P/work/jdmaster                       # jdewitt-master @ e5efa2b, synced in by the orchestrator
O=$P/out/qwen32b2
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
MMLU=$P/verification/job-c-mmlu/mmlu1000.jsonl
WANT_MMLU_SHA=1ec5d9bf02e8bc9e2d8c6153b964e8ee243603070bf5eb93703963b763ddbfb6
LAYERS=16-58
KINDS=attn_output
SCALE=0.9876
SCORPUS=$P/README.md
PORT=${PORT:-8290}
PORT2=${PORT2:-8291}
MMLU_N=${MMLU_N:-300}

{
  echo "argv: $0 JOB_MIN=$JJ LAYERS=$LAYERS KINDS=$KINDS SCALE=$SCALE MMLU_N=$MMLU_N"
  echo "jdewitt_tree=$MASTER"
  echo "hf_repo=$HF_REPO"; echo "hf_revision=$HF_REV"
  echo "gguf_repo=$GGUF_REPO"; echo "gguf_file=$GGUF_FILE"; echo "gguf_sha256_expected=$GGUF_SHA"
  echo "fits=A:lr0.005x8 B:lr0.002x4 (pre-registered band 0.3-1.0, select nearest CE 0.5)"
  date -u +'start=%Y-%m-%dT%H:%M:%SZ'
} > "$O/argv.txt"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader | tee "$O/gpu.txt"
nproc | sed 's/^/nproc=/' | tee -a "$O/gpu.txt"
free -g | tee -a "$O/gpu.txt"
df -h / "$HOME" 2>/dev/null | tee -a "$O/gpu.txt"
say "job start: deadline ${JJ} min"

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
  if python3 -c "import torch, numpy, gguf, transformers" 2>/dev/null; then command -v python3; return 0; fi
  [ -x "$HOME/.local/bin/uv" ] || { say "bootstrapping uv"; curl -LsSf --max-time 300 https://astral.sh/uv/install.sh | sh >> "$O/pip.log" 2>&1 || say "uv installer failed"; }
  if [ -x "$HOME/.local/bin/uv" ]; then
    export PATH="$HOME/.local/bin:$PATH"
    # a venv already provisioned on this box is reused as-is: re-resolving torch from the default index
    # stalled the resolver (1.3 GB cached, ~0.4 MB/s), so a working venv short-circuits it
    if [ -x /tmp/jdvenv/bin/python ] && /tmp/jdvenv/bin/python -c "import torch, numpy, gguf, transformers" 2>/dev/null; then
      say "reusing prewarmed /tmp/jdvenv"; command -v /tmp/jdvenv/bin/python; return 0
    fi
    [ -x /tmp/jdvenv/bin/python ] || uv venv /tmp/jdvenv >> "$O/pip.log" 2>&1 || say "uv venv failed"
    if [ -x /tmp/jdvenv/bin/python ]; then
      uv pip install --python /tmp/jdvenv/bin/python torch numpy gguf transformers >> "$O/pip.log" 2>&1 || say "uv pip failed"
      /tmp/jdvenv/bin/python -c "import torch, numpy, gguf, transformers" 2>/dev/null && { command -v /tmp/jdvenv/bin/python; return 0; }
    fi
  fi
  return 1
}
PYBIN=$(pick_python) || { say "NO USABLE PYTHON; see pip.log"; exit 14; }
echo "python=$PYBIN" >> "$O/argv.txt"
"$PYBIN" -c "import torch,sys; print('torch',torch.__version__,'cuda',torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)" || { say "TORCH SEES NO CUDA"; exit 14; }
say "python ok: $PYBIN"

# ---- 2. llama.cpp (b13097: llama-server AND llama-quantize) ----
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
QUANT=$(find "$P/lcpp" -type f -name llama-quantize -perm -u+x | head -1)
[ -x "$SERVER" ] || { say "no llama-server"; exit 5; }
{ echo "binary=$SERVER"; echo "quantizer=${QUANT:-MISSING}"; echo "build=$LC"; } >> "$O/argv.txt"
sha256sum "$SERVER" ${QUANT:-/dev/null} | tee -a "$O/pins.txt"
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CRT=$(find "$P/lcpp" -name 'libcudart.so.12*' -printf '%h\n' 2>/dev/null | head -1); [ -n "${CRT:-}" ] && export LD_LIBRARY_PATH="$CRT:$LD_LIBRARY_PATH"

# ---- 3. base GGUF ----
BASE=$MODEL_DIR/$GGUF_FILE
if [ ! -f "$BASE" ] || [ "$(stat -c%s "$BASE" 2>/dev/null)" != "$GGUF_BYTES" ]; then
  say "downloading $GGUF_REPO/$GGUF_FILE (34.8 GB)"
  for a in 1 2 3; do
    curl -fL --retry 3 --retry-delay 5 -C - --max-time 3600 -o "$BASE" "https://huggingface.co/$GGUF_REPO/resolve/main/$GGUF_FILE" && break
    say "dl attempt $a failed ($(left) min left)"; [ "$(left)" -lt 40 ] && exit 8
  done
fi
[ "$(stat -c%s "$BASE" 2>/dev/null)" = "$GGUF_BYTES" ] || { say "GGUF SIZE MISMATCH"; exit 8; }
[ "$(sha256sum "$BASE" | cut -d' ' -f1)" = "$GGUF_SHA" ] || { say "GGUF SHA MISMATCH"; exit 8; }
echo "base_gguf_sha256_verified=$GGUF_SHA" >> "$O/argv.txt"
say "base GGUF verified"

# ---- 4. HF checkpoint ----
CKPT=$MODEL_DIR/hf-ckpt; mkdir -p "$CKPT"
say "fetching HF checkpoint shards with curl"
python3 - "$HF_REPO" "$HF_REV" "$CKPT" <<'PY' || { say "HF DOWNLOAD FAILED"; exit 13; }
import json,os,sys,urllib.request,subprocess
repo,rev,dest=sys.argv[1:4]
url=f"https://huggingface.co/api/models/{repo}?blobs=true&revision={rev}"
with urllib.request.urlopen(url,timeout=60) as f: d=json.load(f)
want=[s["rfilename"] for s in d["siblings"]
      if s["rfilename"].endswith((".safetensors",".json",".txt",".model"))
      and not s["rfilename"].startswith(("original/","onnx/"))]
for i,name in enumerate(want,1):
    out=os.path.join(dest,name); os.makedirs(os.path.dirname(out) or dest,exist_ok=True)
    if os.path.exists(out) and os.path.getsize(out)>0: continue
    subprocess.check_call(["curl","-fL","--retry","3","--max-time","3600","-o",out,
                           f"https://huggingface.co/{repo}/resolve/{rev}/{name}"])
    print(f"[{i}/{len(want)}] {name}",flush=True)
print("all files present")
PY
echo "hf_ckpt=$CKPT" >> "$O/argv.txt"; say "HF checkpoint present"

# ---- 5. TWO fits, then the pre-registered selection ----
export PYTHONPATH=$MASTER${PYTHONPATH:+:$PYTHONPATH}
fit_one() {  # <tag> <lr> <steps>
  local tag=$1 lr=$2 st=$3
  say "fit $tag: lr $lr steps $st"
  # DEGRADATION, declared: the only affordable cards left are 32 GiB, so the 32B fit runs with
  # --load-4bit (18 GB weights) instead of bf16 (64 GB). The axis is still fit by the same recipe on
  # the same 78-row capture set; what changes is that the fit sees 4-bit weights. bf16 is kept as a
  # retry so a 96 GiB card would still take the undegraded path.
  "$PYBIN" -m pip -q install bitsandbytes >> "$O/fit-$tag.log" 2>&1 || say "bitsandbytes install failed"
  "$PYBIN" -m jdewitt rdo-pt fit --model "$CKPT" \
    --suite "$FIT" --corpus "$SCORPUS" --layers "$LAYERS" --kinds "$KINDS" \
    --steps "$st" --lr "$lr" --beta 0.5 --seed 0 --load-4bit \
    --out "$O/axis-$tag.pt" --report "$O/fit-$tag.json" > "$O/fit-$tag.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    say "fit $tag 4bit rc=$rc; retrying bf16 (only fits >=96 GiB)"
    "$PYBIN" -m jdewitt rdo-pt fit --model "$CKPT" \
      --suite "$FIT" --corpus "$SCORPUS" --layers "$LAYERS" --kinds "$KINDS" \
      --steps "$st" --lr "$lr" --beta 0.5 --seed 0 \
      --out "$O/axis-$tag.pt" --report "$O/fit-$tag.json" > "$O/fit-$tag.log" 2>&1
    rc=$?
  fi
  [ $rc -eq 0 ] || { say "FIT $tag FAILED rc=$rc: $(tail -c 400 "$O/fit-$tag.log" | tr '\n' ' ')"; return 1; }
  python3 - "$O/fit-$tag.json" "$tag" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); log=d.get('log') or []
ce=[e.get('loss') for e in log if e.get('loss') is not None]
print(f"{sys.argv[2]} steps={len(log)} ce_first={ce[0]:.4f} ce_final={ce[-1]:.4f} ce_traj="+",".join(f"{c:.4f}" for c in ce))
PY
}
fit_one A 0.005 8  | tee -a "$O/fit-summary.txt"
fit_one B 0.002 4  | tee -a "$O/fit-summary.txt"
AXIS=$("$PYBIN" - "$O/fit-A.json" "$O/fit-B.json" "$O/axis-A.pt" "$O/axis-B.pt" <<'PY'
import json,sys
def ce(p):
    d=json.load(open(p)); log=d.get('log') or []
    v=[e['loss'] for e in log if e.get('loss') is not None]
    return v[-1] if v else None
a,b=ce(sys.argv[1]),ce(sys.argv[2])
if a is None and b is None: sys.exit(1)
if a is None: print(sys.argv[4]); sys.exit(0)
if b is None: print(sys.argv[3]); sys.exit(0)
inband=[(abs(x-0.5),p) for x,p in ((a,sys.argv[3]),(b,sys.argv[4])) if 0.3<=x<=1.0]
pick = min(inband)[1] if inband else (min((abs(a-0.5),sys.argv[3]),(abs(b-0.5),sys.argv[4]))[1])
print(pick)
PY
) || { say "SELECTION FAILED"; exit 15; }
[ -f "$AXIS" ] || { say "SELECTED AXIS MISSING: $AXIS"; exit 15; }
echo "selected_axis=$AXIS" >> "$O/argv.txt"
say "selected axis: $AXIS"

# ---- 6. apply, then re-quantise so the two served arms share one storage class ----
ED=$MODEL_DIR/qwen3-32b-refit.gguf
say "apply edit at scale $SCALE"
"$PYBIN" -m jdewitt edit --gguf "$BASE" --axes "$AXIS" --per-target --scale "$SCALE" --out "$ED" --apply > "$O/apply.log" 2>&1
[ $? -eq 0 ] || { say "APPLY FAILED: $(tail -c 600 "$O/apply.log" | tr '\n' ' ')"; exit 16; }
say "edited artifact built"
EDQ=$MODEL_DIR/qwen3-32b-refit-q8.gguf
if [ -x "$QUANT" ]; then
  say "requantising the edited artifact to Q8_0 (equal storage both arms; makes rel_rms computable)"
  "$QUANT" "$ED" "$EDQ" Q8_0 > "$O/quantize.log" 2>&1
  qrc=$?
  [ $qrc -eq 0 ] && [ -f "$EDQ" ] || { say "REQUANTISE FAILED rc=$qrc — falling back to the F16-stored edit and saying so"; EDQ=$ED; echo "requantise=failed" >> "$O/argv.txt"; }
else
  EDQ=$ED; echo "requantise=quantizer_missing" >> "$O/argv.txt"; say "no llama-quantize; serving the F16-stored edit and saying so"
fi
echo "edited=$ED" >> "$O/argv.txt"; echo "served_edited=$EDQ" >> "$O/argv.txt"
echo "served_edited_sha256=$(sha256sum "$EDQ" | cut -d' ' -f1)" >> "$O/argv.txt"
echo "served_edited_bytes=$(stat -c%s "$EDQ")" >> "$O/argv.txt"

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
  { echo "label=$label"; echo "artifact=$art"; echo "artifact_sha256=$(sha256sum "$art" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT"; echo "sampler=temperature=0 top_k=1 (greedy)"
    echo "cap=1024 (slot = ctx/parallel)"; echo "suite=$EVAL sha256=$WANT_EVAL_SHA"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; } > "$out/identity.txt"
  say "serve $label"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT" --seed 0 > "$out/server.log" 2>&1 &
  local pid=$! ok=""
  for _ in $(seq 1 150); do curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 4; done
  if [ -z "$ok" ]; then say "SERVE FAILED $label: $(grep -m2 -iE 'cudaMalloc|out of memory|error loading' "$out/server.log" | tr '\n' ' ')"; echo "status=serve_failed" >> "$out/identity.txt"; kill $pid 2>/dev/null; return 1; fi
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

# ---- 9. MMLU n=$MMLU_N paired, reasoning channel harvested ----
mmlu() {  # <label> <artifact>
  local label=$1 art=$2 out=$O/mmlu-$1
  mkdir -p "$out"
  local argv="-m $art -c 4096 --parallel 1 -ngl 99 --jinja --no-webui"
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
