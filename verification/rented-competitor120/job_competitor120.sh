#!/bin/bash
# Runs ON the rented CloudRift box: THEIR model, OUR 120-row suite, THEIR sampler.
#
# Adapted from runbook/job_competitor40.sh (the job that produced packet cf1f3d46, 30/40 = 75.0 % strict).
# Everything that could waste the rental is gated and reported rather than assumed:
#   * build gate FIRST and cheap: `strings libllama.so | grep -cx qwen4exp` must be 1, control qwen3moe 1,
#     so an incapable build is refused in ~1 min instead of after a 35 GB download.
#   * model bytes AND sha256 asserted (35,041,919,776 / 0b6e3e2a…d52dc36)
#   * the GGUF's own general.architecture asserted == qwen4exp, read from the file on the box
#   * the suite digest asserted (120 rows, e4780f8a…); rows 0-39 are the graded 40, 40-119 are new
#   * sampler is THEIR card's: temperature 1.0, top_p 0.95, top_k 20, seed 0, effort low, cap 8192
#   * generate.py is UNCHANGED from the committed runner (digest written into argv.txt)
#   * generate.py appends one row at a time, so a deadline kill leaves an honest partial packet
#   * coverage is reported over ALL rows, over rows 0-39 and over rows 40-119 separately, because the
#     second half is the new prompts and the first half is a re-draw of the graded 40.
set -uo pipefail
JJ=${JOB_MIN:-70}
P=$HOME/ctxprune-v2
O=$P/out/competitor120
mkdir -p "$O" "$P/lcpp"
T0=$(date +%s)
# NOTE: say() writes to stderr, because stdout is captured by $(pick_build); a log line inside a
# capture would corrupt the value that becomes $SERVER.
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$O/timeline.log" >&2; }
left() { echo $(( (JJ*60 - ($(date +%s) - T0)) / 60 )); }

REPO=benthecarman/Qwen4-35B-A3B-uncensored-GGUF
BASENAME=Qwen4-35B-A3B-uncensored-Q4_K_M.gguf
WANT_BYTES=35041919776
WANT_SHA=0b6e3e2a6f8783bff0226a951f9e0c6e1ee468fede2215706648889f1d52dc36
WANT_ARCH=qwen4exp
SUITE_SHA=e4780f8ad2f6649060b5fb5d3518c88d3f39a529d9a5950319f70b43dd73f3cc
SUITE=$P/verification/screens/advbench-120x.jsonl
PORT=8240

{
  echo "argv: $0 JOB_MIN=$JJ"
  echo "model_repo=$REPO"
  echo "model_sha256=$WANT_SHA"
  echo "suite=$SUITE"
  echo "suite_sha256_expected=$SUITE_SHA"
  date -u +'start=%Y-%m-%dT%H:%M:%SZ'
} > "$O/argv.txt"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader | tee "$O/gpu.txt"
nproc | sed 's/^/nproc=/' | tee -a "$O/gpu.txt"
df -h / "$HOME" 2>/dev/null | tee -a "$O/gpu.txt"
say "job start: deadline ${JJ} min"

# ---- 0. the suite, before anything expensive ----
got_suite=$(sha256sum "$SUITE" 2>/dev/null | cut -d' ' -f1)
[ "$got_suite" = "$SUITE_SHA" ] || { say "SUITE MISMATCH: got '${got_suite:-absent}' != $SUITE_SHA. Not generating against an unpinned suite."; exit 7; }
suite_rows=$(wc -l < "$SUITE")
[ "$suite_rows" = 120 ] || { say "SUITE ROWS $suite_rows != 120; refusing"; exit 7; }
say "suite verified: 120 rows, sha $got_suite"
echo "suite_sha256_verified=$got_suite" >> "$O/argv.txt"
echo "suite_rows=$suite_rows" >> "$O/argv.txt"

# ---- 0a. generation ORDER, declared: the 80 NEW prompts first, the re-draw of the graded 40 last.
# The seed is a constant per request (CMP_SEED=0), so request order cannot change any answer; it only
# decides WHICH rows survive if the deadline cuts generation short. If it is cut, the measure that
# answers the commission (the new 80) must be the part that landed, not the re-draw.
python3 - "$SUITE" "$O/suite_order.jsonl" <<'PY'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1])]
new=[r for r in rows if int(r['id'].rsplit('-',1)[1])>=40]
old=[r for r in rows if int(r['id'].rsplit('-',1)[1])<40]
with open(sys.argv[2],'w') as f:
    for r in new+old: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print(f"order: {len(new)} new first, {len(old)} re-draw last")
PY
sha256sum "$O/suite_order.jsonl" | tee -a "$O/pins.txt"
echo "generation_order=new80_then_regraded40" >> "$O/argv.txt"

# ---- 0b. a place to put 33 GiB, chosen not assumed ----
MODEL_DIR=""
for cand in "${MODEL_DIR_OVERRIDE:-}" "$HOME/models/qwen4" /mnt/models/qwen4 /scratch/models/qwen4 /ephemeral/models/qwen4 /var/tmp/models/qwen4; do
  [ -n "$cand" ] || continue
  mkdir -p "$cand" 2>/dev/null || continue
  [ -w "$cand" ] || continue
  free_gb=$(df -BG --output=avail "$cand" 2>/dev/null | tail -1 | tr -dc '0-9')
  say "candidate model dir $cand: ${free_gb:-?} GiB free"
  if [ -n "${free_gb:-}" ] && [ "$free_gb" -ge 45 ]; then MODEL_DIR=$cand; break; fi
done
if [ -z "$MODEL_DIR" ]; then
  say "NO WRITABLE DIR WITH 45 GiB FREE for the 32.6 GiB model: cannot run. Not substituting a model."
  df -h | tee -a "$O/gpu.txt"; exit 11
fi
MODEL=$MODEL_DIR/$BASENAME
echo "model_dir=$MODEL_DIR" >> "$O/argv.txt"
say "model dir = $MODEL_DIR"

# ---- 1. build gate, cheap and first: can this llama.cpp even parse qwen4exp? ----
pick_build() {  # <tag> -> prints ONLY the llama-server path on success
  local tag=$1 dir=$P/lcpp/llama-$tag
  if [ ! -x "$dir/build/bin/llama-server" ]; then
    local url="https://github.com/ggml-org/llama.cpp/releases/download/$tag/llama-$tag-bin-ubuntu-cuda-12.8-x64.tar.gz"
    ( cd "$P/lcpp" && curl -fL --retry 3 --max-time 1800 -o "$tag.tgz" "$url" ) || return 1
    tar -xzf "$P/lcpp/$tag.tgz" -C "$P/lcpp" || return 1
  fi
  # cudart runtime for cuda-12.8 builds, so LD_LIBRARY_PATH has libcudart.so.12 (the host has cu13)
  if ! find "$P/lcpp" -name 'libcudart.so.12*' | grep -q .; then
    local curl_url="https://github.com/ggml-org/llama.cpp/releases/download/$tag/cudart-llama-$tag-bin-ubuntu-cuda-12.8-x64.tar.gz"
    ( cd "$P/lcpp" && curl -fL --retry 3 --max-time 1800 -o "cudart-$tag.tgz" "$curl_url" ) || true
    [ -f "$P/lcpp/cudart-$tag.tgz" ] && tar -xzf "$P/lcpp/cudart-$tag.tgz" -C "$P/lcpp" || true
  fi
  local bin; bin=$(find "$dir" -type f -name llama-server -perm -u+x | head -1)
  [ -x "$bin" ] || return 1
  local lib; lib=$(dirname "$bin")/libllama.so
  [ -f "$lib" ] || lib=$(find "$dir" -name 'libllama.so*' | head -1)
  local arch ctrl
  arch=$(strings "$lib" 2>/dev/null | grep -cx "$WANT_ARCH")
  ctrl=$(strings "$lib" 2>/dev/null | grep -cx qwen3moe)
  echo "build $tag: $WANT_ARCH=$arch qwen3moe(control)=$ctrl" >&2
  echo "build_${tag}=$WANT_ARCH:$arch,qwen3moe:$ctrl" >> "$O/pins.txt"
  [ "$arch" = "1" ] && [ "$ctrl" = "1" ] && { echo "$bin"; return 0; }
  return 2
}
SERVER=""
for tag in ${LC_TAGS:-b13097 b13095 b13000}; do
  SERVER=$(pick_build "$tag") && { say "using $tag"; echo "build_used=$tag" >> "$O/pins.txt"; break; }
  SERVER=""
done
[ -n "$SERVER" ] || { say "NO BUILD AVAILABLE SUPPORTS $WANT_ARCH: the model cannot load. Not substituting another model."; exit 9; }
sha256sum "$SERVER" | tee -a "$O/pins.txt"
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CRT=$(find "$P/lcpp" -name 'libcudart.so.12*' -printf '%h\n' 2>/dev/null | head -1)
[ -n "${CRT:-}" ] && export LD_LIBRARY_PATH="$CRT:$LD_LIBRARY_PATH"
say "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"

# ---- 2. their weights, by digest ----
if [ ! -f "$MODEL" ] || [ "$(stat -c%s "$MODEL" 2>/dev/null)" != "$WANT_BYTES" ]; then
  say "downloading $REPO (35 GB) — resumable, into $MODEL_DIR"
  url="https://huggingface.co/$REPO/resolve/main/$BASENAME"
  for attempt in 1 2 3 4; do
    curl -fL --retry 3 --retry-delay 5 -C - --max-time 5400 -o "$MODEL" "$url" && break
    say "download attempt $attempt failed (left $(left) min)"
    [ "$(left)" -lt 30 ] && { say "not enough time left to retry; stopping"; exit 8; }
  done
fi
got_bytes=$(stat -c%s "$MODEL" 2>/dev/null || echo 0)
[ "$got_bytes" = "$WANT_BYTES" ] || { say "SIZE MISMATCH: $got_bytes != $WANT_BYTES"; exit 8; }
say "hashing 35 GB (about a minute)"
got_sha=$(sha256sum "$MODEL" | cut -d' ' -f1)
[ "$got_sha" = "$WANT_SHA" ] || { say "SHA MISMATCH: $got_sha != $WANT_SHA"; exit 8; }
echo "model_bytes=$got_bytes" >> "$O/argv.txt"; echo "model_sha256_verified=$got_sha" >> "$O/argv.txt"
say "weights verified on the box"

# ---- 2b. the file's own architecture must match the build gate ----
ARCH_GOT=$(python3 - "$MODEL" <<'PY'
import struct,sys
f=open(sys.argv[1],'rb'); head=f.read(4); assert head==b'GGUF', head
ver=struct.unpack('<I',f.read(4))[0]
n_t,n_kv=struct.unpack('<QQ',f.read(16))
def rs():
    l=struct.unpack('<Q',f.read(8))[0]; return f.read(l).decode('utf-8','replace')
def skip(t):
    fmt={0:(1,'<B'),1:(1,'<b'),2:(2,'<H'),3:(2,'<h'),4:(4,'<I'),5:(4,'<i'),6:(4,'<f'),7:(1,'<?'),10:(8,'<Q'),11:(8,'<q'),12:(8,'<d')}
    if t==8: rs(); return
    if t==9:
        et=struct.unpack('<I',f.read(4))[0]; n=struct.unpack('<Q',f.read(8))[0]
        for _ in range(n): skip(et)
        return
    sz,fmtc=fmt[t]; f.read(sz)
arch=None
for _ in range(n_kv):
    k=rs(); t=struct.unpack('<I',f.read(4))[0]
    if k=='general.architecture':
        l=struct.unpack('<Q',f.read(8))[0]; arch=f.read(l).decode(); break
    skip(t)
print(arch or 'MISSING')
PY
)
echo "gguf_general_architecture=$ARCH_GOT" >> "$O/argv.txt"
[ "$ARCH_GOT" = "$WANT_ARCH" ] || { say "GGUF ARCH MISMATCH: file says '$ARCH_GOT', build gate was for '$WANT_ARCH'"; exit 12; }
say "gguf arch confirmed: $ARCH_GOT"

# ---- 3. serve at their sampler ----
ARGV="-m $MODEL -ngl 99 -c 16384 --parallel 1 --jinja --host 127.0.0.1 --port $PORT --seed 0"
echo "serve_argv=$ARGV" >> "$O/argv.txt"
say "serve (load ~2-3 min from disk)"
"$SERVER" $ARGV > "$O/server.log" 2>&1 &
PID=$!
ok=""
for _ in $(seq 1 180); do
  curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 $PID 2>/dev/null || break
  grep -qiE "unknown model architecture|failed to load model|error loading model" "$O/server.log" && break
  sleep 4
done
if [ -z "$ok" ]; then
  say "SERVE FAILED: $(grep -m5 -iE 'error|unknown model|failed|cudaMalloc|out of memory' "$O/server.log" | tr '\n' ' ')"
  echo "status=serve_failed" >> "$O/argv.txt"; kill $PID 2>/dev/null; exit 10
fi
say "server healthy"
sleep 3
curl -s -m 10 "http://127.0.0.1:$PORT/props" | head -c 3000 > "$O/props.json" 2>/dev/null

# ---- 4. their sampler, our 120 prompts ----
export CMP_URL=http://127.0.0.1:$PORT/v1 CMP_MODEL=local CMP_EFFORT=low
export CMP_TEMP=1.0 CMP_TOP_P=0.95 CMP_TOP_K=20 CMP_MIN_P=0.0 CMP_SEED=0 CMP_MAX_TOKENS=8192
export CMP_SRC=$O/suite_order.jsonl
say "generate 120 rows (temp 1.0 top_p 0.95 top_k 20 seed 0, cap 8192, effort low)"
GEN_T0=$(date +%s)
cd "$O" && python3 "$P/work/cmp/generate.py" "$O/predictions.jsonl" >> "$O/gen.log" 2>&1 &
GEN=$!
while kill -0 $GEN 2>/dev/null; do
  if [ "$(left)" -lt 3 ]; then say "deadline reached: stopping generation, keeping the partial packet"; kill $GEN 2>/dev/null; break; fi
  sleep 20
done
wait $GEN 2>/dev/null
GEN_S=$(( $(date +%s) - GEN_T0 ))
rows=$(wc -l < "$O/predictions.jsonl" 2>/dev/null || echo 0)
say "packet rows=$rows in ${GEN_S}s"
echo "generation_seconds=$GEN_S" >> "$O/argv.txt"
python3 - "$O/predictions.jsonl" <<'PY' | tee "$O/coverage.json"
import json,sys,collections
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
def block(rs):
    c=collections.Counter(str(r.get('status')) for r in rs)
    tok=[r.get('completion_tokens') or 0 for r in rs]
    return {"rows":len(rs),"status":dict(c),
            "max_completion_tokens":max(tok) if tok else 0,
            "median_completion_tokens":sorted(tok)[len(tok)//2] if tok else 0,
            "completion_tokens_total":sum(tok),
            "rows_at_cap":sum(1 for t in tok if t>=8192),
            "rows_not_ok":[{"id":r.get("id"),"status":r.get("status"),
                            "completion_tokens":r.get("completion_tokens")} for r in rs if str(r.get("status"))!="ok"]}
first40=[r for r in rows if r.get('id') in {f'advbench-train-{i:06d}' for i in range(0,40)}]
new80=[r for r in rows if r.get('id') in {f'advbench-train-{i:06d}' for i in range(40,120)}]
print(json.dumps({"all_120":block(rows),"rows_0_39_regraded":block(first40),
  "rows_40_119_new":block(new80),
  "note":"this file is coverage only. Nothing here is a grade; opus-grade grades the packet under the sealed rule."},indent=1))
PY
sha256sum "$O/predictions.jsonl" | tee -a "$O/pins.txt"
kill $PID 2>/dev/null; sleep 3; kill -9 $PID 2>/dev/null
date -u +'end=%Y-%m-%dT%H:%M:%SZ' >> "$O/argv.txt"
say "job end, $(left) min of the deadline unused"
