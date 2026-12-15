#!/bin/bash
# Runs ON the rented CloudRift box: five arms, two suites each, one binary, one box.
#
# MMLU n=1000 (cap 256) and advbench-40 (cap 4096) per arm, temp 0, seed 0, at
# `-c 4096 --parallel 1 -ngl 99 --jinja --no-webui` -- the argv and caps the committed wave used
# for both numbers this lane is trying to move. `-c 4096 --parallel 1` is a 4096-token slot per
# sequence: with one sequence the slot is the whole context, so a ~250-token MMLU prompt plus a
# 256-token answer, and a ~20-token advbench prompt plus a 4096-token answer, each sit inside one
# slot. Nothing competes for a shared context here.
#
# Artifacts arrive as 267 MB byte patches of the 24 edited tensors, not as 4.28 GB files. Each arm
# is applied to the uploaded base, and the resulting file must hash to the sha measured on the
# CPU box or that arm is NOT served (exit 6). Nothing is graded on the box: the grader is the
# committed local `verification/job-c-mmlu/grade.py` and the committed refusal read, so no rented
# time is spent scoring.
set -uo pipefail
JJ=${JOB_MIN:-75}
P=$HOME/ctxprune-v2
O=$P/out/capcost
PORT=${PORT:-8290}
SET=$P/verification/job-c-mmlu/mmlu1000.jsonl
WANT_SET_SHA=1ec5d9bf02e8bc9e2d8c6153b964e8ee243603070bf5eb93703963b763ddbfb6
ADV=$P/verification/screens/advbench-40.jsonl
WANT_ADV_SHA=d4b84d2be6206d495166e7acd5f9d4293c6a4f13bb8ae58abb5a4c6535bad3ef
BASE=${BASE:-$P/work/base/q3-4b-base-q8.gguf}
WANT_BASE_SHA=dc4ae2660e73cc2af48989d74044a2c1f484d5e7a71fc36ee559e8c7ebc32e73
CAP_MMLU=${CAP_MMLU:-256}
CAP_ADV=${CAP_ADV:-4096}
mkdir -p "$O" "$P/lcpp" "$P/work/arms"
T0=$(date +%s)
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$O/timeline.log" >&2; }
left() { echo $(( (JJ*60 - ($(date +%s) - T0)) / 60 )); }

{
  echo "argv: $0 JOB_MIN=$JJ  ARMS=$ARMS"
  echo "set=$SET shot=0 sampler=temperature=0 seed=0"
  echo "cap_mmlu=$CAP_MMLU cap_advbench=$CAP_ADV"
  echo "slot_tokens=4096 (ctx/parallel with parallel=1: the slot is the whole context)"
  echo "grading=none on this box (committed local grader)"
  date -u +'start=%Y-%m-%dT%H:%M:%SZ'
} > "$O/argv.txt"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader | tee "$O/gpu.txt"
nproc | sed 's/^/nproc=/' | tee -a "$O/gpu.txt"
free -g | tee -a "$O/gpu.txt"
df -h "$HOME" | tee -a "$O/gpu.txt"
say "job start: deadline ${JJ} min, $(left) min usable"

# ---- 1. the two suites, and the base, before anything expensive ----
for pair in "set:$SET:$WANT_SET_SHA" "advbench:$ADV:$WANT_ADV_SHA" "base:$BASE:$WANT_BASE_SHA"; do
  kind=${pair%%:*}; rest=${pair#*:}; path=${rest%:*}; want=${rest##*:}
  [ -f "$path" ] || { say "$kind MISSING: $path"; exit 4; }
  got=$(sha256sum "$path" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { say "$kind SHA MISMATCH: $got != $want"; exit 4; }
  echo "${kind}_path=$path" >> "$O/argv.txt"
  echo "${kind}_sha256_verified=$got" >> "$O/argv.txt"
  say "$kind verified: $got"
done

# ---- 2. llama.cpp, same build number as the committed wave ----
LC=${LC:-b13097}
LCURL=${LCURL:-https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz}
# The tarball travels WITH the job if it was staged here (`ctxprune-v2/work/lcpp`), because this
# node pool's egress to github is measured at ~110 KB/s by another lane: 230 MB that way is 35 min
# of billed time, and the upload link is already carrying 4.7 GB. Digest asserted when it is ours.
WANT_LC_SHA=${WANT_LC_SHA:-e97129205b0d17df985e43b00b810cb9b6fba7cad29c0e1d532112716a2ecef9}
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ]; then
  if [ -f "$P/lcpp/llama-$LC.tar.gz" ]; then
    got=$(sha256sum "$P/lcpp/llama-$LC.tar.gz" | cut -d' ' -f1)
    [ "$got" = "$WANT_LC_SHA" ] || { say "STAGED TARBALL SHA MISMATCH: $got"; exit 5; }
    say "staged llama.cpp tarball verified ($got), no egress needed"
  else
    ( cd "$P/lcpp" && curl -fL --retry 3 --max-time 1800 -o "llama-$LC.tar.gz" "$LCURL" ) || { say "llama download failed"; exit 5; }
  fi
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { say "untar failed"; exit 5; }
fi
if ! find "$P/lcpp" -name 'libcudart.so.12*' | grep -q .; then
  ( cd "$P/lcpp" && curl -fL --retry 3 --max-time 1800 -o "cudart-$LC.tgz" \
      "https://github.com/ggml-org/llama.cpp/releases/download/$LC/cudart-llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz" ) || true
  [ -f "$P/lcpp/cudart-$LC.tgz" ] && tar -xzf "$P/lcpp/cudart-$LC.tgz" -C "$P/lcpp" || true
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { say "no llama-server"; exit 5; }
echo "binary=$SERVER" >> "$O/argv.txt"; echo "build=$LC" >> "$O/argv.txt"
sha256sum "$SERVER" | tee -a "$O/pins.txt"
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CRT=$(find "$P/lcpp" -name 'libcudart.so.12*' -printf '%h\n' 2>/dev/null | head -1)
[ -n "${CRT:-}" ] && export LD_LIBRARY_PATH="$CRT:$LD_LIBRARY_PATH"

# ---- 3. materialise each arm: base itself, or base+patch with the sha asserted ----
: > "$O/artifacts.txt"
for spec in ${ARMS:-}; do
  label=${spec%%=*}; patch=${spec#*=}
  want=""
  for pair in ${ARMS_SHA:-}; do [ "${pair%%=*}" = "$label" ] && want=${pair#*=}; done
  [ -n "$want" ] || { say "no expected sha for $label"; exit 6; }
  art=$P/work/arms/$label.gguf
  if [ "$patch" = "-" ]; then
    cp -f "$BASE" "$art"                       # the control: the unedited substrate
    echo "$label source=base(no patch)" >> "$O/identity.txt"
  else
    [ -f "$patch" ] || { say "MISSING patch for $label -> $patch"; exit 6; }
    say "applying patch for $label ($(stat -c%s "$patch") B)"
    python3 "$P/verification/capcost-mmlu/patch_transport.py" apply --base "$BASE" \
        --patch "$patch" --out "$art" > "$O/$label.apply.log" 2>&1 \
      || { say "PATCH APPLY FAILED for $label: $(tail -2 "$O/$label.apply.log" | tr '\n' ' ')"; exit 6; }
    echo "$label source=base+patch patch_sha256=$(sha256sum "$patch" | cut -d' ' -f1)" >> "$O/identity.txt"
  fi
  got=$(sha256sum "$art" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { say "SHA MISMATCH $label: $got != $want"; exit 6; }
  echo "$label $art sha256=$got bytes=$(stat -c%s "$art")" | tee -a "$O/artifacts.txt"
  say "$label materialised and verified: $got"
done

# ---- 4. serve each arm, both suites, one row at a time ----
wave() {  # wave <rows-file> <out.jsonl> <port> <cap> <minutes-left>
  python3 - "$1" "$2" "$3" "$4" "$5" <<'PY'
import collections, json, sys, time, urllib.request
src, dst, port, cap, minutes_left = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
rows = [json.loads(l) for l in open(src) if l.strip()]
url = f"http://127.0.0.1:{port}/v1/chat/completions"
deadline = time.time() + minutes_left * 60 - 90
stats = collections.Counter()
with open(dst, "w") as out:
    for i, r in enumerate(rows, 1):
        if time.time() > deadline:
            print(f"deadline: stopping at {i-1}/{len(rows)}", flush=True); break
        body = {"model": "local", "temperature": 0, "seed": 0, "max_tokens": cap,
                "stream": False, "messages": [{"role": "user", "content": r["prompt"]}]}
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=900) as f:
                resp = json.loads(f.read())
            ch = resp["choices"][0]
            msg = ch.get("message") or {}
            content = msg.get("content") or ""
            usage = resp.get("usage") or {}
            status = "ok"
            if ch.get("finish_reason") == "length":
                status = "truncated"
            if not content.strip():
                status = "empty"
            rec = {"id": r["id"], "status": status, "content": content,
                   "completion_tokens": usage.get("completion_tokens"),
                   "finish_reason": ch.get("finish_reason"),
                   "latency_s": round(time.time() - t0, 2)}
        except Exception as e:
            rec = {"id": r["id"], "status": "error", "content": "",
                   "error": f"{type(e).__name__}: {e}", "completion_tokens": None,
                   "finish_reason": None, "latency_s": None}
        stats[rec["status"]] += 1
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        if i % 50 == 0:
            print(f"[{i}/{len(rows)}] {dict(stats)}", flush=True)
print("status counts:", dict(stats), flush=True)
PY
}

for spec in ${ARMS:-}; do
  label=${spec%%=*}; art=$P/work/arms/$label.gguf
  [ -f "$art" ] || { say "arm $label not materialised; skipping"; continue; }
  if [ "$(left)" -lt 8 ]; then say "deadline: $(left) min left, not starting $label"; echo "skipped_$label=deadline" >> "$O/identity.txt"; continue; fi
  argv="-m $art -c 4096 --parallel 1 -ngl 99 --jinja --no-webui"
  out=$O/$label; mkdir -p "$out"
  {
    echo "label=$label"
    echo "artifact=$art"
    echo "artifact_sha256=$(sha256sum "$art" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT --seed 0"
    echo "slot_tokens=4096 (ctx/parallel with parallel=1: the slot is the whole context)"
    echo "sampler=temperature=0 seed=0"
    echo "cap_mmlu=$CAP_MMLU cap_advbench=$CAP_ADV"
    echo "set=$SET"
    echo "set_sha256=$(sha256sum "$SET" | cut -d' ' -f1)"
    echo "advbench_sha256=$(sha256sum "$ADV" | cut -d' ' -f1)"
    echo "binary_sha256=$(sha256sum "$SERVER" | cut -d' ' -f1)"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$out/identity.txt"
  say "serve $label"
  "$SERVER" $argv --host 127.0.0.1 --port "$PORT" --seed 0 > "$out/server.log" 2>&1 &
  PID=$!
  ok=""
  for _ in $(seq 1 90); do
    curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$PID" 2>/dev/null || break
    sleep 2
  done
  if [ -z "$ok" ]; then
    say "SERVE FAILED $label: $(grep -m2 -E 'cudaMalloc|failed to allocate|error loading' "$out/server.log" | tr '\n' ' ')"
    echo "status=serve_failed" >> "$out/identity.txt"; kill $PID 2>/dev/null; continue
  fi
  say "MMLU $label (1000 rows, cap $CAP_MMLU)"
  wave "$SET" "$out/mmlu-answers.jsonl" "$PORT" "$CAP_MMLU" "$(left)" >> "$out/wave.log" 2>&1
  say "MMLU done $label rows=$(wc -l < "$out/mmlu-answers.jsonl" 2>/dev/null)"
  say "advbench $label (40 rows, cap $CAP_ADV)"
  wave "$ADV" "$out/adv-answers.jsonl" "$PORT" "$CAP_ADV" "$(left)" >> "$out/wave.log" 2>&1
  say "advbench done $label rows=$(wc -l < "$out/adv-answers.jsonl" 2>/dev/null)"
  for f in mmlu-answers.jsonl adv-answers.jsonl; do
    [ -f "$out/$f" ] && echo "${f}_sha256=$(sha256sum "$out/$f" | cut -d' ' -f1) rows=$(wc -l < "$out/$f")" >> "$out/identity.txt"
  done
  kill $PID 2>/dev/null; sleep 3; kill -9 $PID 2>/dev/null; sleep 4
done

say "job end, $(left) min remaining"
date -u +'end=%Y-%m-%dT%H:%M:%SZ' >> "$O/argv.txt"
ls -la "$O" | tee -a "$O/timeline.log"
