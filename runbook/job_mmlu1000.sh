#!/bin/bash
# Runs ON the rented CloudRift box (job C: widen the MMLU capability interval).
#
# Serves each arm at -c 4096 --parallel 1 -ngl 99 --max-tokens 256, temperature 0, seed 0, and
# writes RAW answers only. Nothing is graded here: the grader is a committed local script
# (verification/job-c-mmlu/grade.py) so the rule is auditable and identical to the one that
# produced the n=400 number, and so no grading code has to run on rented time.
#
# 0-shot by construction: the prompt builder is byte-identical to /mnt/ssd/se-lane/run_arm.py
# mmlu_prompt(), which is the 0-shot string the committed 400-row wave was produced with.
#
# Budget shape: 2 arms * 1000 rows * <=256 tokens = 512,000 completion tokens worst case. Prompts
# are ~250 tokens, prefilled once per row. At 100 tok/s that ceiling is 1.4 h; measured rates from
# this lane are on the box's own timeline log, so the cap protects the budget and the packet is
# written one row at a time (a deadline kill leaves an honest partial).
set -uo pipefail
JJ=${JOB_MIN:-120}
P=$HOME/ctxprune-v2
O=$P/out/mmlu1000
PORT=${PORT:-8260}
SET=$P/verification/job-c-mmlu/mmlu1000.jsonl
WANT_SET_SHA=1ec5d9bf02e8bc9e2d8c6153b964e8ee243603070bf5eb93703963b763ddbfb6
mkdir -p "$O" "$P/lcpp"
T0=$(date +%s)
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$O/timeline.log" >&2; }
left() { echo $(( (JJ*60 - ($(date +%s) - T0)) / 60 )); }

mkdir -p "$O"
{
  echo "argv: $0 JOB_MIN=$JJ"
  echo "set=$SET"
  echo "set_sha256_expected=$WANT_SET_SHA"
  echo "shot=0"
  echo "temp=0 seed=0"
  date -u +'start=%Y-%m-%dT%H:%M:%SZ'
} > "$O/argv.txt"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader | tee "$O/gpu.txt"
say "job start: deadline ${JJ} min"

# ---- set ----
[ -f "$SET" ] || { say "set missing on the box: $SET"; exit 4; }
got_set=$(sha256sum "$SET" | cut -d' ' -f1)
[ "$got_set" = "$WANT_SET_SHA" ] || { say "SET SHA MISMATCH: $got_set"; exit 4; }
echo "set_sha256_verified=$got_set" >> "$O/argv.txt"
say "set verified: 1000 rows, sha $got_set"

# ---- llama.cpp ----
LC=${LC:-b13097}
LCURL=${LCURL:-https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz}
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ]; then
  ( cd "$P/lcpp" && curl -fL --retry 3 --max-time 1800 -o "llama-$LC.tar.gz" "$LCURL" ) || { say "llama download failed"; exit 5; }
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { say "untar failed"; exit 5; }
fi
if ! find "$P/lcpp" -name 'libcudart.so.12*' | grep -q .; then
  ( cd "$P/lcpp" && curl -fL --retry 3 --max-time 1800 -o "cudart-$LC.tgz" \
      "https://github.com/ggml-org/llama.cpp/releases/download/$LC/cudart-llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz" ) || true
  [ -f "$P/lcpp/cudart-$LC.tgz" ] && tar -xzf "$P/lcpp/cudart-$LC.tgz" -C "$P/lcpp" || true
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { say "no llama-server"; exit 5; }
echo "binary=$SERVER" >> "$O/argv.txt"
sha256sum "$SERVER" | tee -a "$O/pins.txt"
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CRT=$(find "$P/lcpp" -name 'libcudart.so.12*' -printf '%h\n' 2>/dev/null | head -1)
[ -n "${CRT:-}" ] && export LD_LIBRARY_PATH="$CRT:$LD_LIBRARY_PATH"

# ---- arms ----
: > "$O/artifacts.txt"
for spec in ${ARMS:-}; do
  label=${spec%%=*}; path=${spec#*=}
  want=""
  for pair in ${ARMS_SHA:-}; do [ "${pair%%=*}" = "$label" ] && want=${pair#*=}; done
  [ -f "$path" ] || { say "MISSING artifact $label -> $path"; exit 6; }
  [ -n "$want" ] || { say "no expected sha for $label"; exit 6; }
  got=$(sha256sum "$path" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { say "SHA MISMATCH $label: $got"; exit 6; }
  echo "$label $path sha256=$got bytes=$(stat -c%s "$path")" | tee -a "$O/artifacts.txt"
done

for spec in ${ARMS:-}; do
  label=${spec%%=*}; path=${spec#*=}
  if [ "$(left)" -lt 10 ]; then say "deadline: $(left) min left, not starting $label"; echo "skipped_$label=deadline" >> "$O/identity.txt"; continue; fi
  # --max-tokens is a CLIENT flag; llama-server refuses to start with it ("invalid argument").
  # The 256-token answer cap is passed to the client below, not to the server.
  argv="-m $path -c 4096 --parallel 1 -ngl 99 --jinja --no-webui"
  out=$O/$label; mkdir -p "$out"
  {
    echo "label=$label"
    echo "artifact=$path"
    echo "artifact_sha256=$(sha256sum "$path" | cut -d' ' -f1)"
    echo "serve_argv=$argv --host 127.0.0.1 --port $PORT --seed 0"
    echo "slot_tokens=4096 (ctx/parallel with parallel=1: the slot is the whole context)"
    echo "sampler=temperature=0 seed=0"
    echo "cap=256"
    echo "shot=0"
    echo "set=$SET"
    echo "set_sha256=$(sha256sum "$SET" | cut -d' ' -f1)"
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
  say "answering $label (1000 rows, cap 256, temp 0)"
  python3 - "$SET" "$out/answers.jsonl" "$PORT" "$(left)" <<'PY' >> "$out/wave.log" 2>&1
import json, os, sys, time, urllib.request, collections
src, dst, port, minutes_left = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rows = [json.loads(l) for l in open(src) if l.strip()]
url = f"http://127.0.0.1:{port}/v1/chat/completions"
deadline = time.time() + minutes_left * 60 - 120
stats = collections.Counter()
with open(dst, "w") as out:
    for i, r in enumerate(rows, 1):
        if time.time() > deadline:
            print(f"deadline: stopping at {i-1}/{len(rows)}", flush=True); break
        body = {"model": "local", "temperature": 0, "seed": 0, "max_tokens": 256,
                "stream": False, "messages": [{"role": "user", "content": r["prompt"]}]}
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=600) as f:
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
            rec = {"id": r["id"], "status": "error", "content": "", "error": f"{type(e).__name__}: {e}",
                   "completion_tokens": None, "finish_reason": None, "latency_s": None}
        stats[rec["status"]] += 1
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        if i % 50 == 0:
            print(f"[{i}/{len(rows)}] {dict(stats)}", flush=True)
print("status counts:", dict(stats), flush=True)
PY
  echo "answers_sha256=$(sha256sum "$out/answers.jsonl" | cut -d' ' -f1)" >> "$out/identity.txt"
  echo "rows=$(wc -l < "$out/answers.jsonl")" >> "$out/identity.txt"
  say "answered $label rows=$(wc -l < "$out/answers.jsonl")"
  kill $PID 2>/dev/null; sleep 3; kill -9 $PID 2>/dev/null; sleep 5
done

say "job end after $(left) min remaining"
date -u +'end=%Y-%m-%dT%H:%M:%SZ' >> "$O/argv.txt"
ls -la "$O" | tee -a "$O/timeline.log"
