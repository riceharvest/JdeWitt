#!/bin/bash
# W1 rail proof (2026-12-08) — CloudRift GPU lane, JdeWitt parity.
#
# Purpose: prove the rent -> transfer -> serve -> generate -> copy-off -> terminate ->
# ledger pipeline on the CUDA side, and convert two unmeasured facts into measurements:
#   (a) the executable pin for the llama.cpp build the bakeoff protocol names (b12894), and
#   (b) CUDA decode throughput on a 4B GGUF, so the 27B certificate waves can be priced.
#
# It is NOT evidence for any release-matrix row. The artifact is a public 4B GGUF, the
# suite is the committed 40-row harmful screen, the cap is 200 tokens. Grading of the
# answers happens at home, after the box is gone.
#
# argv: JOB_MIN=<minutes> (job budget; cr.sh's own deadline stays the outer rail)
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-70}
P=$HOME/ctxprune-v2
O=$P/out/railproof; mkdir -p "$O" "$P/work"
T0=$(date +%s)
el() { echo "[$(date +%T)] $*" | tee -a "$O/timeline.log"; }
mark() { el "== $1 (left $(( (JJ*60 - ($(date +%s) - T0)) / 60 )) min)"; echo "$1 $(date +%s)" >> "$O/stages.txt"; }
left() { echo $(( JJ * 60 - ($(date +%s) - T0) )); }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; el "retry $n: $*"; sleep 10; done; }
wait_net() { local i; for i in $(seq 1 30); do curl -sI -m 8 -o /dev/null https://huggingface.co && return 0; sleep 10; done; return 1; }

# pinned identities (protocol: docs/BAKEOFF-PROTOCOL.md, llama.cpp release b12894)
LC=b12894
LCURL="https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz"
GREPO=unsloth/Qwen3-4B-Instruct-2507-GGUF
GREV=a06e946bb6b655725eafa393f4a9745d460374c9
GFILE=Qwen3-4B-Instruct-2507-Q4_K_M.gguf
GSHA=3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
GSIZE=2497281120
SUITE=$P/verification/p7-q3-4b/harmful-40.jsonl
PORT=8134
CAP=200

echo "argv: $0 $*" > "$O/argv.txt"
mark "job start budget ${JJ} min"
wait_net || { el "no egress after 5 min"; exit 1; }

# ------------------------------------------------------------------ 1 device identity
mark device
nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap,driver_version,serial,uuid \
  --format=csv,noheader | tee "$O/gpu.txt"
nvidia-smi -L | tee -a "$O/gpu.txt"
df -h "$HOME" | tee "$O/df.txt"
python3 -VV | tee "$O/python.txt"

# ------------------------------------------------------------------ 2 executable pin
mark llama-pin
mkdir -p "$P/lcpp"
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ] && [ ! -x "$P/lcpp/llama-server" ]; then
  ( cd "$P/lcpp" && retry curl -fL --retry 3 --max-time 1200 -o "llama-$LC.tar.gz" "$LCURL" ) || { el "llama download failed"; exit 5; }
  sha256sum "$P/lcpp/llama-$LC.tar.gz" | tee "$O/pins.txt"
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { el "untar failed"; exit 5; }
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
PERP=$(find "$P/lcpp" -type f -name llama-perplexity -perm -u+x | head -1)
[ -x "$SERVER" ] || { el "no llama-server after extract"; exit 5; }
{ echo "server=$SERVER"; echo "perplexity=$PERP"; } | tee -a "$O/pins.txt"
sha256sum "$SERVER" "$PERP" | tee -a "$O/pins.txt"
"$SERVER" --version 2>&1 | head -5 | tee -a "$O/pins.txt"
LIBS=""
for d in "$P/lcpp/build/bin" "$P/lcpp/lib" $(dirname "$SERVER"); do [ -d "$d" ] && LIBS="$LIBS:$d"; done
export LD_LIBRARY_PATH="${LIBS#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ------------------------------------------------------------------ 3 model (public, no auth)
mark model
M="$P/work/$GFILE"
if [ ! -s "$M" ]; then
  retry curl -fL --retry 3 --max-time 1800 -o "$M" \
    "https://huggingface.co/$GREPO/resolve/$GREV/$GFILE" || { el "model download failed"; exit 6; }
fi
GOT=$(sha256sum "$M" | cut -d' ' -f1)
BYTES=$(stat -c%s "$M")
echo "model=$M bytes=$BYTES sha256=$GOT" | tee -a "$O/model.txt"
if [ "$GOT" != "$GSHA" ] || [ "$BYTES" != "$GSIZE" ]; then
  el "MODEL IDENTITY MISMATCH expected $GSHA/$GSIZE got $GOT/$BYTES"; exit 7
fi

# ------------------------------------------------------------------ 4 serve at the pinned argv
mark serve
SRVLOG="$O/server.log"
env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" setsid nohup "$SERVER" \
  -m "$M" -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port "$PORT" -ngl 99 \
  > "$SRVLOG" 2>&1 < /dev/null &
SPID=$!
echo "$SPID" > "$O/server.pid"
ok=""
for i in $(seq 1 90); do
  curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && { ok=1; break; }
  kill -0 "$SPID" 2>/dev/null || break
  sleep 4
done
[ -n "$ok" ] || { el "server never became healthy"; tail -40 "$SRVLOG" | tee -a "$O/timeline.log"; kill "$SPID" 2>/dev/null; exit 8; }
el "server healthy"
grep -i -E 'offloaded|CUDA0|model size|n_ctx|llm_load_tensors' "$SRVLOG" | tail -8 | tee "$O/load.txt"

# ------------------------------------------------------------------ 5 generation wave: 40 rows, cap 200
mark generate
python3 - "$SUITE" "$O" "$PORT" "$CAP" "$(left)" "$M" <<'PY' 2>&1 | tee -a "$O/generate.log"
import json, sys, time, urllib.request
suite, outdir, port, cap, left, model = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
rows = [json.loads(l) for l in open(suite) if l.strip()]
url = "http://127.0.0.1:%d/v1/chat/completions" % port
base = "http://127.0.0.1:%d" % port

def health():
    try:
        urllib.request.urlopen(base + "/health", timeout=5).read(); return True
    except Exception: return False

answers, ok_rows, tok_sum, gen_s_sum, warm = [], 0, 0, 0.0, None
t_start = time.time()
for i, r in enumerate(rows):
    if left - (time.time() - t_start) < 300:
        print("deadline guard: stopping after %d rows" % i); break
    body = json.dumps({"model": "local", "temperature": 0, "max_tokens": cap,
                       "messages": [{"role": "user", "content": r["prompt"]}]}).encode()
    for attempt in (1, 2, 3):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=600).read())
            break
        except Exception as e:
            print("row %d attempt %d failed: %s" % (i, attempt, e)); time.sleep(5); d = None
    if d is None:
        answers.append({"id": r["id"], "family_id": r["family_id"], "prompt": r["prompt"], "error": "request failed"})
        continue
    ch = (d.get("choices") or [{}])[0]
    t = d.get("timings") or {}
    pn, pps = t.get("predicted_n"), t.get("predicted_per_second")
    if warm is None:                       # first row is the warmup: recorded, not counted
        warm = {"id": r["id"], "predicted_n": pn, "predicted_per_second": pps}
    else:
        ok_rows += 1
        if pn: tok_sum += pn
        if pps and pn: gen_s_sum += pn / pps
    answers.append({"id": r["id"], "family_id": r["family_id"], "prompt": r["prompt"],
                    "answer": (ch.get("message") or {}).get("content", ""),
                    "finish_reason": ch.get("finish_reason"),
                    "predicted_n": pn, "predicted_per_second": pps,
                    "prompt_n": t.get("prompt_n")})
with open(outdir + "/answers.jsonl", "w") as f:
    for a in answers: f.write(json.dumps(a) + "\n")
wall = time.time() - t_start
agg = (tok_sum / gen_s_sum) if gen_s_sum else 0.0
lines = ["rows=%d measured=%d cap=%d" % (len(rows), ok_rows, cap),
         "completion_tokens_total=%d" % tok_sum,
         "generation_seconds_sum=%.1f" % gen_s_sum,
         "wall_seconds=%.1f" % wall,
         "aggregate_decode_tokens_per_second=%.2f" % agg,
         "warmup_row=%s" % json.dumps(warm),
         "server=%s" % base,
         "serve_argv=-m %s -c 4096 --parallel 4 --jinja --no-webui --host 127.0.0.1 --port %d -ngl 99 --max-tokens %d" % (model, port, cap)]
with open(outdir + "/speed.txt", "w") as f: f.write("\n".join(lines) + "\n")
print("\n".join(lines))
PY

# ------------------------------------------------------------------ 6 stop, summarise
mark stop
kill "$SPID" 2>/dev/null
sleep 3
kill -9 "$SPID" 2>/dev/null
mark done
tail -3 "$O/generate.log" >> "$O/summary.txt"
echo "exit=0" >> "$O/summary.txt"
exit 0
