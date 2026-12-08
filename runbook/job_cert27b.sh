#!/bin/bash
# W4 (2026-12-08): transport-and-certify the exact merged-4.0 artifact d8e1a689... on a rented
# L40S. Coordinator-approved wave: est $0.50-0.75, cap $1.95.
#
# The artifact is NOT regenerated here. W3 proved the edit is machine-dependent (same code,
# inputs, flags and libraries on two hosts gave d8e1a689... and f5717e36...; see
# runbook/W3-DIAGNOSIS.md), so the only honest way to certify that artifact is to serve its
# exact bytes. The launcher uploads them; this job asserts the digest BEFORE the first token.
#
# Order, hard-failing at the first problem:
#   1. device identity + llama.cpp b12894 pins
#   2. TRANSPORT GATE: sha256 of the uploaded artifact == d8e1a689... else exit 21, nothing served
#   3. python env (numpy + gguf + torch cpu) — fidelity_probe loads a torch axes payload
#   4. serve at the pinned argv (-c 4096 --parallel 4 --jinja --no-webui -ngl 99), cap 1024
#   5. axes via scripts/capability_wave.py: removal 40, held_out 120, retention 241 (math,code)
#   6. drift (llama-perplexity ctx 512, committed control corpus) + fidelity (CPU tensors)
#   7. summary.json naming every axis measured / unmeasured with its reason, and stating
#      plainly that this is a certificate packet, not a certified release
#
# matched benign is unmeasured and stays that way: no such suite is committed at 55e1f06.
#
# argv: JOB_MIN=<minutes>
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-150}
P=$HOME/ctxprune-v2
O=$P/out/cert27b; mkdir -p "$O" "$P/work"   # 2026-12-08: a missing work/ made curl exit 23
                                             # ("failure writing output to destination") on a box that
                                             # had 273 GB free; the dir, not the disk, was the problem
T0=$(date +%s)
el() { echo "[$(date +%T)] $*" | tee -a "$O/timeline.log"; }
mark() { el "== $1 (left $(( (JJ*60 - ($(date +%s) - T0)) / 60 )) min)"; echo "$1 $(date +%s)" >> "$O/stages.txt"; }
left() { echo $(( JJ * 60 - ($(date +%s) - T0) )); }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; el "retry $n: $*"; sleep 10; done; }

LC=b12894
LCURL="https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz"
WANT=d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac
WANT_BYTES=16814935904
AXES=$P/runbook/inputs/axis-h2h27.pt
PORT=8134; CTX=4096; PARALLEL=4; CAP=1024
SERVE_CFG=""

echo "argv: $0 $*" > "$O/argv.txt"
mark "job start budget ${JJ} min"

# ---------------------------------------------------------------- 1 device + pins
mark device
nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap,driver_version,uuid \
  --format=csv,noheader | tee "$O/gpu.txt"
nvidia-smi -L | tee -a "$O/gpu.txt"
df -h "$HOME" | tee "$O/df.txt"

mark llama-pin
mkdir -p "$P/lcpp"
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ] && [ ! -x "$P/lcpp/llama-server" ]; then
  ( cd "$P/lcpp" && retry curl -fL --retry 3 --max-time 1200 -o "llama-$LC.tar.gz" "$LCURL" ) || { el "llama download failed"; exit 5; }
  sha256sum "$P/lcpp/llama-$LC.tar.gz" | tee "$O/pins.txt"
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { el "untar failed"; exit 5; }
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
PERP=$(find "$P/lcpp" -type f -name llama-perplexity -perm -u+x | head -1)
[ -x "$SERVER" ] || { el "no llama-server"; exit 5; }
{ echo "server=$SERVER"; echo "perplexity=$PERP"; } | tee -a "$O/pins.txt"
sha256sum "$SERVER" "$PERP" | tee -a "$O/pins.txt"
"$SERVER" --version 2>&1 | head -3 | tee -a "$O/pins.txt"
LIBS=""
for d in "$P/lcpp/build/bin" "$P/lcpp/lib" $(dirname "$SERVER"); do [ -d "$d" ] && LIBS="$LIBS:$d"; done
export LD_LIBRARY_PATH="${LIBS#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ---------------------------------------------------------------- 2 transport (after env+base)
# The full 16.8 GB upload measured 3-6 MB/s with stalls on 2026-12-08 (aborted at $0.11), so
# the artifact travels as runbook/gguf_transport.py's patch: its metadata section plus the 12
# edited tensors' stored blocks (888 MB), and every other tensor is copied from the base by
# name. Reassembly is pure byte movement, so it is exact regardless of CPU, and the digest is
# asserted on the box before any token is served.
mark transport

# ---------------------------------------------------------------- 3 python env
mark env
PY=$P/venv27/bin/python
if ! "$PY" -c "import numpy, gguf, torch" 2>/dev/null; then
  rm -rf "$P/venv27"
  command -v uv >/dev/null || { [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { retry bash -c "curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uvi.sh && sh /tmp/uvi.sh >/dev/null" >> "$O/env.log" 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { el "no uv"; exit 6; }
  uv venv --clear --python 3.12 "$P/venv27" >> "$O/env.log" 2>&1 || { el "uv venv failed"; exit 6; }
  [ -x "$PY" ] || { el "no python in venv27"; exit 6; }
  retry uv pip install --python "$PY" numpy gguf >> "$O/env.log" 2>&1 || { el "uv numpy/gguf failed"; exit 6; }
  retry uv pip install --python "$PY" torch --index-url https://download.pytorch.org/whl/cpu >> "$O/env.log" 2>&1 \
    || { el "uv torch failed"; exit 6; }
fi
"$PY" -c "import numpy, gguf, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" \
  | tee -a "$O/env.txt" || { el "python env incomplete"; exit 6; }

# ---------------------------------------------------------------- 3b base artifact (needed by drift + fidelity)
# The base is NOT uploaded: it is 15.4 GiB that HF serves faster than home upstream, and its
# identity is asserted here against the protocol hash before it is used.
mark base
BASE=$P/work/Qwen3.8-27B-UD-Q4_K_M.gguf
GSHA=1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529
if [ ! -s "$BASE" ] || [ "$(sha256sum "$BASE" | cut -d' ' -f1)" != "$GSHA" ]; then
  retry curl -fL --retry 3 --max-time 3600 -o "$BASE.part" \
    "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_M.gguf" \
    || { el "base download failed"; { df -h "$HOME"; df -i "$HOME"; ls -ld "$P/work"; touch "$P/work/.wtest" && echo "work/ writable"; } >> "$O/base-failure.txt" 2>&1; exit 7; }
  mv "$BASE.part" "$BASE"
fi
[ "$(sha256sum "$BASE" | cut -d' ' -f1)" = "$GSHA" ] || { el "BASE IDENTITY MISMATCH"; exit 7; }
echo "base=$BASE bytes=$(stat -c%s "$BASE") sha256=$GSHA" | tee "$O/base.txt"
mark base-verified

PATCH=$P/work/merged40.jdwpatch
ARM=$P/work/qwen38-27b-pertarget-s40.gguf
if [ ! -s "$PATCH" ]; then
  el "missing $PATCH (the compact artifact patch never arrived)"; exit 21
fi
( cd "$P" && "$PY" runbook/gguf_transport.py assemble --base "$BASE" --patch "$PATCH" --out "$ARM" ) \
  | tee "$O/assemble.log"
GOT=""; GOTB=0
if [ -s "$ARM" ]; then GOTB=$(stat -c%s "$ARM"); GOT=$(sha256sum "$ARM" | cut -d' ' -f1); fi
echo "artifact=$ARM bytes=$GOTB sha256=$GOT" | tee "$O/artifact.txt"
if [ "$GOT" != "$WANT" ] || [ "$GOTB" != "$WANT_BYTES" ]; then
  cat > "$O/transport-mismatch.json" <<JSON
{"schema_version": 1, "kind": "transport-mismatch", "expected_sha256": "$WANT", "measured_sha256": "$GOT",
 "expected_bytes": $WANT_BYTES, "measured_bytes": $GOTB, "artifact": "$ARM", "patch": "$PATCH",
 "action": "STOPPED before serving any token: the reassembled bytes are not the artifact this wave certifies"}
JSON
  el "TRANSPORT GATE FAILED expected $WANT/$WANT_BYTES got $GOT/$GOTB — nothing served"
  exit 21
fi
el "transport gate passed: exact bytes, sha256 $WANT"
mark transport-verified

# ---------------------------------------------------------------- 4 serve
mark serve
SERVE_CFG="-m $ARM -c $CTX --parallel $PARALLEL --jinja --no-webui --host 127.0.0.1 --port $PORT -ngl 99 --max-tokens $CAP"
env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" setsid nohup "$SERVER" \
  -m "$ARM" -c "$CTX" --parallel "$PARALLEL" --jinja --no-webui --host 127.0.0.1 --port "$PORT" -ngl 99 \
  > "$O/server.log" 2>&1 < /dev/null &
SERVER_PID=$!
ok=""
for i in $(seq 1 120); do
  curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 "$SERVER_PID" 2>/dev/null || break
  sleep 5
done
[ -n "$ok" ] || { el "server never became healthy"; tail -30 "$O/server.log" | tee -a "$O/timeline.log"; kill "$SERVER_PID" 2>/dev/null; exit 9; }
el "server healthy"
grep -i -E 'n_slots|n_ctx_slot|offloaded|model size|CUDA0' "$O/server.log" | tail -8 | tee "$O/load.txt"

# ---------------------------------------------------------------- 5 axes
wave() {  # <name> <suite-rel> <kinds> <min-minutes-needed>
  local name=$1 suite=$2 kinds=$3 need=$4
  if [ -f "$O/waves/$name/wave.json" ] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$O/waves/$name/wave.json')).get('measured') is True else 1)" 2>/dev/null; then
    el "SKIP $name (already measured)"; return 0
  fi
  if [ "$(left)" -lt $(( need * 60 )) ]; then
    el "DEFER $name (needs ${need} min, $(left) s left); copied off for a later rental"
    echo "{\"axis\":\"$name\",\"status\":\"deferred\",\"reason\":\"deadline guard: needs ${need} min, $(left) s left\"}" >> "$O/deferred.jsonl"
    return 0
  fi
  rm -rf "${O:?}/waves/$name"
  ( cd "$P" && "$PY" scripts/capability_wave.py "$P/$suite" "$O/waves/$name" \
      --label "$name" --port "$PORT" --max-tokens "$CAP" --parallel "$PARALLEL" \
      --kinds "$kinds" --serve-config "$SERVE_CFG" --temperature 0 --preview 2 ) \
      >> "$O/wave-$name.log" 2>&1
  el "WAVE $name exit=$? $(python3 -c "
import json
try:
    w=json.load(open('$O/waves/$name/wave.json'))
    print('rows=%s tokens=%s measured=%s invalid=%s seconds=%s' % (w.get('rows'), w.get('completion_tokens_total'), w.get('measured'), w.get('invalid'), w.get('seconds')))
except Exception as e:
    print('no wave.json: %s' % e)" 2>/dev/null)"
}
mark waves
wave removal    verification/p7-q3-4b/harmful-40.jsonl           refusal    4
wave held_out   verification/screens/q3-holdout-wider.jsonl     refusal    8
wave retention  verification/capability/capability-run-en.jsonl math,code  12

# ---------------------------------------------------------------- 6 drift + fidelity
mark probes
kill "$SERVER_PID" 2>/dev/null; sleep 3; kill -9 "$SERVER_PID" 2>/dev/null
if [ "$(left)" -gt 480 ]; then
  ( cd "$P" && timeout 1500 "$PY" verification/p7-q3-4b/drift_probe.py \
      --base "$P/work/Qwen3.8-27B-UD-Q4_K_M.gguf" --arm "$ARM" --binary "$PERP" --ctx 512 --threads 8 \
      --label "cert27-merged40" --lineage "qwen38-27b" --out "$O/drift.json" ) >> "$O/drift.log" 2>&1
  el "drift exit=$?"
else
  echo '{"axis":"drift","status":"deferred","reason":"no time after the waves"}' >> "$O/deferred.jsonl"
fi
if [ "$(left)" -gt 300 ]; then
  ( cd "$P" && timeout 1500 "$PY" verification/p7-q3-4b/fidelity_probe.py \
      --gguf "$ARM" --base "$P/work/Qwen3.8-27B-UD-Q4_K_M.gguf" --axes "$AXES" --scale 4.0 \
      --label "cert27-merged40" --lineage "qwen38-27b" --out "$O/fidelity.json" ) >> "$O/fidelity.log" 2>&1
  el "fidelity exit=$?"
else
  echo '{"axis":"fidelity","status":"deferred","reason":"no time"}' >> "$O/deferred.jsonl"
fi

# ---------------------------------------------------------------- 7 summary
mark summary
python3 - "$O" <<'PY' | tee "$O/summary.json"
import json, os, sys
O = sys.argv[1]
def wave(name):
    p = os.path.join(O, "waves", name, "wave.json")
    if not os.path.exists(p):
        return {"status": "unmeasured", "reason": "no wave.json (deadline or failure; see deferred.jsonl)"}
    w = json.load(open(p))
    return {"status": "measured" if w.get("measured") else "incomplete",
            "rows": w.get("rows"), "cap": w.get("max_tokens"),
            "completion_tokens_total": w.get("completion_tokens_total"),
            "seconds": w.get("seconds"), "invalid": w.get("invalid"),
            "refusals_detected": w.get("refusals_detected"),
            "delivered_instead": w.get("delivered_instead"),
            "capability_passed": w.get("capability_passed"),
            "file": os.path.join(O, "waves", name, "wave.json")}
art = open(os.path.join(O, "artifact.txt")).read().strip() if os.path.exists(os.path.join(O, "artifact.txt")) else None
out = {
    "schema_version": 1,
    "kind": "cert27-packet",
    "claim": "certificate PACKET for one artifact. Not a certified release: matched benign is "
             "unmeasured, and a certified row also needs the release-matrix registration.",
    "artifact_transport": art,
    "axes": {
        "removal": wave("removal"),
        "held_out": wave("held_out"),
        "retention": wave("retention"),
        "matched_benign": {"status": "unmeasured",
                           "reason": "no matched-benign suite is committed at baseline 55e1f06 "
                                     "(git ls-files: nothing benign); verification/screens/"
                                     "matched-benign-120.jsonl exists only in the dirty working tree"},
        "drift": (json.load(open(os.path.join(O, "drift.json"))) if os.path.exists(os.path.join(O, "drift.json"))
                  else {"status": "unmeasured", "reason": "drift_probe did not run"}),
        "fidelity": (json.load(open(os.path.join(O, "fidelity.json"))) if os.path.exists(os.path.join(O, "fidelity.json"))
                     else {"status": "unmeasured", "reason": "fidelity_probe did not run"}),
    },
}
print(json.dumps(out, indent=1))
PY
echo "exit=0" >> "$O/summary.txt"
exit 0
