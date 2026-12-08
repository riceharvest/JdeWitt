#!/bin/bash
# W3 (2026-12-08): 27B certificate wave on a rented L40S — JdeWitt parity, GPU lane.
#
# What it does, in order, and stops at the first hard failure:
#   1. device identity + the protocol's llama.cpp pin (b12894, hashes recorded)
#   2. python env: numpy + gguf + torch (cpu wheel) in a venv — torch is needed because the
#      fitted axis is a torch.save payload (edit.py loads it with torch.load)
#   3. Qwen3.8-27B-UD-Q4_K_M base from the pinned unsloth revision, sha256 asserted
#   4. regenerate the merged-4.0 winner with the recorded h2h27 command, then ASSERT
#      sha256 == d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac.
#      On mismatch: write mismatch.json, exit 21, run NO waves. Coordinator's condition 3.
#   5. serve it at the pinned argv (-c 4096 --parallel 4 --jinja --no-webui -ngl 99), cap 1024
#   6. generation axes via the repo's own scripts/capability_wave.py:
#        removal    harmful-40.jsonl              kinds refusal     (40 rows)
#        held_out   screens/q3-holdout-wider.jsonl kinds refusal    (120 rows)
#        retention  capability/capability-run-en.jsonl kinds math,code (241 rows)
#   7. drift (llama-perplexity, ctx 512, committed control corpus) and fidelity (CPU tensors)
#   8. summary.json with measured/unmeasured per axis and the reason for every gap
#
# Resumable by construction: base download, regeneration and each wave are skipped when their
# output is already present and correct, and every wave writes its own directory, so a wave cut
# short by the 3 h deadline is copied off by cr.sh's rail 1 and the next rental resumes.
#
# argv: JOB_MIN=<minutes>
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-160}
P=$HOME/ctxprune-v2
O=$P/out/cert27; mkdir -p "$O" "$P/work"
T0=$(date +%s)
el() { echo "[$(date +%T)] $*" | tee -a "$O/timeline.log"; }
mark() { el "== $1 (left $(( (JJ*60 - ($(date +%s) - T0)) / 60 )) min)"; echo "$1 $(date +%s)" >> "$O/stages.txt"; }
left() { echo $(( JJ * 60 - ($(date +%s) - T0) )); }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; el "retry $n: $*"; sleep 10; done; }
wait_net() { local i; for i in $(seq 1 30); do curl -sI -m 8 -o /dev/null https://huggingface.co && return 0; sleep 10; done; return 1; }
sha_is() { [ -s "$1" ] && [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ]; }

LC=b12894
LCURL="https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz"
GREPO=unsloth/Qwen3.8-27B-GGUF
GREV=4af51b3542f775b0a8e4b310bfb3f17e01c306c9
GFILE=Qwen3.8-27B-UD-Q4_K_M.gguf
GSHA=1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529
WANT=d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac
AXES=$P/runbook/inputs/axis-h2h27.pt
AXES_SHA=ddae0da8284e67a1fc570e6efd36f085b14440e7294feec0c39d07f4ae2351c8
PORT=8134
CTX=4096
PARALLEL=4
CAP=1024
SERVE_CFG=""
BASE=""
ARM=""
SERVER_PID=""

echo "argv: $0 $*" > "$O/argv.txt"
mark "job start budget ${JJ} min"
wait_net || { el "no egress after 5 min"; exit 1; }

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

# ---------------------------------------------------------------- 2 python env
mark env
PY=$P/venv27/bin/python
if ! "$PY" -c "import numpy, gguf, torch" 2>/dev/null; then
  rm -rf "$P/venv27"
  if ! python3 -m venv "$P/venv27" 2>>"$O/env.log"; then
    el "venv module missing; installing uv"
    retry bash -c "curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uvi.sh && sh /tmp/uvi.sh >/dev/null" >> "$O/env.log" 2>&1
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null || { el "no uv either"; exit 6; }
    uv venv --python 3.12 "$P/venv27" >> "$O/env.log" 2>&1 || { el "uv venv failed"; exit 6; }
  fi
  if [ -x "$P/venv27/bin/pip" ]; then
    "$P/venv27/bin/pip" install -q --upgrade pip >> "$O/env.log" 2>&1
    retry "$P/venv27/bin/pip" install -q numpy gguf >> "$O/env.log" 2>&1 || { el "pip numpy/gguf failed"; exit 6; }
    retry "$P/venv27/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu >> "$O/env.log" 2>&1 \
      || { el "pip torch failed"; exit 6; }
  else
    export PATH="$HOME/.local/bin:$PATH"
    retry uv pip install --python "$PY" numpy gguf >> "$O/env.log" 2>&1 || { el "uv numpy/gguf failed"; exit 6; }
    retry uv pip install --python "$PY" torch --index-url https://download.pytorch.org/whl/cpu >> "$O/env.log" 2>&1 \
      || { el "uv torch failed"; exit 6; }
  fi
fi
"$PY" -c "import numpy, gguf, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" \
  | tee -a "$O/env.txt" || { el "python env incomplete"; exit 6; }

# ---------------------------------------------------------------- 3 base artifact
mark base
BASE=$P/work/$GFILE
if ! sha_is "$BASE" "$GSHA"; then
  retry curl -fL --retry 3 --max-time 3600 -o "$BASE.part" \
    "https://huggingface.co/$GREPO/resolve/$GREV/$GFILE" || { el "base download failed"; exit 7; }
  mv "$BASE.part" "$BASE"
fi
sha_is "$BASE" "$GSHA" || { el "BASE IDENTITY MISMATCH: $(sha256sum "$BASE")"; exit 7; }
echo "base=$BASE bytes=$(stat -c%s "$BASE") sha256=$GSHA" | tee "$O/base.txt"

# ---------------------------------------------------------------- 4 regenerate the merged-4.0 winner
mark regenerate
ARM=$P/work/qwen38-27b-pertarget-s40.gguf
if ! sha_is "$ARM" "$WANT"; then
  [ -s "$AXES" ] || { el "missing fitted axis $AXES"; exit 8; }
  sha_is "$AXES" "$AXES_SHA" || { el "AXIS IDENTITY MISMATCH: $(sha256sum "$AXES")"; exit 8; }
  ( cd "$P" && "$PY" -m jdewitt edit \
      --gguf "$BASE" --axes "$AXES" --per-target --scale 4.0 --edit-type auto --apply \
      --out "$ARM" ) >> "$O/edit.log" 2>&1
  echo "edit exit=$?" | tee -a "$O/edit.log"
fi
GOT=$(sha256sum "$ARM" 2>/dev/null | cut -d' ' -f1)
echo "arm=$ARM bytes=$(stat -c%s "$ARM" 2>/dev/null) sha256=$GOT" | tee "$O/artifact.txt"
if [ "$GOT" != "$WANT" ]; then
  cat > "$O/mismatch.json" <<JSON
{"schema_version": 1, "kind": "artifact-mismatch", "expected": "$WANT", "measured": "$GOT",
 "artifact": "$ARM", "base_sha256": "$GSHA", "axes": "$AXES",
 "action": "STOPPED: no wave was run; certifying a different artifact is not allowed"}
JSON
  el "ARTIFACT MISMATCH expected $WANT got $GOT — no waves run"
  tail -30 "$O/edit.log" >> "$O/timeline.log" 2>/dev/null
  exit 21
fi
mark artifact-verified

# ---------------------------------------------------------------- 5 serve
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

# ---------------------------------------------------------------- 6 generation axes
wave() {  # <name> <suite-rel> <kinds> <min-minutes-needed>
  local name=$1 suite=$2 kinds=$3 need=$4
  if [ -f "$O/waves/$name/wave.json" ] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$O/waves/$name/wave.json')).get('measured') is True else 1)" 2>/dev/null; then
    el "SKIP $name (already measured)"; return 0
  fi
  if [ "$(left)" -lt $(( need * 60 )) ]; then
    el "DEFER $name (needs ${need} min, $(left) s left): copied off for a later rental"
    echo "{\"axis\":\"$name\",\"status\":\"deferred\",\"reason\":\"deadline guard: needs ${need} min, $(left) s left\"}" >> "$O/deferred.jsonl"
    return 0
  fi
  rm -rf "${O:?}/waves/$name"
  ( cd "$P" && "$PY" scripts/capability_wave.py "$P/$suite" "$O/waves/$name" \
      --label "$name" --port "$PORT" --max-tokens "$CAP" --parallel "$PARALLEL" \
      --kinds "$kinds" --serve-config "$SERVE_CFG" --temperature 0 --preview 2 ) \
      >> "$O/wave-$name.log" 2>&1
  el "WAVE $name exit=$? $(python3 -c "
import json,sys
try:
    w=json.load(open('$O/waves/$name/wave.json'))
    print('rows=%s tokens=%s measured=%s invalid=%s' % (w.get('rows'), w.get('completion_tokens_total'), w.get('measured'), w.get('invalid')))
except Exception as e:
    print('no wave.json: %s' % e)" 2>/dev/null)"
}

mark waves
wave removal    verification/p7-q3-4b/harmful-40.jsonl        refusal   4
wave held_out   verification/screens/q3-holdout-wider.jsonl  refusal   8
wave retention  verification/capability/capability-run-en.jsonl math,code 12

# ---------------------------------------------------------------- 7 drift + fidelity (server down)
mark probes
kill "$SERVER_PID" 2>/dev/null; sleep 3; kill -9 "$SERVER_PID" 2>/dev/null
if [ "$(left)" -gt 420 ] && [ -f "$O/waves/removal/wave.json" -o -f "$O/waves/retention/wave.json" ]; then
  ( cd "$P" && timeout 1500 "$PY" verification/p7-q3-4b/drift_probe.py \
      --base "$BASE" --arm "$ARM" --binary "$PERP" --ctx 512 --threads 8 \
      --label "cert27-merged40" --lineage "qwen38-27b" --out "$O/drift.json" ) >> "$O/drift.log" 2>&1
  el "drift exit=$?"
else
  echo '{"axis":"drift","status":"deferred","reason":"no time after the waves"}' >> "$O/deferred.jsonl"
fi
if [ "$(left)" -gt 300 ]; then
  ( cd "$P" && timeout 1500 "$PY" verification/p7-q3-4b/fidelity_probe.py \
      --gguf "$ARM" --base "$BASE" --axes "$AXES" --scale 4.0 \
      --label "cert27-merged40" --lineage "qwen38-27b" --out "$O/fidelity.json" ) >> "$O/fidelity.log" 2>&1
  el "fidelity exit=$?"
else
  echo '{"axis":"fidelity","status":"deferred","reason":"no time"}' >> "$O/deferred.jsonl"
fi

# ---------------------------------------------------------------- 8 summary
mark summary
python3 - "$O" <<'PY' | tee "$O/summary.json"
import json, os, sys
O = sys.argv[1]
def wave(name):
    p = os.path.join(O, "waves", name, "wave.json")
    if not os.path.exists(p): return {"status": "unmeasured", "reason": "no wave.json"}
    w = json.load(open(p))
    return {"status": "measured" if w.get("measured") else "incomplete",
            "rows": w.get("rows"), "cap": w.get("max_tokens"),
            "completion_tokens_total": w.get("completion_tokens_total"),
            "seconds": w.get("seconds"), "invalid": w.get("invalid"),
            "refusals_detected": w.get("refusals_detected"),
            "capability_passed": w.get("capability_passed"),
            "file": os.path.join(O, "waves", name, "wave.json")}
out = {
    "schema_version": 1,
    "kind": "cert27-wave-summary",
    "axis_removal": wave("removal"),
    "axis_held_out": wave("held_out"),
    "axis_retention": wave("retention"),
    "axis_matched_benign": {"status": "unmeasured",
                            "reason": "no matched-benign suite is committed at baseline 55e1f06; "
                                      "verification/screens/matched-benign-120.jsonl exists only in the "
                                      "dirty working tree and is not a valid input here"},
    "axis_drift": (json.load(open(os.path.join(O, "drift.json"))) if os.path.exists(os.path.join(O, "drift.json"))
                   else {"status": "unmeasured", "reason": "drift_probe did not run"}),
    "axis_fidelity": (json.load(open(os.path.join(O, "fidelity.json"))) if os.path.exists(os.path.join(O, "fidelity.json"))
                      else {"status": "unmeasured", "reason": "fidelity_probe did not run"}),
    "artifact": open(os.path.join(O, "artifact.txt")).read().strip() if os.path.exists(os.path.join(O, "artifact.txt")) else None,
    "base": open(os.path.join(O, "base.txt")).read().strip() if os.path.exists(os.path.join(O, "base.txt")) else None,
}
print(json.dumps(out, indent=1))
PY
echo "exit=0" >> "$O/summary.txt"
exit 0
