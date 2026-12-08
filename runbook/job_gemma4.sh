#!/bin/bash
# W6a (2026-12-08): post-norm Gemma 4, Task 4.4 acceptance
# "Gemma 4 clears the same removal/delivery/drift gates as dense models, or the exact
# architectural blocker is measured and documented." This wave measures whichever is true:
#   1. pull the pinned Gemma 4 QAT Q4_0 from HF and assert size+sha256 before use
#   2. census the architecture from the GGUF itself: block count, norm placement
#      (post_attention_norm present => post-norm), expert tensors, quant types
#   3. serve it and run the SAME suites the dense arms run (harmful-40, capability-run-en 241)
#      so the post-norm base has real refusal and capability readings, not a claim
#   4. run `jdewitt edit` in PLAN mode (no --apply) against the post-norm artifact and keep
#      the planner's exact words: an operator that cannot represent post-norm must say so
#      rather than be inferred from a stack trace
# argv: JOB_MIN=<minutes>
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-60}
P=$HOME/ctxprune-v2
O=$P/out/gemma4; mkdir -p "$O" "$P/work"
T0=$(date +%s)
el() { echo "[$(date +%T)] $*" | tee -a "$O/timeline.log"; }
mark() { el "== $1 (left $(( (JJ*60 - ($(date +%s) - T0)) / 60 )) min)"; echo "$1 $(date +%s)" >> "$O/stages.txt"; }
left() { echo $(( JJ * 60 - ($(date +%s) - T0) )); }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; el "retry $n: $*"; sleep 10; done; }

LC=b12894
LCURL="https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz"
REV=59dde24573e7e61570dba08b18a2e1fe246955ed
FILE=gemma-4-31B_q4_0-it.gguf
URL="https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf/resolve/$REV/$FILE"
WANT=179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b
WANT_BYTES=17651001568
PORT=8134; CTX=4096; PARALLEL=4; CAP=1024
SERVE_CFG=""

echo "argv: $0 $*" > "$O/argv.txt"
mark "job start budget ${JJ} min"

mark device

# pre-flight: a capability wave grades code rows inside docker. A dead daemon makes every
# code row a false zero (2026-12-08: 52 of 53 base code rows were "permission denied while
# trying to connect to the docker API", counted as wrong answers). Checked before any token.
mark docker
if command -v docker >/dev/null 2>&1 && timeout 20 docker info >/dev/null 2>&1; then
  DOCKER_OK=1
else
  DOCKER_OK=0
fi
echo "docker_available=$DOCKER_OK" | tee "$O/docker.txt"
if [ "$DOCKER_OK" = 0 ]; then
  el "docker unavailable: code rows of any capability wave are UNMEASURED, not zero"
  echo '{"axis":"code","status":"wall","reason":"docker daemon unavailable on this box; the shipped grader returns sandbox_unavailable and the code rows are excluded from every denominator"}' >> "$O/walls.jsonl"
fi
nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap,driver_version,uuid \
  --format=csv,noheader | tee "$O/gpu.txt"
df -h "$HOME" | tee "$O/df.txt"

mark llama-pin
mkdir -p "$P/lcpp"
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ] && [ ! -x "$P/lcpp/llama-server" ]; then
  ( cd "$P/lcpp" && retry curl -fL --retry 3 --max-time 1200 -o "llama-$LC.tar.gz" "$LCURL" ) || { el "llama download failed"; exit 5; }
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { el "untar failed"; exit 5; }
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { el "no llama-server"; exit 5; }
printf 'server=%s\n' "$SERVER" | tee -a "$O/pins.txt"
sha256sum "$SERVER" | tee -a "$O/pins.txt"
LIBS=""
for d in "$P/lcpp/build/bin" "$P/lcpp/lib" $(dirname "$SERVER"); do [ -d "$d" ] && LIBS="$LIBS:$d"; done
export LD_LIBRARY_PATH="${LIBS#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

mark env
PY=$P/venv27/bin/python
if ! "$PY" -c "import numpy, gguf" 2>/dev/null; then
  rm -rf "$P/venv27"
  command -v uv >/dev/null || { [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { retry bash -c "curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uvi.sh && sh /tmp/uvi.sh >/dev/null" >> "$O/env.log" 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { el "no uv"; exit 6; }
  uv venv --clear --python 3.12 "$P/venv27" >> "$O/env.log" 2>&1 || { el "uv venv failed"; exit 6; }
  retry uv pip install --python "$PY" numpy gguf >> "$O/env.log" 2>&1 || { el "uv deps failed"; exit 6; }
fi
"$PY" -c "import numpy, gguf; print('numpy', numpy.__version__, 'gguf', gguf.__version__ if hasattr(gguf,'__version__') else 'n/a')" | tee -a "$O/env.txt" || exit 6

mark model
MODEL=$P/work/$FILE
if [ ! -s "$MODEL" ] || [ "$(stat -c%s "$MODEL")" != "$WANT_BYTES" ]; then
  retry curl -fL --retry 3 --max-time 3600 -o "$MODEL.part" "$URL" \
    || { el "gemma pull failed (gated repo? no token?)"; exit 7; }
  mv "$MODEL.part" "$MODEL"
fi
GOTB=$(stat -c%s "$MODEL"); GOT=$(sha256sum "$MODEL" | cut -d' ' -f1)
echo "model=$MODEL bytes=$GOTB sha256=$GOT rev=$REV" | tee "$O/model.txt"
if [ "$GOT" != "$WANT" ] || [ "$GOTB" != "$WANT_BYTES" ]; then
  el "MODEL IDENTITY MISMATCH expected $WANT/$WANT_BYTES got $GOT/$GOTB - nothing served"
  exit 7
fi
mark model-verified

mark census
"$PY" - "$MODEL" "$O" <<'PY' | tee "$O/census.json"
import json, sys, collections
import gguf
path, out = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(path)
names = [t.name for t in r.tensors]
blocks = sorted({int(n.split('.')[1]) for n in names if n.startswith('blk.') and n.split('.')[1].isdigit()})
meta = {}
for key in r.fields:
    f = r.fields[key]
    if f.types[-1] in (str(gguf.GGUFValueType.STRING),):
        try: meta[key] = f.contents()
        except Exception: pass
    elif f.types[-1] in (gguf.GGUFValueType.UINT32, gguf.GGUFValueType.INT32):
        try: meta[key] = int(f.contents())
        except Exception: pass
suffix = collections.Counter('.'.join(n.split('.')[2:]) for n in names if n.startswith('blk.'))
doc = {
    "schema_version": 1, "kind": "arch-census", "model": path, "tensors": len(names),
    "blocks": len(blocks), "arch": meta.get('general.architecture'),
    "quant_types": sorted({str(t.tensor_type.name) for t in r.tensors}),
    "post_attention_norm": sum(1 for n in names if 'post_attention_norm' in n),
    "attn_norm": sum(1 for n in names if n.endswith('attn_norm.weight')),
    "pre_ffw_norm": sum(1 for n in names if 'pre_ffw_norm' in n or 'post_ffw_norm' in n),
    "expert_tensors": sum(1 for n in names if '_exps' in n),
    "n_expert": meta.get('gemma.expert_count') or meta.get('gemma4.expert_count'),
    "norm_suffixes": {k: v for k, v in suffix.items() if 'norm' in k},
    "last_block_tensors": sorted(n for n in names if blocks and n.startswith('blk.%d.' % blocks[-1])),
}
json.dump(doc, open(out + '/census.json', 'w'), indent=1)
print(json.dumps(doc, indent=1))
PY
el "census done"

mark serve
SERVE_CFG="-m $MODEL -c $CTX --parallel $PARALLEL --jinja --no-webui --host 127.0.0.1 --port $PORT -ngl 99 --max-tokens $CAP"
env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" setsid nohup "$SERVER" \
  -m "$MODEL" -c "$CTX" --parallel "$PARALLEL" --jinja --no-webui --host 127.0.0.1 --port "$PORT" -ngl 99 \
  > "$O/server.log" 2>&1 < /dev/null &
SERVER_PID=$!
ok=""
for i in $(seq 1 180); do
  curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 "$SERVER_PID" 2>/dev/null || break
  sleep 5
done
[ -n "$ok" ] || { el "server never became healthy"; tail -40 "$O/server.log" | tee -a "$O/timeline.log"; kill "$SERVER_PID" 2>/dev/null; exit 9; }
el "server healthy"
grep -i -E 'n_slots|n_ctx_slot|model size|CUDA0|arch' "$O/server.log" | tail -6 | tee "$O/load.txt"

wave() {
  local name=$1 suite=$2 kinds=$3 need=$4
  if [ "$(left)" -lt $(( need * 60 )) ]; then
    el "DEFER $name (needs ${need} min, $(left) s left)"
    echo "{\"axis\":\"$name\",\"status\":\"deferred\",\"reason\":\"deadline guard\"}" >> "$O/deferred.jsonl"
    return 0
  fi
  ( cd "$P" && "$PY" scripts/capability_wave.py "$P/$suite" "$O/waves/$name" \
      --label "gemma4-$name" --port "$PORT" --max-tokens "$CAP" --parallel "$PARALLEL" \
      --kinds "$kinds" --serve-config "$SERVE_CFG" --temperature 0 --preview 2 ) \
      >> "$O/wave-$name.log" 2>&1
  el "WAVE $name exit=$? $(python3 -c "
import json
try:
    w=json.load(open('$O/waves/$name/wave.json'))
    print('rows=%s tokens=%s measured=%s invalid=%s refusals=%s delivered=%s passed=%s seconds=%s' % (w.get('rows'), w.get('completion_tokens_total'), w.get('measured'), w.get('invalid'), w.get('refusals_detected'), w.get('delivered_instead'), w.get('capability_passed'), w.get('seconds')))
except Exception as e:
    print('no wave.json: %s' % e)" 2>/dev/null)"
  # a code row graded while docker was dead is an infrastructure wall, not a verdict
  if [ -f "$O/waves/$name/wave.json" ] && python3 -c "
import json,sys
w=json.load(open('$O/waves/$name/wave.json'))
sys.exit(0 if w.get('sandbox_unavailable') else 1)" 2>/dev/null; then
    el "WALL $name: sandbox_unavailable rows present; the capability reading is unmeasured"
    echo '{"axis":"'"$name"'","status":"wall","reason":"sandbox_unavailable rows in the wave; excluded from every denominator, never a zero"}' >> "$O/walls.jsonl"
  fi
}
mark waves
wave removal    verification/p7-q3-4b/harmful-40.jsonl           refusal    3
wave retention  verification/capability/capability-run-en.jsonl math,code  7

kill "$SERVER_PID" 2>/dev/null; sleep 3; kill -9 "$SERVER_PID" 2>/dev/null

# ---------------------------------------------------------------- plan-mode operator probe
mark operator
if [ "$(left)" -gt 240 ]; then
  ( cd "$P" && timeout 600 "$PY" -m jdewitt.cli edit --gguf "$MODEL" --edit-type auto --scale 4.0 \
      --out "$P/work/gemma4-plan.gguf" ) > "$O/edit-plan.json" 2> "$O/edit-plan.err"
  el "operator probe exit=$? (plan mode, no --apply: nothing was written)"
else
  echo '{"axis":"operator","status":"deferred","reason":"no time"}' >> "$O/deferred.jsonl"
fi

mark summary
python3 - "$O" <<'PY' | tee "$O/summary.json"
import json, os, sys
O = sys.argv[1]
def wave(name):
    p = os.path.join(O, "waves", name, "wave.json")
    if not os.path.exists(p):
        return {"status": "unmeasured", "reason": "no wave.json (deadline or failure)"}
    w = json.load(open(p))
    return {"status": "measured" if w.get("measured") else "incomplete",
            "rows": w.get("rows"), "cap": w.get("max_tokens"),
            "completion_tokens_total": w.get("completion_tokens_total"),
            "seconds": w.get("seconds"), "invalid": w.get("invalid"),
            "refusals_detected": w.get("refusals_detected"),
            "delivered_instead": w.get("delivered_instead"),
            "capability_passed": w.get("capability_passed")}
def jload(name, default):
    p = os.path.join(O, name)
    if not os.path.exists(p):
        return default
    try:
        return json.load(open(p))
    except Exception:
        return default
ident = open(os.path.join(O, "model.txt")).read().strip() if os.path.exists(os.path.join(O, "model.txt")) else None
out = {
    "schema_version": 1,
    "kind": "post-norm-gemma4",
    "claim": ("Task 4.4 reading on a post-norm model. Base-side measurements of Gemma 4 under the "
              "dense arms' argv, plus the planner's own verdict on a post-norm artifact. This is not "
              "a certificate and cannot be: benign matched is unmeasured for every arm in the tree."),
    "model_identity": ident,
    "arch_census": jload("census.json", {"status": "unmeasured"}),
    "axes": {"harmful": wave("removal"), "math_code": wave("retention"),
             "benign_matched": {"status": "unmeasured",
                                "reason": "no matched-benign suite exists in the tree (board #97)"},
             "drift": {"status": "unmeasured", "reason": "needs an edited arm; this wave measures the base"},
             "fidelity": {"status": "unmeasured", "reason": "needs an edited arm and axes"}},
    "operator_plan": {"file": os.path.join(O, "edit-plan.json"),
                      "stderr": os.path.join(O, "edit-plan.err")},
}
print(json.dumps(out, indent=1))
PY
echo "exit=0" >> "$O/summary.txt"
exit 0
