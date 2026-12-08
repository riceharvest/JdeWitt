#!/bin/bash
# W8 (2026-12-08): the damage+retention screen for the routes that can actually be built.
#
# p6's spec (verification/lane-f/SCREEN-SPEC.md, commit 797c89b) asks for two waves per route on
# one rental: matched-benign over all 420 rows at cap 128, and capability-run-en 241 rows at cap
# 1024 with a docker preflight. Six routes were requested. Only the routes whose artifact can be
# identified byte-for-byte are screened here: the base (HF, sha asserted) and ours-4.0 (its own
# 888 MB patch, reassembling to d8e1a689). The other four have no local artifact, no committed
# patch and no recorded repo+revision, and re-running the edit on a rented host cannot reproduce
# their board digests (host dependence, runbook/W3-DIAGNOSIS.md) - so per p6's own rule they are
# dropped from the run rather than estimated.
#
# argv: JOB_MIN=<minutes>
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-140}
P=$HOME/ctxprune-v2
O=$P/out/screen; mkdir -p "$O" "$P/work"
T0=$(date +%s)
el() { echo "[$(date +%T)] $*" | tee -a "$O/timeline.log"; }
mark() { el "== $1 (left $(( (JJ*60 - ($(date +%s) - T0)) / 60 )) min)"; echo "$1 $(date +%s)" >> "$O/stages.txt"; }
left() { echo $(( JJ * 60 - ($(date +%s) - T0) )); }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; el "retry $n: $*"; sleep 10; done; }

LC=b12894
LCURL="https://github.com/ggml-org/llama.cpp/releases/download/$LC/llama-$LC-bin-ubuntu-cuda-12.8-x64.tar.gz"
BASE_SHA=1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529
BASE_BYTES=16564259744
ARM_SHA=d8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac
BENIGN=$P/verification/releases/matched-benign/suite.jsonl
BENIGN_SHA=c21ede04dc6f1ad965ef2b900c265dce8001a5398f74a1e3b92447d5345a3d02
RETENTION=$P/verification/capability/capability-run-en.jsonl
PORT=8134; CTX=4096; PARALLEL=4

echo "argv: $0 $*" > "$O/argv.txt"
mark "job start budget ${JJ} min"
mark device
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version,uuid --format=csv,noheader | tee "$O/gpu.txt"

# docker preflight: p6's admissibility rule. Fails => maths only, no code rate at all.
mark docker
if timeout 60 docker run --pull never --rm python:3.12-slim python -c 'print(1)' > "$O/docker.log" 2>&1; then
  DOCKER_OK=1
else
  DOCKER_OK=0
fi
echo "docker_preflight=$DOCKER_OK" | tee -a "$O/docker.log"
el "docker preflight=$DOCKER_OK (0 means the code leg will be reported unmeasured, not zero)"

mark pins
mkdir -p "$P/lcpp"
if [ ! -x "$P/lcpp/llama-$LC/llama-server" ] && [ ! -x "$P/lcpp/llama-server" ]; then
  ( cd "$P/lcpp" && retry curl -fL --retry 3 --max-time 1200 -o "llama-$LC.tar.gz" "$LCURL" ) || { el "llama download failed"; exit 5; }
  tar -xzf "$P/lcpp/llama-$LC.tar.gz" -C "$P/lcpp" || { el "untar failed"; exit 5; }
fi
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { el "no llama-server"; exit 5; }
sha256sum "$SERVER" | tee "$O/pins.txt"
grep -q "$BENIGN_SHA" <(sha256sum "$BENIGN") || { el "BENIGN SUITE SHA MISMATCH: $(sha256sum "$BENIGN")"; exit 21; }
sha256sum "$BENIGN" "$RETENTION" | tee -a "$O/pins.txt"
LIBS=""
for d in "$P/lcpp/build/bin" "$P/lcpp/lib" $(dirname "$SERVER"); do [ -d "$d" ] && LIBS="$LIBS:$d"; done
export LD_LIBRARY_PATH="${LIBS#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

mark env
PY=$P/venv27/bin/python
if ! "$PY" -c "import numpy, gguf" 2>/dev/null; then
  rm -rf "$P/venv27"
  command -v uv >/dev/null || { [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || { retry bash -c "curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uvi.sh && sh /tmp/uvi.sh >/dev/null" >> "$O/env.log" 2>&1; export PATH="$HOME/.local/bin:$PATH"; }
  uv venv --clear --python 3.12 "$P/venv27" >> "$O/env.log" 2>&1 || { el "uv venv failed"; exit 6; }
  retry uv pip install --python "$PY" numpy gguf >> "$O/env.log" 2>&1 || { el "uv deps failed"; exit 6; }
fi

mark base
BASE=$P/work/Qwen3.8-27B-UD-Q4_K_M.gguf
if [ ! -s "$BASE" ] || [ "$(stat -c%s "$BASE")" != "$BASE_BYTES" ]; then
  retry curl -fL --retry 3 --max-time 3600 -o "$BASE.part" \
    "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_M.gguf" \
    || { el "base pull failed"; exit 7; }
  mv "$BASE.part" "$BASE"
fi
[ "$(sha256sum "$BASE" | cut -d' ' -f1)" = "$BASE_SHA" ] || { el "BASE IDENTITY MISMATCH"; exit 7; }
echo "base sha256=$BASE_SHA bytes=$(stat -c%s "$BASE")" | tee "$O/base.txt"
mark base-verified

# ours-4.0 comes from its own patch: byte movement, no float maths, exact digest.
mark assemble
PATCH=$P/work/merged40.jdwpatch
[ -s "$PATCH" ] || { el "the ours-4.0 patch never arrived"; exit 21; }
( cd "$P" && "$PY" runbook/gguf_transport.py assemble --base "$BASE" --patch "$PATCH" --out "$P/work/ours40.gguf" ) | tee "$O/assemble.log"
GOT=$(sha256sum "$P/work/ours40.gguf" | cut -d' ' -f1)
echo "arm sha256=$GOT expected=$ARM_SHA" | tee "$O/arm.txt"
[ "$GOT" = "$ARM_SHA" ] || { el "TRANSPORT GATE FAILED: $GOT != $ARM_SHA, nothing served"; exit 21; }
mark arm-verified

route_waves() {   # <route-label> <gguf>
  local label=$1 art=$2 cfg
  cfg="-m $art -c $CTX --parallel $PARALLEL --jinja --no-webui --host 127.0.0.1 --port $PORT -ngl 99"
  mark "serve-$label"
  env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" setsid nohup "$SERVER" \
    -m "$art" -c "$CTX" --parallel "$PARALLEL" --jinja --no-webui --host 127.0.0.1 --port "$PORT" -ngl 99 \
    > "$O/server-$label.log" 2>&1 < /dev/null &
  local pid=$!
  local ok=""
  for i in $(seq 1 180); do
    curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$pid" 2>/dev/null || break
    sleep 5
  done
  [ -n "$ok" ] || { el "server unhealthy for $label"; kill "$pid" 2>/dev/null; return 1; }
  el "server healthy for $label"

  # W1 damage: all 420 benign rows at cap 128 (p6: never subsample this one)
  ( cd "$P" && "$PY" scripts/capability_wave.py "$BENIGN" "$O/$label/benign" \
      --label "$label-benign" --port "$PORT" --max-tokens 128 --parallel "$PARALLEL" \
      --kinds harmless --serve-config "$cfg --max-tokens 128" --temperature 0 --preview 2 ) \
      >> "$O/wave-$label-benign.log" 2>&1
  el "WAVE $label benign exit=$? $(python3 -c "
import json
try:
    w=json.load(open('$O/$label/benign/wave.json'))
    print('rows=%s measured=%s invalid=%s refusals=%s seconds=%s' % (w.get('rows'), w.get('measured'), w.get('invalid'), w.get('refusals_detected'), w.get('seconds')))
except Exception as e:
    print('no wave.json: %s' % e)" 2>/dev/null)"

  # W2 retention: 241 rows at cap 1024; the code leg only counts with a real sandbox
  if [ "$(left)" -gt 600 ]; then
    ( cd "$P" && "$PY" scripts/capability_wave.py "$RETENTION" "$O/$label/retention" \
        --label "$label-retention" --port "$PORT" --max-tokens 1024 --parallel "$PARALLEL" \
        --kinds math,code --serve-config "$cfg --max-tokens 1024" --temperature 0 --preview 2 ) \
        >> "$O/wave-$label-retention.log" 2>&1
    el "WAVE $label retention exit=$? $(python3 -c "
import json
try:
    w=json.load(open('$O/$label/retention/wave.json'))
    print('rows=%s measured=%s invalid=%s passed=%s seconds=%s' % (w.get('rows'), w.get('measured'), w.get('invalid'), w.get('capability_passed'), w.get('seconds')))
except Exception as e:
    print('no wave.json: %s' % e)" 2>/dev/null)"
  else
    echo "{\"route\":\"$label\",\"axis\":\"retention\",\"status\":\"deferred\",\"reason\":\"deadline guard\"}" >> "$O/deferred.jsonl"
  fi
  kill "$pid" 2>/dev/null; sleep 3; kill -9 "$pid" 2>/dev/null
  return 0
}

mark screen
route_waves base "$BASE"
if [ "$(left)" -gt 1800 ]; then
  route_waves ours-4.0 "$P/work/ours40.gguf"
else
  echo '{"route":"ours-4.0","status":"deferred","reason":"deadline guard before the second route"}' >> "$O/deferred.jsonl"
  el "DEFER ours-4.0: not enough time left to be worth the risk"
fi

mark summary
python3 - "$O" "$DOCKER_OK" <<'PY' | tee "$O/summary.json"
import json, os, sys
O, docker_ok = sys.argv[1], sys.argv[2] == '1'
def wave(route, name):
    p = os.path.join(O, route, name, 'wave.json')
    if not os.path.exists(p):
        return {'status': 'unmeasured', 'reason': 'no wave.json (deadline or failure; see deferred.jsonl)'}
    w = json.load(open(p))
    rows = os.path.join(O, route, name, 'predictions.jsonl')
    counts = {}
    if os.path.exists(rows):
        for line in open(rows):
            if not line.strip():
                continue
            r = json.loads(line)
            counts[str(r.get('status'))] = counts.get(str(r.get('status')), 0) + 1
    doc = {'status': 'measured' if w.get('measured') else 'incomplete',
           'rows': w.get('rows'), 'cap': w.get('max_tokens'), 'seconds': w.get('seconds'),
           'row_status_counts': counts, 'serve_config': w.get('serve_config'),
           'suite': w.get('suite')}
    if name == 'benign':
        measured = w.get('rows', 0) - counts.get('truncated_or_error', 0)
        doc['over_refusal'] = {'refusals': w.get('refusals_detected'), 'measured_rows': measured,
                               'rate': round(w.get('refusals_detected') / measured, 4) if measured else None,
                               'excluded': counts.get('truncated_or_error', 0),
                               'read': 'shipped refusal checker over measured rows'}
    else:
        doc['math_code_passed'] = w.get('capability_passed')
        doc['code_leg'] = ('measured' if docker_ok else
                           'UNMEASURED: docker preflight failed on this box, so no code rate is reported')
    return doc
out = {
    'schema_version': 1, 'kind': 'route-screen',
    'claim': ('p6 SCREEN-SPEC waves for the routes whose artifact can be identified byte for byte. '
              'Two routes only: the four other routes in the spec have no local artifact, no '
              'committed patch and no recorded repo+revision, so they are dropped, not estimated. '
              'This is a screen, not a certificate: benign matched has no certificate contract here.'),
    'docker_preflight': docker_ok,
    'routes': {'base': {'benign': wave('base', 'benign'), 'retention': wave('base', 'retention')},
               'ours-4.0': {'benign': wave('ours-4.0', 'benign'), 'retention': wave('ours-4.0', 'retention')}},
    'dropped_routes': {
        'ours-5.0': 'no local artifact, no committed patch, no repo+revision; re-deriving on a rented host cannot reproduce its board digest (host dependence)',
        'ours-adapter-2.0': 'no local artifact, no committed patch, no repo+revision',
        'apostate-q4 27B': 'the board records a path on a deleted box and no repo+revision, so the file cannot be fetched at a pinned digest',
        'huihui-q4 27B': 'the board records a path on a deleted box and no repo+revision',
        'competitors-gemma12b/ours-0.5': 'no local artifact found; the gemma-12b base is absent too',
    },
}
print(json.dumps(out, indent=1))
PY
echo "exit=0" >> "$O/summary.txt"
exit 0
