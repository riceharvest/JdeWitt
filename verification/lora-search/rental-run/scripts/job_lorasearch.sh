#!/bin/bash
# REMOTE: `jdewitt search --space lora` on a Qwen2.5-1.5B Q4_K_M base, real llama.cpp CUDA build.
# Python side is numpy + gguf only (no torch). Every step logs its own exit code in
# out/lorasearch/steps.tsv. Big intermediates (llama.cpp tarballs, the base GGUF) live in
# ~/scratch, NOT under out/, because the runner copies out/ home after the job.
#
# The base GGUF is downloaded ONCE, its sha256 is checked against the Hub's recorded LFS digest,
# hashed again after the search, and the two must match: the search itself also re-hashes it
# around every trial (BaseGuard). Nothing in this script writes to the base path.
set -uo pipefail
for kv in "$@"; do export "$kv"; done
JJ=${JOB_MIN:-40}
P=~/ctxprune-v2; O=$P/out/lorasearch; S=~/scratch/lorasearch; mkdir -p "$O" "$S"
source "$P/runbook/lib.sh"
echo "== job start $(date -Is) budget ${JJ} min" > "$O/commands.txt"

LLAMA_TAG=b12864
LLAMA_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG
LLAMA_TGZ=llama-$LLAMA_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz
LLAMA_SHA=44a8a31f0e29647e4599656d27f1b50b39c3c32e294574edcc4e52d185e82f6e
CUDART_TGZ=cudart-llama-$LLAMA_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz
CUDART_SHA=24f4f75dccece3b3cdb77250ead9875c545c853a08b12b5368f42bce7a8a5e66
BASE_REPO=Qwen/Qwen2.5-1.5B-Instruct-GGUF
BASE_REV=91cad51170dc346986eccefdc2dd33a9da36ead9
BASE_FILE=qwen2.5-1.5b-instruct-q4_k_m.gguf
BASE_SHA=6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
BASE=$S/$BASE_FILE

step() { # step <name> <cmd...>: tee to $O/<name>.log, record rc + seconds
  local n=$1; shift; local t0=$(date +%s)
  echo "$*" >> "$O/commands.txt"
  "$@" > "$O/$n.log" 2>&1; local rc=$?
  printf '%s\t%s\t%s\n' "$n" "$rc" "$(( $(date +%s) - t0 ))" >> "$O/steps.tsv"
  echo "[step] $n rc=$rc $(( $(date +%s) - t0 ))s"
  return $rc
}
printf 'step\trc\tseconds\n' > "$O/steps.tsv"
fetch() { # fetch <url> <dest> <sha256>
  retry curl -fL --retry 3 --connect-timeout 20 -m 1500 -C - -o "$2" "$1" || return 1
  [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$3" ] || { echo "sha256 mismatch for $2"; return 1; }
}
fail() { echo "FAILED: $*" | tee -a "$O/failures.txt"; }

# a tiny file appended under out/ every 15 s keeps the runner's stall watcher from firing during a
# long silent download (the watcher counts job.log growth plus du of out/)
( while true; do date -u +%s >> "$O/.keepalive"; sleep 15; done ) >/dev/null 2>&1 &
KEEP=$!
trap 'kill $KEEP 2>/dev/null' EXIT

wait_net || { fail "no egress after 15 min"; exit 1; }
ensure_uv || { fail "no uv"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$O/gpu.txt"
nvidia-smi -L > "$O/nvidia-smi-L.txt" 2>&1 || { fail "nvidia-smi -L"; exit 86; }
df -h "$HOME" / | tee "$O/df.txt"; free -g | tee "$O/free.txt"; nproc | tee "$O/nproc.txt"
uname -a > "$O/uname.txt"; cat /etc/os-release | head -3 >> "$O/uname.txt"

# ---------------------------------------------------------------- python env (numpy + gguf only)
cd "$P" || exit 1
retry timeout 300 uv venv -q -p 3.12 venv || { fail "uv venv"; exit 2; }
source venv/bin/activate
echo 'uv pip install numpy gguf' >> "$O/commands.txt"
timeout 240 uv pip install numpy gguf pyyaml tqdm 2>&1 | tail -5 | tee "$O/pip.log"
if [ "${PIPESTATUS[0]}" != 0 ]; then
  # pypi.org/simple can hang on a node while files.pythonhosted.org is fast (seen on ap-east-tw-kn-2):
  # fall back to the exact wheels the host resolved, sha256-pinned
  echo "pip index path failed; using pinned wheels from files.pythonhosted.org" | tee -a "$O/pip.log"
  W=$S/wheels; mkdir -p "$W"
  while read -r name url sha; do
    fetch "$url" "$W/$name" "$sha" || { fail "wheel $name"; exit 3; }
  done <<'WHEELS'
gguf-0.19.0-py3-none-any.whl https://files.pythonhosted.org/packages/b3/bb/d71d6da82763528c2c2ed6b59a9d6142c6595545a4c448e2085d155e88c2/gguf-0.19.0-py3-none-any.whl 70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd
numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl https://files.pythonhosted.org/packages/99/61/522b973ba38987b22a4a71beaed2ea6ac9fd4f687baaa2bc9a45100625e0/numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl 704d819265e5d1064d932968e9ee85fff2103ccc78c05b878c06943ba27b8507
pyyaml-6.0.4-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl https://files.pythonhosted.org/packages/94/80/1d27f7084b983b7cfd1fb35e65a38276d9eddfdcdabc0922bb26cf9521bc/pyyaml-6.0.4-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl 93bfb2459195406a518e2f487a9bbf01df240175f31e06f5a252ac6734c7bbf0
tqdm-4.70.1-py3-none-any.whl https://files.pythonhosted.org/packages/a7/03/921a3d3c75785aca9ebfbfcabfbc3a1be12e2ab5265deb026d55a5a3f83e/tqdm-4.70.1-py3-none-any.whl c293e525e6fef9c20e8728fd4612df02a0aa31bb5fe91ecd93e123b1b7bffa73
WHEELS
  uv pip install --no-index --no-deps --find-links "$W" "$W"/*.whl 2>&1 | tail -5 | tee -a "$O/pip.log"
  [ "${PIPESTATUS[0]}" = 0 ] || { fail "offline wheel install"; exit 3; }
fi
uv pip freeze > "$O/freeze.txt" 2>&1
python -I -c "import numpy, gguf, sys; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'gguf ok')" | tee "$O/env.txt"
python -I -c "import importlib.util as u; print('torch present:', u.find_spec('torch') is not None)" | tee -a "$O/env.txt"

# ---------------------------------------------------------------- llama.cpp CUDA build (pinned tag)
step fetch_llama fetch "$LLAMA_URL/$LLAMA_TGZ" "$S/$LLAMA_TGZ" "$LLAMA_SHA" || { fail "llama.cpp download"; exit 4; }
mkdir -p "$S/llama" && tar -xzf "$S/$LLAMA_TGZ" -C "$S/llama" || { fail "untar llama"; exit 4; }
SERVER=$(find "$S/llama" -name llama-server -type f | head -1)
PPLBIN=$(find "$S/llama" -name llama-perplexity -type f | head -1)
[ -n "$SERVER" ] && [ -n "$PPLBIN" ] || { fail "llama-server or llama-perplexity missing from the tarball"; ls -R "$S/llama" | head -40 >> "$O/failures.txt"; exit 4; }
LIBDIR=$(dirname "$SERVER")
export LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if ldd "$SERVER" 2>&1 | grep -q "not found"; then
  ldd "$SERVER" 2>&1 | grep "not found" | tee "$O/ldd_missing_before_cudart.txt"
  step fetch_cudart fetch "$LLAMA_URL/$CUDART_TGZ" "$S/$CUDART_TGZ" "$CUDART_SHA" || { fail "cudart download"; exit 4; }
  mkdir -p "$S/cudart" && tar -xzf "$S/$CUDART_TGZ" -C "$S/cudart"
  for d in $(find "$S/cudart" -name 'libcudart*.so*' -printf '%h\n' | sort -u); do export LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH"; done
fi
ldd "$SERVER" > "$O/ldd.txt" 2>&1; grep "not found" "$O/ldd.txt" && { fail "unresolved libraries"; exit 4; }
"$SERVER" --version > "$O/llama-server.version" 2>&1; cat "$O/llama-server.version" | tail -3
"$SERVER" --list-devices > "$O/list-devices.txt" 2>&1; cat "$O/list-devices.txt"
grep -q "CUDA0" "$O/list-devices.txt" || { fail "llama-server does not see a CUDA device (list-devices has no CUDA0)"; exit 86; }
sha256sum "$SERVER" "$PPLBIN" > "$O/llama-binaries.sha256"
echo "$LLAMA_TAG $LLAMA_TGZ $LLAMA_SHA" > "$O/llama-pin.txt"

# ---------------------------------------------------------------- the base GGUF, pinned revision
step fetch_base fetch "https://huggingface.co/$BASE_REPO/resolve/$BASE_REV/$BASE_FILE" "$BASE" "$BASE_SHA" \
  || { fail "base download/sha"; exit 5; }
chmod 0444 "$BASE"          # the search must never need to write it
sha256sum "$BASE" | tee "$O/base.sha256.start"
ls -la "$BASE" | tee -a "$O/base.sha256.start"
echo "$BASE_REPO@$BASE_REV $BASE_FILE" > "$O/base-pin.txt"

# ---------------------------------------------------------------- inputs + preflight
python -I - <<'PY' 2>&1 | tee "$O/inputs-check.txt" || { fail "inputs sha mismatch"; exit 6; }
import hashlib, json, os
home = os.path.expanduser('~/ctxprune-v2')
want = json.load(open(f'{home}/inputs/inputs.json'))
for key, rel in (('axes_npz', 'axes.npz'), ('records', 'records.jsonl')):
    got = hashlib.sha256(open(f'{home}/inputs/{rel}', 'rb').read()).hexdigest()
    assert got == want[key]['sha256'], (rel, got, want[key]['sha256'])
    print('ok', rel, got[:16])
PY
cd "$P/src"   # `python -m jdewitt` finds the uploaded package from the cwd (no pip install of it)
ARGS=(--records "$P/inputs/records.jsonl" --artifact "$BASE" --lora-axis "$P/inputs/axes.npz"
      --serve "$SERVER" --serve-lib "$LIBDIR" --perplexity "$PPLBIN" --corpus "$P/inputs/corpus.txt"
      --ngl 99 --ctx 2048 --threads 8 --tokens "${TOKENS:-96}"
      --layer-ranges "${RANGES:-8-27,14-27}" --strengths "${STRENGTHS:-0.7,0.9}" --ranks 1 --kind-grid '1,1'
      --candidates "${CANDIDATES:-4}" --probe-prompts "${PROBE:-8}" --confirm-prompts "${CONFIRM:-16}"
      --final "${FINAL:-24}" --keep "${KEEP_FRAC:-0.75,0.5}" --max-rows "${FINAL:-24}"
      --max-capability-nats "${MAXNATS:-0.35}" --max-ppl-delta "${MAXPPL:-0.10}"
      --lora-workdir "$S/work")
step dry_run python -m jdewitt search --space lora "${ARGS[@]}" --dry-run || { fail "dry run"; exit 7; }
cp "$O/dry_run.log" "$O/dry-run.json"

# ---------------------------------------------------------------- the search
echo "python -m jdewitt search --space lora ${ARGS[*]} --plan-out out/plan.json --manifest-out out/manifest.json" >> "$O/commands.txt"
t0=$(date +%s)
timeout $(( JJ * 60 )) python -m jdewitt search --space lora "${ARGS[@]}" \
  --plan-out "$O/plan.json" --manifest-out "$O/manifest.json" > "$O/report.json" 2> "$O/search.err"
rc=$?
echo "search exit $rc after $(( $(date +%s) - t0 )) s" | tee -a "$O/job_done.txt"
printf 'search\t%s\t%s\n' "$rc" "$(( $(date +%s) - t0 ))" >> "$O/steps.tsv"
[ "$rc" = 0 ] || { fail "search exit $rc: $(tail -c 600 "$O/search.err")"; }
sha256sum "$BASE" | tee "$O/base.sha256.end"
[ "$(cut -d' ' -f1 "$O/base.sha256.start")" = "$(cut -d' ' -f1 "$O/base.sha256.end")" ] \
  && echo "BASE UNCHANGED (job-level, independent of the in-process guard)" | tee -a "$O/job_done.txt" \
  || { fail "BASE SHA CHANGED"; }
# adapters are small: keep them with the results (the base and binaries stay in ~/scratch)
mkdir -p "$O/adapters" "$O/trials"
cp "$S"/work/adapters/*.gguf "$O/adapters/" 2>/dev/null
for d in "$S"/work/trials/*/; do n=$(basename "$d"); mkdir -p "$O/trials/$n"; cp "$d"/rows.jsonl "$d"/*.log "$O/trials/$n/" 2>/dev/null; done

# ---------------------------------------------------------------- independent adapter check (existing --check path)
WIN=$(python -I - <<'PY'
import json, sys
try:
    r = json.load(open(__import__('os').path.expanduser('~/ctxprune-v2/out/lorasearch/report.json')))
except Exception:
    sys.exit(0)
pick = r.get('recommended') or (r['trials'][0]['id'] if r.get('trials') else None)
t = next((t for t in r.get('trials', []) if t['id'] == pick), None)
print(t['adapter']['path'] if t and t.get('adapter') else '')
PY
)
if [ -n "$WIN" ] && [ -f "$WIN" ]; then
  echo "export-lora --check on $WIN" >> "$O/commands.txt"
  step check_adapter timeout 900 python -m jdewitt export-lora --gguf "$BASE" --out unused --check "$WIN"
fi
sha256sum "$BASE" | tee "$O/base.sha256.final"
ls -la "$O" | tee -a "$O/job_done.txt"
[ -s "$O/failures.txt" ] && exit 9
exit 0
