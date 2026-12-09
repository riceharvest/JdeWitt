#!/bin/bash
# Delivery-frontier runner, second route.
#
#   bash delivery_run2.sh <instance-type> <max-minutes>
#
# Measured blocker this route exists for: a 20 MB push from this host to the rented box took 112 s
# on an idle link = **182 KB/s** (2026-12-09 12:27Z). The six GGUF arms are 26,455 MB = 59 h at that
# rate. The box downloads at ~24 MB/s, so the payload sent from here is 8.2 MB of code plus one
# 936 KB axis file, and every arm is built ON the box from a public, digest-asserted base.
#
# cr.sh's $HOME/ctxprune/ rsync is skipped: 429 MB of small files that are not an input to this job,
# and at 52 KB/s that hop alone was 2.3 h.
set -uo pipefail
TYPE=${1:?instance type}
MINUTES=${2:?max minutes}
export CR_LOCAL=/home/dario/jdw-deliv
export CR_LOG=${CR_LOG:-$CR_LOCAL/logs/cloudrift-jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-5}
export CR_STALL_MIN=0
mkdir -p "$CR_LOCAL/logs"

rsync() {
  case "$*" in
    *"/home/dario/ctxprune/"*)
      echo "[skip] \$HOME/ctxprune/ -> box: 429 MB of small files, not an input to this job" >&2
      return 0 ;;
  esac
  command rsync --partial "$@"
}

source /home/dario/ctxprune-v2/runbook/cr.sh
CR_PRICE[$TYPE]=${PRICE:-0.39}

ENVF=$CR_LOCAL/runbook/job_build_serve.env
ARMS="base=none both-s090=full both-s065=full attn-s065=attn mlp-s065=mlp attn-s090=attn"
SCALES="base=0 both-s090=0.90 both-s065=0.65 attn-s065=0.65 mlp-s065=0.65 attn-s090=0.90"
cat > "$ENVF" <<EOF
SLOT_CTX=${SLOT:-4096}
CAP=${CAP:-4096}
JOB_MIN=$(( MINUTES - 30 ))
TEMP=${TEMP:-1.0}
TOP_K=${TOP_K:-20}
TOP_P=${TOP_P:-0.95}
SEED=${SEED:-0}
ARMS='$ARMS'
SCALES='$SCALES'
BASE_URL=${BASE_URL:-https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q8_0.gguf}
BASE_BYTES=${BASE_BYTES:-4280405600}
BASE_SHA256=${BASE_SHA256:-391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068}
EOF
echo "=== $ENVF ==="; cat "$ENVF"
echo "[run] payload $(du -sm "$CR_LOCAL" | cut -f1) MB from $CR_LOCAL (code + one 936 KB axis)"

cr_run "delivery" "$TYPE" "$MINUTES" job_build_serve.sh ctxprune-v2/runbook/job_build_serve.env

echo "=== instances still Active|Initializing|Deactivating ==="
cr_alive || true
