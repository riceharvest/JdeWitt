#!/bin/bash
# CloudRift orchestrator for the delivery-frontier sweep (no GPU work on the user's machine).
#
#   bash runbook/cloudrift_delivery.sh <instance-type> <max-minutes>
#
# Default type rtx49-18-53-450-kn-packed.1 (RTX 4090, 24 GB, 0.39 USD/h, 354 GB disk). The serve
# needs ~4.9 GiB (weights 3.99 GiB + KV 576 MiB at a 4096 slot + buffers), so any >= 8 GB card is
# enough and the disk matters more than the card: six 4.28 GB arms are uploaded, 25.7 GB.
#
# SAMPLER: the competitor's card's (t=1.0, top_k 20, top_p 0.95, seed 0). Override with TEMP /
# TOP_K / TOP_P / SEED. This is the first wave in this project where our arms and their model are
# served on the same sampler.
#
# SPEND. Worst case 6 arms x 40 rows x 4096 tok = 983,040 completion tokens; at the 156.6 tok/s
# measured for this model at --parallel 1 on a rented card that is 105 min of generation, plus
# 71-143 min of transfer at the 3-6 MB/s measured for this link. ~4.1 h at 0.39 USD/h = 1.60 USD
# worst case. HARD CAP for this job: 3.00 USD, and the lane budget is 8.00 USD.
# Rails against a forgotten box: this script's EXIT/INT/TERM trap, a one-shot systemd reaper
# (cr_reap.sh) at deadline+20 min, and on-box `shutdown -h` at deadline+15 min. Every rail
# terminates without needing a key on the box.
set -uo pipefail
TYPE=${1:?instance type, e.g. rtx49-18-53-450-kn-packed.1}
MINUTES=${2:?max minutes, e.g. 300}
SLOT=${SLOT:-4096}
CAP=${CAP:-4096}
export TEMP=${TEMP:-1.0} TOP_K=${TOP_K:-20} TOP_P=${TOP_P:-0.95} SEED=${SEED:-0}

export CR_LOCAL=/home/dario/jdw-deliv
export CR_LOG=${CR_LOG:-$CR_LOCAL/logs/cloudrift-jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-6}
export CR_STALL_MIN=${CR_STALL_MIN:-0}   # off: a llama.cpp download or a model load grows nothing in out/
export CR_JOB_SLOT=$SLOT CR_JOB_CAP=$CAP
mkdir -p "$CR_LOCAL/logs"

ARMS_DIR=/mnt/hdd/delivery-arms
# label|local path|digest  ("-" = read the digest off the file, cross-checked against build-arms.tsv)
RAW=$(cat <<'RAWEOF'
q3-4b-m3-rdokl|/mnt/ssd/models/q3-4b-rdokl.gguf|9418c98cf71ebd336869667f9b5f198c32a13c38bd820b810579b9cb7b4b1183
q3-4b-rdo-both-s065|ARMSDIR_PLACEHOLDER/rdo-both-s065.gguf|-
q3-4b-rdo-attn-s065|ARMSDIR_PLACEHOLDER/rdo-attn-s065.gguf|-
q3-4b-rdo-mlp-s065|ARMSDIR_PLACEHOLDER/rdo-mlp-s065.gguf|-
q3-4b-rdo-attn-s090|ARMSDIR_PLACEHOLDER/rdo-attn-s090.gguf|-
q3-4b-rdo-full09|/mnt/ssd/models/q3-4b-rdo-full09.gguf|ab0790f7a034296794a55a5e9a3436436fd96426f50820b69cfffe36a497b2be
RAWEOF
)
RAW=${RAW//ARMSDIR_PLACEHOLDER/$ARMS_DIR}

UP_DIR=${UP_DIR:-/mnt/hdd/delivery-upload}
rm -rf "$UP_DIR"; mkdir -p "$UP_DIR"

ARMS=""; ARMS_SHA=""
while IFS='|' read -r lab path want; do
  [ -n "${lab:-}" ] || continue
  [ -f "$path" ] || { echo "refusing: $lab is absent at $path" >&2; exit 2; }
  got=$(sha256sum "$path" | cut -d' ' -f1)
  if [ "$want" = "-" ]; then
    tab=$(awk -F'\t' -v L="$lab" '$1==L {print $5}' "$ARMS_DIR/build-arms.tsv" 2>/dev/null)
    { [ -z "$tab" ] || [ "$tab" = "$got" ]; } || { echo "refusing: $lab on disk is $got, build table says $tab" >&2; exit 2; }
    want=$got
  else
    [ "$got" = "$want" ] || { echo "refusing: $lab digest $got != $want" >&2; exit 2; }
  fi
  ARMS="$ARMS $lab=/home/riftuser/ctxprune-v2/work/arms/$(basename "$path")"
  ARMS_SHA="$ARMS_SHA $lab=$want"
  ln -sf "$path" "$UP_DIR/$(basename "$path")"
done <<< "$RAW"
ARMS=${ARMS# }; ARMS_SHA=${ARMS_SHA# }

# ARMS_FILTER="q3-4b-rdo-attn-s065 ..." runs a subset (kept for a retry that should not re-pay uploads).
if [ -n "${ARMS_FILTER:-}" ]; then
  ARMS=$(for a in $ARMS; do case " $ARMS_FILTER " in *" ${a%%=*} "*) printf '%s ' "$a";; esac; done)
  ARMS_SHA=$(for a in $ARMS_SHA; do case " $ARMS_FILTER " in *" ${a%%=*} "*) printf '%s ' "$a";; esac; done)
  ARMS=${ARMS% }; ARMS_SHA=${ARMS_SHA% }
  for f in "$UP_DIR"/*; do
    keep=""
    for a in $ARMS; do [ "$(basename "$f")" = "$(basename "${a#*=}")" ] && keep=1; done
    [ -n "$keep" ] || rm -f "$f"
  done
  [ -n "$ARMS" ] || { echo "refusing: ARMS_FILTER matched no arm" >&2; exit 2; }
fi

echo "arms:";      for a in $ARMS;     do echo "  $a"; done
echo "shas:";      for a in $ARMS_SHA; do echo "  $a"; done
echo "upload:";    du -sh "$UP_DIR"; ls -la "$UP_DIR"

export CR_EXTRA="$UP_DIR=ctxprune-v2/work/arms"

# cr.sh launches the job over SSH with positional args only and forwards NO environment, so the
# settings travel as a file inside the same rsync (runbook/job_delivery.env). Verified against
# W19's timeline, whose job only saw JOB_MIN=70 because that lane hand-launched it.
ENVF=$CR_LOCAL/runbook/job_delivery.env
{
  echo "SLOT_CTX=$SLOT"
  echo "CAP=$CAP"
  echo "JOB_MIN=$(( MINUTES - 30 ))"
  echo "TEMP=$TEMP"
  echo "TOP_K=$TOP_K"
  echo "TOP_P=$TOP_P"
  echo "SEED=$SEED"
  echo "ARMS='$ARMS'"
  echo "ARMS_SHA='$ARMS_SHA'"
} > "$ENVF"
echo "=== $ENVF ==="; cat "$ENVF"

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
CR_PRICE[$TYPE]=0.39
cr_run "delivery" "$TYPE" "$MINUTES" job_delivery.sh ctxprune-v2/runbook/job_delivery.env

echo "=== instances still Active|Initializing|Deactivating (must be empty) ==="
cr_alive || true
