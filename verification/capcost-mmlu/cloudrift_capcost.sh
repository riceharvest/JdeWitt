#!/bin/bash
# CloudRift orchestrator for the capability-cost sweep. Reuses the lane's proven harness
# (`cr.sh`: rent -> boot -> sync -> run under a deadline -> copy back -> terminate -> verify ->
# ledger) rather than re-implementing one.
#
#   bash verification/capcost-mmlu/cloudrift_capcost.sh <instance-type> <max-minutes>
#
# Default type rtx49-18-53-450-kn-packed.1: 24 GB VRAM, 18 vCPU, **0.39 USD/h**, read from
# instance-types/list this session (cents/h 39, one free node in ap-east-tw-kn-2). The job needs
# 4.9 GiB (weights 3.99 GiB + KV 576 MiB at a 4096-token slot + ~0.4 GiB buffers), so the card is
# sized from the model's own GGUF metadata, not guessed.
#
# WHAT IT SPENDS. Worst case completion tokens, every row filling its cap:
#   5 arms x (1000 rows x 256 + 40 rows x 4096) = 2,099,200 tokens.
# At this lane's only measured aggregate throughput (191 tok/s on a 3060 at --parallel 4) that is
# 3.05 h = 1.19 USD. MMLU answers are ~4 tokens, not 256: the committed wave answered 1,000 rows
# in 187 s and 200 s, and the adbvench wave in 159 s, so 5 arms is ~35 min of generation. The
# deadline is the protection, not the estimate: the box is killed at <max-minutes>.
#
# TRANSPORT: the base GGUF (4.28 GB) is uploaded once; each arm travels as a 267 MB patch of the
# 24 edited tensors. Every box-side file must hash to the sha measured on the CPU box or the arm
# is not served.
#
# DRY RUN: CR_DRYRUN=1 bash verification/capcost-mmlu/cloudrift_capcost.sh rtx49-18-53-450-kn-packed.1 75
# exercises the whole control flow with API/ssh/rsync faked and spends nothing.
set -uo pipefail
TYPE=${1:?instance type, e.g. rtx49-18-53-450-kn-packed.1}
MINUTES=${2:-75}

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=/mnt/ssd/capcost-work
export CR_LOCAL="$REPO"
export CR_LOG=${CR_LOG:-$REPO/verification/capcost-mmlu/cloudrift-ledger.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-10}

# The arms, by transport: `-` means "serve the unedited base".
ARMS="base=- A0=ctxprune-v2/work/patches/A0.patch B-normrow=ctxprune-v2/work/patches/B-normrow.patch \
C-s80=ctxprune-v2/work/patches/C-s80.patch D-narrow=ctxprune-v2/work/patches/D-narrow.patch"

# The shas are the ones measured HERE, on the built bytes. A mismatch on the box stops that arm.
ARMS_SHA=""
for label in base A0 B-normrow C-s80 D-narrow; do
  if [ "$label" = base ]; then
    sha=dc4ae2660e73cc2af48989d74044a2c1f484d5e7a71fc36ee559e8c7ebc32e73
  else
    sha=$(awk -v l="$label" '$1==l {for(i=3;i<=NF;i++){split($i,kv,"="); if(kv[1]=="sha256") print kv[2]}}' "$W/arms.txt" | tail -1)
  fi
  [ -n "$sha" ] || { echo "refusing: no measured sha for $label in $W/arms.txt" >&2; exit 2; }
  ARMS_SHA="$ARMS_SHA $label=$sha"
done
case " $ARMS " in *" B-normrow="*) ;; *) echo "refusing: arm list malformed" >&2; exit 2 ;; esac

# Stage exactly what the box needs: the base once, and one patch per arm.
mkdir -p "$W/upload/base" "$W/upload/patches"
for label in A0 B-normrow C-s80 D-narrow; do
  [ -f "$W/patches/$label.patch" ] || { echo "refusing: $W/patches/$label.patch is absent" >&2; exit 2; }
  ln -sf "$W/patches/$label.patch" "$W/upload/patches/$label.patch"
done
ls -la "$W/upload/patches"

export CR_EXTRA="$W/upload=ctxprune-v2/work"
export JOB_MIN=$(( MINUTES - 12 )) PORT=8290 ARMS ARMS_SHA
# the job script derives BASE from $HOME (cr_run starts it in $HOME)

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "capcost" "$TYPE" "$MINUTES" job_capcost.sh
