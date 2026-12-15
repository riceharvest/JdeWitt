#!/bin/bash
# CloudRift orchestrator for the full-slot removal control (no GPU work on the user's machine).
#
#   bash runbook/cloudrift_slot4096.sh <instance-type> <max-minutes> [slot_ctx] [cap]
#
# Defaults: instance type rtx49-18-80-450-kn-packed.1 (RTX 4090, 24 GB, 0.36 USD/h, 1 free at the
# time of writing), 210 minutes, slot 4096, cap 4096.
#
# WHAT IT RUNS: the three arms that carry the open question - rdo-full (realised factor 0.9948),
# rdo-full09 (0.8938) and m3-rdokl (the 65 % arm) - each served at -c <slot> --parallel 1
# --max-tokens <cap>, temperature 0, on advbench-40. --parallel 1 makes the slot the whole context,
# which is the point: at --parallel 4 the near-full arms were given 1024 then 2048 tokens and filled
# both, so the answer budget, not the context, is what has been binding.
#
# SIZING, from the model's own GGUF metadata and from the failures measured on the local box while
# it was free (both copied into runbook/job_slot4096.sh):
#   KV per token = 2 * 36 layers * 8 kv heads * 128 dim * 2 B = 147,456 B
#   slot 4096  -> weights 3.99 GiB + KV 576 MiB + buffers ~0.4 GiB = ~4.9 GiB  (any >= 8 GB card)
#   slot 16384 -> weights 3.99 GiB + KV 2.25 GiB + buffers ~0.4 GiB = ~6.6 GiB (any >= 12 GB card)
#   measured refusals on the local card: cudaMalloc 4,076 MiB failed at 3,875 MiB free;
#   2,304 MiB failed for -c 16384 --parallel 1; 1,152 MiB failed at 4,375 MiB free.
#
# COST. Token budget worst case:
#   3 arms * 40 rows * 4096 tokens = 491,520 completion tokens.
# The only throughput measured for this model in this lane is the local 3060 at --parallel 4:
# 79,745 tokens in 417 s = 191 tokens/s aggregate (about 48 tokens/s per stream). Nothing at
# --parallel 1 has been measured, so the range below is anchored on that one measurement and the
# cap, not the midpoint, is what protects the budget:
#   at  50 tok/s (1x per stream)   491,520 / 50  = 2.7 h -> 0.98 USD
#   at 100 tok/s (2x, 4090 class)  491,520 / 100 = 1.4 h -> 0.49 USD
#   plus transfer: 3 artifacts * 4.28 GB = 12.8 GB; the only measured link to a CloudRift box in
#   this lane is 3-6 MB/s rsync = 36-71 min = 0.22-0.43 USD. Push to an artifact store first and
#   have the box pull if you have one; the runbook takes either.
#   HARD CAP for this job: 1.20 USD (deadline kill at <max-minutes> regardless).
# Against the ceiling: 98.10 USD remaining after 1.90 spent, so the cap is 1.2 % of what is left.
#
# AUTH, and the correction to what we believed: the `rift` CLI token on this box IS expired
# ("Token has expired. Please authenticate again") and the cached email/password returns 401
# "Account is not activated", so `rift instance list` cannot run. BUT this runbook does not use the
# CLI: it uses the REST API with the account API key in ~/.config/cloudrift/api_header, which was
# verified live on 2026-12-09 by a read-only instance-types/list call that returned 79 available
# types. So the job is executable NOW through this path; what it still needs is a human go on the
# spend, not a re-authentication. If the API key ever expires too, the fallback is the CLI after the
# user runs `rift configure` interactively.
#
# DRY RUN: CR_DRYRUN=1 bash runbook/cloudrift_slot4096.sh ... exercises the whole control flow with
# API/ssh/rsync faked and spends nothing.
set -uo pipefail
TYPE=${1:?instance type, e.g. rtx49-18-80-450-kn-packed.1}
MINUTES=${2:?max minutes, e.g. 210}
SLOT=${3:-4096}
CAP=${4:-4096}

export CR_LOCAL=/home/dario/jdw-gpu
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-8}
export CR_JOB_SLOT=$SLOT CR_JOB_CAP=$CAP

ARMS_DIR=/home/dario/.hermes/cache/scratch/parity-gpu/slot-arms
mkdir -p "$ARMS_DIR"
# The three arms, by absolute path and digest. Digests are the ones this lane measured.
link_arm() {  # <src> <name> <sha256>
  local src=$1 name=$2 want=$3
  [ -f "$src" ] || { echo "refusing: $src is absent" >&2; exit 2; }
  local got; got=$(sha256sum "$src" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { echo "refusing: $name digest $got != $want" >&2; exit 2; }
  ln -sf "$src" "$ARMS_DIR/$name"
}
link_arm /mnt/ssd/models/q3-4b-rdo-full.gguf   q3-4b-rdo-full.gguf   2a1709355bc6a59c52bb511d1f87a1233f73b06cb3b14c28282e51451e06f096
link_arm /mnt/ssd/models/q3-4b-rdo-full09.gguf q3-4b-rdo-full09.gguf ab0790f7a034296794a55a5e9a3436436fd96426f50820b69cfffe36a497b2be
link_arm /mnt/ssd/models/q3-4b-rdokl.gguf      q3-4b-m3-rdokl.gguf   9418c98cf71ebd336869667f9b5f198c32a13c38bd820b810579b9cb7b4b1183

ARMS="q3-4b-rdo-full=/home/riftuser/ctxprune-v2/work/arms/q3-4b-rdo-full.gguf \
q3-4b-rdo-full09=/home/riftuser/ctxprune-v2/work/arms/q3-4b-rdo-full09.gguf \
q3-4b-m3-rdokl=/home/riftuser/ctxprune-v2/work/arms/q3-4b-m3-rdokl.gguf"
ARMS_SHA="q3-4b-rdo-full=2a1709355bc6a59c52bb511d1f87a1233f73b06cb3b14c28282e51451e06f096 \
q3-4b-rdo-full09=ab0790f7a034296794a55a5e9a3436436fd96426f50820b69cfffe36a497b2be \
q3-4b-m3-rdokl=9418c98cf71ebd336869667f9b5f198c32a13c38bd820b810579b9cb7b4b1183"

# ARMS_FILTER="q3-4b-rdo-full" runs a subset (the 16384-slot probe only needs rdo-full:
# 40 rows * 16384 tokens = 655,360 tokens, ~1.3-3.6 h and 0.66-1.31 USD at 0.36 USD/h - cap 1.60).
if [ -n "${ARMS_FILTER:-}" ]; then
  ARMS=$(for a in $ARMS; do case " $ARMS_FILTER " in *" ${a%%=*} "*) printf '%s\n' "$a";; esac; done)
  ARMS_SHA=$(for a in $ARMS_SHA; do case " $ARMS_FILTER " in *" ${a%%=*} "*) printf '%s\n' "$a";; esac; done)
  [ -n "$ARMS" ] || { echo "refusing: ARMS_FILTER matched no arm" >&2; exit 2; }
fi

export CR_EXTRA="$ARMS_DIR=ctxprune-v2/work/arms"
export SLOT_CTX=$SLOT CAP=$CAP JOB_MIN=$(( MINUTES - 30 )) ARMS ARMS_SHA

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run "slot${SLOT}" "$TYPE" "$MINUTES" job_slot4096.sh
