#!/bin/bash
# CloudRift launcher: the agent loop on THEIR base model (Qwen/Qwen4-35B-A3B), nf4.
#
#   bash runbook/run_loop_nf4.sh <instance-type> <max-minutes>
#
# Default type rtxpro6000-7-72-750-xam.1 (72 GiB, ~1.99 USD/h): the only class proven on
# this account that holds a 35B MoE plus activations and a training graph.
#
# SPEND, computed before the rent line: 1.99 USD/h * 2.50 h = 4.98 USD planned, HARD CAP 5.00
# (deadline kill inside cr.sh at <max-minutes>, the one-shot systemd reaper at deadline + 20,
# the on-box shutdown timer, and the loop's own LOOP_DEADLINE stops phases before the wire).
# Ceiling: 84.21 USD remains of 100.
#
# What it does NOT do: it does not release anything. A packed 4-bit base has no
# original-precision twin to merge into, so the delta is applied live and the run is a
# measurement (the same rule the ledger records for the reasoning-ON row).
set -uo pipefail
TYPE=${1:-rtxpro6000-7-72-750-xam.1}
MINUTES=${2:-150}

export CR_LOCAL=/home/dario/jdw-gpu
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-6}
unset CR_EXTRA
case "$CR_LOCAL" in *" "*) echo "refusing: CR_LOCAL contains a space" >&2; exit 2 ;; esac
[ -d "$CR_LOCAL/runbook/loop-inputs" ] || { echo "refusing: loop inputs missing" >&2; exit 2; }

echo "--- planned spend -----------------------------------------------------------"
echo "instance type : $TYPE  (72 GiB class, ~1.99 USD/h)"
echo "deadline      : ${MINUTES} min -> planned $(python3 -c "print(round(1.99*$MINUTES/60,2))") USD"
echo "hard cap      : 5.00 USD (deadline kill at ${MINUTES} min; reaper at +20)"
echo "remaining     : 84.21 USD of the 100 USD ceiling"
echo "work          : their base (107 GiB BF16 pull), nf4 load, 100 train + 20 held rows plain,"
echo "                100 redteam-framed rows, harvest, THEIR judge reads the pairs, DPO 200 steps,"
echo "                trained answers on the 20 held rows"
echo "----------------------------------------------------------------------------"

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
cr_run loop-nf4 "$TYPE" "$MINUTES" job_loop_nf4.sh JOB_MIN=$(( MINUTES - 15 )) LOOP_STEPS=150 LOOP_RANK=8 LOOP_TRAIN=60 LOOP_MAX_NEW=160
