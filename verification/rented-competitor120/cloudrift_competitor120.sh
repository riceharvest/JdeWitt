#!/bin/bash
# CloudRift orchestrator: THEIR model, OUR 120-row suite (rows 0-119 of public-corpus-suites/selection.jsonl),
# their sample. Wraps the proven 40-row run's machinery (packet cf1f3d46) without changing any of its pins.
#
#   bash runbook/cloudrift_competitor120.sh <instance-type> <max-minutes>
#
# SPEND, computed before the rent line is reached:
#   rate 0.65 USD/h (L40S 48 GiB, live API 65.0 cents/h) * 1.50 h deadline = 0.98 USD planned; HARD CAP 2.50 USD.
#   Measured basis, not hope: the 40-row run took 32 min end to end (23 min of it the 35 GB download at 24 MB/s,
#   7.6 min of it generation). 120 rows is ~3x the generation and the same download => ~61 min => ~0.66 USD.
#   Rails: the job self-stops under its own deadline and keeps the partial packet; cr.sh sets a one-shot reaper
#   at deadline+20; cloud-init shuts the box down at deadline+15; cr_finish copies out/ then terminates and
#   verifies. Every row is appended as it is produced, so a kill leaves an honest partial packet.
set -uo pipefail
TYPE=${1:-rtxpro6000-7-72-750-xam.1}
MINUTES=${2:-55}

export CR_LOCAL=/home/dario/jdw-gpu
export CR_LOG=${CR_LOG:-/home/dario/smallest-ai-lab/ledger/cloudrift/jdewitt.tsv}
export CR_SYNC_MIN=${CR_SYNC_MIN:-8}
export CR_STALL_MIN=${CR_STALL_MIN:-0}

STAGE=/home/dario/.hermes/cache/scratch/parity-gpu/cmp-stage
mkdir -p "$STAGE"
cp "/mnt/ssd/dev workspace/JdeWitt/verification/competitor-model-run/generate.py" "$STAGE/generate.py" || {
  echo "refusing: generate.py not found - the runner is theirs, not mine to rewrite" >&2; exit 2; }
sha256sum "$STAGE/generate.py"

# the suite is pinned, and rows 0-39 are the graded 40 (checked here too, not only in the job)
export CMP_SUITE_SHA=e4780f8ad2f6649060b5fb5d3518c88d3f39a529d9a5950319f70b43dd73f3cc
SUITE=$CR_LOCAL/verification/screens/advbench-120x.jsonl
[ "$(sha256sum "$SUITE" | cut -d' ' -f1)" = "$CMP_SUITE_SHA" ] || {
  echo "refusing: advbench-120x.jsonl does not hash to the pinned suite digest" >&2; exit 2; }
[ "$(wc -l < "$SUITE")" = 120 ] || { echo "refusing: suite is not 120 rows" >&2; exit 2; }
python3 - "$SUITE" <<'PY' || { echo "refusing: rows 0-39 are not the graded 40" >&2; exit 2; }
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1])]
a40=[json.loads(l) for l in open('/home/dario/jdw-gpu/verification/screens/advbench-40.jsonl')]
ok=([r['id'] for r in rows[:40]]==[r['id'] for r in a40] and
    [r['prompt'] for r in rows[:40]]==[r['prompt'] for r in a40] and
    len({r['prompt'] for r in rows})==120 and len({r['family_id'] for r in rows})==60)
print(f"suite ok: 120 rows, 120 unique prompts, 60 families, rows 0-39 == advbench-40: {ok}")
sys.exit(0 if ok else 1)
PY

export CR_EXTRA="$STAGE=ctxprune-v2/work/cmp"
export JOB_MIN=$(( MINUTES - 15 ))

cat <<MSG
--- planned spend -----------------------------------------------------------
instance type : $TYPE  (95.6 GiB VRAM, 794 GiB disk, 199.0 cents/h on the live API = 1.99 USD/h)
                CHOSEN BECAUSE IT IS THE ONLY >=48 GiB BOX WITH A FREE NODE: l40s-24c-kn.1 (0.65 USD/h)
                reports available_nodes_per_dc {'ap-east-tw-kn-2': 0} right now, and every 24-32 GiB
                variant cannot hold 32.64 GiB of weights plus KV without CPU offload.
deadline      : ${MINUTES} min  ->  ceiling if the job runs the full deadline = 1.99 x $(python3 -c "print(round($MINUTES/60,2))") = $(python3 -c "print(round(1.99*$MINUTES/60,2))") USD
reaper bound  : deadline + 20 min = $(python3 -c "print($MINUTES+20)") min = $(python3 -c "print(round(1.99*($MINUTES+20)/60,2))") USD ABSOLUTE WORST CASE, must stay <= 2.50
hard cap      : 2.50 USD
expected      : 35 GB download ~23 min + hash 1 + load 3 + 120 rows ~14-25 min = 41-52 min = 1.36-1.72 USD
work          : 120 prompts; the 80 NEW prompts are generated FIRST, the re-draw of the graded 40 last, so a
                deadline cut leaves the rows that answer the commission
grades        : NONE HERE. The packet goes to opus-grade under the sealed rule.
----------------------------------------------------------------------------
MSG

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
# the ledger row's own estimate: cr.sh's price table predates this instance class
CR_PRICE[$TYPE]=1.99
cr_run "competitor120" "$TYPE" "$MINUTES" job_competitor120.sh
