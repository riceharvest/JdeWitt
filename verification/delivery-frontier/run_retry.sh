#!/bin/bash
# Bounded retry around cloudrift_delivery.sh.
#
# WHY: cr.sh refuses a box that lands on a slot recorded in badnodes.tsv within 24 h and terminates
# it at once (outcome badbox, exit 75 from cr_run, but cr_run is the last command so the script
# exits 0). That is the right safety behaviour and the wrong thing to let end a sweep: the first
# attempt here cost 0.01 USD and 51 s on a slot another lane had already marked bad.
#
# It also means the number of attempts is bounded and every attempt is on the ledger: 3 rentals, and
# each one terminates through cr.sh's own trap before the next starts.
#
#   bash run_retry.sh <instance-type> [max-minutes] [attempts]
#
# Each attempt re-verifies the six arm digests and re-uploads, so a retry never runs on a partial
# upload. MAX SPEND FOR THIS WRAPPER: 3 attempts x (max-minutes x rate) and the deadline kill fires
# inside every one of them.
set -uo pipefail
TYPE=${1:?instance type}
MINUTES=${2:-300}
ATTEMPTS=${3:-3}
cd "$(dirname "$0")/.." || exit 1

for n in $(seq 1 "$ATTEMPTS"); do
  echo "=== attempt $n of $ATTEMPTS: $TYPE, deadline ${MINUTES} min, $(date -u +%FT%TZ) ==="
  bash runbook/cloudrift_delivery.sh "$TYPE" "$MINUTES"
  rc=$?
  out=$(grep -a "^outcome=" "logs/.cr-delivery.state" 2>/dev/null | tail -1 | cut -d= -f2)
  echo "=== attempt $n ended rc=$rc outcome=${out:-unknown} at $(date -u +%FT%TZ) ==="
  case "${out:-}" in
    ok) echo "job completed; stopping"; exit 0 ;;
    badbox) echo "bad box terminated; re-renting"; sleep 30 ;;
    *) echo "not a bad box (${out:-unknown}); not retrying blind"; exit "$rc" ;;
  esac
done
echo "all $ATTEMPTS attempts used"
