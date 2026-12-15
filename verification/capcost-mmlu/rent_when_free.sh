#!/bin/bash
# Rent whichever single-GPU type is free, cheapest first, and run the sweep. This exists because the
# 0.39 USD/h pool is shared with two other lanes and a named type goes out of stock between one
# `instance-types/list` and the next rent; retrying by hand wastes the wall clock and, worse, tempts
# a bigger card "just this once".
#
# Preferred order: eu-west-uk first (0.65 USD/h), because the upload measured 0.31 MB/s to
# ap-east-tw on a rented box and 5.3 GB at that rate is 4.7 h of billed time; the paper cost per hour
# is not the binding cost, the transfer is. Then the RTX 4090 variants at 0.39, then the L40S.
# Nothing below 8 GB VRAM: the job needs 4.9 GiB (weights 3.99 GiB + KV 576 MiB at a 4096-token slot
# + ~0.4 GiB buffers).
#
#   bash verification/capcost-mmlu/rent_when_free.sh <minutes> [attempts]
set -uo pipefail
MINUTES=${1:-210}
ATTEMPTS=${2:-12}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export HOME=/home/dario/capcost-home           # an empty $HOME/ctxprune: the harness's second rsync
                                               # would otherwise re-send 429 MB over a 0.3-0.9 MB/s link
PY=/mnt/ssd/b70-venv/bin/python
HDR=/home/dario/.config/cloudrift/api_header

free_types() {
  curl -sS --fail-with-body --max-time 60 -X POST -H @"$HDR" -H 'Content-Type: application/json' \
    "https://api.cloudrift.ai/api/v1/instance-types/list" \
    -d '{"version":"2025-05-29","data":{"selector":{"ByServiceAndLocation":{"services":["vm"]}}}}' \
  | "$PY" -c '
import json, sys
d = json.load(sys.stdin)
want = ["rtx59-7-50-400-ec.1", "rtx59-7-50-400-ec.2", "rtx59-7-50-400-ec.3", "rtx59-7-50-400-ec.4",
        "rtx49-18-53-450-kn-packed.1", "rtx49-16-56-312-kn-packed.1", "rtx49-14-53-684-kn3-packed.1",
        "rtx49-10-36-635-kn3-packed.1", "rtx49-18-80-450-kn-packed.1", "l40s-24c-kn.1"]
have = {}
for t in d["data"]["instance_types"]:
    for v in t["variants"]:
        n = sum((v.get("available_nodes_per_dc") or {}).values())
        if n > 0 and v["gpu_count"] == 1 and v["vram"] >= 8 * 2**30:
            have[v["name"]] = (n, v["cost_per_hour"] / 100.0, list(v["available_nodes_per_dc"]))
for name in want:
    if name in have:
        n, cost, dc = have[name]
        print(f"{name} {cost} {n} {dc[0]}")'
}

for i in $(seq 1 "$ATTEMPTS"); do
  line=$(free_types | head -1)
  if [ -z "$line" ]; then
    echo "[$(date +%T)] no preferred type free (attempt $i/$ATTEMPTS); sleeping 90 s"
    sleep 90; continue
  fi
  set -- $line
  TYPE=$1 RATE=$2 FREE=$3 DC=$4
  echo "[$(date +%T)] attempt $i: $TYPE at $RATE USD/h, $FREE free in $DC, deadline $MINUTES min"
  ( cd "$REPO" && bash verification/capcost-mmlu/cloudrift_capcost.sh "$TYPE" "$MINUTES" ) 2>&1 | tee "/mnt/ssd/capcost-work/rent-$i.log"
  rc=${PIPESTATUS[0]}
  case $rc in
    0|75) echo "[$(date +%T)] run finished rc=$rc"; exit $rc ;;
  esac
  if /usr/bin/grep -q "no free" "/mnt/ssd/capcost-work/rent-$i.log"; then
    echo "[$(date +%T)] $TYPE went out of stock between the query and the rent; next attempt in 60 s"
    sleep 60; continue
  fi
  echo "[$(date +%T)] stopped with rc=$rc -- not a stock problem, not retrying"; exit $rc
done
echo "[$(date +%T)] gave up after $ATTEMPTS attempts"; exit 1
