#!/bin/bash
# One-shot reaper: the last rail. Fires once at deadline + 20 min even if the launcher shell is
# dead. Terminates the rental and records what the API then reports, so a leak is visible in the
# log instead of silent.
set -uo pipefail
ID=$1
API=https://api.cloudrift.ai/api/v1
HDR=$HOME/.config/cloudrift/api_header
L=/mnt/hdd/capmatch/results/reaper-$ID.log
mkdir -p "$(dirname "$L")"
say() { echo "[$(date -u +%H:%M:%SZ)] $*" >>"$L"; }
api() { curl -sS --fail-with-body --max-time 60 -X POST -H @"$HDR" -H 'Content-Type: application/json' "$API/$1" -d "{\"version\":\"v063\",\"data\":$2}"; }
say "reaper firing for $ID"
for i in 1 2 3; do api instances/terminate "{\"selector\":{\"ById\":[\"$ID\"]}}" >/dev/null 2>&1 && break; sleep 10; done
for i in $(seq 1 24); do
  st=$(api instances/list "{\"selector\":{\"ById\":[\"$ID\"]}}" | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"]["instances"]; print(d[0].get("status","") if d else "gone")')
  say "status $st"
  case "$st" in gone|Inactive) break;; esac
  sleep 10
done
say "Active now: $(api instances/list '{"selector":{"ByStatus":[["Active"],null,null]}}' | python3 -c 'import json,sys;d=json.load(sys.stdin)["data"]["instances"];print(len(d), [x["id"] for x in d])')"
