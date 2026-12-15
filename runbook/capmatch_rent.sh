#!/bin/bash
# Local launcher for the MMLU 5-shot wave: rent -> wait -> upload -> run under a hard deadline
# -> copy results back -> terminate -> prove nothing of ours is still Active.
#
# Modelled on the proven transport in ~/ctxprune-v2/runbook/cr.sh (same three rails), kept in
# this lane's own tree so nothing another lane owns is edited.
#
# Three independent rails against a leaked rental:
#   1. this shell's EXIT trap: copy results, terminate, verify, ledger.
#   2. a one-shot user systemd timer that terminates the rental at deadline + 20 min even if
#      this shell dies (runbook/capmatch_reap.sh). Not a monitor; it fires once.
#   3. on the box: cloud-init `shutdown -h +deadline+15`. Backstop only, a powered-off VM may
#      still bill until terminated.
#
# Spend: BUDGET_USD caps the wall clock at the contracted rate before anything is rented.
set -uo pipefail

API=${API:-https://api.cloudrift.ai/api/v1}
HDR=${HDR:-$HOME/.config/cloudrift/api_header}
KEY=${KEY:-$HOME/.ssh/cloudrift_ed25519}
IMAGE=${IMAGE:-https://storage.googleapis.com/cloudrift-vm-disks/disks/github/ubuntu-noble-server-gpu-580-129-20260716-134310.img}
ITYPE=${ITYPE:-rtx49-18-53-450-kn-packed.1}
BUDGET_USD=${BUDGET_USD:-6.00}
STAGE=${STAGE:-/mnt/hdd/capmatch/stage}
RES=${RES:-/mnt/hdd/capmatch/results}
LOG=$RES/launcher.log
REAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/capmatch_reap.sh"
mkdir -p "$RES"

say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }
api() { curl -sS --fail-with-body --max-time 60 -X POST -H @"$HDR" -H 'Content-Type: application/json' \
          "$API/$1" -d "{\"version\":\"${3:-v063}\",\"data\":$2}"; }

# ---- rate and horizon, stated before anything is rented -------------------------------------
CENTS=$(api instance-types/list '{"selector":{"ByServiceAndLocation":{"services":["vm"]}}}' 2025-05-29 \
  | python3 -c '
import json,sys
want=sys.argv[1]; best=None
for t in json.load(sys.stdin)["data"]["instance_types"]:
    for v in (t.get("variants") or []):
        if v["name"]==want:
            nodes=v.get("available_nodes_per_dc") or {}
            dc,n=max(nodes.items(), key=lambda kv: kv[1]) if nodes else ("",0)
            best=(v.get("cost_per_hour"), dc, n)
print("%s %s %s" % best if best else "0 none 0")' "$ITYPE")
RATE_CENTS=$(echo "$CENTS" | cut -d' ' -f1)
DC=$(echo "$CENTS" | cut -d' ' -f2)
NODES=$(echo "$CENTS" | cut -d' ' -f3)
[ "$NODES" -gt 0 ] 2>/dev/null || { say "REFUSING: $ITYPE has $NODES free nodes right now. One observation is not an empty market; re-query rather than retrying in a loop."; exit 2; }
HORIZON_MIN=$(python3 -c "print(int($BUDGET_USD / ($RATE_CENTS/100.0) * 60) - 25)")   # 25 min of boot/upload/cleanup is not compute
[ "$HORIZON_MIN" -gt 60 ] || { say "REFUSING: horizon $HORIZON_MIN min is too short to be worth a rental"; exit 2; }
say "rent $ITYPE in $DC at \$$(python3 -c "print(round($RATE_CENTS/100.0,4))")/h; budget \$$BUDGET_USD -> horizon ${HORIZON_MIN} min of compute; $NODES free nodes"

# ---- rent -----------------------------------------------------------------------------------
NAME="capmatch-mmlu5-$(date +%m%d%H%M)"
BODY=$(python3 - "$ITYPE" "$DC" "$IMAGE" "$(cat "$KEY.pub")" "$((HORIZON_MIN + 15))" "$NAME" <<'PY'
import json, sys
itype, dc, img, pub, shut, name = sys.argv[1:7]
print(json.dumps({
  "selector": {"ByInstanceTypeAndLocation": {"instance_type": itype, "datacenters": [dc]}},
  "config": {"VirtualMachine": {"image_url": img,
                                "ssh_key": {"PublicKeys": [pub.strip()]},
                                # a STRING, not a list: the API answers "invalid type:
                                # sequence, expected a string" for a one-element list here
                                "cloudinit_commands": f"shutdown -h +{shut}"}},
  "with_public_ip": False, "name": name, "tags": ["capmatch", "mmlu5"]}))
PY
)
ID=$(api instances/rent "$BODY" | grep -oE '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' | head -1)
[ -n "$ID" ] || { say "RENT RETURNED NO ID - check the CloudRift console now"; exit 1; }
say "rented $ID"
CR_ID=$ID
FIN=0
cleanup() {
  [ "$FIN" = 0 ] || return 0
  FIN=1
  say "cleanup: copy results, terminate, verify"
  if [ -n "${TARGET:-}" ]; then
    rsync -az --partial --timeout=300 -e "$RSH" "$TARGET:capmatch/out/" "$RES/out/" >>"$LOG" 2>&1 \
      && say "results copied to $RES/out" || say "WARNING: result copy failed"
  fi
  for i in 1 2 3; do api instances/terminate "{\"selector\":{\"ById\":[\"$CR_ID\"]}}" >/dev/null 2>&1 && break; sleep 8; done
  st=""
  for i in $(seq 1 24); do
    st=$(api instances/list "{\"selector\":{\"ById\":[\"$CR_ID\"]},\"mask\":{\"with_connection_info\":false}}" \
         | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"]["instances"]; print(d[0].get("status","") if d else "gone")')
    [ "$st" = "gone" ] || [ "$st" = "Inactive" ] && break
    sleep 10
  done
  say "terminate -> $CR_ID status '$st'"
  say "Active instances now, from the API:"
  api instances/list '{"selector":{"ByStatus":[["Active"],null,null]}}' \
    | python3 -c '
import json,sys
d=json.load(sys.stdin)["data"]["instances"]
print("count:", len(d))
for x in d: print("  ", x["id"], x.get("instance_name"), x.get("status"), x.get("tags"))' | tee -a "$LOG"
  systemctl --user stop "capmatch-reap-$CR_ID.timer" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# ---- rail 2: one-shot reaper -----------------------------------------------------------------
systemd-run --user --quiet --unit "capmatch-reap-$CR_ID" --on-active="$((HORIZON_MIN + 20))min" \
  "$REAPER" "$CR_ID" || say "WARNING: reaper timer not set"

# ---- wait for the box ------------------------------------------------------------------------
info=""
for i in $(seq 1 90); do
  info=$(api instances/list "{\"selector\":{\"ById\":[\"$CR_ID\"]},\"mask\":{\"with_connection_info\":true,\"with_hardware_info\":false,\"with_usage_info\":false,\"with_credentials\":false}}" \
          | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"]["instances"]; print(json.dumps(d[0] if d else {}))')
  read -r st ready host port <<<"$(printf '%s' "$info" | python3 -c '
import json,sys
d=json.loads(sys.stdin.read() or "{}")
vm=(d.get("virtual_machines") or [{}])[0] or {}
p=[e for e in (d.get("port_mappings") or []) if isinstance(e,list) and len(e)==2 and int(e[0])==22]
print(d.get("status") or "-", "1" if vm.get("ready") else "-", d.get("host_address") or "-",
      (p[0][1] if p else 22))')"
  [ "$st" = "Active" ] && [ "$ready" = 1 ] && [ "$host" != "-" ] && break
  [ "$st" = "Failed" ] && { say "RENTAL FAILED: $info"; exit 1; }
  sleep 10
done
[ "$host" != "-" ] || { say "no host after 15 min: $info"; exit 1; }
KH=$RES/.known_hosts_$CR_ID
RSH="ssh -i $KEY -p $port -o UserKnownHostsFile=$KH -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20"
TARGET="riftuser@$host"
say "box up at $TARGET:$port"
ok=""
for i in $(seq 1 30); do $RSH "$TARGET" true 2>/dev/null && { ok=1; break; }; sleep 10; done
[ -n "$ok" ] || { say "SSH never worked; giving up"; TARGET=""; exit 1; }

# ---- upload ----------------------------------------------------------------------------------
say "upload: staging $(du -sh "$STAGE" | cut -f1) to the box"
$RSH "$TARGET" "mkdir -p capmatch/work capmatch/lcpp capmatch/runbook capmatch/out"
rsync -az --timeout=600 -e "$RSH" "$STAGE/" "$TARGET:capmatch/" || { say "upload FAILED"; exit 1; }
$RSH "$TARGET" "cd capmatch && chmod +x runbook/*.sh && ls -la work lcpp/llama-b13097/llama-server | head"
say "upload done"

# ---- run -------------------------------------------------------------------------------------
THREADS=$($RSH "$TARGET" "nproc")
say "box reports $THREADS cpus"
$RSH "$TARGET" "cd capmatch && rm -f out/.job_exit && setsid nohup env HERETIC_ENABLE_THINKING=0 THREADS=$THREADS \
      bash runbook/job_mmlu14042_5shot.sh 'JOB_MIN=$HORIZON_MIN' > out/job.log 2>&1 < /dev/null & echo started" \
  || say "WARNING: job start returned non-zero"

deadline=$(( $(date +%s) + HORIZON_MIN * 60 + 900 ))
off=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  chunk=$($RSH "$TARGET" "tail -c +$((off + 1)) capmatch/out/job.log 2>/dev/null; echo; echo \"@@exit=\$(cat capmatch/out/.job_exit 2>/dev/null)\"" 2>/dev/null)
  if [ -n "$chunk" ]; then
    body=${chunk%$'\n'@@exit=*}; rc=${chunk##*@@exit=}
    if [ -n "$body" ]; then printf '%s\n' "$body" | tee -a "$RES/run.log"; off=$(( off + $(printf '%s' "$body" | wc -c) )); fi
    [ -n "$rc" ] && { say "job exited $rc"; break; }
  else
    say "box unreachable this poll; the job keeps running remotely"
  fi
  # keep the partial results close by so a lost box cannot lose the wave
  rsync -az --partial --timeout=180 -e "$RSH" "$TARGET:capmatch/out/" "$RES/out/" >>"$LOG" 2>&1 \
    && say "periodic copy of out/ ok" || say "periodic copy failed (next poll)"
  sleep 120
done
say "runner loop end"
