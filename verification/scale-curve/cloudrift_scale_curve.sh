#!/bin/bash
# CloudRift launcher for the scale curve. Reuses the proven transport in
# /home/dario/ctxprune-v2/runbook/cr.sh (rent -> wait -> sync -> run under a hard deadline ->
# copy results off -> terminate -> verify -> ledger). No new transport is invented here.
#
#   bash cloudrift_scale_curve.sh [max-minutes] [instance-type]
#
# WHY THE BOX IS AN L40S AND NOT A 4090: rdo-pt holds the whole checkpoint and differentiates
# through it, and Qwen3-14B bf16 is 27.8 GB, which does not fit a 24 GB card at any price.
# 48 GB is the smallest VRAM that runs this operator at 14B.
#
# WHAT TRAVELS FROM HERE: a staged ~12 MB tree (the jdewitt package, one wave script, three small
# inputs, this lane's runbook). The models are downloaded BY THE BOX: the measured home uplink is
# 182 KB/s, so 68 GB of bases could never leave here, while the box pulls at 6.1-53 MB/s.
#
# SPEND. Budget 6.00 USD. l40s-24c-kn.1 is 0.65 USD/h, so the budget is 9.2 h. The pessimistic
# (6.1 MB/s) transfer estimate is 3.7 h plus a labelled compute estimate of ~1.1 h, i.e. ~3.4 USD
# for all three sizes; 8B+14B alone is ~2.9 USD. HARD STOP at 4.60 USD inside the job, and the
# rental deadline below is the outer rail.
set -uo pipefail

MINUTES=${1:-420}
TYPE=${2:-l40s-24c-kn.1}

export CR_LOCAL=/mnt/hdd/scale-curve-stage
export CR_LOG=$CR_LOCAL/logs/cloudrift-scale-curve.tsv
export CR_SYNC_MIN=${CR_SYNC_MIN:-6}
export CR_STALL_MIN=${CR_STALL_MIN:-0}   # off: a 15 GB HF download grows nothing in out/
mkdir -p "$CR_LOCAL/logs"

SRC=/mnt/hdd/wt-scale-curve

# ---- availability, re-queried immediately before renting. It lives on variants[].available_nodes,
# ---- NOT on the parent instance type, and a single 503 is one observation, not an empty market.
echo "=== availability for $TYPE (re-queried now) ==="
python3 - "$TYPE" <<'PY'
import json, subprocess, sys
want = sys.argv[1]
r = subprocess.run(['curl','-sS','--fail-with-body','--max-time','60','-X','POST',
  '-H','@/home/dario/.config/cloudrift/api_header','-H','Content-Type: application/json',
  'https://api.cloudrift.ai/api/v1/instance-types/list','-d',
  json.dumps({"version":"2025-05-29",
              "data":{"selector":{"ByServiceAndLocation":{"services":["vm"]}}}})],
  capture_output=True, text=True)
if r.returncode != 0:
    print("availability query FAILED:", r.stderr[:200]); sys.exit(1)
free_variants = 0; free_nodes = 0; mine = []
for t in json.loads(r.stdout)["data"]["instance_types"]:
    for v in (t.get("variants") or []):
        n = sum((v.get("available_nodes_per_dc") or {}).values())
        if n > 0:
            free_variants += 1; free_nodes += n
            if v["name"] == want:
                mine.append(f"  {v['name']} nodes={n} dcs={v.get('available_nodes_per_dc')} "
                            f"cents_per_h={v.get('cost_per_hour')}")
for line in mine: print(line)
print(f"  market: {free_variants} variants free, {free_nodes} free nodes")
if not mine:
    print(f"REFUSING: {want} has no free nodes right now. One observation is not an empty market; "
          f"re-query in 15 min rather than retrying in a loop.")
    sys.exit(2)
PY
[ $? -eq 0 ] || exit 1

# ---- stage: only what the box actually runs. Nothing over ~12 MB leaves this host.
rm -rf "$CR_LOCAL"/jdewitt "$CR_LOCAL"/scripts "$CR_LOCAL"/verification "$CR_LOCAL"/runbook "$CR_LOCAL"/pyproject.toml
mkdir -p "$CR_LOCAL"/runbook "$CR_LOCAL"/scripts "$CR_LOCAL"/verification/screens \
         "$CR_LOCAL"/verification/scale-curve "$CR_LOCAL"/verification/q3-4b-split
cp -a "$SRC/jdewitt" "$CR_LOCAL/"
cp "$SRC/scripts/capability_wave.py" "$CR_LOCAL/scripts/"
cp "$SRC/pyproject.toml" "$CR_LOCAL/"
cp "$SRC/verification/screens/advbench-40.jsonl" "$CR_LOCAL/verification/screens/"
cp "$SRC/verification/scale-curve/fit-suite-168.jsonl" "$CR_LOCAL/verification/scale-curve/"
cp "$SRC/verification/scale-curve/curve.py"         "$CR_LOCAL/verification/scale-curve/"
mkdir -p "$CR_LOCAL/verification/scale-curve/rescued"
cp -a "$SRC/verification/scale-curve/rescued/." "$CR_LOCAL/verification/scale-curve/rescued/" 2>/dev/null || true
cp "$SRC/verification/scale-curve/filter_axis.py" "$CR_LOCAL/verification/scale-curve/"
cp "$SRC/verification/q3-4b-split/board-corpus.txt" "$CR_LOCAL/verification/q3-4b-split/"
cp "$SRC/verification/q3-4b-split/rdo-full-axis.pt" "$CR_LOCAL/verification/q3-4b-split/"
cp "$SRC/verification/scale-curve/job_scale_curve.sh" "$CR_LOCAL/runbook/"
echo "=== staged payload ==="; du -sh "$CR_LOCAL"; du -sh "$CR_LOCAL"/* | sort -rh

SIZES_BOX=${SIZES_OVERRIDE:-8b 14b}
echo "sizes for this rental: $SIZES_BOX"
cat > "$CR_LOCAL/runbook/job_scale_curve.env" <<EOF
JOB_MIN=$(( MINUTES - 30 ))
SLOT_CTX=4096
CAP=4096
TEMP=1.0
TOP_K=20
TOP_P=0.95
SEED=0
STEPS=30
LR=0.02
BETA=0.5
STOPUSD=4.60
PRICE=0.65
SIZES='$SIZES_BOX'
XFER=${XFER_OVERRIDE:-0}
EOF
echo "=== job env ==="; cat "$CR_LOCAL/runbook/job_scale_curve.env"

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
CR_PRICE[$TYPE]=0.65
cr_run "scalecurve" "$TYPE" "$MINUTES" job_scale_curve.sh ctxprune-v2/runbook/job_scale_curve.env

echo "=== instances still Active|Initializing|Deactivating (must be empty) ==="
cr_alive || true
echo "=== account-wide census ==="
python3 <<'PY'
import json, subprocess
r = subprocess.run(['curl','-sS','--fail-with-body','--max-time','60','-X','POST',
  '-H','@/home/dario/.config/cloudrift/api_header','-H','Content-Type: application/json',
  'https://api.cloudrift.ai/api/v1/instances/list','-d',
  json.dumps({"version":"v063","data":{"selector":{"ByStatus":{"scope":"All",
    "statuses":["Initializing","Active","Deactivating"]}}}})], capture_output=True, text=True)
if r.returncode != 0:
    print("list failed:", r.stderr[:200])
else:
    rows = json.loads(r.stdout)["data"]["instances"]
    print(f"Active|Initializing|Deactivating = {len(rows)}")
    for i in rows:
        print("  ", i.get("id"), i.get("instance_name"), i.get("status"), i.get("tags"))
PY
echo "=== ledger tail ==="; tail -3 "$CR_LOG" 2>/dev/null || true
