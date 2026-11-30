#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Run one layout-verify case end to end. CPU only, no model, no serve, no GPU.
#
#   bash scripts/layout_verify_case.sh <artifact> <slug> <seed> <copy|in-place>
#
# The SOURCE artifact under /mnt/ssd/models is only read: hashed, then copied
# (btrfs reflink) into $SCRATCH/<slug>/. The in-place case replaces the COPY.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python}"
export PYTHONPATH="$REPO"
SCRATCH="${SCRATCH:-/mnt/ssd/hermes/cache/scratch/layout-verify/run}"
artifact="$1"; slug="$2"; seed="$3"; mode="$4"
work="$SCRATCH/$slug"
mkdir -p "$work"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$work/$.log"; }

cli() { "$PY" -m jdewitt.cli "$@"; }

echo "=== $slug ($mode)" | tee "$work/$.log"
sha256sum "$artifact" > "$work/source.sha256"
copy="$work/artifact.gguf"
[ -f "$copy" ] || cp --reflink=auto "$artifact" "$copy"

# 1. discovery (survivorship: the source is the artifact the evidence names)
if [ ! -f "$work/route/survey.json" ]; then
  echo "[1/7] survey" | tee -a "$work/$.log"
  cli route --gguf "$copy" survey --workdir "$work/route" > "$work/survey.stdout" 2>&1
fi
read -r layers hidden < <("$PY" -c "
import json; a=json.load(open('$work/route/survey.json'))['artifact']; print(a['layers'], a['hidden'])")
echo "geometry: layers=$layers hidden=$hidden"

# 2. deterministic unit axis at the artifact's own geometry
echo "[2/7] axis" | tee -a "$work/$.log"
"$PY" "$REPO/scripts/layout_verify_axis.py" --layers "$layers" --hidden "$hidden" \
    --seed "$seed" --out "$work/axis.pt" | tee -a "$work/$.log"
"$PY" "$REPO/scripts/layout_verify_axis.py" --layers "$layers" --hidden "$hidden" \
    --seed "$seed" --out "$work/axis-rerun.pt" > /dev/null
"$PY" -c "
import torch,sys
a=torch.load('$work/axis.pt',map_location='cpu',weights_only=False)['axes']
b=torch.load('$work/axis-rerun.pt',map_location='cpu',weights_only=False)['axes']
ok=bool(torch.equal(a,b))
print(f'axis_deterministic={ok}')
sys.exit(0 if ok else 1)" | tee -a "$work/$.log"

# 3. plan at full strength: a 1e-3 axis is BELOW the codec grid and the gate
#    refuses CODEC_FLOOR, which is recorded separately as evidence.
echo "[3/7] plan" | tee -a "$work/$.log"
plan_scale="${PLAN_SCALE:-1.0}"
cli route --workdir "$work/route" plan --axes "$work/axis.pt" --scale "$plan_scale" \
    > "$work/plan.stdout" 2>&1

# 4. gate: writes a candidate per type, reads the FULL footprint back
echo "[4/7] gate" | tee -a "$work/$.log"
gate_type="${GATE_TYPE:-f16}"
cli route --workdir "$work/route" gate --edit-type "$gate_type" > "$work/gate.stdout" 2>&1 || true

# 5. apply
echo "[5/7] apply" | tee -a "$work/$.log"
if [ "$mode" = "in-place" ]; then
  cli route --workdir "$work/route" apply --in-place > "$work/apply.stdout" 2>&1
else
  cli route --workdir "$work/route" apply --out "$work/edited.gguf" > "$work/apply.stdout" 2>&1
fi

# 6. the tool's own verify step
echo "[6/7] verify" | tee -a "$work/$.log"
cli route --workdir "$work/route" verify > "$work/verify.stdout" 2>&1 || true

# 7. independent byte-level recomputation from the two files
echo "[7/7] independent compare" | tee -a "$work/$.log"
if [ "$mode" = "in-place" ]; then
  edited="$copy"
  src_for_compare="$copy"   # after apply the copy IS the edited file
  "$PY" "$REPO/scripts/layout_verify_compare.py" --pristine "$artifact" \
      --edited "$edited" --axes "$work/axis.pt" --scale "$plan_scale" \
      --out "$work/compare-edited.json" > /dev/null
  # revert: gguf-revert writes the saved pre-patch bytes back
  echo "[revert] gguf-revert" | tee -a "$work/$.log"
  cli gguf-revert "$copy" "$copy.revert.npz" > "$work/revert.stdout" 2>&1 || true
  sha256sum "$copy" > "$work/reverted.sha256"
  "$PY" - "$work" <<'PYEOF' | tee -a "$work/$.log"
import sys, pathlib
work = pathlib.Path(sys.argv[1])
source = work.joinpath('source.sha256').read_text().split()[0]
after = work.joinpath('reverted.sha256').read_text().split()[0]
print(f'revert_byte_exact={source == after} source={source[:16]} reverted={after[:16]}')
PYEOF
else
  cp -a "$work/route/candidates/$gate_type.gguf" "$work/edited.gguf"
  "$PY" "$REPO/scripts/layout_verify_compare.py" --pristine "$artifact" \
      --edited "$work/edited.gguf" --axes "$work/axis.pt" --scale "$plan_scale" \
      --out "$work/compare-edited.json" > /dev/null
fi
echo "=== done $slug" | tee -a "$work/$.log"
