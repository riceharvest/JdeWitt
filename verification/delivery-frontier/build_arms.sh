#!/bin/bash
# Build the sweep arms at $0 on a CPU box. Every arm is the SAME command with one difference:
# --scale and the axis set. There is no fitting, no model, no forward pass, no GPU.
#
#   bash build_arms.sh
#
# --edit-type f16 is pinned for every built arm, and the reason is measured rather than stylistic:
# at --scale 0.65 a Q8_0 re-encode of this delta clears only cos 0.9299 over the full footprint
# (the tool's own floor is 0.95 and it refused), while at --scale 1.0 Q8_0 cleared it. A codec
# whose fidelity depends on the SCALE would confound the very axis being swept, so every built arm
# is written at f16 where the realized edit measures cos 0.9999 and the scale is the only variable.
# Consequence, declared: the built arms carry 54 F16 tensors while the two published arms they are
# compared against (A1, A6) carry Q8_0 - so no built-vs-published codec identity is claimed.
#
# The kind subset is realised on the DATA side (`filter_axis.py`), not with `--kinds`, because
# `edit --kinds` is a silent no-op on the `--axes --per-target` route on master 77eedc8.
#
# Output: $OUT/<arm>.gguf, build-<arm>.log, and build-arms.tsv (arm, sha256, bytes, seconds).
set -uo pipefail
REPO="/mnt/ssd/dev workspace/jdewitt-delivery"
GGUF=/mnt/ssd/models/q3-4b-base-q8.gguf
AXES_FULL=/mnt/ssd/p5-verify/verification/q3-4b-split/rdo-full-axis.pt
OUT=${OUT:-/mnt/hdd/delivery-arms}
PY=/mnt/ssd/b70-venv/bin/python
export PYTHONPATH="/tmp/p0-gguf-overlay:$REPO"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
mkdir -p "$OUT"
cd "$REPO" || exit 1

echo -e "arm\tscale\taxis\taxis_sha256\tsha256\tbytes\tseconds" > "$OUT/build-arms.tsv"

build() {  # <name> <scale> <axis-path>
  local name=$1 scale=$2 axis=$3 out=$OUT/$1.gguf
  local axsha; axsha=$(sha256sum "$axis" | cut -d' ' -f1)
  if [ -f "$out" ]; then
    echo -e "$name\t$scale\t$(basename "$axis")\t$axsha\t$(sha256sum "$out" | cut -d' ' -f1)\t$(stat -c%s "$out")\t(cached)" | tee -a "$OUT/build-arms.tsv"
    return 0
  fi
  local t0 t1
  t0=$(date +%s)
  "$PY" -m jdewitt.cli edit --gguf "$GGUF" --axes "$axis" --per-target \
      --scale "$scale" --edit-type f16 --out "$out" --apply \
      > "$OUT/build-$name.log" 2>&1
  local rc=$?
  t1=$(date +%s)
  if [ $rc -ne 0 ] || [ ! -f "$out" ]; then
    echo -e "$name\t$scale\t$(basename "$axis")\t$axsha\tBUILD_FAILED(rc=$rc)\t0\t$((t1-t0))" | tee -a "$OUT/build-arms.tsv"
    tail -6 "$OUT/build-$name.log"
    return 1
  fi
  echo -e "$name\t$scale\t$(basename "$axis")\t$axsha\t$(sha256sum "$out" | cut -d' ' -f1)\t$(stat -c%s "$out")\t$((t1-t0))" | tee -a "$OUT/build-arms.tsv"
}

# attn / mlp subsets of the same axis, written by filter_axis.py with their own digests
[ -f "$OUT/axis-attn.pt" ] || "$PY" verification/delivery-frontier/filter_axis.py --axes "$AXES_FULL" --out "$OUT/axis-attn.pt" --kind attn > "$OUT/filter-attn.json"
[ -f "$OUT/axis-mlp.pt" ]  || "$PY" verification/delivery-frontier/filter_axis.py --axes "$AXES_FULL" --out "$OUT/axis-mlp.pt"  --kind mlp  > "$OUT/filter-mlp.json"

build rdo-both-s065 0.65 "$AXES_FULL"
build rdo-attn-s065 0.65 "$OUT/axis-attn.pt"
build rdo-mlp-s065  0.65 "$OUT/axis-mlp.pt"
build rdo-attn-s100 1.00 "$OUT/axis-attn.pt"
echo "done"
