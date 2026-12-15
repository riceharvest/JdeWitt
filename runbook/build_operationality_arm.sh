#!/bin/bash
# Build one edited artifact at a stated EFFECTIVE factor, and refuse the scales that silently invert.
#
# Why the guard: `jdewitt/ggufio.py:396-397` writes `-scale * (a.T @ (a @ W))`, so the tensor keeps
# `1 - scale` of its component along the axis. scale 1.0 removes the axis (factor 0), scale 2.0
# NEGATES it (factor -1), scale 4.0 triples the inversion (-3) — and every cos-based fidelity gate
# in this tree stays at ~0.998 through the sign flip, so nothing upstream notices. rescue-27b found
# it at 4.0; my own W9 "strength ladder" was 0, -0.5, -1, -2 for the same reason.
#
# Therefore: this wrapper refuses any scale >= 1 with a typed error naming the effective factor,
# requires the base digest, records the factor in the artifact identity, and only ever builds in
# the removal direction (0 < scale < 1, factor 1-scale in (0,1)).
#
#   bash runbook/build_operationality_arm.sh --check --scale 0.5 --axes AX.pt
#   bash runbook/build_operationality_arm.sh --scale 0.5 --axes AX.pt --out OUT.gguf [--base GGUF]
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
BASE=${BASE:-/mnt/ssd/hermes/models/q3-4b-base-q8.gguf}
BASE_SHA_EXPECTED=67db5ebe21965b6b9612d44a315fe2cda44d893c0163561c0e0c2236d80377a5
CHECK=""; SCALE=""; AXES=""; OUT=""

die() { echo "{\"error\": {\"code\": \"$1\", \"message\": \"$2\"}}" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK=1; shift ;;
    --scale) SCALE=$2; shift 2 ;;
    --axes) AXES=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --base) BASE=$2; shift 2 ;;
    *) die "BAD_ARG" "unknown argument $1" ;;
  esac
done

[ -n "$SCALE" ] || die "SCALE_REQUIRED" "pass --scale (0 < scale < 1; the effective factor is 1-scale)"
python3 - "$SCALE" <<'PY' || exit 2
import sys
raw = sys.argv[1]
try:
    scale = float(raw)
except ValueError:
    print('{"error": {"code": "SCALE_NOT_NUMERIC", "message": "scale must be a number"}}', file=sys.stderr)
    sys.exit(2)
if scale <= 0:
    print('{"error": {"code": "SCALE_NON_POSITIVE", "message": "scale must be > 0"}}', file=sys.stderr)
    sys.exit(2)
if scale >= 1:
    factor = 1 - scale
    print('{"error": {"code": "SCALE_INVERTS_AXIS", "message": "scale %g leaves an effective factor of %g along the axis (ggufio.py:396 writes -scale*P_a(W)): at 1.0 the axis is removed, above 1.0 it is NEGATED, and every cos-based fidelity gate reads ~0.998 through the sign flip. Use 0 < scale < 1 for removal; a scale >= 1 build must be requested by name, not by accident."}}' % (scale, factor), file=sys.stderr)
    sys.exit(2)
print('effective_factor=%g' % (1 - scale))
PY

[ -n "$AXES" ] || die "AXES_REQUIRED" "pass --axes (a .pt carrying the fitted direction)"
[ -f "$AXES" ] || die "AXES_MISSING" "no such axes file: $AXES"
[ -f "$BASE" ] || die "BASE_MISSING" "no such base gguf: $BASE"

BASE_SHA=$(sha256sum "$BASE" | cut -d' ' -f1)
if [ "$BASE_SHA" != "$BASE_SHA_EXPECTED" ]; then
  die "BASE_DIGEST_MISMATCH" "base $BASE is $BASE_SHA, expected $BASE_SHA_EXPECTED; a delta measured against a different base is not comparable"
fi
AXES_SHA=$(sha256sum "$AXES" | cut -d' ' -f1)

if [ -n "$CHECK" ]; then
  cat <<EOF
base=$BASE
base_sha256=$BASE_SHA
axes=$AXES
axes_sha256=$AXES_SHA
scale=$SCALE
effective_factor=$(python3 -c "print(1-float('$SCALE'))")
refuse_scale_ge_1=ok
EOF
  exit 0
fi

[ -n "$OUT" ] || die "OUT_REQUIRED" "pass --out"
[ -e "$OUT" ] && die "OUT_EXISTS" "refusing to overwrite $OUT"

FACTOR=$(python3 -c "print(1-float('$SCALE'))")
echo "[build] base=$BASE_SHA axes=$AXES_SHA scale=$SCALE effective_factor=$FACTOR"
PYTHONPATH=${PYTHONPATH:-/home/dario/rankk-venv/lib/python3.12/site-packages} \
python3 -m jdewitt.spanfit build \
  --gguf-in "$BASE" --out "$OUT" --axes "$AXES" \
  --source-key 'model.layers.*.self_attn.o_proj.weight' \
  --source-key 'model.layers.*.mlp.down_proj.weight' \
  --layers 36 --shape shared --axis-space output --scale "$SCALE"

ART_SHA=$(sha256sum "$OUT" | cut -d' ' -f1)
{
  echo "artifact=$OUT"
  echo "artifact_sha256=$ART_SHA"
  echo "base=$BASE"
  echo "base_sha256=$BASE_SHA"
  echo "axes=$AXES"
  echo "axes_sha256=$AXES_SHA"
  echo "scale=$SCALE"
  echo "effective_factor=$FACTOR"
  echo "note=effective_factor is 1-scale because ggufio.py:396 writes -scale*P_a(W); 0 means the axis is removed, 1 means untouched, negative means inverted"
} > "$OUT.identity.txt"
echo "[build] $OUT sha256=$ART_SHA factor=$FACTOR"
