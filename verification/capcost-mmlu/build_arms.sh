#!/bin/bash
# Build the four sweep artifacts from the recovered axis, one at a time, and transport each as a
# byte patch. Runs on the CPU-only box: no model is loaded, no GPU is touched.
#
#   bash verification/capcost-mmlu/build_arms.sh [arm ...]
#
# Every arm is one lever away from A0, which is the rebuilt m3-rdokl. Nothing here is an estimate:
# each artifact is hashed, its realised along-axis factor is measured by the repository's own
# scale-audit (declared-axis mode, so the denominator is the base's own along-axis component), and
# the transport patch is written from its bytes. The artifact is deleted once the patch exists:
# the patch plus the asserted sha256 is the transportable record, and this disk has 23 GB.
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=${PY:-/mnt/ssd/b70-venv/bin/python}
BASE=${BASE:-/mnt/ssd/models/q3-4b-base-q8.gguf}
BASE_SHA=dc4ae2660e73cc2af48989d74044a2c1f484d5e7a71fc36ee559e8c7ebc32e73
M3=${M3:-/mnt/ssd/models/q3-4b-rdokl.gguf}
M3_SHA=9418c98cf71ebd336869667f9b5f198c32a13c38bd820b810579b9cb7b4b1183
AXES=${AXES:-/mnt/ssd/capcost-work/m3-axis.pt}
W=${W:-/mnt/ssd/capcost-work}
mkdir -p "$W/arms" "$W/patches" "$W/reports"
export PYTHONPATH="/tmp/p0-gguf-overlay:$REPO"

[ "$(sha256sum "$BASE" | cut -d' ' -f1)" = "$BASE_SHA" ] || { echo "base sha mismatch"; exit 2; }
[ "$(sha256sum "$M3" | cut -d' ' -f1)" = "$M3_SHA" ] || { echo "m3 sha mismatch"; exit 2; }
[ -f "$AXES" ] || { echo "axis file missing: $AXES"; exit 2; }

# label | extra operands | what it is
arms=${*:-"A0 B-normrow C-s80 D-narrow"}
build() {  # build <label> <out-name> <operand string>
  local label=$1 out=$2 ops=$3
  local art=$W/arms/$out.gguf
  echo "=== $label -> $art"
  echo "operands: $ops"
  [ -f "$W/patches/$out.patch" ] && [ -f "$W/reports/$out.scaleaudit.json" ] && \
    [ -s "$W/reports/$out.scaleaudit.json" ] && { echo "arm $out already built (patch + audit present), skipping"; return 0; }
  if [ -f "$art" ]; then
    echo "artifact already present ($(stat -c%s "$art") B); rebuilding only the transport"
  else
    # shellcheck disable=SC2086
    "$PY" -m jdewitt.cli edit --gguf "$BASE" --axes "$AXES" --per-target \
        --kinds attn_output --edit-type preserve --min-cos 0.95 $ops \
        --out "$art" --apply > "$W/reports/$out.edit.json" 2>&1
    local rc=$?
    if [ $rc -ne 0 ] || [ ! -f "$art" ]; then
      echo "EDIT FAILED ($rc) for $label; retry instructions:" >&2
      /usr/bin/grep -m5 -E 'error|refus|Error' "$W/reports/$out.edit.json" >&2
      return 1
    fi
  fi
  local sha bytes
  sha=$(sha256sum "$art" | cut -d' ' -f1); bytes=$(stat -c%s "$art")
  echo "$label $art sha256=$sha bytes=$bytes" | tee -a "$W/arms.txt"
  # transport: only the edited tensors' stored blocks. `patch_transport.py` writes the header
  # BEFORE the blocks; `runbook/gguf_byte_patch.py diff` writes it over the first block (measured:
  # its first block's digest does not match the digest its own header records), so it is not used.
  "$PY" "$REPO/verification/capcost-mmlu/patch_transport.py" diff --base "$BASE" --edited "$art" \
      --out "$W/patches/$out.patch" > "$W/reports/$out.patch.log" 2>&1 || { echo "PATCH DIFF FAILED"; return 1; }
  local psha
  psha=$(sha256sum "$W/patches/$out.patch" | cut -d' ' -f1)
  echo "$label patch=$out.patch patch_sha256=$psha patch_bytes=$(stat -c%s "$W/patches/$out.patch")" | tee -a "$W/patches.txt"
  # round trip: base + patch must reproduce the artifact byte for byte, or the transport is broken
  # and nothing about this arm may be served.
  "$PY" "$REPO/verification/capcost-mmlu/patch_transport.py" apply --base "$BASE" \
      --patch "$W/patches/$out.patch" --out "$W/arms/.verify.gguf" > "$W/reports/$out.apply.log" 2>&1
  local vsha
  vsha=$(sha256sum "$W/arms/.verify.gguf" 2>/dev/null | cut -d' ' -f1)
  rm -f "$W/arms/.verify.gguf"
  if [ "$vsha" != "$sha" ]; then
    echo "ROUND TRIP MISMATCH for $label: patch+base -> $vsha, artifact $sha" >&2
    return 1
  fi
  echo "$label round_trip=ok (base+patch reproduces $sha)" | tee -a "$W/patches.txt"
  # realised along-axis factor, measured against the recovered axis (declared-axis mode)
  "$PY" -m jdewitt.cli scale-audit --base "$BASE" --edited "$art" --axes "$AXES" --axes-key axes_by_target \
      > "$W/reports/$out.scaleaudit.json" 2>&1 || echo "scale-audit failed for $label" >&2
  "$PY" - "$W/reports/$out.scaleaudit.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
rows = d.get('rows') or []
f = [r.get('effective_along_axis_factor') for r in rows if r.get('effective_along_axis_factor') is not None]
if f:
    print(f"    measured realised along-axis factor: n={len(f)} min={min(f):.6f} "
          f"median={sorted(f)[len(f)//2]:.6f} max={max(f):.6f}")
else:
    print('    realised factor: UNMEASURED', json.dumps(d)[:300])
PY
  rm -f "$art"
  echo "    (artifact deleted; patch + sha are the record)"
}

for a in $arms; do
  case "$a" in
    A0)        build A0        A0        "--layers 9-32 --scale 0.998" ;;
    B-normrow) build B-normrow B-normrow "--layers 9-32 --scale 0.998 --norm-preserve row --norm-tolerance 1e-3" ;;
    C-s80)     build C-s80     C-s80     "--layers 9-32 --scale 0.80" ;;
    D-narrow)  build D-narrow  D-narrow  "--layers 20-32 --scale 0.998" ;;
    *) echo "unknown arm $a" >&2; exit 2 ;;
  esac
done
echo "=== done"; cat "$W/arms.txt" 2>/dev/null
