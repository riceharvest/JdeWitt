#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Reproduce verification/layout-verify/*.json: the quantized edit path on three
# real, untouched GGUFs. CPU only; no model load, tokenizer, serve or GPU.
#
#   PY=<venv python with torch+gguf> bash scripts/layout_verify_run.sh
#
# Sources under /mnt/ssd/models are only ever READ. Every artifact is copied to
# the scratch dir first; the in-place case runs on the COPY, never the source.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/mnt/ssd/dev workspace/JdeWitt/.venv/bin/python}"
export PYTHONPATH="$REPO"
SCRATCH="${SCRATCH:-/mnt/ssd/hermes/cache/scratch/layout-verify/run}"
MODELS=/mnt/ssd/models
mkdir -p "$SCRATCH"

run() { echo "+ $*"; "$@"; }

# artifact | slug | seed | write-mode (copy|in-place)
CASES=(
  "$MODELS/qwen25-1.5b-instruct-q4_k_m.gguf|qwen25-1.5b-instruct-q4_k_m|0|copy"
  "$MODELS/spark/Spark-X2.6-4B-Q4_K_M.gguf|spark-x2.6-4b-q4_k_m|2|copy"
  "$MODELS/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf|inkling-2-mini-iq4_nl|1|in-place"
)

for case in "${CASES[@]}"; do
  IFS='|' read -r artifact slug seed mode <<<"$case"
  work="$SCRATCH/$slug"
  mkdir -p "$work"
  echo "=== $slug ($mode)"

  # 1. source hash, then a private copy so nothing under /mnt/ssd/models is written
  sha256sum "$artifact" > "$work/source.sha256"
  copy="$work/artifact.gguf"
  [ -f "$copy" ] || cp --reflink=auto "$artifact" "$copy"

  # 2. discovery
  run "$PY" -m jdewitt.cli route --gguf "$copy" survey --workdir "$work/route"

  # 3. deterministic unit axis at the artifact's own geometry
  read -r layers hidden < <("$PY" -c "
import json,sys
a=json.load(open('$work/route/survey.json'))['artifact']
print(a['layers'], a['hidden'])")
  run "$PY" "$REPO/scripts/layout_verify_axis.py" --layers "$layers" --hidden "$hidden" \
      --seed "$seed" --out "$work/axis.pt"

  # 4. plan / gate / apply at full strength (a 1e-3 axis is below the codec grid and
  #    CODEC_FLOOR-refuses by design; the layout proof uses the strength that ships)
  run "$PY" -m jdewitt.cli route --workdir "$work/route" plan --axes "$work/axis.pt" --scale 1.0
  run "$PY" -m jdewitt.cli route --workdir "$work/route" gate --edit-type f16
  if [ "$mode" = "in-place" ]; then
    run "$PY" -m jdewitt.cli route --workdir "$work/route" apply --in-place
    run "$PY" -m jdewitt.cli route --workdir "$work/route" verify
    run "$PY" "$REPO/scripts/layout_verify_compare.py" --pristine "$artifact" \
        --edited "$copy" --axes "$work/axis.pt" --scale 1.0 --out "$work/compare-edited.json"
    echo "+ revert + sha256 check"
    cp -a "$copy" "$work/edited-before-revert.gguf"
    run "$PY" -m jdewitt.cli gguf-revert "$copy" "$copy.revert.npz"
    science=$(sha256sum "$copy" | cut -d' ' -f1)
    source=$(cut -d' ' -f1 "$work/source.sha256")
    [ "$science" = "$source" ] && echo "revert_byte_exact=true $science" | tee "$work/revert.txt"
  else
    run "$PY" -m jdewitt.cli route --workdir "$work/route" apply --out "$work/edited.gguf"
    run "$PY" -m jdewitt.cli route --workdir "$work/route" verify
    run "$PY" "$REPO/scripts/layout_verify_compare.py" --pristine "$artifact" \
        --edited "$work/edited.gguf" --axes "$work/axis.pt" --scale 1.0 \
        --out "$work/compare-edited.json"
  fi
done
