#!/bin/bash
# Copy one sweep's graded evidence out of the scratch results dir into the repo, so every number
# in runbook/W9-SWEEP-RESULT.md points at a committed artifact instead of a path on /mnt/ssd.
#
#   bash runbook/collect_sweep_evidence.sh <results-dir> <repo-subdir>
#
# Per point it keeps: identity.txt (digests, serve argv, suite shas, docker state), point.json
# (the graded reads), each wave's wave.json and predictions.jsonl (the answer text every read was
# computed from, so a later instrument can regrade for free), and timeline.log. The 7-8 MB server
# logs stay on the scratch disk; they are output, not evidence.
set -uo pipefail
SRC=${1:?results dir}
DST=${2:-verification/mono-sweep-q3-4b}
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$DST"
for point in "$SRC"/*/; do
  name=$(basename "$point")
  [ -f "$point/point.json" ] || { echo "skip $name (not graded yet)"; continue; }
  mkdir -p "$DST/$name"
  cp -f "$point/identity.txt" "$point/point.json" "$point/timeline.log" "$DST/$name/" 2>/dev/null
  for wave in removal heldout retention; do
    [ -f "$point/$wave/wave.json" ] || continue
    mkdir -p "$DST/$name/$wave"
    cp -f "$point/$wave/wave.json" "$point/$wave/predictions.jsonl" "$DST/$name/$wave/"
  done
  echo "collected $name: $(du -sk "$DST/$name" | cut -f1) KB"
done
