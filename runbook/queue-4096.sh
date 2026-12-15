#!/bin/bash
# NEUTRALISED 2026-12-09. This script used to wait for free VRAM on the user's machine and then
# grab the GPU. The user's instruction is that this lane does not run GPU work on their box, so the
# wait loop is GONE: the script cannot start itself, cannot poll memory, and cannot serve anything.
#
# The job it was waiting to run now lives on CloudRift:
#   runbook/cloudrift_slot4096.sh   (orchestrator: rent -> upload -> run -> collect -> terminate)
#   runbook/job_slot4096.sh         (the job that runs ON the rented box)
#
# This file is kept only so the history of the local attempt stays readable next to the reason it
# was abandoned. Running it prints the refusal below and exits 2.
set -uo pipefail
cat >&2 <<'MSG'
REFUSED: local GPU work is disabled in this lane by user instruction.

  The 4096-token-slot control runs on CloudRift:
      bash runbook/cloudrift_slot4096.sh <instance-type> <max-minutes>

  Sized from the failures measured on this box while it was free:
      -c 16384 --parallel 1 : cudaMalloc 2304 MiB failed for the KV cache
      -c 8192  --parallel 1 : cudaMalloc 1152 MiB failed at 4,375 MiB free
      -c 4096  --parallel 1 : cudaMalloc 4,076 MiB failed at 3,875 MiB free

  Nothing here waits for memory, polls nvidia-smi, or launches a server.
MSG
exit 2
