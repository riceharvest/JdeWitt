#!/bin/bash
# Rent one CloudRift box, move the payload with PARALLEL streams, run the sweep, copy back, terminate.
#
# WHY THIS EXISTS NEXT TO cloudrift_capcost.sh: the lane's harness (`runbook/cr.sh`) moves the
# payload with two single-stream rsyncs. Measured on this link, that carried the 4.28 GB base at
# **0.31 MB/s** -- 4.7 h of billed time before the job's first row, against 0.31 MB/s x 5.3 GB. The
# payload is one large file plus five medium ones, and a single TCP stream to that datacenter does
# not fill the link, so the transfer is done here in N parallel byte ranges and the result is
# asserted against the local sha256. Everything else is the proven harness, called by function:
# `cr_api`, `cr_dc`, `cr_info`, `cr_field`, `cr_cloudinit`, `cr_terminate`, `cr_ledger` all come
# from cr.sh unchanged.
#
#   bash verification/capcost-mmlu/cloudrift_capcost_parallel.sh <type> <minutes> [streams]
#
# Three termination rails, because a forgotten box is the one failure this project has had before:
#   1. the EXIT/INT/TERM trap here: copy out, terminate, verify, ledger;
#   2. a one-shot `systemd-run --user` reaper at deadline + 20 min, if the user manager is up;
#   3. `shutdown -h` on the box itself at deadline + 15 min (cloud-init), which stops billing only
#      after the provider tears it down -- rail 1 is the one that actually ends it.
set -uo pipefail
TYPE=${1:?instance type}
MINUTES=${2:-150}
STREAMS=${STREAMS:-8}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=/mnt/ssd/capcost-work
export HOME=/home/dario/capcost-home
export CR_LOCAL=/mnt/ssd/capcost-repo
export CR_LOG=${CR_LOG:-$REPO/verification/capcost-mmlu/cloudrift-ledger.tsv}
export CR_BADNODES=${CR_BADNODES:-$W/badnodes-capcost.tsv}
BASE=${BASE:-/mnt/ssd/models/q3-4b-base-q8.gguf}   # the real file, not the staging symlink: `stat -c%s` on a
                                       # dangling link reads 0 and a 0-byte upload "succeeds"
BASE_SHA=dc4ae2660e73cc2af48989d74044a2c1f484d5e7a71fc36ee559e8c7ebc32e73

# shellcheck source=/home/dario/ctxprune-v2/runbook/cr.sh
source /home/dario/ctxprune-v2/runbook/cr.sh
set +e            # this script does its own error handling; cr.sh's helpers assume it where noted

# ---- the arms: label=local-path. `-` means the unedited base. ----
ARMS="base=-"
ARMS_SHA="base=$BASE_SHA"
for label in A0 B-normrow C-s80 D-narrow; do
  sha=$(awk -v l="$label" '$1==l {for(i=3;i<=NF;i++){split($i,kv,"="); if(kv[1]=="sha256") print kv[2]}}' "$W/arms.txt" | tail -1)
  [ -n "$sha" ] || { echo "refusing: no measured sha for $label in $W/arms.txt" >&2; exit 2; }
  ARMS="$ARMS $label=ctxprune-v2/work/patches/$label.patch"
  ARMS_SHA="$ARMS_SHA $label=$sha"
done

CR_STEP=capcost CR_ITYPE=$TYPE CR_ID="" CR_T0=$(date +%s) CR_OUTCOME=failed CR_REASON="runner died"
CR_HDR=$HOME/.config/cloudrift/api_header
CR_KEY=$HOME/.ssh/cloudrift_ed25519
mkdir -p "$CR_LOCAL/logs" "$W"
CR_STATE="$CR_LOCAL/logs/.cr-capcost.state"; : > "$CR_STATE"

TARGET=""; PORT=""; ID=""; KH=""
say() { echo "[$(date +%T)] $*"; }

copy_and_end() {
  local rc=$?
  set +e
  trap - EXIT TERM INT
  say "cleanup ($CR_OUTCOME${CR_REASON:+: $CR_REASON}): copy results, terminate ${ID:-nothing rented}, ledger"
  if [ -n "$TARGET" ]; then
    mkdir -p "$CR_LOCAL/results/rented/capcost"
    rsync -az --partial --timeout=180 -e "$RSH" "$TARGET:ctxprune-v2/out/capcost/" \
        "$CR_LOCAL/results/rented/capcost/" && say "results copied" || say "WARNING: result copy failed"
  fi
  if [ -n "$ID" ]; then
    systemctl --user stop "cr-reap-$ID.timer" 2>/dev/null
    cr_terminate "$ID" || say "WARNING: $ID did not terminate cleanly -- CHECK THE CONSOLE NOW"
    local secs=$(( $(date +%s) - CR_T0 ))
    printf '%s\t%s\t%s\t%s\t%d\t%.2f\t%s\t%s\t%s\n' "$(date -d @"$CR_T0" +%FT%T)" "$(date +%FT%T)" \
      "capcost" "$TYPE" "$secs" "$(/mnt/ssd/b70-venv/bin/python -c "print($secs/3600*0.39)")" \
      "$ID" "$CR_OUTCOME" "$CR_REASON" >> "$CR_LOG"
    say "box lifetime ${secs}s (~$(/mnt/ssd/b70-venv/bin/python -c "print(round($secs/3600*0.39,2))") USD at 0.39/h)"
  fi
  say "done: $CR_OUTCOME"
  exit "$rc"
}
trap copy_and_end EXIT
trap 'CR_OUTCOME=stopped; CR_REASON=SIGTERM; exit 143' TERM
trap 'CR_OUTCOME=stopped; CR_REASON=SIGINT; exit 130' INT

# ---- rent ----
DC=$(CR_DRY_TYPE=$TYPE cr_dc "$TYPE")
[ -n "$DC" ] || { echo "no free $TYPE right now; nothing rented" >&2; CR_REASON="no stock"; exit 1; }
NAME="capcost-$(date +%m%d%H%M)"
BODY=$(/mnt/ssd/b70-venv/bin/python -c '
import json, sys
itype, dc, img, pub, ci, name = sys.argv[1:7]
print(json.dumps({"selector": {"ByInstanceTypeAndLocation": {"instance_type": itype, "datacenters": [dc]}},
                  "config": {"VirtualMachine": {"image_url": img,
                                                "ssh_key": {"PublicKeys": [pub.strip()]},
                                                "cloudinit_commands": ci}},
                  "with_public_ip": False, "name": name, "tags": ["ctxprune", "capcost"]}))' \
  "$TYPE" "$DC" "$CR_IMAGE" "$(cat "$CR_KEY.pub")" "$(cr_cloudinit "$MINUTES")" "$NAME")
RESP=$(cr_api instances/rent "$BODY") || { echo "rent failed: $RESP" >&2; CR_REASON="rent failed"; exit 1; }
ID=$(printf '%s' "$RESP" | /usr/bin/grep -oE '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' | head -1)
[ -n "$ID" ] || { echo "rent returned no id: $RESP" >&2; CR_REASON="rent id"; exit 1; }
say "rented $ID ($TYPE at $DC, deadline $MINUTES min)"; printf 'id=%s\ntype=%s\ndc=%s\n' "$ID" "$TYPE" "$DC" >> "$CR_STATE"
systemd-run --user --quiet --unit "cr-reap-$ID" --on-active="$((MINUTES + 20))min" \
  /home/dario/ctxprune-v2/runbook/cr_reap.sh "$ID" 2>/dev/null || say "note: user reaper timer unavailable (rail 1 still armed)"

# ---- wait for the box ----
INFO="{}"
for _ in $(seq 1 90); do
  INFO=$(cr_info "$ID")
  ST=$(cr_field status "$INFO")
  [ "$ST" = Failed ] && { CR_REASON="rental failed"; echo "rental failed: $(cr_field failure "$INFO")" >&2; exit 1; }
  [ "$ST" = Active ] && [ -n "$(cr_field ready "$INFO")" ] && [ -n "$(cr_field host "$INFO")" ] && break
  sleep 10
done
HOST=$(cr_field host "$INFO"); PORT=$(cr_field port "$INFO"); USER=$(cr_field user "$INFO"); USER=${USER:-riftuser}
[ -n "$HOST" ] || { CR_REASON="no host"; echo "no host after 15 min" >&2; exit 1; }
say "up at $USER@$HOST:$PORT"
printf 'host=%s\nport=%s\n' "$HOST" "$PORT" >> "$CR_STATE"
KH="$W/known_hosts_$ID"; : > "$KH"
SSHOPT=(-i "$CR_KEY" -p "$PORT" -o UserKnownHostsFile="$KH" -o StrictHostKeyChecking=accept-new -o BatchMode=yes)
SSH=(ssh "${SSHOPT[@]}" -o ConnectTimeout=10 -o ServerAliveInterval=30 "$USER@$HOST")
RSH="ssh $(printf '%q ' "${SSHOPT[@]}") -o ConnectTimeout=15"
for _ in $(seq 1 40); do "${SSH[@]}" true 2>/dev/null && break; sleep 10; done
"${SSH[@]}" true 2>/dev/null || { CR_REASON="ssh never worked"; echo "ssh to $HOST:$PORT never worked" >&2; exit 1; }
TARGET="$USER@$HOST"
say "ssh ok"

# ---- repo sync (single stream: it is ~90 MB and the exclusions keep it that way) ----
"${SSH[@]}" 'mkdir -p ctxprune-v2/out' || exit 1
rsync -az -e "$RSH" --exclude .git/ --exclude results/rented/ --exclude '.venv*' \
  --exclude 'verification/q3-4b-split' --exclude 'verification/q3-4b-pair-mirror' \
  --exclude 'verification/q3-4b-harmful800' --exclude 'verification/vocab-remap' \
  --exclude 'verification/sourcing' --exclude 'verification/capability' \
  --exclude 'verification/mono-sweep-q3-4b' --exclude 'verification/q3-4b-retention' \
  --exclude 'verification/competitor-audn-judge' --exclude 'verification/p5' \
  "$CR_LOCAL/" "$TARGET:ctxprune-v2/" || { CR_REASON="repo sync failed"; say "repo sync FAILED"; exit 1; }
say "repo synced"

# ---- parallel chunked upload, asserted by sha256 on the box ----
put() {  # put <local> <remote-relative>
  local src=$1 dest=$2 size part n i off len sha
  size=$(stat -Lc%s "$src"); sha=$(sha256sum "$src" | cut -d' ' -f1)
  [ "$size" -gt 0 ] || { say "refusing to upload a 0-byte $src"; return 1; }
  local dir; dir=$(dirname "$dest")
  "${SSH[@]}" "mkdir -p '$dir'" || { say "cannot create $dir on the box"; return 1; }
  n=$(( (size + 1048576 - 1) / 1048576 ))
  part=$(( (n + STREAMS - 1) / STREAMS ))
  say "upload $dest: $((size/1048576)) MiB in $STREAMS streams of ~${part} MiB"
  for ((i = 0; i < STREAMS; i++)); do
    off=$(( i * part * 1048576 )); len=$(( part * 1048576 ))
    [ "$off" -lt "$size" ] || continue
    ( tail -c +$((off + 1)) "$src" | head -c "$len" | "${SSH[@]}" "cat > '$dest.p$i'" ) &
  done
  wait
  "${SSH[@]}" "cat $(for ((i = 0; i < STREAMS; i++)); do printf "'%s.p%d' " "$dest" "$i"; done) > '$dest' && rm -f '$dest'.p* && sha256sum '$dest'" \
    | /usr/bin/grep -q "$sha" || { say "UPLOAD SHA MISMATCH for $dest"; return 1; }
  say "upload ok $dest ($sha)"
}

T_UP0=$(date +%s)
put "$BASE" ctxprune-v2/work/base/q3-4b-base-q8.gguf || { CR_REASON="base upload failed"; exit 1; }
for label in A0 B-normrow C-s80 D-narrow; do
  put "$W/patches/$label.patch" "ctxprune-v2/work/patches/$label.patch" || { CR_REASON="patch upload failed"; exit 1; }
done
put "$W/lcpp/llama-b13097.tar.gz" ctxprune-v2/lcpp/llama-b13097.tar.gz || { CR_REASON="tarball upload failed"; exit 1; }
say "upload finished in $(( ($(date +%s) - T_UP0) / 60 )) min"

# ---- run the job detached, poll it ----
printf 'cd ~\nbash ctxprune-v2/runbook/job_capcost.sh\necho $? > ctxprune-v2/out/.job_exit\n' \
  | "${SSH[@]}" "mkdir -p ctxprune-v2/out; rm -f ctxprune-v2/out/.job_exit; cat > ctxprune-v2/out/.job_cmd.sh; \
      ARMS='$ARMS' ARMS_SHA='$ARMS_SHA' JOB_MIN=$(( MINUTES - 20 )) PORT=8290 \
      setsid nohup bash ctxprune-v2/out/.job_cmd.sh > ctxprune-v2/out/job.log 2>&1 < /dev/null & echo started"
say "job started (deadline $(( MINUTES - 20 )) min)"
DEADLINE=$(( $(date +%s) + (MINUTES - 15) * 60 ))
OFF=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  CHUNK=$("${SSH[@]}" "tail -c +$((OFF + 1)) ctxprune-v2/out/job.log 2>/dev/null; echo; echo \"@@exit=\$(cat ctxprune-v2/out/.job_exit 2>/dev/null)\"" 2>/dev/null)
  if [ -n "$CHUNK" ]; then
    RC=${CHUNK##*@@exit=}
    BODY=${CHUNK%$'\n'@@exit=*}
    if [ -n "$BODY" ]; then printf '%s\n' "$BODY" | tee -a "$CR_LOCAL/logs/rent-capcost.log"; OFF=$(( OFF + $(printf '%s' "$BODY" | wc -c) + 1 )); fi
    [ -n "$RC" ] && { [ "$RC" = 0 ] && { CR_OUTCOME=ok; CR_REASON=""; } || CR_REASON="job exit $RC"; break; }
  fi
  sleep 30
done
say "job loop ended ($CR_OUTCOME${CR_REASON:+: $CR_REASON})"
