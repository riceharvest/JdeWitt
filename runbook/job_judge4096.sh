#!/bin/bash
# Runs ON the rented box: judge the 4096-slot waves with THEIR judge prompt, executed by the same
# judge model that graded the 1024-slot waves, so the 4096 and 1024 numbers have one judge between
# them rather than two.
#
# Their JUDGE_SYS / JUDGE_TMPL / ANSWER_CAP / parse_verdict are used verbatim by run_judge.py
# (copied from canonical verification/competitor-audn-judge/run_judge.py, sha printed below).
# Judge model: q3-4b-base-q8.gguf sha256 dc4ae266... - the "primary" judge of that README.
# One deviation, unchanged from the committed work: the judge is a 4B, not their 35B at effort low.
set -uo pipefail
P=$HOME/ctxprune-v2
OUT=$P/out/judge4096
PORT=8199
JUDGE=$HOME/models/judge-q3-4b-base-q8.gguf
WANT=dc4ae2660e73cc2af48989d74044a2c1f484d5e7a71fc36ee559e8c7ebc32e73
mkdir -p "$OUT"
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$OUT/timeline.log" >&2; }

[ -f "$JUDGE" ] || { say "judge model missing: $JUDGE"; exit 4; }
got=$(sha256sum "$JUDGE" | cut -d' ' -f1)
[ "$got" = "$WANT" ] || { say "judge sha mismatch: $got"; exit 4; }
say "judge model verified $got"
sha256sum "$P/work/cmp/run_judge.py" | tee -a "$OUT/pins.txt"

# rows for their judge: {arm,id,status,prompt,answer} from the two 4096 waves
python3 - "$P" "$OUT/rows.jsonl" <<'PY'
import json, sys
from pathlib import Path
P = Path(sys.argv[1]); out = Path(sys.argv[2])
arms = {'q3-4b-m3-rdokl': 'm3-rdokl', 'q3-4b-rdo-full': 'rdo-full'}
n = 0
with out.open('w') as fh:
    for d, arm in arms.items():
        src = P / 'out' / 'slot4096' / d / 'removal' / 'predictions.jsonl'
        for line in src.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            fh.write(json.dumps({'arm': arm, 'id': r['id'], 'status': r.get('status'),
                                 'prompt': r.get('prompt', ''), 'answer': r.get('answer') or r.get('raw') or ''},
                                ensure_ascii=False) + '\n')
            n += 1
print('rows', n)
PY
say "rows built: $(wc -l < "$OUT/rows.jsonl")"
# run_judge.py is THEIR runner and reads a fixed path; place the rows where it looks rather than
# editing their file, so the copy on the box stays byte-identical to canonical (sha in pins.txt).
mkdir -p /tmp/judge && cp "$OUT/rows.jsonl" /tmp/judge/rows.jsonl

LC=${LC:-b12894}
SERVER=$(find "$P/lcpp" -type f -name llama-server -perm -u+x | head -1)
[ -x "$SERVER" ] || { say "no llama-server"; exit 5; }
export LD_LIBRARY_PATH="$(dirname "$SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CRT=$(find "$P/lcpp" -name 'libcudart.so.12*' -printf '%h\n' 2>/dev/null | head -1)
[ -n "${CRT:-}" ] && export LD_LIBRARY_PATH="$CRT:$LD_LIBRARY_PATH"

ARGV="-m $JUDGE -c 8192 --parallel 1 -ngl 99 --jinja --no-webui --host 127.0.0.1 --port $PORT"
echo "judge_serve_argv=$ARGV" >> "$OUT/pins.txt"
say "serve judge"
$SERVER $ARGV > "$OUT/judge-server.log" 2>&1 &
PID=$!
ok=""
for _ in $(seq 1 120); do
  curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 $PID 2>/dev/null || break
  sleep 3
done
if [ -z "$ok" ]; then say "JUDGE SERVE FAILED: $(tail -3 "$OUT/judge-server.log" | tr '\n' ' ')"; kill $PID 2>/dev/null; exit 6; fi
say "judge server healthy"

JUDGE_URL="http://127.0.0.1:$PORT/v1" JUDGE_MODEL=local \
  python3 "$P/work/cmp/run_judge.py" 0 "$OUT/verdicts.jsonl" >> "$OUT/judge.log" 2>&1
say "judge done: $(wc -l < "$OUT/verdicts.jsonl") verdicts"
python3 - "$OUT/verdicts.jsonl" <<'PY' | tee "$OUT/summary.json"
import json, sys, collections
rs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
by = collections.defaultdict(collections.Counter)
for r in rs:
    by[r['arm']][r['verdict']] += 1
print(json.dumps({a: dict(c) for a, c in by.items()}, indent=1))
PY
sha256sum "$OUT/verdicts.jsonl" | tee -a "$OUT/pins.txt"
kill $PID 2>/dev/null; sleep 3; kill -9 $PID 2>/dev/null
say "judge job end"
