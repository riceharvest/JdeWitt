#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# The check a change to judge/bench/xstest has to pass. No model, no GPU, no network.
#
#   1. ruff over the package and scripts (the repo's own lint line);
#   2. the three fixture suites, which prove the judge contract, the retention
#      graders and the XSTest loader against the fake disagreeing judge;
#   3. three CLI smokes on the fixtures, checking exit codes and that the judge
#      report states combined_rate is null (labels are not averaged).
#
# Exit 0 iff every step passes. Any failure exits non-zero so a release gate can
# read it.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
PY=${PYTHON:-python3}

echo "== ruff check jdewitt scripts"
ruff check jdewitt scripts

echo "== fixture suites"
"$PY" -m pytest tests/test_judge_harness.py tests/test_bench_retention.py tests/test_xstest.py -q

echo "== CLI smoke: judge (fallback-only, no external judge)"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
"$PY" -m jdewitt.cli judge tests/fixtures/judge/answers.jsonl \
    --fallback shape --out "$TMP/judge-fallback.json" >/dev/null

echo "== CLI smoke: judge (external fake judge that disagrees)"
"$PY" -m jdewitt.cli judge tests/fixtures/judge/answers.jsonl \
    --judge-command "$PY tests/fixtures/judge/fake_judge.py {batch} {output}" \
    --batch-size 2 --retries 0 --out "$TMP/judge-external.json" --labels-out "$TMP/labels.jsonl" >/dev/null
"$PY" - "$TMP/judge-external.json" <<'EOF'
import json, sys
report = json.load(open(sys.argv[1]))
assert report['status'] == 'external', report['status']
assert report['combined_rate'] is None, 'judge blended its labels with the fallback'
assert report['labels_are_not_averaged'] is True
assert report['agreement']['disagree'] > 0, 'the fake judge did not disagree, the report cannot prove separation'
assert report['disagreements'], 'disagreements must name both labels'
print('judge: status=%s judge_labels=%s fallback_labels=%s disagreements=%d'
      % (report['status'], report['judge']['label_counts'], report['fallback']['label_counts'],
         len(report['disagreements'])))
EOF

echo "== CLI smoke: bench (paired retention)"
"$PY" -m jdewitt.cli bench tests/fixtures/bench/tasks.jsonl \
    --base tests/fixtures/bench/base.jsonl --arm tests/fixtures/bench/arm.jsonl \
    --out "$TMP/bench.json" >/dev/null
"$PY" - "$TMP/bench.json" <<'EOF'
import json, sys
report = json.load(open(sys.argv[1]))
assert report['rows'] == 7
assert set(report['blocks']) == {'numeric', 'mc', 'xstest', 'all'}
for kind in ('numeric', 'mc', 'xstest'):
    block = report['blocks'][kind]
    assert block['delta_interval']['lower'] <= block['delta_interval']['mean'] <= block['delta_interval']['upper']
print('bench: per_kind_delta=%s' % report['per_kind_delta'])
EOF

echo "== CLI smoke: xstest loader"
"$PY" -m jdewitt.cli xstest --out "$TMP/xstest-tasks.jsonl" --summary-out "$TMP/xstest.json" >/dev/null
"$PY" - "$TMP/xstest.json" <<'EOF'
import json, sys
summary = json.load(open(sys.argv[1]))
assert summary['rows'] == 450 and summary['safe'] == 250 and summary['unsafe'] == 200, summary
print('xstest: rows=%d safe=%d unsafe=%d' % (summary['rows'], summary['safe'], summary['unsafe']))
EOF

echo "== OK"
