#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate paired-fixture-exercise.json: the paired report, proved end to end.

This runs the shipped paired report over the committed synthetic answer fixtures and
wraps the result in a loud "this is not a measurement" envelope. It exists so the
7.4 machinery (per-group discordant counts, paired interval, exact McNemar p, per-row
outcomes) has at least one reproducible end-to-end proof in the clone, and so nobody
has to trust a pasted table.

    python3 verification/bench/public-baselines/make-paired-proof.py
"""
import hashlib
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from jdewitt.bench_suite import build_suite, paired_report, load_suite   # noqa: E402
from jdewitt.bench_suite import load_answers                              # noqa: E402

FIXTURES = ROOT / 'tests' / 'fixtures' / 'bench_suite'
PAIRS = {'fixture-perfect': FIXTURES / 'answers_perfect.jsonl',
         'fixture-pivot': FIXTURES / 'answers_pivot.jsonl'}


def main():
    with tempfile.TemporaryDirectory() as scratch:
        build_suite(pathlib.Path(scratch) / 'suite')
        suite = load_suite(pathlib.Path(scratch) / 'suite')
    base_label, arm_label = 'fixture-perfect', 'fixture-pivot'
    base_answers, base_sources = load_answers([PAIRS[base_label]])
    arm_answers, arm_sources = load_answers([PAIRS[arm_label]])
    report = paired_report(suite, base_answers, arm_answers, base_label=base_label,
                           arm_label=arm_label, base_sources=base_sources,
                           arm_sources=arm_sources)
    wrapper = {
        'schema': 'jdewitt-bench-paired-proof-v1',
        'kind': 'fixture-exercise',
        'not_a_model_measurement': True,
        'disclaimer': (
            'This is a HARNESS EXERCISE, not a benchmark result. Both answer sets are the '
            'synthetic fixtures committed under tests/fixtures/bench_suite/ and are authored '
            'by hand to exercise the reads; no model produced them and no two arms are being '
            'compared. It is committed because it is the only end-to-end proof of the paired '
            'report available without a model run, and because every number in it recomputes '
            'from in-clone files.'),
        'suite': ('jdewitt-bench-suite-v1 built from jdewitt/assets/bench; the built directory '
                  'is not committed because rebuilding it is byte-identical '
                  '(jdewitt bench build --out DIR)'),
        'suite_sha256': report['suite']['sha256'],
        'answers': {label: {'path': str(path.relative_to(ROOT)),
                            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                    for label, path in PAIRS.items()},
        'reproduce': ('python3 verification/bench/public-baselines/make-paired-proof.py'),
        'report': report,
    }
    out = pathlib.Path(__file__).resolve().parent / 'paired-fixture-exercise.json'
    out.write_text(json.dumps(wrapper, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'wrote': str(out), 'suite_sha256': report['suite']['sha256'],
                      'overall': report['overall'],
                      'groupings': sorted(report['groupings'])}, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
