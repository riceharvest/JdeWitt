#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Falsify the row publication gate: seven ways a row can drift, each must refuse.

A green check proves nothing on its own — this repository's own rule. So the gate is
shown failing: a required field removed from a copy, a gap declared without a blocker,
a declaration that disagrees with the row, an undeclared new row, a copy that no longer
matches the source it was copied from, a row that does not name the read generation its
counts came from, and a superseded read whose staleness is declared with no recompute
blocker. Every mutation happens on a temporary copy of the committed row directory, so
the repository is not touched.

    python3 verification/bench/leaderboard/falsify-publication.py
"""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
LAUNCH = ['-c', 'import sys; sys.path.insert(0,"."); from jdewitt.bench_suite import main; '
                'raise SystemExit(main())']


def run(rows, *extra):
    done = subprocess.run([sys.executable, *LAUNCH, 'check-rows', '--rows', str(rows), *extra],
                          capture_output=True, text=True, cwd=str(ROOT))
    if done.returncode == 0:
        report = json.loads(done.stdout)
        return {'rc': 0, 'ok': report['ok'], 'rows': report['row_count'],
                'publication_ready': report['publication_ready'],
                'source_drift': len(report['source_drift'])}
    error = json.loads(done.stderr)['error']
    return {'rc': done.returncode, 'code': error['code'], 'message': error['message']}


def rewrite(path, mutate):
    document = json.loads(path.read_text())
    mutate(document)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + '\n')


def null_artifact(row):
    row['artifact']['sha256'] = None


def declare_without_blocker(document):
    for arm in document['arms']:
        if arm.get('arm') == 'base':
            arm['publication']['artifact_sha256'] = {'state': 'missing'}


def declare_a_gap_the_row_does_not_have(document):
    for arm in document['arms']:
        if arm.get('arm') == 'base':
            arm['publication']['artifact_sha256'] = {'state': 'missing',
                                                     'blocker': 'demonstration only'}


def tamper(row):
    row['model']['revision'] = 'tampered'


def drop_read_id(row):
    row['reads'].pop('read_id', None)


def superseded_read_without_a_blocker(document):
    for arm in document['arms']:
        if arm.get('arm') == 'base':
            arm['publication']['read_id'] = {'state': 'stale'}


def main():
    with tempfile.TemporaryDirectory() as scratch:
        work = pathlib.Path(scratch)
        rows = work / 'rows'
        rows.mkdir()
        shutil.copy(HERE / 'coverage.json', work / 'coverage.json')
        shutil.copy(HERE / 'provenance.json', work / 'provenance.json')
        for path in sorted((HERE / 'rows').glob('*.json')):
            shutil.copy(path, rows / path.name)
        coverage = work / 'coverage.json'
        base = rows / 'bench-base.json'
        pristine = {'coverage': coverage.read_text(), 'base': base.read_text(),
                    'ours': (rows / 'bench-ours.json').read_text()}

        def reset():
            coverage.write_text(pristine['coverage'])
            base.write_text(pristine['base'])
            (rows / 'bench-ours.json').write_text(pristine['ours'])
            stray = rows / 'bench-new-arm.json'
            if stray.is_file():
                stray.unlink()

        cases = {}

        reset()
        cases['A_committed_rows_pass'] = {'expect': 0, 'result': run(rows)}

        reset()
        cases['A2_strict_refuses_declared_gaps'] = {'expect': 1, 'result': run(rows, '--strict')}

        reset()
        rewrite(base, null_artifact)
        cases['B_required_field_removed'] = {'expect': 1, 'result': run(rows)}

        reset()
        rewrite(coverage, declare_without_blocker)
        rewrite(base, null_artifact)
        cases['C_gap_declared_without_a_blocker'] = {'expect': 1, 'result': run(rows)}

        reset()
        rewrite(coverage, declare_a_gap_the_row_does_not_have)
        cases['D_declaration_disagrees_with_the_row'] = {'expect': 1, 'result': run(rows)}

        reset()
        shutil.copy(HERE / 'rows' / 'bench-ours.json', rows / 'bench-new-arm.json')
        cases['E_undeclared_row_in_rows'] = {'expect': 1, 'result': run(rows)}

        reset()
        rewrite(rows / 'bench-ours.json', tamper)
        cases['F_copy_no_longer_matches_its_source'] = {'expect': 1, 'result': run(rows)}

        reset()
        rewrite(base, drop_read_id)
        cases['G_row_does_not_name_its_read_generation'] = {'expect': 1, 'result': run(rows)}

        reset()
        rewrite(coverage, superseded_read_without_a_blocker)
        cases['H_superseded_read_without_a_recompute_blocker'] = {'expect': 1,
                                                                  'result': run(rows)}

        reset()

    failed = [name for name, case in cases.items() if case['result']['rc'] != case['expect']]
    report = {'schema': 'jdewitt-bench-publication-falsification-v1',
              'script': pathlib.Path(__file__).name,
              'note': ('every case must reach the exit code it expects; a case that does not '
                       'is the gate failing. The repository is untouched: every mutation '
                       'happens on a temporary copy of verification/bench/leaderboard'),
              'all_cases_hold': not failed,
              'cases': cases}
    out = HERE / 'publication-falsification.json'
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'wrote': str(out.relative_to(ROOT)), 'all_cases_hold': not failed,
                      'exit_codes': {name: case['result']['rc']
                                     for name, case in cases.items()}},
                     indent=2, sort_keys=True))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
