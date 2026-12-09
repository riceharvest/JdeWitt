"""Falsifiers for the route scorecard's *evidence* column.

These three tests exist to fail on the build they were written against (``083c37a``), where
the scorecard claimed `evidence: none` for `rdo` while a committed 32-row board sat in the
same tree, and where `verification/moe-heldout/README.md` declared that its own recompute
script exits 0 when it exits 1. Each one is a check of a document against an artifact, not a
test of a helper.
"""
import re
import subprocess
import sys
from pathlib import Path

from scripts import route_scorecard

ROOT = Path(__file__).resolve().parent.parent


def test_a_row_may_not_deny_behavioural_evidence_that_exists():
    """The old document, reconstructed: `rdo` rows silent, board still on disk."""
    document = route_scorecard.build()
    denied = 0
    for row in document['rows']:
        if row['method'] == 'rdo' and row['route']:
            row['evidence'] = 'none'
            row['behavioural'] = []
            row['why_unmeasured'] = 'no behavioural board and no operator reading'
            denied += 1
    assert denied, 'no rdo rows to mutate: the scorecard changed shape'
    assert route_scorecard.check(document, quiet=True) == 1, (
        'the check accepted a document that says no behavioural board exists for rdo while '
        'verification/q3-4b-split/full32-rdo-full09.json is in the tree')


def test_every_declared_checker_exit_is_the_exit_the_script_returns():
    """A document may not claim a reproduction its own script refuses."""
    document = route_scorecard.build()
    declared = {}
    for row in document['rows']:
        for record in row.get('behavioural') or []:
            if record.get('checker'):
                declared[record['checker']] = record.get('checker_exit')
    assert declared, 'no behavioural record carries a recompute script: nothing was measured'
    for script, exit_code in declared.items():
        assert exit_code is not None, f'{script} is declared with no measured exit code'
        done = subprocess.run([sys.executable, str(ROOT / script)], cwd=str(ROOT),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        assert done.returncode == exit_code, (
            f'{script} is declared to exit {exit_code} and exits {done.returncode}')
    # The MoE screen is the one whose numbers do not reproduce at this commit, and the
    # document has to say so rather than declare a clean reproduction.
    moe = [row for row in document['rows'] if row['method'] == 'router-prebias'][0]
    record = moe['behavioural'][0]
    assert record['checker'] == 'verification/moe-heldout/check.py'
    assert record['checker_exit'] == 1, (
        'the MoE screen now reproduces at this commit; update the record to say so, do not '
        'delete the check')
    output = subprocess.run([sys.executable, str(ROOT / record['checker'])], cwd=str(ROOT),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                            text=True)
    assert 'CLASSIFIER_DRIFT' in (output.stdout + output.stderr), (
        'the checker exits 1 without naming the classifier drift, which is the cause')


def test_the_moe_readme_declares_the_exit_code_its_script_returns():
    """`# exit 0` in a reproduce block is a claim; run the block and compare."""
    readme = (ROOT / 'verification/moe-heldout/README.md').read_text(encoding='utf-8')
    match = re.search(r'python verification/moe-heldout/check\.py\s*#\s*exit (\d+)', readme)
    assert match, 'the reproduce block no longer declares an exit code for check.py'
    declared = int(match.group(1))
    done = subprocess.run([sys.executable, 'verification/moe-heldout/check.py'],
                          cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=False)
    assert done.returncode == declared, (
        f'the README declares `# exit {declared}` and the command exits {done.returncode}')
