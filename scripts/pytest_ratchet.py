#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pytest as a RATCHET: the suite must not get worse, and it may not shrink.

Why a ratchet and not "all tests must pass". The suite is 2,700+ tests and a few dozen
fail for reasons this project owns but has not paid down. A gate whose green state is
unreachable is a gate everyone learns to ignore, and a gate that is simply absent -- which
is what pytest was until this row existed -- lets 85 failing tests sit beside "14/15 green"
and nobody notices. So the row records the counts it is allowed to have and fails when a
count gets worse. It goes green by the tree improving, and red by the tree getting worse;
it cannot go green by anyone forgetting.

**It must run from a path with no space in it.** A worktree under a directory with a space
in the name corrupts some judge and evaluation readings (integrity measured this), and
those failures would be reported as test failures. So this script exports the committed
tree with ``git archive`` into a fresh ``tempfile.mkdtemp()`` (``/tmp/jw-pytest-*``, no
space) and runs the suite there. The tree it measures is the commit's, not the working
tree's, which also means an untracked file cannot make a test pass.

Two counters are ratcheted, and both have to hold:

``failed + errors``  must not exceed the baseline, and
``collected``        must not fall below it -- otherwise deleting the failing tests is a
                     green run.

The baseline lives in ``scripts/pytest-baseline.json`` and names the commit it was taken
at. Re-taking it is a deliberate commit that says which failures were fixed; a ratchet is
only worth the discipline of never widening it silently.

Usage:
    python3 scripts/pytest_ratchet.py                 # gate mode: compare to the baseline
    python3 scripts/pytest_ratchet.py --write         # re-record from this run (deliberate)
    python3 scripts/pytest_ratchet.py --keep          # leave the temp tree for inspection
    python3 scripts/pytest_ratchet.py --baseline PATH # compare against another file

Exit codes: 0 at or under the baseline, 1 a counter got worse (or the suite shrank),
2 the run could not be measured at all (pytest crashed, timed out, or did not collect).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'scripts' / 'pytest-baseline.json'
SUMMARY = re.compile(r'^=*\s*(?:(\d+) failed)?[,\s]*(?:(\d+) errors?)?[,\s]*'
                     r'(?:(\d+) passed)?[,\s]*(?:(\d+) skipped)?[,\s]*(?:(\d+) deselected)?'
                     r'.*in ([\d.]+)s', re.M)
# pytest 9 prints e.g. "85 failed, 2776 passed, 12 skipped, 8 errors in 302.11s"; short
# runs print "3 passed in 0.11s". Both are matched by the summary regex above.
COUNTS = re.compile(r'(\d+) (passed|failed|error|errors|skipped|deselected|xfailed|xpassed)')


def export_tree(destination: Path) -> None:
    """Write the COMMITTED tree to a no-space path: an untracked file is not evidence."""
    archive = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', 'HEAD'],
                             capture_output=True, check=False)
    if archive.returncode != 0:
        raise RuntimeError(f'git archive failed: {archive.stderr.decode()[:400]}')
    untar = subprocess.run(['tar', '-x', '-C', str(destination)], input=archive.stdout,
                           capture_output=True, check=False)
    if untar.returncode != 0:
        raise RuntimeError(f'untar failed: {untar.stderr.decode()[:400]}')


def measure(interpreter: str, tree: Path, timeout: int) -> dict:
    """Run the suite in ``tree`` and return the counters pytest printed, or raise."""
    environment = dict(os.environ)
    # The copy first, so `import jdewitt` is the commit under test and not an installed
    # wheel; whatever overlay the caller supplied stays behind it (a pure-python gguf).
    environment['PYTHONPATH'] = os.pathsep.join(
        [str(tree)] + [part for part in os.environ.get('PYTHONPATH', '').split(os.pathsep) if part])
    done = subprocess.run([interpreter, '-m', 'pytest', '-q', '-p', 'no:cacheprovider'],
                          cwd=str(tree), capture_output=True, text=True, env=environment,
                          stdin=subprocess.DEVNULL, timeout=timeout)
    output = (done.stdout or '') + (done.stderr or '')
    counts = {}
    for number, name in COUNTS.findall(output):
        name = 'errors' if name == 'error' else name
        # The last mention wins: the summary line is printed after the progress dots, and
        # a per-file failure list can mention the same word earlier.
        counts[name] = int(number)
    tail = [line for line in output.splitlines()
            if line.strip().startswith('=') and ' in ' in line]
    if not counts or not (tail or counts.get('passed') or counts.get('failed')):
        raise RuntimeError(f'no pytest summary in the output; tail follows\n'
                           f'{output[-800:]}')
    counts['returncode'] = done.returncode
    counts['summary'] = tail[-1].strip() if tail else ''
    return counts


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--write', action='store_true',
                    help='re-record the baseline from this run (a deliberate commit)')
    ap.add_argument('--keep', action='store_true', help='leave the temp tree in place')
    ap.add_argument('--baseline', default=str(BASELINE))
    ap.add_argument('--interpreter', default=sys.executable)
    ap.add_argument('--timeout', type=int, default=1800)
    args = ap.parse_args(argv)

    if ' ' in tempfile.gettempdir():
        print(f'refusing: {tempfile.gettempdir()} contains a space, and a path with a space '
              f'corrupts some judge readings; set TMPDIR to a no-space path', file=sys.stderr)
        return 2

    workdir = Path(tempfile.mkdtemp(prefix='jw-pytest-'))
    try:
        export_tree(workdir)
        if ' ' in str(workdir):
            print(f'refusing: {workdir} contains a space', file=sys.stderr)
            return 2
        counts = measure(args.interpreter, workdir, args.timeout)
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        print(f'could not measure the suite: {error}', file=sys.stderr)
        return 2
    finally:
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
        else:
            print(f'tree kept at {workdir}')

    failed, errors = counts.get('failed', 0), counts.get('errors', 0)
    passed, collected = counts.get('passed', 0), sum(
        counts.get(name, 0) for name in ('passed', 'failed', 'errors', 'skipped'))
    red = failed + errors
    measured = {'commit': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'],
                                         capture_output=True, text=True).stdout.strip(),
                'failed': failed, 'errors': errors, 'passed': passed,
                'collected': collected, 'summary': counts['summary']}

    if args.write:
        BASELINE.write_text(json.dumps({
            'why': ('the pytest ratchet: failed+errors may not exceed this, and collected may '
                    'not fall below it. Re-recording is a deliberate commit that says which '
                    'failures were fixed. Measured from a git-archive copy under a no-space '
                    'path, because a space in the worktree path corrupts some judge readings.'),
            'commit': measured['commit'], 'failed': failed, 'errors': errors,
            'passed': passed, 'collected': collected,
        }, indent=1) + '\n', encoding='utf-8')
        print(f'wrote {BASELINE.name}: {red} failing, {passed} passed, {collected} collected '
              f'at {measured["commit"]}')
        return 0

    base = load(Path(args.baseline))
    allowed_red = base['failed'] + base['errors']
    allowed_collected = base['collected']
    print(f'pytest at {measured["commit"]}: {failed} failed, {errors} errors, {passed} passed, '
          f'{collected} collected')
    print(f'baseline ({base["commit"]}): {base["failed"]} failed, {base["errors"]} errors, '
          f'{base["passed"]} passed, {base['collected']} collected')
    code, message = compare(measured, base)
    print(message, file=sys.stderr if code else sys.stdout)
    return code


def compare(measured: dict, base: dict) -> tuple[int, str]:
    """(exit code, message) for one measurement against one baseline.

    Split out from the run so the two directions can be attacked without waiting four
    minutes for pytest: a ratchet that only fails when a human looks at the output is not
    a ratchet. ``failed + errors`` may not grow, ``collected`` may not shrink.
    """
    red = measured['failed'] + measured['errors']
    allowed = base['failed'] + base['errors']
    if red > allowed:
        return 1, (f'REGRESSION: {red} failing exceeds the ratchet of {allowed} by '
                   f'{red - allowed}. A failure count that grows is the thing this gate '
                   f'exists to stop; fix the tests, or re-record deliberately with --write '
                   f'and say which ones you left.')
    if measured['collected'] < base['collected']:
        return 1, (f'REGRESSION: only {measured["collected"]} tests were collected against a '
                   f'baseline of {base["collected"]}. Deleting or skipping the failing tests '
                   f'is not a fix.')
    if red < allowed:
        return 0, (f'improved by {allowed - red}: re-record with --write to lock the better '
                   f'number in')
    return 0, f'ok: {red} failing is at or under the ratchet of {allowed}'


if __name__ == '__main__':
    raise SystemExit(main())
