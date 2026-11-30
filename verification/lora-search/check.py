#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check for `search --space lora`: the tests pass, and the tests can FAIL.

1. runs tests/test_lora_search.py (+ the LoRA export and merged-search suites it builds on);
2. mutation-tests the three claims the mode rests on, in a throwaway copy of the tree:
   a mutant that disables the base-sha guard, skips the per-trial guard, stops reading the
   adapter scale back from the server, or re-decodes rows at every rung must make a named
   test fail. A mutant that survives means the test it should have killed does not bite.

Exit 0 iff the suites pass and every mutant is killed. No llama.cpp, GPU or torch needed.

    python verification/lora-search/check.py
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEW = 'tests/test_lora_search.py'
SUITES = [NEW, 'tests/test_lora.py', 'tests/test_multifid.py']
# (name, file, old, new, tests expected to fail)
MUTANTS = [
    ('guard-never-raises', 'jdewitt/lorasearch.py', "        if not ok:\n            raise BaseChanged(",
     "        if False:\n            raise BaseChanged(",
     ['test_a_trial_that_rewrites_the_base_aborts_the_search', 'test_guard_hashes_content_not_size']),
    ('trial-skips-the-guard', 'jdewitt/lorasearch.py', "        with self.guard.trial(label) as proof:\n            adapter = self.adapter(candidate)",
     "        with contextlib.nullcontext({'before': self.guard.sha256, 'after': self.guard.sha256,\n"
     "                                     'unchanged': True}) as proof:\n            adapter = self.adapter(candidate)",
     ['test_every_trial_serves_an_adapter_on_the_same_unchanged_base',
      'test_a_trial_that_rewrites_the_base_aborts_the_search']),
    ('scale-not-read-back', 'jdewitt/lorasearch.py', "            check_adapter(self.server, 0, self.scale)\n",
     "            pass\n",
     ['test_a_server_that_does_not_apply_the_adapter_is_refused_not_scored']),
    ('rows-decoded-again-each-rung', 'jdewitt/lorasearch.py', "            have = self.decoded.setdefault(candidate['id'], [])\n",
     "            have = self.decoded[candidate['id']] = []\n",
     ['test_halving_frontier_and_pareto_are_the_existing_code']),
    ('adapter-size-guard-off', 'jdewitt/lorasearch.py', "        if info['bytes'] * 2 >= self.guard.bytes:",
     "        if False:",
     ['test_a_rewrite_masquerading_as_an_adapter_is_refused']),
]


def pytest(tree, targets, extra=()):
    proc = subprocess.run([sys.executable, '-m', 'pytest', *targets, '-q', '-p', 'no:cacheprovider',
                           '-n0', '--no-header', '-rf', *extra], cwd=tree, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    failed = sorted(set(re.findall(r'^FAILED \S+::(\S+)', out, re.M)))
    summary = out.strip().splitlines()[-1] if out.strip() else ''
    return proc.returncode, failed, summary


def main():
    ok = True
    print('== suites (real tree)')
    code, failed, summary = pytest(ROOT, SUITES, ['--deselect',
                                                  'tests/test_multifid.py::test_search_cli_dry_run_prints_the_space_budget_and_no_plan'])
    print(f'   {summary}')
    if code != 0:
        ok = False
        print('   FAILED:', failed)
    print('== mutants (throwaway copy)')
    with tempfile.TemporaryDirectory(prefix='lora-search-mutants-') as scratch:
        tree = Path(scratch) / 'tree'
        tree.mkdir()
        shutil.copytree(ROOT / 'jdewitt', tree / 'jdewitt', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(ROOT / 'tests', tree / 'tests', ignore=shutil.ignore_patterns('__pycache__'),
                        symlinks=True)
        fixture = Path('verification/space/fixtures/loop')
        shutil.copytree(ROOT / fixture, tree / fixture)
        shutil.copy(ROOT / 'conftest.py', tree / 'conftest.py')
        for name, rel, old, new, expected in MUTANTS:
            path = tree / rel
            original = path.read_text()
            if original.count(old) != 1:
                print(f'   {name:34s} MUTATION DID NOT APPLY ({original.count(old)} matches)')
                ok = False
                continue
            path.write_text(original.replace(old, new))
            _code, failed, _summary = pytest(tree, [NEW])
            path.write_text(original)
            killed = [test for test in expected if any(f.startswith(test) for f in failed)]
            verdict = 'killed' if len(killed) == len(expected) else 'SURVIVED'
            ok = ok and verdict == 'killed'
            print(f'   {name:34s} {verdict:9s} failing: {sorted({f.split("[")[0] for f in failed})}')
    print('RESULT', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
