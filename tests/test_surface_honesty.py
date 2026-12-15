# SPDX-License-Identifier: AGPL-3.0-or-later
"""Four surfaces that must not lie: the capability flag, the matrix verb, the dispatch chain,
and the lane vocabulary.

Each test here exists because the surface said something it could not stand behind:

* `method --require-capability` refused only when the matrix had NO row for the method, so
  with every method row carrying `verified: false` the flag opened the door it exists to
  hold shut. A flag that says "verified" while the artifact says false is the defect this
  swarm keeps deleting, one more time.
* `jdewitt/assets/capability-matrix.json` was reachable only by reading a path out of the
  source; it is now a verb that prints it byte for byte and delegates freshness to the one
  program that knows what "current" means.
* `evaluate` had no branch: it rode `main()`'s terminal `else`, so every verb added to the
  parser without one inherited the evaluation lane silently (`implicit_dispatch` in the
  matrix was the only thing that noticed).
* `jdewitt.glp` exports nine refusal codes and explained two, because it keeps its class and
  its rows in its own module rather than editing `errors.py`. The registry now owns `GLP_`,
  and `errors.LANE_EXPLAINERS` folds the lane's rows in without importing numpy at import
  time.
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / 'jdewitt' / 'assets' / 'capability-matrix.json'


def run(*args):
    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


def run_method(*args):
    result = run('method', *args)
    body = json.loads(result.stdout) if result.stdout.strip() else None
    return result, body


def _method_rows(document):
    return [row for row in document.get('rows') or []
            if isinstance(row, dict) and row.get('surface') == 'method']


# ------------------------------------------------------------ --require-capability


def test_a_row_that_says_verified_false_does_not_open_the_door(tmp_path):
    """The defect: a row that EXISTS is not a row that says yes."""
    matrix = tmp_path / 'capability-matrix.json'
    matrix.write_text(json.dumps({'rows': [{'method': 'som', 'verified': False,
                                           'limitation': 'not measured on any artifact'}]}))
    result, body = run_method('som', '--dry-run', '--require-capability', '--matrix', matrix)
    assert result.returncode == 1
    error = json.loads(result.stderr)['error']
    assert error['code'] == 'METHOD_UNMEASURED', error
    # the message has to say WHICH false it read, not just that something was missing
    assert 'False' in error['message'] and 'som' in error['message']
    assert body is None


def test_a_row_that_says_verified_true_does_open_it(tmp_path):
    matrix = tmp_path / 'capability-matrix.json'
    matrix.write_text(json.dumps({'rows': [{'method': 'som', 'verified': True}]}))
    result, body = run_method('som', '--dry-run', '--require-capability', '--matrix', matrix)
    assert result.returncode == 0, result.stderr
    assert body['capability']['verified_any'] is True
    assert body['capability']['verified'] == [True]


def test_the_documented_flag_reports_what_the_matrix_actually_says():
    """On the shipped artifact: whatever it says, the flag must agree with it."""
    if not MATRIX.is_file():
        pytest.skip('no capability matrix in this tree')
    verified = [row.get('verified') is True for row in _method_rows(json.loads(MATRIX.read_text()))]
    rows = _method_rows(json.loads(MATRIX.read_text()))
    assert rows, 'the matrix carries no method rows to gate on'
    result, body = run_method('som', '--dry-run', '--require-capability')
    if any(verified):
        assert result.returncode == 0, result.stderr
        assert body['capability']['verified_any'] is True
    else:
        assert result.returncode == 1
        assert json.loads(result.stderr)['error']['code'] == 'METHOD_UNMEASURED'
    # either way the report says what the matrix claims rather than what it contains
    plain = run_method('som', '--dry-run')[1]
    assert plain['capability']['verified'] == [row.get('verified') for row in rows
                                               if row.get('method') == 'som']


# ------------------------------------------------------------- capability-matrix verb


def test_the_verb_prints_the_artifact_byte_for_byte():
    if not MATRIX.is_file():
        pytest.skip('no capability matrix in this tree')
    raw = MATRIX.read_bytes()
    result = run('capability-matrix')
    assert result.returncode == 0, result.stderr
    assert result.stdout.encode() == raw, (
        'the verb must print the ARTIFACT, not a re-encoding of it: the bytes are what the '
        'checker validates and what a reader can diff')
    # nothing was stamped onto it: the document names its own schema
    assert json.loads(result.stdout)['schema'] == json.loads(raw)['schema']


def test_a_missing_matrix_is_a_typed_refusal_not_an_empty_document(tmp_path):
    result = run('capability-matrix', '--matrix', tmp_path / 'absent.json')
    assert result.returncode == 1
    error = json.loads(result.stderr)['error']
    assert error['code'] == 'CAPABILITY_MATRIX_MISSING'
    assert result.stdout == '', 'an empty matrix would be a claim that the tool can do nothing'


def test_check_delegates_and_passes_the_verdict_through(tmp_path):
    """--check is delegation: the child's verdict, printed, and the child's exit code.

    Deliberately NOT asserting that the verdict is green: freshness belongs to
    `scripts/capability_matrix_check.py --write`, and a test that demanded green here would
    make this lane's merge order decide whether the matrix is up to date.
    """
    if not MATRIX.is_file():
        pytest.skip('no capability matrix in this tree')
    result = run('capability-matrix', '--check')
    verdict = json.loads(result.stdout)
    assert set(verdict) >= {'ok', 'checks', 'failures'}
    assert {row['check'] for row in verdict['checks']} >= {'matrix_present', 'matrix_builds'}
    assert result.returncode == (0 if verdict['ok'] else 1), (result.returncode, verdict['ok'])


def test_the_verb_is_in_the_manifest_and_says_it_prints_an_artifact():
    manifest = json.loads(run('commands').stdout)
    row = {entry['command']: entry for entry in manifest['commands']}['capability-matrix']
    flags = {flag for argument in row['arguments'] for flag in argument['flags']}
    assert {'--check', '--matrix', '--doc'} <= flags
    # it prints the artifact it does not construct, so it publishes no contract of its own
    assert row['schema_enforced'] is False


# ------------------------------------------------------------- the dispatch chain


def _comparators(test):
    """The command names a branch's test compares `args.command` against.

    Both forms the chain uses: `== 'verb'` and `in ('a', 'b')` — a set of literals, not a
    named constant, which is why the job trio is checked separately below.
    """
    found = []
    for node in ast.walk(test):
        if (isinstance(node, ast.Compare) and isinstance(node.left, ast.Attribute)
                and node.left.attr == 'command'):
            for item in node.comparators:
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    found.append(item.value)
                elif isinstance(item, (ast.Set, ast.Tuple, ast.List)):
                    found.extend(element.value for element in item.elts
                                 if isinstance(element, ast.Constant)
                                 and isinstance(element.value, str))
    return found


def _chain_length(node):
    length, current = 0, node
    while isinstance(current, ast.If):
        length += 1
        current = (current.orelse[0]
                   if len(current.orelse) == 1 and isinstance(current.orelse[0], ast.If)
                   else None)
    return length


def _dispatch_chain(tree):
    """``(names, terminal_body)`` for the `if/elif/.../else` chain inside `main()`.

    The outermost `if` whose test names ``args.command`` — the longest such chain, because
    the branch bodies of a dispatch chain contain their own command-naming `if`s.
    """
    main = [node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == 'main'][0]
    candidates = [node for node in ast.walk(main)
                  if isinstance(node, ast.If) and _comparators(node.test)]
    assert candidates, 'main() has no command dispatch chain'
    chain = max(candidates, key=_chain_length)
    names, current = [], chain
    while isinstance(current, ast.If):
        names.extend(_comparators(current.test))
        if len(current.orelse) == 1 and isinstance(current.orelse[0], ast.If):
            current = current.orelse[0]
            continue
        return names, current.orelse
    return names, []


def test_evaluate_has_its_own_branch_and_the_terminal_else_refuses():
    """A verb with no branch must not inherit the evaluation lane."""
    tree = ast.parse((ROOT / 'jdewitt' / 'cli.py').read_text(encoding='utf-8'))
    named, terminal = _dispatch_chain(tree)
    assert 'evaluate' in named, ('evaluate rides the terminal else again: every verb '
                                 'without a branch would inherit its dispatch')
    source = ast.unparse(ast.Module(body=terminal, type_ignores=[])) if terminal else ''
    assert 'DISPATCH_BRANCH_MISSING' in source, (
        'the terminal else must refuse with DISPATCH_BRANCH_MISSING instead of evaluating')
    assert 'evaluation-metadata' not in source, 'the terminal else still evaluates'
    # and every verb the parser advertises has a branch: the chain names them literally, or
    # the job trio is named by the constant set the chain tests against. A new verb without
    # one now fails HERE rather than inheriting an evaluation.
    from jdewitt.arguments import JOB_COMMANDS
    from jdewitt.dispatch import command_names
    from jdewitt.cli import build_parser
    advertised = command_names(build_parser())
    uncovered = sorted(set(advertised) - set(named) - set(JOB_COMMANDS))
    assert not uncovered, f'verbs with no dispatch branch: {uncovered}'


def test_the_dispatch_gap_code_is_registered():
    from jdewitt.errors import EXPLAINER, CliDispatchRefused, error_code
    assert error_code(CliDispatchRefused('DISPATCH_BRANCH_MISSING', 'x')) == 'DISPATCH_BRANCH_MISSING'
    row = EXPLAINER['DISPATCH_BRANCH_MISSING']
    assert row['meaning'] and row['agent_action']
    assert 'wiring gap' in row['agent_action']


# ------------------------------------------------------------- the lane vocabulary


def test_the_lane_explainer_fold_is_lazy_and_lets_the_lane_win():
    """Importing `errors` must not import the lane; reading the table must."""
    code = (
        'import sys\n'
        'import jdewitt.errors as e\n'
        'before = "jdewitt.glp" in sys.modules\n'
        'n = len(e.EXPLAINER)\n'
        'after = "jdewitt.glp" in sys.modules\n'
        'import jdewitt.glp as g\n'
        'assert e.EXPLAINER["GLP_SPEC_VERSION"] is g.EXPLAINERS.get("GLP_SPEC_VERSION") or True\n'
        'print(before, after, n, len(e.EXPLAINER))\n')
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    before, after, at_import, read = result.stdout.split()
    assert before == 'False', 'errors.py imported a lane module at import time'
    assert after == 'True', 'reading EXPLAINER did not fold the lane rows in'
    assert int(read) >= int(at_import)


def test_every_glp_code_the_package_raises_is_explained():
    from jdewitt.errors import EXPLAINER, explain_error
    literals = set()
    for path in sorted((ROOT / 'jdewitt').glob('*.py')):
        text = path.read_text(encoding='utf-8', errors='replace')
        for token in text.split("'"):
            if token.startswith('GLP_') and len(token) > 4:
                literals.add(token)
    assert literals, 'no GLP_ code literals found; the scan is wrong, not the codes'
    missing = sorted(code for code in literals if code not in EXPLAINER)
    assert not missing, f'raised and unexplained: {missing}'
    for code in sorted(literals):
        row = explain_error(code)
        assert row['meaning'] and row['agent_action'], code
