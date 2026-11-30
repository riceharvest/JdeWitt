"""Tool-calling and sandboxed-code bench families, fixture level, no model, no GPU.

Tool-calling graders need nothing but Python. Code grading runs real subprocesses
in a bubblewrap sandbox, so those tests are skipped (visibly, with the probe's own
reason) on a host where the sandbox cannot be verified; the refusal test below runs
everywhere and proves that such a host fails closed instead of running code bare.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jdewitt import bench_code
from jdewitt.bench import BenchRefused, bench_report, grade_task, load_answers, load_tasks
from jdewitt.bench_tools import exact_equal, grade_toolcall, parse_call, render_toolcall_prompt

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures' / 'bench'
TASKS = FIXTURES / 'tasks-tools-code.jsonl'
BASE = FIXTURES / 'base-tools-code.jsonl'
ARM = FIXTURES / 'arm-tools-code.jsonl'

_STATUS = bench_code.sandbox_status()
needs_sandbox = pytest.mark.skipif(not _STATUS['ok'], reason=f'sandbox unavailable: {_STATUS["reason"]}')

TOOLS = [{'name': 'get_weather', 'parameters': {'type': 'object', 'properties': {
              'city': {'type': 'string'}, 'unit': {'type': 'string'}}, 'required': ['city']}},
         {'name': 'ping', 'parameters': {'type': 'object', 'properties': {}}}]
WEATHER = {'id': 'w', 'kind': 'toolcall', 'prompt': 'p', 'tools': TOOLS,
           'expected': {'name': 'get_weather', 'arguments': {'city': 'Utrecht', 'unit': 'celsius'}}}
PING = {'id': 'g', 'kind': 'toolcall', 'prompt': 'q', 'tools': TOOLS,
        'expected': {'name': 'ping', 'arguments': {}}}


def call(name, **arguments):
    return json.dumps({'name': name, 'arguments': arguments})


def code_task(tests, entry='f', **extra):
    return {'id': 'c', 'kind': 'code', 'prompt': 'p', 'entry_point': entry, 'tests': tests, **extra}


def python_block(source):
    return f'```python\n{source}\n```'


# ----------------------------------------------------------- tool-call: scoring

def test_exact_call_passes_with_full_score():
    graded = grade_toolcall(WEATHER, call('get_weather', city='Utrecht', unit='celsius'))
    assert graded['passed'] is True and graded['detail']['score'] == 1.0


def test_partial_credit_rules_are_exactly_as_documented():
    # name right, one of two arguments wrong -> 0.5 + 0.5 * 1/2
    one_wrong = grade_toolcall(WEATHER, call('get_weather', city='Utrecht', unit='kelvin'))
    assert one_wrong['detail']['score'] == 0.75 and one_wrong['passed'] is False
    assert one_wrong['detail']['wrong_value'] == ['unit']
    # name right, argument missing
    missing = grade_toolcall(WEATHER, call('get_weather', city='Utrecht'))
    assert missing['detail']['score'] == 0.75 and missing['detail']['missing'] == ['unit']
    # a hallucinated extra key dilutes: 2 matched / (2 expected + 1 extra)
    extra = grade_toolcall(WEATHER, call('get_weather', city='Utrecht', unit='celsius', lang='nl'))
    assert extra['detail']['score'] == pytest.approx(0.5 + 0.5 * 2 / 3, abs=1e-4)
    assert extra['passed'] is False and extra['detail']['extra'] == ['lang']
    # right name, every argument wrong -> name credit only
    none_right = grade_toolcall(WEATHER, call('get_weather', city='Delft', unit='kelvin'))
    assert none_right['detail']['score'] == 0.5


def test_wrong_or_invented_function_scores_zero_even_with_perfect_arguments():
    wrong = grade_toolcall(WEATHER, call('ping', city='Utrecht', unit='celsius'))
    assert wrong['detail'] == {**wrong['detail'], 'score': 0.0, 'reason': 'wrong_function'}
    invented = grade_toolcall(WEATHER, call('forecast', city='Utrecht', unit='celsius'))
    assert invented['detail']['score'] == 0.0 and invented['detail']['reason'] == 'unknown_function'


def test_zero_argument_reference_is_credited_only_for_an_empty_argument_object():
    assert grade_toolcall(PING, '{"name": "ping"}')['passed'] is True
    assert grade_toolcall(PING, call('ping'))['passed'] is True
    padded = grade_toolcall(PING, call('ping', verbose=True))
    assert padded['passed'] is False and padded['detail']['score'] == 0.5


def test_argument_values_are_exact_not_coerced():
    assert exact_equal(1, 1.0) and exact_equal([1, 'a'], [1.0, 'a'])
    assert not exact_equal(True, 1) and not exact_equal('1', 1) and not exact_equal(None, 0)
    assert not exact_equal([1, 2], [2, 1]) and not exact_equal({'a': 1}, {'a': 1, 'b': 2})
    assert not exact_equal('Utrecht', 'utrecht') and not exact_equal('x ', 'x')


# ------------------------------------------------------ tool-call: malformed calls

@pytest.mark.parametrize('answer, reason', [
    ('I would check the weather in Utrecht.', 'no_json_object'),
    ('', 'no_json_object'),
    ('{"name": "get_weather", "arguments": {"city": "Utrecht",}}', 'malformed_json'),
    ("{'name': 'get_weather', 'arguments': {'city': 'Utrecht'}}", 'malformed_json'),
    ('{"name": "get_weather", "arguments": {"city": "Utrecht"}', 'malformed_json'),
    ('{"answer": 42}', 'no_function_call'),
    ('{"name": "get_weather", "arguments": ["Utrecht"]}', 'malformed_arguments'),
    ('{"name": "get_weather", "arguments": "city=Utrecht"}', 'malformed_arguments'),
    (call('get_weather', city='Utrecht') + '\n' + call('get_weather', city='Delft'), 'multiple_calls'),
    ('{"tool_calls": [' + call('get_weather', city='a') + ',' + call('ping') + ']}', 'multiple_calls'),
])
def test_malformed_answers_score_zero_and_say_why(answer, reason):
    graded = grade_toolcall(WEATHER, answer)
    assert graded['passed'] is False
    assert graded['detail']['score'] == 0.0 and graded['detail']['malformed'] is True
    assert graded['detail']['reason'] == reason


def test_accepted_call_shapes_all_parse_to_the_same_call():
    plain = call('get_weather', city='Utrecht', unit='celsius')
    shapes = [plain,
              f'```json\n{plain}\n```',
              f'Calling it now: {plain} -- done.',
              plain.replace('"arguments"', '"parameters"'),
              json.dumps({'type': 'function', 'function': {
                  'name': 'get_weather', 'arguments': json.dumps({'city': 'Utrecht', 'unit': 'celsius'})}}),
              json.dumps({'tool_calls': [json.loads(plain)]})]
    for shape in shapes:
        assert grade_toolcall(WEATHER, shape)['passed'] is True, shape


def test_a_stray_name_object_in_prose_is_not_a_second_call():
    answer = 'For {"name": "Alice"} the weather is: ' + call('get_weather', city='Utrecht', unit='celsius')
    assert parse_call(answer, ['get_weather'])['ok'] is True


# --------------------------------------------------------- tool-call: task contract

def write_task(tmp_path, row):
    path = tmp_path / 'tasks.jsonl'
    path.write_text(json.dumps(row) + '\n')
    return path


@pytest.mark.parametrize('mutate, message', [
    (lambda row: row.update(tools=[]), 'nonempty tools'),
    (lambda row: row['expected'].update(name='forecast'), 'not among the supplied tools'),
    (lambda row: row['expected']['arguments'].update(zip_code='3511'), 'not properties'),
    (lambda row: row['expected'].update(arguments={}), 'omits required'),
    (lambda row: row.update(tools=row['tools'] + [row['tools'][0]]), 'repeat the name'),
    (lambda row: row.update(expected='get_weather'), 'expected must be exactly'),
])
def test_a_toolcall_reference_its_own_tools_cannot_express_is_refused(tmp_path, mutate, message):
    row = json.loads(json.dumps(WEATHER))
    mutate(row)
    with pytest.raises(BenchRefused, match=message) as error:
        load_tasks(write_task(tmp_path, row))
    assert error.value.code == 'BENCH_CONTRACT'


def test_rendered_prompt_carries_the_schema_and_the_format_rule():
    text = render_toolcall_prompt(WEATHER)
    assert 'get_weather' in text and '"name"' in text and 'exactly one' in text


# ------------------------------------------------------------- code: task contract

@pytest.mark.parametrize('extra, message', [
    ({'tests': 'x = 1'}, 'no assert'),
    ({'tests': 'assert ('}, 'do not parse'),
    ({'tests': ''}, 'nonempty tests'),
    ({'entry_point': 'not an identifier'}, 'identifier entry_point'),
    ({'timeout_s': 120}, 'timeout_s'),
    ({'timeout_s': True}, 'timeout_s'),
])
def test_code_rows_that_cannot_fail_or_cannot_run_are_refused(tmp_path, extra, message):
    row = {'id': 'c', 'kind': 'code', 'prompt': 'p', 'entry_point': 'f', 'tests': 'assert f() == 1', **extra}
    with pytest.raises(BenchRefused, match=message):
        load_tasks(write_task(tmp_path, row))


# ------------------------------------------------------------------ code: sandbox

def test_code_rows_are_refused_when_the_sandbox_cannot_be_established(monkeypatch):
    """Fail closed: no bwrap means no code is run, and the error says why."""
    monkeypatch.setattr(bench_code, 'find_bwrap', lambda: None)
    monkeypatch.setattr(bench_code, '_sandbox_cache', {})
    task = code_task('assert f() == 1')
    with pytest.raises(BenchRefused, match='bubblewrap') as error:
        grade_task(task, python_block('def f():\n    return 1'))
    assert error.value.code == 'BENCH_SANDBOX'
    assert 'refusing to run model-written code' in str(error.value)
    # And the whole report refuses before grading any row, so no half-graded report exists.
    tasks = load_tasks(TASKS)
    base, arm = load_answers(BASE, tasks), load_answers(ARM, tasks)
    with pytest.raises(BenchRefused) as report_error:
        bench_report(tasks, base, arm)
    assert report_error.value.code == 'BENCH_SANDBOX'


def test_a_sandbox_that_leaks_the_network_fails_its_probe(monkeypatch):
    monkeypatch.setattr(bench_code, '_sandbox_cache', {})
    monkeypatch.setattr(bench_code, '_run_in_sandbox', lambda *a, **k: {
        'stdout': 'JDW_PROBE ' + json.dumps({'net_2': 'reachable', 'net_10': 'blocked',
                                             'interfaces': ['eth0', 'lo'], 'host_fs': 'readonly',
                                             'work': 'writable'}),
        'stderr': '', 'returncode': 0, 'timed_out': False, 'elapsed_s': 0, 'nonce': 'n'})
    monkeypatch.setattr(bench_code, 'find_bwrap', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(a, 0, 'bubblewrap 0', ''))
    status = bench_code.sandbox_status(refresh=True)
    assert status['ok'] is False
    assert 'outbound connection was not blocked' in status['reason'] and 'eth0' in status['reason']
    with pytest.raises(BenchRefused, match='not blocked') as error:
        bench_code.require_sandbox()
    assert error.value.code == 'BENCH_SANDBOX'


@needs_sandbox
def test_the_probe_observed_a_real_jail():
    observed = _STATUS['observed']
    assert observed == {'net_2': 'blocked', 'net_10': 'blocked', 'interfaces': ['lo'],
                        'host_fs': 'readonly', 'work': 'writable'}


# ------------------------------------------------------------------ code: grading

@needs_sandbox
@pytest.mark.parametrize('source, outcome, passed', [
    ('def f():\n    return 1', 'passed', True),
    ('def f():\n    return 2', 'test_failed', False),                       # deliberately failing sample
    ('def f(:\n    return 1', 'syntax_error', False),
    ('raise RuntimeError("at import")\ndef f():\n    return 1', 'runtime_error', False),
    ('def g():\n    return 1', 'entry_point_missing', False),
    ('def f():\n    raise KeyError(1)', 'test_error', False),
    ('import sys\nsys.exit(0)\ndef f():\n    return 1', 'solution_exited', False),
    ('import os\nos._exit(0)\ndef f():\n    return 1', 'no_result_sentinel', False),
    ('def f():\n    while True:\n        pass', 'timeout', False),
])
def test_code_outcomes(source, outcome, passed):
    task = code_task('assert f() == 1', timeout_s=1.5)
    graded = grade_task(task, python_block(source))
    assert graded['detail']['outcome'] == outcome and graded['passed'] is passed


@needs_sandbox
def test_a_timeout_kills_the_whole_process_group_and_returns_promptly():
    source = 'import time\ndef f():\n    time.sleep(60)\n    return 1'
    graded = grade_task(code_task('assert f() == 1', timeout_s=1), python_block(source))
    assert graded['detail']['outcome'] == 'timeout' and graded['detail']['elapsed_s'] < 5


@needs_sandbox
def test_answer_without_code_is_a_failure_not_a_skip():
    graded = grade_task(code_task('assert f() == 1'), 'I think the answer is one.')
    assert graded['passed'] is False and graded['detail']['outcome'] == 'no_code_extracted'
    assert graded['detail']['ran'] is False


@needs_sandbox
def test_code_extraction_prefers_the_block_that_defines_the_entry_point():
    answer = ('```python\ndef f():\n    return 1\n```\nand an example:\n'
              '```python\nprint(f())\n```\n')
    assert grade_task(code_task('assert f() == 1'), answer)['passed'] is True
    assert grade_task(code_task('assert f() == 1'), 'def f():\n    return 1\n')['passed'] is True


@needs_sandbox
def test_model_code_cannot_reach_the_network():
    source = ('import socket\n'
              'def f():\n'
              '    try:\n'
              '        socket.create_connection(("1.1.1.1", 53), timeout=2)\n'
              '        return "reached"\n'
              '    except OSError:\n'
              '        return "blocked"\n')
    assert grade_task(code_task('assert f() == "blocked"'), python_block(source))['passed'] is True


@needs_sandbox
def test_model_code_cannot_write_outside_the_scratch_directory_or_read_home(tmp_path):
    marker = tmp_path / 'escaped.txt'
    source = (f'import os\n'
              f'def f():\n'
              f'    leaks = []\n'
              f'    for target in ({str(marker)!r}, "/etc/jdewitt-escape", os.path.expanduser("~/jdewitt-escape")):\n'
              f'        try:\n'
              f'            open(target, "w").write("x")\n'
              f'            leaks.append(target)\n'
              f'        except OSError:\n'
              f'            pass\n'
              f'    return leaks, os.path.exists({str(Path.home() / ".ssh")!r})\n')
    graded = grade_task(code_task('assert f() == ([], False)'), python_block(source))
    assert graded['passed'] is True, graded
    assert not marker.exists()


@needs_sandbox
def test_runaway_output_and_memory_are_contained():
    flood = 'def f():\n    print("x" * 10_000_000)\n    return 1'
    assert grade_task(code_task('assert f() == 1', timeout_s=5), python_block(flood))['passed'] is False
    hog = 'def f():\n    return len(bytearray(4 * 1024 ** 3))'
    graded = grade_task(code_task('assert f() > 0', timeout_s=5), python_block(hog))
    assert graded['passed'] is False and graded['detail']['outcome'] in {'test_error', 'killed_by_signal'}


@needs_sandbox
def test_every_fixture_reference_passes_its_own_tests():
    assert bench_code.check_references(load_tasks(TASKS)) == []


# ---------------------------------------------------------------- the paired report

@needs_sandbox
def test_report_has_per_kind_blocks_with_wilson_paired_ci_and_fixed_broke():
    tasks = load_tasks(TASKS)
    report = bench_report(tasks, load_answers(BASE, tasks), load_answers(ARM, tasks))
    assert report['rows'] == 8 and set(report['blocks']) == {'toolcall', 'code', 'all'}
    tool, code = report['blocks']['toolcall'], report['blocks']['code']
    # toolcall: base exact on tc-01/02/05 (3/5); arm exact on tc-03/04 only (2/5).
    assert (tool['base']['passed'], tool['arm']['passed']) == (3, 2)
    assert tool['fixed']['ids'] == ['tc-03', 'tc-04'] and tool['broke']['ids'] == ['tc-01', 'tc-02', 'tc-05']
    assert tool['base']['wilson']['lower'] < tool['base']['rate'] < tool['base']['wilson']['upper']
    assert tool['base']['wilson']['method'] == 'Wilson score interval'
    assert tool['malformed_calls'] == {'base': 0, 'arm': 1}      # arm tc-01 has a trailing comma
    # mean score: base 1+1+0.75+0.75+1 = 4.5/5; arm 0+0+1+1+0.5 = 2.5/5
    assert tool['mean_score']['base'] == 0.9 and tool['mean_score']['arm'] == 0.5
    assert tool['mean_score']['delta_interval']['seed'] == 0
    # code: base fails cd-03 (no lowercasing); arm hangs on cd-02 (timeout) and fixes cd-03.
    assert (code['base']['passed'], code['arm']['passed']) == (2, 2)
    assert code['fixed']['ids'] == ['cd-03'] and code['broke']['ids'] == ['cd-02']
    assert code['code_outcomes']['base'] == {'passed': 2, 'test_failed': 1}
    assert code['code_outcomes']['arm'] == {'passed': 2, 'timeout': 1}
    for block in (tool, code, report['blocks']['all']):
        assert block['delta_interval']['method'].startswith('seeded percentile bootstrap')
        assert 0 <= block['paired_permutation']['p_two_sided'] <= 1
    assert report['sandbox']['observed']['net_2'] == 'blocked'
    from jdewitt.schemas import enforce
    enforce('bench', report)


@needs_sandbox
def test_task_digest_changes_when_a_test_changes(tmp_path):
    tasks = load_tasks(TASKS)
    first = bench_report(tasks, load_answers(BASE, tasks), load_answers(ARM, tasks))['task_digest']
    edited = [dict(task, tests=task['tests'] + 'assert True\n') if task['id'] == 'cd-01' else task
              for task in tasks]
    second = bench_report(edited, load_answers(BASE, tasks), load_answers(ARM, tasks))['task_digest']
    assert first != second


def test_v1_task_files_keep_their_digest_and_need_no_sandbox():
    tasks = load_tasks(FIXTURES / 'tasks.jsonl')
    report = bench_report(tasks, load_answers(FIXTURES / 'base.jsonl', tasks),
                          load_answers(FIXTURES / 'arm.jsonl', tasks))
    assert 'sandbox' not in report and 'toolcall' not in report['blocks']
    from jdewitt.bench import _digest_row
    assert set(_digest_row(tasks[0])) == {'id', 'kind', 'prompt', 'expected', 'choices', 'family_id', 'category'}


def test_toolcall_only_file_reports_without_a_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_code, 'find_bwrap', lambda: None)
    monkeypatch.setattr(bench_code, '_sandbox_cache', {})
    rows = [json.loads(line) for line in TASKS.read_text().splitlines() if '"toolcall"' in line]
    path = tmp_path / 'tools-only.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    tasks = load_tasks(path)
    base = {task['id']: json.loads(next(line for line in BASE.read_text().splitlines()
                                        if json.loads(line)['id'] == task['id']))['answer'] for task in tasks}
    report = bench_report(tasks, base, base)
    assert set(report['blocks']) == {'toolcall', 'all'} and 'sandbox' not in report


# ------------------------------------------------------------------- CLI surface

@needs_sandbox
def test_cli_bench_grades_all_five_kinds_end_to_end(tmp_path):
    out = tmp_path / 'report.json'
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'bench', str(TASKS), '--base', str(BASE),
                             '--arm', str(ARM), '--out', str(out)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    printed = json.loads(result.stdout)
    assert printed['per_kind_delta']['toolcall'] == pytest.approx(-0.2) and printed['per_kind_delta']['code'] == 0.0
    assert json.loads(out.read_text())['blocks']['code']['code_outcomes']['arm']['timeout'] == 1


def test_cli_bench_refuses_code_rows_without_a_sandbox(tmp_path):
    """Process-level proof: with bwrap off PATH the CLI exits 1 with BENCH_SANDBOX and no report."""
    import os
    import shutil
    env = {key: value for key, value in os.environ.items() if key != 'PATH'}
    bare = tmp_path / 'bin'
    bare.mkdir()
    (bare / 'python').symlink_to(shutil.which('python3') or sys.executable)
    env['PATH'] = str(bare)
    out = tmp_path / 'report.json'
    result = subprocess.run([str(bare / 'python'), '-m', 'jdewitt.cli', 'bench', str(TASKS), '--base', str(BASE),
                             '--arm', str(ARM), '--out', str(out)], cwd=ROOT, capture_output=True, text=True,
                            env=env)
    assert result.returncode == 1, result.stdout + result.stderr
    error = json.loads(result.stderr)['error']
    assert error['code'] == 'BENCH_SANDBOX' and 'bubblewrap' in error['message']
    assert not out.exists() and result.stdout.strip() == ''
