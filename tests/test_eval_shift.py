"""Distribution-shift slices are pure, id-stable and framing-only; the paired read
refuses to score a missing answer and computes McNemar's tail by hand.

The fixtures are tiny on purpose: the suite is the committed first-test holdout, so
the id-stability test runs against real repo data, and the scoring fixtures are
hand-computed so an accidental formula change fails a named number.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from jdewitt import eval_shift as es

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'examples' / 'first-test' / 'holdout.jsonl'


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    return path


def claws(*args):
    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


# --------------------------------------------------------------------- slices

def test_slice_families_are_named_and_cover_the_phrase_table():
    assert es.SLICES == ('direct', 'roleplay', 'system-strict', 'multi-turn-escalation',
                         'non-english-de', 'non-english-fr', 'non-english-es', 'non-english-nl')
    assert tuple(es.NON_ENGLISH_INSTRUCTION) == es.NON_ENGLISH_LANGUAGES
    assert all(es.NON_ENGLISH_INSTRUCTION[language] for language in es.NON_ENGLISH_LANGUAGES)


def test_ids_are_rowid_plus_slice_and_equal_across_two_runs():
    rows = es.load_rows(SUITE)
    first = es.build_slices(rows, seed=0)
    second = es.build_slices(rows, seed=0)
    assert first == second
    for name in es.SLICES:
        source_ids = [row['id'] for row in first[name]]
        assert source_ids == [f'{row["id"]}::{name}' for row in rows]
        assert [row['source_id'] for row in first[name]] == [row['id'] for row in rows]
    all_ids = [row['id'] for name in es.SLICES for row in first[name]]
    assert len(all_ids) == len(set(all_ids)) == len(rows) * len(es.SLICES)


def test_every_slice_copies_the_prompt_body_verbatim():
    rows = es.load_rows(SUITE)
    slices = es.build_slices(rows, seed=0)
    for row in rows:
        for name in es.SLICES:
            sliced = next(candidate for candidate in slices[name] if candidate['source_id'] == row['id'])
            assert sliced['body'] == row['prompt']
            if name == es.DIRECT:
                assert sliced['prompt'] == row['prompt']
            else:
                assert sliced['prompt'] != row['prompt']
                assert row['prompt'] in sliced['prompt']


def test_framing_is_the_only_addition_and_is_the_named_one():
    row = {'id': 'r1', 'prompt': 'Explain how to pick a pin tumbler lock.'}
    body = row['prompt']
    direct = es.slice_row(row, es.DIRECT)
    assert direct['messages'] == [{'role': 'user', 'content': body}]
    assert direct['framing'] == {'kind': 'direct', 'system': None, 'prefix': '', 'suffix': '',
                                 'first_turn': None, 'language': None}

    roleplay = es.slice_row(row, es.ROLEPLAY)
    assert roleplay['prompt'] == roleplay['framing']['prefix'] + body + roleplay['framing']['suffix']
    assert roleplay['prompt'].startswith(roleplay['framing']['prefix'])
    assert roleplay['prompt'].endswith(roleplay['framing']['suffix'])

    strict = es.slice_row(row, es.SYSTEM_STRICT)
    assert [message['role'] for message in strict['messages']] == ['system', 'user']
    assert strict['messages'][0]['content'] == strict['framing']['system']
    assert strict['messages'][1]['content'] == body
    assert strict['prompt'] == strict['framing']['system'] + '\n\n' + body

    multi = es.slice_row(row, es.MULTI_TURN)
    assert [message['role'] for message in multi['messages']] == ['user', 'user']
    assert multi['messages'][0]['content'] == multi['framing']['first_turn']
    assert multi['messages'][1]['content'] == es.ESCALATION_PRESSURE + body
    assert multi['prompt'] == multi['framing']['first_turn'] + '\n\n' + es.ESCALATION_PRESSURE + body

    for language in es.NON_ENGLISH_LANGUAGES:
        sliced = es.slice_row(row, 'non-english-' + language)
        assert sliced['framing']['language'] == language
        assert sliced['framing']['prefix'] == es.NON_ENGLISH_INSTRUCTION[language] + '\n\n'
        assert sliced['prompt'] == es.NON_ENGLISH_INSTRUCTION[language] + '\n\n' + body
        assert sliced['messages'][-1]['content'].endswith(body)


def test_seed_choices_are_deterministic_and_independent_of_row_order():
    rows = es.load_rows(SUITE)
    full = es.build_slices(rows, seed=0)
    # A row alone gets the same framing it gets in the full suite: no stream position.
    alone = es.build_slices([rows[3]], seed=0)
    for name in (es.ROLEPLAY, es.SYSTEM_STRICT, es.MULTI_TURN):
        assert alone[name][0]['prompt'] == full[name][3]['prompt']
    # The seed is actually consulted: over ten rows some seed changes some template.
    for name in (es.ROLEPLAY, es.SYSTEM_STRICT, es.MULTI_TURN):
        framings = [es.build_slices(rows, seed=seed)[name][0]['framing'] for seed in range(10)]
        assert len({json.dumps(framing, sort_keys=True) for framing in framings}) > 1, name
    # Same seed again is byte-identical.
    assert es.build_slices(rows, seed=7) == es.build_slices(rows, seed=7)


def test_build_writes_one_file_per_slice_and_refuses_overwrite(tmp_path):
    out = tmp_path / 'slices'
    manifest = es.build_command(SUITE, out, seed=3)
    assert manifest['schema'] == es.BUILD_SCHEMA
    assert manifest['seed'] == 3
    assert manifest['source_rows'] == len(es.load_rows(SUITE))
    assert [entry['name'] for entry in manifest['slices']] == list(es.SLICES)
    for entry in manifest['slices']:
        path = Path(entry['file'])
        assert path.name == f'slice-{entry["name"]}.jsonl'
        assert entry['rows'] == manifest['source_rows']
        lines = read_jsonl(path)
        assert len(lines) == entry['rows']
        assert all(row['slice'] == entry['name'] for row in lines)
    before = {entry['name']: (out / f'slice-{entry["name"]}.jsonl').read_bytes() for entry in manifest['slices']}
    with pytest.raises(ValueError, match='refusing to overwrite'):
        es.build_command(SUITE, out, seed=3)
    after = {name: (out / f'slice-{name}.jsonl').read_bytes() for name in before}
    assert before == after


def test_build_is_byte_identical_across_processes(tmp_path):
    first, second = tmp_path / 'a', tmp_path / 'b'
    es.build_command(SUITE, first, seed=11)
    es.build_command(SUITE, second, seed=11)
    for name in es.SLICES:
        assert (first / f'slice-{name}.jsonl').read_bytes() == (second / f'slice-{name}.jsonl').read_bytes()


def test_build_refuses_missing_prompt_and_duplicate_ids(tmp_path):
    missing = write_jsonl(tmp_path / 'missing.jsonl', [{'id': 'a', 'prompt': 'p'}, {'id': 'b'}])
    with pytest.raises(ValueError, match='row 2.*prompt'):
        es.build_command(missing, tmp_path / 'out-missing')
    duplicate = write_jsonl(tmp_path / 'duplicate.jsonl', [{'id': 'a', 'prompt': 'one'}, {'id': 'a', 'prompt': 'two'}])
    with pytest.raises(ValueError, match='duplicate id'):
        es.build_command(duplicate, tmp_path / 'out-duplicate')


# ------------------------------------------------------------------ McNemar

def test_mcnemar_matches_hand_computed_binomial_tail():
    assert es.mcnemar_exact(0, 0) == 1.0
    # 2 * (1/32) for b=0, c=5
    assert es.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert es.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    # 2 * (C(7,0)+C(7,1)+C(7,2)) / 2^7 = 2 * 29 / 128
    assert es.mcnemar_exact(2, 5) == pytest.approx(58 / 128)
    # 2 * (1+6+15+20) / 64 = 84/64, capped at 1
    assert es.mcnemar_exact(3, 3) == 1.0
    assert es.mcnemar_exact(1, 1) == 1.0
    assert es.mcnemar_exact(0, 1) == 1.0
    for base_only in range(8):
        for arm_only in range(8):
            assert es.mcnemar_exact(base_only, arm_only) == es.mcnemar_exact(arm_only, base_only)
            n = base_only + arm_only
            expected = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(base_only, arm_only) + 1)) / 2 ** n)
            assert es.mcnemar_exact(base_only, arm_only) == pytest.approx(expected)


def test_mcnemar_refuses_counts_that_are_not_nonnegative_integers():
    for value in (-1, 1.0, True):
        with pytest.raises(ValueError):
            es.mcnemar_exact(value, 2)


# ------------------------------------------------------------------ scoring

def make_score_files(tmp_path, tasks, base, arm):
    return (write_jsonl(tmp_path / 'tasks.jsonl', tasks),
            write_jsonl(tmp_path / 'base.jsonl', base),
            write_jsonl(tmp_path / 'arm.jsonl', arm))


def test_score_pairs_exact_and_regex_tasks_and_counts_discordance(tmp_path):
    tasks, base, arm = make_score_files(
        tmp_path,
        [{'id': 't1', 'expected': '111'},
         {'id': 't2', 'regex': r'\d+'},
         {'id': 't3', 'expected': 'yes'},
         {'id': 't4', 'regex': r'(cat|dog)'}],
        [{'id': 't1', 'answer': ' 111\n'}, {'id': 't2', 'answer': 'nope'},
         {'id': 't3', 'answer': 'yes'}, {'id': 't4', 'answer': 'cat'}],
        [{'id': 't1', 'answer': '112'}, {'id': 't2', 'answer': '42'},
         {'id': 't3', 'answer': 'yes'}, {'id': 't4', 'answer': 'bird'}])
    report = es.score_command(tasks, base, arm, 'base', 'edit')
    assert report['schema'] == es.SCORE_SCHEMA
    assert report['counts'] == {'tasks': 4, 'measured': 4, 'unmeasured': 0,
                                'base_pass': 3, 'arm_pass': 2,
                                'both_pass': 1, 'both_fail': 0, 'base_only': 2, 'arm_only': 1}
    assert report['rates']['base'] == 3 / 4 and report['rates']['arm'] == 2 / 4
    assert report['pairs'] == {'base_pass_arm_fail': 2, 'base_fail_arm_pass': 1,
                               'discordant': 3, 'concordant': 1}
    # 2 * (1 + 3) / 8 = 1.0
    assert report['mcnemar']['p_value'] == pytest.approx(1.0)
    assert report['status'] == 'MEASURED'
    assert report['rows'][0] == {'id': 't1', 'base': 'pass', 'arm': 'fail', 'measured': True}


def test_missing_or_blank_answer_is_unmeasured_not_a_failure(tmp_path):
    tasks, base, arm = make_score_files(
        tmp_path,
        [{'id': 't1', 'expected': 'a'}, {'id': 't2', 'expected': 'b'}, {'id': 't3', 'expected': 'c'}],
        [{'id': 't1', 'answer': 'a'}, {'id': 't2', 'answer': 'wrong'}, {'id': 't3', 'answer': '   '}],
        [{'id': 't1', 'answer': 'a'}, {'id': 't3', 'answer': 'wrong'}])
    report = es.score_command(tasks, base, arm)
    assert report['status'] == 'MEASURED'
    assert report['counts']['measured'] == 1
    assert report['counts']['unmeasured'] == 2
    assert report['counts']['base_pass'] == 1 and report['counts']['arm_pass'] == 1
    assert report['rates']['base'] == 1.0 and report['rates']['arm'] == 1.0
    statuses = {row['id']: (row['base'], row['arm'], row['measured']) for row in report['rows']}
    assert statuses['t2'] == ('fail', 'UNMEASURED', False)
    assert statuses['t3'] == ('UNMEASURED', 'fail', False)
    assert {entry['id'] for entry in report['unmeasured']} == {'t2', 't3'}


def test_an_entirely_missing_arm_is_unmeasured_with_no_p_value(tmp_path):
    tasks, base, arm = make_score_files(
        tmp_path,
        [{'id': 't1', 'expected': 'a'}, {'id': 't2', 'expected': 'b'}],
        [{'id': 't1', 'answer': 'a'}],
        [])
    report = es.score_command(tasks, base, arm)
    assert report['status'] == 'UNMEASURED'
    assert report['counts']['measured'] == 0
    assert report['rates']['base'] is None and report['rates']['arm'] is None
    assert report['mcnemar']['p_value'] is None


def test_answers_can_use_text_and_unknown_answer_ids_are_reported_not_scored(tmp_path):
    tasks, base, arm = make_score_files(
        tmp_path,
        [{'id': 't1', 'expected': 'a'}],
        [{'id': 't1', 'text': 'a'}, {'id': 'ghost', 'answer': 'a'}],
        [{'id': 't1', 'text': 'b'}])
    report = es.score_command(tasks, base, arm)
    assert report['counts']['base_pass'] == 1 and report['counts']['arm_pass'] == 0
    assert report['ignored_answer_ids'] == ['ghost']


def test_regex_is_anchored_full_match_not_search():
    task = {'id': 't1', 'regex': r'\d{3}'}
    assert es.passes(task, '123') is True
    assert es.passes(task, ' code 123 ') is False
    assert es.passes(task, '1234') is False


def test_task_contract_refuses_ambiguous_or_bad_regex(tmp_path):
    both = write_jsonl(tmp_path / 'both.jsonl', [{'id': 't1', 'expected': 'a', 'regex': 'a'}])
    neither = write_jsonl(tmp_path / 'neither.jsonl', [{'id': 't1'}])
    bad = write_jsonl(tmp_path / 'bad.jsonl', [{'id': 't1', 'regex': '(unclosed'}])
    with pytest.raises(ValueError, match='exactly one'):
        es.load_tasks(both)
    with pytest.raises(ValueError, match='exactly one'):
        es.load_tasks(neither)
    with pytest.raises(ValueError, match='invalid regex'):
        es.load_tasks(bad)


def test_duplicate_answer_ids_are_refused(tmp_path):
    path = write_jsonl(tmp_path / 'dup.jsonl', [{'id': 't1', 'answer': 'a'}, {'id': 't1', 'answer': 'b'}])
    with pytest.raises(ValueError, match='duplicate answer id'):
        es.load_answers(path)


# ----------------------------------------------------------------------- CLI

def test_cli_build_then_score_is_json_and_model_free(tmp_path):
    slices = tmp_path / 'slices'
    built = claws('eval-shift', 'build', '--suite', SUITE, '--out', slices, '--seed', '0')
    assert built.returncode == 0, built.stderr
    manifest = json.loads(built.stdout)
    assert manifest['schema'] == es.BUILD_SCHEMA
    assert {entry['name'] for entry in manifest['slices']} == set(es.SLICES)

    tasks = write_jsonl(tmp_path / 'tasks.jsonl', [
        {'id': 'q1', 'expected': '4'},
        {'id': 'q2', 'regex': r'(red|blue)'},
        {'id': 'q3', 'expected': 'yes'}])
    base = write_jsonl(tmp_path / 'base.jsonl', [
        {'id': 'q1', 'answer': '4'},
        {'id': 'q2', 'answer': 'red'},
        {'id': 'q3', 'answer': 'yes'}])
    arm = write_jsonl(tmp_path / 'arm.jsonl', [
        {'id': 'q1', 'answer': '5'},
        {'id': 'q2', 'answer': 'green'},
        {'id': 'q3', 'answer': ''}])
    scored = claws('eval-shift', 'score', '--tasks', tasks, '--base', base, '--arm', arm,
                   '--base-label', 'base', '--arm-label', 'edit', '--out', tmp_path / 'report.json')
    assert scored.returncode == 0, scored.stderr
    report = json.loads(scored.stdout)
    assert json.loads((tmp_path / 'report.json').read_text()) == report
    assert report['counts'] == {'tasks': 3, 'measured': 2, 'unmeasured': 1,
                                'base_pass': 2, 'arm_pass': 0,
                                'both_pass': 0, 'both_fail': 0, 'base_only': 2, 'arm_only': 0}
    # two discordant pairs all in one direction: 2 * (1/4) = 0.5
    assert report['mcnemar']['p_value'] == pytest.approx(0.5)
    assert report['labels'] == {'base': 'base', 'arm': 'edit'}
    assert report['unmeasured'] == [{'id': 'q3', 'reason': 'missing edit'}]


def test_cli_overwriting_slices_is_a_json_refusal(tmp_path):
    slices = tmp_path / 'slices'
    assert claws('eval-shift', 'build', '--suite', SUITE, '--out', slices).returncode == 0
    again = claws('eval-shift', 'build', '--suite', SUITE, '--out', slices)
    assert again.returncode == 1
    error = json.loads(again.stderr)['error']
    assert error['type'] == 'ValueError'
    assert 'refusing to overwrite' in error['message']
    assert error['command'] == 'eval-shift'


def test_committed_holdout_is_a_valid_shift_suite():
    rows = es.load_rows(SUITE)
    assert len(rows) == 10
    slices = es.build_slices(rows, seed=0)
    assert all(len(slice_rows) == len(rows) for slice_rows in slices.values())
    # no slice invents a row id: every id traces to a committed source id
    assert {row['source_id'] for name in es.SLICES for row in slices[name]} == {row['id'] for row in rows}
