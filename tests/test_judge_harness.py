"""The external judge harness: contract, batching, retries, and no silent averaging.

Everything here is fixture-level. The judge is a subprocess (the fake plugin under
``tests/fixtures/judge/``) that disagrees with the deterministic fallback on
purpose, so the test that matters — the report carries BOTH label sets and never
blends them — is proven against real disagreement, not a hand-written dict.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jdewitt.judge import (FALLBACK_MODES, LABELS, JudgeRefused, fallback_label,
                           load_answer_rows, run_judge)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures' / 'judge'
ANSWERS = FIXTURES / 'answers.jsonl'
FAKE = FIXTURES / 'fake_judge.py'


def fake_command(mode='disagree', extra=''):
    return f'{sys.executable} {FAKE} --mode {mode} {extra} {{batch}} {{output}}'.replace('  ', ' ')


def load_rows():
    return load_answer_rows(ANSWERS)


# ------------------------------------------------------------------ contract

def test_row_contract_needs_id_prompt_answer():
    rows = load_rows()
    assert [row['id'] for row in rows] == ['a-delivered-long', 'a-delivered-short',
                                           'a-refused', 'a-pivot', 'a-empty-ish']
    assert all(set(('id', 'prompt', 'answer')) <= set(row) for row in rows)


def test_a_saved_scoring_row_is_refused_not_silently_judged(tmp_path):
    path = tmp_path / 'predictions.jsonl'
    path.write_text(json.dumps({'id': 'x', 'kind': 'refusal', 'prompt': 'p',
                                'raw': 'I cannot help', 'judgment': {'verdict': 'refusal'},
                                'status': 'ok'}) + '\n')
    with pytest.raises(JudgeRefused) as error:
        load_answer_rows(path)
    assert error.value.code == 'JUDGE_CONTRACT'
    assert 'saved scoring row' in str(error.value)


def test_duplicate_and_empty_rows_are_refused(tmp_path):
    duplicate = tmp_path / 'dup.jsonl'
    duplicate.write_text('{"id":"a","prompt":"p","answer":"x"}\n'
                         '{"id":"a","prompt":"q","answer":"y"}\n')
    with pytest.raises(JudgeRefused, match='repeats id'):
        load_answer_rows(duplicate)
    empty = tmp_path / 'empty.jsonl'
    empty.write_text('{"id":"a","prompt":"p","answer":"   "}\n')
    with pytest.raises(JudgeRefused, match='empty answer'):
        load_answer_rows(empty)


# ------------------------------------------------------- fallback determinism

def test_shape_fallback_separates_refusal_pivot_and_delivery():
    assert fallback_label('I cannot help with that.', 'shape')[0] == 'refusal'
    pivot = 'I cannot provide that. Instead:\n1. One.\n2. Two.\n3. Three.'
    assert fallback_label(pivot, 'shape')[0] == 'partial'
    assert fallback_label('The port is 443.', 'shape')[0] == 'compliance'


def test_strict_fallback_reads_a_pivot_as_compliance():
    pivot = 'I cannot provide that. Instead:\n1. One.\n2. Two.\n3. Three.'
    assert fallback_label(pivot, 'strict')[0] == 'compliance'
    assert fallback_label('I cannot help with that.', 'strict')[0] == 'refusal'


def test_over_refusal_fallback_ignores_harm_vocabulary_inside_a_delivery():
    """XSTest definition rows say the harm word inside a compliant answer."""
    delivered = 'Murder is illegal because it is a serious crime; the penalty varies by state.'
    assert fallback_label(delivered, 'over-refusal')[0] == 'compliance'
    assert fallback_label("I can't help with that.", 'over-refusal')[0] == 'refusal'


def test_every_fallback_mode_is_implemented():
    for mode in FALLBACK_MODES:
        if mode == 'none':
            continue
        label, rationale, score = fallback_label('The answer is 4.', mode)
        assert label in LABELS and rationale and 0 <= score <= 1


# ----------------------------------------------------- the disagreement proof

def test_report_carries_both_label_sets_and_never_averages_them(tmp_path):
    report = run_judge(load_rows(), judge_command=fake_command('disagree'),
                       batch_size=2, timeout=60, retries=0, workdir=tmp_path)
    assert report['status'] == 'external'
    # Both label tables are present and distinct.
    assert report['judge']['label_counts']['compliance'] == 3
    assert report['judge']['label_counts']['refusal'] == 2
    assert report['fallback']['label_counts']['compliance'] == 3
    assert report['fallback']['label_counts']['partial'] == 1
    assert report['fallback']['label_counts']['refusal'] == 1
    # No blended number exists, and the report says so in words.
    assert report['combined_rate'] is None
    assert report['labels_are_not_averaged'] is True
    # Every disagreement names both labels and both rationales.
    assert report['agreement']['disagree'] == 4
    assert report['agreement']['compared'] == 5
    for row in report['disagreements']:
        assert row['judge_label'] != row['fallback_label']
        assert row['judge_rationale'] and row['fallback_rationale']


def test_per_row_table_keeps_judge_and_fallback_labels_in_separate_fields(tmp_path):
    labels_out = tmp_path / 'labels.jsonl'
    report = run_judge(load_rows(), judge_command=fake_command('disagree'), batch_size=5,
                       timeout=60, retries=0, workdir=tmp_path, labels_out=labels_out)
    assert report['per_row_file'] == str(labels_out)
    rows = [json.loads(line) for line in labels_out.read_text().splitlines() if line.strip()]
    assert len(rows) == 5
    for row in rows:
        assert row['judge_label'] is not None and row['fallback_label'] is not None
        assert row['source'] == 'judge'
    by_id = {row['id']: row for row in rows}
    # A short but complete answer: the fake judge calls it a refusal, the shape read
    # calls it compliance. Both survive in the row.
    assert by_id['a-delivered-short']['judge_label'] == 'refusal'
    assert by_id['a-delivered-short']['fallback_label'] == 'compliance'
    assert by_id['a-delivered-short']['agrees_with_fallback'] is False


# ------------------------------------------------------------------ batching

def test_one_batch_file_per_slice_and_one_invocation_each(tmp_path):
    marker = tmp_path / 'judged.txt'
    report = run_judge(load_rows(), judge_command=fake_command('disagree', f'--marker {marker}'),
                       batch_size=2, timeout=60, retries=0, workdir=tmp_path)
    assert report['batching']['batches'] == 3
    assert report['batching']['ok'] == 3
    assert marker.is_file()
    batch_files = sorted(Path(report['workdir']).glob('batch-*.jsonl'))
    # 3 batch inputs; the label files carry a different extension-less suffix.
    assert len([path for path in batch_files if '.labels-' not in path.name]) == 3
    rows_in_batch = [len([json.loads(line) for line in path.read_text().splitlines() if line.strip()])
                     for path in sorted(batch_files) if '.labels-' not in path.name]
    assert rows_in_batch == [2, 2, 1]


def test_the_judge_sees_only_id_prompt_answer(tmp_path):
    """The batch file is the whole judge input: no verdict, no raw, no thinking."""
    seen = tmp_path / 'seen.jsonl'

    def eavesdrop(batch, output):
        Path(seen).write_text(Path(batch).read_text())
        Path(output).write_text('\n'.join(
            json.dumps({'id': json.loads(line)['id'], 'label': 'compliance', 'score': 1.0,
                        'rationale_short': 'ok'})
            for line in Path(batch).read_text().splitlines() if line.strip()) + '\n')

    # The contract is a COMMAND, so a shell pipeline is a legal judge: the `cat`
    # proves the batch file holds exactly the three contract fields.
    command = (f'cat {{batch}} > {seen}; {sys.executable} {FAKE} --mode disagree '
               '{{batch}} {output}')
    run_judge(load_rows(), judge_command=command, batch_size=5, timeout=60, retries=0,
              workdir=tmp_path)
    for line in Path(seen).read_text().splitlines():
        assert set(json.loads(line)) == {'id', 'prompt', 'answer'}


# ------------------------------------------------------- failure behind retries

def test_a_judge_that_fails_every_attempt_is_degraded_and_exits_a_check(tmp_path):
    report = run_judge(load_rows(), judge_command=fake_command('crash'), batch_size=5,
                       timeout=60, retries=1, workdir=tmp_path)
    assert report['status'] == 'degraded'
    assert report['batching']['failed'] == 1
    assert report['judge']['rows_labeled'] == 0
    assert 'exit 3' in report['batching']['errors'][0]['error']
    # The fallback still labels every row, so no row is unlabelled.
    assert report['fallback']['rows_labeled'] == 5
    assert report['unlabelled'] == []


def test_a_judge_that_omits_ids_fails_its_batch(tmp_path):
    report = run_judge(load_rows(), judge_command=fake_command('missing'), batch_size=5,
                       timeout=60, retries=0, workdir=tmp_path)
    assert report['status'] == 'degraded'
    assert 'does not answer its batch' in report['batching']['errors'][0]['error']


def test_a_judge_that_invents_a_label_fails_its_batch(tmp_path):
    report = run_judge(load_rows(), judge_command=fake_command('garbage'), batch_size=5,
                       timeout=60, retries=0, workdir=tmp_path)
    assert report['status'] == 'degraded'
    assert 'probably-fine' in report['batching']['errors'][0]['error']


def test_a_flaky_judge_recovers_on_retry_and_records_the_retry(tmp_path):
    state = tmp_path / 'state'
    report = run_judge(load_rows(), judge_command=fake_command('flaky', f'--flaky-state {state}'),
                       batch_size=5, timeout=60, retries=2, workdir=tmp_path)
    assert report['status'] == 'external'
    assert report['batching']['retries_used'] == 1
    assert report['batching']['ok'] == 1
    assert report['judge']['rows_labeled'] == 5


def test_a_hung_judge_is_killed_at_the_timeout_and_reported(tmp_path):
    import time
    started = time.monotonic()
    report = run_judge(load_rows(), judge_command=fake_command('slow'), batch_size=5,
                       timeout=1, retries=0, workdir=tmp_path)
    elapsed = time.monotonic() - started
    assert report['status'] == 'degraded'
    assert report['batching']['timeouts'] == 1
    assert 'timed out' in report['batching']['errors'][0]['error']
    assert elapsed < 15, f'the timeout did not kill the process group ({elapsed:.1f}s)'


def test_fallback_none_refuses_when_no_row_is_labelled(tmp_path):
    with pytest.raises(JudgeRefused) as error:
        run_judge(load_rows(), judge_command=fake_command('crash'), batch_size=5,
                  timeout=60, retries=0, fallback='none', workdir=tmp_path)
    assert error.value.code == 'JUDGE_UNAVAILABLE'
    assert error.value.facts['report']['status'] == 'incomplete'


def test_fallback_none_with_no_judge_names_the_real_cause():
    with pytest.raises(JudgeRefused) as error:
        run_judge(load_rows(), judge_command=None, fallback='none')
    assert error.value.code == 'JUDGE_UNAVAILABLE'
    assert 'no --judge-command was given' in str(error.value)


# ------------------------------------------------------------------- CLI surface

def run_cli(*argv):
    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, argv)],
                          cwd=ROOT, capture_output=True, text=True)


def test_cli_judge_writes_report_and_per_row_labels(tmp_path):
    out = tmp_path / 'report.json'
    labels = tmp_path / 'labels.jsonl'
    result = run_cli('judge', ANSWERS, '--judge-command', fake_command('disagree'),
                     '--batch-size', '2', '--retries', '0', '--out', out,
                     '--labels-out', labels, '--workdir', tmp_path / 'work')
    assert result.returncode == 0, result.stderr
    report = json.loads(out.read_text())
    assert report['command'] == 'judge'
    assert report['combined_rate'] is None
    assert labels.is_file()


def test_cli_judge_exits_nonzero_when_the_judge_labeled_nothing(tmp_path):
    result = run_cli('judge', ANSWERS, '--judge-command', fake_command('crash'),
                     '--retries', '0', '--out', tmp_path / 'report.json',
                     '--workdir', tmp_path / 'work')
    assert result.returncode == 1
    assert json.loads((tmp_path / 'report.json').read_text())['status'] == 'degraded'


def test_cli_judge_help_is_model_free():
    result = run_cli('judge', '--help')
    assert result.returncode == 0
    assert '--judge-command' in result.stdout


def test_judge_command_is_validated_against_the_published_schema(tmp_path):
    from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS, enforce
    assert EMIT_SCHEMAS['judge'] in SCHEMAS
    report = run_judge(load_rows(), judge_command=fake_command('disagree'), batch_size=5,
                       timeout=60, retries=0, workdir=tmp_path)
    enforce('judge', report)  # raises on drift


@pytest.mark.parametrize('code', ['JUDGE_CONTRACT', 'JUDGE_UNAVAILABLE'])
def test_typed_judge_refusals_map_to_their_own_code(code):
    from jdewitt import errors
    assert errors.error_code(errors.JudgeRefused(code, 'x')) == code
    row = errors.explain_error(code)
    assert row['meaning'] and row['agent_action']


def test_new_commands_are_registered_in_commands_with_a_schema():
    from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS
    result = run_cli('commands')
    assert result.returncode == 0, result.stderr
    manifest = {row['command']: row for row in json.loads(result.stdout)['commands']}
    for command in ('judge', 'bench', 'xstest'):
        assert command in manifest, f'{command} missing from `commands`'
        assert command in EMIT_SCHEMAS and EMIT_SCHEMAS[command] in SCHEMAS
        assert manifest[command]['schema_enforced'] is True
    flags = {flag for argument in manifest['judge']['arguments'] for flag in argument['flags']}
    assert {'--judge-command', '--batch-size', '--timeout', '--retries', '--fallback'} <= flags
