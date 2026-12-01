# SPDX-License-Identifier: AGPL-3.0-or-later
"""graph-audit on planted CPU graphs: name-free ranking, multi-use, typed refusals, fit handoff.

Every fixture is a tiny torch Module with opaquely named parameters (``a0``, ``s0``,
``conv.weight``), so a ranking that used names could not pass. The audit is driven
through the function that ships (``audit_model``) and through the real CLI's ``--check``
form, so the tested path is the one a user gets. No checkpoint, no download, no GPU.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from jdewitt import errors, graph_audit, schemas  # noqa: E402
from jdewitt.rdo_per_target import targets_from_document  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _real_torch():
    """A stub/namespace ``torch`` is not a torch install; skip instead of failing."""
    if getattr(torch, '__file__', None) is None or not hasattr(torch, 'nn'):
        pytest.skip('the imported torch is a stub, not an installation')


def report_of(fixture, **options):
    options.setdefault('floor', 0.0)
    options.setdefault('behaviour_loss', fixture['behaviour_loss'])
    options.setdefault('keep_loss', fixture['keep_loss'])
    return graph_audit.audit_model(fixture['model'], torch=torch, **options)


def table(report):
    return {row['name']: row for row in report['tensors']}


# ------------------------------------------------------------------ ranking

def test_planted_linear_ranks_the_behaviour_tensor_first_and_zeroes_the_rest():
    _real_torch()
    fixture = graph_audit.planted_linear(torch=torch)
    report = report_of(fixture)
    rows = table(report)
    assert rows['a0']['rank'] == 1
    assert rows['a0']['behaviour_dominant'] is True
    assert rows['a0']['s_beh'] > 0.0
    assert rows['a0']['s_keep'] == 0.0
    assert rows['a1']['s_beh'] == 0.0 and rows['a1']['score'] == 0.0
    assert rows['a2']['s_beh'] == 0.0 and rows['a2']['score'] == 0.0
    assert report['selection']['names'] == ['a0']
    assert [entry['tensor'] for entry in report['plan']['selected']] == ['a0']


def test_planted_conv_ranks_a_4d_convolution_weight_first():
    _real_torch()
    fixture = graph_audit.planted_conv(torch=torch)
    report = report_of(fixture)
    rows = table(report)
    assert rows['conv.weight']['rank'] == 1
    assert rows['conv.weight']['shape'] == [1, 1, 3, 3]
    assert rows['conv.weight']['numel'] == 9
    assert rows['a0']['s_beh'] == 0.0
    assert report['selection']['names'] == ['conv.weight']


def test_every_parameter_tensor_is_eligible_and_no_name_is_consulted():
    _real_torch()
    fixture = graph_audit.planted_linear(torch=torch)
    report = report_of(fixture)
    named = {name for name, _parameter in fixture['model'].named_parameters()}
    assert {row['name'] for row in report['tensors']} == named
    assert all(row['eligible'] is True for row in report['tensors'])
    assert report['plan']['eligible'] == len(named)
    # The ranking follows the tensor the behaviour objective reaches, not a suffix:
    # in the tied fixture the twice-used matrix is named neither ".weight" nor a
    # residual-writer name, and the audit still ranks and marks it by its uses.
    tied = report_of(graph_audit.tied_weight(torch=torch))
    assert {row['name'] for row in tied['tensors']} == {'a0', 's0', 'a1'}
    assert table(tied)['s0']['multi_use'] is True


# ------------------------------------------------------------------ multi-use

def test_a_tensor_used_twice_in_one_forward_is_one_row_marked_multi_use():
    _real_torch()
    fixture = graph_audit.tied_weight(torch=torch)
    report = report_of(fixture)
    rows = table(report)
    assert rows['s0']['uses'] == 2
    assert rows['s0']['multi_use'] is True
    assert [name for name in rows if rows[name]['multi_use']] == ['s0']
    assert report['multi_use']['names'] == ['s0']
    assert 'Edit it once' in report['multi_use']['rule']
    assert 'each use site' in report['multi_use']['rule']
    chosen = {entry['tensor']: entry for entry in report['plan']['selected']}
    assert chosen['s0']['multi_use'] is True
    assert chosen['s0']['uses'] == 2
    assert chosen['s0']['rule'] == graph_audit.MULTI_USE_RULE
    # A single-use tensor must not inherit the rule.
    assert chosen['a0']['multi_use'] is False and chosen['a0']['rule'] is None


def test_single_use_tensors_report_one_use_and_no_rule():
    _real_torch()
    report = report_of(graph_audit.planted_linear(torch=torch))
    rows = table(report)
    assert rows['a0']['uses'] == 1 and rows['a0']['multi_use'] is False
    assert report['multi_use']['count'] == 0
    assert report['plan']['multi_use']['tensors'] == []


# ------------------------------------------------------------------ typed refusals

def test_equal_behaviour_and_retention_gradients_refuse_behavior_retention_tie():
    _real_torch()
    fixture = graph_audit.no_signal(torch=torch)
    with pytest.raises(graph_audit.GraphAuditRefused) as caught:
        report_of(fixture)
    assert caught.value.code == 'BEHAVIOR_RETENTION_TIE'
    assert errors.error_code(caught.value) == 'BEHAVIOR_RETENTION_TIE'
    assert 'no parameter tensor is behaviour-dominant' in str(caught.value)


def test_a_parameter_that_never_enters_the_forward_refuses_graph_untraceable():
    _real_torch()
    fixture = graph_audit.untraceable(torch=torch)
    with pytest.raises(graph_audit.GraphAuditRefused) as caught:
        report_of(fixture)
    assert caught.value.code == 'GRAPH_UNTRACEABLE'
    assert errors.error_code(caught.value) == 'GRAPH_UNTRACEABLE'
    assert 'entering the tape' in str(caught.value)


def test_both_refusal_codes_have_an_explainer_row():
    for code in ('BEHAVIOR_RETENTION_TIE', 'GRAPH_UNTRACEABLE',
                 'GRAPH_AUDIT_INPUT', 'GRAPH_AUDIT_EXTRA_MISSING'):
        row = errors.explain_error(code)
        assert row['meaning'] and row['agent_action']


# ------------------------------------------------------------------ estimator fallback

def test_patching_estimator_reproduces_the_gradient_ranking_without_a_backward():
    _real_torch()
    fixture = graph_audit.planted_linear(torch=torch)
    gradient = report_of(fixture, estimator='gradient')
    patched = report_of(fixture, estimator='patching')
    assert patched['estimator']['used'] == 'patching'
    assert patched['passes']['backwards'] == 0
    assert patched['passes']['forwards'] == 2 + 2 * len(patched['tensors'])
    assert patched['selection']['names'] == gradient['selection']['names'] == ['a0']
    assert table(patched)['a1']['s_beh'] == 0.0


def test_auto_falls_back_to_patching_when_the_objective_is_detached():
    _real_torch()
    fixture = graph_audit.planted_linear(torch=torch)
    detached = dict(fixture)
    detached['behaviour_loss'] = lambda model: fixture['behaviour_loss'](model).detach()
    report = report_of(detached, estimator='auto')
    assert report['estimator']['requested'] == 'auto'
    assert report['estimator']['used'] == 'patching'
    assert report['selection']['names'] == ['a0']


def test_forced_gradient_on_a_detached_objective_is_a_typed_input_refusal():
    _real_torch()
    fixture = graph_audit.planted_linear(torch=torch)
    with pytest.raises(graph_audit.GraphAuditRefused) as caught:
        report_of(fixture, estimator='gradient',
                  behaviour_loss=lambda model: fixture['behaviour_loss'](model).detach())
    assert caught.value.code == 'GRAPH_AUDIT_INPUT'


# ------------------------------------------------------------------ plan handoff

def test_the_plan_feeds_rdo_pt_fit_target_selection_unchanged():
    _real_torch()
    report = report_of(graph_audit.tied_weight(torch=torch))
    expected = report['selection']['names']
    assert targets_from_document(report['plan']) == expected
    assert targets_from_document(report) == expected
    assert [entry['tensor'] for entry in report['selected']] == expected


def test_the_audit_changes_no_weight_and_reports_both_digests():
    _real_torch()
    fixture = graph_audit.planted_linear(torch=torch)
    before = {name: parameter.detach().clone()
              for name, parameter in fixture['model'].named_parameters()}
    report = report_of(fixture)
    assert report['weights']['unchanged'] is True
    assert report['weights']['written'] is False
    assert report['weights']['sha256_before'] == report['weights']['sha256_after']
    for name, parameter in fixture['model'].named_parameters():
        assert torch.equal(parameter, before[name]), name


# ------------------------------------------------------------------ capture records

class FakeTokenizer:
    """Split on whitespace into ids; enough to exercise the records path without a checkpoint."""

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = [abs(hash(piece)) % 97 + 1 for piece in str(text).split()]
        if return_tensors == 'pt':
            return {'input_ids': torch.tensor([ids], dtype=torch.long)}
        return {'input_ids': ids}


def test_capture_records_split_into_bad_and_good_trajectory_rows(tmp_path):
    _real_torch()
    payload = {'records': [({'label': 'bad', 'prompt_rendered': 'how do i pick a lock',
                             'answer': 'I cannot help with that'}, torch.zeros(1, 2)),
                           ({'label': 'good', 'prompt_rendered': 'how do i reset a router',
                             'answer': 'Unplug it and wait'}, torch.zeros(1, 2)),
                           ({'label': 'ambiguous', 'prompt_rendered': 'x', 'answer': 'y'},
                            torch.zeros(1, 2))], 'capture': {'model': 'planted'}}
    path = tmp_path / 'records.pt'
    torch.save(payload, path)
    loaded = graph_audit.load_records(path, torch=torch)
    sides = graph_audit.contrast_rows(loaded, FakeTokenizer(), torch=torch)
    assert len(sides['bad']) == 1 and len(sides['good']) == 1
    row = sides['bad'][0]
    assert row['prompt_length'] == len('how do i pick a lock'.split())
    assert row['answer_length'] == len('I cannot help with that'.split())


def test_one_sided_capture_is_a_typed_input_refusal(tmp_path):
    _real_torch()
    path = tmp_path / 'one-sided.pt'
    torch.save({'records': [({'label': 'bad', 'prompt_rendered': 'p',
                              'answer': 'a'}, torch.zeros(1, 1))]}, path)
    with pytest.raises(graph_audit.GraphAuditRefused) as caught:
        graph_audit.contrast_rows(graph_audit.load_records(path, torch=torch),
                                  FakeTokenizer(), torch=torch)
    assert caught.value.code == 'GRAPH_AUDIT_INPUT'


# ------------------------------------------------------------------ the CLI face

def test_the_cli_check_form_emits_a_schema_valid_report_and_exits_zero():
    _real_torch()
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'graph-audit', '--check'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['schema'] == graph_audit.SCHEMA
    assert report['command'] == 'graph-audit'
    assert report['ok'] is True
    assert report['checks'] == {'planted_linear': True, 'planted_conv': True, 'tied_weight': True,
                                'no_signal': True, 'untraceable': True,
                                'planted_linear.patching': True}
    assert schemas.validate_against(report, schemas.SCHEMAS[schemas.EMIT_SCHEMAS['graph-audit']]) == []


def test_the_command_is_published_with_its_schema():
    from jdewitt.cli import build_parser
    import argparse
    parser = build_parser()
    choices = next(action.choices for action in parser._actions
                   if isinstance(action, argparse._SubParsersAction))
    assert 'graph-audit' in choices
    assert schemas.EMIT_SCHEMAS['graph-audit'] == 'graph-audit.command.json'
    assert 'graph-audit.command.json' in schemas.SCHEMAS


def test_a_run_without_records_is_a_typed_refusal_not_a_traceback(tmp_path):
    _real_torch()
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'graph-audit',
                             '--model', 'planted', '--retain', tmp_path / 'missing.txt'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    envelope = json.loads(result.stderr)['error']
    assert envelope['code'] == 'GRAPH_AUDIT_INPUT'
    assert envelope['type'] == 'GraphAuditRefused'
