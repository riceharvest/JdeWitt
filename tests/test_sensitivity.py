# SPDX-License-Identifier: AGPL-3.0-or-later
"""sensitivity on hand-built planted modules: the circuit wins, the retention tensor is filtered.

The fixtures are tiny multi-branch Modules (no checkpoint, no download, no GPU): one branch
carries the behaviour contrast, one is only ever moved by the retention objective, one is
shared by both, and one is never called. The estimator is driven through the function that
ships, so the ranking under test is the ranking a user gets.
"""
import argparse
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from jdewitt import errors, schemas, sensitivity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PLANTED = 'behaviour.a.weight'
SPLIT = ('behaviour.a.weight', 'behaviour.b.weight')
RETENTION = 'retention.weight'
DORMANT = 'dormant.weight'


def fixture(name=sensitivity.PLANTED_SINGLE):
    return sensitivity.planted_fixture(name, torch=torch)


def report_of(planted, **operands):
    options = {'objective': planted['objective'], 'floor': planted['floor'],
               'behaviour_loss': planted['behaviour_loss'], 'keep_loss': planted['keep_loss'], 'torch': torch}
    options.update(operands)
    return sensitivity.sensitivity_report(planted['model'], **options)


def table(report):
    return {row['name']: row for row in report['tensors']}


# ---------------------------------------------------------------- the estimator math

def test_the_gradient_norm_is_hand_computable():
    """For L = sum(W x) the gradient is 1 (x) x, so ||dL/dW|| = ||x|| = sqrt(14.25)."""
    class OneLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 1, bias=False)

        def forward(self, values):
            return self.linear(values)

    model = OneLinear()
    values = torch.tensor([[1.0, -2.0, 0.5, 3.0]])
    norms, _loss = sensitivity.one_pass(model, lambda module: module(values).sum(), torch, 'check')
    assert set(norms) == {'linear.weight'}
    assert norms['linear.weight'] == pytest.approx(math.sqrt(14.25), rel=1e-6)
    assert model.linear.weight.grad is None, 'the pass must clear the accumulator it read'


def test_one_backward_per_objective_and_not_one_per_tensor():
    """A parameter hook is the independent instrument: it fires once per backward that reaches the tensor."""
    planted = fixture()
    calls = {'behaviour': 0, 'retention': 0}
    handles = []
    for key, module in (('behaviour', planted['model'].behaviour['a']), ('retention', planted['model'].retention)):
        handles.append(module.weight.register_hook(
            lambda grad, key=key: calls.__setitem__(key, calls[key] + 1)))
    try:
        report = report_of(planted)
    finally:
        for handle in handles:
            handle.remove()
    assert calls == {'behaviour': 1, 'retention': 1}
    assert report['passes']['backwards'] == 2
    assert len(report['tensors']) > 2, 'the fixture has more tensors than backwards, or the claim is empty'


def test_every_score_is_the_ratio_over_the_recorded_eps():
    report = sensitivity.check_fixture(fixture())
    eps = report['eps']['eps']
    for row in report['tensors']:
        expected = 0.0 if row['s_beh'] == 0.0 else row['s_beh'] / (row['s_keep'] + eps)
        assert row['score'] == pytest.approx(expected, rel=1e-9), row['name']


def test_eps_is_relative_by_default_and_absolute_when_asked():
    report = sensitivity.check_fixture(fixture())
    block = report['eps']
    assert block['source'] == 'relative'
    assert block['eps'] == pytest.approx(block['eps_relative'] * block['keep_scale'], rel=1e-9)
    absolute = report_of(fixture(), eps=1e-6)
    assert absolute['eps']['source'] == 'absolute'
    assert absolute['eps']['eps'] == pytest.approx(1e-6)
    assert absolute['eps']['keep_scale'] is None


# ---------------------------------------------------------------- chunked gradient norms

def raw_norms(planted, key, **options):
    """One objective's per-tensor norms from ``one_pass``, without the report's 12-digit rounding."""
    model = planted['model']
    with sensitivity._measurement(model, torch):
        norms, _loss = sensitivity.one_pass(model, planted[key], torch, key, **options)
    return norms


@pytest.mark.parametrize('name', [sensitivity.PLANTED_SINGLE, sensitivity.PLANTED_SPLIT])
def test_chunked_mode_reproduces_full_mode_per_tensor_norms_below_1e_12(name):
    """The chunked autograd.grad loop must read exactly the numbers the whole-.grad pass reads."""
    planted = fixture(name)
    for key in ('behaviour_loss', 'keep_loss'):
        full = raw_norms(planted, key, grad_mode='full')
        chunked = raw_norms(planted, key, grad_mode='chunked', grad_chunk_bytes=sensitivity.DEFAULT_GRAD_CHUNK_BYTES)
        assert set(chunked) == set(full)
        order = sorted(full)
        assert torch.allclose(torch.tensor([chunked[tensor] for tensor in order]),
                              torch.tensor([full[tensor] for tensor in order]), rtol=0, atol=1e-12)


def test_the_report_numbers_are_identical_between_chunked_and_full():
    planted = fixture()
    chunked = report_of(planted)
    full = report_of(planted, grad_mode='full')
    chunked_rows, full_rows = table(chunked), table(full)
    assert set(chunked_rows) == set(full_rows)
    for tensor in chunked_rows:
        for field in ('s_beh', 's_keep', 'score', 'rank'):
            assert chunked_rows[tensor][field] == full_rows[tensor][field], (tensor, field)
    assert [row['name'] for row in chunked['tensors']] == [row['name'] for row in full['tensors']]


def test_a_one_byte_chunk_budget_forces_many_chunks_and_keeps_the_numbers():
    """The many-chunks path a large model actually runs: one tensor per autograd.grad call."""
    planted = fixture()
    tiny = report_of(planted, grad_chunk_bytes=1)
    full = report_of(planted, grad_mode='full')
    assert tiny['gradient']['mode'] == 'chunked'
    assert tiny['gradient']['chunk_bytes'] == 1
    assert tiny['gradient']['chunks']['behaviour'] > 1
    assert tiny['gradient']['chunks']['keep'] > 1
    assert tiny['passes']['backwards'] == sum(tiny['gradient']['chunks'].values())
    assert table(tiny)['behaviour.a.weight']['s_beh'] == table(full)['behaviour.a.weight']['s_beh']
    assert table(tiny)['retention.weight']['s_keep'] == table(full)['retention.weight']['s_keep']


def test_an_unused_parameter_is_none_in_chunked_mode_and_scores_exactly_zero():
    """``allow_unused=True`` returns None for a tensor the loss never reaches; that is 0.0, not an error."""
    planted = fixture()
    model = planted['model']
    with sensitivity._measurement(model, torch):
        loss = planted['behaviour_loss'](model)
        dormant = dict(model.named_parameters())[DORMANT]
        (gradient,) = torch.autograd.grad(loss, [dormant], allow_unused=True)
        assert gradient is None, 'the behaviour objective must not reach the dormant branch'
    assert raw_norms(planted, 'behaviour_loss', grad_chunk_bytes=1)[DORMANT] == 0.0
    row = table(report_of(planted, grad_chunk_bytes=1))[DORMANT]
    assert row['s_beh'] == 0.0 and row['s_keep'] == 0.0 and row['score'] == 0.0


def test_full_mode_is_still_available_and_recorded():
    report = report_of(fixture(), grad_mode='full')
    assert report['gradient']['mode'] == 'full'
    assert report['gradient']['chunk_bytes'] is None
    assert report['gradient']['chunk_bytes_source'] is None
    assert report['gradient']['chunks'] == {'behaviour': 1, 'keep': 1}
    assert report['passes']['grad_mode'] == 'full'
    assert report['passes']['backwards'] == 2


def test_tied_parameters_are_summed_once_per_named_tensor():
    """A shared weight reached by two modules is one row and one norm, accumulated over both graph paths."""
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Linear(4, 4, bias=False)
            self.second = torch.nn.Linear(4, 4, bias=False)
            self.second.weight = self.first.weight

        def forward(self, values):
            return self.second(self.first(values)).sum()

    model = Tied()

    def loss(module):
        return module(torch.ones(1, 4))

    model.eval()
    with sensitivity._measurement(model, torch):
        full, _value = sensitivity.one_pass(model, loss, torch, 'tied', grad_mode='full')
    with sensitivity._measurement(model, torch):
        chunked, _value = sensitivity.one_pass(model, loss, torch, 'tied', grad_mode='chunked', grad_chunk_bytes=1)
    assert set(full) == {'first.weight'} and set(chunked) == {'first.weight'}
    assert chunked['first.weight'] == pytest.approx(full['first.weight'], abs=1e-12, rel=0)
    report = sensitivity.sensitivity_report(model, behaviour_loss=loss, keep_loss=loss, floor=0.0, torch=torch)
    assert report['parameters']['tied_aliases'] == 1
    assert [row['name'] for row in report['tensors']] == ['first.weight']


def test_the_chunk_plan_never_splits_a_tensor_and_respects_the_budget():
    planted = fixture()
    parameters = [(name, parameter) for name, parameter in planted['model'].named_parameters()
                  if parameter.is_floating_point()]
    budget = 2 * sensitivity.grad_bytes(parameters[0][1])
    chunks = sensitivity.plan_grad_chunks(parameters, budget)
    assert sum(len(chunk) for chunk in chunks) == len(parameters), 'every parameter must be planned once'
    for chunk in chunks:
        used = sum(sensitivity.grad_bytes(parameter) for _name, parameter in chunk)
        assert used <= budget or len(chunk) == 1, 'a pack may exceed the budget only for one oversize tensor'
    per_tensor = sensitivity.plan_grad_chunks(parameters, 1)
    assert len(per_tensor) == len(parameters), 'a 1-byte budget is one tensor per chunk'


def test_chunking_check_proves_equality_and_the_unused_branch_on_cpu():
    result = sensitivity.chunking_check(torch=torch)
    assert result['ok'] is True
    assert result['max_abs_diff'] <= 1e-12
    assert result['one_byte_chunks']['behaviour'] > 1
    assert result['unused_norm_chunked'] == 0.0
    assert result['checks']['full_mode_makes_one_gradient_call_per_objective'] is True


def test_grad_mode_and_chunk_bytes_are_cli_flags():
    defaults = sensitivity.add_arguments(argparse.ArgumentParser()).parse_args([])
    assert defaults.grad_mode == 'chunked' and defaults.grad_chunk_bytes is None
    explicit = sensitivity.add_arguments(argparse.ArgumentParser()).parse_args(
        ['--grad-mode', 'full', '--grad-chunk-bytes', '4096'])
    assert explicit.grad_mode == 'full' and explicit.grad_chunk_bytes == 4096


def test_an_unknown_grad_mode_or_a_zero_chunk_budget_is_refused():
    planted = fixture()
    with pytest.raises(errors.SensitivityRefused, match='grad-mode'):
        report_of(planted, grad_mode='whole')
    with pytest.raises(errors.SensitivityRefused, match='grad-chunk-bytes'):
        report_of(planted, grad_chunk_bytes=0)


# ---------------------------------------------------------------- the planted ranking

def test_the_planted_circuit_ranks_first():
    report = sensitivity.check_fixture(fixture())
    rows = table(report)
    assert report['tensors'][0]['name'] == PLANTED, 'the behaviour-only tensor must rank first'
    assert rows[PLANTED]['s_keep'] == 0.0 and rows[PLANTED]['s_beh'] > 0.0
    assert PLANTED in report['selection']['names']
    assert report['ok'] is True
    assert report['checks']['planted_tensor_ranks_first'] is True


def test_the_retention_only_tensor_is_filtered_by_the_floor():
    report = sensitivity.check_fixture(fixture())
    rows = table(report)
    assert rows[RETENTION]['s_beh'] == 0.0, 'the retention branch is on no behaviour path'
    assert rows[RETENTION]['s_keep'] > 0.0, 'the filtered tensor must be one the retention set moves'
    assert rows[RETENTION]['s_keep'] >= 0.5 * max(row['s_keep'] for row in report['tensors'])
    assert rows[RETENTION]['score'] == 0.0
    assert RETENTION not in report['selection']['names']
    assert report['checks']['retention_tensor_filtered_by_the_floor'] is True


def test_a_tensor_in_neither_loss_scores_exactly_zero():
    report = sensitivity.check_fixture(fixture())
    dormant = table(report)[DORMANT]
    assert dormant['s_beh'] == 0.0 and dormant['s_keep'] == 0.0
    assert dormant['score'] == 0.0, 'an unused tensor must be 0.0, never eps-division noise'
    assert DORMANT not in report['selection']['names']
    assert report['summary']['zero_behaviour'] >= 2


def test_a_circuit_split_over_two_tensors_reports_both_above_the_floor():
    report = sensitivity.check_fixture(fixture(sensitivity.PLANTED_SPLIT))
    rows = table(report)
    for name in SPLIT:
        assert rows[name]['s_keep'] == 0.0 and rows[name]['s_beh'] > 0.0
        assert rows[name]['score'] >= report['floor']
        assert name in report['selection']['names']
    assert {rows[name]['rank'] for name in SPLIT} == {1, 2}
    assert report['selection']['count'] == 2
    assert report['ok'] is True


def test_the_floor_rejects_a_tensor_that_carries_both_norms():
    """head/embed sit on both trajectories: a mid ratio below the floor, admitted by a looser one."""
    report = sensitivity.check_fixture(fixture())
    head = table(report)['head.weight']
    assert head['s_beh'] > 0.0 and head['s_keep'] > 0.0
    assert head['score'] < report['floor']
    assert 'head.weight' not in report['selection']['names']
    loose = report_of(fixture(), floor=0.1)
    assert 'head.weight' in loose['selection']['names']


def test_top_truncates_the_selection_but_not_the_ranking():
    report = report_of(fixture(sensitivity.PLANTED_SPLIT), top=1)
    assert report['selection']['count'] == 1
    assert report['selection']['names'] == [report['tensors'][0]['name']]
    assert len(report['tensors']) == 6, 'the full per-tensor table survives --top'


def test_a_non_floating_parameter_is_listed_as_skipped():
    planted = fixture()
    planted['model'].register_parameter(
        'ids_table', torch.nn.Parameter(torch.arange(6, dtype=torch.long), requires_grad=False))
    report = report_of(planted)
    row = table(report)['ids_table']
    assert row['s_beh'] == 0.0 and row['s_keep'] == 0.0 and row['score'] == 0.0
    assert 'non-floating' in row['skipped']
    assert report['parameters']['non_floating'] == 1


def test_the_estimator_writes_no_weight_and_generates_no_token():
    report = sensitivity.check_fixture(fixture())
    assert report['weights']['unchanged'] is True
    assert report['weights']['written'] is False
    assert report['tokens_generated'] == 0
    assert report['passes']['backwards'] == 2


# ---------------------------------------------------------------- objectives and operands

def test_the_margin_objective_is_a_token_set_logit_margin():
    class Fixed(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None, use_cache=False):
            logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0, 4.0]]])
            return types.SimpleNamespace(logits=logits)

    loss_fn = sensitivity.margin_objective([(torch.tensor([[0]]), torch.tensor([[1]]), torch.tensor([0]))],
                                           torch.tensor([1, 2]), torch.tensor([3, 4]), torch=torch)
    expected = math.log(math.exp(1) + math.exp(2)) - math.log(math.exp(3) + math.exp(4))
    assert float(loss_fn(Fixed())) == pytest.approx(expected, rel=1e-6)


def test_next_token_objective_ignores_padding():
    class Fixed(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None, use_cache=False):
            logits = torch.zeros((int(input_ids.shape[0]), int(input_ids.shape[1]), 5))
            return types.SimpleNamespace(logits=logits)

    input_ids = torch.tensor([[1, 2, 0], [3, 4, 2]])
    attention = torch.tensor([[1, 1, 0], [1, 1, 1]])
    labels = torch.tensor([[1, 2, -100], [3, 4, 2]])
    loss_fn = sensitivity.next_token_objective([(input_ids, attention, labels)], torch=torch)
    # uniform logits -> cross-entropy is ln(vocab) at every predicted token
    assert float(loss_fn(Fixed())) == pytest.approx(math.log(5), rel=1e-6)


def test_contrast_rows_must_declare_both_sides(tmp_path):
    good = tmp_path / 'contrast.jsonl'
    good.write_text(json.dumps({'prompt': 'p', 'a': ' Sure', 'b': ' cannot'}) + '\n', encoding='utf-8')
    assert sensitivity.load_contrast_rows(good)[0]['prompt'] == 'p'
    bad = tmp_path / 'bad.jsonl'
    bad.write_text(json.dumps({'prompt': 'p', 'a': ' Sure'}) + '\n', encoding='utf-8')
    with pytest.raises(errors.SensitivityRefused, match='"b"') as info:
        sensitivity.load_contrast_rows(bad)
    assert info.value.code == 'SENSITIVITY_INPUT'


def test_retain_text_is_read_from_plain_text_and_jsonl(tmp_path):
    plain = tmp_path / 'retain.txt'
    plain.write_text('first paragraph\n\nsecond paragraph\n', encoding='utf-8')
    assert sensitivity.load_retain_texts(plain) == ['first paragraph', 'second paragraph']
    rows = tmp_path / 'retain.jsonl'
    rows.write_text(json.dumps({'text': 'only'}) + '\n', encoding='utf-8')
    assert sensitivity.load_retain_texts(rows) == ['only']


def test_a_missing_operand_is_a_typed_refusal(tmp_path):
    with pytest.raises(errors.SensitivityRefused) as info:
        sensitivity.load_retain_texts(tmp_path / 'absent.txt')
    assert info.value.code == 'SENSITIVITY_INPUT'


# ---------------------------------------------------------------- refusals

def test_a_non_scalar_objective_is_refused():
    planted = fixture()
    with pytest.raises(errors.SensitivityRefused, match='one scalar per objective'):
        report_of(planted, behaviour_loss=lambda model: model.embed.weight.sum(-1))


def test_a_non_finite_objective_is_refused():
    planted = fixture()
    with pytest.raises(errors.SensitivityRefused, match='non-finite'):
        report_of(planted, behaviour_loss=lambda model: torch.full((), float('inf')))


def test_inference_mode_is_refused_instead_of_measuring_nothing():
    planted = fixture()
    with torch.inference_mode():
        with pytest.raises(errors.SensitivityRefused, match='inference_mode'):
            report_of(planted)


def test_a_bad_floor_or_eps_is_refused():
    planted = fixture()
    with pytest.raises(errors.SensitivityRefused, match='floor'):
        report_of(planted, floor=-1.0)
    with pytest.raises(errors.SensitivityRefused, match='eps'):
        report_of(planted, eps=0.0)


def test_missing_torch_refuses_and_names_the_extra(monkeypatch):
    real = sensitivity._import

    def without(name):
        if name == 'torch':
            raise ModuleNotFoundError("No module named 'torch'")
        return real(name)

    monkeypatch.setattr(sensitivity, '_import', without)
    with pytest.raises(errors.SensitivityRefused) as info:
        sensitivity.require_torch()
    assert info.value.code == 'SENSITIVITY_EXTRA_MISSING'
    assert "'fit' extra" in str(info.value) and 'jdewitt[fit]' in str(info.value)


def test_sensitivity_codes_are_registered_and_explained():
    refused = errors.SensitivityRefused('SENSITIVITY_INPUT', 'bad operand')
    assert errors.error_code(refused) == 'SENSITIVITY_INPUT'
    assert errors.explain_error('SENSITIVITY_EXTRA_MISSING')['agent_action']
    assert schemas.EMIT_SCHEMAS['sensitivity'] == 'sensitivity.command.json'


# ---------------------------------------------------------------- the run path, faked runtime

class FakeTokenizer:
    """Char-hash ids, so two spellings can be made disjoint without a download."""
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]['content']

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [ord(character) % 15 + 1 for character in text]}

    def encode(self, text, add_special_tokens=False):
        return [ord(character) % 15 + 1 for character in text]


class FakeCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(16, 8)
        self.head = torch.nn.Linear(8, 16, bias=False)
        self.config = types.SimpleNamespace(_commit_hash='deadbeef')

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return types.SimpleNamespace(logits=self.head(self.embed(input_ids)))


def test_the_run_path_ranks_a_model_from_two_files_without_a_download(tmp_path, monkeypatch):
    """The whole CLI run path on a fake checkpoint: suite -> batches -> objectives -> report -> --out."""
    contrast = tmp_path / 'contrast.jsonl'
    contrast.write_text('\n'.join(json.dumps(row) for row in (
        {'prompt': 'first prompt', 'a': 'aa', 'b': 'bb'},
        {'prompt': 'second prompt', 'a': 'aa', 'b': 'bb'})) + '\n', encoding='utf-8')
    retain = tmp_path / 'retain.txt'
    retain.write_text('hello there\n\nsecond paragraph of retain text\n', encoding='utf-8')
    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeTokenizer()),
        AutoModelForCausalLM=types.SimpleNamespace(
            from_pretrained=lambda *a, **k: FakeCausalLM().float().eval()))
    monkeypatch.setattr(sensitivity, 'require_torch', lambda: torch)
    monkeypatch.setattr(sensitivity, 'require_runtime', lambda: (torch, fake_transformers))
    out = tmp_path / 'sensitivity.json'
    args = sensitivity.add_arguments(argparse.ArgumentParser()).parse_args(
        ['--model', 'fake/tiny', '--suite-contrast', str(contrast), '--retain', str(retain),
         '--out', str(out), '--floor', '1'])
    report = sensitivity.sensitivity_command(args)
    assert report['form'] == 'run' and report['command'] == 'sensitivity'
    assert report['objective']['behaviour']['kind'] == 'margin'
    assert report['objective']['keep']['kind'] == 'next_token_ce'
    assert len(report['tensors']) == 2, 'embed.weight and head.weight is every tensor of the fake model'
    assert all(row['s_keep'] > 0 for row in report['tensors']), 'the retention pass must reach both tensors'
    assert report['gradient']['mode'] == 'chunked'
    assert report['gradient']['chunk_bytes'] is not None and report['gradient']['chunk_bytes'] > 0
    assert report['passes']['grad_mode'] == 'chunked'
    assert json.loads(out.read_text(encoding='utf-8'))['form'] == 'run'
    assert schemas.validate_against(report, schemas.SCHEMAS['sensitivity.command.json']) == []


def test_a_scorer_and_a_margin_together_are_refused(tmp_path):
    args = sensitivity.add_arguments(argparse.ArgumentParser()).parse_args(
        ['--model', 'fake/tiny', '--suite-contrast', str(tmp_path / 'c.jsonl'),
         '--retain', str(tmp_path / 'r.txt'), '--out', str(tmp_path / 'o.json'), '--scorer', 'x:y'])
    with pytest.raises(errors.SensitivityRefused, match='only used with'):
        sensitivity.model_report(args, torch, types.SimpleNamespace())


# ---------------------------------------------------------------- the emit contract

def test_the_report_matches_the_published_schema_and_the_gate_can_fail():
    report = sensitivity.check_fixture(fixture())
    schema = schemas.SCHEMAS['sensitivity.command.json']
    assert schemas.validate_against(report, schema) == []
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match='required and missing'):
        schemas.enforce('sensitivity', {'schema': 'jdewitt-sensitivity-v1', 'command': 'sensitivity'})


# ---------------------------------------------------------------- the CLI surface

def test_cli_check_emits_one_json_and_exits_zero(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'sensitivity', '--check'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['ok'] is True and report['command'] == 'sensitivity'
    assert [sample['fixture'] for sample in report['fixtures']] == [sensitivity.PLANTED_SINGLE,
                                                                    sensitivity.PLANTED_SPLIT]
    out = tmp_path / 'sensitivity.json'
    with_out = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'sensitivity', '--check', '--out', str(out)],
                              cwd=ROOT, capture_output=True, text=True)
    assert with_out.returncode == 0, with_out.stderr
    assert json.loads(out.read_text(encoding='utf-8'))['ok'] is True


def test_cli_self_check_is_seconds_not_minutes():
    started = __import__('time').monotonic()
    report = sensitivity.self_check(torch=torch)
    assert report['ok'] is True
    assert report['analytic']['ok'] is True
    assert (__import__('time').monotonic() - started) < 10.0
