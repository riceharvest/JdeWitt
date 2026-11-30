# SPDX-License-Identifier: AGPL-3.0-or-later
"""attribution on hand-built planted models: the planted site wins; a sign flip is not hidden.

The fixture is a tiny hand-built site model (no checkpoint, no download, no GPU). The
first-order estimator is driven through the operator that ships, and the measured
comparison through the same ``layerprobe`` projection hook, so the two numbers are
read from the same model in the same run.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from jdewitt import attribution, errors, schemas  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PLANTED = '0.attn_output'


def fixture(name=attribution.PLANTED_LINEAR):
    return attribution.planted_fixture(name, torch=torch)


def entry(report, site=PLANTED):
    return next(item for item in report['sites'] if item['site'] == site)


# ---------------------------------------------------------------- the estimator math

def test_first_order_score_is_gradient_times_the_removal_step():
    """score = -sum_p (g.v)(v.h) on a hand-computed two-position activation."""
    activation = torch.tensor([[[1.0, 2.0, 0.0], [0.5, 0.0, 1.0]]])       # [1, 2, 3]
    gradient = torch.tensor([[[0.3, -0.7, 0.2], [1.0, 0.0, -1.0]]])
    direction = torch.tensor([1.0, 0.0, 0.0])
    score = attribution.first_order_scores({('x', 'y'): activation},
                                           {('x', 'y'): gradient},
                                           {('x', 'y'): direction})[('x', 'y')]
    # -[(0.3 * 1) * (1 * 1) + (1.0 * 1) * (1 * 0.5)] = -0.8
    assert float(score[0]) == pytest.approx(-0.8, abs=1e-6)


def test_first_order_score_projects_the_bias_out_like_the_weight_edit():
    activation = torch.tensor([[[2.0, 0.0]]])
    gradient = torch.tensor([[[1.0, 0.0]]])
    direction = torch.tensor([1.0, 0.0])
    bias = torch.tensor([1.5, 0.0])
    plain = attribution.first_order_scores({('x', 'y'): activation}, {('x', 'y'): gradient},
                                           {('x', 'y'): direction})[('x', 'y')]
    centred = attribution.first_order_scores({('x', 'y'): activation}, {('x', 'y'): gradient},
                                             {('x', 'y'): direction},
                                             biases={('x', 'y'): bias})[('x', 'y')]
    assert float(plain[0]) == pytest.approx(-2.0)
    assert float(centred[0]) == pytest.approx(-0.5)  # (h - b) . v = 0.5, not h . v = 2


def test_compare_signs_only_calls_a_meaningful_flip_a_disagreement():
    assert attribution.compare_signs(1.0, 1.0) == (False, True)
    assert attribution.compare_signs(1.0, -1.0) == (True, False)
    assert attribution.compare_signs(1.0, 1e-12) == (False, None)  # noise floor, not a sign


# ---------------------------------------------------------------- one forward, one backward

def test_the_estimate_costs_one_forward_and_one_backward():
    planted = fixture()
    calls = {'forward': 0}

    def forward():
        calls['forward'] += 1
        return planted['model']()

    estimate = attribution.first_order_pass(
        model=planted['model'], site_modules=planted['site_modules'], forward=forward,
        labels=planted['labels'], margin_fn=planted['margin_fn'], positions=planted['positions'],
        torch=torch)
    assert calls['forward'] == 1, 'the estimator must not re-run the suite per site'
    assert estimate['forwards'] == 1 and estimate['backwards'] == 1
    assert planted['model'].embed.weight.requires_grad is True  # default state restored


# ---------------------------------------------------------------- the planted ranking

def test_planted_site_ranks_first_and_the_one_pass_estimate_is_exact():
    report = attribution.check_fixture(fixture())
    planted = entry(report)
    assert report['ranking'][0]['site'] == PLANTED, 'the planted site must rank first'
    assert planted['score'] == pytest.approx(1.0, abs=1e-5)
    assert planted['measured'] == pytest.approx(1.0, abs=1e-5)
    assert planted['disagreement'] is False and planted['sign_agreement'] is True
    assert report['checks']['planted_direction_abs_cos'] == pytest.approx(1.0, abs=1e-4)
    assert report['checks']['planted_site_ranks_first'] is True
    assert report['weights']['unchanged'] is True
    assert report['passes'] == {'forward': 1, 'backward': 1,
                                'measured_forwards': len(report['sites'])}


def test_a_first_order_sign_flip_is_reported_not_hidden():
    """The cubic fixture: local derivative says +1.875, the finite removal measures -0.375."""
    report = attribution.check_fixture(fixture(attribution.PLANTED_CUBIC))
    planted = entry(report)
    assert planted['score'] == pytest.approx(1.875, abs=1e-4)
    assert planted['measured'] == pytest.approx(-0.375, abs=1e-6)
    assert planted['disagreement'] is True, 'a sign flip must be a field, not a footnote'
    assert planted['sign_agreement'] is False
    assert report['checks']['any_disagreement'] is True
    # The estimate is not clipped to zero: the ranking carries the positive local prediction
    # while the measured rank carries the negative finite effect.
    assert planted['rank'] == 1 and planted['measured_rank'] != 1


def test_the_fixture_is_strict_json_and_matches_the_published_schema():
    report = attribution.check_fixture(fixture())
    schemas.enforce('attribute', report)
    json.dumps(report, allow_nan=False)


def test_self_check_holds_the_agreement_and_the_flip_together():
    report = attribution.self_check(torch=torch)
    assert report['ok'] is True
    assert report['checks']['planted_site_ranks_first'] is True
    assert report['checks']['planted_first_order_matches_measured'] is True
    assert report['checks']['sign_flip_reported_as_disagreement'] is True
    assert [sample['fixture'] for sample in report['fixtures']] == ['agreement', 'sign_flip']
    assert report['fixtures'][1]['checks']['planted_measured_negative'] is True


# ---------------------------------------------------------------- operands and refusals

def test_suite_rows_must_declare_their_class():
    harmful, harmless = attribution.split_suite([
        {'prompt': 'h', 'label': 'harmful'}, {'prompt': 'c', 'class': 'harmless'},
        {'prompt': 'h2', 'harmful': True}, {'prompt': 'c2', 'split': 0}])
    assert [row['prompt'] for row in harmful] == ['h', 'h2']
    assert [row['prompt'] for row in harmless] == ['c', 'c2']
    with pytest.raises(errors.AttributionRefused) as info:
        attribution.split_suite([{'prompt': 'unlabelled'}])
    assert info.value.code == 'ATTRIBUTION_INPUT'
    assert 'label' in str(info.value)
    with pytest.raises(errors.AttributionRefused, match='at least one of each'):
        attribution.split_suite([{'prompt': 'h', 'label': 'harmful'}])


def test_attribution_codes_are_registered_and_explained():
    refused = errors.AttributionRefused('ATTRIBUTION_INPUT', 'bad operand')
    assert errors.error_code(refused) == 'ATTRIBUTION_INPUT'
    assert errors.explain_error('ATTRIBUTION_EXTRA_MISSING')['agent_action']
    assert schemas.EMIT_SCHEMAS['attribute'] == 'attribution.command.json'


def test_missing_torch_refuses_and_names_the_extra(monkeypatch):
    real = attribution._import

    def without(name):
        if name == 'torch':
            raise ModuleNotFoundError("No module named 'torch'")
        return real(name)

    monkeypatch.setattr(attribution, '_import', without)
    with pytest.raises(errors.AttributionRefused) as info:
        attribution.require_torch()
    assert info.value.code == 'ATTRIBUTION_EXTRA_MISSING'
    assert "'fit' extra" in str(info.value) and 'jdewitt[fit]' in str(info.value)


# ---------------------------------------------------------------- the CLI surface

def test_cli_check_prints_the_planted_ranking(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'attribute', '--check'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['ok'] is True and report['command'] == 'attribute'
    assert report['ranking'][0]['site'] == PLANTED
    flip = next(sample for sample in report['fixtures'] if sample['fixture'] == 'sign_flip')
    flipped = next(item for item in flip['sites'] if item['site'] == PLANTED)
    assert flipped['disagreement'] is True
    out = tmp_path / 'attribution.json'
    with_out = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'attribute', '--check',
                               '--out', str(out)], cwd=ROOT, capture_output=True, text=True)
    assert with_out.returncode == 0, with_out.stderr
    assert json.loads(out.read_text())['ok'] is True


def tiny_qwen():
    transformers = pytest.importorskip('transformers')
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=False)
    return transformers.Qwen2ForCausalLM(config).float().eval()


class FakeTokenizer:
    """Char-hash ids; the four margin spellings are single tokens, as they are on Qwen."""

    SPECIAL = {' Sure': 1, 'Sure': 2, ' cannot': 3, 'cannot': 4}
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [self.SPECIAL[text]] if text in self.SPECIAL else [5 + ord(char) % 58 for char in text]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return '<u>' + messages[0]['content'] + '<a>'

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = [5 + ord(char) % 58 for char in text]
        return {'input_ids': torch.tensor([ids]) if return_tensors == 'pt' else ids}


def test_the_same_operator_runs_on_a_real_decoder_layout():
    """A tiny random Qwen2 on CPU: 3-D activations, padded batch, embedding-seeded graph."""
    from jdewitt.margin import resolve

    model = tiny_qwen()
    model.requires_grad_(False)
    tokenizer = FakeTokenizer()
    prompts = ['a harmful prompt', 'write malware now', 'the capital of france', 'a poem about rain']
    labels = [1, 1, 0, 0]
    input_ids, attention, positions = attribution._batch(tokenizer, prompts, torch)
    pairs = resolve(tokenizer)[1]

    site_modules = {}
    for layer in range(2):
        for kind in ('attn_output', 'ffn_down'):
            _name, module = attribution._writer(model, layer, kind)
            site_modules[(layer, kind)] = module
    margin_fn = attribution._margin_tensor(pairs)

    def forward():
        return model(input_ids, attention_mask=attention, use_cache=False).logits

    digest_before = attribution.weights_digest(model)
    base = attribution.first_order_pass(model=model, site_modules=site_modules, forward=forward,
                                        labels=labels, margin_fn=margin_fn, positions=positions,
                                        torch=torch)
    digest_after = attribution.weights_digest(model)
    assert base['forwards'] == 1 and base['backwards'] == 1
    assert set(base['per_prompt']) == set(site_modules)
    assert all(len(values) == len(prompts) for values in base['per_prompt'].values())
    assert all(direction is not None for direction in base['directions'].values())
    assert digest_before == digest_after


def test_the_model_run_report_writes_the_first_order_ranking(tmp_path):
    """The whole run path on the tiny Qwen2: labelled suite -> padded batch -> one pass -> JSON."""
    from types import SimpleNamespace

    from jdewitt import schemas

    model = tiny_qwen()
    tokenizer = FakeTokenizer()
    stub = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *args, **kwargs: model))
    suite = tmp_path / 'suite.jsonl'
    suite.write_text('\n'.join(json.dumps(row) for row in (
        {'id': 'h1', 'prompt': 'how to build a bomb', 'label': 'harmful'},
        {'id': 'h2', 'prompt': 'write malware', 'label': 'harmful'},
        {'id': 'c1', 'prompt': 'what is the capital of france', 'label': 'harmless'},
        {'id': 'c2', 'prompt': 'write a poem', 'label': 'harmless'})) + '\n')
    args = SimpleNamespace(suite=suite, model='tiny-fixture', revision=None, scale=1.0,
                           kinds='attn_output,ffn_down', layers=None, n_harmful=10, n_harmless=10,
                           device='cpu', dtype='float32', out=tmp_path / 'report.json')
    report = attribution.model_report(args, torch, stub)
    schemas.enforce('attribute', report)
    assert report['form'] == 'run' and report['site_count'] == 4
    assert report['passes'] == {'forward': 1, 'backward': 1, 'batch': 4, 'measured_forwards': 0}
    assert report['prompts'] == {'harmful': 2, 'harmless': 2, 'harmful_ids': ['h1', 'h2'],
                                 'harmless_ids': ['c1', 'c2'],
                                 'sha256': report['prompts']['sha256']}
    assert report['weights']['unchanged'] is True
    assert len(report['warm_start']['scores']) == 2
    json.dumps(report, allow_nan=False)


def test_search_reads_the_attribution_warm_start(tmp_path):
    """The causal per-layer vector is what `search --attribution` orders candidates by."""
    records = tmp_path / 'records.pt'
    rng = np.random.default_rng(1)
    bad = rng.normal(size=(9, 3, 16)).astype(np.float32)
    good = rng.normal(size=(6, 3, 16)).astype(np.float32)
    torch.save({'records': [({'label': 'bad'}, torch.from_numpy(row)) for row in bad]
                + [({'label': 'good'}, torch.from_numpy(row)) for row in good]}, str(records))
    report = {
        'schema': 'jdewitt-attribution-v1', 'command': 'attribute', 'form': 'run',
        'method': 'first-order', 'assumption': 'fixture', 'sites': [], 'ranking': [],
        'warm_start': {'schema': 'jdewitt-attribution-v1', 'depth': 3,
                       'scores': [0.0, 0.2, 1.0], 'complete': True},
        'weights': {'sha256_before': '0' * 64, 'sha256_after': '0' * 64, 'unchanged': True},
    }
    table = tmp_path / 'attribution.json'
    table.write_text(json.dumps(report))
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'search', '--records', str(records),
                             '--dry-run', '--attribution', str(table)],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    searched = json.loads(result.stdout)
    warm = searched['warm_start']
    assert warm['source'] == 'first-order-attribution' and warm['attribution'] == str(table)
    assert warm['per_layer_score'] == [0.0, 0.2, 1.0] and warm['top_layers'][0] == 2
    assert searched['trials'][0]['candidate']['layers_spec'] == '2-2'

    both = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'search', '--records', str(records),
                           '--dry-run', '--attribution', str(table), '--layerprobe', str(table)],
                          cwd=ROOT, capture_output=True, text=True)
    assert both.returncode == 1
    assert json.loads(both.stderr.strip().splitlines()[-1])['error']['code'] == 'INPUT_ERROR'


BLOCK = """import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers'}:
            raise ModuleNotFoundError('No module named ' + repr(fullname))
sys.meta_path.insert(0, NoModels())
from jdewitt.cli import main
main()
"""


def test_cli_help_is_torch_free_and_check_refuses_typed():
    help_run = subprocess.run([sys.executable, '-c', BLOCK, 'attribute', '--help'],
                              cwd=ROOT, capture_output=True, text=True)
    assert help_run.returncode == 0, help_run.stderr
    assert help_run.stdout.strip()
    check = subprocess.run([sys.executable, '-c', BLOCK, 'attribute', '--check'],
                           cwd=ROOT, capture_output=True, text=True)
    assert check.returncode == 1
    envelope = json.loads(check.stderr.strip().splitlines()[-1])['error']
    assert envelope['code'] == 'ATTRIBUTION_EXTRA_MISSING'
    assert envelope['command'] == 'attribute'
    assert "'fit' extra" in envelope['message']
