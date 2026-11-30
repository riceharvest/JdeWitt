"""Seam geometry and stack-prefix discovery (unified/multimodal checkpoints).

Gemma4UnifiedConfig keeps the decoder geometry on ``text_config`` and nests the
decoder under ``model.language_model``; a flat read raised AttributeError and a
hardcoded prefix resolved zero writeback tensors.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from jdewitt.rdo_per_target import geometry_value, stack_prefix


def test_geometry_reads_a_flat_config() -> None:
    assert geometry_value(SimpleNamespace(hidden_size=2048), 'hidden_size') == 2048


def test_geometry_falls_back_to_text_config() -> None:
    config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=3840,
                                                        num_hidden_layers=48))
    assert geometry_value(config, 'hidden_size') == 3840
    assert geometry_value(config, 'num_hidden_layers') == 48


def test_geometry_prefers_the_top_level_value_when_both_exist() -> None:
    config = SimpleNamespace(hidden_size=1024,
                             text_config=SimpleNamespace(hidden_size=3840))
    assert geometry_value(config, 'hidden_size') == 1024


def test_geometry_refuses_with_a_named_error() -> None:
    with pytest.raises(ValueError, match='hidden_size'):
        geometry_value(SimpleNamespace(), 'hidden_size')


def test_stack_prefix_dense() -> None:
    names = ['model.embed_tokens.weight',
             'model.layers.0.self_attn.o_proj.weight',
             'model.layers.3.mlp.down_proj.weight']
    assert stack_prefix(names) == 'model.layers.'


def test_stack_prefix_nested() -> None:
    names = ['model.language_model.embed_tokens.weight',
             'model.language_model.layers.0.self_attn.o_proj.weight',
             'model.language_model.layers.47.mlp.down_proj.weight']
    assert stack_prefix(names) == 'model.language_model.layers.'


def test_stack_prefix_defaults_when_no_stack_is_found() -> None:
    assert stack_prefix([], default='model.layers.') == 'model.layers.'
    assert stack_prefix(['embed.weight']) == 'model.layers.'


def test_nonlinear_targets_flags_a_post_norm_writer() -> None:
    from jdewitt.rdo_per_target import nonlinear_targets

    writers = [
        {'name': 'model.layers.0.self_attn.o_proj', 'linear_write': False},
        {'name': 'model.layers.0.mlp.down_proj', 'linear_write': True},
    ]
    names = ['model.layers.0.self_attn.o_proj.weight',
             'model.layers.0.mlp.down_proj.weight']
    assert nonlinear_targets(writers, names) == ['model.layers.0.self_attn.o_proj.weight']


def test_nonlinear_targets_does_not_flag_an_untraced_writer() -> None:
    from jdewitt.rdo_per_target import nonlinear_targets

    writers = [{'name': 'model.layers.0.self_attn.o_proj', 'linear_write': False}]
    names = ['model.layers.1.mlp.down_proj.weight']
    assert nonlinear_targets(writers, names) == []


def test_estimate_fit_bytes_counts_dense_and_overrides() -> None:
    from jdewitt.rdo_per_target import estimate_fit_bytes

    estimate = estimate_fit_bytes([1000, 2000], model_bytes=1000)
    assert estimate == {'dense': 6000, 'overrides': 6000, 'model': 1000,
                        'total': 13000, 'target_parameters': 3000}


def test_fit_fits_in_respects_the_device() -> None:
    from jdewitt.rdo_per_target import fit_fits_in

    assert fit_fits_in(3000, 4096) is True
    assert fit_fits_in(5000, 4096) is False
    assert fit_fits_in(10**12, None) is True


def test_fit_option_block_records_the_operator() -> None:
    from jdewitt.rdo_per_target import fit_option_block

    default = fit_option_block()
    assert default['hook_mode'] is False
    assert default['operator_applied_via'] == 'functional_call weight override'
    hook = fit_option_block(hook_mode=True, thinking_target=True)
    assert hook['operator_applied_via'] == 'forward-hook module-output projection'
    assert hook['thinking_target'] is True


def test_stub_penalty_is_zero_at_zero_probability_and_finite_at_one() -> None:
    from jdewitt.rdo_per_target import stub_penalty_from_probability

    assert stub_penalty_from_probability(0.0) == 0.0
    assert abs(stub_penalty_from_probability(0.5) - 0.693147) < 1e-5
    assert stub_penalty_from_probability(1.0) < 1e5


def test_eos_token_id_reads_the_tokenizer_then_the_config() -> None:
    from types import SimpleNamespace

    from jdewitt.rdo_per_target import eos_token_id

    assert eos_token_id(SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))) == 2
    listed = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=[None, 7]))
    assert eos_token_id(listed) == 7
    bare = SimpleNamespace(tokenizer=None,
                           model=SimpleNamespace(config=SimpleNamespace(eos_token_id=9)))
    assert eos_token_id(bare) == 9
    assert eos_token_id(SimpleNamespace(tokenizer=None, model=None)) is None


def test_layer_index_of_reads_the_stack_generically() -> None:
    from jdewitt.rdo_per_target import layer_index_of

    assert layer_index_of('model.layers.7.mlp.down_proj.weight') == 7
    assert layer_index_of('model.language_model.layers.12.mlp.gate_proj.weight') == 12
    assert layer_index_of('transformer.h.3.attn.c_attn.weight') == 3
    with pytest.raises(ValueError, match='layer index'):
        layer_index_of('model.embed_tokens.weight')


def test_targets_from_document_accepts_the_sensitivity_shape() -> None:
    from jdewitt.rdo_per_target import targets_from_document

    payload = {'selected': [{'tensor': 'model.layers.2.mlp.down_proj.weight'},
                            {'tensor': 'model.layers.3.self_attn.o_proj.weight'},
                            {'tensor': 'model.layers.2.mlp.down_proj.weight'}]}
    assert targets_from_document(payload) == [
        'model.layers.2.mlp.down_proj.weight',
        'model.layers.3.self_attn.o_proj.weight']


def test_targets_from_document_accepts_a_plain_list_and_refuses_empties() -> None:
    from jdewitt.rdo_per_target import targets_from_document

    assert targets_from_document(['a.weight']) == ['a.weight']
    for bad in ({}, {'selected': []}, [''], [{'name': None}]):
        with pytest.raises(ValueError):
            targets_from_document(bad)


class _FakeModule:
    def __init__(self, out_features):
        self.out_features = out_features


class _FakeModel:
    def __init__(self, modules):
        self._modules = modules

    def named_modules(self):
        return list(self._modules)


def test_discovery_finds_a_differently_named_attention_writer() -> None:
    from jdewitt.rdo_per_target import discover_writeback_names

    model = _FakeModel([
        ('model.layers.9.self_attn.o_proj', _FakeModule(5120)),
        ('model.layers.9.linear_attn.out_proj', _FakeModule(5120)),
        ('model.layers.9.mlp.down_proj', _FakeModule(5120)),
        ('model.layers.9.mlp.gate_proj', _FakeModule(17408)),
        ('model.layers.40.mlp.down_proj', _FakeModule(5120)),
    ])
    found = discover_writeback_names(model, [9], ['attn_output', 'ffn_down'], 5120)
    assert found == ['model.layers.9.linear_attn.out_proj.weight',
                     'model.layers.9.mlp.down_proj.weight',
                     'model.layers.9.self_attn.o_proj.weight']


def test_discovery_respects_the_kind_filter() -> None:
    from jdewitt.rdo_per_target import discover_writeback_names

    model = _FakeModel([('model.layers.9.self_attn.o_proj', _FakeModule(5120)),
                        ('model.layers.9.mlp.down_proj', _FakeModule(5120))])
    assert discover_writeback_names(model, [9], ['ffn_down'], 5120) == [
        'model.layers.9.mlp.down_proj.weight']


def test_the_ssm_writer_maps_to_the_linear_attention_projection() -> None:
    from jdewitt.export_hf import LAYER_TENSORS

    assert LAYER_TENSORS['ssm_out'] == 'linear_attn.out_proj'


def test_targets_from_document_reads_the_sensitivity_selection_shape() -> None:
    from jdewitt.rdo_per_target import targets_from_document

    report = {'selection': {'count': 2,
                            'names': ['model.layers.1.mlp.down_proj.weight',
                                      'model.layers.2.self_attn.o_proj.weight']}}
    assert targets_from_document(report) == [
        'model.layers.1.mlp.down_proj.weight',
        'model.layers.2.self_attn.o_proj.weight']


def test_targets_from_document_reads_ranked_rows() -> None:
    from jdewitt.rdo_per_target import targets_from_document

    report = {'rows': [{'name': 'model.layers.0.mlp.down_proj.weight', 'score': 9.1}]}
    assert targets_from_document(report) == ['model.layers.0.mlp.down_proj.weight']


def test_the_standalone_fit_parser_accepts_every_new_fit_flag(tmp_path) -> None:
    from jdewitt.rdo_per_target import build_parser

    args = build_parser().parse_args([
        'fit', '--corpus', str(tmp_path / 'c.txt'), '--out', str(tmp_path / 'a.pt'),
        '--hook-fit', '--graph-check', '--allow-post-norm', '--thinking-target',
        '--anti-stub', '2.0', '--targets-from', str(tmp_path / 's.json'),
        '--null-space', '96'])
    assert args.hook_fit is True
    assert args.graph_check is True
    assert args.allow_post_norm is True
    assert args.thinking_target is True
    assert args.anti_stub == 2.0
    assert args.targets_from == tmp_path / 's.json'
    assert args.null_space == 96
