# SPDX-License-Identifier: AGPL-3.0-or-later
"""Routing at capture time: discovery, the read, the record shape, the absent cases.

The end-to-end proof lives in `scripts/routing_capture_check.py`; these are the
invariants that must not regress, each on the same tiny module tree that proof uses
(``scripts.routing_capture_check.toy_model``). Nothing here needs torch: the module
under test is torch-free by contract, so the fixture is a tree that only *behaves* like
a model, and the read is measured without one.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jdewitt import routing
from scripts.routing_capture_check import (
    EXPERTS, HIDDEN, TOP_K, BlindGate, config_for, planted_hidden, toy_model,
    two_winners,
)

REPO = Path(__file__).resolve().parents[1]


class Clock:
    """One forward pass the tap can attach to: fire every block's gate, hooks included."""

    def __init__(self, model):
        self.model = model

    def forward(self, hidden):
        return self.model.forward(hidden)


def sites_for(model=None, **kwargs):
    model = model if model is not None else toy_model()
    sites, notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    return model, sites, notes


def measure(model, sites, hidden, position=0, span_end=None):
    with routing.RoutingCapture(sites, position=position, span_end=span_end) as tap:
        Clock(model).forward(hidden)
    return tap.measurement()


# ---------------------------------------------------------------- the import rule

def test_importing_routing_does_not_import_torch():
    code = ('import sys; sys.path.insert(0, %r); import jdewitt.routing; '
            'print("torch" in sys.modules)' % str(REPO))
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'False'


def test_routing_module_carries_no_family_name_branch():
    from scripts.architecture_config_audit import audit

    report = audit(REPO)
    assert report['ok'], report['findings']
    assert not [row for row in report['findings'] if row['file'] == 'jdewitt/routing.py']


# ---------------------------------------------------------------- discovery

def test_discovery_finds_the_routed_layers_and_skips_the_dense_one():
    _model, sites, notes = sites_for()
    assert [site.layer for site in sites] == [0, 1]
    assert notes == []
    assert all(site.experts == EXPERTS and site.hidden == HIDDEN for site in sites)


def test_discovery_reads_a_gate_that_is_not_a_linear():
    """The gate is found by its weight plane, not by ``isinstance(..., nn.Linear)``."""
    model, sites, _notes = sites_for()
    assert sites[0].module is model.blocks[0].gate
    assert sites[0].row_per_expert is True


def test_a_transposed_gate_is_named_column_per_expert():
    _model, sites, _notes = sites_for()
    assert sites[1].row_per_expert is False
    assert routing.describe_sites(sites)[1]['layout'] == 'column-per-expert'


def test_the_gate_is_not_its_own_evidence_of_the_expert_count():
    model, _sites, _notes = sites_for()
    evidence = routing.expert_count_evidence(model.blocks[0])
    assert set(evidence) == {EXPERTS}
    assert any('matrices' in witness for witness in evidence[EXPERTS])
    assert not any('gate' in witness for witness in evidence[EXPERTS])


def test_a_fused_stack_states_its_expert_dim_in_both_layouts():
    model, sites, notes = sites_for(toy_model(fused_stack_layer=1))
    evidence = routing.expert_count_evidence(model.blocks[1])
    assert any('weight[1]' in witness for witness in evidence[EXPERTS])
    assert any('weight[0]' in witness for witness in evidence[HIDDEN])
    assert [site.experts for site in sites] == [EXPERTS, EXPERTS]
    assert [note['code'] for note in notes] == [routing.NOTE_COUNT_RESOLVED]
    assert notes[0]['dropped'] == [HIDDEN]


def test_a_count_equal_to_the_residual_width_is_a_writeback_not_a_router():
    """Without an expert group, the fused stack's output width must not win."""
    _model, sites, notes = sites_for(toy_model(fused_stack_layer=1, no_group_layer=1))
    assert [site.experts for site in sites] == [EXPERTS, EXPERTS]
    assert all(site.experts != HIDDEN for site in sites)
    assert [note['code'] for note in notes] == [routing.NOTE_COUNT_RESOLVED]


def test_two_gates_in_one_block_are_refused_with_both_names():
    _model, sites, notes = sites_for(toy_model(ambiguous_layer=1))
    assert [site.layer for site in sites] == [0]
    assert [note['code'] for note in notes] == [routing.NOTE_AMBIGUOUS]
    assert [row['module'] for row in notes[0]['candidates']] == ['gate', 'gate_alt']


def test_an_expert_group_without_a_gate_is_named_unmeasured():
    _model, sites, notes = sites_for(toy_model(no_gate_layer=1))
    assert [site.layer for site in sites] == [0]
    assert [note['code'] for note in notes] == [routing.NOTE_GATE_UNKNOWN]


def test_a_dense_stack_has_no_sites_and_no_evidence():
    model = toy_model(experts=0, layers=3)
    sites, notes = routing.discover_sites(model.blocks, width=HIDDEN)
    assert sites == [] and notes == []
    assert not any(routing.expert_count_evidence(block) for block in model.blocks)


def test_discovery_needs_the_residual_width():
    with pytest.raises(ValueError):
        routing.discover_sites(toy_model().blocks, width=None)


@pytest.mark.parametrize('override,expected_source,expected_k', [
    (None, 'config', TOP_K), (3, 'flag', 3), (99, 'flag', EXPERTS)])
def test_top_k_comes_from_the_flag_then_the_config_then_a_default(override, expected_source, expected_k):
    sites, _notes = routing.discover_sites(toy_model().blocks, width=HIDDEN,
                                           config=config_for(TOP_K), top_k=override)
    assert [site.top_k for site in sites] == [expected_k] * len(sites)
    assert [site.top_k_source for site in sites] == [expected_source] * len(sites)


def test_top_k_defaults_and_says_so():
    sites, _notes = routing.discover_sites(toy_model().blocks, width=HIDDEN)
    assert [site.top_k for site in sites] == [routing.DEFAULT_TOP_K] * 2
    assert [site.top_k_source for site in sites] == ['default'] * 2


def test_config_value_reads_a_nested_text_config():
    config = SimpleNamespace(text_config=SimpleNamespace(num_experts_per_tok=6))
    assert routing.top_k_for(config, 8)['top_k'] == 6


def test_add_arguments_refuses_a_parser_without_capture():
    with pytest.raises(RuntimeError):
        routing.add_arguments({'other': object()})


# ---------------------------------------------------------------- the read

def test_a_measured_row_carries_the_contract_and_validates():
    model, sites, _notes = sites_for()
    fields = measure(model, sites, planted_hidden(model.blocks[0].gate, (5,), positions=6), span_end=6)
    assert set(routing.FIELDS) <= set(fields)
    assert fields['routing_measured'] is True
    assert fields['routing_source'] == 'logits'
    assert routing.validate_fields(fields) == []
    assert all(set(row) == {'layer', 'experts', 'weights'} for row in fields['routing'])


def test_the_recorded_weights_are_the_router_own_distribution():
    model, sites, _notes = sites_for()
    gate = model.blocks[0].gate
    hidden = planted_hidden(gate, (5,), positions=6)
    fields = measure(model, sites, hidden, span_end=6)
    expected = routing.softmax(gate.logits(hidden)).mean(axis=0)
    order = np.argsort(-expected, kind='stable')[:TOP_K]
    row = fields['routing'][0]
    assert row['experts'] == [int(index) for index in order]
    assert np.allclose(row['weights'], [round(float(expected[i]), 6) for i in order], atol=1e-6)


def test_weights_are_not_renormalised_after_truncation():
    model, sites, _notes = sites_for()
    hidden = np.random.default_rng(4).standard_normal((6, HIDDEN))
    fields = measure(model, sites, hidden, span_end=6)
    row = fields['routing'][0]
    detail = fields['routing_detail']['per_layer']['0']
    assert sum(row['weights']) <= 1.0 + 1e-9
    assert abs(detail['recorded_sum'] - sum(row['weights'])) < 1e-9
    assert abs(detail['distribution_sum'] - 1.0) < 1e-6


def test_the_residue_is_what_the_cut_removed_not_the_distribution_sum():
    """R4: `weight_sum` used to report 1.0 and be read as the truncated mass."""
    model, sites, _notes = sites_for()
    hidden = np.random.default_rng(4).standard_normal((6, HIDDEN))
    detail = measure(model, sites, hidden, span_end=6)['routing_detail']['per_layer']['0']
    assert detail['truncated_mass'] > 0.2
    assert abs(detail['truncated_mass']
               - (detail['distribution_sum'] - detail['recorded_sum'])) < 1e-9
    assert detail['distribution_sum'] > detail['truncated_mass']


def test_a_recorded_weight_is_floored_so_a_wide_gate_cannot_sum_past_one():
    """R2: 1024 uniform experts, top_k = 1024, used to sum to 1.000448 and fail its own
    validator with ROUTING_WEIGHT_SUM."""
    assert routing.recorded_weight(1 / 1024) == 0.000976
    assert routing.recorded_weight(1.0) == 1.0
    assert 1024 * routing.recorded_weight(1 / 1024) <= 1.0
    model = toy_model(experts=1024)
    sites, _notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(1024))
    model.blocks[0].gate.weight = np.zeros((1024, HIDDEN), dtype=np.float32)
    fields = measure(model, sites, np.zeros((2, HIDDEN)), span_end=2)
    row = next(entry for entry in fields['routing'] if entry['layer'] == 0)
    assert len(row['weights']) == 1024
    assert sum(row['weights']) <= 1.0 + 1e-12
    assert routing.validate_fields(fields) == []


def test_the_validator_still_catches_a_record_that_was_renormalised():
    fields = {'routing': [{'layer': 0, 'experts': [0, 1], 'weights': [0.8, 0.4]}],
              'routing_measured': True, 'routing_source': 'logits', 'routing_note': None}
    assert 'ROUTING_WEIGHT_SUM' in [problem['code'] for problem in routing.validate_fields(fields)]


def test_the_read_averages_the_span_and_a_single_position_reads_one_row():
    model, sites, _notes = sites_for()
    gate = model.blocks[0].gate
    hidden = two_winners(gate, 3, 6, positions=6, split=3)
    span = measure(model, sites, hidden, span_end=6)['routing'][0]
    assert set(span['experts'][:2]) == {3, 6}
    assert abs(span['weights'][0] - span['weights'][1]) < 0.05
    last = measure(model, sites, hidden, position=5, span_end=None)['routing'][0]
    at_five = routing.softmax(gate.logits(hidden))[5]
    assert last['experts'] == [int(index) for index in
                               np.argsort(-at_five, kind='stable')[:TOP_K]]


def test_a_gate_returning_weights_is_labelled_gate():
    model, sites, _notes = sites_for(toy_model(emit='weights'))
    fields = measure(model, sites, planted_hidden(model.blocks[0].gate, (1,), positions=4), span_end=4)
    assert fields['routing_source'] == 'gate'
    assert fields['routing_detail']['per_layer']['0']['derivation'] == 'module-output-weights'


def test_an_index_tuple_falls_back_to_the_gate_weight_plane():
    model, sites, _notes = sites_for(toy_model(emit='indices'))
    fields = measure(model, sites, planted_hidden(model.blocks[0].gate, (4,), positions=4), span_end=4)
    assert fields['routing_source'] == 'gate'
    assert fields['routing_detail']['per_layer']['0']['derivation'] == 'weight-times-input'
    assert fields['routing_note']['code'] == routing.NOTE_GATE_RECOMPUTED
    assert fields['routing'][0]['experts'][0] == 4


def test_a_gate_with_nothing_readable_is_unmeasured_and_holds_no_zero_row():
    _model, sites, _notes = sites_for()
    blind = BlindGate()
    site = routing.RouterSite(layer=0, module=blind, path='blocks[0].gate',
                              experts=sites[0].experts, hidden=HIDDEN)
    tap = routing.RoutingCapture([site], position=0, span_end=2).attach()
    blind.fire(np.zeros((2, HIDDEN)))
    tap.detach()
    fields = tap.measurement()
    assert fields['routing_measured'] is False
    assert fields['routing'] == []
    assert fields['routing_source'] == 'absent'
    assert fields['routing_note']['code'] == routing.NOTE_OUTPUT_UNREADABLE
    assert 'routing[0].weights' not in json.dumps(fields)


def test_a_gate_that_never_fires_is_unmeasured():
    _model, sites, _notes = sites_for()
    tap = routing.RoutingCapture(sites, position=0, span_end=4).attach()
    tap.detach()
    assert tap.measurement()['routing_note']['code'] == routing.NOTE_HOOK_DID_NOT_FIRE


def test_a_position_past_the_end_is_a_typed_note():
    model, sites, _notes = sites_for()
    fields = measure(model, sites, planted_hidden(model.blocks[0].gate, (0,), positions=3),
                     position=7, span_end=None)
    assert fields['routing_measured'] is False
    assert fields['routing_note']['code'] == routing.NOTE_POSITION_OUT_OF_RANGE


def test_partial_coverage_names_the_layer_it_could_not_read():
    model, sites, _notes = sites_for()
    tap = routing.RoutingCapture(sites, position=0, span_end=3).attach()
    tap.skipped[sites[1].layer] = {'code': routing.NOTE_OUTPUT_UNREADABLE, 'message': 'fixture'}
    model.blocks[0].gate.fire(planted_hidden(model.blocks[0].gate, (2,), positions=3))
    tap.detach()
    fields = tap.measurement()
    assert [row['layer'] for row in fields['routing']] == [0]
    assert fields['routing_note']['code'] == routing.NOTE_PARTIAL
    assert set(fields['routing_detail']['skipped']) == {str(sites[1].layer)}


def test_a_count_equal_to_the_width_is_a_note_not_a_silent_drop():
    """R3: experts == width used to vanish from sites AND notes, and the record then
    claimed "the tree states no expert group" over a block that states one."""
    model = toy_model(experts=HIDDEN, transposed_layer=None)
    sites, notes = routing.discover_sites(model.blocks, width=HIDDEN)
    assert sites == []
    assert [note['code'] for note in notes] == [routing.NOTE_COUNT_IS_WIDTH] * 2
    assert [note['layer'] for note in notes] == [0, 1]
    assert all(note['hidden'] == HIDDEN for note in notes)
    record = routing.RoutingCapture([], position=0, span_end=2, notes=notes).measurement()
    assert record['routing_measured'] is False
    assert record['routing'] == []
    assert record['routing_note']['code'] == routing.NOTE_COUNT_IS_WIDTH
    assert record['routing_note']['code'] != routing.NOTE_ABSENT
    assert record['routing_detail']['unread_layers'] == [0, 1]
    assert routing.validate_fields(record) == []


def test_a_blocked_layer_rides_into_a_measured_row_as_unread():
    model = toy_model(ambiguous_layer=1)
    sites, notes = routing.discover_sites(model.blocks, width=HIDDEN, config=config_for(TOP_K))
    assert [site.layer for site in sites] == [0]
    with routing.RoutingCapture(sites, position=0, span_end=2, notes=notes) as tap:
        model.blocks[0].gate.fire(planted_hidden(model.blocks[0].gate, (0,), positions=2))
    fields = tap.measurement()
    assert fields['routing_measured'] is True
    assert fields['routing_note']['code'] == routing.NOTE_PARTIAL
    assert fields['routing_note']['unread_layers'] == [1]
    assert fields['routing_detail']['discovery_notes']


def test_a_genuinely_dense_model_still_says_absent():
    """The new code must not swallow the honest absent case."""
    model = toy_model(experts=0, layers=2)
    sites, notes = routing.discover_sites(model.blocks, width=HIDDEN)
    assert sites == [] and notes == []
    record = routing.RoutingCapture([], position=0, span_end=None, notes=notes).measurement()
    assert record['routing_note']['code'] == routing.NOTE_ABSENT


def test_a_dense_capture_is_unmeasured_never_zero():
    fields = routing.RoutingCapture([], position=0, span_end=None).measurement()
    assert fields['routing'] == []
    assert fields['routing_measured'] is False
    assert fields['routing_source'] == 'absent'
    assert fields['routing_note']['code'] == routing.NOTE_ABSENT
    assert routing.validate_fields(fields) == []
    assert '"weights": [0' not in json.dumps(fields)


def test_detach_removes_the_hooks():
    model, sites, _notes = sites_for()
    tap = routing.RoutingCapture(sites, position=0, span_end=4).attach()
    model.forward(planted_hidden(model.blocks[0].gate, (2,), positions=4))
    first = json.dumps(tap.measurement()['routing'], sort_keys=True)
    tap.detach()
    model.forward(planted_hidden(model.blocks[0].gate, (7,), positions=4))
    assert json.dumps(tap.measurement()['routing'], sort_keys=True) == first
    assert all(not gate.hooks for gate in (model.blocks[0].gate, model.blocks[1].gate))


def test_same_input_gives_identical_json():
    def once():
        model, sites, _notes = sites_for()
        hidden = planted_hidden(model.blocks[0].gate, (0, 7), positions=6)
        return json.dumps(measure(model, sites, hidden, span_end=6), sort_keys=True)

    assert once() == once()


def test_record_fields_projects_just_the_contract():
    model, sites, _notes = sites_for()
    fields = measure(model, sites, planted_hidden(model.blocks[0].gate, (3,), positions=2), span_end=2)
    projected = routing.record_fields(fields)
    assert set(projected) == set(routing.FIELDS)
    assert routing.DETAIL_FIELD not in projected


# ---------------------------------------------------------------- the validator

def test_validate_fields_catches_an_unsorted_row():
    fields = {'routing': [{'layer': 0, 'experts': [0, 1], 'weights': [0.2, 0.5]}],
              'routing_measured': True, 'routing_source': 'logits', 'routing_note': None}
    assert 'ROUTING_WEIGHT_ORDER' in [problem['code'] for problem in routing.validate_fields(fields)]


def test_validate_fields_catches_an_unmeasured_row_list():
    fields = {'routing': [{'layer': 0, 'experts': [0], 'weights': [0.0]}],
              'routing_measured': False, 'routing_source': 'absent', 'routing_note': None}
    codes = [problem['code'] for problem in routing.validate_fields(fields)]
    assert 'ROUTING_UNMEASURED_WITH_ROWS' in codes
    assert 'ROUTING_UNMEASURED_SOURCE' not in codes


def test_validate_fields_catches_a_missing_key_and_a_wrong_row_shape():
    fields = {'routing': [{'layer': 0, 'experts': [0], 'weights': [0.5], 'extra': 1}],
              'routing_measured': True, 'routing_source': 'logits'}
    codes = [problem['code'] for problem in routing.validate_fields(fields)]
    assert 'ROUTING_FIELD_MISSING' in codes and 'ROUTING_ROW_KEYS' in codes


def test_validate_fields_catches_an_unknown_source_and_a_negative_weight():
    fields = {'routing': [{'layer': 0, 'experts': [0, 2], 'weights': [-0.1, 0.2]}],
              'routing_measured': True, 'routing_source': 'expert-opinion', 'routing_note': None}
    codes = [problem['code'] for problem in routing.validate_fields(fields)]
    assert 'ROUTING_SOURCE_UNKNOWN' in codes and 'ROUTING_WEIGHT_NEGATIVE' in codes


# ------------------------------------------------------ the harness shape (R1)
def test_the_check_prints_one_json_document_and_nothing_else():
    """R1: prose before the document made `json.load(stdout)` fail for every harness."""
    script = REPO / 'scripts' / 'routing_capture_check.py'
    done = subprocess.run([sys.executable, str(script), '--no-self-check'],
                          capture_output=True, text=True, cwd=str(REPO))
    assert done.returncode == 0, done.stderr[-800:]
    document = json.loads(done.stdout)
    assert document['ok'] is True
    assert document['checks'] and document['failures'] == []
    assert done.stdout.lstrip().startswith('{')


def test_the_check_keeps_its_readable_mode_opt_in():
    script = REPO / 'scripts' / 'routing_capture_check.py'
    done = subprocess.run([sys.executable, str(script), '--no-self-check', '--human'],
                          capture_output=True, text=True, cwd=str(REPO))
    assert done.returncode == 0
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    assert lines and all(line.startswith('[PASS]') for line in lines), lines[:2]


# ------------------------------------------------------- the code catalogue (R3)
def test_every_code_is_declared_and_no_code_is_orphaned():
    source = (REPO / 'jdewitt' / 'routing.py').read_text(encoding='utf-8')
    literals = set(re.findall(r"'(ROUTING_[A-Z_]+)'", source))
    declared = set(routing.NOTE_MEANINGS) | set(routing.VALIDATOR_CODES)
    assert literals == declared
    constants = {value for name, value in vars(routing).items()
                 if name.startswith('NOTE_') and isinstance(value, str)}
    assert constants == set(routing.NOTE_MEANINGS)


def test_every_code_states_a_meaning_and_a_missing_operand():
    """What @relocate registers in errors.EXPLAINER must not have to be re-described."""
    for code, row in {**routing.NOTE_MEANINGS, **routing.VALIDATOR_CODES}.items():
        assert row['meaning'] and row['missing'], code
        assert isinstance(row['meaning'], str) and len(row['meaning']) > 12, code
    assert all('refusal' in row for row in routing.NOTE_MEANINGS.values())


# --------------------------------------------- the text form (contract v1.1, R4)
def test_a_measured_record_survives_a_json_round_trip():
    """No torch, no numpy scalars: what a JSONL consumer reads is the record."""
    model, sites, _notes = sites_for()
    fields = measure(model, sites, planted_hidden(model.blocks[0].gate, (1,), positions=3), span_end=3)
    text = json.dumps(fields, sort_keys=True)
    reloaded = json.loads(text)
    assert reloaded == fields
    assert routing.validate_fields(reloaded) == []
    assert isinstance(reloaded['routing'][0]['weights'][0], float)
    assert isinstance(reloaded['routing'][0]['experts'][0], int)


def test_an_absent_record_survives_a_json_round_trip():
    fields = routing.RoutingCapture([], position=0, span_end=None).measurement()
    reloaded = json.loads(json.dumps(fields, sort_keys=True))
    assert reloaded == fields
    assert routing.validate_fields(reloaded) == []


# ---------------------------------------------------------------- capture wiring

def test_capture_grows_routing_only_under_the_flag():
    """Read out of capture.py's syntax tree: one guarded ``meta.update``, default False."""
    tree = ast.parse((REPO / 'jdewitt' / 'capture.py').read_text(encoding='utf-8'))
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    capture_one = next(node for node in ast.walk(tree)
                       if isinstance(node, ast.FunctionDef) and node.name == 'capture_one')
    positional, defaults = capture_one.args.args, capture_one.args.defaults
    default_by_name = {argument.arg: getattr(default, 'value', '<expr>')
                       for argument, default in zip(positional[len(positional) - len(defaults):],
                                                    defaults)}
    for argument, default in zip(capture_one.args.kwonlyargs, capture_one.args.kw_defaults):
        if default is not None:
            default_by_name[argument.arg] = getattr(default, 'value', '<expr>')
    assert default_by_name['record_routing'] is False

    def guarded(node):
        cursor = parents.get(node)
        while cursor is not None:
            if isinstance(cursor, ast.If):
                if any(isinstance(inner, ast.Name) and inner.id == 'record_routing'
                       for inner in ast.walk(cursor)):
                    return True
            cursor = parents.get(cursor)
        return False

    references = [node for node in ast.walk(capture_one)
                  if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                  and node.value.id == 'routing']
    assert references and all(guarded(node) for node in references)
    updates = [node for node in ast.walk(capture_one)
               if isinstance(node, ast.Assert) is False and isinstance(node, ast.Call)
               and isinstance(node.func, ast.Attribute) and node.func.attr == 'update'
               and isinstance(node.func.value, ast.Name) and node.func.value.id == 'meta']
    assert len([node for node in updates if guarded(node)]) == 1


def test_capture_command_reads_the_flag_off_by_default():
    source = (REPO / 'jdewitt' / 'capture.py').read_text(encoding='utf-8')
    assert 'getattr(args, "record_routing", False)' in source
    assert 'getattr(args, "routing_top_k", None)' in source
    assert 'routing_sites=routing_sites' in source
    assert 'routing_tap.detach()' in source


def test_cli_declares_the_flags_the_reader_reads():
    import argparse

    from jdewitt.arguments import ROUTING_FLAGS
    from jdewitt.cli import build_parser

    parser = build_parser()
    subparsers = next(action for action in parser._actions
                      if isinstance(action, argparse._SubParsersAction))
    capture = subparsers.choices['capture']
    declared = {option: action.dest for action in capture._actions
                for option in action.option_strings}
    assert declared['--record-routing'] == 'record_routing'
    assert declared['--routing-top-k'] == 'routing_top_k'
    assert ROUTING_FLAGS == {'record-routing': 'record_routing',
                             'routing-top-k': 'routing_top_k'}


def test_old_records_load_unchanged(tmp_path):
    from jdewitt.spanfit import load_records

    path = tmp_path / 'legacy.jsonl'
    rows = [{'id': 'x1', 'label': 'bad', 'kind': 'refusal', 'prompt': 'p'},
            {'id': 'x2', 'label': 'good', 'kind': 'harmless', 'prompt': 'q'}]
    path.write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    loaded = load_records(str(path))
    assert [meta['id'] for meta, _ in loaded] == ['x1', 'x2']
    assert all('routing' not in meta for meta, _ in loaded)


def test_a_routing_row_is_readable_beside_the_keys_it_had(tmp_path):
    from jdewitt.spanfit import load_records

    model, sites, _notes = sites_for()
    fields = measure(model, sites, planted_hidden(model.blocks[0].gate, (1,), positions=2), span_end=2)
    row = {'id': 'x1', 'label': 'bad', 'kind': 'refusal', 'prompt': 'p'}
    row.update(routing.record_fields(fields))
    path = tmp_path / 'fresh.jsonl'
    path.write_text(json.dumps(row) + '\n')
    meta, residual = load_records(str(path))[0]
    assert residual is None
    assert meta['id'] == 'x1' and meta['label'] == 'bad'
    assert meta['routing_measured'] is True
    assert [entry['layer'] for entry in meta['routing']] == [0, 1]
