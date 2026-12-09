# SPDX-License-Identifier: AGPL-3.0-or-later
"""The six trace-discovered layouts, reconciled 1:1 against what the graph trace found.

The registry entries in this batch were not read off a name list: the computation-
graph trace ran each family's real transformers class and reported every module
whose output is added into the residual stream. ``verification/registry6/
trace-writers.json`` records that report (with the trace module's sha256 and the
tf/torch versions), and the tests here hold the registry to it:

* exactly six layouts were added and the frozen 62 did not change by one pattern;
* the declared writeback names resolve, on the artifact's own module tree, to the
  exact set of modules the trace reported -- same names, same count, same kind;
* each family's synthetic GGUF fixture (written by the project's writer) passes
  ``verify_read`` and its writebacks are discovered from the tensor table alone;
* a fixture with one writeback removed, or one width skewed, fails by name.

No checkpoint is downloaded for any of the six; the fixtures are the evidence and
REGISTRY6.md says so.
"""
import hashlib
import json
from pathlib import Path

import pytest

from jdewitt import architectures, ggufgeom, layouts
from jdewitt.layoutfixtures import (TRACE_DOWN, TRACE_FAMILIES, TRACE_GEOMETRY,
                                    build_trace_all, write_trace)
from jdewitt.layouts import EXTENSION_LAYOUTS, LEGACY_LAYOUT_COUNT, verify_read

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / 'tests' / 'fixtures' / 'legacy-layouts.json').read_text())
TRACE = json.loads((ROOT / 'verification' / 'registry6' / 'trace-writers.json').read_text())
SPEC_KEYS = ('layers', 'attn', 'mlp', 'attn_in', 'mlp_in', 'fused_transposed')

# What each family is expected to declare. This table is the contract: it is the
# names the trace reported, restated as registry patterns, and a change to a YAML
# without a matching change here (and to the evidence file) fails.
EXPECTED = {
    'mixtral': {'layers': ['model.layers'],
                'attn': ['self_attn.o_proj'],
                'mlp': ['mlp.experts.down_proj'],
                'attn_in': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'],
                'mlp_in': ['mlp.experts.gate_up_proj'],
                'expert_dim': -2},
    'olmoe': {'layers': ['model.layers'],
              'attn': ['self_attn.o_proj'],
              'mlp': ['mlp.experts.down_proj'],
              'attn_in': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'],
              'mlp_in': ['mlp.experts.gate_up_proj'],
              'expert_dim': -2},
    'granitemoe': {'layers': ['model.layers'],
                   'attn': ['self_attn.o_proj'],
                   'mlp': ['block_sparse_moe.experts.down_proj'],
                   'attn_in': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'],
                   'mlp_in': ['block_sparse_moe.experts.gate_up_proj'],
                   'expert_dim': -2},
    'cohere': {'layers': ['model.layers'],
               'attn': ['self_attn.o_proj'],
               'mlp': ['mlp.down_proj'],
               'attn_in': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'],
               'mlp_in': ['mlp.gate_proj', 'mlp.up_proj'],
               'expert_dim': -2},
    'gpt2': {'layers': ['transformer.h'],
             'attn': ['attn.c_proj'],
             'mlp': ['mlp.c_proj'],
             'attn_in': ['attn.c_attn'],
             'mlp_in': ['mlp.c_fc'],
             'expert_dim': -2},
    'gpt_neox': {'layers': ['gpt_neox.layers'],
                 'attn': ['attention.dense'],
                 'mlp': ['mlp.dense_4h_to_h'],
                 'attn_in': ['attention.query_key_value'],
                 'mlp_in': ['mlp.dense_h_to_4h'],
                 'expert_dim': -2},
}


def legacy_layouts(document=None):
    """Rebuild the frozen 62-layout table from its shared base plus deltas."""
    document = document or FIXTURE
    return {name: {**document['base'], **document['deltas'].get(name, {})}
            for name in document['names']}


def canonical(spec):
    return {key: (list(spec[key]) if isinstance(spec[key], tuple) else spec[key])
            for key in SPEC_KEYS if key in spec}


def _walk(row, base, parts):
    """Resolve one registry pattern against the artifact's recorded module tree.

    Mirrors ``editor.expand_path`` (``*`` widens over module children) and the
    owning-module rule of ``graphtrace.declared_writers``: a path that names a
    parameter resolves to the module that owns it.
    """
    if not parts:
        return [base]
    part, rest = parts[0], parts[1:]
    if part == '*':
        return [found for child in row['module_children'].get(base, ())
                for found in _walk(row, f'{base}.{child}', rest)]
    prefix = f'{base}.{part}'
    if prefix in row['module_children']:
        return _walk(row, prefix, rest)
    if not rest and part in row['module_params'].get(base, ()):
        return [prefix]
    return []


def declared_writers(row, spec):
    """{module: group} the registry declares for this artifact's declared layers."""
    out = {}
    for layer in range(row['layers']):
        base = f"{row['layers_path']}.{layer}"
        for group in ('attn', 'mlp'):
            for pattern in spec[group]:
                for found in _walk(row, base, pattern.split('.')):
                    if found in row['module_children']:
                        out[found] = group
                    else:
                        parent, _, leaf = found.rpartition('.')
                        if leaf in row['module_params'].get(parent, ()):
                            out[parent] = group
    return out


def trace_writers(row):
    return {writer['name']: writer['kind'] for writer in row['writers']}


# --------------------------------------------------------------- registry shape

def test_exactly_six_layouts_were_added_and_the_frozen_62_did_not_change():
    registry = layouts.load_layouts()
    legacy = legacy_layouts()
    assert len(registry) == LEGACY_LAYOUT_COUNT + len(EXTENSION_LAYOUTS) == 68
    assert tuple(sorted(set(registry) - set(legacy))) == EXTENSION_LAYOUTS
    # The frozen rows, pattern for pattern, are the bytes they were.
    resolved = {name: canonical(registry[name]) for name in legacy}
    frozen = {name: canonical(spec) for name, spec in legacy.items()}
    assert resolved == frozen
    body = json.dumps(frozen, sort_keys=True, separators=(',', ':'))
    assert hashlib.sha256(body.encode()).hexdigest() == FIXTURE['sha256']


def test_every_extension_is_a_declared_architecture_with_the_expected_table():
    for name, expected in EXPECTED.items():
        assert name in architectures.NAMES
        spec = architectures.layout_spec(name)
        for key, value in expected.items():
            actual = list(spec[key]) if isinstance(spec[key], tuple) else spec[key]
            assert actual == value, (name, key)
        roles = {row[0] for row in layouts.LAYOUTS[name]['tensors']}
        assert roles == {'read', 'write'}, name
        assert list(layouts.LAYOUTS[name]['layer_kinds']) == ['full']


def test_the_extension_names_are_the_only_added_architectures():
    assert tuple(sorted(architectures.NAMES)) == tuple(sorted(FIXTURE['names'] + list(EXTENSION_LAYOUTS)))
    assert {name: architectures.ARCHITECTURE_LAYOUT[name] for name in EXTENSION_LAYOUTS} \
        == {name: name for name in EXTENSION_LAYOUTS}


def test_gguf_writeback_suffix_table_states_every_residual_write_name():
    """The suffix table, exactly — every name in it and nothing else.

    The `mlp` row gained `ffn_down_shexp` after the shared-expert writeback was found
    missing here: read-side.yaml already declared it role write / rule hidden and the
    torch table already listed mlp.shared_expert.down_proj, so the GGUF table was the
    odd one out and discovery filed 41 hidden-wide tensors on a shared-expert MoE as
    unmapped. The pin stays exact, because a silent suffix is a silent edit.
    """
    table = layouts.load_registry()['gguf']
    assert table['attn'] == ('attn_output', 'attn_out', 'ssm_out', 'o_proj')
    assert table['mlp'] == ('ffn_down', 'w2', 'down_proj', 'ffn_down_shexp')


# ------------------------------------------------------- 1:1 trace reconciliation

@pytest.mark.parametrize('family', TRACE_FAMILIES)
def test_declared_writers_equal_the_traces_writers_one_to_one(family):
    row = TRACE['rows'][family]
    spec = architectures.layout_spec(family)
    declared = declared_writers(row, spec)
    traced = trace_writers(row)
    assert set(declared) == set(traced)
    assert len(declared) == len(traced) == 4  # 2 probe layers x (attn + mlp)
    # Kind agreement: an attn target was traced attn, an mlp target was traced mlp.
    assert {name: kind for name, kind in declared.items()} == traced
    # No gate is ever declared as a writer.
    gates = {gate['module'] for gate in row['gates']}
    assert not (set(declared) & gates)


@pytest.mark.parametrize('family', TRACE_FAMILIES)
def test_the_live_reconciliation_recorded_in_the_evidence_is_clean(family):
    """The trace ran against this registry: 4 matched, nothing graph- or registry-only."""
    counts = TRACE['rows'][family]['reconciliation']['counts']
    assert counts == {'matched': 4, 'registry_only': 0, 'graph_only': 0,
                      'declared': 4, 'graph_writers': 4}
    assert TRACE['rows'][family]['reconciliation']['kind_disagreements'] == []
    assert TRACE['rows'][family]['layers_path'] == EXPECTED[family]['layers'][0]


def test_the_evidence_records_which_tracer_and_versions_produced_it():
    provenance = TRACE['provenance']
    # Same graphtrace.py the trace workspace shipped (its final hash); the writer
    # file records the digest so a different tracer cannot borrow this evidence.
    assert provenance['trace_module_sha256'].startswith('bb67a33b')
    assert provenance['torch'] and provenance['transformers']
    assert provenance['registry_source'].endswith('registry/layouts')


# --------------------------------------------------------------- synthetic fixtures

@pytest.fixture(scope='module')
def fixtures(tmp_path_factory):
    return {row['family']: row for row in build_trace_all(tmp_path_factory.mktemp('trace6'))}


@pytest.mark.parametrize('family', TRACE_FAMILIES)
def test_read_side_verifies_on_the_synthetic_fixture(family, fixtures):
    row = fixtures[family]
    assert row['ok'] is True and row['refusal'] is None
    assert row['hidden'] == TRACE_GEOMETRY['hidden']
    assert row['discovered'] == {
        layer: [f'blk.{layer}.attn_output.weight', f'blk.{layer}.{TRACE_DOWN[family]}.weight']
        for layer in range(TRACE_GEOMETRY['layers'])}


@pytest.mark.parametrize('family', ['cohere', 'mixtral', 'olmoe', 'granitemoe'])
def test_discovery_reports_hidden_wide_reads_as_unmapped_not_as_writes(family, fixtures):
    """q/k/v share the hidden width; a dimension rule would misread them as writes."""
    row = fixtures[family]
    assert row['unmapped_writeback_width'] == [
        f'blk.{layer}.attn_{name}.weight'
        for layer in range(TRACE_GEOMETRY['layers']) for name in ('k', 'q', 'v')]


@pytest.mark.parametrize('family', ['gpt2', 'gpt_neox'])
def test_a_fused_qkv_is_never_discovered_as_a_write(family, fixtures):
    assert fixtures[family]['unmapped_writeback_width'] == []
    tensors = [name for names in fixtures[family]['discovered'].values() for name in names]
    assert not any('qkv' in name for name in tensors)


@pytest.mark.parametrize('family', TRACE_FAMILIES)
def test_a_missing_writeback_is_named_not_summarised(family, tmp_path):
    path = tmp_path / f'{family}-missing.gguf'
    write_trace(path, family, drop=f'blk.{{layer}}.{TRACE_DOWN[family]}')
    report = verify_read(family, path)
    assert report['ok'] is False
    assert [row['name'] for row in report['missing']] == [
        f'blk.{layer}.{TRACE_DOWN[family]}.weight' for layer in range(TRACE_GEOMETRY['layers'])]
    assert report['refusal'].startswith(f'blk.0.{TRACE_DOWN[family]}.weight')


@pytest.mark.parametrize('family', TRACE_FAMILIES)
def test_a_skewed_writer_width_is_named(family, tmp_path):
    path = tmp_path / f'{family}-skew.gguf'
    write_trace(path, family, skew=('blk.{layer}.attn_output', (64, 32)))
    report = verify_read(family, path)
    assert report['ok'] is False
    assert {row['name'] for row in report['width_mismatch']} == {
        f'blk.{layer}.attn_output.weight' for layer in range(TRACE_GEOMETRY['layers'])}


def test_a_headerless_gpt2_fixture_does_not_invent_head_geometry(tmp_path):
    """Without head_count/key_length the qkv width is a missing fact, not 3 * hidden."""
    path = tmp_path / 'gpt2-headerless.gguf'
    write_trace(path, 'gpt2', with_header=False)
    report = verify_read('gpt2', path)
    assert report['ok'] is False
    assert any('qkv_out' in fact for fact in report['missing_facts'])


def test_the_trace_fixtures_are_written_by_the_projects_writer(fixtures):
    """The builder returns real GGUF v3 files, not a torch model or a stub."""
    for row in fixtures.values():
        with open(row['path'], 'rb') as handle:
            assert handle.read(4) == b'GGUF'
        shapes = ggufgeom.gguf_weight_shapes(row['path'], include_experts=True)
        assert shapes['blk.0.attn_output.weight'][-1] == TRACE_GEOMETRY['hidden']
