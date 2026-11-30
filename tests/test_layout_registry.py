# SPDX-License-Identifier: AGPL-3.0-or-later
"""The declarative layout registry reproduces the code it replaced, and stays honest.

The 62 layouts used to be one Python dict. Moving them into ``registry/layouts/``
must not change a single edit, so this file pins the resolved table against a
frozen snapshot of the old table (``tests/fixtures/legacy-layouts.json``): count,
names, every pattern list, the fused-transpose flag and the bottleneck spec. It
also proves the loader refuses the mistakes a hand-edited YAML invites (an unknown
key, a read/write overlap, a bad expert axis), and that discovery still resolves
every registered name and the loop fixture artifact.

No torch, no model, no GPU: this is configuration plus one GGUF header read.
"""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from jdewitt import architectures, ggufgeom, layouts

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / 'tests' / 'fixtures' / 'legacy-layouts.json').read_text())
LOOP = ROOT / 'verification' / 'space' / 'fixtures' / 'loop'
LOOP_GGUF = LOOP / 'repos' / 'jdewitt__loop-fixture' / 'model-Q4_K_M.gguf'
SPEC_KEYS = ('layers', 'attn', 'mlp', 'attn_in', 'mlp_in', 'fused_transposed')


def legacy_layouts(document=None):
    """Rebuild the frozen legacy table from its shared base plus per-layout deltas."""
    document = document or FIXTURE
    return {name: {**document['base'], **document['deltas'].get(name, {})}
            for name in document['names']}


def _canonical(spec):
    return {key: (list(spec[key]) if isinstance(spec[key], tuple) else spec[key])
            for key in SPEC_KEYS if key in spec}


# --------------------------------------------------------------- registry fidelity

def test_registry_reproduces_the_frozen_legacy_table_byte_for_byte():
    """The one assertion that matters: moving the table out of code changed nothing.

    Layouts registered after the freeze (``layouts.EXTENSION_LAYOUTS``) are not
    part of this table; they are accounted for separately below.
    """
    registry = layouts.load_layouts()
    legacy_table = legacy_layouts()
    assert len(registry) == FIXTURE['count'] + len(layouts.EXTENSION_LAYOUTS) == 68
    assert tuple(sorted(registry)) == tuple(sorted([*legacy_table, *layouts.EXTENSION_LAYOUTS]))
    assert set(legacy_table) <= set(registry)
    resolved = {name: _canonical(registry[name]) for name in legacy_table}
    legacy = {name: _canonical(spec) for name, spec in legacy_table.items()}
    assert resolved == legacy
    body = json.dumps(legacy, sort_keys=True, separators=(',', ':'))
    assert hashlib.sha256(body.encode()).hexdigest() == FIXTURE['sha256']


def test_registered_names_and_order_are_unchanged():
    assert architectures.NAMES == tuple(sorted([*FIXTURE['names'], *layouts.EXTENSION_LAYOUTS]))
    assert len(architectures.NAMES) == 62 + len(layouts.EXTENSION_LAYOUTS)
    assert set(architectures.ARCHITECTURES) == set(architectures.NAMES)


@pytest.mark.parametrize('group', ['layers', 'attn', 'mlp', 'attn_in', 'mlp_in'])
def test_every_layout_carries_a_nonempty_table_for_each_group(group):
    for name, spec in layouts.load_layouts().items():
        assert spec[group], f'{name} has no {group} patterns'


def test_the_five_special_cases_still_carry_their_deltas():
    registry = layouts.load_layouts()
    assert registry['gpt_oss']['fused_transposed'] is True
    assert registry['gpt_oss']['expert_dim'] == -1
    assert all(registry[name]['fused_transposed'] is False
               for name in registry if name != 'gpt_oss')
    assert registry['spark2_5']['attn_in'] == ('self_attn.q_k_v_proj',)
    for name in ('muse_spark', 'muse_spark_text'):
        assert registry[name]['mlp'] == ('mlp.down_proj', 'mlp.post_expert_proj')
    for name in ('nemotron_h', 'nemotron_h_omni'):
        assert registry[name]['mlp_bottleneck_output'] == 'mixer.fc2_latent_proj'
        assert registry[name]['mlp_bottleneck_targets'] == ('mixer.fc2_latent_proj',
                                                            'mixer.shared_experts.down_proj')


def test_widths_are_declared_and_every_layout_is_config_sourced_by_default():
    registry = layouts.load_layouts()
    for name, spec in registry.items():
        assert spec['width_source'] in layouts.WIDTH_SOURCES
        assert spec['expert_dim'] in layouts.EXPERT_DIMS
    assert {spec['width_source'] for spec in registry.values()} == {'config'}


def test_families_span_the_registry_and_each_name_is_declared_once():
    registry = layouts.load_layouts()
    families = {spec['family'] for spec in registry.values()}
    assert len(families) == 18
    for name in layouts.EXTENSION_LAYOUTS:
        assert registry[name]['family'] == name
    assert sum(1 for spec in registry.values() if spec['family'] == 'llama') == 6
    assert sum(1 for spec in registry.values() if spec['family'] == 'qwen') == 15


def test_the_packaged_snapshot_matches_the_registry():
    """A wheel installs without registry/, so the generated snapshot must not drift."""
    assert layouts.export_snapshot(ROOT / 'registry') == json.loads(
        (ROOT / 'jdewitt' / 'assets' / 'layouts.json').read_text())


def test_gguf_writeback_table_matches_discovery():
    """The recipe layer names tensors from the same table discovery matches on."""
    table = layouts.load_registry()['gguf']
    for kind in ('attn', 'mlp'):
        for suffix in table[kind]:
            assert ggufgeom.WRITEBACK_TENSOR.match(suffix), suffix
    for suffix in ('attn_q', 'attn_k', 'attn_v', 'ffn_gate', 'ffn_up'):
        assert not ggufgeom.WRITEBACK_TENSOR.match(suffix), suffix
    assert set(table['attn_in']) | set(table['mlp_in']) == {'attn_q', 'attn_k', 'attn_v',
                                                            'ffn_gate', 'ffn_up'}


# ------------------------------------------------------------------ loader refusals

def _copy_registry(tmp_path):
    target = tmp_path / 'layouts'
    shutil.copytree(ROOT / 'registry' / 'layouts', target)
    return target


def test_loader_refuses_an_unknown_key(tmp_path):
    directory = _copy_registry(tmp_path)
    path = directory / 'llama.yaml'
    document = path.read_text().replace('layouts:', 'bogus_key: 1\nlayouts:')
    path.write_text(document)
    with pytest.raises(layouts.LayoutRegistryError, match='unknown key'):
        layouts.load_layouts_from(directory)


def test_loader_refuses_a_read_write_overlap(tmp_path):
    directory = _copy_registry(tmp_path)
    path = directory / 'llama.yaml'
    path.write_text(path.read_text().replace('  llama: {}',
                                             '  llama:\n    attn_in: [self_attn.o_proj]'))
    with pytest.raises(layouts.LayoutRegistryError, match='both'):
        layouts.load_layouts_from(directory)


def test_loader_refuses_a_transposed_expert_axis_that_contradicts_the_flag(tmp_path):
    directory = _copy_registry(tmp_path)
    path = directory / 'gpt-oss.yaml'
    path.write_text(path.read_text().replace('expert_dim: -1', 'expert_dim: -2'))
    with pytest.raises(layouts.LayoutRegistryError, match='expert_dim'):
        layouts.load_layouts_from(directory)


def test_loader_refuses_a_duplicate_name(tmp_path):
    directory = _copy_registry(tmp_path)
    path = directory / 'gemma.yaml'
    path.write_text(path.read_text().replace('  gemma: {}', '  llama: {}'))
    with pytest.raises(layouts.LayoutRegistryError, match='more than once'):
        layouts.load_layouts_from(directory)


def test_loader_refuses_a_file_without_a_defaults_table(tmp_path):
    directory = _copy_registry(tmp_path)
    (directory / '_defaults.yaml').unlink()
    with pytest.raises(layouts.LayoutRegistryError, match='defaults'):
        layouts.load_layouts_from(directory)


def test_loader_refuses_a_wrong_schema(tmp_path):
    directory = _copy_registry(tmp_path)
    path = directory / 'llama.yaml'
    path.write_text(path.read_text().replace(layouts.SCHEMA, 'something-else'))
    with pytest.raises(layouts.LayoutRegistryError, match='schema'):
        layouts.load_layouts_from(directory)


# --------------------------------------------------------------------- discovery

def test_discovery_resolves_every_registered_name_to_a_spec():
    for name in architectures.NAMES:
        spec = architectures.layout_spec(name)
        assert spec['layers'] and spec['attn'] and spec['mlp']
    with pytest.raises(ValueError, match='not a registered layout'):
        architectures.layout_spec('not_a_real_model_type')


def test_the_loop_fixture_header_resolves_as_a_width_sourced_artifact():
    """The fixture is not a registered layout; its own tensor table must still answer.

    `discover_writeback_targets` reads only the header, and the recipe layer reads
    the same table — proving both sides agree on the artifact's real tensor names
    without any per-model entry for `loopfixture`.
    """
    if not LOOP_GGUF.is_file():
        pytest.skip('the repo loop fixture is not present in this checkout')
    shapes = ggufgeom.gguf_weight_shapes(LOOP_GGUF)
    width = ggufgeom.inferred_hidden_width(shapes)
    assert width == 256
    found = ggufgeom.discover_writeback_targets(shapes, width)
    assert found['targets'] == {0: ['blk.0.attn_output.weight', 'blk.0.ffn_down.weight'],
                                1: ['blk.1.attn_output.weight', 'blk.1.ffn_down.weight']}
    assert found['unmapped_writeback_width'] == ['blk.0.attn_q.weight', 'blk.1.attn_q.weight']
    from jdewitt import recipes
    surface = recipes.artifact_surface(LOOP_GGUF)
    assert surface['architecture'] == 'loopfixture'
    assert surface['width'] == 256
    assert surface['layers'] == 2
    assert surface['kinds']['attn'] == {0: ['blk.0.attn_output.weight'],
                                        1: ['blk.1.attn_output.weight']}
    assert surface['kinds']['mlp'] == {0: ['blk.0.ffn_down.weight'],
                                       1: ['blk.1.ffn_down.weight']}
    assert surface['kinds']['attn_in'] == {0: ['blk.0.attn_q.weight'],
                                           1: ['blk.1.attn_q.weight']}
    # the discovered names are exactly what the registry's table would predict
    assert surface['kinds']['attn'][0] == [f'blk.0.{layouts.load_registry()["gguf"]["attn"][0]}.weight']


def test_architectures_command_reports_the_registry_source():
    catalog = architectures.architecture_catalog()
    assert catalog['registry']['layouts'] == 68
    assert catalog['registry']['schema'] == layouts.SCHEMA
    assert len(catalog['architectures']) == 68
