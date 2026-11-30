# SPDX-License-Identifier: AGPL-3.0-or-later
"""MLA and hybrid read-side layouts: declarations, the check, and its refusals.

These tests never load a model and never touch a GPU. Every artifact they read is
a synthetic GGUF the project's own writer just produced, so a failure names the
tensor and the width rather than a download that did not happen.
"""
import json

from jdewitt.architectures import ARCHITECTURES, architecture_catalog
from jdewitt.layoutfixtures import (FIXTURES, MLA, build_all, write_hybrid,
                                    write_mla)
from jdewitt.layouts import (ARCHITECTURE_LAYOUT, LAYOUTS, artifact_facts,
                             discovery_status, layout_catalog, load_read_reports,
                             verify_read)


def test_both_families_are_declared_with_read_and_write_sides():
    assert set(LAYOUTS) == {'mla', 'hybrid-linear-full'}
    for name, spec in LAYOUTS.items():
        roles = {row[0] for row in spec['tensors']}
        assert roles == {'read', 'write'}, name
        # Every layout has to name a residual-write path on both sides, or an
        # edit could be planned against a side the block does not have.
        read = [row[1] for row in spec['tensors'] if row[0] == 'read']
        write = [row[1] for row in spec['tensors'] if row[0] == 'write']
        assert any('q_a' in row or 'attn_qkv' in row or 'attn_q' in row for row in read)
        assert any('attn_output' in row or 'ssm_out' in row for row in write)


def test_mla_declares_the_deepseek_names_verbatim():
    """The five HF names and their llama.cpp tensor spellings both appear."""
    declared = {row[1] for row in LAYOUTS['mla']['tensors']}
    for gguf_name in ('blk.{layer}.attn_q_a', 'blk.{layer}.attn_q_b',
                      'blk.{layer}.attn_kv_a_mqa', 'blk.{layer}.attn_kv_b',
                      'blk.{layer}.attn_output'):
        assert gguf_name in declared
    assert {'blk.{layer}.attn_k_b', 'blk.{layer}.attn_v_b'} <= declared
    # The writeback the edit path uses, and the MoE down projection, are named.
    assert 'blk.{layer}.ffn_down_exps' in declared
    assert 'blk.{layer}.ffn_down_shexp' in declared


def test_every_mla_architecture_in_the_adapter_table_is_declared():
    for name in ('deepseek_v2', 'deepseek_v3', 'deepseek_v32', 'deepseek_v4'):
        assert ARCHITECTURE_LAYOUT[name] == 'mla'
        assert name in ARCHITECTURES


def test_hybrid_names_both_block_kinds_and_does_not_claim_other_hybrids():
    declared = {row[1] for row in LAYOUTS['hybrid-linear-full']['tensors']}
    assert 'blk.{layer}.ssm_out' in declared      # linear block writeback
    assert 'blk.{layer}.attn_output' in declared  # full-attention writeback
    assert 'blk.{layer}.attn_qkv' in declared
    # Other hybrid families have different linear-block names; claiming them here
    # would put a name in a table no check could ever resolve.
    for other in ('lfm2', 'nemotron_h', 'bailing_hybrid', 'hy_v3', 'glm5_next'):
        assert other not in ARCHITECTURE_LAYOUT


def test_honest_fixtures_verify_and_broken_ones_name_the_exact_tensor(tmp_path):
    rows = build_all(tmp_path)
    assert len(rows) == len(FIXTURES)
    for row in rows:
        assert row['ok'] is row['expect_pass'], row
        if row['expect_pass']:
            assert row['refusal'] is None
        else:
            assert row['refusal'], row['name']


def test_verify_read_names_the_missing_tensor_not_a_summary(tmp_path):
    path = tmp_path / 'missing.gguf'
    write_mla(path, drop='blk.{layer}.attn_kv_a_norm')
    report = verify_read('mla', path)
    assert report['ok'] is False
    assert [entry['name'] for entry in report['missing']] == [
        f'blk.{layer}.attn_kv_a_norm.weight' for layer in range(MLA['layers'])]
    assert report['refusal'].startswith('blk.0.attn_kv_a_norm.weight')


def test_verify_read_names_the_width_mismatch_with_both_numbers(tmp_path):
    path = tmp_path / 'skewed.gguf'
    write_mla(path, skew=('blk.{layer}.attn_q_b', (16, 64)))
    report = verify_read('mla', path)
    assert report['ok'] is False
    mismatch = report['width_mismatch'][0]
    assert mismatch['name'].endswith('attn_q_b.weight')
    assert mismatch['declared'] == MLA['n_head'] * (MLA['qk_nope'] + MLA['qk_rope'])
    assert mismatch['actual_axis'] == 64


def test_headerless_fixture_still_resolves_its_widths(tmp_path):
    """The width rules have to work from the tensor table, not only the header."""
    path = tmp_path / 'headerless.gguf'
    write_mla(path, with_header=False)
    report = verify_read('mla', path)
    assert report['ok'] is True, report.get('refusal')
    assert report['fact_source']['hidden'] == 'modal writeback output width'
    assert 'headerless' in report['artifact']


def test_fused_moe_variants_resolve_the_stacked_down_projection(tmp_path):
    """The 3-D expert stack's residual axis is ne[1], not ne[-1]."""
    for name in ('mla', 'hybrid'):
        path = tmp_path / f'{name}-moe.gguf'
        writer = write_mla if name == 'mla' else write_hybrid
        writer(path)
        report = verify_read(name, path)
        assert report['ok'] is True, report.get('refusal')
        # ffn_down_exps is ne=(ffn, hidden, experts): the residual width is the
        # middle axis. A rule that tested ne[-1] would compare the expert count.
        assert 'blk.{layer}.ffn_down_exps' in report['resolved']['write']
        assert not report['width_mismatch']


def test_a_hybrid_artifact_with_one_block_kind_is_refused(tmp_path):
    path = tmp_path / 'single.gguf'
    write_hybrid(path, both_kinds=False)
    report = verify_read('hybrid', path)
    assert report['ok'] is False
    assert 'linear/SSM block' in report['refusal']


def test_the_wrong_gguf_architecture_is_refused_not_checked(tmp_path):
    """A deepseek2 file is not a qwen3next hybrid however many names collide."""
    path = tmp_path / 'mla.gguf'
    write_mla(path)
    report = verify_read('hybrid', path)
    assert report['ok'] is False
    assert "general.architecture='deepseek2'" in report['refusal']
    assert report['missing'] == []  # refused on the shape, not on a name


def test_read_verified_needs_a_passed_report_on_the_declared_architecture(tmp_path):
    path = tmp_path / 'mla.gguf'
    write_mla(path)
    passed = verify_read('mla', path)
    assert passed['ok'] is True

    # No report at all.
    assert discovery_status('deepseek_v3')['status'] == 'declared_unverified'
    # A passed report on the right declared arch.
    assert discovery_status('deepseek_v3', {'mla': passed})['status'] == 'read_verified'
    # A passed report that names another block shape.
    foreign = dict(passed, gguf_architecture='qwen3next')
    status = discovery_status('deepseek_v3', {'mla': foreign})
    assert status['status'] == 'declared_unverified'
    assert 'block shapes' in status['detail']


def test_a_failing_report_never_labels_a_layout(tmp_path):
    path = tmp_path / 'mla.gguf'
    write_mla(path, drop='blk.{layer}.attn_output')
    failed = verify_read('mla', path)
    assert failed['ok'] is False
    assert discovery_status('deepseek_v3', {'mla': failed})['status'] == 'declared_unverified'
    assert layout_catalog({'mla': failed})['mla']['status'] == 'declared_unverified'


def test_the_62_existing_layouts_keep_their_status_without_reports():
    catalog = architecture_catalog()
    assert len(catalog['architectures']) == 62
    assert catalog['read_verified_architectures'] == []
    for name, row in catalog['architectures'].items():
        assert row['adapter'] is True
        assert row['full_checkpoint_b70_verified'] is False
        assert row['read_side']['status'] in ('declared_unverified', 'unclassified')


def test_architectures_json_stays_within_its_published_schema():
    from jdewitt.schemas import SCHEMAS, validate_against
    report = validate_against(architecture_catalog(), SCHEMAS['architectures.command.json'])
    assert report == []


def test_read_reports_skip_unrelated_json_and_keep_the_failing_verdict(tmp_path):
    good = tmp_path / 'good.json'
    good.write_text(json.dumps({'layout': 'mla', 'ok': True, 'resolved': {'read': [], 'write': []},
                                'gguf_architecture': 'deepseek2'}))
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps({'layout': 'mla', 'ok': False, 'resolved': {'read': [], 'write': []},
                               'refusal': 'blk.0.attn_q_a.weight does not resolve'}))
    (tmp_path / 'unrelated.json').write_text(json.dumps({'something': 'else'}))
    reports = load_read_reports(tmp_path)
    assert set(reports) == {'mla'}
    # The failing report is the one the directory agrees to.
    assert reports['mla']['ok'] is False


def test_artifact_facts_never_invents_a_width_it_cannot_derive(tmp_path):
    """A file with no kv latent norm and no rope key leaves the fact missing."""
    path = tmp_path / 'sparse.gguf'
    # Drop the norm that would state kv_lora_rank and keep no rope.dimension_count,
    # so the fused attn_kv_a_mqa width alone cannot separate latent from rope.
    write_mla(path, with_header=False, drop='blk.{layer}.attn_kv_a_norm')
    facts = artifact_facts(__import__('gguf').GGUFReader(str(path)))
    assert facts['facts']['kv_lora_rank'] is None
    report = verify_read('mla', path)
    assert report['ok'] is False
    assert any('kv_lora_rank' in entry for entry in report['missing_facts'])


def test_a_hybrid_that_loses_its_ssm_writeback_is_refused(tmp_path):
    """The vacuous pass guard: rows alone cannot require ssm_out on linear blocks."""
    path = tmp_path / 'no-ssm.gguf'
    write_hybrid(path, drop='blk.{layer}.ssm_out')
    report = verify_read('hybrid', path)
    assert report['ok'] is False
    assert report['refusal'].startswith('blk.0.ssm_out.weight')
    # The requirement is a per-kind group, not an optional-absent note.
    kind_group = next(group for group in report['groups']
                      if group['group'] == 'required on linear blocks')
    assert kind_group['ok'] is False


def test_every_layout_declares_a_required_name_per_block_kind():
    """A layout with no required names per kind could verify a file with none."""
    from jdewitt.layouts import REQUIRED_BY_KIND
    for name, spec in LAYOUTS.items():
        required = REQUIRED_BY_KIND[name]
        assert set(required) == set(spec['layer_kinds']), name
        for kind, names in required.items():
            assert names, f'{name}/{kind} declares no required name'
