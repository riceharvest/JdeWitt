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
from jdewitt.layouts import (ARCHITECTURE_LAYOUT, LAYOUTS, VARIANT_SELECTORS,
                             artifact_facts, discovery_status, layout_catalog,
                             load_read_reports, verify_read)


def _all_rows(spec):
    """Base rows plus every variant's rows: the whole table the layout names."""
    return list(spec['tensors']) + [row for body in (spec.get('variants') or {}).values()
                                    for row in body['tensors']]


def test_both_families_are_declared_with_read_and_write_sides():
    assert set(LAYOUTS) == {'mla', 'hybrid-linear-full', 'gpt2', 'gpt_neox', 'cohere',
                            'mixtral', 'olmoe', 'granitemoe'}
    for name, spec in LAYOUTS.items():
        roles = {row[0] for row in _all_rows(spec)}
        assert roles == {'read', 'write'}, name
        # Every layout has to name a residual-write path on both sides, or an
        # edit could be planned against a side the block does not have.
        read = [row[1] for row in _all_rows(spec) if row[0] == 'read']
        write = [row[1] for row in _all_rows(spec) if row[0] == 'write']
        assert any('q_a' in row or 'attn_qkv' in row or 'attn_q' in row for row in read)
        assert any('attn_output' in row or 'ssm_out' in row for row in write)


def test_mla_declares_the_deepseek_names_verbatim():
    """The five HF names and their llama.cpp tensor spellings both appear."""
    declared = set(LAYOUTS['mla']['templates'])
    for gguf_name in ('blk.{layer}.attn_q_a', 'blk.{layer}.attn_q_b',
                      'blk.{layer}.attn_kv_a_mqa', 'blk.{layer}.attn_kv_b',
                      'blk.{layer}.attn_output'):
        assert gguf_name in declared
    assert {'blk.{layer}.attn_k_b', 'blk.{layer}.attn_v_b'} <= declared
    # The full-rank query is the other storage form of the same read.
    assert 'blk.{layer}.attn_q' in declared
    # The writeback the edit path uses, and the MoE down projection, are named.
    assert 'blk.{layer}.ffn_down_exps' in declared
    assert 'blk.{layer}.ffn_down_shexp' in declared


def test_mla_variants_split_the_query_by_the_header_fact():
    """q_lora_rank present -> q_a/q_b; absent -> one full-rank attn_q."""
    variants = LAYOUTS['mla']['variants']
    assert set(variants) == {'q-lora', 'full-rank-query'}
    assert variants['q-lora']['selects'] == 'q_lora_rank'
    assert variants['full-rank-query']['selects'] == 'no_q_lora_rank'
    lora = {row[1] for row in variants['q-lora']['tensors']}
    full = {row[1] for row in variants['full-rank-query']['tensors']}
    assert {'blk.{layer}.attn_q_a', 'blk.{layer}.attn_q_a_norm',
            'blk.{layer}.attn_q_b'} == lora
    assert full == {'blk.{layer}.attn_q'}
    # Neither table silently covers the other's storage.
    assert not lora & full
    # Every selector state has exactly one variant, or a file would be checked
    # against a table describing the other storage form.
    assert sorted(body['selects'] for body in variants.values()) == sorted(VARIANT_SELECTORS)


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


def test_the_existing_layouts_keep_their_status_without_reports():
    catalog = architecture_catalog()
    assert len(catalog['architectures']) == 68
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
        # Every variant must add a required name of its own: a variant that only
        # adds optional rows is a table a file with none of them would satisfy.
        for variant, body in (spec.get('variants') or {}).items():
            assert body['required_by_kind'], f'{name}/{variant} requires nothing'


# --- MLA full-rank query path ------------------------------------------------

def test_full_rank_query_is_selected_by_the_absent_q_lora_rank(tmp_path):
    """The V2-Lite storage form: no q latent, one attn_q at its own plane pair."""
    path = tmp_path / 'full-rank.gguf'
    write_mla(path, full_rank_query=True)
    report = verify_read('mla', path)
    assert report['ok'] is True, report.get('refusal')
    assert report['variant'] == 'full-rank-query'
    assert report['variant_selector'] == 'no_q_lora_rank'
    assert report['q_lora_rank'] is None
    # The names the real DeepSeek-V2-Lite GGUF carries, resolved on every layer.
    assert 'blk.{layer}.attn_q' in report['resolved']['read']
    assert {'blk.{layer}.attn_kv_a_mqa', 'blk.{layer}.attn_kv_a_norm'} <= set(report['resolved']['read'])
    assert {'blk.{layer}.attn_kv_b', 'blk.{layer}.attn_output'} <= set(report['resolved']['write'])
    # The q-LoRA names are not part of this table at all, so they are neither
    # declared nor reported missing.
    declared = set(report['declared']['read']) | set(report['declared']['write'])
    assert not any('attn_q_a' in template or 'attn_q_b' in template for template in declared)
    # The declared width is the tensor's own (out, in) pair, resolved from the
    # artifact's stated head geometry rather than from attn_q itself.
    assert report['fact_source']['q_full'] == 'ne = (hidden, n_head * (qk_nope + qk_rope))'


def test_full_rank_query_width_is_checked_on_both_planes(tmp_path):
    """A full-rank attn_q at the wrong out width must fail with both numbers."""
    path = tmp_path / 'full-rank-skewed.gguf'
    write_mla(path, full_rank_query=True,
              skew=('blk.{layer}.attn_q', (MLA['hidden'], MLA['n_head'] * 8)))
    report = verify_read('mla', path)
    assert report['ok'] is False
    mismatch = report['width_mismatch'][0]
    assert mismatch['name'].endswith('attn_q.weight')
    assert mismatch['declared'] == (MLA['hidden'], MLA['n_head'] * (MLA['qk_nope'] + MLA['qk_rope']))
    assert mismatch['actual_axis'] == [MLA['hidden'], MLA['n_head'] * 8]


def test_a_full_rank_file_without_attn_q_refuses_by_name(tmp_path):
    path = tmp_path / 'full-rank-no-q.gguf'
    write_mla(path, full_rank_query=True, drop='blk.{layer}.attn_q')
    report = verify_read('mla', path)
    assert report['ok'] is False
    assert report['variant'] == 'full-rank-query'
    assert report['refusal'] == 'blk.0.attn_q.weight does not resolve in this artifact'


def test_a_q_lora_file_that_lost_q_a_is_not_reread_as_full_rank(tmp_path):
    """Selection is the header fact, never "which tensor happens to be here"."""
    path = tmp_path / 'q-lora-no-qa.gguf'
    write_mla(path, drop='blk.{layer}.attn_q_a')
    report = verify_read('mla', path)
    assert report['variant'] == 'q-lora'
    assert report['ok'] is False
    assert report['refusal'].startswith('blk.0.attn_q_a.weight')
    # attn_q overlaps nothing: the full-rank table was not silently substituted.
    assert 'blk.{layer}.attn_q' not in report['declared']['read']


def test_an_explicit_q_lora_rank_of_zero_is_the_absent_form(tmp_path):
    """llama.cpp spells the same absence as 0; the selector must read it so."""
    path = tmp_path / 'zero-rank.gguf'
    write_mla(path, full_rank_query=True,
              header_extra={'deepseek2.attention.q_lora_rank': 0})
    report = verify_read('mla', path)
    assert report['ok'] is True, report.get('refusal')
    assert report['variant'] == 'full-rank-query'
    assert report['q_lora_rank'] is None
    assert 'header states 0' in report['fact_source']['q_lora_rank']


# --- per-architecture read_verified -----------------------------------------

def test_a_pass_labels_only_the_architecture_spelling_it_was_taken_on(tmp_path):
    """The recorded defect: one qwen35 pass used to label seven architectures."""
    path = tmp_path / 'hybrid.gguf'
    write_hybrid(path)
    passed = verify_read('hybrid', path)
    assert passed['ok'] is True
    # The same report, re-declared as a Qwen3.5 text backbone artifact.
    qwen35 = dict(passed, gguf_architecture='qwen35')
    reports = {'hybrid-linear-full': qwen35}

    assert discovery_status('qwen3_5', reports)['status'] == 'read_verified'
    assert discovery_status('qwen3_5_text', reports)['status'] == 'read_verified'
    for sibling in ('qwen3_5_moe', 'qwen3_5_moe_text', 'qwen3_next', 'qwen4_exp',
                    'qwen4_exp_text'):
        status = discovery_status(sibling, reports)
        assert status['status'] == 'declared_unverified', sibling
        assert status['detail']
    # qwen4_exp is not even bound to a spelling: nothing can label it today.
    assert discovery_status('qwen4_exp', reports)['spellings'] == []

    # And a qwen3next report labels only qwen3_next.
    qwen3next = dict(passed, gguf_architecture='qwen3next')
    assert discovery_status('qwen3_next', {'hybrid-linear-full': qwen3next})['status'] \
        == 'read_verified'
    assert discovery_status('qwen3_5', {'hybrid-linear-full': qwen3next})['status'] \
        == 'declared_unverified'


def test_deepseek_v2_needs_both_storage_forms_but_v3_needs_only_q_lora(tmp_path):
    lora_path = tmp_path / 'lora.gguf'
    full_path = tmp_path / 'full.gguf'
    write_mla(lora_path)
    write_mla(full_path, full_rank_query=True)
    lora = verify_read('mla', lora_path)
    full = verify_read('mla', full_path)
    assert lora['ok'] is True and full['ok'] is True

    both = {'mla:q-lora': lora, 'mla:full-rank-query': full}
    assert discovery_status('deepseek_v2', both)['status'] == 'read_verified'
    assert discovery_status('deepseek_v3', both)['status'] == 'read_verified'
    # deepseek32 is a different spelling: a deepseek2 artifact cannot stand for it.
    assert discovery_status('deepseek_v32', both)['status'] == 'declared_unverified'
    assert discovery_status('deepseek_v32', both)['spellings'] == ['deepseek32']
    # deepseek_v4 has no declared spelling at all.
    assert discovery_status('deepseek_v4', both)['status'] == 'declared_unverified'
    assert discovery_status('deepseek_v4', both)['spellings'] == []

    # One storage form is not both: V2 is declared in each, so it stays unverified.
    only_lora = {'mla:q-lora': lora}
    status = discovery_status('deepseek_v2', only_lora)
    assert status['status'] == 'declared_unverified'
    assert 'full-rank-query' in status['detail']
    # V3 never uses the full-rank form, so its q-LoRA pass is complete.
    assert discovery_status('deepseek_v3', only_lora)['status'] == 'read_verified'


def test_two_storage_forms_of_one_layout_are_kept_apart_in_a_report_dir(tmp_path):
    lora_path = tmp_path / 'lora.gguf'
    full_path = tmp_path / 'full.gguf'
    write_mla(lora_path)
    write_mla(full_path, full_rank_query=True)
    reports = tmp_path / 'reports'
    reports.mkdir()
    for name, report in (('lora', verify_read('mla', lora_path)),
                         ('full', verify_read('mla', full_path))):
        (reports / f'{name}.json').write_text(json.dumps(report))
    loaded = load_read_reports(reports)
    assert set(loaded) == {'mla:q-lora', 'mla:full-rank-query'}
    assert discovery_status('deepseek_v2', loaded)['status'] == 'read_verified'
