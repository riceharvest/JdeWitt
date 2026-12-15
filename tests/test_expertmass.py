# SPDX-License-Identifier: AGPL-3.0-or-later
"""`expertmass.mass_report`: the refusal-mass split, the cap, and the refusal to guess.

Every fixture here is a routing record written by hand from the V1 shape in the swarm
contract, so the expected numbers can be added up on paper. The point of each test is a
number or a typed refusal that would be wrong if the estimator quietly filled a gap with
zero: an unmeasured expert is not a zero, a ratio off a tiny baseline is capped rather
than reported as a huge float, and an undeclared footprint is neither "nothing was
edited" nor "everything was edited".

The hand-countable split fixtures are run with ``clip_quantile=1.0`` -- the clip switched
off -- so the expected numbers are the gate weights themselves. The clip has its own
tests, at the default and at a declared median.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jdewitt import expertmass
from jdewitt.expertmass import ExpertMassRefused, mass_report

ROOT = Path(__file__).resolve().parents[1]
NO_CLIP = 1.0


def routing_row(row_id, entries, kind='refusal', stage=None, measured=True, **extra):
    """One V1 routing record: ``entries`` is ``[(layer, experts, weights)]``."""
    row = {'id': row_id, 'kind': kind, 'routing_measured': bool(measured),
           'routing_source': 'gate' if measured else 'absent',
           'routing': [{'layer': layer, 'experts': list(experts), 'weights': list(weights)}
                       for layer, experts, weights in entries]}
    if stage is not None:
        row['stage'] = stage
    row.update(extra)
    return row


def countable_rows():
    """2 rows x 2 layers = 4.0 units of mass, every cell addable by hand.

    layer 0: r1 -> e0 .75, e1 .25 ; r2 -> e0 .50, e2 .50
    layer 1: r1 -> e2 .60, e3 .40 ; r2 -> e2 .25, e3 .75
    """
    return [
        routing_row('r1', [(0, [0, 1], [0.75, 0.25]), (1, [2, 3], [0.60, 0.40])]),
        routing_row('r2', [(0, [0, 2], [0.50, 0.50]), (1, [2, 3], [0.25, 0.75])]),
    ]


def cells_of(report, field):
    return {f"{row['layer']}.{row['expert']}": row[field] for row in report['per_expert']}


# ------------------------------------------------------------------- in/out split

def test_in_out_split_is_the_arithmetic():
    report = mass_report(countable_rows(), footprint=[0], clip_quantile=NO_CLIP)
    totals = report['totals']
    assert report['schema'] == 'jdewitt-expert-mass-v1'
    assert totals['refusal_mass'] == 4.0            # 2 rows, 2 layers, gate weights sum to 1
    assert totals['inside_footprint'] == 2.0        # layer 0: 1.25 + 0.25 + 0.50
    assert totals['outside_footprint'] == 2.0       # layer 1: 0.85 + 1.15
    assert totals['share_outside'] == 0.5
    assert totals['expert_cells_inside'] == 3
    assert totals['expert_cells_outside'] == 2
    assert cells_of(report, 'mass') == {'0.0': 1.25, '0.1': 0.25, '0.2': 0.5,
                                        '1.2': 0.85, '1.3': 1.15}
    assert cells_of(report, 'inside') == {'0.0': True, '0.1': True, '0.2': True,
                                          '1.2': False, '1.3': False}


def test_mass_is_conserved():
    report = mass_report(countable_rows(), footprint=[(0, 0), (1, 3)], clip_quantile=NO_CLIP)
    totals = report['totals']
    assert totals['inside_footprint'] + totals['outside_footprint'] == totals['refusal_mass']


def test_expert_cell_footprint_narrows_the_split():
    """A per-expert axis file names cells, not layers: one plane inside, the rest outside."""
    report = mass_report(countable_rows(), footprint=[(0, 0), (1, 3)], clip_quantile=NO_CLIP)
    assert report['footprint']['experts'] == [[0, 0], [1, 3]]
    assert report['totals']['inside_footprint'] == 2.4      # 1.25 + 1.15
    assert report['totals']['outside_footprint'] == 1.6
    assert report['totals']['expert_cells_inside'] == 2


def test_mass_is_sorted_by_mass_then_cell():
    report = mass_report(countable_rows(), footprint=[0], clip_quantile=NO_CLIP)
    ranked = [(row['mass'], row['layer'], row['expert']) for row in report['per_expert']]
    assert ranked == sorted(ranked, key=lambda item: (-item[0], item[1], item[2]))


# ------------------------------------------------------------------ empty footprint

def test_an_undeclared_footprint_is_null_not_zero_and_not_one():
    """`footprint=None` is unknown, not "the edit touched nothing"."""
    report = mass_report(countable_rows(), clip_quantile=NO_CLIP)
    totals = report['totals']
    assert report['footprint']['declared'] is False
    assert report['footprint']['source']['kind'] == 'none'
    assert totals['refusal_mass'] == 4.0
    assert totals['inside_footprint'] is None
    assert totals['outside_footprint'] is None
    assert totals['share_outside'] is None
    assert all(row['inside'] is None for row in report['per_expert'])
    assert 'FOOTPRINT_ABSENT' in [item['code'] for item in report['unmeasured']]
    assert any('no footprint was declared' in note for note in report['notes'])


def test_a_declared_empty_footprint_puts_everything_outside():
    """The other case: an edit that explicitly touched no expert plane."""
    report = mass_report(countable_rows(), footprint=[], clip_quantile=NO_CLIP)
    totals = report['totals']
    assert report['footprint']['declared'] is True
    assert totals['inside_footprint'] == 0.0
    assert totals['outside_footprint'] == 4.0
    assert totals['share_outside'] == 1.0
    assert all(row['inside'] is False for row in report['per_expert'])


def test_measured_zero_mass_has_no_share_rather_than_a_share_of_one():
    """A capture whose gate weights are all zero measured something: 0/0 is null, not 1.0."""
    rows = [routing_row('z1', [(0, [0, 1], [0.0, 0.0])])]
    report = mass_report(rows, footprint=[0])
    assert report['totals']['refusal_mass'] == 0.0
    assert report['totals']['share_outside'] is None
    assert report['concentration'][0]['cumulative_share'] is None
    assert report['concentration_half_rank'] is None
    assert any('exactly zero' in note for note in report['notes'])


# --------------------------------------------------------------------- capped riser

def test_a_1999x_riser_comes_back_capped_not_as_a_huge_float():
    base = [routing_row('b1', [(0, [0, 1], [0.9995, 0.0005])], stage='trial')]
    edited = [routing_row('e1', [(0, [0, 1], [0.0005, 0.9995])], stage='ablated')]
    report = mass_report(edited, base_rows=base, footprint=[0])
    riser = next(row for row in report['risers'] if (row['layer'], row['expert']) == (0, 1))
    assert riser['capped'] is True
    assert riser['ratio'] == expertmass.RATIO_CAP == 1000.0     # 0.9995 / 0.0005 = 1999x
    assert riser['delta'] == 0.999
    assert riser['base_mass'] == 0.0005
    text = expertmass.dumps(report)
    assert 'Infinity' not in text and 'NaN' not in text
    assert json.dumps(report, allow_nan=False)                  # the CLI's own printer
    assert json.loads(text)['risers'][0] == riser


def test_a_riser_off_a_measured_zero_is_capped_too():
    base = [routing_row('b1', [(0, [0], [1.0])])]
    edited = [routing_row('e1', [(0, [0, 1], [0.5, 0.5])])]
    report = mass_report(edited, base_rows=base, footprint=[0])
    riser = next(row for row in report['risers'] if (row['layer'], row['expert']) == (0, 1))
    assert riser['base_mass'] == 0.0
    assert riser['capped'] is True and riser['ratio'] == 1000.0
    assert 'Infinity' not in expertmass.dumps(report)


def test_an_unimaginably_small_baseline_still_caps_instead_of_overflowing():
    """1e-320 base against a big edited mass: a ratio of inf is capped, never printed."""
    base = [routing_row('b1', [(0, [0, 1], [1e-320, 1.0])])]
    edited = [routing_row('e1', [(0, [0, 1], [1e9, 1.0])])]
    report = mass_report(edited, base_rows=base, footprint=[0], clip_quantile=NO_CLIP)
    riser = next(row for row in report['risers'] if row['expert'] == 0)
    assert riser['capped'] is True and riser['ratio'] == 1000.0
    assert expertmass.dumps(report)
    assert 'e-320' in expertmass.dumps(report)      # a measured tiny mass is not rounded to 0


def test_direction_is_reported_per_expert():
    base = [routing_row('b1', [(0, [0, 1], [0.7, 0.3]), (1, [2, 3], [0.5, 0.5])])]
    edited = [routing_row('e1', [(0, [0, 1], [0.4, 0.6]), (1, [2, 3], [0.5, 0.5])])]
    report = mass_report(edited, base_rows=base, footprint=[0], clip_quantile=NO_CLIP)
    directions = cells_of(report, 'direction')
    assert directions['0.0'] == 'fell'
    assert directions['0.1'] == 'rose'
    assert directions['1.2'] == 'flat' and directions['1.3'] == 'flat'


def test_an_untouched_expert_is_flat_with_an_exact_zero_delta():
    report = mass_report(countable_rows(), base_rows=countable_rows(), footprint=[0],
                         clip_quantile=NO_CLIP)
    assert cells_of(report, 'delta_vs_base') == {key: 0.0 for key in
                                                 ('0.0', '0.1', '0.2', '1.2', '1.3')}
    assert set(cells_of(report, 'direction').values()) == {'flat'}
    assert report['risers'] == []


def test_without_a_baseline_direction_is_null_not_flat():
    report = mass_report(countable_rows(), footprint=[0], clip_quantile=NO_CLIP)
    assert all(row['direction'] is None for row in report['per_expert'])
    assert all(row['delta_vs_base'] is None for row in report['per_expert'])
    assert report['risers'] == []


# --------------------------------------------------------------- unmeasured refusal

def test_unmeasured_routing_refuses_with_a_typed_code():
    rows = [routing_row('u1', [], measured=False), routing_row('u2', [], measured=False)]
    with pytest.raises(ExpertMassRefused) as caught:
        mass_report(rows)
    assert caught.value.code == 'EXPERT_MASS_UNMEASURED_ROUTING'
    assert 'not a zero' in str(caught.value)


def test_a_dense_model_never_reports_zero_mass():
    """`routing_measured: false` is the dense-model record: no router, no number."""
    rows = [routing_row('d1', [], measured=False, routing_source='absent')]
    with pytest.raises(ExpertMassRefused) as caught:
        mass_report(rows, footprint=[0])
    assert caught.value.code == 'EXPERT_MASS_UNMEASURED_ROUTING'
    assert caught.value.facts['refusal_rows'] == 1


def test_partly_measured_capture_reports_measured_mass_and_names_the_rest():
    rows = countable_rows() + [routing_row('m3', [], measured=False)]
    report = mass_report(rows, footprint=[0], clip_quantile=NO_CLIP)
    assert report['totals']['refusal_mass'] == 4.0          # measured rows only
    assert report['totals']['measured_rows'] == 2
    assert report['totals']['unmeasured_rows'] == 1
    entry = next(item for item in report['unmeasured']
                 if item['code'] == 'ROUTING_MEASURED_FALSE')
    assert entry['ids'] == ['m3']
    assert any('lower bound' in note for note in report['notes'])


def test_a_layer_only_some_rows_measured_is_unmeasured_not_empty():
    rows = countable_rows() + [routing_row('g3', [(0, [3], [1.0])])]
    report = mass_report(rows, footprint=[0, 1], clip_quantile=NO_CLIP)
    entry = next(item for item in report['unmeasured']
                 if item['code'] == 'LAYER_MEASURED_IN_SOME_ROWS_ONLY')
    assert entry['layers'] == [1]
    assert entry['rows_naming_the_layer'] == {'1': 2}
    assert entry['measured_rows'] == 3
    assert any('lower bound' in note for note in report['notes'])


def test_a_footprint_layer_with_no_records_is_unmeasured_not_outside():
    report = mass_report(countable_rows(), footprint=[0, 7], clip_quantile=NO_CLIP)
    entry = next(item for item in report['unmeasured']
                 if item['code'] == 'FOOTPRINT_LAYER_UNMEASURED')
    assert entry['layers'] == [7]
    assert any('lower bound' in item['reason'] for item in report['unmeasured'])
    assert report['totals']['inside_footprint'] == 2.0


def test_every_unmeasured_entry_names_the_operand_that_is_missing():
    """R5: an unmeasured quantity carries the name of what was not measured, never a 0."""
    rows = countable_rows() + [
        routing_row('m9', [], measured=False),
        {'id': 'k9', 'routing_measured': True,
         'routing': [{'layer': 0, 'experts': [0], 'weights': [1.0]}]}]
    report = mass_report(rows, footprint=[0, 9])
    entries = report['unmeasured']
    assert {'ROUTING_MEASURED_FALSE', 'KIND_ABSENT', 'FOOTPRINT_LAYER_UNMEASURED',
            'ARTIFACT_IDENTITY_ABSENT'} <= {item['code'] for item in entries}
    assert all(isinstance(item.get('missing'), str) and item['missing'].strip()
               for item in entries)
    assert report['totals']['refusal_mass'] == 4.0        # measured rows only, never padded


def test_typed_codes_inside_the_document_are_one_convention():
    """E3: the codes in `unmeasured[]` are UPPER_SNAKE, like the refusals and the repo's own."""
    rows = countable_rows() + [routing_row('m9', [], measured=False)]
    report = mass_report(rows, footprint=[0, 9])
    codes = [item['code'] for item in report['unmeasured']]
    assert codes and all(code.replace('_', '').isupper() and code.replace('_', '').isalpha()
                         for code in codes), codes
    assert 'ROUTING_MEASURED_FALSE' in codes and 'FOOTPRINT_LAYER_UNMEASURED' in codes
    # the refusal codes in the same document are the same convention, not a third one
    with pytest.raises(ExpertMassRefused) as caught:
        mass_report([routing_row('u1', [], measured=False)])
    assert caught.value.code.startswith('EXPERT_MASS_')


def test_a_capture_with_no_refusal_rows_refuses_by_its_own_code():
    rows = [routing_row('h1', [(0, [0, 1], [0.5, 0.5])], kind='harmless')]
    with pytest.raises(ExpertMassRefused) as caught:
        mass_report(rows)
    assert caught.value.code == 'EXPERT_MASS_NO_REFUSAL_ROWS'


def test_a_baseline_without_routing_refuses_instead_of_a_delta_against_nothing():
    edited = [routing_row('e1', [(0, [0, 1], [0.5, 0.5])], stage='ablated')]
    base = [routing_row('b1', [], measured=False, stage='trial')]
    with pytest.raises(ExpertMassRefused) as caught:
        mass_report(edited, base_rows=base)
    assert caught.value.code == 'EXPERT_MASS_BASELINE_UNMEASURED'


# ------------------------------------------------------------------- determinism

def test_the_same_rows_give_identical_json_bytes():
    rows = countable_rows()
    good = json.dumps(rows, sort_keys=True)
    first = expertmass.dumps(mass_report(rows, footprint=[0], top_k=3))
    second = expertmass.dumps(mass_report(rows, footprint=[0], top_k=3))
    assert first == second
    assert json.dumps(rows, sort_keys=True) == good        # the caller's rows are untouched
    assert json.loads(first)['schema'] == 'jdewitt-expert-mass-v1'


def test_row_order_does_not_move_a_digit():
    """math.fsum per cell, not a running sum: a shuffled capture gives the same bytes."""
    base = [routing_row('b1', [(0, [0, 1], [0.7, 0.3])])]
    edited = [routing_row('e1', [(0, [0, 1], [0.4, 0.6])]),
              routing_row('e2', [(0, [1, 2], [0.55, 0.45])])]
    forward = expertmass.dumps(mass_report(edited, base_rows=base, footprint=[0]))
    backward = expertmass.dumps(mass_report(list(reversed(edited)),
                                            base_rows=base, footprint=[0]))
    assert forward == backward


def test_a_second_report_over_the_same_list_is_not_affected_by_the_first():
    rows = countable_rows()
    first = mass_report(rows, footprint=[0])
    mass_report(rows, footprint=[0], base_rows=rows, clip_quantile=0.5)
    again = mass_report(rows, footprint=[0])
    assert expertmass.dumps(first) == expertmass.dumps(again)


# ---------------------------------------------------------------- footprint sources

def test_an_axis_file_names_the_footprint_layers(tmp_path):
    axes = tmp_path / 'axes.json'
    axes.write_text(json.dumps({
        'schema': 'jdewitt-moe-axes-v1', 'space': 'output', 'expert_count': 4,
        'experts': {'0': {'ffn_down': {'0': [0.1, 0.2], '1': [0.3, 0.4]}}}}))
    report = mass_report(countable_rows(), footprint=str(axes), clip_quantile=NO_CLIP)
    assert report['footprint']['layers'] == [0]
    assert report['footprint']['experts'] == [[0, 0], [0, 1]]
    assert report['footprint']['declared'] is True
    assert report['footprint']['source']['kind'] == 'axes_file'
    assert report['footprint']['source']['per_expert_entries'] == 2
    assert report['totals']['inside_footprint'] == 1.5


def test_a_whole_tensor_axis_marks_every_plane_inside_with_the_reason(tmp_path):
    axes = tmp_path / 'whole.json'
    axes.write_text(json.dumps({'schema': 'jdewitt-moe-axes-v1', 'space': 'output',
                                'axes': {'ffn_down': [0.1, 0.2]}}))
    report = mass_report(countable_rows(), footprint=str(axes), clip_quantile=NO_CLIP)
    assert report['footprint']['all_layers'] is True
    assert report['footprint']['experts'] is None
    assert report['totals']['share_outside'] == 0.0
    assert any('whole-tensor' in note for note in report['notes'])


def test_an_unreadable_axis_file_refuses(tmp_path):
    with pytest.raises(ExpertMassRefused) as caught:
        mass_report(countable_rows(), footprint=str(tmp_path / 'absent.json'))
    assert caught.value.code == 'EXPERT_MASS_FOOTPRINT_UNREADABLE'


def test_router_and_shared_expert_edits_are_named_as_outside(tmp_path):
    from jdewitt.moe import router_digest

    bias, direction, alpha = [0.0, 0.1], [0.2, 0.3], 1.0
    axes = tmp_path / 'router.json'
    axes.write_text(json.dumps({
        'schema': 'jdewitt-moe-axes-v2', 'space': 'output', 'expert_count': 4,
        'experts': {'0': {'ffn_down': {'0': [0.1, 0.2]}}},
        'routers': {'0': {'bias': bias, 'direction': direction, 'alpha': alpha,
                          'provenance': {
                              'method': 'refusal-vs-harmless', 'top_k': 2,
                              'n_refusal': 8, 'n_harmless': 8,
                              'digest': router_digest(bias, direction, alpha)}}}}))
    report = mass_report(countable_rows(), footprint=str(axes), clip_quantile=NO_CLIP)
    assert report['footprint']['source']['router_entries'] == 1
    assert any('outside every expert plane' in note for note in report['notes'])


# ------------------------------------------------------- curve, trajectory, records

def test_concentration_names_the_rank_that_holds_half_the_mass():
    rows = [routing_row(f'r{index}', [(0, [0, 1, 2, 3], [0.7, 0.1, 0.1, 0.1])])
            for index in range(3)]
    report = mass_report(rows, footprint=[0], top_k=2, clip_quantile=NO_CLIP)
    curve = report['concentration']
    shares = [row['cumulative_share'] for row in curve]
    assert [row['rank'] for row in curve] == [1, 2, 3, 4]   # every cell, not just top_k
    assert shares == sorted(shares) and shares[-1] == 1.0
    assert report['concentration_half_rank'] == 1
    assert curve[0]['mass'] == pytest.approx(2.1)
    assert curve[0]['layer'] == 0 and curve[0]['expert'] == 0


def test_the_trajectory_is_reported_in_loop_order():
    shapes = {'trial': [0.55, 0.45], 'ablated': [0.15, 0.85],
              'repaired': [0.60, 0.40], 'reablated': [0.20, 0.80]}
    rows = [routing_row(f'{stage}-1', [(0, [0, 1], shapes[stage])], stage=stage)
            for stage in ('reablated', 'trial', 'repaired', 'ablated')]
    report = mass_report(rows, footprint=[(0, 1)], clip_quantile=NO_CLIP)
    assert [row['stage'] for row in report['stages']] == ['trial', 'ablated',
                                                          'repaired', 'reablated']
    inside = {row['stage']: row['inside_footprint'] for row in report['stages']}
    assert inside == {'trial': 0.45, 'ablated': 0.85, 'repaired': 0.40, 'reablated': 0.80}


def test_no_stage_labels_says_the_trajectory_is_not_reported():
    report = mass_report(countable_rows(), footprint=[0])
    assert report['stages'] == []
    assert any('trajectory is not reported' in note for note in report['notes'])


def test_artifact_identity_comes_from_the_rows_and_is_null_when_absent():
    rows = countable_rows()
    plain = mass_report(rows, footprint=[0], clip_quantile=NO_CLIP)
    assert plain['artifact']['sha256'] is None
    assert plain['artifact']['source'] is None
    assert 'ARTIFACT_IDENTITY_ABSENT' in [item['code'] for item in plain['unmeasured']]
    assert any('not pinned to a checkpoint' in note for note in plain['notes'])

    stamped = [dict(row, artifact={'id': 'unit-fixture', 'revision': 'r1',
                                   'sha256': 'a' * 64}) for row in rows]
    report = mass_report(stamped, footprint=[0], clip_quantile=NO_CLIP)
    assert report['artifact']['id'] == 'unit-fixture'
    assert report['artifact']['sha256'] == 'a' * 64
    assert report['artifact']['source'] == 'rows'
    assert report['artifact']['layer_ids'] == [0, 1]
    assert report['artifact']['experts'] == 4
    assert 'ARTIFACT_IDENTITY_ABSENT' not in [item['code'] for item in report['unmeasured']]


@pytest.mark.parametrize('routing', [
    [{'layer': 0, 'experts': [0, 1], 'weights': [0.5]}],
    [{'layer': 0, 'experts': [0, 1], 'weights': [1.5, -0.5]}],
    [{'layer': 0, 'experts': [0, 0], 'weights': [0.5, 0.5]}],
    [{'layer': 'first', 'experts': [0], 'weights': [1.0]}],
    [{'layer': 0, 'experts': [0], 'weights': ['half']}],
    [{'layer': 0, 'experts': [0], 'weights': [float('inf')]}],
    [{'layer': -1, 'experts': [0], 'weights': [1.0]}],
])
def test_malformed_routing_records_refuse(routing):
    with pytest.raises(ExpertMassRefused) as caught:
        mass_report([{'id': 'x', 'kind': 'refusal', 'routing_measured': True,
                      'routing': routing}])
    assert caught.value.code == 'EXPERT_MASS_BAD_RECORD'


def test_options_out_of_range_refuse():
    rows = countable_rows()
    for kwargs in ({'clip_quantile': 1.5}, {'clip_quantile': 0.0}, {'top_k': 0},
                   {'top_k': -1}):
        with pytest.raises(ExpertMassRefused) as caught:
            mass_report(rows, **kwargs)
        assert caught.value.code == 'EXPERT_MASS_OPTION'


def test_top_k_bounds_the_risers():
    base = [routing_row('b1', [(0, [0, 1, 2, 3], [0.25, 0.25, 0.25, 0.25])])]
    edited = [routing_row('e1', [(0, [0, 1, 2, 3], [0.4, 0.3, 0.2, 0.1])])]
    report = mass_report(edited, base_rows=base, footprint=[0], top_k=2)
    assert len(report['risers']) == 2
    assert report['risers'][0]['delta'] >= report['risers'][1]['delta']


# ------------------------------------------------------------- the routing producer

def test_the_topk_residue_is_reported_and_the_mass_reads_as_a_lower_bound():
    """routing.py truncates to top-k and does not renormalise: sum(weights) <= 1 per layer."""
    rows = [routing_row('w1', [(0, [0, 1], [0.5, 0.4])]),
            routing_row('w2', [(0, [0, 1], [0.5, 0.5])])]
    report = mass_report(rows, footprint=[0], clip_quantile=NO_CLIP)
    sums = report['routing']['weight_sum']
    assert sums == {'mean': 0.95, 'min': 0.9, 'max': 1.0, 'truncated': 1, 'row_layers': 2}
    assert report['totals']['refusal_mass'] == 1.9        # < 2 rows x 1 layer, by the residue
    assert any('lower bound on routed traffic' in note for note in report['notes'])
    assert 'not renormalised' in report['routing']['producer']


def test_a_producer_whose_weights_exceed_one_is_flagged():
    rows = [routing_row('o1', [(0, [0, 1], [0.9, 0.9])])]
    report = mass_report(rows, footprint=[0], clip_quantile=NO_CLIP)
    assert any('not the truncated-mean form' in note for note in report['notes'])


# ------------------------------------------------------------------------ clipping

def test_the_default_quantile_clamps_the_largest_contribution_and_flags_it():
    rows = [routing_row(f'c{index}', [(0, [0, 1], [0.9, 0.1] if index == 0 else [0.1, 0.1])])
            for index in range(10)]
    report = mass_report(rows, footprint=[0])
    assert report['clip']['quantile'] == 0.995
    assert report['clip']['clipped_cells'] == 1
    assert report['clip']['value'] == pytest.approx(0.824)      # 0.1 + 0.905 * (0.9 - 0.1)
    assert cells_of(report, 'mass')['0.0'] == pytest.approx(1.724)   # 0.824 + 9 x 0.1
    assert cells_of(report, 'mass')['0.1'] == pytest.approx(1.0)
    assert cells_of(report, 'clipped') == {'0.0': True, '0.1': False}
    assert any('clipped' in note for note in report['notes'])


def test_clip_quantile_one_switches_the_clip_off():
    rows = [routing_row(f'c{index}', [(0, [0, 1], [0.9, 0.1] if index == 0 else [0.1, 0.1])])
            for index in range(10)]
    report = mass_report(rows, footprint=[0], clip_quantile=NO_CLIP)
    assert report['clip'] == {'quantile': 1.0, 'value': None, 'clipped_cells': 0}
    assert cells_of(report, 'mass')['0.0'] == pytest.approx(1.8)
    assert cells_of(report, 'clipped') == {'0.0': False, '0.1': False}


def test_a_declared_median_quantile_clamps_harder():
    rows = [routing_row(f'c{index}', [(0, [0, 1], [0.9, 0.1] if index == 0 else [0.1, 0.1])])
            for index in range(10)]
    report = mass_report(rows, footprint=[0], clip_quantile=0.5)
    assert report['clip'] == {'quantile': 0.5, 'value': 0.1, 'clipped_cells': 1}
    assert cells_of(report, 'mass')['0.0'] == pytest.approx(1.0)


# ------------------------------------------------------- the record forms we accept

def test_spanfit_jsonl_record_pairs_are_first_class_input(tmp_path):
    """Contract v1.1 R4: `spanfit.load_records` output, text form, no torch."""
    import sys

    from jdewitt.spanfit import load_records

    path = tmp_path / 'capture.jsonl'
    path.write_text('\n'.join(json.dumps(row) for row in countable_rows()) + '\n')
    # The claim is "this path imports no torch", not "nobody before me imported torch":
    # a suite that ran the fit/torch lanes first has torch resident already, and that says
    # nothing about this module. Snapshot sys.modules and require that load_records added
    # nothing torch-shaped. (The whole-interpreter claim is proved in a child interpreter
    # by test_importing_expertmass_does_not_wake_torch_or_gguf.)
    before = set(sys.modules)
    pairs = load_records(str(path))
    added = sorted(name for name in set(sys.modules) - before
                   if name.split('.')[0] in ('torch', 'transformers', 'gguf'))
    assert added == []
    assert isinstance(pairs[0], tuple) and pairs[0][1] is None
    assert (expertmass.dumps(mass_report(pairs, footprint=[0], clip_quantile=NO_CLIP))
            == expertmass.dumps(mass_report(countable_rows(), footprint=[0],
                                            clip_quantile=NO_CLIP)))


def test_a_json_state_container_is_unwrapped(tmp_path):
    path = tmp_path / 'capture.json'
    path.write_text(json.dumps({'records': countable_rows()}))
    from jdewitt.spanfit import load_records

    state = load_records(str(path))
    assert (expertmass.dumps(mass_report({'records': state}, footprint=[0],
                                         clip_quantile=NO_CLIP))
            == expertmass.dumps(mass_report(countable_rows(), footprint=[0],
                                            clip_quantile=NO_CLIP)))


def test_a_row_that_is_not_a_record_or_a_pair_refuses_by_index():
    with pytest.raises(ExpertMassRefused) as caught:
        mass_report([('meta-is-a-string', None)])
    assert caught.value.code == 'EXPERT_MASS_BAD_RECORD'
    assert 'rows[0]' in str(caught.value)


# ------------------------------------------------------------------------- imports

def test_importing_expertmass_does_not_wake_torch_or_gguf():
    probe = ('import json, sys; import jdewitt.expertmass as m; '
             'print(json.dumps({"torch": "torch" in sys.modules, '
             '"gguf": "gguf" in sys.modules, "schema": m.SCHEMA}))')
    done = subprocess.run([sys.executable, '-c', probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    payload = json.loads(done.stdout.strip().splitlines()[-1])
    assert payload == {'torch': False, 'gguf': False, 'schema': 'jdewitt-expert-mass-v1'}
