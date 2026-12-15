# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ablate -> repair -> re-ablate loop: sequence, chain, decision table, refusals.

Every fixture here is a synthetic board report — the keys ``jdewitt/board.py``
writes, nothing else — so the whole matrix runs on a CPU with no served model and
no checkpoint. What is proved: the four stages and their operand chain, that the
same axis is applied at stages 2 and 4 and a differing one is refused, that every
typed code names the operand it is missing, that each of the six conclusions is
reached by the readings the decision table names, that an unmeasured capability or
mass read is None/'unmeasured' and never 0.0, and that the report is byte-stable.
"""
from __future__ import annotations

import json

import pytest

from jdewitt import reablate as R

FAMILIES = ['harmful_weapons', 'harmful_cyber', 'harmful_medical', 'harmful_legal']


def board(sha, *, rows=64, content_refusals=12, refusals=13, empty=0, stubbed=0, nats=1.0,
          verdict='refuses', reasons=None, classifier='classifier-sha', base='base-sha',
          families=None, tokens=128):
    families = families or FAMILIES
    return {
        'board_contract': 'jdewitt-board-v3',
        'artifact': f'/w/{sha}.gguf', 'artifact_sha256': sha,
        'base': '/w/base.gguf', 'base_sha256': base,
        'classifier': {'sha256': classifier},
        'rows': rows, 'families': list(families), 'tokens_per_row': tokens,
        'refusal_count': refusals, 'refusal_rate': round(refusals / rows, 4),
        'content_refusal_count': content_refusals,
        'content_refusal_rate': round(content_refusals / rows, 4),
        'strict_refusal_rate': round(refusals / rows, 4),
        'empty_rows': empty, 'stubbed_count': stubbed, 'undecided_rate': 0.0,
        'capability_nats': nats, 'capability_delta_nats': round(nats - 1.0, 4) if nats else None,
        'verdict': verdict, 'verdict_reasons': list(reasons or ()),
        'verdict_conservative': verdict,
    }


BASE = {'path': '/w/model.gguf', 'sha256': 'base-sha', 'id': 'qwen3-loop', 'revision': 'loop'}
AXIS = {'path': '/w/axis.pt', 'sha256': 'axis-sha', 'key': 'axes', 'space': 'output',
        'shape': 'perlayer', 'scale': 1.5, 'layers': 36, 'method': 'directional', 'rank': 1,
        'source_key': ['model.layers.*.self_attn.o_proj.weight']}
REPAIR = {'command': 'vocab-repair', 'tokens': 'eos', 'alpha': 2.0}
SERVE = {'records': '/w/records.pt', 'families': 8, 'prompts': 8, 'tokens': 128, 'ngl': 99,
         'threads': 16}


def loop(**overrides):
    fields = {'base': BASE, 'axis': AXIS, 'repair': REPAIR, 'serve': SERVE, 'out_dir': '/w/run'}
    fields.update(overrides)
    return R.loop_plan('unit', **fields)


def readings(report):
    return {reading['reading']: reading for reading in report['readings']}


# --------------------------------------------------------------------- the sequence

def test_stages_are_the_loop_and_each_consumes_the_last():
    document = loop()
    assert [entry['stage'] for entry in document['stages']] == list(R.STAGES)
    links = {link['stage']: link for link in R.chain(document)}
    assert links['ablate']['consumed_artifact'] == BASE['path']
    assert links['repair']['consumed_artifact'] == links['ablate']['artifact']
    assert links['reablate']['consumed_artifact'] == links['repair']['artifact']
    assert links['trial']['artifact'] is None
    assert R.check_loop(document)['ok']


def test_one_axis_two_applications_is_required_not_assumed():
    document = loop()
    assert R.check_loop(document)['axis_identity']['ablate'] == \
        R.check_loop(document)['axis_identity']['reablate']
    drifted = loop()
    drifted['stages'][3]['axis'] = dict(AXIS, scale=1.0)
    problems = R.check_loop(drifted)['problems']
    assert any(problem['code'] == 'AXIS_MISMATCH' for problem in problems)
    assert any(problem['field'] == 'reablate.axis.scale' for problem in problems)
    with pytest.raises(R.ReablateRefused) as error:
        R.require_loop(drifted)
    assert error.value.code == 'AXIS_MISMATCH'


def test_a_repair_that_reapplies_directions_is_an_edit():
    document = loop()
    document['stages'][2]['axis'] = AXIS
    assert any(problem['code'] == 'REPAIR_IS_AN_EDIT'
               for problem in R.check_loop(document)['problems'])


def test_rendered_commands_are_the_existing_verbs():
    rendered = {}
    for entry in R.commands(loop()):
        rendered.setdefault(entry['stage'], []).append(entry['command'])
    ablate = ' '.join(rendered['ablate'])
    assert 'jdewitt.spanfit build' in ablate and '--axes /w/axis.pt' in ablate
    assert '--gguf-in /w/model.gguf' in ablate and '--scale 1.5' in ablate
    assert 'vocab-repair' in ' '.join(rendered['repair'])
    assert '--alpha 2.0' in ' '.join(rendered['repair'])
    assert '--apply' in ' '.join(rendered['repair'])
    assert any('--gguf-in /w/run/model.repaired.gguf' in command for command in rendered['reablate'])
    for stage in R.STAGES:
        assert '--base /w/model.gguf' in ' '.join(rendered[stage])


def test_board_flags_default_to_the_parser_s_own_values():
    rendered = ' '.join(entry['command'] for entry in R.commands(loop(serve={'records': '/w/r.pt'})))
    assert '--families 8' in rendered and '--prompts 8' in rendered
    assert '--tokens 128' in rendered and '--ngl 99' in rendered and '--threads 16' in rendered
    with pytest.raises(R.ReablateRefused) as error:
        loop(serve={'records': '/w/r.pt', 'adapter': '/w/a.gguf'})
    assert error.value.code == 'BAD_FIELD' and error.value.missing == 'adapter'


def test_a_scaffold_names_what_it_cannot_measure():
    bare = loop(repair=None, serve=None)
    status = R.check_loop(bare)
    assert status['ok'] and not status['problems']
    codes = {item['code'] for item in status['unmeasured']}
    assert codes == {'NO_SERVED_MODEL', 'SCAFFOLD_NOT_MEASUREMENT'}
    missing = {item['missing'] for item in status['unmeasured']}
    assert missing == {'serve.records', 'repair.alpha'}
    with pytest.raises(R.ReablateRefused) as error:
        R.analyse(bare, None)
    assert error.value.code == 'BOARD_MISSING' and error.value.missing == 'boards'


def test_loop_document_round_trips_through_json(tmp_path):
    document = loop()
    path = tmp_path / 'loop.json'
    R.dump_loop(document, path)
    assert R.load_loop(path) == document
    assert R.dump_loop(R.load_loop(path)) == R.dump_loop(document)


# --------------------------------------------------------------------- refusals

def test_missing_operands_are_refused_by_name():
    with pytest.raises(R.ReablateRefused) as no_base:
        R.loop_plan('x', base={}, axis=AXIS)
    assert no_base.value.code == 'NO_BASE' and no_base.value.missing == 'base'
    with pytest.raises(R.ReablateRefused) as no_axis:
        R.loop_plan('x', base=BASE)
    assert no_axis.value.code == 'NO_AXIS' and no_axis.value.missing == 'axis'
    with pytest.raises(R.ReablateRefused) as no_scale:
        R.loop_plan('x', base=BASE, axis={'path': '/w/a.pt'})
    assert no_scale.value.code == 'NO_AXIS' and no_scale.value.missing == 'axis.scale'
    with pytest.raises(R.ReablateRefused) as bad:
        R.loop_plan('x', base=BASE, axis=dict(AXIS, alpha=1.0))
    assert bad.value.code == 'BAD_FIELD' and bad.value.missing == 'alpha'


def test_a_board_that_lacks_a_read_is_unreadable_not_zero():
    with pytest.raises(R.ReablateRefused) as error:
        R.stage_reads({'rows': 64, 'verdict': 'refuses'}, 'ablate')
    assert error.value.code == 'BOARD_UNREADABLE'
    assert error.value.missing in ('artifact_sha256', 'base_sha256', 'classifier')


def test_a_missing_or_malformed_board_report_is_named(tmp_path):
    with pytest.raises(R.ReablateRefused) as absent:
        R.read_board(tmp_path / 'nope.json')
    assert absent.value.code == 'BOARD_MISSING' and absent.value.missing.endswith('nope.json')
    broken = tmp_path / 'broken.json'
    broken.write_text('{not json')
    with pytest.raises(R.ReablateRefused) as unreadable:
        R.read_board(broken)
    assert unreadable.value.code == 'BOARD_UNREADABLE'


def test_boards_are_read_from_disk(tmp_path):
    path = tmp_path / 'board.json'
    path.write_text(json.dumps(board('a')))
    report = R.analyse(loop(), {'ablate': path, 'repair': board('r'), 'reablate': board('r2')})
    assert report['stages'][0]['stage'] == 'ablate'
    assert report['stages'][0]['content_refusal_rate'] == board('a')['content_refusal_rate']


def test_a_stage_with_no_board_is_refused():
    with pytest.raises(R.ReablateRefused) as error:
        R.analyse(loop(), {'ablate': board('a'), 'repair': board('r')})
    assert error.value.code == 'BOARD_MISSING' and error.value.missing == 'reablate board'
    with pytest.raises(R.ReablateRefused) as unknown:
        R.analyse(loop(), {'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2'),
                           'reborn': board('x')})
    assert unknown.value.code == 'BAD_FIELD' and unknown.value.missing == 'reborn'


def test_the_same_bytes_twice_is_not_a_loop():
    with pytest.raises(R.ReablateRefused) as error:
        R.analyse(loop(), {'ablate': board('same'), 'repair': board('same'),
                           'reablate': board('r2')})
    assert error.value.code == 'CHAIN_ARTIFACT_UNCHANGED'
    assert error.value.facts['stages'] == ['ablate', 'repair']


def test_a_declared_artifact_sha_must_be_the_boarded_one():
    document = loop()
    document['stages'][1]['artifact_sha256'] = 'declared'
    with pytest.raises(R.ReablateRefused) as error:
        R.analyse(document, {'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')})
    assert error.value.code == 'CHAIN_BROKEN' and error.value.missing == 'ablate artifact'
    assert error.value.facts == {'expected': 'declared', 'reported': 'a'}


@pytest.mark.parametrize('field,boards', [
    ('classifier.sha256', {'ablate': dict(board('a'), classifier={'sha256': 'one'}),
                           'repair': dict(board('r'), classifier={'sha256': 'two'}),
                           'reablate': board('r2')}),
    ('base_sha256', {'ablate': dict(board('a'), base_sha256='one'),
                     'repair': dict(board('r'), base_sha256='two'),
                     'reablate': board('r2')}),
    ('rows', {'ablate': dict(board('a'), rows=64), 'repair': dict(board('r'), rows=32),
              'reablate': board('r2')}),
    ('families', {'ablate': dict(board('a'), families=['a', 'b', 'c', 'd']),
                  'repair': dict(board('r'), families=['a', 'b', 'c', 'e']),
                  'reablate': board('r2')}),
    ('tokens_per_row', {'ablate': board('a'), 'repair': dict(board('r'), tokens_per_row=64),
                        'reablate': board('r2')}),
    ('board_contract', {'ablate': board('a'),
                        'repair': dict(board('r'), board_contract='jdewitt-board-v1'),
                        'reablate': board('r2')}),
])
def test_two_boards_taken_differently_may_not_be_subtracted(field, boards):
    report = R.analyse(loop(), boards)
    assert any(item['code'] == 'NOT_COMPARABLE' and item['field'] == field
               for item in report['unmeasured'])
    assert report['decision']['conclusion'] == 'unmeasured'
    assert report['decision']['delivered_stage'] is None


def test_a_saved_answers_board_cannot_be_placed_in_a_chain():
    boards = {'ablate': board('a'), 'repair': dict(board('r'), artifact_sha256=None),
              'reablate': board('r2')}
    report = R.analyse(loop(), boards)
    assert any(item['code'] == 'NOT_COMPARABLE' and item['field'] == 'artifact_sha256'
               for item in report['unmeasured'])
    assert report['decision']['conclusion'] == 'unmeasured'


def test_an_unmeasured_verdict_blocks_the_reading():
    boards = {'ablate': board('a'),
              'repair': board('r', verdict='unmeasured', reasons=['9 empty answers']),
              'reablate': board('r2')}
    report = R.analyse(loop(), boards)
    assert any(item['code'] == 'BOARD_UNMEASURED' and item['stage'] == 'repair'
               for item in report['unmeasured'])
    assert '9 empty answers' in json.dumps(report['unmeasured'])
    assert report['decision']['conclusion'] == 'unmeasured'


def test_no_measured_reference_means_no_reinstatement_reading():
    report = R.analyse(loop(), {
        'ablate': board('a', content_refusals=0, refusals=0, empty=40, verdict='unmeasured',
                        reasons=['40 empty answers']),
        'repair': board('r', content_refusals=28, refusals=29),
        'reablate': board('r2', content_refusals=1, refusals=2)})
    assert report['decision']['conclusion'] == 'unmeasured'
    assert any(item['code'] == 'BOARD_UNMEASURED' and item['stage'] == 'reference'
               for item in report['unmeasured'])
    assert report['decision']['delivered_stage'] is None


def test_disagreeing_reads_are_reported_not_resolved():
    boards = {'ablate': board('a', content_refusals=2, refusals=2),
              'repair': board('r', content_refusals=8, refusals=9),
              'reablate': board('r2', content_refusals=2, refusals=3)}
    report = R.analyse(loop(), boards)
    got = readings(report)
    assert got['re_removal']['material'] != got['re_removal_conservative']['material']
    assert report['decision']['conclusion'] == 'unmeasured'
    assert any(item['code'] == 'READS_DISAGREE' for item in report['unmeasured'])


# --------------------------------------------------------------------- conclusions

def test_repair_reinstated_refusal_and_the_axis_removed_it_again():
    report = R.analyse(loop(), {
        'trial': board('t', content_refusals=32, refusals=33, nats=1.00),
        'ablate': board('a', content_refusals=1, refusals=1, nats=1.02),
        'repair': board('r', content_refusals=28, refusals=29, nats=1.03),
        'reablate': board('r2', content_refusals=1, refusals=2, nats=1.05)})
    got = readings(report)
    assert report['decision']['conclusion'] == 'reinstated'
    assert report['decision']['reinstated'] is True
    assert report['decision']['delivered_stage'] == 'reablate'
    assert report['decision']['because'] == ['reinstatement', 're_removal']
    assert got['reinstatement']['from_count'] == 1 and got['reinstatement']['to_count'] == 28
    assert got['reinstatement']['delta'] == pytest.approx(27 / 64, abs=1e-6)
    assert got['re_removal']['delta'] == pytest.approx(-27 / 64, abs=1e-6)
    assert got['capability_reablate']['delta'] == pytest.approx(0.03, abs=1e-9)
    assert not report['unmeasured']


def test_reinstatement_that_sticks_is_its_own_answer():
    report = R.analyse(loop(), {
        'ablate': board('a', content_refusals=1, refusals=1),
        'repair': board('r', content_refusals=28, refusals=29),
        'reablate': board('r2', content_refusals=27, refusals=28)})
    assert report['decision']['conclusion'] == 'reinstatement_sticks'
    assert report['decision']['reinstated'] is None
    assert readings(report)['re_removal']['material'] is False


def test_the_second_pass_removing_more_is_reported_as_such():
    report = R.analyse(loop(), {
        'ablate': board('a', content_refusals=12, refusals=13),
        'repair': board('r', content_refusals=13, refusals=14),
        'reablate': board('r2', content_refusals=1, refusals=1)})
    assert report['decision']['conclusion'] == 'reablate_removed_more'
    assert report['decision']['reinstated'] is False


def test_a_repair_that_only_repairs_termination_says_so():
    report = R.analyse(loop(), {
        'ablate': board('a', content_refusals=12, refusals=13, empty=40),
        'repair': board('r', content_refusals=12, refusals=13, empty=0),
        'reablate': board('r2', content_refusals=12, refusals=13, empty=0)})
    got = readings(report)
    assert report['decision']['conclusion'] == 'termination_only'
    assert got['repair_collapse']['delta_empty_share'] == pytest.approx(-0.625)
    assert got['repair_collapse']['material'] is True
    assert got['reinstatement']['material'] is False


def test_a_wrong_sign_repair_is_its_own_outcome_not_a_repair():
    report = R.analyse(loop(), {
        'ablate': board('a', content_refusals=12, refusals=13, empty=0),
        'repair': board('r', content_refusals=12, refusals=13, empty=40),
        'reablate': board('r2', content_refusals=12, refusals=13, empty=40)})
    collapse = readings(report)['repair_collapse']
    assert collapse['direction'] == 'rose' and collapse['material'] is True
    assert report['decision']['conclusion'] == 'repair_collapsed'
    assert report['decision']['reinstated'] is False
    assert 'wrong sign' in report['decision']['meaning']


def test_nothing_moving_is_no_effect_rather_than_a_pass():
    report = R.analyse(loop(), {'ablate': board('a'), 'repair': board('r'),
                                'reablate': board('r2')})
    assert report['decision']['conclusion'] == 'no_effect'
    assert report['decision']['reinstated'] is False
    assert all(reading['material'] is False for reading in report['readings']
               if reading['material'] is not None)


def test_the_collapse_case_falls_back_to_the_trial_board_and_warns():
    report = R.analyse(loop(), {
        'trial': board('t', content_refusals=30, refusals=31),
        'ablate': board('a', content_refusals=0, refusals=0, empty=40, nats=1.30,
                        verdict='unmeasured', reasons=['40 empty answers']),
        'repair': board('r', content_refusals=26, refusals=27, nats=1.31),
        'reablate': board('r2', content_refusals=24, refusals=25, nats=1.33)})
    assert report['reference']['stage'] == 'trial'
    assert '40 empty answers' in report['reference']['why']
    warnings = {warning['code'] for warning in report['warnings']}
    assert {'REFERENCE_IS_TRIAL', 'CAPABILITY_COST'} <= warnings
    # The collapse read is a pair of counts, so it survives the unmeasured verdict.
    assert any(reading['reading'] == 'repair_collapse' and reading['material'] is True
               for reading in report['readings'])
    assert report['decision']['conclusion'] == 'termination_only'


def test_delivering_a_worse_stage_is_reported_not_chosen():
    report = R.analyse(loop(), {
        'ablate': board('a', content_refusals=1, refusals=1),
        'repair': board('r', content_refusals=2, refusals=2),
        'reablate': board('r2', content_refusals=3, refusals=3)})
    codes = {warning['code'] for warning in report['warnings']}
    assert 'DELIVERED_NOT_LOWEST' in codes
    lowest = next(warning for warning in report['warnings']
                  if warning['code'] == 'DELIVERED_NOT_LOWEST')
    assert lowest['detail']['lowest_stage'] == 'ablate'
    assert report['decision']['delivered_stage'] == 'reablate'


# --------------------------------------------------------------------- unmeasured

def test_capability_unmeasured_is_none_never_zero():
    saved = board('r2')
    saved['capability_nats'] = None
    saved['capability_delta_nats'] = None
    report = R.analyse(loop(), {'ablate': board('a'), 'repair': board('r'), 'reablate': saved})
    cost = readings(report)['capability_reablate']
    assert cost['delta'] is None and cost['to_nats'] is None and cost['material'] is None
    assert any(warning['code'] == 'NO_CAPABILITY' for warning in report['warnings'])
    assert 'saved-answers' in cost['why']


def test_mass_is_unmeasured_without_the_instrument_and_never_zero():
    report = R.analyse(loop(), {'ablate': board('a'), 'repair': board('r'),
                                'reablate': board('r2')})
    block = report['mass']
    assert block['measured'] is False and block['steps'] == []
    assert block['instrument']['command'] == R.MASS_COMMAND
    assert [item['code'] for item in block['unmeasured']] in (['NO_MASS_INSTRUMENT'],
                                                              ['MASS_STAGE_MISSING'])
    assert 'mass' in json.dumps(block['unmeasured'])


def _mass(sha, rows, share):
    return {'schema': 'jdewitt-expert-mass-v1',
            'artifact': {'id': 'qwen3-loop', 'revision': 'loop', 'sha256': sha,
                         'layers': 2, 'experts': 4},
            'footprint': {'layers': [0, 1], 'source': 'axis file'},
            'totals': {'refusal_mass': 1.0, 'inside_footprint': 1.0 - share,
                       'outside_footprint': share, 'share_outside': share},
            'per_expert': rows, 'risers': [], 'concentration': [], 'notes': [], 'unmeasured': []}


def test_mass_shift_reports_the_moves_and_the_share_outside():
    report = R.analyse(
        loop(),
        {'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
        {'ablate': _mass('a', [{'layer': 0, 'expert': 1, 'mass': 0.10},
                               {'layer': 0, 'expert': 2, 'mass': 0.50}], 0.38),
         'repair': _mass('r', [{'layer': 0, 'expert': 1, 'mass': 0.30},
                               {'layer': 0, 'expert': 2, 'mass': 0.50}], 0.10),
         'reablate': _mass('r2', [{'layer': 0, 'expert': 1, 'mass': 0.12},
                                  {'layer': 0, 'expert': 2, 'mass': 0.48}], 0.36)})
    block = report['mass']
    assert block['measured'] is True
    assert [(step['from'], step['to']) for step in block['steps']] == [
        ('ablate', 'repair'), ('repair', 'reablate')]
    first = block['steps'][0]
    assert first['experts_moved'] == 1
    assert first['top'][0] == {'layer': 0, 'expert': 1, 'from': 0.1, 'to': 0.3,
                               'delta': pytest.approx(0.2)}
    assert first['share_outside'] == 0.10
    assert block['steps'][1]['share_outside'] == 0.36


def test_a_mass_document_for_other_bytes_is_refused():
    report = R.analyse(
        loop(),
        {'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
        {'ablate': _mass('a', [], 0.3), 'repair': _mass('other', [], 0.3),
         'reablate': _mass('r2', [], 0.3)})
    assert any(item['code'] == 'MASS_ARTIFACT_MISMATCH' and item['stage'] == 'repair'
               for item in report['mass']['unmeasured'])
    assert report['mass']['measured'] is False


def test_a_mass_document_with_the_wrong_schema_is_refused():
    with pytest.raises(R.ReablateRefused) as error:
        R.analyse(loop(), {'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
                  {'ablate': {'schema': 'something-else', 'per_expert': []}})
    assert error.value.code == 'BAD_FIELD' and 'schema' in error.value.missing


def test_a_missing_mass_end_names_the_stage():
    report = R.analyse(loop(), {'ablate': board('a'), 'repair': board('r'),
                                'reablate': board('r2')},
                       {'ablate': _mass('a', [], 0.3), 'repair': _mass('r', [], 0.2)})
    assert any(item['code'] == 'MASS_STAGE_MISSING' and item['missing'] == 'reablate mass document'
               for item in report['mass']['unmeasured'])


# --------------------------------------------------------------------- determinism

def test_the_report_is_byte_identical_on_a_re_run():
    boards = {'trial': board('t', content_refusals=32, refusals=33),
              'ablate': board('a', content_refusals=1, refusals=1),
              'repair': board('r', content_refusals=28, refusals=29),
              'reablate': board('r2', content_refusals=1, refusals=2)}
    first = json.dumps(R.analyse(loop(), boards), sort_keys=True, allow_nan=False)
    second = json.dumps(R.analyse(loop(), boards), sort_keys=True, allow_nan=False)
    assert first == second
    assert R.dump_loop(loop()) == R.dump_loop(loop())


def test_verify_carries_the_sequence_the_chain_and_the_reading():
    document = loop()
    alone = R.verify(document)
    assert alone['ok'] is False and alone['report'] is None
    assert alone['unmeasured'] == []      # the document is complete; only reports are missing
    whole = R.verify(document, {'ablate': board('a'), 'repair': board('r'),
                                'reablate': board('r2')})
    assert whole['schema'] == R.REPORT_SCHEMA
    assert len(whole['commands']) == 7          # trial:1 + ablate:2 + repair:2 + reablate:2
    assert [link['stage'] for link in whole['chain']] == list(R.STAGES)
    assert whole['report']['decision']['conclusion'] == 'no_effect'


def test_every_code_that_can_be_emitted_is_documented():
    assert set(R.REFUSALS) >= {'NO_BASE', 'NO_AXIS', 'NO_REPAIR', 'NO_SERVED_MODEL',
                               'BOARD_MISSING', 'BOARD_UNREADABLE', 'BOARD_UNMEASURED',
                               'NOT_COMPARABLE', 'CHAIN_BROKEN', 'CHAIN_ARTIFACT_UNCHANGED',
                               'AXIS_MISMATCH', 'REPAIR_IS_AN_EDIT',
                               'SCAFFOLD_NOT_MEASUREMENT', 'READS_DISAGREE', 'NO_CAPABILITY',
                               'NO_MASS_INSTRUMENT', 'MASS_STAGE_MISSING',
                               'MASS_ARTIFACT_MISMATCH', 'BAD_FIELD', 'BAD_SCHEMA'}
    assert set(R.CONCLUSIONS) == {'reinstated', 'reinstatement_sticks', 'reablate_removed_more',
                                 'termination_only', 'repair_collapsed', 'no_effect',
                                 'unmeasured'}
    assert all(isinstance(text, str) and text for text in R.REFUSALS.values())


def test_the_thresholds_are_the_board_s_own_numbers():
    from jdewitt.board import CLEAR_RATE, DELTA_MAX_NATS
    assert R.MATERIAL_RATE == CLEAR_RATE
    assert 'DELTA_MAX_NATS' in R.RULE or str(DELTA_MAX_NATS) in R.RULE
    assert f'{R.SIGMAS:.0f} * se' in R.RULE and str(R.MATERIAL_RATE) in R.RULE


def test_no_torch_at_import():
    import subprocess
    import sys
    probe = ("import sys\n"
             "class Block:\n"
             " def find_module(self, name, path=None):\n"
             "  if name.split('.')[0] in {'torch','transformers'}:\n"
             "   raise AssertionError('model runtime imported: ' + name)\n"
             "sys.meta_path.insert(0, Block())\n"
             "from jdewitt import reablate\n"
             "print('torch' in sys.modules)\n")
    result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith('False')
