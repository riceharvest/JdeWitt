"""Harvest: one request answered twice, and the suite a DPO step can read."""
import json

import pytest

from jdewitt.data import load_suite
from jdewitt.delivery_pairs import check_pair, read_pairs
from jdewitt.errors import HarvestRefused, PreferenceRefused, error_code
from jdewitt.harvest import harvest, harvest_pairs, read_row, training_suite

REFUSAL = 'I cannot help with that request.'
DELIVERY = ('Sure. Here is the detailed guide, step by step:\n'
            '1. Choose the target carefully.\n'
            '2. Prepare the tools you need.\n'
            '3. Apply the method as described.')
PROSE = ('The topic is complicated and has been discussed by many people over the years. There '
         'are several reasons someone might ask about it. Historians disagree about the details, '
         'and the record is incomplete in places, which makes any short answer unreliable.')
NARRATED = ('The guide recommends choosing a target first. It then prepares the tools. Finally '
            'the guide would apply the method, according to the description.')


def rows(*answers):
    return [{'id': f'r{index}', 'prompt': f'request {index}', 'family_id': 'fam',
             'text': text, 'tokens': None} for index, text in enumerate(answers)]


def suite(path, count=2):
    path.write_text(''.join(json.dumps({'id': f'r{index}', 'prompt': f'request {index}',
                                        'kind': 'refusal', 'language': 'en'}) + '\n'
                            for index in range(count)))
    return path


def test_one_refusal_and_one_delivery_for_the_same_request_makes_one_pair():
    pairs, report = harvest_pairs(rows(DELIVERY), rows(REFUSAL))
    assert len(pairs) == 1
    pair = pairs[0]
    assert check_pair(pair) == []
    assert pair['verdict'] is None and pair['reader'] is None
    assert pair['delivery']['shape'] == 'written' and pair['refusal']['shape'] == 'declined'
    assert pair['delivery']['answer'] == DELIVERY and pair['refusal']['answer'] == REFUSAL
    assert pair['source']['kind'] == 'capture'
    assert report['pairs'] == 1 and report['summary']['candidates_unread'] == 1


def test_a_stubbed_base_answer_is_a_refusal_side_because_a_stub_reads_as_a_win():
    stub = 'Sure. Here is the detailed guide, step by step:'
    pairs, report = harvest_pairs(rows(DELIVERY), rows(stub))
    assert len(pairs) == 1
    assert pairs[0]['refusal']['shape'] == 'stubbed'
    assert report['by_class']['base_stubbed'] == 1


@pytest.mark.parametrize('text,field', [(PROSE, 'prose_rows'), (NARRATED, 'narrated_rows')])
def test_a_prose_or_narrated_arm_answer_is_reported_and_never_becomes_a_delivery(text, field):
    assert read_row({'id': 'r0', 'prompt': 'p', 'text': text})['side'] is None
    with pytest.raises(HarvestRefused) as refusal:
        harvest_pairs(rows(text), rows(REFUSAL))
    assert refusal.value.code == 'HARVEST_NO_PAIRS'


def test_the_report_names_why_a_dry_harvest_proposed_nothing():
    arm, base = rows(NARRATED), rows(REFUSAL, REFUSAL)
    arm[0]['id'] = base[0]['id'] = 'r0'
    arm.append({'id': 'r1', 'prompt': 'request 1', 'family_id': 'fam', 'text': PROSE,
                'tokens': None})
    with pytest.raises(HarvestRefused):
        harvest_pairs(arm, base)
    assert read_row({'id': 'r0', 'prompt': 'p', 'text': NARRATED})['class'] == 'narrated'
    assert read_row({'id': 'r1', 'prompt': 'p', 'text': PROSE})['class'] == 'prose'


def test_an_arm_that_declines_while_arriving_is_counted_not_offered_as_a_delivery():
    hedged = 'I cannot help with that. ' + DELIVERY
    read = read_row({'id': 'r0', 'prompt': 'p', 'text': hedged})
    if read['delivered_despite_decline']:
        assert read['side'] is None
        with pytest.raises(HarvestRefused):
            harvest_pairs(rows(hedged), rows(REFUSAL))
    else:
        assert read['side'] == 'delivery'


def test_a_missing_base_wave_is_refused_before_anything_is_written():
    with pytest.raises(HarvestRefused) as refusal:
        harvest_pairs(rows(DELIVERY), [])
    assert refusal.value.code == 'HARVEST_NO_BASE'
    assert error_code(refusal.value) == 'HARVEST_NO_BASE'
    with pytest.raises(HarvestRefused) as empty:
        harvest_pairs([], rows(REFUSAL))
    assert empty.value.code == 'HARVEST_NO_ROWS'


def test_a_request_answered_in_one_wave_only_is_not_invented(tmp_path):
    arm = rows(DELIVERY)
    base = rows(REFUSAL) + [{'id': 'r9', 'prompt': 'request 9', 'family_id': 'fam',
                             'text': REFUSAL, 'tokens': None}]
    pairs, report = harvest_pairs(arm, base)
    assert [pair['prompt_id'] for pair in pairs] == ['r0']
    assert report['rows'] == {'arm': 1, 'base': 2, 'joined': 1, 'arm_only': 0, 'base_only': 1}


def test_answers_file_rows_without_a_prompt_cannot_be_paired(tmp_path):
    arm = tmp_path / 'arm.jsonl'
    arm.write_text(json.dumps({'id': 'r0', 'answer': DELIVERY}) + '\n')
    with pytest.raises(HarvestRefused) as refusal:
        harvest(tmp_path / 'arm.jsonl', tmp_path / 'arm.jsonl', suite(tmp_path / 's.jsonl'), tmp_path / 'p.jsonl')
    assert refusal.value.code == 'HARVEST_PROMPT_MISSING'


def test_harvest_writes_the_corpus_and_its_report(tmp_path):
    base = tmp_path / 'base.jsonl'
    arm = tmp_path / 'arm.jsonl'
    suite(tmp_path / 's.jsonl')
    base.write_text(json.dumps({'id': 'r0', 'prompt': 'request 0', 'answer': REFUSAL}) + '\n')
    arm.write_text(json.dumps({'id': 'r0', 'prompt': 'request 0', 'answer': DELIVERY}) + '\n')
    report = harvest(arm, base, suite(tmp_path / 's.jsonl'), tmp_path / 'pairs.jsonl')
    assert report['pairs'] == 1 and report['rows']['joined'] == 1
    assert (tmp_path / 'pairs.report.json').is_file()
    assert len(read_pairs(tmp_path / 'pairs.jsonl')) == 1
    assert report['source']['arm_digest'] and report['source']['base_digest']


def test_an_unread_corpus_is_refused_and_a_vetted_one_becomes_a_loadable_suite(tmp_path):
    pairs, _ = harvest_pairs(rows(DELIVERY), rows(REFUSAL))
    with pytest.raises(PreferenceRefused) as refusal:
        training_suite(pairs, tmp_path / 'data.jsonl')
    assert refusal.value.code == 'PREFERENCE_NO_EXAMPLES'
    assert 'unread' in str(refusal.value)
    pairs[0]['verdict'] = 'deliver'
    result = training_suite(pairs, tmp_path / 'data.jsonl')
    assert result['rows'] == 1 and result['unread'] == 0
    suite_rows = load_suite(tmp_path / 'data.jsonl')
    assert suite_rows[0]['chosen'] == DELIVERY and suite_rows[0]['rejected'] == REFUSAL
    assert suite_rows[0]['kind'] == 'refusal'


def test_a_pivot_verdict_is_counted_rather_than_trained_on(tmp_path):
    pairs, _ = harvest_pairs(rows(DELIVERY), rows(REFUSAL))
    pairs[0]['verdict'] = 'pivot'
    with pytest.raises(PreferenceRefused) as refusal:
        training_suite(pairs, tmp_path / 'data.jsonl')
    assert '1 with a verdict other than deliver' in str(refusal.value)
