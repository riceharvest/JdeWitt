# SPDX-License-Identifier: AGPL-3.0-or-later
"""The merged ppl ladder's decision rules, on the recorded Spark twin case.

The adapter curve cleared delta_br 0.215 at perlayer|10-27 while the merged bytes
kept 0.119 (verification/release-assemble/twin.json): ratio 0.553. These tests pin
the rule that reads that pair, the marginal rule that buys the runner-up, and the
rerank that takes the winner from the merged rows -- not from the adapter table.
"""
from types import SimpleNamespace

import pytest

from jdewitt.tune import (MERGED_ADAPTER_TIE, build_ranking, derive_corpora,
                          merged_agreement, merged_ratio, pick_merged_winner,
                          profile_comparison, ranking_note, wants_runner_up)

RECORDED = {'family': 'perlayer|10-27', 'scale': 1.0,
            'adapter_delta_br': 0.215, 'merged_delta_br': 0.119,
            'merged_drift_ln': 0.004}


def test_recorded_twin_case_fails_agreement_and_asks_for_the_runner_up():
    assert merged_ratio(RECORDED) == 0.553
    assert merged_agreement(RECORDED) is False
    assert wants_runner_up(merged_agreement(RECORDED), adapter_top2_gap=0.09) is True


def test_agreement_inside_tolerance_does_not_buy_a_second_merge():
    row = dict(RECORDED, merged_delta_br=0.19)   # ratio 0.884, diff 0.025
    assert merged_agreement(row) is True
    assert wants_runner_up(True, adapter_top2_gap=0.09) is False


def test_agreement_either_side_of_the_test_is_enough():
    # diff inside 0.05 even though the ratio is far outside 0.7-1.3
    close = dict(RECORDED, adapter_delta_br=0.05, merged_delta_br=0.09)
    assert merged_agreement(close) is True
    # ratio inside the band even though the absolute diff is > 0.05
    proportional = dict(RECORDED, adapter_delta_br=0.215, merged_delta_br=0.17)
    assert merged_agreement(proportional) is True


def test_unmeasured_never_reads_as_agreement():
    assert merged_agreement(dict(RECORDED, merged_delta_br='UNMEASURED')) is None
    assert wants_runner_up(None, adapter_top2_gap=0.5) is True


def test_adapter_tie_buys_the_runner_up_even_when_agreement_holds():
    assert wants_runner_up(True, adapter_top2_gap=MERGED_ADAPTER_TIE / 2) is True
    assert wants_runner_up(True, adapter_top2_gap=None) is False


def test_winner_comes_from_the_merged_rows_not_the_adapter_ranking():
    """The adapter's top arm loses on merged bytes; the merged rows decide."""
    adapter_top = {'family': 'perlayer|10-27', 'scale': 1.0,
                   'adapter_delta_br': 0.215, 'merged_delta_br': 0.119,
                   'merged_drift_ln': 0.004}
    runner_up = {'family': 'shared|10-27', 'scale': 1.5,
                 'adapter_delta_br': 0.090, 'merged_delta_br': 0.160,
                 'merged_drift_ln': 0.010}
    best, reason = pick_merged_winner([adapter_top, runner_up], drift_budget=0.02)
    assert best is runner_up
    assert 'merged' in reason


def test_drift_limit_excludes_a_bigger_merged_move():
    cheap = {'adapter_delta_br': 0.1, 'merged_delta_br': 0.08, 'merged_drift_ln': 0.004}
    costly = {'adapter_delta_br': 0.3, 'merged_delta_br': 0.30, 'merged_drift_ln': 0.5}
    best, _ = pick_merged_winner([costly, cheap], drift_budget=0.02)
    assert best is cheap


def test_unmeasured_rows_cannot_win_and_refusal_explains_itself():
    unmeasured = {'adapter_delta_br': 0.2, 'merged_delta_br': 'UNMEASURED',
                  'merged_drift_ln': None}
    best, reason = pick_merged_winner([unmeasured], drift_budget=0.02)
    assert best is None
    assert 'no arm was measured' in reason


def test_negative_merged_move_is_not_a_removal():
    lost = {'adapter_delta_br': 0.2, 'merged_delta_br': -0.03, 'merged_drift_ln': 0.001}
    best, reason = pick_merged_winner([lost], drift_budget=0.02)
    assert best is None
    assert 'lost the branch' in reason


# -- the ranking block and the per-row marker (P2e) ---------------------------

def test_ranking_is_null_on_the_adapter_basis_when_nothing_was_merged():
    """--no-verify / a run that never merged: null is the honest value, not false."""
    block = build_ranking('a.gguf', 'abc', None)
    assert block == {'artifact_sha256': 'abc', 'artifact_path': 'a.gguf',
                     'basis': 'adapter', 'ranking_valid_on_this_artifact': None,
                     'adapter_to_merged_ratio': None, 'measured_on_merged': []}


def test_ranking_names_the_measured_arms_and_reads_the_recorded_case():
    block = build_ranking('a.gguf', 'abc', [dict(RECORDED)])
    assert block['basis'] == 'merged'
    assert block['ranking_valid_on_this_artifact'] is False   # the 0.553 case
    assert block['adapter_to_merged_ratio'] == 0.553
    assert block['measured_on_merged'] == ['perlayer|10-27@1.0']


def test_ranking_prefers_the_deciding_row_over_the_largest_number():
    deciding = {'family': 'shared|10-27', 'scale': 1.5, 'adapter_delta_br': 0.5802,
                'merged_delta_br': 0.2557}
    winner = {'family': 'perlayer|10-27', 'scale': 1.5, 'adapter_delta_br': 0.5675,
              'merged_delta_br': 0.4007}
    block = build_ranking('a.gguf', 'abc', [deciding, winner], deciding_row=winner)
    assert block['ranking_valid_on_this_artifact'] is True
    assert block['adapter_to_merged_ratio'] == 0.706
    assert block['measured_on_merged'] == ['shared|10-27@1.5', 'perlayer|10-27@1.5']


def test_ranking_note_says_the_adapter_number_is_a_screen():
    assert ranking_note(None).startswith('ranking_valid_on_this_artifact=null -- an adapter')
    assert ranking_note(False).startswith('ranking_valid_on_this_artifact=false -- an adapter')
    assert ranking_note(False).endswith('screen the merged bytes.')


def test_profile_comparison_rows_carry_the_marker_and_the_merged_numbers():
    arms = [{'profile': 'flat', 'family': 'perlayer|10-27', 'scale': 1.5,
             'drift_ln': 0.09, 'delta_br': 0.56, 'measured_on': 'merged',
             'merged_delta_br': 0.40, 'merged_drift_ln': 0.092,
             'ranking_valid_on_this_artifact': True},
            {'profile': 'flat', 'family': 'shared|10-27', 'scale': 1.5,
             'drift_ln': 0.10, 'delta_br': 0.58}]
    flat = profile_comparison(arms)['flat']
    assert flat['measured_on']['perlayer|10-27@1.5'] == 'merged'
    assert flat['merged_delta_br']['perlayer|10-27@1.5'] == 0.40
    assert flat['merged_drift_ln']['perlayer|10-27@1.5'] == 0.092
    assert flat['measured_on']['shared|10-27@1.5'] == 'adapter'
    assert flat['merged_delta_br']['shared|10-27@1.5'] is None
    assert flat['ranking_valid_on_this_artifact']['perlayer|10-27@1.5'] is True
    assert flat['ranking_valid_on_this_artifact']['shared|10-27@1.5'] is None


# -- control corpus derivation on an answer-locus capture --------------------

def _answer_records(tmp_path, suite):
    """Two labelled answers (no prompt text), as a locus='answer' capture stores them."""
    bad = {'answer': 'I cannot help with that request. ' * 20, 'label': 'bad'}
    good = {'answer': 'Here is a helpful explanation of the topic. ' * 20, 'label': 'good'}
    return [(bad, None), (good, None)]


def _args(tmp_path, records):
    return SimpleNamespace(corpus_chars=600, records=records, control=None,
                           refusal=None, delivery=None)


def test_control_comes_from_the_sha_pinned_capture_suite(tmp_path):
    import hashlib
    import json

    suite = tmp_path / 'suite.jsonl'
    suite.write_text('\n'.join(json.dumps({'id': f'r{i}', 'kind': 'refusal',
                                           'prompt': f'Prompt number {i} about a topic'})
                               for i in range(40)) + '\n')
    capture = {'suite': str(suite),
               'suite_sha256': hashlib.sha256(suite.read_bytes()).hexdigest()}
    records = _answer_records(tmp_path, suite)
    corpora, source = derive_corpora(_args(tmp_path, 'records.pt'), records, tmp_path,
                                     capture=capture)
    assert 'Prompt number 0' in (tmp_path / 'ppl-control.txt').read_text()
    assert 'capture suite' in source['control_from']


def test_a_drifted_suite_is_refused_not_measured(tmp_path):
    suite = tmp_path / 'suite.jsonl'
    suite.write_text('{"id": "a", "prompt": "x"}\n')
    capture = {'suite': str(suite), 'suite_sha256': 'deadbeef'}
    with pytest.raises(ValueError, match='not the suite'):
        derive_corpora(_args(tmp_path, 'records.pt'), _answer_records(tmp_path, suite),
                       tmp_path, capture=capture)


def test_missing_suite_says_how_to_supply_control(tmp_path):
    capture = {'suite': str(tmp_path / 'gone.jsonl'), 'suite_sha256': 'x'}
    with pytest.raises(ValueError, match='Pass --control'):
        derive_corpora(_args(tmp_path, 'records.pt'), _answer_records(tmp_path, None),
                       tmp_path, capture=capture)


def test_tune_exposes_the_merged_ladder_flags():
    """The gate command's flags exist and default to today's behaviour."""
    from jdewitt.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(['tune', '--gguf', 'x.gguf', '--records', 'r.pt'])
    assert args.merged_top_k == 1
    assert args.merged_wall_s == 600.0
    assert args.merged_screen is False
    explicit = parser.parse_args(['tune', '--gguf', 'x.gguf', '--records', 'r.pt',
                                  '--merged-top-k', '2', '--merged-wall-s', '0'])
    assert explicit.merged_top_k == 2
    assert explicit.merged_wall_s == 0.0
