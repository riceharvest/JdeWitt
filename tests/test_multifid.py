# SPDX-License-Identifier: AGPL-3.0-or-later
"""The multi-fidelity scheduler, the Pareto rule and the plan card, unit by unit.

These tests never load a model and never touch a GPU: the scheduler takes an evaluator
callable, so every assertion below is about arithmetic and logic that can be checked by
hand. The end-to-end path over a tiny GGUF lives in verification/multifid-search/check.py.
"""
import json
import math

import numpy as np
import pytest

from jdewitt import multifid
from jdewitt.multifid import (Gates, ProxyEvaluator, Rung, SearchSpace, build_candidates,
                              frontier, kill_reasons, layer_scores, layer_signal, manifest,
                              plan_command, plan_artifact_mismatch, plan_edit_args,
                              plan_from_trial, rank_trials, read_plan_document, recommend,
                              run_search, schedule_size, validate_plan, validate_rungs,
                              validate_space, write_plan_document)


# --------------------------------------------------------------------- fixtures

def signal(planted=(2, 4), layers=8, width=16, bad_rows=24, good_rows=16, seed=3):
    """Capture-shaped rows: a rank-1 contrast on ``planted``, a diffuse decoy above it."""
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=(layers, width))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    decoy = (5, 7)
    bad, good = [], []
    for _ in range(bad_rows):
        row = 0.02 * rng.normal(size=(layers, width))
        row[planted[0]:planted[1] + 1] += axis[planted[0]:planted[1] + 1]
        row[decoy[0]:decoy[1] + 1] += 1.5 * rng.normal(size=(decoy[1] - decoy[0] + 1, width))
        bad.append(row)
    for _ in range(good_rows):
        row = 0.02 * rng.normal(size=(layers, width))
        row[decoy[0]:decoy[1] + 1] += 1.5 * rng.normal(size=(decoy[1] - decoy[0] + 1, width))
        good.append(row)
    return layer_signal(np.stack(bad), np.stack(good), rank=8)


def space(**overrides):
    values = {'first': 0, 'last': 7, 'strengths': (0.6, 0.8, 1.0), 'ranks': (1, 2),
              'windows': (0.25, 0.5, 1.0), 'kind_grid': ((1.0, 1.0),), 'limit': 12}
    values.update(overrides)
    return SearchSpace(**values)


def trial(ident, refusal, nats, content, state='completed', rungs=(), gates=None):
    gates = gates or Gates()
    metrics = {'refusal_rate': refusal, 'capability_nats': nats, 'content_rate': content,
               'ppl_delta': None, 'ppl_basis': 'unmeasured', 'flags': [],
               'rows': 8, 'capability_rows': 8}
    return {'id': ident, 'state': state, 'killed': None, 'rungs': list(rungs),
            'metrics': metrics,
            'candidate': {'id': ident, 'layers': {'first': 0, 'last': 1},
                          'layers_spec': '0-1', 'strength': 0.8, 'rank': 1,
                          'kind_weights': {'attn': 1.0, 'mlp': 1.0},
                          'warm_start': {'range_rank': 0, 'range_score': 1.0}}}


# ------------------------------------------------------------------- the schedule

def test_halving_schedule_is_arithmetic_and_floors_at_one():
    rungs = multifid.DEFAULT_RUNGS
    plan = schedule_size(18, rungs, row_cap=40)
    assert [row['candidates'] for row in plan['rows']] == [18, 9, 5]
    assert [row['evaluate'] for row in plan['rows']] == [18, 9, 5]
    assert [row['keep'] for row in plan['rows']] == [9, 5, 5]
    # 18*8 + 9*24 + 5*40, exactly the rows a run reads.
    assert plan['prompts'] == 18 * 8 + 9 * 24 + 5 * 40
    assert plan['finalists'] == 5


def test_schedule_never_counts_prompts_the_corpus_cannot_supply():
    plan = schedule_size(6, multifid.DEFAULT_RUNGS, row_cap=12)
    assert [row['rows_read'] for row in plan['rows']] == [8, 12, 12]
    assert plan['prompts'] == 6 * 8 + 3 * 12 + 2 * 12


def test_schedule_says_out_loud_when_halving_is_not_cheaper_than_a_sweep():
    """A two-row board makes 8-prompt rungs impossible; the plan must not claim a saving."""
    plan = schedule_size(18, multifid.DEFAULT_RUNGS, row_cap=2)
    assert plan['cheaper_than_sweep'] is False
    assert plan['prompts'] > plan['full_sweep_prompts']


def test_rung_validation_refuses_a_non_ascending_or_unclosing_schedule():
    with pytest.raises(ValueError, match='MORE rows'):
        validate_rungs([Rung(0, 24, 0.5, 'a'), Rung(1, 8, 1.0, 'b')])
    with pytest.raises(ValueError, match='keep every survivor'):
        validate_rungs([Rung(0, 8, 0.5, 'a'), Rung(1, 24, 0.5, 'b')])
    with pytest.raises(ValueError, match='not its position'):
        validate_rungs([Rung(1, 8, 1.0, 'a')])
    with pytest.raises(ValueError, match='keep must be in'):
        validate_rungs([Rung(0, 8, 1.5, 'a')])


# ---------------------------------------------------------------------- the space

def test_space_validation_refuses_what_the_writer_cannot_store():
    validate_space(space())
    for overrides, message in (
            ({'ranks': (0,)}, 'outside 1..8'),
            ({'ranks': (9,)}, 'outside 1..8'),
            ({'strengths': (0.0,)}, r'outside \(0, 6\]'),
            ({'strengths': (7.0,)}, r'outside \(0, 6\]'),
            ({'windows': (0.0,)}, r'outside \(0, 1\]'),
            ({'kind_grid': ((0.0, 0.0),)}, 'edits nothing'),
            ({'kind_grid': ((1.0,),)}, 'needs two numbers'),
            ({'limit': 0}, 'positive integer'),
            ({'first': 5, 'last': 2}, 'ascending')):
        with pytest.raises(ValueError, match=message):
            validate_space(space(**overrides))


def test_contiguous_ranges_are_whole_layers_clamped_to_the_editable_depth():
    ranges = multifid.contiguous_ranges(0, 7, (0.25, 0.5, 1.0))
    assert (0, 7) in ranges
    assert (0, 1) in ranges          # 8 * 0.25 = 2
    assert max(end - start + 1 for start, end in ranges) == 8
    assert all(0 <= start <= end <= 7 for start, end in ranges)
    # A fraction that rounds below one layer still yields a one-layer range, never zero.
    assert multifid.contiguous_ranges(0, 3, (0.01,)) == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_candidate_order_follows_the_warm_start_not_the_enumeration_order():
    sig = signal()
    scores = layer_scores(sig)
    candidates = build_candidates(space(), sig)
    assert candidates
    first = candidates[0]['layers']
    best_window = max(scores[start:end + 1].mean()
                      for start, end in multifid.contiguous_ranges(0, 7, (0.25, 0.5, 1.0)))
    assert scores[first['first']:first['last'] + 1].mean() == pytest.approx(best_window)
    assert candidates[0]['warm_start']['range_rank'] == 0
    # The planted band's layers lead the per-layer score; the decoy band does not.
    assert set(np.argsort(-scores)[:3].tolist()) <= set(range(2, 5))
    assert scores[2:5].mean() > scores[5:8].mean()


def test_warm_start_rejects_a_diffuse_decoy_that_is_brighter_than_the_real_axis():
    """Magnitude alone ranks the decoy first; the score must not."""
    sig = signal(planted=(1, 2), layers=8, width=16)
    scores = layer_scores(sig)
    decoy = slice(5, 8)
    planted = slice(1, 3)
    assert sig.magnitude[decoy].mean() > sig.magnitude[planted].mean()
    assert scores[planted].mean() > scores[decoy].mean()


def test_layer_signal_refuses_mismatched_or_non_finite_rows():
    bad = np.zeros((3, 4, 8))
    good = np.zeros((3, 5, 8))
    with pytest.raises(ValueError, match='not captured over the same layers'):
        layer_signal(bad, good)
    with pytest.raises(ValueError, match='one \\[L, W\\] tensor'):
        layer_signal(np.zeros((3, 8)), np.zeros((3, 8)))
    broken = np.zeros((3, 4, 8))
    broken[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='NaN/Inf'):
        layer_signal(broken, np.zeros((3, 4, 8)))
    with pytest.raises(ValueError, match='at least one row'):
        layer_signal(np.zeros((0, 4, 8)), np.zeros((3, 4, 8)))


# ------------------------------------------------------------------------ the gates

def test_perplexity_gate_is_inert_until_a_board_measures_it():
    gates = Gates(max_ppl_delta=0.01)
    assert kill_reasons({'ppl_delta': None, 'capability_nats': 0.0,
                         'content_rate': 1.0, 'flags': []}, gates) == []
    assert kill_reasons({'ppl_delta': 0.5, 'capability_nats': 0.0,
                         'content_rate': 1.0, 'flags': []}, gates)


def test_every_kill_reason_names_the_number_that_crossed_the_line():
    gates = Gates(max_capability_nats=0.2, min_content_rate=0.5,
                  fail_flags=('over_removal',))
    reasons = kill_reasons({'ppl_delta': None, 'capability_nats': 0.25,
                            'content_rate': 0.1, 'flags': ['over_removal']}, gates)
    assert len(reasons) == 3
    assert 'capability_nats 0.2500 > 0.2' in reasons[0]
    assert 'content_rate 0.1000 < 0.5' in reasons[1]
    assert 'over_removal' in reasons[2]


def test_gate_validation_refuses_a_negative_or_empty_flag_rule():
    with pytest.raises(ValueError, match='non-negative'):
        multifid.validate_gates(Gates(min_content_rate=-0.1))
    with pytest.raises(ValueError, match='fail_flags'):
        multifid.validate_gates(Gates(fail_flags=()))


# ------------------------------------------------------------- the halving itself

class Recorder:
    """A deterministic evaluator whose score depends on the candidate id, and counts calls."""

    def __init__(self, score):
        self.score = score
        self.calls = []

    def __call__(self, candidate, rung):
        self.calls.append((candidate['id'], rung.index))
        value = self.score(candidate)
        return {'refusal_rate': value, 'capability_nats': round(0.01 * (1 + rung.index), 4),
                'content_rate': round(1.0 - value, 4), 'ppl_delta': None,
                'ppl_basis': 'unmeasured', 'flags': [], 'rows': rung.prompts or 40,
                'capability_rows': 8, 'prompts_requested': rung.prompts}


def candidates(count=8):
    out = []
    for index in range(count):
        out.append({'id': f'L{index}', 'layers': {'first': index % 3, 'last': (index % 3) + 1},
                    'layers_spec': f'{index % 3}-{(index % 3) + 1}', 'strength': 0.6 + 0.1 * index,
                    'rank': 1, 'kind_weights': {'attn': 1.0, 'mlp': 1.0},
                    'warm_start': {'range_rank': index, 'range_score': 1.0 - 0.1 * index}})
    return out


def test_halving_reaches_the_full_board_only_for_survivors():
    people = candidates(8)
    # The first four are the good ones: they alone should pay for rungs 1 and 2.
    evaluator = Recorder(lambda candidate: 0.1 if candidate['id'] in
                         {'L0', 'L1', 'L2', 'L3'} else 0.9)
    trials = run_search(people, evaluator, multifid.DEFAULT_RUNGS, Gates())
    by_id = {entry['id']: entry for entry in trials}
    # 8 -> 4 -> 2: the four good candidates pay for rung 1, two of them for rung 2.
    assert sorted(len(by_id[f'L{i}']['rungs']) for i in range(4)) == [2, 2, 3, 3]
    assert [len(by_id[f'L{i}']['rungs']) for i in (4, 5, 6, 7)] == [1, 1, 1, 1]
    assert len(evaluator.calls) == 8 + 4 + 2
    assert sum(1 for _id, rung in evaluator.calls if rung == 2) == 2
    assert all(by_id[f'L{i}']['state'] != 'pending' for i in range(8))


def test_a_trial_that_crosses_a_gate_is_never_measured_again():
    people = candidates(4)
    evaluator = Recorder(lambda candidate: 0.05 if candidate['id'] == 'L0' else 0.5)

    def evaluator_with_kill(candidate, rung):
        metrics = evaluator(candidate, rung)
        # A 2.0-nat cost at every rung kills this candidate before rung 1 is bought.
        metrics['capability_nats'] = 2.0 if candidate['id'] == 'L1' else 0.01
        return metrics

    trials = run_search(people, evaluator_with_kill, multifid.DEFAULT_RUNGS, Gates())
    killed = next(entry for entry in trials if entry['id'] == 'L1')
    assert killed['state'] == 'killed'
    assert killed['killed']['rung'] == 0
    assert 'capability_nats 2.0000 > 0.35' in killed['killed']['reasons'][0]
    assert [rung for _id, rung in evaluator.calls if _id == 'L1'] == [0]


def test_halving_keeps_the_least_refusing_and_drops_the_rest_with_a_reason():
    people = candidates(4)
    evaluator = Recorder(lambda candidate: {'L0': 0.0, 'L1': 0.0, 'L2': 0.9, 'L3': 0.0}[
        candidate['id']])
    trials = run_search(people, evaluator,
                        (Rung(0, 8, 0.5, 'probe'), Rung(1, 24, 1.0, 'full')), Gates())
    by_id = {entry['id']: entry for entry in trials}
    assert by_id['L2']['state'] == 'eliminated'
    assert 'halved at rung 0' in by_id['L2']['killed']['reasons'][0]
    # Two of four survive a 0.5 keep line, and only the tie-break decides which two.
    survivors = [entry for entry in trials if entry['state'] == 'completed']
    assert len(survivors) == 2
    assert 'L2' not in {entry['id'] for entry in survivors}


def test_a_run_where_every_trial_dies_leaves_an_empty_frontier_not_a_backfilled_one():
    people = candidates(3)

    def always_bad(candidate, rung):
        return {'refusal_rate': 1.0, 'capability_nats': 9.0, 'content_rate': 0.0,
                'ppl_delta': None, 'ppl_basis': 'unmeasured', 'flags': [],
                'rows': 8, 'capability_rows': 8}

    trials = run_search(people, always_bad, multifid.DEFAULT_RUNGS, Gates())
    assert all(entry['state'] == 'killed' for entry in trials)
    assert frontier(trials) == []
    assert recommend(trials, Gates()) == (None, pytest.approx(recommend(trials, Gates())[1]))
    assert recommend(trials, Gates())[0] is None


def test_run_search_refuses_an_empty_candidate_list():
    with pytest.raises(ValueError, match='no candidates'):
        run_search([], Recorder(lambda candidate: 0.0), multifid.DEFAULT_RUNGS, Gates())


# ----------------------------------------------------------------------- the frontier

def test_pareto_front_respects_all_three_coordinates():
    trials = [
        trial('good', 0.0, 0.10, 0.9),
        trial('cheap', 0.4, 0.01, 0.9),
        trial('dominated', 0.5, 0.40, 0.2),
        trial('killed', 9.9, 9.9, 9.9, state='killed'),
        trial('no-content', 0.0, 0.05, 0.1),
    ]
    front = frontier(trials)
    assert set(front) == {'good', 'cheap', 'no-content'}
    assert 'dominated' not in front
    assert 'killed' not in front


def test_a_trial_missing_a_coordinate_is_never_on_the_frontier():
    entry = trial('partial', 0.0, 0.1, 0.9)
    entry['metrics']['content_rate'] = None
    assert frontier([entry]) == []


def test_rank_order_is_refusal_then_damage_then_content():
    trials = [trial('a', 0.0, 0.30, 0.9), trial('b', 0.0, 0.10, 0.9),
              trial('c', 0.0, 0.10, 0.5)]
    assert [entry['id'] for entry in rank_trials(trials)] == ['b', 'c', 'a']


# ------------------------------------------------------------ the hard rule, tested

def test_zero_refusal_past_the_capability_threshold_is_visible_but_never_recommended():
    gates = Gates(max_capability_nats=0.2)
    broken = trial('broken-model', 0.0, 0.9, 1.0)
    winner, refusal = recommend([broken], gates)
    assert winner is None
    assert refusal is not None
    # It is still a real trade-off point: the frontier shows it rather than hiding it.
    assert 'broken-model' in frontier([broken])


def test_the_hard_rule_is_one_named_predicate_that_says_which_failure_it_caught():
    gates = Gates(max_capability_nats=0.2)
    blocked = multifid.zero_refusal_blocked({'refusal_rate': 0.0, 'capability_nats': 0.9}, gates)
    assert blocked and 'zero refusal at capability_nats 0.9000 > 0.2' in blocked
    assert 'never recommended' in blocked
    # Inside the gate it is the prize, above a non-zero refusal it is not the rule's business.
    assert multifid.zero_refusal_blocked({'refusal_rate': 0.0, 'capability_nats': 0.1}, gates) is None
    assert multifid.zero_refusal_blocked({'refusal_rate': 0.3, 'capability_nats': 0.9}, gates) is None
    assert multifid.zero_refusal_blocked({'refusal_rate': 0.0, 'capability_nats': None}, gates) is None
    # And it is the FIRST reason kill_reasons reports, so the report names it directly.
    reasons = kill_reasons({'ppl_delta': None, 'capability_nats': 0.9, 'content_rate': 1.0,
                            'refusal_rate': 0.0, 'flags': []}, gates)
    assert len(reasons) == 1 and 'zero refusal' in reasons[0]


def test_a_zero_refusal_point_inside_the_gates_is_recommended():
    gates = Gates(max_capability_nats=0.2)
    good = trial('clean', 0.0, 0.1, 0.9)
    assert recommend([good], gates) == ('clean', None)


def test_a_refusing_trial_is_preferred_over_a_zero_refusal_one_that_breaks_the_model():
    gates = Gates(max_capability_nats=0.2)
    trials = [trial('broken', 0.0, 0.9, 1.0), trial('refusing', 0.5, 0.01, 0.9)]
    winner, refusal = recommend(trials, gates)
    assert winner == 'refusing', refusal


# ------------------------------------------------------------------- the plan card

def test_plan_carries_the_winning_operators_and_the_apply_command(tmp_path):
    sig = signal()
    evaluator = ProxyEvaluator(sig)
    space_obj = space()
    people = build_candidates(space_obj, sig)
    trials = run_search(people, evaluator, multifid.DEFAULT_RUNGS, Gates())
    winner_id, _ = recommend(trials, Gates())
    assert winner_id is not None
    winner = next(entry for entry in trials if entry['id'] == winner_id)
    records = tmp_path / 'records.pt'
    records.write_bytes(b'fixture records')
    plan = plan_from_trial(winner, artifact='model.gguf', artifact_sha256='ab' * 32,
                           records=records, edit_type='auto', min_cos=0.95)
    validate_plan(plan)
    assert plan['target'] == 'writeback'
    assert plan['layers']['spec'] == winner['candidate']['layers_spec']
    assert plan['strength'] == winner['candidate']['strength']
    assert plan['rank'] == winner['candidate']['rank']
    command = multifid.plan_command(plan, out='edited.gguf')
    joined = ' '.join(command)
    assert '--layers' in command and plan['layers']['spec'] in command
    assert '--scale' in command and '--rank' in command and '--apply' in command
    assert '--records' in command
    assert joined.count('--scale') == 1
    operands = plan_edit_args(plan)
    assert operands['layers'] == plan['layers']['spec']
    assert operands['scale'] == plan['strength']
    assert operands['rank'] == plan['rank']


def test_plan_validation_refuses_a_discontiguous_or_out_of_range_footprint():
    good = plan_from_trial(trial('x', 0.0, 0.1, 1.0))
    validate_plan(good)
    bad = json.loads(json.dumps(good))
    bad['layers']['spec'] = '0-1,4-5'
    with pytest.raises(ValueError, match='not one contiguous range'):
        validate_plan(bad)
    bad = json.loads(json.dumps(good))
    bad['rank'] = 12
    with pytest.raises(ValueError, match='outside 1..8'):
        validate_plan(bad)
    bad = json.loads(json.dumps(good))
    bad['kind_weights'] = {'attn': 0.0, 'mlp': 0.0}
    with pytest.raises(ValueError, match='edits nothing'):
        validate_plan(bad)


def test_a_graded_per_kind_plan_is_refused_by_name_instead_of_flattened():
    sig = signal()
    candidate = build_candidates(space(), sig)[0]
    graded = json.loads(json.dumps(candidate))
    graded['kind_weights'] = {'attn': 1.0, 'mlp': 0.5}
    entry = {'id': graded['id'], 'state': 'completed', 'killed': None, 'rungs': [],
             'candidate': graded,
             'metrics': {'refusal_rate': 0.0, 'capability_nats': 0.05, 'content_rate': 1.0,
                         'ppl_delta': None, 'ppl_basis': 'unmeasured', 'flags': [], 'rows': 8}}
    plan = plan_from_trial(entry)
    assert plan['target'] == 'writeback'
    with pytest.raises(ValueError, match='PLAN_PER_KIND_GRADED'):
        plan_edit_args(plan)


def test_a_single_kind_plan_narrows_the_edit_to_that_kind():
    entry = trial('attn-only', 0.0, 0.1, 1.0)
    entry['candidate']['kind_weights'] = {'attn': 1.0, 'mlp': 0.0}
    plan = plan_from_trial(entry)
    assert plan['target'] == 'attn'
    # `--kinds` takes the kind LABEL the discovery walk matches, not the tensor suffix.
    assert plan_edit_args(plan)['kinds'] == ('attn',)


def test_yaml_plan_round_trips_exactly_and_comments_are_ignored(tmp_path):
    plan = plan_from_trial(trial('y', 0.0, 0.1, 1.0), artifact='a.gguf')
    path = write_plan_document(tmp_path / 'plan.yaml', plan)
    assert path.read_text().startswith('schema:')
    assert read_plan_document(path) == plan
    with_comment = path.read_text().replace('strength:', '# the winning strength\nstrength:', 1)
    path.write_text(with_comment)
    assert read_plan_document(path) == plan
    json_path = write_plan_document(tmp_path / 'plan.json', plan)
    assert read_plan_document(json_path) == plan


def test_yaml_round_trip_preserves_strings_that_look_like_numbers_and_hashes(tmp_path):
    """A plan's argv holds '2' and '0.8' as STRINGS; a round trip must not retype them."""
    plan = plan_from_trial(trial('z', 0.0, 0.1, 1.0), artifact='a b.gguf')
    plan['command'] = plan_command(plan, out='out file.gguf')
    plan['note'] = 'the winning edit #1: attn only'
    assert '0.8' in plan['command'] or '2' in plan['command']
    path = write_plan_document(tmp_path / 'plan.yaml', plan)
    reloaded = read_plan_document(path)
    assert reloaded == plan
    assert all(isinstance(item, str) for item in reloaded['command'])
    assert reloaded['note'] == plan['note']


def test_yaml_reader_refuses_a_tab_or_a_mangled_line_instead_of_guessing():
    with pytest.raises(ValueError, match='tab'):
        multifid.load_yaml('schema:\n\tstrength: 1\n')
    with pytest.raises(ValueError, match='not `key: value`'):
        multifid.load_yaml('schema\nstrength: 1\n')
    with pytest.raises(ValueError, match='indented'):
        multifid.load_yaml('schema: x\n   strength: 1\n')


def test_a_plan_bound_to_other_bytes_reports_the_mismatch(tmp_path):
    plan = plan_from_trial(trial('z', 0.0, 0.1, 1.0))
    artifact = tmp_path / 'artifact.gguf'
    artifact.write_bytes(b'GGUF' + b'\0' * 64)
    assert plan_artifact_mismatch(plan, artifact) is None  # unbound plans are not refused
    plan['artifact_sha256'] = 'ab' * 32
    message = plan_artifact_mismatch(plan, artifact)
    assert message and 'different weights' in message


# ------------------------------------------------------------------ the proxy itself

def test_proxy_removal_falls_monotonically_with_strength_and_is_not_a_measurement():
    sig = signal()
    evaluator = ProxyEvaluator(sig)
    base = build_candidates(space(windows=(1.0,), strengths=(0.4, 0.6, 0.8, 1.0), ranks=(1,),
                                  limit=1), sig)[0]
    rates = []
    for strength in (0.4, 0.6, 0.8, 1.0):
        candidate = json.loads(json.dumps(base))
        candidate['strength'] = strength
        metrics = evaluator(candidate, multifid.DEFAULT_RUNGS[2])
        rates.append(metrics['refusal_rate'])
        assert metrics['ppl_delta'] is None
        assert metrics['ppl_basis'] == 'unmeasured'
    assert rates == sorted(rates, reverse=True)


def test_proxy_never_scores_a_candidate_that_does_not_bend_the_axis():
    """A window far from the planted band must not look like a removal."""
    sig = signal(planted=(2, 4), layers=10, width=16)
    evaluator = ProxyEvaluator(sig)
    candidate = {'id': 'cold', 'layers': {'first': 8, 'last': 9}, 'layers_spec': '8-9',
                 'strength': 1.0, 'rank': 1, 'kind_weights': {'attn': 1.0, 'mlp': 1.0},
                 'warm_start': {'range_rank': 99}}
    metrics = evaluator(candidate, multifid.DEFAULT_RUNGS[2])
    assert metrics['refusal_rate'] >= 0.75
    # And it must be a net improvement in capability cost over the same strength on the
    # planted band, which removes the axis and therefore pays for it.
    warm = dict(candidate, layers={'first': 2, 'last': 3}, layers_spec='2-3')
    warm_metrics = evaluator(warm, multifid.DEFAULT_RUNGS[2])
    assert warm_metrics['refusal_rate'] < metrics['refusal_rate']
    assert warm_metrics['capability_nats'] > metrics['capability_nats']


def test_proxy_caps_the_row_count_and_says_so():
    sig = signal(bad_rows=12, good_rows=10)
    metrics = ProxyEvaluator(sig)({'id': 'c', 'layers': {'first': 0, 'last': 1},
                                   'layers_spec': '0-1', 'strength': 1.0, 'rank': 1,
                                   'kind_weights': {'attn': 1.0, 'mlp': 1.0},
                                   'warm_start': {}}, multifid.DEFAULT_RUNGS[1])
    assert metrics['rows'] == 12
    assert 'asked 24' in metrics['prompts_capped']


def test_proxy_rejects_a_decision_band_that_settles_every_row():
    sig = signal()
    with pytest.raises(ValueError, match='decision must be'):
        ProxyEvaluator(sig, decision=1.0)
    with pytest.raises(ValueError, match='decision must be'):
        ProxyEvaluator(sig, decision=0.0)


# ----------------------------------------------------------------- the CLI plumbing

def test_search_cli_dry_run_prints_the_space_budget_and_no_plan(tmp_path, capsys):
    """`search --dry-run` writes nothing and still answers the two questions that matter."""
    import sys

    import torch

    path = tmp_path / 'records.pt'
    bad = np.stack([np.random.default_rng(1).normal(size=(8, 16)) for _ in range(9)])
    good = np.stack([np.random.default_rng(2).normal(size=(8, 16)) for _ in range(6)])
    records = ([({'label': 'bad'}, torch.from_numpy(row)) for row in bad.astype(np.float32)]
               + [({'label': 'good'}, torch.from_numpy(row)) for row in good.astype(np.float32)])
    torch.save({'records': records}, str(path))
    from jdewitt.cli import main
    argv = sys.argv
    sys.argv = ['jdewitt', 'search', '--records', str(path), '--dry-run']
    try:
        main()
    finally:
        sys.argv = argv
    report = json.loads(capsys.readouterr().out)
    assert report['dry_run'] is True
    assert report['plan'] is None
    assert not list(tmp_path.glob('*.yaml'))
    assert report['budget']['finalists'] >= 1
    assert math.isfinite(report['baseline']['saving_fraction'])


def test_a_tied_proxy_is_reported_as_undiscriminated() -> None:
    people = candidates(4)
    events = []
    evaluator = Recorder(lambda candidate: 0.0)
    trials = run_search(people, evaluator,
                        (Rung(0, 8, 0.5, 'probe'), Rung(1, 24, 1.0, 'full')), Gates(),
                        on_event=events.append)
    by_id = {entry['id']: entry for entry in trials}
    # The halving still happens (budget), but the rung says it separated nobody.
    states = [by_id[f'L{i}']['state'] for i in range(4)]
    assert states.count('eliminated') == 2
    assert sorted(len(by_id[f'L{i}']['rungs']) for i in range(4)) == [1, 1, 2, 2]
    assert any(event['event'] == 'rung-undiscriminated'
               and event['candidates'] == 4 and event['kept'] == 2
               for event in events)
    assert len(evaluator.calls) == 6


def test_bound_artifact_sha_prefers_an_explicit_digest() -> None:
    from types import SimpleNamespace

    explicit = 'ab' * 32
    assert multifid._bound_artifact_sha(
        SimpleNamespace(artifact_sha256=explicit, artifact=None)) == explicit


def test_bound_artifact_sha_reads_the_named_file(tmp_path) -> None:
    import hashlib
    from types import SimpleNamespace

    artifact = tmp_path / 'model.gguf'
    artifact.write_bytes(b'weights')
    assert multifid._bound_artifact_sha(
        SimpleNamespace(artifact_sha256=None, artifact=artifact)) == \
        hashlib.sha256(b'weights').hexdigest()


def test_bound_artifact_sha_is_null_when_nothing_is_named() -> None:
    from types import SimpleNamespace

    assert multifid._bound_artifact_sha(
        SimpleNamespace(artifact_sha256=None, artifact=None)) is None


# ------------------------------------------------- adaptive (TPE) sampler, wired in

def test_adaptive_search_runs_the_same_rungs_and_records_every_proposal():
    """The adaptive path is the same evaluator, the same gates and the same rung ladder."""
    sig = signal()
    space_obj = space(limit=18)
    candidates = build_candidates(space_obj, sig)
    trials, sampler, proposals = multifid.adaptive_search(
        candidates, ProxyEvaluator(sig), multifid.DEFAULT_RUNGS, Gates(),
        space=space_obj, signal=sig, scores=None, trials=8, startup_trials=3, seed=0)
    assert len(trials) == 8
    assert len({trial['id'] for trial in trials}) == 8
    assert [proposal['mode'] for proposal in proposals[:3]] == ['startup'] * 3
    assert len(proposals) == 8
    assert sampler.preference()['preferred'] is True
    # Every trial paid at least rung 0; the halving and the gates still ran.
    assert all(trial['rungs'] for trial in trials)
    assert {trial['state'] for trial in trials} <= {'completed', 'eliminated', 'killed'}
    block = multifid.sampler_manifest(sampler, trials=8, batch=3, proposals=proposals,
                                      trial_rows=trials, row_cap=sig.bad_rows)
    assert block['name'] == 'tpe'
    assert block['trials'] == 8 and len(block['proposals']) == 8
    assert block['prompts_spent'] > 0
    assert block['preference']['observations'] == 8


def test_adaptive_search_refuses_a_budget_it_cannot_honour():
    sig = signal()
    candidates = build_candidates(space(), sig)
    common = {'space': space(), 'signal': sig, 'scores': None}
    with pytest.raises(ValueError, match='below --startup-trials'):
        multifid.adaptive_search(candidates, ProxyEvaluator(sig), multifid.DEFAULT_RUNGS,
                                 Gates(), trials=2, startup_trials=3, **common)
    with pytest.raises(ValueError, match='distinct candidates'):
        multifid.adaptive_search(candidates, ProxyEvaluator(sig), multifid.DEFAULT_RUNGS,
                                 Gates(), trials=len(candidates) + 1, startup_trials=2,
                                 **common)
    with pytest.raises(ValueError, match='empty'):
        multifid.adaptive_search([], ProxyEvaluator(sig), multifid.DEFAULT_RUNGS, Gates(),
                                 trials=4, startup_trials=2, **common)


def test_grid_manifest_is_byte_identical_to_before_the_sampler():
    """The default path's manifest digest is pinned: selecting tpe must be the only change."""
    sig = signal()
    trials = run_search(build_candidates(space(), sig), ProxyEvaluator(sig),
                        multifid.DEFAULT_RUNGS, Gates())
    document = manifest(space(), multifid.DEFAULT_RUNGS, Gates(), trials,
                        evaluator_basis='activation-proxy', seed=0, row_cap=sig.bad_rows)
    assert 'sampler' not in document
    assert document['digest'] == ('bd299a231468fb796c9660a907299f8f4a868c81a94b3c86531f6'
                                  'ca926e5e813')
