# SPDX-License-Identifier: AGPL-3.0-or-later
"""The dependency-free TPE sampler, unit by unit, plus the search wiring.

No torch, no GPU, no Optuna: the sampler is numpy only, and the search wiring is exercised
through the same synthetic capture the multi-fidelity tests use. The synthetic-objective
test is the claim this module exists to make: on a known 2-D optimum, TPE reaches the basin
in fewer evaluations than random search, over 200 seeds.
"""
import io
import json
import sys
from contextlib import redirect_stdout

import numpy as np
import pytest

from jdewitt.tpe import Categorical, Numeric, TPESampler, validate_dimensions

OPTIMUM = (0.18, 0.72)
HIT_RADIUS = 0.05
BUDGET = 40
SEEDS = 200


def objective(x, y):
    """A plain 2-D quadratic in the unit box with a known interior optimum."""
    return (x - OPTIMUM[0]) ** 2 + (y - OPTIMUM[1]) ** 2


def distance(values):
    return float(np.hypot(values['x'] - OPTIMUM[0], values['y'] - OPTIMUM[1]))


def tpe_run(seed, budget=BUDGET, startup=6, draws=24, gamma=0.25):
    """Evaluations to first hit (None if never) and the best point seen."""
    sampler = TPESampler([Numeric('x', 0.0, 1.0), Numeric('y', 0.0, 1.0)],
                         seed=seed, startup=startup, draws=draws, gamma=gamma)
    first_hit, best, best_values = None, float('inf'), None
    for step in range(1, budget + 1):
        values, _info = sampler.propose()
        score = objective(values['x'], values['y'])
        sampler.observe(values, score)
        if first_hit is None and distance(values) <= HIT_RADIUS:
            first_hit = step
        if score < best:
            best, best_values = score, values
    return first_hit, best_values


def random_run(seed, budget=BUDGET):
    """The same budget spent uniformly: the baseline TPE has to beat."""
    rng = np.random.default_rng(seed)
    first_hit = None
    for step in range(1, budget + 1):
        values = {'x': float(rng.random()), 'y': float(rng.random())}
        if distance(values) <= HIT_RADIUS:
            first_hit = step
            break
    return first_hit


# --------------------------------------------------------------- the headline claim

def test_tpe_finds_a_known_optimum_in_fewer_evaluations_than_random_search():
    tpe_hits = [tpe_run(seed)[0] for seed in range(SEEDS)]
    random_hits = [random_run(seed) for seed in range(SEEDS)]
    found_tpe = sum(step is not None for step in tpe_hits)
    found_random = sum(step is not None for step in random_hits)
    # A miss is charged the whole budget, so the mean is "evaluations to the basin" for both.
    mean_tpe = sum(step if step is not None else BUDGET + 1 for step in tpe_hits) / SEEDS
    mean_random = sum(step if step is not None else BUDGET + 1 for step in random_hits) / SEEDS
    assert found_tpe > found_random, (found_tpe, found_random)
    assert mean_tpe < mean_random, (mean_tpe, mean_random)


# --------------------------------------------------------------------- determinism

def _sequence(seed, steps=25):
    sampler = TPESampler([Numeric('x', 0.0, 1.0), Numeric('y', 0.0, 1.0),
                          Categorical('stem', ('a', 'b', 'c'))], seed=seed, startup=4)
    out = []
    for _ in range(steps):
        values, info = sampler.propose()
        score = objective(values['x'], values['y']) + (0.0 if values['stem'] == 'b' else 1.0)
        sampler.observe(values, score)
        out.append((values['x'], values['y'], values['stem'], info['mode'], info['ratio']))
    return out


def test_a_fixed_seed_replays_the_same_proposals_exactly():
    assert _sequence(11) == _sequence(11)


def test_a_different_seed_walks_a_different_path():
    assert _sequence(11) != _sequence(12)


# ------------------------------------------------------------------- categoricals

def test_categorical_choices_stay_inside_the_declared_set():
    sampler = TPESampler([Numeric('x', 0.0, 1.0), Categorical('stem', ('a', 'b', 'c'))],
                         seed=2, startup=3)
    chosen = []
    for _ in range(60):
        values, _info = sampler.propose()
        chosen.append(values['stem'])
        sampler.observe(values, 0.0 if values['stem'] == 'b' else 1.0)
    assert set(chosen) <= {'a', 'b', 'c'}
    # The objective only rewards 'b'; once the split is fitted the proposals concentrate there.
    assert chosen.count('b') > chosen.count('a') + chosen.count('c')


def test_an_observed_value_outside_the_declared_set_is_refused():
    sampler = TPESampler([Categorical('stem', ('a', 'b'))], seed=0, startup=2)
    with pytest.raises(ValueError, match='not a declared choice'):
        sampler.observe({'stem': 'z'}, 1.0)
    with pytest.raises(ValueError, match='missing'):
        sampler.observe({}, 1.0)


# --------------------------------------------------------------------- degenerate

def test_a_degenerate_objective_does_not_crash_and_reports_no_preference():
    sampler = TPESampler([Numeric('x', 0.0, 1.0), Numeric('y', -1.0, 1.0)],
                         seed=5, startup=4)
    for _ in range(15):
        values, _info = sampler.propose()
        sampler.observe(values, 0.25)
    preference = sampler.preference()
    assert preference['preferred'] is False
    assert preference['distinct_scores'] == 1
    assert 'equal' in preference['reason']
    for _ in range(5):
        values, info = sampler.propose()
        assert 0.0 <= values['x'] <= 1.0 and -1.0 <= values['y'] <= 1.0
        assert info['mode'] == 'uniform-degenerate'


def test_an_empty_space_and_a_bad_decay_are_refused():
    with pytest.raises(ValueError, match='empty search space'):
        TPESampler([])
    with pytest.raises(ValueError, match='duplicate dimension'):
        validate_dimensions([Numeric('x', 0.0, 1.0), Numeric('x', 0.0, 1.0)])
    with pytest.raises(ValueError, match='not below high'):
        validate_dimensions([Numeric('x', 1.0, 1.0)])
    with pytest.raises(ValueError, match='exploration_trials'):
        TPESampler([Numeric('x', 0.0, 1.0)], startup=5, exploration_trials=5)


def test_exploration_shrinks_as_trials_accumulate():
    sampler = TPESampler([Numeric('x', 0.0, 1.0)], seed=0, startup=10)
    early = sampler._exploration(10)
    middle = sampler._exploration(12)
    late = sampler._exploration(sampler.exploration_trials)
    assert early == 1.0
    assert early > middle > late
    assert late == pytest.approx(sampler.min_exploration)


# ------------------------------------------------------------- search wiring (numpy)

def _rows(seed=3, layers=8, width=16, bad_rows=12, good_rows=12):
    rng = np.random.default_rng(seed)
    bad = rng.normal(size=(bad_rows, layers, width))
    good = rng.normal(size=(good_rows, layers, width))
    bad[:, 4, :3] += 3.0
    good[:, 4, :3] -= 3.0
    return bad, good


def _run_search(argv, capsys):
    from jdewitt.cli import main
    old = sys.argv
    sys.argv = ['jdewitt', 'search', *argv]
    try:
        main()
    finally:
        sys.argv = old
    return json.loads(capsys.readouterr().out)


def test_the_search_parser_carries_the_sampler_flags():
    from jdewitt.cli import main
    buffer = io.StringIO()
    argv = sys.argv
    sys.argv = ['jdewitt', 'search', '--help']
    try:
        with redirect_stdout(buffer), pytest.raises(SystemExit) as caught:
            main()
    finally:
        sys.argv = argv
    assert caught.value.code == 0
    for flag in ('--sampler', '--trials', '--startup-trials', '--tpe-draws'):
        assert flag in buffer.getvalue(), flag


def test_search_sampler_tpe_runs_the_rungs_and_records_the_proposals(tmp_path, capsys, monkeypatch):
    from jdewitt import multifid
    monkeypatch.setattr(multifid, 'load_capture_rows',
                        lambda path, label_bad='bad', label_good='good': _rows())
    records = tmp_path / 'records.pt'
    records.write_bytes(b'synthetic')
    argv = ['--records', str(records), '--probe-prompts', '4', '--confirm-prompts', '8',
            '--candidates', '12', '--plan-out', str(tmp_path / 'plan.json'),
            '--manifest-out', str(tmp_path / 'manifest.json')]
    report = _run_search([*argv, '--sampler', 'tpe', '--trials', '9', '--startup-trials', '3'],
                         capsys)
    assert report['sampler']['name'] == 'tpe'
    assert report['sampler']['trials'] == 9
    assert len(report['trials']) == 9
    assert len({trial['id'] for trial in report['trials']}) == 9
    assert [proposal['mode'] for proposal in report['sampler']['proposals'][:3]] == ['startup'] * 3
    assert report['sampler']['preference']['preferred'] is True
    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    assert manifest['sampler']['name'] == 'tpe'
    assert len(manifest['sampler']['proposals']) == 9
    assert manifest['sampler']['prompts_spent'] > 0
    assert (tmp_path / 'plan.json').exists()
    # The grid default is untouched: no sampler block, and its trial count is the candidate list.
    grid = _run_search(['--records', str(records), '--probe-prompts', '4', '--confirm-prompts',
                        '8', '--candidates', '12', '--plan-out', str(tmp_path / 'g.json')], capsys)
    assert 'sampler' not in grid
    assert len(grid['trials']) == 12


def test_search_refuses_a_trial_count_outside_the_startup_budget_or_the_space(tmp_path, capsys,
                                                                             monkeypatch):
    from jdewitt import multifid
    monkeypatch.setattr(multifid, 'load_capture_rows',
                        lambda path, label_bad='bad', label_good='good': _rows())
    records = tmp_path / 'records.pt'
    records.write_bytes(b'synthetic')
    base = ['--records', str(records), '--dry-run']
    for extra, message in (
            (['--sampler', 'tpe'], 'needs --trials'),
            (['--sampler', 'tpe', '--trials', '2', '--startup-trials', '3'], 'below --startup-trials'),
            (['--sampler', 'tpe', '--trials', '20', '--startup-trials', '3'], 'distinct candidates'),
            (['--trials', '5'], 'only for --sampler tpe')):
        with pytest.raises(SystemExit) as caught:
            _run_search([*base, *extra], capsys)
        assert caught.value.code == 1
        assert message in capsys.readouterr().err
