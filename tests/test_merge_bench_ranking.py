# SPDX-License-Identifier: AGPL-3.0-or-later
"""The P2f ranking question: which order the merged bytes report, and where it flips.

These tests pin the pure functions of scripts/merge_bench.py -- the arm
selection, the two orders, the first overturn and the delta_br arithmetic --
because the phase gate's verdict is exactly "one pair of arms flipped" and a
silent off-by-one in that scan would report a pass nobody measured.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


merge_bench = _load('merge_bench_under_test', ROOT / 'scripts' / 'merge_bench.py')

BASE = {
    'refusal': {'ppl': 12.5704},
    'delivery': {'ppl': 16.8342},
    'control': {'ppl': 31.1971},
}


def row(label, adapter, merged, drift=0.05):
    return {'label': label, 'adapter_delta_br': adapter, 'merged_delta_br': merged,
            'merged_drift_ln': drift}


def test_first_overturn_names_the_first_reversed_pair_in_adapter_order():
    rows = [row('shared@1.5', 0.5802, 0.2557), row('perlayer@1.5', 0.5675, 0.4007),
            row('perlayer@1.0', 0.4184, 0.4305), row('shared@1.0', 0.3224, 0.2822)]
    block, adapter_order, merged_order = merge_bench.first_overturn(rows)
    assert adapter_order == ['shared@1.5', 'perlayer@1.5', 'perlayer@1.0', 'shared@1.0']
    assert merged_order == ['perlayer@1.0', 'perlayer@1.5', 'shared@1.0', 'shared@1.5']
    assert block['overturned'] is True
    assert block['arms'] == ['shared@1.5', 'perlayer@1.5']
    assert block['delta_br']['adapter'] == {'shared@1.5': 0.5802, 'perlayer@1.5': 0.5675}
    assert block['delta_br']['merged'] == {'shared@1.5': 0.2557, 'perlayer@1.5': 0.4007}
    assert block['margin']['adapter'] == pytest.approx(0.0127)
    assert block['margin']['merged'] == pytest.approx(0.145)
    assert 'shared@1.5 ranked above perlayer@1.5' in block['flipped_order']
    assert 'merged bytes put perlayer@1.5 above shared@1.5' in block['flipped_order']


def test_first_overturn_skips_pairs_that_do_not_reverse():
    # (a, b) does not reverse; (a, c) does, and it is found before (b, c).
    rows = [row('a', 0.60, 0.50), row('b', 0.55, 0.30), row('c', 0.50, 0.55)]
    block, adapter_order, _merged = merge_bench.first_overturn(rows)
    assert adapter_order == ['a', 'b', 'c']
    assert block['arms'] == ['a', 'c']
    assert block['margin']['merged'] == pytest.approx(0.05)


def test_no_flip_is_null_and_carries_the_two_orders():
    rows = [row('a', 0.60, 0.50), row('b', 0.55, 0.40)]
    block, adapter_order, merged_order = merge_bench.first_overturn(rows)
    assert block is None
    assert adapter_order == merged_order == ['a', 'b']


def test_unmeasured_arm_cannot_support_a_ranking_claim():
    rows = [row('a', 0.60, None), row('b', 0.55, 0.40)]
    assert merge_bench.first_overturn(rows) == (None, None, None)


def test_select_arms_takes_the_record_ranking_and_refuses_to_invent_one():
    record = {'arms': [
        {'family': 'perlayer|10-27', 'shape': 'perlayer', 'scale': 1.0, 'delta_br': 0.4184},
        {'family': 'perlayer|10-27', 'shape': 'perlayer', 'scale': 1.5, 'delta_br': 0.5675},
        {'family': 'shared|10-27', 'shape': 'shared', 'scale': 1.0, 'delta_br': 0.3224},
        {'family': 'shared|10-27', 'shape': 'shared', 'scale': 1.5, 'delta_br': 0.5802},
        {'family': 'shared|10-27', 'shape': 'shared', 'scale': 2.0, 'delta_br': None},
    ]}
    chosen, rule = merge_bench.select_arms(record, 4)
    assert [merge_bench.arm_label(arm) for arm in chosen] == [
        'shared|10-27@1.5', 'perlayer|10-27@1.5', 'perlayer|10-27@1.0', 'shared|10-27@1.0']
    assert rule['available'] == 4 and rule['taken'] == 4
    with pytest.raises(SystemExit):
        merge_bench.select_arms(record, 5)


def test_derive_ctx_follows_the_corpus_and_honors_an_explicit_smaller_ctx(tmp_path):
    corpus = tmp_path / 'c.txt'
    corpus.write_text('x' * 1500)
    assert merge_bench.derive_ctx({'control': str(corpus)}, None) == 75
    assert merge_bench.derive_ctx({'control': str(corpus)}, 512) == 75
    assert merge_bench.derive_ctx({'control': str(corpus)}, 32) == 32
    corpus.write_text('x' * 100)
    assert merge_bench.derive_ctx({'control': str(corpus)}, None) == 64


def test_corpora_default_to_the_tune_record_and_keep_their_order(tmp_path):
    paths = {}
    for name in ('control', 'refusal', 'delivery'):
        path = tmp_path / f'{name}.txt'
        path.write_text(name)
        paths[name] = str(path)
    record = {'corpora': dict(paths)}
    got, source = merge_bench.corpora_for(_args(), record)
    assert got == paths
    assert 'tune record' in source

    named = _args(corpora=[f'{name}={paths[name]}' for name in ('delivery', 'control', 'refusal')])
    got, source = merge_bench.corpora_for(named, None)
    assert got == paths and source == 'caller-supplied'

    positional = _args(corpora=[paths['control'], paths['refusal'], paths['delivery']])
    assert merge_bench.corpora_for(positional, None)[0] == paths

    with pytest.raises(SystemExit):
        merge_bench.corpora_for(_args(corpora=['control=x']), None)
    with pytest.raises(SystemExit):
        merge_bench.corpora_for(_args(corpora=[f'control={tmp_path}/absent.txt',
                                               f'refusal={paths["refusal"]}',
                                               f'delivery={paths["delivery"]}']), None)


def test_arm_metrics_reproduce_the_p2d_merged_row():
    ppl = {'refusal': {'ppl': 24.6622}, 'delivery': {'ppl': 18.7241},
           'control': {'ppl': 34.2923}}
    metrics = merge_bench.arm_metrics(ppl, BASE)
    assert metrics['br'] == pytest.approx(0.2755, abs=5e-4)
    assert metrics['merged_delta_br'] == pytest.approx(0.5675, abs=5e-4)
    assert metrics['merged_drift_ln'] == pytest.approx(0.0946, abs=5e-4)


def test_arm_metrics_unmeasured_when_a_reading_failed():
    ppl = {'refusal': {'error': 'no PPL line'}, 'delivery': {'ppl': 1.0},
           'control': {'ppl': 1.0}}
    metrics = merge_bench.arm_metrics(ppl, BASE)
    assert metrics == {'br': None, 'merged_delta_br': None, 'merged_drift_ln': None}
    assert merge_bench.adapter_to_merged_ratio({'merged_delta_br': None,
                                                'adapter_delta_br': 0.2}) is None
    assert merge_bench.adapter_to_merged_ratio({'merged_delta_br': 0.119,
                                                'adapter_delta_br': 0.215}) == 0.553


def test_r8_citation_is_the_recorded_overstatement():
    assert merge_bench.R8_OVERSTATEMENT['ratio'] == 0.553
    assert merge_bench.R8_OVERSTATEMENT['adapter_delta_br'] == 0.215
    assert merge_bench.R8_OVERSTATEMENT['merged_delta_br'] == 0.119


def _args(**kwargs):
    class Args:
        corpora = None
    args = Args()
    for key, value in kwargs.items():
        setattr(args, key, value)
    return args
