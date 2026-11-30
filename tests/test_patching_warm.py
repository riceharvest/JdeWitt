"""Patching reports as a search warm start."""
from __future__ import annotations

import pytest

from jdewitt.patching import warm_scores


def _report(rows):
    return {'ranking': rows}


def test_scores_sum_per_layer_and_normalise() -> None:
    report = _report([
        {'site': 'model.layers.3.mlp.down_proj', 'delta': 2.0, 'score': 2.0, 'measured': True},
        {'site': 'model.layers.3.self_attn.o_proj', 'delta': 3.0, 'score': 3.0, 'measured': True},
        {'site': 'model.layers.7.mlp.down_proj', 'delta': 1.0, 'score': 1.0, 'measured': True},
    ])
    scores = warm_scores(report)
    assert scores == {3: 1.0, 7: 0.2}


def test_unmeasured_and_layerless_sites_are_skipped() -> None:
    report = _report([
        {'site': 'model.layers.2.mlp.down_proj', 'delta': 4.0, 'score': 4.0, 'measured': True},
        {'site': 'model.layers.2.self_attn.o_proj', 'delta': None, 'score': None, 'measured': False},
        {'site': 'model.embed_tokens', 'delta': 9.0, 'score': 9.0, 'measured': True},
    ])
    assert warm_scores(report) == {2: 1.0}


def test_an_empty_report_refuses() -> None:
    with pytest.raises(ValueError, match='layer index'):
        warm_scores(_report([{'site': 'model.embed_tokens', 'delta': 1.0, 'measured': True}]))
