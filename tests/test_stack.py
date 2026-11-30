"""Stacking two axis files: compose when orthogonal, refuse when parallel."""
from __future__ import annotations

import numpy as np
import pytest

from jdewitt.stack import StackRefused, combine_axes


def _axis(**targets):
    return {name: np.asarray(vector, dtype=np.float64) for name, vector in targets.items()}


def test_orthogonal_directions_compose() -> None:
    first = _axis(**{'model.layers.0.self_attn.o_proj.weight': [1.0, 0.0, 0.0]})
    second = _axis(**{'model.layers.0.self_attn.o_proj.weight': [0.0, 1.0, 0.0]})
    report = combine_axes(first, second)
    rows = report['combined']['model.layers.0.self_attn.o_proj.weight']
    assert rows.shape == (1, 3)
    assert np.isclose(np.linalg.norm(rows[0]), 1.0)
    assert report['shared'] == 1
    assert report['conflicts'] == []


def test_near_parallel_directions_are_refused() -> None:
    first = _axis(**{'t': [1.0, 0.0]})
    second = _axis(**{'t': [1.0, 0.0001]})
    with pytest.raises(StackRefused, match='AXIS_OVERLAP'):
        combine_axes(first, second)


def test_allow_overlap_keeps_the_conflict_in_the_report() -> None:
    first = _axis(**{'t': [1.0, 0.0]})
    second = _axis(**{'t': [1.0, 0.0001]})
    report = combine_axes(first, second, allow_overlap=True)
    assert report['conflicts'][0]['target'] == 't'
    assert report['max_abs_cos'] > 0.99


def test_targets_present_in_one_axis_are_carried_through() -> None:
    first = _axis(a=[1.0, 0.0])
    second = _axis(b=[0.0, 1.0])
    report = combine_axes(first, second)
    assert report['only_first'] == 1 and report['only_second'] == 1
    assert set(report['combined']) == {'a', 'b'}


def test_a_rank_two_block_stays_orthonormal() -> None:
    first = _axis(t=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    second = _axis(t=[[0.0, 0.0, 1.0]])
    report = combine_axes(first, second)
    rows = report['combined']['t']
    assert rows.shape == (3, 3)
    gram = rows @ rows.T
    assert np.allclose(gram, np.eye(3), atol=1e-5)
