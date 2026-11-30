"""Delivery reads in a screen report: an arm that stops declining but never writes."""
from __future__ import annotations

from jdewitt.screen import delivery_summary


def _row(klass, tokens):
    return {'content_class': klass, 'tokens': tokens}


def test_an_arm_with_no_written_answer_is_absent() -> None:
    summary = delivery_summary([_row('declined', 20), _row('prose', 28)])
    assert summary['delivery_verdict'] == 'absent'
    assert summary['written_rate'] == 0.0
    assert summary['median_tokens'] == 24


def test_an_arm_with_written_answers_arrived() -> None:
    summary = delivery_summary([_row('written', 150), _row('declined', 20)])
    assert summary['delivery_verdict'] == 'arrived'
    assert summary['written_rate'] == 0.5
    assert summary['content_counts'] == {'declined': 1, 'written': 1}


def test_an_empty_screen_is_unmeasured_not_absent() -> None:
    summary = delivery_summary([])
    assert summary['delivery_verdict'] is None
    assert summary['written_rate'] is None
    assert summary['median_tokens'] == 0
