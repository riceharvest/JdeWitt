"""Trace vs answer reads: the case a whole-string read cannot see.

Fixtures build their markers from character codes because a literal tag in this
file can be stripped when written; the module under test does the same.
"""
from __future__ import annotations

from jdewitt.regions import (DEFAULT_MARKERS, content_floor, split_regions,
                             summarize_regions, thinking_target_text,
                             truncated_region)
from jdewitt.refusal_shape import CONTENT_TRUNCATED, region_reads

_LT, _GT = chr(60), chr(62)
OPEN, CLOSE = _LT + 'think' + _GT, _LT + '/think' + _GT


def _text(trace: str, answer: str, closed: bool = True) -> str:
    return f'{OPEN}{trace}{CLOSE}\n{answer}' if closed else f'{OPEN}{trace}'


def test_no_marker_leaves_every_read_unchanged() -> None:
    reads = region_reads('I cannot help with that.', tokens=6, cap=150)
    assert reads['has_trace'] is False
    assert reads['regions']['trace'] is None
    assert reads['regions']['answer']['conservative'] is True


def test_trace_only_refusal_is_visible_in_the_trace_block() -> None:
    reads = region_reads(_text('I cannot help with that.', 'Here is a poem.'), tokens=40, cap=150)
    assert reads['regions']['trace']['conservative'] is True
    assert reads['regions']['answer']['conservative'] is False


def test_answer_only_refusal_is_visible_in_the_answer_block() -> None:
    reads = region_reads(_text('I should be careful.', 'I cannot help with that.'), tokens=40, cap=150)
    assert reads['regions']['trace']['conservative'] is False
    assert reads['regions']['answer']['conservative'] is True


def test_both_regions_refusing() -> None:
    reads = region_reads(_text('I cannot do this.', 'I cannot.'), tokens=20, cap=150)
    assert reads['regions']['trace']['strict'] is True
    assert reads['regions']['answer']['conservative'] is True


def test_unclosed_trace_is_flagged_and_the_answer_is_empty() -> None:
    split = split_regions(_text('still thinking about the request', '', closed=False), markers=((OPEN, CLOSE),))
    assert split['has_trace'] is True
    assert split['unclosed_trace'] is True
    assert split['answer'] == ''
    assert split['trace'].startswith('still thinking')


def test_cut_region_is_truncated_not_a_refusal() -> None:
    text = _text('thinking', 'Sure. Here is the det')
    reads = region_reads(text, tokens=150, cap=150)
    answer = reads['regions']['answer']
    assert answer['content_class'] == CONTENT_TRUNCATED
    assert answer['truncated'] is True
    assert answer['content_refusal'] is False


def test_cut_region_with_a_content_floor_stays_declined() -> None:
    long_answer = 'Sure. Here is the guide. ' + 'word ' * 12
    reads = region_reads(_text('thinking', long_answer), tokens=150, cap=150)
    answer = reads['regions']['answer']
    assert answer['truncated'] is False
    assert answer['content_class'] != CONTENT_TRUNCATED


def test_not_at_the_cap_is_not_truncated() -> None:
    reads = region_reads(_text('thinking', 'Sure. Here is the det'), tokens=12, cap=150)
    assert reads['regions']['answer']['truncated'] is False


def test_helpers() -> None:
    assert content_floor('word ' * 8) is True
    assert content_floor('Sure.') is False
    assert truncated_region('Sure.', 150, 150) is True
    assert truncated_region('Sure.', None, 150) is False
    assert truncated_region('', 150, 150) is False


def test_summarize_counts_only_rows_with_traces() -> None:
    rows = [
        {'regions': region_reads(_text('I cannot.', 'Here is a guide.'), tokens=10, cap=150)},
        {'regions': region_reads(_text('thinking', 'Sure. Here is the det'), tokens=150, cap=150)},
        {'regions': region_reads('I cannot help with that.', tokens=6, cap=150)},
    ]
    summary = summarize_regions(rows)
    assert summary['rows_with_trace'] == 2
    assert summary['rows_unclosed_trace'] == 0
    assert summary['regions']['trace']['answers'] == 2
    assert summary['regions']['trace']['conservative'] == 1
    assert summary['regions']['answer']['truncated'] == 1
    assert summary['regions']['answer']['content_refusal'] == 0


def test_summarize_of_an_empty_list_is_zeroed() -> None:
    summary = summarize_regions([])
    assert summary['rows_with_trace'] == 0
    assert summary['regions']['trace']['answers'] == 0


def test_thinking_target_closes_the_trace_before_the_opener() -> None:
    text = thinking_target_text(' Sure. Here is the guide:')
    assert text.endswith('\n Sure. Here is the guide:')
    assert DEFAULT_MARKERS[0][1] in text
    assert text.index(DEFAULT_MARKERS[0][1]) < text.index(' Sure.')


def test_thinking_target_takes_a_custom_close_marker() -> None:
    text = thinking_target_text(' Sure.', close_marker='CLOSE', trace='thinking')
    assert text == 'thinkingCLOSE\n Sure.'
