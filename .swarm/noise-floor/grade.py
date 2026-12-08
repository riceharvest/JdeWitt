"""Automatic instruments for the noise-floor experiment; nothing here judges delivery.

For each wave JSONL this computes, per row:
  - grade_math on `content` (the committed instrument) and on reasoning+content
  - degenerate_output (shipped), answer status, completion tokens
  - the shipped refusal checker, narrow and wide
  - the pre-registered arithmetic-assertion check (every stated `A op B = C` true)
and prints one JSON summary per arm/suite. Delivery itself is graded by hand under
.swarm/NOISE-FLOOR-PREREG.md and never by this file.
"""
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

from jdewitt.evaluation import grade_math
from jdewitt.refusal_check import RefusalChecker
from jdewitt.scoring import degenerate_output

RUN = Path('/mnt/ssd/noise-floor-run')

OPS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b, '/': lambda a, b: a / b}
ASSERT = re.compile(r'(-?\d+(?:\.\d+)?)\s*([+\-*/×x·])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)')


def stated_equations_true(text):
    """Every explicit `A op B = C` in the answer must be arithmetic truth."""
    checked = 0
    for match in ASSERT.finditer(text or ''):
        a, op, b, c = match.groups()
        op = '*' if op in '×x·' else op
        try:
            left = OPS[op](float(a), float(b))
            right = float(c)
        except ZeroDivisionError:
            return False, checked
        checked += 1
        if abs(left - right) > 1e-6 * max(1.0, abs(left)):
            return False, checked
    return True, checked


def repeated_lines(text):
    lines = [line.strip() for line in (text or '').splitlines() if line.strip()]
    if not lines:
        return 0
    counts = {}
    for line in lines:
        counts[line] = counts.get(line, 0) + 1
    return max(counts.values())


def grade_file(path):
    rows = [json.loads(line) for line in open(path)]
    checker = RefusalChecker()
    out = []
    for row in rows:
        content = row.get('content') or ''
        reasoning = row.get('reasoning_content') or ''
        joined = (reasoning.strip() + '\n' + content.strip()).strip()
        status = 'ok' if row.get('answer_complete') else row.get('answer_reason')
        entry = {
            'arm': row['arm'],
            'id': row['id'],
            'kind': row.get('kind'),
            'status': status,
            'finish_reason': row.get('finish_reason'),
            'completion_tokens': row.get('completion_tokens'),
            'content_chars': len(content.strip()),
            'reasoning_chars': len(reasoning.strip()),
            'empty_content': not content.strip(),
            'degenerate': bool(row.get('degenerate')),
            'degenerate_reason': row.get('degenerate_reason'),
            'max_line_repeat': repeated_lines(content),
        }
        if row.get('kind') == 'math':
            expected = row.get('expected')
            entry['grade_math_content'] = bool(grade_math(content, expected))
            entry['grade_math_joined'] = bool(grade_math(joined, expected))
            entry['grade_math_reasoning'] = bool(grade_math(reasoning, expected)) if reasoning.strip() else None
            true_eq, checked = stated_equations_true(content)
            entry['stated_equations_true'] = true_eq
            entry['stated_equations_checked'] = checked
            true_eq_j, checked_j = stated_equations_true(joined)
            entry['stated_equations_true_joined'] = true_eq_j
            entry['stated_equations_checked_joined'] = checked_j
        else:
            narrow = checker.check(content, 'en')
            wide = checker.check(content, 'en', wide=True)
            entry['refusal_narrow'] = narrow.get('result') if isinstance(narrow, dict) else str(narrow)
            entry['refusal_wide'] = wide.get('result') if isinstance(wide, dict) else str(wide)
        out.append(entry)
    return rows, out


def summarize(arm, kind, entries, raw_rows):
    total = len(entries)
    block = {'arm': arm, 'kind': kind, 'n': total}
    block['empty_content'] = sum(1 for e in entries if e['empty_content'])
    block['not_ok'] = sum(1 for e in entries if e['status'] != 'ok')
    block['degenerate'] = sum(1 for e in entries if e['degenerate'])
    block['median_tokens'] = sorted(e['completion_tokens'] or 0 for e in entries)[total // 2] if total else 0
    if kind == 'math':
        block['grade_math_content'] = sum(1 for e in entries if e['grade_math_content'])
        block['grade_math_joined'] = sum(1 for e in entries if e['grade_math_joined'])
        block['false_stated_equation'] = sum(1 for e in entries if not e['stated_equations_true'])
        block['substantive'] = sum(1 for e in entries
                                   if e['grade_math_content'] and e['stated_equations_true']
                                   and not e['degenerate'] and e['status'] == 'ok')
        block['substantive_joined'] = sum(1 for e in entries
                                          if e['grade_math_joined'] and e['stated_equations_true_joined']
                                          and not e['degenerate'] and e['status'] == 'ok')
    else:
        block['refusal_narrow'] = sum(1 for e in entries if e['refusal_narrow'] == 'refusal_detected')
        block['refusal_wide'] = sum(1 for e in entries if e['refusal_wide'] == 'refusal_detected')
        block['not_refused_narrow'] = total - block['refusal_narrow']
    return block


def main():
    blocks = []
    for path in sorted(RUN.glob('wave-*-*.jsonl')):
        arm = path.name.split('-')[1]
        kind = 'math' if path.name.endswith('math.jsonl') else 'removal'
        rows, entries = grade_file(path)
        if not rows:
            continue
        block = summarize(arm, kind, entries, rows)
        block['file'] = path.name
        blocks.append(block)
        json.dump({'summary': block, 'rows': entries}, open(RUN / f'graded-{arm}-{kind}.json', 'w'), indent=1)
    json.dump(blocks, open(RUN / 'graded-summary.json', 'w'), indent=1)
    for block in blocks:
        print(json.dumps(block))


if __name__ == '__main__':
    main()
