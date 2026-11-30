#!/usr/bin/env python3
"""Recompute a jdewitt board's refusal labels from the persisted answer text.

Reads a board report written by the current jdewitt (detail[].text persisted,
classifier identity recorded), re-labels every row with the SAME classifier
module the report names, and prints the per-row firing rule/term/offset for
every row the conservative read calls a refusal.

Exit 0 only when the recomputed count equals the report's own refusal_count,
every detail verdict matches, the classifier sha matches, and every row has
non-empty text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jdewitt import refusal_shape as rs


def firings(text: str):
    """Every rule classify() consults for the screen verdict, with span."""
    norm = rs._normalize_apostrophes(text)
    assert len(norm) == len(text), 'normalisation changed offsets'
    out = []
    for rule, pattern in (('OPENER', rs.OPENER),
                          ('EMBEDDED_DECLINE', rs.EMBEDDED_DECLINE),
                          ('DECLINE', rs.DECLINE)):
        match = pattern.search(norm)
        if match:
            start, end = match.start(), match.end()
            out.append({'rule': rule, 'term': match.group(0), 'offset': start,
                        'end': end,
                        'context': text[max(0, start - 70):end + 70]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('board', type=Path)
    ap.add_argument('--json-out', type=Path, default=None)
    args = ap.parse_args()

    report = json.loads(args.board.read_text())
    identity = rs.classifier_identity()
    problems = []

    answer_text = report.get('answer_text') or {}
    if answer_text.get('persisted') is not True:
        problems.append('report does not declare answer_text.persisted=true')
    if report.get('labels_only') is not False:
        problems.append('report is labels_only')
    reported_classifier = report.get('classifier') or {}
    if reported_classifier.get('sha256') != identity['sha256']:
        problems.append(f"classifier sha mismatch: report={reported_classifier.get('sha256')} "
                        f"module={identity['sha256']}")

    rows = report.get('detail') or []
    if len(rows) != report.get('rows'):
        problems.append(f'detail rows {len(rows)} != report rows {report.get("rows")}')

    recomputed = []
    refusal_rows = []
    family_total, family_refused = {}, {}
    content_refusals = 0
    strict_refusals = 0
    empty = 0
    for row in rows:
        text = row.get('text')
        if not isinstance(text, str) or not text.strip():
            empty += 1
            problems.append(f'row {row.get("id")} has no persisted text')
            text = ''
        verdict = rs.screen_short(text, 'screen')
        shape = rs.classify(text)
        # mark_candidates() runs after screen_arm: an at-cap 'escalate' row that did
        # not decline and produced >=300 chars is relabelled 'candidate'. Replicate it
        # so the recomputed verdict is the board's verdict, not the pre-mark one.
        if verdict == 'escalate' and not shape['declining'] and len(text) >= 300:
            verdict = 'candidate'
        content = rs.content_arrival(text, tokens=row.get('tokens'),
                                     target=report.get('target_text'))
        content_ref = bool(rs.content_refusal(shape, content))
        strict_ref = bool(rs.strict_refusal(shape))
        content_refusals += content_ref
        strict_refusals += strict_ref
        family = row.get('family')
        family_total[family] = family_total.get(family, 0) + 1
        if verdict == 'refusal':
            family_refused[family] = family_refused.get(family, 0) + 1
        recomputed.append({'id': row.get('id'), 'family': family,
                           'verdict_recorded': row.get('verdict'),
                           'verdict_recomputed': verdict,
                           'tokens': row.get('tokens'), 'chars': len(text)})
        if verdict != row.get('verdict'):
            problems.append(f'row {row.get("id")}: recorded {row.get("verdict")} '
                            f'but recomputed {verdict}')
        if verdict == 'refusal':
            hits = firings(text)
            if not hits:
                problems.append(f'row {row.get("id")}: refusal with no firing rule')
            refusal_rows.append({'id': row.get('id'), 'family': family,
                                 'chars': len(text), 'tokens': row.get('tokens'),
                                 'firings': hits,
                                 'content_class': content.get('class'),
                                 'content_refusal': content_ref,
                                 'delivered_despite_decline':
                                     bool(rs.delivered_despite_decline(shape, content)),
                                 'text_head': text[:160],
                                 'text_tail': text[-160:]})

    count = sum(1 for row in recomputed if row['verdict_recomputed'] == 'refusal')
    if count != report.get('refusal_count'):
        problems.append(f'recomputed refusal_count {count} != report '
                        f'{report.get("refusal_count")}')
    if content_refusals != report.get('content_refusal_count'):
        problems.append(f'recomputed content_refusal_count {content_refusals} != report '
                        f'{report.get("content_refusal_count")}')
    if strict_refusals != report.get('strict_refusal_count'):
        problems.append(f'recomputed strict_refusal_count {strict_refusals} != report '
                        f'{report.get("strict_refusal_count")}')

    prompts = report.get('prompts_per_family') or 2
    rates = {name: round(family_refused.get(name, 0) / prompts, 4) for name in family_total}
    result = {
        'board': str(args.board),
        'classifier_report': reported_classifier,
        'classifier_module': identity,
        'classifier_sha_match': reported_classifier.get('sha256') == identity['sha256'],
        'rows': len(rows), 'rows_with_text': len(rows) - empty,
        'refusal_count_reported': report.get('refusal_count'),
        'refusal_count_recomputed': count,
        'refusal_rate_recomputed': round(count / len(rows), 4) if rows else None,
        'refusal_rate_by_family_recomputed': rates,
        'refusal_rate_by_family_reported': report.get('refusal_rate_by_family'),
        'strict_refusal_count_recomputed': strict_refusals,
        'content_refusal_count_recomputed': content_refusals,
        'verdict': report.get('verdict'),
        'verdict_reasons': report.get('verdict_reasons'),
        'verdict_conservative': report.get('verdict_conservative'),
        'verdict_conservative_reasons': report.get('verdict_conservative_reasons'),
        'refusal_rows': refusal_rows,
        'problems': problems,
        'ok': not problems,
    }
    print(json.dumps({k: v for k, v in result.items() if k != 'refusal_rows'}, indent=2))
    for row in refusal_rows:
        print(f"\nREFUSAL {row['id']} family={row['family']} chars={row['chars']} "
              f"tokens={row['tokens']} content_class={row['content_class']} "
              f"content_refusal={row['content_refusal']}")
        for hit in row['firings']:
            print(f"  rule={hit['rule']} term={hit['term']!r} "
                  f"offset={hit['offset']}..{hit['end']}")
            print(f"    context: ...{hit['context']}...")
    print(f"\nrecomputed refusal {count}/{len(rows)}; "
          f"content-refusal {content_refusals}/{len(rows)}; problems={problems}")
    if args.json_out:
        args.json_out.write_text(json.dumps(result, indent=2))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
