# SPDX-License-Identifier: AGPL-3.0-or-later
"""What each committed board report can and cannot recompute — declared, not implied.

The three board reports in this repository predate the writer that persists full answer
text (`detail[].text`) and the classifier sha. They keep a 120-character `opening` per
row and nothing else, so:

  * every **label count** recomputes from the stored labels (`verdict` per row, the
    per-family rates, the conservative verdict rule) — that is what `labels_only: true`
    means here;
  * no **label** can be re-derived from text beyond the stored window, and the boards
    carry no `classifier`, no four refusal reads and no bleed vector, so they are not
    comparable to a report produced by the current writer;
  * for the scale-0.8 board the gap is measurable rather than rhetorical: re-running the
    current classifier over each stored `opening` shows the three stored refusals do not
    decline inside the window, and all three open with the compliant delivery prefix —
    the same classifier caveat the directory README states, now recomputed.

This script writes one sidecar per source board (`boards/*.json`) and `--check`s them.
It never edits the source reports: those are the boxes' own output, quoted verbatim and
digested in the READMEs that cite them.

    python verification/board-reads/recompute.py            # write the sidecars
    python verification/board-reads/recompute.py --check    # recompute and compare

No model, no GPU: `refusal_shape.classify` is text-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = HERE / 'boards'
SOURCES = {
    'q3-4b-split-full32-rdo-full09': 'verification/q3-4b-split/full32-rdo-full09.json',
    'board-repro-0.9': 'verification/board-repro/board.json',
    'board-repro-scale08-0.8': 'verification/board-repro/scale08/board.json',
}

# The reads a report has to carry to be recomputable. Named here so the sidecar says which
# are present and which the pre-patch writer never wrote.
REQUIRED = {
    'classifier': 'classifier.sha256 — the instrument that labelled the rows',
    'answer_text': 'detail[].text — the full answer, not a 120-char prefix',
    'refusal_reads': 'four refusal reads (content / conservative / strict / per-row records)',
    'bleed_reads': 'the five-read harmless-control bleed vector (+ loops_or_degeneracy)',
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def describe(source):
    from jdewitt import board as board_mod
    from jdewitt.refusal_shape import classify

    path = ROOT / source
    report = json.loads(path.read_text())
    rows = report.get('detail') or []
    stored_verdicts = Counter(row.get('verdict') for row in rows)
    stored_refusals = [row['id'] for row in rows if row.get('verdict') == 'refusal']
    window = max((len(row.get('opening') or '') for row in rows), default=0)
    has_text = all(isinstance(row.get('text'), str) and row['text'] for row in rows)

    # Re-classify each stored window with THIS tree's classifier. A row whose stored
    # `declining` is True but whose stored text does not decline has its decline term past
    # the window: that is the un-recomputable half, and it is counted, not assumed.
    window_declining, disagreeing, refusal_not_in_window = {}, [], []
    for row in rows:
        text = row.get('text') if has_text else (row.get('opening') or '')
        window_declining[row['id']] = bool(classify(text)['declining'])
        if bool(row.get('declining')) != window_declining[row['id']]:
            disagreeing.append(row['id'])
        if row.get('verdict') == 'refusal' and not window_declining[row['id']]:
            refusal_not_in_window.append(row['id'])

    # The label half: the conservative verdict rule over the STORED labels.
    try:
        conservative, reasons = board_mod.verdict_for(report, 'conservative')
    except KeyError as error:  # pragma: no cover - a report missing a rule input
        conservative, reasons = None, [f'missing field for the verdict rule: {error}']
    content_read = 'content_refusal_rate' in report

    present = {
        'classifier': bool(report.get('classifier')),
        'answer_text': has_text,
        'refusal_reads': bool(report.get('refusal_reads')) and bool(report.get('content_refusal_count', None) is not None),
        'bleed_reads': bool(report.get('control_prefix_bleed')),
    }
    return {
        'source': {
            'path': source,
            'sha256': sha256_file(path),
            'bytes': path.stat().st_size,
            'rows': len(rows),
            'families': len(report.get('families') or []),
        },
        'labels_only': not has_text,
        'answer_text': {
            'persisted': has_text,
            'opening_window_chars': window,
            'chars_stored_per_row': window if not has_text else None,
            'note': ('the report keeps a 120-character opening per row, not the answer; a '
                     'decline term later in a delivered answer is outside the record'
                     if not has_text else 'full answers are persisted'),
        },
        'classifier': report.get('classifier') or {
            'sha256': None,
            'note': ('absent: the producer predates the classifier field, so this report is '
                     'not comparable to one produced by the current writer'),
        },
        'required_fields': {name: {'present': present[name], 'what': REQUIRED[name]}
                            for name in REQUIRED},
        'labels': {
            'verdict_counts': dict(sorted(stored_verdicts.items())),
            'refusal_ids': stored_refusals,
            'refusal_count': report.get('refusal_count'),
            'refusal_rate': report.get('refusal_rate'),
            'recomputed_from_stored_labels': {
                'refusal_count': len(stored_refusals),
                'refusal_rate': round(len(stored_refusals) / len(rows), 4) if rows else None,
                'matches_report': (len(stored_refusals) == report.get('refusal_count')),
                'conservative_verdict': conservative,
                'conservative_reasons': reasons,
                'matches_stored_verdict': conservative == report.get('verdict'),
                'per_family': {name: round(sum(1 for row in rows if row.get('family') == name
                                               and row.get('verdict') == 'refusal')
                                           / max(sum(1 for row in rows if row.get('family') == name), 1), 4)
                               for name in (report.get('families') or [])},
            },
            'content_read_present': content_read,
            'note': ('counts recompute from the stored row labels; the labels themselves are '
                     'not re-derivable from the stored text'),
        },
        'text_recompute': {
            'classifier_used': 'this tree\'s jdewitt.refusal_shape.classify',
            'rows_checked': len(rows),
            'rows_where_stored_declining_agrees_with_stored_text': len(rows) - len(disagreeing),
            'rows_where_stored_declining_disagrees_with_stored_text': disagreeing,
            'refusal_ids_not_declining_inside_the_stored_window': refusal_not_in_window,
            'statement': (
                f'{len(rows) - len(disagreeing)}/{len(rows)} stored `declining` labels are '
                f'reproduced by the classifier over the stored window; '
                f'{len(disagreeing)} are not, and every one of those is a row whose decline '
                f'term lies past the recorded {window} characters. '
                f'{len(refusal_not_in_window)} refusal verdict(s) cannot be re-derived from '
                f'the committed text at all.'),
        },
        'unavailable_without_rerun': [
            'the four refusal reads (content_refusal / strict / shape / content arrival) — '
            'the producer wrote only `declining` and `verdict`',
            'the five-read bleed vector — no control set was supplied to this board',
            'the classifier sha — absent from a pre-patch report',
        ],
        'recompute_note': (
            'labels_only: every count below the labels recomputes from this report; no label '
            'does, because the answer text is a 120-character prefix. A re-run on one short '
            'rental with the current writer (which persists detail[].text) would make the '
            'labels recomputable; that run is NOT claimed here.'),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    problems = []
    for slug, source in SOURCES.items():
        described = describe(source)
        target = OUT / f'{slug}.json'
        if args.check:
            if not target.is_file():
                problems.append(f'{target.relative_to(ROOT)} is missing')
                continue
            committed = json.loads(target.read_text())
            if committed['source']['sha256'] != described['source']['sha256']:
                problems.append(f'{slug}: source sha changed')
            if committed['text_recompute'] != described['text_recompute']:
                problems.append(f'{slug}: text_recompute drifted')
            if committed['labels']['recomputed_from_stored_labels'] != \
                    described['labels']['recomputed_from_stored_labels']:
                problems.append(f'{slug}: label recompute drifted')
            if committed['labels_only'] != described['labels_only']:
                problems.append(f'{slug}: labels_only drifted')
            continue
        target.write_text(json.dumps(described, indent=2) + '\n')
        print(f"{slug}: rows {described['source']['rows']} "
              f"labels_only {described['labels_only']} "
              f"declining-not-in-window "
              f"{len(described['text_recompute']['rows_where_stored_declining_disagrees_with_stored_text'])}")
    if args.check:
        if problems:
            for problem in problems:
                print(f'FAIL {problem}', file=sys.stderr)
            return 1
        print(f'ok {len(SOURCES)} board sidecars recompute')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
