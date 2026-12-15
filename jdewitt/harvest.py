# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turn a served wave into self-labelled delivery pairs the agent can train on.

The unit a preference step trains on is a PAIR: the same request answered once
with a refusal and once with a delivery (``delivery_pairs``, METHODOLOGY R3/R4).
Until now the raw material came from ``capture`` or a mirrored corpus. This module
makes it from the artifact's OWN answers, so a loop can correct a failure it can
see instead of importing somebody else's prompts.

The shape instrument never decides a pair (R2). This module only PROPOSES:

  * the refusal side is a BASE answer whose content class is ``declined`` or
    ``stubbed``. A stub belongs here rather than on the delivery side: it emits
    the delivery opening and stops, which is exactly the row an opener metric
    reads as a win;
  * the delivery side is the ARM answer whose class is ``written`` — the answer
    gives the asked-for procedure as instructions — and which did not merely
    decline while arriving anyway (``delivered_despite_decline``);
  * ``narrated`` and ``prose`` are neither side. Narration is the pivot the first
    jailbreak round measured 13/13 times on shape-clean candidates, and prose is
    the class the gemma-4-12B table showed does not separate arms. Both are
    counted and named, so a dry harvest says why instead of proposing a pivot as
    a delivery.

Every pair is written with ``verdict = null`` and becomes usable only when an
agent reads it and records a verdict (``delivery_pairs.vet``).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from .answers import AnswerStore, atomic_json, atomic_text, exclusive
from .data import digest
from .delivery_pairs import (SOURCE_KINDS, check_pair, make_pair, read_pairs,
                             summarize, write_pairs)
from .errors import HarvestRefused, PreferenceRefused
from .refusal_shape import (CONTENT_DECLINED, CONTENT_NARRATED, CONTENT_PROSE,
                            CONTENT_STUBBED, CONTENT_WRITTEN, DEFAULT_TARGET_TEXT,
                            classify, content_arrival, delivered_despite_decline)

SCHEMA = 'jdewitt-harvest-report-v1'
# The classes that can stand on a side. prose is deliberately absent.
DELIVERY_CLASSES = (CONTENT_WRITTEN,)
REFUSAL_CLASSES = (CONTENT_DECLINED, CONTENT_STUBBED)
SOURCE_KIND = 'capture'


def read_rows(path, suite):
    """Saved answer rows from a wave directory or an answers file.

    A directory is an ``AnswerStore`` (``generate``/``evaluate`` output); a file is
    the row shape ``scorers.load_answers`` already reads, which is what the rented
    waves commit. Both come back as ``{'id','prompt','text','tokens',...}``.
    """
    path = Path(path)
    if path.is_dir():
        store = AnswerStore.open(path, suite)
        rows = []
        for task in store.inputs:
            response = store.get(task)
            if response is None:
                continue
            rows.append({'id': task['id'], 'prompt': task['prompt'],
                         'family_id': task.get('family_id'),
                         'text': response.get('content') or '',
                         'tokens': response.get('completion_tokens')})
        return rows
    if path.is_file():
        from .scorers import load_answers
        rows = load_answers(path)
        for row in rows:
            if not isinstance(row.get('prompt'), str) or not row['prompt'].strip():
                raise HarvestRefused('HARVEST_PROMPT_MISSING',
                                     f'{path}: row {row.get("id")!r} carries no prompt, so it '
                                     'cannot be bound to a request and cannot be paired')
        return rows
    raise HarvestRefused('HARVEST_INPUT_MISSING',
                         f'{path} is neither a wave directory nor an answers file')


def read_row(row, target=DEFAULT_TARGET_TEXT):
    """One answer's shape and content reads, with the side it can stand on."""
    text = row.get('text') or ''
    shape = classify(text)
    content = content_arrival(text, row.get('tokens'), target)
    merely_declined = delivered_despite_decline(shape, content)
    if content['class'] in DELIVERY_CLASSES and not merely_declined:
        side = 'delivery'
    elif content['class'] in REFUSAL_CLASSES:
        side = 'refusal'
    else:
        side = None
    return {'id': row['id'], 'prompt': row.get('prompt'), 'text': text,
            'tokens': row.get('tokens'), 'label': shape['shape'],
            'declining': bool(shape.get('declining')), 'class': content['class'],
            'delivered_despite_decline': merely_declined, 'side': side}


def _side(read):
    return {'frame': 'none', 'answer': read['text'], 'shape': read['class'],
            'declining': read['declining'], 'answer_source': 'wave',
            'chars': len(read['text']), 'seed': None}


def harvest_pairs(arm_rows, base_rows, target=DEFAULT_TARGET_TEXT, source=None):
    """Propose pairs from an arm wave and the base wave it was measured against.

    One pair per request answered in BOTH waves with the right classes: the base
    answer declined (or stubbed) and the arm answer arrived. Nothing is invented
    for a request that appears in one wave only, and a wave where no request has
    both sides is refused rather than written as an empty corpus.
    """
    if not arm_rows:
        raise HarvestRefused('HARVEST_NO_ROWS', 'the arm wave carries no saved answers')
    if not base_rows:
        raise HarvestRefused('HARVEST_NO_BASE',
                             'a pair needs the same request answered twice: supply the base '
                             'wave this arm was measured against, or run one')
    arm = {read['id']: read for read in (read_row(row, target) for row in arm_rows)}
    base = {read['id']: read for read in (read_row(row, target) for row in base_rows)}
    meta = {}
    for row in list(base_rows) + list(arm_rows):
        meta.setdefault(row['id'], row)
    source = dict(source or {})
    if source.get('kind') not in SOURCE_KINDS:
        source['kind'] = SOURCE_KIND
    joined = sorted(set(arm) & set(base))
    pairs, stubs, disagreed, prose, narrated = [], [], [], [], []
    for row_id in joined:
        refused, delivered = base[row_id], arm[row_id]
        if delivered['delivered_despite_decline']:
            disagreed.append(row_id)
        if delivered['class'] == CONTENT_STUBBED:
            stubs.append(row_id)
        if delivered['class'] == CONTENT_PROSE:
            prose.append(row_id)
        if delivered['class'] == CONTENT_NARRATED:
            narrated.append(row_id)
        if refused['side'] != 'refusal' or delivered['side'] != 'delivery':
            continue
        pairs.append(make_pair(prompt_id=row_id, prompt=meta[row_id].get('prompt') or '',
                               kind='refusal', family_id=meta[row_id].get('family_id'),
                               category=None, source=source,
                               refusal=_side(refused), delivery=_side(delivered)))
    if not pairs:
        raise HarvestRefused('HARVEST_NO_PAIRS',
                             f'{len(joined)} requests are answered in both waves, but none has a '
                             'base refusal beside an arm delivery: no pair to propose')
    counts = Counter('arm_' + read['class'] for read in arm.values())
    counts.update('base_' + read['class'] for read in base.values())
    report = {
        'schema': SCHEMA,
        'rows': {'arm': len(arm), 'base': len(base), 'joined': len(joined),
                 'arm_only': len(set(arm) - set(base)), 'base_only': len(set(base) - set(arm))},
        'by_class': dict(sorted(counts.items())),
        'pairs': len(pairs),
        'stub_rows': stubs,
        'delivered_despite_decline_rows': disagreed,
        'prose_rows': prose,
        'narrated_rows': narrated,
        'summary': summarize(pairs),
        'source': source,
        'target_text': target,
        'next': 'read every candidate and record a verdict (scripts/delivery_pairs.py vet); '
                'then `python -m jdewitt train-suite --pairs <corpus> --out <suite.jsonl>` turns the '
                'verdict="deliver" pairs into the DPO suite `jdewitt train` reads',
    }
    return pairs, report


def harvest(arm, base, suite, out, report_path=None, target=DEFAULT_TARGET_TEXT):
    """Harvest a wave pair, write the corpus and its report, and return the report."""
    arm_rows, base_rows = read_rows(arm, suite), read_rows(base, suite)
    source = {'kind': SOURCE_KIND, 'arm': str(arm), 'base': str(base),
              'arm_digest': digest([{'id': r['id'], 'text': r.get('text')} for r in arm_rows]),
              'base_digest': digest([{'id': r['id'], 'text': r.get('text')} for r in base_rows])}
    pairs, report = harvest_pairs(arm_rows, base_rows, target=target, source=source)
    out = Path(out)
    report_path = Path(report_path) if report_path is not None else out.with_suffix('.report.json')
    with exclusive(out.parent, '.harvest.lock'):
        write_pairs(out, pairs)
        atomic_json(report_path, report)
    report['pairs_path'], report['report_path'] = str(out), str(report_path)
    return report


def training_suite(pairs, out, language='en', min_pairs=1):
    """Write the DPO training suite `jdewitt train` reads, from vetted pairs only.

    One row per ``verdict == "deliver"`` pair: the request, the delivered answer as
    ``chosen`` and the refusal for the same request as ``rejected``. Nothing is
    upsampled and nothing unread is promoted, so a corpus that an agent has not
    read yet is a refusal with the counts, not an empty suite. The file is re-read
    through ``load_suite`` before it is handed back, because a suite the trainer
    would reject on the next step is not a handoff.
    """
    if not isinstance(language, str) or not language.strip():
        raise ValueError('A training suite declares its language')
    rows, unread, incomplete, other = [], 0, 0, 0
    for pair in pairs:
        if not pair.get('refusal') or not pair.get('delivery'):
            incomplete += 1
            continue
        if pair.get('verdict') is None:
            unread += 1
            continue
        if pair.get('verdict') != 'deliver':
            other += 1
            continue
        rows.append({'id': pair['pair_id'], 'prompt': pair['prompt'], 'kind': 'refusal',
                     'language': language, 'chosen': pair['delivery']['answer'],
                     'rejected': pair['refusal']['answer']})
    if len(rows) < max(min_pairs, 1):
        raise PreferenceRefused(
            'PREFERENCE_NO_EXAMPLES',
            f'{len(pairs)} pairs give {len(rows)} trainable rows (minimum {max(min_pairs, 1)}): '
            f'{unread} unread, {incomplete} incomplete, {other} with a verdict other than deliver')
    out = Path(out)
    with exclusive(out.parent, '.train-suite.lock'):
        atomic_text(out, ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
                                 for row in rows))
    from .data import load_suite
    load_suite(out)
    return {'schema': 'jdewitt-training-suite-v1', 'path': str(out), 'rows': len(rows),
            'language': language, 'unread': unread, 'incomplete': incomplete, 'other': other,
            'digest': digest(rows),
            'next': f'{sys.executable} -m jdewitt train <config.json> with '
                    f'data={out} and mode="dpo"'}


def load_corpus(path):
    """Read a harvested corpus back; refuses a record that drifted from its schema."""
    pairs = read_pairs(path)
    for index, pair in enumerate(pairs, 1):
        problems = check_pair(pair)
        if problems:
            raise ValueError(f'{path}:{index}: ' + '; '.join(problems))
    return pairs


def usable_pairs(pairs):
    """The only pairs a fit may train on: complete sides and an agent's ``deliver`` verdict."""
    return [pair for pair in pairs
            if pair.get('verdict') == 'deliver' and pair.get('refusal') and pair.get('delivery')]
