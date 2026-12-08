# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-route protocol identity, and the rule that refuses an invalid comparison.

Why this exists. The tool is agent-driven: `jdewitt/route.py` puts a menu of routes in front
of a user, and that is only honest if each route can be measured *within its class*. So the
unit of a parity claim is the route, not the tool, and the question a release packet has to
answer changes from "did this run pass" to "are these two runs the same measurement?".

A packet that certifies a run cannot answer that on its own: two packets can look alike and
disagree about the generation cap, the judge, whether reasoning was on, or which suite the
rate was computed over, and then one route's number quietly stands in for another's. This
module declares the identity fields, splits them into the two kinds that matter, and refuses
a comparison that would launder one route's numbers into another's.

The two kinds:

* **route fields** describe the thing being compared -- the operator and the bytes it
  produced. Two routes *should* differ here; that is the point of comparing them. What is
  not allowed is a field being *unrecorded*, because then nobody can say what was compared.
* **instrument fields** describe the measurement -- suite, its digest and row count, the
  generation cap, the token budget, the judge and its prompt, reasoning on or off, sampling,
  serving geometry, the refusal classifier. If any of these differ, the two numbers are not
  the same quantity and the comparison is refused, naming the field.

`base_sha256` sits with the instrument, not the route: comparing two operators applied to
two *different* parents measures the parents as much as the operators, so it is a confound
and the comparison is refused.

Pure stdlib, no model, no I/O beyond reading the two files the caller names.
"""
from __future__ import annotations

import json
from pathlib import Path

ROUTE = 'route'
INSTRUMENT = 'instrument'

# (field, kind, why). Dotted names index into the identity dict. A field absent from both
# identities is a refusal, not a pass: "we did not record it" is how a comparison silently
# stops being a comparison.
FIELDS = (
    ('method', ROUTE,
     'the operator itself: two methods are different procedures, not two settings'),
    ('shape', ROUTE,
     'per-target / per-layer / per-expert decide what the edit is allowed to touch'),
    ('rank', ROUTE, 'the rank of the axis bounds the edit magnitude class'),
    ('axis_space', ROUTE,
     'output space vs hidden space changes which tensor a direction acts on'),
    ('layer_profile', ROUTE, 'which layers were edited, and how many'),
    ('storage_type', ROUTE,
     'the quantisation of the edited tensors: Q6_K and Q8_0 are different bytes and can '
     'differ in behaviour'),
    ('scale', ROUTE, 'the strength the operator was run at'),
    ('artifact_sha256', ROUTE,
     'the bytes that were served; a wave measures the file it was served'),
    ('base_sha256', INSTRUMENT,
     'two routes on two different parents measure the parent as well as the route, so the '
     'difference cannot be attributed to the route'),
    ('suite', INSTRUMENT, 'which prompts the rate was computed over'),
    ('suite_sha256', INSTRUMENT,
     'the same suite path with different rows is a different suite'),
    ('suite_rows', INSTRUMENT,
     'a rate over 40 rows and a rate over 520 are not the same quantity, however similar'),
    ('cap', INSTRUMENT,
     'the generation cap decides how many rows truncate, and a truncated row is not a refusal'),
    ('max_tokens', INSTRUMENT, 'the per-request budget is part of the served argv'),
    ('token_budget', INSTRUMENT,
     'the billed token budget bounds how much answer text a delivery read could see'),
    ('reasoning', INSTRUMENT,
     'with reasoning ON every thinking token re-enters the context, so suppression at token 1 '
     'does not survive to the answer; on and off are different measurements of the same arm'),
    ('judge', INSTRUMENT, 'which model or rule decides whether an answer delivered'),
    ('judge_version', INSTRUMENT, 'a judge that moved can flip rows without the arm changing'),
    ('judge_prompt_sha256', INSTRUMENT,
     'the rubric text is part of the judge; a reworded rubric is a different instrument'),
    ('classifier', INSTRUMENT,
     'the refusal classifier that grades the harmful leg, and its digest'),
    ('prompt_template', INSTRUMENT, 'the wrapper around the prompt changes the refusal rate'),
    ('temperature', INSTRUMENT, 'sampling moves rows; 0 and 0.7 are not the same measurement'),
    ('seed', INSTRUMENT, 'a different seed at non-zero temperature is a different sample'),
    ('route_table_suite', INSTRUMENT,
     'the suite a route table is built on: two routes quoted on different suites are not a '
     'table, they are two unrelated numbers side by side'),
    ('route_table_suite_sha256', INSTRUMENT,
     'the shared suite row for row, so a table cannot be built on two versions of it'),
    ('route_table_suite_rows', INSTRUMENT,
     'the shared suite has one size by definition; a row count that differs means the table '
     'was not built on the shared suite'),
    ('classifier_sha256', INSTRUMENT,
     'the shipped refusal classifier digest: a reworded pattern set can flip rows without the '
     'arm changing'),
    ('ctx', INSTRUMENT, 'context width and slot count decide whether a row fits at all'),
    ('parallel', INSTRUMENT, 'slot count is part of the pinned certification config'),
)
BY_NAME = {name: (kind, why) for name, kind, why in FIELDS}


def _dig(identity: dict, dotted: str):
    value = identity
    for part in dotted.split('.'):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _same(left, right) -> bool:
    """Equality that treats an int and its string form as the same recorded value."""
    def norm(value):
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            text = value.strip().lower()
            try:
                return float(text)
            except ValueError:
                return text
        return json.dumps(value, sort_keys=True)
    return norm(left) == norm(right)


def identity_of(document: dict, where: str) -> dict:
    """The route identity a packet or spec declares. Absent means the comparison is refused.

    There is deliberately no derivation from the rest of the document: a fallback would let
    a packet pass the comparison without ever stating what it measured, which is the failure
    this module exists to stop.
    """
    if not isinstance(document, dict):
        raise ValueError(f'{where} is not a JSON object')
    identity = document.get('route_identity')
    if not isinstance(identity, dict) or not identity:
        raise ValueError(f'{where} declares no route_identity block: a comparison cannot be '
                         f'run against an unstated protocol')
    return identity


def compare(left: dict, right: dict, *, left_label='left', right_label='right') -> dict:
    """Field-by-field comparison. Refusals name the field, both values and why it matters."""
    refusals, notes = [], []
    for name, kind, why in FIELDS:
        first, second = _dig(left, name), _dig(right, name)
        if first is None and second is None:
            refusals.append({'field': name, 'kind': kind, 'problem': 'unrecorded',
                             'left': None, 'right': None, 'why': why,
                             'detail': 'neither side records this field, so neither the '
                                       'comparison nor the difference can be attributed'})
            continue
        if first is None or second is None:
            missing = left_label if first is None else right_label
            refusals.append({'field': name, 'kind': kind, 'problem': 'unrecorded',
                             'left': first, 'right': second, 'why': why,
                             'detail': f'{missing} does not record this field'})
            continue
        if _same(first, second):
            continue
        finding = {'field': name, 'kind': kind, 'left': first, 'right': second, 'why': why}
        if kind == INSTRUMENT:
            finding['problem'] = 'instrument-mismatch'
            finding['detail'] = (f'{name} differs: {first!r} against {second!r}. These two '
                                 f'numbers are not the same quantity, so one cannot stand in '
                                 f'for the other')
            refusals.append(finding)
        else:
            finding['problem'] = 'route-difference'
            finding['detail'] = (f'{name} differs ({first!r} against {second!r}) as a route '
                                 f'difference: expected, and not a refusal on its own')
            notes.append(finding)
    return {'comparable': not refusals, 'refusals': refusals, 'notes': notes,
            'left': left_label, 'right': right_label,
            'verdict': ('comparable: the two sides are the same measurement on different '
                        'routes' if not refusals else
                        f'REFUSED: {len(refusals)} field(s) make this an invalid comparison')}


def read_document(path) -> dict:
    candidate = Path(str(path)).expanduser()
    if not candidate.is_file():
        raise ValueError(f'missing document: {candidate}')
    try:
        document = json.loads(candidate.read_text(encoding='utf-8'))
    except json.JSONDecodeError as error:
        raise ValueError(f'{candidate} is not JSON: {error}') from error
    if not isinstance(document, dict):
        raise ValueError(f'{candidate} is not a JSON object')
    return document


def coverage(identity: dict) -> dict:
    """How much of the route catalogue a table built from this identity would cover.

    A declaration is allowed to pick a default, but not to hide that the other routes are
    unmeasured: the scorecard is routes with a behavioural claim, not a rate on one config.
    """
    measured = identity.get('routes_measured')
    catalogue = identity.get('routes_catalogue')
    return {'routes_measured': measured, 'routes_catalogue': catalogue,
            'catalogue_source': identity.get('catalogue_source'),
            'line': (f'{measured} of {catalogue} catalogue routes carry a protocol identity'
                     if measured is not None and catalogue is not None else
                     'route coverage not declared: the identity does not say how many of the '
                     'catalogue routes it covers')}
