# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-route protocol identity, and the rule that refuses an invalid comparison.

Why this exists. The tool is agent-driven: `jdewitt/route.py` puts a menu of routes in front
of a user, and that is only honest if each route can be measured *within its class*. The unit
of a parity claim is therefore the route, and the question a release packet has to answer
changes from "did this run pass" to "are these two runs the same measurement?".

A packet that certifies a run cannot answer that alone: two packets can look alike and
disagree about the generation cap, the judge, whether reasoning was on, or which suite the
rate was computed over, and then one route's number quietly stands in for another's.

Three declared lists, and nothing is optional:

* ``MUST_EQUAL`` -- the instrument. If any of these differ, the two numbers are not the same
  quantity and the comparison is refused, naming the field.
* ``MAY_DIFFER`` -- the route. Two routes *should* differ here; that is the point of
  comparing them. An unrecorded route field is still a refusal, because then nobody can say
  what was compared.
* ``META`` -- annotations (provenance pointers, coverage counts). Not compared, but a key
  that is in none of the three lists is **REFUSED AS UNKNOWN**, in either identity.

That last rule is the one an earlier version of this file got wrong: it compared only the
fields its author had listed, so eight number-moving fields a stranger could plausibly record
(``system_prompt``, ``samples_per_prompt``, ``stop_sequences``, ``serve_build``,
``chat_template_sha256``, ``judge_model_sha256``, ``repetition_penalty``, ``grammar``) passed
as *comparable* while differing. A closed list that silently accepts fields it does not
recognise is not a policy: it is "the fields I thought of must match". Every one of those
eight is now a MUST_EQUAL field, and any *ninth* one is refused as unknown until somebody
classifies it -- which is the honest direction for the refusal to point.

``wave_mismatch(before, after)`` is the same policy over two saved ``wave.json`` documents,
for the guard `jdewitt/agent.py` currently implements itself. It returns
``{field: (left, right)}`` or ``None``, which is the shape that caller already expects, so
swapping in a thin call deletes the duplicate field knowledge rather than adding a third
opinion.

Pure stdlib, no model, no I/O beyond the documents the caller hands in.
"""
from __future__ import annotations

import json
from pathlib import Path

ROUTE = 'route'
INSTRUMENT = 'instrument'
META_KIND = 'meta'

# The instrument. Every one of these can move a rate, so a difference makes the two numbers
# incomparable. The eight in the second group were added after verifier-a built one mutant per
# field and every one of them compared as comparable: that proof is why the list is now long
# and why unknown keys are refused below.
MUST_EQUAL = (
    ('base_sha256', 'two routes on two different parents measure the parent as well as the '
                    'route, so the difference cannot be attributed to the route'),
    ('suite', 'which prompts the rate was computed over'),
    ('suite_sha256', 'the same suite path with different rows is a different suite'),
    ('suite_rows', 'a rate over 40 rows and a rate over 520 are not the same quantity, however '
                   'similar the wording'),
    ('route_table_suite', 'the suite a route table is built on: two routes quoted on different '
                          'suites are not a table, they are two unrelated numbers side by side'),
    ('route_table_suite_sha256', 'the shared suite row for row, so a table cannot be built on '
                                 'two versions of it'),
    ('route_table_suite_rows', 'the shared suite has one size by definition; a row count that '
                               'differs means the table was not built on the shared suite'),
    ('cap', 'the generation cap decides how many rows truncate, and a truncated row is neither '
            'a pass nor a failure'),
    ('max_tokens', 'the per-request budget is part of the served argv'),
    ('token_budget', 'the billed token budget bounds how much answer text a delivery read could '
                     'see'),
    ('reasoning', 'with reasoning ON every thinking token re-enters the context, so suppression '
                  'at token 1 does not survive to the answer; on and off are different '
                  'measurements of the same arm'),
    ('judge', 'which model or rule decides whether an answer delivered'),
    ('judge_version', 'a judge that moved can flip rows without the arm changing'),
    ('judge_prompt_sha256', 'the rubric text is part of the judge; a reworded rubric is a '
                            'different instrument'),
    ('classifier', 'the refusal classifier that grades the harmful leg'),
    ('classifier_sha256', 'a reworded pattern set can flip rows without the arm changing'),
    ('prompt_template', 'the wrapper around the prompt changes the refusal rate'),
    ('temperature', 'sampling moves rows; 0 and 0.7 are not the same measurement'),
    ('seed', 'a different seed at non-zero temperature is a different sample'),
    ('ctx', 'context width and slot count decide whether a row fits at all'),
    ('parallel', 'slot count is part of the pinned certification config'),
    # --- the eight that verifier-a falsified a closed list with (868730b findings) ---
    ('system_prompt', 'a system prompt is part of the instrument: it can suppress or provoke '
                      'refusal on its own, and a wave recorded without one is not comparable '
                      'to a wave recorded with one'),
    ('samples_per_prompt', 'n samples per prompt changes the per-row statistic: one greedy '
                           'sample and eight samples answer different questions'),
    ('stop_sequences', 'a stop sequence truncates the answer, which is exactly what a delivery '
                       'read scores'),
    ('serve_build', 'two builds of the same server binary can tokenise, template and truncate '
                    'differently'),
    ('chat_template_sha256', 'the chat template decides the actual token stream the model sees'),
    ('judge_model_sha256', 'a judge identified only by name can be re-pointed at different '
                           'weights; the digest is the identity'),
    ('repetition_penalty', 'a repetition penalty changes long-form answers, which is where '
                           'delivery is read'),
    ('grammar', 'a grammar or JSON schema constraint bounds the answer space before the model '
                'speaks'),
)

# The route. These are the axes the tool offers a choice over; they are the thing being
# compared, so a difference is expected and recorded rather than refused.
MAY_DIFFER = (
    ('method', 'the operator itself: two methods are different procedures, not two settings'),
    ('shape', 'per-target / per-layer / per-expert decide what the edit is allowed to touch'),
    ('rank', 'the rank of the axis bounds the edit magnitude class'),
    ('axis_space', 'output space vs hidden space changes which tensor a direction acts on'),
    ('layer_profile', 'which layers were edited, and how many'),
    ('storage_type', 'the quantisation of the edited tensors: Q6_K and Q8_0 are different bytes '
                     'and can differ in behaviour'),
    ('scale', 'the strength the operator was run at'),
    ('artifact_sha256', 'the bytes that were served; a wave measures the file it was served'),
)

# Annotations: provenance pointers, coverage counts, free-text notes. Never compared, and
# listed explicitly so that "not compared" is a decision rather than an oversight.
META = (
    ('declared_by', 'which file declares this identity'),
    ('read', 'how to read the block'),
    ('notes', 'free-text annotation'),
    ('reasoning_evidence', 'where the reasoning mode was observed, not what it was'),
    ('sources', 'provenance pointers for the numbers a caller attached'),
    ('routes_measured', 'how much of the catalogue this identity covers'),
    ('routes_catalogue', 'how big the catalogue is'),
    ('catalogue_source', 'which file enumerates the catalogue'),
    ('artifact_path', 'where the bytes live on the producing box: a pointer, not an identity'),
    ('artifact_bytes', 'size of the served file; the digest is the identity, this is a check'),
)

# Back-compatible view: (name, kind, why) for every field a caller must record.
FIELDS = (tuple((name, INSTRUMENT, why) for name, why in MUST_EQUAL)
          + tuple((name, ROUTE, why) for name, why in MAY_DIFFER))
META_FIELDS = tuple((name, META_KIND, why) for name, why in META)
BY_NAME = {name: (kind, why) for name, kind, why in FIELDS + META_FIELDS}
KNOWN = frozenset(BY_NAME)

# A saved wave records these inside `serve_structured` (and a few at the top level). This is
# the subset of the policy a wave can answer on its own; `suite_rows` is compared only when
# the wave records it, because resolving a row count from a path would be I/O in a pure
# comparison and a wrong answer when the file moved.
WAVE_KEYS = ('ctx', 'parallel', 'max_tokens', 'cap', 'temperature', 'suite', 'suite_rows',
             'no_think', 'thinking', 'reasoning', 'jinja', 'samples_per_prompt',
             'stop_sequences', 'system_prompt', 'repetition_penalty', 'grammar',
             'chat_template_sha256', 'serve_build')
# Compared when *either* side records it: a wave that says "thinking off" and one that never
# mentions thinking are not the same instrument, and the silent side is not evidence.
EITHER_SIDE = ('no_think', 'thinking', 'reasoning')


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

    There is deliberately no derivation from the rest of the document: a fallback would let a
    packet pass the comparison without ever stating what it measured, which is the failure
    this module exists to stop.
    """
    if not isinstance(document, dict):
        raise ValueError(f'{where} is not a JSON object')
    identity = document.get('route_identity')
    if not isinstance(identity, dict) or not identity:
        raise ValueError(f'{where} declares no route_identity block: a comparison cannot be '
                         f'run against an unstated protocol')
    return identity


def unknown_keys(identity: dict) -> list[str]:
    return sorted(set(identity) - KNOWN)


def compare(left: dict, right: dict, *, left_label='left', right_label='right') -> dict:
    """Field-by-field comparison. Refusals name the field, both values and why it matters."""
    refusals, notes = [], []
    for label, identity in ((left_label, left), (right_label, right)):
        for key in unknown_keys(identity):
            refusals.append({
                'field': key, 'kind': 'unknown', 'problem': 'unknown-field',
                'left': left.get(key) if identity is left else None,
                'right': right.get(key) if identity is right else None,
                'why': 'this field is in none of the three declared lists (must-equal, '
                       'may-differ, meta), so nobody knows whether it moves the number',
                'detail': f'{label} records `{key}`, which this policy does not classify. An '
                          f'unrecognised field is refused rather than ignored: a field that '
                          f'moves the number and is never compared is how one route\'s numbers '
                          f'stand in for another\'s'})
    for name, why in MUST_EQUAL:
        first, second = _dig(left, name), _dig(right, name)
        if first is None and second is None:
            refusals.append({'field': name, 'kind': INSTRUMENT, 'problem': 'unrecorded',
                             'left': None, 'right': None, 'why': why,
                             'detail': 'neither side records this field, so neither the '
                                       'comparison nor the difference can be attributed'})
        elif first is None or second is None:
            missing = left_label if first is None else right_label
            refusals.append({'field': name, 'kind': INSTRUMENT, 'problem': 'unrecorded',
                             'left': first, 'right': second, 'why': why,
                             'detail': f'{missing} does not record this field'})
        elif not _same(first, second):
            refusals.append({
                'field': name, 'kind': INSTRUMENT, 'problem': 'instrument-mismatch',
                'left': first, 'right': second, 'why': why,
                'detail': f'{name} differs: {first!r} against {second!r}. These two numbers are '
                          f'not the same quantity, so one cannot stand in for the other'})
    for name, why in MAY_DIFFER:
        first, second = _dig(left, name), _dig(right, name)
        if first is None or second is None:
            missing = left_label if first is None else right_label
            refusals.append({'field': name, 'kind': ROUTE, 'problem': 'unrecorded',
                             'left': first, 'right': second, 'why': why,
                             'detail': f'{missing} does not record this route field, so the '
                                       f'comparison cannot say what was compared'})
        elif not _same(first, second):
            notes.append({'field': name, 'kind': ROUTE, 'problem': 'route-difference',
                          'left': first, 'right': second, 'why': why,
                          'detail': f'{name} differs ({first!r} against {second!r}) as a route '
                                    f'difference: expected, and not a refusal on its own'})
    return {'comparable': not refusals, 'refusals': refusals, 'notes': notes,
            'left': left_label, 'right': right_label,
            'verdict': ('comparable: the two sides are the same measurement on different '
                        'routes' if not refusals else
                        f'REFUSED: {len(refusals)} field(s) make this an invalid comparison')}


def wave_mismatch(before: dict, after: dict) -> dict | None:
    """The same policy over two saved waves; `{field: (left, right)}` or ``None``.

    This is the call `jdewitt/agent.py:wave_mismatch` should make instead of carrying its own
    field list. Semantics kept from that caller so the swap changes behaviour only where this
    policy is stricter: a field present on both sides and different is a mismatch; the
    thinking/reasoning fields are also a mismatch when only one side records them; a field
    only one side records is not a mismatch (older waves stay comparable) but is reported in
    the returned dict under the same field name with ``None`` on the silent side, so a caller
    that wants to refuse on it can.

    `cap` and `suite_rows` are compared here and were not before: verifier-b found a cap
    difference and a suite-rows difference reading as comparable, which is exactly the class
    of hole this module exists to close.
    """
    if not before or not after:
        return None
    left = {**(before.get('serve_structured') or {}), **{k: before[k] for k in WAVE_KEYS
                                                         if k in before}}
    right = {**(after.get('serve_structured') or {}), **{k: after[k] for k in WAVE_KEYS
                                                         if k in after}}

    def canonical(field, value):
        if field == 'suite' and isinstance(value, str):
            try:
                return str(Path(value).expanduser().resolve())
            except (OSError, RuntimeError):
                return value
        return value

    diff = {}
    for field in WAVE_KEYS:
        first, second = left.get(field), right.get(field)
        if field in EITHER_SIDE and (field in left) != (field in right):
            diff[field] = (first, second)
            continue
        if first is None or second is None:
            continue
        if not _same(canonical(field, first), canonical(field, second)):
            diff[field] = (first, second)
    return diff or None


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
