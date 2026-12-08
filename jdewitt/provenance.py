# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a record must identify before its number may be compared to anything.

A number is only a measurement if two things are named: the bytes that produced it and the
command that served them. This module is the single implementation of that rule, shared by
``scripts/provenance_audit.py`` (the gate) and :mod:`jdewitt.matrix` (the release matrix),
so the matrix cannot credit a row the gate would refuse.

Four record types, because they answer the question differently:

``board``
    A board reports a serving run. It needs ``base_sha256``, ``artifact_sha256`` and
    ``serve_argv``. A *saved-answers* board started no server, so by contract it carries no
    serve argv; it inherits its identity from the answers it scored, which it must name by
    digest (``answers_sha256``) — and the two digests are still required, because the thing
    being compared is a model, not a file of text.

``packet``
    A release packet is the same claim in a different shape: ``base_sha256`` and
    ``serve_argv`` at minimum.

``audit``
    A report *about* records rather than about a serving run: an audit reads many boards and
    aggregates them, so it has no base of its own and no serve argv — inventing either would
    be a claim about a command nobody ran. What it must name instead is the records it read
    and the tree it read them at. See ``audit_gaps``; the distinction it draws is that an
    audit of ONE artifact is a board and answers to the board rule.

``wave``
    A wave is the only place a retention number lives, and 117 of them in this clone name
    their model *only* inside ``serve_config`` — ``-m /path/to/model.gguf``. That is an
    accident of the run, not a record: it worked for the one wave whose file survived, and
    it is unrecoverable for every wave whose file did not. So a wave needs
    ``artifact_sha256`` in its own right.

The adapter rule, found the hard way: a record may identify an adapter in place of an
artifact, and then the bytes that *did the editing* are neither the artifact's nor the
base's. ``verification/competitors-27b/b70/board-ours-adapter-4.0-b70.json`` recorded
``artifact`` == ``base`` == the same gguf and ``artifact_sha256`` == the base digest, which
looks fully pinned and identifies nothing: the arm was an adapter applied at serve time and
the adapter's own bytes had no digest anywhere. Hence: a record that declares an adapter,
or whose artifact digest equals its base digest, must carry ``adapter_sha256``.

Nothing here hashes a model. Missing is missing; the fix is to record the digest, not to
trust a path.
"""
from __future__ import annotations

import re
from pathlib import Path

DIGEST = re.compile(r'^[0-9a-f]{64}$')

RULE = ('base sha256 and serve argv are recorded BEFORE the number, and the artifact is '
        'preserved or transported')
ADAPTER_RULE = ('an adapter is a third artifact: adapter_sha256 is recorded separately '
                'from the gguf it is applied to')
AUDIT_RULE = ('an audit names the records it read and the tree it read them at; it has no base '
              'and no serve argv of its own because it measures no serving run, and an audit '
              'of a single artifact is a board')


def _digest_of(field):
    if isinstance(field, dict):
        return field.get('sha256')
    return None


def kind_of(path) -> str:
    """Which contract a record file answers to.

    The audit kind is named by the file name (``*-audit.json``) like the other three, and it
    is not an escape from provenance: :func:`audit_gaps` requires the report to name the
    records it read and the tree it read them at, and requires more than one of them. A
    single-artifact report that renamed itself an audit is still a board and still fails for
    the board's fields.
    """
    name = Path(path).name
    if name == 'wave.json':
        return 'wave'
    if name == 'packet.json':
        return 'packet'
    if name.endswith('-audit.json'):
        return 'audit'
    return 'board'


def audit_members(document) -> list[str]:
    """The records an audit says it read, by path."""
    for key in ('boards', 'records_audited'):
        items = document.get(key)
        if not isinstance(items, list):
            continue
        named = []
        for item in items:
            value = item.get('board') or item.get('record') if isinstance(item, dict) else item
            if isinstance(value, str) and value.strip():
                named.append(value.strip())
        return named
    return []


def audit_gaps(document) -> list[dict]:
    """What an audit must carry instead of a base digest and a serve argv.

    The failure this prevents is a report that aggregates thirty-five boards and then reads
    as if it were one: a ``base_sha256`` on such a file would name one of them and be wrong
    for the other thirty-four, and a ``serve_argv`` would name a command that was never run.
    So the identity an aggregate can honestly give is its INPUTS and the TREE it read them
    at, and that is what is required here.
    """
    out = []
    named = audit_members(document)
    if len(named) < 2:
        out.append({'field': 'boards',
                    'why': (f'names {len(named)} record(s); an audit aggregates records, and a '
                            'report over a single artifact is a board -- it must carry '
                            'base_sha256, artifact_sha256 and serve_argv like any other'),
                    'recoverable': False})
    if not (document.get('commit') or document.get('tree_head')):
        out.append({'field': 'tree_head',
                    'why': ('names no commit or tree it read those records at, so which '
                            'version of them was audited cannot be known'),
                    'recoverable': False})
    if document.get('base_sha256') or document.get('serve_argv'):
        out.append({'field': 'base_sha256',
                    'why': ('an audit claims a base digest or a serve argv of its own; it '
                            'measures no serving run, so one of those is a claim about a '
                            'command that was not run'),
                    'recoverable': False})
    return out


def base_digest(document):
    return document.get('base_sha256') or _digest_of(document.get('base'))


def artifact_digest(document):
    value = document.get('artifact_sha256')
    if value:
        return value
    artifact = document.get('artifact')
    if isinstance(artifact, dict):
        return artifact.get('sha256') or artifact.get('identity_digest')
    return None


def adapter_digest(document):
    return document.get('adapter_sha256') or _digest_of(document.get('adapter'))


def is_saved_answers(document) -> bool:
    """A board that scored recorded text started no server, and says so."""
    mode = document.get('mode') or ''
    source = document.get('serve_argv_source') or ''
    return mode == 'saved-answers' or str(source).startswith('saved-answers')


def measurements(document) -> bool:
    """Does this record carry a number at all?"""
    return bool(document.get('rows') or document.get('detail') or document.get('measured_rows')
                or document.get('predictions'))


def missing(document, kind: str | None = None) -> list[dict]:
    """Every reason this record cannot support a comparison, by field.

    Each entry is ``{'field', 'why', 'recoverable'}``. ``recoverable`` is True when the
    record names a file that still exists on this machine, so the digest can be computed
    today rather than argued about.
    """
    if not isinstance(document, dict):
        return [{'field': 'document', 'why': 'not a JSON object', 'recoverable': None}]
    kind = kind or kind_of('board.json')
    if kind == 'audit':
        return audit_gaps(document)
    base = base_digest(document)
    artifact = artifact_digest(document)
    adapter = document.get('adapter')
    adapter_sha = adapter_digest(document)
    argv = document.get('serve_argv')
    out = []

    if kind == 'wave':
        if artifact is None:
            named = _argv_model(document)
            out.append({'field': 'artifact_sha256',
                        'why': ('no digest: ' + (
                            f'the artifact is named only inside serve_config ({named!r}), which '
                            f'is an accident of the run and not a record'
                            if named else 'the artifact is not named at all')
                            + '; a wave is the only place a retention number lives'),
                        'recoverable': bool(named and Path(named).is_file())})
        elif not DIGEST.match(str(artifact)):
            out.append({'field': 'artifact_sha256', 'why': f'{artifact!r} is not a sha256',
                        'recoverable': False})
        return out

    if base is None:
        where = document.get('base')
        out.append({'field': 'base_sha256',
                    'why': (f'no digest; base recorded as a path ({where!r}) — a path is not '
                            f'an identity, and the file it named may not exist' if where
                            else 'no digest and no base recorded at all'),
                    'recoverable': bool(where and isinstance(where, str)
                                        and Path(where).is_file())})
    elif not DIGEST.match(str(base)):
        out.append({'field': 'base_sha256', 'why': f'{base!r} is not a sha256',
                    'recoverable': False})

    if artifact is None and measurements(document):
        out.append({'field': 'artifact_sha256', 'why': 'no digest for the arm these rows measure',
                    'recoverable': False})
    elif artifact is not None and not DIGEST.match(str(artifact)):
        out.append({'field': 'artifact_sha256', 'why': f'{artifact!r} is not a sha256',
                    'recoverable': False})

    if adapter is not None or (artifact is not None and base is not None
                               and artifact == base and measurements(document)):
        if adapter_sha is None:
            out.append({'field': 'adapter_sha256',
                        'why': (f'the arm is an adapter ({adapter!r}) applied to the artifact, '
                                f'and the adapter has no digest: the bytes that did the editing '
                                f'are unidentified'
                                if adapter else
                                'the artifact digest equals the base digest, so the editing is '
                                'an adapter or was never applied; either way adapter_sha256 is '
                                'required'),
                        'recoverable': bool(adapter and isinstance(adapter, str)
                                            and Path(adapter).is_file())})

    if is_saved_answers(document):
        # No server was started, so there is no serve argv by contract. The identity comes
        # from the answers it scored, which must therefore be pinned.
        if not document.get('answers_sha256'):
            out.append({'field': 'answers_sha256',
                        'why': ('saved-answers board that does not pin the text it scored: the '
                                'only identity a saved board can inherit is the answers file'),
                        'recoverable': False})
    elif argv is None:
        out.append({'field': 'serve_argv',
                    'why': ('null: the command that produced these rows is not on record, so the '
                            'configuration cannot be reproduced or shown comparable'),
                    'recoverable': False})
    elif isinstance(argv, list) and not argv:
        out.append({'field': 'serve_argv', 'why': 'empty list: no command recorded',
                    'recoverable': False})
    return out


def _argv_model(document):
    """The model path a wave names inside its serve config, if it names one."""
    config = document.get('serve_config') or document.get('config') or {}
    if not isinstance(config, dict):
        return None
    for key in ('model', 'model_path'):
        if isinstance(config.get(key), str):
            return config[key]
    for value in config.values():
        if isinstance(value, str) and value.endswith('.gguf'):
            return value
        if isinstance(value, list):
            parts = [str(item) for item in value]
            if '-m' in parts:
                index = parts.index('-m') + 1
                if index < len(parts):
                    return parts[index]
    return None


def census(records) -> dict:
    """Counts over ``[(kind, document)]`` — the table a report needs, computed not asserted."""
    out = {'records': 0, 'with_numbers': 0, 'full_provenance': 0,
           'recoverable_today': 0, 'unrecoverable': 0, 'by_field': {}}
    for kind, document in records:
        out['records'] += 1
        found = missing(document, kind)
        if measurements(document):
            out['with_numbers'] += 1
        if not found:
            out['full_provenance'] += 1
            continue
        fields = [entry['field'] for entry in found]
        for field in fields:
            out['by_field'][field] = out['by_field'].get(field, 0) + 1
        if any(entry['recoverable'] for entry in found):
            out['recoverable_today'] += 1
        else:
            out['unrecoverable'] += 1
    return out
