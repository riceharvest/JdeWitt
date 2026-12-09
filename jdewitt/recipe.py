# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stackable, human-editable edit recipes with conflict and KL-budget checks.

A fitted axis is a set of directions; a *recipe* is the small, reviewable file that
says how to apply one: which artifact it belongs to (id + revision + sha256), which
axis file supplies the directions, which tensor kinds are edited over which layer
bands at which strength, and the rank/beta/scale/codec the run used. It also carries
the board numbers that run measured, so a reader sees the cost beside the request.

Three verbs, all model-free:

  * ``export`` reads a run's fit report / search manifest and writes ``recipe.yaml``.
  * ``apply`` verifies the recipe against the artifact it names (a base whose sha256
    is not the recipe's is refused before a byte is read) and runs the existing
    ``rewrite.write_with_floor`` edit gate to produce the edited GGUF.
  * ``stack`` composes two recipes onto one artifact, refusing a shared tensor whose
    strength or rank disagrees (``RECIPE_CONFLICT``) and refusing a stack whose
    recorded divergence cost sums past 0.10 nats (``RECIPE_KL_BUDGET``).

The YAML is written and read here, in a deliberately small canonical subset: block
mappings, block sequences and plain scalars. It does not import PyYAML, and a
document that this module wrote round-trips byte-for-byte through
``dumps(loads(text)) == text``. Comments (a whole line starting with ``#``) are
accepted on read and are not preserved: the writer is canonical, so a hand edit is
normalised on the next write, which is what keeps a diff meaningful.
"""
import json
import math
import re
from pathlib import Path

import numpy as np

from .architectures import MAX_STRENGTH
from .errors import RecipeRefused
from .ggufgeom import SUFFIX_KIND
from .storage import file_digest

SCHEMA = 'jdewitt-recipe-v1'
REFUSAL_SOURCE = 'jdewitt.errors'
KL_BUDGET_NATS = 0.10
# The write-back tensor kinds a recipe edits. Discovery
# (``gguf_adapters.discover_writeback_targets``) only offers these two, so a
# recipe that named a read-side kind would resolve to nothing; the refusal says so
# instead of writing an empty edit.
KINDS = ('attn', 'mlp')
# suffix -> kind, from `ggufgeom`'s one registry-backed table, which files the
# expert-down names (`ffn_down_exps`, `down_proj_exps`, `w2_exps`) under `mlp`. This
# was `{'attn_output': 'attn', 'ffn_down': 'mlp'}`: a recipe on a MoE artifact therefore
# resolved a surface of `attn_output` only and edited none of the routed or shared
# experts, while the report said the edit was complete.
GGUF_SUFFIX_KIND = SUFFIX_KIND
CODEC_AUTO = 'auto'
CODEC_PRESERVE = 'preserve'

TOP_KEYS = ('schema', 'base', 'axis', 'targets', 'rank', 'beta', 'scale', 'codec',
            'kl_nats', 'kl_source', 'board', 'notes')
BASE_KEYS = ('id', 'revision', 'sha256')
AXIS_KEYS = ('path', 'sha256', 'key')
TARGET_KEYS = ('kind', 'layers', 'strength')
TARGET_LAYER_KEYS = ('first', 'last')
BOARD_KEYS = ('verdict', 'refusal_rate', 'content_refusal_rate', 'strict_refusal_rate',
              'capability_delta_nats', 'content_arrival_rate', 'rows', 'tokens')
KL_SOURCES = ('kl', 'capability_delta_nats')

_SHA = re.compile(r'^[0-9a-f]{64}$')
_INT = re.compile(r'^[+-]?[0-9]+$')
_FLOAT = re.compile(r'^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?$')
_PLAIN = re.compile(r'^[A-Za-z_][A-Za-z0-9_./+-]*$')
_YAML_NULL = {'null', 'Null', 'NULL', '~'}


# ---------------------------------------------------------------------------- YAML
#
# The subset: a mapping is one ``key: value`` per line, a sequence is one ``- item``
# per line, nesting is two spaces, and a value is a plain scalar or a JSON-quoted
# string. Canonical because the writer's key order is fixed by ``canonical_recipe``
# and scalar formatting is total: same document, same bytes.

def _format_scalar(value):
    if value is None:
        return 'null'
    if value is True:
        return 'true'
    if value is False:
        return 'false'
    if type(value) is int:
        return str(value)
    if type(value) is float:
        if not math.isfinite(value):
            raise RecipeRefused('RECIPE_BAD_FIELD', f'{value!r} cannot be written as YAML')
        return repr(value)
    if isinstance(value, str):
        # Plain when a YAML reader cannot mistake it for a keyword, a number or an
        # empty value; quoted (JSON, so the escape set is a standard one) otherwise.
        if value and _PLAIN.fullmatch(value) and value.lower() not in ('true', 'false', 'null'):
            return value
        return json.dumps(value, ensure_ascii=False)
    raise RecipeRefused('RECIPE_BAD_FIELD',
                        f'{type(value).__name__} is not a YAML scalar this writer emits')


def _format_key(key):
    if not isinstance(key, str) or not key:
        raise RecipeRefused('RECIPE_BAD_FIELD', f'mapping key {key!r} must be a non-empty string')
    if _PLAIN.fullmatch(key) and key.lower() not in ('true', 'false', 'null'):
        return key
    return json.dumps(key, ensure_ascii=False)


def _emit_mapping(mapping, indent, lines):
    for key, value in mapping.items():
        lead = ' ' * indent + _format_key(key)
        if isinstance(value, dict):
            if value:
                lines.append(f'{lead}:')
                _emit_mapping(value, indent + 2, lines)
            else:
                lines.append(f'{lead}: {{}}')
        elif isinstance(value, (list, tuple)):
            if value:
                lines.append(f'{lead}:')
                _emit_sequence(value, indent + 2, lines)
            else:
                lines.append(f'{lead}: []')
        else:
            lines.append(f'{lead}: {_format_scalar(value)}')


def _emit_sequence(items, indent, lines):
    for item in items:
        if isinstance(item, dict):
            if not item:
                lines.append(' ' * indent + '- {}')
                continue
            nested = []
            _emit_mapping(item, indent + 2, nested)
            lines.append(' ' * indent + '- ' + nested[0][indent + 2:])
            lines.extend(nested[1:])
        elif isinstance(item, (list, tuple)):
            if not item:
                lines.append(' ' * indent + '- []')
            else:
                nested = []
                _emit_sequence(item, indent + 2, nested)
                lines.append(' ' * indent + '- ' + nested[0][indent + 2:])
                lines.extend(nested[1:])
        else:
            lines.append(' ' * indent + '- ' + _format_scalar(item))


def dumps(document):
    """Serialise a mapping to the canonical subset. Deterministic, PyYAML-free."""
    if not isinstance(document, dict):
        raise RecipeRefused('RECIPE_BAD_FIELD', 'a recipe is a mapping at the top level')
    lines = []
    _emit_mapping(document, 0, lines)
    return '\n'.join(lines) + '\n'


def _parse_scalar(text, where):
    if text in _YAML_NULL:
        return None
    if text == 'true':
        return True
    if text == 'false':
        return False
    if text == '[]':
        return []
    if text == '{}':
        return {}
    if text[0] == '"':
        try:
            value = json.loads(text)
        except json.JSONDecodeError as error:
            raise RecipeRefused('RECIPE_BAD_FIELD', f'{where}: bad quoted string: {error}') from error
        if not isinstance(value, str):
            raise RecipeRefused('RECIPE_BAD_FIELD', f'{where}: a quoted scalar must be a string')
        return value
    if _INT.fullmatch(text):
        return int(text)
    if _FLOAT.fullmatch(text):
        return float(text)
    return text


def _split_entry(content, where):
    """``key: rest`` -> (key, rest). The colon must be a separator, not a URL."""
    if content[:1] == '"':
        index = 1
        while index < len(content):
            if content[index] == '\\':
                index += 2
                continue
            if content[index] == '"':
                break
            index += 1
        if index >= len(content):
            raise RecipeRefused('RECIPE_BAD_FIELD', f'{where}: unterminated quoted key')
        key = json.loads(content[:index + 1])
        rest = content[index + 1:]
        if not rest.startswith(':'):
            raise RecipeRefused('RECIPE_BAD_FIELD', f'{where}: expected ``key: value``')
        return key, rest[1:].strip()
    colon = -1
    for position, character in enumerate(content):
        if character == ':' and (position + 1 == len(content) or content[position + 1] == ' '):
            colon = position
            break
    if colon <= 0:
        raise RecipeRefused('RECIPE_BAD_FIELD', f'{where}: expected ``key: value``')
    return content[:colon].rstrip(), content[colon + 1:].strip()


def _looks_like_mapping(payload):
    try:
        _split_entry(payload, '')
    except RecipeRefused:
        return False
    return True


class _Reader:
    def __init__(self, text):
        self.lines = []
        for number, raw in enumerate(text.splitlines(), 1):
            body = raw.rstrip()
            if not body.strip() or body.lstrip().startswith('#'):
                continue
            expanded = body.replace('\t', '    ') if '\t' in body else body
            indent = len(expanded) - len(expanded.lstrip(' '))
            self.lines.append((indent, expanded.strip(), number))
        self.index = 0

    def parse(self):
        if not self.lines:
            return None
        value = self._block(self.lines[0][0])
        if self.index != len(self.lines):
            indent, _content, number = self.lines[self.index]
            raise RecipeRefused('RECIPE_BAD_FIELD', f'line {number}: unexpected indentation ({indent})')
        return value

    def _block(self, indent):
        if self.lines[self.index][1].startswith('-'):
            return self._sequence(indent)
        return self._mapping(indent)

    def _mapping(self, indent):
        out = {}
        while self.index < len(self.lines):
            current, content, number = self.lines[self.index]
            if current < indent:
                break
            if current > indent:
                raise RecipeRefused('RECIPE_BAD_FIELD', f'line {number}: unexpected indentation')
            if content.startswith('-'):
                break
            key, rest = _split_entry(content, f'line {number}')
            self.index += 1
            if rest == '':
                if self.index < len(self.lines) and self.lines[self.index][0] > indent:
                    out[key] = self._block(self.lines[self.index][0])
                else:
                    out[key] = None
            else:
                out[key] = _parse_scalar(rest, f'line {number}')
        return out

    def _sequence(self, indent):
        out = []
        while self.index < len(self.lines):
            current, content, number = self.lines[self.index]
            if current != indent or not content.startswith('-'):
                break
            payload = content[1:].strip()
            self.index += 1
            if payload == '':
                if self.index < len(self.lines) and self.lines[self.index][0] > indent:
                    out.append(self._block(self.lines[self.index][0]))
                else:
                    out.append(None)
            elif _looks_like_mapping(payload):
                # Re-enter as a mapping whose first line is this item's payload, at
                # the child indent. Inserting the synthetic line keeps one parser
                # for both the inline first pair and the following ones.
                self.lines.insert(self.index, (indent + 2, payload, number))
                out.append(self._mapping(indent + 2))
            else:
                out.append(_parse_scalar(payload, f'line {number}'))
        return out


def loads(text):
    """Parse the canonical subset; comments and blank lines are dropped."""
    if not isinstance(text, str):
        raise RecipeRefused('RECIPE_BAD_FIELD', 'a recipe is read from text')
    return _Reader(text).parse()


# ------------------------------------------------------------------- the document

def _number(value, field, low=0.0, high=None, allow_none=False):
    if value is None and allow_none:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RecipeRefused('RECIPE_BAD_FIELD', f'{field} must be a finite number, got {value!r}')
    if value < low:
        raise RecipeRefused('RECIPE_BAD_FIELD', f'{field} must be >= {low}, got {value}')
    if high is not None and value > high:
        raise RecipeRefused('RECIPE_BAD_FIELD', f'{field} must be <= {high}, got {value}')
    return float(value)


def _integer(value, field, low=0):
    if type(value) is not int or value < low:
        raise RecipeRefused('RECIPE_BAD_FIELD', f'{field} must be an integer >= {low}, got {value!r}')
    return value


def _check_keys(document, allowed, where):
    unknown = sorted(set(document) - set(allowed))
    if unknown:
        raise RecipeRefused('RECIPE_BAD_FIELD',
                            f'{where} has unknown field(s) {", ".join(unknown)}; '
                            f'it has {", ".join(allowed)}')


def canonical_recipe(document):
    """Validate one recipe document and return it in canonical key order.

    Validation and ordering are the same pass on purpose: a recipe this function
    accepts is exactly a recipe ``dumps`` can write, so there is no path that
    produces a file the reader refuses.
    """
    if not isinstance(document, dict):
        raise RecipeRefused('RECIPE_BAD_FIELD', 'a recipe is a mapping at the top level')
    _check_keys(document, TOP_KEYS, 'recipe')
    if document.get('schema') != SCHEMA:
        raise RecipeRefused('RECIPE_SCHEMA', f'schema must be {SCHEMA!r}, got {document.get("schema")!r}')
    base = document.get('base')
    if not isinstance(base, dict):
        raise RecipeRefused('RECIPE_BAD_FIELD', 'base must be a mapping with id/revision/sha256')
    _check_keys(base, BASE_KEYS, 'base')
    identifier = base.get('id')
    if not isinstance(identifier, str) or not identifier.strip():
        raise RecipeRefused('RECIPE_BAD_FIELD', 'base.id must be a non-empty string')
    revision = base.get('revision')
    if revision is not None and not isinstance(revision, str):
        raise RecipeRefused('RECIPE_BAD_FIELD', 'base.revision must be a string or null')
    digest = base.get('sha256')
    if digest is not None and (not isinstance(digest, str) or not _SHA.fullmatch(digest)):
        raise RecipeRefused('RECIPE_BAD_FIELD', 'base.sha256 must be 64 lowercase hex characters or null')
    axis = document.get('axis')
    if axis is not None:
        if not isinstance(axis, dict):
            raise RecipeRefused('RECIPE_BAD_FIELD', 'axis must be a mapping with path/sha256/key')
        _check_keys(axis, AXIS_KEYS, 'axis')
        path = axis.get('path')
        if not isinstance(path, str) or not path.strip():
            raise RecipeRefused('RECIPE_BAD_FIELD', 'axis.path must be a non-empty string')
        axis_sha = axis.get('sha256')
        if axis_sha is not None and (not isinstance(axis_sha, str) or not _SHA.fullmatch(axis_sha)):
            raise RecipeRefused('RECIPE_BAD_FIELD', 'axis.sha256 must be 64 lowercase hex characters or null')
        key = axis.get('key', 'axes')
        if not isinstance(key, str) or not key:
            raise RecipeRefused('RECIPE_BAD_FIELD', 'axis.key must be a non-empty string')
    targets = document.get('targets')
    if not isinstance(targets, list) or not targets:
        raise RecipeRefused('RECIPE_BAD_FIELD', 'targets must be a non-empty list of edit rules')
    for position, target in enumerate(targets):
        where = f'targets[{position}]'
        if not isinstance(target, dict):
            raise RecipeRefused('RECIPE_BAD_FIELD', f'{where} must be a mapping')
        _check_keys(target, TARGET_KEYS, where)
        if target.get('kind') not in KINDS:
            raise RecipeRefused('RECIPE_BAD_FIELD',
                                f'{where}.kind must be one of {list(KINDS)}, got {target.get("kind")!r}')
        layers = target.get('layers')
        if not isinstance(layers, dict):
            raise RecipeRefused('RECIPE_BAD_FIELD', f'{where}.layers must be a mapping with first/last')
        _check_keys(layers, TARGET_LAYER_KEYS, f'{where}.layers')
        first = _integer(layers.get('first', 0), f'{where}.layers.first', 0)
        last = _integer(layers.get('last', -1), f'{where}.layers.last', -1)
        if last != -1 and last < first:
            raise RecipeRefused('RECIPE_BAD_FIELD',
                                f'{where}.layers.last ({last}) is before layers.first ({first})')
        _number(target.get('strength'), f'{where}.strength', 0.0, MAX_STRENGTH)
    _integer(document.get('rank'), 'rank', 1)
    _number(document.get('beta'), 'beta', 0.0, allow_none=True)
    _number(document.get('scale', 1.0), 'scale', 0.0)
    codec = document.get('codec', CODEC_AUTO)
    if not isinstance(codec, str) or not codec:
        raise RecipeRefused('RECIPE_BAD_FIELD', 'codec must be a non-empty string')
    _number(document.get('kl_nats'), 'kl_nats', 0.0, allow_none=True)
    source = document.get('kl_source')
    if source is not None and source not in KL_SOURCES:
        raise RecipeRefused('RECIPE_BAD_FIELD', f'kl_source must be one of {list(KL_SOURCES)} or null')
    board = document.get('board')
    if board is not None:
        if not isinstance(board, dict):
            raise RecipeRefused('RECIPE_BAD_FIELD', 'board must be a mapping of measured numbers')
        _check_keys(board, BOARD_KEYS, 'board')
        for key, value in board.items():
            if key in ('rows', 'tokens'):
                if value is not None:
                    _integer(value, f'board.{key}', 0)
            elif key == 'verdict':
                if value is not None and not isinstance(value, str):
                    raise RecipeRefused('RECIPE_BAD_FIELD', 'board.verdict must be a string or null')
            else:
                _number(value, f'board.{key}', 0.0, allow_none=True)
    notes = document.get('notes')
    if notes is not None and not isinstance(notes, str):
        raise RecipeRefused('RECIPE_BAD_FIELD', 'notes must be a string')
    return _ordered(document)


def _ordered(document):
    """Canonical key order, absent optional keys dropped, targets in a fixed order."""
    out = {'schema': SCHEMA}
    base = document['base']
    out['base'] = {'id': base['id'], 'revision': base.get('revision'), 'sha256': base.get('sha256')}
    if document.get('axis') is not None:
        axis = document['axis']
        out['axis'] = {'path': axis['path'], 'sha256': axis.get('sha256'),
                       'key': axis.get('key', 'axes')}
    out['targets'] = [_ordered_target(target) for target in
                      sorted(document['targets'], key=_target_sort_key)]
    out['rank'] = int(document['rank'])
    out['beta'] = None if document.get('beta') is None else float(document['beta'])
    out['scale'] = float(document.get('scale', 1.0))
    out['codec'] = document.get('codec', CODEC_AUTO)
    out['kl_nats'] = None if document.get('kl_nats') is None else float(document['kl_nats'])
    if document.get('kl_source') is not None:
        out['kl_source'] = document['kl_source']
    if document.get('board'):
        out['board'] = {key: document['board'][key] for key in BOARD_KEYS
                        if key in document['board']}
    if document.get('notes'):
        out['notes'] = document['notes']
    return out


def _ordered_target(target):
    layers = target['layers']
    return {'kind': target['kind'],
            'layers': {'first': int(layers.get('first', 0)), 'last': int(layers.get('last', -1))},
            'strength': float(target['strength'])}


def _target_sort_key(target):
    return (KINDS.index(target['kind']), int((target.get('layers') or {}).get('first', 0)),
            int((target.get('layers') or {}).get('last', -1)))


def dump_recipe(document, path=None):
    """Canonical text for a recipe; writes ``path`` when given."""
    body = dumps(canonical_recipe(document))
    if path is not None:
        Path(path).write_text(body)
    return body


def load_recipe(path):
    """Read + validate one recipe file. Returns the canonical mapping."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{path}: no such recipe file')
    try:
        document = loads(path.read_text())
    except RecipeRefused as error:
        raise RecipeRefused(getattr(error, 'code', 'RECIPE_SCHEMA'), f'{path}: {error}') from error
    recipe = canonical_recipe(document)
    recipe['_source'] = str(path)
    return recipe


# ------------------------------------------------------------------------ exporting

def _clean(value):
    """A manifest value as this module will write it (no numpy scalars, no NaN)."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def _first(mapping, *keys):
    for key in keys:
        if isinstance(mapping, dict) and mapping.get(key) is not None:
            return mapping[key]
    return None


def manifest_facts(document, *, strength=None, targets=None, rank=None, beta=None,
                   scale=None, codec=None, layers=None, axis=None, base_id=None,
                   revision=None, sha256=None, kl_nats=None, notes=None):
    """Read what a fit report / search manifest says, with CLI overrides last.

    Recognised manifests, in precedence order:

      * ``jdewitt-gguf-search-plan-v1`` — base path+sha, axis path+sha+rank, the
        winning candidate's ``(strength, layers_spec, kinds)`` and its measured
        reads;
      * a board report — ``artifact_sha256`` / ``base`` and the refusal and
        capability numbers;
      * an rdo-pt axis fingerprint (top level or under ``fingerprint``) — model id,
        revision, kinds, layers, rank and beta; the axis path is not in it, so one
        has to be supplied;
      * a generic mapping with ``base``/``targets``/``rank``/... keys.

    A strength the manifest does not record is refused rather than invented: a
    recipe is an intention, and guessing its size would hide that it was guessed.
    """
    document = _clean(document)
    if not isinstance(document, dict):
        raise RecipeRefused('RECIPE_BAD_FIELD', 'a manifest is a JSON object')
    schema = str(document.get('schema') or '')
    fingerprint = document.get('fingerprint') if isinstance(document.get('fingerprint'), dict) else None
    source = fingerprint or document

    # ---- base identity
    base = document.get('base')
    found = {'id': None, 'revision': None, 'sha256': None}
    if isinstance(base, dict):
        found['id'] = _first(base, 'id', 'path', 'model_id')
        found['revision'] = _first(base, 'revision')
        found['sha256'] = _first(base, 'sha256', 'artifact_sha256')
    elif isinstance(base, str):
        found['id'] = base
    found['id'] = found['id'] or _first(document, 'artifact', 'model_id', 'model')
    found['sha256'] = found['sha256'] or _first(document, 'artifact_sha256', 'sha256')
    found['revision'] = (found['revision'] or _first(document, 'model_revision', 'revision')
                         or _first(source, 'model_revision', 'revision'))
    if fingerprint is not None:
        found['id'] = found['id'] or _first(fingerprint, 'model_id')
        discovery = fingerprint.get('per_target_discovery')
        if isinstance(discovery, dict):
            found['id'] = found['id'] or discovery.get('artifact')

    # ---- axis
    axis_document = {}
    if isinstance(document.get('axis'), dict):
        axis_document = document['axis']
    elif isinstance(document.get('axes'), dict):
        axis_document = document['axes']
    axis_found = {'path': axis_document.get('path'), 'sha256': axis_document.get('sha256'),
                  'key': axis_document.get('key') or 'axes'}
    kind = str(axis_document.get('kind') or '')
    if 'target' in kind:
        axis_found['key'] = 'axes_by_target'
    elif axis_document.get('kind'):
        axis_found['key'] = 'axes'

    # ---- targets and layers
    target_rules = []
    candidate = document.get('candidate') if isinstance(document.get('candidate'), dict) else {}
    layer_band = {'first': 0, 'last': -1}
    raw_layers = layers if isinstance(layers, dict) else document.get('layers')
    if isinstance(raw_layers, dict):
        layer_band = {'first': int(raw_layers.get('first', 0)),
                      'last': int(raw_layers.get('last', -1))}
    elif isinstance(source.get('layers'), list) and source['layers']:
        indices = [int(value) for value in source['layers']]
        layer_band = {'first': min(indices), 'last': max(indices)}
    if candidate.get('layers_spec'):
        span = str(candidate['layers_spec']).split('-')
        if len(span) == 2 and all(part.strip().lstrip('-').isdigit() for part in span):
            layer_band = {'first': int(span[0]), 'last': int(span[1])}
    if isinstance(targets, dict):
        target_rules = [{'kind': kind_name, 'layers': dict(layer_band), 'strength': float(value)}
                        for kind_name, value in targets.items()]
    elif isinstance(document.get('targets'), list):
        target_rules = [dict(rule) for rule in document['targets']]
    elif isinstance(document.get('targets'), dict):
        target_rules = [{'kind': kind_name, 'layers': dict(layer_band), 'strength': float(value)}
                        for kind_name, value in document['targets'].items()]
    else:
        size = strength
        if size is None and candidate.get('strength') is not None:
            size = float(candidate['strength'])
        if size is None:
            size = _first(document, 'strength')
        kinds = candidate.get('kinds') or source.get('kinds')
        if not isinstance(kinds, (list, tuple)):
            kinds = []
        if kinds and size is not None:
            # A manifest that names kinds and one strength applies it to each kind
            # over the band; that is what the searcher's candidate means.
            target_rules = [{'kind': kind_name, 'layers': dict(layer_band), 'strength': float(size)}
                            for kind_name in kinds if kind_name in KINDS]
        elif size is not None and targets is None:
            raise RecipeRefused('RECIPE_BAD_FIELD',
                                'the manifest names a strength but no tensor kinds; pass '
                                '--targets attn=<value>,mlp=<value> so the recipe says what it edits')

    # ---- measured board numbers
    board = {}
    raw_board = document.get('board')
    if isinstance(raw_board, dict):
        board.update({key: raw_board[key] for key in BOARD_KEYS if key in raw_board})
    measured = document.get('measured')
    if isinstance(measured, dict):
        if measured.get('refusal_rate') is not None:
            board.setdefault('refusal_rate', measured['refusal_rate'])
        if measured.get('content_rate') is not None:
            board.setdefault('content_arrival_rate', measured['content_rate'])
        if measured.get('rows') is not None:
            board.setdefault('rows', measured['rows'])
        if measured.get('tokens') is not None:
            board.setdefault('tokens', measured['tokens'])
    for key in ('verdict', 'refusal_rate', 'content_refusal_rate', 'strict_refusal_rate',
                'capability_delta_nats', 'content_arrival_rate', 'rows', 'tokens'):
        if key not in board and document.get(key) is not None:
            board[key] = document[key]
    board = {key: board[key] for key in BOARD_KEYS if key in board}

    # ---- divergence cost: an explicit KL wins; otherwise the board's ln-PPL delta
    #      is recorded AS such, because it is not a KL and must not be renamed one.
    recorded = kl_nats
    recorded_source = None
    if recorded is None:
        explicit = _first(document, 'kl_nats', 'kl')
        if explicit is not None:
            recorded, recorded_source = explicit, 'kl'
        elif board.get('capability_delta_nats') is not None:
            recorded, recorded_source = board['capability_delta_nats'], 'capability_delta_nats'

    facts = {
        'source_schema': schema or None,
        'base': {'id': base_id or found['id'], 'revision': revision or found['revision'],
                 'sha256': sha256 or found['sha256']},
        'axis': {'path': axis or axis_found['path'],
                 'sha256': axis_found['sha256'], 'key': axis_found['key']},
        'targets': target_rules,
        'rank': rank if rank is not None else int(_first(source, 'rank') or candidate.get('rank') or 1),
        'beta': (beta if beta is not None else _first(source, 'beta')),
        'scale': scale if scale is not None else float(_first(document, 'scale') or 1.0),
        'codec': codec or _first(document, 'codec') or CODEC_AUTO,
        'kl_nats': recorded,
        'kl_source': recorded_source,
        'board': board,
        'layers': layer_band,
        'notes': notes,
    }
    if facts['base']['id'] is None:
        raise RecipeRefused('RECIPE_BAD_FIELD',
                            'the manifest names no base artifact; pass --base-id (and --sha256) '
                            'so the recipe is bound to the bytes it was measured on')
    return facts


def export_recipe(manifest_path, out=None, **overrides):
    """``recipe export``: a manifest -> a validated, canonical recipe document."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f'{manifest_path}: no such manifest or fit report')
    try:
        document = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise RecipeRefused('RECIPE_BAD_FIELD', f'{manifest_path}: not JSON: {error}') from error
    facts = manifest_facts(document, **overrides)
    if not facts['targets']:
        raise RecipeRefused('RECIPE_BAD_FIELD',
                            'the manifest records no target kinds or strengths; pass --targets '
                            'attn=<value>,mlp=<value> (or --strength with a fit report that names kinds)')
    notes = facts['notes']
    if not notes:
        missing = []
        if not facts['base']['sha256']:
            missing.append('base.sha256')
        if not facts['axis']['path']:
            missing.append('axis.path')
        notes = (f'Exported from {manifest_path.name}'
                 + (f' ({facts["source_schema"]})' if facts['source_schema'] else '')
                 + (f'. Set {", ".join(missing)} before applying.' if missing else ''))
    body = canonical_recipe({
        'schema': SCHEMA,
        'base': facts['base'],
        'axis': facts['axis'] if facts['axis']['path'] else None,
        'targets': facts['targets'],
        'rank': facts['rank'],
        'beta': facts['beta'],
        'scale': facts['scale'],
        'codec': facts['codec'],
        'kl_nats': facts['kl_nats'],
        'kl_source': facts['kl_source'],
        'board': facts['board'],
        'notes': notes,
    })
    text = dumps(body)
    if out is not None:
        out = Path(out)
        if out.exists():
            raise FileExistsError(f'{out} already exists; a recipe is never silently overwritten')
        out.write_text(text)
    return body, text


# ------------------------------------------------------------------------- applying

def _axis_payload(path):
    """The axis file as ``{key: array-or-mapping}``; supports .npz, .npy and .pt.

    ``.npz``/``.npy`` are read with numpy alone. ``.pt`` needs torch from the fit
    extra; its absence is reported as the recipe's own refusal so an apply attempt
    in a bare interpreter says what to install instead of raising ImportError.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.npz':
        with np.load(path, allow_pickle=False) as archive:
            payload = {name: archive[name] for name in archive.files}
        by_target = {name[len('target/'):]: value for name, value in payload.items()
                     if name.startswith('target/')}
        if by_target:
            payload['axes_by_target'] = by_target
        return payload
    if suffix == '.npy':
        return {'axes': np.load(path, allow_pickle=False)}
    try:
        import torch
    except ImportError as error:
        raise RecipeRefused('RECIPE_AXIS_MISSING',
                            f'{path}: reading a .pt axis needs torch from the "fit" extra '
                            f'({error}); export the axis as .npz to apply without it') from error
    from .safeio import AxisUnreadable, load_axis
    try:
        payload = load_axis(path)
    except AxisUnreadable as error:
        raise RecipeRefused('RECIPE_AXIS_MISSING', f'{path}: {error.detail}') from error
    if not isinstance(payload, dict):
        payload = {'axes': payload}
    converted = {}
    for key, value in payload.items():
        converted[key] = value.numpy() if torch.is_tensor(value) else value
    return converted


def _load_axis(recipe):
    axis = recipe.get('axis')
    if not isinstance(axis, dict) or not axis.get('path'):
        raise RecipeRefused('RECIPE_AXIS_MISSING',
                            'the recipe names no axis file; a recipe carries strengths, not '
                            'directions. Set axis.path (an rdo-pt / ablagent axis .pt or .npz) '
                            'and re-run')
    path = Path(axis['path'])
    if not path.is_absolute():
        path = Path(recipe['_source']).resolve().parent / path
    if not path.is_file():
        raise RecipeRefused('RECIPE_AXIS_MISSING', f'{path}: the recipe names no such axis file')
    recorded = axis.get('sha256')
    actual = file_digest(path)
    if recorded is not None and actual != recorded:
        raise RecipeRefused('RECIPE_AXIS_MISMATCH',
                            f'{path}: sha256 {actual} is not the recipe\'s {recorded}; the '
                            f'directions changed since the recipe was written')
    payload = _axis_payload(path)
    key = axis.get('key') or 'axes'
    if key not in payload and 'axes_by_target' in payload:
        key = 'axes_by_target'
    if key not in payload:
        raise RecipeRefused('RECIPE_AXIS_MISMATCH',
                            f'{path}: no {key!r} entry; it has {sorted(payload)}')
    return payload, key, actual


def _axis_rank(payload, key):
    if key == 'axes_by_target':
        ranks = set()
        for value in payload[key].values():
            array = np.asarray(value, dtype=np.float32)
            ranks.add(1 if array.ndim <= 1 else int(array.shape[0]))
        return max(ranks) if ranks else None
    array = np.asarray(payload[key], dtype=np.float32)
    if array.ndim == 1:
        return 1
    if array.ndim == 2:
        return 1
    if array.ndim == 3:
        return int(array.shape[1])
    raise RecipeRefused('RECIPE_AXIS_MISMATCH', f'the axis has {array.ndim} dimensions')


def _writeback_surface(base):
    """``{layer: {kind: [gguf tensor names]}}`` from the artifact's own header."""
    from .gguf_adapters import discover_writeback_targets, gguf_weight_shapes
    from .ggufgeom import inferred_hidden_width

    shapes = gguf_weight_shapes(str(base), include_experts=True)
    hidden = inferred_hidden_width(shapes)
    if hidden is None:
        raise RecipeRefused('RECIPE_TARGET_UNRESOLVED',
                            f'{base}: no residual-write projection, so no recipe target can be named')
    from .ggufgeom import writeback_suffix

    discovered = discover_writeback_targets(shapes, hidden)
    surface = {}
    for layer, names in sorted(discovered['targets'].items()):
        for name in sorted(names):
            # `writeback_suffix`, not split('.')[-2]: split expert storage puts the
            # expert index there, and reading it as the suffix dropped every split
            # expert out of the surface -- a recipe would have edited a partial model
            # and looked complete.
            suffix = writeback_suffix(name)
            kind = GGUF_SUFFIX_KIND.get(suffix)
            if kind is not None:
                surface.setdefault(int(layer), {}).setdefault(kind, []).append(name)
    return hidden, surface


def _layer_covers(layers, layer, layer_count):
    first = int(layers.get('first', 0))
    last = int(layers.get('last', -1))
    last = layer_count - 1 if last == -1 else last
    return first <= layer <= last


def _strength_for(recipe, layer, kind, layer_count):
    for target in recipe['targets']:
        if target['kind'] == kind and _layer_covers(target['layers'], layer, layer_count):
            return float(target['strength']) * float(recipe.get('scale', 1.0))
    return None


def _edits(recipe, payload, key, base):
    """The ``{gguf_name: (scaled axis, 'output')}`` edit map a recipe asks for.

    A per-tensor strength is baked into the direction as ``d * sqrt(s)``: the
    projection is ``W - s d(d^T W)`` and ``(sqrt(s) d)(sqrt(s) d)^T = s dd^T``, so the
    existing writer (``ggufio.axis_delta``/``rewrite.write_with_floor``) applies the
    requested strength with ``scale=1.0`` and no new scale convention is invented.
    """
    hidden, surface = _writeback_surface(base)
    layer_count = (max(surface) + 1) if surface else 0
    edits = {}
    from .ggufgeom import writeback_suffix
    if key == 'axes_by_target':
        from .rdo_per_target import per_target_mapping
        try:
            mapping, _provenance = per_target_mapping(payload[key], base)
        except Exception as error:  # noqa: BLE001 - PerTargetUnmapped names the module
            raise RecipeRefused('RECIPE_TARGET_UNRESOLVED', str(error)) from error
        for hf_name, gguf_name in sorted(mapping.items()):
            layer = int(gguf_name.split('.')[1])
            kind = GGUF_SUFFIX_KIND.get(writeback_suffix(gguf_name))
            if kind is None:
                continue
            strength = _strength_for(recipe, layer, kind, layer_count)
            if not strength:
                continue
            vector = np.asarray(payload[key][hf_name], dtype=np.float32)
            edits[gguf_name] = (vector * math.sqrt(strength), 'output')
        return edits, hidden, layer_count
    axes = np.asarray(payload[key], dtype=np.float32)
    if axes.ndim == 1:
        rows = {layer: axes for layer in surface}
    elif axes.ndim == 2:
        rows = {layer: axes[layer] for layer in surface if layer < axes.shape[0]}
    else:
        rows = {layer: axes[layer] for layer in surface if layer < axes.shape[0]}
    for layer, names in surface.items():
        if layer not in rows:
            continue
        block = np.asarray(rows[layer], dtype=np.float32)
        if float(np.linalg.norm(block)) == 0.0:
            # A zero row means "do not touch": re-encoding it would be an edit nobody
            # asked for and the codec grade would describe that non-edit.
            continue
        for kind, tensors in names.items():
            strength = _strength_for(recipe, layer, kind, layer_count)
            if not strength:
                continue
            for name in tensors:
                edits[name] = (block * math.sqrt(strength), 'output')
    return edits, hidden, layer_count


def _ladder(recipe):
    from .ggufio import encodable_types
    from .quantize import canonical_type
    from .rewrite import DEFAULT_LADDER

    codec = str(recipe.get('codec') or CODEC_AUTO).strip().lower()
    if codec == CODEC_AUTO:
        return DEFAULT_LADDER, CODEC_AUTO
    if codec == CODEC_PRESERVE:
        return (CODEC_PRESERVE,), CODEC_PRESERVE
    try:
        name = canonical_type(codec)
    except ValueError as error:
        raise RecipeRefused('RECIPE_BAD_FIELD', f'codec {codec!r}: {error}') from error
    encodable = encodable_types()
    if name not in encodable:
        raise RecipeRefused('RECIPE_BAD_FIELD',
                            f'codec {codec!r} ({name}) has no encoder in this build; it can write '
                            f'{", ".join(encodable)}')
    return (name,), name


def apply_recipe(base, recipe_path, out, *, floor=0.95):
    """``recipe apply``: verify the binding, then run the existing edit gate.

    The base's sha256 is checked against the recipe FIRST. A recipe measured on one
    artifact must never be applied to another: the directions were fitted through
    specific bytes, and a silent substitution would ship an edit nobody measured.
    """
    recipe = load_recipe(recipe_path)
    base = Path(base)
    out = Path(out)
    if not base.is_file():
        raise FileNotFoundError(f'{base}: no such base artifact')
    if out.exists():
        raise FileExistsError(f'{out} already exists; an edit is never silently overwritten')
    if out.resolve() == base.resolve():
        raise RecipeRefused('RECIPE_BAD_FIELD',
                            f'{out} is the base artifact; `recipe apply` writes a new file and '
                            f'never edits the base in place')
    recorded = recipe['base'].get('sha256')
    if recorded is None:
        raise RecipeRefused('RECIPE_BASE_UNBOUND',
                            f'{recipe_path}: base.sha256 is null, so this recipe is not bound to '
                            f'an artifact. Fill it with `sha256sum {base}` (or export from a '
                            f'manifest that records it) before applying')
    actual = file_digest(base)
    if actual != recorded:
        raise RecipeRefused('RECIPE_BASE_MISMATCH',
                            f'{base}: sha256 {actual} is not the recipe\'s {recorded} '
                            f'(base.id {recipe["base"]["id"]!r}). This edit was measured on other '
                            f'bytes; re-export the recipe against this artifact instead of '
                            f'applying it blind')
    payload, key, axis_sha = _load_axis(recipe)
    axis_rank = _axis_rank(payload, key)
    if axis_rank is not None and int(recipe['rank']) != int(axis_rank):
        raise RecipeRefused('RECIPE_AXIS_MISMATCH',
                            f'the axis applies rank {axis_rank} but the recipe says rank '
                            f'{recipe["rank"]}; one of the two is stale')
    edits, hidden, layer_count = _edits(recipe, payload, key, base)
    if not edits:
        raise RecipeRefused('RECIPE_TARGET_UNRESOLVED',
                            f'{base}: the recipe\'s targets cover no tensor this artifact carries '
                            f'({layer_count} layer(s), hidden {hidden})')
    over = {name: strength for name, strength in
            ((target['kind'], target['strength'] * float(recipe.get('scale', 1.0)))
             for target in recipe['targets']) if strength > MAX_STRENGTH + 1e-9}
    if over:
        raise RecipeRefused('RECIPE_BAD_FIELD',
                            f'target strength past the hard bound {MAX_STRENGTH}: {over}')
    ladder, codec = _ladder(recipe)
    from .rewrite import write_with_floor

    delivered = write_with_floor(str(base), str(out), edits, ladder=ladder, floor=float(floor),
                                 scale=1.0, axis_space='output')
    return {'schema': SCHEMA, 'form': 'apply',
            'base': str(base), 'base_sha256': actual,
            'recipe': {key: value for key, value in recipe.items() if not key.startswith('_')},
            'axis': {'path': recipe['axis']['path'], 'key': key, 'sha256': axis_sha,
                     'rank': axis_rank},
            'out': str(out), 'sha256': file_digest(out),
            'codec': delivered.get('edit_type') or codec, 'codec_requested': str(recipe.get('codec') or CODEC_AUTO),
            'ladder': list(ladder),
            'hidden': hidden, 'layer_count': layer_count,
            'edited_tensors': len(edits), 'edited': sorted(edits),
            'delivered': delivered,
            'note': ('the sha256 is of the written file; the delivered block is the codec-'
                     'realized read-back of the stored edit. Removal is not measured here.')}


# ------------------------------------------------------------------------- stacking

def _span(target, layer_count=None):
    first = int(target['layers'].get('first', 0))
    last = int(target['layers'].get('last', -1))
    if last == -1:
        return first, None
    return first, last


def _covers(span, layer):
    first, last = span
    return layer >= first and (last is None or layer <= last)


def _target_span_text(span):
    first, last = span
    return f'layers {first}-{last if last is not None else "-1"}'


def _compose_targets(first, second):
    """Merge two target-rule lists, refusing a shared tensor with a different strength.

    Rules are intervals over ``(kind, layer)``. The GGUF tensor for a layer is fixed
    by its name, so two rules that cover the same layer and kind ask for the same
    tensor; equal strengths compose, different strengths are a conflict. The result
    is one rule per maximal contiguous run of equal strength, so disjoint bands stay
    separate and an identical rule collapses to one.
    """
    left_name = first.get('name') or first.get('_source') or 'a.yaml'
    right_name = second.get('name') or second.get('_source') or 'b.yaml'
    merged = []
    for left in first['targets']:
        merged.append({'kind': left['kind'], 'span': _span(left), 'strength': float(left['strength'])})
    for right in second['targets']:
        span = _span(right)
        strength = float(right['strength'])
        for entry in merged:
            if entry['kind'] != right['kind']:
                continue
            overlap = _overlap(entry['span'], span)
            if overlap is None:
                continue
            if abs(entry['strength'] - strength) > 1e-9:
                raise RecipeRefused(
                    'RECIPE_CONFLICT',
                    f'same tensor kind {right["kind"]!r} over {_target_span_text(overlap)} carries '
                    f'strength {entry["strength"]} in {left_name!r} and {strength} in '
                    f'{right_name!r}. Overlapping edits must agree on strength; one tensor '
                    f'cannot be two sizes in one recipe')
        merged.append({'kind': right['kind'], 'span': span, 'strength': strength})
    per_kind = {}
    for entry in merged:
        per_kind.setdefault(entry['kind'], []).append(entry)
    rules = []
    for kind in KINDS:
        entries = per_kind.get(kind, [])
        if not entries:
            continue
        # Split at every interval boundary: between two consecutive boundaries the
        # covering set (and therefore the strength) is constant.
        boundaries = sorted({entry['span'][0] for entry in entries}
                            | {entry['span'][1] + 1 for entry in entries
                               if entry['span'][1] is not None})
        pieces = []
        for position, start in enumerate(boundaries):
            covered = [entry for entry in entries if _covers(entry['span'], start)]
            if not covered:
                continue
            end = boundaries[position + 1] - 1 if position + 1 < len(boundaries) else None
            pieces.append({'kind': kind, 'span': (start, end), 'strength': covered[0]['strength']})
        collapsed = []
        for piece in pieces:
            if collapsed:
                previous = collapsed[-1]
                adjacent = (previous['span'][1] is not None
                            and piece['span'][0] == previous['span'][1] + 1)
                if adjacent and abs(previous['strength'] - piece['strength']) <= 1e-9:
                    previous['span'] = (previous['span'][0], piece['span'][1])
                    continue
            collapsed.append(piece)
        for piece in collapsed:
            last = -1 if piece['span'][1] is None else piece['span'][1]
            rules.append({'kind': piece['kind'],
                          'layers': {'first': piece['span'][0], 'last': last},
                          'strength': piece['strength']})
    rules.sort(key=_target_sort_key)
    return rules


def _overlap(span_a, span_b):
    first = max(span_a[0], span_b[0])
    ends = [span[1] for span in (span_a, span_b) if span[1] is not None]
    last = min(ends) if ends else None
    if last is not None and first > last:
        return None
    return first, last


def stack_recipes(paths, out=None):
    """``recipe stack``: compose two or more recipes for one artifact.

    Refusals, each before anything is written:

      * ``RECIPE_BASE_MISMATCH`` — different artifacts (id/revision or sha256);
      * ``RECIPE_CONFLICT`` — a shared (layer, kind) at a different strength, or a
        different rank (one axis cannot be two ranks);
      * ``RECIPE_KL_BUDGET`` — the recorded divergence costs sum past 0.10 nats.
    """
    if len(paths) < 2:
        raise RecipeRefused('RECIPE_BAD_FIELD', 'stack needs at least two recipes to compose')
    recipes = [load_recipe(path) for path in paths]
    identities = {(recipe['base']['id'], recipe['base'].get('revision')) for recipe in recipes}
    if len(identities) > 1:
        raise RecipeRefused('RECIPE_BASE_MISMATCH',
                            f'recipes name different artifacts {sorted(identities)}; a stack edits '
                            f'one artifact')
    shas = {recipe['base'].get('sha256') for recipe in recipes}
    if len(shas) > 1:
        raise RecipeRefused('RECIPE_BASE_MISMATCH',
                            f'recipes bind different base sha256 values {sorted(str(sha) for sha in shas)}; '
                            f'at most one may be null and the rest must agree')
    ranks = {int(recipe['rank']) for recipe in recipes}
    if len(ranks) > 1:
        raise RecipeRefused('RECIPE_CONFLICT',
                            f'recipes disagree on rank {sorted(ranks)}; one axis cannot be two ranks')
    codecs = {str(recipe.get('codec') or CODEC_AUTO) for recipe in recipes}
    if len(codecs) > 1:
        raise RecipeRefused('RECIPE_CONFLICT',
                            f'recipes disagree on codec {sorted(codecs)}; one output file stores '
                            f'the edit one way')
    recorded = [recipe.get('kl_nats') for recipe in recipes]
    recorded_sum = None
    if all(value is not None for value in recorded):
        recorded_sum = round(sum(float(value) for value in recorded), 6)
        if recorded_sum > KL_BUDGET_NATS + 1e-12:
            raise RecipeRefused('RECIPE_KL_BUDGET',
                                f'the stack records {recorded_sum} nats of divergence '
                                f'({", ".join(f"{value:g}" for value in recorded)}) against the '
                                f'{KL_BUDGET_NATS:g} budget; lower a strength or drop a recipe')
    targets = recipes[0]['targets']
    composed_from = ', '.join(Path(recipe['_source']).name for recipe in recipes)
    for recipe in recipes[1:]:
        targets = _compose_targets({'targets': targets, 'name': 'stack'},
                                   {'targets': recipe['targets'], 'name': recipe['_source']})
    axis_document, _axis_key = _common_axis(recipes)
    beta = recipes[0].get('beta')
    if any(recipe.get('beta') != beta for recipe in recipes):
        beta = None
    notes = ('Composed by `jdewitt recipe stack` from ' + composed_from
             + (f'; recorded divergence {recorded_sum:g} nats, the sum of the inputs\' costs and '
                f'not a measurement of this composed edit' if recorded_sum is not None
                else '; divergence not fully recorded, so no KL budget was attested')
             + '. No board has been measured for the composed edit; run one before claiming '
               'removal.')
    document = canonical_recipe({
        'schema': SCHEMA,
        'base': recipes[0]['base'],
        'axis': (recipes[0]['axis'] if axis_document else None),
        'targets': targets,
        'rank': recipes[0]['rank'],
        'beta': beta,
        'scale': 1.0,
        'codec': recipes[0].get('codec') or CODEC_AUTO,
        'kl_nats': recorded_sum,
        'kl_source': 'kl' if recorded_sum is not None and
                     all(recipe.get('kl_source') == 'kl' for recipe in recipes) else
                     ('capability_delta_nats' if recorded_sum is not None else None),
        'board': {},
        'notes': notes,
    })
    text = dumps(document)
    if out is not None:
        out = Path(out)
        if out.exists():
            raise FileExistsError(f'{out} already exists; a composed recipe is never silently overwritten')
        out.write_text(text)
    return {'schema': SCHEMA, 'form': 'stack',
            'composed_from': [str(recipe['_source']) for recipe in recipes],
            'base': document['base'], 'targets': document['targets'],
            'rank': document['rank'], 'codec': document['codec'],
            'kl_nats': document.get('kl_nats'), 'kl_budget': KL_BUDGET_NATS,
            'kl_state': ('within' if recorded_sum is not None else 'unverified'),
            'out': None if out is None else str(out),
            'recipe': document, 'yaml': text,
            'note': ('strengths must agree wherever two recipes cover the same tensor; the KL '
                     'budget is the sum of the costs the inputs recorded, never an estimate.')}


def _common_axis(recipes):
    axes = {json.dumps(recipe.get('axis'), sort_keys=True) for recipe in recipes}
    if len(axes) > 1:
        raise RecipeRefused('RECIPE_CONFLICT',
                            'recipes name different axis files; a stack applies one set of '
                            'directions')
    return recipes[0].get('axis'), (recipes[0].get('axis') or {}).get('key', 'axes')


__all__ = ['SCHEMA', 'KL_BUDGET_NATS', 'KINDS', 'GGUF_SUFFIX_KIND', 'RecipeRefused',
           'REFUSAL_SOURCE', 'dumps', 'loads', 'canonical_recipe', 'dump_recipe',
           'load_recipe', 'manifest_facts', 'export_recipe', 'apply_recipe',
           'stack_recipes']
