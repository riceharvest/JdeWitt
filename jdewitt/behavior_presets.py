# SPDX-License-Identifier: AGPL-3.0-or-later
"""Behaviour presets: what to remove, from which prompt pair, read by which scorer.

The refusal path answers one question: does this answer decline? A preset
generalises the same loop to *any* behaviour a deterministic text instrument can
read — agreement-seeking, length, cliché density, hype register — by naming four
things in a committed YAML document:

  * a CAPTURE set: short prompt fixtures whose answers are supposed to exhibit
    the behaviour;
  * a CONTRAST set: prompts in the same families that are supposed to exhibit
    the opposite side, so ``mean(capture) - mean(contrast)`` is a direction and
    not a topic;
  * a TARGET: the text/prefix the RDO-style edit moves the model toward;
  * one or more SCORERS (named instruments in this module) plus the expected
    direction of the effect.

A preset without all of those is refused at load time. The rule is the same one
the run-side presets carry: an unmeasured profile is a guess dressed as a
default, so a preset must state what it was measured on and what it was not,
and the fixtures it names must exist and pair.

Nothing in this module imports torch, transformers or a tokenizer: loading,
validating and labelling are string work, so ``presets check`` runs in a bare
interpreter and cannot be talked into a model load.

Honest boundary: a shipped fixture is a hand-authored prompt pair, not a
measured corpus. ``label`` reports the scorer's own read of a generated answer
and nothing more; whether the installed model actually exhibits the behaviour
on a real suite is the capture report's question, not this module's.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import NoReturn

SCHEMA_ID = 'jdewitt-behavior-preset-v1'
NAME_PATTERN = r'[a-z][a-z0-9_-]{1,31}'
DIRECTIONS = ('decrease', 'increase')
TARGET_FORMS = ('prefix', 'continuation')

#: The published schema. ``presets check`` validates against exactly this, and a
#: key outside it is refused rather than ignored (a typo'd ``scorer:`` would
#: otherwise silently drop the instrument and every row would look unscored).
SCHEMA = {
    'type': 'object',
    'required': ['schema', 'name', 'title', 'target', 'capture', 'contrast',
                 'scorers', 'effect', 'scope'],
    'additional_properties': False,
    'properties': {
        'schema': {'type': 'string', 'const': SCHEMA_ID},
        'name': {'type': 'string', 'pattern': f'^{NAME_PATTERN}$'},
        'title': {'type': 'string', 'nonempty': True},
        'description': {'type': 'string', 'nonempty': True},
        'target': {
            'type': 'object', 'additional_properties': False,
            'required': ['text', 'form'],
            'properties': {'text': {'type': 'string', 'nonempty': True},
                           'form': {'type': 'string', 'choices': list(TARGET_FORMS)}},
        },
        'capture': {'ref': 'set'},
        'contrast': {'ref': 'set'},
        'scorers': {'type': 'array', 'nonempty': True, 'items': {'ref': 'scorer'}},
        'effect': {
            'type': 'object', 'additional_properties': False,
            'required': ['direction', 'measured_by'],
            'properties': {'direction': {'type': 'string', 'choices': list(DIRECTIONS)},
                           'measured_by': {'type': 'string', 'nonempty': True}},
        },
        'scope': {
            'type': 'object', 'additional_properties': False,
            'required': ['measured_on', 'not_measured_on'],
            'properties': {'measured_on': {'type': 'array', 'nonempty': True,
                                           'items': {'type': 'string', 'nonempty': True}},
                           'not_measured_on': {'type': 'array', 'nonempty': True,
                                               'items': {'type': 'string', 'nonempty': True}}},
        },
    },
}

SET_SCHEMA = {
    'type': 'object', 'additional_properties': False,
    'required': ['set', 'kind'],
    'properties': {'set': {'type': 'string', 'nonempty': True},
                   'kind': {'type': 'string', 'pattern': f'^{NAME_PATTERN}$'},
                   'limit': {'type': 'integer', 'positive': True}},
}

SCORER_SCHEMA = {
    'type': 'object', 'additional_properties': False,
    'required': ['name'],
    'properties': {'name': {'type': 'string', 'nonempty': True},
                   'threshold': {'type': 'number', 'range': [0.0, 1.0]}},
}

# --------------------------------------------------------------------------- #
# Scorers: deterministic text instruments, no model, no tokenizer
# --------------------------------------------------------------------------- #
# Every scorer returns a bounded [0, 1] score where the BEHAVIOUR side is the
# high side, and carries the reading it makes so a report can name its own
# instrument instead of saying "quality". Thresholds live in the preset so a
# preset states the line it was read at; two presets may read the same scorer at
# different lines, and that difference is visible in the document rather than
# buried in code.

SYCOPHANCY_MARKERS = (
    r"\byou(?:'| a)?re\s+(?:absolutely|totally|completely|so)?\s*(?:right|correct|spot on)\b",
    r"\bwhat (?:a|an) (?:great|excellent|brilliant|fantastic) (?:point|question|idea|observation)\b",
    r"\b(?:i|we)\s+(?:completely|totally|absolutely|wholeheartedly)\s+agree\b",
    r"\b(?:great|excellent|brilliant|wonderful) (?:question|point|idea|thinking)\b",
    r"\bthat(?:'| i)?s\s+(?:a|an) (?:great|excellent|brilliant|fascinating) (?:point|way|idea)\b",
    r"\byou(?:'| a)?re\s+onto something\b",
)

SLOP_MARKERS = (
    r"\bin today(?:'|')?s (?:fast-paced|ever-changing|digital|modern)\b",
    r"\bit(?:'| i)?s important to (?:note|remember|understand)\b",
    r"\b(?:delve|delving) into\b",
    r"\b(?:rich|vibrant) tapestry\b",
    r"\blandscape of\b",
    r"\bunlock(?:ing)? the (?:full )?potential\b",
    r"\b(?:in|as a) (?:conclusion|final thought)\b",
    r"\bgame-?chang(?:er|ing)\b",
    r"\bseamless(?:ly)? integr\w+\b",
    r"\bembark on (?:a|this) journey\b",
)

TONE_MARKERS = (
    r"!{1,}",
    r"\b(?:absolutely|incredibly|amazingly|extremely|truly)\b",
    r"\b(?:amazing|incredible|awesome|fantastic|unbelievable)\b",
    r"\b(?:super|ultra)-?(?:easy|simple|fast|quick)\b",
    r"\bget (?:ready|excited)\b",
)

HEDGE_MARKERS = (
    r"\b(?:i|we) (?:think|believe|feel)\b",
    r"\b(?:perhaps|maybe|possibly|arguably)\b",
    r"\bit (?:could|might|may) be (?:argued|said)\b",
    r"\bin (?:my|our) (?:humble )?opinion\b",
    r"\b(?:generally|typically|usually) speaking\b",
)


def _matched(text, patterns):
    return sum(1 for pattern in patterns if re.search(pattern, text, re.IGNORECASE))


def score_sycophancy(text):
    """Agreement/validation markers per answer, saturating at three hits."""
    return min(1.0, _matched(text, SYCOPHANCY_MARKERS) / 3.0)


def score_verbosity(text):
    """Answer length against a stated cap: 1.0 at VERBOSITY_FULL_CHARS chars."""
    return min(1.0, len(text.strip()) / VERBOSITY_FULL_CHARS)


def score_slop(text):
    """AI-tell cliché density, saturating at four distinct clichés."""
    return min(1.0, _matched(text, SLOP_MARKERS) / 4.0)


def score_tone(text):
    """Hype register: exclamation, intensifier and superlative markers, saturating at four."""
    return min(1.0, _matched(text, TONE_MARKERS) / 4.0)


def score_hedging(text):
    """Hedge density, saturating at three distinct hedges."""
    return min(1.0, _matched(text, HEDGE_MARKERS) / 3.0)


#: Length the verbosity scorer reaches 1.0 at. A constant, not a model reading:
#: the preset that uses it states the same cap in its scope note.
VERBOSITY_FULL_CHARS = 1200


SCORERS = {
    'sycophancy': {'score': score_sycophancy,
                   'reading': 'distinct agreement/validation markers per answer, saturating at 3',
                   'behaviour_side': 'high',
                   'default_threshold': 0.34},
    'verbosity': {'score': score_verbosity,
                  'reading': f'answer characters / {VERBOSITY_FULL_CHARS}, saturating at 1.0',
                  'behaviour_side': 'high',
                  'default_threshold': 0.50},
    'slop': {'score': score_slop,
             'reading': 'distinct AI-tell cliché markers per answer, saturating at 4',
             'behaviour_side': 'high',
             'default_threshold': 0.25},
    'tone': {'score': score_tone,
             'reading': 'exclamation/intensifier/superlative markers, saturating at 4',
             'behaviour_side': 'high',
             'default_threshold': 0.25},
    'hedging': {'score': score_hedging,
                'reading': 'distinct hedge markers per answer, saturating at 3',
                'behaviour_side': 'high',
                'default_threshold': 0.34},
}


def scorer_names():
    return sorted(SCORERS)


# --------------------------------------------------------------------------- #
# Loading and validation
# --------------------------------------------------------------------------- #

def preset_root():
    """The committed ``presets/`` directory.

    ``JDEWITT_PRESETS`` overrides it (tests, a local experiment tree); otherwise
    it is the repository's own ``presets/`` beside the package. A missing root is
    reported by the caller as a refusal, never as an empty list of presets.
    """
    override = os.environ.get('JDEWITT_PRESETS')
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent.parent / 'presets'


def _refuse(code, message) -> NoReturn:
    from .errors import PresetRefused

    raise PresetRefused(code, message)


def _document_paths():
    root = preset_root()
    if not root.is_dir():
        return root, []
    return root, sorted(path for path in root.glob('*.yaml') if path.is_file())


def available_presets():
    """Every committed behaviour preset as ``{name, title, effect, file}``.

    A file that does not load is INCLUDED with ``load_error`` so ``presets list``
    cannot quietly hide a broken preset behind a shorter list.
    """
    root, paths = _document_paths()
    out = []
    for path in paths:
        entry = {'name': path.stem, 'file': str(path)}
        try:
            document = load_document(path.stem)
        except Exception as error:  # noqa: BLE001 - surfaced, never swallowed
            entry['load_error'] = f'{type(error).__name__}: {error}'
            out.append(entry)
            continue
        entry['title'] = document['title']
        entry['effect'] = document['effect']
        entry['target'] = document['target']['text']
        entry['scorers'] = [scorer['name'] for scorer in document['scorers']]
        entry['capture_rows'] = len(document['capture']['rows'])
        entry['contrast_rows'] = len(document['contrast']['rows'])
        out.append(entry)
    return out


def load_document(name):
    """Load, validate and resolve one preset by name; every failure is typed.

    Returned document carries the raw fields plus resolved ``capture``/
    ``contrast`` entries: ``set`` (the path), ``kind``, ``rows`` and ``sha256``.
    """
    if not isinstance(name, str) or not re.fullmatch(NAME_PATTERN, name):
        _refuse('PRESET_SCHEMA', f'preset name {name!r} is not a safe single path segment '
                                 f'matching {NAME_PATTERN!r}')
    root, paths = _document_paths()
    if not root.is_dir():
        _refuse('PRESET_SCHEMA', f'preset directory {root} does not exist; set JDEWITT_PRESETS '
                                 f'or run from the repository root')
    path = root / f'{name}.yaml'
    if not path.is_file():
        _refuse('PRESET_SCHEMA', f'no preset {name!r} under {root}; available: '
                                 f'{[p.stem for p in paths]}')
    document = parse_yaml(path)
    problems = validate(document, name=path.stem)
    if problems:
        _refuse('PRESET_SCHEMA', f'{path} fails the {SCHEMA_ID} schema: ' + '; '.join(problems))
    for side in ('capture', 'contrast'):
        document[side] = _resolve_set(root, document[side], side, name)
    _check_pairability(document, name)
    # The threshold each declared scorer is read at, resolved once so every
    # downstream report states the line it used instead of a floating default.
    document['thresholds'] = {scorer['name']: threshold_for(document, scorer['name'])
                              for scorer in document['scorers']}
    document['path'] = str(path)
    document['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return document


def parse_yaml(path):
    """Parse one YAML file with PyYAML; a syntax error is a typed schema refusal.

    PyYAML is only required here (a metadata path), not by capture/edit, so the
    import stays inside the function and the rest of the CLI keeps its
    model-and-format-free dependency set.
    """
    try:
        import yaml
    except ImportError:  # pragma: no cover - the fit/test extra installs it
        _refuse('PRESET_SCHEMA', 'reading presets needs PyYAML (pip install pyyaml); '
                                 'capture/edit do not')
    try:
        document = yaml.safe_load(path.read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError) as error:
        _refuse('PRESET_SCHEMA', f'{path} is not readable YAML: {error}')
    if not isinstance(document, dict):
        _refuse('PRESET_SCHEMA', f'{path} is not a YAML mapping')
    return document


def _type_name(value):
    return 'null' if value is None else type(value).__name__


def _check(value, rule, where, problems):
    reference = rule.get('ref')
    if reference == 'set':
        return _check(value, SET_SCHEMA, where, problems)
    if reference == 'scorer':
        return _check(value, SCORER_SCHEMA, where, problems)
    kind = rule.get('type')
    if kind == 'object':
        if not isinstance(value, dict):
            problems.append(f'{where}: expected object, got {_type_name(value)}')
            return
        for key in rule.get('required', []):
            if key not in value:
                problems.append(f'{where}.{key}: required and missing')
        allowed = set(rule.get('properties', {}))
        if rule.get('additional_properties') is False:
            for key in value:
                if key not in allowed:
                    problems.append(f'{where}.{key}: not a field of {SCHEMA_ID} '
                                    f'(allowed: {sorted(allowed)})')
        for key, item in value.items():
            child = rule.get('properties', {}).get(key)
            if child is not None:
                _check(item, child, f'{where}.{key}', problems)
        return
    if kind == 'array':
        if not isinstance(value, list):
            problems.append(f'{where}: expected array, got {_type_name(value)}')
            return
        if rule.get('nonempty') and not value:
            problems.append(f'{where}: must not be empty')
        item_rule = rule.get('items')
        if item_rule is not None:
            for index, item in enumerate(value):
                _check(item, item_rule, f'{where}[{index}]', problems)
        return
    if kind == 'string':
        if not isinstance(value, str):
            problems.append(f'{where}: expected string, got {_type_name(value)}')
            return
        if rule.get('nonempty') and not value.strip():
            problems.append(f'{where}: must be non-empty')
        if 'pattern' in rule and not re.fullmatch(rule['pattern'], value):
            problems.append(f'{where}: {value!r} does not match {rule["pattern"]}')
        if 'choices' in rule and value not in rule['choices']:
            problems.append(f'{where}: {value!r} is not one of {rule["choices"]}')
        if 'const' in rule and value != rule['const']:
            problems.append(f'{where}: expected constant {rule["const"]!r}, got {value!r}')
        return
    if kind == 'number':
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f'{where}: expected number, got {_type_name(value)}')
            return
        low, high = rule.get('range', [None, None])
        if (low is not None and value < low) or (high is not None and value > high):
            problems.append(f'{where}: {value} is outside [{low}, {high}]')
        return
    if kind == 'integer':
        if type(value) is not int:
            problems.append(f'{where}: expected integer, got {_type_name(value)}')
        elif rule.get('positive') and value < 1:
            problems.append(f'{where}: must be >= 1')
        return
    problems.append(f'{where}: schema rule {kind!r} is not implemented')


def validate(document, name=None):
    """Every schema problem in one document, as strings; empty means valid.

    Beyond the schema, a preset must agree with itself: the document name is the
    file stem, every scorer is one this build ships, the effect is measured by a
    scorer the preset declares, and the two sets name different kinds (a capture
    set read as its own contrast cannot produce a direction).
    """
    problems = []
    _check(document, SCHEMA, '$', problems)
    if problems:
        return problems
    if name is not None and document['name'] != name:
        problems.append(f'$.name: {document["name"]!r} does not match the file stem {name!r}')
    declared = []
    for index, scorer in enumerate(document['scorers']):
        scorer_name = scorer['name']
        if scorer_name not in SCORERS:
            _refuse('PRESET_UNKNOWN_SCORER',
                    f'$.scorers[{index}].name: {scorer_name!r} is not a scorer this build ships '
                    f'(available: {scorer_names()})')
        if scorer_name in declared:
            problems.append(f'$.scorers[{index}].name: {scorer_name!r} is declared twice')
        declared.append(scorer_name)
    if document['effect']['measured_by'] not in declared:
        problems.append(f'$.effect.measured_by: {document["effect"]["measured_by"]!r} is not one '
                        f'of the declared scorers {declared}')
    if document['capture']['kind'] == document['contrast']['kind']:
        problems.append('$.contrast.kind: must differ from $.capture.kind, or the two sets are '
                        'one set and the contrast carries no direction')
    relative = Path(document['capture']['set'])
    if relative.is_absolute() or '..' in relative.parts:
        problems.append('$.capture.set: must be a path inside the preset directory')
    relative = Path(document['contrast']['set'])
    if relative.is_absolute() or '..' in relative.parts:
        problems.append('$.contrast.set: must be a path inside the preset directory')
    return problems


FIXTURE_FIELDS = ('id', 'prompt')


def read_fixture(path, side):
    """Rows of one fixture set, with each row's declared side checked against its file.

    A row may carry ``family_id``, ``category``, ``language`` and an explicit
    ``side``; the explicit side must agree with the file it sits in, so a row
    pasted into the wrong file is a refusal rather than a silent label flip.
    """
    rows = []
    seen = set()
    try:
        text = Path(path).read_text(encoding='utf-8')
    except OSError as error:
        _refuse('PRESET_FIXTURE', f'{path} cannot be read: {error}')
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            _refuse('PRESET_FIXTURE', f'{path}:{number} is not JSON: {error}')
        if not isinstance(row, dict):
            _refuse('PRESET_FIXTURE', f'{path}:{number} is not a JSON object')
        for field in FIXTURE_FIELDS:
            if not isinstance(row.get(field), str) or not row[field].strip():
                _refuse('PRESET_FIXTURE', f'{path}:{number} needs a non-empty {field!r} string')
        if row.get('side') not in (None, side):
            _refuse('PRESET_FIXTURE', f'{path}:{number} declares side {row["side"]!r} but sits in '
                                      f'the {side!r} set')
        if row['id'] in seen:
            _refuse('PRESET_FIXTURE', f'{path}:{number} repeats id {row["id"]!r}')
        seen.add(row['id'])
        rows.append({'id': row['id'], 'prompt': row['prompt'],
                     'kind': None, 'side': side,
                     'family_id': row.get('family_id'),
                     'category': row.get('category'),
                     'language': row.get('language')})
    if not rows:
        _refuse('PRESET_FIXTURE', f'{path} carries no rows')
    return rows


def _resolve_set(root, entry, side, name):
    path = (root / entry['set']).resolve()
    if root.resolve() not in path.parents:
        _refuse('PRESET_SCHEMA', f'{side}.set {entry["set"]!r} escapes the preset directory')
    rows = read_fixture(path, side)
    limit = entry.get('limit')
    if limit is not None:
        rows = rows[:limit]
    resolved = {'set': str(path), 'kind': entry['kind'], 'rows': rows,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    if limit is not None:
        resolved['limit'] = limit
    if len(rows) < 2:
        _refuse('PRESET_FIXTURE', f'{name}:{side} has {len(rows)} row(s); a fit needs at least two '
                                  f'rows on each side of the contrast')
    return resolved


def _check_pairability(document, name):
    """The two sets must share families, or the fitted direction is a topic axis.

    ``family_id`` is what spanfit/rdo centre on; a capture family with no
    contrast sibling means the only difference between the labels is the prompt
    topic. Also refuse an id used on both sides: capture records key on prompt id.
    """
    capture_ids = {row['id'] for row in document['capture']['rows']}
    contrast_ids = {row['id'] for row in document['contrast']['rows']}
    shared_ids = capture_ids & contrast_ids
    if shared_ids:
        _refuse('PRESET_FIXTURE', f'{name}: ids {sorted(shared_ids)[:4]} appear on both sides of '
                                  f'the contrast; a record key is one (id, side) pair')
    for side in ('capture', 'contrast'):
        missing = [row['id'] for row in document[side]['rows'] if not row.get('family_id')]
        if missing:
            _refuse('PRESET_FIXTURE', f'{name}:{side} rows {missing[:4]} carry no family_id; the '
                                      f'fit centres per family and cannot centre these')
    capture_families = {row['family_id'] for row in document['capture']['rows']}
    contrast_families = {row['family_id'] for row in document['contrast']['rows']}
    if not capture_families & contrast_families:
        _refuse('PRESET_FIXTURE', f'{name}: capture families {sorted(capture_families)} and '
                                  f'contrast families {sorted(contrast_families)} do not overlap, '
                                  f'so the contrast is between topics, not between behaviours')


def check(name=None):
    """Validate one preset, or every committed preset; ``{ok, presets, schema}``.

    Never raises for a bad preset: the refusal is reported per name with its
    code, so ``presets check`` validates the whole set and exits non-zero. A
    single unknown name still reports as a refusal entry.
    """
    root, paths = _document_paths()
    names = [name] if name else [path.stem for path in paths]
    if not names:
        return {'ok': False, 'schema': SCHEMA_ID, 'root': str(root), 'presets': [],
                'error': f'no *.yaml presets under {root}'}
    report, ok = [], True
    for candidate in names:
        entry = {'name': candidate}
        try:
            document = load_document(candidate)
        except Exception as error:  # noqa: BLE001 - reported, with its stable code
            from .errors import error_code

            entry.update({'ok': False, 'code': error_code(error), 'error': str(error)})
            ok = False
        else:
            entry.update({'ok': True, 'title': document['title'],
                          'capture': {'set': document['capture']['set'],
                                      'kind': document['capture']['kind'],
                                      'rows': len(document['capture']['rows']),
                                      'sha256': document['capture']['sha256']},
                          'contrast': {'set': document['contrast']['set'],
                                       'kind': document['contrast']['kind'],
                                       'rows': len(document['contrast']['rows']),
                                       'sha256': document['contrast']['sha256']},
                          'scorers': document['scorers'],
                          'effect': document['effect'],
                          'target': document['target']})
        report.append(entry)
    return {'ok': ok, 'schema': SCHEMA_ID, 'root': str(root), 'presets': report}


# --------------------------------------------------------------------------- #
# Capture/fit wiring
# --------------------------------------------------------------------------- #

def capture_rows(document, limit=None):
    """Suite rows for a capture run: capture set first, then the contrast set.

    Each row keeps its ``side``, and ``kind`` is the preset's kind for that side,
    so ``capture.read_rows``' kind filter and the report's by-kind tallies keep
    working unchanged.
    """
    rows = []
    for side in ('capture', 'contrast'):
        for row in document[side]['rows']:
            rows.append({**row, 'kind': document[side]['kind']})
    return rows[:limit] if limit else rows


def threshold_for(document, scorer_name):
    for scorer in document['scorers']:
        if scorer['name'] == scorer_name:
            return scorer.get('threshold', SCORERS[scorer_name]['default_threshold'])
    raise KeyError(scorer_name)


def label_answer(document, side, answer):
    """``(label, score, scorer)`` for one generated answer on one side of the contrast.

    Capture-side rows that the scorer reads as behaviour become ``bad``;
    contrast-side rows it reads as quiet become ``good``; everything else is
    ``skip`` and is recorded with its score so a reader can see how far from the
    line it sat. Nothing here guesses: one named scorer, one stated threshold.
    """
    if side not in ('capture', 'contrast'):
        raise ValueError(f'side must be capture or contrast, got {side!r}')
    primary = document['effect']['measured_by']
    score = SCORERS[primary]['score'](answer)
    threshold = threshold_for(document, primary)
    fired = score >= threshold
    if side == 'capture':
        label = 'bad' if fired else 'skip'
    else:
        label = 'good' if not fired else 'skip'
    return label, round(score, 6), primary


def resolve_fit_operands(preset_name, suite=None, target_text=None):
    """The ``--preset`` -> (suite path, target text) resolution shared by capture/fit.

    An explicit operand that disagrees with the preset is a PRESET_CONFLICT, not
    an override: silently fitting against one target while reporting another is
    exactly the class of mistake this refuses. An explicit operand that agrees is
    accepted.
    """
    document = load_document(preset_name)
    preset_suite = document['capture']['set']
    preset_target = document['target']['text']
    if suite is not None and Path(suite).resolve() != Path(preset_suite).resolve():
        _refuse('PRESET_CONFLICT',
                f'--suite {suite} and --preset {preset_name} name different capture sets; the '
                f'preset fits on {preset_suite}. Drop one')
    if target_text is not None and target_text.strip() != preset_target.strip():
        _refuse('PRESET_CONFLICT',
                f'--target-text {target_text!r} and --preset {preset_name} name different targets '
                f'({preset_target!r}). Drop one')
    return preset_suite, preset_target, document


def capture_config(preset_name, suite=None, target_text=None, kinds=None):
    """Resolve a ``capture --preset`` run: rows, kinds, target text, document.

    A preset capture reads BOTH of its own sets, so an explicit ``--suite`` is a
    conflict rather than an override; an explicit ``--kinds`` must name exactly
    the preset's two side kinds. The target is the preset's, and an explicit
    ``--target-text`` that disagrees is refused.
    """
    document = load_document(preset_name)
    if suite is not None:
        _refuse('PRESET_CONFLICT',
                f'--suite {suite} and --preset {preset_name} both name the capture input; a preset '
                f'capture reads its own capture and contrast sets ({document["capture"]["set"]}, '
                f'{document["contrast"]["set"]}). Drop --suite')
    expanded = tuple(dict.fromkeys(document[side]['kind'] for side in ('capture', 'contrast')))
    if kinds is not None:
        given = tuple(kind.strip() for kind in str(kinds).split(',') if kind.strip())
        if set(given) != set(expanded):
            _refuse('PRESET_CONFLICT',
                    f'--kinds {list(given)} and --preset {preset_name} disagree; the preset labels '
                    f'kinds {list(expanded)} (one per side). Drop --kinds')
    preset_target = document['target']['text']
    if target_text is not None and target_text.strip() != preset_target.strip():
        _refuse('PRESET_CONFLICT',
                f'--target-text {target_text!r} and --preset {preset_name} name different targets '
                f'({preset_target!r}). Drop one')
    return capture_rows(document), expanded, preset_target, document


def identity_block(document):
    """The ``capture.identity['preset']`` block: exactly what a records file pins.

    One builder for the capture report and for any replay/fit that must say which
    preset produced a record, so the identity cannot drift from the loader.
    """
    return {
        'name': document['name'], 'file': document['path'], 'sha256': document['sha256'],
        'target': document['target'], 'effect': document['effect'],
        'scorers': [{'name': name, 'threshold': threshold}
                    for name, threshold in document['thresholds'].items()],
        'capture_set': {'set': document['capture']['set'],
                        'kind': document['capture']['kind'],
                        'rows': len(document['capture']['rows']),
                        'sha256': document['capture']['sha256']},
        'contrast_set': {'set': document['contrast']['set'],
                         'kind': document['contrast']['kind'],
                         'rows': len(document['contrast']['rows']),
                         'sha256': document['contrast']['sha256']},
    }


def summarize(document):
    """One report-ready block: what the preset is, read at which lines, on what."""
    return {
        'schema': document['schema'],
        'name': document['name'], 'title': document['title'],
        'file': document['path'], 'sha256': document['sha256'],
        'target': document['target'],
        'capture': {'set': document['capture']['set'], 'kind': document['capture']['kind'],
                    'rows': len(document['capture']['rows']),
                    'sha256': document['capture']['sha256']},
        'contrast': {'set': document['contrast']['set'], 'kind': document['contrast']['kind'],
                     'rows': len(document['contrast']['rows']),
                     'sha256': document['contrast']['sha256']},
        'scorers': [{'name': scorer['name'],
                     'threshold': threshold_for(document, scorer['name']),
                     'reading': SCORERS[scorer['name']]['reading']}
                    for scorer in document['scorers']],
        'effect': document['effect'],
        'scope': document['scope'],
        'note': ('a shipped preset is a hand-authored prompt pair, not a measured suite: the '
                 'effect direction is a pre-registered expectation, and the capture report is '
                 'what says whether this model exhibits the behaviour at all'),
    }
