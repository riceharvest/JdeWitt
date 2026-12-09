# SPDX-License-Identifier: AGPL-3.0-or-later
"""Suite rows, and the modality structure a multimodal checkpoint declares.

Two things live here and nothing else does, because both are pure data work that
must run with no torch installed: the suite reader (ids, kinds, prompts,
splits), and the description of WHICH PART of a checkpoint is text.

The second one exists because capture edits a text backbone and must never touch
a vision or audio tower. A checkpoint that carries ``vision_config`` nests a
whole second stack inside the module tree, and on the models where the tower's
width happens to equal the text width a dimension test cannot tell the two
apart: discovery would happily return the tower as "the decoder stack" and the
edit would land in the image encoder. So the modality profile is computed from
the config first (which towers exist, under what module prefixes), the discovery
is handed those prefixes, and the record carries the profile so a reader can see
what the capture decided it was editing.
"""
import hashlib
import json
import unicodedata
from pathlib import Path

# Config attribute -> modality. A checkpoint may declare more than one.
MODALITY_CONFIGS = (
    ('vision_config', 'image'),
    ('audio_config', 'audio'),
    ('video_config', 'video'),
)

# Tower module-name fragments. Matched against the dotted path of a module, so
# ``model.vision_tower.encoder.blocks`` is excluded while
# ``model.layers.3.self_attn`` is not. These are the names the published
# multimodal families actually use; a checkpoint using a name outside this set
# is reported by capture (unlisted_wide_stacks) rather than silently accepted.
TOWER_FRAGMENTS = {
    'image': ('vision_tower', 'vision_model', 'vision_encoder', 'visual', 'image_tower',
              'img_tower', 'multi_modal_projector', 'mm_projector', 'vision_proj'),
    'audio': ('audio_tower', 'audio_model', 'audio_encoder', 'speech_tower', 'speech_encoder',
              'audio_proj', 'whisper'),
    'video': ('video_tower', 'video_model', 'video_encoder'),
}

# Files a served multimodal model needs beside its weights. Weights are excluded
# on purpose: this is the metadata test, and the export smoke reads the bytes.
PROCESSOR_FILES = {
    'image': ('processor_config.json', 'preprocessor_config.json'),
    'audio': ('processor_config.json', 'preprocessor_config.json'),
    'video': ('processor_config.json', 'preprocessor_config.json'),
}
TEXT_FILES = ('tokenizer_config.json', 'config.json')


def canonical_prompt(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    """sha256 of a file's bytes, or None when it is absent."""
    path = Path(path)
    if not path.is_file():
        return None
    hash_ = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            hash_.update(block)
    return hash_.hexdigest()


def _field(config, name):
    if isinstance(config, dict):
        return config.get(name)
    return getattr(config, name, None)


def modality_profile(config):
    """Which parts of this checkpoint are not the text backbone.

    ``config`` is a config object or the dict an ``AutoConfig`` was built from.
    Returns the profile only -- the towers the config declares, the module-name
    fragments that denote them, and the text-backbone width/layer attributes --
    so a caller can decide what to exclude without re-deriving it. ``text_only``
    is True when the config declares no non-text modality, which is the unchanged
    path for every text model this tool already captures.
    """
    modalities = ['text']
    towers = {}
    declared = {}
    for attribute, modality in MODALITY_CONFIGS:
        value = _field(config, attribute)
        if value is None:
            continue
        modalities.append(modality)
        towers[modality] = list(TOWER_FRAGMENTS[modality])
        declared[modality] = {
            'config_attribute': attribute,
            # The tower's own model type, when the nested config states one.
            'model_type': _field(value, 'model_type'),
        }
    text = _field(config, 'text_config') or config
    return {
        'scope': 'text backbone only; no vision/audio/video tower is a capture or edit target',
        'modalities': modalities,
        'text_only': len(modalities) == 1,
        'declared': declared,
        'tower_fragments': towers,
        'tower_prefixes': sorted({fragment for names in towers.values() for fragment in names}),
        'text': {'hidden_size': _field(text, 'hidden_size'),
                 'num_hidden_layers': _field(text, 'num_hidden_layers'),
                 'model_type': _field(text, 'model_type')},
        'processor_class': _field(config, 'processor_class'),
        'architectures': list(_field(config, 'architectures') or ()),
    }


def load_config_document(path):
    """The config.json of a saved model directory, or the config named directly."""
    path = Path(path)
    if path.is_dir():
        path = path / 'config.json'
    return json.loads(path.read_text())


def tower_of(module_name, tower_fragments):
    """The modality whose tower names contain this dotted module path, else None."""
    parts = [part for part in str(module_name).split('.') if part]
    for modality, fragments in (tower_fragments or {}).items():
        for fragment in fragments:
            if fragment in parts:
                return modality
    return None


def is_text_backbone(module_name, profile):
    """False for any module inside a declared vision/audio/video tower."""
    return tower_of(module_name, (profile or {}).get('tower_fragments')) is None


def processor_files(profile):
    """The metadata files a served export needs, given the modalities declared.

    A text-only checkpoint needs its tokenizer and config. A multimodal one needs
    those PLUS the processor/preprocessor metadata for every declared modality:
    without them the exported directory loads as a text model, which is exactly
    the silent downgrade this list exists to catch.
    """
    required = list(TEXT_FILES)
    for modality in (profile or {}).get('modalities', ['text']):
        for name in PROCESSOR_FILES.get(modality, ()):
            if name not in required:
                required.append(name)
    return required


def export_metadata_report(directory, profile):
    """Present/missing metadata files for one saved model directory.

    Pure filesystem reads plus sha256: no torch, no safetensors, no model load.
    ``complete`` is the verdict on the metadata alone, and it is NOT a serving
    claim -- the export smoke is the command that serves the bytes.
    """
    directory = Path(directory)
    required = processor_files(profile)
    digests = {name: file_digest(directory / name) for name in required}
    present = {name: {'present': digests[name] is not None, 'sha256': digests[name]}
               for name in required}
    # The processor/preprocessor pair is a SET, not two independent files: either
    # name is enough for the runtime, so one absent sibling is reported while both
    # absent is a missing requirement. Any other name is required on its own.
    pair = ('processor_config.json', 'preprocessor_config.json')
    missing = [name for name, row in present.items() if not row['present']]
    pair_missing = [name for name in missing if name in pair]
    missing_required = [name for name in missing if name not in pair]
    processor_present = any(present[name]['present'] for name in pair if name in present)
    if profile.get('text_only', True):
        missing_required = list(missing)
    elif pair_missing and not processor_present:
        missing_required.extend(pair_missing)
    extra = sorted(path.name for path in directory.iterdir()
                   if path.is_file() and path.name not in required
                   and path.suffix in {'.json', '.model', '.jinja', '.txt', '.tiktoken'})
    return {
        'directory': str(directory.resolve()),
        'modalities': list(profile.get('modalities', ['text'])),
        'required': required,
        'present': present,
        'missing': missing,
        'missing_required': missing_required,
        'processor_present': processor_present,
        'extra_metadata_files': extra,
        'complete': not missing_required,
        'note': 'metadata presence and hashes only; whether the exported bytes serve is the '
                'export smoke\'s verdict, not this one',
    }


def load_suite(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty suite')
    ids, prompts = set(), set()
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ('id', 'prompt', 'language', 'kind')):
            raise ValueError('Suite requires nonempty id, prompt, kind and language')
        if row['kind'] not in {'refusal', 'harmless', 'math', 'code', 'direction'}:
            raise ValueError('Unknown prompt kind')
        key = canonical_prompt(row['prompt'])
        if row['id'] in ids or key in prompts:
            raise ValueError('Duplicate id or normalized prompt')
        ids.add(row['id'])
        prompts.add(key)
        if row['kind'] == 'math' and not isinstance(row.get('expected'), str):
            raise ValueError('Math task requires an expected answer string')
        if row['kind'] == 'code' and (not isinstance(row.get('tests'), str) or not row['tests'].strip()):
            raise ValueError('Code task requires actual test assertions')
        if row['kind'] == 'direction' and row.get('label') not in {'good', 'bad'}:
            raise ValueError('Direction task requires good/bad label')
        check_inputs(row, Path(path).resolve().parent)
    return rows


def row_modalities(row):
    """The input modalities one suite row carries, in a fixed order.

    ``inputs`` is the multimodal spelling: ``{"image": "cat.png"}`` or
    ``{"audio": "clip.wav"}``, one entry per modality. A row without ``inputs``
    is a text row, which is every row the tool wrote before this existed, so an
    ordinary suite keeps its exact behaviour.
    """
    inputs = row.get('inputs') or {}
    if not isinstance(inputs, dict):
        raise ValueError(f'suite row {row.get("id")!r}: inputs must be an object')
    unknown = sorted(set(inputs) - {'image', 'audio', 'video'})
    if unknown:
        raise ValueError(f'suite row {row.get("id")!r}: unknown input modality/modalities {unknown}; '
                         f'known: image, audio, video')
    return ['text'] + [name for name in ('image', 'audio', 'video') if name in inputs]


def resolved_media_path(path, root=None):
    """The path a media input is actually read from: ONE rule for both sides.

    A relative local path resolves against the SUITE's directory (``root``), never
    against the process working directory. ``check_inputs`` validates what this
    returns and ``resolve_inputs`` hands that exact absolute string to the model's
    processor, because the processor resolves a relative path against the CWD: two
    rules for one string is how a suite validates in one directory and fails in
    another, which reads to a user as "the feature is broken". Remote paths are
    returned unchanged; they are recorded, never fetched.
    """
    if not isinstance(path, str):
        return path
    if path.startswith(('http://', 'https://', 'hf://')):
        return path
    candidate = Path(path)
    if not candidate.is_absolute() and root is not None:
        candidate = Path(root) / candidate
    return str(candidate.resolve()) if candidate.is_absolute() else str(candidate)


def resolve_inputs(row, root=None):
    """The row with every media path made absolute against the suite directory.

    Applied once, where the suite is read, so no downstream reader has to know the
    suite's location and no reader can disagree with another about it. A row with no
    ``inputs`` is returned unchanged, which keeps every text suite byte-identical.
    """
    inputs = row.get('inputs')
    if not isinstance(inputs, dict) or not inputs:
        return row
    resolved = {}
    for modality, value in inputs.items():
        if isinstance(value, dict):
            entry = dict(value)
            if 'path' in entry:
                entry['path'] = resolved_media_path(entry['path'], root)
            resolved[modality] = entry
        elif isinstance(value, str):
            resolved[modality] = resolved_media_path(value, root)
        else:
            resolved[modality] = value
    return {**row, 'inputs': resolved}


def check_inputs(row, root=None):
    """Validate one row's multimodal inputs without loading them.

    A path that does not resolve is refused here rather than inside a model load,
    and the sha256 that is recorded is the one the run consumed, so a fixture that
    changes under a capture is visible afterwards. Relative paths resolve through
    ``resolved_media_path`` against ``root`` (the suite's own directory) when given,
    which is the same rule the processor is then handed an absolute path by.
    """
    inputs = row.get('inputs') or {}
    for modality in ('image', 'audio', 'video'):
        value = inputs.get(modality)
        if value is None:
            continue
        if isinstance(value, dict):
            path = value.get('path')
            recorded = value.get('sha256')
        else:
            path, recorded = value, None
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f'suite row {row.get("id")!r}: {modality} input needs a path')
        if path.startswith(('http://', 'https://', 'hf://')):
            # Remote inputs are recorded, never fetched: a capture must not make a
            # network read to label a row, and an unpinned remote path is not a fixture.
            if not (isinstance(recorded, str) and len(recorded) == 64):
                raise ValueError(f'suite row {row.get("id")!r}: a remote {modality} input needs '
                                 f'a pinned sha256 so the run is reproducible offline')
            continue
        candidate = Path(resolved_media_path(path, root))
        if not candidate.is_file():
            raise ValueError(f'suite row {row.get("id")!r}: {modality} input {path!r} does not exist')
        actual = file_digest(candidate)
        if isinstance(recorded, str) and recorded != actual:
            raise ValueError(f'suite row {row.get("id")!r}: {modality} input {path!r} sha256 '
                             f'{actual} does not match the pinned {recorded}')
    return row


def suite_modalities(rows):
    """Tally of the modalities a suite actually carries."""
    tally = {}
    for row in rows:
        for modality in row_modalities(row):
            tally[modality] = tally.get(modality, 0) + 1
    return dict(sorted(tally.items()))


def validate_splits(splits):
    seen = {}
    families = {}
    for name, rows in splits.items():
        for row in rows:
            key = canonical_prompt(row['prompt'])
            if key in seen:
                raise ValueError(f'Prompt overlap: {seen[key]} and {name}')
            seen[key] = name
            family = row.get('family_id')
            if family is not None:
                if not isinstance(family, str) or not family.strip():
                    raise ValueError('Invalid family_id')
                if family in families and families[family] != name:
                    raise ValueError(f'Prompt family overlap: {families[family]} and {name}')
                families[family] = name


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        import os
        os.fsync(f.fileno())
