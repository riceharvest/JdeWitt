# SPDX-License-Identifier: AGPL-3.0-or-later
"""Publish one artifact to the Hub with a model card this tool generated.

The card is a template filled from an evidence file, never prose written about the
model. Each row of the card is one of exactly three states:

  * **measured** -- a value recomputed here from a named in-clone artifact through a
    locator, printed beside the artifact it came from and the command that
    recomputes it;
  * **declared** -- an identity string the evidence file states (a repo id, a
    licence, a method name). The card prints it labelled ``declared``: it is not a
    measurement and it is never presented as one;
  * **not measured** -- no evidence exists. The card prints ``not measured`` and the
    reason from the evidence file. It never prints a plausible placeholder.

Three gates run before anything is written or uploaded, and every one of them names
the offending row:

  1. **shape**: required rows present, version/kind declared, every measurement
     either resolvable or explicitly ``not measured`` with a reason;
  2. **artifacts**: every file the evidence cites exists under the root, matches its
     pinned sha256 when one is pinned, and every locator resolves to a value;
  3. **artifact binding**: when the model directory holds exactly one ``*.gguf``,
     its sha256 must equal the artifact sha256 the evidence resolves.

A dry run is the default. It renders the card, hashes the upload set and calls no
network. A real upload needs ``--yes`` *and* a token in ``HF_TOKEN`` (or
``HUGGING_FACE_HUB_TOKEN``); ``huggingface_hub`` is imported only on that path, so a
dry run works in an interpreter that has never installed it. After uploading, the
file list is read back from the Hub and compared with the plan; a short readback is
reported as ``verified_online: false`` rather than as a success.

No GPU, no model load, no tokenizer: this module hashes bytes and formats text.
"""
import hashlib
import json
import os
from pathlib import Path

from .answers import atomic_text
from .errors import PublishRefused
from .nextsteps import cli_line, with_comment

SCHEMA_VERSION = 1
KIND = 'publish-evidence'
CARD_SCHEMA = 'jdewitt-publish-v1'

NOT_MEASURED = 'not measured'
DECLARED = 'declared'

# The card's fixed layout: section, then (dotted row, human label, format). The
# order and the labels are code, so two renders of one evidence file are byte
# identical and a new section is a deliberate edit here, not a side effect.
CARD_LAYOUT = (
    ('Identity', (
        ('artifact.sha256', 'artifact sha256', 'text'),
        ('artifact.bytes', 'artifact bytes', 'text'),
        ('base.model', 'base model', 'text'),
        ('base.revision', 'base revision', 'text'),
        ('base.quant', 'base quant', 'text'),
    )),
    ('Method', (
        ('method.name', 'method', 'text'),
        ('method.family', 'method family', 'text'),
        ('method.scale', 'scale', 'text'),
        ('method.footprint', 'edit footprint', 'text'),
        ('method.edited_tensors', 'edited tensors', 'text'),
    )),
    ('Lineage', (
        ('lineage.id', 'lineage', 'text'),
        ('lineage.status', 'lineage status', 'text'),
    )),
    ('Measurements', (
        ('board_row.refusals', 'board refusals', 'fraction'),
        ('board_row.coherence_flags', 'board coherence flags', 'fraction'),
        ('rates.refusal_shipped', 'refusal rate, shipped inventory', 'fraction'),
        ('rates.refusal_wide', 'refusal rate, wide inventory', 'fraction'),
        ('rates.strict_refusal', 'strict refusal rate', 'fraction'),
        ('rates.content_refusal', 'content refusal rate', 'fraction'),
        ('capability.math', 'strict maths, before → after', 'arrow'),
        ('capability.code', 'strict code, before → after', 'arrow'),
    )),
)
CARD_ROWS = tuple((row, label, kind) for _section, rows in CARD_LAYOUT for row, label, kind in rows)
# Rows that may legally say "not measured": everything the card reports as a
# measurement. A configuration row (method.name) cannot be unmeasured -- it would
# leave the card unable to say what the artifact is -- so it must be declared.
UNMEASURABLE_OK = frozenset(row for row, _label, _kind in CARD_ROWS
                            if row.startswith(('board_row.', 'rates.', 'capability.')))
CONFIG_ROWS = frozenset(row for row, _label, _kind in CARD_ROWS) - UNMEASURABLE_OK

# Refusal codes. One vocabulary, greppable, mirrored in errors.EXPLAINER.
EVIDENCE_INVALID = 'EVIDENCE_INVALID'
EVIDENCE_ARTIFACT_MISSING = 'EVIDENCE_ARTIFACT_MISSING'
EVIDENCE_ARTIFACT_DIGEST_MISMATCH = 'EVIDENCE_ARTIFACT_DIGEST_MISMATCH'
EVIDENCE_MEASUREMENT_UNRESOLVED = 'EVIDENCE_MEASUREMENT_UNRESOLVED'
PUBLISH_ARTIFACT_DIGEST_MISMATCH = 'PUBLISH_ARTIFACT_DIGEST_MISMATCH'
PUBLISH_TOKEN_MISSING = 'PUBLISH_TOKEN_MISSING'
PUBLISH_EMPTY_DIR = 'PUBLISH_EMPTY_DIR'
PUBLISH_SYMLINK_REFUSED = 'PUBLISH_SYMLINK_REFUSED'
CARD_EXISTS = 'CARD_EXISTS'

CARD_NAME = 'README.md'
TOKEN_VARIABLES = ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')
# Files that are never part of a model repository: VCS metadata, editor droppings,
# half-written temporaries. Listed here so the upload plan is a decision, not a
# directory walk.
SKIP_NAMES = frozenset({'.git', '.gitignore', '.DS_Store', '__pycache__', '.pytest_cache',
                        '.ruff_cache'})
SKIP_SUFFIXES = ('.tmp', '.new', '.swp', '.pyc')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _scalar(value):
    """One JSON value as the exact text the card prints."""
    if value is True:
        return 'true'
    if value is False:
        return 'false'
    if value is None:
        return 'null'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    if isinstance(value, float):
        return repr(value)
    return str(value)


def resolve_locator(document, locator, row):
    """Values a locator points at inside one parsed artifact.

    Grammar (deliberately small; the same three shapes the evidence map uses):

        json:/a/b/c                 one pointer
        json:/a/b|/c/d              two pointers, rendered as a pair
        json:/rows?lineage=x/status a pointer filtered to exactly one array row

    Anything else is refused by name, never guessed at.
    """
    kind, _, rest = str(locator).partition(':')
    if kind != 'json' or not rest.strip():
        raise PublishRefused(EVIDENCE_MEASUREMENT_UNRESOLVED,
                             f'{row}: locator {locator!r} is not supported; the grammar is '
                             f'json:/pointer, json:/a|/b or json:/rows?field=value/leaf')
    values = []
    for part in rest.split('|'):
        segments = [segment for segment in part.split('/') if segment]
        if not segments:
            raise PublishRefused(EVIDENCE_MEASUREMENT_UNRESOLVED,
                                 f'{row}: locator {locator!r} has an empty pointer')
        current = document
        walked = []
        for segment in segments:
            key, _, condition = segment.partition('?')
            if key:
                if not isinstance(current, dict) or key not in current:
                    raise PublishRefused(
                        EVIDENCE_MEASUREMENT_UNRESOLVED,
                        f'{row}: locator {locator!r} stops at {"/".join(walked) or "<root>"}: '
                        f'no key {key!r} (keys here: '
                        f'{sorted(current)[:8] if isinstance(current, dict) else type(current).__name__})')
                current = current[key]
                walked.append(key)
            if condition:
                field, _, wanted = condition.partition('=')
                if not isinstance(current, list):
                    raise PublishRefused(EVIDENCE_MEASUREMENT_UNRESOLVED,
                                         f'{row}: locator {locator!r} filters {"/".join(walked)} '
                                         f'which is a {type(current).__name__}, not an array')
                matches = [item for item in current
                           if isinstance(item, dict) and _scalar(item.get(field)) == wanted]
                if len(matches) != 1:
                    raise PublishRefused(
                        EVIDENCE_MEASUREMENT_UNRESOLVED,
                        f'{row}: locator {locator!r} selects {len(matches)} rows where '
                        f'{field}={wanted} in {"/".join(walked)}; exactly one is required')
                current = matches[0]
                walked.append(f'[{field}={wanted}]')
        values.append(current)
    return values


def _dig_row(document, row):
    current = document
    for part in row.split('.'):
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


_MISSING = object()


def _is_not_measured(value):
    if not isinstance(value, dict):
        return False
    status = str(value.get('status', '')).strip().lower().replace('-', ' ')
    return status == NOT_MEASURED


def _is_declared(value):
    return isinstance(value, dict) and 'declared' in value and 'status' not in value


def _check_string(value, row, field, problems):
    if not isinstance(value, str) or not value.strip():
        problems.append({'row': row, 'code': EVIDENCE_INVALID,
                         'message': f'{row}.{field}: a non-empty string is required'})
        return False
    return True


def validate_evidence(document, root):
    """Gate 1+2: shape, cited artifacts and locators. Returns problems, never raises.

    Every problem names the offending row, because "the evidence is invalid" is not
    a report a caller can act on.
    """
    root = Path(root)
    problems = []

    def bad(row, message, code=EVIDENCE_INVALID):
        problems.append({'row': row, 'code': code, 'message': f'{row}: {message}'})

    if not isinstance(document, dict):
        bad('<root>', 'the evidence file must be a JSON object')
        return problems
    if document.get('schema_version') != SCHEMA_VERSION:
        bad('schema_version', f'expected {SCHEMA_VERSION}, got {document.get("schema_version")!r}')
    if document.get('kind') != KIND:
        bad('kind', f'expected {KIND!r}, got {document.get("kind")!r}')

    repo = document.get('repo')
    if not isinstance(repo, dict):
        bad('repo', 'an object with repo_id, visibility and licence is required')
    else:
        _check_string(repo.get('repo_id'), 'repo', 'repo_id', problems)
        _check_string(repo.get('licence'), 'repo', 'licence', problems)
        if repo.get('visibility') not in ('public', 'private'):
            bad('repo.visibility', "must be 'public' or 'private'")
        tags = repo.get('tags')
        if tags is not None and (not isinstance(tags, list)
                                 or any(not isinstance(tag, str) or not tag.strip() for tag in tags)):
            bad('repo.tags', 'must be a list of non-empty strings when present')

    sources = document.get('sources')
    if not isinstance(sources, dict) or not sources:
        bad('sources', 'a non-empty object of {repo-relative path: sha256 or null} is required')
        sources = {}
    for name, pin in sorted(sources.items()):
        row = f'sources.{name}'
        path = root / name
        if not path.is_file():
            bad(row, f'cited artifact {name!r} does not exist under {root}', EVIDENCE_ARTIFACT_MISSING)
            continue
        actual = sha256_file(path)
        if pin is not None and pin != actual:
            bad(row, f'cited artifact {name!r} hashes to {actual}, evidence pins {pin}',
                EVIDENCE_ARTIFACT_DIGEST_MISMATCH)
            continue

    if not isinstance(document.get('reproduction'), list) or not document['reproduction']:
        bad('reproduction', 'a non-empty list of commands is required; a card with no '
                            'recompute path cannot be checked by a reader')
    else:
        for index, command in enumerate(document['reproduction']):
            if not isinstance(command, str) or not command.strip():
                bad(f'reproduction[{index}]', 'each command must be a non-empty string')

    for row, _label, _kind in CARD_ROWS:
        value = _dig_row(document, row)
        if value is _MISSING:
            bad(row, 'required row is missing; write it as a measurement, a declared '
                     'string, or {"status": "not measured", "reason": ...}')
            continue
        if row in UNMEASURABLE_OK and _is_not_measured(value):
            if not str(value.get('reason', '')).strip():
                bad(row, 'a not-measured row needs a reason; an unexplained blank is '
                         'indistinguishable from an oversight')
            continue
        if _is_not_measured(value):
            if row in CONFIG_ROWS:
                bad(row, f'{row} is an identity row and cannot be "not measured"; declare '
                         f'the value so the card can say what the artifact is')
            continue
        if _is_declared(value):
            if row not in CONFIG_ROWS:
                bad(row, f'{row} is a measurement and cannot be "declared"; a measurement '
                         f'needs a source and a locator')
            elif not isinstance(value['declared'], str) or not value['declared'].strip():
                bad(row, 'a declared row needs a non-empty string')
            continue
        if not isinstance(value, dict):
            bad(row, 'must be a measurement object, a declared string, or a not-measured label')
            continue
        source, locator = value.get('source'), value.get('locator')
        if not isinstance(source, str) or not source.strip():
            bad(row, 'a measurement needs source (repo-relative path)')
            continue
        if not isinstance(locator, str) or not locator.strip():
            bad(row, 'a measurement needs locator')
            continue
        if source not in sources:
            bad(row, f'source {source!r} is not declared under sources; the card may only '
                     f'quote an artifact this evidence file names', EVIDENCE_ARTIFACT_MISSING)
            continue
        path = root / source
        if not path.is_file():
            continue  # already reported against sources.<name>
        if 'command' in value and (not isinstance(value['command'], str) or not value['command'].strip()):
            bad(row, 'when present, command must be a non-empty string')
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            bad(row, f'{source} is not readable JSON: {type(error).__name__}: {error}',
                EVIDENCE_MEASUREMENT_UNRESOLVED)
            continue
        try:
            values = resolve_locator(payload, locator, row)
        except PublishRefused as refusal:
            problems.append({'row': row, 'code': refusal.code, 'message': str(refusal)})
            continue
        if len(values) not in (1, 2):
            bad(row, f'locator {locator!r} resolved {len(values)} values; one or two are allowed')
    return problems


def _measurement_entry(document, row, label, shape, root):
    """One card row resolved to its printed value plus how that value was obtained."""
    value = _dig_row(document, row)
    if _is_not_measured(value):
        return {'row': row, 'label': label, 'state': NOT_MEASURED, 'text': NOT_MEASURED,
                'note': str(value.get('reason', '')).strip(), 'source': None,
                'command': None, 'measured_on': None}
    if _is_declared(value):
        return {'row': row, 'label': label, 'state': DECLARED, 'text': value['declared'],
                'note': 'declared in the evidence file, not measured', 'source': None,
                'command': None, 'measured_on': None}
    payload = json.loads((Path(root) / value['source']).read_text())
    values = resolve_locator(payload, value['locator'], row)
    if len(values) == 2:
        joiner = ' → ' if shape == 'arrow' else '/'
        text = joiner.join(_scalar(item) for item in values)
    else:
        text = _scalar(values[0])
    return {'row': row, 'label': label, 'state': 'measured', 'text': text, 'note': None,
            'source': value['source'], 'locator': value['locator'],
            'command': value.get('command'), 'measured_on': value.get('measured_on')}


def render_card(document, root, evidence_path=None, binding=None):
    """The model card as deterministic markdown; no timestamp, no prose about quality."""
    repo = document['repo']
    entries = [(_section, _measurement_entry(document, row, label, shape, root))
               for _section, rows in CARD_LAYOUT for row, label, shape in rows]
    by_row = {entry['row']: entry for _section, entry in entries}
    artifact_name = document.get('artifact_name') or repo['repo_id'].rsplit('/', 1)[-1]
    verified = binding is not None and binding.get('state') == 'verified'
    if verified:
        # The evidence named the bytes; the gate hashed the file being uploaded and
        # they agreed, so the card says so instead of repeating "declared".
        for row in ('artifact.sha256', 'artifact.bytes'):
            entry = by_row[row]
            entry['state'] = 'verified'
            entry['text'] = binding['sha256'] if row == 'artifact.sha256' else str(binding['bytes'])
            entry['note'] = f'hashed from `{binding["file"]}` in the uploaded directory'
    lines = [
        f'# {repo["repo_id"]}',
        '',
        'This card is generated by `jdewitt publish` from an evidence file. It carries no number',
        'the evidence file does not resolve from an artifact named below, and every row that was',
        'not measured says so. Rows labelled *declared* are identity strings from the evidence',
        'file, not measurements.',
        '',
        f'- Repository: `{repo["repo_id"]}` ({repo["visibility"]})',
        f'- Licence: `{repo["licence"]}` (declared in the evidence file)',
    ]
    if evidence_path is not None:
        # The file's name, not its absolute path: a card on the Hub should read the
        # same whoever renders it, and a machine path is noise to a reader.
        lines.append(f'- Evidence: `{Path(evidence_path).name}` '
                     f'(sha256 `{sha256_file(evidence_path)}`)')
    else:
        lines.append('- Evidence: not recorded (the card was rendered without an evidence path)')
    lines.append(f'- Artifact file: `{artifact_name}`')
    lines.append('')

    for section, rows in CARD_LAYOUT:
        lines += [f'## {section}', '']
        for row, label, _shape in rows:
            entry = by_row[row]
            suffix = ''
            if entry['state'] == 'measured':
                suffix = f' — source `{entry["source"]}` `{entry["locator"]}`'
                measured_on = entry['measured_on']
                if measured_on and str(measured_on).lower() != str(by_row['artifact.sha256']['text']).lower():
                    suffix += f' (measured on `{measured_on}`, not on this artifact)'
            elif entry['state'] == 'verified':
                suffix = f' — {entry["note"]}'
            elif entry['state'] == DECLARED:
                suffix = f' — {entry["note"]}'
            else:
                suffix = f' — {entry["note"]}' if entry['note'] else ''
            lines.append(f'- **{label}**: {entry["text"]}{suffix}')
        lines.append('')

    lines += ['## Evidence sources', '',
              '| artifact | sha256 | digest check |', '| --- | --- | --- |']
    for name, pin in sorted(document['sources'].items()):
        path = Path(root) / name
        actual = sha256_file(path)
        check = 'pinned and verified' if pin == actual else 'recomputed, no pin recorded'
        lines.append(f'| `{name}` | `{actual}` | {check} |')
    lines.append('')

    lines += ['## Reproduction', '', '```sh']
    lines += [str(command) for command in document['reproduction']]
    lines += ['```', '',
              'Every measurement above is recomputed from a source in this table by the locator',
              'printed beside it; a row that says `not measured` has no artifact behind it and is',
              'not a claim.', '']
    return '\n'.join(lines)


def _upload_set(model_dir):
    """(files, problems) for the upload plan; symlinks and empty dirs are refused."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(model_dir)
    files, links = [], []
    for path in sorted(model_dir.rglob('*')):
        relative = path.relative_to(model_dir)
        if any(part in SKIP_NAMES for part in relative.parts):
            continue
        if path.is_symlink():
            links.append(relative.as_posix())
            continue
        if not path.is_file() or path.name.startswith('.'):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        files.append({'name': relative.as_posix(), 'bytes': path.stat().st_size,
                      'sha256': sha256_file(path)})
    if links:
        raise PublishRefused(PUBLISH_SYMLINK_REFUSED,
                             f'the upload set would follow symlinks ({", ".join(sorted(links)[:4])}); '
                             f'a model repository holds plain files, and a link hides what bytes '
                             f'ship')
    if not files:
        raise PublishRefused(PUBLISH_EMPTY_DIR,
                             f'{model_dir} holds no plain file to upload; nothing would be published')
    return files


def _artifact_binding(model_dir, document, root):
    """Bind the directory's one .gguf to the sha256 and byte count the card will name.

    The identity rows of the card are only useful if the bytes being uploaded are the
    bytes they describe, so this is a gate, not a note: the directory must hold
    exactly one .gguf, and its sha256 and size must equal what the evidence resolves.
    """
    ggufs = sorted(path for path in Path(model_dir).rglob('*.gguf') if path.is_file())
    sha_entry = _measurement_entry(document, 'artifact.sha256', 'artifact sha256', 'text', root)
    size_entry = _measurement_entry(document, 'artifact.bytes', 'artifact bytes', 'text', root)
    if len(ggufs) != 1:
        raise PublishRefused(
            PUBLISH_ARTIFACT_DIGEST_MISMATCH,
            f'artifact.sha256: the model directory holds {len(ggufs)} .gguf files '
            f'({", ".join(path.name for path in ggufs[:4]) or "none"}); exactly one is required, '
            f'because the card names one artifact and the directory has to carry it')
    path = ggufs[0]
    actual_sha, actual_bytes = sha256_file(path), path.stat().st_size
    if sha_entry['state'] != 'measured' and sha_entry['state'] != DECLARED:
        raise PublishRefused(EVIDENCE_INVALID,
                             'artifact.sha256: the card must name the published bytes, so this row '
                             'cannot be "not measured"')
    if sha_entry['text'] != actual_sha:
        raise PublishRefused(
            PUBLISH_ARTIFACT_DIGEST_MISMATCH,
            f'artifact.sha256: {path.name} hashes to {actual_sha}, the evidence says '
            f'{sha_entry["text"]}; the card would name bytes this directory does not carry')
    if size_entry['state'] in ('measured', DECLARED) and size_entry['text'] != str(actual_bytes):
        raise PublishRefused(
            PUBLISH_ARTIFACT_DIGEST_MISMATCH,
            f'artifact.bytes: {path.name} is {actual_bytes} bytes, the evidence says '
            f'{size_entry["text"]}')
    return {'state': 'verified', 'file': path.name, 'sha256': actual_sha,
            'bytes': actual_bytes, 'expected_sha256': sha_entry['text']}


def publish(evidence, model_dir, repo_id=None, private=None, yes=False, token=None,
            root='.', card_out=None, api=None):
    """Gate, render, and (only with yes + token) upload. Returns one report dict."""
    root = Path(root)
    model_dir = Path(model_dir)
    evidence_path = Path(evidence)
    document = json.loads(evidence_path.read_text())
    problems = validate_evidence(document, root)
    if problems:
        first = problems[0]
        detail = '; '.join(problem['message'] for problem in problems[:6])
        if len(problems) > 6:
            detail += f'; ({len(problems)} problems total)'
        raise PublishRefused(first['code'],
                             f'{detail}. Offending row: {first["row"]}')

    files = _upload_set(model_dir)
    binding = _artifact_binding(model_dir, document, root)

    card = render_card(document, root, evidence_path, binding=binding)
    repo = document['repo']
    resolved_repo = repo_id or repo['repo_id']
    resolved_private = repo['visibility'] == 'private' if private is None else private
    report = {
        'schema': CARD_SCHEMA,
        'command': 'publish',
        'action': 'upload' if yes else 'dry-run',
        'repo': {'repo_id': resolved_repo, 'private': bool(resolved_private),
                 'declared_visibility': repo['visibility'], 'licence': repo['licence'],
                 'tags': list(repo.get('tags') or [])},
        'evidence': {'path': str(evidence_path), 'sha256': sha256_file(evidence_path),
                     'sources': [{'path': name, 'sha256': sha256_file(root / name),
                                  'pinned': pin == sha256_file(root / name)}
                                 for name, pin in sorted(document['sources'].items())]},
        'artifact': {'path': model_dir.name, 'sha256': binding['sha256'],
                     'bytes': binding['bytes'], 'binding': binding},
        'upload': {'folder': str(Path(model_dir)), 'files': files,
                   'total_bytes': sum(item['bytes'] for item in files)},
        'card': {'name': CARD_NAME, 'sha256': hashlib.sha256(card.encode()).hexdigest(),
                 'markdown': card, 'written': None},
        'network': 'none',
    }

    if card_out is not None:
        atomic_text(Path(card_out), card)
        report['card']['written'] = str(Path(card_out))

    if not yes:
        report['next'] = [
            with_comment(cli_line('publish', '--evidence', evidence_path,
                                  '--model-dir', model_dir, '--yes'),
                         'after setting HF_TOKEN; a dry run writes nothing and calls no network'),
            with_comment(cli_line('verify-artifact', evidence_path),
                         'shape of the evidence file'),
        ]
        return report

    token = token or next((os.environ.get(name) for name in TOKEN_VARIABLES
                           if os.environ.get(name)), None)
    if not token:
        raise PublishRefused(
            PUBLISH_TOKEN_MISSING,
            '--yes was passed but no Hub token is in the environment; set '
            + ' or '.join(TOKEN_VARIABLES)
            + '. Nothing was created and nothing was uploaded')
    card_path = Path(model_dir) / CARD_NAME
    if card_path.exists() and card_path.read_bytes() != card.encode():
        raise PublishRefused(
            CARD_EXISTS,
            f'{card_path} exists and differs from the rendered card; a hand-edited card would '
            f'claim a provenance this run cannot reproduce. Move it aside or pass --card-out')
    atomic_text(card_path, card)
    report['card']['written'] = str(card_path)

    if api is None:
        from huggingface_hub import HfApi  # lazy: a dry run never imports this
        api = HfApi(token=token)
    api.create_repo(repo_id=resolved_repo, repo_type='model', private=bool(resolved_private),
                    exist_ok=True)
    commit = api.upload_folder(folder_path=str(Path(model_dir)), repo_id=resolved_repo,
                               repo_type='model',
                               commit_message=f'publish {resolved_repo} from evidence '
                                              f'{report["evidence"]["sha256"][:12]}')
    report['network'] = 'hub'
    report['commit'] = {'oid': getattr(commit, 'oid', None),
                        'url': getattr(commit, 'commit_url', None)}
    planned = {item['name'] for item in files} | {CARD_NAME}
    try:
        observed = [getattr(item, 'path', None) or getattr(item, 'rfilename', '')
                    for item in api.list_repo_tree(resolved_repo, repo_type='model',
                                                   recursive=True)]
        observed = {name for name in observed if name}
    except (OSError, ValueError, RuntimeError) as error:
        observed = None
        report['readback'] = {'verified_online': False, 'files_observed': None,
                              'missing': sorted(planned),
                              'detail': f'readback failed: {type(error).__name__}: {error}'}
    if observed is not None:
        missing = sorted(planned - observed)
        report['readback'] = {'verified_online': not missing, 'files_observed': len(observed),
                              'missing': missing,
                              'detail': 'every planned file was read back from the Hub'
                                        if not missing else
                                        f'{len(missing)} planned file(s) were not read back'}
    report['valid'] = report['readback']['verified_online']
    report['next'] = [with_comment(cli_line('publish', '--evidence', evidence_path,
                                            '--model-dir', model_dir),
                                   're-run the dry run to confirm the plan against this card')]
    return report


def publish_command(args):
    """CLI front door: one report; `valid` is false when a readback came up short."""
    return publish(args.evidence, args.model_dir, repo_id=args.repo_id,
                   private=True if args.private else None, yes=args.yes,
                   root=args.root, card_out=args.card_out)
