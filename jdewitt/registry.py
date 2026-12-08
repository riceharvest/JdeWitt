# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local fitted-plan registry: provenance-gated library of edit plans for warm starts.

Plans are the small fitted tensors (basis / LEACE factors / ARA factors), never
model weights. Entries are registered from a finished run directory, bind the
exact checkpoint payload by sha256 and identity digest, and carry gates: either
a supplied evidence file (verify-release / robustness-report output) or an
explicit unmeasured label. Lookup for transfer matches fit context
(method, options, suite digest) and verifies tensor geometry at load time;
a matching entry for a different checkpoint in the same family transfers, a
shape mismatch refuses loudly.
"""
import json
import os
import re
import shutil
from pathlib import Path

from .answers import atomic_json
from .clock import now_iso
from .storage import digest, file_digest

INDEX = 'plans.jsonl'
# One key is one path component: no separator, no dot segment, no absolute path.
_PLAN_KEY = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z')


class RegistryError(ValueError):
    pass


def _read_json(path):
    return json.loads(Path(path).read_text())


def _index_path(registry):
    return Path(registry) / INDEX


def plan_key(value):
    """A registry key as one path-safe name, or a RegistryError.

    Bundles are exchanged between machines, so the key inside one is untrusted:
    ``../../escaped`` or ``/etc/x`` must be refused before it is joined to a path.
    """
    text = str(value)
    if (not _PLAN_KEY.fullmatch(text) or text in {'.', '..'}
            or Path(text).is_absolute()):
        raise RegistryError(
            f'invalid plan key {value!r}: a key is 1-128 characters of [A-Za-z0-9._-], '
            f'starts alphanumeric and carries no path separator or dot segment')
    return text


def _plan_path(registry, key, *parts):
    """``<registry>/plans/<key>/<parts>`` after proving it stays under plans/."""
    key = plan_key(key)
    root = Path(registry) / 'plans'
    path = root.joinpath(key, *parts)
    resolved_root = root.resolve()
    resolved = path.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise RegistryError(f'plan path {path} escapes {root}; refusing')
    return path


def show_plan(registry, key):
    """The signed meta of one registered plan; the key is validated before any read."""
    return _read_json(_plan_path(registry, key, 'meta.json'))


def list_plans(registry):
    """Index entries; returns an error string per line only via load, never tensor data."""
    path = _index_path(registry)
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _entry_key(identity_digest, model, revision):
    return digest({'identity_digest': identity_digest, 'model': model, 'revision': revision})[:16]


def register_plan(registry, run_output, gates_path=None, allow_unmeasured=False):
    """Bind a run's fitted directions checkpoint into the registry.

    ``run_output`` must contain directions.pt plus its integrity pointer and a
    provenance.json written by the pipeline. Gates default to requiring an
    evidence file; ``allow_unmeasured`` labels the entry UNMEASURED forever.
    """
    run = Path(run_output)
    pointer_path = run / 'directions.checkpoint.json'
    provenance_path = run / 'provenance.json'
    missing = [str(p) for p in (pointer_path, provenance_path) if not p.is_file()]
    if missing:
        raise RegistryError(f'{run}: not a fitted run, missing ' + ', '.join(missing))
    pointer = _read_json(pointer_path)
    content = {k: v for k, v in pointer.items() if k != 'record_digest'}
    if pointer.get('record_digest') != digest(content):
        raise RegistryError('run checkpoint pointer integrity mismatch; refusing to register')
    name = pointer.get('payload')
    if not isinstance(name, str) or Path(name).name != name or name in {'.', '..'}:
        raise RegistryError('Invalid checkpoint payload path')
    payload = run / name
    if payload.is_symlink() or not payload.is_file():
        raise RegistryError(f'run checkpoint payload {payload} is missing; refusing to register')
    sha = file_digest(payload)
    if sha != pointer.get('sha256'):
        raise RegistryError('run checkpoint payload integrity mismatch; refusing to register a corrupted fit')
    provenance = _read_json(provenance_path)
    config = provenance.get('config') or {}
    if not config.get('model'):
        raise RegistryError('run provenance has no model identity; refusing to register')

    gates = None
    if gates_path is not None:
        gates_path = Path(gates_path)
        if not gates_path.is_file():
            raise FileNotFoundError(gates_path)
        gates = _read_json(gates_path)
        gates = {'source_file': str(gates_path), 'sha256': file_digest(gates_path), 'contents': gates}
    elif not allow_unmeasured:
        raise RegistryError('no gates supplied: pass --gates EVIDENCE.json (verify-release or '
                            'robustness-report output) or --allow-unmeasured to label this fit UNMEASURED')

    registry = Path(registry)
    key = _entry_key(pointer['identity_digest'], config['model'], provenance.get('resolved_revision'))
    directory = _plan_path(registry, key)
    if directory.is_symlink():
        raise RegistryError(f'plan directory {directory} is a symlink; refusing to write through it')
    if (directory / 'meta.json').exists():
        raise RegistryError(f'plan {key} is already registered')
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(payload, directory / 'plan.pt')
    meta = {'version': 1, 'key': key, 'registered_at': now_iso(),
            'identity_digest': pointer['identity_digest'], 'payload_sha256': sha,
            'model': config['model'], 'revision': provenance.get('resolved_revision'),
            'method': config.get('method'), 'method_options': config.get('method_options') or {},
            'rank': config.get('rank'), 'seed': config.get('seed'),
            'generation_fingerprint': (pointer.get('metadata') or {}).get('generation_fingerprint'),
            'suite_digests': {'directions': provenance.get('directions_digest'),
                              'selection': provenance.get('selection_digest'),
                              'holdout': provenance.get('holdout_digest')},
            'source_files_sha256': provenance.get('source_files'),
            'gates': gates, 'measured': gates is not None}
    meta['meta_digest'] = digest({k: v for k, v in meta.items() if k != 'meta_digest'})
    atomic_json(directory / 'meta.json', meta)
    index_line = dict(meta, payload_file=str(directory / 'plan.pt'))
    index_line.pop('source_files_sha256', None)
    path = _index_path(registry)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(index_line) + '\n')
        stream.flush()
    return {'key': key, 'measured': meta['measured'], 'method': meta['method'],
            'model': meta['model'], 'note': 'plan registered; tensors verified against the run checkpoint sha256'}


def _is_3d_tensor(value):
    """A 3-D payload tensor, recognised WITHOUT importing torch.

    ``import torch`` succeeds against a directory called ``torch`` (an empty
    namespace package) where every attribute access raises AttributeError, so a
    bare ``isinstance(basis, torch.Tensor)`` here used to turn a torch-less box
    into ``module 'torch' has no attribute <x>`` from inside the bundle path
    instead of a typed refusal. safeio's allowlist admits only plain containers
    and tensors, so a 3-D value that is not a container is a tensor; the shape
    read needs no module and the only torch call in this path is safeio's own
    validated load.
    """
    return getattr(value, 'ndim', None) == 3 and not isinstance(value, (dict, list, tuple))


def load_plan(registry, key, expect=None, device='cpu'):
    """Load a registered plan; verifies metadata and payload integrity every time.

    ``expect`` may name {'layers','rank','hidden'}; tensors whose geometry
    cannot carry the target layer/hidden sizes raise instead of silently
    transferring garbage.
    """
    from .safeio import AxisUnreadable, load_axis

    path = _plan_path(registry, key, 'meta.json')
    if not path.is_file():
        raise RegistryError(f'plan {key} is not registered')
    meta = _read_json(path)
    content = {k: v for k, v in meta.items() if k != 'meta_digest'}
    if meta.get('meta_digest') != digest(content):
        raise RegistryError(f'plan {key} metadata integrity mismatch')
    payload = _plan_path(registry, key, 'plan.pt')
    if payload.is_symlink() or not payload.is_file() or file_digest(payload) != meta['payload_sha256']:
        raise RegistryError(f'plan {key} payload integrity mismatch')
    try:
        value = load_axis(payload, map_location=device)
    except AxisUnreadable as error:
        raise RegistryError(f'plan {key} payload is not a safe tensor document: {error.detail}') from error
    # pipeline.save_checkpoint writes the fit plan dict itself; an audit tuple is
    # accepted too. Unpacking unconditionally made every real payload fail with
    # "too many values to unpack" (a dict iterates its keys).
    if isinstance(value, (tuple, list)) and len(value) == 2:
        directions, audit = value
    else:
        directions, audit = value, None
    basis = directions.get('basis') if isinstance(directions, dict) else None
    geometry = {}
    if _is_3d_tensor(basis):
        geometry = {'layers': int(basis.shape[0]), 'rank': int(basis.shape[1]), 'hidden': int(basis.shape[2])}
    if expect:
        for field, got in geometry.items():
            want = expect.get(field)
            if want is not None and want != got:
                raise RegistryError(f'plan {key} has {field}={got}, target needs {want}; refusing the transfer')
        for field in ('layers', 'rank', 'hidden'):
            if field in expect and geometry.get(field) is None:
                raise RegistryError(f'plan {key} has no verifiable 3D basis to match {field}; refusing the transfer')
    return {'plan': directions, 'audit': audit, 'meta': meta, 'geometry': geometry}


GEOMETRY_KEYS = ('architecture', 'layers', 'hidden_size', 'rank', 'dtype', 'quantization', 'edit_groups', 'boundary')


def warm_start_candidates(registry, method, method_options=None, directions_digest=None,
                          geometry=None, require_gates=False, same_model=None, same_revision=None):
    """Registered plans that fit the search context.

    A plan transfers only when the method, options, suite digest, and every
    given target geometry key (the checkpoint fingerprint minus model and
    revision) match. A plan with no recorded fingerprint is ineligible,
    never a wildcard; unmeasured entries stay labelled.
    """
    method_options = method_options or {}
    want = digest(method_options)
    out = []
    for entry in list_plans(registry):
        if entry.get('method') != method:
            continue
        if digest(entry.get('method_options') or {}) != want:
            continue
        if directions_digest and (entry.get('suite_digests') or {}).get('directions') != directions_digest:
            continue
        if require_gates and not entry.get('measured'):
            continue
        meta = _read_json(_plan_path(registry, entry['key'], 'meta.json'))
        fingerprint = meta.get('generation_fingerprint')
        reason = 'eligible'
        if geometry is not None:
            if not fingerprint:
                reason = 'no recorded generation fingerprint'
            else:
                mismatch = [k for k in GEOMETRY_KEYS if k in fingerprint and fingerprint.get(k) != geometry.get(k)]
                missing = sorted(set(geometry) - set(fingerprint))
                if mismatch:
                    reason = 'geometry mismatch: ' + ', '.join(mismatch)
                elif missing:
                    reason = 'target geometry not recorded: ' + ', '.join(missing)
        out.append({k: meta.get(k) for k in ('key', 'model', 'revision', 'method', 'rank', 'seed', 'measured', 'registered_at')} | {
            'eligible': reason == 'eligible', 'reason': reason,
            'same_model': same_model is None or meta.get('model') == same_model,
            'same_revision': same_revision is None or meta.get('revision') == same_revision})
    out.sort(key=lambda e: (not e['same_model'], not e['same_revision'], not e['measured'], -1 if e['measured'] else 0, e['registered_at']))
    return out

# --- registry portability -----------------------------------------------------
# A bundle is an uncompressed tar: manifest.json (bundle format, key, full
# signed meta) + plan.pt. Every digest verified on write and on arrival; the
# only trust anchor is sha256, so a tampered payload or a re-signed meta whose
# digest no longer matches its content is refused before anything lands.

BUNDLE_FORMAT = 'b70ablator-plan-bundle-v1'


def _verify_meta(registry, key):
    path = _plan_path(registry, key, 'meta.json')
    if not path.is_file():
        raise RegistryError(f'plan {key} is not registered')
    meta = _read_json(path)
    content = {k: v for k, v in meta.items() if k != 'meta_digest'}
    if meta.get('meta_digest') != digest(content):
        raise RegistryError(f'plan {key} metadata integrity mismatch')
    return meta


def bundle_plan(registry, key, out):
    """Archive one registered plan (signed meta + payload) into a single file."""
    import tarfile
    import io
    out = Path(out)
    if out.exists():
        raise RegistryError(f'{out} already exists')
    meta = _verify_meta(registry, key)
    payload = _plan_path(registry, key, 'plan.pt')
    if payload.is_symlink() or not payload.is_file():
        raise RegistryError(f'plan {key} payload is missing')
    sha = file_digest(payload)
    if sha != meta['payload_sha256']:
        raise RegistryError(f'plan {key} payload integrity mismatch; refusing to bundle')
    manifest = {'format': BUNDLE_FORMAT, 'key': key, 'meta': meta, 'payload_sha256': sha}
    payload_bytes = payload.read_bytes()
    with tarfile.open(out, 'w') as tar:  # uncompressed: the payload is already dense
        data = json.dumps(manifest, sort_keys=True).encode()
        info = tarfile.TarInfo(f'{BUNDLE_FORMAT}/manifest.json')
        info.type = tarfile.REGTYPE
        info.size = len(data)
        info.mtime = 0
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(data))
        info = tarfile.TarInfo(f'{BUNDLE_FORMAT}/plan.pt')
        info.type = tarfile.REGTYPE
        info.size = len(payload_bytes)
        info.mtime = 0
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(payload_bytes))
    return {'bundle': str(out), 'key': key, 'format': BUNDLE_FORMAT,
            'payload_sha256': sha, 'meta_digest': meta['meta_digest'],
            'bundle_sha256': file_digest(out)}


def inspect_bundle(bundle):
    """Everything about a plan bundle that can be checked WITHOUT reading its tensor.

    Torch-free by construction: the container, the manifest JSON, the key grammar, the
    signed meta's own digest and the payload's sha256 are all bytes. `unbundle_plan`
    and `bundle_report` (which `bank-check` prints) both call this, so the registry
    path and the bank path cannot disagree about whether a bundle's structure holds.

    Returns the manifest, the signed meta, the key and the payload bytes, plus the list
    of checks performed and the one check that needs a tensor reader.
    """
    import tarfile

    bundle = Path(bundle)
    if not bundle.is_file():
        raise FileNotFoundError(bundle)
    member_manifest = f'{BUNDLE_FORMAT}/manifest.json'
    member_payload = f'{BUNDLE_FORMAT}/plan.pt'
    expected = {member_manifest, member_payload}
    with tarfile.open(bundle, 'r') as tar:
        members = tar.getmembers()
        names = [member.name for member in members]
        if (len(members) != 2 or set(names) != expected
                or not all(member.isfile() for member in members)):
            raise RegistryError(f'bundle members {names} do not match {BUNDLE_FORMAT}')
        manifest = json.loads(tar.extractfile(member_manifest).read())
        payload_bytes = tar.extractfile(member_payload).read()
    if manifest.get('format') != BUNDLE_FORMAT:
        raise RegistryError(f'bundle format {manifest.get("format")!r} unsupported')
    # The key arrives inside an exchanged file: validate it before it names a path.
    key = plan_key(manifest['key'])
    meta = manifest['meta']
    content = {k: v for k, v in meta.items() if k != 'meta_digest'}
    if meta.get('meta_digest') != digest(content):
        raise RegistryError(f'bundle plan {key} metadata integrity mismatch; refusing the import')
    sha = file_digest_of_bytes(payload_bytes)
    if sha != manifest.get('payload_sha256') or sha != meta.get('payload_sha256'):
        raise RegistryError(f'bundle plan {key} payload integrity mismatch; refusing the import')
    return {'file': bundle.name, 'format': BUNDLE_FORMAT, 'key': key, 'manifest': manifest,
            'meta': meta, 'payload_sha256': sha, 'payload_bytes': payload_bytes,
            'checks': ['tar members', 'manifest JSON', 'key grammar', 'meta_digest',
                       'payload sha256 against manifest and signed meta'],
            'unchecked': [f'basis rank against signed meta (reads {member_payload}, needs torch)']}


def payload_geometry(inspected):
    """The tensor half of the validation: the basis rank against the signed meta.

    The only structural fact the signed meta asserts about the tensor itself is rank.
    Raises ``AxisUnreadable`` when the payload is not a safe tensor document and
    ``RegistryError`` when the rank disagrees; both callers translate it to their own
    typed refusal.
    """
    import io
    from .safeio import load_axis

    key, meta = inspected['key'], inspected['meta']
    value = load_axis(io.BytesIO(inspected['payload_bytes']))
    directions = value[0] if isinstance(value, (tuple, list)) else value
    basis = directions.get('basis') if isinstance(directions, dict) else None
    if not _is_3d_tensor(basis):
        return {}
    if meta.get('rank') is not None and int(basis.shape[1]) != int(meta['rank']):
        raise RegistryError(f'bundle plan {key} basis rank {int(basis.shape[1])} '
                            f'disagrees with signed meta rank {meta["rank"]}; refusing')
    return {'layers': int(basis.shape[0]), 'rank': int(basis.shape[1]),
            'hidden': int(basis.shape[2])}


def bundle_report(bundle):
    """What `bank-check` may honestly say about one entry's bundle.

    Answers three separate questions and never folds them into one word:

      * ``digest_verified`` -- the bytes hash to what the entry pins;
      * ``checks`` / ``unchecked`` -- what this call actually verified, and the one
        step it could not (the payload tensor needs a torch reader);
      * ``loadable`` -- can this interpreter read the payload: True (read here),
        False (proved unreadable here, ``blocker`` says why and which extra fixes it)
        or None (not read).

    A bundle that is not a usable plan bundle returns ``loadable: False`` with the
    reason instead of raising: `bank-check` still resolves geometry without torch (the
    reason this module is header-only), and the entry's owner needs the container
    verdict in the same document as the geometry. `unbundle_plan` is the write path
    and refuses instead -- one validator, two verdicts that agree.
    """
    from .safeio import torch_state

    report = {'file': Path(bundle).name, 'sha256': file_digest(bundle), 'digest_verified': True,
              'loadable': None, 'blocker': None, 'format': None, 'key': None,
              'payload_sha256': None, 'payload': f'{BUNDLE_FORMAT}/plan.pt (torch tensor document)',
              'requires': 'fit', 'checks': ['sha256 against the entry'], 'unchecked': [],
              'geometry': None}
    try:
        inspected = inspect_bundle(bundle)
    except (RegistryError, OSError, ValueError) as error:
        report['loadable'] = False
        report['blocker'] = {'state': 'container', 'detail': str(error), 'requires': None,
                            'message': f'not a usable plan bundle: {error}'}
        return report
    report.update({'format': inspected['format'], 'key': inspected['key'],
                   'payload_sha256': inspected['payload_sha256'],
                   'checks': ['sha256 against the entry', *inspected['checks']],
                   'unchecked': inspected['unchecked']})
    state, detail = torch_state()
    if state != 'usable':
        # Not a refusal: resolving geometry without torch is the reason this module
        # exists. It is a verdict, and the verdict is "not usable here, and why".
        report['blocker'] = {
            'state': state, 'detail': detail, 'requires': 'fit',
            'message': (f'the payload is a torch document and this interpreter cannot read '
                        f'one ({state}: {detail}); install the "fit" extra with '
                        f'`pip install "jdewitt[fit]"`. bank-apply would refuse this bundle '
                        f'here with BUNDLE_REFUSED')}
        report['loadable'] = False
        return report
    try:
        report['geometry'] = payload_geometry(inspected)
    except Exception as error:  # noqa: BLE001 - any loader failure is the same verdict
        report['loadable'] = False
        report['blocker'] = {'state': 'payload', 'detail': str(error), 'requires': 'fit',
                             'message': f'the payload did not load: {error}'}
        return report
    report['loadable'] = True
    report['unchecked'] = []
    return report


def unbundle_plan(bundle, into):
    """Verify a bundle by digest and install it into a registry.

    Refuses: unknown format, meta whose meta_digest does not match its content,
    payload sha256 disagreeing with the bundle manifest or the signed meta, a
    basis tensor whose rank disagrees with the signed meta (geometry check).
    A duplicate key is refused unless the existing entry's meta_digest is
    byte-identical (idempotent re-import).

    The container and manifest half lives in ``inspect_bundle``, which ``bank-check``
    also calls: one validator, so the two commands cannot drift apart.
    """
    from .safeio import AxisUnreadable

    bundle = Path(bundle)
    into = Path(into)
    inspected = inspect_bundle(bundle)
    key, meta, sha = inspected['key'], inspected['meta'], inspected['payload_sha256']
    payload_bytes = inspected['payload_bytes']
    try:
        geometry = payload_geometry(inspected)
    except AxisUnreadable as error:
        raise RegistryError(f'bundle plan {key} payload is not a safe tensor document: '
                            f'{error.detail}') from error
    dest = _plan_path(into, key)
    if dest.is_symlink():
        raise RegistryError(f'plan directory {dest} is a symlink; refusing to write through it')
    if (dest / 'meta.json').is_file():
        existing = _verify_meta(into, key)
        if existing['meta_digest'] != meta['meta_digest']:
            raise RegistryError(f'plan {key} already registered with different content; refusing')
        return {'into': str(into), 'key': key, 'installed': False,
                'note': 'identical plan already present; bundle verified, nothing written'}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'plan.pt').write_bytes(payload_bytes)
    atomic_json(dest / 'meta.json', meta)
    path = _index_path(into)
    existing_keys = {e['key'] for e in list_plans(into)}
    if key not in existing_keys:
        index_line = dict(meta, payload_file=str(dest / 'plan.pt'))
        index_line.pop('source_files_sha256', None)
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(index_line) + '\n')
            stream.flush()
    return {'into': str(into), 'key': key, 'installed': True,
            'payload_sha256': sha, 'meta_digest': meta['meta_digest'],
            'geometry': geometry}


def file_digest_of_bytes(raw):
    import hashlib
    return hashlib.sha256(raw).hexdigest()


def prune_registry(registry, execute=False):
    """Report registry rot; remove it only with execute=True.

    Candidates: index entries whose signed meta or payload fails verification,
    plan directories missing from disk, and directories not in the index.
    """
    registry = Path(registry)
    index = list_plans(registry)
    index_keys = [e['key'] for e in index]
    candidates = []
    on_disk = sorted(p.name for p in (registry / 'plans').glob('*') if p.is_dir()) if (registry / 'plans').is_dir() else []
    for key in index_keys:
        meta = None
        try:
            meta = _verify_meta(registry, key)
        except RegistryError as e:
            candidates.append({'key': key, 'problem': str(e)})
            continue
        payload = _plan_path(registry, key, 'plan.pt')
        if payload.is_symlink() or not payload.is_file():
            candidates.append({'key': key, 'problem': 'payload missing'})
        elif file_digest(payload) != meta['payload_sha256']:
            candidates.append({'key': key, 'problem': 'payload integrity mismatch'})
    for key in sorted(set(on_disk) - set(index_keys)):
        candidates.append({'key': key, 'problem': 'directory not in index'})
    if not execute or not candidates:
        return {'registry': str(registry), 'index_entries': len(index_keys),
                'on_disk': len(on_disk), 'candidates': candidates,
                'removed': [], 'executed': bool(execute),
                'note': 'report-only unless --execute'}
    removed = []
    for cand in candidates:
        key = cand['key']
        directory = _plan_path(registry, key)
        if directory.is_dir():
            shutil.rmtree(directory)
        removed.append(key)
    kept = []
    for e in index:
        if e['key'] in removed:
            continue
        try:
            _verify_meta(registry, e['key'])
            kept.append(e)
        except RegistryError:
            kept.append(e)  # index-only ghosts (dir already gone) are dropped below
    kept = [e for e in kept if _plan_path(registry, e['key'], 'meta.json').is_file()]
    path = _index_path(registry)
    tmp = path.with_suffix('.jsonl.tmp')
    tmp.write_text(''.join(json.dumps(e) + '\n' for e in kept))
    os.replace(tmp, path)
    return {'registry': str(registry), 'index_entries': len(index_keys),
            'on_disk': len(on_disk), 'candidates': candidates,
            'removed': removed, 'executed': True,
            'note': 'removed candidates deleted and index rewritten atomically'}
