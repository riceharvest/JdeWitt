# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provenance checks from files alone: recompute an edit fingerprint, test same-edit.

A release says "81 matrices changed, 1,111 untouched". ``rewrite.rewrite_with_edits``
emits that as a fingerprint; this module recomputes what the FILES can prove of it from
the pristine and edited artifacts, byte comparison first, dequantized difference second.

What the files cannot prove is stated, not faked: the writer's ``edit_sha256`` hashes the
fitted axes and ``scale`` multiplies them, but a file only holds ``-scale * a^T (a W)``
re-encoded at a lower precision, so the axes, their norms and the scale are not
recoverable bit-exactly. Those fields come back ``not_recomputable``; what is recomputed
is the changed-tensor set, counts, layers, written type and the per-layer delta norms.
Every report states sampled vs total so a partial check cannot read as a full one.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import zlib
from pathlib import Path

import numpy as np

from .quants import type_name_for_id

FLOATS = {'F32': np.float32, 'F16': np.float16}
# The sidecar-claim contract a CPU writer can leave beside an artifact it wrote.
# A writer that CANNOT embed a fingerprint in the file's metadata (an explicit
# delta edit, a safetensors repack) writes this JSON next to the output; verify
# finds it when no --claim is given, checks that it binds THIS pristine/edited
# pair by sha256, then compares the fingerprint field by field exactly as it does
# a metadata block. One schema, one filename, one acceptance path.
CLAIM_SCHEMA = 'jdewitt-claim-v1'
CLAIM_SUFFIX = '.jdewitt-claim.json'
RECOMPUTABLE = ('edited', 'untouched', 'layers', 'edit_type')
# The verdicts that mean the comparison held, the one that means there was nothing
# to compare, and the exit code that says so out loud (documented in `commands`).
HOLDS = ('recomputes', 'same edit')
NOTHING = ('unverifiable',)
NOTHING_TO_COMPARE = 3
# The third state, and the reason it exists: a pair that DIFFERS with nothing to certify it
# is not "nothing to compare" — something is there to certify and no claim certified it. It
# used to leave as NOTHING_TO_COMPARE, which told an agent branching on the code that
# nothing had been contradicted about a pair whose bytes plainly differ.
UNVERIFIED = ('unverified edit',)
EDIT_WITHOUT_CLAIM = 4
NOT_RECOMPUTABLE = {
    'edit_sha256': 'hashes the fitted axes (or the explicit delta, for a delta edit); '\
                   'the file holds the re-encoded delta, not the axis',
    'axis_norm_by_layer': 'axis norm and scale are inseparable in the stored delta',
    'scale': 'scale multiplies the axis; only their product survives in the file',
    'axis_space': 'output/input projection is not identifiable from one file pair',
    'certified': 'certification is the agent shape read on the shipped bytes (R2); a file field cannot carry it',
    'adapter_screen_state': 'screened on the adapter over the pristine artifact, not on these bytes (R8)',
    'screen_source': 'provenance of the screen, not a property of these bytes',
    'residual_refusals': 'residual rows were screened on the adapter curve, not on these bytes',
    'residual_undecided': 'an undecided row is not recomputable from file bytes',
    'residual_rows': 'row ids from the adapter screen; there are no bytes to recompute them from',
    'best_effort': 'a process label, not a property of these bytes',
}


def _layer(name):
    match = re.match(r'blk\.(\d+)\.', name)
    return int(match.group(1)) if match else None


def _tensors(path):
    """(container, {name: info}) from the header alone; tensor bytes are memory-mapped.

    Parsing the container directly skips gguf-py's per-string vocabulary decode, which
    costs seconds per file and says nothing about the weights.
    """
    from .ggufwrite import parse_container, tensor_nbytes

    header = parse_container(path)
    mapped = np.memmap(str(path), dtype=np.uint8, mode='r')
    tensors = {}
    for entry in header['tensors']:
        dims = [int(x) for x in entry['dims']]
        start = header['data_base'] + entry['offset']
        raw = mapped[start:start + tensor_nbytes(dims, entry['qtype'])]
        rows = int(np.prod(dims[1:])) if len(dims) > 1 else 1
        tensors[entry['name']] = {
            'name': entry['name'], 'dims': dims, 'raw': raw.reshape(rows, -1),
            'type': type_name_for_id(entry['qtype'])}
    return header, tensors


def _same_bytes(a, b):
    if a['type'] != b['type'] or a['dims'] != b['dims']:
        return False
    left, right = a['raw'], b['raw']
    return all(np.array_equal(left[i:i + 256], right[i:i + 256])
               for i in range(0, left.shape[0], 256))


def _decode_rows(tensor, rows=None):
    """float32 (n, W) rows of a tensor, any source quant type; (W,) tensors are one row."""
    from .ggufio import decode_values

    picked = tensor['raw'] if rows is None else tensor['raw'][rows]
    name = tensor['type']
    if name in FLOATS:
        values = np.ascontiguousarray(picked).view(FLOATS[name]).astype(np.float32)
    else:
        # one call over the packed rows: per-row calls cost ~2 ms of overhead each
        values = decode_values(np.ascontiguousarray(picked).reshape(-1), name)
    return values.reshape(-1, tensor['dims'][0])


def _metadata_fingerprint(header):
    """First string metadata value under a *fingerprint* key that parses as JSON."""
    blob = header['kv_bytes']
    for match in re.finditer(rb'[\w.\-]*fingerprint[\w.\-]*', blob, re.IGNORECASE):
        key, at = match.group(), match.start()
        if at < 8 or int.from_bytes(blob[at - 8:at], 'little') != len(key):
            continue
        end = match.end()
        if int.from_bytes(blob[end:end + 4], 'little') != 8:
            continue
        size = int.from_bytes(blob[end + 4:end + 12], 'little')
        try:
            block = json.loads(blob[end + 12:end + 12 + size])
        except ValueError:
            continue
        if isinstance(block, dict):
            return key.decode(), block
    return None, None


def _changed(base, other):
    """Names of tensors present in both that differ by type, shape or bytes (+ set drift)."""
    changed = [name for name, tensor in base.items()
               if name in other and not _same_bytes(tensor, other[name])]
    return changed, sorted(set(base) - set(other)), sorted(set(other) - set(base))


def fingerprint_claim(pristine, edited):
    """The small block a writer can record for `verify` without decoding a tensor.

    ``recompute`` needs the float values only for the per-layer delta norms; the
    fields a claim asserts (``edited``, ``untouched``, ``layers``, ``edit_type``)
    come from the header and a byte comparison. A range-patching writer must not
    rewrite the GGUF header to append metadata (that moves every tensor offset
    and invalidates its revert sidecar), so this is the block it records in the
    sidecar instead.
    """
    _, base = _tensors(pristine)
    _, edit = _tensors(edited)
    changed, missing, _extra = _changed(base, edit)
    types = sorted({edit[name]['type'] for name in changed})
    layers = sorted({layer for name in changed if (layer := _layer(name)) is not None})
    return {
        'edited': len(changed),
        'untouched': len(base) - len(missing) - len(changed),
        'layers': layers,
        'edit_type': (types[0] if len(types) == 1 else types),
    }


# The revert log a range-patching writer leaves beside the artifact it patched.
# `gguf-revert` accepts both this format and the legacy `.npz` tile list, detected
# by this magic; `verify` used to hand every `--sidecar` to `np.load`, so the log
# the repository's own writer produced could not be read by the subcommand that is
# asked to verify it.
REVERT_LOG_MAGIC = b'JWREVERT2\n'


def revert_log_magic(path):
    """True when ``path`` is a ``JWREVERT2`` revert log rather than an npz tile list.

    A total function on purpose: a file that cannot be read is not a revert log, and
    the caller's own missing-file check reports that case with a better message.
    """
    try:
        with open(path, 'rb') as handle:
            return handle.read(len(REVERT_LOG_MAGIC)) == REVERT_LOG_MAGIC
    except OSError:
        return False


def sidecar_fingerprint(path):
    """The ``fingerprint`` JSON block a revert sidecar recorded, or None.

    A range-patching edit cannot add a metadata key without moving its tensor
    offsets, so the claim travels in the sidecar under ``fingerprint``. The
    sidecar is also a valid input to ``--pristine``: :func:`_pristine_from_sidecar`
    rebuilds the pre-edit bytes when no pristine copy was kept (an in-place edit).

    A ``JWREVERT2`` revert log carries byte regions and two file digests, not a
    writer fingerprint block, so it answers None here instead of reaching
    ``np.load`` and failing with a pickle error; :func:`_pristine_from_revert_log`
    is the path that reads it.
    """
    from .integrity import scan_sidecar

    if revert_log_magic(path):
        return None
    facts = scan_sidecar(Path(path))          # raises SidecarRefused with a named state
    if facts['format'] != 'npz-tiles' or not facts.get('fingerprint'):
        return None
    with np.load(Path(path), allow_pickle=False) as payload:
        if 'fingerprint' not in payload:
            return None
        value = payload['fingerprint']
    text = value.item() if getattr(value, 'shape', None) == () else str(value)
    if isinstance(text, bytes):
        text = text.decode('utf-8')
    block = json.loads(text)
    if not isinstance(block, dict):
        raise ValueError(f'{path} carries a fingerprint that is not a JSON object')
    return block


def _throwaway(edited, suffix):
    """An empty temp file beside the artifact, so the copy stays on one filesystem."""
    import tempfile

    handle, path = tempfile.mkstemp(prefix='jdewitt-verify-', suffix=suffix,
                                    dir=str(Path(edited).parent))
    os.close(handle)
    return path


def _pristine_from_revert_log(edited, log):
    """Rebuild the pre-edit artifact from a ``JWREVERT2`` revert log, on copies only.

    ``ggufio.revert_inplace`` restores a log's regions into the artifact in place and
    then deletes the log, so both are copied to throwaways first: the shipped artifact
    keeps its bytes and the shipped log survives the check. Returns
    ``(temporary pristine path, the revert report)``; the report is the log's own
    statement — ``original_sha256`` (what the pre-edit file hashed to),
    ``patched_sha256`` (what it was patched to), ``byte_exact``, ``complete`` — and is
    what lets this check say which artifact a log belongs to instead of assuming.

    A log that was interrupted before its trailer names no patched digest, and one
    whose regions do not restore to its own pristine digest is a corrupt snapshot.
    Neither can be certified against the file it is offered with, so both refuse and
    say so, naming the format and the command that reverts one.
    """
    import shutil

    from .ggufio import revert_inplace

    pristine, log_copy = _throwaway(edited, '.gguf'), _throwaway(edited, '.revertlog')
    shutil.copy2(edited, pristine)
    shutil.copy2(log, log_copy)
    try:
        # force=True: this runs on COPIES and the result is verified against the log's
        # own pristine digest below, so an interrupted log (no trailer) can still rebuild
        # the pre-edit bytes here without ever touching the artifact it was given.
        facts = revert_inplace(pristine, log_copy, force=True)
    except ValueError as problem:
        Path(pristine).unlink(missing_ok=True)
        # The refusal comes from the restore, which names the copy it was given; the
        # caller needs the artifact it actually passed.
        detail = str(problem).replace(str(pristine), str(edited))
        raise ValueError(
            f'{log} is a JWREVERT2 revert log that does not describe {edited}: {detail}. '
            f'`jdewitt gguf-revert` reverts a log like this one and refuses it on the same '
            f'grounds, so the log and the artifact are not from the same patch') from problem
    finally:
        Path(log_copy).unlink(missing_ok=True)
    if not facts.get('complete'):
        Path(pristine).unlink(missing_ok=True)
        raise ValueError(
            f'{log} is a JWREVERT2 revert log with no trailer: the patch that wrote it did '
            f'not finish, so the log cannot be bound to {edited} and nothing is verified from '
            f'it. `jdewitt gguf-revert` reverts such a log and reports complete: false')
    if facts.get('byte_exact') is False:
        Path(pristine).unlink(missing_ok=True)
        raise ValueError(
            f'{log} is a JWREVERT2 revert log whose regions do not restore to the pristine '
            f'digest it recorded ({str(facts.get("original_sha256"))[:16]}...): the log is '
            f'corrupt or was written over a different file, so no pristine is rebuilt from '
            f'it. `jdewitt gguf-revert` restores the same regions and prints the digest it '
            f'actually reached')
    return pristine, facts


def _pristine_from_sidecar(edited, sidecar):
    """Rebuild the pre-edit artifact from an in-place/range revert sidecar.

    Returns a temporary GGUF path. The caller deletes it. This makes the printed
    ``verify --pristine <sidecar> --edited <artifact>`` command runnable after an
    in-place edit, where no second copy of the original was kept.

    Both sidecar formats are accepted, detected by magic like ``gguf-revert`` does:
    the ``JWREVERT2`` log (restored on copies by :func:`_pristine_from_revert_log`)
    and the legacy ``.npz`` tile list.
    """
    if revert_log_magic(sidecar):
        return _pristine_from_revert_log(edited, sidecar)[0]
    import tempfile

    from . import integrity

    facts = integrity.scan_sidecar(Path(sidecar))   # validates before it parses
    handle, path = tempfile.mkstemp(prefix='jdewitt-verify-pristine-', suffix='.gguf',
                                    dir=str(Path(edited).parent))
    with os.fdopen(handle, 'wb') as writer:
        integrity._copy_then_patch(Path(edited), writer,
                                   integrity.iter_regions(Path(sidecar), facts),
                                   facts['truncate_to'])
    return path


def recompute(pristine, edited):
    """Fingerprint recomputed from two files alone, plus per-tensor rows."""
    _, base = _tensors(pristine)
    _, edit = _tensors(edited)
    changed, missing, extra = _changed(base, edit)
    rows, layer_norms, to_types = [], {}, set()
    digest = hashlib.sha256()
    for name in sorted(changed):
        before, after = base[name], edit[name]
        to_types.add(after['type'])
        digest.update(f"{name}|{after['type']}|{after['dims']}\n".encode())
        row = {'name': name, 'from_type': before['type'], 'to_type': after['type']}
        if before['dims'] != after['dims']:
            row['error'] = 'shape changed'
            rows.append(row)
            continue
        base_values, edit_values = _decode_rows(before), _decode_rows(after)
        delta = float(np.linalg.norm(edit_values - base_values))
        norm = float(np.linalg.norm(base_values))
        row['delta_norm'] = round(delta, 4)
        row['rel_delta'] = round(delta / (norm + 1e-12), 6)
        layer = _layer(name)
        if layer is not None:
            layer_norms[layer] = round(layer_norms.get(layer, 0.0) + delta, 4)
        rows.append(row)
    layers = sorted(layer_norms)
    return {
        'pristine': str(pristine), 'edited': str(edited),
        'tensors_total': len(base), 'tensors_compared': len(base) - len(missing),
        'tensors_decoded': len(rows),
        'fingerprint': {'edited': len(changed), 'untouched': len(base) - len(missing) - len(changed),
                        'layers': layers, 'delta_norm_by_layer': layer_norms,
                        'edit_type': sorted(to_types)[0] if len(to_types) == 1 else sorted(to_types),
                        'changed_set_sha256': digest.hexdigest()[:32]},
        'missing_from_edited': missing[:16], 'extra_in_edited': extra[:16],
        'changed': rows,
        'metadata': {},
    }


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_claim_path(edited):
    """The documented sidecar path: ``<edited>.jdewitt-claim.json``."""
    return Path(str(edited) + CLAIM_SUFFIX)


def build_claim(pristine, edited, *, writer='unknown', extra=None):
    """Fingerprint block bound to the two files, ready to write beside ``edited``.

    The block is derived from the files, never from the writer's intent: a delta
    edit whose quantization rounds every block back to its original bytes makes
    NO change, and a claim built from the planned deltas would say otherwise.
    ``pristine.sha256`` and ``edited.sha256`` bind the claim to this exact pair,
    so verify refuses a claim copied beside a different artifact.
    """
    report = recompute(pristine, edited)
    claim = {
        'schema': CLAIM_SCHEMA,
        'writer': writer,
        'pristine': {'path': str(pristine), 'sha256': _file_sha256(pristine)},
        'edited': {'path': str(edited), 'sha256': _file_sha256(edited)},
        'fingerprint': report['fingerprint'],
        'not_recomputable': dict(NOT_RECOMPUTABLE),
    }
    if extra:
        claim.update(extra)
    return claim


def write_sidecar_claim(pristine, edited, *, writer='unknown', extra=None):
    """Write the sidecar claim and return the record the writer reports."""
    claim = build_claim(pristine, edited, writer=writer, extra=extra)
    path = sidecar_claim_path(edited)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(claim, indent=2, sort_keys=True))
    return {'schema': CLAIM_SCHEMA, 'path': str(path),
            'sha256': _file_sha256(path), 'fingerprint': claim['fingerprint']}


def _read_sidecar_claim(edited):
    path = sidecar_claim_path(edited)
    if not path.is_file():
        return None, None
    try:
        block = json.loads(path.read_text())
    except ValueError as error:
        raise ValueError(f'sidecar claim {path} is not valid JSON: {error}') from error
    if not isinstance(block, dict):
        raise ValueError(f'sidecar claim {path} is not a JSON object')
    return path, block


def _claim_binding(claim, pristine, edited):
    """Problems binding a full claim object to these exact files (empty = bound).

    Applies only to the sidecar shape (a dict carrying ``pristine``/``edited``
    records). A bare fingerprint block has nothing to bind and is accepted as
    before, so every existing ``--claim FINGERPRINT.json`` caller keeps working.
    """
    problems = []
    schema = claim.get('schema')
    if schema is not None and schema != CLAIM_SCHEMA:
        problems.append(f"claim schema {schema!r} is not {CLAIM_SCHEMA!r}")
    for key, path in (('pristine', pristine), ('edited', edited)):
        record = claim.get(key)
        if not isinstance(record, dict):
            continue
        claimed = record.get('sha256')
        if isinstance(claimed, str):
            actual = _file_sha256(path)
            if claimed != actual:
                problems.append(f'{key} sha256 {claimed[:12]}… does not match {actual[:12]}… '
                                f'({path})')
    return problems


# The along-axis factor a removal can have: 0 removed, 1 untouched. Outside it the edit is
# an inversion (negative) or an amplification (>1), and cos/drift cannot tell -- they are
# functions of |factor|. This band is the same one jdewitt.ggufio.SCALE_BAND enforces at
# the writer; verify has to enforce it on a RECORD, because a record is what an artifact
# carries with it and the writer that produced the 27B artifact had no band at all.
SIGN_BAND = (0.0, 1.0)


def sign_check(claim):
    """What a fingerprint itself says about the SIGN of its edit.

    Returns ``(contradictions, warnings)``: text for each. This is not a recomputation --
    it is the record being read for the one field that decides whether the edit is a
    removal or a mirrored copy of the direction it meant to take out. A record that
    states a factor outside the band has already told us the artifact is inverted, and
    a gate that reads it and says "recomputes" is the fault this project keeps finding.
    """
    contradictions, warnings = [], []
    low, high = SIGN_BAND
    factor = claim.get('effective_along_axis_factor')
    if isinstance(factor, (int, float)) and not isinstance(factor, bool):
        if factor < low:
            contradictions.append(
                f'the record states effective_along_axis_factor {factor:+.6f}: the edit '
                f'contains the direction it meant to remove, mirrored and scaled by '
                f'{abs(factor):g} -- an inversion, not a removal')
        elif factor > high:
            contradictions.append(
                f'the record states effective_along_axis_factor {factor:+.6f} > {high}: the '
                f'edit amplified the direction instead of removing it')
    scale = claim.get('scale')
    if (factor is None and isinstance(scale, (int, float)) and not isinstance(scale, bool)
            and scale >= 1.0):
        contradictions.append(
            f'the record states scale {scale:g} and no signed along-axis factor. Under this '
            f"writer's arithmetic the factor is 1 - scale*|axis|^2, so a scale >= 1 is a "
            f'possible inversion and the record does not exclude one. Re-run the edition '
            f'from an artifact that carries a signed factor, or measure the shipped bytes '
            f'with `jdewitt scale-audit --base BASE --edited ARTIFACT`')
    if isinstance(scale, (int, float)) and scale < 0:
        contradictions.append(f'the record states a negative scale ({scale:g}); the sign of '
                              f'the factor cannot be recovered from that')
    return contradictions, warnings


def compare_claim(claim, recomputed):
    """Field-by-field check of a writer fingerprint block against the recomputation."""
    got = recomputed['fingerprint']
    fields, mismatched = {}, []
    for key in RECOMPUTABLE:
        if key not in claim:
            fields[key] = {'status': 'absent_in_claim'}
            continue
        mine = got[key]
        if key == 'edit_type' and not isinstance(claim[key], list):
            mine = mine if isinstance(mine, str) else None
        ok = claim[key] == mine
        fields[key] = {'status': 'match' if ok else 'mismatch', 'claimed': claim[key], 'recomputed': mine}
        if not ok:
            mismatched.append(key)
    for key, reason in NOT_RECOMPUTABLE.items():
        if key in claim:
            fields[key] = {'status': 'not_recomputable', 'reason': reason}
    contradictions, warnings = sign_check(claim)
    if contradictions:
        fields['effective_along_axis_factor'] = {'status': 'mismatch',
                                                 'reason': '; '.join(contradictions),
                                                 'claimed': claim.get('effective_along_axis_factor',
                                                                      claim.get('scale'))}
        mismatched.append('effective_along_axis_factor')
    elif isinstance(claim.get('effective_along_axis_factor'), (int, float)):
        fields['effective_along_axis_factor'] = {
            'status': 'sign_in_band', 'claimed': claim['effective_along_axis_factor'],
            'reason': 'inside the band, but a record is not a recomputation: pass --axes to '
                      'measure the factor on the shipped bytes instead of reading it'}
    checked = sum(1 for item in fields.values() if item['status'] in ('match', 'mismatch'))
    return {'fields': fields, 'fields_checked': checked, 'fields_claimed': len(claim),
            'mismatched': mismatched, 'sign': {'band': list(SIGN_BAND),
                                              'contradictions': contradictions,
                                              'warnings': warnings}}


def _nothing_to_compare(report, pristine, edited, why):
    """The unverifiable verdict, split on whether the two artifacts are the same bytes.

    ``nothing to compare`` describes the CLAIM, not the artifacts. With nothing to compare
    there are two very different worlds and an agent branching on the exit code must be able
    to tell them apart:

    * the files are byte-identical — no edit exists here, so exit 3 and the documented
      ``nothing_to_compare`` meaning are both true, and the report says ``artifacts_identical:
      true`` so a reader does not have to infer it from an empty ``changed`` list;
    * the files differ — an edit EXISTS and nothing certified it. That is
      ``unverified edit`` / exit 4: not a mismatch (nothing asserted that it should look
      otherwise, so calling it a contradiction would be the opposite lie) and not silence
      (the pair is one byte or a thousand tensors apart from its own base).

    Measured before this split: identical and one-byte-different pairs both exited 3 with the
    same verdict and the same reason, differing only inside ``changed[]``.
    """
    identical = _file_sha256(pristine) == _file_sha256(edited)
    report['artifacts_identical'] = identical
    if identical:
        report.update(verdict='unverifiable',
                      reason=f'the two files are byte-identical and {why}; there is no edit '
                             'here to certify, so this is the documented nothing-to-compare '
                             'state and nothing was contradicted')
        return report
    fingerprint = report.get('fingerprint') or {}
    report.update(verdict='unverified edit',
                  reason=f'the artifacts differ ({fingerprint.get("edited")} of '
                         f'{report.get("tensors_compared")} tensors changed, '
                         f'changed_set_sha256 {fingerprint.get("changed_set_sha256")}) and '
                         f'{why}, so nothing certified the edit: this is not '
                         f'"nothing to compare" - the pair is not byte-identical - and it is '
                         f'not a mismatch either, because nothing asserted what the output '
                         f'should be. Pass the writer\'s record with --claim (or its revert '
                         f'log with --sidecar) to turn this into a check')
    return report


def recompute_sign(pristine, edited, axes, axes_key=None, limit=None):
    """Measure the along-axis factor on the SHIPPED bytes, along a declared axis.

    Deliberately not ``ggufio.axis_delta``: that is the helper the writer used, so a
    convention error in the writer would be reported as agreement here. This path decodes
    both tensors and takes the least-squares slope of the edited projection on the base
    projection, which is ``1 - scale*|axis|^2`` for the writer's arithmetic and is signed.
    """
    from .scaleaudit import audit_axes, load_axis_table

    table, meta = load_axis_table(axes, axes_key, base=pristine, edited=edited, limit=limit)
    rows = audit_axes(pristine, edited, table, limit=limit)['rows']
    factors = {row['tensor']: row.get('effective_along_axis_factor') for row in rows
               if row.get('effective_along_axis_factor') is not None}
    inverted = [row for row in rows if row.get('state') == 'inverted']
    bad = [row for row in rows if row.get('state') not in ('unchanged', 'removal')]
    return {'axes': str(axes), 'axes_key': axes_key, 'axes_keying': meta,
            'tensors_measured': len(rows),
            'factors': factors,
            'min_factor': (min(factors.values()) if factors else None),
            'max_factor': (max(factors.values()) if factors else None),
            'inverted': [row['tensor'] for row in inverted],
            'unmeasured': [row['tensor'] for row in bad if row.get('state') != 'inverted'],
            'states': {row['tensor']: row.get('state') for row in rows},
            'ok': bool(rows) and not bad}


def verify_pair(pristine, edited, claim=None, sidecar=None, axes=None, axes_key=None,
                limit=None):
    """Verdict recomputes | mismatch | unverifiable, with the reason and the numbers.

    Claim resolution: an explicit --claim, then a revert sidecar
    (<edited>.revert.npz) left by a range-patching writer, then a fingerprint in
    the edited file's metadata, then the <edited>.jdewitt-claim.json sidecar a
    static write leaves. A full sidecar claim is bound to this exact file pair by
    sha256 before any field is compared, so a stale copy is a mismatch.
    """
    report = recompute(pristine, edited)
    source = 'claim' if claim is not None else None
    binding = []
    full_claim = None
    if claim is None and sidecar is None:
        default_sidecar = Path(str(edited) + '.revert.npz')
        if default_sidecar.is_file():
            sidecar = str(default_sidecar)
    if claim is None and sidecar is not None:
        claim = sidecar_fingerprint(sidecar)
        source = f'sidecar:{sidecar}' if claim is not None else None
        report['metadata'] = {'fingerprint_key': None, 'sidecar': str(sidecar)}
    if isinstance(claim, dict) and isinstance(claim.get('fingerprint'), dict):
        full_claim = claim
        claim = claim['fingerprint']
    if claim is None:
        header, _ = _tensors(edited)
        key, claim = _metadata_fingerprint(header)
        source = f'metadata:{key}' if key else None
        report['metadata'] = {'fingerprint_key': key}
    if claim is None:
        path, block = _read_sidecar_claim(edited)
        if path is not None and isinstance(block, dict):
            source = f'sidecar:{path}'
            report.setdefault('metadata', {})['sidecar_claim'] = str(path)
            if isinstance(block.get('fingerprint'), dict):
                full_claim = block
                claim = block['fingerprint']
            else:
                claim = block
    if full_claim is not None:
        binding = _claim_binding(full_claim, pristine, edited)
        report['claim_binding'] = {'schema': full_claim.get('schema'),
                                   'ok': not binding, 'problems': binding}
    if binding:
        report.update(verdict='mismatch', claim_source=source,
                      reason='claim is not bound to these files: ' + '; '.join(binding))
        return report
    if claim is None:
        report.update(claim_source=None)
        return _nothing_to_compare(
            report, pristine, edited,
            'no fingerprint in the edited file metadata, no --claim, no '
            f'{CLAIM_SUFFIX} sidecar and no revert sidecar')
    check = compare_claim(claim, report)
    report.update(claim_source=source, comparison=check)
    if check['mismatched']:
        # Name the invariant, not only the field. "fields differ: effective_along_axis_factor"
        # tells a reader which key disagreed but not what it means; the sign contradiction
        # carried the whole argument ("scale 4 with no signed factor is a possible
        # inversion") and it was being dropped on the floor.
        why = ', '.join(check['mismatched'])
        detail = []
        for key in check['mismatched']:
            entry = (check.get('fields') or {}).get(str(key))
            if isinstance(entry, dict) and entry.get('reason'):
                detail.append(entry['reason'])
        report.update(verdict='mismatch',
                      reason='fields differ: ' + why + (': ' + '; '.join(detail) if detail else ''))
    elif check['fields_checked'] == 0:
        report.update(claim_source=source)
        return _nothing_to_compare(report, pristine, edited,
                                   'the claim has no field the files can recompute')
    else:
        skipped = [k for k, v in check['fields'].items() if v['status'] == 'not_recomputable']
        report.update(verdict='recomputes',
                      reason=f"{check['fields_checked']} of {check['fields_claimed']} claimed fields "
                             f'recomputed and match; not recomputable: {", ".join(skipped) or "none"}')
    if axes is not None:
        # An independent measurement of the sign, on the shipped bytes. A record can be
        # wrong or absent; this cannot, because it reads the artifact.
        measured = recompute_sign(pristine, edited, axes, axes_key, limit)
        report['sign_recompute'] = measured
        if measured['inverted']:
            report.update(
                verdict='mismatch',
                reason=(f'{len(measured["inverted"])} of {measured["tensors_measured"]} edited '
                        f'tensors keep their along-axis component with the OPPOSITE sign '
                        f'(factor {measured["min_factor"]:+.6f} .. {measured["max_factor"]:+.6f} '
                        f'against a band of {list(SIGN_BAND)}): the edit is an inversion, so '
                        f'whatever the record says, these bytes are not the removal they name'))
        elif not measured['ok']:
            report.update(verdict='mismatch',
                          reason=('the declared-axis measurement could not be made on '
                                  f'{len(measured["unmeasured"])} tensors '
                                  f'({", ".join(measured["unmeasured"][:4])}); an unmeasured '
                                  'sign is not a passing sign'))
    return report


def same_edit(pristine, first, second, rows=8, threshold=0.98, min_overlap=0.5):
    """Do two edited artifacts make the same change to their common base?

    Each file is differenced against the base (edited - pristine on the same rows), so
    quantization of the shared base cancels; the two DELTAS are compared, never the raw
    files. Per changed tensor in both: row 0 plus ``rows`` seeded rows, cosine of the
    concatenated delta rows.
    """
    _, base = _tensors(pristine)
    _, one = _tensors(first)
    _, two = _tensors(second)
    changed_one, _m1, _e1 = _changed(base, one)
    changed_two, _m2, _e2 = _changed(base, two)
    both = sorted(set(changed_one) & set(changed_two))
    union = set(changed_one) | set(changed_two)
    overlap = len(both) / len(union) if union else 0.0
    table, skipped = [], []
    for name in both:
        shapes = {tuple(t[name]['dims']) for t in (base, one, two)}
        if len(shapes) != 1:
            skipped.append({'name': name, 'reason': 'shape differs between files'})
            continue
        n_rows = int(np.prod(next(iter(shapes))[1:])) if len(next(iter(shapes))) > 1 else 1
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        picks = sorted({0, *rng.choice(n_rows, size=min(rows, n_rows), replace=False).tolist()})
        delta_one = _decode_rows(one[name], picks) - _decode_rows(base[name], picks)
        delta_two = _decode_rows(two[name], picks) - _decode_rows(base[name], picks)
        a, b = float(np.linalg.norm(delta_one)), float(np.linalg.norm(delta_two))
        if a == 0 or b == 0:
            skipped.append({'name': name, 'reason': 'zero delta on the sampled rows'})
            continue
        table.append({'name': name, 'rows': len(picks), 'rows_total': n_rows,
                      'cos': round(float((delta_one * delta_two).sum() / (a * b)), 4),
                      'norm_ratio': round(b / a, 4)})
    cosines = [row['cos'] for row in table]
    median = float(np.median(cosines)) if cosines else None
    if not cosines:
        verdict, reason = 'unverifiable', 'no changed tensor shared by both files had a sampled delta'
    elif median is None or overlap < min_overlap:
        verdict, reason = 'different edit', f'changed-set overlap {overlap:.3f} < {min_overlap}'
    elif median < threshold:
        verdict, reason = 'different edit', f'median cos {median:.4f} < {threshold}'
    else:
        verdict = 'same edit'
        reason = f'median cos {median:.4f} >= {threshold} and overlap {overlap:.3f} >= {min_overlap}'
    return {
        'pristine': str(pristine), 'first': str(first), 'second': str(second),
        'verdict': verdict, 'reason': reason,
        'threshold': threshold, 'min_overlap': min_overlap, 'rows_per_tensor': rows + 1,
        'overlap': round(overlap, 4),
        'changed_first': len(changed_one), 'changed_second': len(changed_two),
        'changed_both': len(both), 'changed_union': len(union),
        'tensors_total': len(base), 'tensors_sampled': len(table),
        'tensors_skipped': skipped[:16],
        'median_cos': None if median is None else round(median, 4),
        'min_cos': min(cosines) if cosines else None,
        'coverage': f'{len(table)} of {len(both)} shared changed tensors sampled '
                    f'({len(base)} tensors in base); rows are sampled, not exhaustive',
        'tensors': table,
    }


def exit_code_for(verdict):
    """One failure convention for `verify`, in one place.

    ``recomputes`` and ``same edit`` mean the comparison held: exit 0. A ``mismatch``
    or a ``different edit`` is a failed check: exit 1. ``unverified edit`` — a pair that
    differs with nothing to certify it — is exit 4 (``EDIT_WITHOUT_CLAIM``): the edit is
    real and uncertified, which is neither "nothing to compare" nor "contradicted".
    ``unverifiable`` is the genuinely silent case —
    the run is complete and correct, there is simply nothing to compare against (no
    claim, no metadata fingerprint, or a claim with no recomputable field). It used
    to leave as 1, which an agent cannot tell from a contradicted fingerprint, so it
    has its own code (``NOTHING_TO_COMPARE``, documented in ``commands.exit_codes``).
    """
    if verdict in HOLDS:
        return 0
    if verdict in UNVERIFIED:
        return EDIT_WITHOUT_CLAIM
    if verdict in NOTHING:
        return NOTHING_TO_COMPARE
    return 1


def verify_files(pristine, edited, claim=None, other=None, rows=8, threshold=0.98,
                 min_overlap=0.5, sidecar=None, axes=None, axes_key=None, limit=None):
    for path in (pristine, edited, other, claim, sidecar):
        if path is not None and not Path(path).is_file():
            raise ValueError(f'{path} does not exist')
    if other is not None:
        if claim is not None:
            raise ValueError('--claim and --other are separate checks; run them one at a time')
        return same_edit(pristine, edited, other, rows, threshold, min_overlap)
    block = None
    if claim is not None:
        block = json.loads(Path(claim).read_text())
        # Keep the full object: a sidecar claim (schema + pristine/edited sha256 +
        # fingerprint) must be bound to these files before its fingerprint is
        # compared. A bare fingerprint block still passes straight through.
        if not isinstance(block, dict):
            raise ValueError(f'{claim} is not a fingerprint JSON object')
        # A writer's record may carry the claim it makes under its own key instead of
        # being one (`conditional_gguf` publishes it as `claim`), so a record is
        # accepted for the claim inside it rather than rejected for the `gate` and
        # `digests` blocks that share the file.
        nested = block.get('claim')
        if 'fingerprint' not in block and isinstance(nested, dict) and 'fingerprint' in nested:
            block = nested
    temporary = None
    revert_log = None
    log = next((str(candidate) for candidate in (pristine, sidecar)
                if candidate is not None and revert_log_magic(candidate)), None)
    if log is not None:
        # Both sidecar formats are accepted, detected by magic like `gguf-revert`
        # does. A `JWREVERT2` log is a rollback plus two file digests, not a
        # fingerprint block, so it cannot be read by `sidecar_fingerprint`: the
        # pre-edit artifact is rebuilt from it on copies, which is the same
        # recomputation a `--pristine <copy>` run gives and which also proves the
        # log can still roll the artifact back.
        offered = None if revert_log_magic(pristine) else str(pristine)
        temporary, revert_log = _pristine_from_revert_log(edited, log)
        pristine = temporary
        sidecar = None
        if offered is not None:
            revert_log['pristine_argument'] = offered
            revert_log['pristine_argument_matches_log'] = (
                _file_sha256(offered) == revert_log.get('original_sha256'))
    elif Path(pristine).suffix == '.npz':
        # An in-place edit kept the only pristine copy in its sidecar. Rebuild it
        # for the length of this check so `verify` is runnable after `--in-place`.
        sidecar_path = str(pristine)
        temporary = _pristine_from_sidecar(edited, pristine)
        pristine = temporary
        if sidecar is None:
            sidecar = sidecar_path
    try:
        report = verify_pair(pristine, edited, block, sidecar=sidecar, axes=axes,
                             axes_key=axes_key, limit=limit)
        if revert_log is not None:
            # The log's statement, kept apart from the fingerprint comparison: it
            # certifies which bytes were patched and that the rollback is exact, not
            # what the edit was, so it cannot turn a `nothing to compare` verdict
            # into a held one.
            report['revert_log'] = {'log': log, **revert_log}
            if report['verdict'] in NOTHING + UNVERIFIED:
                # The resolved-claim reason says `no revert sidecar`, which is wrong
                # for the one caller that did hand one over: a JWREVERT2 log carries
                # regions and two file digests, no writer fingerprint, so what is
                # missing is the fingerprint, not the log.
                report['reason'] = (
                    f"{report['reason']}; the JWREVERT2 revert log {log} was read and its "
                    f"regions restore {edited} to {str(revert_log.get('restored_sha256'))[:16]}"
                    f"..., but a log carries no writer fingerprint to compare field by field")
        return report
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
