# SPDX-License-Identifier: AGPL-3.0-only
"""Durability and verification for revert sidecars and the artifacts they restore.

Every writer in this package can leave a sidecar describing how to undo itself, and
every one of those sidecars is read back by ``gguf-revert`` / ``gguf-stream-revert`` /
``verify``. Three properties have to hold on that path or the tool's central claim —
"an in-place edit is byte-exactly revertible" — is not true:

1. **A verification flag is acted on, not merely reported.** The revert computes the
   digest of the file it just assembled; if that digest is not the digest the sidecar
   recorded for the pre-edit file, the restore was not exact and the artifact must not
   be replaced with it, the process must not exit 0, and the sidecar must not be
   consumed. The check happens on a temporary file *before* the rename, so the artifact
   is never observable in the unverified state.
2. **A sidecar is written atomically and read defensively.** Writers write a temp file,
   ``fsync`` it, ``rename`` it into place and ``fsync`` the directory; a killed writer
   therefore leaves either no sidecar or a complete one, never a 394-byte stub. Readers
   validate the container before parsing anything (a truncated zip has no central
   directory; a truncated log ends mid-entry) and name the state instead of handing
   numpy's or zipfile's exception to the user.
3. **A restore replaces the artifact by rename.** The apply direction already does this
   (``os.replace``), which is why a reader holding the old inode keeps serving a
   consistent file. Until this module, the revert direction wrote into the live inode,
   so an ``mmap``-ed reader (llama-server, an eval in flight) served a *mixed* model
   after a successful revert. Restoring through a temp + rename gives both directions
   the same inode semantics.

The cost is stated rather than hidden: an atomic restore needs room beside the artifact
for one copy of it, and :func:`require_space_beside` refuses with
``RESOURCE_EXHAUSTED`` — naming the bytes needed, the bytes free and the sidecar that is
still there — instead of dying halfway through a write.
"""
from __future__ import annotations

import errno
import hashlib
import os
import shlex
import shutil
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np

from .errors import ResourceRefused, SidecarRefused

# The magic the range-patching writer puts in front of a revert log. Spelled here as
# well as in `ggufio`/`verify` because this module is the one reader both of those go
# through, and importing `ggufio` from here would make the reader depend on the writer.
REVERT_LOG_MAGIC = b'JWREVERT2\n'
REVERT_LOG_ENTRY = b'JWRE'
REVERT_LOG_EXPERT = b'JWMX'
REVERT_LOG_END = b'JWEN'

COPY_CHUNK = 1 << 22          # 4 MiB: the copy/verify window, independent of artifact size
NPZ_MEMBERS = ('offsets', 'lengths', 'data')

_FORMAT_LOG = 'jdewitt-revert-log-v1'
_FORMAT_NPZ = 'npz-tiles'


# ------------------------------------------------------------------ small utilities

def sha256_file(path, chunk=COPY_CHUNK):
    """sha256 of a whole file, in bounded chunks."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for piece in iter(lambda: handle.read(chunk), b''):
            digest.update(piece)
    return digest.hexdigest()


def fsync_directory(path):
    """Make a rename in ``path`` durable. Best effort where the platform refuses."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:                                          # pragma: no cover - exotic
        return
    try:
        os.fsync(fd)
    except OSError:                                          # pragma: no cover - exotic
        pass
    finally:
        os.close(fd)


def temp_beside(path, tag='partial'):
    """A unique temp path in the same directory as ``path`` (same filesystem, so rename)."""
    path = Path(path)
    return path.with_name(f'.{path.name}.{tag}.{os.getpid()}')


def remove_temp(path):
    """Delete a temp file we created, never raising on its absence."""
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError:                                          # pragma: no cover - exotic
        pass


def atomic_write(path, write, *, tag='partial'):
    """Create or replace ``path`` through a temp file, ``fsync`` and a rename.

    ``write`` is called with an open binary handle and writes the whole content. A
    writer killed at any point leaves ``path`` either absent (never created) or
    complete; the temp file is unlinked on failure. This is the shape every sidecar
    writer in this package uses, because a half-written sidecar is worse than none:
    it looks like the recovery copy of the model and is not.
    """
    path = Path(path)
    temp = temp_beside(path, tag)
    remove_temp(temp)
    try:
        with open(temp, 'xb') as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        fsync_directory(path.parent)
    except BaseException:
        remove_temp(temp)
        raise


def require_space_beside(path, need_bytes, what='the restored artifact'):
    """Refuse before a big write when the volume cannot hold it.

    ``need_bytes`` is the temp file an atomic restore needs beside ``path``. The check
    is deliberately conservative (it does not try to model sparse files or quota): a
    refusal that names both numbers is a better failure than an ``ENOSPC`` halfway
    through writing a model, which is what a half-reverted artifact is made of.
    """
    parent = Path(path).parent
    try:
        usage = shutil.disk_usage(str(parent))
    except OSError:                                          # pragma: no cover - exotic
        return None
    if need_bytes > usage.free:
        raise ResourceRefused(
            'RESOURCE_EXHAUSTED',
            f'{what} is written to a temp file beside {Path(path).name} and then renamed '
            f'over it, which needs {int(need_bytes)} free bytes in {parent}; '
            f'{int(usage.free)} are free. Nothing was written and the sidecar is untouched. '
            f'Free {int(need_bytes - usage.free)} bytes on that filesystem and re-run; '
            f'`gguf-revert --dry-run` verifies the sidecar without needing the room',
            resource='disk', need_bytes=int(need_bytes), free_bytes=int(usage.free))
    return {'need_bytes': int(need_bytes), 'free_bytes': int(usage.free)}


# ------------------------------------------------------------------- sidecar facts

def _not_a_sidecar(path, detail):
    return SidecarRefused(
        'SIDECAR_UNREADABLE',
        f'{path} is not a revert sidecar this build can read: {detail}. A revert sidecar '
        f'is either a JWREVERT2 log (starts with {REVERT_LOG_MAGIC.decode().strip()!r}) or an '
        f'npz tile list written by an in-place edit; check the path with `ls -l {path}` and '
        f'point the command at the file the writer reported as its revert_sidecar')


def _incomplete(path, detail, observed):
    return SidecarRefused(
        'SIDECAR_INCOMPLETE',
        f'{path} is an incomplete revert sidecar ({int(observed)} bytes): {detail}. A writer '
        f'was interrupted while creating it, so it is not the recovery copy of anything. '
        f'Your artifact was not modified by this command. Re-run the edit that wrote it '
        f'(an interrupted sidecar belongs to a patch that never started, so the artifact is '
        f'still the pre-edit file) or point the command at that edit\'s sidecar')


def _corrupt(path, detail):
    """A sidecar whose own container says it was altered: a flipped byte, not a truncation.

    A zip carries a CRC-32 per member, so one changed byte inside `data.npy` makes the
    *read* fail rather than the scan (validating a 27 GB member's CRC up front would cost
    a full pass). That failure has to arrive as a named sidecar state, not as
    ``zipfile.BadZipFile`` through the CLI: before this, a corrupt sidecar printed
    nothing on stdout and a traceback, while a truncated one was already precise.
    """
    return SidecarRefused(
        'SIDECAR_UNREADABLE',
        f'{path} is a CORRUPT revert sidecar: its own container check failed ({detail}). '
        f'One or more bytes inside it changed after it was written, so it no longer '
        f'describes any file. Your artifact was not modified by this command and the '
        f'sidecar is untouched. Do not try to repair it: re-run the edit that wrote it, or '
        f'restore the artifact from its own source copy')


def _require_sidecar_file(path, artifact=None, command='gguf-revert'):
    """``path`` must be a regular file we can read; name the state when it is not.

    ``artifact`` and ``command`` exist for one reason: a missing sidecar is the state a
    user is most often stuck in, and the refusal used to name the two spellings a
    writer can leave without naming the command that would restore the file. When a
    sibling sidecar is on disk the line handed back is that restore, with the path
    that actually exists; when none is, it is the listing that shows what is there.
    """
    path = Path(path)
    if path.is_dir():
        raise SidecarRefused(
            'SIDECAR_NOT_A_FILE',
            f'{path} is a directory, not a revert sidecar. Nothing was read and nothing was '
            f'written; pass the file the writer reported as its revert_sidecar',
            next_command=_sibling_sidecar(artifact, command, path))
    if not path.exists():
        raise SidecarRefused(
            'SIDECAR_MISSING',
            f'no revert sidecar at {path} (the path does not exist). Nothing was read and '
            f'nothing was written; a revert for an in-place edit leaves the sidecar beside '
            f'the artifact as <artifact>.revert.npz or <artifact>.stream.revert',
            next_command=_sibling_sidecar(artifact, command, path))
    if not path.is_file():
        raise SidecarRefused(
            'SIDECAR_NOT_A_FILE',
            f'{path} exists but is not a regular file (socket, fifo or device); a revert '
            f'sidecar must be a file this process can read. Nothing was written',
            next_command=_sibling_sidecar(artifact, command, path))
    return path


# The two names the writers leave beside an artifact. Ordered as the message spells
# them; the first one present is offered as the repair.
SIDECAR_SUFFIXES = ('.stream.revert', '.revert.npz')


def _sibling_sidecar(artifact, command, path):
    """The revert command pointed at a sibling sidecar that exists, else ``ls -l``.

    A missing sidecar is not always a typo: a revert CONSUMES its sidecar, so this
    state also means "already reverted". Either way the next move is a question about
    the directory, and both answers are one command away — the restore with the path
    that is really there, or the listing that shows there is none.
    """
    from .nextsteps import cli_line, environment_line

    if artifact is not None:
        artifact = Path(artifact)
        for suffix in SIDECAR_SUFFIXES:
            candidate = Path(str(artifact) + suffix)
            if candidate.is_file():
                return cli_line(command, artifact, candidate)
        return environment_line(
            f'ls -l {shlex.quote(str(artifact.parent))}',
            f'lists what is beside {artifact.name}; no sidecar is there, so either the '
            f'revert already ran (a restore consumes its sidecar) or it was never written')
    return environment_line(
        f'ls -l {shlex.quote(str(path.parent))}',
        'lists the sidecars beside the artifact so the right one can be named')
    return environment_line(
        f'ls -l {shlex.quote(str(path.parent))}', 'lists the sidecars beside the artifact')


def _log_scan(path):
    """Metadata for a ``JWREVERT2`` log, read by seeking over the blobs.

    Returns ``(facts, None)`` for a log and ``(None, reason)`` when the file is not one,
    so the caller can decide whether to try the npz container instead.
    """
    size = path.stat().st_size
    with open(path, 'rb') as handle:
        if handle.read(len(REVERT_LOG_MAGIC)) != REVERT_LOG_MAGIC:
            return None, 'no JWREVERT2 magic'
        pristine = handle.read(32)
        if len(pristine) != 32:
            return {'format': _FORMAT_LOG, 'bytes': size, 'pristine_sha256': None,
                    'patched_sha256': None, 'complete': False, 'torn': 'the pristine digest '
                    'is truncated', 'truncate_to': None, 'entries': 0, 'total_bytes': 0,
                    'experts': None, 'full_file': False, 'fingerprint': None,
                    'end_of_entries': len(REVERT_LOG_MAGIC)}, None
        pristine = pristine.hex()
        experts, patched, entries, total, torn = None, None, 0, 0, None
        end_of_entries = len(REVERT_LOG_MAGIC) + 32
        while True:
            tag = handle.read(4)
            if not tag:
                torn = f'the log ends after its last complete entry at byte {end_of_entries}'
                break
            if tag == REVERT_LOG_END:
                trailer = handle.read(32)
                if len(trailer) != 32:
                    torn = 'the closing digest is truncated'
                else:
                    patched = trailer.hex()
                break
            if tag == REVERT_LOG_EXPERT:
                header = handle.read(4)
                if len(header) != 4:
                    torn = 'an expert record header is truncated'
                    break
                (length,) = struct.unpack('<I', header)
                blob = handle.read(length)
                if len(blob) != length:
                    torn = 'an expert record is truncated'
                    break
                import json
                try:
                    experts = json.loads(blob.decode('utf-8'))
                except (UnicodeDecodeError, ValueError):
                    experts = None
                continue
            if tag != REVERT_LOG_ENTRY:
                return None, f'an unknown frame {tag!r} at byte {handle.tell() - 4}'
            header = handle.read(12)
            if len(header) != 12:
                torn = f'entry {entries + 1} has a truncated header'
                break
            offset, length = struct.unpack('<QI', header)
            position = handle.tell()
            if position + length > size:
                torn = (f'entry {entries + 1} declares {length} bytes but the file has '
                        f'{size - position}')
                break
            handle.seek(length, os.SEEK_CUR)
            entries += 1
            total += length
            end_of_entries = handle.tell()
        return {'format': _FORMAT_LOG, 'bytes': size, 'pristine_sha256': pristine,
                'patched_sha256': patched, 'complete': patched is not None, 'torn': torn,
                'truncate_to': None, 'entries': entries, 'total_bytes': total,
                'experts': experts, 'full_file': False, 'fingerprint': None,
                'end_of_entries': end_of_entries}, None


def _npz_scan(path):
    """Metadata for an npz tile list, validated before any array is loaded."""
    size = path.stat().st_size
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            missing = [name for name in NPZ_MEMBERS if f'{name}.npy' not in names]
            if missing:
                return None, (f'the archive carries {sorted(names)} but a tile list needs '
                              + ', '.join(f'{name}.npy' for name in missing))
    except zipfile.BadZipFile as problem:
        if 'CRC' in str(problem).upper():
            raise _corrupt(path, str(problem)) from problem
        return None, (f'{size} bytes with no zip central directory, so the writer was '
                      f'interrupted before it finished')
    except (OSError, EOFError, ValueError) as problem:
        raise SidecarRefused('SIDECAR_UNREADABLE',
                             f'{path} cannot be read as a zip archive: {problem}') from problem
    try:
        with np.load(path, allow_pickle=False) as payload:
            offsets = np.asarray(payload['offsets']).reshape(-1)
            lengths = np.asarray(payload['lengths']).reshape(-1)
            pristine = (str(payload['original_sha256']) if 'original_sha256' in payload else None)
            patched = (str(payload['sha256']) if 'sha256' in payload else None)
            truncate_to = (int(payload['truncate_to']) if 'truncate_to' in payload else None)
            fingerprint = (str(payload['fingerprint']) if 'fingerprint' in payload else None)
            previous = (str(payload['previous_sidecar']) if 'previous_sidecar' in payload
                        else None)
    except zipfile.BadZipFile as problem:
        # A member whose CRC does not match was altered AFTER it was written: that is a
        # corrupt sidecar, not an incomplete one, and neither is a traceback.
        raise _corrupt(path, str(problem)) from problem
    except (OSError, EOFError, ValueError, KeyError) as problem:
        raise _not_a_sidecar(path, f'the npz members cannot be read ({problem})') from problem
    if offsets.size != lengths.size:
        raise SidecarRefused(
            'SIDECAR_UNREADABLE',
            f'{path} carries {offsets.size} offsets and {lengths.size} lengths, so the tile '
            f'list does not describe one sequence of regions; nothing was read into your '
            f'artifact')
    if np.any(offsets < 0) or np.any(lengths < 0):
        raise SidecarRefused(
            'SIDECAR_UNREADABLE',
            f'{path} carries a negative offset or length; a tile list cannot describe a '
            f'region outside the file')
    order = np.argsort(offsets, kind='stable')
    if list(order) != list(range(offsets.size)):
        raise SidecarRefused(
            'SIDECAR_UNREADABLE',
            f'{path} lists its offsets out of order; the regions and the data blob are '
            f'written in one order, so an unordered list cannot be restored')
    total = int(lengths.sum())
    return {'format': _FORMAT_NPZ, 'bytes': size, 'pristine_sha256': pristine,
            'patched_sha256': patched, 'complete': True, 'torn': None,
            'truncate_to': truncate_to, 'entries': int(offsets.size),
            'total_bytes': total, 'experts': None, 'fingerprint': fingerprint,
            'previous_sidecar': previous,
            'full_file': (offsets.size == 1 and int(offsets[0]) == 0
                          and truncate_to == total),
            'offsets': offsets.tolist(), 'lengths': lengths.tolist(),
            'end_of_entries': None}, None


def scan_sidecar(path, artifact=None, command='gguf-revert'):
    """Validate a revert sidecar and return what it claims, without trusting it.

    Raises :class:`SidecarRefused` with a code that names the state — missing, not a
    file, unreadable, incomplete — instead of letting ``zipfile`` / ``numpy`` raise.
    The returned dict is the sidecar's own claim: the pre-edit digest (``pristine``),
    the digest it was patched to (``patched``), whether the writer finished
    (``complete``), how many regions it holds and their byte total. Nothing here
    proves the claim; :func:`restore` does that by rebuilding the file and hashing it.
    """
    path = _require_sidecar_file(path, artifact=artifact, command=command)
    facts, log_problem = _log_scan(path)
    if facts is not None:
        if facts['torn'] and facts['pristine_sha256'] is None:
            raise _incomplete(path, facts['torn'], facts['bytes'])
        return facts
    npz, npz_problem = _npz_scan(path)
    if npz is not None:
        return npz
    # Neither container: prefer the more specific of the two complaints.
    head = path.read_bytes()[:16] if path.stat().st_size <= 1 << 20 else b''
    if not head:
        raise _not_a_sidecar(path, f'{npz_problem or log_problem}')
    raise _not_a_sidecar(path, (f'the first bytes are {head[:12]!r}: {log_problem} and '
                               f'{npz_problem}'))


def iter_regions(path, facts):
    """Yield ``(offset, blob)`` for a scanned sidecar, streaming rather than loading.

    A restore writes these into a temp copy of the artifact. The log format is read
    frame by frame so a 27 GB sidecar costs no more memory than one region; the npz
    format reads its ``data.npy`` member as a stream for the same reason.
    """
    path = Path(path)
    if facts['format'] == _FORMAT_LOG:
        with open(path, 'rb') as handle:
            handle.seek(len(REVERT_LOG_MAGIC) + 32)
            while True:
                tag = handle.read(4)
                if not tag or tag == REVERT_LOG_END:
                    return
                if tag == REVERT_LOG_EXPERT:
                    header = handle.read(4)
                    if len(header) != 4:
                        return
                    handle.seek(struct.unpack('<I', header)[0], os.SEEK_CUR)
                    continue
                header = handle.read(12)
                if len(header) != 12:
                    return
                offset, length = struct.unpack('<QI', header)
                blob = handle.read(length)
                if len(blob) != length:
                    return
                yield int(offset), blob
    else:
        offsets, lengths = facts['offsets'], facts['lengths']
        yielded = 0
        for offset, length in zip(offsets, lengths):
            yielded += int(length)
        if yielded != facts['total_bytes']:                  # pragma: no cover - defensive
            raise SidecarRefused('SIDECAR_UNREADABLE',
                                 f'{path}: the region lengths do not sum to the data member')
        position = 0
        try:
            with zipfile.ZipFile(path) as archive:
                with archive.open('data.npy') as member:
                    _skip_npy_header(member, path)
                    for offset, length in zip(offsets, lengths):
                        remaining = int(length)
                        pieces = []
                        while remaining:
                            piece = member.read(min(COPY_CHUNK, remaining))
                            if not piece:
                                raise _incomplete(
                                    path, f'the data member ends inside region {position + 1}',
                                    facts['bytes'])
                            pieces.append(piece)
                            remaining -= len(piece)
                        yield int(offset), b''.join(pieces)
                        position += 1
        except zipfile.BadZipFile as problem:
            raise _corrupt(path, str(problem)) from problem
        except (EOFError, zlib.error) as problem:
            raise _corrupt(path, f'{type(problem).__name__}: {problem}') from problem


def _skip_npy_header(member, path):
    """Validate the ``.npy`` preamble of a streamed member and position at its data."""
    magic = member.read(6)
    if magic != b'\x93NUMPY':
        raise _not_a_sidecar(path, 'a data member does not start with the .npy magic')
    major = member.read(1)[0]
    member.read(1)
    size_bytes = 2 if major == 1 else 4
    raw = member.read(size_bytes)
    if len(raw) != size_bytes:
        raise _incomplete(path, 'a .npy header length is truncated', 0)
    header_length = int.from_bytes(raw, 'little')
    header = member.read(header_length)
    if len(header) != header_length:
        raise _incomplete(path, 'a .npy header is truncated', 0)
    if b"'|u1'" not in header and b"'uint8'" not in header:
        raise SidecarRefused(
            'SIDECAR_UNREADABLE',
            f'{path}: the data member is {header.decode("latin-1")!r}, not a uint8 byte '
            f'blob; this build only restores byte tiles')


# ----------------------------------------------------------------------- the restore

def _copy_then_patch(source, target, regions, truncate_to):
    """Copy ``source`` to the open ``target`` and write the recorded regions over it."""
    count = 0
    if truncate_to is None:
        with open(source, 'rb') as reader:
            shutil.copyfileobj(reader, target, COPY_CHUNK)
    else:
        # A whole-file sidecar records the exact pre-edit length; copying only what the
        # sidecar can vouch for keeps the temp file the size it will be renamed to.
        with open(source, 'rb') as reader:
            remaining = truncate_to
            while remaining > 0:
                piece = reader.read(min(COPY_CHUNK, remaining))
                if not piece:
                    break
                target.write(piece)
                remaining -= len(piece)
    for offset, blob in regions:
        target.seek(int(offset))
        target.write(blob)
        count += 1
    target.flush()
    os.fsync(target.fileno())
    if truncate_to is not None:
        target.truncate(int(truncate_to))
        target.flush()
        os.fsync(target.fileno())
    return count


def restore(artifact, sidecar, facts, *, expect_sha256=None, keep_sidecar=False,
            atomic=True, land=True, space_report=None):
    """Restore ``sidecar``'s recorded regions into ``artifact``, proving it before landing.

    ``atomic`` (the default) assembles the restored file in a temp beside the artifact,
    hashes it, and only then renames it over the artifact — so a reader holding the old
    inode keeps a consistent file, and a restore that does not reproduce the recorded
    pre-edit digest never becomes visible. ``expect_sha256`` is the digest the caller
    requires (the sidecar's own ``pristine_sha256`` unless a caller overrides it); when
    it is given and does not match, this raises ``REVERT_NOT_EXACT`` and the artifact
    keeps its bytes.

    ``atomic=False`` writes the regions into the artifact's own inode (the pre-fix
    behaviour). It exists for a volume with no room for one copy and says so in its
    return value; every caller that uses it reports ``atomic: false``.

    ``land=False`` is the dry run: the file is assembled and verified in the temp and
    then deleted, so the caller gets the digest the restore WOULD produce without the
    artifact or the sidecar being touched. That is the only honest way to answer "is
    this sidecar still good" without spending the restore.
    """
    artifact, sidecar = Path(artifact), Path(sidecar)
    digest_before = sha256_file(artifact)
    if atomic:
        require_space_beside(artifact, artifact.stat().st_size, 'the restored artifact')
        temp = temp_beside(artifact, 'restore')
        remove_temp(temp)
        try:
            with open(temp, 'xb') as target:
                restored = _copy_then_patch(artifact, target,
                                            iter_regions(sidecar, facts),
                                            facts['truncate_to'])
            reached = sha256_file(temp)
            if expect_sha256 is not None and reached != expect_sha256:
                raise SidecarRefused(
                    'REVERT_NOT_EXACT',
                    f'restoring every one of the {restored} region(s) {sidecar} records '
                    f'produced a file with sha256 {reached[:16]} and the sidecar says the '
                    f'pre-edit file hashed to {expect_sha256[:16]}. The sidecar does not '
                    f'describe these bytes, so it was altered, truncated or written for '
                    f'another patch — writing it would corrupt {artifact.name}. Nothing was '
                    f'changed: {artifact.name} still hashes to {digest_before[:16]} and '
                    f'{sidecar.name} is kept')
            if land:
                os.replace(temp, artifact)
                fsync_directory(artifact.parent)
            else:
                remove_temp(temp)
        except OSError as problem:
            remove_temp(temp)
            if problem.errno in (errno.ENOSPC, errno.EFBIG, errno.EDQUOT):
                # The temp copy is the whole point: it is what makes the artifact
                # untouched when the volume cannot hold the restore. Say so, and say
                # what frees it, instead of handing back a bare "File too large".
                raise ResourceRefused(
                    'RESOURCE_EXHAUSTED',
                    f'the restore could not be assembled: writing the temp copy beside '
                    f'{artifact.name} failed with {problem.strerror} (errno '
                    f'{problem.errno}). {artifact.name} is UNTOUCHED — it still hashes to '
                    f'{digest_before[:16]} — and {sidecar.name} is kept, so re-running this '
                    f'same command finishes the job once there is room (free '
                    f'{artifact.stat().st_size} bytes on that filesystem, or raise the '
                    f'file-size limit). `gguf-revert --dry-run` verifies the sidecar without '
                    f'needing the room',
                    resource='disk', need_bytes=int(artifact.stat().st_size),
                    free_bytes=None) from problem
            raise
        except BaseException:
            remove_temp(temp)
            raise
        reached = sha256_file(artifact) if land else reached
        if land and expect_sha256 is not None and reached != expect_sha256:   # pragma: no cover
            raise SidecarRefused(
                'REVERT_NOT_EXACT',
                f'{artifact} was replaced by the restored copy and now hashes to '
                f'{reached[:16]} instead of {expect_sha256[:16]}; the filesystem did not '
                f'store what was verified. {sidecar} is kept')
    else:
        restored = 0
        with open(artifact, 'r+b') as target:
            for offset, blob in iter_regions(sidecar, facts):
                target.seek(int(offset))
                target.write(blob)
                restored += 1
            if facts['truncate_to'] is not None:
                target.truncate(int(facts['truncate_to']))
            target.flush()
            os.fsync(target.fileno())
        reached = sha256_file(artifact)
        if expect_sha256 is not None and reached != expect_sha256:
            raise SidecarRefused(
                'REVERT_NOT_EXACT',
                f'every one of the {restored} region(s) {sidecar} records was written back '
                f'and {artifact} hashes to {reached[:16]} instead of the recorded pre-edit '
                f'digest {expect_sha256[:16]}. Bytes outside the recorded regions were '
                f'changed by something other than this tool, or the sidecar itself was '
                f'altered; {sidecar} is kept. The artifact is NOT byte-exact — restore it '
                f'from its own source copy')
    consumed = False
    if (land and not keep_sidecar and facts['complete'] and expect_sha256 is not None
            and reached == expect_sha256):
        # Consuming the sidecar is the successful end of its life: the bytes it held are
        # now the artifact's bytes and that is proven, not assumed.
        Path(sidecar).unlink(missing_ok=True)
        consumed = True
    return {'regions_restored': int(restored), 'restored_sha256': reached,
            'artifact_sha256_before': digest_before, 'sidecar_consumed': consumed,
            'sidecar_kept': not consumed, 'atomic': bool(atomic and land),
            'landed': bool(land),
            'bytes_copied': int(artifact.stat().st_size) if atomic else 0,
            'space': space_report}


def classify(artifact_sha256, facts):
    """Which of the three states the artifact is in, relative to what the sidecar says.

    ``patched`` — the artifact is the file the sidecar was written for; restoring it is
    the operation the sidecar exists for. ``pre_patch`` — the artifact is already the
    pre-edit file, so a revert has nothing to do and must not consume the sidecar.
    ``unknown`` — neither, which means a partial revert (the tool's own doing before
    this module existed), an edit made after the sidecar was written, or a foreign
    file. It is never silently treated as ``patched``.
    """
    if facts.get('patched_sha256') and artifact_sha256 == facts['patched_sha256']:
        return 'patched'
    if facts.get('pristine_sha256') and artifact_sha256 == facts['pristine_sha256']:
        return 'pre_patch'
    return 'unknown'


def describe_state(artifact, artifact_sha256, facts):
    """The refusal sentence for an artifact that matches neither recorded digest."""
    patched = facts.get('patched_sha256')
    pristine = facts.get('pristine_sha256')
    return (
        f'{artifact} hashes to {artifact_sha256[:16]} and the sidecar records '
        f'{"neither" if patched and pristine else "no other"} state for it: '
        f'pre_edit={str(pristine)[:16] if pristine else "unrecorded"}, '
        f'patched={str(patched)[:16] if patched else "unrecorded"}. So this file is a '
        f'PARTLY REVERTED or FOREIGN artifact, not the one the sidecar was written for — '
        f'restoring over it would write pre-edit bytes into a different file. Nothing was '
        f'changed and the sidecar is kept. Re-run with --force to restore anyway (the '
        f'restored file is still verified against the recorded pre-edit digest before it '
        f'is allowed to land), or restore the artifact from its own source copy'
        + (' This sidecar has no closing digest, so the writer was interrupted and the '
           'post-patch digest it belongs to is unknown: --force is the documented way to '
           'undo an interrupted patch, and it still proves the result against the recorded '
           'pre-edit digest.'
           if not facts.get('complete') else ''))
