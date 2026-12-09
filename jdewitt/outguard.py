# SPDX-License-Identifier: AGPL-3.0-or-later
"""The `--out` guard: refuse, and say what is already there, or prove it is the same.

Every vocabulary writer (`vocab-centroid`, `vocab-conjugate`, `vocab-onset-orth`,
`vocab-delete`, `vocab-remap`) writes a NEW artifact and refuses to overwrite one. The
refusal used to be one sentence with no digest, no size, no sidecar and no next command:

    {"error": {"code": "INPUT_ERROR", "type": "ValueError",
               "message": "ART-edited.gguf already exists; the apply writes a new artifact
                           and refuses to clobber one"}}

Two things were wrong with it, and both are the same defect - the report knows nothing
about the file in front of the user (board #432 issue 8):

* No next command. A repeated or interrupted `--out` is exactly where a user is stuck,
  and the tool that refuses is the tool that has to say what to type.
* No way to tell a corpse from an artifact. A killed run's child can finish writing
  seconds later, so run 2 is refused by a file that is the byte-exact thing run 2 would
  have produced (9d0f4ed1…, sidecar 35fb90db…): the guard protected nothing and the user
  cannot tell without hand-hashing two 500 MB files.

So the refusal carries the facts (bytes, sha256, sidecar) and `--overwrite` is the honest
question to ask of them: it writes to a temporary file beside the target, compares the
digests, and reports which happened - `identical` (nothing was replaced; the file already
WAS this artifact) or `different` (replaced, with both digests kept). Overwriting without
that comparison would be the clobber the guard exists to prevent.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

SIDECAR_SUFFIX = '.revert.npz'


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def facts(path):
    """What is actually at this path: bytes, digest, sidecar, claim - or that it is absent."""
    path = Path(path)
    row = {'path': str(path), 'exists': path.is_file()}
    if not row['exists']:
        return row
    row['bytes'] = path.stat().st_size
    row['sha256'] = sha256_file(path)
    sidecar = Path(f'{path}{SIDECAR_SUFFIX}')
    row['sidecar'] = str(sidecar) if sidecar.is_file() else None
    if sidecar.is_file():
        row['sidecar_bytes'] = sidecar.stat().st_size
        row['sidecar_sha256'] = sha256_file(sidecar)
    claim = Path(f'{path}.jdewitt-claim.json')
    row['claim'] = str(claim) if claim.is_file() else None
    return row


def refuse_existing_out(out, weights, command, extra=(), overwrite_flag='--overwrite'):
    """Raise the typed OUT_EXISTS refusal: name the file, what is in it, and the command.

    ``next`` is the SAME run with the overwrite flag, because that is the command that
    answers the question the user actually has ("is this file the one I would produce?")
    rather than a guess about a new path. The new-path alternative is named in the
    message so a human who does not want to touch the file has that too.
    """
    from .errors import OutExistsRefused
    from .nextsteps import cli_line

    out = Path(out)
    known = facts(out)
    sidecar = ''
    if known.get('sidecar'):
        sidecar = (f', revert sidecar {known["sidecar"]} '
                   f'({known["sidecar_bytes"]} bytes, sha256 '
                   f'{known["sidecar_sha256"][:12]}…)')
    proposal = out.with_name(f'{out.stem}-2{out.suffix}')
    replacement = cli_line(command, '--weights', str(weights), '--out', str(out), *extra,
                           '--apply', overwrite_flag)
    message = (
        f'{out} already exists ({known["bytes"]} bytes, sha256 {known["sha256"]}{sidecar}); '
        f'the apply writes a new artifact and refuses to clobber one. From this path alone '
        f'it cannot tell whether that file is the artifact THIS run would produce - a killed '
        f'run can leave a byte-identical one behind - so nothing is replaced silently. Run '
        f'`{overwrite_flag}` (the next command) to find out: the writer lands a temporary '
        f'file, compares digests and prints whether they were identical (nothing was '
        f'replaced) or different (replaced, with both digests). To keep the existing file '
        f'untouched, pass --out {proposal} instead')
    raise OutExistsRefused('OUT_EXISTS', message, next_command=replacement,
                           facts=known, proposal=str(proposal))


def prepare(out, overwrite):
    """Where to WRITE: the target itself, or a temporary file beside it.

    A temporary file is not decoration: it is what makes `--overwrite` answerable. The
    writer produces its bytes somewhere else, the digests are compared, and only then
    does anything replace anything.
    """
    out = Path(out)
    if not overwrite:
        return out
    return out.with_name(f'.{out.name}.{os.getpid()}.new')


def land(write_path, out, overwrite):
    """Compare and promote (or discard) the temporary file; report which happened.

    Returns ``{'written': str, 'identical': bool, 'replaced': bool, 'sha256': str,
    'previous': {...}|None}``. `identical` is the answer to "is the file that was there
    the same artifact this run produces", which is the fact the old refusal omitted.
    """
    write_path, out = Path(write_path), Path(out)
    if write_path == out:
        return {'written': str(out), 'identical': None, 'replaced': False,
                'sha256': sha256_file(out), 'previous': None}
    produced = sha256_file(write_path)
    previous = facts(out)
    if previous['exists'] and previous['sha256'] == produced:
        # Nothing to replace: the bytes are already this artifact. The temporary copy is
        # removed, and the run says so instead of pretending it wrote something.
        write_path.unlink(missing_ok=True)
        return {'written': str(out), 'identical': True, 'replaced': False,
                'sha256': produced, 'previous': previous}
    os.replace(write_path, out)
    try:
        directory = os.open(str(out.parent), os.O_RDONLY)
    except OSError:
        directory = None
    if directory is not None:
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    return {'written': str(out), 'identical': False, 'replaced': bool(previous['exists']),
            'sha256': produced, 'previous': previous if previous['exists'] else None}
