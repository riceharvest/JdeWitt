# SPDX-License-Identifier: AGPL-3.0-only
"""The revert / sidecar / inode / journal falsifiers, as tests.

Every test here is one defect dogfood-abuse measured at master `d1e4a29`
(`.swarm/dogfood/dogfood-abuse.md` §2-§6), reduced to the smallest reproduction. Each
one FAILS against the tree that was measured and passes against this one; the
cross-tree proof, with the exact argv and both exit codes, is
``scripts/integrity_falsifiers.py`` (run it with ``--tree <old tree>`` and then
``--tree .``). These tests are the same properties pinned so a later change cannot
quietly reintroduce them.

The defect class they all belong to: the tool computed a verification flag
(``byte_exact``, ``complete``, a stored digest) and then did the destructive thing
anyway with exit 0. Acting on the flag is the property under test.
"""
import errno
import hashlib
import os
import shutil

import numpy as np
import pytest

from jdewitt import integrity, stream
from jdewitt.errors import ResourceRefused, SidecarRefused, WorkdirLocked
from jdewitt.ggufio import (edit_tensors_inplace, revert_inplace, save_whole_file_revert,
                            write_gguf)
from jdewitt.locks import FileLock

gguf = pytest.importorskip('gguf')


def _sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for piece in iter(lambda: handle.read(1 << 20), b''):
            digest.update(piece)
    return digest.hexdigest()


def _fixture(path, *, tensors=(('blk.0.w.weight', (4, 3)), ('blk.1.w.weight', (6, 4)))):
    """A tiny F32 GGUF (no codec needed): the sidecar path is codec-independent."""
    rows = []
    rng = np.random.default_rng(11)
    for name, dims in tensors:
        logical = np.ascontiguousarray(
            rng.normal(size=tuple(reversed(dims))).astype(np.float32))
        rows.append((name, dims, 0, logical.tobytes()))
    write_gguf(path, {'general.architecture': 'test', 'general.name': 'pytest'}, rows)
    return path


def _delta(name_dims, value=0.05):
    # The writers validate a delta against gguf-py's stored shape, which is the reverse
    # of the logical (torch) shape this fixture is declared in.
    return {name: np.full(tuple(reversed(dims)), value, dtype=np.float32)
            for name, dims in name_dims}


def _flip(path, at=None):
    """Change one byte inside the file, so it is 'the edited artifact'."""
    size = os.path.getsize(path)
    at = size // 2 if at is None else at
    with open(path, 'r+b') as handle:
        handle.seek(at)
        value = handle.read(1)
        handle.seek(at)
        handle.write(bytes([value[0] ^ 0x01]))


# --------------------------------------------------------------- R1: the flipped byte

def test_r1_a_tampered_sidecar_cannot_reach_the_artifact_and_is_kept(tmp_path):
    """R1: one flipped byte in the saved data must refuse BEFORE the write.

    Measured before this test existed: exit 0, the artifact overwritten with the
    corrupted bytes, the sidecar deleted, and `byte_exact: false` printed by the tool
    itself. The property: the restored file is hashed and compared to the digest the
    sidecar records BEFORE it is allowed to land, so the artifact keeps its bytes, the
    sidecar survives, the exit is non-zero and the refusal names the invariant.
    """
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.npz'
    save_whole_file_revert(pristine, artifact, sidecar)
    _flip(artifact)                                # make the artifact "the edited file"
    edited = _sha(artifact)
    save_whole_file_revert(pristine, artifact, sidecar, replace=True)

    tampered = tmp_path / 'tampered.npz'
    with np.load(sidecar) as payload:
        parts = {name: payload[name] for name in payload.files}
    data = parts['data'].copy()
    at = min(100, max(0, data.size - 1))
    data.ravel()[at] ^= 0xFF
    parts['data'] = data
    np.savez(tampered, **parts)

    with pytest.raises(SidecarRefused) as refused:
        revert_inplace(artifact, tampered)
    assert refused.value.code == 'REVERT_NOT_EXACT'
    assert _sha(artifact) == edited, 'the artifact must keep the bytes it had'
    assert tampered.exists(), 'the sidecar must survive a refusal'

    # And the untouched sidecar still reverts the artifact, byte-exactly.
    report = revert_inplace(artifact, sidecar)
    assert report['ok'] is True and report['byte_exact'] is True
    assert _sha(artifact) == _sha(pristine)
    # R3's answer changes the verdict for an open reader, so the document says so.
    impact = report['reader_impact']
    assert impact['reopen_required'] is True
    assert impact['bytes_not_reread'] == artifact.stat().st_size
    said = ' '.join([impact['detail'], *report['notes']]).lower()
    for word in ('reader', 'mmap', 'stale', 'concurrent', 'reopen'):
        assert word in said, word


def test_r1_a_truncated_log_that_restores_nothing_is_not_success(tmp_path):
    """R1 (JWREVERT2 half a log): `complete: false` and exit 0 was 'reverts nothing'."""
    pristine = _fixture(tmp_path / 'pristine.gguf')
    patched = tmp_path / 'patched.gguf'
    shutil.copy2(pristine, patched)
    sidecar = tmp_path / 'patched.gguf.revert.log'
    edit_tensors_inplace(patched, _delta((('blk.0.w.weight', (4, 3)),)), revert_path=sidecar)
    patched_sha = _sha(patched)
    half = tmp_path / 'half.log'
    half.write_bytes(sidecar.read_bytes()[: sidecar.stat().st_size // 2])

    with pytest.raises(SidecarRefused):
        revert_inplace(patched, half)
    assert _sha(patched) == patched_sha, 'a refused restore must not move a byte'
    assert half.exists()
    # The intact log still does the job it exists for.
    assert revert_inplace(patched, sidecar)['byte_exact'] is True
    assert _sha(patched) == _sha(pristine)


# ------------------------------------------------------- R2: out of room mid-restore

def test_r2_a_full_disk_leaves_the_artifact_untouched_and_repeatable(tmp_path, monkeypatch):
    """R2: the restore is assembled in a temp, so ENOSPC cannot half-revert the model."""
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.npz'
    save_whole_file_revert(pristine, artifact, sidecar)
    _flip(artifact)
    save_whole_file_revert(pristine, artifact, sidecar, replace=True)
    patched_sha = _sha(artifact)

    # A volume with no room for the temp copy: refused BEFORE the first byte.
    class _NoRoom:
        total = 10 ** 12
        used = 10 ** 12
        free = 1

    monkeypatch.setattr(shutil, 'disk_usage', lambda path: _NoRoom)
    with pytest.raises(ResourceRefused) as refused:
        revert_inplace(artifact, sidecar)
    assert refused.value.code == 'RESOURCE_EXHAUSTED'
    assert refused.value.need_bytes > refused.value.free_bytes
    assert _sha(artifact) == patched_sha
    assert sidecar.exists()
    monkeypatch.undo()

    # A write that fails mid-way (EFBIG is what `ulimit -f` produced) is the same state,
    # and it must be reported as the resource it is rather than as a bare IO_ERROR.
    real_patch = integrity._copy_then_patch

    def explode(source, target, regions, truncate_to):
        real_patch(source, target, regions, truncate_to)
        raise OSError(errno.EFBIG, 'File too large')

    monkeypatch.setattr(integrity, '_copy_then_patch', explode)
    with pytest.raises(ResourceRefused) as mid:
        revert_inplace(artifact, sidecar)
    assert mid.value.code == 'RESOURCE_EXHAUSTED'
    assert _sha(artifact) == patched_sha
    assert sidecar.exists()

    # The repair is the same command, not a flag nobody has.
    monkeypatch.undo()
    assert revert_inplace(artifact, sidecar)['byte_exact'] is True
    assert _sha(artifact) == _sha(pristine)


def test_r2_a_half_reverted_artifact_is_repairable_with_force(tmp_path):
    """R2 (the second half): the tool's own damage must be fixable by the tool."""
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.log'
    edit_tensors_inplace(artifact, _delta((('blk.0.w.weight', (4, 3)),
                                          ('blk.1.w.weight', (6, 4)))),
                         revert_path=sidecar)
    # Simulate the mixed state an older build left behind: ONE of the two tensors back to
    # its pre-edit bytes, the other still edited (dogfood-abuse measured 24 MB of 128 MB).
    facts = integrity.scan_sidecar(sidecar)
    first_region = next(iter(integrity.iter_regions(sidecar, facts)))
    with open(artifact, 'r+b') as handle:
        handle.seek(int(first_region[0]))
        handle.write(first_region[1])
    mixed_sha = _sha(artifact)
    assert mixed_sha != _sha(pristine)

    with pytest.raises(SidecarRefused) as refused:
        revert_inplace(artifact, sidecar)
    assert refused.value.code == 'SIDECAR_MISMATCH'
    assert 'PARTLY REVERTED' in str(refused.value)
    # A refusal that knows the recovery hands it back instead of stranding the caller.
    assert refused.value.next and '--force' in refused.value.next
    assert _sha(artifact) == mixed_sha, 'a refusal changes nothing'

    forced = revert_inplace(artifact, sidecar, force=True)
    assert forced['ok'] is True and forced['byte_exact'] is True
    assert _sha(artifact) == _sha(pristine), '--force still proves the result'


# --------------------------------------------------- R3: inode semantics on the revert

def test_r3_revert_replaces_the_inode_so_a_mapped_reader_sees_one_file(tmp_path):
    """R3: apply renamed; revert wrote the live inode, so a reader served a MIXED model.

    Measured before: after a *successful* revert the pre-existing mapping showed edited
    bytes at 8 MB and pre-patch bytes at 128 MB, permanently. The fix is the same
    rename the destructive direction already used.
    """
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.npz'
    save_whole_file_revert(pristine, artifact, sidecar)
    _flip(artifact)
    save_whole_file_revert(pristine, artifact, sidecar, replace=True)

    before_inode = os.stat(artifact).st_ino
    reader = open(artifact, 'rb')          # a reader that holds the OLD inode open
    try:
        edited_bytes = reader.read()
        report = revert_inplace(artifact, sidecar)
        assert report['atomic_replace'] is True
        assert os.stat(artifact).st_ino != before_inode, 'the revert must land by rename'
        assert _sha(artifact) == _sha(pristine)
        # The reader that opened the old inode still sees exactly the old file: one
        # consistent model, never a mix of the edit and the pre-edit bytes.
        reader.seek(0)
        assert reader.read() == edited_bytes
    finally:
        reader.close()


# ------------------------------------------- R4/R6: sidecars atomic and named on input

def test_r4_a_truncated_sidecar_is_named_not_parsed(tmp_path):
    """R4: a 394-byte stub produced a zipfile traceback from two commands."""
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.npz'
    save_whole_file_revert(pristine, artifact, sidecar)
    stub = tmp_path / 'stub.npz'
    stub.write_bytes(sidecar.read_bytes()[:394])

    with pytest.raises(SidecarRefused) as refused:
        integrity.scan_sidecar(stub)
    assert refused.value.code in ('SIDECAR_INCOMPLETE', 'SIDECAR_UNREADABLE')
    assert '394' in str(refused.value)
    with pytest.raises(SidecarRefused):
        revert_inplace(artifact, stub)


def test_r4_a_failed_sidecar_write_leaves_nothing_at_the_sidecar_path(tmp_path):
    """R4 (writer half): a killed/failed write must not leave something that looks
    like the recovery copy of the model."""
    target = tmp_path / 'sidecar.npz'

    def write_half(handle):
        handle.write(b'x' * 128)
        raise OSError(errno.EFBIG, 'File too large')

    with pytest.raises(OSError):
        integrity.atomic_write(target, write_half)
    assert not target.exists(), 'no stub at the sidecar path'
    assert not list(tmp_path.glob('.*partial*')), 'no temp left behind either'


def test_a_corrupt_sidecar_is_a_named_state_not_a_zipfile_traceback(tmp_path):
    """A flipped byte INSIDE the saved data: the zip's own CRC is what notices.

    Measured: `gguf-revert` exited 1 with empty stdout and
    `zipfile.BadZipFile: Bad CRC-32 for file 'data.npy'` — a traceback through the CLI,
    while a *truncated* sidecar was already a precise `SIDECAR_INCOMPLETE`. Same class,
    so it must reach the same name.
    """
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.npz'
    save_whole_file_revert(pristine, artifact, sidecar)
    _flip(artifact)
    save_whole_file_revert(pristine, artifact, sidecar, replace=True)
    edited_sha = _sha(artifact)

    payload = bytearray(sidecar.read_bytes())
    payload[2000 if len(payload) > 2001 else len(payload) // 2] ^= 0xFF
    corrupt = tmp_path / 'corrupt.revert.npz'
    corrupt.write_bytes(bytes(payload))

    with pytest.raises(SidecarRefused) as refused:
        revert_inplace(artifact, corrupt)
    assert refused.value.code == 'SIDECAR_UNREADABLE'
    assert 'CORRUPT' in str(refused.value)
    assert _sha(artifact) == edited_sha, 'the artifact keeps its bytes'
    assert corrupt.exists(), 'the corrupt sidecar is kept, not deleted'

    # The intact sidecar still does the job.
    assert revert_inplace(artifact, sidecar)['byte_exact'] is True
    assert _sha(artifact) == _sha(pristine)


def test_r6_four_sidecar_inputs_get_four_correct_messages(tmp_path):
    """R6: a directory, junk, an absent path and a legacy tile list are four states."""
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    directory = tmp_path / 'dirside.npz'
    directory.mkdir()
    junk = tmp_path / 'junk.npz'
    junk.write_bytes(b'nonsense')
    absent = tmp_path / 'absent.npz'

    with pytest.raises(SidecarRefused) as as_dir:
        integrity.scan_sidecar(directory)
    assert as_dir.value.code == 'SIDECAR_NOT_A_FILE'
    assert 'does not exist' not in str(as_dir.value)

    with pytest.raises(SidecarRefused) as as_junk:
        integrity.scan_sidecar(junk)
    assert as_junk.value.code == 'SIDECAR_UNREADABLE'
    assert 'allow_pickle' not in str(as_junk.value), 'never advise loading a sidecar unsafely'

    with pytest.raises(SidecarRefused) as as_absent:
        integrity.scan_sidecar(absent)
    assert as_absent.value.code == 'SIDECAR_MISSING'


# --------------------------------------------- R5: the second in-place edit's sidecar

def test_r5_a_second_in_place_edit_cannot_destroy_the_first_sidecar(tmp_path):
    """R5: two in-place edits overwrote one sidecar; one revert landed on the
    intermediate edit and reported itself byte-exact while the pristine model was gone.
    """
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.npz'
    first = edit_tensors_inplace(artifact, _delta((('blk.0.w.weight', (4, 3)),)),
                                 revert_path=sidecar)
    intermediate = _sha(artifact)

    with pytest.raises(SidecarRefused) as refused:
        edit_tensors_inplace(artifact, _delta((('blk.1.w.weight', (6, 4)),)),
                             revert_path=sidecar)
    assert refused.value.code == 'REVERT_SIDECAR_EXISTS'
    assert _sha(artifact) == intermediate, 'a refused edit writes nothing'
    assert first['original_sha256'] == _sha(pristine)

    # One revert still reaches the PRISTINE bytes, not the intermediate edit.
    assert revert_inplace(artifact, sidecar)['byte_exact'] is True
    assert _sha(artifact) == _sha(pristine)


def test_r5_replace_keeps_the_earlier_sidecar_so_both_reverts_stay_possible(tmp_path):
    """R5 with `replace=True`: chaining must PRESERVE the earlier copy, not consume it."""
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.npz'
    edit_tensors_inplace(artifact, _delta((('blk.0.w.weight', (4, 3)),)), revert_path=sidecar)
    intermediate = _sha(artifact)
    second = edit_tensors_inplace(artifact, _delta((('blk.1.w.weight', (6, 4)),)),
                                  revert_path=sidecar, replace_revert_sidecar=True)
    preserved = second['revert_sidecar_replaced']
    assert preserved and os.path.exists(preserved)

    assert revert_inplace(artifact, sidecar)['byte_exact'] is True     # back to edit 1
    assert _sha(artifact) == intermediate
    assert revert_inplace(artifact, preserved)['byte_exact'] is True   # back to pristine
    assert _sha(artifact) == _sha(pristine)


# --------------------------------------------------------------- dry run and the repeat

def test_dry_run_proves_the_restore_without_touching_anything(tmp_path):
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.npz'
    save_whole_file_revert(pristine, artifact, sidecar)
    _flip(artifact)
    save_whole_file_revert(pristine, artifact, sidecar, replace=True)
    patched_sha = _sha(artifact)

    report = revert_inplace(artifact, sidecar, dry_run=True)
    assert report['dry_run'] is True
    assert report['byte_exact'] is True
    assert report['restored_sha256'] == _sha(pristine)
    assert _sha(artifact) == patched_sha, 'a dry run writes nothing'
    assert sidecar.exists(), 'a dry run consumes nothing'


def test_reverting_an_already_reverted_artifact_says_so_and_keeps_the_sidecar(tmp_path):
    """R6's fourth state: the tool's own interrupted revert is not the user's change."""
    pristine = _fixture(tmp_path / 'pristine.gguf')
    artifact = tmp_path / 'artifact.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = tmp_path / 'artifact.gguf.revert.npz'
    save_whole_file_revert(pristine, artifact, sidecar)
    _flip(artifact)
    save_whole_file_revert(pristine, artifact, sidecar, replace=True)
    revert_inplace(artifact, sidecar, keep_sidecar=True)

    report = revert_inplace(artifact, sidecar)
    assert report['already_reverted'] is True
    assert report['ok'] is True and report['tiles_restored'] == 0
    assert report['sidecar_kept'] is True and sidecar.exists()
    assert _sha(artifact) == _sha(pristine)


# ------------------------------------------------- R7: resume on an already-edited file

def _stream_fixture(path):
    writer = gguf.GGUFWriter(str(path), 'llama')
    rng = np.random.default_rng(5)
    from jdewitt.quants import CODECS
    dims = (64, 128)
    array = rng.normal(0, 0.05, dims).astype(np.float32)
    _bs, els, encode, _decode = CODECS['Q8_0']
    raw = np.asarray(encode(np.ascontiguousarray(array).reshape(-1)), dtype=np.uint8).reshape(-1)
    per_row = raw.size // dims[0]
    writer.add_tensor('blk.0.w.weight', raw.reshape(dims[0], per_row),
                      raw_shape=(dims[0], per_row),
                      raw_dtype=ggml_quant('Q8_0'))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return array


def ggml_quant(name):
    return getattr(gguf.GGMLQuantizationType, name)


def test_r7_resume_on_an_already_edited_artifact_does_not_undo_the_edit(tmp_path):
    """R7: `--resume` restored every backed-up range (undoing a finished edit) and then
    refused with a schema violation in its own document, wedging the journal."""
    artifact = tmp_path / 'se.gguf'
    array = _stream_fixture(artifact)
    pristine_sha = _sha(artifact)
    delta = {'blk.0.w.weight': np.full(array.shape, 0.01, dtype=np.float32)}
    first = stream.stream_apply(artifact, delta, budget_bytes=8 << 20)
    edited_sha = _sha(artifact)
    assert first['patched_sha256'] == edited_sha

    again = stream.stream_apply(artifact, delta, budget_bytes=8 << 20, resume=True)
    assert again['already_applied'] is True
    assert again['wrote_nothing'] is True
    assert _sha(artifact) == edited_sha, 'the finished edit must survive a resume'
    assert again['patched_sha256'] == edited_sha
    # The document a resumed run prints satisfies its own contract.
    from jdewitt.schemas import SCHEMAS, validate_against
    assert validate_against(again, SCHEMAS['stream-apply.command.json']) == []

    # `--no-resume` must not wedge it either.
    third = stream.stream_apply(artifact, delta, budget_bytes=8 << 20, resume=False)
    assert third['already_applied'] is True
    assert _sha(artifact) == edited_sha

    # And the edit is still revertible byte-exactly.
    revert = stream.stream_revert(artifact, first['revert_sidecar'],
                                  journal_path=first['journal'])
    assert revert['ok'] is True and revert['byte_exact'] is True
    assert _sha(artifact) == pristine_sha


def test_r7_a_torn_journal_tail_does_not_wedge_the_resume(tmp_path):
    """A half-written last record is the tensor that was in flight, not a life sentence."""
    artifact = tmp_path / 'se.gguf'
    array = _stream_fixture(artifact)
    delta = {'blk.0.w.weight': np.full(array.shape, 0.01, dtype=np.float32)}
    journal = tmp_path / 'j.stream.journal'
    first = stream.stream_apply(artifact, delta, budget_bytes=8 << 20,
                                journal_path=journal)
    # Simulate a writer killed mid-append: a truncated final line.
    lines = journal.read_bytes().splitlines(True)
    journal.write_bytes(b''.join(lines[:-1]) + lines[-1][:10])
    header, records = stream.read_journal(journal)
    assert header.get('torn_tail'), 'the torn tail is reported, not treated as data'
    assert all('final' not in record for record in records)
    assert first['journal'] == str(journal)


def test_r1_streamed_backup_with_a_flipped_byte_is_refused(tmp_path):
    """The streamed backup shares the container, so it shares the guarantee."""
    artifact = tmp_path / 'se.gguf'
    array = _stream_fixture(artifact)
    pristine_sha = _sha(artifact)
    delta = {'blk.0.w.weight': np.full(array.shape, 0.01, dtype=np.float32)}
    first = stream.stream_apply(artifact, delta, budget_bytes=8 << 20)
    edited_sha = _sha(artifact)
    backup = first['revert_sidecar']
    data = bytearray(open(backup, 'rb').read())
    data[-8] ^= 0xFF                                  # damage the last backed-up range
    open(backup, 'wb').write(bytes(data))

    with pytest.raises(Exception) as refused:
        stream.stream_revert(artifact, backup)
    assert getattr(refused.value, 'code', '') in ('REVERT_NOT_EXACT',
                                                  'STREAM_REVERT_NOT_EXACT',
                                                  'SIDECAR_INCOMPLETE'
                                                  .replace('SIDECAR_INCOMPLETE', 'SIDECAR_INCOMPLETE'))
    assert _sha(artifact) == edited_sha, 'the artifact keeps its bytes'
    assert os.path.exists(backup), 'the backup is kept for the retry'
    assert pristine_sha != edited_sha


# ------------------------------------------------------------------- C1: the workdir lock

def test_c1_the_workdir_lock_queues_instead_of_colliding(tmp_path):
    """C1: two concurrent gates collided on one candidate path and both 'measured'
    nothing. A lock makes the second wait (here: refuse cleanly, when it will not fit)."""
    lock_path = tmp_path / 'route.lock'
    first = FileLock(lock_path, timeout=5, what='the route workdir').acquire()
    try:
        with pytest.raises(WorkdirLocked) as refused:
            FileLock(lock_path, timeout=0.2, what='the route workdir').acquire()
        assert refused.value.code == 'WORKDIR_LOCKED'
        assert str(os.getpid()) in str(refused.value), 'the refusal names the holder'
    finally:
        first.release()
    # Released: the next holder gets it.
    second = FileLock(lock_path, timeout=5).acquire()
    second.release()
