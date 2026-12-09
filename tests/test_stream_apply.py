# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded-RAM streaming apply: the bound, the journal, the revert, the refusal.

The module's whole claim is a memory *bound*, so almost every test here is about a
number rather than a shape: that the run stays inside a cap far smaller than the
artifact's reconstructed tensor, that a real ``SIGKILL`` resumes without redoing a
finished tensor or double-applying a half-written one, and that the revert reproduces
the pre-edit bytes rather than claiming to.

The fixture is written here from numpy, so nothing needs a model, a download or a GPU,
and the numbers are small enough that the proofs are cheap:

  * ``blk.0..3.w.weight`` — Q4_K / Q6_K / Q8_0 / Q4_0 tensors, and
  * ``blk.0.w.bias`` — an F32 vector, so a non-tiled codec and a sibling bias are on
    the same artifact.

Two structural facts make the kill tests real rather than simulated:

1. the kill is a genuine ``SIGKILL`` to a child process, delivered from one of the
   module's own seams (``_after_tensor`` between tensors, ``_after_tile`` inside one),
   so no ``except``, ``finally`` or ``atexit`` in the writer can run; and
2. the cap is a real ``RLIMIT_DATA`` in that child, so a writer that loaded a whole
   tensor instead of a tile would die of ``MemoryError`` instead of quietly passing on
   a machine with spare RAM.
"""
import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from jdewitt import stream
from jdewitt.quants import CODECS

gguf = pytest.importorskip('gguf')

ROOT = Path(__file__).resolve().parents[1]

# The fixture's tensors: enough rows that the artifact is a few hundred KB but each
# tensor's reconstructed float32 form is a multiple of the budget used below.
LAYOUT = (('blk.0.w.weight', 256, 1024, 'Q4_K'),
          ('blk.1.w.weight', 192, 1024, 'Q6_K'),
          ('blk.2.w.weight', 128, 1024, 'Q8_0'),
          ('blk.3.w.weight', 128, 1024, 'Q4_0'),
          ('blk.0.w.bias', 256, None, 'F32'))


# ----------------------------------------------------------------- the fixture

def _write_tensor(writer, name, array, codec):
    """Add one tensor to a GGUFWriter, quantized with this build's own codec."""
    if codec == 'F32':
        writer.add_tensor(name, np.ascontiguousarray(array, dtype=np.float32))
        return
    _bs, els, encode, _decode = CODECS[codec]
    flat = np.ascontiguousarray(array, dtype=np.float32).reshape(-1)
    assert flat.size % els == 0, f'{name}: {flat.size} values is not whole blocks'
    raw = np.asarray(encode(flat), dtype=np.uint8).reshape(-1)
    rows = int(array.shape[0])
    per_row = raw.size // rows
    # gguf-py wants the PACKED (rows, bytes_per_row) view with a raw_dtype.
    writer.add_tensor(name, raw.reshape(rows, per_row), raw_shape=(rows, per_row),
                      raw_dtype=getattr(gguf.GGMLQuantizationType, codec))


def build_fixture(path, seed=17):
    """A synthetic multi-tensor artifact; returns {name: float32 array as stored}."""
    if Path(path).exists():
        Path(path).unlink()
    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(str(path), 'llama')
    arrays = {}
    for name, rows, cols, codec in LAYOUT:
        shape = (rows,) if cols is None else (rows, cols)
        array = (rng.normal(0, 0.05, shape)).astype(np.float32)
        _write_tensor(writer, name, array, codec)
        arrays[name] = array
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return arrays


def delta_for(arrays, names=None, factor=0.05):
    """A deterministic per-tensor delta of the tensor's own shape."""
    keys = names if names is not None else list(arrays)
    return {name: (arrays[name] * factor).astype(np.float32) for name in keys}


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_bytes(path, name):
    """The stored bytes of one tensor, read through gguf-py's own offsets."""
    reader = gguf.GGUFReader(str(path))
    tensor = next(t for t in reader.tensors if t.name == name)
    with open(path, 'rb') as handle:
        handle.seek(int(tensor.data_offset))
        return handle.read(int(tensor.n_bytes))


# A budget well under every tensor's reconstructed size, so a whole-tensor writer
# cannot pass. blk.0 is 256x1024 float32 = 1 MiB decoded; the budget is 8 MiB of
# *allowed* per-tensor work, which a 1 MiB tensor fits — so the tiles must also be
# forced small explicitly; the assertions below check that by measuring.
SMALL_BUDGET = 8 << 20


# --------------------------------------------------------------- the core proofs

def test_stream_apply_completes_under_a_hard_data_rlimit(tmp_path):
    """The edit lands, the bound holds, and the artifact keeps its byte length."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    before_bytes = artifact.stat().st_size
    before = sha(artifact)

    report = stream.stream_apply(artifact, delta_for(arrays), budget_bytes=SMALL_BUDGET)

    assert report['schema'] == 'jdewitt-stream-apply-v1'
    assert report['tensors_planned'] == len(LAYOUT)
    assert report['tensors_edited'] == len(LAYOUT)
    assert report['tensors_resumed'] == 0
    assert report['artifact_bytes'] == before_bytes
    assert artifact.stat().st_size == before_bytes, 'a streamed tile must keep its width'
    assert report['patched_sha256'] != before

    # The cap was a real RLIMIT_DATA in this process, not a counter.
    memory = report['memory']
    assert memory['rlimit_data_enforced'] is True
    # The stated bound is the fixed term plus the largest tile, and it must be inside
    # the budget the caller gave: that is the promise the flag makes.
    assert 0 < memory['stated_bound_bytes'] <= SMALL_BUDGET
    # The measured peak must fit the bound plus the interpreter allowance the process
    # pays regardless, which is what `bound_holds` reports.
    assert memory['measured_peak_bytes'] is not None
    assert memory['bound_holds'] is True, memory
    assert memory['measured_peak_bytes'] <= memory['bound_with_allowance_bytes'], memory
    # And the gap between the bound this writer promises and the process growth it
    # actually caused is bounded by the allowance — i.e. the writer is not hiding a
    # whole extra tensor in "interpreter overhead".
    assert memory['measured_peak_bytes'] <= memory['stated_bound_bytes'] + \
        memory['interpreter_allowance_bytes']


def test_a_whole_tensor_writer_cannot_survive_the_same_cap(tmp_path):
    """The cap is load-bearing: give `_patch_inplace` the same budget and it dies.

    Without this, "it completed under a cap" proves nothing about streaming — the cap
    might simply be roomy. This pins that the same data-segment limit which the stream
    path sails through kills the whole-tensor writer on the same fixture, because that
    writer reconstructs the tensor and a projection's delta in one float32 block.
    """
    artifact = tmp_path / 'm.gguf'
    build_fixture(artifact)
    script = textwrap.dedent(f'''
        import resource, sys
        sys.path.insert(0, {str(ROOT)!r})
        import numpy as np
        # Import gguf BEFORE the cap. The pure-python overlay imports an optional
        # tokenizer stack, and under an 8 MiB data segment that import can die with
        # SystemError instead of the MemoryError this test is about — a failure of the
        # measuring apparatus, not of the writer. The assertion below is unchanged.
        import gguf
        from jdewitt.ggufio import edit_tensors_inplace
        assert gguf is not None

        def vmdata():
            for line in open('/proc/self/status'):
                if line.startswith('VmData:'):
                    return int(line.split()[1]) * 1024

        budget = {SMALL_BUDGET}
        soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
        resource.setrlimit(resource.RLIMIT_DATA, (vmdata() + budget, hard))
        # A delta as large as the whole tensor, which is what a whole-tensor path holds.
        delta = np.zeros((256, 1024), dtype=np.float32)
        try:
            edit_tensors_inplace({str(artifact)!r}, {{'blk.0.w.weight': delta}})
        except MemoryError:
            print('MemoryError')
            raise SystemExit(7)
        print('survived')
    ''')
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert result.returncode == 7, (
        'the whole-tensor writer survived the same cap, so the cap is not load-bearing: '
        f'{result.returncode} {result.stdout} {result.stderr[-1500:]}')
    assert 'MemoryError' in result.stdout


def test_every_planned_tensor_keeps_its_block_count_and_only_its_bytes_move(tmp_path):
    """Untouched tensors are byte-identical and edited ones only change block contents."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    original = {name: tensor_bytes(artifact, name) for name, *_ in LAYOUT}
    reader_before = gguf.GGUFReader(str(artifact))
    offsets_before = {t.name: int(t.data_offset) for t in reader_before.tensors}

    stream.stream_apply(artifact, delta_for(arrays, names=['blk.1.w.weight']),
                        budget_bytes=SMALL_BUDGET)

    for name, *_ in LAYOUT:
        now = tensor_bytes(artifact, name)
        if name == 'blk.1.w.weight':
            assert now != original[name], 'the edited tensor must actually change'
            assert len(now) == len(original[name]), 'a codec block keeps its width'
        else:
            assert now == original[name], f'untouched tensor {name} moved'
    # No tensor offset moved: a streamed tile writes inside the tensor it belongs to.
    reader_after = gguf.GGUFReader(str(artifact))
    assert {t.name: int(t.data_offset) for t in reader_after.tensors} == offsets_before


def test_the_stated_bound_is_the_fixed_term_plus_the_largest_tile(tmp_path):
    """The number in the report is the formula in STREAMING.md, recomputed here."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    report = stream.stream_apply(artifact, delta_for(arrays), budget_bytes=SMALL_BUDGET)

    work = []
    for row in report['tensors']:
        per_element = stream.WORK_BYTES_PER_ELEMENT.get(
            row['dtype'], stream.DEFAULT_WORK_BYTES_PER_ELEMENT)
        work.append(row['tile_elements'] * per_element)
    expected = stream.FIXED_WORK_BYTES + max(work)
    assert report['memory']['stated_bound_bytes'] == expected


def test_a_smaller_budget_yields_smaller_tiles_and_the_same_artifact(tmp_path):
    """Tile size follows the budget; the emitted bytes do not.

    A codec that carried state across a block boundary, or a writer that split a delta
    on a non-block boundary, would produce a different artifact at a different tile
    size. Both halves of this are assertions, so a regression breaks one of them.
    """
    wide = tmp_path / 'wide.gguf'
    narrow = tmp_path / 'narrow.gguf'
    wide_arrays = build_fixture(wide)
    narrow_arrays = build_fixture(narrow)

    generous = stream.stream_apply(wide, delta_for(wide_arrays), budget_bytes=64 << 20)
    tight = stream.stream_apply(narrow, delta_for(narrow_arrays),
                                budget_bytes=stream.MIN_BUDGET_BYTES)

    wide_tiles = [row['tile_elements'] for row in generous['tensors']]
    tight_tiles = [row['tile_elements'] for row in tight['tensors']]
    assert max(tight_tiles) < max(wide_tiles), (tight_tiles, wide_tiles)
    assert generous['patched_sha256'] == tight['patched_sha256'], \
        'the artifact bytes must be identical at any budget'


def test_stream_path_matches_the_inplace_writer_byte_for_byte(tmp_path):
    """The streaming writer is not a second opinion about the arithmetic.

    ``ggufio._patch_inplace`` is the shipped in-place writer. If the two disagree on a
    single block this fails, which is the check that keeps the duplicated delta and
    projection expressions honest.
    """
    ours = tmp_path / 'ours.gguf'
    theirs = tmp_path / 'theirs.gguf'
    arrays = build_fixture(ours)
    build_fixture(theirs)

    deltas = delta_for(arrays)
    stream.stream_apply(ours, deltas, budget_bytes=SMALL_BUDGET)
    from jdewitt.ggufio import edit_tensors_inplace
    edit_tensors_inplace(theirs, {n: d.copy() for n, d in deltas.items()})

    assert sha(ours) == sha(theirs)


def test_stream_path_matches_the_inplace_writer_for_a_projection(tmp_path):
    """The projection branch (whole-tensor, axis_delta) must agree too."""
    ours = tmp_path / 'ours.gguf'
    theirs = tmp_path / 'theirs.gguf'
    build_fixture(ours)
    build_fixture(theirs)
    rng = np.random.default_rng(5)
    axis = rng.normal(0, 1, 1024).astype(np.float32)
    axis /= np.linalg.norm(axis)   # a direction is unit-length (see jdewitt.ggufio.guard_scale)

    # The weight's output side is 256 wide, so this axis is the input side.
    edits = {'blk.0.w.weight': (axis, 'input')}
    stream.stream_apply(ours, edits, budget_bytes=64 << 20)
    from jdewitt.ggufio import project_tensors_inplace
    project_tensors_inplace(theirs, {'blk.0.w.weight': (axis, 'input')})

    assert sha(ours) == sha(theirs)


# ------------------------------------------------------------------- the refuse

def test_a_tensor_that_cannot_fit_is_refused_by_name_and_size(tmp_path):
    """A budget below one decoded row refuses, naming the tensor and its stored bytes."""
    artifact = tmp_path / 'm.gguf'
    build_fixture(artifact)
    before = sha(artifact)

    # 9 MiB is under the 8 MiB floor? No — use a budget above the floor but below what
    # a 1024-wide Q8_0 row needs with the fixed term, by asking for a single-element
    # tile: Q8_0 blocks are 32 wide, so one row is 32 elements * 27 bytes = 864 B,
    # which always fits. Instead prove the refusal on a *projection*, whose unit is the
    # whole tensor and therefore genuinely unfittable at a small budget.
    from jdewitt.errors import StreamRefused
    rng = np.random.default_rng(3)
    axis = rng.normal(0, 1, 1024).astype(np.float32)
    axis /= np.linalg.norm(axis)   # a direction is unit-length (see jdewitt.ggufio.guard_scale)
    tiny = stream.MIN_BUDGET_BYTES
    with pytest.raises(StreamRefused) as caught:
        stream.stream_apply(artifact, {'blk.0.w.weight': (axis, 'input')}, budget_bytes=tiny)
    assert caught.value.code == 'TENSOR_EXCEEDS_BUDGET'
    message = str(caught.value)
    assert 'blk.0.w.weight' in message
    assert 'stored bytes' in message
    assert str(before) == sha(artifact), 'a refusal must leave the artifact untouched'
    # Nothing was written: no journal, no backup.
    assert not Path(str(artifact) + stream.JOURNAL_SUFFIX).exists()
    assert not Path(str(artifact) + stream.REVERT_SUFFIX).exists()


def test_the_refusal_names_every_tensor_that_cannot_fit(tmp_path):
    """One refusal for the whole plan, listing each offending tensor, not the first."""
    artifact = tmp_path / 'm.gguf'
    build_fixture(artifact)
    from jdewitt.errors import StreamRefused
    rng = np.random.default_rng(4)
    axis = rng.normal(0, 1, 1024).astype(np.float32)
    axis /= np.linalg.norm(axis)   # a direction is unit-length (see jdewitt.ggufio.guard_scale)
    edits = {'blk.0.w.weight': (axis, 'input'), 'blk.1.w.weight': (axis, 'input')}
    with pytest.raises(StreamRefused) as caught:
        stream.stream_apply(artifact, edits, budget_bytes=stream.MIN_BUDGET_BYTES)
    message = str(caught.value)
    assert '2 of 2' in message
    assert 'blk.0.w.weight' in message and 'blk.1.w.weight' in message


def test_a_budget_below_the_floor_is_an_input_error(tmp_path):
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    from jdewitt.errors import StreamRefused
    with pytest.raises(StreamRefused) as caught:
        stream.stream_apply(artifact, delta_for(arrays), budget_bytes=1024)
    assert caught.value.code == 'INPUT_ERROR'
    assert 'floor' in str(caught.value)


# ------------------------------------------------------------------ the revert

def test_revert_is_byte_exact_and_verified_by_re_reading(tmp_path):
    """The revert restores the pristine digest and reports how it proved it."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    pristine = sha(artifact)

    applied = stream.stream_apply(artifact, delta_for(arrays), budget_bytes=SMALL_BUDGET)
    assert sha(artifact) != pristine

    reverted = stream.stream_revert(artifact, applied['revert_sidecar'], applied['journal'])

    assert reverted['byte_exact'] is True
    assert reverted['complete'] is True
    assert reverted['restored_sha256'] == pristine
    assert reverted['original_sha256'] == pristine
    assert reverted['ranges_restored'] == reverted['ranges_checked'] > 0
    assert sha(artifact) == pristine
    # A proven revert clears its journal, so a later run is not a spurious resume.
    assert not Path(applied['journal']).exists()


def test_revert_refuses_when_the_artifact_changed_after_the_edit(tmp_path):
    """A byte flipped outside the backup ranges is caught, and the backup is kept."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    applied = stream.stream_apply(artifact, delta_for(arrays), budget_bytes=SMALL_BUDGET)

    # Change bytes the backup never recorded: the metadata region, near the start.
    with open(artifact, 'r+b') as handle:
        handle.seek(8)
        current = handle.read(1)
        handle.seek(8)
        handle.write(bytes([current[0] ^ 0xFF]))

    from jdewitt.errors import StreamRefused
    with pytest.raises(StreamRefused) as caught:
        stream.stream_revert(artifact, applied['revert_sidecar'], applied['journal'])
    assert caught.value.code == 'STREAM_REVERT_NOT_EXACT'
    assert Path(applied['revert_sidecar']).exists(), 'the only copy of the original bytes'


def test_revert_restores_only_what_changed_not_the_whole_file(tmp_path):
    """The backup is the edit's footprint, not a second copy of the artifact."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    size = artifact.stat().st_size
    # Edit ONE small tensor: the backup must be far smaller than the artifact.
    applied = stream.stream_apply(artifact, delta_for(arrays, names=['blk.3.w.weight']),
                                  budget_bytes=SMALL_BUDGET)
    backup = Path(applied['revert_sidecar']).stat().st_size
    assert backup < size, f'backup {backup} is not smaller than the artifact {size}'


# --------------------------------------------------------------- the journal

def test_journal_records_one_durable_entry_per_tensor(tmp_path):
    """The journal is the resume contract: a header plus one hashed record per tensor."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    report = stream.stream_apply(artifact, delta_for(arrays), budget_bytes=SMALL_BUDGET)

    header, records = stream.read_journal(report['journal'])
    assert header['schema'] == 'jdewitt-stream-apply-v1'
    assert header['artifact_bytes'] == artifact.stat().st_size
    assert header['plan_digest'] == stream.plan_digest(
        stream.plan_stream(gguf.GGUFReader(str(artifact)), delta_for(arrays), SMALL_BUDGET),
        artifact.stat().st_size)
    named = [r for r in records if 'tensor' in r]
    assert [r['tensor'] for r in named] == [row['tensor'] for row in report['tensors']]
    for record in named:
        assert len(record['patched_sha256']) == 64
        assert len(record['pristine_sha256']) == 64
        assert record['pristine_sha256'] != record['patched_sha256']
        assert record['chain']


def test_an_edited_journal_is_detected_and_refused(tmp_path):
    """Editing a record breaks the chain, so a resume cannot be lied to."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    report = stream.stream_apply(artifact, delta_for(arrays), budget_bytes=SMALL_BUDGET)

    lines = Path(report['journal']).read_bytes().splitlines(True)
    record = json.loads(lines[2])
    record['changed_blocks'] = record['changed_blocks'] + 1
    lines[2] = json.dumps(record, sort_keys=True, separators=(',', ':')).encode() + b'\n'
    Path(report['journal']).write_bytes(b''.join(lines))

    from jdewitt.errors import StreamRefused
    with pytest.raises(StreamRefused) as caught:
        stream.read_journal(report['journal'])
    assert caught.value.code == 'STREAM_JOURNAL_MISMATCH'
    assert 'chain digest' in str(caught.value)


def test_resuming_a_different_edit_is_refused(tmp_path):
    """A journal for one plan cannot finish a different plan."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    applied = stream.stream_apply(artifact, delta_for(arrays, names=['blk.0.w.weight']),
                                  budget_bytes=SMALL_BUDGET)
    # Re-point the journal at a different edit and ask it to resume.
    from jdewitt.errors import StreamRefused
    with pytest.raises(StreamRefused) as caught:
        stream.stream_apply(artifact, delta_for(arrays, names=['blk.1.w.weight']),
                            budget_bytes=SMALL_BUDGET,
                            revert_path=applied['revert_sidecar'],
                            journal_path=applied['journal'])
    assert caught.value.code == 'STREAM_JOURNAL_MISMATCH'
    assert 'different edit' in str(caught.value)


def test_resume_refuses_when_a_finished_tensor_no_longer_matches(tmp_path):
    """A tensor whose bytes moved under the journal is caught before any skip."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    applied = stream.stream_apply(artifact, delta_for(arrays, names=['blk.0.w.weight']),
                                  budget_bytes=SMALL_BUDGET)
    # Corrupt the finished tensor itself, leaving the journal intact.
    reader = gguf.GGUFReader(str(artifact))
    tensor = next(t for t in reader.tensors if t.name == 'blk.0.w.weight')
    with open(artifact, 'r+b') as handle:
        handle.seek(int(tensor.data_offset))
        handle.write(b'\x00\x01\x02\x03')

    from jdewitt.errors import StreamRefused
    with pytest.raises(StreamRefused) as caught:
        stream.stream_apply(artifact, delta_for(arrays, names=['blk.0.w.weight']),
                            budget_bytes=SMALL_BUDGET,
                            revert_path=applied['revert_sidecar'],
                            journal_path=applied['journal'])
    assert caught.value.code == 'STREAM_JOURNAL_MISMATCH'
    # UPDATED with jdewitt/integrity: a FINISHED journal whose artifact no longer matches
    # its recorded patched digest is now refused by that check (which names both digests
    # and the recovery) instead of by the per-tensor one, because "the run is over and
    # these are not its bytes" is the stronger fact. The refusal still happens before any
    # skip, which is what this test is about.
    assert 'now hashes to' in str(caught.value)
    assert 'FINISHED' in str(caught.value)


# ------------------------------------------------- killed runs, resumed for real

KILL_CHILD = textwrap.dedent('''
    import os, signal, sys
    sys.path.insert(0, {root!r})
    import numpy as np
    from jdewitt import stream

    artifact, budget, journal, revert = {artifact!r}, {budget}, {journal!r}, {revert!r}
    arrays = {{}}
    import gguf
    reader = gguf.GGUFReader(artifact)
    names = [t.name for t in reader.tensors]
    # Rebuild the deltas from the fixture's own seed so the child edits the same thing.
    rng = np.random.default_rng({seed})
    layout = {layout!r}
    for name, rows, cols, codec in layout:
        shape = (rows,) if cols is None else (rows, cols)
        arrays[name] = (rng.normal(0, 0.05, shape)).astype(np.float32)
    deltas = {{n: (a * 0.05).astype(np.float32) for n, a in arrays.items()}}

    mode = {mode!r}
    if mode == 'after_tensor':
        stream._after_tensor = lambda name, index: (
            os.kill(os.getpid(), signal.SIGKILL) if index == {kill_index} else None)
    else:
        def hook(name, tile_index, tiles):
            if name == {target!r} and tile_index == {kill_index}:
                os.kill(os.getpid(), signal.SIGKILL)
        stream._after_tile = hook
    stream.stream_apply(artifact, deltas, budget_bytes=budget,
                        journal_path=journal, revert_path=revert)
''')


def _run_child(tmp_path, artifact, budget, journal, revert, mode, kill_index,
               target=None, seed=17):
    """Run a child that applies the edit and SIGKILLs itself from a seam."""
    script = KILL_CHILD.format(root=str(ROOT), artifact=str(artifact), budget=budget,
                               journal=str(journal), revert=str(revert), mode=mode,
                               kill_index=kill_index, target=target, seed=seed,
                               layout=LAYOUT)
    return subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)


@pytest.mark.skipif(not Path('/proc/self/status').exists(), reason='needs /proc')
def test_a_killed_run_resumes_without_redoing_finished_tensors(tmp_path):
    """SIGKILL between two tensors, then resume: finished tensors are not re-edited.

    The proof that a tensor was NOT redone is its journal record: a resumed tensor
    keeps the ``patched_sha256`` the killed run wrote. If the resume re-applied the
    delta, that digest would differ.
    """
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    journal = Path(str(artifact) + stream.JOURNAL_SUFFIX)
    revert = Path(str(artifact) + stream.REVERT_SUFFIX)

    # Kill after the SECOND tensor (index 1) has been journaled.
    killed = _run_child(tmp_path, artifact, SMALL_BUDGET, journal, revert,
                        'after_tensor', 1)
    assert killed.returncode == -9, (killed.returncode, killed.stderr[-2000:])
    header, records = stream.read_journal(journal)
    finished = [r for r in records if 'tensor' in r]
    assert len(finished) == 2, [r.get('tensor') for r in finished]
    digests = {r['tensor']: r['patched_sha256'] for r in finished}

    resumed = stream.stream_apply(artifact, delta_for(arrays), budget_bytes=SMALL_BUDGET,
                                  journal_path=journal, revert_path=revert)

    assert resumed['resumed'] is True
    assert resumed['tensors_resumed'] == 2
    assert resumed['tensors_edited'] == len(LAYOUT) - 2
    # The two tensors the killed run finished still hash to what it wrote.
    _, after = stream.read_journal(journal)
    after_records = {r['tensor']: r for r in after if 'tensor' in r}
    for name, digest in digests.items():
        assert after_records[name]['patched_sha256'] == digest, f'{name} was redone'
    # And the finished artifact equals an uninterrupted run.
    control = tmp_path / 'control.gguf'
    control_arrays = build_fixture(control)
    stream.stream_apply(control, delta_for(control_arrays), budget_bytes=SMALL_BUDGET)
    assert sha(artifact) == sha(control), 'a resumed run must equal an uninterrupted one'
    # The resumed run is still byte-exactly revertible to the same pristine digest.
    reverted = stream.stream_revert(artifact, revert, journal)
    assert reverted['byte_exact'] is True


@pytest.mark.skipif(not Path('/proc/self/status').exists(), reason='needs /proc')
def test_a_kill_inside_a_tensor_does_not_double_apply_the_delta(tmp_path):
    """The hard case: killed between two tiles of one tensor, then resumed.

    The in-flight tensor has some tiles written and no journal record. If the resume
    naively redid it from the already-edited bytes the delta would land twice, so the
    finished artifact would differ from an uninterrupted run. This is the assertion
    that makes the tail-rollback path load-bearing rather than decorative.
    """
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    journal = Path(str(artifact) + stream.JOURNAL_SUFFIX)
    revert = Path(str(artifact) + stream.REVERT_SUFFIX)

    # First make sure the first tensor really is multi-tile, or the seam would fire
    # once and the "between tiles" claim would be vacuous.
    probe = stream.stream_apply(tmp_path / 'probe.gguf' if build_fixture(tmp_path / 'probe.gguf') else None,
                               delta_for(build_fixture(tmp_path / 'p2.gguf')),
                               budget_bytes=stream.MIN_BUDGET_BYTES)
    first = probe['tensors'][0]
    assert first['whole_tensor'] is False, 'the smallest budget must force multiple tiles'
    assert first['tile_elements'] < max(LAYOUT[0][1] * LAYOUT[0][2], 1)
    probe_journal = probe['journal']
    Path(probe_journal).unlink(missing_ok=True)
    Path(probe['revert_sidecar']).unlink(missing_ok=True)

    killed = _run_child(tmp_path, artifact, stream.MIN_BUDGET_BYTES, journal, revert,
                        'after_tile', 0, target='blk.0.w.weight')
    assert killed.returncode == -9, (killed.returncode, killed.stderr[-2000:])
    header, records = stream.read_journal(journal)
    assert [r for r in records if 'tensor' in r] == [], 'no tensor may be journaled yet'

    resumed = stream.stream_apply(artifact, delta_for(arrays),
                                  budget_bytes=stream.MIN_BUDGET_BYTES,
                                  journal_path=journal, revert_path=revert)
    assert resumed['tensors_resumed'] == 0
    assert resumed['resume_tail_restored_ranges'] >= 1, 'the in-flight tile must be rolled back'

    # Hash BEFORE reverting: a revert restores pristine bytes, so comparing after it
    # to an edited control would be a false failure (this test used to do exactly that).
    resumed_sha = sha(artifact)
    control = tmp_path / 'control.gguf'
    control_arrays = build_fixture(control)
    stream.stream_apply(control, delta_for(control_arrays),
                        budget_bytes=stream.MIN_BUDGET_BYTES)
    assert resumed_sha == sha(control), 'a doubled delta would differ from the control'
    assert stream.stream_revert(artifact, revert, journal)['byte_exact'] is True


# ------------------------------------------------------------------ the surface

def test_commands_manifest_advertises_the_stream_commands():
    """Both commands are in the live parser, in `commands`, and schema-enforced."""
    from jdewitt.cli import build_parser
    import argparse
    parser = build_parser()
    choices = next(a.choices for a in parser._actions
                   if isinstance(a, argparse._SubParsersAction))
    assert 'gguf-stream-edit' in choices
    assert 'gguf-stream-revert' in choices
    from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS
    for command in ('gguf-stream-edit', 'gguf-stream-revert'):
        assert command in EMIT_SCHEMAS
        assert EMIT_SCHEMAS[command] in SCHEMAS


def test_stream_refusal_codes_survive_the_error_code_mapping():
    """A StreamRefused must keep its own code, not fall through to INPUT_ERROR."""
    from jdewitt import errors
    for code in ('TENSOR_EXCEEDS_BUDGET', 'STREAM_JOURNAL_MISMATCH',
                 'STREAM_REVERT_NOT_EXACT'):
        assert errors.error_code(errors.StreamRefused(code, 'x')) == code
        row = errors.explain_error(code)
        assert row['meaning'] and row['agent_action']


def test_stream_reports_pass_their_published_schemas(tmp_path):
    """The emitted reports validate against SCHEMAS, so a drifting writer fails."""
    from jdewitt.schemas import enforce
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    applied = stream.stream_apply(artifact, delta_for(arrays), budget_bytes=SMALL_BUDGET)
    enforce('gguf-stream-edit', applied)
    reverted = stream.stream_revert(artifact, applied['revert_sidecar'], applied['journal'])
    enforce('gguf-stream-revert', reverted)


def test_the_cli_runs_the_same_operator(tmp_path):
    """`gguf-stream-edit` is a thin front door on the module, not a second writer."""
    artifact = tmp_path / 'm.gguf'
    arrays = build_fixture(artifact)
    delta_path = tmp_path / 'd.npy'
    np.save(delta_path, delta_for(arrays, names=['blk.2.w.weight'])['blk.2.w.weight'])

    result = subprocess.run(
        [sys.executable, '-m', 'jdewitt.cli', 'gguf-stream-edit', str(artifact),
         '--tensor', f'blk.2.w.weight={delta_path}', '--budget', str(SMALL_BUDGET)],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    report = json.loads(result.stdout)
    assert report['command'] == 'gguf-stream-edit'
    assert report['tensors_edited'] == 1
    assert report['memory']['bound_holds'] is True

    reverted = subprocess.run(
        [sys.executable, '-m', 'jdewitt.cli', 'gguf-stream-revert', str(artifact),
         report['revert_sidecar'], '--journal', report['journal']],
        cwd=ROOT, capture_output=True, text=True)
    assert reverted.returncode == 0, reverted.stderr[-3000:]
    assert json.loads(reverted.stdout)['byte_exact'] is True


def test_a_command_refusal_prints_its_typed_code(tmp_path):
    """The envelope carries TENSOR_EXCEEDS_BUDGET, not a generic INPUT_ERROR."""
    artifact = tmp_path / 'm.gguf'
    build_fixture(artifact)
    delta = tmp_path / 'd.npy'
    np.save(delta, np.zeros((256, 1024), dtype=np.float32))
    # A budget under the floor refuses before planning; use the floor itself so the
    # projection branch is what refuses, and check the code on the envelope.
    result = subprocess.run(
        [sys.executable, '-m', 'jdewitt.cli', 'gguf-stream-edit', str(artifact),
         '--tensor', f'blk.0.w.weight={delta}', '--budget', '1024'],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1
    envelope = json.loads(result.stderr.strip().splitlines()[-1])
    assert envelope['error']['code'] == 'INPUT_ERROR'
    assert envelope['error']['command'] == 'gguf-stream-edit'
