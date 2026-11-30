# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic proofs for the shard-streaming safetensors apply and the 4-bit guard.

Nothing here is a model. The checkpoint is a handful of F32/F16/BF16 tensors in two
or three shards, written by ``safetensors.numpy`` and read back with byte comparisons,
so every claim in this file is a byte fact on this host:

* an edit lands and every untouched tensor (and every untouched byte of an edited
  shard) is identical;
* a simulated kill mid-run resumes from the journal and produces the same bytes as an
  uninterrupted run, and never re-applies a shard it already committed;
* revert restores every shard byte-exactly against the source, from a sparse backup
  that holds only the edited ranges;
* a zero delta that leaves a tensor byte-identical is reported, and a tensor over the
  cap is refused with its exact id and size;
* the 4-bit capture path refuses with ``LOAD_4BIT_EXTRA_MISSING`` when bitsandbytes is
  absent (proved by removing the spec, so it holds on a box that has bnb), and
  ``import jdewitt.quantload`` never imports torch.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from jdewitt import errors, quantload, shardapply

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def header_map(path):
    """{tensor: {'dtype','shape','data_offsets'}} read straight from the file."""
    raw = Path(path).read_bytes()
    size = int.from_bytes(raw[:8], 'little')
    header = json.loads(raw[8:8 + size])
    header.pop('__metadata__', None)
    base = 8 + size
    return header, base, raw


def write_checkpoint(directory, layout):
    """``layout`` is ``{shard name: {tensor: ndarray}}``; writes shards + index + config."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for shard, tensors in layout.items():
        save_file(tensors, directory / shard)
        for tensor in tensors:
            weight_map[tensor] = shard
    if len(layout) > 1:
        (directory / 'model.safetensors.index.json').write_text(json.dumps(
            {'metadata': {'total_size': 0}, 'weight_map': weight_map}))
    (directory / 'config.json').write_text('{"model_type":"fixture"}')
    (directory / 'tokenizer.json').write_text('{"fixture":true}')
    return directory


def fixture(tmp_path):
    """Three shards, mixed dtypes, a distinct value per tensor (a reversed axis shows)."""
    rng = np.random.default_rng(11)
    layout = {
        'model-00001-of-00003.safetensors': {
            'model.layers.0.self_attn.o_proj.weight': rng.standard_normal((8, 6), dtype=np.float32),
            'model.layers.0.mlp.down_proj.weight': rng.standard_normal((6, 8), dtype=np.float32),
        },
        'model-00002-of-00003.safetensors': {
            'model.layers.1.self_attn.o_proj.weight': rng.standard_normal((8, 6), dtype=np.float32).astype(np.float16),
            'model.layers.1.mlp.down_proj.weight': rng.standard_normal((6, 8), dtype=np.float32),
        },
        'model-00003-of-00003.safetensors': {
            'model.embed_tokens.weight': rng.standard_normal((12, 6), dtype=np.float32),
        },
    }
    return write_checkpoint(tmp_path / 'src', layout), layout


def deltas(layout, tensors, value):
    return {tensor: np.full(layout_shard(layout, tensor).size, value, dtype=np.float32)
            for tensor in tensors}


def layout_shard(layout, tensor):
    for tensors in layout.values():
        if tensor in tensors:
            return tensors[tensor]
    raise KeyError(tensor)


# ------------------------------------------------------------------ the apply

def test_edit_lands_and_every_untouched_tensor_is_byte_identical(tmp_path):
    src, layout = fixture(tmp_path)
    edits = {'model.layers.0.self_attn.o_proj.weight': np.full((8, 6), 0.5, np.float32),
             'model.layers.1.mlp.down_proj.weight': np.full((6, 8), -0.25, np.float32)}
    report = shardapply.apply(src, tmp_path / 'out', edits)
    out = tmp_path / 'out'

    assert report['schema'] == 'jdewitt-safetensors-apply-v1'
    assert report['tensors'] == 2 and report['shards'] == 3
    assert set(report['shards_written']) == {'model-00001-of-00003.safetensors',
                                             'model-00002-of-00003.safetensors'}

    # Untouched shard: byte-for-byte the source, whole file.
    untouched = 'model-00003-of-00003.safetensors'
    assert (out / untouched).read_bytes() == (src / untouched).read_bytes()
    assert report['untouched_shards_identical'] == 1

    # Untouched tensors in a touched shard: identical value AND identical bytes.
    for shard in report['shards_written']:
        before, base_b, raw_b = header_map(src / shard)
        after, base_a, raw_a = header_map(out / shard)
        assert base_a == base_b, 'the safetensors header must not move'
        for tensor, info in before.items():
            start, end = info['data_offsets']
            got, want = raw_a[base_a + start:base_a + end], raw_b[base_b + start:base_b + end]
            if tensor in edits:
                assert got != want, f'{tensor} was named as an edit and did not change'
            else:
                assert got == want, f'{tensor} was not edited but its bytes moved'

    # The edit is exactly source + delta at float32 storage.
    got = np.fromfile(out / 'model-00001-of-00003.safetensors', dtype=np.uint8)
    header, base, _raw = header_map(out / 'model-00001-of-00003.safetensors')
    start, end = header['model.layers.0.self_attn.o_proj.weight']['data_offsets']
    values = got[base + start:base + end].view(np.float32).reshape(8, 6)
    np.testing.assert_allclose(values, layout_shard(layout, 'model.layers.0.self_attn.o_proj.weight') + 0.5,
                               rtol=0, atol=1e-6)

    # Non-tensor files came along, and so did the index.
    assert (out / 'config.json').read_bytes() == (src / 'config.json').read_bytes()
    assert (out / 'model.safetensors.index.json').read_bytes() == (src / 'model.safetensors.index.json').read_bytes()


def write_raw_safetensors(path, tensors):
    """Write a safetensors file from ``{name: (dtype, shape, raw bytes)}`` by hand.

    ``safetensors.numpy`` has no bfloat16 dtype and this build's ``TensorSpec`` needs a
    live data pointer, so a BF16 fixture is written the way the format actually is: an
    8-byte little-endian header length, the JSON header, then the concatenated tensor
    bytes at the declared offsets.
    """
    header, blobs, offset = {}, [], 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    body = json.dumps(header, separators=(',', ':')).encode()
    body += b' ' * (-len(body) % 8)
    Path(path).write_bytes(len(body).to_bytes(8, 'little') + body + b''.join(blobs))
    return Path(path)


def test_f16_and_bf16_tensors_are_edited_at_their_own_storage_dtype(tmp_path):
    rng = np.random.default_rng(5)
    half = rng.standard_normal((4, 4), dtype=np.float32).astype(np.float16)
    brain = rng.standard_normal((4, 4), dtype=np.float32)
    from jdewitt.quants import quantize_bf16, dequantize_bf16
    raw_brain = quantize_bf16(brain.reshape(-1)).tobytes()
    src = tmp_path / 'src'
    src.mkdir()
    write_raw_safetensors(src / 'model.safetensors',
                          {'half': ('F16', (4, 4), half.tobytes()),
                           'brain': ('BF16', (4, 4), raw_brain)})
    (src / 'config.json').write_text('{"model_type":"fixture"}')
    report = shardapply.apply(src, tmp_path / 'out',
                              {'half': np.full(16, 1.0, np.float32),
                               'brain': np.full(16, 1.0, np.float32)})
    assert sorted(report['edited']) == ['brain', 'half']
    header, base, stored = header_map(tmp_path / 'out' / 'model.safetensors')
    assert header['half']['dtype'] == 'F16' and header['brain']['dtype'] == 'BF16'
    begin, end = header['brain']['data_offsets']
    after = dequantize_bf16(stored[base + begin:base + end], 16).reshape(4, 4)
    np.testing.assert_allclose(after, brain + 1.0, rtol=0, atol=2 ** -6)
    begin, end = header['half']['data_offsets']
    after_half = np.frombuffer(stored[base + begin:base + end], dtype=np.float16).reshape(4, 4)
    np.testing.assert_allclose(after_half, half + 1.0, rtol=0, atol=2 ** -9)
    # Storage did not widen: the edited file keeps both tensors at 2 bytes per element.
    assert end - begin == 32


def test_a_delta_supplied_as_a_npy_path_is_memory_mapped_not_read_whole(tmp_path):
    """The memory bound depends on this: a path delta is paged, never resident."""
    src, layout = fixture(tmp_path)
    delta = tmp_path / 'delta.npy'
    np.save(delta, np.full((8, 6), 0.5, np.float32))
    report = shardapply.apply(src, tmp_path / 'out',
                              {'model.layers.0.self_attn.o_proj.weight': {'path': delta, 'scale': 2.0}})
    row = report['edited']['model.layers.0.self_attn.o_proj.weight']
    assert row['scale'] == 2.0
    _header, base, raw = header_map(tmp_path / 'out' / 'model-00001-of-00003.safetensors')
    _src_header, src_base, src_raw = header_map(src / 'model-00001-of-00003.safetensors')
    begin, end = _header['model.layers.0.self_attn.o_proj.weight']['data_offsets']
    got = np.frombuffer(raw[base + begin:base + end], np.float32)
    want = np.frombuffer(src_raw[src_base + begin:src_base + end], np.float32) + 1.0
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
    # And the plan held no array for it, only the path.
    plan = shardapply.plan_edits(src, {'model.layers.0.self_attn.o_proj.weight': {'path': delta, 'scale': 2.0}})
    assert plan['deltas'] == {} and plan['edits']['model.layers.0.self_attn.o_proj.weight']['delta_path']


def test_a_non_float32_delta_path_is_refused(tmp_path):
    src, _layout = fixture(tmp_path)
    np.save(tmp_path / 'd.npy', np.zeros((8, 6), np.float16))
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out',
                         {'model.layers.0.self_attn.o_proj.weight': {'path': tmp_path / 'd.npy'}})
    assert caught.value.code == 'DELTA_INVALID' and 'float16' in str(caught.value)


def test_the_stated_rss_bound_does_not_depend_on_tensor_size():
    """The bound is one expression in ROW_BLOCK and COPY_CHUNK; a cap cannot move it."""
    assert shardapply.rss_bound() == 2 * shardapply.ROW_BLOCK + 3 * shardapply.COPY_CHUNK
    assert shardapply.rss_bound(1) == shardapply.rss_bound(1 << 30)


def test_single_file_checkpoint_needs_no_index(tmp_path):
    layout = {'model.safetensors': {'only.weight': np.arange(24, dtype=np.float32).reshape(4, 6)}}
    src = write_checkpoint(tmp_path / 'src', layout)
    report = shardapply.apply(src, tmp_path / 'out', {'only.weight': np.full(24, 2.0, np.float32)})
    assert report['shards'] == 1 and report['untouched_shards_identical'] == 0
    _header, _base, stored = header_map(tmp_path / 'out' / 'model.safetensors')
    values = np.frombuffer(stored[8 + int.from_bytes(stored[:8], 'little'):], dtype=np.float32)
    np.testing.assert_allclose(values, np.arange(24, dtype=np.float32) + 2.0)


# ------------------------------------------------------------------ resume

def test_simulated_kill_then_resume_reproduces_the_uninterrupted_bytes(tmp_path):
    src, layout = fixture(tmp_path)
    edits = {'model.layers.0.self_attn.o_proj.weight': np.full((8, 6), 0.5, np.float32),
             'model.layers.1.self_attn.o_proj.weight': np.full((8, 6), 0.75, np.float32),
             'model.embed_tokens.weight': np.full((12, 6), 0.125, np.float32)}

    # A reference run with no interruption, from an identical source tree.
    reference_src, _ = fixture(tmp_path / 'ref')
    shardapply.apply(reference_src, tmp_path / 'reference', edits)
    reference = {path.name: sha(path) for path in (tmp_path / 'reference').glob('*.safetensors')}

    calls = []

    def kill(index):
        calls.append(index)
        raise shardapply.SimulatedKill(f'kill after shard {index}')

    shardapply._HALT_HOOK = kill
    try:
        with pytest.raises(shardapply.SimulatedKill):
            shardapply.apply(src, tmp_path / 'out', edits)
    finally:
        shardapply._HALT_HOOK = None
    out = tmp_path / 'out'
    summary = shardapply.journal_summary(out)
    assert summary['committed_shards'] == ['model-00001-of-00003.safetensors']
    assert not summary['complete']
    # The killed shard's edit is already on disk and journalled, so resuming must not
    # redo it, and it must not be recopied over (which would undo the edit).
    halfway = sha(out / 'model-00001-of-00003.safetensors')
    assert halfway != sha(src / 'model-00001-of-00003.safetensors')

    resumed = shardapply.apply(src, tmp_path / 'out', edits)
    assert resumed['resumed'] is True
    assert resumed['shards_reused'] == ['model-00001-of-00003.safetensors']
    assert resumed['shards_written'] == ['model-00002-of-00003.safetensors',
                                         'model-00003-of-00003.safetensors']
    assert sha(out / 'model-00001-of-00003.safetensors') == halfway, 'resume rewrote a committed shard'
    assert {path.name: sha(path) for path in out.glob('*.safetensors')} == reference
    assert shardapply.journal_summary(out)['complete'] is True


def test_resume_refuses_a_journal_from_a_different_edit_set(tmp_path):
    src, _layout = fixture(tmp_path)
    edits = {'model.embed_tokens.weight': np.full((12, 6), 0.5, np.float32)}
    shardapply.apply(src, tmp_path / 'out', edits)
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out', {'model.embed_tokens.weight': np.full((12, 6), 0.75, np.float32)})
    assert caught.value.code == 'JOURNAL_INVALID'
    assert 'plan digest' in str(caught.value)


def test_no_resume_refuses_an_existing_journal(tmp_path):
    src, _layout = fixture(tmp_path)
    edits = {'model.embed_tokens.weight': np.full((12, 6), 0.5, np.float32)}
    shardapply.apply(src, tmp_path / 'out', edits)
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out', edits, resume=False)
    assert caught.value.code == 'JOURNAL_INVALID'


def test_a_changed_committed_shard_is_shard_changed_not_reapplied(tmp_path):
    src, _layout = fixture(tmp_path)
    edits = {'model.layers.0.self_attn.o_proj.weight': np.full((8, 6), 0.5, np.float32)}
    shardapply._HALT_HOOK = lambda index: (_ for _ in ()).throw(shardapply.SimulatedKill('kill'))
    try:
        with pytest.raises(shardapply.SimulatedKill):
            shardapply.apply(src, tmp_path / 'out', edits)
    finally:
        shardapply._HALT_HOOK = None
    # Someone appended a byte to the committed shard: its digest no longer matches.
    with (tmp_path / 'out' / 'model-00001-of-00003.safetensors').open('ab') as stream:
        stream.write(b'x')
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out', edits)
    assert caught.value.code == 'SHARD_CHANGED'


# ------------------------------------------------------------------ revert

def test_revert_is_byte_exact_from_a_sparse_backup(tmp_path):
    src, layout = fixture(tmp_path)
    edits = {'model.layers.0.self_attn.o_proj.weight': np.full((8, 6), 0.5, np.float32),
             'model.layers.1.self_attn.o_proj.weight': np.full((8, 6), 0.75, np.float32),
             'model.embed_tokens.weight': np.full((12, 6), 0.125, np.float32)}
    shardapply.apply(src, tmp_path / 'out', edits)
    journal = tmp_path / 'out' / shardapply.JOURNAL_DIR / shardapply.JOURNAL_NAME
    backups = sorted((journal.parent / shardapply.BACKUP_DIR).glob('*.bin'))
    assert len(backups) == 3
    # Sparse: each backup is one tensor's byte range, never a whole shard.
    assert sum(path.stat().st_size for path in backups) == sum(
        layout_shard(layout, tensor).nbytes for tensor in edits)

    report = shardapply.revert(tmp_path / 'out')
    assert report['byte_exact'] is True and report['shards'] == 3
    assert all(row['byte_exact'] for row in report['restored'])
    for shard in layout:
        assert (tmp_path / 'out' / shard).read_bytes() == (src / shard).read_bytes()

    # Idempotent: a second revert restores nothing new and still proves equality.
    again = shardapply.revert(tmp_path / 'out')
    assert again['byte_exact'] is True
    for shard in layout:
        assert (tmp_path / 'out' / shard).read_bytes() == (src / shard).read_bytes()


def test_revert_refuses_when_a_backup_is_corrupted(tmp_path):
    src, _layout = fixture(tmp_path)
    edits = {'model.layers.0.self_attn.o_proj.weight': np.full((8, 6), 0.5, np.float32)}
    shardapply.apply(src, tmp_path / 'out', edits)
    backup = next((tmp_path / 'out' / shardapply.JOURNAL_DIR / shardapply.BACKUP_DIR).glob('*.bin'))
    backup.write_bytes(b'tampered')
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.revert(tmp_path / 'out')
    assert caught.value.code == 'REVERT_REFUSED'
    assert 'no longer matches its recorded digest' in str(caught.value)


def test_revert_without_a_journal_refuses(tmp_path):
    (tmp_path / 'out').mkdir()
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.revert(tmp_path / 'out')
    assert caught.value.code == 'JOURNAL_INVALID'


def test_revert_refuses_when_the_restored_bytes_disagree_with_the_recorded_source_digest(tmp_path):
    """The per-shard sha256 comparison is the proof, so it has to be able to fail.

    Provoked at its own seam: the journal's recorded source digest is tampered with, so
    the restored shard is internally consistent with the backup yet no longer equal to
    what the journal claims the source was. A correct revert refuses instead of
    reporting byte_exact.
    """
    src, _layout = fixture(tmp_path)
    shardapply.apply(src, tmp_path / 'out',
                     {'model.layers.0.self_attn.o_proj.weight': np.full((8, 6), 0.5, np.float32)})
    journal = tmp_path / 'out' / shardapply.JOURNAL_DIR / shardapply.JOURNAL_NAME
    records = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
    shard = 'model-00001-of-00003.safetensors'
    records[0]['identity']['shards'][shard] = '0' * 64
    journal.write_text(''.join(json.dumps(row) + '\n' for row in records))
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.revert(tmp_path / 'out')
    assert caught.value.code == 'REVERT_REFUSED'
    assert 'reverted bytes hash' in str(caught.value) and shard in str(caught.value)


def test_a_non_finite_delta_is_refused_and_no_output_is_created(tmp_path):
    src, _layout = fixture(tmp_path)
    delta = np.zeros((8, 6), np.float32)
    delta[3, 2] = np.nan
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out', {'model.layers.0.self_attn.o_proj.weight': delta})
    assert caught.value.code == 'DELTA_INVALID'
    assert 'non-finite' in str(caught.value)
    assert not (tmp_path / 'out').exists()


def test_a_multi_block_tensor_edit_touches_every_block(tmp_path):
    """ROW_BLOCK splits a tensor; a tensor bigger than one block must be fully edited.

    Row capacity is ``ROW_BLOCK // row_bytes``, so a row of 4096 float32 (16 KiB) allows
    256 rows per block: 900 rows is four blocks, and the last rows are checked explicitly.
    """
    rows, cols = 900, 4096
    values = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols) / 100000.0
    src = tmp_path / 'src'
    src.mkdir()
    from safetensors.numpy import save_file
    save_file({'wide.weight': values}, src / 'model.safetensors')
    _rows, _cols, block = shardapply._row_geometry([rows, cols], 4)
    assert block < rows, f'fixture must span more than one block, got {block} of {rows} rows'
    delta = np.full((rows, cols), 0.5, np.float32)
    report = shardapply.apply(src, tmp_path / 'out', {'wide.weight': delta})
    assert report['tensors'] == 1
    header, base, raw = header_map(tmp_path / 'out' / 'model.safetensors')
    begin, end = header['wide.weight']['data_offsets']
    got = np.frombuffer(raw[base + begin:base + end], np.float32).reshape(rows, cols)
    np.testing.assert_allclose(got, values + 0.5, rtol=0, atol=1e-5)
    assert got[-1, -1] == pytest.approx(values[-1, -1] + 0.5, abs=1e-5)
    assert got[block, 0] == pytest.approx(values[block, 0] + 0.5, abs=1e-5)


def test_every_block_writes_its_own_bytes_so_a_dropped_block_is_visible(tmp_path):
    """Vary the delta per row: a block loop that skipped a block would leave it at source."""
    rows, cols = 700, 4096
    src = tmp_path / 'src'
    src.mkdir()
    from safetensors.numpy import save_file
    values = np.zeros((rows, cols), np.float32)
    values[:, 0] = 10.0   # nonzero so a skipped block is not mistakable for a zero block
    save_file({'w.weight': values}, src / 'model.safetensors')
    delta = np.arange(1, rows + 1, dtype=np.float32)[:, None].repeat(cols, axis=1)
    shardapply.apply(src, tmp_path / 'out', {'w.weight': delta})
    header, base, raw = header_map(tmp_path / 'out' / 'model.safetensors')
    begin, end = header['w.weight']['data_offsets']
    got = np.frombuffer(raw[base + begin:base + end], np.float32).reshape(rows, cols)
    np.testing.assert_allclose(got, values + delta, rtol=0, atol=1e-5)
    # Every row carries its own value: a skipped block would leave a run at the source value.
    expected_column = values[:, 0] + delta[:, 0]
    np.testing.assert_array_equal(got[:, 0], expected_column)
    assert np.unique(got[:, 0]).size == rows


# ------------------------------------------------------------------ refusals

def test_tensor_over_the_cap_is_refused_with_its_exact_id_and_size(tmp_path):
    src, layout = fixture(tmp_path)
    big = 'model.embed_tokens.weight'
    size = layout_shard(layout, big).nbytes
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out', {big: np.zeros(size // 4, np.float32)},
                         max_tensor_bytes=size - 4)
    assert caught.value.code == 'TENSOR_OVER_CAP'
    message = str(caught.value)
    assert big in message and str(size) in message and str(size - 4) in message
    assert not (tmp_path / 'out').exists(), 'a refused plan must not create out/'


def test_missing_tensor_names_the_same_suffix_names(tmp_path):
    src, _layout = fixture(tmp_path)
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out',
                         {'model.layers.9.self_attn.o_proj.weight': np.zeros(48, np.float32)})
    assert caught.value.code == 'TENSOR_NOT_FOUND'
    assert 'model.layers.0.self_attn.o_proj.weight' in str(caught.value)
    assert not (tmp_path / 'out').exists()


def test_packed_dtype_is_refused_against_the_codec_commands(tmp_path):
    layout = {'model.safetensors': {'packed': np.arange(8, dtype=np.uint8)}}
    src = write_checkpoint(tmp_path / 'src', layout)
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out', {'packed': np.ones(8, np.float32)})
    assert caught.value.code == 'TENSOR_DTYPE_UNSUPPORTED'
    assert 'U8' in str(caught.value) and 'nf4-edit' in str(caught.value)


def test_delta_with_the_wrong_length_is_refused(tmp_path):
    src, _layout = fixture(tmp_path)
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out', {'model.embed_tokens.weight': np.zeros(7, np.float32)})
    assert caught.value.code == 'DELTA_INVALID'


def test_out_equal_to_source_is_refused(tmp_path):
    src, _layout = fixture(tmp_path)
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, src, {'model.embed_tokens.weight': np.zeros(72, np.float32)})
    assert caught.value.code == 'SOURCE_IS_OUTPUT'


def test_shards_without_an_index_are_refused_not_guessed(tmp_path):
    src, layout = fixture(tmp_path)
    (src / 'model.safetensors.index.json').unlink()
    with pytest.raises(errors.SafetensorsApplyRefused) as caught:
        shardapply.apply(src, tmp_path / 'out', {'model.embed_tokens.weight': np.zeros(72, np.float32)})
    assert caught.value.code == 'INDEX_INVALID'
    assert 'no *.safetensors.index.json' in str(caught.value)


def test_a_zero_delta_that_changes_no_byte_is_reported(tmp_path):
    src, _layout = fixture(tmp_path)
    report = shardapply.apply(src, tmp_path / 'out', {'model.embed_tokens.weight': np.zeros(72, np.float32)})
    assert report['tensors_byte_unchanged'] == ['model.embed_tokens.weight']
    assert report['shards_written'] == ['model-00003-of-00003.safetensors']


# ------------------------------------------------------------------ the 4-bit guard

def test_load_4bit_refuses_with_a_typed_extra_error_when_bitsandbytes_is_missing(monkeypatch):
    """Proved by hiding the spec, so it holds on a box that *does* have bitsandbytes."""
    real = quantload._spec
    monkeypatch.setattr(quantload, '_spec',
                        lambda name: None if name == 'bitsandbytes' else real(name))
    report = quantload.probe()
    assert report['available'] is False
    assert report['missing'] == ['bitsandbytes']
    assert report['extra'] == 'fit' and 'jdewitt[fit]' in report['install']
    assert 'bitsandbytes' in report['reason']
    with pytest.raises(errors.Load4BitRefused) as caught:
        quantload.kwargs(load_4bit=True)
    assert caught.value.code == 'LOAD_4BIT_EXTRA_MISSING'
    assert errors.error_code(caught.value) == 'LOAD_4BIT_EXTRA_MISSING'
    assert 'jdewitt[fit]' in str(caught.value)


def test_load_4bit_refusal_names_the_extra_when_transformers_is_missing(monkeypatch):
    real = quantload._spec
    monkeypatch.setattr(quantload, '_spec',
                        lambda name: None if name == 'transformers' else real(name))
    report = quantload.probe()
    assert report['available'] is False and report['missing'] == ['transformers']
    with pytest.raises(errors.Load4BitRefused) as caught:
        quantload.quantization_config()
    assert caught.value.code == 'LOAD_4BIT_EXTRA_MISSING'


def test_load_4bit_unusable_when_bitsandbytes_has_no_quantizer(monkeypatch):
    class Stub:
        __version__ = '0.0-broken'

        class nn:  # noqa: N801 - the shape bitsandbytes exposes
            pass

        class functional:  # noqa: N801
            pass

    real_spec, real_import = quantload._spec, quantload._import
    monkeypatch.setattr(quantload, '_spec', lambda name: object() if name in {'bitsandbytes',
                                                                              'transformers'} else real_spec(name))
    monkeypatch.setattr(quantload, '_import', lambda name: Stub() if name == 'bitsandbytes'
                        else real_import(name))
    report = quantload.probe()
    assert report['available'] is False and report['missing'] == []
    assert 'Linear4bit' in report['reason']
    monkeypatch.setattr(quantload, '_import', lambda name: (_ for _ in ()).throw(ImportError('libfoo.so'))
                        if name == 'bitsandbytes' else real_import(name))
    assert 'failed to import' in quantload.probe()['reason']
    with pytest.raises(errors.Load4BitRefused) as caught:
        quantload.kwargs(load_4bit=True)
    assert caught.value.code == 'LOAD_4BIT_UNUSABLE'


def test_load_4bit_and_apply_axis_are_refused_together():
    with pytest.raises(errors.Load4BitRefused) as caught:
        quantload.kwargs(load_4bit=True, apply_axis='axis.pt')
    assert caught.value.code == 'LOAD_4BIT_INCOMPATIBLE'
    assert 'packed NF4' in str(caught.value)


def test_full_precision_path_adds_no_kwargs():
    assert quantload.kwargs(load_4bit=False) == {}
    assert quantload.kwargs(load_4bit=False, apply_axis='axis.pt') == {}


def test_the_guard_message_names_the_whole_extra():
    """The refusal text is the artifact an operator reads, so its wording is pinned."""
    report = {'available': False, 'bitsandbytes': None, 'transformers': None,
              'missing': ['bitsandbytes', 'transformers'], 'extra': 'fit', 'install': 'pip install "jdewitt[fit]"',
              'reason': 'not installed: bitsandbytes, transformers (the \'fit\' extra: pip install "jdewitt[fit]")'}
    refusal = quantload.refusal_for(report)
    assert refusal is not None and refusal.code == 'LOAD_4BIT_EXTRA_MISSING'
    assert 'jdewitt[fit]' in str(refusal) and 'bitsandbytes, transformers' in str(refusal)
    assert quantload.refusal_for({**report, 'available': True}) is None


def test_quantload_and_shardapply_import_without_torch():
    """Neither new module may pull in the model runtime on its own.

    ``jdewitt.capture`` imports torch at module level by design (it is the token step),
    so it is deliberately not in this probe; the point here is that the 4-bit guard and
    the shard apply are importable on a box with no torch at all.
    """
    code = ("import sys, importlib.abc\n"
            "class Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, *a):\n"
            "        if name and name.split('.')[0] in {'torch','transformers','bitsandbytes'}:\n"
            "            raise AssertionError('model runtime imported: ' + name)\n"
            "sys.meta_path.insert(0, Block())\n"
            "import jdewitt.quantload, jdewitt.shardapply\n"
            "print('ok')\n")
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'ok' in result.stdout


def test_quantload_probe_is_json_safe_and_never_raises():
    report = quantload.probe()
    json.dumps(report)  # must serialise
    assert set(report) >= {'available', 'bitsandbytes', 'transformers', 'missing', 'reason', 'extra', 'install'}


@pytest.mark.skipif(quantload.probe()['available'] is False,
                    reason='the "fit" extra (bitsandbytes/transformers) is not installed')
def test_quantload_builds_a_real_nf4_config():
    config, report = quantload.quantization_config('bfloat16', 'nf4', True)
    assert report['available'] is True
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == 'nf4'
    assert config.bnb_4bit_use_double_quant is True
    import torch
    assert config.bnb_4bit_compute_dtype is torch.bfloat16
    described = quantload.describe('bfloat16', 'nf4', True)
    assert described['storage'].startswith('uint8 packed NF4') and described['enabled'] is True
    json.dumps(described)


@pytest.mark.skipif(quantload.probe()['available'] is False,
                    reason='the "fit" extra (bitsandbytes/transformers) is not installed')
def test_a_real_linear4bit_quantizes_to_uint8_packed_nf4():
    """The 4-bit *storage* claim, measured on a real bitsandbytes module (CPU is fine).

    A freshly constructed ``Linear4bit`` still holds its float32 parameter; the packed
    uint8 storage appears only once the module is quantized (``.to('cpu')`` runs the
    CPU quantization path here). So the assertion is on the post-quantization dtype and
    on the NF4 packing ratio, not on the constructor's return.
    """
    import torch
    import bitsandbytes as bnb
    linear = bnb.nn.Linear4bit(64, 32, bias=False, compute_dtype=torch.bfloat16, quant_type='nf4').to('cpu')
    assert linear.weight.dtype == torch.uint8, 'a 4-bit weight must be packed uint8, not float'
    state = linear.weight.quant_state
    assert state is not None and state.blocksize == 64
    # Two NF4 codes per byte: 32*64/2 codes plus absmax, far under the float32 element count.
    assert linear.weight.numel() <= (32 * 64) // 2
    out = linear(torch.randn(2, 64, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()


# ------------------------------------------------------------------ the CLI surface

def test_cli_apply_resume_revert_end_to_end(tmp_path):
    src, layout = fixture(tmp_path)
    delta = tmp_path / 'delta.npy'
    np.save(delta, np.full((12, 6), 0.5, np.float32))
    edits = tmp_path / 'edits.json'
    edits.write_text(json.dumps({'edits': {'model.embed_tokens.weight': 'delta.npy'}}))
    out = tmp_path / 'out'

    def invoke(*argv):
        return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, argv)],
                              cwd=ROOT, capture_output=True, text=True)

    applied = invoke('safetensors-apply', '--source', src, '--edits', edits, '--out', out)
    assert applied.returncode == 0, applied.stderr
    report = json.loads(applied.stdout)
    assert report['action'] == 'apply' and report['rss_bound_bytes'] == shardapply.rss_bound(report['max_tensor_bytes'])

    status = invoke('safetensors-apply', '--out', out, '--status')
    assert status.returncode == 0, status.stderr
    assert json.loads(status.stdout)['complete'] is True

    reverted = invoke('safetensors-apply', '--out', out, '--revert')
    assert reverted.returncode == 0, reverted.stderr
    assert json.loads(reverted.stdout)['byte_exact'] is True
    for shard in layout:
        assert (out / shard).read_bytes() == (src / shard).read_bytes()


def test_cli_over_cap_refusal_is_the_typed_envelope(tmp_path):
    src, layout = fixture(tmp_path)
    big = 'model.embed_tokens.weight'
    size = layout_shard(layout, big).nbytes
    np.save(tmp_path / 'd.npy', np.zeros(size // 4, np.float32))
    (tmp_path / 'edits.json').write_text(json.dumps({'edits': {big: 'd.npy'}}))
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'safetensors-apply', '--source', str(src),
                             '--edits', str(tmp_path / 'edits.json'), '--out', str(tmp_path / 'out'),
                             '--max-tensor-bytes', str(size - 4)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1
    envelope = json.loads(result.stderr)['error']
    assert envelope['code'] == 'TENSOR_OVER_CAP'
    assert envelope['type'] == 'SafetensorsApplyRefused'
    assert envelope['command'] == 'safetensors-apply'
    assert not (tmp_path / 'out').exists()


def test_cli_help_is_model_free():
    """`--help` for both new surfaces must not wake torch.

    ``capture --help`` already had torch-free help before the flags this change adds,
    and the parser owns the flag table, so this pins that adding flags did not break it.
    """
    blocker = ("import sys, importlib.abc\n"
               "class Block(importlib.abc.MetaPathFinder):\n"
               "    def find_spec(self, name, *a):\n"
               "        if name.split('.')[0] in {'torch','transformers','bitsandbytes'}:\n"
               "            raise AssertionError('model runtime imported: ' + name)\n"
               "sys.meta_path.insert(0, Block())\n"
               "from jdewitt.cli import main\nmain()\n")
    for argv in (('safetensors-apply', '--help'), ('capture', '--help'), ('reprobe', '--help')):
        result = subprocess.run([sys.executable, '-c', blocker, *argv], cwd=ROOT,
                                capture_output=True, text=True)
        assert result.returncode == 0, (argv, result.stderr)
        assert result.stdout.strip()


def test_every_new_refusal_code_has_an_explainer_row():
    for code in ('LOAD_4BIT_EXTRA_MISSING', 'LOAD_4BIT_UNUSABLE', 'LOAD_4BIT_INCOMPATIBLE',
                 'INDEX_INVALID', 'TENSOR_NOT_FOUND', 'TENSOR_OVER_CAP', 'TENSOR_DTYPE_UNSUPPORTED',
                 'DELTA_INVALID', 'SOURCE_IS_OUTPUT', 'SHARD_CHANGED', 'JOURNAL_INVALID',
                 'REVERT_REFUSED', 'OUTPUT_EXISTS'):
        row = errors.explain_error(code)
        assert row['meaning'] and row['agent_action']
