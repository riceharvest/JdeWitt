# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for ``ggufio.preview_edit``'s sample: is the codec-floor reading faithful?

The defect these lock down: ``preview_edit`` defaulted to 2 windows of 32 blocks --
the FIRST and LAST 32 blocks of a tile that can have 778,240 of them -- and computed
cos(realized, intended) inside that sample. A rank-1 removal's delta norm varies ~40x
across a tensor's rows, so the reading was whatever the two ends happened to hold. On
``blk.9.ffn_down`` at scale 0.9 it read 0.8384 where the whole tensor stores 0.9655;
``edit`` refused the arm's own edit with ``CODEC_FLOOR``.

Every assertion here is against a real GGUF written in the test, so it runs on any
machine with numpy+gguf: no model, no GPU, no download. The three properties that
matter, in the order they are tested:

1. ``sample_cos`` on the whole tensor equals the full reading (the instrument is
   correct, so a disagreement with a sample is the sample's fault);
2. the default sample agrees with the full reading on an edit whose delta is
   deliberately concentrated in one band of rows (the exact shape that broke the old
   first+last rule), and it is *deterministic* -- two calls read the same blocks;
3. the old geometry still reproduces its old (wrong) number, so the test is measuring
   the real defect and not a rewrite of history.
"""
import numpy as np
import pytest

from jdewitt import ggufio

gguf = pytest.importorskip('gguf')


# ---------- tiny artifacts, written here ----------

def _write_gguf(path, tensors, *, arch='llama'):
    """Write a GGUF carrying ``{name: (float32 array, 'f32'|'q8_0')}``."""
    writer = gguf.GGUFWriter(str(path), arch)
    for name, (array, quant) in tensors.items():
        if quant == 'f32':
            writer.add_tensor(name, np.ascontiguousarray(array, dtype=np.float32))
        elif quant == 'q8_0':
            from jdewitt.quants import CODECS
            from jdewitt.gguf_types import canonical_type

            block_bytes, block_els, encode, _decode = CODECS[canonical_type('q8_0')]
            flat = np.ascontiguousarray(array, dtype=np.float32).reshape(-1)
            assert flat.size % block_els == 0
            raw = np.asarray(encode(flat), dtype=np.uint8).reshape(-1)
            # gguf-py wants the PACKED (rows, bytes_per_row) shape, and the row length
            # must be a whole number of codec blocks.
            rows = int(array.shape[0])
            assert raw.size % rows == 0
            packed = raw.reshape(rows, raw.size // rows)
            writer.add_tensor(name, packed, raw_shape=(rows, raw.size // rows),
                              raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:  # pragma: no cover - the tests only use the two above
            raise AssertionError(quant)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _banded_artifact(tmp_path, *, rows=1024, width=256, band=None):
    """A q8_0 weight whose rank-1 delta lives in ONE BAND of middle rows.

    ``band`` defaults to rows 448..575 -- the middle 12.5 % of a 1024-row tile. That
    is the shape that broke the old rule: its two windows sat at the first and last
    32 blocks of the tile, and the delta was somewhere in between, so the reading
    described the ends and not the tensor. The same thing happened on the real
    artifact, where the delta norm varied ~40x across rows and ``windows=2`` read
    whatever the two ends happened to hold.
    """
    rng = np.random.default_rng(7)
    base = rng.normal(0, 1, (rows, width)).astype(np.float32)
    axis = rng.normal(0, 1, width).astype(np.float32)
    axis /= np.linalg.norm(axis)
    if band is None:                       # the middle 12.5 % of the tile
        first, last = max(0, rows // 2 - rows // 16), max(1, rows // 2 + rows // 16)
    else:
        first, last = band
    delta = np.zeros_like(base)
    for row in range(first, min(last, rows)):
        delta[row] = 0.5 * axis
    path = tmp_path / 'banded.gguf'
    _write_gguf(path, {'blk.0.ffn_down.weight': (base, 'q8_0')})
    return path, delta


def _dequantized(path, name):
    """The tensor exactly as the FILE stores it -- the base any reading must use."""
    reader = gguf.GGUFReader(str(path))
    tensor = next(item for item in reader.tensors if item.name == name)
    with open(path, 'rb') as handle:
        handle.seek(int(tensor.data_offset))
        raw = np.frombuffer(handle.read(int(tensor.n_bytes)), dtype=np.uint8)
    values = ggufio.decode_values(raw, tensor.tensor_type.name)
    return values.astype(np.float32), tuple(
        int(x) for x in np.asarray(tensor.shape).ravel())[::-1]


# ---------- 1. the instrument over the whole tensor ----------

def test_whole_tensor_sample_matches_an_independent_reencode(tmp_path):
    """``windows=1, blocks=<all>`` must equal the cos computed outside ``preview_edit``.

    This is the reference the sampled readings are judged against, so it is checked
    against a re-encode this test performs itself rather than against another call
    into the same function. The base is the tensor as the FILE stores it (a q8_0
    round trip), because that -- not the float32 fixture -- is what the writer adds
    the delta to.
    """
    path, delta = _banded_artifact(tmp_path)
    name = 'blk.0.ffn_down.weight'
    base, shape = _dequantized(path, name)
    base = base.reshape(shape)
    report = ggufio.preview_edit(path, {name: delta}, names=[name], scale=1.0,
                                 windows=1, blocks=1 << 30)
    row = report['tensors'][0]
    assert row['sampled_blocks'] == base.size // 32
    assert row['sampled_fraction'] == pytest.approx(1.0)

    from jdewitt.gguf_types import canonical_type
    from jdewitt.quants import CODECS

    _bb, _els, encode, decode = CODECS[canonical_type('q8_0')]
    wanted = (base + delta).reshape(-1)
    realized = decode(encode(wanted.copy()), wanted.size).reshape(base.shape) - base
    expected = float((realized * delta).sum()
                     / (np.linalg.norm(realized) * np.linalg.norm(delta)))
    assert row['cos'] == pytest.approx(round(expected, 4), abs=2e-4)


# ---------- 2. the shipped default is faithful, and reproducible ----------

def test_default_sample_is_faithful_on_a_banded_edit(tmp_path):
    """The default sample must find an edit that lives in a middle band of rows.

    Under the old first+last geometry this edit reads far from the truth, because
    neither window lands on the band. The assertion is the honest one: the default's
    reading is within 0.02 cos of the whole-tensor reading.
    """
    path, delta = _banded_artifact(tmp_path)
    name = 'blk.0.ffn_down.weight'
    full = ggufio.preview_edit(path, {name: delta}, names=[name], scale=1.0,
                               windows=1, blocks=1 << 30)['tensors'][0]
    default = ggufio.preview_edit(path, {name: delta}, names=[name], scale=1.0)['tensors'][0]

    assert default['sample']['rule'] == 'stratified-golden'
    assert default['sampled_blocks'] <= full['sampled_blocks']
    assert abs(default['cos'] - full['cos']) <= 0.02, (default['cos'], full['cos'])
    # and it sampled a real spread, not one window
    assert default['windows'] > 64


def test_default_sample_is_bitwise_reproducible(tmp_path):
    """Two calls must read the same blocks and return the same numbers.

    A seeded random draw would be reproducible on one numpy version and not
    necessarily on another; the golden-stratum rule has no RNG at all.
    """
    path, delta = _banded_artifact(tmp_path)
    name = 'blk.0.ffn_down.weight'
    first = ggufio.preview_edit(path, {name: delta}, names=[name])
    second = ggufio.preview_edit(path, {name: delta}, names=[name])
    assert [row['cos'] for row in first['tensors']] == [row['cos'] for row in second['tensors']]
    assert ([row['sampled_blocks'] for row in first['tensors']]
            == [row['sampled_blocks'] for row in second['tensors']])
    # the same blocks, not just the same count
    assert ggufio._stratified_block_run(4096, 512).tolist() == \
        ggufio._stratified_block_run(4096, 512).tolist()
    assert len(set(ggufio._stratified_block_run(4096, 512).tolist())) == 512


# ---------- 3. the old geometry still reproduces the old failure ----------

def test_the_old_geometry_still_reads_the_band_and_misses_the_tensor(tmp_path):
    """``windows=2, blocks=32`` must still reproduce its own (wrong) number.

    Pinning the old behaviour is what keeps this file a regression test rather than a
    rewrite: if a later change made the explicit geometry secretly use the new rule,
    this assertion would fail and say so.
    """
    path, delta = _banded_artifact(tmp_path)
    name = 'blk.0.ffn_down.weight'
    legacy = ggufio.preview_edit(path, {name: delta}, names=[name], scale=1.0,
                                 windows=2, blocks=32)['tensors'][0]
    full = ggufio.preview_edit(path, {name: delta}, names=[name], scale=1.0,
                               windows=1, blocks=1 << 30)['tensors'][0]
    assert legacy['sample']['rule'] == 'explicit'
    assert legacy['sampled_blocks'] == 64
    # the delta lives in the middle band and nowhere else, so neither end window can
    # see it: the old sample reads a cos of ~0 against the intended edit
    assert legacy['cos'] < full['cos'] - 0.5, (legacy['cos'], full['cos'])


# ---------- 4. the size rule, and the reported geometry ----------

def test_sample_budget_scales_with_the_tensor_and_is_bounded():
    """``clamp(blocks // 64, 1024, 8192)``, never more than the tensor has."""
    assert ggufio._preview_block_budget(64) == 64            # smaller than the floor: all of it
    assert ggufio._preview_block_budget(512) == 512
    assert ggufio._preview_block_budget(1024) == 1024
    assert ggufio._preview_block_budget(1100) == 1024         # the floor
    assert ggufio._preview_block_budget(65536) == 1024        # 65536 // 64 is still the floor
    assert ggufio._preview_block_budget(200000) == 3125       # blocks // 64
    assert ggufio._preview_block_budget(778240) == 8192       # the cap
    assert ggufio._preview_block_budget(10 ** 9) == 8192


def test_sample_is_reported_so_a_reading_cannot_be_mistaken_for_a_full_one(tmp_path):
    path, delta = _banded_artifact(tmp_path)
    name = 'blk.0.ffn_down.weight'
    report = ggufio.preview_edit(path, {name: delta}, names=[name])
    row = report['tensors'][0]
    assert row['sampled_blocks'] == row['windows'] * row['blocks_per_window']
    assert 0.0 < row['sampled_fraction'] <= 1.0
    assert row['sample']['total_blocks'] == row['sampled_blocks'] / row['sampled_fraction']
    assert report['sampled_fraction'] == pytest.approx(row['sampled_fraction'])
    assert 'stratified' in report['note'] and 'not the\n' not in report['note']


def test_a_tensor_smaller_than_the_budget_is_read_whole(tmp_path):
    """A tile with fewer blocks than the floor has no sampling error at all."""
    path, delta = _banded_artifact(tmp_path, rows=8, width=256)
    name = 'blk.0.ffn_down.weight'
    default = ggufio.preview_edit(path, {name: delta}, names=[name])['tensors'][0]
    full = ggufio.preview_edit(path, {name: delta}, names=[name], windows=1,
                               blocks=1 << 30)['tensors'][0]
    assert default['sampled_fraction'] == pytest.approx(1.0)
    assert default['cos'] == full['cos']


# ---------- 5. the contract other modules depend on ----------

def test_rows_and_target_type_keep_working(tmp_path):
    """``rows=`` and ``target_type=`` are load-bearing for vocab/edit/route callers."""
    rng = np.random.default_rng(11)
    base = rng.normal(0, 1, (256, 256)).astype(np.float32)
    delta = np.zeros_like(base)
    delta[40] = 0.25
    path = tmp_path / 'rows.gguf'
    _write_gguf(path, {'token_embd.weight': (base, 'f32')})

    report = ggufio.preview_edit(path, {'token_embd.weight': delta},
                                 rows={'token_embd.weight': [40]}, target_type='q8_0')
    row = report['tensors'][0]
    assert row['row_scoped'] is True
    assert row['rows_touched'] == 1
    assert row['cos'] > 0.95 and row['row_detail'][0]['row'] == 40

    # a row-scoped delta cannot be combined with a (axis, space) projection
    with pytest.raises(ValueError, match='rows='):
        ggufio.preview_edit(path, {'token_embd.weight': (np.ones(256), 'output')},
                            rows={'token_embd.weight': [40]})


def test_windows_and_blocks_must_be_given_together(tmp_path):
    """A half-specified geometry is refused, not guessed at."""
    path, delta = _banded_artifact(tmp_path)
    name = 'blk.0.ffn_down.weight'
    with pytest.raises(ValueError, match='windows='):
        ggufio.preview_edit(path, {name: delta}, names=[name], windows=4)
    with pytest.raises(ValueError, match='windows='):
        ggufio.preview_edit(path, {name: delta}, names=[name], blocks=64)


def test_stratified_run_covers_the_whole_grid_and_never_aliases():
    """The spread rule itself: one block per stratum, at a different phase in each.

    The fixed-phase case (every stratum at its centre) is included as the control: on
    the real artifact it read 0.9655 on one tensor and 0.0482 off on another because a
    single phase can coincide with the tensor's row pitch. A rule that collapses to
    one phase is what this assertion exists to catch.
    """
    index = ggufio._stratified_block_run(1000, 100)
    assert index.size == 100
    assert index[0] < 10 and index[-1] >= 990        # spans the whole tensor
    assert np.all(np.diff(index) > 0)                # sorted, no duplicates
    # ten strata each hold exactly one sample
    strata = (index * 10 // 1000)
    assert len(set(strata.tolist())) == 10
    # and the positions WITHIN the strata are not all the same fraction: that is the
    # property that stops the sample from aliasing with the row pitch
    within = (index * 10 % 1000) / 100.0
    assert len(set(np.round(within, 3).tolist())) > 8, within
    assert float(within.max() - within.min()) > 0.5, within
    # a request for more blocks than exist returns every block, once
    everything = ggufio._stratified_block_run(50, 5000)
    assert everything.tolist() == list(range(50))
