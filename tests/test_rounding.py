# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for ``--round-error-diffuse``: error-diffusion rounding on the codec's own grid.

No model, no GPU, no download: every artifact is a small GGUF written here. The properties
that matter, in the order they are tested:

1. the layout tables are exactly the codecs' (affine decode and pack/unpack identities), so
   every later claim about "same block structure" rests on a checked table;
2. the default is untouched: ``rounding=None`` and an inactive policy write the bytes the
   writers always wrote, and no ``rounding`` key leaks into default reports;
3. the encode keeps the codec's block structure: same byte count, the original scale/min
   bytes where a block fits its original grid, the refit bytes elsewhere;
4. the dead-zone case where diffusion has to win (a sub-step delta that nearest rounding
   returns to zero) and the honest large-delta case where it has to lose on L2 energy;
5. the guard refuses, rolls back, and leaves the artifact byte-identical;
6. revert is byte-exact after a diffused in-place patch;
7. preview and compare carry the measurement.
"""
import argparse
import hashlib
import shutil

import numpy as np
import pytest

from jdewitt import ggufio, rounding
from jdewitt.errors import EditRefused
from jdewitt.quants import CODECS

gguf = pytest.importorskip('gguf')

# NOTE ON `allow_inversion=True` BELOW: these tests measure the CODEC (error-diffusion
# rounding, block structure, byte-exact revert) and need a delta big enough to move the
# codec's own grid, which they used to get with `scale=2..6`. At that coefficient the
# along-axis factor is NEGATIVE (scale 6 -> -5): the edit inverts the direction instead of
# removing it. That is now refused by default -- see docs/ABLATION-SCALE.md and
# jdewitt.ggufio.guard_scale -- so every call here opts in with `allow_inversion=True`,
# which changes NOT the arithmetic (the bytes these tests assert are identical) but the
# fact that the inversion is declared rather than accidental. A test that wants to prove
# the refusal exists is tests/test_scale_band.py.
ALLOW = dict(allow_inversion=True)

SUPPORTED = ['Q8_0', 'Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q4_K', 'Q5_K', 'Q6_K']
DIFFUSE = rounding.RoundingPolicy(rounding.DIFFUSE)


def _sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def _write(path, tensors, codec='Q4_K'):
    """A GGUF whose tensors are ``{name: float32 matrix}`` encoded as ``codec``."""
    block_bytes, block_els, encode, _decode = CODECS[codec]
    writer = gguf.GGUFWriter(str(path), 'llama')
    for name, matrix in tensors.items():
        rows = int(matrix.shape[0])
        raw = np.asarray(encode(np.ascontiguousarray(matrix, dtype=np.float32).reshape(-1)),
                         dtype=np.uint8).reshape(-1)
        per_row = raw.size // rows
        writer.add_tensor(name, raw.reshape(rows, per_row), raw_shape=(rows, per_row),
                          raw_dtype=gguf.GGMLQuantizationType[codec])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _artifact(tmp_path, codec='Q4_K', rows=64, cols=512, seed=3, names=('blk.0.attn_output.weight',)):
    rng = np.random.default_rng(seed)
    tensors = {name: rng.normal(0, 0.05, (rows, cols)).astype(np.float32) for name in names}
    return _write(tmp_path / f'a-{codec}.gguf', tensors, codec), names


def _axis(width, seed=1):
    axis = np.random.default_rng(seed).normal(size=width).astype(np.float32)
    return axis / np.linalg.norm(axis)


# ---------- 1. layouts are the codecs' ----------

@pytest.mark.parametrize('codec', SUPPORTED)
def test_layout_reproduces_the_codecs_own_decode(codec):
    block_bytes, els, encode, decode = CODECS[codec]
    x = np.random.default_rng(9).normal(0, 1, els * 40).astype(np.float32)
    raw = np.asarray(encode(x), dtype=np.uint8)
    blocks = raw.reshape(-1, block_bytes)
    lay = rounding.layout(codec)
    q = lay.unpack(blocks)
    a, b = lay.grid(blocks)
    assert q.min() >= lay.qmin and q.max() <= lay.qmax
    assert np.array_equal(a * q + b, decode(raw, x.size).reshape(-1, els))
    assert np.array_equal(lay.pack(blocks, q), blocks)


@pytest.mark.parametrize('codec', SUPPORTED)
def test_pack_writes_only_code_bits(codec):
    block_bytes, els, encode, _decode = CODECS[codec]
    x = np.random.default_rng(2).normal(0, 1, els * 8).astype(np.float32)
    blocks = np.asarray(encode(x), dtype=np.uint8).reshape(-1, block_bytes)
    lay = rounding.layout(codec)
    q = np.random.default_rng(4).integers(lay.qmin, lay.qmax + 1, (blocks.shape[0], els)).astype(np.int32)
    packed = lay.pack(blocks, q)
    assert np.array_equal(lay.unpack(packed), q)
    a0, b0 = lay.grid(blocks)
    a1, b1 = lay.grid(packed)
    assert np.array_equal(a0, a1) and np.array_equal(b0, b1)   # scale/min bytes untouched


# ---------- 2. the default is untouched ----------

def test_default_policy_is_inactive_and_adds_no_flags():
    assert rounding.policy_from_args(argparse.Namespace()) is None
    assert not rounding.active(rounding.RoundingPolicy())
    assert rounding.RoundingPolicy().flags() == []
    assert rounding.RoundingPolicy().to_json() == {'mode': 'nearest'}


def test_max_dev_without_the_flag_is_refused():
    with pytest.raises(ValueError, match='round-error-diffuse'):
        rounding.policy_from_args(argparse.Namespace(round_error_diffuse=False, round_max_dev=0.7))
    with pytest.raises(ValueError):
        rounding.RoundingPolicy(rounding.DIFFUSE, 0.0)
    with pytest.raises(ValueError):
        rounding.RoundingPolicy('bogus')


def test_in_place_default_bytes_equal_an_inactive_policy_and_carry_no_rounding_key(tmp_path):
    path, names = _artifact(tmp_path)
    edits = {names[0]: (_axis(64), 'output')}
    a, b = tmp_path / 'a.gguf', tmp_path / 'b.gguf'
    shutil.copyfile(path, a)
    shutil.copyfile(path, b)
    first = ggufio.project_tensors_inplace(str(a), edits, scale=3.0, revert_path=str(a) + '.rv',
                                   **ALLOW)
    second = ggufio.project_tensors_inplace(str(b), edits, scale=3.0, revert_path=str(b) + '.rv', **ALLOW,
                                            rounding=rounding.RoundingPolicy())
    assert _sha(a) == _sha(b)
    assert all('rounding' not in row for row in first['tensors'] + second['tensors'])


def test_plain_statistics_inside_a_diffused_report_are_the_default_writers_numbers(tmp_path):
    """The 'plain' column is not a model of the default path: it IS the default path's cos."""
    path, names = _artifact(tmp_path)
    edits = {names[0]: (_axis(64), 'output')}
    plain, diffused = tmp_path / 'p.gguf', tmp_path / 'd.gguf'
    shutil.copyfile(path, plain)
    shutil.copyfile(path, diffused)
    p = ggufio.project_tensors_inplace(str(plain), edits, scale=6.0, revert_path=str(plain) + '.rv',
                                   **ALLOW)
    d = ggufio.project_tensors_inplace(str(diffused), edits, scale=6.0, **ALLOW,
                                       revert_path=str(diffused) + '.rv', rounding=DIFFUSE)
    row = d['tensors'][0]
    assert row['rounding']['plain']['cos'] == pytest.approx(p['tensors'][0]['delivered_cos'], abs=2e-5)
    assert row['rounding']['error_diffuse']['cos'] == pytest.approx(row['delivered_cos'], abs=2e-5)


# ---------- 3. block structure and offsets ----------

@pytest.mark.parametrize('codec', ['Q8_0', 'Q4_K', 'Q6_K', 'Q4_0'])
def test_encode_keeps_size_and_original_scale_bytes_where_the_grid_fits(codec):
    block_bytes, els, encode, decode = CODECS[codec]
    rng = np.random.default_rng(6)
    rows, cols = 32, els * 4
    w = rng.normal(0, 0.05, rows * cols).astype(np.float32)
    held = np.asarray(encode(w), dtype=np.uint8)
    base = decode(held, w.size)
    lay = rounding.layout(codec)
    step = float(np.abs(lay.grid(held.reshape(-1, block_bytes))[0]).mean())
    target = base + rng.normal(0, 0.1 * step, base.size).astype(np.float32)
    raw, report = rounding.encode_tensor(codec, target, line=cols, policy=DIFFUSE, base=base,
                                         base_raw=held, name='t')
    assert raw.size == held.size and raw.dtype == np.uint8
    old, new = held.reshape(-1, block_bytes), raw.reshape(-1, block_bytes)
    ga, gb = lay.grid(old)
    na, nb = lay.grid(new)
    kept = (ga == na).all(axis=1) & (gb == nb).all(axis=1)
    assert report['grid']['source'] == 'base-scales'
    assert int(kept.sum()) >= report['grid']['base_scale_blocks']      # held blocks keep their bytes
    assert report['grid']['base_scale_blocks'] > 0
    assert report['guard']['ok'] and report['guard']['max_dev_steps'] <= 1.0 + 1e-3


def test_without_base_bytes_every_block_is_refit_to_the_plain_scales():
    codec = 'Q4_K'
    block_bytes, els, encode, _decode = CODECS[codec]
    x = np.random.default_rng(1).normal(0, 0.05, els * 64).astype(np.float32)
    raw, report = rounding.encode_tensor(codec, x, line=els * 4, policy=DIFFUSE, name='t')
    plain = np.asarray(encode(x), dtype=np.uint8)
    lay = rounding.layout(codec)
    pa, pb = lay.grid(plain.reshape(-1, block_bytes))
    na, nb = lay.grid(raw.reshape(-1, block_bytes))
    assert np.array_equal(pa, na) and np.array_equal(pb, nb)
    assert report['grid']['source'] == 'refit'


def test_a_clean_row_with_no_edit_diffuses_to_exactly_the_plain_bytes():
    """No signal to diffuse: error feedback of zero error changes nothing."""
    codec = 'Q8_0'
    block_bytes, els, encode, decode = CODECS[codec]
    w = np.random.default_rng(8).normal(0, 0.05, els * 64).astype(np.float32)
    held = np.asarray(encode(w), dtype=np.uint8)
    base = decode(held, w.size)
    raw, report = rounding.encode_tensor(codec, base.copy(), line=els * 8, policy=DIFFUSE, base=base,
                                         base_raw=held, name='t')
    assert np.array_equal(raw, held)
    assert report['error_diffuse']['error_energy'] == 0.0


def test_unsupported_codecs_say_so_and_use_the_ordinary_encode():
    for codec in ('F16', 'Q2_K', 'Q3_K'):
        block_bytes, els, encode, _decode = CODECS[codec]
        x = np.random.default_rng(1).normal(0, 0.05, 256 * 4).astype(np.float32)
        raw, report = rounding.encode_tensor(codec, x, line=256, policy=DIFFUSE, name='t')
        assert report['applied'] is False and 'reason' in report
        assert np.array_equal(raw, np.asarray(encode(x), dtype=np.uint8))


# ---------- 4. when diffusion wins, and when it must not be sold as winning ----------

def _dead_zone_case(codec='Q8_0', fraction=0.25):
    block_bytes, els, encode, decode = CODECS[codec]
    rng = np.random.default_rng(12)
    rows, cols = 128, els * 16
    w = rng.normal(0, 0.05, rows * cols).astype(np.float32)
    held = np.asarray(encode(w), dtype=np.uint8)
    base = decode(held, w.size)
    step = np.abs(rounding.layout(codec).grid(held.reshape(-1, block_bytes))[0])
    # a smooth delta of `fraction` of a grid step everywhere: nearest rounding returns it to 0
    delta = (step * fraction).reshape(rows, cols // els, els).reshape(-1).astype(np.float32)
    return codec, cols, held, base, delta


def test_a_sub_step_delta_survives_diffusion_and_vanishes_under_nearest_rounding():
    codec, cols, held, base, delta = _dead_zone_case()
    raw, report = rounding.encode_tensor(codec, base + delta, line=cols, policy=DIFFUSE, base=base,
                                         base_raw=held, name='t')
    assert report['nearest_on_base_scales']['cos'] == 0.0           # dead zone: nothing stored
    assert report['error_diffuse']['cos'] > 0.3
    assert report['error_diffuse']['block_sum_rel_error'] < 0.35    # the low-frequency content kept
    assert report['nearest_on_base_scales']['block_sum_rel_error'] == pytest.approx(1.0, abs=0.02)
    assert report['guard']['ok']


def test_diffusion_never_beats_nearest_on_total_l2_error_energy():
    """Nearest minimises each element's error, so shaping it cannot lower the total."""
    codec, cols, held, base, delta = _dead_zone_case(fraction=0.9)
    _raw, report = rounding.encode_tensor(codec, base + delta, line=cols, policy=DIFFUSE, base=base,
                                          base_raw=held, name='t')
    assert report['error_diffuse']['error_energy'] >= report['nearest_on_base_scales']['error_energy']


def test_scan_is_serpentine_and_rows_are_independent():
    row = np.random.default_rng(5).uniform(0, 1, 64).astype(np.float32)
    x = np.tile(row, (4, 1))
    a = np.full_like(x, 0.2)
    b = np.zeros_like(x)
    plain_q = np.zeros(x.shape, dtype=np.int32)
    q = rounding._diffuse_codes(x, a, b, 0, 15, plain_q, 0)
    each = [rounding._diffuse_codes(x[r:r + 1], a[r:r + 1], b[r:r + 1], 0, 15, plain_q[r:r + 1], r)[0]
            for r in range(4)]
    assert np.array_equal(q, np.stack(each))                         # rows do not talk to each other
    assert np.array_equal(q[0], q[2]) and np.array_equal(q[1], q[3])
    assert not np.array_equal(q[0], q[1])                            # odd rows run the other way
    assert np.abs(a * q - x).max() <= 1.0 * 0.2 + 1e-6               # <= 1 step from the target


def test_a_zero_scale_block_keeps_the_plain_code_and_resets_the_carry():
    x = np.full((1, 8), 0.3, dtype=np.float32)
    a = np.array([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.float32)
    q = rounding._diffuse_codes(x, a, np.zeros_like(x), 0, 15, np.full((1, 8), 7, np.int32), 0)
    assert (q[0, :4] == 7).all()


# ---------- 5. the guard ----------

def test_guard_refuses_before_writing_and_rolls_the_patch_back(tmp_path):
    path, names = _artifact(tmp_path, names=('blk.0.attn_output.weight', 'blk.1.attn_output.weight'))
    work = tmp_path / 'w.gguf'
    shutil.copyfile(path, work)
    before = _sha(work)
    edits = {name: (_axis(64), 'output') for name in names}
    strict = rounding.RoundingPolicy(rounding.DIFFUSE, 0.55)
    with pytest.raises(EditRefused) as raised:
        ggufio.project_tensors_inplace(str(work), edits, scale=6.0, revert_path=str(work) + '.rv',
                                   **ALLOW,
                                       rounding=strict)
    assert raised.value.code == 'ROUND_DEVIATION'
    assert _sha(work) == before
    assert not (tmp_path / 'w.gguf.rv').exists()


def test_guard_needs_a_revert_path(tmp_path):
    path, names = _artifact(tmp_path)
    with pytest.raises(EditRefused) as raised:
        ggufio.project_tensors_inplace(str(path), {names[0]: (_axis(64), 'output')}, scale=2.0, **ALLOW,
                                       rounding=DIFFUSE)
    assert raised.value.code == 'INPUT_ERROR'


def test_copy_writer_refuses_before_creating_the_output(tmp_path):
    path, names = _artifact(tmp_path)
    out = tmp_path / 'out.gguf'
    with pytest.raises(EditRefused) as raised:
        ggufio.edit_tensors(str(path), str(out), projections={names[0]: (_axis(64), 'output')},
                            scale=6.0, **ALLOW, rounding=rounding.RoundingPolicy(rounding.DIFFUSE, 0.55))
    assert raised.value.code == 'ROUND_DEVIATION'
    assert not out.exists()


def test_the_default_limit_is_never_crossed_by_unclipped_elements(tmp_path):
    path, names = _artifact(tmp_path, codec='Q6_K', cols=512)
    work = tmp_path / 'w.gguf'
    shutil.copyfile(path, work)
    report = ggufio.project_tensors_inplace(str(work), {names[0]: (_axis(64), 'output')}, scale=4.0, **ALLOW,
                                            revert_path=str(work) + '.rv', rounding=DIFFUSE)
    guard = report['tensors'][0]['rounding']['guard']
    assert guard['ok'] and guard['max_dev_steps'] <= 1.0 + rounding.GUARD_TOLERANCE


# ---------- 6. revert ----------

@pytest.mark.parametrize('codec', ['Q4_K', 'Q6_K', 'Q8_0'])
def test_revert_is_byte_exact_after_a_diffused_patch(tmp_path, codec):
    path, names = _artifact(tmp_path, codec=codec, names=('blk.0.attn_output.weight',
                                                          'blk.1.attn_output.weight'))
    work = tmp_path / 'w.gguf'
    shutil.copyfile(path, work)
    original = _sha(work)
    edits = {name: (_axis(64), 'output') for name in names}
    report = ggufio.project_tensors_inplace(str(work), edits, scale=3.0, revert_path=str(work) + '.rv',
                                   **ALLOW,
                                            rounding=DIFFUSE)
    assert report['tensors_changed'] == 2 and report['all_other_bytes_verbatim']
    assert _sha(work) != original
    assert (tmp_path / 'w.gguf').stat().st_size == path.stat().st_size
    reverted = ggufio.revert_inplace(str(work), str(work) + '.rv')
    assert reverted['byte_exact'] is True and _sha(work) == original


# ---------- 7. preview and compare ----------

def test_preview_default_has_no_rounding_key_and_the_diffused_preview_has_both_columns(tmp_path):
    path, names = _artifact(tmp_path, cols=512, rows=128)
    edits = {names[0]: (_axis(128), 'output')}
    plain = ggufio.preview_edit(str(path), edits, scale=4.0, **ALLOW)
    assert 'rounding' not in plain['tensors'][0]
    diffused = ggufio.preview_edit(str(path), edits, scale=4.0, **ALLOW, rounding=DIFFUSE)
    row = diffused['tensors'][0]
    assert row['sample']['rule'] == 'stratified-golden-rows'
    assert row['rounding']['applied'] and row['rounding']['guard']['ok']
    assert set(row['rounding']) >= {'plain', 'error_diffuse', 'grid', 'guard'}
    assert row['cos'] == pytest.approx(row['rounding']['error_diffuse']['cos'], abs=1e-4)


def test_preview_to_an_unsupported_type_reports_not_applied(tmp_path):
    path, names = _artifact(tmp_path, cols=512, rows=128)
    row = ggufio.preview_edit(str(path), {names[0]: (_axis(128), 'output')}, scale=4.0, **ALLOW,
                              target_type='f16', rounding=DIFFUSE)['tensors'][0]
    assert row['rounding']['applied'] is False


def test_compare_names_which_rounding_shipped(tmp_path):
    from jdewitt.rewrite import rewrite_with_edits

    path, names = _artifact(tmp_path, codec='Q4_K', rows=64, cols=512)
    edits = {names[0]: (_axis(64), 'output')}
    shipped = {}
    for label, policy in (('plain', None), ('diffused', DIFFUSE)):
        out = tmp_path / f'{label}.gguf'
        write = rewrite_with_edits(str(path), str(out), edits, scale=4.0, edit_type='q8_0', **ALLOW,
                                   rounding=policy)
        shipped[label] = out
        assert ('rounding' in write) == (policy is not None)
        assert ('rounding' in write['edited'][0]) == (policy is not None)
    for label, expect in (('plain', 'nearest'), ('diffused', 'error-diffuse')):
        measured = ggufio.compare_edit(str(path), str(shipped[label]), edits, scale=4.0, **ALLOW,
                                       rounding=DIFFUSE)['tensors'][0]['rounding']
        assert measured['shipped_matches'] == expect
        assert measured['shipped']['cos'] == pytest.approx(
            measured['error_diffuse' if expect == 'error-diffuse' else 'plain']['cos'], abs=1e-5)
    no_rounding = ggufio.compare_edit(str(path), str(shipped['plain']), edits, scale=4.0, **ALLOW)
    assert 'rounding' not in no_rounding['tensors'][0]


def test_rewrite_to_f16_is_reported_not_applied_and_equals_the_default(tmp_path):
    from jdewitt.rewrite import rewrite_with_edits

    path, names = _artifact(tmp_path, rows=64, cols=512)
    edits = {names[0]: (_axis(64), 'output')}
    a, b = tmp_path / 'a.gguf', tmp_path / 'b.gguf'
    rewrite_with_edits(str(path), str(a), edits, scale=2.0, edit_type='f16', **ALLOW)
    report = rewrite_with_edits(str(path), str(b), edits, scale=2.0, edit_type='f16', **ALLOW,
                         rounding=DIFFUSE)
    assert report['rounding']['applied'] == 0 and report['rounding']['not_applied']
    assert a.read_bytes()[-4096:] == b.read_bytes()[-4096:]
    assert report['fingerprint']['rounding']['mode'] == 'error-diffuse'


def test_edit_plan_flags_reproduce_the_policy():
    policy = rounding.RoundingPolicy(rounding.DIFFUSE, 0.8)
    assert policy.flags() == ['--round-error-diffuse', '--round-max-dev', '0.8']
    parsed = rounding.policy_from_args(argparse.Namespace(round_error_diffuse=True, round_max_dev=0.8))
    assert parsed == policy


def test_cli_parsers_carry_the_flags():
    from jdewitt.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(['edit', '--gguf', 'x.gguf', '--round-error-diffuse', '--round-max-dev', '0.9'])
    assert args.round_error_diffuse is True and args.round_max_dev == 0.9
    assert parser.parse_args(['edit', '--gguf', 'x.gguf']).round_error_diffuse is False
    args = parser.parse_args(['edit-quantized', '--gguf', 'x', '--out', 'y', '--records', 'r',
                              '--round-error-diffuse'])
    assert args.round_error_diffuse is True


# ---------- 8. the `edit` verb end to end ----------

def _edit_args(tmp_path, *extra):
    torch = pytest.importorskip('torch')
    from jdewitt.cli import build_parser

    rng = np.random.default_rng(3)
    tensors = {}
    for layer in range(2):
        tensors[f'blk.{layer}.attn_output.weight'] = rng.normal(0, 0.05, (64, 256)).astype(np.float32)
        tensors[f'blk.{layer}.ffn_down.weight'] = rng.normal(0, 0.05, (64, 512)).astype(np.float32)
    artifact = _write(tmp_path / 'edit.gguf', tensors, 'Q4_K')
    axis_file = tmp_path / 'axes.pt'
    torch.save({'axes': torch.from_numpy(np.stack([_axis(64, 1), _axis(64, 2)]))}, axis_file)
    # --scale 6 puts the along-axis factor at -5: the edit inverts rather than removes, which
    # is refused by default now. These tests measure the ROUNDING policy, so they declare
    # the over-ablation instead of relying on it being silent (see the banner at the top).
    return build_parser().parse_args(['edit', '--gguf', str(artifact), '--axes', str(axis_file),
                                      '--scale', '6', '--allow-inverted-scale',
                                      '--min-cos', '0.0', *extra]), artifact


def test_edit_plan_and_apply_carry_the_policy_and_the_default_stays_silent(tmp_path):
    from jdewitt.edit import edit_command

    args, artifact = _edit_args(tmp_path)
    plain = edit_command(args)
    assert 'rounding' not in plain
    assert '--round-error-diffuse' not in plain['methods'][0]['command']
    assert all('rounding' not in row for row in plain['methods'][0]['preview']['readings'][0]['rows'])

    args, _ = _edit_args(tmp_path, '--round-error-diffuse')
    report = edit_command(args)
    method = report['methods'][0]
    assert report['rounding']['mode'] == 'error-diffuse'
    assert '--round-error-diffuse' in method['command']
    assert method['preview']['readings'][0]['rows'][0]['rounding']['applied']

    out = tmp_path / 'edited.gguf'
    args, _ = _edit_args(tmp_path, '--round-error-diffuse', '--edit-type', 'q8_0',
                         '--out', str(out), '--apply')
    applied = edit_command(args)['applied']
    assert out.exists() and applied['rounding']['applied'] == 4 and applied['rounding']['mode'] == 'error-diffuse'
    assert applied['edited'][0]['rounding']['guard']['ok']
    # the shipped bytes are the diffused encode, byte for byte
    shipped = ggufio.compare_edit(str(artifact), str(out), {
        name: (np.stack([_axis(64, 1), _axis(64, 2)])[int(name.split('.')[1])], 'output')
        for name in ('blk.0.attn_output.weight', 'blk.1.ffn_down.weight')}, scale=6.0, **ALLOW,
                     rounding=DIFFUSE)
    assert {row['rounding']['shipped_matches'] for row in shipped['tensors']} == {'error-diffuse'}


def test_edit_apply_guard_refusal_leaves_nothing_behind(tmp_path):
    from jdewitt.edit import edit_command

    out = tmp_path / 'edited.gguf'
    args, artifact = _edit_args(tmp_path, '--round-error-diffuse', '--round-max-dev', '0.55',
                                '--edit-type', 'q8_0', '--out', str(out), '--apply')
    before = _sha(artifact)
    with pytest.raises(EditRefused) as raised:
        edit_command(args)
    assert raised.value.code == 'ROUND_DEVIATION'
    assert not out.exists() and _sha(artifact) == before
    assert not list(tmp_path.glob('*.attempt-*'))


def test_edit_refuses_round_flags_on_methods_that_do_not_diffuse(tmp_path):
    from jdewitt.edit import edit_command

    args, artifact = _edit_args(tmp_path, '--round-error-diffuse', '--out', str(tmp_path / 'o.gguf'),
                                '--apply')
    args.axes = None                                   # nothing but the vocabulary fallback is left
    with pytest.raises((EditRefused, ValueError)):
        edit_command(args)


# ---------- 9. --keep-block-scale: original scale bytes, nearest rounding ----------

KEEP = rounding.RoundingPolicy(rounding.KEEP_SCALE)


def _held_case(codec, rows=32, blocks_per_row=4, seed=6, noise=0.2):
    block_bytes, els, encode, decode = CODECS[codec]
    rng = np.random.default_rng(seed)
    cols = els * blocks_per_row
    w = rng.normal(0, 0.05, rows * cols).astype(np.float32)
    held = np.asarray(encode(w), dtype=np.uint8)
    base = decode(held, w.size)
    step = float(np.abs(rounding.layout(codec).grid(held.reshape(-1, block_bytes))[0]).mean())
    target = base + rng.normal(0, noise * step, base.size).astype(np.float32)
    return codec, cols, held, base, target, step


def test_keep_policy_is_exclusive_and_reproduces_its_flag():
    assert KEEP.active and not KEEP.diffuses and KEEP.flags() == ['--keep-block-scale']
    assert KEEP.to_json(compact=True) == {'mode': 'keep-block-scale'}
    both = argparse.Namespace(round_error_diffuse=True, keep_block_scale=True)
    with pytest.raises(ValueError, match='alternatives'):
        rounding.policy_from_args(both)
    with pytest.raises(ValueError, match='nothing to bound|no diffusion'):
        rounding.policy_from_args(argparse.Namespace(keep_block_scale=True, round_max_dev=0.9))
    assert rounding.policy_from_args(argparse.Namespace(keep_block_scale=True)) == KEEP
    from jdewitt.cli import build_parser

    for command in (['edit', '--gguf', 'x'], ['edit-quantized', '--gguf', 'x', '--out', 'y', '--records', 'r']):
        with pytest.raises(SystemExit):
            build_parser().parse_args(command + ['--round-error-diffuse', '--keep-block-scale'])
        assert build_parser().parse_args(command + ['--keep-block-scale']).keep_block_scale is True
        assert build_parser().parse_args(command).keep_block_scale is False


@pytest.mark.parametrize('codec', SUPPORTED)
def test_kept_blocks_are_byte_identical_in_their_scale_bytes(codec):
    codec, cols, held, base, target, _step = _held_case(codec)
    block_bytes = CODECS[codec][0]
    lay = rounding.layout(codec)
    raw, report = rounding.encode_tensor(codec, target, line=cols, policy=KEEP, base=base,
                                         base_raw=held, name='t')
    assert raw.size == held.size
    old, new = held.reshape(-1, block_bytes), raw.reshape(-1, block_bytes)
    same = (lay.scale_bytes(old) == lay.scale_bytes(new)).all(axis=1)
    assert report['applied'] and report['grid']['source'] == 'base-scales'
    assert int(same.sum()) >= report['grid']['base_scale_blocks'] > 0
    from jdewitt.quants import CODECS as codecs

    plain = np.asarray(codecs[codec][2](target), dtype=np.uint8).reshape(-1, block_bytes)
    own = (lay.scale_bytes(plain) == lay.scale_bytes(new)).all(axis=1)
    assert bool((same | own).all())                        # every block is either kept or the codec's own refit
    assert 'error_diffuse' not in report and 'keep_block_scale' in report and 'plain' in report


@pytest.mark.parametrize('codec', ['Q8_0', 'Q4_K', 'Q6_K'])
def test_a_value_outside_the_kept_grid_refits_its_block_instead_of_clipping(codec):
    codec, cols, held, base, target, step = _held_case(codec, noise=0.05)
    block_bytes, els, encode, decode = CODECS[codec]
    lay = rounding.layout(codec)
    target = target.copy()
    victim = 3 * els + 5                                   # one element in block 3, row 0 or 1
    block = victim // els
    old_blocks = held.reshape(-1, block_bytes)
    a, b = lay.grid(old_blocks[block:block + 1])
    top = float((a * lay.qmax + b).max() if (a > 0).all() else (a * lay.qmin + b).max())
    top = float(np.abs(base[block * els:(block + 1) * els]).max())
    target[victim] = np.sign(base[victim] or 1.0) * (top * 3.0)      # far outside the code range
    raw, report = rounding.encode_tensor(codec, target, line=cols, policy=KEEP, base=base,
                                         base_raw=held, name='t')
    new_blocks = raw.reshape(-1, block_bytes)
    refit = not (lay.scale_bytes(old_blocks[block:block + 1]) == lay.scale_bytes(new_blocks[block:block + 1])).all()
    assert refit, 'the block with an out-of-range value must leave the kept grid'
    assert report['grid']['refit_blocks'] >= 1
    # not clipped: the stored value is within half of ITS grid step of the target, and equals the
    # codec's own ordinary encode of that block byte for byte
    stored = decode(raw, target.size)[victim]
    new_step = float(np.abs(lay.grid(new_blocks[block:block + 1])[0]).max())
    assert abs(stored - target[victim]) <= 0.5 * new_step * 1.01 + 1e-6
    plain = np.asarray(encode(target), dtype=np.uint8).reshape(-1, block_bytes)
    assert np.array_equal(new_blocks[block], plain[block])
    # the control the refit avoids: rounding on the kept grid would have clipped by many steps
    kept_grid_value = float(np.clip(np.rint((target[victim] - b[0, victim % els]) / a[0, victim % els]),
                                    lay.qmin, lay.qmax) * a[0, victim % els] + b[0, victim % els])
    assert abs(kept_grid_value - target[victim]) > 1.0 * float(np.abs(a).max())


def test_keep_without_the_original_bytes_says_so_and_ships_the_ordinary_encode():
    codec, cols, held, base, target, _ = _held_case('Q8_0')
    raw, report = rounding.encode_tensor(codec, target, line=cols, policy=KEEP, base=base, name='t')
    assert report['applied'] is False and 'original scale bytes' in report['reason']
    assert np.array_equal(raw, np.asarray(CODECS[codec][2](target), dtype=np.uint8))


def test_keep_cuts_the_default_paths_rerounding_noise_when_the_stored_scale_is_not_the_refit_scale():
    """The mechanism behind the measured 15x: the default re-fits every block's scale to the
    edited values, so a stored scale the quantizer would not have chosen (any real file written
    with another search or an imatrix) re-rounds the whole base, before the delta is even
    considered. Keeping the stored scale re-rounds nothing."""
    block_bytes, els, encode, decode = CODECS['Q8_0']
    lay = rounding.layout('Q8_0')
    rng = np.random.default_rng(21)
    rows, cols = 64, els * 8
    w = rng.normal(0, 0.05, rows * cols).astype(np.float32)
    blocks = np.asarray(encode(w), dtype=np.uint8).reshape(-1, block_bytes).copy()
    d_new = (blocks[:, 0:2].view(np.float16).astype(np.float32).reshape(-1) * 1.5).astype(np.float16)
    blocks[:, 0:2] = d_new.view(np.uint8).reshape(-1, 2)
    d32 = d_new.astype(np.float32)[:, None]
    codes = np.clip(np.rint(w.reshape(-1, els) / d32), -127, 127).astype(np.int32)
    held = lay.pack(blocks, codes).reshape(-1)
    base = decode(held, w.size)
    step = float(np.abs(lay.grid(held.reshape(-1, block_bytes))[0]).mean())
    u, v = rng.normal(size=rows), rng.normal(size=cols)
    delta = (0.05 * step * np.outer(u / np.linalg.norm(u), v / np.linalg.norm(v)) * np.sqrt(rows * cols)
             ).astype(np.float32).reshape(-1)
    _raw, report = rounding.encode_tensor('Q8_0', base + delta, line=cols, policy=KEEP, base=base,
                                          base_raw=held, name='t')
    assert report['grid']['base_scale_blocks'] == rows * cols // els      # every block fits and is kept
    assert report['keep_block_scale']['error_energy'] < 0.2 * report['plain']['error_energy']


def test_keep_in_place_default_bytes_revert_and_offsets(tmp_path):
    path, names = _artifact(tmp_path, names=('blk.0.attn_output.weight', 'blk.1.attn_output.weight'))
    edits = {name: (_axis(64), 'output') for name in names}
    plain, kept = tmp_path / 'p.gguf', tmp_path / 'k.gguf'
    shutil.copyfile(path, plain)
    shutil.copyfile(path, kept)
    original = _sha(path)
    ggufio.project_tensors_inplace(str(plain), edits, scale=0.5, revert_path=str(plain) + '.rv')
    report = ggufio.project_tensors_inplace(str(kept), edits, scale=0.5, revert_path=str(kept) + '.rv',
                                            rounding=KEEP)
    assert plain.stat().st_size == kept.stat().st_size == path.stat().st_size
    assert all(row['rounding']['applied'] and row['rounding']['mode'] == 'keep-block-scale'
               for row in report['tensors'])
    # scale bytes of every kept block are the source's, block for block
    lay = rounding.layout('Q4_K')
    reader_src, reader_new = gguf.GGUFReader(str(path)), gguf.GGUFReader(str(kept))
    for src, new in zip(reader_src.tensors, reader_new.tensors):
        a = np.frombuffer(np.asarray(src.data).tobytes(), dtype=np.uint8).reshape(-1, 144)
        b = np.frombuffer(np.asarray(new.data).tobytes(), dtype=np.uint8).reshape(-1, 144)
        row = next(r for r in report['tensors'] if r['tensor'] == src.name)
        same = (lay.scale_bytes(a) == lay.scale_bytes(b)).all(axis=1)
        assert int(same.sum()) >= row['rounding']['grid']['base_scale_blocks']
    for target in (plain, kept):
        assert ggufio.revert_inplace(str(target), str(target) + '.rv')['byte_exact'] is True
        assert _sha(target) == original


def test_keep_needs_no_revert_path_and_never_raises_the_diffusion_guard(tmp_path):
    path, names = _artifact(tmp_path)
    work = tmp_path / 'w.gguf'
    shutil.copyfile(path, work)
    report = ggufio.project_tensors_inplace(str(work), {names[0]: (_axis(64), 'output')}, scale=6.0, **ALLOW,
                                            rounding=KEEP)
    assert report['tensors'][0]['rounding']['guard']['applicable'] is False


def test_rewrite_to_another_type_reports_keep_not_applied_and_preserve_applies(tmp_path):
    from jdewitt.rewrite import rewrite_with_edits

    path, names = _artifact(tmp_path, rows=64, cols=512)
    edits = {names[0]: (_axis(64), 'output')}
    moved = rewrite_with_edits(str(path), str(tmp_path / 'm.gguf'), edits, scale=2.0,
                               edit_type='q8_0', **ALLOW,
                               rounding=KEEP)
    assert moved['rounding']['applied'] == 0 and moved['rounding']['not_applied']
    same_type = rewrite_with_edits(str(path), str(tmp_path / 's.gguf'), edits, scale=2.0, **ALLOW,
                                   edit_type='preserve', rounding=KEEP)
    assert same_type['rounding']['applied'] == 1
    measured = ggufio.compare_edit(str(path), str(tmp_path / 's.gguf'), edits, scale=2.0, **ALLOW,
                                   rounding=KEEP)['tensors'][0]['rounding']
    assert measured['shipped_matches'] == 'keep-block-scale'


def test_edit_verb_with_keep_block_scale_plans_and_applies_at_the_tensors_own_type(tmp_path):
    from jdewitt.edit import edit_command

    args, artifact = _edit_args(tmp_path, '--keep-block-scale', '--edit-type', 'preserve')
    plan = edit_command(args)
    assert plan['rounding']['mode'] == 'keep-block-scale'
    assert '--keep-block-scale' in plan['methods'][0]['command']
    assert plan['methods'][0]['preview']['readings'][0]['rows'][0]['rounding']['applied']
    out = tmp_path / 'k.gguf'
    args, _ = _edit_args(tmp_path, '--keep-block-scale', '--edit-type', 'preserve', '--out', str(out),
                         '--apply')
    applied = edit_command(args)['applied']
    assert out.exists() and applied['rounding']['applied'] == 4
    args, _ = _edit_args(tmp_path, '--keep-block-scale', '--edit-type', 'q8_0', '--out',
                         str(tmp_path / 'q.gguf'), '--apply')
    assert edit_command(args)['applied']['rounding']['applied'] == 0     # type change: nothing to keep
