"""Serve-side repack: vLLM FP8/FP4 and MLX, proved by numpy round-trip.

Two things are being proved here, and they are different claims:

  * the *codec* is right — every quantizer's declared `max_abs_error` equals the error
    an independent decoder computes from the bytes on disk, and each format's layout
    (nibble order, uint32 packing, scale dtype and shape) matches the stack it targets;
  * the *gate* is real — a tensor whose error crosses its bound or the caller's ceiling
    refuses the whole export and leaves no directory, and a written shard that reads
    back differently refuses.

Fixtures are synthetic f32 safetensors with a seeded RNG (bulk normal, a few large
outliers to force the per-tensor scale, a few exact zeros). They are placeholder
tensors, not a model: no torch, no device, no network, no model load.

The independent decoders are deliberately *not* the writer's: `jdewitt.fp4`'s
`dequantize_nvfp4` / `dequantize_mxfp4` / `decode_e4m3` (the codecs `fp4-edit` and
`fp8-edit` already use) and a from-scratch MLX affine unpack written against MLX's
documented layout.
"""
import json

import numpy as np
import pytest
from safetensors import TensorSpec, safe_open, serialize_file

from jdewitt.errors import RepackRefused, error_code
from jdewitt.fp4 import (decode_e4m3, dequantize_mxfp4, dequantize_nvfp4,
                         decode_e8m0)
from jdewitt import repack
from jdewitt.repack import (E2M1_GRID, E4M3_GRID, export_mlx, export_vllm,
                            half_cell, ignored_companions, quantize_fp8, quantize_mlx,
                            quantize_mxfp4, quantize_nvfp4, read_safetensors,
                            vllm_ignore_list)
from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS, enforce

HIDDEN, INTER, VOCAB = 64, 128, 17
GROUP = 64          # divides 32 (MXFP4), 16 (NVFP4) and 64 (MLX default)


# ----------------------------------------------------------------------- fixtures
def build(seed=11):
    """Synthetic weights: two layers, a 1-D norm, a 1-D bias, a 17-row embedding."""
    rng = np.random.default_rng(seed)

    def matrix(rows, cols, scale=0.5, outliers=3):
        values = rng.normal(0.0, scale, size=(rows, cols)).astype(np.float32)
        flat = values.reshape(-1)
        picks = rng.choice(flat.size, size=min(outliers, flat.size), replace=False)
        flat[picks] = rng.choice([-1.0, 1.0], size=picks.size) * rng.uniform(3.0, 9.0, picks.size)
        zeros = rng.choice(flat.size, size=min(4, flat.size), replace=False)
        flat[zeros] = 0.0
        return values

    tensors = {'model.embed_tokens.weight': matrix(VOCAB, HIDDEN, 0.35)}
    for layer in range(2):
        prefix = f'model.layers.{layer}'
        tensors[f'{prefix}.self_attn.q_proj.weight'] = matrix(HIDDEN, HIDDEN)
        tensors[f'{prefix}.self_attn.k_proj.weight'] = matrix(HIDDEN, HIDDEN, 0.4)
        tensors[f'{prefix}.self_attn.v_proj.weight'] = matrix(HIDDEN, HIDDEN, 0.4)
        tensors[f'{prefix}.self_attn.o_proj.weight'] = matrix(HIDDEN, HIDDEN, 0.3)
        tensors[f'{prefix}.mlp.gate_proj.weight'] = matrix(INTER, HIDDEN)
        tensors[f'{prefix}.mlp.up_proj.weight'] = matrix(INTER, HIDDEN)
        tensors[f'{prefix}.mlp.down_proj.weight'] = matrix(HIDDEN, INTER, 0.4)
        tensors[f'{prefix}.input_layernorm.weight'] = rng.normal(1.0, 0.05, HIDDEN).astype(np.float32)
        tensors[f'{prefix}.post_attention_layernorm.weight'] = rng.normal(1.0, 0.05, HIDDEN).astype(np.float32)
    tensors['model.norm.weight'] = rng.normal(1.0, 0.05, HIDDEN).astype(np.float32)
    tensors['lm_head.weight'] = matrix(VOCAB, HIDDEN, 0.35)
    tensors['model.layers.0.self_attn.q_proj.bias'] = rng.normal(0.0, 0.01, HIDDEN).astype(np.float32)
    return tensors


def write_source(directory, arrays, spec='float32'):
    directory.mkdir(parents=True, exist_ok=True)
    specs = {}
    for name, array in arrays.items():
        buffer = np.ascontiguousarray(array)
        specs[name] = TensorSpec(dtype=spec, shape=buffer.shape,
                                 data_ptr=buffer.ctypes.data, data_len=buffer.nbytes)
    serialize_file(specs, str(directory / 'model.safetensors'), metadata={'format': 'pt'})
    (directory / 'config.json').write_text(json.dumps({
        'model_type': 'synthetic-fixture', 'architectures': ['SyntheticForCausalLM'],
        'hidden_size': HIDDEN, 'num_hidden_layers': 2,
    }))
    return directory


@pytest.fixture(scope='module')
def source(tmp_path_factory):
    return write_source(tmp_path_factory.mktemp('src'), build())


def stored(directory, name):
    parsed = read_safetensors(directory / 'model.safetensors')
    info = parsed['header'][name]
    start, end = info['data_offsets']
    return parsed['data'][parsed['base'] + start:parsed['base'] + end], info['dtype'], tuple(info['shape'])


# ------------------------------------------------------------ the bound is honest
@pytest.mark.parametrize('grid', [E4M3_GRID, E2M1_GRID])
def test_half_cell_is_the_supremum_of_round_to_nearest(grid):
    """`half_cell` must dominate the real rounding error for every point in the grid.

    The claim it backs is "the reported bound is an upper bound on the arithmetic
    that ran". Sampling each cell's interior densely and asserting the nearest-grid
    error never exceeds the reported half-cell is what makes that a measured fact
    rather than a derivation nobody re-checked.
    """
    points = np.concatenate(([0.0], grid.astype(np.float64)))
    for lower, upper in zip(points[:-1], points[1:]):
        samples = np.linspace(lower, upper, 33)
        bound = half_cell(grid, samples)
        nearest = np.abs(samples - points[np.abs(samples[:, None] - points[None, :])
                                          .argmin(axis=1)])
        assert np.all(nearest <= bound + 1e-12), (lower, upper)


@pytest.mark.parametrize('quantize', [quantize_fp8, quantize_mxfp4, quantize_nvfp4])
def test_every_quantizer_reports_the_error_it_actually_made(quantize):
    """A quantizer's `max_abs_error` must equal the max |decoded - source|."""
    values = build(3)['model.layers.0.self_attn.q_proj.weight']
    payload, metrics = quantize(values)
    assert metrics['decoded'].shape == values.shape
    measured = float(np.max(np.abs(metrics['decoded'] - values)))
    assert metrics['max_abs_error'] == pytest.approx(measured, rel=1e-6, abs=1e-9)
    assert measured <= metrics['bound'] + 1e-6 * max(1.0, metrics['bound']), (
        f'{metrics["scheme"]}: measured {measured} exceeds its own bound {metrics["bound"]}')


def test_mlx_quantizer_reports_its_own_error_and_uses_a_uint32_word_per_eight_codes():
    """MLX affine: 8 codes per uint32 at 4 bits, one F32 scale and bias per group."""
    values = build(3)['model.layers.0.self_attn.q_proj.weight']
    payload, metrics = quantize_mlx(values, bits=4, group_size=GROUP)
    assert payload['weight'].dtype == np.uint32
    assert payload['weight'].shape == (HIDDEN, HIDDEN // 8)
    assert payload['scales'].shape == payload['biases'].shape == (HIDDEN, HIDDEN // GROUP)
    assert payload['scales'].dtype == payload['biases'].dtype == np.float32
    measured = float(np.max(np.abs(metrics['decoded'] - values)))
    assert metrics['max_abs_error'] == pytest.approx(measured, rel=1e-6, abs=1e-9)
    assert measured <= metrics['bound'] + 1e-6 * max(1.0, metrics['bound'])
    # The affine grid is uniform, so every code is an integer below 2**bits.
    assert metrics['max_abs_error'] > 0.0


def test_an_all_zero_tensor_quantizes_to_zero_and_reports_zero_error():
    zeros = np.zeros((4, GROUP), dtype=np.float32)
    for quantize in (quantize_fp8, quantize_mxfp4, quantize_nvfp4):
        _payload, metrics = quantize(zeros)
        assert metrics['max_abs_error'] == 0.0
        assert np.all(metrics['decoded'] == 0.0)


# ------------------------------------------------------- layouts match the stacks
def test_vllm_nvfp4_layout_matches_the_compressed_tensors_convention(source, tmp_path):
    """`weight_packed` U8 [rows, cols/2], E4M3 group scales, F32 global divisor."""
    out = tmp_path / 'nvfp4'
    export_vllm(source, out, dtype='fp4', scheme='nvfp4')
    module = 'model.layers.0.self_attn.q_proj'
    packed, dtype, shape = stored(out, module + '.weight_packed')
    assert (dtype, shape) == ('U8', (HIDDEN, HIDDEN // 2))
    scale, sdtype, sshape = stored(out, module + '.weight_scale')
    # F8_E4M3, not U8: vLLM's W4A4Fp4 weight_scale parameter is float8_e4m3fn and the
    # loader's copy_ converts a uint8 source by value, which corrupts every group scale.
    assert (sdtype, sshape) == ('F8_E4M3', (HIDDEN, HIDDEN // 16))
    glob, gdtype, gshape = stored(out, module + '.weight_global_scale')
    assert (gdtype, gshape) == ('F32', (1,))
    # The stored global scale is CT's divisor: 1/g_e, so it is larger than 1 for a
    # tensor whose amax is below 448*6 (which every fixture tensor is).
    assert float(np.frombuffer(glob, np.float32)[0]) > 1.0


def test_vllm_mxfp4_layout_uses_e8m0_scale_bytes(source, tmp_path):
    out = tmp_path / 'mxfp4'
    export_vllm(source, out, dtype='fp4', scheme='mxfp4')
    module = 'model.layers.0.self_attn.q_proj'
    _packed, dtype, shape = stored(out, module + '.weight_packed')
    assert (dtype, shape) == ('U8', (HIDDEN, HIDDEN // 2))
    scale, sdtype, sshape = stored(out, module + '.weight_scale')
    assert (sdtype, sshape) == ('U8', (HIDDEN, HIDDEN // 32))
    # Every E8M0 byte decodes to a power of two.
    decoded = decode_e8m0(np.frombuffer(scale, np.uint8))
    assert np.all(np.log2(decoded[np.isfinite(decoded)]) % 1 == 0)
    assert 'weight_global_scale' not in json.loads(
        (out / 'repack.json').read_text())['output']['quantization_config']['tensor_naming']['extra']


def test_vllm_fp8_per_tensor_writes_one_f32_scale_of_shape_one(source, tmp_path):
    out = tmp_path / 'fp8'
    export_vllm(source, out, dtype='fp8', scale_mode='tensor')
    module = 'model.layers.0.self_attn.q_proj'
    weight, dtype, shape = stored(out, module + '.weight')
    assert (dtype, shape) == ('F8_E4M3', (HIDDEN, HIDDEN))
    scale, sdtype, sshape = stored(out, module + '.weight_scale')
    # (1,) not (): vLLM's PerTensorScaleParameter is torch.empty(len(widths)).
    assert (sdtype, sshape) == ('F32', (1,))


def test_vllm_fp8_per_channel_writes_one_scale_per_output_row(source, tmp_path):
    out = tmp_path / 'fp8c'
    export_vllm(source, out, dtype='fp8', scale_mode='channel')
    _weight, _dtype, shape = stored(out, 'model.layers.0.self_attn.q_proj.weight')
    assert shape == (HIDDEN, HIDDEN)
    scale, sdtype, sshape = stored(out, 'model.layers.0.self_attn.q_proj.weight_scale')
    assert (sdtype, sshape) == ('F32', (HIDDEN, 1))
    assert np.all(np.frombuffer(scale, np.float32) > 0)


def test_mlx_packs_uint32_words_low_bits_first(source, tmp_path):
    """The MLX layout: `32 // bits` codes per uint32, element 0 in the low bits."""
    out = tmp_path / 'mlx'
    export_mlx(source, out, bits=4, group_size=GROUP)
    module = 'model.layers.0.self_attn.q_proj'
    packed, dtype, shape = stored(out, module + '.weight')
    assert (dtype, shape) == ('U32', (HIDDEN, HIDDEN // 8))
    scales, sdtype, sshape = stored(out, module + '.scales')
    biases, bdtype, bshape = stored(out, module + '.biases')
    assert (sdtype, sshape) == ('F32', (HIDDEN, HIDDEN // GROUP))
    assert (bdtype, bshape) == ('F32', (HIDDEN, HIDDEN // GROUP))
    # Decode by hand from the documented rule and require the values to come back
    # inside the declared bound; this is a second implementation of the layout.
    words = np.frombuffer(packed, np.uint32).reshape(HIDDEN, HIDDEN // 8)
    codes = np.stack([(words >> np.uint32(shift * 4)) & np.uint32(0xF) for shift in range(8)],
                     axis=-1).reshape(HIDDEN, HIDDEN)
    scale = np.repeat(np.frombuffer(scales, np.float32).reshape(HIDDEN, -1), GROUP, axis=1)
    bias = np.repeat(np.frombuffer(biases, np.float32).reshape(HIDDEN, -1), GROUP, axis=1)
    decoded = scale * codes.astype(np.float32) + bias
    original = build()['model.layers.0.self_attn.q_proj.weight']
    row = next(item for item in json.loads((out / 'repack.json').read_text())['tensors']
               if item['tensor'] == module)
    assert float(np.max(np.abs(decoded - original))) <= row['bound'] + 1e-9


def test_mlx_shards_carry_format_mlx_metadata(source, tmp_path):
    out = tmp_path / 'mlx'
    export_mlx(source, out, bits=4, group_size=GROUP)
    with safe_open(str(out / 'model.safetensors'), framework='numpy') as handle:
        assert dict(handle.metadata())['format'] == 'mlx'


# ------------------------------------- the manifest agrees with a fresh decoder
def _independent_vllm(directory, module, scheme, shape):
    if scheme == 'fp8':
        codes, _d, _s = stored(directory, module + '.weight')
        scale, _sd, _ss = stored(directory, module + '.weight_scale')
        return decode_e4m3(np.frombuffer(codes, np.uint8)) * np.frombuffer(scale, np.float32)[0]
    packed, _d, _s = stored(directory, module + '.weight_packed')
    scale, _sd, _ss = stored(directory, module + '.weight_scale')
    if scheme == 'nvfp4':
        glob, _gd, _gs = stored(directory, module + '.weight_global_scale')
        return dequantize_nvfp4(np.frombuffer(packed, np.uint8),
                                np.frombuffer(scale, np.uint8),
                                1.0 / np.frombuffer(glob, np.float32)[0], shape=shape)
    return dequantize_mxfp4(np.frombuffer(packed, np.uint8),
                            np.frombuffer(scale, np.uint8), shape=shape)


@pytest.mark.parametrize('dtype,scheme', [('fp8', None), ('fp4', 'nvfp4'), ('fp4', 'mxfp4')])
def test_each_manifest_error_is_reproduced_by_an_independent_decoder(source, tmp_path, dtype, scheme):
    out = tmp_path / f'{scheme or dtype}'
    manifest = export_vllm(source, out, dtype=dtype, scheme=scheme)
    originals = build()
    for row in manifest['tensors']:
        module, shape = row['tensor'], tuple(row['shape'])
        decoded = _independent_vllm(out, module, row_scheme := manifest['output']['scheme'], shape)
        independent = float(np.max(np.abs(decoded.reshape(shape).astype(np.float32)
                                          - originals[module + '.weight'])))
        assert independent == pytest.approx(row['max_abs_error'], rel=1e-5, abs=1e-9), row_scheme


# ---------------------------------------------------------------- the gate is real
def test_a_crossed_ceiling_refuses_and_leaves_no_directory(source, tmp_path):
    out = tmp_path / 'refused'
    with pytest.raises(RepackRefused) as caught:
        export_vllm(source, out, dtype='fp4', max_abs_error=1e-9)
    assert caught.value.code == 'ERROR_BOUND_EXCEEDED'
    assert not out.exists(), 'a refusal must not leave an output directory'


def test_a_crossed_relative_ceiling_refuses_on_the_mlx_path(source, tmp_path):
    out = tmp_path / 'refused-mlx'
    with pytest.raises(RepackRefused) as caught:
        export_mlx(source, out, max_rel_error=1e-9)
    assert caught.value.code == 'ERROR_BOUND_EXCEEDED'
    assert not out.exists()


def test_a_bound_violation_is_reported_as_a_codec_bug(monkeypatch, source, tmp_path):
    """If a quantizer under-reported its own bound, the gate must catch it.

    The mutation is a quantizer that claims a bound of zero — the smallest lie that
    still produces a written file. The gate has to refuse on the *measured* error
    rather than trusting the claim, which is the whole point of measuring.
    """
    from jdewitt import repack

    original = repack.QUANTIZERS['nvfp4']

    def liar(values, **kwargs):
        payload, metrics = original(values, **kwargs)
        metrics = dict(metrics, bound=0.0)
        return payload, metrics

    monkeypatch.setitem(repack.QUANTIZERS, 'nvfp4', liar)
    out = tmp_path / 'liar'
    with pytest.raises(RepackRefused) as caught:
        repack.export_vllm(source, out, dtype='fp4', scheme='nvfp4')
    assert caught.value.code == 'ERROR_BOUND_EXCEEDED'
    assert not out.exists()


def test_an_existing_output_is_never_overwritten(source, tmp_path):
    out = tmp_path / 'existing'
    out.mkdir()
    with pytest.raises(RepackRefused) as caught:
        export_vllm(source, out, dtype='fp8')
    assert caught.value.code == 'OUT_EXISTS'
    assert out.exists()


@pytest.mark.parametrize('label,message', [
    ('F8_E4M3', 'already-quantized'), ('U8', 'already-quantized')])
def test_a_non_float_source_is_refused_rather_than_guessed(tmp_path, label, message):
    """Reading an FP8/U8 source would mean inventing a layout; it is refused."""
    directory = tmp_path / 'quantized'
    directory.mkdir()
    raw = np.zeros((4, 32), dtype=np.uint8)
    serialize_file({'w.weight': TensorSpec(dtype='float8_e4m3fn' if label == 'F8_E4M3' else 'uint8',
                                           shape=raw.shape, data_ptr=raw.ctypes.data,
                                           data_len=raw.nbytes)},
                   str(directory / 'model.safetensors'), metadata={'format': 'pt'})
    with pytest.raises(RepackRefused) as caught:
        export_vllm(directory, tmp_path / 'out', dtype='fp8')
    assert caught.value.code == 'SOURCE_DTYPE_UNSUPPORTED'
    assert message in str(caught.value)
    assert not (tmp_path / 'out').exists()


def test_a_width_that_cannot_hold_a_group_is_refused(tmp_path):
    """A 3-wide tensor cannot hold a 32-element MXFP4 group; padding is not offered."""
    directory = tmp_path / 'narrow'
    write_source(directory, {'model.layers.0.mlp.up_proj.weight':
                             np.zeros((4, 3), dtype=np.float32) + 1.0})
    with pytest.raises(RepackRefused) as caught:
        export_vllm(directory, tmp_path / 'out', dtype='fp4', scheme='mxfp4')
    assert caught.value.code in ('INPUT_ERROR', 'SHAPE_NOT_DIVISIBLE')
    assert not (tmp_path / 'out').exists()


def test_nonfinite_weights_are_refused(tmp_path):
    directory = tmp_path / 'nonfinite'
    values = np.full((4, 32), np.nan, dtype=np.float32)
    write_source(directory, {'model.layers.0.mlp.up_proj.weight': values})
    with pytest.raises(RepackRefused) as caught:
        export_vllm(directory, tmp_path / 'out', dtype='fp8')
    assert caught.value.code in ('NONFINITE_WEIGHT', 'INPUT_ERROR')
    assert not (tmp_path / 'out').exists()


# ---------------------------------------------------------- shapes and metadata
def test_every_written_shard_reopens_with_the_dtype_and_shape_it_planned(source, tmp_path):
    for out_name, function, kwargs in [
            ('fp8', export_vllm, dict(dtype='fp8')),
            ('nvfp4', export_vllm, dict(dtype='fp4', scheme='nvfp4')),
            ('mlx', export_mlx, dict(bits=4, group_size=GROUP))]:
        out = tmp_path / out_name
        manifest = function(source, out, **kwargs)
        with safe_open(str(out / 'model.safetensors'), framework='numpy') as handle:
            on_disk = {key: (handle.get_slice(key).get_dtype(),
                             tuple(handle.get_slice(key).get_shape()))
                       for key in handle.keys()}
        planned = set(manifest['output']['weight_map'])
        assert set(on_disk) == planned
        assert manifest['verification']['readback_problems'] == []
        assert manifest['verification']['bounds_held'] is True


def test_a_1d_tensor_is_carried_through_and_declared_not_quantized(source, tmp_path):
    out = tmp_path / 'fp8'
    manifest = export_vllm(source, out, dtype='fp8')
    skipped = {row['tensor'] for row in manifest['passthrough']}
    assert 'model.layers.0.self_attn.q_proj.bias' in skipped
    assert 'model.norm.weight' in skipped
    _raw, dtype, shape = stored(out, 'model.norm.weight')
    assert (dtype, shape) == ('F32', (HIDDEN,))


# What vLLM 0.34.0 compressed-tensors sees for an ignored module: no parameter for any of
# these suffixes (`There is no module or parameter named 'embed_tokens.weight_scale'`).
# Deliberately NOT repack.ignored_companions: this is the test's own copy of the rule, so
# a writer and its own guard cannot agree on a wrong answer.
VLLM_IGNORE_AS_LOADED = ['lm_head', 'model.embed_tokens', 're:.*norm.*', 're:.*bias']
COMPANIONS = ('weight_scale', 'weight_global_scale', 'weight_packed')


def vllm_would_reject(keys, ignore):
    """Keys vLLM has no parameter for: a quantization companion of an ignored module."""
    import re
    rejected = []
    for key in keys:
        module, _, leaf = key.rpartition('.')
        if leaf not in COMPANIONS:
            continue
        if any(re.match(pattern[3:], module) if pattern.startswith('re:') else pattern == module
               for pattern in ignore):
            rejected.append(key)
    return rejected


@pytest.mark.parametrize('dtype,scheme', [('fp8', None), ('fp4', 'nvfp4'), ('fp4', 'mxfp4')])
def test_an_ignored_module_is_written_plain_with_no_scale_tensor(source, tmp_path, dtype, scheme):
    """embed_tokens / lm_head are in `ignore`, so they must be a bare `.weight`.

    Measured on vLLM 0.34.0: an ignored VocabParallelEmbedding has no `weight_scale` or
    `weight_global_scale` parameter, and the load raised ValueError on the first one.
    """
    out = tmp_path / f'{dtype}-{scheme}'
    manifest = export_vllm(source, out, dtype=dtype, scheme=scheme)
    config = json.loads((out / 'config.json').read_text())
    ignore = config['quantization_config']['ignore']
    assert 'model.embed_tokens' in ignore and 'lm_head' in ignore
    with safe_open(str(out / 'model.safetensors'), framework='numpy') as handle:
        keys = set(handle.keys())
        for module in ('model.embed_tokens', 'lm_head'):
            assert f'{module}.weight' in keys
            assert handle.get_slice(f'{module}.weight').get_dtype() == 'F32'   # source dtype, unquantized
            assert handle.get_slice(f'{module}.weight').get_shape() == [VOCAB, HIDDEN]
            for suffix in COMPANIONS:
                assert f'{module}.{suffix}' not in keys, f'{module}.{suffix}'
    assert vllm_would_reject(keys, ignore) == []
    assert vllm_would_reject(keys, VLLM_IGNORE_AS_LOADED) == []
    passthrough = {row['tensor']: row['why'] for row in manifest['passthrough']}
    assert passthrough['model.embed_tokens.weight'] == 'ignored by quantization_config.ignore'
    assert passthrough['lm_head.weight'] == 'ignored by quantization_config.ignore'
    quantized = {row['tensor'] for row in manifest['tensors']}
    assert 'model.embed_tokens' not in quantized and 'lm_head' not in quantized
    assert 'model.layers.0.self_attn.q_proj' in quantized      # real projections still quantize


def test_the_guard_fails_when_an_ignored_module_gets_a_scale_tensor(source, tmp_path, monkeypatch):
    """The check can fail: reproduce the original bug and require it to be seen.

    The first leg is the rule on hand-built key sets. The second drops the embedding
    names from the ignore list the writer uses, which is exactly how the bug shipped
    (the config said ignore, the writer quantized anyway); the output then carries
    `model.embed_tokens.weight_scale`/`weight_global_scale`, and the test's own copy of
    vLLM's rule must flag it.
    """
    assert ignored_companions(['model.embed_tokens.weight_scale', 'lm_head.weight_global_scale',
                               'model.embed_tokens.weight',
                               'model.layers.0.self_attn.q_proj.weight_scale'],
                              VLLM_IGNORE_AS_LOADED) == [
        'lm_head.weight_global_scale', 'model.embed_tokens.weight_scale']
    for dtype, scheme, suffix in [('fp8', None, 'weight_scale'),
                                  ('fp4', 'nvfp4', 'weight_global_scale')]:
        monkeypatch.setattr(repack, 'vllm_ignore_list', lambda names: ['re:.*bias'])
        out = tmp_path / f'bug-{dtype}'
        export_vllm(source, out, dtype=dtype, scheme=scheme)       # the old writer's behaviour
        with safe_open(str(out / 'model.safetensors'), framework='numpy') as handle:
            keys = set(handle.keys())
        assert f'model.embed_tokens.{suffix}' in keys
        assert f'model.embed_tokens.{suffix}' in vllm_would_reject(keys, VLLM_IGNORE_AS_LOADED)
        monkeypatch.undo()


def test_the_writer_refuses_when_its_own_ignore_list_and_output_disagree(source, tmp_path, monkeypatch):
    """The in-writer guard: a companion beside an ignored module is VERIFY_FAILED, no output."""
    real = repack.vllm_ignore_list
    state = {'calls': 0}

    def flip(names):
        state['calls'] += 1
        return real(names)

    monkeypatch.setattr(repack, 'vllm_ignore_list', flip)
    monkeypatch.setattr(repack, 'ignore_matches',
                        lambda module, ignore: False if module == 'model.embed_tokens'
                        else any(module == p for p in ignore))
    out = tmp_path / 'refused'
    with pytest.raises(RepackRefused) as raised:
        export_vllm(source, out, dtype='fp8')
    assert error_code(raised.value) == 'VERIFY_FAILED'
    assert 'model.embed_tokens.weight_scale' in str(raised.value)
    assert not out.exists()


def test_embedding_modules_of_a_prefixed_model_join_the_ignore_list():
    names = ['model.language_model.embed_tokens.weight', 'model.language_model.layers.0.mlp.up_proj.weight',
             'lm_head.weight', 'model.embed_tokens.weight']
    ignore = vllm_ignore_list(names)
    assert 'model.language_model.embed_tokens' in ignore
    assert ignore.count('lm_head') == 1 and ignore.count('model.embed_tokens') == 1
    assert 'model.language_model.layers.0.mlp.up_proj' not in ignore


def test_nvfp4_fused_projections_share_one_global_scale(source, tmp_path):
    """vLLM fuses q/k/v and gate/up into one layer with ONE `weight_global_scale`.

    Its loader takes the max stored divisor (= the smallest-amax shard's scale) and applies
    it to every shard (vLLM 0.34 W4A4Fp4.process_weights_after_loading), so unequal
    per-shard globals dequantize the bigger shards too small; the gate run printed
    "weight global scale is different for parallel layers ... reduced accuracy" and
    generated nonsense. Equal globals, each covering every member's amax, is the fix.
    """
    out = tmp_path / 'nvfp4'
    manifest = export_vllm(source, out, dtype='fp4', scheme='nvfp4')
    source_arrays = build()
    for layer in range(2):
        for members in (('q_proj', 'k_proj', 'v_proj'), ('gate_proj', 'up_proj')):
            parent = 'self_attn' if members[0] == 'q_proj' else 'mlp'
            names = [f'model.layers.{layer}.{parent}.{m}' for m in members]
            stored = [float(np.frombuffer(stored_raw(out, n + '.weight_global_scale'), np.float32)[0])
                      for n in names]
            assert len(set(stored)) == 1, (names, stored)
            encode = 1.0 / stored[0]                       # g_e: top group scale saturates E4M3 here
            amaxes = [float(np.max(np.abs(source_arrays[n + '.weight']))) for n in names]
            assert encode * 448 * 6 >= max(amaxes) * (1 - 1e-6)
            assert encode * 448 * 6 == pytest.approx(max(amaxes), rel=1e-5)   # tight: the group max
    # a non-fused projection keeps its own scale
    rows = {row['tensor']: row for row in manifest['tensors']}
    assert rows['model.layers.0.self_attn.q_proj']['shared_global_amax_with'] == [
        'model.layers.0.self_attn.q_proj', 'model.layers.0.self_attn.k_proj',
        'model.layers.0.self_attn.v_proj']
    assert 'shared_global_amax_with' not in rows['model.layers.0.self_attn.o_proj']
    own_o = float(np.frombuffer(stored_raw(out, 'model.layers.0.self_attn.o_proj.weight_global_scale'),
                                np.float32)[0])
    assert 1.0 / own_o * 448 * 6 == pytest.approx(
        float(np.max(np.abs(source_arrays['model.layers.0.self_attn.o_proj.weight']))), rel=1e-5)


def stored_raw(directory, name):
    return stored(directory, name)[0]


def test_the_output_config_carries_the_source_architecture(source, tmp_path):
    out = tmp_path / 'fp8'
    export_vllm(source, out, dtype='fp8')
    config = json.loads((out / 'config.json').read_text())
    # The quant block is added, and the source's own keys survive: a config that
    # named no class would describe packing and nothing about what was packed.
    assert config['architectures'] == ['SyntheticForCausalLM']
    assert config['hidden_size'] == HIDDEN
    assert config['quantization_config']['quant_method'] == 'compressed-tensors'


def test_sharding_writes_an_index_that_names_every_shard(source, tmp_path):
    out = tmp_path / 'sharded'
    manifest = export_vllm(source, out, dtype='fp8', max_shard_bytes=8_000)
    assert manifest['output']['index'] is True
    assert len(manifest['output']['shards']) > 1
    index = json.loads((out / 'model.safetensors.index.json').read_text())
    assert set(index['weight_map']) == set(manifest['output']['weight_map'])
    for shard in manifest['output']['shards']:
        assert (out / shard).is_file()


# ---------------------------------------------------- schema / CLI surface wiring
def test_both_reports_are_in_the_emit_schema_table():
    assert EMIT_SCHEMAS['export-vllm'] == 'export-vllm.command.json'
    assert EMIT_SCHEMAS['export-mlx'] == 'export-mlx.command.json'
    assert EMIT_SCHEMAS['export-vllm'] in SCHEMAS
    assert EMIT_SCHEMAS['export-mlx'] in SCHEMAS


@pytest.mark.parametrize('command,function,kwargs', [
    ('export-vllm', export_vllm, dict(dtype='fp4', scheme='nvfp4')),
    ('export-mlx', export_mlx, dict(bits=4, group_size=GROUP))])
def test_a_real_report_passes_its_own_published_schema(source, tmp_path, command, function, kwargs):
    """`enforce` is what makes a drifting writer fail its own command."""
    manifest = function(source, tmp_path / command, **kwargs)
    enforce(command, manifest)


def test_new_refusal_codes_map_to_their_class_and_explain_themselves():
    from jdewitt.errors import explain_error
    for code in ('SOURCE_DTYPE_UNSUPPORTED', 'SHAPE_NOT_DIVISIBLE', 'NONFINITE_WEIGHT',
                 'ERROR_BOUND_EXCEEDED', 'VERIFY_FAILED'):
        assert error_code(RepackRefused(code, 'x')) == code
        row = explain_error(code)
        assert row['meaning'] and row['agent_action']


def test_the_cli_parses_both_commands_as_they_are_documented():
    from jdewitt.cli import build_parser
    parser = build_parser()
    vllm = parser.parse_args(['export-vllm', '--source', 's', '--out', 'o',
                              '--dtype', 'fp8', '--scale-mode', 'channel',
                              '--max-rel-error', '0.05'])
    assert (vllm.command, vllm.dtype, vllm.scale_mode, vllm.max_rel_error) == (
        'export-vllm', 'fp8', 'channel', 0.05)
    mlx = parser.parse_args(['export-mlx', '--source', 's', '--out', 'o',
                             '--bits', '8', '--group-size', '32'])
    assert (mlx.command, mlx.bits, mlx.group_size) == ('export-mlx', 8, 32)


def test_a_bad_scheme_or_bits_value_is_an_argument_error():
    from jdewitt.cli import build_parser
    parser = build_parser()
    with pytest.raises(SystemExit) as caught:
        parser.parse_args(['export-mlx', '--source', 's', '--out', 'o', '--bits', '7'])
    assert caught.value.code == 2


def test_the_manifest_carries_the_source_hashes(source, tmp_path):
    manifest = export_vllm(source, tmp_path / 'fp8', dtype='fp8')
    hashes = manifest['source']['shard_sha256']
    assert list(hashes) == ['model.safetensors']
    assert len(hashes['model.safetensors']) == 64
    int(hashes['model.safetensors'], 16)          # a hex digest, not a placeholder
