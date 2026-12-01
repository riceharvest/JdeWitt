"""GGUF -> HF safetensors export: decode, name, declare and refuse honestly.

Fixtures are real GGUF files written with the repo's own writer and carry real
quant payloads (F32 and Q8_0 blocks produced by ``jdewitt.quants.quantize_q8_0``),
so the export path decodes exactly what a real artifact would hold. They are
placeholder *models*, not models: 11 tensors, no trained weights. No torch, no
device, no network, no model load — the whole file runs on numpy + gguf-py.

The reference the exported tensors are checked against is independent of the
exporter: the F32 tensors against the numpy arrays they were written from, and the
Q8_0 tensors against gguf-py's own ``dequantize`` (a different implementation from
``jdewitt.quants``, whose agreement with it is proved separately in test_quants).
"""
import json
import zlib

import numpy as np
import pytest

from jdewitt.errors import error_code
from jdewitt.export_hf import DTYPES, ExportRefused, export_hf
from jdewitt.ggufio import write_gguf
from jdewitt.quants import quantize_q8_0

# The fixture geometry: hidden 32 (a Q8_0 row must be a whole 32-element block),
# vocab 6 (asymmetric on purpose, so a reversed axis is a visible failure),
# intermediate 64, one layer, two heads.
HIDDEN, VOCAB, INTERMEDIATE, HEADS = 32, 6, 64, 2

# HF module path each fixture tensor must land on.
EXPECTED_NAMES = {
    'model.embed_tokens.weight', 'model.norm.weight',
    'model.layers.0.input_layernorm.weight',
    'model.layers.0.post_attention_layernorm.weight',
    'model.layers.0.self_attn.q_proj.weight',
    'model.layers.0.self_attn.k_proj.weight',
    'model.layers.0.self_attn.v_proj.weight',
    'model.layers.0.self_attn.o_proj.weight',
    'model.layers.0.mlp.gate_proj.weight',
    'model.layers.0.mlp.up_proj.weight',
    'model.layers.0.mlp.down_proj.weight',
}


def _values(shape, seed):
    """Deterministic values with no exact f16/bf16 representation."""
    generator = np.random.default_rng(seed)
    return (generator.standard_normal(shape).astype(np.float32) * 0.25).astype(np.float32)


def _seed(name):
    """Stable per-tensor seed. Not ``hash()``: that is randomized per process, which
    would make the bf16 round-trip the tests quote differ run to run."""
    return zlib.crc32(name.encode()) % 10_000


def _llama_meta(**overrides):
    meta = {'general.architecture': 'llama', 'general.name': 'export-fixture',
            'llama.block_count': 1, 'llama.embedding_length': HIDDEN,
            'llama.feed_forward_length': INTERMEDIATE,
            'llama.attention.head_count': HEADS,
            'llama.context_length': 2048}
    meta.update(overrides)
    return {key: value for key, value in meta.items() if value is not None}


def _f32(name, logical, dtype_id=0):
    """A F32 tensor: bytes are the C-order logical array, dims are ggml ne order."""
    array = _values(logical, seed=_seed(name))
    return (name, tuple(reversed(logical)), dtype_id, array.tobytes())


def _q8_0(name, logical, dtype_id=8):
    """A real Q8_0 tensor: quantized blocks of the logical row-major array."""
    array = _values(logical, seed=_seed(name))
    return (name, tuple(reversed(logical)), dtype_id, quantize_q8_0(array.ravel()).tobytes())


def _llama_tensors():
    return [
        _f32('token_embd.weight', (VOCAB, HIDDEN)),
        _f32('output_norm.weight', (HIDDEN,)),
        _f32('blk.0.attn_norm.weight', (HIDDEN,)),
        _f32('blk.0.ffn_norm.weight', (HIDDEN,)),
        _q8_0('blk.0.attn_q.weight', (HIDDEN, HIDDEN)),
        _q8_0('blk.0.attn_k.weight', (HIDDEN, HIDDEN)),
        _q8_0('blk.0.attn_v.weight', (HIDDEN, HIDDEN)),
        _f32('blk.0.attn_output.weight', (HIDDEN, HIDDEN)),
        _f32('blk.0.ffn_gate.weight', (INTERMEDIATE, HIDDEN)),
        _q8_0('blk.0.ffn_up.weight', (INTERMEDIATE, HIDDEN)),
        _f32('blk.0.ffn_down.weight', (HIDDEN, INTERMEDIATE)),
    ]


def _gguf(path, meta, tensors):
    write_gguf(path, meta, tensors)
    return path


def _written_values(tensors):
    """{logical name: float32 values} decoded independently of the exporter."""
    from gguf import GGMLQuantizationType, dequantize

    out = {}
    for name, dims, dtype_id, raw in tensors:
        logical = tuple(reversed(dims))
        if dtype_id == 0:
            out[name] = np.frombuffer(raw, dtype=np.float32).reshape(logical)
        else:
            block_bytes = 34
            count = int(np.prod(logical))
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_bytes)
            out[name] = np.asarray(dequantize(blocks, GGMLQuantizationType.Q8_0),
                                   dtype=np.float32).reshape(-1)[:count].reshape(logical)
    return out


# ------------------------------------------------------------------ the fixture


def test_fixture_is_a_real_gguf_with_f32_and_q8_0_tensors(tmp_path):
    from gguf import GGUFReader
    tensors = _llama_tensors()
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), tensors)
    reader = GGUFReader(str(src))
    assert len(reader.tensors) == 11
    assert {tensor.tensor_type.name for tensor in reader.tensors} == {'F32', 'Q8_0'}
    assert [tensor.name for tensor in reader.tensors if tensor.tensor_type.name == 'Q8_0'] == [
        'blk.0.attn_q.weight', 'blk.0.attn_k.weight', 'blk.0.attn_v.weight',
        'blk.0.ffn_up.weight']


# ------------------------------------------------ (a) the export reads back true


def test_export_writes_named_f32_tensors_that_reopen_and_match(tmp_path):
    from safetensors import safe_open
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    out = tmp_path / 'out'
    report = export_hf(src, out, dtype='f32')

    assert report['hf']['shards'] == ['model.safetensors']
    assert report['hf']['tensors'] == 11
    assert report['verification']['problems'] == []
    # f32 storage of a float32 decode is exact, so the measured error is 0.0.
    assert report['verification']['max_abs_error'] == 0.0
    assert report['verification']['tensors_checked'] == 11
    assert report['source']['codecs'] == {'F32': 7, 'Q8_0': 4}
    assert report['source']['tensors'] == 11
    assert report['source']['architecture'] == 'llama'
    assert report['source']['layers'] == [0]

    with safe_open(str(out / 'model.safetensors'), framework='numpy') as handle:
        assert set(handle.keys()) == EXPECTED_NAMES
        for key in handle.keys():
            assert handle.get_slice(key).get_dtype() == 'F32'
        # vocab 6 x hidden 32: proves the ggml-ne -> logical reversal.
        assert handle.get_slice('model.embed_tokens.weight').get_shape() == [VOCAB, HIDDEN]
        assert handle.get_tensor('model.layers.0.mlp.down_proj.weight').shape == (
            HIDDEN, INTERMEDIATE)
    assert json.loads((out / 'export.json').read_text())['hf']['tensors'] == 11


def test_exported_values_match_an_independent_decode(tmp_path):
    from safetensors import safe_open
    tensors = _llama_tensors()
    reference = _written_values(tensors)
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), tensors)
    report = export_hf(src, tmp_path / 'out', dtype='f32')
    worst = 0.0
    with safe_open(str(tmp_path / 'out' / 'model.safetensors'), framework='numpy') as handle:
        for name, expected in reference.items():
            hf = _hf_name(name)
            stored = handle.get_tensor(hf)
            assert stored.shape == expected.shape, name
            worst = max(worst, float(np.abs(stored - expected).max()))
    # Every exported tensor is bit-identical to an independent decode of the same
    # bytes: the exporter adds no error of its own.
    assert worst == 0.0
    assert report['verification']['max_abs_error'] == 0.0


def _hf_name(name):
    from jdewitt.export_hf import _hf_name as map_name
    return map_name(name)


def test_bf16_round_trip_is_measured_not_claimed(tmp_path):
    from safetensors import safe_open
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    report = export_hf(src, tmp_path / 'out', dtype='bf16')

    assert report['hf']['torch_dtype'] == 'bfloat16'
    assert report['verification']['problems'] == []
    measured = report['verification']['max_abs_error']
    # bf16 has 8 bits of precision (7 explicit mantissa bits), so round-to-nearest
    # error per element is at most half an ulp: 2**(frexp_exponent - 9). This is the
    # exact bound for these values, not a hand-waved "roughly 1e-2", so a bf16 path
    # that lost precision would break it.
    reference = _written_values(_llama_tensors())
    bound = max(
        float(2.0 ** (np.frexp(np.abs(values))[1].max() - 9))
        for values in reference.values())
    # bf16 truncation would be twice as large as this, so the bound also proves the
    # encoder rounds to nearest rather than truncating.
    assert 0.0 < measured <= bound
    assert measured > bound / 2.0, (
        f'measured {measured} is much better than the bf16 half-ulp bound {bound}: '
        'either the values were already bf16 (they are not) or storage is not 16-bit')

    with safe_open(str(tmp_path / 'out' / 'model.safetensors'), framework='numpy') as handle:
        assert handle.get_slice('model.embed_tokens.weight').get_dtype() == 'BF16'
        assert handle.get_slice('model.embed_tokens.weight').get_shape() == [VOCAB, HIDDEN]
        # numpy has no bfloat16 dtype, so this build's safetensors cannot return the
        # values: that is why verification decodes the stored bytes itself.
        with pytest.raises(TypeError):
            handle.get_tensor('model.embed_tokens.weight')


def test_f16_round_trip_is_measured_and_stored_as_f16(tmp_path):
    from safetensors import safe_open
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    report = export_hf(src, tmp_path / 'out', dtype='f16')
    assert report['hf']['torch_dtype'] == 'float16'
    assert report['verification']['max_abs_error'] > 0.0
    with safe_open(str(tmp_path / 'out' / 'model.safetensors'), framework='numpy') as handle:
        assert handle.get_slice('model.embed_tokens.weight').get_dtype() == 'F16'
        assert handle.get_tensor('model.embed_tokens.weight').dtype == np.float16


def test_all_declared_dtypes_are_exportable(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    for dtype in DTYPES:
        report = export_hf(src, tmp_path / dtype, dtype=dtype)
        assert report['hf']['torch_dtype'] == DTYPES[dtype][0]
        assert report['verification']['problems'] == []
        assert report['verification']['tensors_checked'] == 11


# ------------------------------------------------------- (c) the config contract


def test_config_fields_come_from_the_artifacts_own_kv(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    report = export_hf(src, tmp_path / 'out')
    config = json.loads((tmp_path / 'out' / 'config.json').read_text())

    assert config['architectures'] == ['LlamaForCausalLM']
    assert config['model_type'] == 'llama'
    assert config['num_hidden_layers'] == 1          # llama.block_count
    assert config['hidden_size'] == HIDDEN           # llama.embedding_length
    assert config['intermediate_size'] == INTERMEDIATE  # llama.feed_forward_length
    assert config['num_attention_heads'] == HEADS    # llama.attention.head_count
    # Read from the KV, NOT defaulted: this is the key that proves KV beats DEFAULTS.
    assert config['max_position_embeddings'] == 2048  # llama.context_length
    assert config['vocab_size'] == VOCAB             # from the token_embd shape
    assert config['head_dim'] == HIDDEN // HEADS     # derived, declared
    assert config['torch_dtype'] == 'float32'
    assert config['tie_word_embeddings'] is True     # the artifact has no output.weight
    assert report['config']['state'] == 'declared'
    assert report['config']['source'] == 'llama.*'
    assert report['config']['missing'] == []


def test_defaulted_config_keys_are_listed_not_silent(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    report = export_hf(src, tmp_path / 'out')
    config = json.loads((tmp_path / 'out' / 'config.json').read_text())

    # The fixture's KV carries no head_count_kv, no layer_norm_rms_epsilon and no
    # rope.freq_base, so exactly those are defaulted; context_length was read.
    assert report['config']['defaulted'] == ['num_key_value_heads', 'rms_norm_eps', 'rope_theta']
    assert 'max_position_embeddings' not in report['config']['defaulted']
    assert config['num_key_value_heads'] == HEADS     # head_count_kv default = head_count
    assert config['rms_norm_eps'] == 1e-6
    assert config['rope_theta'] == 10000.0


def test_geometry_is_derived_from_shapes_when_the_kv_is_silent(tmp_path):
    src = _gguf(tmp_path / 'm.gguf',
                _llama_meta(**{'llama.embedding_length': None,
                               'llama.feed_forward_length': None}), _llama_tensors())
    report = export_hf(src, tmp_path / 'out')
    config = json.loads((tmp_path / 'out' / 'config.json').read_text())
    # hidden from token_embd's logical (vocab, hidden); intermediate from ffn_down's
    # logical (hidden, intermediate).
    assert config['hidden_size'] == HIDDEN
    assert config['intermediate_size'] == INTERMEDIATE
    assert report['config']['state'] == 'declared'


# ------------------------------------------ (b) typed refusals, before any write


def test_unmapped_suffix_refuses_before_writing(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(),
                [('blk.0.attn_weird.weight', (HIDDEN, HIDDEN), 0,
                  np.zeros((HIDDEN, HIDDEN), np.float32).tobytes())])
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out')
    assert caught.value.code == 'UNMAPPED_TENSOR'
    assert 'blk.0.attn_weird.weight' in str(caught.value)
    assert not (tmp_path / 'out').exists()


def test_two_source_tensors_claiming_one_hf_name_refuses_before_writing(tmp_path):
    # ``blk.0`` and ``blk.00`` both name layer 0, so both would land on
    # model.layers.0.self_attn.q_proj.weight. One would silently overwrite the other,
    # so the exporter refuses. (A genuinely fused ``attn_qkv`` hits UNMAPPED_TENSOR
    # first: the table has no row for the fused name — recorded in docs/export-gap.md.)
    raw = np.zeros((HIDDEN, HIDDEN), np.float32).tobytes()
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), [
        ('token_embd.weight', (HIDDEN, VOCAB), 0, np.zeros((HIDDEN, VOCAB), np.float32).tobytes()),
        ('blk.0.attn_q.weight', (HIDDEN, HIDDEN), 0, raw),
        ('blk.00.attn_q.weight', (HIDDEN, HIDDEN), 0, raw)])
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out')
    assert caught.value.code == 'FUSED_TENSOR'
    assert 'model.layers.0.self_attn.q_proj.weight' in str(caught.value)
    assert not (tmp_path / 'out').exists()


def test_incomplete_llama_checkpoint_refuses_before_writing(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(),
                [_f32('token_embd.weight', (VOCAB, HIDDEN))])
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out')
    assert caught.value.code == 'INCOMPLETE_CHECKPOINT'
    assert 'output_norm.weight' in str(caught.value)
    assert not (tmp_path / 'out').exists()


def test_unsupported_quant_type_refuses_before_writing(tmp_path, monkeypatch):
    # Every type this gguf-py can name now has a decoder here (measured: 34 of 34 in
    # docs/export-gap.md), so the pre-write guard is driven by narrowing the claim
    # "this build can decode Q8_0" rather than by inventing an undecodable file. The
    # artifact is a real Q8_0 one; only the build's declared capability is cut.
    import jdewitt.export_hf as module
    monkeypatch.setattr(module, '_decodable_types', lambda: {'F32'})
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out')
    assert caught.value.code == 'UNSUPPORTED_TENSOR_TYPE'
    assert 'Q8_0' in str(caught.value)
    assert not (tmp_path / 'out').exists()


def test_decode_of_an_unnamable_type_is_a_typed_refusal(tmp_path):
    """The decode-level guard, no monkeypatch: a type no codec knows is refused."""
    from types import SimpleNamespace
    from jdewitt.export_hf import _decode
    fake = SimpleNamespace(name='token_embd.weight', shape=[4],
                           tensor_type=SimpleNamespace(name='Q9_NOT_A_TYPE'),
                           data=np.zeros(4, dtype=np.uint8))
    with pytest.raises(ExportRefused) as caught:
        _decode(fake)
    assert caught.value.code == 'UNSUPPORTED_TENSOR_TYPE'
    assert 'Q9_NOT_A_TYPE' in str(caught.value)


def test_a_type_whose_stored_layout_does_not_match_the_codec_refuses_before_writing(tmp_path):
    """The real, measured `Q8_1` disagreement, asserted as a pre-write refusal.

    gguf-py's size table says Q8_1 is 40 bytes/block; `quants.CODECS` says 36 (2 x f16
    + 32 x i8). A 40-byte-per-block artifact therefore PARSES (gguf-py reads it into
    an 80-byte view for 2 blocks) and passes any name check, then dies inside the
    codec — after `out/` existed, in the first draft of this exporter. The pre-write
    decode preflight in `_check_types` now catches it, so `out/` is never created.

    The payload is built so the artifact is a legitimate 40-byte Q8_1 file: the block
    scale/accumulator scale at bytes 0-3 (f16 each) and the 32 int8 quants at bytes
    8-39, which is where the post-f16 ggml layout puts them. gguf-py cannot decode
    Q8_1 itself ("Dequantization for Q8_1 is not yet implemented"), so the file is a
    parse fixture, not a value fixture.
    """
    from jdewitt.quants import quantize_q8_1
    source = (np.arange(64, dtype=np.float32) / 5.0) - 2.0
    blocks = quantize_q8_1(source).reshape(-1, 36)
    widened = np.zeros((blocks.shape[0], 40), dtype=np.uint8)
    widened[:, 0:4] = blocks[:, 0:4]
    widened[:, 8:40] = blocks[:, 4:36]
    src = _gguf(tmp_path / 'q81.gguf', {'general.architecture': 'loopfixture'},
                [('blk.0.attn_q.weight', (64, 1), 9, widened.tobytes())])
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out')
    assert caught.value.code == 'UNSUPPORTED_TENSOR_TYPE'
    assert 'Q8_1' in str(caught.value)
    assert not (tmp_path / 'out').exists(), (
        'the refusal must precede out.mkdir(); a 40-byte Q8_1 artifact used to reach the '
        'decoder and leave a half-written directory')


def test_a_type_gguf_py_cannot_name_is_refused_as_input_error(tmp_path):
    """Measured boundary: a raw type id the installed gguf-py has no enum for.

    ``GGUFReader`` raises before any tensor exists, so the file is refused as an
    unparseable artifact (INPUT_ERROR) rather than as UNSUPPORTED_TENSOR_TYPE. Both
    are typed refusals raised before ``out`` is created; the difference is recorded
    in docs/export-gap.md instead of being papered over.
    """
    src = tmp_path / 'm.gguf'
    write_gguf(src, _llama_meta(),
               [('token_embd.weight', (HIDDEN, VOCAB), 43, np.zeros(64, np.uint8).tobytes())])
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out')
    assert caught.value.code == 'INPUT_ERROR'
    assert not (tmp_path / 'out').exists()


def test_no_architecture_refuses(tmp_path):
    src = _gguf(tmp_path / 'n.gguf', {'general.name': 'nameless'}, _llama_tensors())
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out')
    assert caught.value.code == 'NO_ARCHITECTURE'
    assert not (tmp_path / 'out').exists()


def test_existing_output_is_never_overwritten(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    (tmp_path / 'out').mkdir()
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out')
    assert caught.value.code == 'OUT_EXISTS'


def test_bad_flags_refuse_before_writing(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'a', dtype='int4')
    assert caught.value.code == 'INPUT_ERROR'
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'b', max_shard_bytes=0)
    assert caught.value.code == 'INPUT_ERROR'
    assert not (tmp_path / 'a').exists() and not (tmp_path / 'b').exists()


def test_overflowing_dtype_refuses_instead_of_storing_inf(tmp_path):
    huge = np.full((VOCAB, HIDDEN), 1e30, dtype=np.float32)
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), [
        ('token_embd.weight', (HIDDEN, VOCAB), 0, huge.tobytes()),
        _f32('output_norm.weight', (HIDDEN,))])
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out', dtype='f16')
    assert caught.value.code == 'DTYPE_NOT_REPRESENTABLE'


# ------------------------------------------------------------- sharding, naming


def test_a_shard_that_reads_back_wrongly_raises_and_writes_no_export_json(tmp_path, monkeypatch):
    """`SHARD_VERIFY_FAILED` must be reachable, not decorative.

    A corrupted shard is simulated by perturbing what the read-back returns. If the
    value comparison did not feed `problems`, this test would fail: the export would
    be reported `complete` with a silently wrong shard on disk.
    """
    import jdewitt.export_hf as module
    real_read = module._read_shard

    def lying_read(path):
        info, values = real_read(path)
        for key in values:
            values[key] = values[key] + 1.0
        return info, values

    monkeypatch.setattr(module, '_read_shard', lying_read)
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out', dtype='f32')
    assert caught.value.code == 'SHARD_VERIFY_FAILED'
    assert 'which must be exact' in str(caught.value)
    assert not (tmp_path / 'out' / 'export.json').exists()


def test_sharding_writes_an_index_and_every_shard_reads_back(tmp_path):
    from safetensors import safe_open
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    report = export_hf(src, tmp_path / 'out', max_shard_bytes=2048)
    assert len(report['hf']['shards']) > 1
    assert report['hf']['index'] is True
    assert report['verification']['tensors_checked'] == 11
    assert report['verification']['max_abs_error'] == 0.0
    index = json.loads((tmp_path / 'out' / 'model.safetensors.index.json').read_text())
    assert set(index['weight_map']) == EXPECTED_NAMES
    covered = set()
    for shard in report['hf']['shards']:
        with safe_open(str(tmp_path / 'out' / shard), framework='numpy') as handle:
            for key in handle.keys():
                assert index['weight_map'][key] == shard
                covered.add(key)
    assert covered == EXPECTED_NAMES
    assert not (tmp_path / 'out' / 'model.safetensors').exists()


def test_synthetic_architecture_is_declared_partial_never_loadable(tmp_path):
    src = _gguf(tmp_path / 'm.gguf',
                {'general.architecture': 'loopfixture', 'loopfixture.block_count': 1},
                [_f32('token_embd.weight', (VOCAB, HIDDEN)),
                 _f32('output_norm.weight', (HIDDEN,))])
    report = export_hf(src, tmp_path / 'out')
    assert report['config']['state'] == 'partial'
    assert report['config']['note'] and 'AutoConfig' in report['config']['note']
    assert json.loads((tmp_path / 'out' / 'config.json').read_text())['architectures'] == []
    assert any('AutoConfig will refuse' in line for line in report['next'])
    assert any('not a loadable HF model' in line for line in report['limits'])


# ------------------------------------------------------------------- tokenizers


def test_gpt2_vocabulary_is_rebuilt_and_vocab_size_is_checked(tmp_path):
    tokens = ['a', 'b', 'c', 'd', 'e', 'f']
    src = _gguf(tmp_path / 'm.gguf',
                _llama_meta(**{'tokenizer.ggml.model': 'gpt2',
                               'tokenizer.ggml.tokens': tokens,
                               'tokenizer.ggml.merges': ['a b', 'b c'],
                               'tokenizer.ggml.bos_token_id': 3}),
                _llama_tensors())
    report = export_hf(src, tmp_path / 'out')
    assert report['tokenizer']['status'] == 'written'
    assert report['tokenizer']['vocab_entries'] == VOCAB
    assert report['tokenizer']['merges'] == 2
    assert report['tokenizer']['special_tokens'] == ['bos_token']
    assert json.loads((tmp_path / 'out' / 'vocab.json').read_text()) == {
        'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4, 'f': 5}
    assert (tmp_path / 'out' / 'merges.txt').read_text() == '#version: 0.2\na b\nb c\n'
    config = json.loads((tmp_path / 'out' / 'tokenizer_config.json').read_text())
    assert config['tokenizer_class'] == 'GPT2Tokenizer'
    assert config['bos_token'] == 'd'
    assert config['model_max_length'] == 2048
    assert report['complete'] is True


def test_sentencepiece_vocabulary_is_reported_not_faked(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(**{'tokenizer.ggml.model': 'llama'}),
                _llama_tensors())
    report = export_hf(src, tmp_path / 'out')
    assert report['tokenizer']['status'] == 'not-written'
    assert report['tokenizer']['code'] == 'TOKENIZER_NOT_RECONSTRUCTIBLE'
    assert 'SentencePiece' in report['tokenizer']['reason']
    assert not (tmp_path / 'out' / 'tokenizer_config.json').exists()
    assert not (tmp_path / 'out' / 'vocab.json').exists()
    assert report['complete'] is False
    assert any('--tokenizer-from' in line for line in report['next'])


def test_supplied_tokenizer_with_the_wrong_vocab_refuses(tmp_path):
    source = tmp_path / 'tok'
    source.mkdir()
    (source / 'tokenizer.json').write_text(json.dumps({'model': {'vocab': {'x': 0}}}))
    (source / 'tokenizer_config.json').write_text('{}')
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out', tokenizer_from=source)
    assert caught.value.code == 'TOKENIZER_MISMATCH'
    assert not (tmp_path / 'out').exists()


def test_tokenizer_source_that_is_not_a_directory_refuses_without_a_directory(tmp_path):
    """The *other* TOKENIZER_SOURCE_MISSING raise — a path that is a file, not a dir."""
    not_a_dir = tmp_path / 'tokenizer-config.json'
    not_a_dir.write_text('{}')
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out', tokenizer_from=not_a_dir)
    assert caught.value.code == 'TOKENIZER_SOURCE_MISSING'
    assert 'is not a directory' in str(caught.value)
    assert not (tmp_path / 'out').exists()


def test_tokenizer_source_directory_without_a_tokenizer_file_refuses_without_a_directory(tmp_path):
    """A real directory holding no tokenizer file: refusals after `mkdir` must leave nothing."""
    source = tmp_path / 'tok'
    source.mkdir()
    (source / 'weights.safetensors').write_text('not a tokenizer')
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out', tokenizer_from=source)
    assert caught.value.code == 'TOKENIZER_SOURCE_MISSING'
    assert 'carries no tokenizer file' in str(caught.value)
    assert not (tmp_path / 'out').exists()


# ---------------------------------------- the refusal matrix: nothing left behind
#
# Every refusal the exporter can raise is listed here with the input that provokes
# it, and each one asserts the same two things: the typed code, and that the
# output directory does not exist afterwards. Parametrised rather than repeated,
# because the defect this replaced was a refusal path nobody had enumerated: five
# tests asserted `not out.exists()` and none of them routed a refusal through the
# tokenizer stage, which is exactly where `out.mkdir()` used to sit.
#
# `_make` receives tmp_path and returns (kwargs_for_export_hf, expected_code).
# `out` is always `<tmp_path>/out` except for the pre-existing case, which is the
# one refusal that MUST leave the directory alone.


def _tok_dir(tmp_path, name, files):
    path = tmp_path / name
    path.mkdir()
    for filename, payload in files.items():
        (path / filename).write_text(payload)
    return path


def _case_unmapped(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), [
        ('blk.0.attn_weird.weight', (HIDDEN, HIDDEN), 0,
         np.zeros((HIDDEN, HIDDEN), np.float32).tobytes())])
    return {'gguf': src, 'out': tmp_path / 'out'}, 'UNMAPPED_TENSOR'


def _case_fused(tmp_path):
    raw = np.zeros((HIDDEN, HIDDEN), np.float32).tobytes()
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), [
        ('blk.0.attn_q.weight', (HIDDEN, HIDDEN), 0, raw),
        ('blk.00.attn_q.weight', (HIDDEN, HIDDEN), 0, raw)])
    return {'gguf': src, 'out': tmp_path / 'out'}, 'FUSED_TENSOR'


def _case_incomplete_checkpoint(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), [_f32('token_embd.weight', (VOCAB, HIDDEN))])
    return {'gguf': src, 'out': tmp_path / 'out'}, 'INCOMPLETE_CHECKPOINT'


def _case_incomplete_config(tmp_path):
    """A llama absent a required hyperparameter and with no tensor to derive it from."""
    meta = _llama_meta(**{'llama.attention.head_count': None})
    tensors = [_f32('token_embd.weight', (VOCAB, HIDDEN)),
               _f32('output_norm.weight', (HIDDEN,))]
    src = _gguf(tmp_path / 'm.gguf', meta, tensors)
    return {'gguf': src, 'out': tmp_path / 'out'}, 'INCOMPLETE_CONFIG'


def _case_no_architecture(tmp_path):
    src = _gguf(tmp_path / 'n.gguf', {'general.name': 'nameless'}, _llama_tensors())
    return {'gguf': src, 'out': tmp_path / 'out'}, 'NO_ARCHITECTURE'


def _case_no_tensors(tmp_path):
    src = _gguf(tmp_path / 'empty.gguf', _llama_meta(), [])
    return {'gguf': src, 'out': tmp_path / 'out'}, 'NO_TENSORS'


def _case_bad_dtype(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    return {'gguf': src, 'out': tmp_path / 'out', 'dtype': 'int4'}, 'INPUT_ERROR'


def _case_bad_shard_bytes(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    return {'gguf': src, 'out': tmp_path / 'out', 'max_shard_bytes': 0}, 'INPUT_ERROR'


def _case_tokenizer_not_a_directory(tmp_path):
    path = tmp_path / 'tok.json'
    path.write_text('{}')
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    return {'gguf': src, 'out': tmp_path / 'out', 'tokenizer_from': path}, \
        'TOKENIZER_SOURCE_MISSING'


def _case_tokenizer_dir_missing(tmp_path):
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    return {'gguf': src, 'out': tmp_path / 'out',
            'tokenizer_from': tmp_path / 'no-such-dir'}, 'TOKENIZER_SOURCE_MISSING'


def _case_tokenizer_dir_empty(tmp_path):
    source = _tok_dir(tmp_path, 'tok', {'weights.safetensors': 'x'})
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    return {'gguf': src, 'out': tmp_path / 'out', 'tokenizer_from': source}, \
        'TOKENIZER_SOURCE_MISSING'


def _case_tokenizer_vocab_mismatch(tmp_path):
    source = _tok_dir(tmp_path, 'tok', {'tokenizer.json': json.dumps(
        {'model': {'vocab': {'a': 0, 'b': 1, 'c': 2}}})})
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    return {'gguf': src, 'out': tmp_path / 'out', 'tokenizer_from': source}, \
        'TOKENIZER_MISMATCH'


def _case_tokenizer_kv_mismatch(tmp_path):
    """The rebuilt (not copied) vocabulary disagreeing with the embedding count."""
    src = _gguf(tmp_path / 'm.gguf',
                _llama_meta(**{'tokenizer.ggml.model': 'gpt2',
                               'tokenizer.ggml.tokens': ['a', 'b', 'c'],
                               'tokenizer.ggml.merges': ['a b']}),
                _llama_tensors())
    return {'gguf': src, 'out': tmp_path / 'out'}, 'TOKENIZER_MISMATCH'


def _case_overflow(tmp_path):
    huge = np.full((VOCAB, HIDDEN), 1e30, dtype=np.float32)
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), [
        ('token_embd.weight', (HIDDEN, VOCAB), 0, huge.tobytes()),
        _f32('output_norm.weight', (HIDDEN,))])
    return {'gguf': src, 'out': tmp_path / 'out', 'dtype': 'f16'}, \
        'DTYPE_NOT_REPRESENTABLE'


REFUSAL_CASES = {
    'unmapped-tensor': _case_unmapped,
    'fused-tensor': _case_fused,
    'incomplete-checkpoint': _case_incomplete_checkpoint,
    'incomplete-config': _case_incomplete_config,
    'no-architecture': _case_no_architecture,
    'no-tensors': _case_no_tensors,
    'bad-dtype': _case_bad_dtype,
    'bad-shard-bytes': _case_bad_shard_bytes,
    'tokenizer-not-a-directory': _case_tokenizer_not_a_directory,
    'tokenizer-dir-missing': _case_tokenizer_dir_missing,
    'tokenizer-dir-empty': _case_tokenizer_dir_empty,
    'tokenizer-vocab-mismatch': _case_tokenizer_vocab_mismatch,
    'tokenizer-kv-mismatch': _case_tokenizer_kv_mismatch,
    'dtype-overflow': _case_overflow,
}


@pytest.mark.parametrize('case', sorted(REFUSAL_CASES))
def test_every_refusal_leaves_no_output_directory(tmp_path, case):
    """Every refusal code -> its code raised AND `out/` absent, enumerated in one place.

    The defect this pins: `out.mkdir()` ran before the tokenizer checks, so a
    TOKENIZER_SOURCE_MISSING / TOKENIZER_MISMATCH refusal left an empty directory
    behind. Because `OUT_EXISTS` is checked first, the operator's corrected retry
    was then refused with OUT_EXISTS. One case per refusal path here means a new
    raise site added below the staging tree without cleanup is a test failure, not
    an operator's afternoon.
    """
    kwargs, expected = REFUSAL_CASES[case](tmp_path)
    out = kwargs['out']
    before = set(tmp_path.iterdir())
    with pytest.raises(ExportRefused) as caught:
        export_hf(**kwargs)
    assert caught.value.code == expected
    assert not out.exists(), f'{case}: {expected} left {out} behind'
    # The staging tree is a sibling of `out`, so a leak would show up here: only the
    # input files this case created may remain.
    assert set(tmp_path.iterdir()) == before, f'{case}: something survived the refusal'


@pytest.mark.parametrize('dtype', ['f32', 'f16', 'bf16'])
def test_no_failed_export_leaves_a_staging_directory_behind(tmp_path, dtype, monkeypatch):
    """A failure INSIDE the staged tree cleans the staging tree up too.

    Driven by a read-back that drops a key, which is a verify failure at every
    dtype (a perturbed *value* only fails at f32, where storage must be exact — see
    ``test_a_shard_that_reads_back_wrongly_raises_and_writes_no_export_json``).
    This is the refusal reached deepest in the write loop: every tensor encoded,
    every shard written. The staging directory is a sibling of `out`, so a leak
    would be visible next to it.
    """
    import jdewitt.export_hf as module
    real_read = module._read_shard

    def dropping_read(path):
        info, values = real_read(path)
        if values:
            values.pop(sorted(values)[0])
        return info, values

    monkeypatch.setattr(module, '_read_shard', dropping_read)
    (tmp_path / 'dest').mkdir()
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    out = tmp_path / 'dest' / 'model'
    before = set((tmp_path / 'dest').iterdir())
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, out, dtype=dtype)
    assert caught.value.code == 'SHARD_VERIFY_FAILED'
    assert not out.exists()
    assert set((tmp_path / 'dest').iterdir()) == before, 'a staging tree survived a refusal'


def test_a_refusal_does_not_create_the_missing_parent_of_out(tmp_path):
    """A refusal must leave no directory at all — including `out`'s absent parent."""
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(),
                [_f32('token_embd.weight', (VOCAB, HIDDEN))])
    out = tmp_path / 'deep' / 'nested' / 'out'
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, out)
    assert caught.value.code == 'INCOMPLETE_CHECKPOINT'
    assert not out.parent.exists()
    assert not (tmp_path / 'deep').exists()


def test_refusal_then_the_corrected_retry_exports(tmp_path):
    """The trap the challenger demonstrated: refuse, correct the flag, retry.

    Before the fix the first attempt left `out/` behind and the retry — the exact
    recovery the refusal message tells the operator to take — was refused with
    OUT_EXISTS. This test is the operator's path, not a re-statement of it: the two
    calls go through the same `export_hf`, with only `--tokenizer-from` corrected.
    """
    tokens = ['a', 'b', 'c', 'd', 'e', 'f']
    source = _tok_dir(tmp_path, 'tok', {'tokenizer.json': json.dumps(
        {'model': {'vocab': {token: index for index, token in enumerate(tokens)}}})})
    src = _gguf(tmp_path / 'm.gguf',
                _llama_meta(**{'tokenizer.ggml.model': 'gpt2',
                               'tokenizer.ggml.tokens': tokens,
                               'tokenizer.ggml.merges': ['a b']}),
                _llama_tensors())
    out = tmp_path / 'out'

    with pytest.raises(ExportRefused) as caught:
        export_hf(src, out, tokenizer_from=tmp_path / 'typo-not-a-directory')
    assert caught.value.code == 'TOKENIZER_SOURCE_MISSING'
    assert not out.exists()

    report = export_hf(src, out, tokenizer_from=source)
    assert report['tokenizer']['status'] == 'copied'
    assert report['complete'] is True
    assert (out / 'export.json').is_file()
    assert report['hf']['tensors'] == 11


def test_refusal_then_the_corrected_retry_exports_after_a_deep_failure(tmp_path, monkeypatch):
    """The same recovery for the deepest refusal: a shard that read back wrong."""
    import jdewitt.export_hf as module
    real_read = module._read_shard
    active = {'lie': True}

    def lying_then_honest(path):
        info, values = real_read(path)
        if active['lie']:
            for key in values:
                values[key] = values[key] + 1.0
        return info, values

    monkeypatch.setattr(module, '_read_shard', lying_then_honest)
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    out = tmp_path / 'out'
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, out)
    assert caught.value.code == 'SHARD_VERIFY_FAILED'
    assert not out.exists()
    active['lie'] = False  # the operator fixed the cause; the retry's read-back is honest
    report = export_hf(src, out)
    assert report['verification']['problems'] == []
    assert (out / 'export.json').is_file()


def test_a_published_directory_always_carries_its_export_json(tmp_path, monkeypatch):
    """`export.json` is written inside the staging tree, so its presence means success.

    Proven in both directions: a success publishes the report, and a failure anywhere
    inside the staging tree (the read-back that disagrees, the deepest refusal) leaves
    no directory at all — not a directory without a report. That is why "`out/`
    exists" and "the export succeeded" are now the same fact.
    """
    src = _gguf(tmp_path / 'm.gguf', _llama_meta(), _llama_tensors())
    good = tmp_path / 'good'
    export_hf(src, good)
    assert (good / 'export.json').is_file()
    assert json.loads((good / 'export.json').read_text())['schema'] == 'jdewitt-export-hf-v1'

    import jdewitt.export_hf as module
    real_read = module._read_shard

    def dropping_read(path):
        info, values = real_read(path)
        if values:
            values.pop(sorted(values)[0])
        return info, values

    monkeypatch.setattr(module, '_read_shard', dropping_read)
    failed = tmp_path / 'failed'
    with pytest.raises(ExportRefused):
        export_hf(src, failed)
    assert not failed.exists()


def test_the_decode_preflight_refuses_before_the_tokenizer_runs(tmp_path, monkeypatch):
    """`_check_types` must run BEFORE the tokenizer copy, not merely before publish.

    The staging tree made "no `out/` directory" true of every refusal, which means
    that assertion no longer distinguishes the preflight from the decode-time guard
    (both raise UNSUPPORTED_TENSOR_TYPE, with the same message — measured). The
    property the preflight actually holds is *ordering*: an undecodable artifact is
    refused before any tensor is decoded, encoded or copied, so the operator is not
    made to wait through a full pass before learning the artifact cannot be read.
    Pinned by a sentinel on the tokenizer, which is the first thing that writes.
    """
    import jdewitt.export_hf as module
    from jdewitt.quants import quantize_q8_1

    calls = []
    real_tokenizer = module._tokenizer

    def watched_tokenizer(*args, **kwargs):
        calls.append('tokenizer')
        return real_tokenizer(*args, **kwargs)

    monkeypatch.setattr(module, '_tokenizer', watched_tokenizer)
    source = (np.arange(64, dtype=np.float32) / 5.0) - 2.0
    blocks = quantize_q8_1(source).reshape(-1, 36)
    widened = np.zeros((blocks.shape[0], 40), dtype=np.uint8)
    widened[:, 0:4] = blocks[:, 0:4]
    widened[:, 8:40] = blocks[:, 4:36]
    src = _gguf(tmp_path / 'q81.gguf', {'general.architecture': 'loopfixture'},
                [('blk.0.attn_q.weight', (64, 1), 9, widened.tobytes())])
    with pytest.raises(ExportRefused) as caught:
        export_hf(src, tmp_path / 'out')
    assert caught.value.code == 'UNSUPPORTED_TENSOR_TYPE'
    assert 'Q8_1' in str(caught.value)
    assert calls == [], 'the preflight must refuse before the tokenizer is touched'
    assert not (tmp_path / 'out').exists()


# ------------------------------------------------------------- error-code wiring


def test_refusal_class_carries_its_own_code():
    refusal = ExportRefused('UNMAPPED_TENSOR', 'x')
    assert refusal.code == 'UNMAPPED_TENSOR'
    assert isinstance(refusal, ValueError)
    assert str(refusal).startswith('UNMAPPED_TENSOR: ')


def test_error_code_envelope_carries_the_specific_refusal_code():
    """``errors.py`` registers ``ExportRefused`` (M5), so the envelope is the code.

    While the class was module-local it fell through to ``INPUT_ERROR``; a caller
    can now branch on OUT_EXISTS / UNMAPPED_TENSOR / ... instead of parsing prose.
    """
    assert error_code(ExportRefused('OUT_EXISTS', 'x')) == 'OUT_EXISTS'
    assert error_code(ExportRefused('UNMAPPED_TENSOR', 'x')) == 'UNMAPPED_TENSOR'


# ------------------------------------------------------------------ processor files
#
# OBLITERATUS #585: a multimodal checkpoint exported WITHOUT its processor config
# is a directory vLLM refuses ("Can't load image processor"). The exporter now
# copies preprocessor_config.json / video_preprocessor_config.json /
# processor_config.json from the source checkpoint, records every one in
# export.json, and refuses a multimodal export that would omit the required file.
# A text-only source gains nothing and its export.json keeps its old key set.

def _multimodal_gguf(path, **meta_overrides):
    """The llama-shaped fixture under a vision architecture (qwen2vl)."""
    meta = _llama_meta(**{'general.architecture': 'qwen2vl', **meta_overrides})
    return _gguf(path, meta, _llama_tensors())


def _processor_dir(path, files):
    path.mkdir()
    for name, document in files.items():
        (path / name).write_text(json.dumps(document))
    return path


def test_text_only_export_has_no_processor_block_and_copies_nothing(tmp_path):
    source = _gguf(tmp_path / 'text.gguf', _llama_meta(), _llama_tensors())
    out = tmp_path / 'text-export'
    report = export_hf(source, out)
    assert 'processor' not in report
    assert not (out / 'preprocessor_config.json').exists()
    # and an explicit processor source on a text model is copied, but does not
    # pretend the model became multimodal
    processors = _processor_dir(tmp_path / 'proc-text', {'preprocessor_config.json': {'image_size': 32}})
    out2 = tmp_path / 'text-export-2'
    report2 = export_hf(source, out2, processor_from=processors)
    assert report2['processor']['multimodal'] is False
    assert report2['processor']['copied'] == ['preprocessor_config.json']
    assert (out2 / 'preprocessor_config.json').is_file()


def test_multimodal_export_without_processor_refuses_before_writing(tmp_path):
    source = _multimodal_gguf(tmp_path / 'vision.gguf')
    out = tmp_path / 'vision-export'
    with pytest.raises(ExportRefused) as caught:
        export_hf(source, out)
    assert caught.value.code == 'PROCESSOR_FILES_MISSING'
    assert 'preprocessor_config.json' in str(caught.value)
    assert not out.exists(), 'a refused multimodal export must leave no directory'
    assert not list(tmp_path.glob('.*staging*')), 'a refused export left a staging tree'


def test_multimodal_export_copies_every_present_processor_file(tmp_path):
    source = _multimodal_gguf(tmp_path / 'vision.gguf')
    processors = _processor_dir(tmp_path / 'source-hf', {
        'preprocessor_config.json': {'image_size': 32, 'patch_size': 4},
        'video_preprocessor_config.json': {'num_frames': 8},
        'processor_config.json': {'processor_class': 'Qwen2VLProcessor'},
    })
    out = tmp_path / 'vision-export'
    report = export_hf(source, out, processor_from=processors)
    block = report['processor']
    assert block['status'] == 'copied' and block['multimodal'] is True
    assert block['detected_by'], 'a multimodal export must name its evidence'
    assert set(block['copied']) == {'preprocessor_config.json',
                                    'video_preprocessor_config.json',
                                    'processor_config.json'}
    assert block['missing'] == []
    for name in block['copied']:
        assert (out / name).read_bytes() == (processors / name).read_bytes()
    persisted = json.loads((out / 'export.json').read_text())
    assert persisted['processor']['copied'] == block['copied']


def test_processor_from_tokenizer_directory_is_used_when_it_carries_them(tmp_path):
    """The source checkpoint is usually the --tokenizer-from directory."""
    source = _multimodal_gguf(tmp_path / 'vision.gguf')
    checkpoint = _processor_dir(tmp_path / 'source-checkpoint', {
        'preprocessor_config.json': {'image_size': 32},
        'tokenizer_config.json': {'tokenizer_class': 'Qwen2Tokenizer'},
    })
    out = tmp_path / 'vision-export'
    report = export_hf(source, out, tokenizer_from=checkpoint)
    assert report['processor']['source'] == str(checkpoint.resolve())
    assert report['processor']['copied'] == ['preprocessor_config.json']
    assert (out / 'preprocessor_config.json').is_file()


def test_a_processor_source_that_carries_none_refuses(tmp_path):
    source = _multimodal_gguf(tmp_path / 'vision.gguf')
    empty = tmp_path / 'empty-checkpoint'
    empty.mkdir()
    with pytest.raises(ExportRefused) as caught:
        export_hf(source, tmp_path / 'vision-export', processor_from=empty)
    assert caught.value.code == 'PROCESSOR_SOURCE_MISSING'
    assert not (tmp_path / 'vision-export').exists()


def test_an_unparseable_processor_file_refuses(tmp_path):
    source = _multimodal_gguf(tmp_path / 'vision.gguf')
    processors = _processor_dir(tmp_path / 'source-hf', {'preprocessor_config.json': {'ok': True}})
    (processors / 'processor_config.json').write_text('{not json')
    with pytest.raises(ExportRefused) as caught:
        export_hf(source, tmp_path / 'vision-export', processor_from=processors)
    assert caught.value.code == 'PROCESSOR_FILES_INVALID'
    assert not (tmp_path / 'vision-export').exists()


def test_detection_is_positive_evidence_not_a_family_name(tmp_path):
    """A text-only build of a multimodal family must NOT be refused."""
    meta = _llama_meta(**{'general.architecture': 'gemma3'})
    source = _gguf(tmp_path / 'gemma-text.gguf', meta, _llama_tensors())
    report = export_hf(source, tmp_path / 'gemma-export')
    assert 'processor' not in report

    meta = _llama_meta(**{'general.architecture': 'gemma3', 'clip.has_vision_encoder': True})
    source = _gguf(tmp_path / 'gemma-vision.gguf', meta, _llama_tensors())
    with pytest.raises(ExportRefused) as caught:
        export_hf(source, tmp_path / 'gemma-vision-export')
    assert caught.value.code == 'PROCESSOR_FILES_MISSING'
