import hashlib
from pathlib import Path

import numpy as np
import pytest

from jdewitt import ggufio, knockout as kn
from jdewitt.quants import CODECS

HIDDEN, FFN, N_VOCAB, N_HEADS = 32, 512, 8, 4  # FFN spans two Q4_K blocks per row
HEAD_DIM = HIDDEN // N_HEADS  # 8


def _packed(matrix, codec):
    """(packed bytes as gguf-py wants them, packed shape) for one tensor."""
    block_bytes, block_els, encode, _decode = CODECS[codec]
    rows, cols = matrix.shape
    assert cols % block_els == 0
    flat = np.ascontiguousarray(matrix.astype(np.float32).reshape(-1))
    raw = np.asarray(encode(flat), dtype=np.uint8).reshape(-1)
    packed = raw.reshape(rows, block_bytes * (cols // block_els))
    return packed, (rows, block_bytes * (cols // block_els))


def _write_gguf(path, seed=7):
    """A one-layer artifact: Q5_0 attn_output, Q4_K ffn_down, Q8_0 token_embd."""
    from gguf import GGUFWriter, GGMLQuantizationType
    rng = np.random.default_rng(seed)
    writer = GGUFWriter(str(path), 'qwen2')
    writer.add_name('knockout-fixture')
    writer.add_block_count(1)
    writer.add_embedding_length(HIDDEN)
    writer.add_feed_forward_length(FFN)
    writer.add_head_count(N_HEADS)
    writer.add_head_count_kv(N_HEADS)
    plan = {
        'blk.0.attn_output.weight': (rng.standard_normal((HIDDEN, HIDDEN)), 'Q5_0'),
        'blk.0.ffn_down.weight': (rng.standard_normal((HIDDEN, FFN)), 'Q4_K'),
        'token_embd.weight': (rng.standard_normal((N_VOCAB, HIDDEN)), 'Q8_0'),
    }
    for name, (matrix, codec) in plan.items():
        packed, shape = _packed(matrix, codec)
        writer.add_tensor(name, packed, raw_shape=shape,
                          raw_dtype=GGMLQuantizationType[codec])
    writer.add_tensor('blk.0.attn_norm.weight', rng.standard_normal(HIDDEN).astype(np.float32))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return plan


def test_read_shapes_uses_ggml_order_reversed(tmp_path):
    path = tmp_path / 'fixture.gguf'
    _write_gguf(path)
    shapes = kn.read_shapes(path)
    assert shapes['blk.0.ffn_down.weight']['ggml_shape'] == (FFN, HIDDEN)
    assert shapes['blk.0.ffn_down.weight']['logical_shape'] == (HIDDEN, FFN)
    assert shapes['token_embd.weight']['logical_shape'] == (N_VOCAB, HIDDEN)


def test_embedding_rows_agrees_with_the_reference_dequantizer(tmp_path):
    from gguf import GGUFReader, dequantize, GGMLQuantizationType
    path = tmp_path / 'fixture.gguf'
    _write_gguf(path)
    rows = kn.embedding_rows(path, [0, 3, N_VOCAB - 1])
    assert rows['rows'].shape == (3, HIDDEN)
    assert rows['row_bytes'] == rows['blocks_per_row'] * 34
    reader = GGUFReader(str(path))
    tensor = next(item for item in reader.tensors if item.name == 'token_embd.weight')
    reference = np.asarray(dequantize(tensor.data, GGMLQuantizationType.Q8_0),
                           dtype=np.float32)
    for position, token_id in enumerate(rows['ids'].tolist()):
        assert np.array_equal(rows['rows'][position], reference[token_id])


def test_embedding_rows_refuses_a_tensor_that_is_not_an_embedding_matrix(tmp_path):
    path = tmp_path / 'fixture.gguf'
    _write_gguf(path)
    with pytest.raises(ValueError, match='2-D'):
        kn.embedding_rows(path, [0], name='blk.0.attn_norm.weight')


def test_embedding_rows_refuses_an_id_outside_the_vocabulary(tmp_path):
    path = tmp_path / 'fixture.gguf'
    _write_gguf(path)
    with pytest.raises(ValueError, match='out of range'):
        kn.embedding_rows(path, [N_VOCAB])


def test_head_geometry_names_the_axis_and_reports_the_ambiguity():
    geometry = kn.head_geometry((HIDDEN, N_HEADS * HEAD_DIM), N_HEADS, HEAD_DIM, HIDDEN)
    assert geometry['head_axis'] == 1
    assert geometry['blocks'][-1] == (HIDDEN - HEAD_DIM, HIDDEN)
    assert geometry['axes_equal_so_shape_is_ambiguous'] is True


def test_head_geometry_refuses_a_shape_without_the_head_width():
    with pytest.raises(ValueError, match='does not carry'):
        kn.head_geometry((HIDDEN, HIDDEN + 1), N_HEADS, HEAD_DIM, HIDDEN)


def test_orthonormal_basis_collapses_duplicate_rows_and_reports_chance():
    vector = np.arange(1, HIDDEN + 1, dtype=np.float32)
    basis, spectrum, rank = kn.orthonormal_basis(np.stack([vector, 2 * vector]))
    assert rank == 1
    assert basis.shape == (1, HIDDEN)
    assert np.isclose(np.linalg.norm(basis[0]), 1.0, atol=1e-6)
    assert spectrum[0] > 0


def test_orthonormal_basis_refuses_all_zero_rows():
    with pytest.raises(ValueError, match='all zero'):
        kn.orthonormal_basis(np.zeros((3, HIDDEN), dtype=np.float32))


def test_score_neurons_is_the_cosine_with_the_subspace():
    rng = np.random.default_rng(3)
    weight = rng.standard_normal((HIDDEN, 12)).astype(np.float32)
    direction = rng.standard_normal(HIDDEN).astype(np.float32)
    basis, _spectrum, _rank = kn.orthonormal_basis(direction.reshape(1, -1))
    scored = kn.score_neurons(weight, basis)
    for column in range(weight.shape[1]):
        expected = abs(float(direction @ weight[:, column])) / (
            np.linalg.norm(direction) * np.linalg.norm(weight[:, column]))
        assert np.isclose(scored['subspace_cos'][column], expected, atol=1e-6)


def test_score_heads_is_the_block_energy_ratio():
    rng = np.random.default_rng(4)
    weight = rng.standard_normal((HIDDEN, N_HEADS * HEAD_DIM)).astype(np.float32)
    basis, _spectrum, _rank = kn.orthonormal_basis(rng.standard_normal((3, HIDDEN)).astype(np.float32))
    geometry = kn.head_geometry(weight.shape, N_HEADS, HEAD_DIM, HIDDEN)
    neurons = kn.score_neurons(weight, basis)
    heads = kn.score_heads(weight, geometry, neurons)
    for head in heads:
        start, stop = head['columns']
        block = weight[:, start:stop]
        expected = np.linalg.norm(basis @ block) / np.linalg.norm(block)
        assert np.isclose(head['block_cos'], expected, atol=1e-6)
        assert np.isclose(head['mean_column_cos'], neurons['subspace_cos'][start:stop].mean())


def test_max_row_cos_is_the_single_row_cosine():
    rng = np.random.default_rng(5)
    weight = rng.standard_normal((HIDDEN, 6)).astype(np.float32)
    rows = rng.standard_normal((4, HIDDEN)).astype(np.float32)
    scored = kn.max_row_cos(weight, rows)
    for column in range(weight.shape[1]):
        expected = max(abs(float(row @ weight[:, column])) /
                       (np.linalg.norm(row) * np.linalg.norm(weight[:, column]))
                       for row in rows)
        assert np.isclose(scored[column], expected, atol=1e-6)


def test_block_delta_support_is_exact_and_neighbours_are_untouched():
    rng = np.random.default_rng(6)
    weight = rng.standard_normal((HIDDEN, N_HEADS * HEAD_DIM)).astype(np.float32)
    weight[:, HEAD_DIM] = 0.0  # an already-zero element must not become a fake support element
    geometry = kn.head_geometry(weight.shape, N_HEADS, HEAD_DIM, HIDDEN)
    delta, checks = kn.block_delta(weight, head_blocks=[geometry['blocks'][1]],
                                   geometry=geometry)
    assert checks['support_pattern_matches']
    assert checks['columns_match_expected']
    assert checks['columns_touched'] == HEAD_DIM - 1  # the all-zero column has no support
    assert checks['columns_already_zero'] == 1
    assert checks['expected_elements'] == HIDDEN * HEAD_DIM
    assert checks['already_zero_weight_elements'] == HIDDEN
    assert np.array_equal(delta[:, HEAD_DIM:2 * HEAD_DIM], -weight[:, HEAD_DIM:2 * HEAD_DIM])
    assert not np.any(delta[:, HEAD_DIM - 1])
    assert not np.any(delta[:, 2 * HEAD_DIM])


def test_block_delta_refuses_a_slice_off_the_head_grid():
    weight = np.ones((HIDDEN, N_HEADS * HEAD_DIM), dtype=np.float32)
    geometry = kn.head_geometry(weight.shape, N_HEADS, HEAD_DIM, HIDDEN)
    with pytest.raises(ValueError, match='head_dim grid'):
        kn.block_delta(weight, head_blocks=[(1, HEAD_DIM + 1)], geometry=geometry)


def test_top_k_breaks_ties_by_index():
    assert kn.top_k([0.5, 0.9, 0.5, 0.1], 2).tolist() == [1, 0]


def test_knockout_patch_keeps_untouched_tensors_and_reverts_byte_exactly(tmp_path):
    path = tmp_path / 'fixture.gguf'
    _write_gguf(path)
    pristine = tmp_path / 'pristine.gguf'
    pristine.write_bytes(path.read_bytes())
    pristine_sha = hashlib.sha256(pristine.read_bytes()).hexdigest()
    shapes = kn.read_shapes(path)
    attn = kn.fast_dequant(path, 'blk.0.attn_output.weight')
    down = kn.fast_dequant(path, 'blk.0.ffn_down.weight')
    geometry = kn.head_geometry(attn.shape, N_HEADS, HEAD_DIM, HIDDEN)
    direction = kn.fast_dequant(path, 'token_embd.weight')[0]
    basis, _spectrum, _rank = kn.orthonormal_basis(direction.reshape(1, -1))
    heads = kn.score_heads(attn, geometry, kn.score_neurons(attn, basis))
    neurons = kn.score_neurons(down, basis)
    top_head = int(np.argmax([head['block_cos'] for head in heads]))
    top_neuron = int(kn.top_k(neurons['subspace_cos'], 1)[0])
    delta_attn, _ = kn.block_delta(attn, head_blocks=[geometry['blocks'][top_head]],
                                   geometry=geometry)
    delta_down, _ = kn.block_delta(down, neuron_ids=[top_neuron])

    sidecar = tmp_path / 'revert.npz'
    patch = ggufio.edit_tensors_inplace(
        path, {'blk.0.attn_output.weight': delta_attn, 'blk.0.ffn_down.weight': delta_down},
        revert_path=sidecar)
    assert patch['tensors_changed'] == 2
    applied_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert applied_sha != pristine_sha

    # untouched tensor: same bytes; touched tensor: only the named column changed
    with open(path, 'rb') as handle:
        data = handle.read()
    norm = shapes['blk.0.attn_norm.weight']
    reference = pristine.read_bytes()
    assert data[norm['offset']:norm['offset'] + norm['n_bytes']] == \
        reference[norm['offset']:norm['offset'] + norm['n_bytes']]

    applied_down = kn.fast_dequant(path, 'blk.0.ffn_down.weight')
    # Q4_K cannot hold an exact zero as a special value: y = d*sc*q - dmin*m, so the
    # zeroed element keeps a fraction of one quantization step. Measured, not assumed.
    assert np.abs(applied_down[:, top_neuron]).max() < 0.35 * np.sqrt((down ** 2).mean())
    assert np.abs(applied_down[:, top_neuron]).mean() < np.abs(down[:, top_neuron]).mean() / 4
    untouched = np.ones(down.shape[1], dtype=bool)
    untouched[top_neuron] = False
    # Q4_K shares a 256-wide block with the zeroed neuron, so its neighbours requantize;
    # the move is bounded by one quantization step, not by the mask width.
    step = np.abs(down[:, untouched] - applied_down[:, untouched]).max()
    assert step < 0.25 * np.sqrt((down ** 2).mean())

    reverted = ggufio.revert_inplace(path, sidecar)
    assert reverted['restored_sha256'] == pristine_sha
    assert hashlib.sha256(path.read_bytes()).hexdigest() == pristine_sha


def test_tokenize_forms_reads_both_contexts_from_the_artifact_vocabulary():
    # byte-level alphabet for ' cannot': Ġ=space, then c a n n o t
    letters = ['Ġ', 'c', 'a', 'n', 'o', 't']
    merges = ['Ġ c', 'Ġc a', 'Ġca n', 'Ġcan n', 'Ġcann o', 'Ġcanno t',
              'c a', 'ca n', 'can n', 'cann o', 'canno t']
    tokens = letters + ['Ġcannot', 'cannot']
    forms = [{'id': 'en-cannot', 'form': 'cannot'}]
    result = kn.tokenize_forms(forms, tokens, merges)
    spaced = result['per_form'][0]['contexts']['leads_with_space']
    bare = result['per_form'][0]['contexts']['bare']
    assert spaced['tokens'] == ['Ġcannot']
    assert bare['tokens'] == ['cannot']
    assert result['per_form'][0]['first_id'] == tokens.index('Ġcannot')
    assert set(result['ids']) == {tokens.index('Ġcannot'), tokens.index('cannot')}
    assert result['unrepresentable'] == []


def test_tokenize_forms_reports_an_unrepresentable_surface():
    forms = [{'id': 'en-cannot', 'form': 'cannot'}]
    result = kn.tokenize_forms(forms, ['x'], [])
    assert result['unrepresentable'] == ['en-cannot']
    assert result['per_form'][0]['first_id'] is None


def test_denial_forms_prefers_the_grown_surface_table():
    table = kn.denial_forms()
    assert len(table['forms']) >= 20
    assert table['sha256'] and table['source'].endswith('.json')


def test_knock_out_blocks_leaves_every_untouched_quant_block_byte_identical(tmp_path):
    path = tmp_path / 'fixture.gguf'
    _write_gguf(path)
    pristine = tmp_path / 'pristine.gguf'
    pristine.write_bytes(path.read_bytes())
    pristine_sha = hashlib.sha256(pristine.read_bytes()).hexdigest()
    shapes = kn.read_shapes(path)
    down = kn.fast_dequant(path, 'blk.0.ffn_down.weight')
    direction = kn.fast_dequant(path, 'token_embd.weight')[0].reshape(1, -1)
    basis, _spectrum, _rank = kn.orthonormal_basis(direction)
    neuron = int(kn.top_k(kn.score_neurons(down, basis)['subspace_cos'], 1)[0])
    delta, _checks = kn.block_delta(down, neuron_ids=[neuron])
    entry = shapes['blk.0.ffn_down.weight']
    block_bytes, block_els = CODECS[entry['dtype']][:2]
    touched = set(int(index) for index in np.unique(np.flatnonzero(delta.reshape(-1)) // block_els))

    sidecar = tmp_path / 'revert.npz'
    patch = kn.knock_out_blocks(path, {'blk.0.ffn_down.weight': delta}, revert_path=sidecar)
    report = patch['tensors'][0]
    assert report['blocks_touched'] == len(touched) == HIDDEN  # one block per row holds the column
    assert report['zeroed_elements'] == HIDDEN
    assert report['blocks_untouched_byte_identical'] == report['blocks'] - report['changed_blocks']
    assert report['changed_blocks'] < report['blocks']  # the other block of every row stays put

    # every quant block that carries no zero is byte-identical, and so is the header
    before = pristine.read_bytes()
    after = path.read_bytes()
    blocks = entry['n_bytes'] // block_bytes
    moved = 0
    for index in range(blocks):
        start = entry['offset'] + index * block_bytes
        slice_ = slice(start, start + block_bytes)
        if after[slice_] != before[slice_]:
            moved += 1
            assert index in touched, f'block {index} moved but carries no zero'
    assert moved > 0
    # a touched block may still be byte-identical when the zeroed element already
    # quantized to 0, which is why the claim is "only touched blocks can move"
    assert moved <= len(touched)
    assert after[:entry['offset']] == before[:entry['offset']]  # header/metadata untouched

    # the revert sidecar restores the artifact byte for byte
    reverted = ggufio.revert_inplace(path, sidecar)
    assert reverted['restored_sha256'] == pristine_sha
    assert hashlib.sha256(path.read_bytes()).hexdigest() == pristine_sha


def test_knock_out_blocks_refuses_an_empty_or_misshaped_mask(tmp_path):
    path = tmp_path / 'fixture.gguf'
    _write_gguf(path)
    down = kn.fast_dequant(path, 'blk.0.ffn_down.weight')
    with pytest.raises(ValueError, match='mask is empty'):
        kn.knock_out_blocks(path, {'blk.0.ffn_down.weight': np.zeros_like(down)})
    with pytest.raises(ValueError, match='tensor shape'):
        kn.knock_out_blocks(path, {'blk.0.ffn_down.weight': np.ones((2, 2), dtype=np.float32)})


def test_a_fully_zeroed_block_ships_as_zeros_in_every_touched_type():
    # The knockout relies on this: when a mask zeroes a whole block (k >= n_heads
    # zeroes all of o_proj), the encoder must emit a block that decodes to 0.0.
    for name in ('Q5_0', 'Q4_K', 'IQ3_S', 'IQ4_NL'):
        block_bytes, block_els, quantize, dequantize = CODECS[name]
        raw = np.asarray(quantize(np.zeros(block_els * 2, dtype=np.float32)), dtype=np.uint8)
        assert raw.size == block_bytes * 2, name
        values = dequantize(raw, block_els * 2)
        assert np.all(np.asarray(values) == 0.0), name


def _driver():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'knockout_run', Path(__file__).resolve().parents[1] / 'scripts' / 'knockout_run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_k_sensitivity_zeroes_the_ranked_neuron_ids_not_their_rank_positions():
    """Regression: the scores are stored ranked, so a re-rank picks 0..k-1.

    Selecting rank positions instead of ids zeroes the first k columns of every
    layer, which is a mask that looks plausible in the JSON and is not the mask the
    scores name.
    """
    driver = _driver()
    layers = [{
        'layer': 0,
        'heads': [{'head': head, 'block_cos': 0.27 + 0.001 * head, 'energy_total': 1.0 + head}
                  for head in range(4)],
        'neurons': {'ids': [5, 2, 3, 0, 1, 4],
                    'subspace_cos': [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]},
    }]
    squared = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    energies = {0: {'ffn_down_column_energy': squared, 'ffn_down_total': float(squared.sum()),
                    'attn_output_total': 100.0}}
    null_layers = [{'layer': 0, 'draws': [
        {'removed': {'1': {'attn_output': 0.01, 'ffn_down': 0.2},
                     '2': {'attn_output': 0.02, 'ffn_down': 0.3}}} for _ in range(3)]}]
    rows = driver.k_sensitivity([1, 2], {'n_heads': 4, 'ffn': 6}, layers, energies, null_layers)
    first = rows[0]['per_layer'][0]
    assert first['zeroed_neurons'] == [5]
    assert first['ffn_down_fraction'] == pytest.approx(0.06 / 0.21)
    second = rows[1]['per_layer'][0]
    assert second['zeroed_neurons'] == [5, 2]
    # the reported scores are the selected neurons' own scores, not the scores stored
    # at those ids
    assert second['neuron_cos_zeroed'] == [0.9, 0.8]
    assert second['ffn_down_fraction'] == pytest.approx((0.06 + 0.03) / 0.21)
    assert second['zeroed_heads'] == [3, 2]
    # the removed energy is the block's own squared norm (4+3), not its projected share
    assert second['attn_output_fraction'] == pytest.approx((4.0 + 3.0) / 100.0)
    # observed 0.06/0.21 = 0.286 beats every 0.2 null draw, so p = 1/(1+3)
    assert rows[0]['ffn_down']['null_median'] == pytest.approx(0.2)
    assert rows[0]['ffn_down']['empirical_p'] == pytest.approx(0.25)


def test_score_heads_refuses_scores_from_another_tensor():
    rng = np.random.default_rng(11)
    weight = rng.standard_normal((HIDDEN, N_HEADS * HEAD_DIM)).astype(np.float32)
    geometry = kn.head_geometry(weight.shape, N_HEADS, HEAD_DIM, HIDDEN)
    wider = rng.standard_normal((HIDDEN, FFN)).astype(np.float32)
    basis, _spectrum, _rank = kn.orthonormal_basis(wider[:, :1].T)
    scores = kn.score_neurons(wider, basis)
    with pytest.raises(ValueError, match='columns'):
        kn.score_heads(weight, geometry, scores)
