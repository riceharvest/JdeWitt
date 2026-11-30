"""The bias-projection rule is ONE shared implementation, used by every writer.

A residual-write projection edits ``W`` in ``x -> Wx + b``. Removing a direction from
``W`` while leaving ``b`` untouched puts that direction straight back: the layer still
carries ``a^T b`` along ``a`` no matter how clean ``W`` is. So every writer that strips
a direction from a ``*.weight`` must strip it from the sibling ``blk.N.X.bias`` with
the same axis -- the copy path, the in-place path and the rewrite path alike.

These tests use the rule directly (``sibling_bias_edits``) and then drive each real
writer over a fixture built in the test, so a writer that grows its own inline copy
of the rule is visible here rather than at merge time.
"""
import hashlib
import numpy as np
import pytest

from jdewitt.ggufio import (dequantize_tensor, edit_tensors, project_tensors_inplace,
                            reader_logical_shapes, sibling_bias_edits, write_gguf)
from jdewitt.quants import type_id_for_name

WEIGHT = 'blk.0.attn_output.weight'
BIAS = 'blk.0.attn_output.bias'
PLAIN = 'blk.0.attn_q.weight'
OTHER = 'blk.1.attn_output.weight'


def unit(seed, width):
    vec = np.random.default_rng(seed).standard_normal(width)
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def basis(seed, width, rank):
    """A [rank, width] orthonormal basis."""
    a = np.linalg.qr(np.random.default_rng(seed).standard_normal((width, rank)))[0]
    return np.ascontiguousarray(a.T.astype(np.float32))


def make_gguf(path, *, width=32, with_bias=True, bias_type='F32'):
    """A two-layer fixture: layer 0 is a residual write (weight [+ bias]), layer 1 is not."""
    rng = np.random.default_rng(7)
    weight = rng.standard_normal((width, width)).astype(np.float32)
    other = rng.standard_normal((width, width)).astype(np.float32)
    tensors = [(WEIGHT, [width, width], type_id_for_name('F32'),
                np.ascontiguousarray(weight).tobytes()),
               (PLAIN, [width, width], type_id_for_name('F32'),
                np.ascontiguousarray(weight * 0.5).tobytes()),
               (OTHER, [width, width], type_id_for_name('F32'),
                np.ascontiguousarray(other).tobytes())]
    if with_bias:
        bias = rng.standard_normal(width).astype(np.float32)
        if bias_type == 'Q8_0':
            from jdewitt.quants import quantize_q8_0
            payload = np.ascontiguousarray(quantize_q8_0(bias)).tobytes()
        else:
            payload = np.ascontiguousarray(bias).tobytes()
        tensors.insert(1, (BIAS, [width], type_id_for_name(bias_type), payload))
    write_gguf(path, {'general.architecture': 'biasfix', 'general.name': 'biasfix'}, tensors)
    return path


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


# ------------------------------------------------------------------ the shared rule

def test_sibling_bias_edits_projects_a_bias_beside_an_output_space_weight(tmp_path):
    src = make_gguf(tmp_path / 'f.gguf')
    from gguf import GGUFReader
    shapes = reader_logical_shapes(GGUFReader(str(src)))
    axis = unit(1, 32)
    extra = sibling_bias_edits(shapes, {WEIGHT: (axis, 'output')})
    assert list(extra) == [BIAS]
    returned_axis, space = extra[BIAS]
    assert space == 'output'
    assert np.array_equal(returned_axis, axis)


def test_a_layer_without_a_bias_gets_no_synthetic_edit(tmp_path):
    """No bias in the file means nothing to project -- and no entry invented for it.

    ``blk.1`` has a weight and no bias; ``blk.0.attn_q`` likewise. A rule that
    returned a name the artifact does not carry would turn a clean merge into a
    'no tensor' refusal.
    """
    src = make_gguf(tmp_path / 'f.gguf', with_bias=False)
    from gguf import GGUFReader
    shapes = reader_logical_shapes(GGUFReader(str(src)))
    extra = sibling_bias_edits(shapes, {WEIGHT: (unit(1, 32), 'output'),
                                        OTHER: (unit(2, 32), 'output')})
    assert extra == {}


def test_input_space_and_non_weight_edits_do_not_touch_a_bias(tmp_path):
    """Only output-space projections of a *.weight extend onto the bias.

    An input-space axis lives on the module input, so ``b`` is not in its space; a
    bias named by the caller keeps the caller's edit rather than being overwritten.
    """
    src = make_gguf(tmp_path / 'f.gguf')
    from gguf import GGUFReader
    shapes = reader_logical_shapes(GGUFReader(str(src)))
    axis = unit(1, 32)
    assert sibling_bias_edits(shapes, {WEIGHT: (axis, 'input')}) == {}
    assert sibling_bias_edits(shapes, {PLAIN: (axis, 'output')}) == {}
    # An explicit delta is not a projection: there is no axis to reuse.
    assert sibling_bias_edits(shapes, {WEIGHT: np.zeros((32, 32), np.float32)}) == {}
    # A bias the caller already named keeps the caller's own edit.
    caller = (unit(9, 32), 'output')
    assert sibling_bias_edits(shapes, {WEIGHT: (axis, 'output'), BIAS: caller}) == {}


def test_a_bias_outside_the_axis_space_refuses(tmp_path):
    """A bias that exists but is not the axis width is a mismatch, not a skip."""
    src = make_gguf(tmp_path / 'f.gguf', width=32)
    from gguf import GGUFReader
    shapes = dict(reader_logical_shapes(GGUFReader(str(src))))
    shapes[BIAS] = (7,)
    with pytest.raises(ValueError, match='does not match the removal axis width'):
        sibling_bias_edits(shapes, {WEIGHT: (unit(1, 32), 'output')})


def test_a_non_vector_bias_refuses(tmp_path):
    """A 'bias' with more than one dimension cannot take the weight's axis."""
    src = make_gguf(tmp_path / 'f.gguf')
    from gguf import GGUFReader
    shapes = dict(reader_logical_shapes(GGUFReader(str(src))))
    shapes[BIAS] = (8, 4)
    with pytest.raises(ValueError, match='must be a vector'):
        sibling_bias_edits(shapes, {WEIGHT: (unit(1, 32), 'output')})


# ------------------------------------------------------------- the in-place writer

def test_inplace_writer_projects_the_sibling_bias_and_leaves_the_rest(tmp_path):
    src = make_gguf(tmp_path / 'f.gguf')
    axis = unit(3, 32)
    bias_before = dequantize_tensor(str(src), BIAS)
    untouched_before = dequantize_tensor(str(src), PLAIN)
    other_before = dequantize_tensor(str(src), OTHER)
    expected = float(axis @ bias_before)
    assert abs(expected) > 0.1, 'fixture bias already orthogonal: nothing to prove'

    report = project_tensors_inplace(str(src), {WEIGHT: (axis, 'output')},
                                     revert_path=str(src) + '.revert.npz')
    planned = [row['tensor'] for row in report['tensors']]
    assert planned == [WEIGHT, BIAS], planned

    bias_after = dequantize_tensor(str(src), BIAS)
    # The realized delta is -a(a.b), and the residual along a is roundoff.
    realized = bias_after - bias_before
    intended = -(axis * expected)
    cos = float(realized @ intended / (np.linalg.norm(realized) * np.linalg.norm(intended)))
    assert cos > 0.999, cos
    assert abs(float(axis @ bias_after)) < 1e-5 * max(abs(expected), 1.0)
    # The weight really lost the direction too, and nothing else moved at all.
    assert float(np.linalg.norm(axis @ dequantize_tensor(str(src), WEIGHT))) < 1e-4
    assert np.array_equal(dequantize_tensor(str(src), PLAIN), untouched_before)
    assert np.array_equal(dequantize_tensor(str(src), OTHER), other_before)


def test_inplace_writer_refuses_a_rank_k_axis_before_writing_anything(tmp_path):
    """A rank-k axis cannot project a vector, and the refusal must not leave a half edit.

    The bias is auto-planned from the weight's axis, so this is the path a rank-2 fit
    takes by accident. Planning runs before the first byte moves; assert the file is
    byte-identical and no revert sidecar was left behind.
    """
    src = make_gguf(tmp_path / 'f.gguf')
    before = sha256(src)
    with pytest.raises(ValueError, match='cannot project a vector'):
        project_tensors_inplace(str(src), {WEIGHT: (basis(5, 32, 2), 'output')},
                                revert_path=str(src) + '.revert.npz')
    assert sha256(src) == before
    assert not (tmp_path / 'f.gguf.revert.npz').exists()


def test_inplace_bias_keeps_its_own_stored_type(tmp_path):
    """A bias is never requantized to the weight's type: Q8_0 stays Q8_0."""
    src = make_gguf(tmp_path / 'f.gguf', width=64, bias_type='Q8_0')
    from gguf import GGUFReader
    bias_before = next(t for t in GGUFReader(str(src)).tensors if t.name == BIAS)
    stored = (bias_before.tensor_type.name, int(bias_before.n_bytes))
    axis = unit(11, 64)
    project_tensors_inplace(str(src), {WEIGHT: (axis, 'output')},
                            revert_path=str(src) + '.revert.npz')
    bias_after = next(t for t in GGUFReader(str(src)).tensors if t.name == BIAS)
    assert (bias_after.tensor_type.name, int(bias_after.n_bytes)) == stored
    assert stored[0] == 'Q8_0'
    # and it still stores the projection: a quantized bias is bounded by its codec.
    assert abs(float(axis @ dequantize_tensor(str(src), BIAS))) < 0.02


def test_inplace_revert_restores_the_bias_byte_for_byte(tmp_path):
    from jdewitt.ggufio import revert_inplace
    src = make_gguf(tmp_path / 'f.gguf')
    pristine = sha256(src)
    project_tensors_inplace(str(src), {WEIGHT: (unit(13, 32), 'output')},
                            revert_path=str(src) + '.revert.npz')
    assert sha256(src) != pristine
    result = revert_inplace(str(src), str(src) + '.revert.npz')
    assert result['byte_exact'] is True
    assert sha256(src) == pristine


# ---------------------------------------------------------------- the copy writer

def test_copy_writer_applies_the_same_bias_rule(tmp_path):
    """``edit_tensors`` must not be the path that forgets the bias."""
    src = make_gguf(tmp_path / 'f.gguf')
    out = tmp_path / 'out.gguf'
    axis = unit(17, 32)
    bias_before = dequantize_tensor(str(src), BIAS)
    expected = float(axis @ bias_before)
    assert abs(expected) > 0.1
    report = edit_tensors(str(src), str(out), projections={WEIGHT: (axis, 'output')})
    assert sorted(row['tensor'] for row in report['tensors']) == sorted([WEIGHT, BIAS])
    assert abs(float(axis @ dequantize_tensor(str(out), BIAS))) < 1e-5 * max(abs(expected), 1.0)
    # The source is untouched: this writer copies.
    assert np.array_equal(dequantize_tensor(str(src), BIAS), bias_before)


def test_copy_writer_leaves_an_unbiased_layer_untouched(tmp_path):
    """A weight with no sibling bias is edited alone and the file stays loadable."""
    src = make_gguf(tmp_path / 'f.gguf', with_bias=False)
    out = tmp_path / 'out.gguf'
    axis = unit(19, 32)
    untouched_before = dequantize_tensor(str(src), PLAIN)
    report = edit_tensors(str(src), str(out), projections={WEIGHT: (axis, 'output')})
    assert [row['tensor'] for row in report['tensors']] == [WEIGHT]
    assert np.array_equal(dequantize_tensor(str(out), PLAIN), untouched_before)
    assert float(np.linalg.norm(axis @ dequantize_tensor(str(out), WEIGHT))) < 1e-4


def test_copy_writer_refuses_a_rank_k_axis_on_a_bias_at_planning_time(tmp_path):
    src = make_gguf(tmp_path / 'f.gguf')
    out = tmp_path / 'out.gguf'
    before = sha256(src)
    with pytest.raises(ValueError, match='cannot project a vector'):
        edit_tensors(str(src), str(out), projections={WEIGHT: (basis(23, 32, 2), 'output')})
    assert sha256(src) == before
    assert not out.exists(), 'a refused patch must not leave a partial output'


# ------------------------------------------------------------- the rewrite writer

def test_rewrite_writer_uses_the_same_rule(tmp_path):
    """The third writer: the requantizing rewrite path must agree with the other two.

    It reads its tensor list from ``parse_container`` rather than a ``GGUFReader``, so
    it builds the logical shapes itself -- which is exactly how the rule drifts when it
    is copied inline.
    """
    from jdewitt.rewrite import rewrite_with_edits
    src = make_gguf(tmp_path / 'f.gguf')
    out = tmp_path / 'rewritten.gguf'
    axis = unit(29, 32)
    bias_before = dequantize_tensor(str(src), BIAS)
    expected = float(axis @ bias_before)
    assert abs(expected) > 0.1
    report = rewrite_with_edits(str(src), str(out), {WEIGHT: (axis, 'output')},
                                edit_type='f32')
    edited = [row['name'] for row in report['edited']]
    assert WEIGHT in edited and BIAS in edited, edited
    assert abs(float(axis @ dequantize_tensor(str(out), BIAS))) < 1e-4 * max(abs(expected), 1.0)
    # The bias keeps its own stored type while the weight is re-encoded to f32.
    per_tensor = report['fingerprint']['edit_type_per_tensor']
    assert per_tensor[BIAS] == 'F32'


def test_rewrite_writer_leaves_an_unbiased_layer_alone(tmp_path):
    from jdewitt.rewrite import rewrite_with_edits
    src = make_gguf(tmp_path / 'f.gguf', with_bias=False)
    out = tmp_path / 'rewritten.gguf'
    report = rewrite_with_edits(str(src), str(out), {WEIGHT: (unit(31, 32), 'output')},
                                edit_type='f32')
    assert [row['name'] for row in report['edited']] == [WEIGHT]
    assert report['untouched']['verified'] is True
