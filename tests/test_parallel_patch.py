"""--jobs: requantize in parallel, emit exactly the serial bytes.

The four-arms-under-3-minutes gate is requant-bound, so P2c splits the footprint
across a fork pool. That is only allowed to change wall clock: the bytes, the
revert sidecar's effect and the report's counts have to be the serial writer's.
These tests pin that on real Q4_K blocks (block codecs, the layout the gate runs
on) and on F32, which takes the other writer branch.
"""
import numpy as np
import pytest
import torch
from gguf import GGUFReader, GGUFWriter

from jdewitt import patch_pool, spanfit
from jdewitt.ggufio import (DequantBases, project_tensors_inplace, revert_inplace,
                            write_gguf, _tensor_info)


def _writer(path, tensors, arch='pytestarch'):
    writer = GGUFWriter(str(path), arch)
    for name, arr in tensors.items():
        writer.add_tensor(name, arr)
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _fixture(tmp_path):
    """Two residual-write tensors at one hidden width, quantized by the writer."""
    g = np.random.RandomState(11)
    hidden = 256
    tensors = {}
    for layer in (0, 1):
        for suffix in ('attn_output', 'ffn_down'):
            tensors[f'blk.{layer}.{suffix}.weight'] = g.randn(hidden, hidden).astype(np.float32)
    tensors['token_embd.weight'] = g.randn(64, hidden).astype(np.float32)
    src = tmp_path / 'in.gguf'
    write_gguf(src, {'general.architecture': 'test', 'general.name': 'pytest'}, _raw(tensors))
    return src


def _raw(tensors):
    """write_gguf takes raw tensor bytes; re-encode through the Q4_K codec there."""
    from jdewitt import quants
    quantize = quants.CODECS['Q4_K'][2]
    out = []
    for name, arr in tensors.items():
        padded = np.ascontiguousarray(arr).reshape(-1)
        assert padded.size % 256 == 0
        raw = quantize(padded)
        out.append((name, tuple(arr.shape[::-1]), 12, raw))  # 12 = Q4_K
    return out


def _axes(seed=3, width=256, layers=2):
    return torch.nn.functional.normalize(torch.randn(layers, width), dim=1)


def test_partition_is_disjoint_balanced_and_ordered():
    plans = [{'index': i, 'name': f't{i}', 'n_bytes': size}
             for i, size in enumerate([60, 50, 40, 30, 20, 10])]
    groups = patch_pool.partition(plans, 3)
    flat = [p['name'] for group in groups for p in group]
    assert sorted(flat) == sorted(p['name'] for p in plans), 'every tensor exactly once'
    loads = sorted(sum(p['n_bytes'] for p in group) for group in groups)
    assert loads == [70, 70, 70], 'balanced by bytes, not by count'
    for group in groups:
        assert [p['index'] for p in group] == sorted(p['index'] for p in group)
    assert len(patch_pool.partition(plans, 1)) == 1
    assert len(patch_pool.partition(plans, 99)) == 6, 'never more groups than tensors'


def test_default_jobs_is_capped():
    assert 1 <= patch_pool.default_jobs() <= 16


@pytest.mark.parametrize('renormalize', [False, True])
def test_inplace_jobs1_and_jobs4_emit_identical_bytes(tmp_path, renormalize):
    src = _fixture(tmp_path)
    axes = _axes()
    names = ['blk.0.attn_output.weight', 'blk.1.attn_output.weight',
             'blk.0.ffn_down.weight', 'blk.1.ffn_down.weight']
    projections = {name: (axes[i % 2].numpy(), 'output') for i, name in enumerate(names)}

    serial = tmp_path / 'serial.gguf'
    parallel = tmp_path / 'parallel.gguf'
    serial.write_bytes(src.read_bytes())
    parallel.write_bytes(src.read_bytes())
    cache_s = DequantBases(tmp_path / 'cache-s')
    cache_p = DequantBases(tmp_path / 'cache-p')

    one = project_tensors_inplace(str(serial), projections, revert_path=str(tmp_path / 's.npz'),
                                  renormalize=renormalize, dequant_cache=cache_s, jobs=1)
    four = project_tensors_inplace(str(parallel), projections,
                                   revert_path=str(tmp_path / 'p.npz'),
                                   renormalize=renormalize, dequant_cache=cache_p, jobs=4)
    assert one['changed_blocks_total'] > 0
    assert four['changed_blocks_total'] == one['changed_blocks_total']
    assert [r['changed_blocks'] for r in four['tensors']] == \
           [r['changed_blocks'] for r in one['tensors']]
    assert four['patched_sha256'] == one['patched_sha256']
    assert parallel.read_bytes() == serial.read_bytes()
    assert four['jobs'] == 4 and 'jobs' not in one
    # the sidecar restores the same pristine bytes on both
    before = src.read_bytes()
    revert_inplace(str(serial), str(tmp_path / 's.npz'))
    revert_inplace(str(parallel), str(tmp_path / 'p.npz'))
    assert serial.read_bytes() == parallel.read_bytes() == before
    # cache accounting is the whole arm's, not just the parent's share
    assert (one['cache_misses'], one['cache_hits']) == (4, 0)
    assert (four['cache_misses'], four['cache_hits']) == (4, 0)


def test_inplace_parallel_warm_arm_reports_no_dequant(tmp_path):
    src = _fixture(tmp_path)
    names = ['blk.0.attn_output.weight', 'blk.1.attn_output.weight',
             'blk.0.ffn_down.weight', 'blk.1.ffn_down.weight']
    axes = _axes()
    projections = {name: (axes[i % 2].numpy(), 'output') for i, name in enumerate(names)}
    cache = DequantBases(tmp_path / 'cache')
    sidecar = str(tmp_path / 'r.npz')
    first = project_tensors_inplace(str(src), projections, revert_path=sidecar,
                                    dequant_cache=cache, jobs=4)
    assert (first['cache_misses'], first['cache_hits']) == (4, 0)
    # A warm arm is the bench's shape: patch, revert, patch the same bytes again.
    revert_inplace(str(src), sidecar)
    second = project_tensors_inplace(str(src), projections, dequant_cache=cache, jobs=4)
    assert (second['cache_misses'], second['cache_hits']) == (0, 4)
    assert second['dequant_seconds'] == 0.0
    assert second['patched_sha256'] == first['patched_sha256']


def test_inplace_delta_edit_jobs_match(tmp_path):
    src = _fixture(tmp_path)
    reader = GGUFReader(str(src))
    name = 'blk.0.attn_output.weight'
    _t, _d, _b, _e, _n, _q, _dq, _off, _nb, shape = _tensor_info(reader, name)
    delta = np.full(shape, 0.01, dtype=np.float32)
    a, b = tmp_path / 'a.gguf', tmp_path / 'b.gguf'
    a.write_bytes(src.read_bytes())
    b.write_bytes(src.read_bytes())
    from jdewitt.ggufio import edit_tensors_inplace
    edit_tensors_inplace(str(a), {name: delta}, jobs=1)
    edit_tensors_inplace(str(b), {name: delta}, jobs=4)
    assert a.read_bytes() == b.read_bytes()


def test_out_of_place_jobs_emit_identical_file(tmp_path):
    src = _fixture(tmp_path)
    names = ['blk.0.attn_output.weight', 'blk.1.attn_output.weight',
             'blk.0.ffn_down.weight', 'blk.1.ffn_down.weight']
    keys = ['model.layers.0.self_attn.o_proj.weight', 'model.layers.1.self_attn.o_proj.weight',
            'model.layers.0.mlp.down_proj.weight', 'model.layers.1.mlp.down_proj.weight']
    name_map = dict(zip(keys, names))
    spans = torch.nn.functional.normalize(torch.randn(2, 256), dim=1)
    serial = spanfit.build_merged(str(src), str(tmp_path / 'serial.gguf'), spans, keys,
                                  name_map=name_map, axis_space='output',
                                  dequant_cache=False, jobs=1)
    parallel = spanfit.build_merged(str(src), str(tmp_path / 'parallel.gguf'), spans, keys,
                                    name_map=name_map, axis_space='output',
                                    dequant_cache=False, jobs=4)
    blocks = lambda rep: sum(r['changed_blocks'] for r in rep['tensors'])  # noqa: E731
    assert blocks(serial) > 0
    assert blocks(parallel) == blocks(serial)
    assert [r['changed_blocks'] for r in parallel['tensors']] == \
           [r['changed_blocks'] for r in serial['tensors']]
    assert (tmp_path / 'serial.gguf').read_bytes() == (tmp_path / 'parallel.gguf').read_bytes()
    assert parallel['jobs'] == 4 and 'jobs' not in serial


def test_worker_failure_writes_nothing_and_leaves_the_artifact(tmp_path, monkeypatch):
    src = _fixture(tmp_path)
    before = src.read_bytes()
    axes = _axes()
    names = ['blk.0.attn_output.weight', 'blk.1.attn_output.weight',
             'blk.0.ffn_down.weight', 'blk.1.ffn_down.weight']
    projections = {name: (axes[i % 2].numpy(), 'output') for i, name in enumerate(names)}

    def explode(*args, **kwargs):
        raise RuntimeError('worker blew up mid-requant')

    # One worker's tensor edit fails: the parent must not have written a byte,
    # and it must not have a sidecar to offer as "reversible".
    monkeypatch.setattr('jdewitt.ggufio._edit_tensor', explode)
    with pytest.raises(RuntimeError, match='worker blew up'):
        project_tensors_inplace(str(src), projections, revert_path=str(tmp_path / 'r.npz'),
                                jobs=4)
    assert src.read_bytes() == before
    assert not (tmp_path / 'r.npz').exists()


def test_jobs_must_be_positive(tmp_path):
    src = _fixture(tmp_path)
    with pytest.raises(ValueError, match='at least 1'):
        project_tensors_inplace(str(src), {'blk.0.attn_output.weight':
                                           (np.ones(256, dtype=np.float32), 'output')},
                                jobs=0)
