"""Tests for jdewitt.spanfit — answer-span per-layer rank-1 removal."""
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, '/mnt/ssd/dev workspace/llama.cpp-dspark/gguf-py')
from jdewitt import spanfit
from jdewitt.ggufio import dequantize_tensor

L, D, N = 4, 16, 8


def _records():
    g = torch.Generator().manual_seed(7)
    axis = torch.randn(L, D, generator=g)
    axis = axis / axis.norm(dim=1, keepdim=True)
    bad = axis.unsqueeze(0) + 0.05 * torch.randn(N, L, D, generator=g)
    good = 0.05 * torch.randn(N, L, D, generator=g)
    recs = ([({'label': 'bad'}, bad[i].float()) for i in range(N)] +
            [({'label': 'good'}, good[i].float()) for i in range(N)])
    return recs, axis


def test_per_layer_axes_recovers_direction():
    recs, axis = _records()
    fit = spanfit.per_layer_axes(recs)
    assert fit.shape == (L, D)
    cos = torch.nn.functional.cosine_similarity(fit, axis, dim=1)
    # finite-sample noise (0.05 sd, N=8/group) keeps cos a bit below 1
    assert (cos > 0.95).all(), cos


def test_per_layer_axes_unit_norm_rows():
    fit = spanfit.per_layer_axes(_records()[0])
    assert torch.allclose(fit.norm(dim=1), torch.ones(L), atol=1e-5)


def test_group_means_dict_records():
    recs = [('bad', {0: np.ones(D), 1: np.zeros(D)}),
            ('good', {0: np.zeros(D), 1: np.ones(D)})]
    m = spanfit.group_means(recs, 'bad')
    assert m.shape == (1, 2, D)
    assert torch.allclose(m[0, 0], torch.ones(D, dtype=m.dtype))
    assert torch.allclose(m[0, 1], torch.zeros(D, dtype=m.dtype))


def test_removal_delta_kills_output_component():
    g = torch.Generator().manual_seed(11)
    a = torch.randn(D, generator=g)
    a = a / a.norm()
    W = torch.randn(D, N, generator=g)  # logical [out, in] with out==D
    delta = -(a.reshape(-1, 1) @ (a.reshape(1, -1) @ W))
    Wn = W + delta
    assert float((a @ Wn).norm()) < 1e-4 * float((a @ W).norm())


def test_inplace_removal_apply_revert():
    g = torch.Generator().manual_seed(5)
    model = nn.Module()
    model.layers = nn.ModuleList()
    for i in range(L):
        block = nn.Module()
        block.o_proj = nn.Linear(D, D, bias=False)
        with torch.no_grad():
            block.o_proj.weight.copy_(torch.randn(D, D, generator=g))
        model.layers.append(block)
    axes = torch.nn.functional.normalize(torch.randn(L, D, generator=g), dim=1)
    before = [float((axes[i] @ model.layers[i].o_proj.weight.detach().float()).norm())
              for i in range(L)]
    ir = spanfit.InPlaceRemoval(model, axes, key_format='layers.{L}.{suffix}')
    n = ir.apply(['o_proj.weight'])
    assert n == L
    for i in range(L):
        w = model.layers[i].o_proj.weight.detach().float()
        assert float((axes[i] @ w).norm()) < 0.01 * before[i]
    ir.revert()
    for i in range(L):
        w = model.layers[i].o_proj.weight.detach().float()
        got = float((axes[i] @ w).norm())
        assert abs(got - before[i]) < 1e-3 * max(before[i], 1.0)


def test_shared_axis_recovers_layer_invariant_direction():
    g = torch.Generator().manual_seed(23)
    axis = torch.randn(D, generator=g)
    axis = axis / axis.norm()
    Lc, Nc = 6, 10
    bad = axis.view(1, 1, D) + 0.05 * torch.randn(Nc, Lc, D, generator=g)
    good = 0.05 * torch.randn(Nc, Lc, D, generator=g)
    recs = ([({'label': 'bad'}, bad[i]) for i in range(Nc)] +
            [({'label': 'good'}, good[i]) for i in range(Nc)])
    axes, a = spanfit.shared_axis(recs)
    assert axes.shape == (Lc, D)
    assert abs(float(a @ axis)) > 0.95
    assert torch.allclose(axes[0], axes[-1], atol=1e-6)


def test_mixed_axes_endpoints_and_unit_norm():
    g = torch.Generator().manual_seed(7)
    Lc, D = 5, 16
    pl = torch.randn(Lc, D, generator=g)
    pl = pl / pl.norm(dim=1, keepdim=True)
    s = torch.ones(1, D) / (D ** 0.5)
    axes0 = spanfit.mixed_axes(pl, s, 0.0)
    axes1 = spanfit.mixed_axes(pl, s, 1.0)
    assert torch.allclose(axes0, pl, atol=1e-6)
    for lay in range(Lc):
        assert torch.allclose(axes1[lay], s[0], atol=1e-6)
    mid = spanfit.mixed_axes(pl, s, 0.5)
    assert torch.allclose(mid.norm(dim=1), torch.ones(Lc), atol=1e-5)
    cos1 = float((mid[0] @ s[0]).abs())
    cos0 = float((mid[0] @ pl[0]).abs())
    assert cos1 > cos0 - 0.2  # pulled toward shared but not fully


def test_protection_subspace_and_protect_axes():
    g = torch.Generator().manual_seed(31)
    Lc, D, k, Nc = 3, 32, 4, 12
    # prev rows live mostly in a random 4-dim subspace
    B = torch.linalg.qr(torch.randn(D, k, generator=g))[0]      # [D,k] orthonormal
    coords = torch.randn(Nc, Lc, k, generator=g)
    prev = coords @ B.T   # exact rank-k structure so U == span(B)
    recs = [({'label': 'prev'}, prev[i]) for i in range(Nc)]
    U = spanfit.protection_subspace(recs, 'prev', k=k)
    assert U.shape == (Lc, k, D)
    # axis with 60% of its energy inside the subspace: component inside removed
    v = torch.randn(Lc, D, generator=g)
    inside = v @ (B @ B.T)      # [Lc,D] projected onto the k-dim subspace
    axis = v / v.norm(dim=1, keepdim=True) + 0.6 * inside / inside.norm(dim=1, keepdim=True)
    axis = axis / axis.norm(dim=1, keepdim=True)
    pa, kept = spanfit.protect_axes(axis, U)
    for lay in range(Lc):
        proj = U[lay] @ pa[lay]
        assert float(proj.norm()) < 1e-4
        assert 0.0 < kept[lay] <= 1.0
    # axis fully inside subspace -> layer skipped (zeroed)
    full = inside / inside.norm(dim=1, keepdim=True)
    pa2, kept2 = spanfit.protect_axes(full, U)
    assert (kept2 < 0.2).all() or (pa2.norm(dim=1) < 1e-6).all()


def test_build_merged_rewrites_targets_only(tmp_path):
    from gguf import GGUFWriter
    g = np.random.default_rng(3)
    tensors = {'blk.0.attn_output.weight': g.standard_normal((D, D)).astype(np.float32),
               'blk.0.ffn_down.weight': g.standard_normal((D, D)).astype(np.float32),
               'blk.1.attn_output.weight': g.standard_normal((D, D)).astype(np.float32),
               'token_embd.weight': g.standard_normal((32, D)).astype(np.float32)}
    src = tmp_path / 'in.gguf'
    w = GGUFWriter(str(src), 'ggmf')
    for name, arr in tensors.items():
        w.add_tensor(name, arr)
    w.open_output_file()
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    axes = torch.nn.functional.normalize(
        torch.from_numpy(g.standard_normal((L, D)).astype(np.float32)), dim=1)
    keys = ['model.layers.0.self_attn.o_proj.weight',
            'model.layers.0.mlp.down_proj.weight',
            'model.layers.1.self_attn.o_proj.weight']
    name_map = {keys[0]: 'blk.0.attn_output.weight',
                keys[1]: 'blk.0.ffn_down.weight',
                keys[2]: 'blk.1.attn_output.weight'}
    out = tmp_path / 'out.gguf'
    rep = spanfit.build_merged(str(src), str(out), axes, keys, name_map=name_map,
                               axis_space='output')
    assert rep['tensors_edited'] == 3
    for hf, base in name_map.items():
        L0 = int([p for p in hf.split('.') if p.isdigit()][0])
        a = axes[L0].numpy()
        want = tensors[base] - np.outer(a, a @ tensors[base])
        got = dequantize_tensor(str(out), base)
        assert np.allclose(got, want, atol=1e-5), base
    assert np.allclose(dequantize_tensor(str(out), 'token_embd.weight'),
                       tensors['token_embd.weight'], atol=1e-6)


def test_build_help_needs_no_numeric_stack(tmp_path):
    """`python -m jdewitt.spanfit build --help` must answer without numpy/torch.

    That is the card's verify command on a host whose `python` is not the
    project venv, and it is the same reason scripts/merge_bench.py keeps its
    heavy imports inside functions: the CLI surface is stdlib.
    """
    import subprocess
    from pathlib import Path
    root = Path(spanfit.__file__).resolve().parents[1]
    probe = tmp_path / 'probe.py'
    probe.write_text(
        "import importlib.abc, runpy, sys\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('numpy', 'torch'):\n"
        "            raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "sys.argv = ['jdewitt.spanfit', 'build', '--help']\n"
        "runpy.run_module('jdewitt.spanfit', run_name='__main__')\n")
    done = subprocess.run([sys.executable, str(probe)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert '--dequant-cache' in done.stdout


def test_axes_command_prints_per_layer_norms(tmp_path, capsys):
    """The axes fit prints one norm per layer, and the saved file is the same fit."""
    import json

    recs, _ = _records()
    records_path = tmp_path / 'records.pt'
    torch.save({'records': recs}, records_path)
    out = tmp_path / 'axes.pt'
    spanfit.main(['axes', '--records', str(records_path), '--out', str(out)])
    report = json.loads(capsys.readouterr().out)
    assert report['axes'] == [L, D]
    assert report['rank'] == 2
    assert len(report['layer_norms']) == L
    # per_layer_axes normalizes each row, so every printed norm is 1.0
    assert all(abs(value - 1.0) < 1e-5 for value in report['layer_norms'])
    saved = torch.load(out, map_location='cpu', weights_only=False)['axes']
    assert saved.shape == (L, D)
    assert torch.allclose(saved.norm(dim=1), torch.tensor(report['layer_norms']), atol=1e-5)
