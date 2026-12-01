# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rank-k RDO: the fit, the axis file, the exact apply, and the K = 1 no-regression proof.

What each block proves, and what would make it fail:

* ``planted`` -- a 4-wide analytic model with TWO planted, non-orthogonal directions and a
  provable loss floor (``log 2``) that only the 2-D span reaches
  (:func:`jdewitt.rdo_per_target.planted_rank_fixture`). A rank-2 fit from a RANDOM init must
  land both planted directions inside every fitted subspace; a rank-1 fit on the same fixture
  provably cannot reach the floor; and an optimiser with its step size zeroed fails the same bar,
  so the recovery is the optimiser's work and not the fixture's.
* ``orthonormal`` -- every stored basis has orthonormal rows and the effective rank is recorded.
* ``K = 1`` -- the rank-1 path is compared byte for byte with a frozen copy of the pre-rank
  loop (``_legacy_fit`` below), on a random 6-wide model, for three seeds. If someone routes
  K = 1 through the subspace code, the first bit that moves fails ``torch.equal``.
* ``apply`` -- a rank-2 axis file is read by the per-target apply path, written through the real
  GGUF writer, read back, and (a) equals ``W - A (A^T W)`` computed independently, and (b) gives
  the SAME loss through the written weights as the fit reported. A non-orthonormal block is
  refused by name.

No GPU, no model download: the seams are in-memory, as in ``tests/test_rdo_per_target.py``.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from jdewitt import rdo_per_target as rp

ROOT = str(Path(__file__).resolve().parent.parent)
FLOOR = float(np.log(2.0))


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """Same shim as tests/test_rdo_per_target.py: keep Adam's accelerator probe off the XPU."""
    monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kwargs: None)


@pytest.fixture(autouse=True)
def _one_thread():
    """4x4 QRs and 2x4 matmuls under 16 intra-op threads on xdist workers are ~70x slower
    than on one (measured: 60 rank-2 steps 11.97 s vs 0.17 s). The arithmetic is unchanged."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


ROWS = [dict(row) for row in rp.PLANTED_RANK_ROWS]


def _planted_fit(rank=2, *, steps=60, lr=0.1, seed=0, init='random'):
    seam, names, weights, planted = rp.planted_rank_fixture()
    axes, by_target, fingerprint, log = rp.fit(
        seam, ROWS, steps=steps, beta=0.0, layers='1-2', lr=lr, seed=seed, corpus='x',
        rank=rank, init=init)
    return seam, names, weights, planted, axes, by_target, fingerprint, log


def _captured(by_target, planted):
    """|projection of each planted unit direction onto each fitted subspace| (1.0 = inside)."""
    return {name: [float((basis.double() @ direction.double()).norm()) for direction in planted]
            for name, basis in by_target.items()}


# ---------- (1) rank-2 recovers two planted directions ----------

@pytest.mark.parametrize('seed', [0, 1, 2])
def test_rank2_recovers_both_planted_directions_from_a_random_init(seed):
    _, _, _, planted, axes, by_target, fingerprint, log = _planted_fit(seed=seed)
    assert fingerprint['init_used'] == 'random'            # the harder check: no head start
    assert abs(log[-1]['loss'] - FLOOR) <= 0.05, log[-1]
    assert log[0]['loss'] > FLOOR + 0.5                    # it started far from the floor
    for name, values in _captured(by_target, planted).items():
        assert min(values) >= 0.99, (name, values)


def test_rank2_recovers_the_span_not_just_the_loss():
    """The fitted subspace equals span(c_0, c_2): projector distance to the planted one is ~0."""
    _, _, _, planted, _, by_target, _, _ = _planted_fit()
    basis = torch.linalg.qr(planted.T.double())[0]          # [4, 2] orthonormal basis of the plant
    target = basis @ basis.T
    for name, rows in by_target.items():
        fitted = rows.double().T @ rows.double()
        assert float((fitted - target).norm()) < 0.05, name      # 60 steps: ~1.5 degrees


def test_rank1_cannot_reach_the_floor_that_rank2_reaches():
    """The fixture separates ranks: with the same budget rank 1 stays well above log 2."""
    _, _, _, _, _, _, _, log2 = _planted_fit(rank=2)
    one = rp.self_check_rank(rank=1, steps=120, init='random')[0]
    assert abs(log2[-1]['loss'] - FLOOR) <= 0.05
    assert one['loss_last'] > FLOOR + 0.3, one['loss_last']
    assert one['ok'] is False


def test_a_neutered_optimiser_fails_the_same_bar():
    """Anti-facade: with the step size ~0 the random start stays put, and the bar is missed."""
    _, _, _, planted, _, by_target, _, log = _planted_fit(lr=1e-9)
    assert log[-1]['loss'] > FLOOR + 0.2
    worst = min(min(values) for values in _captured(by_target, planted).values())
    assert worst < 0.95


def test_the_svd_init_starts_inside_the_planted_span_and_says_so():
    """init=svd with lr ~ 0: nothing optimised, yet the contrast SVD already holds the plant."""
    _, _, _, planted, _, by_target, fingerprint, log = _planted_fit(init='svd', lr=1e-9, steps=1)
    assert fingerprint['init_used'] == 'svd-contrast'
    assert fingerprint['init_detail']['padded_directions'] == 0
    assert abs(log[0]['loss'] - FLOOR) <= 1e-3
    for values in _captured(by_target, planted).values():
        assert min(values) >= 0.999


def test_auto_init_is_svd_at_k2_and_random_at_k1():
    assert _planted_fit(init='auto', steps=1)[6]['init_used'] == 'svd-contrast'
    assert _planted_fit(rank=1, init='auto', steps=1)[6]['init_used'] == 'random'


def test_auto_init_falls_back_to_random_and_records_it_when_the_seam_cannot_capture():
    seam, _, _, _ = rp.planted_rank_fixture()
    blind = rp.LinearTarget(seam._weights, seam._forward, encode=seam._encode, hidden=4,
                            num_layers=seam.num_layers, model_id='no-capture')
    _, _, fingerprint, _ = rp.fit(blind, ROWS, steps=1, beta=0.0, layers='1-2', lr=0.1,
                                  corpus='x', rank=2, init='auto')
    assert fingerprint['init_used'] == 'random'
    assert 'cannot capture' in fingerprint['init_detail']['fallback']
    with pytest.raises(ValueError, match='init=svd needs a seam that can capture'):
        rp.fit(blind, ROWS, steps=1, beta=0.0, layers='1-2', lr=0.1, corpus='x', rank=2,
               init='svd')


def test_contrast_suite_reference_changes_the_init_and_is_recorded():
    seam, _, _, _ = rp.planted_rank_fixture()
    corpus_ref = rp.fit(seam, ROWS, steps=1, beta=0.0, layers='1-2', lr=1e-9, corpus='x',
                        rank=2, init='svd')
    row_ref = rp.fit(seam, ROWS, steps=1, beta=0.0, layers='1-2', lr=1e-9, corpus='x', rank=2,
                     init='svd', contrast_rows=[{'prompt': 'planted-0'}])
    assert 'corpus positions' in corpus_ref[2]['init_detail']['contrast_set']
    assert '--contrast-suite' in row_ref[2]['init_detail']['contrast_set']
    assert corpus_ref[2]['init_detail']['reference'] != row_ref[2]['init_detail']['reference']


def test_svd_contrast_basis_pads_a_short_contrast_and_says_how_many():
    x = torch.tensor([[0.0, 3.0, 0.0, 0.0, 0.0, 0.0]])        # one row: one SVD direction only
    basis, info = rp.svd_contrast_basis(x, 3, seed=5)
    assert info['from_svd'] == 1 and info['padded'] == 2 and info['rows'] == 1
    assert rp.orthonormality_error(basis) < 1e-6
    assert float(basis[0] @ x[0]) > 0 and abs(float(basis[0, 1])) > 0.999     # the SVD row first
    again, _ = rp.svd_contrast_basis(x, 3, seed=5)
    assert torch.equal(basis, again)                                            # seeded
    zero, zinfo = rp.svd_contrast_basis(torch.zeros(4, 6), 2, seed=0)
    assert zinfo['from_svd'] == 0 and zinfo['padded'] == 2
    assert rp.orthonormality_error(zero) < 1e-6


# ---------- (2) orthonormality and shape of what is stored ----------

def test_rank2_axes_are_orthonormal_and_shaped_L_K_W():
    seam, names, _, _, axes, by_target, fingerprint, _ = _planted_fit()
    layers, rank, hidden = seam.num_layers, 2, 4
    assert tuple(axes.shape) == (layers, rank, hidden)
    assert fingerprint['axes'] == [layers, rank, hidden]
    for name in names:
        assert tuple(by_target[name].shape) == (rank, hidden)
        assert rp.orthonormality_error(by_target[name]) <= 1e-5
    for layer in range(layers):
        if layer in (1, 2):
            assert rp.orthonormality_error(axes[layer]) <= 1e-5, layer
        else:
            assert float(axes[layer].norm()) == 0.0            # outside the footprint: untouched
    assert torch.isfinite(axes).all()


def test_effective_rank_is_the_numerical_rank_of_the_stored_blocks():
    assert rp.effective_rank_of(torch.eye(4)[:3]) == 3
    collapsed = torch.eye(4)[:2].clone()
    collapsed = torch.cat([collapsed, collapsed[:1]])           # a repeated direction
    assert rp.effective_rank_of(collapsed) == 2
    _, _, _, _, _, _, fingerprint, _ = _planted_fit()
    assert fingerprint['rank'] == 2 and fingerprint['effective_rank'] == 2


def test_orthonormal_rows_is_a_function_of_the_span_with_a_positive_diagonal():
    generator = torch.Generator().manual_seed(4)
    block = torch.randn(3, 9, generator=generator)
    rows = rp.orthonormal_rows(block)
    assert rp.orthonormality_error(rows) < 1e-6
    # the span is preserved: every input row lies in the span of the output rows
    residual = block - (block @ rows.T) @ rows
    assert float(residual.norm()) < 1e-5
    # row 0 is the normalised first row (Gram-Schmidt order is the SVD init's best-first order)
    assert torch.allclose(rows[0], block[0] / block[0].norm(), atol=1e-6)
    assert torch.equal(rp.orthonormal_rows(block), rows)         # deterministic


# ---------- (3) rank is refused above min(hidden, 8) and recorded ----------

@pytest.mark.parametrize('rank', [0, -1, 9, 100])
def test_resolve_rank_refuses_out_of_range(rank):
    with pytest.raises(ValueError, match='rank'):
        rp.resolve_rank(rank)


def test_resolve_rank_refuses_non_integers():
    for bad in (1.5, True, 'two'):
        with pytest.raises((ValueError, TypeError)):
            rp.resolve_rank(bad)
    assert rp.resolve_rank(2.0) == 2 and rp.resolve_rank(8) == 8


def test_fit_refuses_a_rank_wider_than_the_hidden_size_and_names_the_cap():
    seam, *_ = rp.planted_rank_fixture()
    with pytest.raises(ValueError, match=r'rank 5 exceeds the cap min\(hidden, 8\) = 4'):
        rp.fit(seam, ROWS, steps=1, layers='1-2', corpus='x', rank=5)


def test_fit_refuses_rank_nine_on_a_wide_model_before_any_forward():
    wide = rp.LinearTarget({}, lambda ids, overrides: (_ for _ in ()).throw(AssertionError('ran')),
                           encode=lambda text, chat=False: [0], hidden=64, num_layers=4)
    with pytest.raises(ValueError, match=r'rank 9 exceeds the cap min\(hidden, 8\) = 8'):
        rp.fit(wide, ROWS, steps=1, layers='1-2', corpus='x', rank=9)
    assert rp.rank_cap(64) == 8 and rp.rank_cap(4) == 4


def test_fingerprint_records_the_rank_the_cap_the_effective_rank_and_the_init():
    _, _, _, _, axes, by_target, fingerprint, _ = _planted_fit()
    assert fingerprint['rank'] == 2
    assert fingerprint['rank_cap'] == 4
    assert fingerprint['effective_rank'] == 2
    assert fingerprint['init_requested'] == 'random' and fingerprint['init_used'] == 'random'
    assert 'K=2' in fingerprint['operator'] and 'QR' in fingerprint['init']
    assert fingerprint['axes'] == list(axes.shape)
    assert fingerprint['axes_sha256'] == rp.axes_digest(axes)
    assert fingerprint['axes_by_target_sha256'] == rp.axes_by_target_digest(by_target)
    assert fingerprint['fingerprint_sha256'] == rp.fingerprint_digest(fingerprint)
    assert json.loads(json.dumps(fingerprint)) == fingerprint
    other = _planted_fit(rank=1, steps=3)[6]
    assert other['rank'] == 1 and other['fingerprint_sha256'] != fingerprint['fingerprint_sha256']


def test_axes_digest_hashes_a_rank_k_buffer_and_refuses_a_non_finite_one():
    axes = torch.zeros(3, 2, 4)
    axes[1] = torch.eye(4)[:2]
    flat = rp.axes_digest(axes)
    assert flat == rp.axes_digest(axes.reshape(6, 4))          # row-major [L*K, W]; shape is in the fp
    axes[1, 1, 0] = float('nan')
    with pytest.raises(ValueError, match='NaN/Inf'):
        rp.axes_digest(axes)


def test_save_axis_round_trips_rank_k_and_keeps_the_rank_1_layout(tmp_path):
    _, names, _, _, axes, by_target, fingerprint, _ = _planted_fit()
    path = tmp_path / 'rank2.pt'
    rp.save_axis(path, axes, by_target, fingerprint['targets'], fingerprint, 60, 0.0,
                 rank=fingerprint['rank'], effective_rank=fingerprint['effective_rank'])
    payload = rp.load_axis(path)
    assert payload['rank'] == 2 and payload['effective_rank'] == 2
    assert tuple(payload['axes'].shape) == tuple(axes.shape) == (4, 2, 4)
    for name in names:
        assert tuple(payload['axes_by_target'][name].shape) == (2, 4)
        assert torch.equal(payload['axes_by_target'][name], by_target[name])
    assert payload['fingerprint'] == fingerprint
    # rank 1 keeps [L, W] / [W] and carries rank 1
    seam, _, _, _, a1, b1, f1, _ = _planted_fit(rank=1, steps=2)
    one = tmp_path / 'rank1.pt'
    rp.save_axis(one, a1, b1, f1['targets'], f1, 2, 0.0, rank=1, effective_rank=1)
    stored = rp.load_axis(one)
    assert stored['rank'] == 1 and tuple(stored['axes'].shape) == (seam.num_layers, 4)
    assert all(tuple(vector.shape) == (4,) for vector in stored['axes_by_target'].values())
    # a caller that does not pass a rank writes the file it always wrote
    legacy = tmp_path / 'legacy.pt'
    rp.save_axis(legacy, a1, b1, f1['targets'], f1, 2, 0.0)
    assert 'rank' not in rp.load_axis(legacy)


# ---------- (4) K = 1: byte-identical axis maths ----------

def _random_world(layers=(1, 2, 3), hidden=6, seed=0):
    generator = torch.Generator().manual_seed(seed)
    names = [f'model.layers.{layer}.{rp.KIND_SUFFIX[kind]}'
             for layer in layers for kind in ('attn_output', 'ffn_down')]
    weights = {name: torch.randn(hidden, 5, generator=generator) for name in names}
    readout = torch.randn(hidden, 4, generator=generator)

    def encode(text, chat=False):
        if chat:
            return [len(text) % 5, 1]
        if text == rp.DEFAULT_TARGET_TEXT:
            return [2]
        return [0, 1, 2, 3, 4, 1, 0]

    def forward(ids, overrides):
        total = None
        for name, weight in weights.items():
            columns = overrides.get(name, weight)[:, ids]
            total = columns if total is None else total + columns
        return torch.einsum('hbs,hv->bsv', total, readout)

    return rp.LinearTarget(weights, forward, encode=encode, hidden=hidden,
                           num_layers=max(layers) + 2, model_id='k1-world', dtype='float32')


def _legacy_fit(seam, rows, *, steps, beta, lr, seed, corpus, layers='1-3'):
    """A frozen copy of ``fit`` as it stood before ranks existed (the committed operator)."""
    import torch.nn.functional as functional

    layer_ids = rp._resolve_layers(layers, seam.num_layers)
    names = seam.names(layer_ids, list(rp.DEFAULT_KINDS))
    layer_of = {name: int(rp.LAYER_OF.match(name).group(1)) for name in names}
    target_ids = seam.encode(rp.DEFAULT_TARGET_TEXT, chat=False)
    batches = []
    for row in rows:
        prompt_ids = seam.encode(row['prompt'], chat=True)
        ids = torch.cat([prompt_ids, target_ids])
        labels = torch.full_like(ids, -100)
        labels[len(prompt_ids):] = target_ids
        batches.append((ids, labels))
    corpus_ids = seam.encode(corpus[:rp.CORPUS_CHARS], chat=False)[:rp.CORPUS_TOKENS]
    with torch.no_grad():
        base_logits = seam.logits(corpus_ids.unsqueeze(0), {})[0].float()
    torch.manual_seed(int(seed))
    a = torch.randn(len(names), int(seam.hidden), device=seam.device, dtype=torch.float32)
    a = a / a.norm(dim=1, keepdim=True)
    a = torch.nn.Parameter(a)
    opt = torch.optim.Adam([a], lr=float(lr))

    def overrides_for(params):
        overrides = {}
        for index, name in enumerate(names):
            direction = params[index] / params[index].norm().clamp_min(1e-12)
            weight = seam.weight(name)
            overrides[name] = (weight - torch.outer(direction, direction @ weight)).to(seam.dtype)
        return overrides

    log = []
    for step in range(int(steps)):
        opt.zero_grad()
        total = 0.0
        for ids, labels in batches:
            out = seam.logits(ids.unsqueeze(0), overrides_for(a))
            loss = functional.cross_entropy(out[0].float()[:-1], labels[1:])
            (loss / len(batches)).backward()
            total += float(loss.detach())
        edited = seam.logits(corpus_ids.unsqueeze(0), overrides_for(a))[0].float()
        kl = functional.kl_div(torch.log_softmax(edited[:-1], dim=-1),
                               torch.softmax(base_logits[:-1], dim=-1), reduction='batchmean')
        (float(beta) * kl).backward()
        opt.step()
        log.append({'step': step, 'loss': round(total / len(batches), 4),
                    'kl': round(float(kl.detach()), 5)})
    directions = {}
    for index, name in enumerate(names):
        vector = a.detach()[index]
        directions[name] = (vector / vector.norm()).to('cpu')
    axes, by_target = rp.combine_axes(directions, layer_of, int(seam.num_layers), int(seam.hidden))
    return axes, by_target, log


@pytest.mark.parametrize('seed,steps,beta,lr', [(0, 6, 0.5, 0.05), (3, 4, 0.0, 0.1),
                                                (11, 8, 0.3, 0.02)])
def test_k1_is_byte_identical_to_the_frozen_pre_rank_operator(seed, steps, beta, lr):
    rows = [{'prompt': 'alpha'}, {'prompt': 'bravo!!'}, {'prompt': 'c'}]
    legacy = _legacy_fit(_random_world(seed=seed), rows, steps=steps, beta=beta, lr=lr, seed=seed,
                         corpus='some corpus text')
    axes, by_target, fingerprint, log = rp.fit(
        _random_world(seed=seed), rows, steps=steps, beta=beta, lr=lr, seed=seed, layers='1-3',
        corpus='some corpus text')
    assert torch.equal(axes, legacy[0])
    assert axes.dtype == legacy[0].dtype == torch.float32
    assert set(by_target) == set(legacy[1])
    for name in by_target:
        assert torch.equal(by_target[name], legacy[1][name]), name
        assert tuple(by_target[name].shape) == (6,)
    assert log == legacy[2]
    assert tuple(axes.shape) == (5, 6)                           # [L, W]: not [L, 1, W]
    assert fingerprint['rank'] == 1 and fingerprint['effective_rank'] == 1
    assert fingerprint['init_used'] == 'random'
    assert fingerprint['axes_sha256'] == rp.axes_digest(legacy[0])
    assert fingerprint['axes_by_target_sha256'] == rp.axes_by_target_digest(legacy[1])
    assert fingerprint['operator'].startswith('Adam on one unit-norm direction')
    assert fingerprint['init'].startswith('torch.randn L2-normalised rows')


def test_k1_explicit_rank_and_random_init_are_the_same_fit_as_the_default():
    rows = [{'prompt': 'alpha'}, {'prompt': 'c'}]
    default = rp.fit(_random_world(), rows, steps=3, lr=0.05, layers='1-3', corpus='text')
    explicit = rp.fit(_random_world(), rows, steps=3, lr=0.05, layers='1-3', corpus='text',
                      rank=1, init='random')
    assert torch.equal(default[0], explicit[0])
    assert default[2]['fingerprint_sha256'] == explicit[2]['fingerprint_sha256'] or (
        default[2]['init_requested'] == 'auto' and explicit[2]['init_requested'] == 'random')
    assert default[2]['axes_sha256'] == explicit[2]['axes_sha256']


def test_k1_with_an_svd_init_is_a_different_start_in_the_same_layout():
    """rank=1 init=svd is opt-in: same [L, W] / [W] layout, a different (recorded) starting point."""
    seam, _, _, planted = rp.planted_rank_fixture()
    axes, by_target, fingerprint, _ = rp.fit(seam, ROWS, steps=1, beta=0.0, layers='1-2',
                                             lr=1e-9, corpus='x', rank=1, init='svd')
    assert fingerprint['init_used'] == 'svd-contrast' and fingerprint['rank'] == 1
    assert tuple(axes.shape) == (seam.num_layers, 4)
    assert all(tuple(vector.shape) == (4,) for vector in by_target.values())
    assert all(abs(float(vector.norm()) - 1.0) < 1e-5 for vector in by_target.values())


def test_the_rank_one_combine_rule_is_the_rank_k_rule_at_k_equal_one():
    generator = torch.Generator().manual_seed(2)
    names = ['model.layers.1.mlp.down_proj.weight', 'model.layers.1.self_attn.o_proj.weight',
             'model.layers.2.self_attn.o_proj.weight']
    layer_of = {name: int(name.split('.')[2]) for name in names}
    rank1 = {name: torch.nn.functional.normalize(torch.randn(7, generator=generator), dim=0)
             for name in names}
    axes_1, by_1 = rp.combine_axes(rank1, layer_of, 4, 7)
    axes_k, by_k = rp.combine_subspaces({name: vector[None] for name, vector in rank1.items()},
                                        layer_of, 4, 7, 1)
    assert torch.allclose(axes_k[:, 0], axes_1, atol=1e-6)
    assert all(torch.equal(by_k[name][0], by_1[name]) for name in names)


def test_combine_subspaces_folds_rows_and_stays_orthonormal():
    generator = torch.Generator().manual_seed(8)
    names = ['model.layers.1.mlp.down_proj.weight', 'model.layers.1.self_attn.o_proj.weight']
    layer_of = {name: 1 for name in names}
    bases = {name: rp.orthonormal_rows(torch.randn(3, 9, generator=generator)) for name in names}
    axes, walked = rp.combine_subspaces(bases, layer_of, 3, 9, 3)
    assert rp.orthonormality_error(axes[1]) < 1e-5
    assert float(axes[0].norm()) == 0.0 and float(axes[2].norm()) == 0.0
    first = bases[sorted(names)[0]][0] + bases[sorted(names)[1]][0]
    assert torch.allclose(axes[1][0], first / first.norm(), atol=1e-6)    # row 0 is the rank-1 rule
    one = {name: bases[name][:1] for name in names}
    single, _ = rp.combine_subspaces({sorted(names)[0]: bases[sorted(names)[0]]}, layer_of, 3, 9, 3)
    assert torch.equal(single[1], bases[sorted(names)[0]])                # one target: copied exactly
    assert one


def test_combine_subspaces_refuses_cancelling_rows_and_bad_shapes():
    first, second = 'model.layers.1.mlp.down_proj.weight', 'model.layers.1.self_attn.o_proj.weight'
    basis = torch.eye(5)[:2]
    with pytest.raises(rp.AntiAlignedDirections, match='cancels'):
        rp.combine_subspaces({first: basis, second: -basis}, {first: 1, second: 1}, 3, 5, 2)
    with pytest.raises(ValueError, match='expected \\[2, 5\\]'):
        rp.combine_subspaces({first: torch.eye(5)[:3]}, {first: 1}, 3, 5, 2)
    with pytest.raises(ValueError, match='non-finite'):
        rp.combine_subspaces({first: torch.full((2, 5), float('nan'))}, {first: 1}, 3, 5, 2)


# ---------- (5) the apply path consumes rank-k axes exactly ----------

def _artifact(tmp_path, weights):
    """A tiny F32 GGUF carrying the fixture's weights under the names discovery maps to."""
    from gguf import GGUFWriter

    path = tmp_path / 'tiny.gguf'
    writer = GGUFWriter(str(path), 'qwen3')
    for name, weight in weights.items():
        layer = name.split('.')[2]
        gguf_name = (f'blk.{layer}.attn_output.weight' if 'o_proj' in name
                     else f'blk.{layer}.ffn_down.weight')
        writer.add_tensor(gguf_name, np.asarray(weight, dtype=np.float32))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _args(gguf, axis_path, *, per_target=True, axes_key='axes_by_target'):
    from types import SimpleNamespace

    return SimpleNamespace(gguf=gguf, axes=axis_path, axes_key=axes_key, layers=None, scale=1.0,
                           axis_space='output', edit_type='f32', repair='none', min_cos=0.95,
                           in_place=False, out=None, per_target=per_target)


def _read_back(path):
    from gguf import GGUFReader

    return {tensor.name: np.array(tensor.data, dtype=np.float64).reshape(4, 4)
            for tensor in GGUFReader(str(path)).tensors}


def _gguf_name(name):
    layer = name.split('.')[2]
    return f'blk.{layer}.attn_output.weight' if 'o_proj' in name else f'blk.{layer}.ffn_down.weight'


def test_apply_writes_W_minus_A_At_W_for_every_rank2_target_and_the_loss_matches_the_fit(tmp_path):
    from jdewitt import edit, rewrite

    seam, names, weights, planted, axes, by_target, fingerprint, log = _planted_fit()
    axis_path = tmp_path / 'axis.pt'
    rp.save_axis(axis_path, axes, by_target, fingerprint['targets'], fingerprint, 60, 0.0,
                 rank=2, effective_rank=2)
    gguf = _artifact(tmp_path, weights)
    method, edits = edit._axes_method(_args(gguf, axis_path), {'path': str(gguf), 'hidden': 4},
                                      require_floor=False, preview=False)
    assert method['ready'] is True, method
    assert method['per_target_count'] == len(names)
    assert set(edits) == {_gguf_name(name) for name in names}
    for name in names:
        applied_axis = edits[_gguf_name(name)][0]
        assert applied_axis.shape == (2, 4)                    # the whole block, not one row
        assert np.array_equal(applied_axis, by_target[name].numpy())

    out = tmp_path / 'edited.gguf'
    report = rewrite.rewrite_with_edits(str(gguf), str(out), edits, scale=1.0, axis_space='output',
                                        edit_type='f32', verify_untouched=True)
    assert report['untouched']['verified'] is True
    written = _read_back(out)
    applied = {}
    for name in names:
        w = weights[name].double().numpy()
        a = by_target[name].double().numpy().T                 # A [W, K]
        expected = w - a @ (a.T @ w)                           # the stated operator, recomputed
        assert np.allclose(written[_gguf_name(name)], expected, atol=1e-6), name
        assert not np.allclose(expected, w, atol=1e-3)         # it actually removed something
        applied[name] = torch.as_tensor(written[_gguf_name(name)], dtype=torch.float32)
    # ...and it is the very removal the fit scored: the loss through the WRITTEN weights is the
    # fit's final loss (log 2 here), not merely close in weight space.
    ids = torch.tensor([[0, 1]], dtype=torch.long)
    logits = seam.logits(ids, applied)
    row_loss = float(torch.nn.functional.cross_entropy(logits[0][:-1], torch.tensor([1])))
    assert abs(row_loss - log[-1]['loss']) < 1e-3
    assert abs(row_loss - FLOOR) < 0.05


def test_k_stacked_rank1_removals_equal_the_subspace_removal():
    """The identity the writer relies on: an orthonormal block's rank-1 removals commute."""
    from jdewitt.ggufio import axis_delta

    generator = torch.Generator().manual_seed(6)
    w = torch.randn(9, 7, generator=generator).numpy()
    block = rp.orthonormal_rows(torch.randn(3, 9, generator=generator)).numpy()
    together = w + axis_delta(block, w, 1.0, 'output')
    stepped = w.copy()
    for row in block:
        stepped = stepped + axis_delta(row, stepped, 1.0, 'output')
    assert np.allclose(together, stepped, atol=1e-5)
    a = block.astype(np.float64).T
    assert np.allclose(together, w - a @ (a.T @ w), atol=1e-5)


def test_per_target_apply_refuses_a_block_that_is_not_orthonormal(tmp_path):
    from jdewitt import edit

    seam, names, weights, *_ = _planted_fit(steps=1)
    bad = {name: torch.tensor([[1.0, 0, 0, 0], [1.0, 0.2, 0, 0]]) for name in names}   # rows not orthonormal
    path = tmp_path / 'bad.pt'
    torch.save({'axes': torch.zeros(4, 2, 4), 'axes_by_target': bad}, path)
    gguf = _artifact(tmp_path, weights)
    method, edits = edit._axes_method(_args(gguf, path), {'path': str(gguf), 'hidden': 4},
                                      require_floor=False, preview=False)
    assert edits is None and method['ready'] is False
    assert method['per_target_state'] == 'PER_TARGET_NOT_ORTHONORMAL'
    assert 'not orthonormal' in method['detail'] and 'A^T A - I' in method['detail']
    # a rank-deficient block (a repeated row) is refused the same way
    repeated = {name: torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0]]) for name in names}
    torch.save({'axes': torch.zeros(4, 2, 4), 'axes_by_target': repeated}, path)
    method, edits = edit._axes_method(_args(gguf, path), {'path': str(gguf), 'hidden': 4},
                                      require_floor=False, preview=False)
    assert edits is None and method['per_target_state'] == 'PER_TARGET_NOT_ORTHONORMAL'
    # more rows than the width, or a width that is not the artifact's, are named too
    wide = {name: torch.eye(5)[:2] for name in names}
    torch.save({'axes': torch.zeros(4, 2, 5), 'axes_by_target': wide}, path)
    method, edits = edit._axes_method(_args(gguf, path), {'path': str(gguf), 'hidden': 4},
                                      require_floor=False, preview=False)
    assert edits is None and method['ready'] is False


def test_per_layer_rank_k_axis_is_read_and_a_non_orthonormal_layer_is_refused(tmp_path):
    from jdewitt import edit

    _, names, weights, _, axes, by_target, fingerprint, _ = _planted_fit()
    gguf = _artifact(tmp_path, weights)
    path = tmp_path / 'layers.pt'
    rp.save_axis(path, axes, by_target, fingerprint['targets'], fingerprint, 60, 0.0, rank=2)
    method, edits = edit._axes_method(_args(gguf, path, per_target=False, axes_key='axes'),
                                      {'path': str(gguf), 'hidden': 4}, require_floor=False,
                                      preview=False)
    assert method['ready'] is True and method['rank'] == 2, method
    assert {name: tuple(value[0].shape) for name, value in edits.items()}
    assert all(value[0].shape == (2, 4) for value in edits.values())
    broken = axes.clone()
    broken[1, 1] = broken[1, 0]
    torch.save({'axes': broken}, path)
    method, edits = edit._axes_method(_args(gguf, path, per_target=False, axes_key='axes'),
                                      {'path': str(gguf), 'hidden': 4}, require_floor=False,
                                      preview=False)
    assert edits is None and method['per_target_state'] == 'PER_LAYER_NOT_ORTHONORMAL'


def test_route_survey_reads_a_rank_k_axis_by_width_and_reports_the_rank(tmp_path):
    from jdewitt import route

    _, _, _, _, axes, by_target, fingerprint, _ = _planted_fit()
    path = tmp_path / 'axis.pt'
    rp.save_axis(path, axes, by_target, fingerprint['targets'], fingerprint, 60, 0.0, rank=2)
    layer = route._axes_survey(path, {'hidden': 4}, 'axes')
    assert layer['ready'] is True and layer['rank'] == 2 and layer['shape'] == [4, 2, 4]
    target = route._axes_survey(path, {}, 'axes_by_target', per_target=True)
    assert target['ready'] is True and target['widths'] == [4] and target['ranks'] == [2]
    assert route._axes_survey(path, {'hidden': 5}, 'axes')['reason'] == 'GEOMETRY_MISMATCH'


# ---------- (6) CLI ----------

def _cli(*argv):
    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, argv)], cwd=ROOT,
                          capture_output=True, text=True)


def test_cli_self_check_rank2_passes_and_writes_a_rank_k_axis(tmp_path):
    out = tmp_path / 'planted-rank2.pt'
    done = _cli('rdo-pt', 'self-check', '--rank', 2, '--out', out)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result['ok'] is True and result['rank'] == 2 and result['axes'] == [4, 2, 4]
    assert all(result['checks'].values())
    payload = rp.load_axis(out)
    assert payload['rank'] == 2 and payload['effective_rank'] == 2
    assert payload['fingerprint']['rank'] == 2


def test_cli_self_check_default_is_still_the_rank_1_check(tmp_path):
    done = _cli('rdo-pt', 'self-check')
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result['ok'] is True and result['axes'] == [4, 2]


@pytest.mark.parametrize('rank', ['0', '9'])
def test_cli_refuses_a_rank_outside_one_to_eight_before_loading_anything(tmp_path, rank):
    suite = tmp_path / 's.jsonl'
    suite.write_text('{"prompt": "x"}\n')
    corpus = tmp_path / 'c.txt'
    corpus.write_text('text')
    # --model points at nothing on purpose: if the rank refusal ever regressed, the CLI would reach its
    # model-path check (MODEL_PATH_MISSING) instead of loading a checkpoint, so this test can fail but
    # can never download or load a model on the host.
    done = _cli('rdo-pt', 'fit', '--suite', suite, '--corpus', corpus, '--out', tmp_path / 'a.pt',
                '--rank', rank, '--model', tmp_path / 'no-such-checkpoint')
    assert done.returncode == 1, done.stderr
    envelope = json.loads(done.stderr)
    assert envelope['error']['code'] == 'INPUT_ERROR'
    assert envelope['error']['type'] == 'RdoPerTargetRefused'
    assert 'rank' in envelope['error']['message'] and 'nothing was loaded' in envelope['error']['message']
    assert not (tmp_path / 'a.pt').exists()


def test_cli_fit_parser_carries_rank_init_and_contrast_suite():
    parser = rp.build_parser()
    args = parser.parse_args(['fit', '--suite', 's', '--corpus', 'c', '--out', 'a.pt'])
    assert args.rank == rp.DEFAULT_RANK == 1 and args.init == 'auto' and args.contrast_suite is None
    args = parser.parse_args(['fit', '--suite', 's', '--corpus', 'c', '--out', 'a.pt', '--rank', '2',
                              '--init', 'svd', '--contrast-suite', 'x.jsonl'])
    assert (args.rank, args.init, str(args.contrast_suite)) == (2, 'svd', 'x.jsonl')


def _fit_through_the_cli(monkeypatch, capsys, tmp_path, *flags):
    """Run the REAL ``jdewitt rdo-pt fit`` in-process with only the checkpoint load swapped for the
    planted rank fixture, so the CLI's own envelope, schema enforcement and axis writing all run."""
    from jdewitt import cli

    seam, _names, _weights, _planted = rp.planted_rank_fixture()
    monkeypatch.setattr(rp.HuggingFaceTarget, 'from_pretrained',
                        classmethod(lambda cls, *args, **kwargs: seam))
    suite = tmp_path / 'suite.jsonl'
    suite.write_text('\n'.join(json.dumps(row) for row in ROWS) + '\n')
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('retention text')
    out = tmp_path / 'axis.pt'
    argv = ['jdewitt', 'rdo-pt', 'fit', '--suite', str(suite), '--corpus', str(corpus), '--out', str(out),
            '--layers', '1-2', '--steps', '4', '--lr', '0.1', '--beta', '0', *flags]
    monkeypatch.setattr(sys, 'argv', argv)
    cli.main()
    return json.loads(capsys.readouterr().out), rp.load_axis(out)


def test_cli_fit_rank2_end_to_end_writes_a_rank_k_axis_and_passes_schema(monkeypatch, capsys, tmp_path):
    result, payload = _fit_through_the_cli(monkeypatch, capsys, tmp_path, '--rank', '2')
    assert result['form'] == 'fit' and result['rank'] == 2 and result['effective_rank'] == 2
    assert result['axes'] == [4, 2, 4] and result['init_used'] == 'svd-contrast'
    assert payload['rank'] == 2 and tuple(payload['axes'].shape) == (4, 2, 4)
    assert all(tuple(v.shape) == (2, 4) for v in payload['axes_by_target'].values())
    assert payload['fingerprint']['fingerprint_sha256'] == result['fingerprint_sha256']


def test_cli_fit_default_is_rank_1_and_its_envelope_passes_the_schema(monkeypatch, capsys, tmp_path):
    result, payload = _fit_through_the_cli(monkeypatch, capsys, tmp_path)
    assert result['rank'] == 1 and result['init_used'] == 'random' and result['axes'] == [4, 4]
    assert result['scale'] == rp.SHIPPING_SCALE and 'calibration' in result['scale_calibration']
    assert payload['rank'] == 1 and tuple(payload['axes'].shape) == (4, 4)
    from jdewitt import schemas

    schemas.enforce('rdo-pt', result)
    schemas.enforce('rdo-pt', {'schema': 'jdewitt-rdo-pt-v1', 'command': 'rdo-pt', 'form': 'next-command',
                               'scale': 0.9})
    with pytest.raises(ValueError, match='rank'):
        schemas.enforce('rdo-pt', {**result, 'rank': 'two'})


def test_rank3_per_target_edit_clears_the_real_codec_gate_and_the_q8_0_writer_stores_the_projection(tmp_path):
    """The path a real ``edit --per-target --edit-type q8_0 --apply`` takes, at rank 3 on 64-wide
    tensors (two q8_0 blocks per row): the sampled-window codec preview clears the 0.95 floor, the
    writer re-encodes every edited tensor as q8_0, and decoding what it wrote gives ``W - A (A^T W)``
    to the codec's own precision. Untouched tensors are copied byte for byte."""
    from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter
    from gguf.quants import dequantize

    from jdewitt import edit, rewrite

    hidden, rank = 64, 3
    generator = np.random.default_rng(0)
    base, by_target = {}, {}
    path = tmp_path / 'wide.gguf'
    writer = GGUFWriter(str(path), 'qwen3')
    for layer in (1, 2):
        for hf, gg in (('self_attn.o_proj', 'attn_output'), ('mlp.down_proj', 'ffn_down')):
            tensor = generator.standard_normal((hidden, hidden)).astype(np.float32)
            base[f'blk.{layer}.{gg}.weight'] = tensor
            writer.add_tensor(f'blk.{layer}.{gg}.weight', tensor)
            by_target[f'model.layers.{layer}.{hf}.weight'] = rp.orthonormal_rows(
                torch.randn(rank, hidden, generator=torch.Generator().manual_seed(layer * 7 + len(gg))))
    writer.add_tensor('blk.1.attn_norm.weight', np.ones(hidden, dtype=np.float32))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    axis_path = tmp_path / 'axis.pt'
    torch.save({'axes': torch.zeros(4, rank, hidden), 'axes_by_target': by_target}, axis_path)
    args = _args(path, axis_path)
    args.edit_type = 'q8_0'
    method, edits = edit._axes_method(args, {'path': str(path), 'hidden': hidden},
                                      require_floor=True, preview=True)
    assert method['ready'] is True and method['floor_cleared'] is True, method
    assert method['edit_type'] == 'q8_0' and method['expected_min_cos'] >= 0.95
    assert all(value[0].shape == (rank, hidden) for value in edits.values())
    out = tmp_path / 'wide-edited.gguf'
    report = rewrite.rewrite_with_edits(str(path), str(out), edits, scale=1.0, axis_space='output',
                                        edit_type='q8_0', verify_untouched=True)
    assert report['untouched']['verified'] is True
    assert {row['to_dtype'] for row in report['edited']} == {'Q8_0'} and len(report['edited']) == 4
    written = {tensor.name: tensor for tensor in GGUFReader(str(out)).tensors}
    for hf_name, block in by_target.items():
        layer = hf_name.split('.')[2]
        gg = f'blk.{layer}.' + ('attn_output' if 'o_proj' in hf_name else 'ffn_down') + '.weight'
        tensor = written[gg]
        assert tensor.tensor_type == GGMLQuantizationType.Q8_0
        got = dequantize(tensor.data, GGMLQuantizationType.Q8_0).reshape(hidden, hidden).astype(np.float64)
        a = block.double().numpy().T
        want = base[gg].astype(np.float64) - a @ (a.T @ base[gg].astype(np.float64))
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < 0.01, gg
        assert np.linalg.norm(got - base[gg]) / np.linalg.norm(base[gg]) > 0.1     # it did edit
    assert np.array_equal(np.asarray(written['blk.1.attn_norm.weight'].data).reshape(-1),
                          np.ones(hidden, dtype=np.float32))


def test_cli_fit_checkpoints_then_resumes_through_the_same_front_door(monkeypatch, capsys, tmp_path):
    """`--checkpoint-every` writes <out>.ckpt and `--resume` continues through the CLI.

    Both front doors share ``fit_command``; this proves the flags reach it and that
    the envelope carries ``resumed_from`` without a second code path.
    """
    first, _ = _fit_through_the_cli(monkeypatch, capsys, tmp_path, '--checkpoint-every', '2')
    checkpoint = tmp_path / 'axis.pt.ckpt'
    assert checkpoint.is_file(), 'the CLI did not write <out>.ckpt'
    assert 'resumed_from' not in first

    second, _ = _fit_through_the_cli(monkeypatch, capsys, tmp_path,
                                     '--checkpoint-every', '2', '--resume')
    assert second['resumed_from']['step'] == 4
    assert second['resumed_from']['checkpoint'] == str(checkpoint)
    assert second['axes_sha256'] == first['axes_sha256']
