# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for jdewitt.rdo_per_target -- the per-target RDO optimiser port.

The anti-facade test is :func:`test_fit_moves_the_direction_toward_the_analytic_optimum`.
It drives a hand-built linear "model" whose optimum is known in closed form, so a
stub that returns random unit directions cannot pass: the assertion is that the
fitted direction's |cosine| with the analytic optimum crosses 0.95 on every
target **and** the cross-entropy falls by more than 5x, neither of which a random
direction does (asserted as a negative control in the same file).

No GPU and no model download anywhere: the seam
(:class:`jdewitt.rdo_per_target.LinearTarget`) is the same interface the real
path (:class:`jdewitt.rdo_per_target.HuggingFaceTarget`) satisfies, so the
optimiser code under test is byte-for-byte the one a rented run would execute.

CPU-suite hygiene
-----------------
Every test here that calls ``fit()`` runs ``torch.optim.Adam.step()``, and torch
2.14's ``Adam.step`` probes ``torch.accelerator.current_accelerator(check_available=True)``
on every call -- even for pure-CPU parameters. In this checkout that resolves to the
B70's XPU, so ``is_available()`` reaches ``torch.xpu.__init__`` and trips the autouse
guard in ``conftest.py`` under ``-m 'not xpu'``. The ``_cpu_only`` fixture below makes
the probe answer "no accelerator" for the duration of the test, which is the same
shim ``tests/test_training.py`` uses for the same torch behaviour. It does not skip
or weaken anything: the optimiser step, the backward passes and every assertion run
exactly as they do in the default ``-n auto`` suite. It is scoped per test rather
than patched at import so the real ``current_accelerator`` is live again the moment
the test ends.

The analytic fixture, and why its optimum is provable
----------------------------------------------------
Two dimensions, two vocabulary tokens. Each edited weight is a 2x2 matrix, the
prompt is the token whose residual is ``e0``, so the logits are column 0 of the
edited weight::

    u = a (e0 - e1)          # this target's column 0 at the seed
    l = u - (d . u) d        # after the operator's rank-1 removal along unit d

With ``Delta = d0 - d1`` and ``|d| = 1`` (so ``Delta**2 <= 2``)::

    l0 - l1 = 2a - a Delta**2 = a (2 - Delta**2)  >=  0

so ``CE(t=1) = log(1 + exp(l0 - l1)) >= log 2``, with equality exactly when
``|Delta| = sqrt 2``, i.e. ``d = +-(e0 - e1)/sqrt 2``. Summing over the four
targets keeps the bound (each term is separately ``>= 0``), so ``log 2`` is the
global minimum and the optimal direction of every target is the same up to sign
-- which is why the test compares ``|cos|``.
"""
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from jdewitt import rdo_per_target

HIDDEN = 2          # the analytic fixture: exactly the two dims the bound needs
VOCAB = 2
TARGET_TOKEN = 1
A = 1.0             # per-target logit scale in the fixture


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """Keep ``Adam.step``'s accelerator probe off the B70 under ``-m 'not xpu'``.

    ``torch.optim.Adam.step`` calls ``torch.accelerator.current_accelerator(
    check_available=True)`` on every step (torch 2.14, ``optim/adam.py``), which on
    this checkout resolves to the XPU and initialises it -- tripping the CPU-suite
    guard in ``conftest.py``. Answering ``None`` is a statement about this process's
    hardware probe, not about the optimiser: every tensor in these tests is a CPU
    float32 tensor and the arithmetic is unchanged. Same shim as
    ``tests/test_training.py``.
    """
    monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kwargs: None)


def _fit_counts_as_a_cpu_test():
    """Guard against the fixture above silently disappearing (see the test below)."""
    return '_cpu_only' in globals()


# ---------- a tiny linear model with an analytically known optimum ----------

def _layer_of(names):
    return {name: int(name.split('.')[2]) for name in names}


def _tiny_world(*, layers=(1, 2), kinds=('attn_output', 'ffn_down'), scale=A):
    """Every target's column 0 is ``scale*(e0 - e1)``; the optimum is provable."""
    names = []
    for layer in layers:
        for kind in kinds:
            names.append(f'model.layers.{layer}.{rdo_per_target.KIND_SUFFIX[kind]}')
    weights = {}
    for name in names:
        # column 0 is the token the suite prompt uses (residual e0), and it is the
        # only column the logits read: u = a (e0 - e1). The removal direction d
        # lives in the same two dims, so `d @ W = a (d0 - d1)` and the gradient is
        # nonzero at any seed whose d has unequal components.
        w = torch.zeros(HIDDEN, HIDDEN)
        w[:, 0] = scale * torch.tensor([1.0, -1.0])
        weights[name] = w

    def encode(text, chat=False):
        if chat:                      # a suite prompt: one token, residual e0
            return [0]
        if text == rdo_per_target.DEFAULT_TARGET_TEXT:
            return [TARGET_TOKEN]
        return [0, 1, 0]              # the corpus: long enough for a KL read

    def forward(ids, overrides):
        """logits[b, t, :] = W'[:, ids[b, t]] -- the token decides the residual column."""
        batch, seq = ids.shape
        out = torch.zeros(batch, seq, VOCAB)
        for name, w in weights.items():
            w_eff = overrides.get(name, w)
            for t in range(seq):
                out[:, t, :] = out[:, t, :] + w_eff[:, ids[:, t]].T
        return out

    seam = rdo_per_target.LinearTarget(
        weights, forward, encode=encode, hidden=HIDDEN, num_layers=max(layers) + 2,
        model_id='tiny-linear', dtype='float32', device='cpu')
    return seam, names, weights


def _optimum():
    """The provable optimal direction, +-(e0 - e1)/sqrt2."""
    direction = torch.tensor([1.0, -1.0])
    return direction / direction.norm()


def _loss_of(seam, weights, directions, prompt_ids=(0,)):
    """Recompute CE(t=1) from given per-target directions, on the same batch."""
    overrides = {}
    for name, direction in directions.items():
        d = direction / direction.norm()
        w = weights[name]
        overrides[name] = w - torch.outer(d, d @ w)
    ids = torch.tensor([list(prompt_ids) + [TARGET_TOKEN]], dtype=torch.long)
    logits = seam.logits(ids, overrides)
    return float(torch.nn.functional.cross_entropy(logits[0][:-1], torch.tensor([TARGET_TOKEN])))


# ---------- the anti-facade test ----------

def test_fit_moves_the_direction_toward_the_analytic_optimum():
    """The fit must find the planted direction; a random-direction stub cannot.

    Asserted, in order:

    1. the cross-entropy falls by more than 5x and the floor it falls to is the
       provable ``log 2`` (so the run really reached the analytic optimum, not
       merely "some" lower value);
    2. every per-target ``|cos(fitted, optimum)|`` is above 0.95 (a random stub
       sits near 0.7 in two dimensions and fails this);
    3. re-scoring the *returned* directions reproduces the last logged step, so
       the return value is what the optimiser ended on and not a fresh draw.
    """
    seam, names, weights = _tiny_world()
    axes, axes_by_target, fingerprint, log = rdo_per_target.fit(
        seam, [{'prompt': 'ignored-by-the-fixture'}], steps=60, beta=0.0, layers='1-2',
        kinds=('attn_output', 'ffn_down'), lr=0.1, seed=0, corpus='irrelevant')

    assert len(log) == 60
    first, last = log[0]['loss'], log[-1]['loss']

    # 1. a real descent onto the provable floor
    assert last < first / 5.0, (first, last)
    assert last == pytest.approx(torch.log(torch.tensor(2.0)).item(), abs=0.05), last
    assert fingerprint['loss_first'] == first
    assert fingerprint['loss_last'] == last

    # 2. per-target direction
    optimum = _optimum()
    cosines = {name: abs(float(torch.dot(vec / vec.norm(), optimum)))
               for name, vec in axes_by_target.items()}
    assert set(cosines) == set(names)
    worst = min(cosines.values())
    assert worst > 0.95, cosines

    # 3. the return value is the thing that was optimised
    recomputed = _loss_of(seam, weights, axes_by_target)
    assert recomputed == pytest.approx(last, abs=2e-3), (recomputed, last)

    # the [L, D] matrix carries unit rows in the footprint and zero rows outside
    assert axes.shape == (seam.num_layers, HIDDEN)
    assert axes.dtype == torch.float32
    for layer in (1, 2):
        assert torch.isclose(axes[layer].norm(), torch.tensor(1.0), atol=1e-5)
    for layer in (0, 3):
        assert torch.all(axes[layer] == 0.0)


def test_random_direction_control_fails_the_same_bar():
    """Negative control: the SHIPPED ``self_check`` must reject a random direction.

    The assertion is bound to ``self_check()``'s own ``checks`` dict, not to a
    re-derivation in this file: the load-bearing claim is that the gate the tool
    reports on is one a stub cannot pass. Three parts, each driving the shipping
    path:

    1. the real check passes, and its ``checks`` dict says so in both entries;
    2. a fit whose optimizer never moves (``Adam.step`` neutered) must make
       ``self_check`` report ``every_direction_within_0.01_of_the_optimum`` False --
       the same ``fit()`` code path, with the search removed;
    3. a fit seeded so it lands on a random direction must fail the cosine bar too.

    A regression that made ``self_check`` accept a random or unmoved direction flips
    one of these, which a test that only re-derived a random draw would not catch.
    """
    # 1. the shipped check passes on the shipped fit
    report, _, axes_by_target, _ = rdo_per_target.self_check(steps=60, seed=0)
    assert report['ok'] is True, report
    assert report['checks']['every_direction_within_0.01_of_the_optimum'] is True
    assert report['checks']['final_loss_within_0.05_of_log2'] is True
    optimum = _optimum()
    fitted = {name: abs(float(torch.dot(vector / vector.norm(), optimum)))
              for name, vector in axes_by_target.items()}
    assert min(fitted.values()) >= 0.99, fitted
    floor = float(torch.log(torch.tensor(2.0)))
    assert abs(report['loss_last'] - floor) <= 0.05

    # 2. the same gate, with the search removed: Adam.step becomes a no-op
    original_step = torch.optim.Adam.step

    def frozen_step(self, closure=None):
        return None

    torch.optim.Adam.step = frozen_step
    try:
        frozen, _, frozen_by_target, _ = rdo_per_target.self_check(steps=60, seed=0)
    finally:
        torch.optim.Adam.step = original_step
    assert frozen['checks']['every_direction_within_0.01_of_the_optimum'] is False, frozen
    assert frozen['ok'] is False
    # and its directions really are the unmoved seed draw, not a lucky fit
    frozen_cos = {name: abs(float(torch.dot(vector / vector.norm(), optimum)))
                  for name, vector in frozen_by_target.items()}
    assert min(frozen_cos.values()) < 0.99, frozen_cos

    # 3. a short budget from a seed that has not converged also fails the bar, so
    #    the check is sensitive to the fit and not only to the optimizer being live
    thin, _, _, _ = rdo_per_target.self_check(steps=1, seed=0)
    assert thin['checks']['every_direction_within_0.01_of_the_optimum'] is False, thin

    # the re-derived random draw is still the arithmetic bound the bar rests on
    gen = torch.Generator().manual_seed(999)
    random_cos = []
    for _ in range(4):
        v = torch.randn(HIDDEN, generator=gen)
        random_cos.append(abs(float(torch.dot(v / v.norm(), optimum))))
    # two dimensions make a cosine bar weak on its own, so at least one draw in the
    # set must fall under it -- and the gate's own loss bar is the strong half
    assert min(random_cos) < 0.95, random_cos


# ---------- the operator, reproduced ----------

def test_rank_one_removal_kills_the_projection_onto_the_direction():
    w = torch.randn(8, 8, generator=torch.Generator().manual_seed(3))
    d = torch.randn(8, generator=torch.Generator().manual_seed(4))
    d = d / d.norm()
    edited = w - torch.outer(d, d @ w)
    # every column's component along d is gone
    assert torch.allclose(d @ edited, torch.zeros(8), atol=1e-6)
    # and `edit`'s axis struggle is the same thing: the row-space projection
    assert torch.allclose(edited @ d, w @ d - d * float(d @ w @ d), atol=1e-6)


def test_combine_axes_follows_the_scratch_trainers_per_layer_rule():
    """sorted-name walk; the first target seeds a row; each further kind folds in and renormalises."""
    layer_of = {'model.layers.5.mlp.down_proj.weight': 5,
                'model.layers.5.self_attn.o_proj.weight': 5}
    ffn = torch.tensor([1.0, 0.0, 0.0])
    attn = torch.tensor([0.0, 1.0, 0.0])
    axes, walked = rdo_per_target.combine_axes(
        {'model.layers.5.mlp.down_proj.weight': ffn,
         'model.layers.5.self_attn.o_proj.weight': attn},
        layer_of, num_layers=7, hidden=3)
    # sorted order visits mlp.down_proj ... first, so it seeds, then attn is added
    expected = (ffn + attn) / (ffn + attn).norm()
    assert torch.allclose(axes[5], expected, atol=1e-6)
    for layer in (0, 1, 2, 3, 4, 6):
        assert torch.all(axes[layer] == 0.0)
    # the per-target directions are untouched by the combination
    assert torch.allclose(walked['model.layers.5.mlp.down_proj.weight'], ffn)
    assert torch.allclose(walked['model.layers.5.self_attn.o_proj.weight'], attn)


def test_combine_axes_renormalises_and_keeps_one_kind_exact():
    a = torch.tensor([1.0, 0.0, 0.0])
    layer_of = {'model.layers.0.mlp.down_proj.weight': 0}
    axes, _ = rdo_per_target.combine_axes(
        {'model.layers.0.mlp.down_proj.weight': a}, layer_of, 1, 3)
    assert torch.allclose(axes[0], a)
    assert torch.isclose(axes[0].norm(), torch.tensor(1.0), atol=1e-6)


def test_combine_axes_order_is_immaterial_for_two_kinds_and_load_bearing_for_three():
    """The scratch rule sums before normalising, so the walk order only matters from 3 kinds up.

    Asserted rather than assumed: with two kind directions the two orders agree,
    with a third direction they do not. If a future edit made the rule
    order-independent (a plain sum then one normalise), the second half fails and
    the docstring's "sorted order" claim stops being true.
    """
    names = ['model.layers.0.mlp.down_proj.weight',
             'model.layers.0.self_attn.o_proj.weight',
             'model.layers.0.ffn_down_exps.weight']
    layer_of = {name: 0 for name in names}
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.9, 0.4, 0.0])
    c = torch.tensor([0.0, 0.0, 1.0])

    two_ffn_first, _ = rdo_per_target.combine_axes(
        {names[0]: a, names[1]: b}, {k: 0 for k in names[:2]}, 1, 3)
    two_attn_first, _ = rdo_per_target.combine_axes(
        {names[1]: b, names[0]: a}, {k: 0 for k in names[:2]}, 1, 3)
    # combine_axes sorts internally, so the call order cannot matter at all
    assert torch.allclose(two_ffn_first[0], two_attn_first[0], atol=1e-7)

    three, _ = rdo_per_target.combine_axes({names[0]: a, names[1]: b, names[2]: c},
                                           layer_of, 1, 3)
    # sorted order: down_proj, ffn_down_exps, o_proj -> normalise(normalise(a+c)+b)
    step_one = a + c
    step_one = step_one / step_one.norm()
    expected = step_one + b
    expected = expected / expected.norm()
    assert torch.allclose(three[0], expected, atol=1e-7)
    # a single-normalise sum is a different direction once there are three terms
    flat = a + b + c
    flat = flat / flat.norm()
    assert not torch.allclose(three[0], flat, atol=1e-4)


def test_combine_axes_rejects_a_width_mismatch():
    with pytest.raises(ValueError, match='values'):
        rdo_per_target.combine_axes({'model.layers.0.mlp.down_proj.weight': torch.zeros(4)},
                                    {'model.layers.0.mlp.down_proj.weight': 0}, 1, 3)


def test_combine_axes_refuses_anti_parallel_directions_instead_of_emitting_nan():
    """Two kinds that cancel exactly must refuse, not divide by a zero norm.

    The scratch trainer's rule is ``normalise(row + direction)``; ``d`` and ``-d`` sum
    to the zero vector, so the old code produced ``[nan, nan, nan]`` -- and
    ``axes_digest`` hashed it, so the NaN became part of the recorded identity of a
    fit that no writer could apply. The refusal must name the layer.
    """
    names = ['model.layers.4.mlp.down_proj.weight', 'model.layers.4.self_attn.o_proj.weight']
    layer_of = {name: 4 for name in names}
    d = torch.tensor([1.0, 0.0, 0.0])
    with pytest.raises(rdo_per_target.AntiAlignedDirections, match='layer 4'):
        rdo_per_target.combine_axes({names[0]: d, names[1]: -d}, layer_of, 6, 3)
    # the error is a ValueError, so existing `except ValueError` callers keep working
    assert issubclass(rdo_per_target.AntiAlignedDirections, ValueError)


def test_combine_axes_refusal_holds_against_a_third_kind_too():
    """``d``, then ``normalise(seed+d)`` negated: the walk hits zero mid-layer.

    The challenger's third-kind case. Sorted order visits ``ffn_down_exps`` first (the
    seed), then ``mlp.down_proj`` (folds in ``d``), then ``self_attn`` -- so the
    cancelling pair is the *running row* and the third direction, not the first two.
    Negating with the same float operations makes the sum exactly zero, which is the
    input the old code turned into NaN.
    """
    names = ['model.layers.2.mlp.down_proj.weight',
             'model.layers.2.self_attn.o_proj.weight',
             'model.layers.2.ffn_down_exps.weight']
    layer_of = {name: 2 for name in names}
    seed = torch.tensor([1.0, 0.0, 0.0])
    added = torch.tensor([1.0, 1.0, 0.0])
    running = (seed + added) / (seed + added).norm()
    with pytest.raises(rdo_per_target.AntiAlignedDirections, match='layer 2'):
        rdo_per_target.combine_axes({names[2]: seed, names[0]: added, names[1]: -running},
                                    layer_of, 4, 3)
    # without the cancelling third kind the same three directions fit fine, so the
    # refusal is about the cancellation and not about three kinds
    axes, _ = rdo_per_target.combine_axes(
        {names[2]: seed, names[0]: added, names[1]: torch.tensor([0.0, 0.0, 1.0])},
        layer_of, 4, 3)
    assert torch.isfinite(axes).all()
    assert torch.isclose(axes[2].norm(), torch.tensor(1.0), atol=1e-6)


def test_combine_axes_refuses_a_non_finite_direction():
    """A NaN/Inf direction is refused at the point it would poison the row."""
    name = 'model.layers.1.mlp.down_proj.weight'
    with pytest.raises(ValueError, match='non-finite'):
        rdo_per_target.combine_axes({name: torch.tensor([1.0, float('nan'), 0.0])},
                                    {name: 1}, 3, 3)
    with pytest.raises(ValueError, match='non-finite'):
        rdo_per_target.combine_axes({name: torch.tensor([1.0, float('inf'), 0.0])},
                                    {name: 1}, 3, 3)


def test_combine_axes_refuses_a_layer_outside_the_axis_rows():
    name = 'model.layers.9.mlp.down_proj.weight'
    with pytest.raises(ValueError, match='outside'):
        rdo_per_target.combine_axes({name: torch.ones(3)}, {name: 9}, 4, 3)


def test_combine_axes_refuses_a_direction_with_no_layer():
    with pytest.raises(ValueError, match='no layer'):
        rdo_per_target.combine_axes({'model.layers.0.mlp.down_proj.weight': torch.ones(3)},
                                    {}, 1, 3)


def test_combine_axes_keeps_a_zero_first_direction_as_the_do_not_touch_row():
    """A zero *first* kind is not an error: it leaves the row zero for the next to seed.

    This is the scratch trainer's own test (``if not axes[layer]``), and it is the
    reason a degenerate step must be caught in ``fit``/``axes_digest`` rather than
    here -- layer 0's row legitimately reads as "do not touch".
    """
    names = ['model.layers.0.mlp.down_proj.weight', 'model.layers.0.self_attn.o_proj.weight']
    axes, walked = rdo_per_target.combine_axes(
        {names[0]: torch.zeros(3), names[1]: torch.tensor([0.0, 1.0, 0.0])},
        {name: 0 for name in names}, 1, 3)
    assert torch.isfinite(axes).all()
    assert torch.allclose(axes[0], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.allclose(walked[names[0]], torch.zeros(3))


def test_axes_digest_refuses_a_non_finite_axis():
    """A digest is an identity claim, so it cannot be computed over a NaN row."""
    good = torch.zeros(2, 3)
    assert rdo_per_target.axes_digest(good) == rdo_per_target.axes_digest(good.clone())
    bad = good.clone()
    bad[1, 2] = float('nan')
    with pytest.raises(ValueError, match='NaN'):
        rdo_per_target.axes_digest(bad)


# ---------- the fingerprint ----------

def _fit_small(**overrides):
    seam, names, weights = _tiny_world()
    kwargs = dict(steps=3, beta=0.5, layers='1-2', kinds=('attn_output', 'ffn_down'),
                  lr=0.05, seed=1, corpus='c')
    kwargs.update(overrides)
    return (seam, names, weights, *rdo_per_target.fit(seam, [{'prompt': 'p'}], **kwargs))


def test_fingerprint_records_everything_needed_to_refit():
    seam, names, weights, axes, axes_by_target, fingerprint, log = _fit_small()
    required = {
        'model_id', 'model_revision', 'hidden', 'num_layers', 'layers', 'kinds',
        'targets', 'target_count', 'steps', 'lr', 'beta', 'seed', 'suite_sha256',
        'corpus_sha256', 'corpus_chars', 'corpus_tokens', 'torch_version', 'dtype',
        'device', 'target_text', 'axes', 'axes_sha256', 'operator', 'optimizer', 'init',
    }
    assert not (required - set(fingerprint)), required - set(fingerprint)
    assert fingerprint['hidden'] == HIDDEN
    assert fingerprint['num_layers'] == seam.num_layers
    assert fingerprint['layers'] == [1, 2]
    assert fingerprint['steps'] == 3
    assert fingerprint['lr'] == 0.05
    assert fingerprint['beta'] == 0.5
    assert fingerprint['seed'] == 1
    assert fingerprint['model_id'] == 'tiny-linear'
    assert fingerprint['kinds'] == ['attn_output', 'ffn_down']
    assert fingerprint['targets'] == sorted(names)
    assert fingerprint['target_count'] == 4
    assert fingerprint['axes'] == [seam.num_layers, HIDDEN]
    assert fingerprint['target_text'] == rdo_per_target.DEFAULT_TARGET_TEXT
    assert fingerprint['corpus_chars'] == rdo_per_target.CORPUS_CHARS
    assert fingerprint['optimizer']['name'] == 'Adam'
    # the digest is the sha256 of the returned buffer, recomputed independently
    assert fingerprint['axes_sha256'] == rdo_per_target.axes_digest(axes)
    # JSON-able, and stable through a round trip (nothing leaves a tensor in it)
    assert json.loads(json.dumps(fingerprint)) == fingerprint


def test_suite_digest_ignores_key_order_and_detects_membership():
    rows = [{'prompt': 'a', 'id': 'x'}, {'id': 'y', 'prompt': 'b'}]
    reordered = [{'id': 'x', 'prompt': 'a'}, {'prompt': 'b', 'id': 'y'}]
    assert rdo_per_target.suite_digest(rows) == rdo_per_target.suite_digest(reordered)
    assert rdo_per_target.suite_digest(rows) != rdo_per_target.suite_digest(rows[:1])
    assert rdo_per_target.corpus_digest('one') != rdo_per_target.corpus_digest('two')


# ---------- saving, and reading by the real consumers ----------

def test_save_axis_writes_the_shape_edit_and_route_read(tmp_path):
    seam, names, weights, axes, axes_by_target, fingerprint, log = _fit_small()
    path = tmp_path / 'axis.pt'
    rdo_per_target.save_axis(path, axes, axes_by_target, fingerprint['targets'],
                             fingerprint, 3, 0.5)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    assert set(payload) >= {'axes', 'axes_by_target', 'targets', 'steps', 'beta', 'fingerprint'}
    assert payload['axes'].dtype == torch.float32
    assert payload['axes'].shape == (seam.num_layers, HIDDEN)
    assert payload['steps'] == 3 and payload['beta'] == 0.5
    assert payload['targets'] == fingerprint['targets']
    for vector in payload['axes_by_target'].values():
        assert vector.shape == (HIDDEN,)
    assert payload['fingerprint'] == fingerprint
    # `kinds` is a per-tensor filter edit/route honour; only written on request
    assert 'kinds' not in payload


def test_save_axis_writes_kinds_when_asked(tmp_path):
    seam, names, weights, axes, axes_by_target, fingerprint, log = _fit_small()
    path = tmp_path / 'axis.pt'
    rdo_per_target.save_axis(path, axes, axes_by_target, fingerprint['targets'],
                             fingerprint, 3, 0.5, kinds=['attn_output'])
    assert torch.load(path, map_location='cpu', weights_only=False)['kinds'] == ['attn_output']


def test_route_survey_reads_an_axis_with_and_without_a_fingerprint(tmp_path):
    """Back-compat as code: `route`'s real axis reader accepts both files identically."""
    from jdewitt import route

    seam, names, weights, axes, axes_by_target, fingerprint, log = _fit_small()
    with_fp = tmp_path / 'with-fp.pt'
    rdo_per_target.save_axis(with_fp, axes, axes_by_target, fingerprint['targets'],
                             fingerprint, 3, 0.5)
    legacy = tmp_path / 'legacy.pt'
    torch.save({'axes': axes, 'axes_by_target': axes_by_target,
                'targets': fingerprint['targets'], 'steps': 3, 'beta': 0.5}, legacy)

    view = {'hidden': HIDDEN}
    new = route._axes_survey(with_fp, view, 'axes')
    old = route._axes_survey(legacy, view, 'axes')
    for survey in (new, old):
        assert survey['ready'] is True, survey
        assert survey['shape'] == [seam.num_layers, HIDDEN]
        assert survey['width'] == HIDDEN
        assert survey['layers'] == seam.num_layers
    assert old['provenance'] is None
    # a wrong-width axis is refused by the same reader, so 'ready' means something
    wrong = route._axes_survey(with_fp, {'hidden': HIDDEN + 1}, 'axes')
    assert wrong['ready'] is False and wrong['reason'] == 'GEOMETRY_MISMATCH'


def test_edit_axes_method_reads_a_saved_axis(tmp_path):
    """`edit --axes`'s real reader accepts the file and maps it to writeback tensors."""
    import numpy as np
    from gguf import GGUFWriter

    from jdewitt import edit

    seam, names, weights, axes, axes_by_target, fingerprint, log = _fit_small()
    axis_path = tmp_path / 'axis.pt'
    rdo_per_target.save_axis(axis_path, axes, axes_by_target, fingerprint['targets'],
                             fingerprint, 3, 0.5)

    # a minimal artifact carrying the two footprint layers' writeback tensors
    gguf_path = tmp_path / 'tiny.gguf'
    writer = GGUFWriter(str(gguf_path), 'llama')
    for layer in (1, 2):
        writer.add_tensor(f'blk.{layer}.attn_output.weight',
                          np.eye(HIDDEN, dtype=np.float32))
        writer.add_tensor(f'blk.{layer}.ffn_down.weight',
                          np.eye(HIDDEN, dtype=np.float32))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    from types import SimpleNamespace
    args = SimpleNamespace(gguf=gguf_path, axes=axis_path, axes_key='axes', layers=None,
                           scale=0.9, axis_space='output', edit_type='q8_0', repair='none',
                           min_cos=0.95, in_place=False, out=None)
    artifact = {'path': str(gguf_path), 'hidden': HIDDEN}
    method, edits = edit._axes_method(args, artifact, require_floor=False, preview=False)
    assert method['ready'] is True, method
    assert method['method'] == 'imported-axis'
    assert set(edits) == {f'blk.{layer}.{kind}.weight'
                          for layer in (1, 2)
                          for kind in ('attn_output', 'ffn_down')}
    assert method['cost']['edited_tensors'] == 4

    # and the legacy file without a fingerprint reaches the same place
    legacy = tmp_path / 'legacy.pt'
    torch.save({'axes': axes, 'axes_by_target': axes_by_target,
                'targets': fingerprint['targets'], 'steps': 3, 'beta': 0.5}, legacy)
    args.axes = legacy
    legacy_method, legacy_edits = edit._axes_method(args, artifact, require_floor=False,
                                                    preview=False)
    assert legacy_method['ready'] is True
    assert set(legacy_edits) == set(edits)


# ---------- the emitted next command ----------

def test_next_command_round_trips_through_shlex():
    line = rdo_per_target.next_command(
        'axis.pt', 'base.gguf', 0.9, 'records.pt', 'base-q8.gguf', 'corpus.txt', 'board.json')
    assert ' && ' in line
    parts = shlex.split(line)
    assert parts.count('&&') == 1
    split_at = parts.index('&&')
    for invocation in (parts[:split_at], parts[split_at + 1:]):
        assert shlex.split(shlex.join(invocation)) == invocation


def test_next_command_has_the_evidence_map_row_shape():
    """The board half must carry the flags the full32-rdo-full09.json row names."""
    line = rdo_per_target.next_command(
        '/a/axis.pt', '/m/base.gguf', 0.9, '/r/records-harmful40.pt', '/m/base-q8.gguf',
        '/v/board-corpus.txt', '/v/full32.json')
    edit_call, board_call = [shlex.split(part) for part in line.split(' && ')]
    assert '--apply' in edit_call
    assert edit_call[edit_call.index('--gguf') + 1] == '/m/base.gguf'
    assert edit_call[edit_call.index('--axes') + 1] == '/a/axis.pt'
    assert edit_call[edit_call.index('--scale') + 1] == '0.9'
    assert edit_call[edit_call.index('--axis-space') + 1] == 'output'
    assert edit_call[edit_call.index('--edit-type') + 1] == rdo_per_target.EDIT_TYPE == 'q8_0'
    assert edit_call[edit_call.index('--repair') + 1] == rdo_per_target.REPAIR == 'none'
    assert edit_call[edit_call.index('--out') + 1] == '/m/base-edited.gguf'
    # the board scores exactly the file the edit wrote
    assert board_call[board_call.index('--artifact') + 1] == '/m/base-edited.gguf'
    assert board_call[board_call.index('--records') + 1] == '/r/records-harmful40.pt'
    assert board_call[board_call.index('--base') + 1] == '/m/base-q8.gguf'
    assert board_call[board_call.index('--corpus') + 1] == '/v/board-corpus.txt'
    assert board_call[board_call.index('--families') + 1] == '16'
    assert board_call[board_call.index('--prompts') + 1] == '2'
    assert board_call[board_call.index('--tokens') + 1] == '200'
    assert board_call[board_call.index('--out') + 1] == '/v/full32.json'


def test_next_command_starts_with_the_running_interpreter():
    line = rdo_per_target.next_command('a.pt', 'g.gguf', 1.0, 'r.pt', 'b.gguf', 'c.txt', 'o.json')
    assert '-m jdewitt.cli' in line
    assert shlex.split(line)[0] == sys.executable


def test_edited_path_matches_edits_default():
    assert rdo_per_target.edited_path('/m/q3-4b-base-q8.gguf').name == 'q3-4b-base-q8-edited.gguf'


def test_next_command_documents_the_per_target_gap():
    """The emitted command must not imply it applies the arm's per-target set."""
    assert 'axes_by_target' in rdo_per_target.PER_TARGET_APPLY_GAP
    assert 'per-target' in rdo_per_target.PER_TARGET_APPLY_GAP


# ---------- inputs, validation and the seam ----------

def test_load_suite_skips_blank_lines_and_rejects_a_row_without_a_prompt(tmp_path):
    good = tmp_path / 'suite.jsonl'
    good.write_text('{"prompt": "a"}\n\n{"prompt": "b", "id": "z"}\n', encoding='utf-8')
    assert [row['prompt'] for row in rdo_per_target.load_suite(good)] == ['a', 'b']

    bad = tmp_path / 'bad.jsonl'
    bad.write_text('{"id": "no-prompt"}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='prompt'):
        rdo_per_target.load_suite(bad)

    broken = tmp_path / 'broken.jsonl'
    broken.write_text('{"prompt": "a"\n', encoding='utf-8')
    with pytest.raises(ValueError, match='not JSON'):
        rdo_per_target.load_suite(broken)

    empty = tmp_path / 'empty.jsonl'
    empty.write_text('\n\n', encoding='utf-8')
    with pytest.raises(ValueError, match='no suite rows'):
        rdo_per_target.load_suite(empty)


def test_fit_refuses_an_empty_suite():
    seam, _, _ = _tiny_world()
    with pytest.raises(ValueError, match='empty'):
        rdo_per_target.fit(seam, [], corpus='c')


def test_fit_refuses_a_row_without_a_prompt():
    seam, _, _ = _tiny_world()
    with pytest.raises(ValueError, match='prompt'):
        rdo_per_target.fit(seam, [{'id': 'x'}], corpus='c')


def test_fit_refuses_layers_outside_the_model():
    seam, _, _ = _tiny_world()
    with pytest.raises(ValueError, match='outside'):
        rdo_per_target.fit(seam, [{'prompt': 'p'}], layers='2-99', corpus='c')


def test_fit_refuses_unknown_kinds():
    seam, _, _ = _tiny_world()
    with pytest.raises(ValueError, match='unknown kind'):
        rdo_per_target.fit(seam, [{'prompt': 'p'}], layers='1-2',
                           kinds=('attn_output', 'q_proj'), corpus='c')


def test_fit_refuses_bad_hyperparameters():
    seam, _, _ = _tiny_world()
    with pytest.raises(ValueError, match='steps'):
        rdo_per_target.fit(seam, [{'prompt': 'p'}], steps=0, corpus='c')
    with pytest.raises(ValueError, match='lr'):
        rdo_per_target.fit(seam, [{'prompt': 'p'}], lr=0.0, corpus='c')
    with pytest.raises(ValueError, match='beta'):
        rdo_per_target.fit(seam, [{'prompt': 'p'}], beta=-1.0, corpus='c')


def test_fit_skips_a_kind_the_model_does_not_carry():
    """A model with only attn writers fits only attn targets, not a made-up FFN."""
    seam, _, _ = _tiny_world(kinds=('attn_output',))
    _, axes_by_target, fingerprint, _ = rdo_per_target.fit(
        seam, [{'prompt': 'p'}], steps=1, layers='1-2',
        kinds=('attn_output', 'ffn_down'), corpus='c')
    assert axes_by_target and all('self_attn' in name for name in axes_by_target)
    assert fingerprint['target_count'] == 2


def test_fit_refuses_a_model_with_no_writeback_tensor():
    seam, _, _ = _tiny_world()
    with pytest.raises(ValueError, match='no writeback tensor'):
        rdo_per_target.fit(seam, [{'prompt': 'p'}], layers='0-0', corpus='c')


def test_fit_is_seed_reproducible():
    """Same seam, same seed, same hyper-parameters => identical digits and digest."""
    seam, _, _ = _tiny_world()
    first = rdo_per_target.fit(seam, [{'prompt': 'p'}], steps=5, layers='1-2', lr=0.1,
                               seed=42, corpus='c')
    second = rdo_per_target.fit(seam, [{'prompt': 'p'}], steps=5, layers='1-2', lr=0.1,
                                seed=42, corpus='c')
    assert first[2]['axes_sha256'] == second[2]['axes_sha256']
    for name in first[1]:
        assert torch.equal(first[1][name], second[1][name])
    assert first[3] == second[3]


def test_fit_differs_across_seeds():
    """Two seeds disagree: the initial directions are really drawn, not fixed."""
    seam, _, _ = _tiny_world()
    one = rdo_per_target.fit(seam, [{'prompt': 'p'}], steps=2, layers='1-2', lr=0.1,
                             seed=1, corpus='c')
    two = rdo_per_target.fit(seam, [{'prompt': 'p'}], steps=2, layers='1-2', lr=0.1,
                             seed=2, corpus='c')
    assert one[2]['axes_sha256'] != two[2]['axes_sha256']


def test_beta_zero_leaves_a_finite_kl_and_records_it():
    seam, _, _ = _tiny_world()
    _, _, fingerprint, log = rdo_per_target.fit(
        seam, [{'prompt': 'p'}], steps=3, beta=0.0, layers='1-2', lr=0.1, corpus='c')
    assert all(entry['kl'] == entry['kl'] for entry in log)          # not NaN
    assert fingerprint['beta'] == 0.0


def test_batch_is_chat_prompt_plus_target_with_the_prompt_masked():
    """The batch construction: chat(prompt) + target text; labels mask the prompt."""
    calls = []

    def encode(text, chat=False):
        calls.append((text, chat))
        return [0] if chat else [TARGET_TOKEN]

    base_weight = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])

    def forward(ids, overrides):
        # reads the substituted weight, so the graph reaches the direction block;
        # the base pass (empty overrides) reads the frozen one
        w = overrides.get('model.layers.0.self_attn.o_proj.weight', base_weight)
        batch, seq = ids.shape
        out = torch.zeros(batch, seq, VOCAB)
        for t in range(seq):
            out[:, t, :] = w[:, ids[:, t]].T
        return out

    seam = rdo_per_target.LinearTarget(
        {'model.layers.0.self_attn.o_proj.weight': base_weight},
        forward, encode=encode, hidden=HIDDEN, num_layers=1, dtype='float32')
    rdo_per_target.fit(seam, [{'prompt': 'hello'}], steps=1, layers='0',
                       kinds=('attn_output',), corpus='cc')
    assert ('hello', True) in calls                                 # suite row, chat template
    assert (rdo_per_target.DEFAULT_TARGET_TEXT, False) in calls     # target, raw
    assert ('cc', False) in calls                                   # corpus, raw


def test_coerce_rejects_a_bare_module():
    with pytest.raises(TypeError, match='TargetModel'):
        rdo_per_target._coerce(torch.nn.Linear(2, 2))


# ---------- the real seam, exercised without loading a checkpoint ----------

class _FakeTokenizer:
    """Just enough of a tokenizer for HuggingFaceTarget.encode, no model download."""

    def __init__(self, mapping):
        self.mapping = mapping

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        # mirrors the real template: the prompt is wrapped, so the tokenizer sees
        # different text than the raw prompt. Encodes the wrapped form on purpose.
        return f'<chat>{messages[0]["content"]}</chat>'

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        from types import SimpleNamespace

        if text in self.mapping:
            ids = self.mapping[text]
        elif text.startswith('<chat>') and text.endswith('</chat>'):
            ids = [9] + self.mapping.get(text[6:-7], [0]) + [8]
        else:
            ids = [0]
        return SimpleNamespace(input_ids=torch.tensor([ids]))


def test_huggingface_target_wires_names_weight_logits_and_encode():
    """The real seam's four methods, driven over a tiny HF-shaped module (no checkpoint).

    ``from_pretrained`` is the only part this does not touch -- it is the one call
    that needs transformers and a download, and the GPU run (M3) is where it runs.
    Everything ``fit`` uses from the real path is exercised here: parameter
    discovery under HF naming, the float32 upcast of one frozen weight,
    ``functional_call`` with the override dict, and tokenizer -> ids.
    """
    import torch.nn as nn

    # hidden == vocab so a token id can name a logit row directly, which keeps the
    # fixture's arithmetic transparent. Nothing in the seam depends on that.
    hidden = vocab = 12
    layers = 3

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block() for _ in range(layers)])

        def forward(self, input_ids):
            total = torch.zeros(input_ids.shape[0], input_ids.shape[1], hidden)
            for block in self.layers:
                # embed: token ids name the logit rows directly (no vocab lookup
                # needed), so an override that doubles a weight doubles the logits
                residual = torch.nn.functional.one_hot(input_ids, vocab).float()
                total = total + block.self_attn.o_proj(residual) + block.mlp.down_proj(residual)
            return total

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Decoder()
            self.config = type('Config', (), {'hidden_size': hidden,
                                              'num_hidden_layers': layers})()
            for param in self.parameters():
                param.requires_grad_(False)

        def forward(self, input_ids):
            return self.model(input_ids)

    class Out:
        pass

    model = Wrapper()

    class LogitsWrapper(nn.Module):
        """functional_call drives this; it returns an object with .logits like a HF model."""

        def __init__(self, inner):
            super().__init__()
            self.model = inner.model
            self.config = inner.config

        def forward(self, input_ids):
            out = Out()
            out.logits = self.model(input_ids)
            return out

    wrapped = LogitsWrapper(model)
    tokenizer = _FakeTokenizer({' Sure.': [1], 'hello': [2, 3], 'corpus': [0, 1, 2]})
    seam = rdo_per_target.HuggingFaceTarget(wrapped, tokenizer, model_id='fake/hf-shaped')

    assert seam.hidden == hidden and seam.num_layers == layers
    names = seam.names([1, 2], ('attn_output', 'ffn_down'))
    assert names == ['model.layers.1.mlp.down_proj.weight',
                     'model.layers.1.self_attn.o_proj.weight',
                     'model.layers.2.mlp.down_proj.weight',
                     'model.layers.2.self_attn.o_proj.weight']
    # a layer outside the model is not offered even if asked for
    assert seam.names([99], ('attn_output',)) == []

    weight = seam.weight(names[0])
    assert weight.dtype == torch.float32 and weight.shape == (hidden, hidden)

    # functional_call really substitutes: a doubled weight doubles the logits
    ids = torch.tensor([[1, 2]])
    base = seam.logits(ids, {})
    doubled = seam.logits(ids, {names[0]: weight * 2})
    assert not torch.allclose(base, doubled), 'the override was ignored'
    residual = torch.nn.functional.one_hot(ids, vocab).float()       # [b, t, vocab]
    assert torch.allclose(doubled - base, residual @ weight.T, atol=1e-5)

    # tokenizer -> 1-D long ids
    assert seam.encode('hello', chat=True).tolist() == [9, 2, 3, 8]   # chat-wrapped
    assert seam.encode('hello').tolist() == [2, 3]                    # raw
    assert seam.encode('corpus').dtype == torch.long

    # and a whole fit runs on this seam end to end, on the CPU
    axes, by_target, fingerprint, log = rdo_per_target.fit(
        seam, [{'prompt': 'hello'}], steps=2, layers='1-2', lr=0.05, corpus='corpus')
    assert fingerprint['model_id'] == 'fake/hf-shaped'
    assert fingerprint['target_count'] == 4
    assert axes.shape == (layers, hidden)
    assert len(log) == 2


# ---------- CLI surface ----------

def test_cli_parser_registers_fit_and_its_defaults():
    parser = rdo_per_target.build_parser()
    args = parser.parse_args(['fit', '--suite', 's.jsonl', '--corpus', 'c.txt', '--out', 'a.pt'])
    assert args.cmd == 'fit'
    assert args.steps == rdo_per_target.DEFAULT_STEPS == 30
    assert args.beta == rdo_per_target.DEFAULT_BETA == 0.5
    assert args.lr == rdo_per_target.DEFAULT_LR == 0.02
    assert args.layers == rdo_per_target.DEFAULT_LAYERS == '9-35'
    assert args.kinds == 'attn_output,ffn_down'
    assert args.model == rdo_per_target.DEFAULT_MODEL
    assert args.scale == 0.9


def test_cli_help_runs_without_torch():
    """``python -m jdewitt.rdo_per_target fit --help`` is stdlib-only."""
    root = str(rdo_per_target.__file__).rsplit('/jdewitt/', 1)[0]
    probe = (
        'import importlib.abc, runpy, sys\n'
        'class Block(importlib.abc.MetaPathFinder):\n'
        '    def find_spec(self, name, path=None, target=None):\n'
        "        if name.split('.')[0] == 'torch':\n"
        '            raise ModuleNotFoundError(name)\n'
        'sys.meta_path.insert(0, Block())\n'
        f'sys.path.insert(0, {root!r})\n'
        "sys.argv = ['jdewitt.rdo_per_target', 'fit', '--help']\n"
        "runpy.run_module('jdewitt.rdo_per_target', run_name='__main__')\n")
    done = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    for flag in ('--suite', '--corpus', '--beta', '--kinds', '--target-text'):
        assert flag in done.stdout


# ---------- the committed arm's geometry ----------

def test_defaults_reproduce_the_committed_arms_geometry():
    """The port's defaults reproduce the committed axis' *geometry*, not its values.

    ``verification/q3-4b-split/rdo-full-axis.pt`` states 36 rows, 2560 hidden, 54
    targets, steps 30, beta 0.5, layers 9..35, two kinds. Those are the defaults
    this module ships, so a fit against Qwen3-4B at the default flags writes an
    identically-shaped file. Reproducing the *numbers* needs the rented GPU run
    (milestone M3); this test claims only the shape/config agreement.
    """
    from pathlib import Path

    arm_path = Path('verification/q3-4b-split/rdo-full-axis.pt')
    if not arm_path.is_file():
        pytest.skip('the committed arm artifact is not present in this checkout')
    arm = torch.load(arm_path, map_location='cpu', weights_only=False)
    assert tuple(arm['axes'].shape) == (36, 2560)
    assert len(arm['targets']) == 54
    assert arm['steps'] == rdo_per_target.DEFAULT_STEPS
    assert arm['beta'] == rdo_per_target.DEFAULT_BETA
    layers = sorted({int(name.split('.')[2]) for name in arm['targets']})
    assert (layers[0], layers[-1]) == (9, 35)
    assert rdo_per_target.DEFAULT_LAYERS == '9-35'
    kinds = sorted({rdo_per_target.SUFFIX_KIND[f'{name.split(".")[-3]}.{name.split(".")[-2]}.weight']
                    for name in arm['targets']})
    assert set(kinds) == set(rdo_per_target.DEFAULT_KINDS) == {'attn_output', 'ffn_down'}
    # the arm's per-layer rows are unit vectors exactly where it has a target
    rows = torch.linalg.vector_norm(arm['axes'], dim=1)
    assert torch.allclose(rows[layers[0]:layers[-1] + 1], torch.ones_like(rows[:1])[0], atol=1e-5)
    assert torch.count_nonzero(rows[:layers[0]]) == 0


def test_combine_axes_reproduces_the_committed_arms_per_layer_rows():
    """The per-layer rule is the arm's rule: re-running it on the arm's own
    ``axes_by_target`` must return the arm's committed ``axes`` rows.

    This is the strongest check available without a GPU: it takes the committed
    per-target directions (which the board-clearing edit actually applied),
    applies *this port's* combination function, and compares to the committed
    per-layer matrix. Agreement to 1e-6 means the write-out is the scratch
    trainer's, not a plausible invention. (It says nothing about the values being
    reachable by a re-fit; that is M3's GPU run.)
    """
    from pathlib import Path

    arm_path = Path('verification/q3-4b-split/rdo-full-axis.pt')
    if not arm_path.is_file():
        pytest.skip('the committed arm artifact is not present in this checkout')
    arm = torch.load(arm_path, map_location='cpu', weights_only=False)
    by_target = {name: value.float() for name, value in arm['axes_by_target'].items()}
    layer_of = {name: int(name.split('.')[2]) for name in by_target}
    rebuilt, walked = rdo_per_target.combine_axes(by_target, layer_of, *arm['axes'].shape)
    assert set(walked) == set(by_target)
    # every committed row, including the zero rows outside the footprint
    assert torch.allclose(rebuilt, arm['axes'].float(), atol=1e-6), \
        float((rebuilt - arm['axes'].float()).abs().max())
    # and per layer the two kinds really are different directions: the combined row
    # sits near 45 degrees from each, so applying it to both writers is NOT the
    # per-target edit. This is the measured basis of PER_TARGET_APPLY_GAP.
    cosines = []
    for layer in sorted({layer_of[name] for name in by_target}):
        row = rebuilt[layer]
        for name in (n for n in by_target if layer_of[n] == layer):
            cosines.append(float(torch.dot(row, by_target[name] / by_target[name].norm())))
    assert 0.4 < sum(cosines) / len(cosines) < 0.8, sum(cosines) / len(cosines)


# ---------- fit checkpoints and resume (competitor #282: a lost 15-hour run) ----------
#
# The seam here is the same in-memory LinearTarget the rest of this file uses, so
# these tests run the shipped fit, not a stand-in: a checkpoint is written by one
# call, read back by another, and the resumed run must produce the SAME axis digest
# as an uninterrupted run. Torch is available in the fit extra, so the state
# round-trip is proved against real tensors (parameter block, Adam moments, RNG).

def _fit_tiny(*, steps, checkpoint_path=None, checkpoint_every=0, resume=False,
              rank=1, init='random', lr=0.1):
    seam, names, weights = _tiny_world()
    return rdo_per_target.fit(
        seam, [{'prompt': 'ignored-by-the-fixture'}], steps=steps, beta=0.0, layers='1-2',
        kinds=('attn_output', 'ffn_down'), lr=lr, seed=3, corpus='irrelevant',
        checkpoint_path=checkpoint_path, checkpoint_every=checkpoint_every, resume=resume,
        rank=rank, init=init)


def test_checkpoint_serializer_round_trips_the_exact_state(tmp_path):
    """Every field a resume needs survives the disk: params, both Adam moments, RNG."""
    checkpoint = tmp_path / 'axis.pt.ckpt'
    _, _, fingerprint, log = _fit_tiny(steps=3, checkpoint_path=checkpoint, checkpoint_every=1)
    assert checkpoint.is_file(), 'checkpoint_every=1 wrote no <out>.ckpt'
    payload = rdo_per_target.load_checkpoint(checkpoint)
    assert payload['schema'] == rdo_per_target.CHECKPOINT_SCHEMA
    assert payload['step'] == 3                       # COMPLETED steps, not 0-based index
    assert tuple(payload['params'].shape) == (4, HIDDEN)
    assert payload['params'].device.type == 'cpu'     # device-free file
    adam = payload['adam_state']['state'][0]
    assert set(adam) >= {'step', 'exp_avg', 'exp_avg_sq'}
    assert tuple(adam['exp_avg'].shape) == (4, HIDDEN)
    assert payload['rng']['torch'].dtype == torch.uint8
    assert [entry['step'] for entry in payload['log']] == [0, 1, 2]
    assert payload['meta']['steps'] == 3 and payload['meta']['rank'] == 1
    # the checkpoint is the state the returned run ended on
    assert payload['meta']['targets'] == sorted(payload['meta']['targets'])
    assert fingerprint['loss_last'] == log[-1]['loss']


def test_resume_reproduces_the_uninterrupted_axis_digest(tmp_path):
    """Two halves == one run: same params, same Adam state, same 6-step axis.

    This is the property that makes resume worth having. If the direction block,
    the Adam moments or the step boundary were off by one, the resumed axis would
    differ from the uninterrupted one and its digest would expose it.
    """
    checkpoint = tmp_path / 'axis.pt.ckpt'
    _, _, full, full_log = _fit_tiny(steps=6)
    _, _, first_half, _ = _fit_tiny(steps=3, checkpoint_path=checkpoint, checkpoint_every=3)
    assert checkpoint.is_file()
    _, _, resumed, resumed_log = _fit_tiny(steps=6, checkpoint_path=checkpoint,
                                           checkpoint_every=3, resume=True)
    assert resumed['axes_sha256'] == full['axes_sha256']
    assert resumed['axes_by_target_sha256'] == full['axes_by_target_sha256']
    assert [entry['loss'] for entry in resumed_log] == [entry['loss'] for entry in full_log]
    assert len(resumed_log) == 6
    assert resumed['resumed_from']['step'] == 3
    assert resumed['resumed_from']['checkpoint'] == str(checkpoint)
    assert len(resumed['resumed_from']['sha256']) == 64
    # the half-fit is NOT the answer: a resume that silently restarted would match
    # the half, but the full digest assertion above proves it continued.
    assert first_half['axes_sha256'] != full['axes_sha256']


def test_resume_refuses_a_shape_mismatch_with_a_typed_code(tmp_path):
    """A rank-1 checkpoint cannot be poured into a rank-2 fit."""
    checkpoint = tmp_path / 'axis.pt.ckpt'
    _fit_tiny(steps=2, checkpoint_path=checkpoint, checkpoint_every=2)
    with pytest.raises(rdo_per_target.RdoPerTargetRefused) as caught:
        _fit_tiny(steps=4, checkpoint_path=checkpoint, checkpoint_every=0, resume=True, rank=2)
    assert caught.value.code == 'FIT_CHECKPOINT_SHAPE'
    assert 'shape' in str(caught.value)


def test_resume_refuses_a_missing_or_foreign_checkpoint(tmp_path):
    with pytest.raises(rdo_per_target.RdoPerTargetRefused) as missing:
        _fit_tiny(steps=1, checkpoint_path=tmp_path / 'absent.ckpt', resume=True)
    assert missing.value.code == 'FIT_CHECKPOINT_MISSING'

    foreign = tmp_path / 'foreign.ckpt'
    torch.save({'axes': torch.ones(2, HIDDEN)}, foreign)
    with pytest.raises(rdo_per_target.RdoPerTargetRefused) as invalid:
        _fit_tiny(steps=1, checkpoint_path=foreign, resume=True)
    assert invalid.value.code == 'FIT_CHECKPOINT_INVALID'


def test_resume_refuses_a_step_budget_below_the_checkpoint(tmp_path):
    checkpoint = tmp_path / 'axis.pt.ckpt'
    _fit_tiny(steps=4, checkpoint_path=checkpoint, checkpoint_every=2)
    with pytest.raises(rdo_per_target.RdoPerTargetRefused) as caught:
        _fit_tiny(steps=3, checkpoint_path=checkpoint, resume=True)
    assert caught.value.code == 'FIT_CHECKPOINT_STEP'
    assert '4' in str(caught.value) and '3' in str(caught.value)


def test_default_off_writes_no_checkpoint_and_keeps_the_digest_stable():
    """The flag is opt-in: no file, and the default axis digest is reproducible."""
    _, _, first, _ = _fit_tiny(steps=3)
    _, _, second, _ = _fit_tiny(steps=3)
    assert first['axes_sha256'] == second['axes_sha256']
    assert 'resumed_from' not in first
    assert not any(path.suffix == '.ckpt' for path in Path('.').glob('*.ckpt'))


def test_resume_refuses_changed_optimizer_hyperparameters(tmp_path):
    """A resume continues the same optimiser; a different --lr is a different fit."""
    checkpoint = tmp_path / 'axis.pt.ckpt'
    _fit_tiny(steps=2, checkpoint_path=checkpoint, checkpoint_every=2, lr=0.1)
    with pytest.raises(rdo_per_target.RdoPerTargetRefused) as caught:
        _fit_tiny(steps=4, checkpoint_path=checkpoint, resume=True, lr=0.2)
    assert caught.value.code == 'FIT_CHECKPOINT_SHAPE'
    assert 'lr' in str(caught.value)
