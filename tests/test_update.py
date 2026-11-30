# SPDX-License-Identifier: AGPL-3.0-or-later
"""The generic additive update engine: the keep guarantee, its limits, and its refusals.

Every block here is a measured claim on a numpy fixture; none of them is satisfied by a
function that only looks plausible.

* ``multibranch`` -- a three-head net with a shared tanh trunk. The edited tensor is ONE
  head ``[out, in]``, deliberately not residual-wide. The retained activations are rank 3
  in an 8-wide input space, so the constraint leaves a real null space. The fitted step
  must leave the recorded head outputs unchanged to < 1e-8 (measured ~1e-15) while the
  measured behaviour loss on that head falls, and the unprojected control -- the same
  truncation applied to the raw gradient -- must move the same outputs by > 1e-2. If the
  projection were a no-op, the first assertion fails; if the control were projected, the
  second does.
* ``rank truncation`` -- a gradient with exactly two singular directions asked for rank 4
  returns rank 2 with ``rank_limited_by='signal'``; asked for rank 1 it returns a rank-1
  step. The delta's matrix rank equals the reported rank.
* ``ridge`` -- a projected gradient with a planted spectrum ``[10, 1, 0.05]``. The
  reported condition number of the ridge normal matrix must fall monotonically as ridge
  grows (from ``cond_raw**2`` toward 1), ``cond_raw`` must not move (the design is
  untouched), and the predicted keep change must stay at the float64 floor for every
  ridge value. Conditioning improves; the guarantee is not part of the trade.
* ``refusals`` -- empty/degenerate/full-span kept sets, bad ranks, bad ridge, bad operands
  and a gradient with no protected signal all refuse with a stable code, and every code
  has an explainer entry. The codes are the API; prose is not.
* ``torch-free`` -- importing the module in a fresh interpreter leaves ``torch`` out of
  ``sys.modules``.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jdewitt import errors, update
from jdewitt.errors import UpdateRefused

ROOT = Path(__file__).resolve().parent.parent
IN_DIM, OUT_DIM, KEEP_RANK, BRANCHES = 8, 5, 3, 3


# ---------------------------------------------------------------- the CPU fixture
def multibranch(seed=0, in_dim=IN_DIM, out_dim=OUT_DIM, keep_rank=KEEP_RANK,
                branches=BRANCHES, n_keep=48, n_behaviour=64):
    """A synthetic multi-branch net: shared tanh trunk, ``branches`` linear heads.

    Returns the trunk activations, the kept rows (rank ``keep_rank`` in ``in_dim``
    dimensions on purpose -- a full-rank kept set would leave no null space and the
    engine would rightly refuse), the behaviour gradient for head 0, and the heads.
    """
    rng = np.random.default_rng(seed)
    trunk = rng.normal(size=(in_dim, in_dim)) / np.sqrt(in_dim)
    heads = [rng.normal(size=(out_dim, in_dim)) / np.sqrt(in_dim) for _ in range(branches)]
    basis = rng.normal(size=(keep_rank, in_dim))          # kept rows live in this span
    kept = rng.normal(size=(n_keep, keep_rank)) @ basis
    inputs = np.tanh(rng.normal(size=(n_behaviour, in_dim)) @ trunk)
    target = heads[0] + 0.6 * rng.normal(size=heads[0].shape) / np.sqrt(in_dim)
    desired = inputs @ target.T
    grad = (inputs @ heads[0].T - desired).T @ inputs / len(inputs)
    return {'heads': heads, 'kept': kept, 'inputs': inputs, 'desired': desired, 'grad': grad}


def mse(weight, inputs, desired):
    return 0.5 * float(np.mean(np.sum((inputs @ weight.T - desired) ** 2, axis=1)))


def planted_gradient(out_dim=OUT_DIM, in_dim=IN_DIM, singular=(10.0, 1.0, 0.05), seed=7):
    """A gradient whose kept-complement spectrum IS ``singular``; kept rows along e0."""
    rng = np.random.default_rng(seed)
    left, _ = np.linalg.qr(rng.normal(size=(out_dim, len(singular))))
    kept = np.zeros((5, in_dim))
    kept[:, 0] = [1.0, 2.0, 3.0, -1.0, 0.5]              # rank 1, so 7 free dimensions
    grad = np.zeros((out_dim, in_dim))
    for index, value in enumerate(singular):
        grad[:, index + 1] = value * left[:, index]      # columns e1.. : orthogonal to e0
    return grad, kept


# ---------------------------------------------------------------- the headline claim
def test_multibranch_keep_guarantee_and_behaviour_drop():
    fixture = multibranch()
    weight, kept, inputs, desired = fixture['heads'][0], fixture['kept'], fixture['inputs'], fixture['desired']
    grad = fixture['grad']

    before = mse(weight, inputs, desired)
    fitted = update.fit_additive_delta(grad, kept, rank=2, lr=1.0, ridge=1e-9)
    diagnostics = fitted.diagnostics

    # The constraint is structural: B is orthogonal to every recorded kept row.
    assert np.linalg.norm(kept @ fitted.B) < 1e-12
    # Predicted retained-output change: the task's 1e-8 bar, with four orders to spare.
    assert diagnostics['predicted_keep_change_max'] < 1e-8
    assert diagnostics['predicted_keep_change_norm'] < 1e-8
    assert diagnostics['predicted_keep_change_norm'] < 1e-12
    assert diagnostics['predicted_keep_change_relative'] < 1e-14
    # And the measured change on the same rows is the same number, not a prediction only.
    assert np.abs(kept @ update.delta(fitted).T).max() < 1e-8

    after = mse(update.apply_update(weight, fitted), inputs, desired)
    assert diagnostics['predicted_behaviour_drop'] > 0.0
    assert after < 0.5 * before, (before, after)
    # The step is the reported rank, not a full-rank matrix wearing a rank label.
    assert np.linalg.matrix_rank(update.delta(fitted)) == 2
    # The kept rows still pin a real null space, and the update uses it.
    assert diagnostics['keep_rank'] == KEEP_RANK
    assert diagnostics['null_dim'] == IN_DIM - KEEP_RANK
    assert 0.0 < diagnostics['behaviour_fraction_available'] <= 1.0


def test_the_unprojected_control_moves_the_retained_outputs():
    """Same truncation, raw gradient: this is what the engine must NOT ship."""
    fixture = multibranch()
    kept, grad = fixture['kept'], fixture['grad']
    A, B, rank, _ = update._truncated_step(grad, 2, 1.0, 1e-9)
    assert rank == 2
    control = -(A @ B.T)
    moved = kept @ control.T
    assert np.abs(moved).max() > 1e-2
    assert np.linalg.norm(moved) > 1e-2
    # And it does buy a bigger first-order drop -- the projection costs behaviour, which
    # is why the guarantee is a trade and not a free lunch.
    assert np.sum(grad * -control) > 0.0


# ---------------------------------------------------------------- rank truncation
def test_rank_truncation_records_the_signal_rank():
    rng = np.random.default_rng(3)
    left, _ = np.linalg.qr(rng.normal(size=(OUT_DIM, 2)))
    kept = np.zeros((5, IN_DIM))
    kept[:, 0] = [1.0, 2.0, 3.0, -1.0, 0.5]
    grad = 3.0 * np.outer(left[:, 0], np.eye(IN_DIM)[1]) + np.outer(left[:, 1], np.eye(IN_DIM)[2])

    fitted = update.fit_additive_delta(grad, kept, rank=4, lr=1.0, ridge=0.0)
    assert fitted.diagnostics['rank'] == 2
    assert fitted.diagnostics['rank_requested'] == 4
    assert fitted.diagnostics['rank_limited_by'] == 'signal'
    assert np.linalg.matrix_rank(update.delta(fitted)) == 2
    assert np.linalg.norm(kept @ fitted.B) < 1e-12

    top = update.fit_additive_delta(grad, kept, rank=1, lr=1.0, ridge=0.0)
    assert top.diagnostics['rank'] == 1
    assert top.diagnostics['rank_limited_by'] is None
    assert np.linalg.matrix_rank(update.delta(top)) == 1
    # The rank-1 step keeps only the dominant direction, so its drop is strictly smaller.
    assert top.diagnostics['predicted_behaviour_drop'] < fitted.diagnostics['predicted_behaviour_drop']


def test_non_square_tensors_are_first_class():
    """A selected tensor is any [out, in], including out < in and out > in."""
    rng = np.random.default_rng(11)
    for out_dim, in_dim in ((3, 9), (9, 3)):
        kept = rng.normal(size=(6, 1)) @ rng.normal(size=(1, in_dim))
        grad = rng.normal(size=(out_dim, in_dim))
        fitted = update.fit_additive_delta(grad, kept, rank=2)
        assert update.delta(fitted).shape == (out_dim, in_dim)
        assert fitted.diagnostics['predicted_keep_change_norm'] < 1e-8
        assert fitted.diagnostics['predicted_behaviour_drop'] > 0.0


# ---------------------------------------------------------------- ridge
def test_ridge_improves_the_solve_conditioning_without_moving_the_guarantee():
    singular = np.array([10.0, 1.0, 0.05])
    grad, kept = planted_gradient(singular=tuple(singular))
    base = update.fit_additive_delta(grad, kept, rank=3, lr=1.0, ridge=0.0)
    assert base.diagnostics['cond_raw'] == pytest.approx(singular[0] / singular[-1], rel=1e-12)
    assert base.diagnostics['cond'] == pytest.approx(base.diagnostics['cond_raw'] ** 2, rel=1e-12)

    ladder = (0.0, 1e-6, 1e-4, 1e-2, 1.0, 100.0)
    conditioning, drops = [], []
    for ridge in ladder:
        fitted = update.fit_additive_delta(grad, kept, rank=3, lr=1.0, ridge=ridge)
        diagnostics = fitted.diagnostics
        # The design -- and therefore the guarantee -- is untouched by ridge.
        assert diagnostics['cond_raw'] == pytest.approx(base.diagnostics['cond_raw'], rel=1e-12)
        assert np.linalg.norm(kept @ fitted.B) < 1e-12
        assert diagnostics['predicted_keep_change_norm'] < 1e-8
        assert diagnostics['predicted_keep_change_norm'] < 1e-14 * max(1.0, np.linalg.norm(update.delta(fitted)))
        # The reported condition number is the ridge normal matrix's, and it falls.
        expected = (singular[0] ** 2 + ridge) / (singular[-1] ** 2 + ridge)
        assert diagnostics['cond'] == pytest.approx(expected, rel=1e-9)
        conditioning.append(diagnostics['cond'])
        drops.append(diagnostics['predicted_behaviour_drop'])
    assert all(later < earlier for earlier, later in zip(conditioning, conditioning[1:]))
    assert conditioning[-1] < 2.0
    # Damping costs progress: ridge may only shrink the predicted drop, never grow it.
    assert all(later <= earlier for earlier, later in zip(drops, drops[1:]))
    assert all(drop > 0.0 for drop in drops)


# ---------------------------------------------------------------- refusals
def _baseline():
    grad, kept = planted_gradient()
    return grad, kept


@pytest.mark.parametrize('case', [
    ('UPDATE_KEEP_EMPTY', 'kept', np.zeros((0, IN_DIM))),
    ('UPDATE_KEEP_DEGENERATE', 'kept', np.zeros((4, IN_DIM))),
    ('UPDATE_KEEP_DEGENERATE', 'kept', 1e-15 * np.ones((4, IN_DIM))),
    ('UPDATE_NULL_SPACE_EMPTY', 'kept', np.eye(IN_DIM)),
], ids=['empty-keep', 'zero-keep', 'rounding-only-keep', 'full-span-keep'])
def test_degenerate_keep_sets_refuse_with_a_stable_code(case):
    code, field, value = case
    grad, kept = _baseline()
    kwargs = {'grad': grad, 'kept': kept} if field == 'grad' else {'grad': grad, 'kept': value}
    with pytest.raises(UpdateRefused) as caught:
        update.fit_additive_delta(kwargs['grad'], kwargs['kept'], rank=2)
    assert caught.value.code == code
    assert errors.error_code(caught.value) == code
    assert errors.explain_error(code)['agent_action']


@pytest.mark.parametrize('kwargs, code', [
    ({'rank': 0}, 'UPDATE_RANK_INVALID'),
    ({'rank': -2}, 'UPDATE_RANK_INVALID'),
    ({'rank': 2.0}, 'UPDATE_RANK_INVALID'),
    ({'rank': 9}, 'UPDATE_RANK_INVALID'),                 # > min(out, in) = 5
    ({'lr': 0.0}, 'UPDATE_INPUT'),
    ({'lr': None}, 'UPDATE_INPUT'),
    ({'ridge': -1e-3}, 'UPDATE_RIDGE_INVALID'),
    ({'ridge': float('nan')}, 'UPDATE_RIDGE_INVALID'),
    ({'ridge': 'damp'}, 'UPDATE_RIDGE_INVALID'),
], ids=['rank-zero', 'rank-negative', 'rank-float', 'rank-past-tensor',
        'lr-zero', 'lr-none', 'ridge-negative', 'ridge-nan', 'ridge-text'])
def test_bad_operands_refuse_with_a_stable_code(kwargs, code):
    grad, kept = _baseline()
    rank = kwargs.get('rank', 2)
    rest = {key: value for key, value in kwargs.items() if key != 'rank'}
    with pytest.raises(UpdateRefused) as caught:
        update.fit_additive_delta(grad, kept, rank, **rest)
    assert caught.value.code == code
    assert errors.error_code(caught.value) == code
    assert errors.explain_error(code)['meaning']


def test_rank_past_the_null_space_refuses():
    """The retained grid, not the tensor size, can be the tighter cap."""
    rng = np.random.default_rng(5)
    kept = rng.normal(size=(12, 6)) @ rng.normal(size=(6, IN_DIM))   # rank 6 -> 2 free dims
    grad = rng.normal(size=(OUT_DIM, IN_DIM))
    with pytest.raises(UpdateRefused) as caught:
        update.fit_additive_delta(grad, kept, rank=3)
    assert caught.value.code == 'UPDATE_RANK_EXCEEDS_NULL'
    assert errors.error_code(caught.value) == 'UPDATE_RANK_EXCEEDS_NULL'
    assert errors.explain_error('UPDATE_RANK_EXCEEDS_NULL')['agent_action']


@pytest.mark.parametrize('grad, code', [
    (np.zeros((OUT_DIM, IN_DIM - 1)), 'UPDATE_INPUT'),    # width disagrees with kept
    (np.zeros(IN_DIM), 'UPDATE_INPUT'),                   # not 2-D
    (np.full((OUT_DIM, IN_DIM), np.nan), 'UPDATE_INPUT'),  # non-finite
], ids=['width-mismatch', 'not-a-matrix', 'non-finite'])
def test_bad_gradients_refuse_with_a_stable_code(grad, code):
    _grad, kept = _baseline()
    with pytest.raises(UpdateRefused) as caught:
        update.fit_additive_delta(grad, kept, rank=2)
    assert caught.value.code == code


def test_gradient_with_no_protected_signal_refuses():
    """The gradient lives entirely in the kept span: no step both protects and moves."""
    kept = np.zeros((4, IN_DIM))
    kept[:, :4] = np.eye(4)                               # rank 4, spans e0..e3
    direction = np.arange(1.0, 5.0)
    grad = np.outer(np.linspace(1.0, 2.0, OUT_DIM), np.concatenate([direction, np.zeros(IN_DIM - 4)]))
    with pytest.raises(UpdateRefused) as caught:
        update.fit_additive_delta(grad, kept, rank=2)
    assert caught.value.code == 'UPDATE_NO_SIGNAL'
    assert errors.error_code(caught.value) == 'UPDATE_NO_SIGNAL'


# ---------------------------------------------------------------- the small API
def test_predicted_change_shapes_sign_and_ldr_scaling():
    fixture = multibranch()
    kept, grad = fixture['kept'], fixture['grad']
    fitted = update.fit_additive_delta(grad, kept, rank=2, lr=1.0, ridge=0.0)
    step = update.delta(fitted)
    assert np.allclose(step, -(fitted.A @ fitted.B.T))

    batch = update.predicted_change(fitted, kept)
    assert batch.shape == (len(kept), OUT_DIM)
    assert np.allclose(batch, kept @ step.T)          # the actual change, sign included
    single = update.predicted_change(fitted, kept[0])
    assert single.shape == (OUT_DIM,)
    assert np.allclose(single, batch[0])
    # A plain (A, B) pair is accepted, so a caller need not carry the wrapper.
    assert np.allclose(update.predicted_change((fitted.A, fitted.B), kept), batch)

    doubled = update.fit_additive_delta(grad, kept, rank=2, lr=2.0, ridge=0.0)
    assert np.allclose(update.delta(doubled), 2.0 * step)
    assert doubled.diagnostics['predicted_behaviour_drop'] == pytest.approx(
        2.0 * fitted.diagnostics['predicted_behaviour_drop'], rel=1e-12)


def test_engine_imports_no_torch():
    """A fresh interpreter that imports the engine never loads torch."""
    probe = ('import sys; import jdewitt.update; '
             'print(int("torch" in sys.modules))')
    result = subprocess.run([sys.executable, '-c', probe], cwd=str(ROOT),
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '0', result.stdout
