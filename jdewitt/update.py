# SPDX-License-Identifier: AGPL-3.0-or-later
"""A generic per-tensor additive low-rank update with a null-space keep guarantee.

Every existing edit in this tree is tied to a writeback geometry. ``rdo-pt`` moves a
residual writer with ``W <- W - A (A^T W)``, which only exists for a tensor whose
output width is the residual width and whose input activations were captured for that
same tensor. This module is the geometry-free version the brief asks for: it edits ANY
two-dimensional tensor ``theta`` by adding a low-rank matrix

    Delta theta = -A B^T,          A [out, r], B [in, r]

chosen so the behaviour objective falls to first order while the recorded retained
outputs do not move. Nothing here needs torch, a model, or a capture hook: the caller
supplies the gradient and the recorded inputs as arrays.

The algebra
-----------
Let ``theta`` be ``[out, in]``, ``H`` the retained inputs ``[kept, in]`` (rows are the
activations the edited tensor actually saw on the corpus that must be preserved), and
``G = dL/dtheta`` the behaviour gradient ``[out, in]``. For a linear map the edited
output on a kept row ``h`` is ``theta h``, so

    (theta + Delta theta) h - theta h = -A (B^T h).

The retained outputs therefore stay put for EVERY kept row when ``B^T h = 0``, i.e.
when ``B``'s columns are orthogonal to the row space of ``H``. That is the whole
constraint, and it is a constraint on ``B`` alone -- ``A`` is free.

1. ``H = U_h S_h V_h^T`` (thin). ``Q = V_h[:, :rank(H)]`` spans the kept inputs;
   ``P = I - Q Q^T`` projects onto their orthogonal complement. ``rank(H)`` uses the
   numpy numerical-rank convention (``max(shape) * eps * s_max``) with the absolute
   floor :data:`jdewitt.nullspace.DEGENERATE_S_MAX`.
2. ``M = G P`` is the behaviour gradient with the kept-input components removed. Its
   right singular vectors lie in ``range(P)`` by construction (``M^T = P G^T``), so a
   truncation ``M_r = U_r S_r V_r^T`` names admissible directions directly -- the
   complement basis is never materialised, which keeps the cost at the gradient's
   factorisation rather than an ``[in, in]`` matrix.
3. The input factor is ``B = V_r S_r``. Its Gram is ``B^T B = diag(s_i^2)``, so the
   coefficient solve is a ridge regression on a design whose conditioning is exactly
   the projected behaviour spectrum; ``ridge`` damps directions whose signal is below
   ``sqrt(ridge)`` and the normal matrix ``diag(s_i^2) + ridge I`` becomes better
   conditioned as ``ridge`` grows. The output factor is that solve's solution,

       A = lr * M_r B (B^T B + ridge I)^{-1}
         = lr * U_r diag(s_i^2 / (s_i^2 + ridge)),

   and ``Delta theta = -A B^T``. With ``ridge = 0`` this is the truncated SVD step on
   the projected gradient; with ``ridge > 0`` it is the Tikhonov-damped version.

Because ``ridge`` changes only ``A`` and never ``B``'s column space, no ridge value can
break the keep guarantee -- ``tests/test_update.py`` holds the predicted keep change at
the float64 floor across a ridge ladder while the reported conditioning falls.

What the guarantee is, exactly
-------------------------------
* On the RECORDED rows the change is ``-A (B^T h_j) = 0`` in exact arithmetic and
  ``O(eps * kappa * ||A|| ||h_j||)`` in float64. This is a statement about the linear
  map at those inputs, not about the whole network.
* On a nonlinear net the same statement holds to FIRST ORDER at those inputs:
  ``delta f(h_j) = J(h_j) Delta theta h_j + O(||Delta theta h_j||^2)``, and the first
  term is the recorded one only if ``H`` is the input this tensor actually receives.
* It says nothing about unrecorded inputs, about second-order effects of a large step,
  or about any nonlinearity downstream of the edited tensor. ``docs/UPDATE.md`` states
  this boundary in one place; do not quote the guarantee without it.

This module deliberately does not rewire ``rdo-pt``. It is the engine a caller can point
at a selected tensor, with the geometry left to the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NoReturn

import numpy as np

from .errors import UpdateRefused
from .nullspace import DEGENERATE_S_MAX

__all__ = ['AdditiveUpdate', 'apply_update', 'delta', 'fit_additive_delta', 'predicted_change']

_EPS = float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class AdditiveUpdate:
    """A fitted step ``Delta theta = -A B^T`` and the diagnostics behind it.

    Unpacks as ``A, B, diagnostics`` so a caller that only wants the two factors does not
    have to know the wrapper. ``A`` already carries ``lr``: ``delta(update)`` is the step
    that was fitted, not the unit direction it came from.
    """

    A: np.ndarray
    B: np.ndarray
    diagnostics: dict

    def __iter__(self):
        yield self.A
        yield self.B
        yield self.diagnostics

    def __len__(self):
        return 3

    @property
    def rank(self):
        return int(self.A.shape[1])


def _refuse(code, message) -> NoReturn:
    raise UpdateRefused(code, message)


def _matrix(value, name):
    """A finite 2-D float64 view of ``value``; the shape is part of the contract."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        _refuse('UPDATE_INPUT', f'{name} must be a 2-D array [rows, width]; got shape {np.shape(value)}')
    if array.size and not np.isfinite(array).all():
        _refuse('UPDATE_INPUT', f'{name} carries NaN/Inf; a non-finite {name} cannot define a step')
    return array


def _numerical_rank(singular, shape):
    """Count of singular values above ``max(shape) * eps * s_max``, with the absolute floor."""
    s_max = float(singular[0]) if singular.size else 0.0
    if s_max <= DEGENERATE_S_MAX:
        return 0
    tolerance = max(shape) * _EPS * s_max
    return int(np.count_nonzero(singular > tolerance))


def _factors(update):
    """``(A, B)`` from an :class:`AdditiveUpdate` or a plain ``(A, B[, diagnostics])``."""
    if isinstance(update, AdditiveUpdate):
        return update.A, update.B
    if not isinstance(update, (tuple, list)):
        _refuse('UPDATE_INPUT', 'update must be an AdditiveUpdate or an (A, B) pair')
    if len(update) < 2:
        _refuse('UPDATE_INPUT', 'update must be an AdditiveUpdate or an (A, B) pair')
    A = np.asarray(update[0], dtype=np.float64)
    B = np.asarray(update[1], dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2:
        _refuse('UPDATE_INPUT', f'A and B must be 2-D; got {A.shape} and {B.shape}')
    if A.shape[0] < 1 or A.shape[1] < 1 or B.shape[1] != A.shape[1]:
        _refuse('UPDATE_INPUT', f'A [out, r] and B [in, r] disagree: {A.shape} vs {B.shape}')
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        _refuse('UPDATE_INPUT', 'A or B carries NaN/Inf; a non-finite update has no delta')
    return A, B


def _rows(activations, width, name):
    """A ``[n, width]`` float64 block plus whether the caller passed a single row."""
    array = np.asarray(activations, dtype=np.float64)
    single = array.ndim == 1
    if single:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        _refuse('UPDATE_INPUT', f'{name} must be [width] or [n, width]; got shape {np.shape(activations)}')
    if array.shape[1] != width:
        _refuse('UPDATE_INPUT', f'{name} width {array.shape[1]} does not match the update input width {width}')
    if array.size and not np.isfinite(array).all():
        _refuse('UPDATE_INPUT', f'{name} carries NaN/Inf')
    return array, single


def _truncated_step(matrix, rank, lr, ridge):
    """Best rank-``rank`` ridge-damped factorisation of ``matrix``: ``(A, B, rank, s)``.

    Private on purpose: called on a keep-projected gradient it is the engine; called on a
    raw gradient it is the deliberately unsafe control the tests use to show that the
    projection -- not the truncation -- is what protects the retained outputs.
    """
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    step_rank = min(int(rank), _numerical_rank(singular, matrix.shape))
    left, singular, right = left[:, :step_rank], singular[:step_rank], right[:step_rank].T
    if step_rank == 0:
        return (np.zeros((matrix.shape[0], 0)), np.zeros((matrix.shape[1], 0)), 0, singular)
    # B carries the projected behaviour signal, so B^T B = diag(s^2) is the design Gram
    # the ridge solve conditions; A is the ridge-regression coefficient matrix.
    B = right * singular
    gains = singular**2 / (singular**2 + ridge)
    A = lr * left * gains
    return A, B, step_rank, singular


def fit_additive_delta(grad_behaviour, activations_keep, rank, lr=1.0, ridge=0.0,
                       keep_outputs=None, tasks=None):
    """Fit ``Delta theta = -A B^T`` for any selected tensor.

    Parameters
    ----------
    grad_behaviour : array [out, in]
        Gradient of the behaviour objective with respect to the tensor. One step of the
        first-order model ``dL ~= <G, Delta theta>`` is all this is used for.
    activations_keep : array [kept, in]
        The tensor's recorded INPUT activations on the corpus whose outputs must not
        move. Rows are samples; the width must be the tensor's input width. For a
        higher-rank tensor, flatten it to ``[out, in]`` and flatten the activations the
        same way -- the guarantee is about this reshape.
    keep_outputs : array [kept, out], optional
        The tensor's recorded OUTPUT on the same kept rows (``W h``). Supplying it is what
        turns the protected arm into a reportable one: the retained-output cosine, the
        paired per-row regressions and their interval all need the write before and
        after, and the behaviour gradient alone does not carry it. Omitted, the
        diagnostics say ``retained.measured == 0`` rather than implying a check ran.
    tasks : list of (name, [row indices]), optional
        Task grouping inside ``keep_outputs`` for the paired regressions, so a step that
        protects the aggregate while rotating one task is visible as that task.
    rank : int
        Maximum rank of the added matrix.
    lr : float
        Step scale folded into ``A``.
    ridge : float
        Non-negative Tikhonov damping on the coefficient solve. Larger values improve
        the conditioning of ``diag(s^2) + ridge I`` and damp weak directions; they never
        move ``B``'s column space, so the keep guarantee is independent of ``ridge``.

    Returns
    -------
    AdditiveUpdate
        Unpacks as ``A, B, diagnostics``. ``diagnostics`` carries the effective rank,
        ``cond`` (condition number of the ridge normal matrix), ``cond_raw`` (the
        projected behaviour spectrum's own conditioning), the predicted first-order
        behaviour drop, and the predicted keep change norm/max on the recorded rows.

    Raises
    ------
    UpdateRefused
        With a stable code: ``UPDATE_INPUT``, ``UPDATE_RANK_INVALID``,
        ``UPDATE_RANK_EXCEEDS_NULL``, ``UPDATE_RIDGE_INVALID``, ``UPDATE_KEEP_EMPTY``,
        ``UPDATE_KEEP_DEGENERATE``, ``UPDATE_NULL_SPACE_EMPTY``, ``UPDATE_NO_SIGNAL``.
    """
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
        _refuse('UPDATE_RANK_INVALID', f'rank must be an integer; got {rank!r}')
    rank = int(rank)
    if rank < 1:
        _refuse('UPDATE_RANK_INVALID', f'rank must be >= 1; got {rank}')
    try:
        lr = float(lr)
    except (TypeError, ValueError):
        _refuse('UPDATE_INPUT', f'lr must be a real number; got {lr!r}')
    try:
        ridge = float(ridge)
    except (TypeError, ValueError):
        _refuse('UPDATE_RIDGE_INVALID', f'ridge must be a real number; got {ridge!r}')
    if not np.isfinite(lr) or lr <= 0.0:
        _refuse('UPDATE_INPUT', f'lr must be a positive finite step size; got {lr!r}')
    if not np.isfinite(ridge) or ridge < 0.0:
        _refuse('UPDATE_RIDGE_INVALID', f'ridge must be finite and >= 0; got {ridge!r}')
    grad = _matrix(grad_behaviour, 'grad_behaviour')
    keep = _matrix(activations_keep, 'activations_keep')
    out_dim, in_dim = grad.shape
    if keep.shape[1] != in_dim:
        _refuse('UPDATE_INPUT', f'activations_keep width {keep.shape[1]} does not match the '
                                f'gradient input width {in_dim}')
    if rank > min(out_dim, in_dim):
        _refuse('UPDATE_RANK_INVALID', f'rank {rank} exceeds the {out_dim}x{in_dim} tensor: '
                                       f'at most {min(out_dim, in_dim)}')
    if keep.shape[0] == 0:
        _refuse('UPDATE_KEEP_EMPTY', 'activations_keep has no rows: there is no retained output '
                                     'to protect, so a "protected" step would be a claim with no '
                                     'evidence')
    _unused, keep_singular, keep_right = np.linalg.svd(keep, full_matrices=False)
    keep_rank = _numerical_rank(keep_singular, keep.shape)
    if keep_rank == 0:
        _refuse('UPDATE_KEEP_DEGENERATE', 'activations_keep has numerical rank 0 (all-zero or only '
                                          'rounding noise): the retained outputs define no input '
                                          'subspace, so the keep guarantee would be vacuous')
    null_dim = in_dim - keep_rank
    if null_dim == 0:
        _refuse('UPDATE_NULL_SPACE_EMPTY', f'activations_keep spans all {in_dim} input dimensions: '
                                           'no non-zero step leaves every retained output fixed')
    if rank > null_dim:
        _refuse('UPDATE_RANK_EXCEEDS_NULL', f'rank {rank} exceeds the {null_dim}-dimensional space '
                                            f'left free by {keep_rank} retained directions')
    basis = keep_right[:keep_rank].T                     # [in, keep_rank], orthonormal
    projected = grad - (grad @ basis) @ basis.T          # = G (I - Q Q^T)
    A, B, step_rank, spectrum = _truncated_step(projected, rank, lr, ridge)
    if step_rank == 0:
        _refuse('UPDATE_NO_SIGNAL', 'the behaviour gradient has no component outside the retained-'
                                    'activation span: no protected step reduces the objective to '
                                    'first order')
    update = AdditiveUpdate(A=A, B=B, diagnostics={})
    change = predicted_change(update, keep)
    step = delta(update)
    gradient_norm = float(np.linalg.norm(grad))
    projected_norm = float(np.linalg.norm(projected))
    step_norm = float(np.linalg.norm(step))
    keep_norm = float(np.linalg.norm(keep))
    keep_change_norm = float(np.linalg.norm(change))
    diagnostics = {
        'rank': step_rank,
        'rank_requested': rank,
        'rank_limited_by': 'signal' if step_rank < rank else None,
        'out_dim': int(out_dim),
        'in_dim': int(in_dim),
        'lr': float(lr),
        'ridge': float(ridge),
        'keep_samples': int(keep.shape[0]),
        'keep_rank': int(keep_rank),
        'null_dim': int(null_dim),
        'keep_cond': float(keep_singular[0] / keep_singular[keep_rank - 1]),
        # The reported condition number is the one ridge acts on: the normal matrix of
        # the coefficient solve, diag(s^2) + ridge I. cond_raw is the undamped spectrum.
        'cond': float((spectrum[0] ** 2 + ridge) / (spectrum[-1] ** 2 + ridge)),
        'cond_raw': float(spectrum[0] / spectrum[-1]),
        'spectrum': [float(value) for value in spectrum],
        'predicted_behaviour_drop': float(np.sum(grad * -step)),
        'predicted_keep_change_norm': keep_change_norm,
        'predicted_keep_change_max': float(np.abs(change).max()) if change.size else 0.0,
        # Scale-free residual: ||Delta theta H^T||_F / (||Delta theta||_F ||H||_F) <= 1 by
        # submultiplicativity, and ~eps at the SVD's numerical rank. This is the number to
        # read on a real capture, where activations are not O(1).
        'predicted_keep_change_relative': (keep_change_norm / (step_norm * keep_norm)
                                           if step_norm and keep_norm else None),
        'behaviour_fraction_available': (projected_norm / gradient_norm) if gradient_norm else None,
    }
    # Every protected arm carries the same retained read (Task 6.5): a paired
    # output-cosine with a worst row and an interval, not a claim that it was protected.
    from .nullspace import RETAINED_TOLERANCE, retained_report

    if keep_outputs is None:
        diagnostics['retained'] = {
            'measured': 0,
            'note': 'no keep_outputs supplied: the retained-output cosine is UNMEASURED for '
                    'this arm. Pass the kept rows\' module outputs (W h for this tensor) to '
                    'measure it -- the direction guarantee alone is not an output claim',
        }
    else:
        outputs = _matrix(keep_outputs, 'keep_outputs')
        if outputs.shape[0] != keep.shape[0]:
            _refuse('UPDATE_INPUT', f'keep_outputs has {outputs.shape[0]} row(s) but '
                                    f'activations_keep has {keep.shape[0]}')
        if outputs.shape[1] != A.shape[0]:
            _refuse('UPDATE_INPUT', f'keep_outputs width {outputs.shape[1]} does not match '
                                    f'the step out width {A.shape[0]}')
        after = outputs + change
        diagnostics['retained'] = retained_report(outputs, after, tolerance=RETAINED_TOLERANCE)
        if tasks:
            grouped = {}
            for name, rows in tasks:
                indices = np.asarray(sorted({int(row) for row in rows}), dtype=np.int64)
                if indices.size == 0 or int(indices.max()) >= outputs.shape[0]:
                    _refuse('UPDATE_INPUT', f'task {name!r} names row(s) outside keep_outputs')
                block = retained_report(outputs[indices], after[indices],
                                        tolerance=RETAINED_TOLERANCE)
                block.pop('uncertainty', None)
                grouped[str(name)] = block
            diagnostics['retained_tasks'] = grouped
    return AdditiveUpdate(A=A, B=B, diagnostics=diagnostics)


def delta(update):
    """The step ``-A B^T`` for an :class:`AdditiveUpdate` (or an ``(A, B)`` pair)."""
    A, B = _factors(update)
    return -(A @ B.T)


def apply_update(tensor, update):
    """``tensor + delta(update)``; the caller decides whether that result is applied."""
    array = np.asarray(tensor, dtype=np.float64)
    A, B = _factors(update)
    if array.shape != (A.shape[0], B.shape[0]):
        _refuse('UPDATE_INPUT', f'tensor shape {array.shape} does not match the update '
                                f'{[A.shape[0], B.shape[0]]}')
    return array + delta((A, B))


def predicted_change(update, activations):
    """``Delta theta @ h`` for each row ``h`` of ``activations``.

    Returns ``[n, out]`` for an ``[n, in]`` block and ``[out]`` for a single ``[in]``
    vector. This is the linear-map change the guarantee is about: it is ~0 on the
    recorded kept rows by construction, and it is the first-order prediction on any
    other row -- not a claim about a nonlinear net's output there.
    """
    A, B = _factors(update)
    rows, single = _rows(activations, B.shape[0], 'activations')
    change = -((rows @ B) @ A.T)
    return change[0] if single else change
