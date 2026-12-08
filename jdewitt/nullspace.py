# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capability-protected directions: keep a rank-1 removal off the writes a corpus needs.

The operator ``jdewitt.rdo_per_target`` fits removes one direction ``a`` per writeback
tensor from the frozen weight:

    W' = W - a (a^T W)                       # a unit, W [out, in]

A capability corpus put through the *unedited* model writes ``B = W H`` at that tensor,
where ``H`` ``[in, n]`` holds the target module's INPUT activations over ``n`` corpus
positions (the module's output is ``W H`` plus its bias, and the bias is untouched by the
rank subtraction). So the edit moves those writes by

    W' H - W H = -a (a^T W H) = -a (a^T B)

and requiring that to vanish for every retained position means

    a^T B = 0      i.e. a is orthogonal to the COLUMN SPACE of B = W H.

:func:`protect_direction` is that projection: it removes the span(B) component of ``a``
and renormalises, and reports what the projection cost (norm retained, cosine to the
unprojected direction, the rank and conditioning of ``B``). A ``B`` with no rank -- a
target the corpus never writes through, or a corpus slice too short to carry anything --
returns ``a`` unchanged with ``degenerate`` set, because projecting onto an empty space
is not a projection and silently returning a renormalised vector would claim a protection
that does not exist.

Why the projection is safe inside the optimiser
-----------------------------------------------
``a -> (I - Q Q^T) a`` for a FIXED orthonormal ``Q`` is linear, so the gradient of the
loss through the projected direction is the gradient of the projected forward pass; Adam
still descends the same objective, on the sub-manifold where the constraint holds. The
basis ``Q`` is built ONCE per target from the frozen weight and the captured inputs
(:func:`projector`) and never depends on the parameter being optimised, which is what
makes the projection a constant operator rather than a differentiable projection whose
derivative would also have to be tracked.

The torch half (:func:`project_direction`, :func:`project_rows`) is the same operator as a
differentiable expression, so the fit can apply it per step; the numpy half
(:func:`protect_direction`) is the reference and the diagnostic. Both use the same basis
and the same :data:`UNIT_FLOOR`, and ``tests/test_rdo_null_space.py`` holds them to each
other.

Second mode: the ridge-whitened (LEACE-style) projection
-------------------------------------------------------
``a^T B = 0`` protects the ``n`` corpus positions that were *shown*. A finite capture does
not resolve the whole keep distribution: a direction the retention writes vary along
strongly -- a nuisance mode correlated with the fitted direction -- can carry almost no
energy on those ``n`` rows and be left untouched, and then a held-out corpus position
writes through it. :func:`leace_operator` is the covariance-aware form of the same
constraint. It estimates the keep covariance ``Sigma = C C^T / (n - 1) + ridge I`` from the
captured writes ``C`` (centred), whiten it exactly as
:func:`jdewitt.erasure.leace_factors` does (``sqrt``/``rsqrt`` of ``variance + ridge``
along the covariance's own axes), and takes the basis of the *whitened* keep writes. The
protected direction is

    a' = Sigma^{-1/2} (I - U U^T) Sigma^{1/2} a ,      U = orthonormal basis of span(Sigma^{-1/2} B)

which still satisfies ``a'^T B = 0`` -- multiply it out -- but chooses, among the
directions orthogonal to the captured writes, the one the *covariance* says the keep
distribution varies along least. ``ridge`` enters the whitening (``Sigma + ridge I``) and
sets its numerical conditioning; it does NOT move the protected subspace, and
:func:`leace_protect` therefore returns the same direction for every positive ridge. That
is a theorem, not an oversight: ``Sigma``'s eigenbasis leaves ``span(B)`` invariant, so
the whitening is a congruence that commutes with the projector and cancels. The ridge's
observable effects are the scale of the whitened diagnostics and the round trip's float32
error, which grows like ``1/sqrt(ridge)`` (measured in ``tests/test_nullspace_leace.py``).

The honest boundary: when the covariance is estimated from exactly the rows the span mode
already protects, the two operators coincide to rounding, and in general the covariance
mode is the span projection over the covariance's span -- so ``span`` at
``N = len(capture)`` gives the same direction. ``tests/test_nullspace_leace.py`` pins both
identities; they are what proves the mode is the same guarantee in a different metric, not
a second religion. What the mode buys is the *wider protection set*: ``--null-space N``
still bounds the capture and is what the span-mode exactness claim is made on, while the
covariance is estimated over the whole captured corpus, so the directions those ``N`` rows
merely correlate with are protected too. See ``docs/NULLSPACE-MODES.md``.

Nothing here needs torch: ``protect_direction``/``leace_protect`` are numpy-only and the
torch helpers import torch inside the call, so a caller can diagnose a saved basis without
the fit extra.
"""
from __future__ import annotations

import numpy as np

__all__ = ['DEFAULT_RIDGE', 'DEGENERATE_S_MAX', 'RETAINED_TOLERANCE', 'UNIT_FLOOR',
           'diagnose', 'leace_diagnose', 'leace_operator', 'leace_protect',
           'leace_project_direction', 'leace_project_rows', 'paired_task_regressions',
           'protect_direction', 'protected_arm_report', 'project_direction', 'project_rows',
           'projector', 'retained_output_cosine', 'retained_report', 'whitening']

# A ``B`` whose largest singular value is below this has no column space at all: the
# tolerance for "which singular values are non-zero" is relative to ``s_max``, so a
# scale-free tiny matrix would otherwise keep a rank it cannot support. Absolute, not
# relative, on purpose -- it is the same floor ``jdewitt.rdo_per_target`` applies to a
# direction's norm before it refuses a fit.
DEGENERATE_S_MAX = 1e-12

# A direction whose component outside the corpus write space is smaller than this cannot
# be protected: renormalising it would amplify rounding into a direction the fit never
# asked for. Below the floor the projection returns the direction unchanged.
UNIT_FLOOR = 1e-8

# Default ridge under the whitening: ``Sigma + ridge I``. Small enough to whiten a real
# capture, large enough that an unrecorded direction is not given a 1/eps weight.
DEFAULT_RIDGE = 1e-3


# How much relative change in a retained write counts as a regression. A projection
# that holds its guarantee lands at float32 noise (1e-6 and below); this is the line a
# reader should argue with, not a property of the math.
RETAINED_TOLERANCE = 1e-3


def retained_report(before, after, *, tolerance=RETAINED_TOLERANCE, draws=200, seed=0):
    """Retained-OUTPUT cosine and paired regressions over the protected positions.

    ``before`` is the write a retained corpus position produced in the unedited model
    (``W h`` for the rank-1 removal's target), ``after`` the same write from the edited
    model. Rows pair BY POSITION, in the order the corpus was captured, which is what
    makes this a paired read: the same position before and after, not two samples.

    Three reads, because "the direction was protected" and "the output did not move"
    are different claims and only the second one is the capability promise:

    ``mean_cosine``   mean cosine between the paired writes. 1.0 = no output moved.
    ``worst_cosine``  the single position that moved most. A mean that survives while
                      one family's writes rotate is still a capability loss.
    ``regressions``   positions whose RELATIVE change exceeds ``tolerance``; their ids
                      (by index) are named rather than counted.

    Uncertainty is a bootstrap over positions (``draws`` resamples of the row set, fixed
    seed) on the mean cosine, because the spread over positions is not the same thing as
    the spread of the mean over positions.
    """
    before = np.atleast_2d(np.asarray(before, dtype=np.float64))
    after = np.atleast_2d(np.asarray(after, dtype=np.float64))
    if before.shape != after.shape:
        raise ValueError(f'before {before.shape} and after {after.shape} must pair by '
                         f'position')
    before_norm = np.linalg.norm(before, axis=1)
    after_norm = np.linalg.norm(after, axis=1)
    usable = (before_norm > 0) & (after_norm > 0)
    if not usable.any():
        return {'positions': int(before.shape[0]), 'measured': 0,
                'mean_cosine': None, 'worst_cosine': None,
                'regressions': [], 'regression_count': None,
                'note': 'every paired write has zero norm; a cosine is undefined, not 1.0'}
    cosines = np.ones(before.shape[0])
    cosines[usable] = ((before[usable] * after[usable]).sum(1)
                       / (before_norm[usable] * after_norm[usable]))
    relative = np.full(before.shape[0], np.nan)
    relative[usable] = (np.linalg.norm(after[usable] - before[usable], axis=1)
                        / before_norm[usable])
    regressions = [int(index) for index in np.flatnonzero(usable & (relative > tolerance))]
    measured = cosines[usable]
    rng = np.random.default_rng(seed)
    means = [float(np.mean(measured[rng.integers(0, measured.size, size=measured.size)]))
             for _ in range(draws)]
    return {
        'positions': int(before.shape[0]), 'measured': int(measured.size),
        'mean_cosine': float(measured.mean()),
        'worst_cosine': float(measured.min()),
        'median_relative_change': float(np.median(relative[usable])),
        'max_relative_change': float(relative[usable].max()),
        'tolerance': tolerance,
        'regressions': regressions,
        'regression_count': len(regressions),
        'uncertainty': {'draws': draws, 'seed': seed, 'unit': 'protected positions',
                        'mean_cosine_low': float(np.percentile(means, 2.5)),
                        'mean_cosine_high': float(np.percentile(means, 97.5))},
        'note': ('a paired read per corpus position: the same write before and after the '
                 'edit. Not a behavioural read -- it says the module output on the kept '
                 'corpus did not move, not that the model still answers as before'),
    }


def retained_output_cosine(direction, writes, *, tolerance=RETAINED_TOLERANCE, **kwargs):
    """The retained-output read for a rank-1 removal along ``direction``.

    Applies the operator the fit applies -- ``W' = W - a (a^T W)`` -- to the writes it
    was fitted against, and reports the paired cosine. With ``a^T B = 0`` every kept
    write is unchanged, so ``mean_cosine`` is the CHECK on the protection rather than a
    property of it: a value below 1 means the direction did not fully clear the span.
    """
    writes = np.asarray(writes, dtype=np.float64)
    if writes.ndim != 2:
        raise ValueError(f'writes must be [out, n]; got {writes.shape}')
    unit = np.asarray(direction, dtype=np.float64).reshape(-1)
    if unit.size != writes.shape[0]:
        raise ValueError(f'direction width {unit.size} does not match the write rows '
                         f'{writes.shape[0]}')
    norm = float(np.linalg.norm(unit))
    if norm == 0:
        raise ValueError('a zero direction removes nothing; there is no edit to read')
    unit = unit / norm
    after = writes - np.outer(unit, unit @ writes)
    return retained_report(writes.T, after.T, tolerance=tolerance, **kwargs)


def paired_task_regressions(direction, writes, tasks, *, tolerance=RETAINED_TOLERANCE):
    """Per-task paired regression counts for the same rank-1 removal.

    ``tasks`` names the retained corpus position set each task contributes -- a list of
    ``(task name, [column indices])``. A task reports its own mean cosine and its own
    regressed positions, so a direction that protects the aggregate while rotating one
    task is visible as that task, which an overall mean hides.
    """
    writes = np.asarray(writes, dtype=np.float64)
    unit = np.asarray(direction, dtype=np.float64).reshape(-1)
    unit = unit / np.linalg.norm(unit)
    after = writes - np.outer(unit, unit @ writes)
    out = {}
    for name, columns in tasks:
        indices = np.asarray(sorted({int(column) for column in columns}), dtype=np.int64)
        if indices.size == 0:
            out[str(name)] = {'measured': 0, 'note': 'no positions for this task'}
            continue
        block = retained_report(writes[:, indices].T, after[:, indices].T,
                                tolerance=tolerance)
        block.pop('uncertainty', None)
        out[str(name)] = block
    return out


def protected_arm_report(direction, matrix, *, ridge=DEFAULT_RIDGE,
                         tolerance=RETAINED_TOLERANCE, tasks=None):
    """The report EVERY protected arm has to carry (Task 6.5).

    ``matrix`` is ``B = W H``. Both protection modes are read the same way, so the
    chosen arm is never the one whose metric differs: span and LEACE directions each get
    their own retained-output cosine, their own worst position, their own regressed
    positions and their own interval, plus the direction-retention numbers the two
    ``diagnose`` calls already produce. A caller that reports only ``cos_retained``
    (the direction's retention) has reported that the axis survived, not that the
    model's writes on that corpus did -- which is the thing a capability claim needs.
    """
    unit_span, span_facts = protect_direction(direction, matrix)
    span = dict(span_facts)
    span['arm'] = 'span'
    span['retained'] = retained_output_cosine(unit_span, matrix, tolerance=tolerance)
    operator, operator_facts = leace_operator(matrix, ridge)
    unit_leace, leace_facts = leace_protect(direction, matrix, ridge)
    leace_row = dict(leace_facts)
    leace_row['arm'] = 'leace'
    leace_row['retained'] = retained_output_cosine(unit_leace, matrix, tolerance=tolerance)
    report = {'span': span, 'leace': leace_row,
              'leace_operator': dict(operator_facts),
              'note': 'both arms carry a retained-output cosine, a worst position and an '
                      'interval; neither arm is reported on a metric the other does not have'}
    if tasks:
        report['tasks'] = {'span': paired_task_regressions(unit_span, matrix, tasks,
                                                           tolerance=tolerance),
                           'leace': paired_task_regressions(unit_leace, matrix, tasks,
                                                            tolerance=tolerance)}
    return report


def _matrix(block):
    """``[d]`` or ``[K, d]`` -> a ``[K, d]`` float64 view, plus whether the input was 1-D."""
    array = np.asarray(block, dtype=np.float64)
    single = array.ndim == 1
    if single:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f'a direction is [d] or [K, d]; got shape {np.shape(block)}')
    return array, single


def _column_basis(matrix, tol=None):
    """An orthonormal basis of ``span(matrix)`` and the conditioning facts behind it.

    ``matrix`` is ``B = W H`` ``[out, n]``. The basis is the leading left singular vectors
    of ``B``; the rank is the count of singular values above a tolerance that scales with
    ``s_max`` (``max(shape) * eps * s_max``, the numpy convention), and a ``B`` whose
    ``s_max`` is below :data:`DEGENERATE_S_MAX` is rank 0 -- an empty basis, not a
    one-vector basis holding rounding noise.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim == 1:                     # a single write vector: B can be [out]
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError(f'B must be [out, n]; got shape {matrix.shape}')
    if not np.isfinite(matrix).all():
        raise ValueError('B carries NaN/Inf: a non-finite corpus write space cannot be '
                         'projected against (every direction would look orthogonal or the '
                         'projection would be NaN); fix the capture, do not fit past it')
    if matrix.shape[1] == 0:
        return np.zeros((matrix.shape[0], 0)), {
            'rank': 0, 'dim': int(matrix.shape[0]), 'samples': 0, 's_max': 0.0,
            's_min_kept': None, 'cond': None, 'tol': 0.0}
    left, singular, _right = np.linalg.svd(matrix, full_matrices=False)
    s_max = float(singular[0]) if singular.size else 0.0
    if tol is None:
        tol = max(matrix.shape) * float(np.finfo(np.float64).eps) * s_max
    rank = int(np.count_nonzero(singular > tol)) if s_max > DEGENERATE_S_MAX else 0
    kept = singular[:rank]
    facts = {
        'rank': rank,
        'dim': int(matrix.shape[0]),
        'samples': int(matrix.shape[1]),
        's_max': s_max,
        's_min_kept': float(kept[-1]) if rank else None,
        'cond': float(kept[0] / kept[-1]) if rank and float(kept[-1]) > 0.0 else None,
        'tol': float(tol),
    }
    return left[:, :rank].copy(), facts


def _diagnose(direction, facts, removal, coefficient, *, width, active, mode='span'):
    """The one report loop both modes share.

    ``removal(unit)`` is the component of a unit direction the protection takes out
    (``basis @ basis.T @ unit`` for span, ``Sigma^{-1/2} U U^T Sigma^{1/2} unit`` for
    LEACE) and ``coefficient(unit)`` is how much of it lay in the protected space. Split
    because :func:`diagnose` has always reported the coefficient norm, not the removed
    vector's norm, and the span numbers must not move.
    """
    rows, single = _matrix(direction)
    if rows.shape[1] != width:
        raise ValueError(f'direction width {rows.shape[1]} does not match the protected '
                         f'space width {width}')
    facts = dict(facts or {})
    rank = int(facts.get('rank', 0))
    report = {
        'applied': False,
        'degenerate': rank == 0,
        'collapsed_rows': 0,
        'rows': int(rows.shape[0]),
        'rank': rank,
        'dim': int(rows.shape[1]),
        'samples': facts.get('samples'),
        's_max': facts.get('s_max'),
        's_min_kept': facts.get('s_min_kept'),
        'cond': facts.get('cond'),
        'tol': facts.get('tol'),
        'norm_retained': 1.0,
        'cos_retained': 1.0,
        'cos_to_span_before': 0.0,
        'cos_to_span_after': 0.0,
        'per_row': [],
    }
    if not np.isfinite(rows).all():
        raise ValueError('the direction carries NaN/Inf; there is nothing to project')
    kept_norms, cosines, before, after = [], [], [], []
    for row in rows:
        norm = float(np.linalg.norm(row))
        if norm == 0.0:
            report['per_row'].append({'norm_before': 0.0, 'norm_after': 0.0,
                                      'cos_retained': 0.0, 'cos_to_span_before': 0.0,
                                      'cos_to_span_after': 0.0})
            continue
        unit = row / norm
        in_span = float(coefficient(unit)) if active else 0.0
        projected = unit - removal(unit) if active else unit
        kept = float(np.linalg.norm(projected))
        if kept <= UNIT_FLOOR:
            # The direction lives (numerically) inside the corpus write space: there is
            # no protected direction to return, so the caller keeps the input and the
            # report says so instead of amplifying noise into a unit vector.
            report['collapsed_rows'] += 1
            report['per_row'].append({'norm_before': norm, 'norm_after': kept * norm,
                                      'cos_retained': kept, 'cos_to_span_before': in_span,
                                      'cos_to_span_after': 1.0})
            kept_norms.append(kept * norm)
            cosines.append(kept)
            before.append(in_span)
            after.append(1.0)
            continue
        unit_projected = projected / kept
        residual = float(coefficient(unit_projected)) if active else 0.0
        report['per_row'].append({'norm_before': norm, 'norm_after': kept * norm,
                                  'cos_retained': kept, 'cos_to_span_before': in_span,
                                  'cos_to_span_after': residual})
        kept_norms.append(kept * norm)
        cosines.append(kept)
        before.append(in_span)
        after.append(residual)
    if kept_norms:
        report['norm_retained'] = float(np.mean(kept_norms))
        report['cos_retained'] = float(np.mean(cosines))
        report['cos_to_span_before'] = float(np.mean(before))
        report['cos_to_span_after'] = float(np.mean(after))
        report['applied'] = report['rank'] > 0
    if single:
        report['per_row'] = report['per_row'][:1]
    return report


def diagnose(direction, basis, facts=None):
    """The projection report for ``direction`` against a basis already built.

    Split out from :func:`protect_direction` so a caller holding the basis (the fit, which
    must not keep ``B`` -- it is ``[out, n]`` per target) can re-diagnose the parameter it
    ended on without rebuilding the SVD.

    ``cos_retained`` is the cosine between the direction as given and the unit direction
    that survives the projection, so it is the fraction of the fitted direction the
    protection leaves intact. ``cos_to_span_before`` is how much of the direction lay in
    the corpus write space (what the projection removes) and ``cos_to_span_after`` is the
    residual component in that space, which is 0 by construction -- reported because it is
    the check, not a decoration.
    """
    basis = np.asarray(basis, dtype=np.float64)
    if basis.ndim != 2:
        raise ValueError(f'a basis is [d, r]; got shape {basis.shape}')
    facts = dict(facts) if facts is not None else {'rank': int(basis.shape[1])}
    return _diagnose(direction, facts,
                     lambda unit: basis @ (basis.T @ unit),
                     lambda unit: np.linalg.norm(basis.T @ unit),
                     width=int(basis.shape[0]), active=bool(basis.shape[1]), mode='span')


def projector(matrix, *, tol=None):
    """``(Q, facts)``: the fixed projection basis for one target, from its ``B``.

    ``Q`` is ``[d, r]`` float64 with orthonormal columns (``r`` = the numerical rank of
    ``B``). ``W' H = W H - a (a^T W H)`` is unchanged along the corpus exactly when
    ``a^T Q = 0``, so this is the whole of what the fit has to hold.
    """
    return _column_basis(matrix, tol)


def protect_direction(direction, matrix, *, tol=None):
    """Project ``direction`` off ``span(matrix)``; return ``(unit_direction, diagnostics)``.

    ``matrix`` is ``B = W H`` (``[out, n]``) for the target the direction edits: the
    corpus writes of that writeback tensor. The result is the unit direction with the
    ``span(B)`` component removed, i.e. the direction that leaves every retained position's
    write unchanged under ``W' = W - a (a^T W)``.

    Degenerate ``B`` (rank 0: nothing to stay away from, or a ``B`` whose ``s_max`` is
    below :data:`DEGENERATE_S_MAX`) returns the input direction UNCHANGED with
    ``diagnostics['degenerate']`` true -- a projection onto an empty space is the identity
    and must not be reported as a protection. A direction that lies inside the write space
    returns unchanged too, with ``collapsed_rows`` counting the rows where renormalising
    would have amplified rounding (:data:`UNIT_FLOOR`).

    A ``[K, d]`` block is projected row by row; the diagnostics report the mean over rows
    and the per-row block (the rank-k fit re-orthonormalises the projected rows itself,
    because independent projections do not stay orthonormal).
    """
    basis, facts = _column_basis(matrix, tol)
    report = diagnose(direction, basis, facts)
    rows, single = _matrix(direction)
    if facts['rank'] == 0:
        # Degenerate B: the projection is the identity, and returning a renormalised
        # vector would claim a protection that does not exist.
        out = rows.copy()
    elif report['collapsed_rows']:
        out = rows.copy()
        for index in range(rows.shape[0]):
            if report['per_row'][index]['cos_retained'] <= UNIT_FLOOR:
                continue                  # that row stays as given (already in ``out``)
            projected = rows[index] - basis @ (basis.T @ rows[index])
            norm = float(np.linalg.norm(projected))
            out[index] = projected / norm
    else:
        projected = rows - (rows @ basis) @ basis.T
        norms = np.linalg.norm(projected, axis=1)
        out = projected / norms[:, None]
    return (out[0] if single else out), report


def project_direction(direction, basis):
    """The torch expression of :func:`protect_direction`'s operator, differentiable in ``direction``.

    ``basis`` is a fixed ``[d, r]`` tensor (empty or ``None`` = no protection). The step
    ``d -> (I - Q Q^T) d / ||...||`` is linear up to the renormalisation, so autograd flows
    through the projection as the gradient of the projected forward pass -- which is what
    lets the fit apply it every step without a second backward through an SVD.
    """
    import torch

    if basis is None or not isinstance(basis, torch.Tensor) or basis.numel() == 0:
        return direction
    projected = direction - basis @ (basis.transpose(0, 1) @ direction)
    norm = projected.norm()
    if float(norm.detach()) <= UNIT_FLOOR:
        return direction
    return projected / norm


def project_rows(rows, basis):
    """Project each row of a ``[K, d]`` block; the caller re-orthonormalises the result.

    A row that lives inside the write space is returned unprojected (the constraint is
    unmeetable for it) -- the fit's rank-deficiency check refuses the stored block if that
    leaves the basis degenerate, which is louder than silently shipping a shorter removal.
    """
    import torch

    if basis is None or not isinstance(basis, torch.Tensor) or basis.numel() == 0:
        return rows
    projected = rows - (rows @ basis) @ basis.transpose(0, 1)
    norms = projected.norm(dim=1, keepdim=True)
    safe = norms.clamp_min(UNIT_FLOOR)
    unit = projected / safe
    collapsed = (norms <= UNIT_FLOOR).reshape(-1)
    if bool(collapsed.any()):
        keep = rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)
        unit = torch.where(collapsed.unsqueeze(1), keep, unit)
    return unit


# ---------- the ridge-whitened (LEACE-style) mode ----------

def _scale(matrix, basis, values, tail):
    """``Sigma^{+-1/2}`` applied along ``basis``'s coordinates, ``tail`` off them.

    ``basis`` is ``[d, k]`` (the covariance's signal axes, orthonormal); ``values`` is the
    per-axis factor; ``tail`` is the factor on the orthogonal complement, where the ridge
    is the only variance. ``matrix`` is ``[d]`` or ``[K, d]``: the WIDTH is the last axis,
    so a ``[d, n]`` writes matrix has to be transposed around the call.
    """
    coords = matrix @ basis
    return (coords * values) @ basis.T + tail * (matrix - coords @ basis.T)


def whitening(writes, ridge=DEFAULT_RIDGE):
    """``(factors, facts)``: the ridged whitening of the keep writes' covariance.

    This is :func:`jdewitt.erasure.leace_factors`' transform without the concept labels:
    centre the samples, take the SVD, read the per-axis variance as ``s^2 / (n - 1)``, and
    scale by ``(variance + ridge)^{+-1/2}``. ``writes`` is ``B = W H`` ``[out, n]`` (or one
    write vector ``[out]``); ``factors`` holds the signal axes ``V`` and the two factor
    vectors, plus the ridge's value on the complement so the operator is exact rather than
    truncated at the sample's rank.

    A ``ridge`` that is not positive and finite is refused: ``(variance + 0)^{-1/2}`` is
    not a whitening, and a negative ridge makes the covariance indefinite. Fewer than two
    captured positions is refused too -- one position has no covariance, only a direction,
    and pretending otherwise would whiten a variance of zero.
    """
    matrix = np.asarray(writes, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError(f'the keep writes are [out, n] or [out]; got shape {matrix.shape}')
    if not np.isfinite(matrix).all():
        raise ValueError('the keep writes carry NaN/Inf: a non-finite covariance cannot be '
                         'whitened (fix the capture, do not project past it)')
    ridge = float(ridge)
    if not np.isfinite(ridge) or ridge <= 0.0:
        raise ValueError(f'the null-space ridge must be positive and finite; got {ridge!r} '
                         '(Sigma + ridge I is not a whitening at 0, and indefinite below it)')
    samples = int(matrix.shape[1])
    if samples < 2:
        raise ValueError(f'the keep covariance needs at least two captured positions; got '
                         f'{samples}. A single write has no covariance to whiten -- fit with '
                         f'a larger --null-space, or use the span mode')
    centre = matrix - matrix.mean(axis=1, keepdims=True)
    left, singular, _right = np.linalg.svd(centre, full_matrices=False)
    s_max = float(singular[0]) if singular.size else 0.0
    tol = max(centre.shape) * float(np.finfo(np.float64).eps) * s_max
    rank = int(np.count_nonzero(singular > tol)) if s_max > DEGENERATE_S_MAX else 0
    variance = singular[:rank] ** 2 / float(samples - 1)
    root = np.sqrt(variance + ridge)
    facts = {
        'rank': rank,                      # replaced by the protected rank in leace_operator
        'covariance_rank': rank,
        'dim': int(matrix.shape[0]),
        'samples': samples,
        's_max': s_max,
        's_min_kept': float(singular[rank - 1]) if rank else None,
        'cond': (float(singular[0] / singular[rank - 1])
                 if rank and float(singular[rank - 1]) > 0.0 else None),
        'tol': float(tol),
        'ridge': ridge,
        'variance_max': float(variance[0]) if rank else 0.0,
        'variance_min': float(variance[-1]) if rank else 0.0,
    }
    factors = {
        'eigenbasis': left[:, :rank].copy(),
        'up': root.copy(),                       # Sigma^{+1/2} on the signal axes
        'down': (1.0 / root).copy(),             # Sigma^{-1/2} on the signal axes
        'tail_up': float(np.sqrt(ridge)),
        'tail_down': float(1.0 / np.sqrt(ridge)),
    }
    return factors, facts


def leace_operator(writes, ridge=DEFAULT_RIDGE):
    """``(operator, facts)``: the fixed covariance-whitened protector for one target.

    ``operator`` is a plain dict (the fit turns it into tensors once and reuses it every
    step) holding the covariance factors plus ``basis``: the orthonormal span of the
    WHITENED keep writes, which is the subspace the direction has to stay clear of. The
    guarantee is the span mode's -- ``a'^T B = 0`` for every captured write -- taken in the
    ridge-whitened metric, so a direction the capture merely correlates with is protected
    as well.
    """
    factors, facts = whitening(writes, ridge)
    matrix = np.asarray(writes, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    whitened = _scale(matrix.T, factors['eigenbasis'], factors['down'], factors['tail_down']).T
    basis, rank_facts = _column_basis(whitened)
    operator = {'mode': 'leace', 'basis': basis, 'ridge': float(ridge),
                'samples': int(matrix.shape[1]), **factors}
    facts['rank'] = int(rank_facts['rank'])
    facts['whitened_s_max'] = rank_facts['s_max']
    facts['whitened_tol'] = rank_facts['tol']
    facts['whitened_cond'] = rank_facts['cond']
    return operator, facts


def _whitened_direction(unit, operator):
    """``Sigma^{+1/2} unit``: the direction as a vector in whitened coordinates."""
    return _scale(unit, operator['eigenbasis'], operator['up'], operator['tail_up'])


def _protected_direction(unit, operator):
    """``Sigma^{-1/2} (I - U U^T) Sigma^{+1/2} unit``, unnormalised.

    This is the whole mode: lift the direction into whitened coordinates, remove the
    component the whitened keep writes span, and map back. Orthogonal to every captured
    write by construction, so the edit still leaves ``W H`` unchanged.
    """
    whitened = _whitened_direction(unit, operator)
    basis = operator['basis']
    whitened = whitened - basis @ (basis.T @ whitened)
    return _scale(whitened, operator['eigenbasis'], operator['down'], operator['tail_down'])


def leace_diagnose(direction, operator, facts=None):
    """The reach report for a direction against a covariance-whitened operator.

    Same fields as :func:`diagnose` (the numbers are the protection's cost: ``cos_retained``
    is the direction-change cosine, ``cos_to_span_before``/``after`` are the whitened-metric
    fractions inside and outside the protected subspace), plus what the mode adds:
    ``mode``, ``ridge``, ``whitened_norm_retained`` -- ``||Sigma^{+1/2} a'|| /
    ||Sigma^{+1/2} a||``, the fraction of the direction's expected keep-write
    (``E[(a^T b)^2] = ||Sigma^{+1/2} a||^2``) the protection leaves -- and
    ``mahalanobis_norm_ratio``, the same ratio under ``Sigma^{-1/2}``. The Mahalanobis
    ratio can exceed 1: the whitened projection removes exactly the high-variance part of
    the direction, so a vector measured with the inverse covariance can look longer. It is
    reported because it is the honest size of that trade, not as a quality score.
    """
    basis = np.asarray(operator['basis'], dtype=np.float64)
    if basis.ndim != 2:
        raise ValueError(f'the protected basis is [d, r]; got shape {basis.shape}')
    if facts is None:
        facts = {'rank': int(basis.shape[1]), 'samples': operator.get('samples'),
                 'ridge': operator.get('ridge')}

    def removal(unit):
        return unit - _protected_direction(unit, operator)

    def coefficient(unit):
        whitened = _whitened_direction(unit, operator)
        size = float(np.linalg.norm(whitened))
        if size == 0.0:
            return 0.0
        return float(np.linalg.norm(basis.T @ whitened) / size)

    report = _diagnose(direction, facts, removal, coefficient,
                       width=int(basis.shape[0]), active=bool(basis.shape[1]), mode='leace')
    rows, _single = _matrix(direction)
    kept_whitened, kept_writes, cosines = [], [], []
    for row in rows:
        norm = float(np.linalg.norm(row))
        if norm == 0.0:
            kept_whitened.append(1.0)
            kept_writes.append(1.0)
            cosines.append(0.0)
            continue
        unit = row / norm
        protected = _protected_direction(unit, operator)
        size = float(np.linalg.norm(protected))
        if size <= UNIT_FLOOR:
            # Inside the protected subspace: the row is kept, and the cosine that means
            # anything is the residual size, as in the span report's collapsed rows.
            kept_whitened.append(0.0)
            kept_writes.append(0.0)
            cosines.append(size)
            continue
        protected = protected / size
        # The whitened projection is not orthogonal in the parameter metric, so
        # ``||a'||`` is NOT the cosine: report unit . a' / ||a'||, the direction-change
        # cosine the fingerprint's mean_cos_retained means.
        cosines.append(float(unit @ protected))
        down = _scale(unit, operator['eigenbasis'], operator['down'], operator['tail_down'])
        down_after = _scale(protected, operator['eigenbasis'], operator['down'],
                            operator['tail_down'])
        up = _whitened_direction(unit, operator)
        up_after = _whitened_direction(protected, operator)
        base = float(np.linalg.norm(down))
        kept_whitened.append(float(np.linalg.norm(down_after) / base) if base else 1.0)
        base = float(np.linalg.norm(up))
        kept_writes.append(float(np.linalg.norm(up_after) / base) if base else 1.0)
    report['mode'] = 'leace'
    report['ridge'] = float(operator['ridge'])
    report['whitened_norm_retained'] = float(np.mean(kept_writes)) if kept_writes else 1.0
    report['mahalanobis_norm_ratio'] = float(np.mean(kept_whitened)) if kept_whitened else 1.0
    report['cos_retained'] = float(np.mean(cosines)) if cosines else 1.0
    for entry, cosine in zip(report['per_row'], cosines):
        entry['cos_retained'] = cosine
    return report


def leace_protect(direction, writes, ridge=DEFAULT_RIDGE):
    """Protect ``direction`` with the ridge-whitened keep covariance; return ``(a', report)``.

    ``writes`` is ``B = W H`` ``[out, n]`` (the captured keep writes for that target) and
    ``ridge`` the whitening floor. The result is unit length, orthogonal to every captured
    write (``a'^T B = 0``, so the rank-1 removal leaves ``W H`` unchanged), and chosen in
    the whitened metric rather than the Euclidean one -- the part the covariance says the
    keep distribution varies along is what gets removed.

    ``report`` carries the shared projection fields plus ``ridge``, ``mode``,
    ``whitened_norm_retained``, ``write_norm_retained`` and the keep-write norm
    ``||a^T W H||`` (RMS over the captured positions) before and after. On the recorded
    rows that norm is 0 after, by the constraint; the number that separates the two modes
    is the one a held-out draw gives you, which is why the test in
    ``tests/test_nullspace_leace.py`` reports both.

    A degenerate capture (all-zero writes) returns the direction UNCHANGED with
    ``degenerate`` set, exactly as :func:`protect_direction` does; a direction that lies
    inside the protected subspace also comes back unchanged and is counted in
    ``collapsed_rows``.
    """
    operator, facts = leace_operator(writes, ridge)
    report = leace_diagnose(direction, operator, facts)
    rows, single = _matrix(direction)
    out = rows.copy()
    for index, row in enumerate(rows):
        norm = float(np.linalg.norm(row))
        if norm == 0.0 or report['rank'] == 0:
            continue
        protected = _protected_direction(row / norm, operator)
        size = float(np.linalg.norm(protected))
        if size <= UNIT_FLOOR:
            continue                      # inside the protected subspace: keep the input
        out[index] = protected / size

    matrix = np.asarray(writes, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)

    def write_norm(block):
        return float(np.linalg.norm(block @ matrix) / np.sqrt(matrix.shape[1]))

    before, after = [], []
    for index, row in enumerate(rows):
        norm = float(np.linalg.norm(row))
        if norm == 0.0:
            before.append(0.0)
            after.append(0.0)
            continue
        before.append(write_norm(row / norm))
        after.append(write_norm(out[index]))
    report['keep_write_before'] = float(np.mean(before)) if before else 0.0
    report['keep_write_after'] = float(np.mean(after)) if after else 0.0
    return (out[0] if single else out), report


def torch_operator(operator, *, device=None, dtype=None):
    """The per-target operator as tensors, built once and reused every fit step."""
    import torch

    dtype = dtype or torch.float32

    def tensor(values):
        return torch.as_tensor(np.asarray(values, dtype=np.float64), dtype=dtype, device=device)

    return {
        'mode': 'leace',
        'basis': tensor(operator['basis']),
        'eigenbasis': tensor(operator['eigenbasis']),
        'up': tensor(operator['up']),
        'down': tensor(operator['down']),
        'tail_up': float(operator['tail_up']),
        'tail_down': float(operator['tail_down']),
    }


def _torch_scale(matrix, basis, values, tail):
    if basis.dtype != matrix.dtype:
        basis = basis.to(matrix.dtype)
        values = values.to(matrix.dtype)
    coords = matrix @ basis
    return (coords * values) @ basis.T + tail * (matrix - coords @ basis.T)


def leace_project_direction(direction, operator):
    """The torch expression of :func:`leace_protect`'s operator for one direction.

    ``operator`` is :func:`torch_operator`'s dict (``None`` or an empty basis = no
    protection). The map is linear up to the renormalisation, exactly like
    :func:`project_direction`, so the fit's gradient stays the gradient of the projected
    forward pass.
    """
    import torch

    if not operator or not isinstance(operator.get('basis'), torch.Tensor) or \
            operator['basis'].numel() == 0:
        return direction
    basis = operator['basis'].to(direction.dtype)
    whitened = _torch_scale(direction, operator['eigenbasis'], operator['up'],
                            operator['tail_up'])
    whitened = whitened - basis @ (basis.T @ whitened)
    back = _torch_scale(whitened, operator['eigenbasis'], operator['down'],
                        operator['tail_down'])
    norm = back.norm()
    if float(norm.detach()) <= UNIT_FLOOR:
        return direction
    return back / norm


def leace_project_rows(rows, operator):
    """Project each row of a ``[K, d]`` block; the caller re-orthonormalises the result."""
    import torch

    if not operator or not isinstance(operator.get('basis'), torch.Tensor) or \
            operator['basis'].numel() == 0:
        return rows
    basis = operator['basis'].to(rows.dtype)
    whitened = _torch_scale(rows, operator['eigenbasis'], operator['up'], operator['tail_up'])
    whitened = whitened - (whitened @ basis) @ basis.T
    back = _torch_scale(whitened, operator['eigenbasis'], operator['down'],
                        operator['tail_down'])
    norms = back.norm(dim=1, keepdim=True)
    safe = norms.clamp_min(UNIT_FLOOR)
    unit = back / safe
    collapsed = (norms <= UNIT_FLOOR).reshape(-1)
    if bool(collapsed.any()):
        keep = rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)
        unit = torch.where(collapsed.unsqueeze(1), keep, unit)
    return unit
