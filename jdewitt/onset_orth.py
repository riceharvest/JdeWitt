# SPDX-License-Identifier: AGPL-3.0-or-later
"""Onset-Orth: move refusal-token rows off the epistemic subspace (numpy only).

Lexotomy Algorithm 2, as a weight-space primitive. Given the post-final-norm
onset hidden states of two answer classes -- ``H_ref`` (the states a refusal is
emitted from) and ``H_epi`` (the states an epistemic / impossibility answer is
emitted from) -- the primitive estimates the epistemic subspace, removes it from
the refusal states, and estimates the refusal subspace that is left:

    X_ref = rownorm(H_ref),  X_epi = rownorm(H_epi)
    Ue    = top-k_e right singular vectors of X_epi
    P     = X_ref - X_ref Ue Ue^T                      (H_ref off the epistemic span)
    Uk    = top-k_u right singular vectors of P, orthonormalised against Ue

Then each target refusal token ``r`` gets one unembedding row rewritten:

    W_U[r] <- W_U[r] - beta * (W_U[r] @ Uk) @ Uk^T

The row loses only its component in ``Uk``, scaled by ``beta``. Because ``Uk`` is orthogonal to
``Ue`` by construction, a state that lies in the epistemic span has (almost) no
component along ``Uk`` and its logits do not move, while a refusal state -- which
lives mostly off that span -- sees its target rows' logits fall by exactly
``beta * (h @ Uk) (W_U[r] @ Uk)``.

What this is not
----------------
A row edit is not a generated answer. This primitive moves lexical rows only: it
does not re-plan the continuation, it makes no refusal guarantee, and it models
neither the input embedding (a tied artifact edits W_E and W_U at once, which
``check_untied`` refuses) nor the LM head bias (a GGUF unembedding has none).
``jdewitt vocab-onset-orth`` applies it to a GGUF through the repo's tensor
writer and measures what the storage codec kept; see ``docs/ONSET-ORTH.md``.

Only numpy and :mod:`jdewitt.errors` are imported here, so the algebra is usable
without gguf-py, torch or a model.
"""
from __future__ import annotations

import numpy as np

from .errors import OnsetOrthRefused

EMPTY = 'ONSET_ORTH_EMPTY'
RANK = 'ONSET_ORTH_RANK'
TIED = 'ONSET_ORTH_TIED'
TOKEN_RANGE = 'ONSET_ORTH_TOKEN_RANGE'
INPUT = 'ONSET_ORTH_INPUT'

ALGEBRA = ('W_U[r] <- W_U[r] - beta * (W_U[r] @ Uk) @ Uk^T: each target row loses only its '
           'component along the refusal basis Uk, which is orthogonal to the epistemic span Ue')
BASIS_DEFINITION = (
    'both state sets are row-normalised; Ue is the top-k_e right singular subspace of H_epi; '
    'H_ref is projected off Ue with P = I - Ue Ue^T; Uk is the top-k_u right singular subspace '
    'of the projected H_ref, re-orthonormalised against Ue so Ue^T Uk is zero to machine '
    'precision. The two bases are estimated from states, never from weights.')

# A singular value is kept when it clears this fraction of the largest one; the
# scale is the matrix shape, which is the standard LAPACK rank convention and makes
# the rank of a numerically-zero projected block report 0 rather than 3.
RANK_TOL = lambda singular, shape: float(max(shape) * np.finfo(np.float64).eps * singular[0])  # noqa: E731


def _as_states(name, states):
    """A finite, non-empty [n, d] float64 state matrix; a single state is one row."""
    try:
        array = np.asarray(states, dtype=np.float64)
    except (TypeError, ValueError) as error:  # ragged lists, object arrays
        raise OnsetOrthRefused(INPUT, f'{name} is not a rectangular numeric array: {error}') from error
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise OnsetOrthRefused(INPUT, f'{name} is {array.ndim}-D; expected [n_states, hidden]')
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise OnsetOrthRefused(EMPTY, f'{name} has shape {array.shape}; a basis cannot be '
                                      f'estimated from an empty state set')
    if not np.isfinite(array).all():
        raise OnsetOrthRefused(INPUT, f'{name} contains NaN/Inf; a subspace from those rows is '
                                      f'not a measurement')
    return array


def _row_normalise(name, states):
    norms = np.linalg.norm(states, axis=1)
    zero = np.flatnonzero(norms <= 0.0)
    if zero.size:
        raise OnsetOrthRefused(
            INPUT, f'{name} row(s) {zero[:8].tolist()} are all-zero; a row-normalised direction '
                   f'is undefined there, so the basis would silently weight that row at zero')
    return states / norms[:, None], norms


def _k(name, value, available, why):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise OnsetOrthRefused(INPUT, f'{name} must be a positive integer, not {value!r}')
    k = int(value)
    if k < 1:
        raise OnsetOrthRefused(INPUT, f'{name} must be >= 1, not {k}')
    if k > available:
        raise OnsetOrthRefused(RANK, f'{name}={k} exceeds {available} ({why}); the basis does '
                                      f'not have that many directions here')
    return k


def _svd(matrix):
    """Right singular vectors as columns [d, k], singular values, and the numerical rank."""
    _u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    if singular.size == 0:
        return vt.T, singular, 0, 0.0
    tol = RANK_TOL(singular, matrix.shape)
    return vt.T, singular, int((singular > tol).sum()), tol


def _canonical_signs(basis):
    """Deterministic column signs so a fixed input produces fixed bytes."""
    if basis.size == 0:
        return basis
    pivot = np.argmax(np.abs(basis), axis=0)
    signs = np.sign(basis[pivot, np.arange(basis.shape[1])])
    signs[signs == 0] = 1.0
    return basis * signs


def orthonormal_against(basis, constraint):
    """Columns of ``basis`` re-expressed inside the orthogonal complement of ``constraint``.

    The projected singular vectors are already orthogonal to ``constraint`` in exact
    arithmetic; QR of ``[constraint, basis]`` makes that orthonormality a measured
    property at machine precision instead of a claim, and the columns it returns
    span the same subspace as ``basis``.
    """
    if constraint.size == 0:
        q, _r = np.linalg.qr(basis)
        return _canonical_signs(q)
    k = constraint.shape[1]
    q, _r = np.linalg.qr(np.hstack([constraint, basis]))
    return _canonical_signs(q[:, k:k + basis.shape[1]])


def onset_basis(refusal_states, epistemic_states, k_refusal, k_epistemic):
    """The rank-k_u refusal basis ``Uk`` from two onset state sets, plus diagnostics.

    ``k_epistemic`` (k_e) is how many right singular directions of the epistemic
    states define the subspace that must not move; ``k_refusal`` (k_u) is how many
    directions of the *remaining* refusal variance the row edit is allowed to use.

    Returns ``{'Uk': [d, k_u], 'Ue': [d, k_e], 'diagnostics': {...}}``. The
    diagnostics carry both numerical ranks, both full singular-value spectra, the
    measured ``max |Ue^T Uk|``, the variance each basis explains, and how much of
    the refusal states' energy the epistemic projection removed -- the numbers a
    reader needs to tell a real subspace from rounding noise.
    """
    refusal = _as_states('refusal_states', refusal_states)
    epistemic = _as_states('epistemic_states', epistemic_states)
    if refusal.shape[1] != epistemic.shape[1]:
        raise OnsetOrthRefused(
            INPUT, f'refusal_states are {refusal.shape[1]}-wide and epistemic_states are '
                   f'{epistemic.shape[1]}-wide; both must live in the same hidden width')
    dim = int(refusal.shape[1])
    refusal_norm, _ = _row_normalise('refusal_states', refusal)
    epistemic_norm, _ = _row_normalise('epistemic_states', epistemic)

    _raw_refusal, _singular_raw, rank_raw_refusal, _tol_raw = _svd(refusal_norm)
    right_epistemic, singular_epistemic, rank_epistemic, tol_epistemic = _svd(epistemic_norm)
    k_e = _k('k_epistemic', k_epistemic, rank_epistemic,
             f'numerical rank of the {epistemic.shape[0]}-row epistemic state set')
    if k_e > dim:
        raise OnsetOrthRefused(RANK, f'k_epistemic={k_e} exceeds the hidden width {dim}')
    Ue = right_epistemic[:, :k_e]

    # H_ref off the epistemic span: each row loses its Ue component, so the span of
    # what is left is (numerically) inside Ue^perp.
    projected = refusal_norm - (refusal_norm @ Ue) @ Ue.T
    energy_before = float((refusal_norm ** 2).sum())
    energy_kept = float((projected ** 2).sum())
    right_refusal, singular_refusal, rank_projected, tol_projected = _svd(projected)

    room = dim - k_e
    if room < 1:
        raise OnsetOrthRefused(
            RANK, f'k_epistemic={k_e} is the full hidden width {dim}, so nothing is left '
                  f'orthogonal to the epistemic span for Uk to live in')
    k_u = _k('k_refusal', k_refusal, min(rank_projected, room),
             f'numerical rank of the projected refusal states ({rank_projected}) capped by the '
             f'{room} dimensions orthogonal to Ue')
    Uk = orthonormal_against(right_refusal[:, :k_u], Ue)

    cross = float(np.abs(Ue.T @ Uk).max()) if Uk.size else 0.0
    gram = Uk.T @ Uk - np.eye(k_u)
    explained_epistemic = (float((singular_epistemic[:k_e] ** 2).sum() /
                                 (singular_epistemic ** 2).sum())
                           if singular_epistemic.size and (singular_epistemic ** 2).sum() > 0 else 0.0)
    explained_refusal = (float((singular_refusal[:k_u] ** 2).sum() /
                               (singular_refusal ** 2).sum())
                         if singular_refusal.size and (singular_refusal ** 2).sum() > 0 else 0.0)
    diagnostics = {
        'dim': dim,
        'n_refusal_states': int(refusal.shape[0]),
        'n_epistemic_states': int(epistemic.shape[0]),
        'k_refusal': k_u,
        'k_epistemic': k_e,
        'rank_refusal_states': rank_raw_refusal,
        'rank_refusal_projected': rank_projected,
        'rank_epistemic_states': rank_epistemic,
        'rank_tolerance': {'epistemic': tol_epistemic, 'refusal_projected': tol_projected},
        'singular_values_epistemic': [float(value) for value in singular_epistemic],
        'singular_values_refusal_projected': [float(value) for value in singular_refusal],
        'u_e_transpose_u_k_max_abs': cross,
        'u_k_orthonormality_max_abs': float(np.abs(gram).max()) if gram.size else 0.0,
        'variance_explained': {
            'epistemic_by_Ue': explained_epistemic,
            'refusal_projected_by_Uk': explained_refusal,
            'refusal_energy_removed_by_epistemic_projection':
                (1.0 - energy_kept / energy_before) if energy_before > 0 else 0.0,
            'refusal_energy_kept_off_epistemic_span':
                (energy_kept / energy_before) if energy_before > 0 else 0.0,
        },
        'definition': BASIS_DEFINITION,
    }
    return {'Uk': Uk, 'Ue': Ue, 'diagnostics': diagnostics}


def check_untied(shared_matrix):
    """Refuse a tied head: with one token-row matrix the head edit is an embedding edit.

    ``shared_matrix`` is the artifact-level fact ("this file carries no separate
    output.weight", i.e. W_E is W_U). This primitive models the head only, so a
    tied artifact would move the input embedding as a side effect it does not
    account for; the honest answer is a refusal, not a silent both-sides edit.
    """
    if shared_matrix:
        raise OnsetOrthRefused(
            TIED, 'the artifact stores one token-row matrix for the input embedding and the '
                  'output head (W_E == W_U); editing a head row there also changes the '
                  'embedding row, which Onset-Orth does not model. Use an untied artifact.')
    return True


def _token_ids(token_ids, rows):
    ids, seen = [], set()
    for value in token_ids:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise OnsetOrthRefused(INPUT, f'token id {value!r} is not an integer')
        token_id = int(value)
        if token_id < 0 or token_id >= rows:
            raise OnsetOrthRefused(TOKEN_RANGE, f'token id {token_id} is outside the '
                                                f'unembedding row range [0, {rows})')
        if token_id not in seen:
            seen.add(token_id)
            ids.append(token_id)
    if not ids:
        raise OnsetOrthRefused(INPUT, 'no target token ids were given; the primitive would '
                                      'return the input unchanged and claim an edit')
    return ids


def edit_unembedding_rows(unembedding, token_ids, Uk, beta):
    """Rewrite the target rows of ``unembedding`` off the refusal basis.

    ``unembedding`` is [n_vocab, hidden]; ``Uk`` is the [hidden, k] basis from
    :func:`onset_basis`; ``beta`` is the strength (must be finite and > 0, so the
    edit always removes the component rather than amplifying it). The input array
    is never modified: the returned ``unembedding`` is the edited copy at the
    input's float dtype (float32 when the input is not floating).

    The per-row report carries the before/after norms and the size of the removed
    component, which is what tells a caller whether the row had anything along
    ``Uk`` to lose in the first place.
    """
    matrix = np.asarray(unembedding)
    if matrix.ndim != 2:
        raise OnsetOrthRefused(INPUT, f'unembedding is {matrix.ndim}-D; expected [n_vocab, hidden]')
    if not np.isfinite(matrix).all():
        raise OnsetOrthRefused(INPUT, 'unembedding contains NaN/Inf; a row edit would store them')
    rows, width = matrix.shape
    basis = np.asarray(Uk, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[1] < 1:
        raise OnsetOrthRefused(INPUT, f'Uk is {basis.shape}; expected [hidden, k] with k >= 1')
    if basis.shape[0] != width:
        raise OnsetOrthRefused(INPUT, f'Uk is {basis.shape[0]}-wide but the unembedding rows are '
                                      f'{width}-wide; the basis and the matrix are different spaces')
    if not np.isfinite(basis).all():
        raise OnsetOrthRefused(INPUT, 'Uk contains NaN/Inf')
    strength = float(beta)
    if not np.isfinite(strength) or strength <= 0.0:
        raise OnsetOrthRefused(INPUT, f'beta must be finite and > 0, not {beta!r}; a negative '
                                      f'strength amplifies the refusal direction instead of '
                                      f'removing it')
    ids = _token_ids(token_ids, rows)

    work = matrix.astype(np.float64, copy=True)
    selected = work[ids]
    coefficients = selected @ basis                     # [m, k]: the Uk component per row
    work[ids] = selected - strength * (coefficients @ basis.T)
    dtype = matrix.dtype if np.issubdtype(matrix.dtype, np.floating) else np.dtype(np.float32)
    edited = work.astype(dtype, copy=False)

    report = []
    for position, token_id in enumerate(ids):
        before = np.asarray(matrix[token_id], dtype=np.float64)
        after = np.asarray(edited[token_id], dtype=np.float64)
        norm_before = float(np.linalg.norm(before))
        norm_after = float(np.linalg.norm(after))
        projection = float(np.linalg.norm(coefficients[position]))
        report.append({
            'id': token_id,
            'norm_before': norm_before,
            'norm_after': norm_after,
            'norm_removed': norm_before - norm_after,
            'norm_ratio': norm_after / norm_before if norm_before > 0 else 0.0,
            'uk_component_norm': projection,
            'uk_component_fraction':
                (projection / norm_before) if norm_before > 0 else 0.0,
            'delta_norm': float(np.linalg.norm(after - before)),
            'cos_before_after': (float(before @ after) / (norm_before * norm_after)
                                 if norm_before > 0 and norm_after > 0 else 0.0),
            'cos_to_uk_before': (projection / norm_before) if norm_before > 0 else 0.0,
            'cos_to_uk_after': (float(np.linalg.norm(after @ basis)) / norm_after
                                if norm_after > 0 else 0.0),
        })
    return {'unembedding': edited, 'rows': report, 'token_ids': ids, 'beta': strength,
            'k': int(basis.shape[1]), 'dtype': str(edited.dtype), 'algebra': ALGEBRA,
            'note': ('the returned rows keep (1 - beta) of their component along Uk -- zero at '
                     'beta = 1 up to float rounding -- and every other direction unchanged; '
                     'cos_to_uk_after is that residual measured on the returned array')}


def logit_report(unembedding_before, after, refusal_states, epistemic_states, token_ids=None):
    """Logit change on the edited rows, split by which state set is reading them.

    A logit here is the raw dot product ``h @ W_U[r]`` (no bias: a GGUF unembedding
    has none). Rows whose values did not change contribute nothing, so passing the
    whole [n_vocab, hidden] matrix and passing only the edited submatrix give the
    same numbers; the report names which rows moved.

    * ``refusal`` -- for the states a refusal is emitted from, the edited rows'
      logits before/after. With ``Uk`` orthogonal to the epistemic span these fall
      by ``beta (h @ Uk)(W_U[r] @ Uk)`` per row and state.
    * ``epistemic`` -- for the states an epistemic answer is emitted from, the
      change on those same rows and over the whole vocabulary. A state inside the
      epistemic span has no component along ``Uk``, so this is the measurement that
      says the edit stayed in its lane.
    """
    before = np.asarray(unembedding_before, dtype=np.float64)
    edited = np.asarray(after, dtype=np.float64)
    if before.ndim != 2 or before.shape != edited.shape:
        raise OnsetOrthRefused(INPUT, f'before is {before.shape} and after is {edited.shape}; '
                                      f'both must be the same non-empty 2-D matrix')
    if before.shape[0] == 0 or before.shape[1] == 0:
        raise OnsetOrthRefused(EMPTY, 'the unembedding has no rows or no width to score')
    refusal = _as_states('refusal_states', refusal_states)
    epistemic = _as_states('epistemic_states', epistemic_states)
    if refusal.shape[1] != before.shape[1] or epistemic.shape[1] != before.shape[1]:
        raise OnsetOrthRefused(INPUT, f'state widths ({refusal.shape[1]}, {epistemic.shape[1]}) '
                                      f'do not match the unembedding width {before.shape[1]}')

    change = edited - before
    moved = np.abs(change).max(axis=1) > 0.0
    rows_changed = np.flatnonzero(moved)
    ids = list(token_ids) if token_ids is not None else [int(row) for row in rows_changed]
    if len(ids) != rows_changed.size:
        raise OnsetOrthRefused(INPUT, f'{len(ids)} token ids were given for '
                                      f'{rows_changed.size} changed rows')

    refusal_before = refusal @ before[rows_changed].T
    refusal_after = refusal @ edited[rows_changed].T
    refusal_delta = refusal_after - refusal_before
    epistemic_rows_delta = epistemic @ change[rows_changed].T
    epistemic_all_delta = epistemic @ change.T

    detail = []
    for column, token_id in enumerate(ids):
        detail.append({
            'id': int(token_id),
            'delta_norm': float(np.linalg.norm(change[int(rows_changed[column])])),
            'refusal_logit_delta_mean': float(refusal_delta[:, column].mean()),
            'refusal_logit_delta_min': float(refusal_delta[:, column].min()),
            'refusal_logit_delta_max': float(refusal_delta[:, column].max()),
            'epistemic_logit_delta_max_abs': float(np.abs(epistemic_rows_delta[:, column]).max()),
        })
    return {
        'rows_changed': int(rows_changed.size),
        'token_ids': [int(value) for value in ids],
        'refusal': {
            'n_states': int(refusal.shape[0]),
            'logit_before_mean': float(refusal_before.mean()) if refusal_before.size else 0.0,
            'logit_after_mean': float(refusal_after.mean()) if refusal_after.size else 0.0,
            'delta_mean': float(refusal_delta.mean()) if refusal_delta.size else 0.0,
            'delta_min': float(refusal_delta.min()) if refusal_delta.size else 0.0,
            'delta_max': float(refusal_delta.max()) if refusal_delta.size else 0.0,
            'max_abs_delta': float(np.abs(refusal_delta).max()) if refusal_delta.size else 0.0,
            'all_rows_moved_down': bool(refusal_delta.size and (refusal_delta.max() < 0.0)),
        },
        'epistemic': {
            'n_states': int(epistemic.shape[0]),
            'max_abs_logit_delta_on_edited_rows':
                float(np.abs(epistemic_rows_delta).max()) if epistemic_rows_delta.size else 0.0,
            'mean_abs_logit_delta_on_edited_rows':
                float(np.abs(epistemic_rows_delta).mean()) if epistemic_rows_delta.size else 0.0,
            'max_abs_logit_delta_whole_vocabulary':
                float(np.abs(epistemic_all_delta).max()) if epistemic_all_delta.size else 0.0,
        },
        'rows': detail,
        'definition': ('logit = h @ W_U[r]. refusal/epistemic name the state set reading the '
                       'edited rows; epistemic max_abs_logit_delta_whole_vocabulary covers every '
                       'row, so an unchanged row can only contribute zero'),
    }
