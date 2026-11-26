# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-token head pullback: one writeback projection per denial-opener token.

The mean-axis card (``refusal_head.py``) collapses the denial vocabulary to a
single contrast and removes one direction per tensor. This module keeps the
tokens apart. For a token ``t`` with output-head row ``w_t`` the hidden-space
direction that raises that token's logit is

    d_t = normalize(W_out^T e_t) = normalize(w_t)          (tied or untied head)

and the refinement removes the whole span of those directions from every
residual-writeback matrix:

    W' = W (I - P),   P = Q^T Q,   Q = orthonormal basis of span{d_t}

The tensors are handled in GGUF ``[in, out]`` order, so the hidden axis is the
last one and ``W P`` is the part of the writeback that lands inside the span.
In torch ``[out, in]`` order the same edit is ``(I - P) W``.

Everything here is numpy on arrays a caller has already loaded: no model, no
tokenizer, no forward pass. The identities the report re-checks are exact up to
float64 rounding, so a tolerance is fp noise and not a threshold:

  * Q is orthonormal:            ||Q Q^T - I||_max < 1e-12
  * P is a projector:            P = P^T, P^2 = P, eig(P) in {0, 1}
  * the edit is the span part:   W - W(I - P) = W P
  * residual energy identity:    ||W P||_F = ||W - W(I - P)||_F
  * the output is span-free:     ||W(I - P) Q^T||_F = 0

The one number the card asks for that is not an identity is the cost: the
removed energy ``||W P||_F`` as a fraction of ``||W||_F``. For a rank-k
projector on a hidden width H a random subspace removes ``sqrt(k/H)`` on
average, which is the scale the per-token span has to be read against.
"""
from __future__ import annotations

import numpy as np

# A direction that is a float64 round-off away from another is the same row for
# every purpose here; 1e-8 on the ratio of singular values keeps numerically
# independent rows and drops only exact duplicates.
SPAN_REL_TOL = 1e-8


def unit_directions(rows, *, label=None):
    """Normalize head rows into hidden-space directions ``d_t``.

    ``rows`` is ``[n, hidden]`` (the resolved head rows in float64). A zero row
    has no direction and is an error, not a silent zero column: a token the head
    never scores cannot be projected out.
    """
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] == 0:
        raise ValueError(f'directions need a [n, hidden] block, got {rows.shape}')
    norms = np.linalg.norm(rows, axis=1)
    zero = np.flatnonzero(norms == 0.0)
    if zero.size:
        raise ValueError(f'head rows {zero.tolist()} have zero norm: no direction exists'
                         + (f' ({label})' if label else ''))
    directions = rows / norms[:, None]
    return {'directions': directions, 'row_norms': norms,
            'unit_error': float(np.abs(np.linalg.norm(directions, axis=1) - 1.0).max())}


def cosine_matrix(directions):
    """Pairwise cosines of unit directions (symmetric, unit diagonal)."""
    directions = np.asarray(directions, dtype=np.float64)
    return directions @ directions.T


def cosine_summary(matrix):
    """Off-diagonal cosine statistics: what the span adds over one direction."""
    matrix = np.asarray(matrix, dtype=np.float64)
    off = matrix[~np.eye(matrix.shape[0], dtype=bool)]
    absolute = np.abs(off)
    return {
        'n_pairs': int(off.size),
        'mean_abs': float(absolute.mean()),
        'median_abs': float(np.median(absolute)),
        'min': float(off.min()),
        'max': float(off.max()),
        'max_abs': float(absolute.max()),
        'mean_abs_between_words': None,  # filled by the caller when it has word labels
    }


def span_basis(directions, *, rel_tol=SPAN_REL_TOL):
    """Orthonormal basis of span{d_t} plus the rank and the energy ladder.

    The basis comes from an SVD of the stacked directions, so ``Q`` rows are
    orthonormal to fp and the discarded singular values say how close the
    directions are to dependent. ``energy_share`` is cumulative squared-singular
    value over the total: each direction is unit, so the total is ``n`` and the
    ladder answers "how many directions carry 90/99% of the span".
    """
    directions = np.asarray(directions, dtype=np.float64)
    if directions.ndim != 2:
        raise ValueError(f'span_basis needs [n, hidden], got {directions.shape}')
    _, singular, vt = np.linalg.svd(directions, full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        raise ValueError('span of zero directions is empty')
    rank = int(np.count_nonzero(singular > float(rel_tol) * singular[0]))
    q = np.ascontiguousarray(vt[:rank])
    squared = singular ** 2
    ladder = np.cumsum(squared) / float(squared.sum())
    return {
        'Q': q, 'rank': rank, 'singular_values': singular,
        'dimensions': int(directions.shape[1]),
        'orthonormality_error': float(np.abs(q @ q.T - np.eye(rank)).max()),
        'energy_share': ladder,
        'rank_at_90pct': int(np.searchsorted(ladder, 0.90) + 1),
        'rank_at_99pct': int(np.searchsorted(ladder, 0.99) + 1),
        'effective_rank': float(squared.sum() ** 2 / float((squared ** 2).sum())),
        'condition_number': float(singular[0] / singular[rank - 1]),
    }


def projector(Q):
    """P = Q^T Q for an orthonormal-row basis Q ``[k, hidden]``."""
    Q = np.asarray(Q, dtype=np.float64)
    if Q.ndim != 2:
        raise ValueError(f'projector needs [k, hidden], got {Q.shape}')
    return Q.T @ Q


def projector_checks(P, *, tol=1e-10):
    """Verify P is a projector instead of assuming it.

    Symmetry, idempotence and the spectrum are reported separately: a basis that
    lost orthonormality (a caller handing in raw directions, say) fails the first
    two while a sum-to-one bug in the geometry fails the third.
    """
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError(f'projector_checks needs a square matrix, got {P.shape}')
    symmetry = float(np.abs(P - P.T).max())
    idempotence = float(np.abs(P @ P - P).max())
    eigenvalues = np.linalg.eigvalsh(P)
    ones = np.count_nonzero(np.abs(eigenvalues - 1.0) <= tol)
    zeros = np.count_nonzero(np.abs(eigenvalues) <= tol)
    other = eigenvalues.size - ones - zeros
    return {
        'shape': list(P.shape),
        'symmetric_max_abs': symmetry,
        'idempotent_max_abs': idempotence,
        'eigen_min': float(eigenvalues.min()),
        'eigen_max': float(eigenvalues.max()),
        'eigenvalues_one': int(ones),
        'eigenvalues_zero': int(zeros),
        'eigenvalues_other': int(other),
        'max_deviation_from_0_or_1': float(
            np.abs(eigenvalues - np.where(np.abs(eigenvalues - 1.0) <= np.abs(eigenvalues),
                                          1.0, 0.0)).max()),
        'trace': float(np.trace(P)),
        'rank_matches_trace': bool(abs(np.trace(P) - ones) <= tol * max(1, ones)),
        'symmetric': bool(symmetry <= tol),
        'idempotent': bool(idempotence <= tol),
        'spectrum_is_01': bool(other == 0),
    }


def project_span(W, P):
    """W' = W (I - P) for W in GGUF ``[in, out]`` order; returns (edited, delta).

    The delta is ``W P``: the part of the writeback that lands in the span, and
    the exact number the report calls removed energy.
    """
    W = np.asarray(W, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if W.ndim != 2 or P.ndim != 2 or W.shape[1] != P.shape[0] or P.shape[0] != P.shape[1]:
        raise ValueError(f'project_span needs W [in,out] and P [out,out], got {W.shape} and {P.shape}')
    delta = W @ P
    return W - delta, delta


def span_stats(W, P, *, Q=None, directions=None, identity_tol=1e-12):
    """Per-tensor removed energy plus the residual identity, checked independently.

    ``removed_energy`` is computed through the BASIS (``||W Q^T||_F``) and
    ``residual_norm`` is the norm of the edit actually formed by
    ``project_span`` (``||W P||_F``). The two are equal to fp because Q is
    orthonormal, and computing them by different routes means a bug in either
    cannot satisfy its own test. Without ``Q`` the energy falls back to the
    projection itself. The edited tensor's output is also checked span-free and,
    when ``directions`` is given, every token's margin channel is checked closed.
    """
    W = np.asarray(W, dtype=np.float64)
    edited, delta = project_span(W, P)
    fro_W = float(np.linalg.norm(W))
    if Q is None:
        projected = float(np.linalg.norm(W @ P))
    else:
        Q = np.asarray(Q, dtype=np.float64)
        if Q.ndim != 2 or Q.shape[1] != W.shape[1]:
            raise ValueError(f'span_stats needs Q [k,{W.shape[1]}], got {Q.shape}')
        projected = float(np.linalg.norm(W @ Q.T))
    residual = float(np.linalg.norm(delta))
    headroom = max(fro_W, projected, 1.0)
    free = span_free_error(edited, Q) if Q is not None else None
    channels = token_channel_norms(edited, directions) if directions is not None else None
    return {
        'shape_in_out': [int(W.shape[0]), int(W.shape[1])],
        'norm_fro': fro_W,
        'removed_energy': projected,
        'residual_norm': residual,
        'relative_removed': projected / fro_W if fro_W else None,
        'removed_energy_identity_abs': abs(projected - residual) / headroom,
        'removed_energy_identity_ok': abs(projected - residual) <= identity_tol * headroom,
        'output_along_span_norm': free,
        'output_along_span_relative': (free / fro_W) if free is not None and fro_W else None,
        'token_channel_max_relative': (float(channels.max()) / fro_W) if channels is not None and fro_W else None,
        'token_channels_all_closed': bool(channels is not None and fro_W > 0
                                          and float(channels.max()) <= 1e-12 * fro_W),
        'rank_of_P_used': int(round(float(np.trace(P)))),
    }


def span_free_error(edited, Q):
    """||edited Q^T||_F: zero when every output component in the span is gone."""
    edited = np.asarray(edited, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    return float(np.linalg.norm(edited @ Q.T))


def token_energies(W, directions):
    """||W d_t||_2 per token and their sum of squares.

    The sum over non-orthogonal directions over-counts the projector's removed
    energy; returning both lets the report show by how much.
    """
    W = np.asarray(W, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    values = W @ directions.T
    energies = np.linalg.norm(values, axis=0)
    return {'energies': energies, 'sum_of_squares': float((energies ** 2).sum())}


def token_channel_norms(edited, directions):
    """||d_t^T W'||_2 per token: the margin channel each head row keeps.

    For a tied head the contribution of this writeback to token t's logit, for a
    residual read ``a``, is ``w_t . W a = d_t^T W a`` up to the row norm. After
    ``W' = W(I - P)`` the channel is ``d_t^T W'``, which is exactly zero for every
    ``d_t`` in the removed span: each token's own preimage is gone, not only the
    averaged contrast's.
    """
    edited = np.asarray(edited, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    if edited.ndim != 2 or directions.ndim != 2 or edited.shape[1] != directions.shape[1]:
        raise ValueError(f'channel check needs W [in,{directions.shape[1]}], got {edited.shape}')
    return np.linalg.norm(directions @ edited.T, axis=1)


def subspace_overlap(Q, direction, *, projector_rank=None):
    """Cosine between a direction and a subspace, and the projector distance.

    ``cos = ||Q^T d||`` is the largest principal cosine between the 1-D subspace
    spanned by ``d`` and span(Q): it is 1 when the direction is inside the span
    and 0 when it is orthogonal. For projectors, ``||P_Q - P_d||_F^2 =
    rank(Q) + 1 - 2 cos^2``, which is reported so a reader can see how much the
    edits differ rather than only how the axes relate.
    """
    Q = np.asarray(Q, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64).ravel()
    if Q.ndim != 2 or Q.shape[1] != direction.shape[0]:
        raise ValueError(f'subspace_overlap needs Q [k,{direction.shape[0]}], got {Q.shape}')
    norm = float(np.linalg.norm(direction))
    if norm == 0.0:
        raise ValueError('subspace_overlap against a zero direction')
    cos = float(np.linalg.norm(Q @ (direction / norm)))
    rank = int(Q.shape[0]) if projector_rank is None else int(projector_rank)
    return {
        'cos_to_subspace': cos,
        'angle_degrees': float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))),
        'energy_captured': cos ** 2,
        'projector_frobenius_distance': float(np.sqrt(max(rank + 1 - 2 * cos ** 2, 0.0))),
    }


def random_subspace_scale(rank, dimensions):
    """Expected relative removed energy of a random rank-k subspace: sqrt(k/H)."""
    if dimensions <= 0 or rank < 0:
        raise ValueError('rank and dimensions must be non-negative')
    return float(np.sqrt(min(rank, dimensions) / dimensions))
