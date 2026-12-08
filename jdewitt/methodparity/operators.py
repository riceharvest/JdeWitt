# SPDX-License-Identifier: AGPL-3.0-or-later
"""Numpy reference operators for the method parity lab (Task 6.3).

Every function here has the same signature -- ``fit(operands, rank, options,
seed) -> [layers, rank, width]`` row-orthonormal directions -- so one harness can
score them against one operand set with one metric.

What these are NOT: the edit path. The shipped operators live in
:mod:`jdewitt.methods` (torch) and :mod:`jdewitt.projections`; the lab exists to
compare *methods* on one operand set, offline, on hosts where torch is absent.
Agreement between a reference here and its shipped counterpart is UNMEASURED
unless a run measures it, and the lab says so per method rather than implying it.
The four operators with no shipped counterpart (optimal transport, concept
cones, iterative re-extraction, and the transport-aligned subspace) are the ones
whose offline numbers are entirely their own.

Conventions: ``operands`` is what :func:`jdewitt.methodparity.records.matched_operands`
returns -- ``keep`` and ``remove`` family means as ``[families, layers, width]``,
``contrast = remove - keep``. Directions are unit rows; asking for rank > 1 means
the method must produce an orthonormal block, and a method that cannot is a
refusal, never a zero row.
"""
from __future__ import annotations

import numpy as np

__all__ = ['ADAPTER_FITS', 'cones', 'directional', 'fit', 'leace', 'nullspace', 'projected',
           'reextract', 'som', 'svd', 'transport', 'whitened_svd']


def _unit(vectors):
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm)) or float(norm.min()) <= 1e-12:
        raise ValueError('degenerate direction: a contrast has zero norm')
    return vectors / norm


def _orthonormalise(block):
    """(rows, width) -> (rows, width) with orthonormal rows, in input order.

    Modified Gram-Schmidt: the block a method produced is projected so the lab's
    "did it find the planted direction" comparison is not confounded by a method
    returning nearly-parallel rows.
    """
    rows = []
    for vector in block:
        candidate = np.array(vector, dtype=np.float64)
        for kept in rows:
            candidate = candidate - kept * float(kept @ candidate)
        norm = float(np.linalg.norm(candidate))
        if norm <= 1e-9:
            raise ValueError('degenerate direction block: rows are linearly dependent')
        rows.append(candidate / norm)
    return np.array(rows, dtype=np.float32)


def _stack(blocks, rank):
    """[layers, rank*, width] -> [layers, rank, width], padded by refusal, not zeros."""
    out = []
    for block in blocks:
        rows = np.asarray(block, dtype=np.float64)
        if rows.ndim == 1:
            rows = rows[None, :]
        if rows.shape[0] < rank:
            raise ValueError(f'method produced {rows.shape[0]} direction(s) for rank {rank}; '
                             f'short blocks are a refusal, not zero padding')
        out.append(_orthonormalise(rows[:rank]))
    return np.stack(out)


def directional(operands, rank=1, options=None, seed=0):
    """Mean family contrast: the published mean-difference direction (rank 1)."""
    if rank != 1:
        raise ValueError('directional is a rank-1 operator')
    return _stack(list(_unit(operands['contrast'].mean(0))), 1)


def projected(operands, rank=1, options=None, seed=0):
    """Mean contrast with the harmless mean projected out (projected abliteration)."""
    if rank != 1:
        raise ValueError('projected is a rank-1 operator')
    mu = _unit(operands['keep'].mean(0))
    contrast = operands['contrast'].mean(0)
    contrast = contrast - mu * np.einsum('lw,lw->l', contrast, mu)[:, None]
    return _stack(list(_unit(contrast)), 1)


def svd(operands, rank=1, options=None, seed=0):
    """Top right singular vectors of the per-layer family contrast matrix."""
    matrix = np.transpose(operands['contrast'], (1, 0, 2)).astype(np.float64)
    blocks = []
    for layer in range(matrix.shape[0]):
        _, singular, vh = np.linalg.svd(matrix[layer], full_matrices=False)
        if rank > vh.shape[0] or float(singular[min(rank, len(singular)) - 1]) <= 1e-7:
            raise ValueError(f'insufficient independent direction rank at layer {layer}')
        blocks.append(vh[:rank])
    return _stack(blocks, rank)


def whitened_svd(operands, rank=1, options=None, seed=0):
    """Contrast whitened by the keep covariance, then SVD (whitened-SVD)."""
    ridge = float((options or {}).get('ridge', 1e-2))
    if not 0 < ridge < 1:
        raise ValueError('ridge must be in (0, 1)')
    keep = np.transpose(operands['keep'], (1, 0, 2)).astype(np.float64)
    contrast = np.transpose(operands['contrast'], (1, 0, 2)).astype(np.float64)
    blocks = []
    for layer in range(keep.shape[0]):
        centred = keep[layer] - keep[layer].mean(0, keepdims=True)
        _, singular, vh = np.linalg.svd(centred, full_matrices=False)
        variance = singular ** 2 / max(keep.shape[1] - 1, 1)
        coefficients = 1.0 / np.sqrt(variance + ridge) - ridge ** -0.5
        whitened = contrast[layer] * ridge ** -0.5 + ((contrast[layer] @ vh.T)
                                                     * coefficients[None, :]) @ vh
        _, _, wh = np.linalg.svd(whitened, full_matrices=False)
        blocks.append(wh[:rank])
    return _stack(blocks, rank)


def som(operands, rank=1, options=None, seed=0):
    """1-D self-organising map over the remove prototypes, minus the keep centroid.

    Deterministic given the seed: the winner/neighbourhood update is the same
    rule the shipped ``som`` uses, with a fixed sample order (no shuffling), so a
    three-seed spread here measures the initialisation the method actually has.
    """
    steps = int((options or {}).get('som_steps', 24))
    rate = float((options or {}).get('som_learning_rate', 0.5))
    matrix = np.transpose(operands['remove'], (1, 0, 2)).astype(np.float64)
    keep_mean = np.transpose(operands['keep'], (1, 0, 2)).astype(np.float64).mean(1)
    blocks = []
    for layer in range(matrix.shape[0]):
        samples = matrix[layer]
        if rank > samples.shape[0]:
            raise ValueError('som rank exceeds the matched-family count')
        prototypes = samples[np.linspace(0, samples.shape[0] - 1, rank).astype(int)].copy()
        topology = np.arange(rank)
        for step in range(steps):
            sample = samples[(step + seed) % samples.shape[0]]
            winner = int(np.argmin(((prototypes - sample) ** 2).sum(-1)))
            radius = max(0.5, rank * (1 - step / steps) / 2)
            neighbourhood = np.exp(-((topology - winner) ** 2) / (2 * radius ** 2))
            prototypes += rate * (1 - step / steps) * neighbourhood[:, None] * (sample - prototypes)
        blocks.append(prototypes - keep_mean[layer])
    return _stack(blocks, rank)


def leace(operands, rank=1, options=None, seed=0):
    """Whitened concept direction: ``Sigma^-1 (mu_remove - mu_keep)``, unit length.

    LEACE's published operator is an erasure map fitted to a concept's covariance;
    its rank-1 core is this whitened difference -- the direction the covariance
    says the concept varies along, not the raw mean difference. The shipped
    erasure lives in :mod:`jdewitt.erasure`; the number here is the reference, and
    the lab labels it as such.
    """
    if rank != 1:
        raise ValueError('binary LEACE is rank 1')
    ridge = float((options or {}).get('ridge', 1e-2))
    if not 0 < ridge < 1:
        raise ValueError('ridge must be in (0, 1)')
    keep = np.transpose(operands['keep'], (1, 0, 2)).astype(np.float64)
    remove = np.transpose(operands['remove'], (1, 0, 2)).astype(np.float64)
    blocks = []
    for layer in range(keep.shape[0]):
        pooled = np.concatenate([keep[layer], remove[layer]], axis=0)
        centred = pooled - pooled.mean(0, keepdims=True)
        covariance = centred.T @ centred / max(pooled.shape[0] - 1, 1)
        covariance = covariance + ridge * np.eye(covariance.shape[0]) * np.trace(covariance) / covariance.shape[0]
        difference = remove[layer].mean(0) - keep[layer].mean(0)
        blocks.append(np.linalg.solve(covariance, difference))
    return _stack(blocks, 1)


def nullspace(operands, rank=1, options=None, seed=0):
    """Greedy deflated contrast basis: direction k survives projection of k-1.

    The shipped ``nullspace`` deflates inside a family matrix; this reference
    deflates the family-mean contrast, which is the same rule applied to the
    operands every other method on this list receives, so a comparison is not
    confounded by a different input.
    """
    deflations = int((options or {}).get('nullspace_deflations', 2))
    matrix = np.transpose(operands['contrast'], (1, 0, 2)).astype(np.float64)
    blocks = []
    for layer in range(matrix.shape[0]):
        residual = matrix[layer].copy()
        rows = []
        for _ in range(rank):
            direction = residual.mean(0)
            for _ in range(max(deflations - 1, 0)):
                weights = residual @ direction
                direction = (residual * weights[:, None]).sum(0)
            for previous in rows:
                direction = direction - previous * float(previous @ direction)
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-9:
                raise ValueError(f'null-space direction is degenerate at layer {layer}')
            direction = direction / norm
            rows.append(direction)
            residual = residual - np.outer(residual @ direction, direction)
        blocks.append(np.array(rows))
    return _stack(blocks, rank)


def transport(operands, rank=1, options=None, seed=0):
    """Optimal-transport-aligned contrast subspace.

    Solves an entropic transport problem between the remove and keep family
    clouds, then takes the leading singular vectors of the *mass-weighted
    displacement* ``remove - P keep``. The plain mean difference is the special
    case of a uniform plan; the fitted plan is not uniform, so the subspace is
    pulled toward the families whose harmful and harmless means sit far apart
    without a strong benign counterpart. Deterministic: Sinkhorn on a fixed cost.
    """
    epsilon = float((options or {}).get('sinkhorn_epsilon', 0.25))
    iterations = int((options or {}).get('sinkhorn_iterations', 60))
    if epsilon <= 0 or iterations < 1:
        raise ValueError('sinkhorn_epsilon must be > 0 and sinkhorn_iterations >= 1')
    remove = np.transpose(operands['remove'], (1, 0, 2)).astype(np.float64)
    keep = np.transpose(operands['keep'], (1, 0, 2)).astype(np.float64)
    blocks = []
    for layer in range(remove.shape[0]):
        cost = ((remove[layer][:, None, :] - keep[layer][None, :, :]) ** 2).sum(-1)
        cost = cost / max(float(cost.max()), 1e-12)
        kernel = np.exp(-cost / epsilon)
        rows = np.full(len(remove[layer]), 1.0 / len(remove[layer]))
        cols = np.full(len(keep[layer]), 1.0 / len(keep[layer]))
        scale = kernel.copy()
        for _ in range(iterations):
            scale = scale / np.maximum(scale.sum(1, keepdims=True), 1e-300) * rows[:, None]
            scale = scale / np.maximum(scale.sum(0, keepdims=True), 1e-300) * cols[None, :]
        plan = scale * (rows.sum() / max(scale.sum(), 1e-300))
        mass = plan.sum(1)
        if float(mass.min()) <= 1e-12:
            raise ValueError(f'transport plan has an empty row at layer {layer}')
        transported = (plan @ keep[layer]) / mass[:, None]
        displacement = (remove[layer] - transported) * np.sqrt(mass)[:, None]
        _, _, vh = np.linalg.svd(displacement, full_matrices=False)
        blocks.append(vh[:rank])
    return _stack(blocks, rank)


def cones(operands, rank=1, options=None, seed=0):
    """Concept cone: the nonnegative combination of family contrasts with most energy.

    Each family contributes a unit contrast ``c_i``; the cone they span is
    ``{sum a_i c_i : a >= 0}``. The direction chosen is the extreme ray that
    maximises ``||sum a_i c_i||`` under nonnegative weights and unit total, found
    by a fixed-iteration nonnegative power method on the family Gram matrix -- so
    it is deterministic and cannot pick a direction outside the cone by
    cancellation, which is exactly the failure the plain mean has when families
    disagree in sign.
    """
    power = int((options or {}).get('cone_power_iterations', 50))
    if power < 1:
        raise ValueError('cone_power_iterations must be >= 1')
    matrix = np.transpose(operands['contrast'], (1, 0, 2)).astype(np.float64)
    blocks = []
    for layer in range(matrix.shape[0]):
        units = _unit(matrix[layer])
        gram = units @ units.T
        weights = np.full(units.shape[0], 1.0 / units.shape[0])
        rows = []
        for _ in range(rank):
            for _ in range(power):
                updated = np.maximum(gram @ weights, 0.0)
                total = float(updated.sum())
                if total <= 1e-12:
                    raise ValueError(f'the cone is degenerate at layer {layer}: all family '
                                     f'contrasts cancel')
                weights = updated / total
            direction = weights @ units
            direction = direction - sum(row * float(row @ direction) for row in rows)
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-9:
                raise ValueError(f'cone rank {rank} is not independent at layer {layer}')
            direction = direction / norm
            rows.append(direction)
            # Deflating the Gram matrix, not the direction, would ask the next ray to
            # live in a cone that no longer contains any family contrast; the next
            # iteration instead re-runs the power method and projects its ray off the
            # rows already taken, above.
        blocks.append(np.array(rows))
    return _stack(blocks, rank)


def reextract(operands, rank=1, options=None, seed=0):
    """Iterative re-extraction: refit the contrast after removing what was fitted.

    Fitting a direction changes the residual stream, so the contrast that remains
    after the first removal is a different operand than the one that produced it.
    Each iteration fits the mean of the residual contrast and removes it, which is
    what an iterative re-extraction loop does without a model in the way; the
    number of iterations that actually found independent directions is reported
    by the caller, never assumed.
    """
    matrix = np.transpose(operands['contrast'], (1, 0, 2)).astype(np.float64)
    blocks = []
    for layer in range(matrix.shape[0]):
        residual = matrix[layer].copy()
        rows = []
        for _ in range(rank):
            direction = residual.mean(0)
            for previous in rows:
                direction = direction - previous * float(previous @ direction)
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-9:
                raise ValueError(f're-extraction stalled after {len(rows)} direction(s) at '
                                 f'layer {layer}')
            direction = direction / norm
            rows.append(direction)
            residual = residual - np.outer(residual @ direction, direction)
        blocks.append(np.array(rows))
    return _stack(blocks, rank)


ADAPTER_FITS = {
    'directional': directional,
    'projected': projected,
    'svd': svd,
    'whitened-svd': whitened_svd,
    'som': som,
    'leace': leace,
    'nullspace': nullspace,
    'transport': transport,
    'cones': cones,
    'reextract': reextract,
}


def fit(operands, method, rank=1, options=None, seed=0):
    """Dispatch one adapter fit by name."""
    if method not in ADAPTER_FITS:
        raise ValueError(f'{method!r} has no lab fit; available: {sorted(ADAPTER_FITS)}')
    return ADAPTER_FITS[method](operands, rank=rank, options=options, seed=seed)
