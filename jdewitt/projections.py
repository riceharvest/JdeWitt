# SPDX-License-Identifier: AGPL-3.0-or-later
"""Projection modes for the rank-k / RDO apply path: norm-preserving, null-space, winsorized.

The plain removal is one line of algebra: for an orthonormal row block ``D`` (k, out)
and a weight ``W`` (out, in),

    delta = -strength * D^T (D W)          (``ggufio.axis_delta``, ``spanfit.removal_delta``)

It removes the fitted direction and nothing else. That is the right default, and every
mode here is OFF unless a caller asks for it — ``ProjectionModes().is_default()`` is the
byte-identical plain removal, and the check script asserts that equality rather than
assuming it.

The four modes competitors ship, each as one option on the same delta:

1. ``norm_preserve='frobenius'`` — the projection shortens every row it touches, so the
   tensor's Frobenius norm drops and the module's output scale changes with it. The
   correction rescales the edited tensor by ``||W||_F / ||W+delta||_F``, restoring the
   norm to a STATED tolerance (``norm_tolerance``, relative) and refusing if the rescaled
   tensor still misses it. ``'row'`` does the same per row (Heretic's ``full`` mode, the
   generalisation of the in-repo ``--repair renorm``).

2. ``protect`` — a supplied orthonormal basis ``Q`` (p, out) of a subspace the edit must
   not touch, typically the top-p SVD directions of a capability corpus. The removal
   basis loses its protected component and is re-orthonormalised, so the shipped delta is
   ``W - P_perp^T A (A^T P_perp W)`` with ``P_perp = I - Q^T Q``. The protected-subspace
   leakage is MEASURED both ways (with and without the constraint): the fraction of the
   edit's energy that lands inside ``Q``, and the relative change of the protected readout
   ``Q W``.

3. ``winsor_quantile`` — the fitted delta's outlier coordinates are clipped at the stated
   quantile of ``|delta|`` before the writer sees them, so one coordinate cannot dominate
   what a 4-bit tile has to store. The clip fraction is reported, and so is
   ``cos(clipped, raw)``: winsorising that changed the direction would be a different edit,
   not a safer one.

4. ``quantization_roundtrip`` — not a mode: a check. Encode the edited tensor with the
   codec the file actually stores, decode it, and report ``max|stored - edited|`` and
   ``cos(realized delta, intended delta)``. An edit that does not survive its own codec is
   not shipped, and this is the number that says so.

Order of operations is fixed and documented: protect -> delta -> winsorise -> norm-preserve.
Norm preservation runs LAST because it is the mode with an exactness claim, and a claim
made before the last mutation is not a claim about the shipped tensor.

Two further modes (see ``MPOA.md``), same contract, same OFF default:

5. ``mpoa='row'|'tensor'`` — magnitude-preserving orthogonal ablation (Lai 2025). Normalise
   the weight to unit rows (or one unit Frobenius norm), remove the direction block from
   THAT, rescale each row (or the tensor) back to its original magnitude. Not the same
   arithmetic as ``norm_preserve='row'``: that rescales ``W - D^T D W``; MPOA projects
   ``W / ||W_i||``, so every output row votes equally in the projection coefficient.

6. ``biproject`` — two-sided projection ``(I - sP_L) W (I - sP_R)`` with the second basis
   supplied (``(m, other_width)`` array) or derived (``'readout'``: the row space of the
   fitted block's own readout ``D W``). Left/right residuals and delta-energy fractions
   are measured for the one-sided and the two-sided edit.

Every mode composes: the arithmetic is numpy float64 internally and returns float32, so a
norm claim is exact to ~1e-7 relative long before the stated 1e-3 tolerance applies.
"""
from __future__ import annotations

import hashlib

import numpy as np

NORM_MODES = ("frobenius", "row")
DEFAULT_NORM_TOLERANCE = 1e-3
MPOA_VARIANTS = ("row", "tensor")
BIPROJECT_DERIVATIONS = ("readout",)

#: A removal basis projected into the protected complement keeps at least this fraction
#: of its own length, or the request is refused: a protected subspace that contains the
#: removal direction means the two constraints contradict and nothing can be removed.
MIN_RETAINED_FRACTION = 1e-3
#: Singular-value floor, relative to the largest, for calling a projected direction alive.
SPAN_FLOOR = 1e-6


def _checked_basis(value, label):
    basis = np.asarray(value, dtype=np.float64)
    if basis.ndim == 1:
        basis = basis.reshape(1, -1)
    if basis.ndim != 2 or basis.shape[0] < 1 or basis.shape[1] < 1:
        raise ValueError(f'{label} must be a 2-D (m, width) basis, got shape {list(basis.shape)}')
    if not np.isfinite(basis).all():
        raise ValueError(f'{label} contains NaN/Inf')
    return basis


class ProjectionModes:
    """The options as one immutable operand bundle; all default to off.

    ``protect`` is a (p, width) row-orthonormal basis, or None. Calling with no arguments
    gives the plain removal, and ``is_default()`` is what the writers branch on so the old
    arithmetic is never re-derived. ``mpoa`` is None, ``'row'`` or ``'tensor'``;
    ``biproject`` is None, ``'readout'``, a (m, other_width) basis array or a
    ``{other_width: basis}`` mapping.
    """

    __slots__ = ("norm_preserve", "norm_tolerance", "protect", "winsor_quantile", "mpoa",
                 "biproject")

    def __init__(self, norm_preserve=None, norm_tolerance=DEFAULT_NORM_TOLERANCE,
                 protect=None, winsor_quantile=None, mpoa=None, biproject=None):
        if norm_preserve is not None and norm_preserve not in NORM_MODES:
            raise ValueError(f'norm_preserve must be one of {", ".join(NORM_MODES)} or None, '
                             f'not {norm_preserve!r}')
        if not (0.0 < float(norm_tolerance) < 1.0):
            raise ValueError(f'norm_tolerance must be in (0, 1), not {norm_tolerance!r}')
        if winsor_quantile is not None and not (0.0 < float(winsor_quantile) <= 1.0):
            raise ValueError(f'winsor_quantile must be in (0, 1], not {winsor_quantile!r}')
        if mpoa is not None and mpoa not in MPOA_VARIANTS:
            raise ValueError(f'mpoa must be one of {", ".join(MPOA_VARIANTS)} or None, '
                             f'not {mpoa!r}')
        self.norm_preserve = norm_preserve
        self.norm_tolerance = float(norm_tolerance)
        basis = None if protect is None else np.asarray(protect, dtype=np.float64)
        if basis is not None:
            if basis.ndim != 2 or basis.shape[0] < 1 or basis.shape[1] < 1:
                raise ValueError(f'protect must be a 2-D (p, width) basis, got shape '
                                 f'{list(basis.shape)}')
            if not np.isfinite(basis).all():
                raise ValueError('protect contains NaN/Inf')
        self.protect = basis
        self.winsor_quantile = None if winsor_quantile is None else float(winsor_quantile)
        self.mpoa = mpoa
        if isinstance(biproject, str):
            if biproject not in BIPROJECT_DERIVATIONS:
                raise ValueError(f'biproject must be a basis array, one of '
                                 f'{", ".join(BIPROJECT_DERIVATIONS)} or None, not '
                                 f'{biproject!r}')
        elif isinstance(biproject, dict):
            # {other-side width: basis}: a model's input widths differ per tensor kind
            # (attention-out vs FFN-down), and one basis cannot span both.
            biproject = {int(k): _checked_basis(v, f'biproject[{k}]') for k, v in biproject.items()}
            if not biproject:
                raise ValueError('biproject is an empty {width: basis} mapping')
        elif biproject is not None:
            biproject = _checked_basis(biproject, 'biproject')
        self.biproject = biproject
        if (mpoa is not None or biproject is not None) and (
                protect is not None or winsor_quantile is not None):
            from .errors import EditRefused

            raise EditRefused(
                "INPUT_ERROR",
                'mpoa / biproject cannot be combined with protect or winsor_quantile: the '
                'row rescale and the second projection both re-inject the protected readout, '
                'and a winsorised delta no longer matches the norm claim. Each of those '
                'modes owns the last mutation of the tensor; pick one family')
        if mpoa is not None and norm_preserve is not None:
            from .errors import EditRefused

            raise EditRefused(
                "INPUT_ERROR",
                'mpoa already restores the norm (its own claim, its own tolerance); also '
                'asking for norm_preserve would rescale twice. Pass one of them')

    # -- identity -----------------------------------------------------------
    def is_default(self):
        """True when nothing is asked for, so the writer can keep the plain path."""
        return (self.norm_preserve is None and self.protect is None
                and self.winsor_quantile is None and self.mpoa is None
                and self.biproject is None)

    def to_json(self):
        """JSON-safe description; the basis is named by digest, never inlined.

        ``mpoa`` / ``biproject`` appear only when set, so a run that uses just the older
        modes serialises exactly as it did before they existed.
        """
        block = {"norm_preserve": self.norm_preserve,
                 "norm_tolerance": self.norm_tolerance,
                 "winsor_quantile": self.winsor_quantile,
                 "protect": None}
        if self.protect is not None:
            block["protect"] = {"rows": int(self.protect.shape[0]),
                                "width": int(self.protect.shape[1]),
                                "basis_sha256": hashlib.sha256(
                                    np.round(self.protect, 9).tobytes()).hexdigest()[:16]}
        if self.mpoa is not None:
            block["mpoa"] = self.mpoa
        if self.biproject is not None:
            if isinstance(self.biproject, str):
                block["biproject"] = {"derived": self.biproject}
            elif isinstance(self.biproject, dict):
                block["biproject"] = {"by_width": {
                    str(width): {"rows": int(basis.shape[0]),
                                 "basis_sha256": hashlib.sha256(
                                     np.round(basis, 9).tobytes()).hexdigest()[:16]}
                    for width, basis in sorted(self.biproject.items())}}
            else:
                block["biproject"] = {"rows": int(self.biproject.shape[0]),
                                      "width": int(self.biproject.shape[1]),
                                      "basis_sha256": hashlib.sha256(
                                          np.round(self.biproject, 9).tobytes()
                                      ).hexdigest()[:16]}
        return block

    def __repr__(self):  # pragma: no cover - debugging aid
        return f'ProjectionModes({self.to_json()})'


# ---------- basis algebra ----------

def _rows(matrix):
    """(k, W) view of a 1-D direction or a k-row subspace."""
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim != 2:
        raise ValueError(f'a direction block must be (W,) or (k, W), got {a.ndim}-D')
    return a


def orthonormal_rows(rows, reference=None, floor=SPAN_FLOOR, abs_floor=None):
    """Orthonormal basis of the row space, best-first, sign-aligned to ``reference``.

    Returns ``(basis, report)``. ``basis`` is (r, W) with ``r <= rows.shape[0]``: a row
    block that lost rank (because a protected subspace ate part of it) yields exactly the
    rows that survive, which is the honest answer — padding a dead direction back in would
    ship a projection that removes nothing while claiming rank k.

    Rows are collected through the SVD of the block, so the basis spans the same row space
    without inheriting a near-linear-dependence error from Gram-Schmidt. Each kept row is
    sign-flipped to agree with the reference row it overlaps most, so the direction keeps
    its meaning (removing it must still reduce the fitted side).

    ``abs_floor`` switches the rank test from relative (``floor * s_max``) to an absolute
    singular-value threshold. A relative test cannot tell a projected block that collapsed
    to rounding noise from a live rank-1 direction — its own largest singular value is the
    noise — so a caller that has already decided what "alive" means numerically must pass
    ``abs_floor``.
    """
    a = _rows(rows)
    if a.shape[0] == 0:
        return np.zeros((0, a.shape[1])), {"rank": 0, "dropped": 0,
                                           "orthonormality_error": 0.0}
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    top = float(s[0]) if s.size else 0.0
    if abs_floor is None:
        threshold = floor * top if top > 0 else 0.0
    else:
        threshold = float(abs_floor)
    keep = s > threshold
    basis = vh[keep].astype(np.float64)
    if reference is not None and basis.shape[0] and _rows(reference).shape == a.shape:
        ref = _rows(reference)
        for index in range(basis.shape[0]):
            overlaps = ref @ basis[index]
            if float(overlaps[np.argmax(np.abs(overlaps))]) < 0.0:
                basis[index] = -basis[index]
    gram = basis @ basis.T if basis.shape[0] else np.zeros((0, 0))
    error = float(np.max(np.abs(gram - np.eye(basis.shape[0])))) if basis.shape[0] else 0.0
    return basis, {"rank": int(basis.shape[0]), "dropped": int((~keep).sum()),
                   "orthonormality_error": round(error, 12)}


def _cos(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.sum(np.asarray(a, np.float64) * np.asarray(b, np.float64)) / (na * nb))


def _winsorize(delta, quantile):
    """Clip |delta| at its own ``quantile`` quantile, sign kept; report what moved."""
    flat = np.abs(np.asarray(delta, dtype=np.float64)).reshape(-1)
    if flat.size == 0:
        return np.asarray(delta, np.float32), {"quantile": quantile, "threshold": 0.0,
                                               "clipped": 0, "coordinates": 0,
                                               "clip_fraction": 0.0,
                                               "cos_to_raw_delta": 1.0, "norm_ratio": 1.0}
    threshold = float(np.quantile(flat, quantile))
    clipped = np.clip(np.asarray(delta, dtype=np.float64), -threshold, threshold)
    moved = np.abs(np.abs(np.asarray(delta, np.float64)) - np.abs(clipped)) > 0.0
    count = int(moved.sum())
    raw_norm = float(np.linalg.norm(delta))
    report = {"quantile": quantile,
              "threshold": round(threshold, 9),
              "clipped": count,
              "coordinates": int(flat.size),
              "clip_fraction": round(count / flat.size, 6),
              "cos_to_raw_delta": round(_cos(clipped, delta), 9),
              "norm_ratio": round(float(np.linalg.norm(clipped)) / (raw_norm + 1e-30), 9)}
    return clipped.astype(np.float32), report


def _norm_report(weight, edited, mode, tolerance):
    """Before/after norms of the mode's own claim, and whether it met the tolerance."""
    w = np.asarray(weight, dtype=np.float64)
    e = np.asarray(edited, dtype=np.float64)
    if mode is None:
        return {"mode": None, "before": round(float(np.linalg.norm(w)), 9),
                "after": round(float(np.linalg.norm(e)), 9),
                "relative_deviation": round(abs(float(np.linalg.norm(e)) - float(np.linalg.norm(w)))
                                            / (float(np.linalg.norm(w)) + 1e-30), 12),
                "tolerance": None, "met": None, "rows": None,
                "note": 'no norm mode was asked for; this is the plain projection drop'}
    if mode == "frobenius":
        before = float(np.linalg.norm(w))
        after = float(np.linalg.norm(e))
        deviation = abs(after - before) / (before + 1e-30)
        return {"mode": "frobenius", "before": round(before, 9), "after": round(after, 9),
                "relative_deviation": round(deviation, 12), "tolerance": tolerance,
                "met": deviation <= tolerance, "rows": None}
    rows_before = np.linalg.norm(w, axis=1)
    rows_after = np.linalg.norm(e, axis=1)
    row_dev = np.abs(rows_after - rows_before) / np.maximum(rows_before, 1e-30)
    worst = float(row_dev.max()) if row_dev.size else 0.0
    return {"mode": "row", "before": round(float(np.linalg.norm(w)), 9),
            "after": round(float(np.linalg.norm(e)), 9),
            "relative_deviation": round(worst, 12), "tolerance": tolerance,
            "met": worst <= tolerance, "rows": int(rows_before.size),
            "row_ratio_min": round(float(np.min(rows_after / np.maximum(rows_before, 1e-30))), 9),
            "row_ratio_max": round(float(np.max(rows_after / np.maximum(rows_before, 1e-30))), 9)}


# ---------- the mode-aware delta ----------

def project_with_modes(weight, axes, scale=1.0, space="output", modes=None, name=None,
                        allow_inversion=False):
    """``(delta, info)`` for one tensor: the plain projection plus the requested modes.

    ``modes is None`` or ``modes.is_default()`` returns exactly
    ``ggufio.axis_delta(axes, weight, scale, space)`` — the same dtype and the same
    arithmetic a numpy float32 float64 promotion produces on this path, so a caller that
    threads modes through its writer cannot change default bytes.

    The returned ``info`` is JSON-safe and carries, per mode it ran, the numbers a claim
    needs: norm before/after and deviation, protected leakage with AND without the
    constraint, the winsoriser's clip fraction, and the removal energy the constraints
    left standing.
    """
    from .ggufio import axis_delta

    modes = ProjectionModes() if modes is None else modes
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f'{name or "tensor"}: projection modes need a 2-D weight, got '
                         f'{w.ndim}-D shape {list(w.shape)}')
    if modes.is_default():
        # The default path is the old path, literally: one call, no re-derivation.
        return axis_delta(axes, w, scale, space,
                          allow_inversion=allow_inversion), {"modes": modes.to_json(),
                                                             "default_path": True}

    if space not in ("output", "input"):
        raise ValueError(f'unknown axis space {space!r}')
    width = w.shape[0] if space == "output" else w.shape[1]
    raw = _rows(axes)
    if raw.shape[1] != width:
        raise ValueError(f'{name or "tensor"}: direction width {raw.shape[1]} does not match '
                         f'the {space}-space width {width}')

    info = {"modes": modes.to_json(), "default_path": False, "tensor": name,
            "space": space, "scale": float(scale)}

    if modes.mpoa is not None or modes.biproject is not None:
        return _project_mpoa_biprojected(w, raw, scale, space, modes, info, name)

    # -- 1. protect: strip the protected subspace out of the removal basis ------------
    basis, basis_report = orthonormal_rows(raw, reference=raw)
    info["basis_in"] = {"rank": basis_report["rank"], "dropped": basis_report["dropped"],
                        "orthonormality_error": basis_report["orthonormality_error"]}
    protected = None
    if modes.protect is not None:
        q = np.asarray(modes.protect, dtype=np.float64)
        if q.shape[1] != width:
            raise ValueError(f'{name or "tensor"}: protect basis is {q.shape[1]}-wide, the '
                             f'{space} space needs {width}; the basis belongs to another model')
        q_orth, q_report = orthonormal_rows(q, reference=None)
        # The removal rows minus their protected component: P_perp A^T, applied on the right.
        complement = basis - (basis @ q_orth.T) @ q_orth
        # How much of the removal block SURVIVED, measured against the block that went in.
        # This must NOT be a per-block SVD threshold: `orthonormal_rows` keeps a singular
        # value above a fraction of that block's OWN largest, so a block that the
        # projection reduced to rounding noise still looks rank-1 to it and would be
        # silently accepted as a live direction — a removal that removes nothing while the
        # report claims rank k. The Frobenius ratio is the honest scalar.
        retained = float(np.linalg.norm(complement)) / (float(np.linalg.norm(basis)) + 1e-30)
        info["protect"] = {
            "basis_rows": int(q_orth.shape[0]),
            "requested_rows": int(q.shape[0]),
            "basis_orthonormality_error": round(q_report["orthonormality_error"], 12),
            "protection_floor": MIN_RETAINED_FRACTION,
        }
        if retained < MIN_RETAINED_FRACTION:
            from .errors import EditRefused

            raise EditRefused(
                "PROTECT_CANCELS_EDIT",
                f'{name or "tensor"}: the removal basis lies inside the protected subspace '
                f'(retained length {retained:.3e} of the original block, against a '
                f'{MIN_RETAINED_FRACTION:g} floor), so nothing can be removed without editing '
                f'the subspace this call promised to leave alone. Drop --protect-basis or '
                f'lower the protected rank: a protected subspace that contains the direction '
                f'means the two constraints contradict, not that the edit should be empty.')
        basis_perp, perp_report = orthonormal_rows(complement, reference=basis,
                                                  abs_floor=SPAN_FLOOR * np.sqrt(basis.shape[0]))
        info["protect"].update({"retained_fraction": round(retained, 9),
                                "directions_dropped": int(basis_report["rank"]
                                                          - basis_perp.shape[0]),
                                "directions_kept": int(basis_perp.shape[0]),
                                "direction_singular_values_dropped":
                                    int(perp_report["dropped"])})
        basis = basis_perp
        protected = q_orth

    # -- 2. the delta (plain projection, from the possibly-protected basis) -----------
    if space == "output":
        delta64 = -float(scale) * (basis.T @ (basis @ w.astype(np.float64)))
    else:
        delta64 = -float(scale) * ((basis.T @ (basis @ w.astype(np.float64).T)).T)

    # -- 3. winsorise the delta's outlier coordinates --------------------------------
    if modes.winsor_quantile is not None:
        delta_w, winsor_report = _winsorize(delta64, modes.winsor_quantile)
        info["winsor"] = winsor_report
        delta64 = np.asarray(delta_w, dtype=np.float64)
        if protected is not None:
            # Clipping coordinates is not aware of the protected subspace, so a winsorised
            # delta leaks back into it. Re-projecting the CLIPPED delta onto the complement
            # restores both claims at once: the clip fraction above describes what the
            # winsoriser did, and `leakage` below describes the delta that ships. Doing it
            # the other way round (protect, then clip) would ship a leaked edit while the
            # report said zero.
            projector = protected
            if space == "output":
                delta64 = delta64 - projector.T @ (projector @ delta64)
            else:
                delta64 = delta64 - (delta64 @ projector.T) @ projector
            info["winsor"]["reprojected_after_clip"] = True

    # -- 4. norm preservation, LAST so the exactness claim covers the shipped tensor --
    edited64 = w.astype(np.float64) + delta64
    if modes.norm_preserve is not None:
        w64 = w.astype(np.float64)
        if modes.norm_preserve == "row" and protected is not None:
            # Per-row and per-subspace constraints cannot both hold on a 2-D weight, and
            # this is geometry rather than a tuning failure. An output-space subspace Q
            # MIXES rows (QW combines the 48 output rows into 3), so rescaling row i by
            # f_i changes Q·edited by (f_i - 1)·Q·W[i] for every row — measured 1.18e-2
            # relative on an orthogonal Q and worse when the axis sits near it. There is
            # no per-row factor that keeps ||Q·edited|| at ||Q·W||; refusing is the only
            # honest answer, because shipping it would report a tolerance it missed.
            # `frobenius` is fine here: it is one scalar, and inside the complement it
            # leaves Q·edited exactly unchanged (see _rescale_in_complement).
            from .errors import EditRefused

            raise EditRefused(
                "NORM_TOLERANCE",
                f'{name or "tensor"}: --norm-preserve row cannot be combined with '
                f'--protect-basis. A protected {space}-side subspace MIXES '
                f'{"rows" if space == "output" else "columns"} of the weight, so any '
                f'per-row rescale moves the protected readout and the '
                f'{modes.norm_tolerance:g} tolerance becomes unsatisfiable. Use '
                f'--norm-preserve frobenius (it restores the norm inside the protected '
                f'complement, leaving the readout exact), or drop --protect-basis for a '
                f'per-row claim. Refusing is the honest answer: a per-row norm claim under '
                f'a subspace constraint is a claim that cannot hold')
        # A norm claim and a null-space claim cannot both hold under a GLOBAL rescale.
        # Rescaling the edited tensor by f makes delta' = f d + (f-1) W, and (f-1) W has a
        # non-zero protected component (f-1)Q W for any f != 1: the rescale re-injects
        # exactly the leakage the constraint removed. Measured at 6.7e-2 absolute on the
        # 48x32 synthetic case before this was fixed. Nor is scaling the delta enough on its
        # own: restoring the norm by LENGTHENING d (the reflection root) removes the norm
        # drop by negating the direction instead of zeroing it, which is not a removal.
        #
        # The correction that holds both claims is a rescale INSIDE THE COMPLEMENT. With Qd
        # already zero, Q(edited) = Q W, so the protected readout is untouched; rescaling
        # only P_perp(edited) to P_perp(W)'s length restores the Frobenius norm exactly:
        #     ||Q W||^2 + s^2 ||P_perp(edited)||^2 = ||Q W||^2 + ||P_perp W||^2 = ||W||^2.
        # The direction is still zeroed (the removal happened before this step); only the
        # surviving complement's scale moves, which is what "keep the output scale" means.
        target_norm = float(np.linalg.norm(w64))
        if protected is None:
            edited64 = _rescale_rows(edited64, w64, modes.norm_preserve, name=name)
        else:
            edited64 = _rescale_in_complement(edited64, w64, protected, space,
                                              modes.norm_preserve, name=name)
        info["norm_correction"] = {
            "mode": modes.norm_preserve,
            "rule": ('rescale inside the protected complement: the protected readout is '
                     'exactly unchanged and the norm is restored to ||W||'),
            "target_norm": round(target_norm, 9),
            "space": ('complement' if protected is not None else 'full')}
    delta64 = edited64 - w.astype(np.float64)

    # -- measurements -----------------------------------------------------------------
    delta = delta64.astype(np.float32)
    edited = (w.astype(np.float64) + delta).astype(np.float32)
    info["norm"] = _norm_report(w, edited, modes.norm_preserve, modes.norm_tolerance)
    if modes.norm_preserve is not None and not info["norm"]["met"]:
        from .errors import EditRefused

        raise EditRefused(
            "NORM_TOLERANCE",
            f'{name or "tensor"}: {modes.norm_preserve}-norm preservation missed its '
            f'{modes.norm_tolerance:g} tolerance: relative deviation '
            f'{info["norm"]["relative_deviation"]:.3e} before the float32 cast. The mode is '
            f'refused rather than shipped, because a norm claim that misses its own tolerance '
            f'is the number the caller asked to be able to trust')
    info["norm"]["float32_deviation"] = round(
        abs(float(np.linalg.norm(edited)) - float(np.linalg.norm(w)))
        / (float(np.linalg.norm(w)) + 1e-30), 12)

    # Removal energy: what the constrained basis still projects out, against the plain fit.
    if protected is not None:
        def _readout(matrix):
            """The protected subspace's coordinates of a tensor in this axis space."""
            return protected @ matrix if space == "output" else matrix @ protected.T

        plain_basis, _ = orthonormal_rows(raw, reference=raw)
        if space == "output":
            plain_delta = -float(scale) * (plain_basis.T @ (plain_basis @ w.astype(np.float64)))
        else:
            plain_delta = -float(scale) * ((plain_basis.T @ (plain_basis @ w.astype(np.float64).T)).T)
        protected_of_plain = _readout(plain_delta)
        protected_of_delta = _readout(delta64)
        readout_norm = float(np.linalg.norm(_readout(w.astype(np.float64))))
        info["leakage"] = {
            "energy_fraction_plain": round(float(np.linalg.norm(protected_of_plain))
                                           / (float(np.linalg.norm(plain_delta)) + 1e-30), 9),
            "energy_fraction_constrained": round(float(np.linalg.norm(protected_of_delta))
                                                 / (float(np.linalg.norm(delta64)) + 1e-30), 9),
            "readout_change_plain": round(float(np.linalg.norm(protected_of_plain))
                                          / (readout_norm + 1e-30), 9),
            "readout_change_constrained": round(float(np.linalg.norm(protected_of_delta))
                                                / (readout_norm + 1e-30), 9),
            "edit_energy_ratio": round(float(np.linalg.norm(delta64))
                                       / (float(np.linalg.norm(plain_delta)) + 1e-30), 9),
        }
    info["delta"] = {"norm": round(float(np.linalg.norm(delta64)), 9),
                     "max_abs": round(float(np.max(np.abs(delta64))) if delta64.size else 0.0, 9),
                     "edited_norm": round(float(np.linalg.norm(edited64)), 9),
                     "weight_norm": round(float(np.linalg.norm(w)), 9)}
    return delta, info


# ---------- MPOA and biprojection ----------

def _fro(matrix):
    return float(np.linalg.norm(matrix))


def _apply_sides(x, left, right, scale):
    """``(I - s P_L) x (I - s P_R)``; a side that is None is not projected.

    Expanded for ``s = 1``: ``x - P_L x - x P_R + P_L x P_R``. The two projectors act on
    different axes (rows vs columns), so they commute and the order below is immaterial.
    """
    y = x
    if left is not None:
        y = y - float(scale) * (left.T @ (left @ y))
    if right is not None:
        y = y - float(scale) * ((y @ right.T) @ right)
    return y


#: A projected row/tensor shorter than this fraction of its original length has had its
#: whole direction removed; what is left is float32 rounding noise of the stored weight
#: (eps ~ 1.2e-7), and rescaling noise to the original magnitude would ship a confident
#: random vector.
MPOA_DEGENERATE_FRACTION = 1e-6


def _mpoa_rescale(projected, original, variant):
    """Restore the original magnitudes of ``projected`` rows (or the whole tensor).

    Returns ``(edited, degenerate_rows)``. A row whose whole direction was the removed
    one has no direction left to rescale; it stays at its projected value (rounding noise
    around zero) and is counted, because "restored its norm" would be false for it.
    """
    if variant == "tensor":
        have, target = _fro(projected), _fro(original)    # `projected` is on the unit scale
        if have <= MPOA_DEGENERATE_FRACTION:
            return projected * target, 1
        return projected * (target / have), 0
    target = np.linalg.norm(original, axis=1, keepdims=True)
    have = np.linalg.norm(projected, axis=1, keepdims=True)
    # `have` is measured on the UNIT-row projection, so its natural scale is 1, not target.
    live = (have > MPOA_DEGENERATE_FRACTION) & (target > 0.0)
    factor = np.where(live, target / np.maximum(have, 1e-30), target)
    degenerate = int(((target > 0.0) & ~live).sum())
    return projected * factor, degenerate


def mpoa_biprojected_weight(weight, left, right, scale=1.0, variant=None):
    """The kernel, on float64 arrays: ``(edited, degenerate_rows)``.

    ``variant=None`` is the plain (bi)projection ``(I - sP_L) W (I - sP_R)``.

    ``variant='row'`` is MPOA as Lai (2025) and Heretic's ``row_normalization=full``
    define it, with one change: Heretic approximates the final rescale by a rank-3 LoRA,
    this writes the exact tensor. For output row ``i``::

        Wh_i   = W_i / ||W_i||_2
        Wh'    = (I - s P_L) Wh (I - s P_R)         # direction removed from UNIT rows
        W'_i   = ||W_i||_2 * Wh'_i / ||Wh'_i||_2

    ``variant='tensor'`` is the same with one scalar, ``||W||_F``, in place of the row
    norms; because every step before the last is linear it equals the plain projection
    rescaled by ``||W||_F / ||(I-sP_L) W (I-sP_R)||_F`` (the existing ``frobenius`` mode).
    """
    w = np.asarray(weight, dtype=np.float64)
    if variant is None:
        return _apply_sides(w, left, right, scale), 0
    if variant == "tensor":
        norm = _fro(w)
        unit = w / norm if norm > 0 else w
    else:
        norms = np.linalg.norm(w, axis=1, keepdims=True)
        unit = w / np.where(norms > 0.0, norms, 1.0)
    return _mpoa_rescale(_apply_sides(unit, left, right, scale), w, variant)


def _ratio(a, b):
    return _fro(a) / (_fro(b) + 1e-30)


def _side_report(w64, edited, left, right):
    """Residual of each projected side in ``edited``, and the delta's energy on each side.

    ``*_residual`` = ``||P W'|| / ||P W||``: 0 means the side is fully removed, 1 means
    untouched. ``*_energy_fraction`` = ``||P delta|| / ||delta||``: how much of the edit
    lands on that side of the tensor.
    """
    delta = edited - w64
    report = {}
    if left is not None:
        report["left_residual"] = _ratio(left @ edited, left @ w64)
        report["left_energy_fraction"] = _ratio(left @ delta, delta)
    if right is not None:
        report["right_residual"] = _ratio(edited @ right.T, w64 @ right.T)
        report["right_energy_fraction"] = _ratio(delta @ right.T, delta)
    return {key: round(float(value), 12) for key, value in report.items()}


def _mpoa_norm_report(w64, edited, variant, tolerance, degenerate):
    before = _fro(w64)
    after = _fro(edited)
    if variant == "tensor":
        deviation = abs(after - before) / (before + 1e-30)
        return {"mode": "mpoa-tensor", "before": round(before, 9), "after": round(after, 9),
                "relative_deviation": round(deviation, 12), "tolerance": tolerance,
                "met": deviation <= tolerance, "rows": None, "degenerate_rows": degenerate}
    rows_before = np.linalg.norm(w64, axis=1)
    rows_after = np.linalg.norm(edited, axis=1)
    # a degenerate row (its whole direction was the removed one) is counted above and left
    # out of the claim: its norm cannot be restored, and the report says how many there are
    live = (rows_before > 0.0) & (rows_after > MPOA_DEGENERATE_FRACTION * rows_before)
    dev = np.abs(rows_after[live] - rows_before[live]) / rows_before[live]
    worst = float(dev.max()) if dev.size else 0.0
    return {"mode": "mpoa-row", "before": round(before, 9), "after": round(after, 9),
            "relative_deviation": round(worst, 12), "tolerance": tolerance,
            "met": worst <= tolerance, "rows": int(rows_before.size),
            "degenerate_rows": degenerate}


def _project_mpoa_biprojected(w, raw, scale, space, modes, info, name):
    """MPOA and/or biprojection for one 2-D tensor: ``(delta, info)``.

    ``raw`` is the fitted block in ``space``'s width. The second basis comes from
    ``modes.biproject``: an array (width = the OTHER side) or ``'readout'``, which spans
    the rows of ``D W`` (output space) / the columns of ``W D^T`` (input space) — the
    other-side directions the fitted block actually reads or writes. A readout basis makes
    the two-sided edit collapse to a one-sided removal of that readout, so its measured
    ``left/right`` residuals are the proof of what was removed, not a safety margin.
    """
    from .errors import EditRefused

    w64 = w.astype(np.float64)
    basis, basis_report = orthonormal_rows(raw, reference=raw)
    if basis.shape[0] == 0:
        raise EditRefused("INPUT_ERROR", f'{name or "tensor"}: the direction block has no '
                                         f'non-zero row; nothing to project')
    info["basis_in"] = {"rank": basis_report["rank"], "dropped": basis_report["dropped"],
                        "orthonormality_error": basis_report["orthonormality_error"]}
    if space == "output":
        left, right = basis, None
        other_width, other_side = w.shape[1], "right"
    else:
        left, right = None, basis
        other_width, other_side = w.shape[0], "left"

    second = modes.biproject
    second_basis = None
    if second is not None:
        if isinstance(second, str):
            readout = basis @ w64 if space == "output" else (w64 @ basis.T).T
            second_basis, second_report = orthonormal_rows(readout)
            if second_basis.shape[0] == 0:
                raise EditRefused(
                    "INPUT_ERROR",
                    f'{name or "tensor"}: the fitted block has a zero readout on this tensor '
                    f'(D W == 0), so there is no second-side direction to derive; the '
                    f'one-sided edit already removes nothing here')
            info["biproject"] = {"source": "readout", "rows": int(second_basis.shape[0]),
                                 "orthonormality_error": second_report["orthonormality_error"]}
        else:
            if isinstance(second, dict):
                if other_width not in second:
                    raise ValueError(f'{name or "tensor"}: no biproject basis for the '
                                     f'{other_side}-side width {other_width}; the mapping '
                                     f'carries widths {sorted(second)}')
                second = second[other_width]
            if second.shape[1] != other_width:
                raise ValueError(f'{name or "tensor"}: the biproject basis is '
                                 f'{second.shape[1]}-wide, the {other_side} side of this '
                                 f'{space}-space edit needs {other_width}')
            second_basis, second_report = orthonormal_rows(second)
            if second_basis.shape[0] == 0:
                raise EditRefused("INPUT_ERROR", f'{name or "tensor"}: the biproject basis '
                                                 f'has no non-zero row')
            info["biproject"] = {"source": "supplied", "rows": int(second_basis.shape[0]),
                                 "orthonormality_error": second_report["orthonormality_error"]}
        if space == "output":
            right = second_basis
        else:
            left = second_basis

    edited64, degenerate = mpoa_biprojected_weight(w64, left, right, scale, modes.mpoa)
    plain64, _ = mpoa_biprojected_weight(w64, left if space == "output" else None,
                                         right if space == "input" else None, scale, None)
    delta64 = edited64 - w64
    plain_delta = plain64 - w64

    if modes.norm_preserve is not None:
        edited64 = _rescale_rows(edited64, w64, modes.norm_preserve, name=name)
        delta64 = edited64 - w64
        info["norm_correction"] = {"mode": modes.norm_preserve, "space": "full",
                                   "rule": 'rescale the (bi)projected tensor to ||W||'}

    delta = delta64.astype(np.float32)
    edited = (w64 + delta).astype(np.float32)
    if modes.mpoa is not None:
        info["norm"] = _mpoa_norm_report(w64, edited.astype(np.float64), modes.mpoa,
                                         modes.norm_tolerance, degenerate)
        info["mpoa"] = {
            "variant": modes.mpoa,
            "degenerate_rows": degenerate,
            "cos_to_plain_projection": round(_cos(delta64, plain_delta), 9),
            "delta_norm_over_plain": round(_ratio(delta64, plain_delta), 9),
            "rule": ('row: W_i <- ||W_i|| * unit(P(W_i/||W_i||))' if modes.mpoa == "row"
                     else 'tensor: W <- ||W||_F * unit_F(P(W/||W||_F))')}
    else:
        info["norm"] = _norm_report(w, edited, modes.norm_preserve, modes.norm_tolerance)
    if (modes.mpoa is not None or modes.norm_preserve is not None) and not info["norm"]["met"]:
        raise EditRefused(
            "NORM_TOLERANCE",
            f'{name or "tensor"}: {info["norm"]["mode"]} norm preservation missed its '
            f'{modes.norm_tolerance:g} tolerance (relative deviation '
            f'{info["norm"]["relative_deviation"]:.3e}); refused rather than shipped')
    info["norm"]["float32_deviation"] = round(
        abs(_fro(edited) - _fro(w)) / (_fro(w) + 1e-30), 12)

    # Leakage: what the shipped (float32) tensor still holds on each projected side, for
    # the edit as asked and for the plain one-sided removal, side by side.
    shipped = _side_report(w64, edited.astype(np.float64), left, right)
    plain_edit = _side_report(w64, plain64, left if space == "output" else None,
                              right if space == "input" else None)
    other_side_energy = None
    if second_basis is not None:
        other_side_energy = (
            {"right_energy_fraction": round(_ratio(plain_delta @ second_basis.T, plain_delta), 12)}
            if space == "output" else
            {"left_energy_fraction": round(_ratio(second_basis @ plain_delta, plain_delta), 12)})
    info["leakage"] = {
        "shipped": shipped,
        "one_sided_plain": plain_edit,
        "one_sided_other_side_energy": other_side_energy,
        "edit_energy_ratio": round(_ratio(delta64, plain_delta), 9),
        "cos_to_one_sided_plain": round(_cos(delta64, plain_delta), 9)}
    info["delta"] = {"norm": round(_fro(delta64), 9),
                     "max_abs": round(float(np.max(np.abs(delta64))) if delta64.size else 0.0, 9),
                     "edited_norm": round(_fro(edited64), 9),
                     "weight_norm": round(_fro(w), 9)}
    return delta, info


def _rescale_rows(edited64, w64, mode, name=None):
    """Restore ``mode``'s norm of ``edited64`` to ``w64``'s by one factor (global or per row)."""
    if mode == "frobenius":
        before = float(np.linalg.norm(w64))
        after = float(np.linalg.norm(edited64))
        if after <= 1e-30:
            from .errors import EditRefused

            raise EditRefused(
                "NORM_TOLERANCE",
                f'{name or "tensor"}: the edited tensor has zero Frobenius norm, so no '
                f'factor can restore {before:.6g}; this is a degenerate weight, not a mode '
                f'failure')
        return edited64 * (before / after)
    rows_before = np.linalg.norm(w64, axis=1, keepdims=True)
    rows_after = np.linalg.norm(edited64, axis=1, keepdims=True)
    ratio = np.where(rows_after > 1e-30, rows_before / np.maximum(rows_after, 1e-30), 1.0)
    return edited64 * ratio


def _rescale_in_complement(edited64, w64, protected, space, mode, name=None):
    """Restore the norm by rescaling only the protected complement, keeping ``Q W`` exact.

    ``protected`` is (p, width). For ``space='output'`` the protected subspace lives on the
    rows (``Q W``), so the complement is subtracted on the left; for ``'input'`` it lives on
    the columns (``W Q^T``) and is subtracted on the right. Either way the piece being scaled
    is the one the constraint left free, so the readout of the protected rows/columns is
    bit-for-bit what it was before this step.
    """
    if space == "output":
        def pull(matrix):
            return protected @ matrix

        def push(coords):
            return protected.T @ coords
    else:
        def pull(matrix):
            return matrix @ protected.T

        def push(coords):
            return coords @ protected

    inside = push(pull(edited64))              # the protected part of the edited tensor
    outside = edited64 - inside                # P_perp(edited)
    if mode == "frobenius":
        target = float(np.linalg.norm(w64 - push(pull(w64))))
        have = float(np.linalg.norm(outside))
        if have <= 1e-30:
            from .errors import EditRefused

            raise EditRefused(
                "NORM_TOLERANCE",
                f'{name or "tensor"}: the complement of the edited tensor has zero norm, so '
                f'the norm claim cannot be met without touching the protected subspace; '
                f'the two constraints cannot both hold on this tensor')
        return inside + outside * (target / have)
    # Per row: the complement restricted to each row, scaled to that row's complement norm.
    w_outside = w64 - push(pull(w64))
    if space == "output":
        target_rows = np.linalg.norm(w_outside, axis=1, keepdims=True)
        have_rows = np.linalg.norm(outside, axis=1, keepdims=True)
        ratio = np.where(have_rows > 1e-30, target_rows / np.maximum(have_rows, 1e-30), 1.0)
        return inside + outside * ratio
    target_rows = np.linalg.norm(w_outside, axis=0, keepdims=True)
    have_rows = np.linalg.norm(outside, axis=0, keepdims=True)
    ratio = np.where(have_rows > 1e-30, target_rows / np.maximum(have_rows, 1e-30), 1.0)
    return inside + outside * ratio


def load_protect_basis(path, key=None):
    """Read a protected subspace from ``.npy`` or ``.pt``; returns a (p, width) array.

    ``.npy`` is read with numpy alone. ``.pt`` needs torch, which is imported inside the
    function so the help/catalog/plan paths keep working on a machine without it. A ``.pt``
    payload may be a bare tensor, a dict under ``key``, or a dict holding exactly one tensor
    — the three shapes these files are actually written in. Ambiguity is refused rather
    than guessed: picking a tensor out of a multi-entry dict would silently protect a
    different subspace than the caller meant.
    """
    from pathlib import Path

    path = Path(path)
    if not path.is_file():
        raise ValueError(f'{path} does not exist')
    if path.suffix.lower() == '.npz':
        with np.load(str(path), allow_pickle=False) as archive:
            if key is not None:
                return np.asarray(archive[key], dtype=np.float64)
            if len(archive.files) != 1:
                raise ValueError(f'{path} holds {len(archive.files)} arrays {archive.files[:12]} '
                                 f'and no key names one')
            return np.asarray(archive[archive.files[0]], dtype=np.float64)
    if path.suffix.lower() == '.npy':
        basis = np.load(str(path), allow_pickle=False)
    else:
        import torch

        from .safeio import load_axis

        payload = load_axis(path)
        if torch.is_tensor(payload):
            basis = payload
        elif isinstance(payload, dict):
            if key is not None:
                if key not in payload:
                    raise ValueError(f'{path} has no key {key!r}; keys: {sorted(payload)[:12]}')
                basis = payload[key]
            else:
                tensors = {name: value for name, value in payload.items()
                           if torch.is_tensor(value)}
                if len(tensors) != 1:
                    raise ValueError(f'{path} holds {len(tensors)} tensors and no --protect-key '
                                     f'names one; keys: {sorted(payload)[:12]}. Guessing a '
                                     f'subspace is how a capability-protection run protects the '
                                     f'wrong directions')
                basis = next(iter(tensors.values()))
        else:
            raise ValueError(f'{path} is a {type(payload).__name__}, not a tensor or a dict of '
                             f'tensors')
        basis = basis.detach().float().cpu().numpy()
    basis = np.asarray(basis, dtype=np.float64)
    if basis.ndim == 1:
        basis = basis.reshape(1, -1)
    if basis.ndim != 2:
        raise ValueError(f'{path}: a protected basis must be (p, width), got shape '
                         f'{list(basis.shape)}')
    if not np.isfinite(basis).all():
        raise ValueError(f'{path}: protected basis contains NaN/Inf')
    return basis


def load_width_mapping(path):
    """``.npz`` of bases whose array names are the widths they apply to: ``{width: basis}``."""
    from pathlib import Path

    mapping = {}
    with np.load(str(Path(path)), allow_pickle=False) as archive:
        for name in archive.files:
            try:
                width = int(name)
            except ValueError:
                raise ValueError(f'{path}: array name {name!r} is not a width; name each array '
                                 f'by the other-side width it applies to, or pass '
                                 f'--biproject-key') from None
            mapping[width] = np.asarray(archive[name], dtype=np.float64)
    return mapping


def modes_from_args(args):
    """Build :class:`ProjectionModes` from CLI attributes; None when every option is off.

    Returns None — not an all-default ``ProjectionModes`` — when no flag was passed, so the
    caller can keep the literal pre-existing code path and its byte-identical output. The
    check script asserts that a flags-off run has no ``projection_modes`` key at all.
    """
    norm = getattr(args, 'norm_preserve', None)
    quantile = getattr(args, 'winsor_quantile', None)
    basis_path = getattr(args, 'protect_basis', None)
    mpoa = getattr(args, 'mpoa', None)
    bi_path = getattr(args, 'biproject_basis', None)
    bi_derive = getattr(args, 'biproject_derive', None)
    if (norm is None and quantile is None and basis_path is None and mpoa is None
            and bi_path is None and not bi_derive):
        return None
    if bi_path is not None and bi_derive:
        from .errors import EditRefused

        raise EditRefused("INPUT_ERROR", '--biproject-basis and --biproject-derive both name '
                                         'the second basis; pass one')
    basis = None
    if basis_path is not None:
        basis = load_protect_basis(basis_path, getattr(args, 'protect_key', None))
    biproject = None
    if bi_path is not None:
        from pathlib import Path

        bi_key = getattr(args, 'biproject_key', None)
        if Path(bi_path).suffix.lower() == '.npz' and bi_key is None:
            biproject = load_width_mapping(bi_path)
        else:
            biproject = load_protect_basis(bi_path, bi_key)
    elif bi_derive:
        biproject = bi_derive
    if norm == 'row' and basis is not None:
        from .errors import EditRefused

        # Refused at the flag level as well as per tensor, because it is a property of the
        # REQUEST: a protected subspace mixes weight rows, so no per-row factor can hold
        # the tolerance. Failing here names the two flags instead of blaming the first
        # tensor in the footprint.
        raise EditRefused(
            "NORM_TOLERANCE",
            '--norm-preserve row cannot be combined with --protect-basis: a protected '
            'subspace mixes the weight\'s rows (or columns, in input space), so a per-row '
            'rescale cannot keep the protected readout fixed and the norm tolerance becomes '
            'unsatisfiable. Use --norm-preserve frobenius, which restores the norm inside '
            'the protected complement, or drop --protect-basis')
    return ProjectionModes(norm_preserve=norm,
                           norm_tolerance=getattr(args, 'norm_tolerance',
                                                  DEFAULT_NORM_TOLERANCE),
                           protect=basis, winsor_quantile=quantile, mpoa=mpoa,
                           biproject=biproject)


# ---------- the round-trip check ----------

def quantization_roundtrip(weight, edited, codec):
    """Encode ``edited`` with ``codec``, decode, and report what the grid kept.

    ``weight`` is the pristine tensor, ``edited`` is ``weight + intended delta`` in float,
    and ``codec`` is a name in ``quants.CODECS`` — the type the artifact actually stores.
    The report answers two questions separately: how far the stored bytes are from the
    float value that was encoded (``max_abs_error``), and whether the stored DELTA still
    points where the edit was aiming (``cos``, ``cos_change``). A high ``max_abs_error``
    with a healthy ``cos`` is a fine edit in a coarse grid; a low error with a poor ``cos``
    is an edit the grid swallowed.
    """
    from .quants import CODECS

    key = str(codec).upper()
    if key not in CODECS:
        raise ValueError(f'{codec!r} has no codec in this build (have '
                         f'{", ".join(sorted(CODECS))})')
    _block_bytes, elements, quantize, dequantize = CODECS[key]
    base = np.asarray(weight, dtype=np.float64).reshape(-1)
    target = np.asarray(edited, dtype=np.float64).reshape(-1)
    if base.size != target.size:
        raise ValueError(f'weight has {base.size} values, edited has {target.size}: '
                         f'a round-trip compares the same tensor before and after')
    flat = np.ascontiguousarray(target, dtype=np.float32)
    padded = flat.size + (-flat.size) % elements
    if padded != flat.size:
        flat = np.concatenate([flat, np.zeros(padded - flat.size, dtype=np.float32)])
    stored = np.asarray(dequantize(np.asarray(quantize(flat), dtype=np.uint8), flat.size),
                        dtype=np.float64)
    stored = stored[:base.size]
    intended = target - base
    realized = stored - base
    error = stored - target
    cos = _cos(realized, intended)
    intended_norm = float(np.linalg.norm(intended))
    realized_norm = float(np.linalg.norm(realized))
    return {
        "codec": key,
        "elements": int(base.size),
        "blocks": int(-(-padded // elements)),
        "max_abs_error": round(float(np.max(np.abs(error))) if error.size else 0.0, 9),
        "rms_error": round(float(np.sqrt(np.mean(error ** 2))) if error.size else 0.0, 9),
        "max_delta": round(float(np.max(np.abs(realized))) if realized.size else 0.0, 9),
        "cos": round(cos, 6),
        "cos_change": round(1.0 - cos, 9),
        "norm_ratio": round(realized_norm / (intended_norm + 1e-30), 6),
        "snr": round(intended_norm / (float(np.linalg.norm(error)) + 1e-30), 6),
        "weight_rms": round(float(np.sqrt(np.mean(base ** 2))) if base.size else 0.0, 9),
        "max_abs_error_over_weight_rms": round(
            float(np.max(np.abs(error))) / (float(np.sqrt(np.mean(base ** 2))) + 1e-30), 9),
    }


def roundtrip_by_codec(weight, axes, scale=1.0, space="output", modes=None,
                       codecs=("Q8_0", "Q6_K", "Q4_K"), name=None):
    """Quantize/dequantize the edited tensor per codec; cos of the stored vs the float edit.

    The float edit is ``project_with_modes(...)``'s own delta added to ``weight`` in
    float32, i.e. the tensor BEFORE any codec touches it. For each codec the edited float
    tensor is encoded and decoded, and ``cos`` compares the realised delta (stored minus
    original) with the intended one. The plain one-sided removal is run through the same
    codec so the mode's number has a reference next to it.
    """
    w = np.asarray(weight, dtype=np.float32)
    delta, info = project_with_modes(w, axes, scale, space, modes, name=name)
    plain, _ = project_with_modes(w, axes, scale, space, None, name=name)
    rows = []
    for codec in codecs:
        mode_trip = quantization_roundtrip(w, w.astype(np.float64) + delta, codec)
        plain_trip = quantization_roundtrip(w, w.astype(np.float64) + plain, codec)
        rows.append({"codec": mode_trip["codec"], "cos": mode_trip["cos"],
                     "plain_cos": plain_trip["cos"],
                     "norm_ratio": mode_trip["norm_ratio"],
                     "max_abs_error": mode_trip["max_abs_error"],
                     "snr": mode_trip["snr"], "plain_snr": plain_trip["snr"]})
    return {"codecs": rows, "modes": info.get("modes")}


def roundtrip_report(source, edited, edits, modes=None, scale=1.0, axis_space="output",
                     names=None):
    """Per-tensor round-trip proof on two artifact files; one JSON.

    ``source`` is the pristine GGUF, ``edited`` the shipped one, ``edits`` the same
    ``{name: (axis, space)}`` map the writer took. For each tensor the intended delta is
    recomputed with the caller's modes from the SOURCE weights, and three numbers are
    reported separately because they answer three different questions:

    * ``cos`` / ``max_abs_error`` — re-encode the intended FLOAT tensor with the codec the
      shipped file stores and decode it. This is the codec's own loss: how far the grid
      lands from the float edit, and whether the stored delta still points where the edit
      aimed. A coarse grid shows a large ``max_abs_error`` with a healthy ``cos``.
    * ``writer_max_deviation`` — the shipped bytes against that SAME re-encode. It is 0
      when the writer did exactly what this checker recomputes, and it is the only field
      that indicts the writer rather than the codec. Comparing the shipped bytes to the
      float values instead would report Q6_K's block error (7.6e-2 measured on the loop
      fixture) as a writer failure and force a floor that no coarse codec can meet.
    """
    from gguf import GGUFReader

    from .ggufio import decode_values

    modes = ProjectionModes() if modes is None else modes
    readers = {}

    def reader_for(path):
        key = str(path)
        if key not in readers:
            readers[key] = GGUFReader(key)
        return readers[key]

    def load(path, name):
        reader = reader_for(path)
        tensor = next((item for item in reader.tensors if item.name == name), None)
        if tensor is None:
            raise ValueError(f'no tensor {name!r} in {path}')
        raw = np.memmap(str(path), dtype=np.uint8, mode='r', offset=int(tensor.data_offset),
                        shape=(int(tensor.n_bytes),))
        shape = tuple(int(x) for x in np.asarray(tensor.shape).ravel())[::-1]
        values = decode_values(np.array(raw), tensor.tensor_type.name)
        return values.astype(np.float32).reshape(shape), tensor.tensor_type.name

    def recode(values, codec):
        """Encode+decode a float tensor with ``codec`` exactly as the writer would."""
        from .quants import CODECS

        _block_bytes, elements, quantize, dequantize = CODECS[codec]
        flat = np.ascontiguousarray(np.asarray(values, np.float64).reshape(-1), dtype=np.float32)
        padded = flat.size + (-flat.size) % elements
        if padded != flat.size:
            flat = np.concatenate([flat, np.zeros(padded - flat.size, dtype=np.float32)])
        stored = np.asarray(dequantize(np.asarray(quantize(flat), dtype=np.uint8), flat.size),
                            dtype=np.float64)[:values.size]
        return stored.reshape(np.shape(values))

    rows = []
    for name in (names or list(edits)):
        if name not in edits:
            continue
        base, source_codec = load(source, name)
        shipped, shipped_codec = load(edited, name)
        if base.shape != shipped.shape:
            rows.append({"name": name, "error": f'shape changed {base.shape} -> {shipped.shape}'})
            continue
        entry = edits[name]
        axis, space = entry if isinstance(entry, tuple) else (entry, axis_space)
        delta, info = project_with_modes(base, axis, scale, space, modes, name=name)
        intended_edited = base.astype(np.float64) + np.asarray(delta, np.float64)
        trip = quantization_roundtrip(base, intended_edited, shipped_codec)
        predicted = recode(intended_edited, shipped_codec)
        deviation = float(np.max(np.abs(shipped.astype(np.float64) - predicted)))
        rows.append({"name": name,
                     "source_codec": source_codec,
                     "shipped_codec": shipped_codec,
                     **trip,
                     "writer_max_deviation": round(deviation, 9),
                     "modes": info})
    max_errors = [row['max_abs_error'] for row in rows if 'max_abs_error' in row]
    changes = [row['cos_change'] for row in rows if 'cos_change' in row]
    deviations = [row['writer_max_deviation'] for row in rows if 'writer_max_deviation' in row]
    return {
        "source": str(source), "edited": str(edited), "tensors": rows,
        "checked": len(rows),
        "max_abs_error": max(max_errors) if max_errors else None,
        "max_cos_change": max(changes) if changes else None,
        "min_cos": (min(row['cos'] for row in rows if 'cos' in row) if rows else None),
        "writer_max_deviation": max(deviations) if deviations else None,
        "note": ('max_abs_error/max_cos_change are the CODEC\'s loss (intended float vs the '
                 'stored grid); writer_max_deviation compares the shipped bytes to that same '
                 're-encode and is 0 when the writer landed exactly this edit'),
    }
