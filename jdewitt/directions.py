# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direction extraction over capture records: `fit --method`, `fit select`, one axis file.

The published fit is a single rank-1 mean difference (``spanfit.per_layer_axes``) and a
rank-k whitened contrast SVD behind `--fit whitened`; the competitor surface
(OBLITERATUS) ships mean difference, SVD, PCA and whitened extraction as four named
methods with provenance. This module makes those four methods one documented interface
over the SAME record format spanfit already reads, and adds the selection step that was
missing: rank candidate directions by their MEASURED effect on a held split of the
capture and write the chosen subset.

What a method means here, exactly (all per layer L, bad = refusal rows, good = harmless):

``mean``
    ``d = unit(mean(B_L) - mean(G_L))``. One direction. The published axis; this fit is
    bit-comparable to ``spanfit.per_layer_axes`` (a test asserts it).

``svd``
    ``X = B_L - mean(G_L)`` if ``B_L`` is the refusal block; the top-k right singular
    vectors of ``X`` (shape ``[n_bad, W]``). Maximises the variance of the contrast rows,
    each row sign-aligned to ``mean(X)`` so removal reduces the refusal side.

``pca``
    ``X = B_L - mean(B_L)``; the top-k right singular vectors of the refusal cloud,
    sign-aligned to ``mean(B_L)``. No harmless rows enter the fit; it is the principal
    subspace of what the refusal activations *are*.

``whitened``
    ``C = (1-s) cov(G_L) + s * trace(C)/W * I`` (s = ``--shrinkage``), ``C^{-1/2}`` from
    the thin SVD of the good rows (no ``[W, W]`` matrix, see ``spanfit._whitener``), the
    top-k right singular vectors of ``X C^{-1/2}`` mapped back through ``C^{-1/2}`` and
    orthonormalised in the ORIGINAL space by modified Gram-Schmidt. A harmless direction
    the good side also varies along is discounted instead of outranking the refusal one.
    Every layer reports the realised eigenvalues, the epsilon floor actually applied and
    the condition number of the shrunk covariance; a condition number above
    ``--max-condition`` refuses instead of whitening a metric that cannot be inverted.

Degenerate inputs refuse with ``DirectionRejected`` and the layer's measured norm against
the floor ``1e-3 x`` the sides' pooled per-coordinate spread (``spanfit``'s own guard):
unit-normalising a contrast fitted from noise produces a unit vector that is
structurally indistinguishable from a real axis, and gets written.

``fit select``
    Split the capture into a fit part and a held part (deterministic sha256 assignment,
    with a balanced fallback so each label lands on both sides), then per candidate
    direction ``u`` measure on the HELD rows only:

      ``projection_share``  ``((mean_bad - mean_good) . u)^2 / ||mean_bad - mean_good||^2``
                            -- the fraction of the measured label separation this
                            direction carries;
      ``kl_proxy``          Gaussian KL ``KL(N(mb, sb) || N(mg, sg))`` between the two
                            labels' scalar projections on ``u`` -- a distributional
                            stand-in for the KL a served model would show;
      ``energy_share``      ``sum(z_b^2) / sum(||x_b||^2)`` -- the harmful activation
                            energy the removal deletes;
      ``score``             ``kl_proxy * projection_share``, the ranking key.

    Directions are taken greedily per layer by descending score until the cumulative
    ``projection_share`` reaches ``--target-share`` or ``--max-per-layer`` binds, and the
    chosen subset is written as an axis file whose unselected rows are zero (the
    repository's "do not edit this layer" convention, honoured by ``build_merged``).

The axis file is ``{'axes': [L,k,W], 'method', 'ranks', 'singular_values', 'provenance'
[, 'directions_by_kind'][, 'selection']}``. ``axes`` is the all-rows fit in the shape
``spanfit build --axes`` / ``edit --axes`` already consume, so a fitted direction file
and a selected direction file both go through the published merge path unchanged.

What this does NOT claim, in the repository's own terms (METHODOLOGY R2/R6): a selector
ranks, the gates decide. ``fit select`` measures a proxy on held capture rows -- no
model is served, no token is generated, no served-model KL is computed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .clock import now_iso
from .errors import DirectionRejected
from .nextsteps import module_line
from .spanfit import (_LazyModule, _contrast_spread, _refuse_degenerate_contrast,
                      _row_tensor, _whitener)

if TYPE_CHECKING:  # annotation-only imports; the runtime objects below are lazy
    import numpy as np
    import torch
else:
    np = _LazyModule("numpy")
    torch = _LazyModule("torch")

SCHEMA = "jdewitt-directions-v1"
METHODS = ("mean", "svd", "pca", "whitened")
KINDS = ("attn", "mlp")
#: Relative eigenvalue floor passed to ``spanfit._whitener`` for the whitened fit. The
#: same value the published whitened fit uses, so the two agree when the shrinkage and
#: rows agree; exposed as ``--epsilon`` and named in every axis file's provenance.
DEFAULT_EPSILON = 1e-6
#: Above this condition number the shrunk harmless covariance is not a metric anyone
#: should invert. 1e12 is far above a real capture (measured 1e1-1e3 on the repo's
#: records) and far below float64's breakdown, so it only fires on a genuinely
#: degenerate good side.
DEFAULT_MAX_CONDITION = 1e12
#: ``fit select`` defaults: rank directions until the measured separation is 90% covered.
DEFAULT_TARGET_SHARE = 0.9
DEFAULT_HELD_FRACTION = 0.3

METHOD_DEFINITIONS = {
    "mean": ("d_L = unit(mean(bad)[L] - mean(good)[L]); one direction per layer, the "
             "published rank-1 axis. Its one singular value is the contrast norm."),
    "svd": ("top-k right singular vectors of X = bad[L] - mean(good[L]) ([n_bad, W]); "
            "each row sign-aligned to mean(X) so removal reduces the refusal side."),
    "pca": ("top-k right singular vectors of the mean-centred refusal cloud "
            "bad[L] - mean(bad[L]), sign-aligned to mean(bad[L]); no harmless rows enter "
            "the fit."),
    "whitened": ("top-k right singular vectors of X C^{-1/2}, C = (1-s)cov(good) + "
                 "s*trace(C)/W*I; mapped back through C^{-1/2} and orthonormalised in the "
                 "original space. Discounts harmless variance the good side also uses."),
}

_METHOD_ALIASES = {"mean": "mean", "mean-difference": "mean", "difference": "mean",
                   "svd": "svd", "pca": "pca", "whitened": "whitened",
                   "whitened-svd": "whitened"}
_KIND_ALIASES = {"attn": "attn", "attention": "attn", "attn_output": "attn",
                 "attn_out": "attn", "o_proj": "attn",
                 "mlp": "mlp", "ffn": "mlp", "ffn_down": "mlp", "down_proj": "mlp",
                 "w2": "mlp"}


def resolve_method(method: str) -> str:
    """Canonical method name, or a refusal naming every accepted spelling."""
    name = _METHOD_ALIASES.get(str(method).strip().lower())
    if name is None:
        raise ValueError(f"--method {method!r} is not a direction method; accepted: "
                         f"{', '.join(METHODS)} (aliases: "
                         f"{', '.join(sorted(set(_METHOD_ALIASES) - set(METHODS)))}). "
                         f"`mean` is the published rank-1 axis; `svd`/`pca`/`whitened` "
                         f"are the rank-k extractions and need --rank.")
    return name


def resolve_kinds(kinds) -> list[str]:
    """Normalise ``--kinds attn,mlp`` (or gguf-style names) to canonical kinds."""
    if kinds is None:
        return []
    if isinstance(kinds, str):
        kinds = [part.strip() for part in kinds.split(",") if part.strip()]
    resolved = []
    for kind in kinds:
        canonical = _KIND_ALIASES.get(str(kind).strip().lower())
        if canonical is None:
            raise ValueError(f"--kinds {kind!r} is not a residual-write kind; accepted: "
                             f"{', '.join(KINDS)} (gguf names attn_output/ffn_down and the "
                             f"HF names o_proj/down_proj are aliases)")
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


def _label(meta) -> str | None:
    if isinstance(meta, str):
        return meta
    if isinstance(meta, dict):
        return meta.get("label")
    return None


def module_kind(meta) -> str | None:
    """Per-row module kind, when the capture recorded one (``module_kind`` or ``kind``).

    A spanfit/capture row labels its suite kind (``refusal``/``harmless``), which is not
    a residual-write kind; it maps to None, so a normal capture fits ONE shared set of
    directions and the per-kind path only engages when the rows really carry attn/mlp
    provenance. Guessing a split from anything else would invent a distinction the data
    does not have.
    """
    if not isinstance(meta, dict):
        return None
    for field in ("module_kind", "module", "kind"):
        value = meta.get(field)
        if isinstance(value, str):
            canonical = _KIND_ALIASES.get(value.strip().lower())
            if canonical is not None:
                return canonical
    return None


def _prompt_id(meta):
    if isinstance(meta, dict):
        return meta.get("prompt_id") if meta.get("prompt_id") is not None else meta.get("id")
    return None


def group_rows(records: list[tuple], label: str, kind: str | None = None):
    """Stack rows for one label (and optionally one module kind) as ``[n, L, W]`` float64."""
    arrs = []
    for meta, rec in records:
        if _label(meta) != label:
            continue
        if kind is not None and module_kind(meta) != kind:
            continue
        arrs.append(_row_tensor(rec))
    if not arrs:
        scope = f" and module kind {kind!r}" if kind is not None else ""
        raise DirectionRejected(
            f"no records with label={label!r}{scope} in {len(records)} record(s): the fit "
            f"needs at least one row on each side, and a missing side is a capture defect, "
            f"not a zero direction. Check the capture's labels before fitting.")
    return torch.stack(arrs)


def records_digest(records: list[tuple]) -> str:
    """sha256 over every record's label, module kind and float64 row bytes, in file order.

    Two captures of the same rows hash the same; a re-capture with different rows or a
    different label assignment does not. That is what the axis file records so a later
    reader can tell which rows a direction was fitted from.
    """
    digest = hashlib.sha256()
    for meta, rec in records:
        digest.update(str(_label(meta)).encode())
        digest.update(str(module_kind(meta)).encode())
        digest.update(str(_prompt_id(meta)).encode())
        digest.update(_row_tensor(rec).numpy().tobytes())
    return digest.hexdigest()


def _effective_rank(rank, limit: int, method: str) -> int:
    requested = int(rank)
    if requested < 1:
        raise ValueError(
            f"--rank {requested} asks for {requested} direction(s) per layer; the accepted "
            f"range is [1, {limit}] for --method {method}. Pass --rank 1 for one direction "
            f"per layer, or a k in that range (the upper end is the contrast's own rank).")
    return min(requested, int(limit))


def _sign_align(basis, reference):
    """Flip rows whose dot with ``reference`` is negative, so removal hits the refusal side."""
    basis = basis.clone()
    for index in range(basis.shape[0]):
        if float(basis[index] @ reference) < 0:
            basis[index] = -basis[index]
    return basis


def _gram_schmidt(basis, mean, layer: int):
    """Modified Gram-Schmidt in the original space, then unit rows sign-aligned to ``mean``."""
    ortho = []
    for index in range(basis.shape[0]):
        row = basis[index].clone()
        for prev in ortho:
            row = row - float(row @ prev) * prev
        norm = float(row.norm())
        if norm < 1e-8:
            raise ValueError(f"layer {layer}: the fitted basis is rank-deficient in the "
                             f"original space (a whitened direction collapsed onto an earlier "
                             f"one); the whitening is too aggressive for these rows")
        row = row / norm
        if float(row @ mean) < 0:
            row = -row
        ortho.append(row)
    return torch.stack(ortho)


def _eigen_gains(centred, shrinkage, flat, floor, *, floor_rel=DEFAULT_EPSILON,
                 gain_cap=None):
    """Realised per-eigendirection gain of ``C^{-1/2}`` and the standard-basis gain spread.

    ``C^{-1/2}`` acts as ``inv_i`` on the i-th right singular direction of the good rows
    and as ``inv_flat`` on its complement, so the gains need no ``[W, W]`` operator: the
    standard-basis row norm of ``A = inv_flat I + V^T diag(inv - inv_flat) V`` is
    ``sqrt(inv_flat^2 + sum_j V[j, i]^2 (inv_j - inv_flat)^2)``, which is exactly the
    quantity ``spanfit``'s diagnostic probes with ``apply(eye)``.

    ``floor`` and ``flat`` are the values ``spanfit._whitener`` applied; the floor is
    recomputed from this covariance's own spectrum and the call refuses if the two disagree,
    so a reported ``epsilon_abs``/``kappa`` can never describe a different operator than the
    one that produced the directions.
    """
    if gain_cap is None:
        from .spanfit import _WHITEN_GAIN_CAP
        gain_cap = _WHITEN_GAIN_CAP
    n, width = centred.shape
    denom = max(1, int(n) - 1)
    _u, singular, vh = torch.linalg.svd(centred, full_matrices=False)
    mu = (singular.double() ** 2) / denom
    evals = (1.0 - shrinkage) * mu + flat
    inv = (evals + floor).rsqrt()
    inv_flat = 1.0 / math.sqrt(flat + floor)
    row_norm_sq = (inv_flat ** 2 + ((vh.double() ** 2).T * (inv - inv_flat) ** 2).sum(dim=1))
    gains = row_norm_sq.sqrt()
    lam_max = float(evals.max())
    # The reported floor must be the one ``_whitener`` actually applied: recompute it from
    # these eigenvalues and refuse if the two disagree, so the table cannot drift from the
    # operator it claims to describe.
    mean_variance = float((centred ** 2).sum()) / denom / width
    applied = max(lam_max * float(floor_rel), mean_variance / (float(gain_cap) ** 2), 1e-30)
    if abs(applied - float(floor)) > 1e-9 * max(1.0, float(floor)):
        raise ValueError(f"the whitener's floor {floor:.9g} differs from the floor recomputed "
                         f"from the same covariance {applied:.9g}; the report would describe a "
                         f"different operator than the one applied")
    kappa = (lam_max + float(floor)) / (float(flat) + float(floor))
    return {"kappa": kappa, "lambda_max": lam_max, "lambda_min": float(flat),
            "epsilon_abs": float(floor), "eigengain_min": float(inv.min()),
            "eigengain_max": float(max(inv.max(), inv_flat)),
            "gain_min": float(gains.min()), "gain_max": float(gains.max()),
            "gain_spread": float(gains.max() / gains.min().clamp_min(1e-30))}


def _fit_block(bad, good, *, method: str, rank, shrinkage: float, epsilon: float,
               max_condition: float) -> dict:
    """One direction block ``[L, k, W]`` (float32) plus its per-layer spectra and reports."""
    layers, width = int(bad.shape[1]), int(bad.shape[2])
    n_bad = int(bad.shape[0])
    limits = {"mean": 1, "svd": min(n_bad, width), "pca": min(max(n_bad - 1, 1), width),
              "whitened": min(n_bad, width)}
    limit = limits[method]
    k = _effective_rank(rank, limit, method)
    shrink = float(shrinkage)
    if method == "whitened" and not 0.0 <= shrink <= 1.0:
        raise ValueError(f"--shrinkage {shrinkage} is outside [0, 1]; 0 inverts the raw "
                         f"good-side covariance and 1 degenerates to the unwhitened SVD")
    pooled = torch.cat([bad, good])
    out = torch.zeros(layers, k, width, dtype=torch.float64)
    spectra, whitening = [], []
    for layer in range(layers):
        block_bad, block_good = bad[:, layer, :], good[:, layer, :]
        separation = block_bad.mean(0) - block_good.mean(0)
        spread = _contrast_spread(pooled[:, layer, :])
        _refuse_degenerate_contrast(layer, separation, spread, where=method)
        if method == "mean":
            singular = float(separation.norm())
            basis = (separation / max(singular, 1e-12)).reshape(1, width)
            spectrum = [singular]
        elif method == "whitened":
            centred_good = block_good.double()
            try:
                apply, spec = _whitener(centred_good, shrink, epsilon)
            except ValueError as error:
                raise ValueError(f"layer {layer}: {error}") from error
            gains = _eigen_gains(centred_good - centred_good.mean(0, keepdim=True), shrink,
                                 spec["flat_eigenvalue"], spec["floor"], floor_rel=epsilon)
            if not math.isfinite(gains["kappa"]) or gains["kappa"] > max_condition:
                raise DirectionRejected(
                    f"layer {layer}: the shrunk harmless covariance has condition number "
                    f"{gains['kappa']:.3g}, above --max-condition {max_condition:g}. "
                    f"Whitening by a metric this ill-conditioned amplifies harmless noise "
                    f"into the chosen directions (epsilon floor {gains['epsilon_abs']:.3g}, "
                    f"flat eigenvalue {spec['flat_eigenvalue']:.3g}). Raise --shrinkage "
                    f"(1 is the unwhitened SVD), capture more harmless rows, or take "
                    f"--method svd; nothing was fitted.")
            contrast = (block_bad - block_good.mean(0)) .double()
            whitened = apply(contrast)
            if not torch.isfinite(whitened).all():
                raise ValueError(f"layer {layer}: the whitened contrast is not finite; the "
                                 f"good-side covariance cannot be inverted at this "
                                 f"shrinkage (raise --shrinkage or capture more good rows)")
            _u, singular, vh = torch.linalg.svd(whitened, full_matrices=False)
            basis = apply(vh[:k].double())
            if not torch.isfinite(basis).all():
                raise ValueError(f"layer {layer}: the whitened basis is not finite at this "
                                 f"shrinkage")
            basis = _gram_schmidt(basis.float(), contrast.mean(0).float(), layer)
            spectrum = [float(value) for value in singular[:k]]
            whitening.append({"layer": layer, "epsilon_rel": float(epsilon),
                              "shrinkage": shrink, "flat_eigenvalue":
                                  float(spec["flat_eigenvalue"]), **gains})
        elif method in ("svd", "pca"):
            centre = block_good.mean(0) if method == "svd" else block_bad.mean(0)
            matrix = block_bad - centre
            _u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
            basis = _sign_align(vh[:k], matrix.mean(0))
            spectrum = [float(value) for value in singular[:k]]
        else:  # pragma: no cover - resolve_method refuses anything else first
            raise ValueError(f"unknown method {method!r}")
        norms = basis.norm(dim=1, keepdim=True)
        if float(norms.min()) < 1e-8:
            raise ValueError(f"layer {layer} has a degenerate {method} subspace")
        out[layer] = basis / norms
        spectra.append(spectrum)
    return {"directions": out.contiguous().float(), "ranks": [k] * layers,
            "spectra": spectra, "whitening": whitening, "rank_requested": int(rank),
            "rank_effective": k, "rank_limit": limit}


def fit_directions(records: list[tuple], *, method: str = "mean", rank: int = 1,
                   label_bad: str = "bad", label_good: str = "good",
                   shrinkage: float = 0.1, epsilon: float | None = None,
                   max_condition: float = DEFAULT_MAX_CONDITION,
                   kinds=None) -> dict:
    """Fit one or four named direction methods over a capture; returns the axis payload.

    ``kinds`` records the residual-write kinds the caller will apply the axis to. When the
    records carry a per-row module kind in that set, a separate fit block is produced for
    each kind (``directions_by_kind``); otherwise one shared block is fitted and the
    provenance says ``kind_source: "shared"``, because inventing a per-kind split from a
    capture that has no kind provenance would be a different fit wearing the same name.
    """
    method = resolve_method(method)
    wanted = resolve_kinds(kinds)
    if not records:
        raise DirectionRejected("the capture holds zero records; a direction needs rows")
    bad = group_rows(records, label_bad)
    good = group_rows(records, label_good)
    if tuple(bad.shape[1:]) != tuple(good.shape[1:]):
        raise DirectionRejected(
            f"label {label_bad!r} is [L,W] {tuple(bad.shape[1:])}, label {label_good!r} is "
            f"{tuple(good.shape[1:])}; the two labels were not captured over the same "
            f"layers and width, so no per-layer direction can pair them")
    eps = DEFAULT_EPSILON if epsilon is None else float(epsilon)
    if not eps > 0.0:
        raise ValueError(f"--epsilon {epsilon} must be > 0: it is the relative eigenvalue "
                         f"floor C^{-1/2} applies to a direction the good rows never use")
    block = _fit_block(bad, good, method=method, rank=rank, shrinkage=shrinkage,
                       epsilon=eps, max_condition=float(max_condition))
    layers, width = int(bad.shape[1]), int(bad.shape[2])
    per_kind, kind_source = None, "shared"
    if wanted:
        tagged = {kind for kind in wanted
                  if any(module_kind(meta) == kind for meta, _ in records)}
        if tagged:
            per_kind = {}
            for kind in sorted(tagged):
                kind_bad = group_rows(records, label_bad, kind)
                kind_good = group_rows(records, label_good, kind)
                per_kind[kind] = _fit_block(kind_bad, kind_good, method=method, rank=rank,
                                            shrinkage=shrinkage, epsilon=eps,
                                            max_condition=float(max_condition))
            kind_source = "records"
    provenance = {
        "schema": SCHEMA,
        "method": method,
        "definition": METHOD_DEFINITIONS[method],
        "labels": {"bad": label_bad, "good": label_good},
        "rows": {"bad": int(bad.shape[0]), "good": int(good.shape[0]),
                 "layers": layers, "width": width, "total": len(records)},
        "rank": {"requested": int(rank), "effective": block["rank_effective"],
                 "limit": block["rank_limit"],
                 "clamped": int(rank) > block["rank_effective"]},
        "kinds": wanted,
        "kind_source": kind_source,
        "shrinkage": float(shrinkage) if method == "whitened" else None,
        "epsilon": ({"relative": eps,
                     "definition": "relative eigenvalue floor added before the inverse "
                                   "square root; a dead good-side direction is capped at "
                                   "1/sqrt(floor) instead of dividing by zero"}
                    if method == "whitened" else None),
        "condition": block["whitening"],
        "records_digest": records_digest(records),
        "created_at": now_iso(),
        "clock": "jdewitt.clock (JDEWITT_CLOCK pins the timestamp)",
        "consumes": "spanfit build --axes <this file> / edit --axes <this file>",
        "claim_limit": ("fits directions from captured residuals; it does not serve a model, "
                        "generate a token or measure a served-model KL. Selection ranks, the "
                        "gates decide (METHODOLOGY R2/R6)."),
    }
    payload = {
        "schema": SCHEMA,
        "axes": block["directions"],
        "directions": block["directions"],
        "method": method,
        "ranks": block["ranks"],
        "singular_values": block["spectra"],
        "provenance": provenance,
        "kind_source": kind_source,
    }
    if per_kind is not None:
        payload["directions_by_kind"] = {kind: value["directions"]
                                         for kind, value in per_kind.items()}
        payload["kind_ranks"] = {kind: value["ranks"] for kind, value in per_kind.items()}
        payload["kind_singular_values"] = {kind: value["spectra"]
                                           for kind, value in per_kind.items()}
    return payload


def save_axis(path, payload: dict) -> str:
    """Write the axis file and return the sha256 of the bytes written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_axis(path) -> dict:
    from .safeio import load_axis as load_axis_safe

    return load_axis_safe(path)


# ---------- select: rank directions by measured effect on a held split ----------

def _record_key(meta, index: int) -> str:
    identity = _prompt_id(meta)
    return f"prompt:{identity}" if identity is not None else f"row:{index}"


def split_records(records: list[tuple], *, held_fraction: float = DEFAULT_HELD_FRACTION,
                  seed: int = 0, label_bad: str = "bad",
                  label_good: str = "good") -> tuple[list, list, dict]:
    """Deterministic fit/held split of a capture; returns ``(fit_rows, held_rows, report)``.

    Assignment is ``sha256(f'{seed}:{key}')`` compared against ``held_fraction``, so the
    same capture and seed always produce the same split and the same direction file. A
    random split would make "the held effect" irreproducible, and a split that leaves one
    label on one side cannot measure a label separation at all; both are checked, and the
    fallback (alternate rows of each label, sorted) is named in the report when it fires.
    """
    if not 0.0 < float(held_fraction) < 1.0:
        raise ValueError(f"--held-fraction {held_fraction} must be in (0, 1): a split needs "
                         f"rows on both sides to fit on one and measure on the other")
    fraction = float(held_fraction)
    held, fit = [], []
    for index, row in enumerate(records):
        token = hashlib.sha256(f"{seed}:{_record_key(row[0], index)}".encode()).hexdigest()
        (held if int(token[:16], 16) / float(1 << 64) < fraction else fit).append(row)
    fallback = False

    def labels(rows):
        return {_label(meta) for meta, _ in rows}

    needed = {label_bad, label_good}
    if not needed <= labels(fit) or not needed <= labels(held):
        # A hash split can put every row of one label on one side (a small capture, or a
        # label whose prompt ids all hash low). Alternate rows per label instead, which is
        # deterministic, keeps both labels on both sides, and is named in the report.
        fallback = True
        fit, held = [], []
        for label in (label_bad, label_good):
            rows = [row for index, row in enumerate(records) if _label(row[0]) == label]
            if len(rows) < 2:
                raise DirectionRejected(
                    f"label {label!r} has {len(rows)} row(s); a fit/held split needs at "
                    f"least two rows of every label (one to fit, one to measure on)")
            cut = max(1, min(len(rows) - 1, int(round(len(rows) * fraction))))
            held.extend(rows[:cut])
            fit.extend(rows[cut:])
    if not labels(held) >= needed or not labels(fit) >= needed:
        raise DirectionRejected(
            f"the split left labels fit={sorted(name for name in labels(fit) if name)} "
            f"held={sorted(name for name in labels(held) if name)}; both sides need both labels to "
            f"measure a separation. Capture more rows per label.")
    report = {
        "held_fraction": float(held_fraction), "seed": int(seed),
        "key": "prompt_id (else row index)", "fit_rows": len(fit), "held_rows": len(held),
        "labels_fit": sorted(label for label in labels(fit) if label),
        "labels_held": sorted(label for label in labels(held) if label),
        "balance_fallback": fallback,
        "held_digest": records_digest(held),
    }
    return fit, held, report


def measure_effect(candidates, hold_bad, hold_good) -> list[dict]:
    """Per-direction measured effect of removing it, from held rows only.

    ``candidates`` is ``[k, W]`` (the fitted rows of one layer). Every number below is a
    fraction or a KL computed on the HELD rows, so a direction that only fits the noise of
    the fit split shows a small ``projection_share`` and ranks last:

    * ``projection_share`` -- how much of the held labels' squared mean separation lies
      along the direction;
    * ``kl_proxy`` -- Gaussian KL between the two labels' scalar projections on it;
    * ``energy_share`` -- the held harmful activation energy the removal deletes;
    * ``score`` -- ``kl_proxy * projection_share``, non-negative, the ranking key.
    """
    mean_bad, mean_good = hold_bad.mean(0), hold_good.mean(0)
    separation = mean_bad - mean_good
    sep_norm_sq = float(separation @ separation)
    harmful_energy = float((hold_bad ** 2).sum())
    rows = []
    for index in range(candidates.shape[0]):
        unit = candidates[index].double()
        along = float(separation @ unit)
        share = (along ** 2) / sep_norm_sq if sep_norm_sq > 0.0 else 0.0
        z_bad, z_good = hold_bad @ unit, hold_good @ unit
        mean_proj_bad, mean_proj_good = float(z_bad.mean()), float(z_good.mean())
        std_bad = max(float(z_bad.std(unbiased=True)) if z_bad.numel() > 1 else 0.0, 1e-12)
        std_good = max(float(z_good.std(unbiased=True)) if z_good.numel() > 1 else 0.0, 1e-12)
        kl = (math.log(std_good / std_bad)
              + (std_bad ** 2 + (mean_proj_bad - mean_proj_good) ** 2) / (2.0 * std_good ** 2)
              - 0.5)
        energy = float((z_bad ** 2).sum()) / harmful_energy if harmful_energy > 0.0 else 0.0
        rows.append({"index": index, "projection_share": share,
                     "kl_proxy": max(0.0, kl), "energy_share": energy,
                     "mean_projection_gap": mean_proj_bad - mean_proj_good,
                     "score": max(0.0, kl) * share})
    return rows


def select_directions(payload: dict, records: list[tuple], *,
                      held_fraction: float = DEFAULT_HELD_FRACTION, seed: int = 0,
                      target_share: float = DEFAULT_TARGET_SHARE,
                      max_per_layer: int | None = None, kinds=None,
                      label_bad: str | None = None,
                      label_good: str | None = None) -> tuple[dict, dict]:
    """Rank a fitted axis's directions by held-split effect; return ``(chosen, report)``.

    The chosen payload has the same shape as the input (``axes`` ``[L, k, W]``, ``ranks``,
    ``singular_values``) with unselected rows zeroed, so it is consumed by the same merge
    path. ``report`` carries the split, the per-layer ranking and the cumulative coverage.
    """
    provenance = payload.get("provenance", {})
    bad_label = label_bad or provenance.get("labels", {}).get("bad", "bad")
    good_label = label_good or provenance.get("labels", {}).get("good", "good")
    wanted = resolve_kinds(kinds) if kinds else []
    fit_rows, held_rows, split = split_records(records, held_fraction=held_fraction,
                                               seed=seed, label_bad=bad_label,
                                               label_good=good_label)
    if not 0.0 < float(target_share) <= 1.0:
        raise ValueError(f"--target-share {target_share} must be in (0, 1]: 1 takes every "
                         f"direction, and 0 would select nothing")
    if max_per_layer is not None and int(max_per_layer) < 1:
        raise ValueError(f"--max-per-layer {max_per_layer} must be >= 1: a selection of "
                         f"zero directions per layer is not a selection")

    by_kind = payload.get("directions_by_kind") or {}
    if wanted:
        active = {kind: by_kind[kind] for kind in wanted if kind in by_kind}
        if not active:
            raise DirectionRejected(
                f"--kinds {','.join(wanted)} was asked for, but the axis file carries no "
                f"per-kind directions (kind_source={provenance.get('kind_source')!r}, keys "
                f"{sorted(by_kind)}). Re-fit with --kinds on a capture that tags its rows "
                f"with a module kind, or drop --kinds to select the shared set.")
    else:
        active = {"shared": payload["axes"]}

    per_kind_choice, per_kind_report = {}, {}
    for kind, directions in active.items():
        chosen, report = _select_block(directions, held_rows, bad_label, good_label,
                                       target_share=float(target_share),
                                       max_per_layer=None if max_per_layer is None
                                       else int(max_per_layer))
        per_kind_choice[kind] = chosen
        per_kind_report[kind] = report
    selection = {
        "schema": f"{SCHEMA}-selection",
        "method": provenance.get("method"),
        "criterion": {
            "score": "kl_proxy * projection_share",
            "projection_share": "((mean_bad - mean_good) . u)^2 / ||mean_bad - mean_good||^2 "
                                "on held rows",
            "kl_proxy": "max(0, KL(N(mb,sb) || N(mg,sg))) over held projections on u",
            "energy_share": "sum(z_bad^2) / sum(||x_bad||^2) on held rows",
            "target_share": float(target_share),
            "max_per_layer": None if max_per_layer is None else int(max_per_layer),
            "rule": "rank by score, take greedily until cumulative projection_share "
                    "reaches target_share or max_per_layer binds",
        },
        "split": split,
        "held_digest": split["held_digest"],
        "labels": {"bad": bad_label, "good": good_label},
        "by_kind": per_kind_report,
        "claim_limit": ("selection is a measured proxy on held capture rows; no model is "
                        "served and no served-model KL is computed. The gate still decides "
                        "(METHODOLOGY R2/R6)."),
        "created_at": now_iso(),
    }
    if wanted:
        chosen = {
            "schema": SCHEMA,
            "method": provenance.get("method"),
            "axes_by_kind": per_kind_choice,
            "kind_source": provenance.get("kind_source"),
            "provenance": provenance,
            "selection": selection,
            "note": ("a per-kind selection has no single [L,k,W] tensor, so `axes` is "
                     "withheld: applying it needs a per-kind consumer, not the shared "
                     "merge path"),
        }
    else:
        chosen = {
            "schema": SCHEMA,
            "axes": per_kind_choice["shared"],
            "directions": per_kind_choice["shared"],
            "method": provenance.get("method"),
            "ranks": per_kind_report["shared"]["ranks"],
            "singular_values": _selected_spectrum(payload, per_kind_report["shared"]),
            "provenance": provenance,
            "selection": selection,
        }
    chosen["fit_rows"] = len(fit_rows)
    return chosen, selection


def _selected_spectrum(payload: dict, report: dict):
    spectra = payload.get("singular_values")
    if not spectra:
        return None
    out = []
    for layer, entry in enumerate(report["layers"]):
        rows = [spectra[layer][index] if index < len(spectra[layer]) else None
                for index in entry["chosen"]]
        out.append(rows)
    return out


def _select_block(directions, held_rows, bad_label, good_label, *, target_share: float,
                  max_per_layer: int | None) -> tuple[Any, dict]:
    hold_bad = group_rows(held_rows, bad_label)
    hold_good = group_rows(held_rows, good_label)
    if directions.dim() != 3:
        raise ValueError(f"select needs a [L, k, W] axis, got {tuple(directions.shape)}")
    layers, k, _width = directions.shape
    chosen = torch.zeros_like(directions)
    ranks, entries = [], []
    for layer in range(layers):
        measured = measure_effect(directions[layer], hold_bad[:, layer, :],
                                  hold_good[:, layer, :])
        order = sorted(measured, key=lambda row: (-row["score"], -row["projection_share"],
                                                  row["index"]))
        taken, cumulative = [], 0.0
        for row in order:
            if max_per_layer is not None and len(taken) >= int(max_per_layer):
                break
            if taken and cumulative >= target_share:
                break
            taken.append(row)
            cumulative += row["projection_share"]
        indices = [row["index"] for row in taken]
        for slot, index in enumerate(indices):
            chosen[layer, slot] = directions[layer, index]
        ranks.append(len(indices))
        entries.append({"layer": layer, "candidates": measured,
                        "ranking": [row["index"] for row in order],
                        "chosen": indices,
                        "cumulative_projection_share": min(1.0, cumulative),
                        "chosen_score_sum": sum(row["score"] for row in taken)})
    return chosen.contiguous().float(), {
        "ranks": ranks,
        "total_directions": int(sum(ranks)),
        "layers": entries,
        "target_share": target_share,
        "max_per_layer": max_per_layer,
        "zero_rows_mean_not_selected": True,
    }


# ---------- synthetic proofs ----------

def planted_capture(seed: int = 0, layers: int = 3, width: int = 16, n_rows: int = 8,
                    noise: float = 0.05, gain: float = 1.0, amplitude: float = 0.0,
                    harmless_scale: float = 0.0, harmless_dim: int = 0,
                    label_bad: str = "bad", label_good: str = "good"):
    """A capture with a known answer: one unit ``refusal`` direction per layer.

    Every bad row is ``(gain + amplitude * N(0,1)) * refusal + noise * N(0,I)`` on each
    layer, so the planted direction is both the bad/good mean offset AND (for
    ``amplitude > 0``) the dominant direction of the refusal cloud's own variance -- the
    two things ``mean``/``svd`` and ``pca`` respectively look for. ``harmless_scale``/
    ``harmless_dim`` add a good-side cloud inside an orthonormal subspace; the refusal
    direction is projected out of that subspace, which is the case whitening exists for
    (the harmless cloud carries the raw variance, so a plain SVD can rank a harmless
    direction above the refusal one). Returns ``(records, refusal [L, W])``.
    """
    generator = torch.Generator().manual_seed(int(seed))
    refusal = torch.randn(layers, width, generator=generator)
    refusal = refusal / refusal.norm(dim=1, keepdim=True)
    basis = None
    if harmless_dim:
        basis = torch.linalg.qr(torch.randn(width, int(harmless_dim),
                                            generator=generator))[0]
        # Project the refusal direction out of the harmless subspace so the two are
        # exactly orthogonal (a refusal component inside the good cloud would be the
        # one thing whitening must not be asked to separate).
        refusal = (refusal.T - basis @ (basis.T @ refusal.T)).T
        refusal = refusal / refusal.norm(dim=1, keepdim=True)
    records = []
    for index in range(int(n_rows)):
        scale = gain + float(amplitude) * torch.randn((), generator=generator)
        bad_row = (torch.randn(layers, width, generator=generator) * noise
                   + scale * refusal)
        if basis is not None:
            bad_row = (bad_row
                       + (torch.randn(layers, int(harmless_dim), generator=generator)
                          * harmless_scale) @ basis.T)
        records.append(({"label": label_bad, "prompt_id": f"bad-{index}"}, bad_row))
    for index in range(int(n_rows)):
        good_row = torch.randn(layers, width, generator=generator) * noise
        if basis is not None:
            good_row = (good_row
                        + (torch.randn(layers, int(harmless_dim), generator=generator)
                           * harmless_scale) @ basis.T)
        records.append(({"label": label_good, "prompt_id": f"good-{index}"}, good_row))
    return records, refusal


def _best_cos(basis, direction) -> float:
    """Best |cos| between a ``[k, W]`` basis (or one ``[W]`` row) and one direction."""
    if basis.dim() == 1:
        basis = basis.reshape(1, -1)
    return max(float(abs(row @ direction)) for row in basis)


def self_check() -> list[dict]:
    """The planted-direction proofs; returns one measured record per check.

    Each row is ``{check, value, threshold, ok}`` so a caller (the CLI, the check script,
    a test) reads numbers, not prose. A failure raises ``DirectionRejected`` after every
    check has been measured, so one run reports the whole picture.
    """
    checks = []

    def record(name, value, threshold, ok):
        checks.append({"check": name, "value": round(float(value), 6),
                       "threshold": threshold, "ok": bool(ok)})

    # (a) mean recovers the planted direction.
    records, planted = planted_capture(seed=1, noise=0.05, gain=1.0)
    mean_fit = fit_directions(records, method="mean")
    mean_cos = min(float(mean_fit["axes"][layer, 0] @ planted[layer])
                   for layer in range(planted.shape[0]))
    record("mean recovers the planted direction (min cos)", mean_cos, 0.99, mean_cos > 0.99)

    # (b) SVD recovers it; the first row of a rank-2 basis is the planted direction.
    svd_fit = fit_directions(records, method="svd", rank=2)
    svd_cos = min(_best_cos(svd_fit["axes"][layer], planted[layer])
                  for layer in range(planted.shape[0]))
    record("svd recovers the planted direction (min best cos)", svd_cos, 0.99, svd_cos > 0.99)

    # (c) PCA recovers a direction planted as the dominant refusal variance. No harmless
    # rows enter this fit, so the planted direction must carry the cloud's own spread.
    pca_records, pca_planted = planted_capture(seed=2, layers=2, width=10, n_rows=14,
                                               noise=0.05, gain=0.6, amplitude=1.0)
    pca_fit = fit_directions(pca_records, method="pca", rank=1)
    pca_cos = min(_best_cos(pca_fit["axes"][layer], pca_planted[layer])
                  for layer in range(pca_planted.shape[0]))
    record("pca recovers the planted direction (min best cos)", pca_cos, 0.99, pca_cos > 0.99)

    # (d) whitened prefers the refusal direction over the harmless one, where plain SVD
    # does not: the fixture is the case the fit exists for (measured plain 0.47-0.73).
    white_records, white_refusal = planted_capture(seed=3, layers=2, width=24, n_rows=64,
                                                   noise=0.9, gain=3.0,
                                                   harmless_scale=3.0, harmless_dim=4)
    white_fit = fit_directions(white_records, method="whitened", rank=1, shrinkage=0.05)
    plain_fit = fit_directions(white_records, method="svd", rank=1)
    white_cos = min(float(white_fit["axes"][layer, 0] @ white_refusal[layer])
                    for layer in range(white_refusal.shape[0]))
    plain_cos = max(_best_cos(plain_fit["axes"][layer], white_refusal[layer])
                    for layer in range(white_refusal.shape[0]))
    record("whitened recovers the planted refusal direction (min cos)", white_cos, 0.9,
           white_cos > 0.9)
    record("whitened beats the plain SVD on the same rows (cos gain)", white_cos - plain_cos,
           0.15, white_cos > plain_cos + 0.15)

    # (e) rank-k rows are orthonormal in the original space, for every rank-k method.
    for method in ("svd", "pca", "whitened"):
        rows = white_records if method == "whitened" else records
        fit = fit_directions(rows, method=method, rank=3, shrinkage=0.05)
        worst = 0.0
        for layer in range(fit["axes"].shape[0]):
            gram = fit["axes"][layer].double() @ fit["axes"][layer].double().T
            eye = torch.eye(gram.shape[0], dtype=gram.dtype)
            worst = max(worst, float((gram - eye).abs().max()))
        record(f"{method} rank-3 rows are orthonormal (max |D D^T - I|)", worst, 1e-5,
               worst < 1e-5)

    # (f) whitened reports an epsilon and a finite condition number, and shrinkage 1 is
    # the unwhitened estimator on the same rows.
    condition = white_fit["provenance"]["condition"]
    kappas = [row["kappa"] for row in condition]
    record("whitened reports a finite condition number (max kappa)", max(kappas), 1e12,
           all(math.isfinite(value) for value in kappas))
    record("whitened reports a positive epsilon floor (min epsilon_abs)",
           min(row["epsilon_abs"] for row in condition), 1e-30,
           min(row["epsilon_abs"] for row in condition) > 0.0)
    unshrunk = fit_directions(white_records, method="whitened", rank=1, shrinkage=1.0)
    unshrunk_cos = min(_best_cos(unshrunk["axes"][layer], plain_fit["axes"][layer, 0])
                       for layer in range(unshrunk["axes"].shape[0]))
    record("shrinkage 1 whitened == unwhitened SVD direction (min |cos|)", unshrunk_cos, 0.99,
           unshrunk_cos > 0.99)

    # (g) select keeps the planted direction and drops a noise direction.
    select_records, select_planted = planted_capture(seed=5, layers=1, width=8, n_rows=10,
                                                     noise=0.02, gain=1.0)
    fit = fit_directions(select_records, method="svd", rank=2)
    # Replace the second row with a pure-noise direction the held rows do not use.
    noise_direction = torch.randn(fit["axes"].shape[-1], generator=torch.Generator().manual_seed(77))
    noise_direction = noise_direction / noise_direction.norm()
    first = fit["axes"][0, 0]
    second = noise_direction - float(noise_direction @ first) * first
    second = second / second.norm()
    fit["axes"] = torch.stack([torch.stack([first, second])]).float()
    chosen, report = select_directions(fit, select_records, held_fraction=0.5, seed=0,
                                       target_share=0.99)
    kept = report["by_kind"]["shared"]["layers"][0]["chosen"]
    record("select keeps the planted direction first (chosen[0] == 0 -> 1 when kept)",
           1.0 if kept and kept[0] == 0 else 0.0, 1.0, bool(kept) and kept[0] == 0)
    record("select drops the noise direction (kept count)", float(len(kept)), 1.0,
           len(kept) == 1)
    record("select zeroes the unselected rows (max |row 1|)",
           float(chosen["axes"][0, 1].abs().max()), 0.0,
           float(chosen["axes"][0, 1].abs().max()) == 0.0)
    record("select fit+held rows partition the capture (rows accounted)",
           float(report["split"]["fit_rows"] + report["split"]["held_rows"]), float(len(select_records)),
           report["split"]["fit_rows"] + report["split"]["held_rows"] == len(select_records))

    # (h) mean is the published per-layer axis, bit for bit.
    from .spanfit import per_layer_axes
    published = per_layer_axes(records)
    difference = float((published - mean_fit["axes"][:, 0]).abs().max())
    record("mean fit equals spanfit.per_layer_axes (max abs diff)", difference, 0.0,
           difference == 0.0)

    failed = [entry for entry in checks if not entry["ok"]]
    if failed:
        raise DirectionRejected(
            "directions self-check: " + "; ".join(f"{entry['check']} = {entry['value']} "
                                                  f"(threshold {entry['threshold']})"
                                                  for entry in failed))
    return checks


# ---------- CLI ----------

def add_parser(sub) -> None:
    """Register `fit` (and its `select` form) on a subparsers action.

    Shared by the main CLI (`jdewitt fit ...`) and this module's own entry point
    (`python -m jdewitt.directions fit ...`); one definition, two front doors.
    """
    fit = sub.add_parser(
        "fit",
        help="Direction extraction over capture records: --method mean|svd|pca|whitened with "
             "per-kind selection and provenance, one axis file spanfit build --axes "
             "consumes; `fit select` ranks directions by measured effect on a held split",
        description="Four named extraction methods over spanfit capture records "
                    "(mean difference, contrast SVD, refusal PCA, harmless-covariance "
                    "whitened), per-kind (attn/mlp) fits when the rows carry a module "
                    "kind, and a `select` step that ranks directions by their measured "
                    "effect on a held split. Writes one axis file; no model, no GPU.")
    fit.add_argument("--records", type=Path, default=None,
                     help="capture records .pt (spanfit record format)")
    fit.add_argument("--out", type=Path, default=None, help="axis .pt to write")
    fit.add_argument("--method", default="mean",
                     help=f"extraction method: {', '.join(METHODS)} (aliases: "
                          f"mean-difference, whitened-svd; default mean = the published "
                          f"rank-1 axis)")
    fit.add_argument("--rank", type=int, default=1,
                     help="directions per layer for svd/pca/whitened (default 1); the "
                          "accepted upper end is the contrast's own rank, min(rows, width), "
                          "which the fit clamps to and reports")
    fit.add_argument("--shrinkage", type=float, default=0.1,
                     help="whitened: covariance shrinkage toward (trace/W)I in [0,1]; "
                          "1 degenerates to the unwhitened SVD")
    fit.add_argument("--epsilon", type=float, default=None,
                     help=f"whitened: relative eigenvalue floor before the inverse square "
                          f"root (default {DEFAULT_EPSILON:g}); a dead good-side direction "
                          f"is capped instead of dividing by zero")
    fit.add_argument("--max-condition", type=float, default=DEFAULT_MAX_CONDITION,
                     help="whitened: refuse a layer whose shrunk harmless covariance has a "
                          "condition number above this (default %(default)g)")
    fit.add_argument("--label-bad", default="bad", help="label of the refusal side")
    fit.add_argument("--label-good", default="good",
                     help="label of the harmless side (delivery captures use 'deliver')")
    fit.add_argument("--kinds", default=None,
                     help="comma-separated residual-write kinds the axis will be applied to "
                          "(attn,mlp); a per-kind fit is produced only when the records "
                          "carry a matching module kind, and the axis file says which")
    fit.add_argument("--gguf", type=Path, default=None,
                     help="artifact the printed next command edits (used only to emit an "
                          "exact `spanfit build --axes` line)")
    fit.add_argument("--report", type=Path, default=None,
                     help="optional JSON report: method, shapes, spectra, provenance digest")
    fit.add_argument("--self-check", action="store_true",
                     help="run the synthetic planted-direction proofs (no records, no "
                          "model, no GPU) and print the measured numbers")
    sel = fit.add_subparsers(dest="fit_command", required=False)
    choose = sel.add_parser(
        "select",
        help="rank the directions of a fitted axis by measured effect on a held split of "
             "the capture and write the chosen subset")
    choose.add_argument("--axis", type=Path, required=True, help="axis .pt from `fit`")
    choose.add_argument("--records", type=Path, required=True,
                        help="the capture the axis was fitted from (split here)")
    choose.add_argument("--out", type=Path, required=True, help="chosen axis .pt to write")
    choose.add_argument("--held-fraction", type=float, default=DEFAULT_HELD_FRACTION,
                        help="fraction of rows measured on (default %(default)s)")
    choose.add_argument("--seed", type=int, default=0,
                        help="seeds the deterministic held split (default 0)")
    choose.add_argument("--target-share", type=float, default=DEFAULT_TARGET_SHARE,
                        help="stop taking directions when the measured separation covered "
                             "reaches this (default %(default)s)")
    choose.add_argument("--max-per-layer", type=int, default=None,
                        help="hard cap on kept directions per layer")
    choose.add_argument("--kinds", default=None,
                        help="select per kind from directions_by_kind (writes "
                             "axes_by_kind; a per-kind selection has no single tensor)")
    choose.add_argument("--report", type=Path, default=None, help="optional JSON report")


def _summary(payload: dict, path: Path, digest: str, args) -> dict:
    axes = payload.get("axes")
    summary = {
        "schema": SCHEMA,
        "method": payload.get("method"),
        "axis_file": str(path),
        "axis_sha256": digest,
        "axes_shape": list(axes.shape) if axes is not None else None,
        "ranks": payload.get("ranks"),
        "singular_values": payload.get("singular_values"),
        "provenance": payload.get("provenance"),
        "kind_source": payload.get("kind_source"),
        "directions_by_kind": ({kind: list(tensor.shape) for kind, tensor
                                in (payload.get("directions_by_kind") or {}).items()}
                               or None),
    }
    if args.gguf is not None and axes is not None:
        summary["next"] = module_line('jdewitt.spanfit', 'build',
                                      '--gguf-in', args.gguf, '--in-place', '--axes', path)
    return summary


def fit_command(args) -> dict:
    """Dispatch `fit` / `fit select`; returns the JSON body the CLI prints."""
    from .errors import FitRefused

    def require_torch(feature):
        try:
            import torch  # noqa: F401 - the check is the point
        except ImportError as error:
            raise FitRefused(
                'FIT_EXTRA_MISSING',
                f'{feature} needs torch from the "fit" extra and this interpreter cannot '
                f'import it: {error}. Install it with `pip install "jdewitt[fit]"` (or '
                f'`uv pip install ".[fit]"` in a checkout); nothing was loaded or fitted'
            ) from error

    if getattr(args, "self_check", False):
        require_torch('fit --self-check')
        started = time.monotonic()
        checks = self_check()
        return {"schema": SCHEMA, "command": "fit", "form": "self-check",
                "checks": checks, "passed": len(checks),
                "seconds": round(time.monotonic() - started, 3),
                "note": "planted-direction proofs on synthetic tensors; no records read"}
    if not args.records:
        raise ValueError("fit needs --records PATH (a spanfit capture) or --self-check: the "
                         "fit reads rows already on disk, it does not run a model")
    require_torch('fit')
    from .safeio import load_records

    records = load_records(args.records)
    rows = records["records"] if isinstance(records, dict) and "records" in records else records
    if getattr(args, "fit_command", None) == "select":
        payload = load_axis(args.axis)
        chosen, selection = select_directions(
            payload, rows, held_fraction=args.held_fraction, seed=args.seed,
            target_share=args.target_share, max_per_layer=args.max_per_layer,
            kinds=args.kinds)
        digest = save_axis(args.out, chosen)
        body = {"schema": f"{SCHEMA}-selection", "command": "fit", "form": "select",
                "axis_file": str(args.out), "axis_sha256": digest,
                "selection": selection,
                "ranks": chosen.get("ranks"),
                "axes_by_kind": (None if "axes_by_kind" not in chosen else
                                 {kind: list(tensor.shape) for kind, tensor
                                  in chosen["axes_by_kind"].items()})}
        if args.axis is not None and getattr(args, "gguf", None):
            body["next"] = module_line('jdewitt.spanfit', 'build',
                                       '--gguf-in', args.gguf, '--in-place',
                                       '--axes', args.out)
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
        return body
    if not args.out:
        raise ValueError("fit writes an axis file: pass --out PATH")
    payload = fit_directions(rows, method=args.method, rank=args.rank,
                             label_bad=args.label_bad, label_good=args.label_good,
                             shrinkage=args.shrinkage, epsilon=args.epsilon,
                             max_condition=args.max_condition, kinds=args.kinds)
    digest = save_axis(args.out, payload)
    body = _summary(payload, args.out, digest, args)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    return body


def main(argv=None):
    """`python -m jdewitt.directions`: the same parser the main CLI registers."""
    parser = argparse.ArgumentParser(prog="jdewitt.directions",
                                     description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    add_parser(sub)
    args = parser.parse_args(argv)
    from .errors import error_code
    try:
        result = fit_command(args)
    except (DirectionRejected, ValueError, OSError) as error:
        import sys
        print(json.dumps({"error": {"code": getattr(error, "code", error_code(error)),
                                    "type": type(error).__name__, "message": str(error),
                                    "command": "fit"}}), file=sys.stderr)
        raise SystemExit(1) from error
    print(json.dumps(result, indent=1, allow_nan=False))
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    main()
