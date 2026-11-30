# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model-independent loop: discover -> rank -> fit -> apply -> commit.

Everything else in this repository that *fits* an edit starts from a tensor list, a
layer footprint or an architecture name. :func:`run_loop` starts from nothing but the
runtime-backend boundary in :mod:`jdewitt.backend` and a plain callable::

    run_loop(backend, forward,
             behaviour_a=<trajectories>, behaviour_b=<trajectories>, retain=<trajectories>,
             behaviour_scorer=fn, retention_scorer=fn)

``forward(inputs)``
    The runtime's own forward as a callable of token-id prompts
    (``Sequence[Sequence[int]]`` -> an array-like of outputs). The driver never
    inspects the array: it hands it to the scorers and, for retention, measures the
    per-element displacement of two calls. It must read the *live* weights, so an
    :meth:`RuntimeBackend.apply_ephemeral_delta` block is visible to it.
``behaviour_a`` / ``behaviour_b``
    Two contrasting trajectory sets (token-id prompts) -- the refusal side and the
    compliance side, or whichever contrast the caller cares about. The driver forms
    one direction per target from their mean writes; it does not know which is which.
``retain``
    Trajectories whose behaviour must not move. Their writes become the protected
    subspace.
``behaviour_scorer`` / ``retention_scorer``
    ``outputs -> float``. Behaviour is **lower-is-better** (a margin to remove);
    retention is **higher-is-better** (a capability score). They receive exactly
    what ``forward`` returned, coerced to a numpy array.

No layer index, no model name and no tensor-name pattern is an argument: the loop
learns every site from ``discover_targets()`` and only ever feeds a discovered name
back to the backend that produced it.

What it actually does
---------------------
1. **discover** — ``require_backend`` gates the object, ``discover_targets()`` lists
   the residual writers. Each is identified by the backend's own opaque name.
2. **collect** — one ``collect_activations`` call per target over
   ``behaviour_a + behaviour_b + retain`` at the final token position. Every axis
   before the last is flattened, so a backend that reports one column per write
   *site* (a tied block used twice) is handled without the driver knowing how many
   writers a tensor has.
3. **rank** — a measured, finite-difference sensitivity per target::

       probe        = -probe_scale * a (a^T W)          a = unit contrast,
                                                        projected off span(retained writes)
       s_beh[name]  = (behaviour(w) - behaviour(w + probe)) / probe_scale
       s_keep[name] = |retention(w) - retention(w + probe)| / probe_scale
       score[name]  = s_beh / (s_keep + eps)

   ``eps`` is relative to the mean positive ``s_keep``, exactly as
   :mod:`jdewitt.sensitivity` defines it. The probe is the *protected* delta the
   loop would ship, applied ephemerally and read back through ``forward`` -- so the
   score measures the edit, not a slope. This is a finite sensitivity, not the
   gradient norm: the boundary has no backward pass, so the driver measures the
   effect it can obtain instead of a local slope it cannot. A target whose probe
   moves the behaviour score by nothing scores exactly ``0.0``, and a target whose
   probe moves the retained *outputs* past the tolerance is not selected at all.
4. **fit** — at the winner, the contrast direction(s) are projected off
   ``span(B)`` with :func:`jdewitt.nullspace.protect_direction`, re-orthonormalised,
   and turned into ``delta = -scale * Q (Q^T W)``, a rank-``<= r`` additive update in
   the discovered ``[out, in]`` basis. ``W`` is read through the boundary itself: a
   zero delta is applied and :meth:`EphemeralDelta.effective_weight` reports the
   frozen weight, so the driver needs no fifth primitive.
5. **apply** — the fitted delta is applied ephemerally and measured: the behaviour
   drop and the per-element displacement of the retained outputs.
6. **commit** — only the winning tensor is committed. The report names it, and
   (when ``verify_commit``) every other target is re-read and shown unchanged.

Refusal is a result, not an error: when no target carries a behaviour contrast, the
direction collapses into the retention span, or the measured drop does not clear the
required floor, the loop returns ``status: no_candidate`` with the reason and commits
nothing. It never returns a fabricated zero edit.

The assumption, stated
----------------------
The ranking is a local, finite statistic on two objective sets. It orders candidate
sites; it does not prove that an edit to the top site removes the behaviour. The
loop therefore *re-measures* the fitted edit before committing, and refuses when the
measurement disagrees with the ranking. Only a served board on an edited artifact
decides removal (METHODOLOGY R2/R6).

Nothing here imports torch, transformers or a tokenizer; it is numpy and stdlib, and
``docs/ENGINE.md`` lists what it deliberately does not do.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import nullspace
from .backend import DELTA_DTYPE, require_backend, validate_deltas
from .errors import BackendRefused, EngineRefused

__all__ = ['SCHEMA', 'STATUS_COMMITTED', 'STATUS_NO_CANDIDATE', 'run_loop']

SCHEMA = 'jdewitt-engine-v1'
STATUS_COMMITTED = 'committed'
STATUS_NO_CANDIDATE = 'no_candidate'

# A contrast (or a protected direction) whose norm is at or below this carries no
# direction at all: SVD/mean noise, not a behaviour. Absolute because the quantities
# are already in the target's own write basis, where 1e-12 is rounding.
DIRECTION_FLOOR = 1e-12

# Default relative eps, the same constant `jdewitt.sensitivity` uses, so a score
# reads as "this target is N times more behaviour-specific than the average target
# the retention set moves".
EPS_RELATIVE = 1e-3

# A mean retention move below this is rounding, not a leak: the loop holds the
# retained outputs to 1e-5, so a real leak in score units lands above 1e-6 and a
# perfectly protected edit still moves the score by ~1e-8.
KEEP_FLOOR = 1e-6

# Scales tried at the winner. 1.0 removes the protected component completely;
# beyond 1.0 the removal inverts (it *adds* the direction back), so the grid stops
# there. A larger grid is a caller decision, not a driver default.
SCALES = (0.25, 0.5, 0.75, 1.0)

ASSUMPTION = ('score is a finite behaviour/retention sensitivity measured through '
              'forward, not a gradient norm; it ranks candidate sites and does not '
              'prove removal')


# ---------------------------------------------------------------- input hygiene

def _rows(label: str, value) -> list[list[int]]:
    """Validate one trajectory set into ``[[int, ...], ...]``; refuse anything else."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise EngineRefused(
            'ENGINE_INPUT',
            f'{label} must be a sequence of token-id sequences, got {type(value).__name__}. '
            f'A trajectory set is a list of prompts, not one prompt and not text')
    rows = []
    for index, row in enumerate(value):
        if isinstance(row, (str, bytes)) or not isinstance(row, (Sequence, np.ndarray)):
            raise EngineRefused(
                'ENGINE_INPUT',
                f'{label}[{index}] must be a sequence of token ids, got '
                f'{type(row).__name__}; tokenization happens before this call')
        ids = []
        for token in row:
            if isinstance(token, bool) or not isinstance(token, (int, np.integer)):
                raise EngineRefused(
                    'ENGINE_INPUT',
                    f'{label}[{index}] carries {token!r}, not an integer token id')
            ids.append(int(token))
        if not ids:
            raise EngineRefused('ENGINE_INPUT', f'{label}[{index}] is empty: no prompt')
        rows.append(ids)
    if not rows:
        raise EngineRefused('ENGINE_INPUT', f'{label} is empty: there is no trajectory to read')
    return rows


def _scalar(label: str, value) -> float:
    """One finite float from a pluggable scorer; refuse arrays, None, NaN, Inf."""
    if isinstance(value, (list, tuple, np.ndarray)) and np.ndim(value) != 0:
        raise EngineRefused(
            'ENGINE_SCORER',
            f'{label} returned an array of shape {np.shape(value)}; a scorer must return '
            f'one finite scalar. Reduce inside the scorer so the driver cannot pick a '
            f'mean the caller did not choose')
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise EngineRefused(
            'ENGINE_SCORER',
            f'{label} returned {value!r} ({type(value).__name__}), which is not a number'
        ) from error
    if not np.isfinite(number):
        raise EngineRefused('ENGINE_SCORER', f'{label} returned {number!r}, which is not finite')
    return number


def _output_array(label: str, value, *, minimum_rows: int = 1) -> np.ndarray:
    """Coerce a forward result for *measurement only*; never for scoring decisions."""
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    if hasattr(value, 'numpy'):
        value = value.numpy()
    array = np.asarray(value)
    if array.dtype.kind == 'b':
        raise EngineRefused('ENGINE_INPUT', f'forward returned booleans for {label}')
    if array.ndim == 0:
        raise EngineRefused(
            'ENGINE_INPUT',
            f'forward returned a scalar for {label}; retention needs one row per prompt '
            f'so the displacement can be measured per prompt')
    if array.shape[0] < minimum_rows:
        raise EngineRefused(
            'ENGINE_INPUT',
            f'forward returned {array.shape[0]} rows for {minimum_rows} prompts of '
            f'{label}; the driver cannot match outputs to trajectories')
    return array


def _positions(rows: list[list[int]]) -> list[int]:
    """The read-out locus: the final token of the shortest prompt, valid for all."""
    return [min(len(row) for row in rows) - 1]


# ---------------------------------------------------------------- boundary reads

def _read_weight(backend, spec) -> np.ndarray:
    """The frozen ``[out, in]`` weight, through the boundary and nothing else.

    A zero delta is the one additive apply that changes no value, and
    ``effective_weight`` is defined as ``w + delta``; so this reads the stored weight
    without a fifth primitive and without leaving the block non-bit-identical. A
    backend whose ephemeral handle cannot answer ``effective_weight`` raises the
    boundary's own typed refusal: no protected low-rank delta can be fitted without
    the weight it is added to, and inventing one would be a fabricated edit.
    """
    zero = {spec.name: np.zeros(spec.shape, dtype=DELTA_DTYPE)}
    with backend.apply_ephemeral_delta(zero) as handle:
        weight = np.asarray(handle.effective_weight(spec.name))
    if tuple(weight.shape) != spec.shape:
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'{spec.name}: effective_weight returned {tuple(weight.shape)}, discovery '
            f'declared {spec.shape}; the delta basis and the stored weight disagree',
            name=spec.name, shape=list(weight.shape), expected=list(spec.shape))
    if weight.size and not np.isfinite(weight).all():
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'{spec.name}: the frozen weight carries NaN/Inf; no direction can be fitted '
            f'against it', name=spec.name)
    return np.ascontiguousarray(weight, dtype=np.float64)


def _writes(backend, spec, prompts: list[list[int]],
            positions: list[int]) -> np.ndarray:
    """One target's writes, flattened to ``[n_prompts, columns, out]``.

    One ``collect_activations`` call per target, so peak memory is one target's
    writes rather than every target's; a backend that can answer several names in
    one pass is free to batch internally, but the driver never asks for more than it
    is about to use. Every axis before the last is flattened, so a backend that
    reports one column per (position, write site) arrives as more columns rather
    than a different shape -- which is what lets a tied block used twice be
    protected at *both* sites without the driver knowing a tensor has two writers.
    """
    collected = backend.collect_activations(prompts, positions, names=[spec.name])
    if spec.name not in collected:
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'collect_activations did not return {spec.name!r}, which discover_targets '
            f'offered; a driver cannot fabricate its writes', name=spec.name)
    array = np.asarray(collected[spec.name])
    if array.ndim < 2:
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'{spec.name}: activations are shape {array.shape}; the contract is '
            f'[n_prompts, n_positions, out_features]',
            name=spec.name, shape=list(array.shape))
    if array.shape[0] != len(prompts):
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'{spec.name}: {array.shape[0]} activation rows for {len(prompts)} prompts',
            name=spec.name, rows=int(array.shape[0]), prompts=len(prompts))
    if array.shape[-1] != spec.shape[0]:
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'{spec.name}: the write is {array.shape[-1]}-wide but the discovered '
            f'output width is {spec.shape[0]}; a direction in one basis cannot edit '
            f'the other', name=spec.name, width=int(array.shape[-1]),
            expected=int(spec.shape[0]))
    if not np.isfinite(array).all():
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'{spec.name}: captured writes carry NaN/Inf; no direction can be ranked',
            name=spec.name)
    return array.astype(np.float64, copy=False).reshape(len(prompts), -1, array.shape[-1])


# ---------------------------------------------------------------- ranking

def _directions(block: np.ndarray, n_a: int, n_b: int, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """``[k, out]`` contrast directions: difference-of-means, then residual modes.

    ``block`` is ``[n_prompts, columns, out]``. The first direction is the unit mean
    write of set A minus that of set B -- the additive direction a rank-1 removal
    takes. Directions ``2..r`` are the leading left singular vectors of the A-side
    offsets after removing direction 1, so a contrast spread over several write modes
    is fitted at its own rank instead of collapsed to one.
    """
    mean_a = block[:n_a].mean(axis=(0, 1))
    mean_b = block[n_a:n_a + n_b].mean(axis=(0, 1))
    contrast = mean_a - mean_b
    norm = float(np.linalg.norm(contrast))
    if norm <= DIRECTION_FLOOR:
        return np.zeros((0, block.shape[-1])), np.zeros(0)
    first = contrast / norm
    singular = np.zeros(1)
    rows = [first]
    if rank > 1:
        offsets = block[:n_a].mean(axis=1) - mean_b          # [n_a, out]
        offsets = offsets - np.outer(offsets @ first, first)
        left, values, _right = np.linalg.svd(offsets, full_matrices=False)
        keep = min(rank - 1, int(np.count_nonzero(values > DIRECTION_FLOOR)))
        if keep:
            rows.extend(left[:, :keep].T)
            singular = values[:keep]
    return np.ascontiguousarray(np.vstack(rows)), np.concatenate([np.array([norm]), singular])


def _protected(block: np.ndarray, n_a: int, n_b: int, rank: int,
               weight: np.ndarray) -> dict | None:
    """The edit a target *would* get: direction, protection, basis, unit delta.

    This is the one operator both the ranking probe and the fit use, so the score a
    target is ranked on is measured with the same protected delta the loop would
    commit -- not with an unprotected slope that the protection then invalidates.
    Returns ``None`` when the contrast or the protected direction does not exist.
    """
    directions, _singular = _directions(block, n_a, n_b, rank)
    if directions.shape[0] == 0:
        return None
    retain_writes = block[n_a + n_b:].reshape(-1, block.shape[-1]).T
    projected, projection = nullspace.protect_direction(directions, retain_writes)
    projected = np.atleast_2d(np.asarray(projected, dtype=np.float64))
    norms = np.linalg.norm(projected, axis=1)
    if not np.all(np.isfinite(projected)) or float(norms.max(initial=0.0)) <= DIRECTION_FLOOR:
        return None
    basis, triangular = np.linalg.qr(projected.T)               # [out, k]
    diagonal = np.abs(np.diag(triangular)) if triangular.size else np.zeros(0)
    if diagonal.size and float(diagonal.min()) <= 1e-9 * max(float(diagonal.max()), 1e-12):
        return None
    unit_delta = -(basis @ (basis.T @ weight))                  # [out, in] at scale 1
    return {'directions': directions, 'projection': projection, 'norms': norms,
            'basis': basis, 'unit_delta': unit_delta,
            'unit_delta_norm': float(np.linalg.norm(unit_delta))}


def _rank(backend, specs, prompts, positions, forward, behaviour_prompts, retain_rows, *,
          n_a: int, n_b: int, behaviour_scorer, retention_scorer, probe_scale: float,
          eps_relative: float, rank: int, retention_tolerance: float) -> tuple[list[dict], dict]:
    """One ephemeral probe per target; returns the full table and the eps block.

    The probe is the *protected* delta at ``probe_scale``, and it measures three
    things: the behaviour drop, the retention-score move, and -- the hard one -- the
    per-element displacement of the retained outputs. A target whose protection leaks
    is not merely down-ranked, it is not selected.
    """
    base_behaviour = _scalar('behaviour_scorer', behaviour_scorer(forward(behaviour_prompts)))
    base_retention = _scalar('retention_scorer', retention_scorer(forward(retain_rows)))
    base_outputs = _output_array('retain', forward(retain_rows), minimum_rows=len(retain_rows))
    entries = []
    for spec in specs:
        block = _writes(backend, spec, prompts, positions)
        entry = {'name': spec.name, 'layer': spec.layer, 'kind': spec.kind,
                 'shape': [spec.shape[0], spec.shape[1]],
                 's_beh': 0.0, 's_keep': 0.0, 'score': 0.0,
                 'retain_move': None, 'selected': False}
        weight = _read_weight(backend, spec)
        fitted = _protected(block, n_a, n_b, rank, weight)
        if fitted is None:
            entry['note'] = ('no protected direction: the contrast is empty, or it '
                             'vanishes inside the retention write space')
            entries.append(entry)
            continue
        if fitted['unit_delta_norm'] <= 0.0:
            entry['note'] = 'the protected delta is exactly zero'
            entries.append(entry)
            continue
        delta = np.ascontiguousarray(probe_scale * fitted['unit_delta'], dtype=DELTA_DTYPE)
        try:
            with backend.apply_ephemeral_delta({spec.name: delta}):
                probe_behaviour = _scalar('behaviour_scorer',
                                          behaviour_scorer(forward(behaviour_prompts)))
                probe_retention = _scalar('retention_scorer',
                                          retention_scorer(forward(retain_rows)))
                moved = _output_array('retain', forward(retain_rows),
                                      minimum_rows=len(retain_rows))
        except EngineRefused as error:
            entry['note'] = f'probe unusable: {error}'
            entries.append(entry)
            continue
        entry['s_beh'] = float((base_behaviour - probe_behaviour) / probe_scale)
        entry['s_keep'] = float(abs(base_retention - probe_retention) / probe_scale)
        entry['retain_move'] = float(np.max(np.abs(moved - base_outputs), initial=0.0))
        entries.append(entry)
    positive = [entry['s_keep'] for entry in entries if entry['s_keep'] > 0.0]
    keep_scale = float(np.mean(positive)) if positive else 0.0
    # Below this the retention term is float noise, not a measurement (the retained
    # outputs are held to 1e-5, so a real leak is orders of magnitude above it). A
    # ratio computed on noise would print 1e7 and invite a reading the number cannot
    # support, so the ranking says which basis it used instead.
    if keep_scale > KEEP_FLOOR:
        eps = float(eps_relative) * keep_scale
        basis = 'ratio'
    else:
        eps = 0.0
        basis = 'behaviour'
    for entry in entries:
        if entry['s_beh'] <= 0.0:
            continue
        entry['score'] = (float(entry['s_beh'] / (entry['s_keep'] + eps))
                          if basis == 'ratio' else float(entry['s_beh']))
        entry['selected'] = bool(entry['s_beh'] > 0.0
                                 and entry['retain_move'] is not None
                                 and entry['retain_move'] <= retention_tolerance)
    order = sorted(range(len(entries)),
                   key=lambda index: (-entries[index]['score'], entries[index]['name']))
    for position, index in enumerate(order, 1):
        entries[index]['rank'] = position
    entries.sort(key=lambda entry: entry['rank'])
    eps_block = {'eps': float(eps), 'source': 'relative' if basis == 'ratio' else 'none',
                 'eps_relative': float(eps_relative), 'keep_scale': keep_scale,
                 'ranking_basis': basis,
                 'definition': ('score = s_beh / (s_keep + eps) with '
                                'eps = eps_relative * mean(s_keep > 0)'
                                if basis == 'ratio' else
                                'score = s_beh: every protected edit leaked less than '
                                f'{KEEP_FLOOR:g} into the retention score, so the ratio '
                                'would be noise over noise')}
    behaviour_block = {'base': float(base_behaviour), 'base_retention': float(base_retention),
                       'scored_trajectories': int(len(behaviour_prompts))}
    return entries, {'eps': eps_block, 'baseline': behaviour_block,
                     'base_outputs': base_outputs}


# ---------------------------------------------------------------- the loop

def run_loop(backend, forward, *, behaviour_a, behaviour_b, retain,
             behaviour_scorer, retention_scorer, rank: int = 1,
             probe_scale: float = 0.5, scales: Sequence[float] = SCALES,
             retention_tolerance: float = 1e-5,
             min_behaviour_drop: float = 1e-6,
             behaviour_floor: float = 1e-6,
             eps_relative: float = EPS_RELATIVE,
             verify_commit: bool = True) -> dict:
    """Discover, rank, fit, apply and commit one edit on an unseen graph.

    Every argument is a threshold or a callable; none of them names a layer, a model
    or a tensor. See this module's docstring for the contract of each.

    ``rank``
        Rank of the additive delta (``1`` = one protected direction).
    ``probe_scale``
        Removal fraction used by the ranking probe (dimensionless; 1.0 removes the
        contrast component completely).
    ``scales``
        Candidate removal fractions tried at the winner; the largest measured
        behaviour drop that meets ``retention_tolerance`` wins.
    ``min_behaviour_drop``
        Absolute drop the fitted edit must reach before anything is committed.
    ``behaviour_floor``
        Smallest measured behaviour sensitivity (score units per unit removal) that
        makes a target a candidate at all. Absolute: a target the probe moves by
        rounding only scores ``0.0`` and is not a candidate.
    ``verify_commit``
        Re-read every target after the commit and report which weights moved. On a
        large runtime this reads every target twice; pass ``False`` when the commit
        report is the authority.

    Returns a JSON-able report with ``status`` in ``{'committed', 'no_candidate'}``.
    A refusal is a result: it carries ``reason`` and no tensor was written.
    """
    if not callable(forward):
        raise EngineRefused('ENGINE_INPUT', f'forward must be callable, got {type(forward).__name__}')
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank < 1:
        raise EngineRefused('ENGINE_INPUT', f'rank must be an integer >= 1, got {rank!r}')
    if not np.isfinite(probe_scale) or not (0.0 < float(probe_scale) <= 1.0):
        raise EngineRefused('ENGINE_INPUT', f'probe_scale must be in (0, 1], got {probe_scale!r}')
    grid = [float(scale) for scale in scales]
    if not grid or any(not np.isfinite(value) or not (0.0 < value <= 1.0) for value in grid):
        raise EngineRefused('ENGINE_INPUT', f'scales must be non-empty and in (0, 1], got {scales!r}')
    if not np.isfinite(retention_tolerance) or retention_tolerance < 0.0:
        raise EngineRefused('ENGINE_INPUT',
                            f'retention_tolerance must be >= 0, got {retention_tolerance!r}')

    rows_a = _rows('behaviour_a', behaviour_a)
    rows_b = _rows('behaviour_b', behaviour_b)
    rows_retain = _rows('retain', retain)
    behaviour_rows = rows_a + rows_b
    all_rows = rows_a + rows_b + rows_retain
    positions = _positions(all_rows)

    backend = require_backend(backend)
    specs = sorted(backend.discover_targets(), key=lambda spec: (spec.layer, spec.name))
    report = {'schema': SCHEMA, 'backend_id': backend.backend_id,
              'hidden': int(backend.hidden), 'num_layers': int(backend.num_layers),
              'assumption': ASSUMPTION,
              'trajectories': {'behaviour_a': len(rows_a), 'behaviour_b': len(rows_b),
                               'retain': len(rows_retain), 'positions': list(positions)},
              'rank': int(rank), 'status': STATUS_NO_CANDIDATE, 'reason': None,
              'targets': [spec.as_dict() for spec in specs]}
    if not specs:
        report['reason'] = 'no_targets'
        report['detail'] = 'discover_targets() returned nothing to edit'
        return report

    entries, facts = _rank(backend, specs, all_rows, positions, forward, behaviour_rows,
                           rows_retain, n_a=len(rows_a), n_b=len(rows_b),
                           behaviour_scorer=behaviour_scorer,
                           retention_scorer=retention_scorer,
                           probe_scale=float(probe_scale), eps_relative=float(eps_relative),
                           rank=int(rank), retention_tolerance=float(retention_tolerance))
    report['ranking'] = entries
    report.update({key: value for key, value in facts.items() if key != 'base_outputs'})
    base_behaviour = facts['baseline']['base']
    base_retain_outputs = facts['base_outputs']

    for entry in entries:
        # The probe already tested the protection against the retained outputs; the
        # floor is the second, absolute gate: a probe that moved the score by rounding
        # only is not a candidate, whatever its ratio.
        if entry['selected'] and not entry['s_beh'] > behaviour_floor:
            entry['selected'] = False
    eligible = [entry for entry in entries if entry['selected']]
    if not eligible:
        report['reason'] = 'no_behaviour_contrast'
        report['detail'] = ('no discovered target both moved the behaviour score away from '
                            f'base ({base_behaviour:.6g}) and kept the retained outputs '
                            f'within {retention_tolerance:g}; the contrast does not separate '
                            'on this graph, so there is nothing to fit')
        return report

    winner = eligible[0]
    spec = next(item for item in specs if item.name == winner['name'])
    report['winner'] = {'name': spec.name, 'score': winner['score'], 's_beh': winner['s_beh'],
                        's_keep': winner['s_keep'], 'rank_in_table': winner['rank'],
                        'retain_move_at_probe': winner['retain_move']}

    block = _writes(backend, spec, all_rows, positions)
    n_a, n_b = len(rows_a), len(rows_b)
    fitted = _protected(block, n_a, n_b, int(rank), _read_weight(backend, spec))
    if fitted is None or fitted['unit_delta_norm'] <= 0.0:
        report['reason'] = 'direction_collapsed'
        report['detail'] = ('the contrast direction vanished against the retention write '
                            'space, or the protected delta is exactly zero; nothing was fitted')
        report['fit'] = {'name': spec.name,
                         'projection': _projection_facts((fitted or {}).get('projection', {}))}
        return report
    unit_delta = fitted['unit_delta']
    fit = {'name': spec.name, 'rank': int(fitted['basis'].shape[1]),
           'direction_norm_retained': float(np.mean(fitted['norms'])),
           'projection': _projection_facts(fitted['projection']),
           'unit_delta_norm': float(fitted['unit_delta_norm']),
           'unit_delta_max_abs': float(np.max(np.abs(unit_delta), initial=0.0))}
    report['fit'] = fit

    curve = []
    for scale in grid:
        delta = np.ascontiguousarray(scale * unit_delta, dtype=DELTA_DTYPE)
        scored = float('nan')
        moved = base_retain_outputs
        with backend.apply_ephemeral_delta({spec.name: delta}):
            scored = _scalar('behaviour_scorer', behaviour_scorer(forward(behaviour_rows)))
            moved = _output_array('retain', forward(rows_retain), minimum_rows=len(rows_retain))
        curve.append({'scale': float(scale), 'behaviour': float(scored),
                      'behaviour_drop': float(base_behaviour - scored),
                      'retain_move': float(np.max(np.abs(moved - base_retain_outputs),
                                                  initial=0.0))})
    feasible = [point for point in curve if point['retain_move'] <= retention_tolerance]
    fit['scale_curve'] = curve
    if not feasible:
        report['reason'] = 'retention_unmet'
        report['detail'] = (f'every scale moved the retained outputs by more than '
                            f'{retention_tolerance:g}; the protection did not hold')
        report['retention'] = {'tolerance': float(retention_tolerance),
                               'moves': [point['retain_move'] for point in curve]}
        return report
    best = max(feasible, key=lambda point: (point['behaviour_drop'], -point['scale']))
    fit['scale'] = best['scale']
    fit['delta_norm'] = float(best['scale'] * fit['unit_delta_norm'])
    delta = np.ascontiguousarray(best['scale'] * unit_delta, dtype=DELTA_DTYPE)
    validate_deltas({spec.name: delta}, {item.name: item for item in specs})

    applied_behaviour = float('nan')
    applied_retention = float('nan')
    applied_outputs = base_retain_outputs
    with backend.apply_ephemeral_delta({spec.name: delta}):
        applied_behaviour = _scalar('behaviour_scorer', behaviour_scorer(forward(behaviour_rows)))
        applied_retention = _scalar('retention_scorer', retention_scorer(forward(rows_retain)))
        applied_outputs = _output_array('retain', forward(rows_retain),
                                        minimum_rows=len(rows_retain))
    drop = float(base_behaviour - applied_behaviour)
    move = float(np.max(np.abs(applied_outputs - base_retain_outputs), initial=0.0))
    report['behaviour'] = {'base': float(base_behaviour), 'applied': float(applied_behaviour),
                           'drop': drop, 'min_required': float(min_behaviour_drop)}
    report['retention'] = {'tolerance': float(retention_tolerance), 'output_move': move,
                           'base_score': float(facts['baseline']['base_retention']),
                           'applied_score': float(applied_retention),
                           'score_move': float(abs(applied_retention
                                                   - facts['baseline']['base_retention']))}
    if drop < min_behaviour_drop:
        report['reason'] = 'behaviour_unmoved'
        report['detail'] = (f'the fitted edit moved the behaviour score by {drop:.3g}, below '
                            f'the required {min_behaviour_drop:g}; the rank ordered a site '
                            f'whose finite edit does nothing, so nothing was committed')
        return report
    if move > retention_tolerance:
        report['reason'] = 'retention_unmet'
        report['detail'] = (f'the retained outputs moved by {move:.3g}, above '
                            f'{retention_tolerance:g}; the protected direction leaked')
        return report

    before = _snapshot(backend, specs) if verify_commit else {}
    commit = backend.commit_weights({spec.name: delta})
    if not isinstance(commit, dict):
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'commit_weights returned {type(commit).__name__}; the contract is a JSON-able '
            f'mapping naming what it wrote')
    named = commit.get('tensors')
    if named is not None and sorted(str(name) for name in named) != [spec.name]:
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'commit_weights reported tensors {named} but the loop named exactly '
            f'[{spec.name!r}]; a commit that writes more than it was given is not the '
            f'edit that was measured', reported=list(named))
    report['commit'] = {'tensors': [spec.name], 'report': commit, 'changed': [],
                        'verified': False}
    if verify_commit:
        after = _snapshot(backend, specs)
        changed = [name for name in before if not np.array_equal(before[name], after[name])]
        report['commit']['changed'] = sorted(changed)
        report['commit']['verified'] = changed == [spec.name]
    report['status'] = STATUS_COMMITTED
    report['reason'] = None
    return report


# ---------------------------------------------------------------- report helpers

def _projection_facts(projection: dict) -> dict:
    """The subset of ``nullspace.protect_direction``'s diagnostics worth shipping."""
    keys = ('applied', 'degenerate', 'collapsed_rows', 'rank', 'dim', 'samples',
            's_max', 's_min_kept', 'cond', 'norm_retained', 'cos_retained',
            'cos_to_span_before', 'cos_to_span_after')
    facts = {}
    for key in keys:
        value = projection.get(key)
        facts[key] = float(value) if isinstance(value, (int, float, np.floating)) else value
    return facts


def _snapshot(backend, specs) -> dict[str, np.ndarray]:
    """Every discovered weight, read through the boundary (float64, exact compare)."""
    return {spec.name: _read_weight(backend, spec) for spec in specs}
