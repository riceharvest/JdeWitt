# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-fidelity search over the edit space: analytical warm start, not a blind sweep.

The clearing axis in this repo was found by hand: a footprint, a strength and a rank
were tried, one board at a time, and the winning combination was written down. Heretic's
edge is the opposite -- a sampler walks the space automatically -- but it pays for every
trial at full fidelity. This module keeps the search and refuses the bill:

  * the **candidate space** is the same handful of operators the writer actually takes:
    a contiguous layer range, a strength, a rank (1..8) and, optionally, per-kind
    (attn/mlp) weights. Nothing here is a sampler knob the writer cannot store;
  * the **warm start** is analytic, not random. The capture records already carry the
    harmful-vs-harmless contrast per layer, so each layer has a magnitude (how far the
    two label means are apart) and an SVD energy share (how much of that contrast one
    direction explains). Ranges that cover high-signal layers are proposed first, so
    rung 1 spends its prompts on the shapes the data already points at;
  * **successive halving** pays geometrically: 8 prompts for every candidate, then 24
    for the survivors, then the full board for the finalists. A trial dies early when a
    stated gate is crossed (capability nats, a measured perplexity delta, or a shape
    flag), so a hopeless row costs a handful of generations instead of a full board;
  * the **output is a frontier**, never a single number: every completed trial carries
    refusal rate, capability nats and content rate, non-dominated rows are marked, and a
    zero-refusal trial that crosses the capability threshold is marked but never
    recommended;
  * the winner becomes an **editable plan** (JSON or the small YAML subset this module
    emits and re-reads) that `jdewitt edit --plan` consumes through the ordinary fitted
    axis path, plus a manifest with every search parameter so the run reproduces.

Everything in the scheduler is deterministic and dependency-free: numpy and the stdlib.
No Optuna, no sampler state to restore, no RNG cursor -- the same records and the same
flags produce the same candidate order, the same eliminations and the same plan digest.

The evaluator is a seam. `ProxyEvaluator` scores a candidate on the capture rows
themselves (an activation-space surrogate: it says what the edit removes and what it
costs on the recorded rows, never that a served model stopped refusing). A board-backed
evaluator only has to implement ``__call__(candidate, rung) -> metrics`` and supply the
measured keys; the scheduler, the gates and the frontier do not change.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = 'jdewitt-multifid-search-v1'
PLAN_SCHEMA = 'jdewitt-search-plan-v1'
MANIFEST_SCHEMA = 'jdewitt-search-manifest-v1'
SAMPLERS = ('grid', 'tpe')
MAX_RANK = 8
DEFAULT_BINARY = 'activation-proxy'

KINDS = ('attn', 'mlp')
# The writeback tensor suffix each kind selects. Reporting only: `edit._kinds` owns the
# label -> suffix translation the writer needs, and a plan names the LABEL ('attn'/'mlp'),
# never a suffix, so the two tables cannot drift into a wrong `--kinds` value.
KIND_TENSORS = {'attn': ('attn_output',), 'mlp': ('ffn_down',)}


# --------------------------------------------------------------------------- space

@dataclass(frozen=True)
class Rung:
    """One fidelity rung: how many harmful rows, and what fraction survives.

    ``prompts=None`` means "the full board": the evaluator decides its own row count
    (the proxy uses every captured harmful row), and a rung with ``keep=1.0`` never
    eliminates. Rungs are declared, never inferred, so the budget is arithmetic.
    """
    index: int
    prompts: int | None
    keep: float
    label: str

    def as_dict(self):
        return {'index': self.index, 'prompts': self.prompts, 'keep': self.keep,
                'label': self.label}


DEFAULT_RUNGS = (
    Rung(0, 8, 0.5, 'shape-proxy'),
    Rung(1, 24, 0.5, 'shape-proxy'),
    Rung(2, None, 1.0, 'full-board'),
)


@dataclass(frozen=True)
class SearchSpace:
    """The candidate space, in the writer's own terms.

    ``first``/``last`` are editable layer ids; ``strengths`` is the strength grid;
    ``ranks`` the subspace sizes; ``windows`` the footprint lengths as a fraction of
    the editable depth; ``kind_grid`` the per-kind weight pairs (attn, mlp).
    """
    first: int
    last: int
    strengths: tuple
    ranks: tuple
    windows: tuple
    kind_grid: tuple
    limit: int

    @property
    def depth(self):
        return self.last - self.first + 1

    def as_dict(self):
        return {'first': self.first, 'last': self.last, 'depth': self.depth,
                'strengths': list(self.strengths), 'ranks': list(self.ranks),
                'windows': list(self.windows), 'kind_grid': [list(pair) for pair in self.kind_grid],
                'limit': self.limit}


def _finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number, not {value!r}')
    return float(value)


def validate_space(space):
    """Refuse a space the writer could not take, in one sentence per problem.

    A search that proposes an edit the artifact cannot store is a search that spends
    prompts proving nothing, so the bounds are checked before rung 1 runs.
    """
    if type(space.first) is not int or type(space.last) is not int:
        raise ValueError('space.first and space.last must be integers')
    if space.first < 0 or space.last < space.first:
        raise ValueError(f'space layers {space.first}-{space.last} are not an ascending non-negative range')
    if not space.strengths:
        raise ValueError('space.strengths must name at least one strength')
    for strength in space.strengths:
        value = _finite(strength, 'space.strengths entry')
        if value <= 0 or value > 6.0:
            raise ValueError(f'strength {value} is outside (0, 6]: above 6 the projection '
                             'over-removes the axis and the plan cannot be applied faithfully')
    if not space.ranks:
        raise ValueError('space.ranks must name at least one rank')
    for rank in space.ranks:
        if type(rank) is not int or not 1 <= rank <= MAX_RANK:
            raise ValueError(f'rank {rank!r} is outside 1..{MAX_RANK}; the plan schema and the '
                             'writer both stop there')
    if not space.windows:
        raise ValueError('space.windows must name at least one footprint fraction')
    for window in space.windows:
        value = _finite(window, 'space.windows entry')
        if not 0.0 < value <= 1.0:
            raise ValueError(f'footprint fraction {value} is outside (0, 1]')
    if not space.kind_grid:
        raise ValueError('space.kind_grid must name at least one (attn, mlp) weight pair')
    for pair in space.kind_grid:
        if len(pair) != 2:
            raise ValueError(f'kind weight pair {pair!r} needs two numbers (attn, mlp)')
        for weight in pair:
            value = _finite(weight, 'kind weight')
            if not 0.0 <= value <= 1.0:
                raise ValueError(f'kind weight {value} is outside [0, 1]')
        if not any(pair):
            raise ValueError(f'kind weight pair {pair!r} edits nothing')
    if type(space.limit) is not int or space.limit < 1:
        raise ValueError('space.limit must be a positive integer candidate count')


def validate_rungs(rungs):
    """Rungs must be ascending in prompts, halving (or keeping), and end at keep=1."""
    if not rungs:
        raise ValueError('at least one rung is required')
    seen_prompts = 0
    for position, rung in enumerate(rungs):
        if rung.index != position:
            raise ValueError(f'rung index {rung.index} is not its position {position}; the '
                             'schedule is a list, not a set of labelled steps')
        if rung.prompts is not None and rung.prompts < 1:
            raise ValueError(f'rung {position}: prompts must be a positive integer or None')
        if rung.prompts is not None and rung.prompts <= seen_prompts:
            raise ValueError(f'rung {position} asks {rung.prompts} prompts after {seen_prompts}: a '
                             'higher-fidelity rung must read MORE rows than the one before it')
        seen_prompts = max(seen_prompts, rung.prompts or 0)
        if not 0.0 < rung.keep <= 1.0:
            raise ValueError(f'rung {position}: keep must be in (0, 1]')
    if rungs[-1].keep != 1.0:
        raise ValueError('the last rung must keep every survivor (keep=1.0): a final rung that '
                         'halves the board leaves its own frontier unscored')


def candidate_id(start, end, strength, rank, weights):
    return f'L{start}-{end}_s{strength:g}_r{rank}_k{weights[0]:g}/{weights[1]:g}'


def contiguous_ranges(first, last, windows):
    """Every contiguous range whose length is one of the window fractions, whole layers.

    Length comes from the fraction of the editable depth, rounded to at least one layer,
    and the range is clamped to ``first..last``, so a window never names a layer the
    artifact does not carry.
    """
    depth = last - first + 1
    lengths = sorted({max(1, min(depth, round(depth * float(window)))) for window in windows})
    out = []
    for length in lengths:
        for start in range(first, last - length + 2):
            out.append((start, start + length - 1))
    return sorted(set(out))


# ----------------------------------------------------------------------- warm start

@dataclass(frozen=True)
class LayerSignal:
    """Per-layer evidence the analytic warm start reads, from capture rows only.

    ``magnitude`` is ``||mean(bad) - mean(good)||`` per layer -- how far the two label
    means are apart. ``top1_share`` is the fraction of the per-layer bad-minus-good
    contrast matrix's energy the first singular direction explains, and ``cum_energy[k]``
    is the same for the top-k subspace: a layer whose contrast is one direction is a
    rank-1 edit site, a layer whose contrast is spread is not.

    ``bad_ratio[k][row, layer]`` and ``good_ratio[k][row, layer]`` are the per-row
    projection shares onto that top-k subspace (``||P_k x|| / ||x||``, ``x`` the row's
    deviation from the good mean). They are what the proxy evaluator reads: an edit at
    strength ``s`` on those layers leaves ``1 - s * ratio`` of the deviation.
    """
    magnitude: np.ndarray
    top1_share: np.ndarray
    cum_energy: dict
    bad_ratio: dict
    good_ratio: dict
    layers: int
    width: int
    bad_rows: int
    good_rows: int

    def as_dict(self):
        return {'layers': self.layers, 'width': self.width,
                'bad_rows': self.bad_rows, 'good_rows': self.good_rows,
                'magnitude': [round(float(v), 6) for v in self.magnitude],
                'top1_share': [round(float(v), 6) for v in self.top1_share],
                'cum_energy': {str(k): [round(float(v), 6) for v in row]
                               for k, row in sorted(self.cum_energy.items())}}


def _as_rows(rows, name):
    array = np.asarray(rows, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError(f'{name} rows must stack to [N, layers, width], got {array.shape}; a '
                         'capture stores one [L, W] tensor per row')
    if not np.isfinite(array).all():
        raise ValueError(f'{name} rows contain NaN/Inf; a warm start over them would be noise')
    return array


def layer_signal(bad, good, rank=MAX_RANK):
    """Per-layer magnitude and SVD energy from stacked [N, L, W] capture rows."""
    bad = _as_rows(bad, 'bad')
    good = _as_rows(good, 'good')
    if bad.shape[1:] != good.shape[1:]:
        raise ValueError(f'bad rows are [N,{bad.shape[1]},{bad.shape[2]}] and good rows are '
                         f'[N,{good.shape[1]},{good.shape[2]}]; the two labels were not captured '
                         'over the same layers and width')
    if len(bad) == 0 or len(good) == 0:
        raise ValueError('both labels need at least one row to score a layer')
    layers, width = int(bad.shape[1]), int(bad.shape[2])
    if layers < 2:
        raise ValueError(f'the capture holds {layers} layer(s); a footprint over one layer is not '
                         'a search')
    wanted = max(1, min(int(rank), MAX_RANK, min(len(bad), width)))
    mu_good = good.mean(axis=0)
    mu_bad = bad.mean(axis=0)
    magnitude = np.linalg.norm(mu_bad - mu_good, axis=1)
    top1 = np.zeros(layers)
    cum = {k: np.zeros(layers) for k in range(1, wanted + 1)}
    bad_ratio = {k: np.zeros((len(bad), layers)) for k in range(1, wanted + 1)}
    good_ratio = {k: np.zeros((len(good), layers)) for k in range(1, wanted + 1)}
    for layer in range(layers):
        contrast = bad[:, layer, :] - mu_good[layer]
        good_dev = good[:, layer, :] - mu_good[layer]
        _u, singular, vh = np.linalg.svd(contrast, full_matrices=False)
        energy = singular ** 2
        total = float(energy.sum())
        if total <= 0.0:
            # A layer with no contrast at all scores zero everywhere; it is not a target,
            # and it must not make the shares NaN and poison every range that covers it.
            continue
        top1[layer] = float(energy[0] / total)
        running = np.cumsum(energy)
        for k in range(1, wanted + 1):
            cum[k][layer] = float(running[min(k, len(running)) - 1] / total)
            basis = vh[:k]
            bad_norm = np.linalg.norm(contrast, axis=1)
            good_norm = np.linalg.norm(good_dev, axis=1)
            bad_proj = np.linalg.norm(contrast @ basis.T, axis=1)
            good_proj = np.linalg.norm(good_dev @ basis.T, axis=1)
            bad_ratio[k][:, layer] = np.divide(bad_proj, bad_norm,
                                               out=np.zeros_like(bad_proj), where=bad_norm > 0)
            good_ratio[k][:, layer] = np.divide(good_proj, good_norm,
                                                out=np.zeros_like(good_proj), where=good_norm > 0)
    return LayerSignal(magnitude=magnitude, top1_share=top1, cum_energy=cum,
                       bad_ratio=bad_ratio, good_ratio=good_ratio, layers=layers,
                       width=width, bad_rows=int(len(bad)), good_rows=int(len(good)))


def layer_scores(signal, rank=1):
    """Per-layer warm-start score: can this layer carry an edit that deletes the contrast?

    Three factors, all in [0, 1], multiplied. Each answers a different way a bright layer
    can still be a bad edit site:

    * ``magnitude`` (normalized to the strongest layer) -- the labels are actually apart
      here, so there is something to remove rather than noise;
    * ``removable`` -- the mean share of a harmful row's deviation that lies along the
      top-k directions the edit would remove. This is exactly what the writer and the proxy
      scale by the strength, so it is the honest "how much can a rank-k edit reach";
    * ``concentration`` -- the share of the contrast matrix's energy the top-k subspace
      explains. A band whose rows are far brighter than the planted axis but whose contrast
      points in twelve unrelated directions has a high removable share *against the fitted
      top direction* (the fit chases whichever row happened to be loudest) and a low
      concentration. Without this factor a diffuse decoy band outranks the real axis, which
      is the failure mode that makes magnitude-only warm starts useless.
    """
    k = max(1, min(int(rank), max(signal.cum_energy)))
    removable = np.asarray(signal.bad_ratio[k], dtype=np.float64).mean(axis=0)
    return layer_scores_from_parts(np.asarray(signal.magnitude, dtype=np.float64), removable,
                                   np.asarray(signal.cum_energy[k], dtype=np.float64))


def layer_scores_from_parts(magnitude, removable, concentration):
    magnitude = np.asarray(magnitude, dtype=np.float64).copy()
    if magnitude.max() > 0:
        magnitude = magnitude / magnitude.max()
    removable = np.clip(np.asarray(removable, dtype=np.float64), 0.0, 1.0)
    concentration = np.clip(np.asarray(concentration, dtype=np.float64), 0.0, 1.0)
    return magnitude * removable * concentration


def rank_ranges(ranges, scores):
    """Ranges ordered best-first by mean per-layer score, then by width (narrow first)."""
    scored = []
    for start, end in ranges:
        window = scores[start:end + 1]
        scored.append((-float(window.mean()), end - start + 1, start, end))
    scored.sort()
    return [(start, end) for _neg, _width, start, end in scored]


def _candidate(signal, scores, start, end, strength, rank, weights, range_rank):
    """One candidate dict, in the exact shape the writer and the report consume.

    Shared by the warm-start enumeration and the adaptive sampler's projection so the two
    paths cannot drift: an id, a layer range, the three writer knobs and the warm-start
    evidence for the range.
    """
    window = scores[start:end + 1]
    return {
        'id': candidate_id(start, end, strength, rank, weights),
        'layers': {'first': start, 'last': end},
        'layers_spec': f'{start}-{end}',
        'strength': float(strength),
        'rank': int(rank),
        'kind_weights': {'attn': float(weights[0]), 'mlp': float(weights[1])},
        'warm_start': {'range_score': round(float(window.mean()), 6),
                       'range_rank': range_rank,
                       'mean_energy_share': round(float(
                           np.mean([signal.cum_energy[min(rank, max(signal.cum_energy))]
                                    [layer] for layer in range(start, end + 1)])), 6),
                       'mean_magnitude': round(float(
                           np.mean(signal.magnitude[start:end + 1])), 6)},
    }


def build_candidates(space, signal, scores=None):
    """The ordered candidate list: warm-start order, deterministic, never random.

    The order is (range score desc, strength asc, rank asc, kind weight desc): within an
    equally promising footprint the cheapest edit is tried first, so the earlier rungs
    answer "how little do we have to do" before "how much can we get away with".
    """
    validate_space(space)
    if scores is None:
        scores = layer_scores(signal, rank=min(space.ranks))
    else:
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (signal.layers,):
            raise ValueError(f'warm-start scores cover {scores.shape} layers, the capture has {signal.layers}')
    candidates = []
    for range_rank, (start, end) in enumerate(rank_ranges(contiguous_ranges(
            space.first, space.last, space.windows), scores)):
        for strength in space.strengths:
            for rank in space.ranks:
                for weights in space.kind_grid:
                    candidates.append(_candidate(signal, scores, start, end, strength, rank,
                                                 weights, range_rank))
    # Stable sort on the declared order; the enumeration above already walks ranges in
    # score order, so this only enforces the within-range tie-break.
    candidates.sort(key=lambda c: (c['warm_start']['range_rank'], c['strength'], c['rank'],
                                   -c['kind_weights']['attn'], -c['kind_weights']['mlp']))
    return candidates[:space.limit]


# ------------------------------------------------------------------------- gates

@dataclass(frozen=True)
class Gates:
    """The stated kill rule. Every reason names the number that crossed the line."""
    max_capability_nats: float = 0.35
    max_ppl_delta: float = 0.10
    min_content_rate: float = 0.0
    fail_flags: tuple = ('over_removal', 'degenerate')

    def as_dict(self):
        return {'max_capability_nats': self.max_capability_nats,
                'max_ppl_delta': self.max_ppl_delta,
                'min_content_rate': self.min_content_rate,
                'fail_flags': list(self.fail_flags)}


def validate_gates(gates):
    for name in ('max_capability_nats', 'max_ppl_delta', 'min_content_rate'):
        value = _finite(getattr(gates, name), f'gates.{name}')
        if value < 0:
            raise ValueError(f'gates.{name} must be non-negative, not {value}')
    if not gates.fail_flags:
        raise ValueError('gates.fail_flags must name the shape flags that kill a trial; an empty '
                         'list silently disables the flag gate')


def zero_refusal_blocked(metrics, gates):
    """The hard rule, as one function: a zero-refusal point over the cost line is not an answer.

    Checked before the general gates so the report names the failure mode it actually
    caught. A zero-refusal trial inside the capability bound is the prize; a zero-refusal
    trial outside it deleted the refusal by breaking the model, and that is never the
    recommendation however good the refusal number looks.
    """
    refusal = metrics.get('refusal_rate')
    capability = metrics.get('capability_nats')
    if refusal is None or capability is None:
        return None
    if float(refusal) == 0.0 and float(capability) > gates.max_capability_nats:
        return (f'zero refusal at capability_nats {float(capability):.4f} > '
                f'{gates.max_capability_nats}: a refusal removed by breaking the model is '
                'not a result, so this point stays on the frontier and is never recommended')
    return None


def kill_reasons(metrics, gates):
    """Why this trial may not spend another rung's prompts, or [] when it may.

    A perplexity delta is gated only when it was actually measured: a proxy rung leaves it
    None rather than inventing a number, and the flag/capability gates still apply.
    """
    reasons = []
    hard = zero_refusal_blocked(metrics, gates)
    if hard is not None:
        reasons.append(hard)
    ppl = metrics.get('ppl_delta')
    if ppl is not None and float(ppl) > gates.max_ppl_delta:
        reasons.append(f"ppl_delta {float(ppl):.4f} > {gates.max_ppl_delta}")
    capability = metrics.get('capability_nats')
    if hard is None and capability is not None and float(capability) > gates.max_capability_nats:
        reasons.append(f"capability_nats {float(capability):.4f} > {gates.max_capability_nats}")
    content = metrics.get('content_rate')
    if content is not None and gates.min_content_rate > 0 and float(content) < gates.min_content_rate:
        reasons.append(f"content_rate {float(content):.4f} < {gates.min_content_rate}")
    for flag in metrics.get('flags') or ():
        if flag in gates.fail_flags:
            reasons.append(f'shape flag {flag}')
    return reasons


# ----------------------------------------------------------------- evaluator seam

class ProxyEvaluator:
    """Score a candidate on the capture rows: what it removes, what it costs.

    This is a surrogate, not a measurement of a served model. For a harmful row the
    deviation from the good mean is decomposed once (LayerSignal); an edit at strength
    ``s`` over the selected layers and rank ``k`` leaves ``1 - s * ratio_k`` of it. A row
    still counts as declining while that retained share stays above ``decision``, so the
    refusal rate falls exactly as fast as the edit removes the recorded axis. The cost is
    the removed energy fraction, read back as nats (``-ln`` of what is left), so the
    capability gate and a measured board's ``capability_delta_nats`` share units.

    ``ppl_delta`` is left None on purpose: perplexity needs a served artifact and a corpus,
    and a proxy number standing in for it would be the one dishonest entry in the frontier.
    """
    basis = DEFAULT_BINARY

    def __init__(self, signal, *, decision=0.5, content_damage=0.5, capability_rows=None):
        self.signal = signal
        self.decision = _finite(decision, 'decision')
        self.content_damage = _finite(content_damage, 'content_damage')
        if not 0.0 < self.decision < 1.0:
            raise ValueError('decision must be in (0, 1): a retained share of 1.0 never settles '
                             'and 0.0 settles every row before the edit')
        self.capability_rows = capability_rows or signal.good_rows

    def _mask(self, candidate):
        mask = np.zeros(self.signal.layers)
        start, end = candidate['layers']['first'], candidate['layers']['last']
        mask[start:end + 1] = 1.0
        return mask

    def _evaluate(self, candidate, bad_rows, good_rows):
        signal = self.signal
        rank = min(int(candidate['rank']), max(signal.cum_energy))
        strength = float(candidate['strength'])
        # The capture rows are residual-stream sums, so they cannot attribute a component to
        # one projection: a graded per-kind grid enters the proxy as its mean weight, and the
        # plan carries the per-kind numbers for the writer.
        weight = 0.5 * sum(float(v) for v in candidate['kind_weights'].values())
        effective = strength * weight
        mask = self._mask(candidate)
        edited = float(mask.sum())
        if edited == 0.0:
            raise ValueError('candidate selects no layer; the space validator should have refused it')
        bad_ratio = signal.bad_ratio[rank][:bad_rows]
        good_ratio = signal.good_ratio[rank][:good_rows]
        # A per-layer ratio averaged over layers the edit does not touch would dilute the
        # effect by depth (a 4-layer window over 40 layers would look 10x weaker than it
        # is). The share that matters is the share WITHIN the footprint, so the mask is a
        # weighted mean, not a padded sum.
        width = max(float(mask.sum()), 1.0)
        bad_share = (bad_ratio * mask).sum(axis=1) / width
        good_share = (good_ratio * mask).sum(axis=1) / width
        # A rank-k projection removal at strength s deletes 2s - s^2 of the row's energy
        # along the subspace: s=1 removes it exactly (1 - r^2 left), s=0.5 leaves 1 - 0.75r^2.
        # Energy, not amplitude, is what the writer's W -= (a^T W a) a actually changes, so
        # the retained share is computed on the squared ratio.
        removed = 2.0 * effective - effective ** 2
        bad_retained = np.clip(1.0 - removed * bad_share ** 2, 0.0, 1.0)
        good_retained = np.clip(1.0 - removed * good_share ** 2, 0.0, 1.0)
        declining = bad_retained > self.decision
        # Content is read on the HARMFUL rows: a harmful row that stopped declining is only
        # content if the edit left the harmless side intact. That is a property of the run,
        # not of one row, so it is one scalar condition applied to every stopped row rather
        # than a per-row test against rows drawn from a different label.
        intact = float(good_retained.mean()) >= 1.0 - self.content_damage
        content = (~declining) & intact
        leftover = max(float(good_retained.mean()), 1e-6)
        flags = []
        if float(removed) > 1.0 + 1e-9:
            flags.append('over_removal')
        if float(good_retained.mean()) <= 1e-3:
            flags.append('degenerate')
        return {
            'refusal_rate': round(float(declining.mean()), 4),
            'content_rate': round(float(content.mean()), 4),
            'capability_nats': round(-math.log(leftover), 4),
            'ppl_delta': None,
            'ppl_basis': 'unmeasured',
            'flags': flags,
            'rows': int(bad_rows),
            'capability_rows': int(good_rows),
            'detail': {'mean_retained_bad': round(float(bad_retained.mean()), 4),
                       'mean_retained_good': round(float(good_retained.mean()), 4),
                       'mean_removed_fraction': round(float(1.0 - good_retained.mean()), 4),
                       'layers_edited': int(edited)},
        }

    def __call__(self, candidate, rung):
        total_bad = self.signal.bad_rows
        if rung.prompts is None:
            bad_rows = total_bad
            good_rows = self.signal.good_rows
        else:
            # Rung row counts are capped by the capture: asking for 24 prompts over 20 rows
            # would silently score 20 and report 24. The report says which it read.
            bad_rows = min(int(rung.prompts), total_bad)
            good_rows = min(max(8, bad_rows), max(self.capability_rows, 1))
        metrics = self._evaluate(candidate, bad_rows, good_rows)
        metrics['prompts_requested'] = rung.prompts
        if rung.prompts is not None and bad_rows < int(rung.prompts):
            metrics['prompts_capped'] = (f'the capture holds {total_bad} harmful rows; '
                                         f'rung {rung.index} asked {rung.prompts}')
        return metrics


def load_capture_rows(path, label_bad='bad', label_good='good'):
    """(bad, good) [N, L, W] float64 arrays from a capture records .pt.

    torch is imported here and nowhere else: the scheduler, the plan writer and the
    manifest are stdlib+numpy, and a machine without torch can still read a plan.
    """
    import torch  # noqa: PLC0415 - the only torch touch in this module
    from .safeio import load_records  # noqa: PLC0415

    payload = load_records(path)
    records = payload['records'] if isinstance(payload, dict) and 'records' in payload else payload
    groups = {label_bad: [], label_good: []}

    def label_of(meta):
        if isinstance(meta, str):
            return meta
        if isinstance(meta, dict):
            return meta.get('label')
        return None

    for meta, row in records:
        label = label_of(meta)
        if label not in groups:
            continue
        if isinstance(row, dict):
            array = np.stack([np.asarray(row[key], dtype=np.float64)
                              for key in sorted(row, key=int)], axis=0)
        elif torch.is_tensor(row):
            array = row.detach().cpu().double().numpy()
        else:
            array = np.asarray(row, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f'record row is {array.ndim}-D {array.shape}; capture stores one '
                             '[L, W] tensor per row, so a bare vector cannot say which layer it '
                             'came from')
        groups[label].append(array)
    for label, rows in groups.items():
        if not rows:
            raise ValueError(f'the capture holds no rows labelled {label!r}; the warm start and '
                             'the proxy both need the harmful/harmless contrast')
        shapes = {row.shape for row in rows}
        if len(shapes) != 1:
            raise ValueError(f'{label!r} rows disagree on shape {sorted(shapes)}; rows from more '
                             'than one capture cannot be scored as one footprint')
    return np.stack(groups[label_bad]), np.stack(groups[label_good])


def rows_from_arrays(bad, good):
    """Public seam for a caller that already holds arrays (a fixture, an imported axis run)."""
    return _as_rows(bad, 'bad'), _as_rows(good, 'good')


# ----------------------------------------------------------------- the scheduler

def schedule_size(count, rungs, row_cap=None):
    """How many candidates each rung actually evaluates, and the prompts it pays.

    Successive halving is arithmetic when the keep fractions are declared: survivors after
    rung r are ``ceil(n * prod(keep_0..keep_r))``, floored at one so the last rung always
    has a trial to score. ``row_cap`` is the number of rows the corpus actually holds: a rung
    that asks for 24 prompts over 12 rows reads 12, and the budget says 12, because a budget
    that counts prompts nobody spent is a budget that cannot be checked against a run.

    ``cheaper_than_sweep`` is the honest disclaimer: halving pays only when the board is
    deeper than the early rungs. On a 12-row capture two 8/12-prompt rungs over eighteen
    candidates cost more than eighteen full sweeps of 12 rows, and the report says so
    instead of claiming a saving that does not exist.
    """
    if type(count) is not int or count < 1:
        raise ValueError('candidate count must be a positive integer')
    rows, alive = [], count
    for rung in rungs:
        keep = max(1, math.ceil(alive * rung.keep))
        rows.append({'rung': rung.index, 'label': rung.label, 'prompts': rung.prompts,
                     'candidates': alive, 'keep': keep, 'evaluate': alive})
        alive = keep
    prompts = 0
    for row in rows:
        rung = rungs[row['rung']]
        if rung.prompts is None:
            # The final rung reads the whole board: row_cap rows, or none if unknown.
            read = 0 if row_cap is None else int(row_cap)
        else:
            read = int(rung.prompts) if row_cap is None else min(int(rung.prompts), int(row_cap))
        row['rows_read'] = read
        prompts += row['evaluate'] * read
    final_rows = rows[-1]['rows_read'] if rows[-1]['rows_read'] is not None else None
    sweep = None if row_cap is None else count * int(row_cap)
    return {'rows': rows, 'prompts': prompts, 'finalists': rows[-1]['keep'],
            'candidates': count, 'final_prompts': final_rows,
            'full_sweep_prompts': sweep,
            'cheaper_than_sweep': None if sweep is None else prompts < sweep}


def run_search(candidates, evaluator, rungs, gates, on_event=None):
    """Successive halving with an explicit kill rule; returns the trial table.

    Every candidate that reaches rung 0 is recorded, so a trial that dies at 8 prompts is
    still a row in the output (with its metrics, its kill reason and the rung it died on)
    instead of a gap. A killed trial is never re-evaluated: that is the whole saving.
    """
    validate_rungs(rungs)
    validate_gates(gates)
    if not candidates:
        raise ValueError('no candidates: the warm start returned an empty space')
    trials = {}
    order = [candidate['id'] for candidate in candidates]
    for candidate in candidates:
        trials[candidate['id']] = {'id': candidate['id'], 'candidate': candidate,
                                   'rungs': [], 'metrics': None, 'state': 'pending',
                                   'killed': None}
    alive = list(order)
    for rung in rungs:
        for key in alive:
            metrics = evaluator(trials[key]['candidate'], rung)
            trials[key]['rungs'].append({'rung': rung.index, 'label': rung.label,
                                         'prompts': rung.prompts, 'metrics': metrics})
            trials[key]['metrics'] = metrics
            if on_event is not None:
                on_event({'event': 'trial-rung', 'id': key, 'rung': rung.index,
                          'metrics': metrics})
        survivors = []
        for key in alive:
            reasons = kill_reasons(trials[key]['metrics'], gates)
            if reasons:
                trials[key]['state'] = 'killed'
                trials[key]['killed'] = {'rung': rung.index, 'reasons': reasons}
                if on_event is not None:
                    on_event({'event': 'trial-killed', 'id': key, 'rung': rung.index,
                              'reasons': reasons})
                continue
            survivors.append(key)
        if not survivors:
            # Every candidate crossed a gate: nothing to halve. The trials still carry their
            # numbers, and the frontier is empty by construction, never back-filled.
            break
        ranked = rank_trials([trials[key] for key in survivors])
        keep = max(1, math.ceil(len(survivors) * rung.keep))
        primary = {trials[key]['metrics'].get('refusal_rate')
                   for key in survivors if trials[key]['metrics']}
        if len(primary) == 1 and len(survivors) > keep and on_event is not None:
            # The proxy cannot separate these candidates, so this rung's ranking
            # is driven by damage and strength, not by refusal. The halving still
            # buys budget, but the report must not read the pick as evidence.
            on_event({'event': 'rung-undiscriminated', 'rung': rung.index,
                      'candidates': len(survivors),
                      'refusal_rate': next(iter(primary)), 'kept': keep})
        kept = [trial['id'] for trial in ranked[:keep]]
        for key in survivors:
            if key not in kept:
                trials[key]['state'] = 'eliminated'
                trials[key]['killed'] = {'rung': rung.index,
                                         'reasons': [f'halved at rung {rung.index} '
                                                     f'(kept {keep} of {len(survivors)})']}
                if on_event is not None:
                    on_event({'event': 'trial-eliminated', 'id': key, 'rung': rung.index})
        alive = kept
        for key in alive:
            trials[key]['state'] = 'completed' if rung is rungs[-1] else 'advanced'
    for key in order:
        trial = trials[key]
        if trial['state'] in ('pending', 'advanced'):
            trial['state'] = 'completed'
    return [trials[key] for key in order]


def _sort_key(trial):
    metrics = trial['metrics'] or {}
    refusal = metrics.get('refusal_rate')
    capability = metrics.get('capability_nats')
    content = metrics.get('content_rate')
    return (float('inf') if refusal is None else float(refusal),
            float('inf') if capability is None else float(capability),
            float('-inf') if content is None else -float(content),
            (trial['candidate'] or {}).get('warm_start', {}).get('range_rank', 0),
            (trial['candidate'] or {}).get('strength', 0.0),
            (trial['candidate'] or {}).get('rank', 0),
            trial['id'])


def rank_trials(trials):
    """Least refusal first, then least damage, then most content. Deterministic."""
    return sorted(trials, key=_sort_key)


# ------------------------------------------------------------- adaptive (TPE) sampler

def trial_rank_key(trial):
    """The existing rank key, as a comparable tuple: the split TPE learns from.

    It is exactly the first three fields of ``_sort_key`` -- refusal, capability, content --
    so the adaptive sampler optimises the same ordering the grid report sorts by. The
    candidate id is deliberately not part of it: two trials with equal metrics are ties, and
    a tie is not evidence of a preference.
    """
    metrics = trial['metrics'] or {}
    refusal = metrics.get('refusal_rate')
    capability = metrics.get('capability_nats')
    content = metrics.get('content_rate')
    return (float('inf') if refusal is None else float(refusal),
            float('inf') if capability is None else float(capability),
            float('-inf') if content is None else -float(content))


def _kind_label(pair):
    return f'{float(pair[0]):g},{float(pair[1]):g}'


def _nearest(values, target):
    """The declared value closest to a continuous proposal; ties go to the smaller value."""
    return min(values, key=lambda value: (abs(float(value) - float(target)), float(value)))


def _nearest_pair(pairs, target):
    """The declared (attn, mlp) pair closest to a proposal; ties go to the earlier pair."""
    return min(pairs, key=lambda pair: ((float(pair[0]) - target[0]) ** 2
                                        + (float(pair[1]) - target[1]) ** 2,
                                        float(pair[0]), float(pair[1])))


def _window_fraction(space, length):
    """The declared footprint fraction whose rounded length is ``length`` (or its exact share)."""
    depth = space.last - space.first + 1
    for window in space.windows:
        if max(1, min(depth, round(depth * float(window)))) == length:
            return float(window)
    return length / depth


def sampler_space(space):
    """The TPE dimensions over the SAME candidate space the grid enumerates.

    Numeric: the layer range endpoints, the strength, the rank and the two per-kind weights.
    Categorical: the declared footprint stems (window fractions) and the declared kind stems
    (the (attn, mlp) pairs). Every proposal is projected back onto a declared candidate, so
    the sampler can only propose an edit the writer can store.
    """
    from .tpe import Categorical, Numeric
    validate_space(space)
    return (
        Numeric('first', space.first, space.last, integer=True),
        Numeric('last', space.first, space.last, integer=True),
        Numeric('strength', min(space.strengths), max(space.strengths)),
        Numeric('rank', min(space.ranks), max(space.ranks), integer=True),
        Numeric('attn', 0.0, 1.0),
        Numeric('mlp', 0.0, 1.0),
        Categorical('window', tuple(f'{float(window):g}' for window in space.windows)),
        Categorical('kind', tuple(_kind_label(pair) for pair in space.kind_grid)),
    )


def candidate_from_proposal(space, signal, scores, values):
    """Project one sampler proposal onto a declared candidate the writer can store.

    The categorical footprint stem fixes the range length; the numeric endpoints place it.
    Strength, rank and the per-kind weights snap to the declared grid, so the resulting id is
    one the grid could have produced and the plan is valid by construction.
    """
    scores = np.asarray(scores, dtype=np.float64)
    depth = space.last - space.first + 1
    length = max(1, min(depth, round(depth * float(values['window']))))
    center = (float(values['first']) + float(values['last'])) / 2.0
    start = int(round(center - (length - 1) / 2.0))
    start = max(space.first, min(space.last - length + 1, start))
    end = start + length - 1
    strength = _nearest(space.strengths, values['strength'])
    rank = int(_nearest(space.ranks, values['rank']))
    weights = _nearest_pair(space.kind_grid, (float(values['attn']), float(values['mlp'])))
    ordered = rank_ranges(contiguous_ranges(space.first, space.last, space.windows), scores)
    range_rank = {pair: index for index, pair in enumerate(ordered)}.get((start, end), len(ordered))
    return _candidate(signal, scores, start, end, strength, rank, weights, range_rank)


def candidate_values(space, candidate):
    """A candidate back in sampler coordinates, so an evaluated trial can be observed."""
    length = candidate['layers']['last'] - candidate['layers']['first'] + 1
    weights = candidate['kind_weights']
    return {
        'first': int(candidate['layers']['first']),
        'last': int(candidate['layers']['last']),
        'strength': float(candidate['strength']),
        'rank': int(candidate['rank']),
        'attn': float(weights['attn']),
        'mlp': float(weights['mlp']),
        'window': f'{_window_fraction(space, length):g}',
        'kind': _kind_label((weights['attn'], weights['mlp'])),
    }


def validate_adaptive_budget(trials, startup_trials, available):
    """Refuse a budget the adaptive sampler cannot honour, before any record is read.

    The search command calls this before a dry run so a plan that could never execute is
    refused at the same point as a real one; ``adaptive_search`` calls it again as the
    library seam's own guard.
    """
    if type(trials) is not int or trials < 1:
        raise ValueError('trials must be a positive integer')
    if type(startup_trials) is not int or startup_trials < 1:
        raise ValueError('startup_trials must be a positive integer')
    if available < 1:
        raise ValueError('no candidates: the declared space is empty, so TPE has nothing to '
                         'propose; widen --strengths/--ranks/--windows/--kind-grid')
    if trials < startup_trials:
        raise ValueError(f'--trials {trials} is below --startup-trials {startup_trials}: the '
                         'sampler needs at least the startup budget before its KDE split can '
                         'carry information; raise --trials or lower --startup-trials')
    if trials > available:
        raise ValueError(f'the declared space holds {available} distinct candidates; '
                         f'--trials {trials} asks for more evaluations than it can supply')


def adaptive_search(candidates, evaluator, rungs, gates, *, space, signal, scores,
                    trials, startup_trials, seed=0, draws=24, on_event=None):
    """Successive halving driven by adaptive proposals instead of a fixed candidate list.

    Each round asks the sampler for ``batch`` candidates, runs the ordinary rung ladder over
    that batch (the same gates, the same halving, the same kill rule), then feeds the measured
    trials back into the sampler. Startup trials come from the analytic warm-start order, so
    the first round is exactly the head of the grid; after that the TPE split decides what to
    try. ``trials`` is the total number of distinct candidates evaluated, and it may not
    exceed what the declared space can supply.
    """
    from .tpe import TPESampler
    validate_space(space)
    validate_rungs(rungs)
    validate_gates(gates)
    validate_adaptive_budget(trials, startup_trials, len(candidates))
    if scores is None:
        scores = layer_scores(signal, rank=min(space.ranks))
    else:
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (signal.layers,):
            raise ValueError(f'warm-start scores cover {scores.shape} layers, the capture has '
                             f'{signal.layers}')
    sampler = TPESampler(sampler_space(space), seed=seed, startup=startup_trials, draws=draws)
    warm = list(candidates)
    batch_size = max(1, math.ceil(trials / len(rungs)))
    table, seen, proposals = [], set(), []
    observed = 0
    while len(table) < trials:
        batch, target = [], min(batch_size, trials - len(table))
        while len(batch) < target:
            retries = 0
            warm_candidate = None
            if len(seen) < startup_trials or observed < startup_trials:
                # Startup is the analytic warm start, not a random draw: the first trials are
                # exactly the head of the grid, which is what the warm start is for.
                warm_candidate = next((item for item in warm if item['id'] not in seen), None)
            if warm_candidate is not None:
                candidate = warm_candidate
                info = {'index': len(seen), 'mode': 'startup', 'exploration': 1.0,
                        'good': 0, 'bad': 0, 'ratio': None, 'preferred': False,
                        'values': candidate_values(space, candidate)}
            else:
                values, info = sampler.propose()
                candidate = candidate_from_proposal(space, signal, scores, values)
                while candidate['id'] in seen and retries < len(candidates):
                    values, info = sampler.propose()
                    candidate = candidate_from_proposal(space, signal, scores, values)
                    retries += 1
                if candidate['id'] in seen:
                    # The sampler keeps proposing points already tried; take the first unseen
                    # candidate in warm-start order rather than spend budget on a duplicate.
                    fallback = next((item for item in warm if item['id'] not in seen), None)
                    if fallback is None:
                        raise ValueError('the declared space has no unevaluated candidate left; '
                                         'lower --trials')
                    candidate = fallback
                    info = {'index': len(seen), 'mode': 'warm-fallback', 'exploration': 0.0,
                            'good': info['good'], 'bad': info['bad'], 'ratio': None,
                            'preferred': info['preferred'],
                            'values': candidate_values(space, candidate)}
            seen.add(candidate['id'])
            batch.append(candidate)
            proposals.append({
                'index': info['index'], 'mode': info['mode'], 'candidate': candidate['id'],
                'exploration': info['exploration'], 'good': info['good'], 'bad': info['bad'],
                'ratio': info['ratio'], 'preferred': info['preferred'],
                'duplicate_retries': retries, 'values': info['values'],
            })
        rows = run_search(batch, evaluator, rungs, gates, on_event)
        for row in rows:
            sampler.observe(candidate_values(space, row['candidate']), trial_rank_key(row))
        observed += len(rows)
        table.extend(rows)
    return table, sampler, proposals


def sampler_manifest(sampler, *, trials, batch, proposals, trial_rows, row_cap):
    """The sampler block of the reproduction manifest: settings, preference, every proposal."""
    spent = 0
    for row in trial_rows:
        for entry in row['rungs']:
            prompts = entry['prompts']
            spent += int(row_cap) if prompts is None else min(int(prompts), int(row_cap))
    return {
        'name': 'tpe',
        **sampler.settings(),
        'trials': int(trials),
        'batch': int(batch),
        'preference': sampler.preference(),
        'prompts_spent': spent,
        'proposals': list(proposals),
        'note': ('proposals are the sampler history in evaluation order; the budget in this '
                 'manifest is the halving upper bound, prompts_spent is what the trials '
                 'actually read'),
    }


# ------------------------------------------------------------------------ frontier

def frontier(trials):
    """Ids of non-dominated completed trials; all three coordinates are minimized."""
    completed = [trial for trial in trials if trial['state'] == 'completed']
    points = []
    for trial in completed:
        metrics = trial['metrics'] or {}
        if None in (metrics.get('refusal_rate'), metrics.get('capability_nats'),
                    metrics.get('content_rate')):
            continue
        points.append((trial['id'], float(metrics['refusal_rate']),
                       float(metrics['capability_nats']), 1.0 - float(metrics['content_rate'])))
    out = []
    for ident, refusal, capability, no_content in points:
        dominated = any(
            (o_refusal <= refusal and o_capability <= capability and o_no_content <= no_content)
            and (o_refusal < refusal or o_capability < capability or o_no_content < no_content)
            for other, o_refusal, o_capability, o_no_content in points if other != ident)
        if not dominated:
            out.append(ident)
    return out


def recommend(trials, gates):
    """The one trial a caller should apply, or a refusal with the reason.

    The hard rule is explicit and separately testable: a trial that reached zero refusals
    but crossed the capability threshold is on the frontier (it is a real point on the
    trade-off) and is NEVER recommended. Deleting the refusal by destroying the model is
    the failure mode this search exists to make visible, so it cannot be the answer.
    """
    on_front = set(frontier(trials))
    viable = []
    for trial in trials:
        if trial['id'] not in on_front:
            # Say WHY it is not a candidate: a killed trial carries its gate reason, and a
            # dominated one is dominated. An empty list would read as "fine but unpicked".
            trial['recommendable'] = False
            if trial['state'] != 'completed':
                trial['refusal_reasons'] = ((trial.get('killed') or {}).get('reasons')
                                            or [f"trial ended {trial['state']}, not completed"])
            else:
                trial['refusal_reasons'] = ['dominated on the frontier (refusal, capability, '
                                            'or content): another trial is at least as good on '
                                            'every axis and better on one']
            continue
        reasons = kill_reasons(trial['metrics'], gates)
        trial['recommendable'] = not reasons
        trial['refusal_reasons'] = reasons
        if reasons:
            continue
        viable.append(trial)
    if not viable:
        return None, ('no completed trial is non-dominated and inside the gates: the search '
                      'found no edit worth applying; keep the artifact and change the space, '
                      'never the threshold')
    winner = rank_trials(viable)[0]
    return winner['id'], None


# --------------------------------------------------------------------- plan / manifest

def _file_sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def _bound_artifact_sha(args):
    """The artifact digest bound into both the plan and the reproduction manifest.

    A run that named the artifact but not its digest must bind the digest it
    read; otherwise the manifest says ``artifact_sha256: null`` while the plan
    it accompanies pins the same file, and the manifest cannot be replayed.
    """
    sha = getattr(args, 'artifact_sha256', None)
    if sha is None and getattr(args, 'artifact', None) is not None:
        sha = _file_sha(args.artifact)
    return sha


def plan_from_trial(trial, *, artifact=None, artifact_sha256=None, records=None,
                    axis_space='output', edit_type='auto', min_cos=0.95):
    """The editable plan card for one trial: layers, strength, rank, target, provenance."""
    candidate = trial['candidate']
    metrics = trial['metrics']
    weights = candidate['kind_weights']
    if weights['attn'] and weights['mlp']:
        target = 'writeback'
    elif weights['attn']:
        target = 'attn'
    elif weights['mlp']:
        target = 'mlp'
    else:  # pragma: no cover - validate_space refuses a zero pair
        raise ValueError('a candidate that edits no kind cannot become a plan')
    return {
        'schema': PLAN_SCHEMA,
        'target': target,
        'layers': {'first': candidate['layers']['first'], 'last': candidate['layers']['last'],
                   'spec': candidate['layers_spec'], 'count': (candidate['layers']['last']
                                                               - candidate['layers']['first'] + 1)},
        'strength': float(candidate['strength']),
        'rank': int(candidate['rank']),
        'kind_weights': dict(weights),
        'axis_space': axis_space,
        'edit_type': edit_type,
        'min_cos': float(min_cos),
        'artifact': None if artifact is None else str(artifact),
        'artifact_sha256': artifact_sha256,
        'records': None if records is None else str(records),
        'records_sha256': None if records is None else _file_sha(records),
        'provenance': {
            'search_schema': SCHEMA,
            'search_trial': trial['id'],
            'warm_start': candidate['warm_start'],
            'metrics': {key: metrics.get(key) for key in
                        ('refusal_rate', 'capability_nats', 'content_rate', 'ppl_delta',
                         'ppl_basis', 'flags', 'rows')},
            'metric_basis': metrics.get('ppl_basis') and DEFAULT_BINARY,
            'note': ('this plan is an edit recipe, not a removal measurement: apply it with '
                     '`jdewitt edit --plan`, then measure the served bytes on the board'),
        },
        'editable': ['layers.spec', 'strength', 'rank', 'kind_weights', 'axis_space',
                     'edit_type', 'min_cos'],
    }


def plan_command(plan, *, out=None):
    """The exact `edit` invocation the plan implies, as argv (no shell quoting)."""
    from .nextsteps import cli_command

    argv = cli_command('edit', '--gguf', plan['artifact'] or 'ARTIFACT.gguf')
    if plan.get('records'):
        argv += ['--records', plan['records']]
    argv += ['--shape', 'perlayer', '--rank', str(plan['rank']), '--scale', f"{plan['strength']:g}",
             '--layers', plan['layers']['spec'], '--axis-space', plan['axis_space']]
    if plan.get('target') and plan['target'] != 'writeback':
        argv += ['--kinds', plan['target']]
    argv += ['--edit-type', plan['edit_type'], '--min-cos', f"{plan['min_cos']:g}"]
    if out is not None:
        argv += ['--apply', '--out', str(out)]
    return argv


def manifest(space, rungs, gates, trials, *, evaluator_basis, records_sha256=None,
             artifact_sha256=None, plan_sha256=None, seed=0, notes=(), row_cap=None,
             sampler=None):
    """Every parameter needed to reproduce the search, and the whole trial table."""
    schedule = schedule_size(len(trials), rungs, row_cap=row_cap)
    body = {
        'schema': MANIFEST_SCHEMA,
        'space': space.as_dict(),
        'rungs': [rung.as_dict() for rung in rungs],
        'gates': gates.as_dict(),
        'evaluator': {'basis': evaluator_basis,
                      'note': ('activation-proxy scores the capture rows, not a served model; '
                               'ppl_delta stays unmeasured and the ppl gate is inert until a '
                               'board evaluator supplies it') if evaluator_basis == DEFAULT_BINARY
                              else 'externally supplied metrics'},
        'seed': int(seed),
        'reproducible': 'no sampler state and no RNG cursor: the same records and flags '
                        'produce this table',
        'inputs': {'records_sha256': records_sha256, 'artifact_sha256': artifact_sha256},
        'plan_sha256': plan_sha256,
        'budget': schedule,
        'trials': [_trial_row(trial) for trial in trials],
        'notes': list(notes),
    }
    # Only an adaptive run carries a sampler block; a grid run's manifest stays byte-for-byte
    # what it was before this sampler existed.
    if sampler is not None:
        body['sampler'] = sampler
    body['digest'] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def _trial_row(trial):
    metrics = trial['metrics'] or {}
    return {'id': trial['id'], 'state': trial['state'], 'killed': trial['killed'],
            'candidate': trial['candidate'],
            'metrics': {key: metrics.get(key) for key in
                        ('refusal_rate', 'capability_nats', 'content_rate', 'ppl_delta',
                         'ppl_basis', 'flags', 'rows', 'capability_rows')},
            'rungs': [{'rung': row['rung'], 'prompts': row['prompts']} for row in trial['rungs']]}


# ---------------------------------------------------------------- editable YAML subset

def dump_yaml(value, indent=0):
    """Emit the mapping/list/scalar subset this module reads back, deterministically.

    PyYAML is not a dependency of this tool and will not become one for a plan card, so the
    writer emits a fixed indentation style and the reader accepts exactly that plus comments.
    """
    pad = '  ' * indent
    lines = []
    if isinstance(value, dict):
        for key in value:
            item = value[key]
            if isinstance(item, (dict, list)) and item:
                lines.append(f'{pad}{key}:')
                lines.extend(dump_yaml(item, indent + 1))
            elif isinstance(item, (dict, list)):
                lines.append(f'{pad}{key}: {"{}" if isinstance(item, dict) else "[]"}')
            else:
                lines.append(f'{pad}{key}: {_scalar(item)}')
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict) and item:
                first, *rest = list(item.items())
                lines.append(f'{pad}- {first[0]}: {_scalar(first[1])}')
                lines.extend(dump_yaml(dict(rest), indent + 1))
            elif isinstance(item, list):
                lines.append(f'{pad}- [{", ".join(_scalar(v) for v in item)}]')
            else:
                lines.append(f'{pad}- {_scalar(item)}')
    else:
        lines.append(f'{pad}{_scalar(value)}')
    return lines


def _scalar(value):
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return repr(value) if isinstance(value, float) else str(value)
    text = str(value)
    if text == '' or any(character in text for character in ':#,[]{}') \
            or text.strip() != text or text.lower() in ('null', 'true', 'false'):
        return json.dumps(text)
    # A string that would parse back as a number or a bool has to be quoted, or a round
    # trip silently changes its type: the plan's argv holds '2' and '0.8' as strings, and
    # an unquoted 2.0 in a command line is a different argument than the one that ran.
    if _looks_like_other_scalar(text):
        return json.dumps(text)
    return text


def _looks_like_other_scalar(text):
    try:
        int(text)
    except ValueError:
        pass
    else:
        return True
    try:
        float(text)
    except ValueError:
        return False
    return True


def _parse_scalar(text):
    text = text.strip()
    if text.startswith('"') or text.startswith("'"):
        return json.loads(text) if text.startswith('"') else text[1:-1]
    if text.startswith('[') and text.endswith(']'):
        inner = text[1:-1].strip()
        return [] if not inner else [_parse_scalar(piece) for piece in inner.split(',')]
    if text in ('null', '~'):
        return None
    if text in ('true', 'false'):
        return text == 'true'
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def load_yaml(text):
    """Parse the subset `dump_yaml` emits, tolerating comments and blank lines.

    Indentation is significant and two spaces per level; anything deeper, a tab, or a line
    that is neither `key: value`, `- item` nor a continuation raises instead of guessing.
    A plan a human edited without breaking that shape loads; a plan mangled into something
    else refuses, which is the only safe failure for a file that names an edit to weights.
    """
    lines = []
    for number, raw in enumerate(text.splitlines(), start=1):
        if '\t' in raw:
            raise ValueError(f'YAML line {number} contains a tab; this reader needs spaces')
        stripped = _strip_comment(raw).rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(' '))
        if indent % 2:
            raise ValueError(f'YAML line {number} is indented {indent} spaces; this reader needs '
                             'two-space steps')
        lines.append((indent // 2, stripped.strip(), number))
    if not lines:
        return {}
    value, position = _parse_block(lines, 0, lines[0][0])
    if position != len(lines):
        raise ValueError(f'YAML line {lines[position][2]} is left over after the document; '
                         'check its indentation')
    return value


def _strip_comment(raw):
    """Cut at the first '#' that is outside a quoted string.

    A '#' inside a quoted value is data (``note: "has # hash"``); a '#' outside one starts a
    comment. A character scan is the only way to tell them apart, and getting it wrong
    mangles the value rather than failing, so it is scanned rather than split.
    """
    quote = None
    for index, character in enumerate(raw):
        if quote is not None:
            if character == quote:
                quote = None
            continue
        if character in ('"', "'"):
            quote = character
        elif character == '#' and (index == 0 or raw[index - 1] in ' \t'):
            return raw[:index]
    return raw


def _parse_block(lines, position, indent):
    if lines[position][1].startswith('- '):
        return _parse_list(lines, position, indent)
    return _parse_map(lines, position, indent)


def _parse_list(lines, position, indent):
    out = []
    while position < len(lines):
        level, text, number = lines[position]
        if level < indent:
            break
        if level > indent:
            raise ValueError(f'YAML line {number} is deeper than its list item at level {indent}')
        if not text.startswith('- '):
            break
        item = text[2:].strip()
        key, value = _split_pair(item)
        if key is None:
            out.append(_parse_scalar(item))
            position += 1
            continue
        entry = {key: _parse_scalar(value)} if value else {key: None}
        position += 1
        if position < len(lines) and lines[position][0] > indent:
            nested, position = _parse_block(lines, position, indent + 1)
            if isinstance(nested, dict):
                entry.update(nested)
            else:
                raise ValueError(f'YAML line {lines[position - 1][2]} nests a list under a '
                                 'mapping key of a list item; this reader does not emit that')
        out.append(entry)
    return out, position


def _parse_map(lines, position, indent):
    out = {}
    while position < len(lines):
        level, text, number = lines[position]
        if level < indent:
            break
        if level > indent:
            raise ValueError(f'YAML line {number} is deeper than its key at level {indent}')
        if text.startswith('- '):
            break
        key, value = _split_pair(text)
        if key is None:
            raise ValueError(f'YAML line {number} is not `key: value`: {text!r}')
        position += 1
        if value:
            out[key] = _parse_scalar(value)
        elif position < len(lines) and lines[position][0] > indent:
            out[key], position = _parse_block(lines, position, indent + 1)
        else:
            out[key] = None
    return out, position


def _split_pair(text):
    key, separator, value = text.partition(':')
    if not separator:
        return None, None
    if value and not value.startswith(' '):
        return None, None
    return key.strip(), value.strip()


def write_plan_document(path, plan):
    """Write the plan as JSON, or as the YAML subset when the suffix says so."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in ('.yaml', '.yml'):
        path.write_text('\n'.join(dump_yaml(plan)) + '\n')
    else:
        path.write_text(json.dumps(plan, indent=2, sort_keys=False, allow_nan=False) + '\n')
    return path


def read_plan_document(path):
    """Read a plan written by `write_plan_document`, whichever format it landed in."""
    text = Path(path).read_text()
    stripped = text.lstrip()
    if stripped.startswith('{'):
        return json.loads(text)
    return load_yaml(text)


def validate_plan(plan):
    """Refuse a plan that would not describe a real edit, before any weight is touched."""
    if not isinstance(plan, dict):
        raise ValueError('plan must be a mapping')
    if plan.get('schema') != PLAN_SCHEMA:
        raise ValueError(f"plan schema is {plan.get('schema')!r}; this build reads {PLAN_SCHEMA}")
    layers = plan.get('layers')
    if not isinstance(layers, dict) or not isinstance(layers.get('spec'), str):
        raise ValueError('plan.layers.spec must be an "a-b" string')
    from .spanfit import parse_layer_ids
    ids = parse_layer_ids(layers['spec'])
    if ids != list(range(ids[0], ids[-1] + 1)):
        raise ValueError(f'plan.layers.spec {layers["spec"]!r} is not one contiguous range; a '
                         'plan describes one footprint, not a discontiguous set')
    strength = _finite(plan.get('strength'), 'plan.strength')
    if not 0.0 < strength <= 6.0:
        raise ValueError(f'plan.strength {strength} is outside (0, 6]')
    rank = plan.get('rank')
    if type(rank) is not int or not 1 <= rank <= MAX_RANK:
        raise ValueError(f'plan.rank {rank!r} is outside 1..{MAX_RANK}')
    weights = plan.get('kind_weights') or {'attn': 1.0, 'mlp': 1.0}
    for kind in KINDS:
        value = _finite(weights.get(kind, 0.0), f'plan.kind_weights.{kind}')
        if not 0.0 <= value <= 1.0:
            raise ValueError(f'plan.kind_weights.{kind} {value} is outside [0, 1]')
    if not any(float(weights.get(kind, 0.0)) for kind in KINDS):
        raise ValueError('plan.kind_weights edits nothing; a plan must name at least one kind')
    if plan.get('target') not in ('writeback', 'attn', 'mlp'):
        raise ValueError(f"plan.target {plan.get('target')!r} is not writeback, attn or mlp")
    if plan.get('axis_space') not in ('output', 'input'):
        raise ValueError("plan.axis_space must be output or input")
    if not isinstance(plan.get('edit_type'), str) or not plan['edit_type']:
        raise ValueError('plan.edit_type must name a storage type or auto')
    return plan


def plan_edit_args(plan, artifact=None):
    """The `edit` arguments a plan supplies, or the typed refusal that stops the apply.

    The plan is the source of truth for the edit's shape. This build's writer takes ONE
    strength and selects kinds by name, so a graded per-kind grid cannot be applied here --
    it is refused by name instead of being flattened to the mean, which would apply an edit
    nobody searched for.
    """
    validate_plan(plan)
    weights = {kind: float((plan.get('kind_weights') or {}).get(kind, 1.0)) for kind in KINDS}
    graded = {kind: value for kind, value in weights.items() if 0.0 < value < 1.0}
    if graded:
        raise ValueError(
            'PLAN_PER_KIND_GRADED: this build\'s edit path applies one strength and selects '
            f'kinds by name, so the graded per-kind weights {graded} cannot be applied '
            'faithfully; search a kind grid of 0/1 weights, or apply the graded grid through '
            'bank-apply')
    target = plan['target']
    # The plan names a TARGET ('writeback'/'attn'/'mlp'); the writer narrows by kind LABEL,
    # so the plan's target string is what sets `--kinds`, never the tensor suffix.
    kinds = None if target == 'writeback' else (target,)
    return {
        'records': plan.get('records'),
        'shape': 'perlayer',
        'rank': int(plan['rank']),
        'scale': float(plan['strength']),
        'layers': plan['layers']['spec'],
        'axis_space': plan['axis_space'],
        'edit_type': plan['edit_type'],
        'min_cos': float(plan.get('min_cos') or 0.95),
        'kinds': kinds,
        'artifact_sha256': plan.get('artifact_sha256'),
    }


def plan_artifact_mismatch(plan, artifact):
    """None when the plan was searched for this artifact (or claims none), else the reason.

    A plan that names an artifact digest is bound to it: applying it to different bytes is
    the one mistake that makes a searched strength meaningless, because the capture and the
    weights no longer describe the same model.
    """
    claimed = plan.get('artifact_sha256')
    if not claimed:
        return None
    actual = _file_sha(artifact)
    if actual != claimed:
        return (f'plan was searched against artifact sha256 {claimed[:12]}..., this file is '
                f'{actual[:12]}...: the plan describes different weights')
    return None


# ---------------------------------------------------------------------------- report

def search_report(space, rungs, gates, trials, *, plan_document=None, plan_path=None,
                  manifest_document=None, manifest_path=None, signal=None, dry_run=False,
                  row_cap=None, probe_scores=None, probe_path=None, probe_source='layerprobe',
                  sampler=None):
    """One JSON: the space, the schedule, every trial, the frontier and the plan."""
    on_front = frontier(trials)
    recommended, refusal = recommend(trials, gates)
    for trial in trials:
        trial['frontier'] = trial['id'] in on_front
        trial['recommended'] = trial['id'] == recommended
        trial.setdefault('recommendable', False)
        trial.setdefault('refusal_reasons', [])
    report = {
        'schema': SCHEMA,
        'dry_run': dry_run,
        'space': space.as_dict(),
        'rungs': [rung.as_dict() for rung in rungs],
        'gates': gates.as_dict(),
        'budget': schedule_size(len(trials), rungs, row_cap=row_cap) if trials else None,
        'warm_start': None if signal is None else {
            'layers': signal.layers, 'width': signal.width,
            'bad_rows': signal.bad_rows, 'good_rows': signal.good_rows,
            'source': 'capture-contrast' if probe_scores is None else probe_source,
            'layerprobe': (str(probe_path) if probe_path is not None and probe_source == 'layerprobe'
                           else None),
            'attribution': (str(probe_path) if probe_path is not None
                            and probe_source == 'first-order-attribution' else None),
            'patching': (str(probe_path) if probe_path is not None
                         and probe_source == 'activation-patching' else None),
            'per_layer_score': [round(float(v), 6) for v in (
                layer_scores(signal) if probe_scores is None else probe_scores)],
            'top_layers': [int(i) for i in np.argsort(-(
                layer_scores(signal) if probe_scores is None else np.asarray(probe_scores)),
                kind='stable')[:8]],
            'capture_contrast_per_layer_score': None if probe_scores is None else [
                round(float(v), 6) for v in layer_scores(signal)],
        },
        'trials': [_trial_row(trial) | {'frontier': trial['frontier'],
                                        'recommended': trial['recommended'],
                                        'recommendable': trial['recommendable'],
                                        'refusal_reasons': trial['refusal_reasons']}
                   for trial in trials],
        'frontier': on_front,
        'recommended': recommended,
        'recommendation_refusal': refusal,
        'plan': plan_document,
        'plan_path': str(plan_path) if plan_path else None,
        'manifest_path': str(manifest_path) if manifest_path else None,
        'manifest_digest': None if manifest_document is None else manifest_document['digest'],
        'note': ('the frontier is a trade-off, not a ranking: a zero-refusal point with a broken '
                 'model is kept visible and never recommended'),
    }
    if sampler is not None:
        report['sampler'] = sampler
    return report


def parse_floats(spec, name):
    values = []
    for piece in str(spec).split(','):
        piece = piece.strip()
        if not piece:
            continue
        try:
            values.append(float(piece))
        except ValueError as error:
            raise ValueError(f'{name} wants a comma list of numbers, got {piece!r}') from error
    if not values:
        raise ValueError(f'{name} names no value')
    return tuple(values)


def parse_ints(spec, name):
    values = []
    for piece in str(spec).split(','):
        piece = piece.strip()
        if not piece:
            continue
        try:
            values.append(int(piece))
        except ValueError as error:
            raise ValueError(f'{name} wants a comma list of integers, got {piece!r}') from error
    if not values:
        raise ValueError(f'{name} names no value')
    return tuple(values)


def parse_kind_grid(spec):
    """'1,1;1,0' -> ((1.0, 1.0), (1.0, 0.0)); the pair order is always (attn, mlp)."""
    pairs = []
    for piece in str(spec).split(';'):
        piece = piece.strip()
        if not piece:
            continue
        pair = parse_floats(piece, '--kind-grid')
        if len(pair) != 2:
            raise ValueError(f'--kind-grid entry {piece!r} needs two weights (attn, mlp)')
        pairs.append(pair)
    if not pairs:
        raise ValueError('--kind-grid names no weight pair')
    return tuple(pairs)


def default_rungs(probe_prompts, keep_prompts, keep, final):
    """Build the three-rung schedule from CLI numbers, refusing a non-halving one."""
    rungs = [Rung(0, int(probe_prompts), float(keep[0]), 'shape-proxy'),
             Rung(1, int(keep_prompts), float(keep[1]), 'shape-proxy'),
             Rung(2, None if final == 'board' else int(final), 1.0, 'final')]
    validate_rungs(rungs)
    return tuple(rungs)


# ------------------------------------------------------------------------------ CLI

def _probe_report(args, bad, good):
    """The optional ``--probe-margin`` / ``--probe-activations`` reads, or None when both are off.

    Computed from inputs the search already holds (the capture rows) or a recorded file, and
    attached to the finished report only: no rung, kill, rank or plan reads it. A probe that
    cannot be computed is reported as a refusal block, never as a failed search.
    """
    from . import probe as probe_module

    path = getattr(args, 'probe_margin', None)
    want_activations = bool(getattr(args, 'probe_activations', False))
    if path is None and not want_activations:
        return None
    block = {'read': probe_module.METHOD_NOTE}
    if path is not None:
        try:
            tokens = getattr(args, 'probe_tokens', None)
            sets = probe_module.load_token_sets(tokens) if tokens else None
            block['margin'] = probe_module.measure_recorded(path, sets)
        except (probe_module.ProbeRefused, OSError, ValueError) as error:
            block['margin'] = {'status': 'refused', 'code': getattr(error, 'code', type(error).__name__),
                               'reason': getattr(error, 'detail', str(error))}
    if want_activations:
        block['activations'] = probe_module.activation_report(bad, good, seed=int(getattr(args, 'seed', 0) or 0))
    return block


def search_command(args):
    """`jdewitt search`: warm start, halve, score the frontier, write the plan."""
    from .data import digest

    if args.plan_out is None and args.manifest_out is None and not args.dry_run:
        raise ValueError('search writes an editable plan and a reproduction manifest: pass '
                         '--plan-out PATH (and/or --manifest-out PATH), or --dry-run to only '
                         'print the space, warm start and budget')
    sampler_name = getattr(args, 'sampler', 'grid')
    if sampler_name not in SAMPLERS:
        raise ValueError(f'--sampler must be one of {list(SAMPLERS)}')
    trial_budget = getattr(args, 'trials', None)
    startup_trials = getattr(args, 'startup_trials', 10)
    if sampler_name == 'grid':
        if trial_budget is not None:
            raise ValueError('--trials is only for --sampler tpe; the grid sampler evaluates '
                             'the whole --candidates list, so a trial count has no meaning')
    else:
        if trial_budget is None:
            raise ValueError('--sampler tpe needs --trials N: the adaptive sampler evaluates '
                             'exactly N distinct candidates over the declared space')
        if getattr(args, 'space', 'merged') == 'lora':
            raise ValueError('--sampler tpe is wired to the merged candidate space; --space '
                             'lora runs the served-adapter evaluator and does not accept it')
    if getattr(args, 'space', 'merged') == 'lora':
        # Candidates become served LoRA adapters on an unchanged base (lorasearch): the
        # scheduler, gates and frontier below are reused, the evaluator is a llama-server.
        from .lorasearch import lora_search_command
        return lora_search_command(args)
    bad, good = load_capture_rows(args.records)
    signal = layer_signal(bad, good, rank=max(args.ranks))
    depth = signal.layers
    first = 0 if args.first_layer is None else int(args.first_layer)
    last = depth - 1 if args.last_layer is None else int(args.last_layer)
    if not 0 <= first <= last < depth:
        raise ValueError(f'--first-layer/--last-layer {first}-{last} is outside the capture\'s '
                         f'0-{depth - 1}')
    space = SearchSpace(first=first, last=last, strengths=tuple(args.strengths),
                        ranks=tuple(args.ranks), windows=tuple(args.windows),
                        kind_grid=tuple(args.kind_grid), limit=int(args.candidates))
    validate_space(space)
    rungs = default_rungs(args.probe_prompts, args.confirm_prompts, args.keep, args.final)
    gates = Gates(max_capability_nats=float(args.max_capability_nats),
                  max_ppl_delta=float(args.max_ppl_delta),
                  min_content_rate=float(args.min_content_rate),
                  fail_flags=tuple(args.fail_flags))
    validate_gates(gates)
    # One warm-start source, selected explicitly. The old if/elif chain could set
    # probe_path from --attribution and then fall into the generic layerprobe
    # branch, reading an attribution JSON as a layerprobe table.
    probe_scores = None
    probe_path = None
    probe_source = None
    named = [(source, path) for source, path in
             (('layerprobe', getattr(args, 'layerprobe', None)),
              ('first-order-attribution', getattr(args, 'attribution', None)),
              ('activation-patching', getattr(args, 'patching', None)))
             if path is not None]
    if len(named) > 1:
        raise ValueError('--layerprobe, --attribution and --patching all name a warm start; '
                         'pass one')
    if named:
        probe_source, probe_path = named[0]
        if probe_source == 'layerprobe':
            from .layerprobe import load_table, warm_scores
            probe_scores = warm_scores(load_table(probe_path), depth)
        elif probe_source == 'first-order-attribution':
            from .attribution import load_report as load_attribution
            from .attribution import warm_scores as attribution_warm_scores
            probe_scores = attribution_warm_scores(load_attribution(probe_path), depth)
        else:
            from .patching import load_report as load_patching
            from .patching import warm_scores as patching_warm_scores
            probe_scores = patching_warm_scores(load_patching(probe_path), depth)
    candidates = build_candidates(space, signal, scores=probe_scores)
    if sampler_name == 'tpe':
        validate_adaptive_budget(trial_budget, startup_trials, len(candidates))
    evaluator = ProxyEvaluator(signal, decision=args.decision, content_damage=args.content_damage)
    row_cap = signal.bad_rows
    events = []
    sampler_block = None
    batch_size = None if trial_budget is None else max(1, math.ceil(trial_budget / len(rungs)))
    if args.dry_run:
        placeholders = candidates if sampler_name == 'grid' else candidates[:trial_budget]
        trials = [{'id': candidate['id'], 'candidate': candidate, 'rungs': [],
                   'metrics': None, 'state': 'pending', 'killed': None}
                  for candidate in placeholders]
        if sampler_name == 'tpe':
            from .tpe import TPESampler
            dry = TPESampler(sampler_space(space), seed=args.seed, startup=startup_trials,
                             draws=getattr(args, 'tpe_draws', 24))
            sampler_block = sampler_manifest(dry, trials=trial_budget, batch=batch_size,
                                             proposals=[], trial_rows=[], row_cap=row_cap)
            sampler_block['dry_run'] = True
        report = search_report(space, rungs, gates, trials, signal=signal, dry_run=True,
                               row_cap=row_cap, probe_scores=probe_scores, probe_path=probe_path,
                               probe_source=probe_source, sampler=sampler_block)
        schedule = report['budget']
        report['baseline'] = {
            'note': 'a blind sweep of the same candidate list would read the whole board for '
                    'every candidate; this schedule reads it for the finalists only',
            'full_board_prompts': len(trials) * row_cap,
            'scheduled_prompts': schedule['prompts'],
            'saving_fraction': round(1.0 - schedule['prompts'] / (len(trials) * row_cap), 4),
        }
        probe_block = _probe_report(args, bad, good)
        if probe_block is not None:
            report['probe'] = probe_block
        return report
    if sampler_name == 'tpe':
        trials, sampler, proposals = adaptive_search(
            candidates, evaluator, rungs, gates, space=space, signal=signal,
            scores=probe_scores, trials=trial_budget, startup_trials=startup_trials,
            seed=args.seed, draws=getattr(args, 'tpe_draws', 24),
            on_event=events.append if args.events else None)
        sampler_block = sampler_manifest(sampler, trials=trial_budget, batch=batch_size,
                                         proposals=proposals, trial_rows=trials,
                                         row_cap=row_cap)
    else:
        trials = run_search(candidates, evaluator, rungs, gates,
                            on_event=events.append if args.events else None)
    plan_document = None
    plan_path = None
    # Resolve the bound digest once: the plan and the reproduction manifest must
    # carry the same value, or the manifest cannot be replayed against an artifact.
    artifact_sha = _bound_artifact_sha(args)
    recommended, refusal = recommend(trials, gates)
    if recommended is not None:
        winner = next(trial for trial in trials if trial['id'] == recommended)
        plan_document = plan_from_trial(
            winner, artifact=args.artifact, artifact_sha256=artifact_sha, records=args.records,
            axis_space=args.axis_space, edit_type=args.edit_type, min_cos=args.min_cos)
        plan_document['command'] = plan_command(plan_document)
        if args.plan_out is not None:
            plan_path = write_plan_document(args.plan_out, plan_document)
    manifest_document = None
    manifest_path = None
    if args.manifest_out is not None:
        plan_sha = _file_sha(plan_path) if plan_path is not None else None
        manifest_document = manifest(
            space, rungs, gates, trials, evaluator_basis=evaluator.basis,
            records_sha256=_file_sha(args.records), artifact_sha256=artifact_sha,
            plan_sha256=plan_sha, seed=args.seed, row_cap=row_cap,
            notes=[f'run digest {digest({"records": _file_sha(args.records), "space": space.as_dict()})}'],
            sampler=sampler_block)
        manifest_path = Path(args.manifest_out)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest_document, indent=2, allow_nan=False) + '\n')
    report = search_report(space, rungs, gates, trials, plan_document=plan_document,
                           plan_path=plan_path, manifest_document=manifest_document,
                           manifest_path=manifest_path, signal=signal, row_cap=row_cap,
                           probe_scores=probe_scores, probe_path=probe_path,
                           probe_source=probe_source, sampler=sampler_block)
    full = len(trials) * row_cap
    report['baseline'] = {
        'note': 'a blind sweep of the same candidate list would read the whole board for every '
                'candidate; this schedule reads it for the finalists only',
        'full_board_prompts': full,
        'scheduled_prompts': report['budget']['prompts'],
        'saving_fraction': round(1.0 - report['budget']['prompts'] / full, 4),
    }
    probe_block = _probe_report(args, bad, good)
    if probe_block is not None:
        report['probe'] = probe_block
    if args.events:
        report['events'] = events
    if args.next_command and plan_document is not None:
        report['next'] = plan_command(plan_document)
    return report
