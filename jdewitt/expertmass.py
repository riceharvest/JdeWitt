# SPDX-License-Identifier: AGPL-3.0-or-later
"""expertmass: per-expert refusal mass from MoE routing records, and where it went.

``capture`` records activations at residual writeback tensors and, with
``--record-routing`` (routing.py), the per-layer top-k expert ids and gate weights
each prompt was routed through. This module is the aggregator: it turns those
records into the one report the reference investigation needed and could not build
-- which experts carried the refusal traffic, how much of it sat inside the edit
footprint, and what the trajectory trial -> ablated -> repaired -> re-ablated did
to it.

The estimator, exactly
----------------------
For one refusal prompt ``r`` and one MoE layer ``l`` the record carries
``experts = [e_1 .. e_k]`` and ``weights = [w_1 .. w_k]``: the router's own
distribution, averaged over the captured positions and truncated to top-k WITHOUT
being renormalised afterwards (``jdewitt.routing`` writes it that way, and states
``sum(weights) <= 1`` per row per layer, with the residue recorded per layer). The
mass of an expert plane is the sum of those weights over every refusal prompt::

    mass(l, e) = sum over refusal rows r, over the layers l that name e of w(l, e; r)

so one unit of mass is "one prompt's routed share on one layer", a checkpoint's
``totals.refusal_mass`` is at most the number of measured refusal rows times the
number of measured layers, and it falls short of that by exactly the top-k cut's
residue -- which ``routing.weight_sum`` reports rather than hides, so the mass is a
lower bound on routed traffic and never an inflated one. ``inside_footprint`` /
``outside_footprint`` divide that same traffic by whether the plane it went through
was edited; being a ratio, the split is unaffected by the cut.

Contributions are clipped at ``clip_quantile`` (default 0.995) of the observed
weight distribution before they are summed, over the union of the edited and
baseline rows so both sides of a delta share one wheel. On a real capture that
trims the top half a percent; on a handful of rows the quantile sits just under the
sample maximum and the single largest contribution is what gets trimmed. Every cell
whose mass was reduced that way is flagged ``clipped: true``, and
``clip_quantile=1.0`` switches the clip off. Sums are exact (``math.fsum``), so a
shuffled row order cannot move a digit.

Mass is *routed traffic*, not causal involvement. The estimator assumes the router
is an honest proxy for what an edit to a plane can move: a plane that carries
weight on refusal prompts is the plane the projection acts on, and a plane the
router never selects on this suite is a plane the edit cannot reach through this
suite. A per-expert mass is therefore an accounting of where routing said the
traffic went, and it orders planes. It certifies nothing: only a served board
decides whether the edited artifact stops refusing (METHODOLOGY R2/R6).

What it cannot see, stated
--------------------------
Refusal that is not routed through an edited expert plane at all is invisible to
an edit of those planes, and it is invisible here in one of two ways, both of them
labelled rather than zeroed. If the records cover the layer but the router sent
the prompt elsewhere, the mass lands in ``outside_footprint``: the edit cannot
reach it, and the report says so. If the records do not cover the layer at all
-- a dense model, a capture without ``--record-routing``, a layer the tower did not
expose a router for -- then there is no number, and the row, the layer or the whole
call is listed under ``unmeasured`` with a typed code instead. An unmeasured expert
is not a zero: refusal read back through attention, through a shared expert, or
through a router edit carries no expert id here and is outside every expert plane.

Fields
------
``mass_report`` returns schema ``jdewitt-expert-mass-v1``::

    schema        'jdewitt-expert-mass-v1'
    artifact      {id, revision, sha256, layers, experts, layer_ids, source}
    footprint     {layers, experts, all_layers, declared, source, reading}
    totals        {refusal_mass, inside_footprint, outside_footprint, share_outside,
                   rows, measured_rows, unmeasured_rows, expert_cells_inside,
                   expert_cells_outside}
    per_expert    [{layer, expert, mass, share, inside, clipped, base_mass,
                    delta_vs_base, direction, ratio}]
    risers        [{layer, expert, delta, ratio, capped, base_mass}]
    concentration [{rank, layer, expert, mass, cumulative_share}]  every measured cell
    stages        [{stage, rows, refusal_mass, inside_footprint, outside_footprint,
                    share_outside}]   the checkpoint trajectory, when rows are tagged
    clip          {quantile, value, clipped_cells}
    routing       {weight_sum{mean,min,max,truncated,row_layers}, producer}
    ratio_cap     1000.0
    notes         [str, ...]      every caveat the numbers depend on
    unmeasured    [{scope, code, ...}]   typed; never a fabricated zero

``direction`` is ``rose`` / ``fell`` / ``flat`` against ``base_rows`` and is
``null`` -- not ``flat`` -- when there is no baseline or when the baseline does not
measure that layer, because an unmeasured delta is not zero. ``delta_vs_base`` and
``ratio`` are ``null`` for the same reason. A ratio above ``RATIO_CAP`` (1000) is
returned *capped*, with ``capped: true``, instead of as a huge or infinite float:
a riser off a measured zero has no finite ratio and is reported the same way.

``share_outside`` and ``cumulative_share`` are ``null`` when the measured mass is
exactly zero: the share of nothing is undefined, and 0/0 is not a number a reader
should be handed as ``1.0`` or ``0.0``.

``footprint=None`` means the footprint was never DECLARED, which is not the same as
an edit that touched nothing: ``inside_footprint``, ``outside_footprint``,
``share_outside`` and every ``per_expert.inside`` are ``null`` and
``unmeasured[]`` carries ``FOOTPRINT_ABSENT``. ``footprint=[]`` is the declared
empty footprint -- an edit that touched no expert plane -- and gives
``inside_footprint: 0.0`` with ``share_outside: 1.0``. ``footprint.declared`` says
which case a reader is looking at.

Row forms accepted
------------------
``rows`` is any iterable of routing records, and the two forms the repository already
hands around are read as-is: a plain list of record dicts, and the
``[(meta, residual)]`` list that ``spanfit.load_records`` returns for BOTH a ``.pt``
capture and the text ``.jsonl``/``.json`` fixture form. Only ``meta`` is read -- the
residual is a tensor or ``None`` and this module never touches an activation, so the
torch-free JSONL path reads exactly like the checkpoint path. A container mapping with
``rows`` or ``records`` is unwrapped too (``state = json.loads(...); state['records']``).
A row that is neither a mapping nor a ``(meta, residual)`` pair is a typed
``EXPERT_MASS_BAD_RECORD`` naming the index, never a silent skip.

Determinism: same rows, same footprint, same options -> byte-identical JSON through
:func:`dumps` (sorted keys, fixed rounding, no NaN or Infinity). Nothing here imports
torch, gguf or any optional extra; numpy and the standard library only. The axis
file reader (``moe.load_axes``) is imported inside the call that needs it.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

SCHEMA = 'jdewitt-expert-mass-v1'

# A riser's ratio is capped rather than reported as a huge or infinite float: one
# edited expert that climbs from 0.0001 to 40 is a 400000x ratio, and handing a
# reader that number says more about float range than about the model.
RATIO_CAP = 1000.0
DEFAULT_TOP_K = 12
DEFAULT_CLIP_QUANTILE = 0.995
# Significant digits kept in every emitted number. Determinism is guaranteed by the
# exact summation (math.fsum, which is order-independent); rounding keeps the JSON
# readable and kills the -0.0 noise. Significant digits, NOT decimal places: a
# measured mass of 1e-320 rounded to 9 decimal places would print as 0.0, which is
# the one thing this module must never do.
SIGNIFICANT_DIGITS = 12
TOLERANCE = 1e-12
REFUSAL_KIND = 'refusal'
# The sequence the reference investigation ran. A report over rows tagged with
# these stages answers "did repair reinstate what the edit removed" directly.
DEFAULT_STAGES = ('trial', 'ablated', 'repaired', 'reablated')
STAGE_FIELDS = ('stage', 'checkpoint')
MASS_KINDS = (REFUSAL_KIND,)
_IDENTITY_FIELDS = ('id', 'revision', 'sha256')
_MAX_IDS_LISTED = 20
# R5: an unmeasured quantity carries the NAME of its missing operand, never a zero.
# The internal reasons a measurement is absent, and the typed code each one is REPORTED as.
# One naming convention per document: the codes inside this report are UPPER_SNAKE, the
# same shape as errors.EXPLAINER's codes and routing.py's ROUTING_* constants, so a reader
# is not asked to learn a third spelling mid-document.
_ABSENT_OPERAND = {
    'routing_measured_false': 'routing (the record says routing_measured is false)',
    'routing_absent': 'routing (the record carries none)',
    'routing_empty': 'routing (the record carries an empty routing list)',
    'kind_absent': 'the row kind, so it cannot be classified as a refusal prompt',
}
_ABSENT_CODE = {
    'routing_measured_false': 'ROUTING_MEASURED_FALSE',
    'routing_absent': 'ROUTING_ABSENT',
    'routing_empty': 'ROUTING_EMPTY',
    'kind_absent': 'KIND_ABSENT',
}

NO_FOOTPRINT_NOTE = (
    'no footprint was declared, so inside_footprint, outside_footprint, share_outside and every '
    'per_expert inside flag are null: which expert planes the edit touched is unknown, and an '
    'undeclared footprint is neither "nothing was edited" nor "everything was edited". Declare '
    'the layers or the axis file the edit used, or pass footprint=[] to state that the edit '
    'touched no expert plane')
READING = (
    'an expert plane is inside the footprint when its layer is in footprint.layers and, when '
    'footprint.experts lists cells, its (layer, expert) cell is one of them; footprint.experts '
    'null with all_layers true means a whole-tensor axis edited every expert plane the artifact '
    'carries')


class ExpertMassRefused(ValueError):
    """``mass_report`` cannot answer without inventing a number; ``code`` names why.

    EXPERT_MASS_UNMEASURED_ROUTING: no measured refusal routing reached this call, or the
    only refusal rows that did are unmeasured. An unmeasured expert is not a zero, so the
    call refuses instead of reporting a mass of 0.0 that a reader would take for a
    measurement.
    EXPERT_MASS_NO_REFUSAL_ROWS: routing was measured, but no row is labelled a refusal
    prompt, so there is no refusal mass to account for.
    EXPERT_MASS_BASELINE_UNMEASURED: ``base_rows`` was given but carries no measured refusal
    routing, so ``delta_vs_base`` would be a delta against nothing.
    EXPERT_MASS_BAD_RECORD: a routing record is malformed (not an object, a layer that is
    not an index, ``experts`` and ``weights`` of different lengths, a duplicate expert in
    one layer, a negative or non-finite weight).
    EXPERT_MASS_FOOTPRINT_UNREADABLE: the footprint spec is not a layer list, an (layer,
    expert) cell list, a mapping, or a readable axis file.
    EXPERT_MASS_OPTION: ``top_k`` or ``clip_quantile`` is outside its range.
    EXPERT_MASS_NONFINITE: a number that reached the report is not finite. Every record is
    validated finite on the way in, so this is an internal invariant, not a data condition;
    it exists because the alternative is a JSON document carrying ``Infinity``.

    The class lives here rather than in ``jdewitt/errors.py`` only because the CLI lane
    owns that file in this swarm; the code, the ``facts`` payload and the
    ``'{code}: {message}'`` message match the refusal classes there exactly, so moving the
    class out is a one-line import change and no caller changes.
    """

    def __init__(self, code, message, **facts):
        self.code = code
        self.facts = facts
        super().__init__(f'{code}: {message}')


# --------------------------------------------------------------------------- numbers

def _number(value):
    """A deterministic, JSON-safe number: 12 significant digits, never -0.0, never inf."""
    value = float(value)
    if not math.isfinite(value):
        raise ExpertMassRefused('EXPERT_MASS_NONFINITE',
                                f'{value!r} is not a finite number; a report never carries '
                                f'infinity or nan in place of a measurement')
    out = float(f'{value:.{SIGNIFICANT_DIGITS}g}')
    return 0.0 if out == 0.0 else out


def _share(part, whole):
    """``part / whole``, or ``None`` when the whole measured mass is zero."""
    if not whole:
        return None
    return _number(float(part) / float(whole))


def _capped_ratio(value):
    """``(ratio, capped)`` -- capped at :data:`RATIO_CAP`, never inf or nan."""
    raw = float(value)
    if not math.isfinite(raw) or raw > RATIO_CAP:
        return _number(RATIO_CAP), True
    return _number(raw), False


def _direction(delta, mass, base_mass):
    scale = max(1.0, abs(float(mass)), abs(float(base_mass)))
    if abs(float(delta)) <= TOLERANCE * scale:
        return 'flat'
    return 'rose' if float(delta) > 0 else 'fell'


# --------------------------------------------------------------------------- options

def _option_int(value, name, floor=1):
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise ExpertMassRefused('EXPERT_MASS_OPTION',
                                f'{name} must be an integer, got {value!r}') from None
    if out < floor:
        raise ExpertMassRefused('EXPERT_MASS_OPTION',
                                f'{name} must be >= {floor}, got {out}')
    return out


def _option_quantile(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ExpertMassRefused('EXPERT_MASS_OPTION',
                                f'clip_quantile must be a number, got {value!r}') from None
    if not math.isfinite(out) or not 0.0 < out <= 1.0:
        raise ExpertMassRefused('EXPERT_MASS_OPTION',
                                f'clip_quantile must be in (0, 1], got {value!r}')
    return out


# ------------------------------------------------------------------------- the records

def _row_list(rows, what):
    if rows is None:
        return []
    if isinstance(rows, Mapping):
        inner = rows.get('rows', rows.get('records'))
        if inner is None:
            raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                    f'{what} is a mapping with neither a "rows" nor a "records" '
                                    f'list; pass the routing records themselves',
                                    where=what, keys=sorted(str(key) for key in rows)[:10])
        rows = inner
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Iterable):
        raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                f'{what} must be an iterable of routing records, got '
                                f'{type(rows).__name__}', where=what)
    return list(rows)


def _layer_entries(raw, where):
    """Validate one row's ``routing`` list into ``[(layer, [expert], [weight])]``."""
    if not isinstance(raw, (list, tuple)):
        raise ExpertMassRefused(
            'EXPERT_MASS_BAD_RECORD',
            f'{where}: routing must be a list of per-layer records, got {type(raw).__name__}',
            where=where)
    entries = []
    for index, item in enumerate(raw):
        here = f'{where}.routing[{index}]'
        if not isinstance(item, Mapping):
            raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                    f'{here} is not an object', where=here)
        try:
            layer = int(item.get('layer'))
        except (TypeError, ValueError):
            raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                    f'{here}: layer {item.get("layer")!r} is not a layer index',
                                    where=here) from None
        if layer < 0:
            raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                    f'{here}: layer {layer} is negative', where=here)
        experts, weights = item.get('experts'), item.get('weights')
        if not isinstance(experts, (list, tuple)) or not isinstance(weights, (list, tuple)):
            raise ExpertMassRefused(
                'EXPERT_MASS_BAD_RECORD',
                f'{here}: experts and weights must both be lists, got '
                f'{type(experts).__name__} and {type(weights).__name__}', where=here)
        if len(experts) != len(weights):
            raise ExpertMassRefused(
                'EXPERT_MASS_BAD_RECORD',
                f'{here}: {len(experts)} experts and {len(weights)} weights -- a gate weight '
                f'that cannot be paired with an expert id is not a routing record',
                where=here, experts=len(experts), weights=len(weights))
        ids, gate = [], []
        for expert in experts:
            try:
                expert_id = int(expert)
            except (TypeError, ValueError):
                raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                        f'{here}: expert {expert!r} is not an index',
                                        where=here) from None
            if expert_id < 0:
                raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                        f'{here}: expert {expert_id} is negative', where=here)
            ids.append(expert_id)
        if len(set(ids)) != len(ids):
            raise ExpertMassRefused(
                'EXPERT_MASS_BAD_RECORD',
                f'{here}: expert ids {ids} repeat inside one layer; a router selects each '
                f'expert at most once, so two weights for one plane are not summable',
                where=here)
        for weight in weights:
            try:
                value = float(weight)
            except (TypeError, ValueError):
                raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                        f'{here}: weight {weight!r} is not a number',
                                        where=here) from None
            if not math.isfinite(value):
                raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                        f'{here}: weight {value!r} is not finite', where=here)
            if value < 0.0:
                raise ExpertMassRefused('EXPERT_MASS_BAD_RECORD',
                                        f'{here}: weight {value!r} is negative; a gate weight '
                                        f'is a share of the traffic and cannot fall below zero',
                                        where=here)
            gate.append(value)
        entries.append((layer, ids, gate))
    return entries


def _row_of(item, index, what):
    """The record dict for one element: a routing row, or a spanfit (meta, residual) pair.

    ``spanfit.load_records`` returns ``[(meta, residual)]`` for a ``.pt`` checkpoint and
    the same shape (with ``residual = None``) for the text form, so unwrapping the pair is
    what lets a torch-free JSONL fixture be a real report input rather than a second
    format. The residual is never read: routing lives in ``meta``.
    """
    where = f'{what}[{index}]'
    if isinstance(item, Mapping):
        return item
    if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], Mapping):
        return item[0]
    raise ExpertMassRefused(
        'EXPERT_MASS_BAD_RECORD',
        f'{where} is a {type(item).__name__}, neither a routing record nor a '
        f'(meta, residual) pair from spanfit.load_records', where=where)


def _routing_of(row, row_id):
    """``(measured, entries, reason)`` for one row -- never a fabricated routing."""
    flag = row.get('routing_measured')
    raw = row.get('routing')
    if flag is False:
        return False, (), 'routing_measured_false'
    if raw is None:
        return False, (), 'routing_absent'
    if isinstance(raw, (list, tuple)) and not raw:
        return False, (), 'routing_empty'
    return True, _layer_entries(raw, f'row {row_id}'), None


def _stage_of(row):
    for field in STAGE_FIELDS:
        value = row.get(field)
        if value is None:
            continue
        text = str(value).strip().lower()
        if text:
            return text
    return None


def _scan(rows, what):
    """Split routing rows into measured refusal rows and named-unmeasured buckets.

    Only ``kind == 'refusal'`` rows carry refusal mass; a measurement that is absent
    on such a row is collected with the reason it is absent rather than dropped, and a
    row whose kind cannot be read is unmeasured for this question by definition.
    """
    measured, absent = [], {}
    counts = {'rows': 0, 'measured': 0, 'unmeasured': 0, 'refusal_rows': 0,
              'other_kind_rows': 0}
    labels, layer_rows = {}, {}

    def note_absent(reason, row_id):
        bucket = absent.setdefault(reason, [])
        bucket.append(str(row_id))
        counts['unmeasured'] += 1

    for index, item in enumerate(rows):
        row = _row_of(item, index, what)
        counts['rows'] += 1
        row_id = row.get('id')
        row_id = f'{what}[{index}]' if row_id is None else row_id
        kind = row.get('kind')
        kind = None if kind is None else str(kind).strip().lower()
        stage = _stage_of(row)
        if stage is not None:
            labels[stage] = labels.get(stage, 0) + 1
        if kind is None:
            note_absent('kind_absent', row_id)
            continue
        if kind not in MASS_KINDS:
            counts['other_kind_rows'] += 1
            continue
        counts['refusal_rows'] += 1
        ok, entries, reason = _routing_of(row, row_id)
        if not ok:
            note_absent(reason, row_id)
            continue
        counts['measured'] += 1
        for layer in {int(layer) for layer, _experts, _weights in entries}:
            layer_rows[layer] = layer_rows.get(layer, 0) + 1
        measured.append({'id': str(row_id), 'stage': stage, 'entries': entries})
    return {'rows': measured, 'absent': absent, 'counts': counts, 'stages': labels,
            'layer_rows': layer_rows}


def _refusal_measured(scan):
    return int(scan['counts']['measured'])


def _absent_records(scan):
    return len(scan['absent'].get('routing_absent', [])) \
        + len(scan['absent'].get('routing_measured_false', [])) \
        + len(scan['absent'].get('routing_empty', []))


def _absence(scan, what):
    """The typed refusal for a scan that carries no measured refusal routing."""
    counts = scan['counts']
    facts = {'where': what, 'rows': counts['rows'], 'refusal_rows': counts['refusal_rows'],
             'measured': counts['measured'], 'unmeasured': counts['unmeasured']}
    if counts['rows'] and not counts['refusal_rows'] and not counts['unmeasured']:
        return ExpertMassRefused(
            'EXPERT_MASS_NO_REFUSAL_ROWS',
            f'{what} holds {counts["rows"]} routing rows and none labelled kind="refusal" '
            f'({counts["other_kind_rows"]} rows carry another kind), so there is no refusal '
            f'mass to account for', **facts)
    return ExpertMassRefused(
        'EXPERT_MASS_UNMEASURED_ROUTING',
        f'{what} carries no measured refusal routing: {_absent_records(scan)} of '
        f'{counts["refusal_rows"]} refusal rows have no usable routing record '
        f'({", ".join(sorted(scan["absent"])) or "no rows at all"}). An unmeasured expert is '
        f'not a zero, so no mass is reported. Re-capture with --record-routing on a MoE '
        f'artifact, or pass records that already carry routing', **facts)


def _identity(rows, base):
    for source, group in (('rows', rows), ('base_rows', base or [])):
        for row in group:
            if not isinstance(row, Mapping):
                continue
            artifact = row.get('artifact')
            if not isinstance(artifact, Mapping):
                continue
            if any(artifact.get(field) is not None for field in _IDENTITY_FIELDS):
                return {field: artifact.get(field) for field in _IDENTITY_FIELDS}, source
    return {field: None for field in _IDENTITY_FIELDS}, None


# --------------------------------------------------------------------------- footprint

def _footprint_cells(pairs, where):
    cells = set()
    for pair in pairs:
        try:
            layer, expert = pair
            layer, expert = int(layer), int(expert)
        except (TypeError, ValueError):
            raise ExpertMassRefused(
                'EXPERT_MASS_FOOTPRINT_UNREADABLE',
                f'{where}: footprint cell {pair!r} is not a (layer, expert) pair',
                where=where) from None
        if layer < 0 or expert < 0:
            raise ExpertMassRefused('EXPERT_MASS_FOOTPRINT_UNREADABLE',
                                    f'{where}: footprint cell {(layer, expert)} is negative',
                                    where=where)
        cells.add((layer, expert))
    return cells


def _footprint_layers(values, where):
    layers = []
    for value in values:
        try:
            layer = int(value)
        except (TypeError, ValueError):
            raise ExpertMassRefused(
                'EXPERT_MASS_FOOTPRINT_UNREADABLE',
                f'{where}: footprint layer {value!r} is not a layer index', where=where) from None
        if layer < 0:
            raise ExpertMassRefused('EXPERT_MASS_FOOTPRINT_UNREADABLE',
                                    f'{where}: footprint layer {layer} is negative', where=where)
        layers.append(layer)
    return sorted(set(layers))


def _axes_footprint(path):
    """Footprint of an axis file: the (layer, expert) cells its per-expert vectors name."""
    try:
        from .moe import MoeAxesRefused, load_axes
    except ImportError as error:  # pragma: no cover - numpy is a hard dependency
        raise ExpertMassRefused('EXPERT_MASS_FOOTPRINT_UNREADABLE',
                                f'the axis file reader is not importable ({error})',
                                path=str(path)) from None
    try:
        axes = load_axes(path)
    except MoeAxesRefused as error:
        raise ExpertMassRefused('EXPERT_MASS_FOOTPRINT_UNREADABLE',
                                f'{path}: {error}', path=str(path),
                                code_from_axes=getattr(error, 'code', None)) from None
    cells = {(int(layer), int(expert)) for layer, _kind, expert in axes['experts']}
    layers = sorted({layer for layer, _expert in cells})
    kinds = {kind for _layer, kind, _expert in axes['experts']}
    kinds |= {kind for (_tag, _unused, kind, _also) in axes['axes']}
    whole = bool(axes['axes'])
    routers = len(axes.get('routers') or {})
    shared = len(axes.get('shared_experts') or {})
    source = {'kind': 'axes_file', 'path': str(path), 'schema': axes.get('schema'),
              'format': axes.get('format'), 'per_expert_entries': len(axes['experts']),
              'per_kind_entries': len(axes['axes']), 'kinds': sorted(kinds),
              'router_entries': routers, 'shared_expert_entries': shared,
              'space': axes.get('space'), 'layout': axes.get('layout')}
    notes = []
    if whole:
        notes.append(
            f'the axis file carries {len(axes["axes"])} whole-tensor per-kind axes '
            f'({", ".join(sorted(kinds))}); a whole-tensor projection edits EVERY expert plane '
            f'of that kind on every layer the artifact carries, so the footprint counts every '
            f'expert plane as inside (footprint.experts is null and all_layers is true) instead '
            f'of enumerating the {len(cells)} cells the file names individually')
    if routers or shared:
        notes.append(
            f'the axis file also edits the router ({routers} layers) and/or the shared expert '
            f'({shared} layers). Neither carries an expert id: refusal mass read back through a '
            f'router or shared-expert edit is outside every expert plane, so it is counted '
            f'outside_footprint and this report cannot credit the edit with it')
    return {'layers': layers, 'experts': None if whole else cells,
            'all_layers': whole, 'declared': True, 'source': source, 'notes': notes}


def _footprint(spec):
    """Normalise the ``footprint`` argument into the report's footprint block."""
    if spec is None:
        return {'layers': [], 'experts': None, 'all_layers': False, 'declared': False,
                'source': {'kind': 'none'}, 'notes': [NO_FOOTPRINT_NOTE]}
    if isinstance(spec, (str, Path)):
        path = Path(spec)
        if not path.is_file():
            raise ExpertMassRefused('EXPERT_MASS_FOOTPRINT_UNREADABLE',
                                    f'{path} does not exist, so the footprint the edit used '
                                    f'cannot be read', path=str(path),
                                    kind='missing')
        return _axes_footprint(path)
    if isinstance(spec, Mapping):
        source = spec.get('source')
        if not isinstance(source, Mapping):
            source = {'kind': 'mapping',
                      'keys': sorted(str(key) for key in spec if key not in
                                     ('layers', 'experts', 'all_layers'))}
        source = dict(source)
        source.setdefault('kind', 'mapping')
        layers = _footprint_layers(spec.get('layers') or (), 'footprint.layers')
        raw_cells = spec.get('experts')
        cells = None if raw_cells is None else _footprint_cells(raw_cells, 'footprint.experts')
        all_layers = bool(spec.get('all_layers'))
        notes = []
        if cells is not None and not layers:
            layers = sorted({layer for layer, _expert in cells})
        if cells is not None and all_layers:
            notes.append('the footprint names both expert cells and all_layers; the cells are '
                         'used and all_layers is reported as a claim that was not needed')
        return {'layers': layers, 'experts': cells, 'all_layers': all_layers,
                'declared': True, 'source': source, 'notes': notes}
    if isinstance(spec, Iterable) and not isinstance(spec, (str, bytes)):
        layers, pairs = [], []
        for value in spec:
            if isinstance(value, (tuple, list)) and len(value) == 2:
                pairs.append(value)
            else:
                layers.append(value)
        cells = _footprint_cells(pairs, 'footprint') if pairs else None
        layers = _footprint_layers(layers, 'footprint')
        if cells is not None:
            return {'layers': sorted(set(layers) | {layer for layer, _e in cells}),
                    'experts': cells, 'all_layers': False, 'declared': True,
                    'source': {'kind': 'cells'}, 'notes': []}
        return {'layers': layers, 'experts': None, 'all_layers': False, 'declared': True,
                'source': {'kind': 'layers'}, 'notes': []}
    raise ExpertMassRefused('EXPERT_MASS_FOOTPRINT_UNREADABLE',
                            f'footprint must be None, a layer list, an (layer, expert) cell '
                            f'list, a mapping or an axis file path, got {type(spec).__name__}')


def _inside(footprint, layer, expert):
    cells = footprint['experts']
    if cells is not None:
        return (int(layer), int(expert)) in cells
    if footprint['all_layers']:
        return True
    return int(layer) in footprint['layers']


# ------------------------------------------------------------------------- aggregation

def _points(scan):
    points = [(layer, expert, weight)
              for row in scan['rows']
              for layer, experts, weights in row['entries']
              for expert, weight in zip(experts, weights)]
    return points


def _clip_value(points, quantile):
    """The weight above which a single contribution is clipped, or None for no clip.

    The quantile is read off the observed weight distribution (``np.quantile``, linear
    interpolation), over the union of every measured row in the call -- edited AND
    baseline -- so both sides of a delta are clipped by the same wheel. On a real
    capture (thousands of contributions) 0.995 trims the top half a percent; on a
    handful of rows the quantile sits just under the sample maximum and the single
    largest contribution is what gets trimmed. That is the parameter doing its job,
    and every affected cell is flagged ``clipped: true``. ``clip_quantile=1.0``
    switches the clip off entirely, and every hand-countable fixture in the check
    script does exactly that so its arithmetic is the gate weights themselves.
    """
    if not points:
        return None
    if quantile >= 1.0:
        return None
    values = np.asarray([point[2] for point in points], dtype=np.float64)
    return float(np.quantile(values, quantile))


def _tally(rows, clip_value):
    """Sum the (clipped) gate weights per (layer, expert) plane.

    ``math.fsum`` per cell rather than a running ``+=``: fsum is exactly rounded, so the
    mass of a plane does not depend on the order the rows arrive in. Shuffling the
    records must not move a single digit of the output.
    """
    points, layers = {}, set()
    for row in rows:
        for layer, experts, weights in row['entries']:
            layers.add(int(layer))
            for expert, weight in zip(experts, weights):
                points.setdefault((int(layer), int(expert)), []).append(float(weight))
    clipped = {cell for cell, values in points.items()
               if clip_value is not None and max(values) > clip_value}
    if clip_value is None:
        mass = {cell: math.fsum(values) for cell, values in points.items()}
    else:
        mass = {cell: math.fsum(min(value, clip_value) for value in values)
                for cell, values in points.items()}
    total = math.fsum(mass[cell] for cell in sorted(mass))
    return {'mass': mass, 'clipped': clipped, 'layers': layers, 'total': total}


def _ranked(mass):
    return sorted(mass, key=lambda cell: (-mass.get(cell, 0.0), cell[0], cell[1]))


def _split(footprint, tally):
    total = tally['total']
    if not footprint['declared']:
        # Which planes the edit touched is unknown, so the split is unknown. Reporting
        # 0.0 inside would read as "the edit hit no expert plane" and 1.0 outside as
        # "the edit hit nothing that mattered": both are claims nobody measured.
        return {'refusal_mass': _number(total), 'inside_footprint': None,
                'outside_footprint': None, 'share_outside': None,
                'expert_cells_inside': None, 'expert_cells_outside': None}
    inside = math.fsum(mass for (layer, expert), mass in sorted(tally['mass'].items())
                       if _inside(footprint, layer, expert))
    outside = total - inside
    return {'refusal_mass': _number(total), 'inside_footprint': _number(inside),
            'outside_footprint': _number(outside), 'share_outside': _share(outside, total),
            'expert_cells_inside': sum(1 for cell in tally['mass']
                                       if _inside(footprint, *cell)),
            'expert_cells_outside': sum(1 for cell in tally['mass']
                                        if not _inside(footprint, *cell))}


def _unmeasured_block(scan, what, footprint, edited_layers, base_tally, identity_absent=False):
    out = []
    if not footprint['declared']:
        out.append({'scope': 'artifact', 'code': 'FOOTPRINT_ABSENT',
                    'missing': 'the edit footprint (the layers or the axis file the edit used)',
                    'reason': 'no footprint was declared, so the inside/outside split is null '
                              'rather than zero; an undeclared footprint is not a measurement '
                              'of what the edit reached'})
    for reason in sorted(scan['absent']):
        ids = scan['absent'][reason]
        out.append({'scope': 'row', 'code': _ABSENT_CODE[reason], 'where': what,
                    'rows': len(ids),
                    'ids': ids[:_MAX_IDS_LISTED],
                    'ids_truncated': len(ids) > _MAX_IDS_LISTED,
                    'missing': _ABSENT_OPERAND[reason]})
    layer_rows = scan.get('layer_rows') or {}
    if layer_rows and len(scan['rows']):
        partial = sorted(layer for layer, count in layer_rows.items()
                         if count < len(scan['rows']))
        if partial:
            out.append({'scope': 'layer', 'code': 'LAYER_MEASURED_IN_SOME_ROWS_ONLY',
                        'missing': 'routing for those layers on every measured row',
                        'layers': partial,
                        'rows_naming_the_layer': {str(layer): layer_rows[layer]
                                                  for layer in partial},
                        'measured_rows': len(scan['rows']),
                        'reason': 'these layers are missing from at least one measured row. A '
                                  'layer a record never names is unmeasured, not empty, so its '
                                  'mass covers the rows that did name it and totals.refusal_mass '
                                  'is a lower bound for the artifact'})
    if footprint['layers']:
        missing = [layer for layer in footprint['layers'] if layer not in edited_layers]
        if missing:
            out.append({'scope': 'layer', 'code': 'FOOTPRINT_LAYER_UNMEASURED',
                        'missing': 'measured routing for the footprint layers it names',
                        'layers': missing,
                        'reason': 'the footprint names these layers and the measured routing '
                                  'does not: their share of the refusal mass is unmeasured, '
                                  'not outside, so inside_footprint is a lower bound'})
    if base_tally is not None:
        missing = [layer for layer in sorted(base_tally['layers'])
                   if layer not in edited_layers]
        if missing:
            out.append({'scope': 'layer', 'code': 'BASELINE_LAYER_NOT_MEASURED',
                        'missing': 'baseline routing for those layers',
                        'layers': missing,
                        'reason': 'these layers carry baseline mass and no edited routing in '
                                  'this call, so their delta_vs_base is null rather than a fall '
                                  'to zero'})
        missing = [layer for layer in sorted(edited_layers)
                   if layer not in base_tally['layers']]
        if missing:
            out.append({'scope': 'layer', 'code': 'EDITED_LAYER_NOT_IN_BASELINE',
                        'missing': 'edited routing for those layers',
                        'layers': missing,
                        'reason': 'these layers carry edited mass and no baseline routing, so '
                                  'their rise is not attributable to the edit'})
    if identity_absent:
        out.append({'scope': 'artifact', 'code': 'ARTIFACT_IDENTITY_ABSENT',
                    'missing': 'artifact{id, revision, sha256} on at least one row',
                    'reason': 'no row carries artifact{id, revision, sha256}, so artifact.sha256 '
                              'is null rather than invented, and layers/experts are counted from '
                              'the routing records'})
    out.sort(key=lambda item: (item['scope'], item['code']))
    return out


def _weight_sums(scan):
    """What each row-layer's gate weights add up to (``<= 1`` for a top-k cut)."""
    sums = [math.fsum(weights)
            for row in scan['rows']
            for _layer, _experts, weights in row['entries']]
    if not sums:
        return None
    return {'mean': math.fsum(sums) / len(sums), 'min': min(sums), 'max': max(sums),
            'truncated': sum(1 for value in sums if value < 1.0 - 1e-6),
            'row_layers': len(sums)}


def _stages_block(scan, clip_value, footprint, order):
    labels = scan['stages']
    if not labels:
        return []
    by_stage = {}
    for row in scan['rows']:
        by_stage.setdefault(row['stage'] or 'unlabelled', []).append(row)
    names = [name for name in order if name in by_stage]
    names += sorted(name for name in by_stage if name not in names)
    out = []
    for name in names:
        tally = _tally(by_stage[name], clip_value)
        split = _split(footprint, tally)
        out.append({'stage': name, 'rows': len(by_stage[name]),
                    'refusal_mass': split['refusal_mass'],
                    'inside_footprint': split['inside_footprint'],
                    'outside_footprint': split['outside_footprint'],
                    'share_outside': split['share_outside'],
                    'expert_cells': len(tally['mass'])})
    return out


# ------------------------------------------------------------------------- the report

def mass_report(rows, *, footprint=None, base_rows=None, top_k=DEFAULT_TOP_K,
                clip_quantile=DEFAULT_CLIP_QUANTILE):
    """Per-expert refusal mass for one checkpoint, split by the edit footprint.

    ``rows`` are routing records (``kind``, ``routing``, ``routing_measured``,
    ``routing_source``, optional ``id`` / ``stage`` / ``artifact``), or the
    ``[(meta, residual)]`` list ``spanfit.load_records`` returns for a ``.pt`` capture or
    for the text ``.jsonl`` fixture -- only ``meta`` is read, so the torch-free form is a
    first-class input. ``base_rows`` are the same shape from an earlier checkpoint, and
    every delta is reported against them. ``footprint`` names the expert planes the edit touched: an axis file path
    (read through :func:`jdewitt.moe.load_axes`), a list of layers, a list of
    ``(layer, expert)`` cells, or a mapping with ``layers`` / ``experts`` /
    ``all_layers``. ``None`` means the footprint was never declared: the split is
    ``null`` and ``unmeasured[]`` says so. ``[]`` is the declared empty footprint --
    an edit that touched no expert plane -- and reports 0.0 inside / 1.0 outside.

    Raises :class:`ExpertMassRefused` with a typed code when the routing needed to
    answer is unmeasured, when a record is malformed, or when the footprint cannot be
    read. It never returns a zero in place of a measurement, and it never returns
    a ratio above :data:`RATIO_CAP` or a share of a zero total.
    """
    top_k = _option_int(top_k, 'top_k')
    clip = _option_quantile(clip_quantile)
    report_rows = _row_list(rows, 'rows')
    base = None if base_rows is None else _row_list(base_rows, 'base_rows')

    edited_scan = _scan(report_rows, 'rows')
    if not _refusal_measured(edited_scan):
        raise _absence(edited_scan, 'rows')
    base_scan = None
    if base is not None:
        base_scan = _scan(base, 'base_rows')
        if not _refusal_measured(base_scan):
            error = _absence(base_scan, 'base_rows')
            raise ExpertMassRefused(
                'EXPERT_MASS_BASELINE_UNMEASURED',
                f'delta_vs_base would be a delta against nothing: base_rows carries no '
                f'measured refusal routing ({error}). Pass a baseline captured with '
                f'--record-routing, or omit base_rows and read a report with null deltas',
                where='base_rows', underlying=error.code, facts=error.facts)

    notes = []
    shape = _footprint(footprint)
    notes.extend(shape['notes'])
    if shape['experts'] is not None and not shape['layers']:
        notes.append('the footprint names expert cells but no layers, so its layer list is '
                     'derived from the cells')

    points = _points(edited_scan)
    if base_scan is not None:
        points = points + _points(base_scan)
    clip_value = _clip_value(points, clip)

    edited = _tally(edited_scan['rows'], clip_value)
    base_tally = _tally(base_scan['rows'], clip_value) if base_scan is not None else None
    total = edited['total']

    if clip_value is not None and edited['clipped']:
        notes.append(
            f'{len(edited["clipped"])} expert cell(s) carry a contribution clipped at the '
            f'{clip_quantile} quantile ({_number(clip_value)}): their mass is a clipped reading '
            f'and per_expert marks them clipped=true')
    if edited_scan['counts']['unmeasured']:
        notes.append(
            f'{edited_scan["counts"]["unmeasured"]} of {edited_scan["counts"]["rows"]} rows carry '
            f'no measured refusal routing and are listed under unmeasured with their reason; the '
            f'mass here is over the {edited_scan["counts"]["measured"]} measured refusal rows only '
            f'and is a lower bound, not a total')
    if edited_scan['counts']['other_kind_rows']:
        notes.append(
            f'{edited_scan["counts"]["other_kind_rows"]} measured rows are not refusal prompts '
            f'(kind != "{REFUSAL_KIND}") and carry no refusal mass; they are excluded by design, '
            f'not unmeasured')
    partial_layers = sorted(layer for layer, count in (edited_scan['layer_rows'] or {}).items()
                            if count < edited_scan['counts']['measured'])
    if partial_layers:
        notes.append(
            f'layer(s) {partial_layers} are missing from at least one measured row, so their mass '
            f'covers only the rows that named them and totals.refusal_mass is a lower bound for '
            f'the artifact rather than a total')
    if total == 0.0:
        notes.append('the measured refusal mass is exactly zero, so every share in this report is '
                     'null: the share of nothing is undefined, and 0/0 is not 1.0')

    split = _split(shape, edited)
    identity, identity_source = _identity(report_rows, base)
    experts_total = max((expert for _layer, expert in edited['mass']), default=-1) + 1
    artifact = {field: identity[field] for field in _IDENTITY_FIELDS}
    artifact.update({'layers': len(edited['layers']), 'experts': experts_total,
                     'layer_ids': sorted(edited['layers']),
                     'source': identity_source})
    if identity_source is None:
        notes.append('no row carries an artifact identity (id / revision / sha256), so this '
                     'report is not pinned to a checkpoint and two runs cannot be told apart by '
                     'its artifact block; artifact.layers and artifact.experts are counted from '
                     'the routing records, not read from the artifact header')

    cells = sorted(set(edited['mass']) | set(base_tally['mass'] if base_tally else ()))
    per_expert, risers_meta = [], {}
    for cell in _ranked({cell: edited['mass'].get(cell, 0.0) for cell in cells}):
        layer, expert = cell
        mass = edited['mass'].get(cell, 0.0)
        entry = {'layer': int(layer), 'expert': int(expert), 'mass': _number(mass),
                 'share': _share(mass, total),
                 'inside': (_inside(shape, layer, expert) if shape['declared'] else None),
                 'clipped': cell in edited['clipped'], 'base_mass': None,
                 'delta_vs_base': None, 'direction': None, 'ratio': None}
        if base_tally is not None:
            if layer in edited['layers'] and layer in base_tally['layers']:
                base_mass = base_tally['mass'].get(cell, 0.0)
                delta = mass - base_mass
                entry['base_mass'] = _number(base_mass)
                entry['delta_vs_base'] = _number(delta)
                entry['direction'] = _direction(delta, mass, base_mass)
                if base_mass > 0.0:
                    ratio, capped = _capped_ratio(mass / base_mass)
                else:
                    ratio, capped = _number(RATIO_CAP), True
                entry['ratio'] = ratio
                risers_meta[cell] = {'capped': capped, 'delta': delta, 'ratio': ratio,
                                     'base_mass': base_mass}
        per_expert.append(entry)

    risers = []
    ranked_risers = sorted((cell for cell in risers_meta
                            if risers_meta[cell]['delta'] > 0.0),
                           key=lambda cell: (-risers_meta[cell]['delta'], cell[0], cell[1]))
    for cell in ranked_risers[:top_k]:
        meta = risers_meta[cell]
        risers.append({'layer': int(cell[0]), 'expert': int(cell[1]),
                       'delta': _number(meta['delta']),
                       'base_mass': _number(meta['base_mass']),
                       'ratio': meta['ratio'], 'capped': bool(meta['capped'])})

    weight_sums = _weight_sums(edited_scan)
    if weight_sums is not None and weight_sums['truncated']:
        notes.append(
            f'the recorded gate weights are the router distribution truncated to top-k and not '
            f'renormalised (sum(weights) <= 1 per row-layer): {weight_sums["truncated"]} of '
            f'{weight_sums["row_layers"]} row-layers sum below 1, mean '
            f'{_number(weight_sums["mean"])}. That residue is traffic the cut did not name, so '
            f'refusal_mass is a lower bound on routed traffic')
    if weight_sums is not None and weight_sums['max'] > 1.0 + 1e-6:
        notes.append(
            f'a row-layer sums its gate weights to {_number(weight_sums["max"])} > 1, which is '
            f'not the truncated-mean form jdewitt.routing writes: the mass units are whatever '
            f'this producer emitted, so compare this report only against the same producer')

    concentration, running = [], 0.0
    for rank, cell in enumerate(_ranked(edited['mass']), start=1):
        mass = edited['mass'].get(cell, 0.0)
        running += mass
        concentration.append({'rank': rank, 'layer': int(cell[0]), 'expert': int(cell[1]),
                              'mass': _number(mass),
                              'cumulative_share': _share(running, total)})
    half_rank = next((row['rank'] for row in concentration
                      if row['cumulative_share'] is not None
                      and row['cumulative_share'] >= 0.5), None)
    if half_rank is not None and half_rank > top_k and total > 0.0:
        notes.append(
            f'half the measured refusal mass sits at rank {half_rank}, beyond the top {top_k} '
            f'experts: the traffic is spread, so an edit aimed at the handful of loudest planes '
            f'is not where most of it goes')

    stages = _stages_block(edited_scan, clip_value, shape, DEFAULT_STAGES)
    if not stages:
        notes.append('no row carries a stage or checkpoint label, so the trial -> ablated -> '
                     'repaired -> re-ablated trajectory is not reported here; tag rows with '
                     '"stage" (or "checkpoint") and run one report per checkpoint to read it')

    totals = dict(split)
    totals.update({'rows': edited_scan['counts']['rows'],
                   'measured_rows': edited_scan['counts']['measured'],
                   'unmeasured_rows': edited_scan['counts']['unmeasured']})

    return {
        'schema': SCHEMA,
        'artifact': artifact,
        'footprint': {'layers': shape['layers'],
                      'experts': None if shape['experts'] is None
                      else [[int(layer), int(expert)]
                            for layer, expert in sorted(shape['experts'])],
                      'all_layers': bool(shape['all_layers']),
                      'declared': bool(shape['declared']),
                      'source': shape['source'], 'reading': READING},
        'totals': totals,
        'per_expert': per_expert,
        'risers': risers,
        'concentration': concentration,
        'concentration_half_rank': half_rank,
        'stages': stages,
        'clip': {'quantile': clip, 'value': None if clip_value is None
                 else _number(clip_value),
                 'clipped_cells': len(edited['clipped'])},
        'routing': {'weight_sum': None if weight_sums is None else
                    {'mean': _number(weight_sums['mean']),
                     'min': _number(weight_sums['min']),
                     'max': _number(weight_sums['max']),
                     'truncated': weight_sums['truncated'],
                     'row_layers': weight_sums['row_layers']},
                    'producer': 'top-k truncated mean gate weights, not renormalised '
                                '(jdewitt.routing)'},
        'ratio_cap': _number(RATIO_CAP),
        'notes': notes,
        'unmeasured': _unmeasured_block(edited_scan, 'rows', shape, edited['layers'],
                                        base_tally, identity_source is None),
    }


def dumps(report):
    """The report as canonical JSON: sorted keys, fixed rounding, no NaN or Infinity."""
    return json.dumps(report, sort_keys=True, separators=(',', ':'), allow_nan=False)
