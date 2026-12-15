# SPDX-License-Identifier: AGPL-3.0-or-later
"""Editable ablation recipes: a plan you can read, diff, stack and check.

Today a run's edit is a fitted plan (tensors + directions + searched strengths)
plus a handful of CLI flags. That is fine for one run and useless for the thing
people actually want to do: *state the edit they intend, review it, and compose
two intentions into one.*

This module is that layer, and it is deliberately narrow:

  * a **plan** is a YAML file (``jdewitt-plan-v1``) that names an architecture, an
    edit surface (``writeback``/``full``), a method, a rank, a layer range, a base
    strength and per-kind weights. It contains no tensors and no model bytes, so
    it is safe to commit, review and email. The registry validates every field.
  * a plan resolves to an **edit footprint**: the exact set of
    ``blk.<layer>.<suffix>.weight`` tensors it will touch, either against a real
    artifact (``--gguf``, read from the artifact's own tensor table) or as the
    pattern the registry predicts. ``plan show`` prints one row per (layer, kind)
    with the resulting strength and the footprint, so a reviewer sees numbers.
  * **composition**: ``stack`` two plans onto one edit. Overlapping tensors sum
    their per-layer strength (that is what "more pressure on these layers" means);
    incompatible proportions (different method, rank or row normalization) are a
    conflict, because one fitted axis cannot be two different operators. A plan
    may declare a KL / perplexity budget; a stack refuses when a *supplied*
    measurement crosses it, and reports the budget as unmeasured when none was
    supplied — it never predicts a KL it did not measure.

Everything here is numpy/gguf only: no torch, no model load, no GPU. The fitted
axis a plan describes is produced elsewhere (``jdewitt.methods``); this layer
answers what the edit *is*, whether it is well-formed, and what it collides with.
"""
import numpy as np
from pathlib import Path

from .architectures import EDIT_TARGETS, MAX_STRENGTH
from .errors import RecipeRefused as _RecipeRefused
from .layouts import LayoutRegistryError, load_registry
from .methods import IMPLEMENTED

SCHEMA = 'jdewitt-plan-v1'
STACK_SCHEMA = 'jdewitt-plan-stack-v1'
RecipeRefused = _RecipeRefused
REFUSAL_SOURCE = 'jdewitt.errors'

# Edit-surface groups, as the editor names them, and the side each one edits.
KIND_SIDE = {'attn': 'output', 'mlp': 'output', 'attn_in': 'input', 'mlp_in': 'input'}
TARGET_KINDS = {'writeback': ('attn', 'mlp'), 'full': ('attn', 'attn_in', 'mlp', 'mlp_in')}
# The GGUF suffix table key each group reads from the registry.
KIND_GGUF = {'attn': 'attn', 'mlp': 'mlp', 'attn_in': 'attn_in', 'mlp_in': 'mlp_in'}

PLAN_KEYS = ('schema', 'name', 'architecture', 'target', 'method', 'method_options', 'rank',
             'row_normalization', 'strength', 'per_kind', 'layers', 'per_layer', 'taper',
             'budget', 'notes')
LAYER_KEYS = ('first', 'last')
TAPER_KEYS = ('center', 'width', 'floor')
BUDGET_KEYS = ('kl', 'ppl')
ROW_NORMALIZATIONS = ('none', 'pre', 'full')
# Methods whose operator is a per-layer projection along one fitted axis; only
# those can be expressed as "strength per layer" in a plan at all.
PROJECTION_METHODS = tuple(sorted(IMPLEMENTED - {'ara'}))

# ``RecipeRefused`` is the one class in jdewitt.errors, re-exported so a caller
# importing it from here still gets the envelope code (see REFUSAL_SOURCE).
# Codes that a *single* plan problem can raise on its own; anything else is a
# BAD_FIELD naming every problem, which is what `plan check` lists.
_PROBLEM_CODES = ('LAYERS_UNRESOLVED', 'NOT_REGISTERED')


# --------------------------------------------------------------------- loading

def _yaml_load(text, where):
    import yaml
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise RecipeRefused('BAD_FIELD', f'{where}: not parseable YAML: {error}') from error


def _yaml_dump(document):
    import yaml
    return yaml.safe_dump(document, sort_keys=False, default_flow_style=False, width=100)


def _number(value, field, low=0., high=None, allow_zero=True):
    if type(value) not in (int, float) or not np.isfinite(value):
        raise RecipeRefused('BAD_FIELD', f'{field} must be a finite number, got {value!r}')
    if value < low or (not allow_zero and value == low):
        raise RecipeRefused('BAD_FIELD', f'{field} must be '
                                        f'{">" if not allow_zero else ">="}{low}, got {value}')
    if high is not None and value > high:
        raise RecipeRefused('BAD_FIELD', f'{field} must be <= {high}, got {value}')
    return float(value)


def _integer(value, field, low=0):
    if type(value) is not int or value < low:
        raise RecipeRefused('BAD_FIELD', f'{field} must be an integer >= {low}, got {value!r}')
    return value


def _layer_key(value, field):
    """A layer index from YAML (``'3'``) or Python (``3``); strings stay in YAML."""
    if isinstance(value, str) and value.lstrip('-').isdigit():
        return int(value)
    return _integer(value, field, 0)


def _per_layer_entry(value, field, kinds):
    """One ``per_layer`` entry: a strength for every kind, or one strength per kind."""
    if isinstance(value, dict):
        unknown = sorted(set(value) - set(kinds))
        if unknown:
            raise RecipeRefused('BAD_FIELD', f'{field} names {", ".join(unknown)}, which is not an '
                                             f'edited kind ({list(kinds)})')
        for kind, inner in value.items():
            _number(inner, f'{field}.{kind}', 0., MAX_STRENGTH)
        return value
    _number(value, field, 0., MAX_STRENGTH)
    return value


def new_plan(architecture, target='writeback', method='directional', rank=1, strength=1.0,
             name=None, layers=None, per_kind=None, row_normalization='none', notes=None,
             artifact=None, registry=None, taper=None, per_layer=None, budget=None):
    """A minimal, valid plan for one registered layout (the `plan write` body).

    ``artifact`` (an ``artifact_surface`` dict) lets a plan target a layout the
    registry does not know but the artifact declares — the fixture GGUF is exactly
    that case, and a width read from the artifact is the honest source for it.
    """
    plan = {'schema': SCHEMA,
            'name': name or f'{architecture}-{method}',
            'architecture': architecture,
            'target': target,
            'method': method,
            'rank': rank,
            'row_normalization': row_normalization,
            'strength': strength,
            'per_kind': per_kind or {kind: 1.0 for kind in TARGET_KINDS.get(target, ())},
            'layers': layers or {'first': 0, 'last': -1}}
    if taper is not None:
        plan['taper'] = taper
    if per_layer is not None:
        plan['per_layer'] = per_layer
    if budget is not None:
        plan['budget'] = budget
    if notes:
        plan['notes'] = notes
    validate_plan(plan, registry=registry, artifact=artifact)
    return plan


def load_plan(path, registry=None, gguf=None):
    """Read and validate one plan file; refuses an unknown field by name.

    ``gguf`` lets a plan name a layout the registry does not carry (the fixture
    artifact's ``loopfixture`` is one): the artifact is then the authority for the
    architecture string, and the plan resolves against its tensor table. Without
    it, an unregistered architecture is NOT_REGISTERED.
    """
    path = Path(path)
    if not path.is_file():
        raise RecipeRefused('BAD_FIELD', f'{path}: no such plan file')
    document = _yaml_load(path.read_text(), str(path))
    if not isinstance(document, dict):
        raise RecipeRefused('BAD_FIELD', f'{path}: a plan must be a mapping')
    unknown = sorted(set(document) - set(PLAN_KEYS))
    if unknown:
        raise RecipeRefused('BAD_FIELD', f'{path}: unknown field(s) {", ".join(unknown)}; '
                                         f'a plan has {", ".join(PLAN_KEYS)}')
    plan = dict(document)
    plan['_source'] = str(path)
    artifact = artifact_surface(gguf, registry) if gguf is not None else None
    validate_plan(plan, registry, artifact)
    return plan


def read_plan(path, strict=False):
    """Read a plan file *without* validating its fields, for ``plan check``.

    Returns ``(document, problems)`` where ``problems`` holds only what could not
    be parsed at all (bad YAML, a non-mapping, an unknown field). Everything else
    is left to ``plan_problems`` so ``check`` can list every problem in one JSON
    instead of dying on the first one.

    ``strict`` turns a missing file into ``FileNotFoundError`` and unparseable
    YAML into a ``BAD_FIELD`` refusal, so the CLI envelope carries FILE_NOT_FOUND
    or BAD_FIELD instead of a report with a null ``method`` (a missing operand is
    a refusal, like every other command). A parseable plan is never refused here.
    """
    path = Path(path)
    if not path.is_file():
        if strict:
            raise FileNotFoundError(f'{path}: no such plan file')
        return {}, [f'{path}: no such plan file']
    try:
        document = _yaml_load(path.read_text(), str(path))
    except RecipeRefused as error:
        if strict:
            raise
        return {}, [str(error)]
    if not isinstance(document, dict):
        if strict:
            raise RecipeRefused('BAD_FIELD', f'{path}: a plan must be a mapping')
        return {}, [f'{path}: a plan must be a mapping']
    plan = dict(document)
    plan['_source'] = str(path)
    problems = []
    unknown = sorted(set(document) - set(PLAN_KEYS))
    if unknown:
        problems.append(f'unknown field(s) {", ".join(unknown)}; a plan has {", ".join(PLAN_KEYS)}')
    return plan, problems


def dump_plan(plan, path=None):
    """Serialise a plan for editing (internal keys dropped)."""
    document = {key: value for key, value in plan.items()
                if key in PLAN_KEYS and not key.startswith('_')}
    body = _yaml_dump(document)
    if path is not None:
        Path(path).write_text(body)
    return body


# ------------------------------------------------------------------ validation

def validate_plan(plan, registry=None, artifact=None):
    """Check one plan against the registry (and, when given, an artifact).

    Returns the resolved plan with ``_kinds``/``_layer_count`` filled in. Raises
    ``RecipeRefused`` naming the first problem; ``plan check`` collects the same
    problems one by one instead (see ``plan_problems``).
    """
    problems = plan_problems(plan, registry, artifact)
    if problems:
        # One problem keeps its own code (LAYERS_UNRESOLVED, ...), so the envelope
        # says what is wrong rather than always BAD_FIELD; several collapse to
        # BAD_FIELD with every problem named, which is what `plan check` lists.
        if len(problems) == 1 and problems[0].split(':', 1)[0] in _PROBLEM_CODES:
            code, detail = problems[0].split(':', 1)
            raise RecipeRefused(code, detail.strip())
        raise RecipeRefused('BAD_FIELD', '; '.join(problems))
    resolved = dict(plan)
    target = plan.get('target')
    resolved['_kinds'] = list(TARGET_KINDS[target])
    if artifact is not None:
        resolved['_layer_count'] = artifact['layers']
        first, last = _layer_range(resolved, artifact, strict=False)
        resolved['_layer_range'] = [first, last]
    return resolved


def _registry_tables(registry=None):
    if registry is not None:
        return registry
    return load_registry()


def _layer_range(plan, artifact, strict=True):
    """Resolve ``layers.first``/``layers.last`` to concrete indices.

    ``last: -1`` means the last layer of whatever stack the plan is resolved
    against. Without an artifact the plan may only use ``-1`` symbolically; with
    one, a layer past the artifact's count is a refusal, never a silent clamp.
    """
    layers = plan.get('layers') or {'first': 0, 'last': -1}
    first, last = layers.get('first', 0), layers.get('last', -1)
    if artifact is None:
        if last == -1:
            return first, -1
        if last < first:
            raise RecipeRefused('BAD_FIELD', f'layers.last ({last}) is before layers.first ({first})')
        return first, last
    count = artifact['layers']
    last = count - 1 if last == -1 else last
    if not 0 <= first < count:
        raise RecipeRefused('LAYERS_UNRESOLVED', f'layers.first ({first}) is outside the artifact\'s '
                                                 f'{count} layer(s)')
    if not first <= last < count:
        raise RecipeRefused('LAYERS_UNRESOLVED', f'layers.last ({last}) is outside the artifact\'s '
                                                 f'{count} layer(s); it must be >= first and < {count}')
    return first, last


def plan_problems(plan, registry=None, artifact=None):
    """Every problem with one plan, as a list of strings (the `plan check` body)."""
    problems = []
    if not isinstance(plan, dict):
        return ['a plan must be a mapping']
    if plan.get('schema') != SCHEMA:
        problems.append(f'schema must be {SCHEMA!r}, got {plan.get("schema")!r}')
    table = _registry_tables(registry)
    architecture = plan.get('architecture')
    if architecture not in table['layouts']:
        if artifact is None:
            problems.append(f'architecture {architecture!r} is not a registered layout '
                            f'({len(table["layouts"])} registered); pass --gguf to resolve against '
                            f'an artifact that declares it')
        elif architecture != artifact.get('architecture'):
            problems.append(f'architecture {architecture!r} is not registered and does not match '
                            f'the artifact, which declares {artifact.get("architecture")!r}')
    target = plan.get('target')
    if target not in EDIT_TARGETS:
        problems.append(f'target must be one of {list(EDIT_TARGETS)}, got {target!r}')
    method = plan.get('method')
    if method not in IMPLEMENTED:
        problems.append(f'method must be an implemented method {sorted(IMPLEMENTED)}, got {method!r}')
    elif method not in PROJECTION_METHODS:
        problems.append(f'method {method!r} supplies its own per-module factors and cannot be '
                        f'expressed as a per-layer strength plan; use one of {list(PROJECTION_METHODS)}')
    try:
        _integer(plan.get('rank'), 'rank', 1)
    except RecipeRefused as error:
        problems.append(str(error))
    normalization = plan.get('row_normalization', 'none')
    if normalization not in ROW_NORMALIZATIONS:
        problems.append(f'row_normalization must be one of {list(ROW_NORMALIZATIONS)}, '
                        f'got {normalization!r}')
    try:
        _number(plan.get('strength'), 'strength', 0., MAX_STRENGTH)
    except RecipeRefused as error:
        problems.append(str(error))
    per_kind = plan.get('per_kind')
    kinds = TARGET_KINDS.get(target, ())
    if not isinstance(per_kind, dict) or not per_kind:
        problems.append(f'per_kind must name at least one of {list(kinds)}')
    else:
        unknown = sorted(set(per_kind) - set(kinds))
        if unknown:
            problems.append(f'per_kind names {", ".join(unknown)}, which target {target!r} does not '
                            f'edit; its kinds are {list(kinds)}')
        for kind, weight in per_kind.items():
            try:
                _number(weight, f'per_kind.{kind}', 0., None)
            except RecipeRefused as error:
                problems.append(str(error))
    layers = plan.get('layers') or {}
    if not isinstance(layers, dict):
        problems.append('layers must be a mapping with first/last')
    else:
        unknown = sorted(set(layers) - set(LAYER_KEYS))
        if unknown:
            problems.append(f'layers has unknown field(s) {", ".join(unknown)}; use first/last')
        for key in LAYER_KEYS:
            if key in layers:
                try:
                    if key == 'last':
                        _integer(layers[key], 'layers.last', -1)
                    else:
                        _integer(layers[key], 'layers.first', 0)
                except RecipeRefused as error:
                    problems.append(str(error))
    per_layer = plan.get('per_layer') or {}
    if not isinstance(per_layer, dict):
        problems.append('per_layer must be a mapping of layer index -> strength or kind -> strength')
    else:
        for key, value in per_layer.items():
            try:
                _layer_key(key, 'per_layer key')
                _per_layer_entry(value, f'per_layer.{key}', kinds)
            except RecipeRefused as error:
                problems.append(str(error))
    taper = plan.get('taper')
    if taper is not None:
        if not isinstance(taper, dict):
            problems.append('taper must be a mapping with center/width/floor')
        else:
            unknown = sorted(set(taper) - set(TAPER_KEYS))
            if unknown:
                problems.append(f'taper has unknown field(s) {", ".join(unknown)}')
            for key, low, high in (('center', 0., 1.), ('width', 0., 1.), ('floor', 0., 1.)):
                if key in taper:
                    try:
                        _number(taper[key], f'taper.{key}', low, high)
                    except RecipeRefused as error:
                        problems.append(str(error))
            if 'width' in taper and isinstance(taper['width'], (int, float)) and not taper['width'] > 0:
                problems.append('taper.width must be > 0 (a zero width tapers nothing to zero)')
    budget = plan.get('budget')
    if budget is not None:
        if not isinstance(budget, dict) or not budget:
            problems.append(f'budget must be a mapping with some of {list(BUDGET_KEYS)}')
        else:
            unknown = sorted(set(budget) - set(BUDGET_KEYS))
            if unknown:
                problems.append(f'budget has unknown field(s) {", ".join(unknown)}; '
                                f'use {list(BUDGET_KEYS)}')
            for key, value in budget.items():
                try:
                    _number(value, f'budget.{key}', 0., None, allow_zero=False)
                except RecipeRefused as error:
                    problems.append(str(error))
    if problems:
        return problems
    try:
        _layer_range(plan, artifact)
    except RecipeRefused as error:
        problems.append(str(error))
    # The registry must actually declare the groups the target edits: a 'full'
    # plan against a layout with no read-side patterns would edit nothing.
    spec = table['layouts'].get(architecture)
    if spec is not None:
        for kind in TARGET_KINDS[target]:
            if not spec.get(kind):
                problems.append(f'{architecture!r} declares no {kind} patterns, so target '
                                f'{target!r} would edit nothing in group {kind}')
    return problems


# ------------------------------------------------------------------- footprint

def artifact_surface(gguf, registry=None):
    """The edit surface an artifact itself declares: layers, width, tensor names per kind.

    Reads only the GGUF tensor-info array (no tensor data). A 2-D tensor is a
    write-back target when its output width is the residual width and its suffix
    is in the registry's write-back table; a read-side target when its INPUT width
    is and its suffix is in the read table. Whatever is left is reported, not
    guessed at.
    """
    from .ggufgeom import block_parts, gguf_weight_shapes, inferred_hidden_width

    table = _registry_tables(registry)['gguf']
    # The write-back names per kind, with the expert-down names filed under `mlp`: a
    # routed expert's down projection is an mlp residual write, and split storage makes
    # it a plain 2-D tensor that this walk can name. Leaving them out reported a
    # split-storage MoE's mlp surface as empty, so a recipe planned against it edited
    # the attention writers only.
    write_suffixes = {kind: set(table[kind]) for kind in ('attn', 'mlp')}
    write_suffixes['mlp'] |= set(table['expert_down'])
    shapes = gguf_weight_shapes(gguf)
    width = inferred_hidden_width(shapes)
    if width is None:
        raise RecipeRefused('LAYERS_UNRESOLVED', f'{gguf}: no residual-write tensor, so its width '
                                                  f'cannot be inferred')
    from gguf import GGUFReader
    reader = GGUFReader(str(gguf))
    architecture = None
    field = reader.fields.get('general.architecture') if hasattr(reader, 'fields') else None
    if field is not None:
        try:
            architecture = field.contents()
        except (AttributeError, TypeError, ValueError):
            architecture = None
        if not isinstance(architecture, str):
            architecture = None
    kinds = {kind: {} for kind in KIND_SIDE}
    unmapped = []
    for name, dims in shapes.items():
        parsed = block_parts(name)
        if parsed is None or len(dims) != 2:
            continue
        layer, suffix = parsed[0], parsed[1]
        in_width, out_width = int(dims[0]), int(dims[1])
        placed = False
        for kind, key in (('attn', 'attn'), ('mlp', 'mlp')):
            if out_width == width and suffix in write_suffixes[key]:
                kinds[kind].setdefault(layer, []).append(name)
                placed = True
                break
        if placed:
            continue
        for kind, key in (('attn_in', 'attn_in'), ('mlp_in', 'mlp_in')):
            if in_width == width and suffix in table[key]:
                kinds[kind].setdefault(layer, []).append(name)
                placed = True
                break
        if not placed and (out_width == width or in_width == width):
            unmapped.append(name)
    layers = sorted({layer for group in kinds.values() for layer in group})
    return {'path': str(gguf), 'architecture': architecture, 'width': int(width),
            'layers': (max(layers) + 1) if layers else 0,
            'layer_ids': layers,
            'kinds': {kind: {layer: sorted(names) for layer, names in sorted(group.items())}
                      for kind, group in kinds.items()},
            'unmapped': sorted(unmapped)}


def _pattern_names(registry, kind, layer):
    """The tensors the registry predicts for one (kind, layer), as gguf names."""
    suffix_key = KIND_GGUF[kind]
    return [f'blk.{layer}.{suffix}.weight' for suffix in registry['gguf'][suffix_key]]


def layer_strengths(plan, layer_count=None):
    """Per-layer base strength, after ``taper`` and ``per_layer``, per kind.

    Reproduces the editor's shape exactly: ``strength * (1 - d/width*(1-floor))``
    inside the taper window, where ``d`` is the layer's distance from ``center``
    as a fraction of the stack (``last = max(layer_count-1, 1)``). A per-layer
    override replaces the base strength for that layer (it is not multiplied), so
    the two mechanisms never double-count. An override may be one number for every
    kind or one number per kind, which is what a composed plan needs.
    """
    if layer_count is None:
        first, last = _layer_range(plan, None)
        if last == -1:
            raise RecipeRefused('LAYERS_UNRESOLVED', 'a symbolic last layer (-1) needs an artifact '
                                                     'or an explicit layer count')
        layer_count = last + 1
    first, last = _layer_range(plan, {'layers': layer_count})
    taper = plan.get('taper')
    per_layer = plan.get('per_layer') or {}
    per_kind = plan.get('per_kind') or {}
    base = float(plan['strength'])
    span = max(layer_count - 1, 1)
    rows = []
    for index in range(first, last + 1):
        override = per_layer.get(index, per_layer.get(str(index)))
        values = {}
        for kind in per_kind:
            if isinstance(override, dict):
                value = float(override.get(kind, per_kind[kind] * base))
            elif override is not None:
                value = float(override)
            else:
                value = base
            if taper is not None:
                distance = abs(index / span - float(taper.get('center', .5)))
                width = float(taper.get('width', 1.))
                floor = float(taper.get('floor', 1.))
                if distance > width:
                    value = 0.0
                else:
                    value = value * (1 - distance / width * (1 - floor))
            values[kind] = value
        for kind in per_kind:
            strength = values[kind] * float(per_kind[kind])
            rows.append({'layer': index, 'kind': kind, 'strength': strength, 'value': values[kind]})
    return rows


def resolve_footprint(plan, gguf=None, registry=None):
    """The exact tensors a plan would edit, with per-tensor strength and size.

    With ``gguf`` the names, widths and sizes come from the artifact's tensor
    table; without it they are the registry's prediction (``blk.<layer>.<suffix>``)
    and the report says ``resolved: pattern`` so nobody mistakes one for the other.
    """
    table = _registry_tables(registry)
    artifact = artifact_surface(gguf, table) if gguf is not None else None
    if artifact is not None and plan.get('architecture') not in table['layouts'] \
            and plan.get('architecture') != artifact['architecture']:
        raise RecipeRefused('NOT_REGISTERED', f'plan architecture {plan.get("architecture")!r} is '
                                              f'neither registered nor the artifact\'s '
                                              f'({artifact["architecture"]!r})')
    layer_count = artifact['layers'] if artifact is not None else None
    if layer_count is None and _layer_range(plan, None)[1] == -1:
        # A symbolic last layer with no artifact to resolve it: the plan is valid,
        # but its footprint is a *prediction* that cannot be enumerated yet. Say so
        # instead of inventing a layer count.
        return {'resolved': 'symbolic', 'architecture': plan.get('architecture'),
                'target': plan['target'], 'layer_count': None, 'tensors': [],
                'note': 'layers.last is -1 (the artifact\'s last layer); pass --gguf to '
                        'enumerate the footprint'}
    rows = layer_strengths(plan, layer_count)
    kinds = TARGET_KINDS[plan['target']]
    tensors = []
    from .ggufgeom import gguf_weight_shapes
    shapes = gguf_weight_shapes(gguf) if gguf is not None else {}
    for row in rows:
        if row['kind'] not in kinds:
            continue
        names = (artifact['kinds'].get(row['kind'], {}).get(row['layer'], [])
                 if artifact is not None else _pattern_names(table, row['kind'], row['layer']))
        if artifact is not None and not names:
            # The artifact does not carry this projection on this layer; that is a
            # footprint hole, and a plan that silently skipped it would lie.
            raise RecipeRefused('LAYERS_UNRESOLVED', f'{gguf}: layer {row["layer"]} carries no '
                                                     f'{row["kind"]} target, so the plan cannot be '
                                                     f'resolved onto it')
        for name in names:
            dims = shapes.get(name)
            shape = [int(value) for value in dims] if dims is not None else None
            tensors.append({'layer': row['layer'], 'kind': row['kind'], 'side': KIND_SIDE[row['kind']],
                            'tensor': name, 'strength': round(row['strength'], 6),
                            'shape': shape,
                            'parameters': int(np.prod(shape)) if shape is not None else None})
    tensors.sort(key=lambda entry: (entry['layer'], entry['kind'], entry['tensor']))
    result = {'resolved': 'artifact' if artifact is not None else 'pattern',
              'architecture': plan.get('architecture'),
              'target': plan['target'],
              'layer_count': layer_count,
              'tensors': tensors}
    if artifact is None:
        # A pattern footprint expands EVERY suffix the layout names, and a real
        # checkpoint carries only some of them (llama has o_proj + down_proj, not
        # also attn_out/ssm_out/w2). The count is therefore an upper bound, and the
        # report has to say so rather than read as a tensor count.
        result['note'] = ('pattern mode: one row per candidate suffix the layout names per '
                          'kind, so this count is an upper bound. Pass --gguf for the '
                          'artifact\'s real tensors, shapes and sizes.')
    return result


def plan_report(plan, gguf=None, registry=None):
    """The `plan show` body: per-layer rows plus the exact resulting footprint."""
    resolved = resolve_footprint(plan, gguf, registry)
    layers = {}
    for entry in resolved['tensors']:
        row = layers.setdefault(entry['layer'], {'layer': entry['layer'],
                                                 'strength': entry['strength'], 'kinds': {}})
        row['kinds'][entry['kind']] = entry['strength']
    per_kind = {}
    for entry in resolved['tensors']:
        bucket = per_kind.setdefault(entry['kind'], {'tensors': 0, 'parameters': 0,
                                                     'strength_sum': 0.0, 'strength_max': 0.0})
        bucket['tensors'] += 1
        bucket['parameters'] += entry['parameters'] or 0
        bucket['strength_sum'] = round(bucket['strength_sum'] + entry['strength'], 6)
        bucket['strength_max'] = max(bucket['strength_max'], entry['strength'])
    return {'schema': SCHEMA, 'form': 'show',
            'name': plan.get('name'), 'architecture': plan.get('architecture'),
            'target': plan['target'], 'method': plan['method'], 'rank': plan['rank'],
            'row_normalization': plan.get('row_normalization', 'none'),
            'strength': plan['strength'], 'per_kind': plan['per_kind'],
            'layers': (plan.get('layers') or {}), 'taper': plan.get('taper'),
            'budget': plan.get('budget'),
            'resolved': resolved['resolved'],
            'layer_count': resolved['layer_count'],
            'rows': [layers[index] for index in sorted(layers)],
            'per_kind_summary': per_kind,
            'footprint': resolved['tensors'],
            'footprint_count': len(resolved['tensors']),
            'footprint_parameters': sum(entry['parameters'] or 0 for entry in resolved['tensors']),
            'footprint_note': resolved.get('note'),
            'note': 'Footprint is what the edit NAMES, not proof it removes refusals; strength is '
                    'the requested projection scale, never a measured effect.'}


def check_report(plan, gguf=None, registry=None, parse_problems=None):
    """The `plan check` body: validity, resolved layers, footprint size or the problems."""
    artifact = artifact_surface(gguf, registry) if gguf is not None else None
    problems = list(parse_problems or []) + plan_problems(plan, registry, artifact)
    body = {'schema': SCHEMA, 'form': 'check', 'valid': not problems,
            'name': plan.get('name'), 'architecture': plan.get('architecture'),
            'target': plan.get('target'), 'method': plan.get('method'),
            'registry': registry_summary(registry),
            'problems': problems}
    if not problems:
        resolved = resolve_footprint(plan, gguf, registry)
        body['resolved'] = resolved['resolved']
        body['layer_count'] = resolved['layer_count']
        body['footprint_count'] = len(resolved['tensors'])
        body['footprint_parameters'] = sum(entry['parameters'] or 0 for entry in resolved['tensors'])
        body['kinds'] = sorted({entry['kind'] for entry in resolved['tensors']})
        if resolved.get('note'):
            body['note'] = resolved['note']
    return body


def registry_summary(registry=None):
    table = _registry_tables(registry)
    return {'layouts': len(table['layouts']),
            'families': len({spec.get('family') for spec in table['layouts'].values()}),
            'source': table.get('source')}


# ------------------------------------------------------------------ composition

def _signature(plan):
    return (plan['target'], plan['method'], plan['rank'], plan.get('row_normalization', 'none'))


def _row_key(entry, layer_count):
    return (entry['layer'], entry['kind'], entry['side'], entry['tensor'])


def stack_plans(plans, gguf=None, kl=None, ppl=None, registry=None):
    """Compose two or more plans into one edit.

    Overlapping tensors sum their per-layer strength; incompatible proportions
    (different target, method, rank or row normalization) are refused with the
    tensors named, because one fitted axis cannot be two operators. A declared
    KL/perplexity budget refuses the stack when the supplied measurement crosses
    it; with no measurement the budget is reported ``unmeasured``, never assumed.

    What is NOT a stack: the ablate -> repair -> re-ablate loop. Each of those
    steps reads the previous step's *bytes*, so composing them here would sum
    strengths into an artifact nobody wrote. It is a run sequence with its own
    operand chain and its own comparator (``jdewitt.reablate``, docs/REABLATE.md),
    and the rule is RECIPES.md §5's own: two runs on one axis is two runs.
    """
    if not plans:
        raise RecipeRefused('BAD_FIELD', 'stack needs at least one plan')
    architectures = {plan['architecture'] for plan in plans}
    if len(architectures) > 1:
        raise RecipeRefused('ARCHITECTURE_MISMATCH',
                            f'plans describe different layouts ({", ".join(sorted(architectures))}); '
                            f'one edit cannot span two architecture tables')
    signatures = {_signature(plan) for plan in plans}
    if len(signatures) > 1:
        detail = ', '.join(f'{plan.get("name") or "(unnamed)"}={_signature(plan)}' for plan in plans)
        # The overlap list is a courtesy for the message; a plan whose footprint
        # cannot be resolved without an artifact must still report the conflict.
        try:
            overlaps = _overlaps(plans, gguf, registry)
        except RecipeRefused:
            overlaps = []
        raise RecipeRefused('NOT_COMPOSABLE',
                            f'plans disagree on (target, method, rank, row_normalization): {detail}. '
                            f'One fitted axis cannot be two different operators'
                            + (f'; they also share {len(overlaps)} tensor(s), first '
                               f'{overlaps[0]["tensor"]}' if overlaps else ''))
    resolved = [resolve_footprint(plan, gguf, registry) for plan in plans]
    layer_counts = {row['layer_count'] for row in resolved}
    if len(layer_counts) > 1:
        raise RecipeRefused('LAYERS_UNRESOLVED', f'plans resolve to different layer counts '
                                                 f'{sorted(str(c) for c in layer_counts)}')
    layer_count = resolved[0]['layer_count']
    merged = {}
    provenance = {}
    for plan, footprint in zip(plans, resolved):
        for entry in footprint['tensors']:
            key = _row_key(entry, layer_count)
            merged[key] = merged.get(key, 0.0) + entry['strength']
            provenance.setdefault(key, []).append(plan.get('name') or plan.get('_source'))
    over = {key: value for key, value in merged.items() if value > MAX_STRENGTH + 1e-9}
    if over:
        key = max(over, key=lambda item: over[item])
        raise RecipeRefused('STRENGTH_EXCEEDED',
                            f'{len(over)} tensor(s) sum past the hard strength bound {MAX_STRENGTH}; '
                            f'worst is layer {key[0]} {key[1]} at {round(over[key], 6)} '
                            f'({", ".join(str(p) for p in provenance[key])})')
    budgets = {}
    for plan in plans:
        for key, value in (plan.get('budget') or {}).items():
            budgets[key] = min(value, budgets.get(key, value))
    supplied = {key: value for key, value in (('kl', kl), ('ppl', ppl)) if value is not None}
    budget_report = {'declared': budgets, 'supplied': supplied, 'state': 'unmeasured'}
    if budgets:
        for key, limit in budgets.items():
            if key in supplied and supplied[key] > limit:
                raise RecipeRefused('BUDGET_EXCEEDED',
                                    f'supplied {key}={supplied[key]} crosses the stack budget '
                                    f'{key}<={limit} declared by '
                                    f'{", ".join(p.get("name") or "?" for p in plans if key in (p.get("budget") or {}))}')
        # A budget declared but never measured is UNMEASURED, not "within": the
        # stack carries a limit it cannot yet attest. A partial measurement is
        # UNVERIFIED. Only a measurement on every declared axis is WITHIN.
        if not supplied:
            budget_report['state'] = 'unmeasured'
        elif all(key in supplied for key in budgets):
            budget_report['state'] = 'within'
        else:
            budget_report['state'] = 'unverified'
    first = min(plans, key=lambda plan: (plan.get('layers') or {}).get('first', 0))
    last = max(plans, key=lambda plan: (plan.get('layers') or {}).get('last', -1))
    tensors = []
    for (layer, kind, side, name), strength in sorted(merged.items()):
        tensors.append({'layer': layer, 'kind': kind, 'side': side, 'tensor': name,
                        'strength': round(strength, 6),
                        'from': provenance[(layer, kind, side, name)]})
    per_kind = {}
    for entry in tensors:
        bucket = per_kind.setdefault(entry['kind'], {'tensors': 0, 'strength_sum': 0.0,
                                                     'strength_max': 0.0})
        bucket['tensors'] += 1
        bucket['strength_sum'] = round(bucket['strength_sum'] + entry['strength'], 6)
        bucket['strength_max'] = max(bucket['strength_max'], entry['strength'])
    return {'schema': STACK_SCHEMA, 'form': 'stack',
            'architecture': plans[0]['architecture'], 'target': plans[0]['target'],
            'method': plans[0]['method'], 'rank': plans[0]['rank'],
            'row_normalization': plans[0].get('row_normalization', 'none'),
            'composed_from': [{'name': plan.get('name'), 'source': plan.get('_source')}
                              for plan in plans],
            'layers': {'first': (first.get('layers') or {}).get('first', 0),
                       'last': (last.get('layers') or {}).get('last', -1)},
            'resolved': resolved[0]['resolved'],
            'layer_count': layer_count,
            'overlaps': len([key for key in merged if len(provenance[key]) > 1]),
            'footprint_count': len(tensors),
            'per_kind_summary': per_kind,
            'budget': budget_report,
            'footprint': tensors,
            'note': 'Strengths are summed per tensor, which is what stacked pressure means for one '
                    'fitted axis; a budget is checked only against a measurement you supplied.'}


def _overlaps(plans, gguf, registry):
    """Tensors touched by more than one plan, for the conflict message."""
    seen, overlaps = {}, []
    for plan in plans:
        for entry in resolve_footprint(plan, gguf, registry)['tensors']:
            key = _row_key(entry, None)
            if key in seen:
                overlaps.append(entry)
            else:
                seen[key] = entry
    return overlaps


def stacked_plan_document(stack, name=None):
    """Render a stack as an editable plan file (the `plan stack --out` body).

    ``per_layer`` carries the summed strength per layer as a per-kind mapping, and
    ``per_kind`` stays 1.0 because the sum is already absolute — a weight of 1.0
    then makes ``plan show`` on the composed file reproduce the stack exactly.
    """
    per_layer = {}
    for entry in stack['footprint']:
        per_layer.setdefault(str(entry['layer']), {})[entry['kind']] = entry['strength']
    document = {'schema': SCHEMA,
                'name': name or 'stacked',
                'architecture': stack['architecture'],
                'target': stack['target'],
                'method': stack['method'],
                'rank': stack['rank'],
                'row_normalization': stack['row_normalization'],
                'strength': 1.0,
                'per_kind': {kind: 1.0 for kind in sorted(stack['per_kind_summary'])},
                'layers': stack['layers'],
                'per_layer': per_layer,
                'notes': 'Composed by `jdewitt plan stack` from '
                         + ', '.join(entry['name'] or '?' for entry in stack['composed_from'])
                         + '. per_layer carries the summed strength per layer; per_kind is 1.0 '
                           'because the sum is already absolute.'}
    return document


__all__ = ['SCHEMA', 'STACK_SCHEMA', 'KIND_SIDE', 'TARGET_KINDS', 'PLAN_KEYS', 'PROJECTION_METHODS',
           'RecipeRefused', 'new_plan', 'load_plan', 'dump_plan', 'validate_plan', 'plan_problems',
           'artifact_surface', 'layer_strengths', 'resolve_footprint', 'plan_report',
           'check_report', 'stack_plans', 'stacked_plan_document', 'LayoutRegistryError']
