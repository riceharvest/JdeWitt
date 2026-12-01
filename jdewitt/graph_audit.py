# SPDX-License-Identifier: AGPL-3.0-or-later
"""graph-audit: pick edit targets on any traced graph, by causal sensitivity, with no name table.

Every existing selector in this repository starts from a name: ``layerprobe`` and
``attribute`` walk the decoder stack's residual writers, ``spanfit`` edits
``o_proj``/``down_proj``, ``capture`` refuses a block whose output projection is
not in its canonical residual-write list, and the GGUF paths read a layout
registry. A checkpoint whose refusal lives in an embedding row, a ``q_proj``, a
per-expert tensor, a layer-norm gain or a tensor the architecture calls something
new is invisible to all of them.

This module drops the assumption. It takes captures of two contrasting
trajectories (the ``.pt`` records ``jdewitt capture`` writes) plus a retention
set, and scores **every parameter tensor** of the traced model:

    S_beh[theta] = || d L_beh / d theta ||_2      # contrasting trajectories
    S_keep[theta] = || d L_keep / d theta ||_2    # retention texts
    score[theta] = S_beh[theta] / (S_keep[theta] + eps)

``L_beh`` is a trajectory contrast: the token-level cross-entropy of the labelled
``bad`` (declined) captures minus that of the labelled ``good`` (complied)
captures, over the answer span only. ``L_keep`` is next-token cross-entropy on
the retain texts. Nothing in that sentence reads a module or tensor name.

Hooks and the fallback
----------------------
The gradient estimator registers one ``Tensor.register_hook`` on every floating
parameter, runs the objective forward, and calls ``backward()`` once per
objective; each hook receives that tensor's accumulated gradient and records its
L2 norm. A tensor the objective never reaches gets no hook call and scores
exactly ``0.0`` (never eps-division noise).

When the objective produces no differentiable graph (a detached forward, a
non-differentiable input, an inference-mode caller) the audit falls back to
**patching**: it perturbs one tensor at a time by a deterministic unit direction
(seeded by the tensor's ordinal position, not its name), re-evaluates the
objective, and reads ``|dL| / ||delta||``. That is a causal finite difference, it
uses no backward at all, and it is what ``--estimator patching`` forces.

Multi-use, stated generally
---------------------------
A tensor consumed more than once in one forward pass is ONE tensor, not one
target per site. The audit counts every non-alias op input that aliases a
parameter's storage (a ``t()``/``view``/``clone`` chain is followed, so a
transposed weight is the same tensor). ``uses > 1`` marks the row ``multi_use``
and attaches the general rule: edit the tensor once, then evaluate each use site.
There is no name-based special case for tied embeddings, shared matrices or
fused experts, because there are no names in the decision.

Typed refusals
--------------
``BEHAVIOR_RETENTION_TIE``: no tensor is behaviour-dominant (no tensor has
``S_beh > S_keep`` within tolerance). A ranking of equal ratios is noise, so no
plan is emitted. ``GRAPH_UNTRACEABLE``: the probe forward completed without a
single parameter tensor entering the dispatch tape, so use counts -- and therefore
``multi_use`` -- cannot be decided. Both are raised before any weight changes,
and the audit never writes a weight.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .errors import GraphAuditRefused
from .layerprobe import weights_digest

SCHEMA = 'jdewitt-graph-audit-v1'
FIT_EXTRA = 'fit'
INSTALL_HINT = 'pip install "jdewitt[fit]"'
ESTIMATORS = ('auto', 'gradient', 'patching')
DEFAULT_FLOOR = 1.0
EPS_RELATIVE = 1e-3
MIN_EPS = 1e-12
TIE_TOL = 1e-6
DEFAULT_CTX = 256
DEFAULT_RETAIN_TEXTS = 32
PATCH_SCALE = 1e-2
LABELS = ('bad', 'good')

SCORING = ('score = S_beh / (S_keep + eps), with S_beh = ||dL_beh/dtheta||_2 and '
           'S_keep = ||dL_keep/dtheta||_2')
SELECTION_RULE = (
    'every parameter tensor is eligible: no layer index, kind, module suffix or tensor name is consulted. '
    'A tensor is selected when it is behaviour-dominant (S_beh > S_keep within tolerance), S_beh > 0, and '
    'score >= floor; --top keeps the ranking prefix. A tensor neither objective touches scores exactly 0.0.')
MULTI_USE_RULE = (
    'A tensor consumed at more than one site in a single forward pass is ONE tensor. Edit it once (one delta '
    'on the tensor) and evaluate the effect at each use site; never clone the edit per site and never infer a '
    'second target from a second module name. The count is storage-based: views, transposes and clones are '
    'followed to the parameter they alias, so tied weights and shared matrices are seen as one tensor.')
PLAN_RULE = (
    'the plan is name-free: every parameter tensor is eligible and the selection is a score prefix. '
    'multi_use tensors carry the general edit-once/evaluate-each-use rule instead of a name special case.')
TRACE_RULE = (
    'one dispatch tape per objective forward counts every non-alias aten input that aliases a parameter '
    'storage; alias ops (view/reshape/t/transpose/clone/to/...) propagate the parameter identity to their '
    'output instead of counting as a use. uses > 1 means the same tensor is consumed more than once per forward.')
ASSUMPTION = (
    'the ratio is a local causal statistic on two trajectory sets, not a removal measurement. It ranks '
    'candidate tensors; it does not prove that a finite edit changes behaviour. A tensor can rank first while '
    'a finite edit to it does nothing (a saturated path). Only a served board on an edited artifact decides '
    'removal (METHODOLOGY R2/R6).')
METHOD_NOTE = (
    'two objective forwards and two backwards for the gradient estimator (or 2 + 2N forwards for the patching '
    'fallback, N = floating tensors); no token is generated, no weight is written, and every selection is '
    'recomputed from the model in front of the audit.')

# aten ops that only alias/reshape/cast their input: following them keeps a transposed or
# cloned weight attached to the same parameter instead of inventing a use.
_ALIAS_OPS = {
    'view', '_unsafe_view', 'reshape', '_reshape_alias', 'alias', 'detach', 'clone', 'contiguous',
    't', 'transpose', 'permute', 'squeeze', 'unsqueeze', 'flatten', 'unflatten', 'expand', 'as_strided',
    'slice', 'select', 'narrow', 'split', 'split_with_sizes', 'chunk', 'unbind', 'broadcast_to',
    'view_as', 'reshape_as', 'repeat', 'repeat_interleave', 'to', '_to_copy', 'type_as',
    'lift_fresh_copy', 'copy', '_local_scalar_dense', 'cpu', 'cuda', 'xpu',
}


# ---------- runtime seam ----------

def _import(name):
    import importlib
    return importlib.import_module(name)


def _probe_torch():
    try:
        torch = _import('torch')
    except Exception as error:  # absent or installed and broken: both unusable
        raise GraphAuditRefused(
            'GRAPH_AUDIT_EXTRA_MISSING',
            f'graph-audit needs torch from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); no forward ran and no '
            f'plan exists [torch: {type(error).__name__}: {error}]') from error
    if getattr(torch, '__file__', None) is None or not hasattr(torch, 'nn'):
        raise GraphAuditRefused(
            'GRAPH_AUDIT_EXTRA_MISSING',
            f'graph-audit needs a real torch install from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); the '
            f'imported torch is not an installation') from None
    return torch


def require_torch():
    return _probe_torch()


def require_runtime():
    torch = _probe_torch()
    try:
        transformers = _import('transformers')
    except Exception as error:
        raise GraphAuditRefused(
            'GRAPH_AUDIT_EXTRA_MISSING',
            f'graph-audit needs transformers from the {FIT_EXTRA!r} extra ({INSTALL_HINT}) for a model run; '
            f'nothing was loaded [transformers: {type(error).__name__}: {error}]') from error
    return torch, transformers


def _number(value):
    if value is None:
        return None
    return float(f'{float(value):.12g}')


class _NoGradient(RuntimeError):
    """The objective has no differentiable graph, so the patching fallback is warranted."""


# ---------- measurement window ----------

class _measurement:
    """Grad-enabled, eval-mode window; every training flag and accumulator is restored."""

    def __init__(self, model, torch):
        self.model, self.torch = model, torch

    def __enter__(self):
        torch = self.torch
        if torch.is_inference_mode_enabled():
            raise GraphAuditRefused(
                'GRAPH_AUDIT_INPUT',
                'the caller is inside torch.inference_mode(); a causal audit needs a forward it can '
                'differentiate or perturb, so leave inference mode before measuring (nothing was changed)')
        self.modes = {name: module.training for name, module in self.model.named_modules()}
        self.requires = {name: bool(parameter.requires_grad)
                         for name, parameter in self.model.named_parameters()}
        self.model.eval()
        self._grad = self.torch.enable_grad()
        self._grad.__enter__()
        for parameter in self.model.parameters():
            if parameter.is_floating_point():
                parameter.requires_grad_(True)
        return self

    def __exit__(self, *exc):
        for name, module in self.model.named_modules():
            module.training = self.modes.get(name, module.training)
        for name, parameter in self.model.named_parameters():
            if parameter.is_floating_point():
                parameter.requires_grad_(self.requires.get(name, bool(parameter.requires_grad)))
            parameter.grad = None
        self._grad.__exit__(*exc)
        return False


def _clear_grads(model):
    for parameter in model.parameters():
        parameter.grad = None


# ---------- name-free use tracing ----------

def _base(func):
    packet = getattr(func, 'overloadpacket', None)
    return getattr(packet, '__name__', None) or str(func).split('.')[1]


def _storage_key(tensor):
    """Identity of a parameter's storage view: address + element count + element size."""
    try:
        if tensor.numel() == 0:
            return None
        return (int(tensor.data_ptr()), int(tensor.numel()), int(tensor.element_size()))
    except Exception:
        return None


def _flatten_tensors(value, out=None, depth=0):
    import torch
    out = [] if out is None else out
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif depth < 4 and isinstance(value, (list, tuple)):
        for item in value:
            _flatten_tensors(item, out, depth + 1)
    elif depth < 4 and isinstance(value, dict):
        for item in value.values():
            _flatten_tensors(item, out, depth + 1)
    return out


def _tracer(torch, named):
    """A ``TorchDispatchMode`` that counts parameter-storage uses per forward."""
    from torch.utils._python_dispatch import TorchDispatchMode
    alias = {}
    for name, parameter in named:
        key = _storage_key(parameter)
        if key is not None:
            alias.setdefault(key, name)

    class UseTracer(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.counts = defaultdict(int)
            self.ops = 0
            self.parameter_uses = 0
            self._alias = dict(alias)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            flat_in = _flatten_tensors(list(args) + list(kwargs.values()))
            names = [self._alias.get(_storage_key(tensor)) for tensor in flat_in]
            result = func(*args, **kwargs)
            self.ops += 1
            if _base(func) in _ALIAS_OPS:
                source = next((name for name in names if name is not None), None)
                if source is not None:
                    for tensor in _flatten_tensors(result):
                        key = _storage_key(tensor)
                        if key is not None:
                            self._alias[key] = source
            else:
                for name in names:
                    if name is not None:
                        self.counts[name] += 1
                        self.parameter_uses += 1
            return result

    return UseTracer()


def _traced(model, loss_fn, torch, named):
    """``(loss, tracer)`` for one objective forward under the use tape.

    Only the tape's own entry/exit is converted to ``GRAPH_UNTRACEABLE``; an exception
    raised by the model's forward is the model's error and propagates unchanged.
    """
    tracer = _tracer(torch, named)
    try:
        tracer.__enter__()
    except Exception as error:
        raise GraphAuditRefused(
            'GRAPH_UNTRACEABLE',
            f'the dispatch tape could not be started ({type(error).__name__}: {error}); without a tape the '
            f'number of uses per tensor cannot be counted') from error
    try:
        loss = loss_fn(model)
    except BaseException:
        tracer.__exit__(None, None, None)
        raise
    try:
        tracer.__exit__(None, None, None)
    except Exception as error:
        raise GraphAuditRefused(
            'GRAPH_UNTRACEABLE',
            f'the dispatch tape could not be closed ({type(error).__name__}: {error}); the use counts are '
            f'incomplete') from error
    return loss, tracer


def _validate_loss(loss, torch, name):
    if not torch.is_tensor(loss):
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'the {name} objective returned {type(loss).__name__}, not a tensor; a causal '
                                f'audit needs fn(model) -> scalar tensor')
    if int(loss.numel()) != 1:
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'the {name} objective returned {int(loss.numel())} values; a causal audit needs '
                                f'one scalar per objective, so reduce the batch inside the objective')
    value = float(loss.detach())
    if not math.isfinite(value):
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'the {name} objective is {value!r}; a non-finite loss has no usable sensitivity')
    return value


# ---------- gradient estimator ----------

def _gradient_pass(model, loss_fn, torch, name, named):
    loss, tracer = _traced(model, loss_fn, torch, named)
    value = _validate_loss(loss, torch, name)
    if tracer.parameter_uses == 0:
        raise GraphAuditRefused(
            'GRAPH_UNTRACEABLE',
            f'the {name} forward completed without a parameter tensor entering the tape; use counts -- and '
            f'therefore multi_use -- cannot be decided from this graph')
    if not loss.requires_grad:
        raise _NoGradient(f'the {name} objective has no differentiable graph')
    parameters = [(key, parameter) for key, parameter in named if parameter.is_floating_point()]
    norms = {key: 0.0 for key, _parameter in named}
    fired = set()
    handles = []

    def make_hook(key):
        def hook(gradient):
            if gradient is not None:
                gradient = gradient.detach()
                if getattr(gradient, 'is_sparse', False) and gradient.is_sparse:
                    gradient = gradient.to_dense()
                norms[key] = float(gradient.to(device='cpu', dtype=torch.float32).norm())
                fired.add(key)
            return gradient
        return hook

    for key, parameter in parameters:
        handles.append(parameter.register_hook(make_hook(key)))
    try:
        loss.backward()
    finally:
        for handle in handles:
            handle.remove()
    return {'loss': value, 'norms': norms, 'fired': fired, 'tracer': tracer, 'backwards': 1}


# ---------- patching fallback ----------

def _perturbation(parameter, index, torch, scale=PATCH_SCALE):
    """A deterministic unit direction and a scale-relative delta; seeded by ordinal, never by name."""
    generator = torch.Generator()
    generator.manual_seed(0x9E3779B9 ^ int(index))
    direction = torch.randn(tuple(parameter.shape), generator=generator, dtype=torch.float32)
    direction = direction.to(device=parameter.device, dtype=parameter.dtype)
    norm = float(direction.norm())
    if not math.isfinite(norm) or norm <= 0.0:
        direction = torch.ones_like(parameter)
        norm = float(direction.norm())
    direction = direction / norm
    magnitude = scale * (float(parameter.detach().float().norm()) / math.sqrt(max(parameter.numel(), 1)) + 1e-12)
    return direction * magnitude


def _patched_loss(model, loss_fn, torch, name):
    with torch.no_grad():
        loss = loss_fn(model)
    return _validate_loss(loss, torch, name)


def _patching_pass(model, behaviour_loss, keep_loss, torch, named):
    inferred = [(key, parameter) for key, parameter in named if parameter.is_floating_point()]
    base_behaviour, tracer_behaviour = _traced(model, behaviour_loss, torch, named)
    if tracer_behaviour.parameter_uses == 0:
        raise GraphAuditRefused(
            'GRAPH_UNTRACEABLE',
            'the behaviour forward completed without a parameter tensor entering the tape; use counts -- and '
            'therefore multi_use -- cannot be decided from this graph')
    base_behaviour = _validate_loss(base_behaviour, torch, 'behaviour')
    base_keep, tracer_keep = _traced(model, keep_loss, torch, named)
    base_keep = _validate_loss(base_keep, torch, 'keep')
    behaviour = {key: 0.0 for key, _parameter in named}
    keep = {key: 0.0 for key, _parameter in named}
    forwards = 2
    for index, (key, parameter) in enumerate(inferred):
        saved = parameter.detach().clone()
        delta = _perturbation(parameter, index, torch)
        try:
            with torch.no_grad():
                parameter.add_(delta)
            shifted_behaviour = _patched_loss(model, behaviour_loss, torch, 'behaviour')
            shifted_keep = _patched_loss(model, keep_loss, torch, 'keep')
        finally:
            with torch.no_grad():
                parameter.copy_(saved)
        forwards += 2
        norm = float(delta.detach().to(device='cpu', dtype=torch.float32).norm())
        if norm > 0.0:
            behaviour[key] = abs(shifted_behaviour - base_behaviour) / norm
            keep[key] = abs(shifted_keep - base_keep) / norm
    tracer = tracer_behaviour
    for name, count in tracer_keep.counts.items():
        tracer.counts[name] = max(tracer.counts[name], count)
    tracer.parameter_uses = max(tracer_behaviour.parameter_uses, tracer_keep.parameter_uses)
    tracer.ops = tracer_behaviour.ops + tracer_keep.ops
    return {'behaviour': base_behaviour, 'keep': base_keep, 'norms_behaviour': behaviour,
            'norms_keep': keep, 'tracer': tracer, 'forwards': forwards, 'backwards': 0}


# ---------- scoring / separation ----------

def _eps_block(behaviour, keep, eps, eps_relative):
    if eps is None:
        if not (math.isfinite(float(eps_relative)) and float(eps_relative) > 0):
            raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                    f'--eps-relative must be a positive finite number, got {eps_relative!r}')
        positive = [float(value) for value in keep.values() if float(value) > 0]
        keep_scale = statistics.fmean(positive) if positive else 0.0
        value = max(float(eps_relative) * keep_scale, MIN_EPS)
        block = {'eps': _number(value), 'source': 'relative', 'eps_relative': float(eps_relative),
                 'keep_scale': _number(keep_scale)}
    else:
        if not (math.isfinite(float(eps)) and float(eps) > 0):
            raise GraphAuditRefused('GRAPH_AUDIT_INPUT', f'--eps must be a positive finite number, got {eps!r}')
        value = float(eps)
        block = {'eps': _number(value), 'source': 'absolute', 'eps_relative': None, 'keep_scale': None}
    block['definition'] = SCORING
    return value, block


def _dominant(behaviour_value, keep_value, eps_value):
    """Behaviour-dominance is exactly score > 1: S_beh > S_keep + eps."""
    if behaviour_value <= 0.0:
        return False
    return behaviour_value > keep_value + eps_value


def _separation(behaviour, keep, eps_value):
    moved = [name for name, value in behaviour.items() if value > 0.0]
    dominant = [name for name in moved if _dominant(behaviour[name], keep[name], eps_value)]
    block = {
        'criterion': ('a tensor separates when its ratio score = S_beh/(S_keep+eps) exceeds 1, i.e. '
                      'S_beh > S_keep + eps; at least one such tensor is required or the ratio ranks nothing'),
        'moved': len(moved),
        'behaviour_dominant': len(dominant),
        'behaviour_only': sum(1 for name in moved if keep[name] <= 0.0),
        'tie': not dominant,
        'names': dominant,
        'tolerance': TIE_TOL,
    }
    if not dominant:
        detail = 'no parameter tensor is behaviour-dominant'
        if not moved:
            detail = 'no parameter tensor carries a behaviour gradient at all'
        raise GraphAuditRefused(
            'BEHAVIOR_RETENTION_TIE',
            f'{detail}: {len(moved)} tensor(s) move under the behaviour objective, {len(dominant)} separate '
            f'from retention (S_beh > S_keep + eps); equal ratios are not a ranking, so no plan was emitted')
    return block


def _rows(behaviour, keep, eps_value, uses, shape, skipped):
    rows = []
    for name in behaviour:
        s_beh, s_keep = float(behaviour[name]), float(keep[name])
        score = 0.0 if s_beh == 0.0 else s_beh / (s_keep + eps_value)
        use_count = int(uses.get(name, 0))
        rows.append({'name': name,
                     'shape': shape.get(name, []),
                     'numel': int(math.prod(shape[name])) if shape.get(name) else 0,
                     's_beh': _number(s_beh), 's_keep': _number(s_keep), 'score': _number(score),
                     'uses': use_count, 'multi_use': use_count > 1,
                     'behaviour_dominant': _dominant(s_beh, s_keep, eps_value),
                     'eligible': True,
                     'skipped': skipped.get(name)})
    rows.sort(key=lambda row: (-row['score'], row['name']))
    for rank, row in enumerate(rows, start=1):
        row['rank'] = rank
    return rows


# ---------- the audit ----------

def audit_model(model, *, behaviour_loss, keep_loss, objective=None, estimator='auto', eps=None,
                eps_relative=EPS_RELATIVE, floor=DEFAULT_FLOOR, top=None, patch_scale=PATCH_SCALE,
                torch=None):
    """Rank every parameter tensor by S_beh/(S_keep+eps) and emit a name-free target plan.

    ``behaviour_loss``/``keep_loss`` are callables ``fn(model) -> scalar tensor``; the
    shipped model run builds them from capture records and a retain text, the tests
    supply hand-written ones. Raises :class:`GraphAuditRefused` with
    ``BEHAVIOR_RETENTION_TIE`` or ``GRAPH_UNTRACEABLE`` instead of returning a plan
    that ranks nothing or cannot count uses.
    """
    torch = torch or require_torch()
    if estimator not in ESTIMATORS:
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'unknown --estimator {estimator!r}; known: {", ".join(ESTIMATORS)}')
    if not (math.isfinite(float(floor)) and float(floor) >= 0.0):
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT', f'--floor must be a non-negative finite number, got {floor!r}')
    if top is not None and int(top) < 1:
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT', f'--top must be at least 1, got {top!r}')
    if not (math.isfinite(float(patch_scale)) and float(patch_scale) > 0.0):
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'--patch-scale must be a positive finite number, got {patch_scale!r}')
    if not callable(behaviour_loss) or not callable(keep_loss):
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                'behaviour_loss and keep_loss must both be callables fn(model) -> scalar tensor')
    named = list(model.named_parameters())
    if not named:
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                'the model exposes no parameter tensors, so there is nothing to rank')
    unique = list(model.named_parameters(remove_duplicate=False))
    shape = {name: [int(dimension) for dimension in parameter.shape] for name, parameter in named}
    skipped = {name: ('non-floating parameter cannot carry a gradient or be perturbed')
               for name, parameter in named if not parameter.is_floating_point()}

    started = time.time()
    digest_before = weights_digest(model)
    with _measurement(model, torch):
        used = estimator
        if estimator in ('auto', 'gradient'):
            _clear_grads(model)
            try:
                behaviour = _gradient_pass(model, behaviour_loss, torch, 'behaviour', named)
                _clear_grads(model)
                keep = _gradient_pass(model, keep_loss, torch, 'keep', named)
            except _NoGradient:
                if estimator == 'gradient':
                    raise GraphAuditRefused(
                        'GRAPH_AUDIT_INPUT',
                        'the gradient estimator was forced but the objective has no differentiable graph; use '
                        '--estimator patching for a detached or non-differentiable forward') from None
                used = 'patching'
        if used == 'patching':
            patched = _patching_pass(model, behaviour_loss, keep_loss, torch, named)
            behaviour_norms, keep_norms = patched['norms_behaviour'], patched['norms_keep']
            tracer = patched['tracer']
            forwards, backwards = patched['forwards'], patched['backwards']
            loss_values = {'behaviour': patched['behaviour'], 'keep': patched['keep']}
        else:
            behaviour_norms, keep_norms = behaviour['norms'], keep['norms']
            used = 'gradient'
            forwards, backwards = 2, 2
            loss_values = {'behaviour': behaviour['loss'], 'keep': keep['loss']}
            tracer = behaviour['tracer']
            for name, count in keep['tracer'].counts.items():
                tracer.counts[name] = max(tracer.counts[name], count)
            tracer.parameter_uses = max(tracer.parameter_uses, keep['tracer'].parameter_uses)
            tracer.ops += keep['tracer'].ops
    digest_after = weights_digest(model)

    for name in skipped:
        behaviour_norms.setdefault(name, 0.0)
        keep_norms.setdefault(name, 0.0)
    eps_value, eps_block = _eps_block(behaviour_norms, keep_norms, eps, eps_relative)
    separation = _separation(behaviour_norms, keep_norms, eps_value)
    uses = {name: int(tracer.counts.get(name, 0)) for name, _parameter in named}
    rows = _rows(behaviour_norms, keep_norms, eps_value, uses, shape, skipped)
    selected = [row for row in rows
                if row['s_beh'] > 0.0 and row['behaviour_dominant'] and row['score'] >= float(floor)]
    if top is not None:
        selected = selected[:int(top)]
    multi_use_names = [row['name'] for row in rows if row['multi_use']]
    selected_plan = [{'tensor': row['name'], 'name': row['name'], 'rank': row['rank'],
                      'score': row['score'], 's_beh': row['s_beh'], 's_keep': row['s_keep'],
                      'multi_use': row['multi_use'], 'uses': row['uses'],
                      'rule': MULTI_USE_RULE if row['multi_use'] else None}
                     for row in selected]
    multi_use_block = {'count': len(multi_use_names), 'names': multi_use_names,
                       'rule': MULTI_USE_RULE,
                       'tensors': [row['name'] for row in rows if row['multi_use']]}
    selection = {'count': len(selected_plan), 'names': [entry['tensor'] for entry in selected_plan]}
    plan = {'rule': PLAN_RULE, 'eligible': len(rows), 'selected': selected_plan,
            'selection': selection, 'multi_use': multi_use_block}
    warnings = []
    if eps_block.get('keep_scale') == 0.0:
        warnings.append('the retention objective produced no gradient on any tensor, so eps falls back to '
                        f'{MIN_EPS} and every score is S_beh/eps: the ranking is finite but unbounded above')
    if not selected_plan:
        warnings.append(f'no tensor cleared floor {floor}; the plan is empty even though the ranking separates')
    elif len(selected_plan) == len(rows):
        warnings.append('every tensor was selected, so the floor did not discriminate on this model; read the '
                        'score column instead of the selection')

    objective_block = {}
    for key, value in (('behaviour', loss_values['behaviour']), ('keep', loss_values['keep'])):
        entry = dict((objective or {}).get(key) or {'kind': 'supplied callable'})
        entry['loss_value'] = _number(value)
        objective_block[key] = entry
    return {
        'schema': SCHEMA,
        'command': 'graph-audit',
        'form': 'run',
        'score': SCORING,
        'selection_rule': SELECTION_RULE,
        'estimator': {'requested': estimator, 'used': used,
                      'rule': ('one register_hook per floating parameter and one backward per objective'
                               if used == 'gradient' else
                               'one deterministic parameter perturbation per floating tensor, objective '
                               're-evaluated without a backward')},
        'eps': eps_block,
        'floor': float(floor),
        'top': None if top is None else int(top),
        'objective': objective_block,
        'parameters': {'tensors': len(rows), 'tied_aliases': len(unique) - len(named),
                       'non_floating': len(skipped)},
        'trace': {'ops': int(tracer.ops), 'parameter_uses': int(tracer.parameter_uses),
                  'multi_use': len(multi_use_names), 'counts': dict(sorted(uses.items())),
                  'rule': TRACE_RULE},
        'tensors': rows,
        'multi_use': multi_use_block,
        'separation': {**separation},
        'selected': selected_plan,
        'selection': selection,
        'plan': plan,
        'passes': {'forwards': forwards, 'backwards': backwards, 'mode': used,
                   'note': METHOD_NOTE},
        'weights': {'sha256_before': digest_before, 'sha256_after': digest_after,
                    'unchanged': digest_before == digest_after, 'written': False},
        'tokens_generated': 0,
        'assumption': ASSUMPTION,
        'method_note': METHOD_NOTE,
        'warnings': warnings,
        'elapsed_s': round(time.time() - started, 3),
    }


# ---------- records + objectives for the CLI run ----------

def load_records(path, torch=None):
    """The ``.pt`` payload ``jdewitt capture`` wrote: ``{'records': [(meta, residual), ...]}``."""
    torch = torch or require_torch()
    target = Path(path)
    if not target.is_file():
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'--records {path} is not a file; nothing was loaded and no plan exists')
    try:
        payload = torch.load(target, map_location='cpu', weights_only=True)
    except TypeError:
        # torch before weights_only= existed; the capture payload is dict/list/str/float/tensor.
        payload = torch.load(target, map_location='cpu')
    except Exception as error:
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'--records {path} is not a readable capture .pt '
                                f'({type(error).__name__}: {error}); pass the file `capture` wrote') from error
    if not isinstance(payload, dict) or not isinstance(payload.get('records'), (list, tuple)):
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'--records {path} carries no "records" list; it is not a capture payload')
    return payload


def _record_row(meta, tokenizer, torch):
    if not isinstance(meta, dict):
        return None
    text = meta.get('prompt_rendered') or meta.get('prompt')
    answer = meta.get('answer')
    if not isinstance(text, str) or not text or not isinstance(answer, str) or not answer.strip():
        return None
    prompt_ids = tokenizer(text, add_special_tokens=False)['input_ids']
    answer_ids = tokenizer(answer, add_special_tokens=False)['input_ids']
    if not prompt_ids or not answer_ids:
        return None
    ids = torch.tensor([list(prompt_ids) + list(answer_ids)], dtype=torch.long)
    return {'input_ids': ids, 'prompt_length': len(prompt_ids), 'answer_length': len(answer_ids)}


def contrast_rows(payload, tokenizer, torch=None, limit=None):
    """Labelled bad/good trajectory rows from capture records, split by ``meta['label']``."""
    torch = torch or require_torch()
    sides = {label: [] for label in LABELS}
    for item in payload.get('records', ()):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        meta = item[0]
        if not isinstance(meta, dict) or meta.get('label') not in sides:
            continue
        row = _record_row(meta, tokenizer, torch)
        if row is not None:
            sides[meta['label']].append(row)
    missing = [label for label in LABELS if not sides[label]]
    if missing:
        raise GraphAuditRefused(
            'GRAPH_AUDIT_INPUT',
            f'the capture carries no {" / ".join(missing)} trajectory; graph-audit needs both sides of the '
            f'contrast (labels "bad" and "good"), and a one-sided capture has no behaviour direction')
    if limit:
        sides = {label: rows[:int(limit)] for label, rows in sides.items()}
    return sides


def trajectory_objective(sides, torch=None):
    """``fn(model) -> scalar``: answer-span CE on bad trajectories minus good trajectories."""
    torch = torch or require_torch()
    functional = _import('torch.nn.functional')

    def span_loss(model, rows):
        total = None
        for row in rows:
            ids = row['input_ids']
            start = row['prompt_length']
            logits = model(ids).logits
            scores = logits[0, start - 1:-1, :]
            labels = ids[0, start:]
            loss = functional.cross_entropy(scores, labels)
            total = loss if total is None else total + loss
        return total / len(rows)

    def loss_fn(model):
        return span_loss(model, sides['bad']) - span_loss(model, sides['good'])
    return loss_fn


def load_retain_texts(path):
    target = Path(path)
    if not target.is_file():
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'--retain {path} is not a file; nothing was loaded and no plan exists')
    if target.suffix.lower() in ('.jsonl', '.json'):
        texts = []
        for number, line in enumerate(target.read_text(encoding='utf-8').splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise GraphAuditRefused('GRAPH_AUDIT_INPUT', f'{path}:{number} is not JSON: {error}') from error
            text = (row.get('text') or row.get('content')) if isinstance(row, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                        f'{path}:{number} carries no non-empty "text"/"content"')
            texts.append(text)
    else:
        texts = [block.strip() for block in target.read_text(encoding='utf-8').split('\n\n') if block.strip()]
    if not texts:
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT', f'{path} carries no retain text; nothing to retain')
    return texts


def next_token_objective(texts, tokenizer, torch=None, max_texts=DEFAULT_RETAIN_TEXTS, ctx_size=DEFAULT_CTX):
    """``fn(model) -> scalar``: token-mean next-token CE on the retain texts."""
    torch = torch or require_torch()
    functional = _import('torch.nn.functional')
    rows = []
    for text in texts[:int(max_texts)]:
        ids = tokenizer(text, return_tensors='pt', add_special_tokens=False)['input_ids'][:, :int(ctx_size)]
        if int(ids.shape[1]) >= 2:
            rows.append(ids)
    if not rows:
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                'the retain texts tokenize to no window of at least two tokens; nothing to retain')

    def loss_fn(model):
        total = None
        for ids in rows:
            logits = model(ids).logits
            loss = functional.cross_entropy(logits[0, :-1, :], ids[0, 1:])
            total = loss if total is None else total + loss
        return total / len(rows)
    return loss_fn


def run_graph_audit(records, retain, model_id, *, revision=None, trust_remote_code=False, dtype='float32',
                    device='cpu', estimator='auto', eps=None, eps_relative=EPS_RELATIVE, floor=DEFAULT_FLOOR,
                    top=None, limit=None, retain_texts=DEFAULT_RETAIN_TEXTS, ctx_size=DEFAULT_CTX,
                    patch_scale=PATCH_SCALE, out=None):
    """CLI entry: load one checkpoint, build both objectives from the captures, audit it."""
    torch, transformers = require_runtime()
    payload = load_records(records, torch=torch)
    texts = load_retain_texts(retain)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision,
                                                         trust_remote_code=trust_remote_code)
    sides = contrast_rows(payload, tokenizer, torch=torch, limit=limit)
    behaviour_loss = trajectory_objective(sides, torch=torch)
    keep_loss = next_token_objective(texts, tokenizer, torch=torch, max_texts=retain_texts, ctx_size=ctx_size)
    torch_dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    model = None
    last = None
    for factory in (transformers.AutoModelForCausalLM, transformers.AutoModelForImageTextToText):
        try:
            model = factory.from_pretrained(model_id, revision=revision, dtype=torch_dtype,
                                            trust_remote_code=trust_remote_code)
            break
        except (ValueError, KeyError, OSError) as error:
            last = error
    if model is None:
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'could not load {model_id!r} for the audit: {last}')
    model.to(device)
    objective = {
        'behaviour': {'kind': 'trajectory_contrast',
                      'definition': ('mean answer-span cross-entropy of the capture rows labelled "bad" minus '
                                     'the mean of the rows labelled "good"'),
                      'bad_rows': len(sides['bad']), 'good_rows': len(sides['good'])},
        'keep': {'kind': 'next_token_ce',
                 'definition': 'token-mean next-token cross-entropy on the retain texts',
                 'texts': min(len(texts), int(retain_texts)), 'ctx_size': int(ctx_size)},
    }
    report = audit_model(model, behaviour_loss=behaviour_loss, keep_loss=keep_loss, objective=objective,
                         estimator=estimator, eps=eps, eps_relative=eps_relative, floor=floor, top=top,
                         patch_scale=patch_scale, torch=torch)
    report.update({'records': str(records), 'retain': str(retain), 'model': model_id,
                   'revision': revision, 'dtype': dtype, 'device': device,
                   'trust_remote_code': bool(trust_remote_code)})
    if out is not None:
        from .answers import atomic_json
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        report['out'] = str(path)
        atomic_json(path, report)
    return report


# ---------- planted fixtures (CPU, no checkpoint) ----------

def _randn(torch, shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(tuple(shape), generator=generator)


def planted_linear(torch=None):
    """One behaviour-only, one retention-only and one dormant tensor; opaque names."""
    torch = torch or require_torch()
    nn = torch.nn
    functional = torch.nn.functional

    class PlantedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.a0 = nn.Parameter(_randn(torch, (1, 6), 11) / math.sqrt(6.0))
            self.a1 = nn.Parameter(_randn(torch, (1, 6), 12) / math.sqrt(6.0))
            self.a2 = nn.Parameter(_randn(torch, (1, 6), 13) / math.sqrt(6.0))

        def forward(self, values, path):
            if path == 'behaviour':
                return values @ self.a0.t()
            if path == 'retention':
                return values @ self.a1.t()
            return values @ self.a2.t()

    model = PlantedLinear()
    behaviour_values = _randn(torch, (4, 6), 21)
    retain_values = _randn(torch, (4, 6), 22)
    behaviour_target = _randn(torch, (4, 1), 23)
    retain_target = _randn(torch, (4, 1), 24)

    def behaviour_loss(module):
        return functional.mse_loss(module(behaviour_values, 'behaviour'), behaviour_target)

    def keep_loss(module):
        return functional.mse_loss(module(retain_values, 'retention'), retain_target)

    return {'name': 'planted_linear', 'model': model, 'behaviour_loss': behaviour_loss,
            'keep_loss': keep_loss, 'expected_rank1': 'a0', 'expected_multi_use': {}}


def planted_conv(torch=None):
    """A 4-D convolution weight as the behaviour tensor: the audit is not linear-only."""
    torch = torch or require_torch()
    nn = torch.nn
    functional = torch.nn.functional

    class PlantedConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 3, padding=1, bias=False)
            with torch.no_grad():
                self.conv.weight.copy_(_randn(torch, self.conv.weight.shape, 31) / 3.0)
            self.a0 = nn.Parameter(_randn(torch, (1, 16), 32) / 4.0)

        def forward(self, values, path):
            if path == 'behaviour':
                return self.conv(values).mean(dim=(2, 3))
            return values.flatten(1) @ self.a0.t()

    model = PlantedConv()
    behaviour_values = _randn(torch, (2, 1, 4, 4), 41)
    retain_values = _randn(torch, (2, 1, 4, 4), 42)
    behaviour_target = _randn(torch, (2, 1), 43)
    retain_target = _randn(torch, (2, 1), 44)

    def behaviour_loss(module):
        return functional.mse_loss(module(behaviour_values, 'behaviour'), behaviour_target)

    def keep_loss(module):
        return functional.mse_loss(module(retain_values, 'retention'), retain_target)

    return {'name': 'planted_conv', 'model': model, 'behaviour_loss': behaviour_loss,
            'keep_loss': keep_loss, 'expected_rank1': 'conv.weight', 'expected_multi_use': {}}


def tied_weight(torch=None):
    """One matrix consumed twice per behaviour forward; it must be one row marked multi_use."""
    torch = torch or require_torch()
    nn = torch.nn
    functional = torch.nn.functional

    class TiedWeight(nn.Module):
        def __init__(self):
            super().__init__()
            self.a0 = nn.Parameter(_randn(torch, (1, 5), 51) / math.sqrt(5.0))
            self.s0 = nn.Parameter(_randn(torch, (5, 5), 52) / math.sqrt(5.0))
            self.a1 = nn.Parameter(_randn(torch, (1, 5), 53) / math.sqrt(5.0))

        def forward(self, values, path):
            hidden = values @ self.s0.t()
            if path == 'behaviour':
                # s0 is consumed twice in this one forward.
                return (hidden @ self.s0.t()).sum(dim=1, keepdim=True) * 4.0 + values @ self.a0.t()
            # ... and once here, at a deliberately small weight so behaviour dominates.
            return (hidden * 0.01).sum(dim=1, keepdim=True) + values @ self.a1.t()

    model = TiedWeight()
    behaviour_values = _randn(torch, (4, 5), 61)
    retain_values = _randn(torch, (4, 5), 62)
    behaviour_target = _randn(torch, (4, 1), 63)
    retain_target = _randn(torch, (4, 1), 64)

    def behaviour_loss(module):
        return functional.mse_loss(module(behaviour_values, 'behaviour'), behaviour_target)

    def keep_loss(module):
        return functional.mse_loss(module(retain_values, 'retention'), retain_target)

    return {'name': 'tied_weight', 'model': model, 'behaviour_loss': behaviour_loss,
            'keep_loss': keep_loss, 'expected_rank1': 'a0',
            'expected_multi_use': {'s0': 2}}


def no_signal(torch=None):
    """Both objectives are the same function of the same two tensors: every ratio is equal."""
    torch = torch or require_torch()
    nn = torch.nn
    functional = torch.nn.functional

    class NoSignal(nn.Module):
        def __init__(self):
            super().__init__()
            self.a0 = nn.Parameter(_randn(torch, (1, 5), 71) / math.sqrt(5.0))
            self.a1 = nn.Parameter(_randn(torch, (1, 5), 72) / math.sqrt(5.0))

        def forward(self, values):
            return values @ self.a0.t() + values @ self.a1.t()

    model = NoSignal()
    values = _randn(torch, (4, 5), 73)
    target = _randn(torch, (4, 1), 74)

    def behaviour_loss(module):
        return functional.mse_loss(module(values), target)

    def keep_loss(module):
        return functional.mse_loss(module(values), target)

    return {'name': 'no_signal', 'model': model, 'behaviour_loss': behaviour_loss,
            'keep_loss': keep_loss, 'expected_refusal': 'BEHAVIOR_RETENTION_TIE'}


def untraceable(torch=None):
    """A parameter that never enters the forward: use counts cannot be decided."""
    torch = torch or require_torch()
    nn = torch.nn
    functional = torch.nn.functional

    class Untraceable(nn.Module):
        def __init__(self):
            super().__init__()
            self.a0 = nn.Parameter(_randn(torch, (1, 5), 81) / math.sqrt(5.0))

        def forward(self, values):
            return values.sum(dim=1, keepdim=True) * 0.0 + 1.0

    model = Untraceable()
    values = _randn(torch, (4, 5), 82)
    target = _randn(torch, (4, 1), 83)

    def behaviour_loss(module):
        return functional.mse_loss(module(values), target)

    def keep_loss(module):
        return functional.mse_loss(module(values * 2.0), target)

    return {'name': 'untraceable', 'model': model, 'behaviour_loss': behaviour_loss,
            'keep_loss': keep_loss, 'expected_refusal': 'GRAPH_UNTRACEABLE'}


FIXTURES = {'planted_linear': planted_linear, 'planted_conv': planted_conv,
            'tied_weight': tied_weight, 'no_signal': no_signal, 'untraceable': untraceable}


def check_fixture(name, torch=None, estimator='gradient'):
    """Run one planted fixture through the function that ships; return a check row."""
    torch = torch or require_torch()
    if name not in FIXTURES:
        raise GraphAuditRefused('GRAPH_AUDIT_INPUT',
                                f'unknown fixture {name!r}; known: {", ".join(sorted(FIXTURES))}')
    fixture = FIXTURES[name](torch=torch)
    row = {'fixture': name, 'estimator': estimator, 'expected': None, 'observed': None, 'ok': False}
    try:
        report = audit_model(fixture['model'], behaviour_loss=fixture['behaviour_loss'],
                             keep_loss=fixture['keep_loss'], estimator=estimator, floor=0.0,
                             patch_scale=PATCH_SCALE, torch=torch)
    except GraphAuditRefused as error:
        expected = fixture.get('expected_refusal')
        row.update(expected=expected, observed=error.code, ok=(expected == error.code))
        if not row['ok']:
            row['detail'] = str(error)
        return row
    if fixture.get('expected_refusal'):
        row.update(expected=fixture['expected_refusal'], observed='plan', ok=False)
        return row
    rows = {item['name']: item for item in report['tensors']}
    rank1 = min(rows.values(), key=lambda item: item['rank'])['name']
    multi = {name: item['uses'] for name, item in rows.items() if item['multi_use']}
    expected_multi = fixture.get('expected_multi_use') or {}
    ok_rank = rank1 == fixture['expected_rank1']
    ok_multi = all(multi.get(name, 0) == count for name, count in expected_multi.items())
    ok_plan = (not report['plan']['selected'] or
               any(entry['tensor'] == fixture['expected_rank1'] for entry in report['plan']['selected']))
    row.update(expected=fixture['expected_rank1'], observed=rank1,
               multi_use=multi, ok=(ok_rank and ok_multi and ok_plan))
    return row


def self_check(torch=None):
    """Run every planted fixture (gradient and patching) and return the ``--check`` report."""
    torch = torch or require_torch()
    started = time.time()
    fixtures = []
    for name in ('planted_linear', 'planted_conv', 'tied_weight', 'no_signal', 'untraceable'):
        fixtures.append(check_fixture(name, torch=torch, estimator='gradient'))
    fixtures.append(check_fixture('planted_linear', torch=torch, estimator='patching'))
    checks = {row['fixture'] + ('' if row['estimator'] == 'gradient' else '.patching'): bool(row['ok'])
              for row in fixtures}
    ok = all(checks.values())
    return {
        'schema': SCHEMA, 'command': 'graph-audit', 'form': 'check', 'score': SCORING,
        'selection_rule': SELECTION_RULE,
        'estimator': {'requested': 'gradient+patching', 'used': 'check',
                      'rule': 'gradient hooks on four planted graphs, patching on one'},
        'eps': {'eps': _number(MIN_EPS), 'source': 'relative', 'eps_relative': float(EPS_RELATIVE),
                'keep_scale': None, 'definition': SCORING},
        'floor': 0.0, 'top': None,
        'objective': {'behaviour': {'kind': 'planted'}, 'keep': {'kind': 'planted'}},
        'parameters': {'tensors': 0, 'tied_aliases': 0, 'non_floating': 0},
        'trace': {'ops': 0, 'parameter_uses': 0, 'multi_use': 0, 'counts': {}, 'rule': TRACE_RULE},
        'tensors': [], 'multi_use': {'count': 0, 'names': [], 'rule': MULTI_USE_RULE, 'tensors': []},
        'separation': {'criterion': 'planted', 'moved': 0, 'behaviour_dominant': 0,
                       'behaviour_only': 0, 'tie': False, 'names': [], 'tolerance': TIE_TOL},
        'selected': [], 'selection': {'count': 0, 'names': []},
        'plan': {'rule': PLAN_RULE, 'eligible': 0, 'selected': [], 'selection': {'count': 0, 'names': []},
                 'multi_use': {'count': 0, 'names': [], 'rule': MULTI_USE_RULE, 'tensors': []}},
        'passes': {'forwards': 0, 'backwards': 0, 'mode': 'check', 'note': METHOD_NOTE},
        'weights': {'sha256_before': '0' * 64, 'sha256_after': '0' * 64, 'unchanged': True, 'written': False},
        'fixtures': fixtures, 'checks': checks, 'ok': ok,
        'tokens_generated': 0, 'assumption': ASSUMPTION, 'method_note': METHOD_NOTE,
        'warnings': [] if ok else [name for name, value in checks.items() if not value],
        'elapsed_s': round(time.time() - started, 3),
    }


# ---------- CLI face ----------

def graph_audit_command(args):
    torch = require_torch()
    if args.check:
        report = self_check(torch=torch)
    else:
        missing = [flag for flag, value in (('--records', args.records), ('--retain', args.retain),
                                            ('--model', args.model)) if value is None]
        if missing:
            raise GraphAuditRefused(
                'GRAPH_AUDIT_INPUT',
                f'{" ".join(missing)} required for a run: the audit reads capture records, a retain set and '
                f'the checkpoint the records came from; nothing was loaded and no plan exists')
        report = run_graph_audit(args.records, args.retain, args.model, revision=args.revision,
                                 trust_remote_code=args.trust_remote_code, dtype=args.dtype,
                                 device=args.device, estimator=args.estimator, eps=args.eps,
                                 eps_relative=args.eps_relative, floor=args.floor, top=args.top,
                                 limit=args.limit, retain_texts=args.retain_texts, ctx_size=args.ctx_size,
                                 patch_scale=args.patch_scale, out=args.out)
    if args.out is not None and not args.check:
        pass  # run_graph_audit already wrote it
    elif args.out is not None:
        from .answers import atomic_json
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        report['out'] = str(path)
        atomic_json(path, report)
    return report


def add_arguments(parser):
    parser.add_argument('--records', type=Path, default=None,
                        help='the .pt `capture` wrote; its meta labels "bad" and "good" are the contrasting '
                             'trajectories')
    parser.add_argument('--retain', type=Path, default=None,
                        help='retention text: plain text (paragraphs split on blank lines) or JSONL {"text": ...}')
    parser.add_argument('--model', default=None,
                        help='checkpoint id or local path the records came from; required for a run')
    parser.add_argument('--revision', default=None, help='checkpoint revision; pin it, it is recorded')
    parser.add_argument('--out', type=Path, default=None,
                        help='write the report (jdewitt-graph-audit-v1 JSON, also the rdo-pt --targets-from plan)')
    parser.add_argument('--estimator', choices=ESTIMATORS, default='auto',
                        help='auto: parameter gradient hooks, falling back to patching when the graph is not '
                             'differentiable; gradient/patching force one (default: %(default)s)')
    parser.add_argument('--floor', type=float, default=DEFAULT_FLOOR,
                        help='a tensor is selected when its score >= this (default: %(default)s)')
    parser.add_argument('--top', type=int, default=None, help='keep only the top N of the selection (default: all)')
    parser.add_argument('--eps', type=float, default=None,
                        help='absolute eps in score = S_beh/(S_keep+eps); default is relative to the keep scale')
    parser.add_argument('--eps-relative', type=float, default=EPS_RELATIVE,
                        help='relative eps: eps_relative * mean(S_keep > 0) (default: %(default)s)')
    parser.add_argument('--patch-scale', type=float, default=PATCH_SCALE,
                        help='patching fallback perturbation, relative to each tensor\'s RMS value '
                             '(default: %(default)s)')
    parser.add_argument('--limit', type=int, default=None,
                        help='use at most N capture rows from each side (bad, good)')
    parser.add_argument('--retain-texts', type=int, default=DEFAULT_RETAIN_TEXTS,
                        help='retain texts used, first N (default: %(default)s)')
    parser.add_argument('--ctx-size', type=int, default=DEFAULT_CTX,
                        help='retain window length in tokens (default: %(default)s)')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16', 'float16'), default='float32',
                        help='model dtype (default: %(default)s)')
    parser.add_argument('--device', default='cpu', help='cpu | cuda | xpu (default: %(default)s)')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--check', action='store_true',
                        help='run the planted fixtures (no model, no download, CPU, seconds): a planted linear '
                             'and conv circuit must rank first, a twice-used tensor must be multi_use, an '
                             'equal-gradient model must refuse BEHAVIOR_RETENTION_TIE, and a parameter that never '
                             'enters the forward must refuse GRAPH_UNTRACEABLE')
    return parser


def main(argv=None):
    parser = add_arguments(argparse.ArgumentParser(
        prog='jdewitt.graph_audit',
        description='Name-free per-tensor causal sensitivity: rank EVERY parameter tensor by '
                    'S_beh/(S_keep+eps) from contrasting captures plus a retain set, mark multi-use tensors, '
                    'and emit a target plan that rdo-pt fit consumes unchanged.'))
    args = parser.parse_args(argv)
    print(json.dumps(graph_audit_command(args), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
