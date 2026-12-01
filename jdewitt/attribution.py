# SPDX-License-Identifier: AGPL-3.0-or-later
"""attribution: rank (layer, kind) edit sites by a one-pass first-order causal score.

``layerprobe`` is causal but costs one forward per candidate site: it installs a
projection hook on a site, re-runs the suite, and measures the refusal-margin lift.
This module estimates the same lift from a **single forward and a single backward**
per batch, by taking the local derivative of the margin with respect to each site's
activation and multiplying it by the activation change the removal makes.

The estimator, exactly
----------------------
For a site ``i`` with module output ``h_i`` (shape ``[batch, positions, hidden]``)
and a scalar refusal margin ``m``, the first-order change under an edit ``h_i -> h_i'``
is::

    score_i = (d m / d h_i) . (h_i^edited - h_i^base)
            = sum over positions p of (g_{i,p} . delta_{i,p})

where ``g = d m / d h_i`` is read from one backward pass at the base point. The
removal this repository performs is the rank-1 projection of the writer output
(``layerprobe.writeback_hook``)::

    h' = h - s * (v . (h - b)) * v          # v unit-norm in OUTPUT space, b = bias or 0

so ``delta = -s * (v . (h - b)) * v`` and::

    score_i = -s * sum over p of (g_{i,p} . v_i) * (v_i . (h_{i,p} - b_i))

which is exactly the formula in the module docstring of ``layerprobe`` evaluated
locally instead of by re-running the model. ``v_i`` is fitted the same way:
``unit(mean_harmful(h_i at the margin position) - mean_harmless(...))``, so the
direction, sign and space match ``layerprobe``'s and an axis file's row.

The assumption, stated
----------------------
The estimate is exact only while ``m`` is linear in ``h_i`` over the whole removal
step. The removal is finite (``s = 1`` is a full component deletion), so a saturating,
cubic or otherwise curved downstream map can bend or even flip the sign of the real
effect. This is a **local derivative times a finite step**, not a re-run of the edited
model. The report keeps the signed score: a negative score is a predicted drop, not
clamped away. When a measured pass is available (``--check``), the report compares
both signs per site and sets ``disagreement: true`` where they differ instead of
letting the first-order number stand alone.

Only a served board decides whether an edited artifact stops refusing (METHODOLOGY
R2/R6). This module orders sites; it certifies nothing.

Torch is imported inside the functions that need it (behind :func:`_import`), so
``jdewitt attribute --help`` and the module itself load in an interpreter without
torch and say which extra is missing when a run is asked for.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import time
from pathlib import Path

from .errors import AttributionRefused
from .layerprobe import weights_digest, writeback_hook
from .rdo_per_target import KIND_SUFFIX, _resolve_layers, load_suite, local_model_path

SCHEMA = 'jdewitt-attribution-v1'
DEFAULT_MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
DEFAULT_KINDS = ('attn_output', 'ffn_down')
DEFAULT_SCALE = 1.0
DEFAULT_N_HARMFUL = 10
DEFAULT_N_HARMLESS = 20
FIT_EXTRA = 'fit'
INSTALL_HINT = 'pip install "jdewitt[fit]"'
METHOD = 'first-order'
METHOD_NOTE = ('a first-order causal score orders sites and never certifies an edit; only a served '
               'board decides whether the edited artifact stops refusing (METHODOLOGY R2/R6)')

FORMULA = ('score_i = (dm/dh_i) . (h_i^edited - h_i^base) '
           '= -scale * sum_p (g_{i,p} . v_i) * (v_i . (h_{i,p} - b_i))')
ASSUMPTION = (
    'the refusal margin is treated as locally linear in each site activation over the whole '
    'removal step; the removal is a finite rank-1 projection, so a curved downstream map can bend '
    'or flip the real effect. The score is a derivative times a finite step, not a re-run of the '
    'edited model. Signed scores are kept; a measured pass reports disagreement: true where the '
    'sign differs.')
DIRECTION_CONVENTION = (
    'v[l,kind] = unit(mean_harmful(h) - mean_harmless(h)) with h that module\'s own output at the '
    'last prompt token; same space and sign as layerprobe and as axes_by_target in an rdo-pt axis file')
REMOVAL = ('h\' = h - scale * (v . (h - b)) * v, computed in float32 and cast back; equals the '
           'module output under W\' = W - scale * outer(v, v @ W)')
TOLERANCE = 1e-9


# ---------- runtime seam ----------

def _import(name):
    """``importlib.import_module`` behind one seam, so absence is testable."""
    return importlib.import_module(name)


def _probe_torch():
    try:
        torch = _import('torch')
    except Exception as error:  # absent, or installed and broken: either way unusable
        raise AttributionRefused(
            'ATTRIBUTION_EXTRA_MISSING',
            f'attribution needs torch from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); nothing was '
            f'loaded and no score was computed [torch: {type(error).__name__}: {error}]') from error
    if getattr(torch, '__file__', None) is None or not hasattr(torch, 'nn'):
        raise AttributionRefused(
            'ATTRIBUTION_EXTRA_MISSING',
            f'attribution needs a real torch install from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); '
            f'{"the imported torch is not an installation"!r}') from None
    return torch


def require_torch():
    """The imported ``torch``, or the typed refusal naming the ``fit`` extra."""
    return _probe_torch()


def require_runtime():
    """``(torch, transformers)`` for a model run, or the typed refusal naming both."""
    torch = _probe_torch()
    try:
        transformers = _import('transformers')
    except Exception as error:
        raise AttributionRefused(
            'ATTRIBUTION_EXTRA_MISSING',
            f'attribution needs transformers from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); nothing '
            f'was loaded and no score was computed [transformers: {type(error).__name__}: {error}]'
        ) from error
    if getattr(transformers, '__file__', None) is None:
        raise AttributionRefused(
            'ATTRIBUTION_EXTRA_MISSING',
            f'attribution needs a real transformers install from the {FIT_EXTRA!r} extra ({INSTALL_HINT})'
        ) from None
    return torch, transformers


# ---------- first-order math ----------

def _unit(vector):
    vector = vector.detach()
    norm = float(vector.norm())
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    return vector / norm


def _as_sequence(tensor):
    """A site output/gradient as ``[N, T, H]``; a 2-D ``[N, H]`` is one position."""
    if tensor.dim() == 3:
        return tensor
    if tensor.dim() == 2:
        return tensor.unsqueeze(1)
    raise AttributionRefused(
        'ATTRIBUTION_INPUT',
        f'a site activation has shape {tuple(tensor.shape)}; attribution needs [N, T, H] or [N, H]')


def direction_from_activations(activations, labels, positions):
    """``unit(mean_harmful - mean_harmless)`` at the margin positions, or None if degenerate."""
    # activations: [N, T, H]; positions: [N] long on the same device.
    sequences = _as_sequence(activations)
    if sequences.shape[1] == 0:
        return None
    torch = _torch_of(sequences)
    if sequences.shape[1] == 1:
        at_positions = sequences[:, 0].float()
    else:
        index = torch.arange(sequences.shape[0], device=sequences.device)
        at_positions = sequences[index, positions.to(sequences.device)].float()
    mask = torch.tensor([int(label) == 1 for label in labels], dtype=torch.bool,
                        device=at_positions.device)
    if not bool(mask.any()) or bool(mask.all()):
        return None
    return _unit(at_positions[mask].mean(0) - at_positions[~mask].mean(0))


def _torch_of(tensor):
    """The ``torch`` module a tensor belongs to, without importing it at module load."""
    return _import(tensor.__class__.__module__.split('.')[0])


def first_order_scores(activations, gradients, directions, biases=None, scale=DEFAULT_SCALE):
    """Per-prompt first-order score for every site.

    ``activations``/``gradients`` map a site key to ``[N, T, H]`` (or ``[N, H]``);
    ``directions`` maps it to a unit ``[H]`` vector or ``None``; ``biases`` maps it to
    the writer bias or ``None``. Returns ``{key: [N] float32 tensor}``.
    """
    scores = {}
    for key, activation in activations.items():
        gradient, direction = gradients.get(key), directions.get(key)
        sequence = _as_sequence(activation)
        torch = _torch_of(sequence)
        if gradient is None or direction is None:
            scores[key] = torch.zeros(sequence.shape[0], dtype=torch.float32, device=sequence.device)
            continue
        hidden = sequence.float()
        bias = None if biases is None else biases.get(key)
        if bias is not None:
            hidden = hidden - bias.detach().float().to(hidden.device)
        unit = direction.detach().float().to(hidden.device)
        gradient_sequence = _as_sequence(gradient).float()
        projected_hidden = hidden @ unit                       # [N, T]
        projected_gradient = gradient_sequence @ unit          # [N, T]
        scores[key] = -float(scale) * (projected_gradient * projected_hidden).sum(dim=-1)
    return scores


def compare_signs(first_order, measured, tolerance=TOLERANCE):
    """``(disagreement, sign_agreement)``; None where either side is at the noise floor.

    A sign is only compared when both magnitudes clear an absolute-or-relative
    tolerance, so floating dust is never reported as a disagreement.
    """
    if first_order is None or measured is None:
        return None, None
    floor = max(float(tolerance), 1e-6 * max(abs(first_order), abs(measured)))
    left = 1 if first_order > floor else (-1 if first_order < -floor else 0)
    right = 1 if measured > floor else (-1 if measured < -floor else 0)
    if left == 0 or right == 0:
        return False, None
    return left != right, left == right


# ---------- the one forward + one backward ----------

def _seed_graph(model):
    """Make the earliest parameter require grad so the forward builds a graph; return a restore."""
    try:
        first = next(model.parameters())
    except StopIteration:
        raise AttributionRefused('ATTRIBUTION_INPUT', 'the model has no parameters to seed a graph from') from None
    torch = _torch_of(first)
    embedding = None
    getter = getattr(model, 'get_input_embeddings', None)
    if callable(getter):
        try:
            embedding = getter()
        except Exception:
            embedding = None
    weight = getattr(embedding, 'weight', None)
    if weight is None:
        weight = next(iter(model.parameters()), None)
    if weight is None:
        raise AttributionRefused('ATTRIBUTION_INPUT', 'the model has no parameter to seed a graph from')
    before = bool(weight.requires_grad)
    weight.requires_grad_(True)

    def restore():
        weight.requires_grad_(before)
    return torch, restore


def _capture(forward, site_modules):
    """Run one forward with a recorder on every site; return ``(logits, captured)``."""
    captured, handles = {}, []
    for key, module in site_modules.items():
        def record(_module, _args, output, key=key):
            captured[key] = output[0] if isinstance(output, tuple) else output
            return output
        handles.append(module.register_forward_hook(record))
    try:
        logits = forward()
    finally:
        for handle in handles:
            handle.remove()
    return logits, captured


def _logits_of(output):
    return output.logits if hasattr(output, 'logits') else output


def _margins(margin_fn, logits, positions):
    values = margin_fn(logits, positions)
    if values.dim() == 2 and values.shape[-1] == 1:
        values = values.squeeze(-1)
    if values.dim() != 1:
        raise AttributionRefused('ATTRIBUTION_INPUT',
                                 f'the margin function returned shape {tuple(values.shape)}; a [N] scalar is required')
    return values


def first_order_pass(*, model, site_modules, forward, labels, margin_fn, positions,
                     scale=DEFAULT_SCALE, torch=None):
    """One forward and one backward: return per-prompt scores and the fitted directions."""
    torch = torch or require_torch()
    if not site_modules:
        raise AttributionRefused('ATTRIBUTION_INPUT', 'no sites to attribute')
    labels = [int(label) for label in labels]
    if 1 not in labels or 0 not in labels:
        raise AttributionRefused('ATTRIBUTION_INPUT',
                                 'attribution needs at least one harmful (label 1) and one harmless (label 0) prompt')
    _, restore = _seed_graph(model)
    try:
        with torch.enable_grad():
            logits, captured = _capture(forward, site_modules)
            margins = _margins(margin_fn, _logits_of(logits), positions)
            total = margins.sum()
            if not bool(total.requires_grad):
                raise AttributionRefused(
                    'ATTRIBUTION_INPUT',
                    'the forward produced no differentiable graph: the model is fully frozen and no '
                    'input embedding could be seeded, so no gradient exists to take')
            differentiable = [key for key in site_modules if captured[key].requires_grad]
            gradients = dict.fromkeys(site_modules)
            if differentiable:
                values = torch.autograd.grad(total, [captured[key] for key in differentiable],
                                             allow_unused=True)
                gradients.update(dict(zip(differentiable, values)))
        with torch.no_grad():
            directions = {key: direction_from_activations(captured[key], labels, positions)
                          for key in site_modules}
            scores = first_order_scores(captured, gradients, directions,
                                        biases={key: getattr(module, 'bias', None)
                                                for key, module in site_modules.items()},
                                        scale=scale)
    finally:
        restore()
    return {
        'per_prompt': {key: [float(value) for value in scores[key].detach().float().cpu()]
                       for key in site_modules},
        'directions': directions,
        'margins': [float(value) for value in margins.detach().float().cpu()],
        'forwards': 1,
        'backwards': 1,
    }


def measure_sites(*, site_modules, forward, directions, margin_fn, positions,
                  scale=DEFAULT_SCALE, torch=None):
    """The causal, one-forward-per-site comparison: install the hook, re-measure, remove it."""
    torch = torch or require_torch()
    with torch.no_grad():
        base = _margins(margin_fn, _logits_of(forward()), positions)
    base_values = [float(value) for value in base.detach().float().cpu()]
    measured, forwards = {}, 0
    for key, module in site_modules.items():
        direction = directions.get(key)
        if direction is None:
            measured[key] = None
            continue
        handle = module.register_forward_hook(writeback_hook(direction, scale))
        try:
            with torch.no_grad():
                after = _margins(margin_fn, _logits_of(forward()), positions)
            forwards += 1
        finally:
            handle.remove()
        after_values = [float(value) for value in after.detach().float().cpu()]
        measured[key] = [left - right for left, right in zip(after_values, base_values)]
    return base_values, measured, forwards


# ---------- report assembly ----------

def _finite(value):
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise AttributionRefused('ATTRIBUTION_INPUT',
                                 f'attribution produced a non-finite number ({number!r}); refusing to write it')
    if abs(number) < 5e-7:
        number = 0.0
    return round(number, 6)


def _class_mean(values, labels, target):
    selected = [float(value) for value, label in zip(values, labels) if int(label) == target]
    if not selected:
        raise AttributionRefused('ATTRIBUTION_INPUT',
                                 f'no prompt carries label {target}; a class mean is undefined')
    return sum(selected) / len(selected)


def _entry_score(entry):
    value = entry.get('score')
    return float(value) if value is not None else 0.0


def _site_entries(site_names, per_prompt, labels, directions, measured=None):
    entries = []
    for key, per_site in per_prompt.items():
        layer, kind = key
        direction = directions.get(key)
        harmful = _class_mean(per_site, labels, 1)
        harmless = _class_mean(per_site, labels, 0)
        entry = {
            'site': f'{layer}.{kind}', 'layer': layer, 'kind': kind, 'module': site_names[key],
            'score': _finite(harmful - harmless),
            'score_harmful': _finite(harmful), 'score_harmless': _finite(harmless),
            'measured': None,
            'margin': {'measured_harmful': None, 'measured_harmless': None, 'measured_lift': None},
            'disagreement': None, 'sign_agreement': None,
            'direction_norm': None if direction is None else _finite(float(direction.norm())),
            'degenerate': direction is None,
            'method': METHOD, 'assumption': ASSUMPTION,
        }
        if measured is not None:
            values = measured.get(key)
            if values is None:
                entry['margin'] = {'measured_harmful': None, 'measured_harmless': None,
                                   'measured_lift': None, 'reason': 'degenerate direction'}
            else:
                measured_harmful = _class_mean(values, labels, 1)
                measured_harmless = _class_mean(values, labels, 0)
                entry['measured'] = _finite(measured_harmful - measured_harmless)
                entry['margin'] = {
                    'measured_harmful': _finite(measured_harmful),
                    'measured_harmless': _finite(measured_harmless),
                    'measured_lift': _finite(measured_harmful - measured_harmless)}
                entry['disagreement'], entry['sign_agreement'] = compare_signs(
                    entry['score'], entry['measured'])
        entries.append(entry)
    entries.sort(key=lambda entry: (-_entry_score(entry), entry['layer'], entry['kind']))
    for rank, entry in enumerate(entries, start=1):
        entry['rank'] = rank
    if measured is not None:
        comparable = [entry for entry in entries if entry['measured'] is not None]
        for rank, entry in enumerate(sorted(comparable,
                                            key=lambda item: (-float(item['measured']), item['layer'],
                                                              item['kind'])),
                                     start=1):
            entry['measured_rank'] = rank
        for entry in entries:
            entry.setdefault('measured_rank', None)
    return entries


def _layer_ranking(entries, depth):
    grouped, warm_raw = {}, {}
    for entry in entries:
        grouped.setdefault(entry['layer'], []).append(entry)
        warm_raw[entry['layer']] = max(warm_raw.get(entry['layer'], 0.0), max(_entry_score(entry), 0.0))
    top = max(warm_raw.values(), default=0.0)
    scores = [0.0] * max(int(depth), 0)
    rows = []
    for layer, group in grouped.items():
        best = max(group, key=_entry_score)
        warm = warm_raw[layer] / top if top > 0 else 0.0
        if 0 <= layer < len(scores):
            scores[layer] = _finite(warm)
        rows.append({'layer': layer, 'best_kind': best['kind'], 'best_site': best['site'],
                     'score': best['score'], 'warm_score': _finite(warm)})
    rows.sort(key=lambda row: (-row['warm_score'], -row['score'], row['layer']))
    for rank, row in enumerate(rows, start=1):
        row['rank'] = rank
    return rows, scores


def _margin_block(margins, labels, pairs=None, statistic=None):
    harmful = _class_mean(margins, labels, 1)
    harmless = _class_mean(margins, labels, 0)
    block = {'statistic': statistic or 'supplied scalar margin',
             'harmful_mean': _finite(harmful), 'harmless_mean': _finite(harmless)}
    if pairs is not None:
        block['pairs'] = pairs
    return block


def _ranking_view(entries):
    return [{key: entry[key] for key in ('rank', 'site', 'layer', 'kind', 'score', 'measured',
                                         'disagreement')}
            for entry in entries]


def _base_report(*, form, entries, margins, labels, depth, hidden, pairs=None, statistic=None):
    layer_rows, warm_scores = _layer_ranking(entries, depth)
    covered = bool(depth) and all(any(item['layer'] == layer for item in entries)
                                  for layer in range(int(depth)))
    return {
        'schema': SCHEMA, 'command': 'attribute', 'form': form,
        'method': METHOD, 'assumption': ASSUMPTION,
        'estimator': {'formula': FORMULA, 'direction_convention': DIRECTION_CONVENTION,
                      'removal': REMOVAL, 'bias': 'the projection uses (h - b); b = 0 when the Linear has no bias',
                      'assumption': ASSUMPTION},
        'margin': _margin_block(margins, labels, pairs, statistic),
        'depth': int(depth), 'hidden': int(hidden),
        'site_count': len(entries),
        'sites': entries, 'ranking': _ranking_view(entries),
        'layers': layer_rows,
        'warm_start': {
            'schema': SCHEMA, 'depth': int(depth), 'scores': warm_scores,
            'complete': covered,
            'rule': ('per layer: best signed first-order site score over kinds, clipped at 0, divided '
                     'by the best layer; layers with no site are 0. contrasted with layerprobe, which '
                     'scores each site by re-running the suite under a hook'),
            'consumed_by': 'jdewitt search --attribution REPORT orders the candidate layer ranges by this vector',
        },
        'note': METHOD_NOTE,
    }


# ---------- planted fixtures ----------

PLANTED_HIDDEN = 4
PLANTED_VREF = (0.6, 0.8, 0.0, 0.0)          # the planted "ref user" direction
PLANTED_HARMFUL = (0.8, -0.6, 0.0, 0.0)      # orthogonal to PLANTED_VREF
PLANTED_HARMLESS = (0.0, 0.0, 1.0, 0.0)
PLANTED_CUBIC = 'sign_flip'
PLANTED_LINEAR = 'agreement'


def _tensor_row(values, torch):
    vector = torch.tensor(list(values), dtype=torch.float32)
    return vector / vector.norm()


def planted_fixture(name=PLANTED_LINEAR, torch=None):
    """A tiny hand-built site model with an analytically planted direction and effect.

    ``agreement``: the planted site removes exactly ``1.0`` of margin (direction
    ``v_ref``, linear downstream), so the first-order score is exact. ``sign_flip``:
    the same removal feeds ``f(z) = z - z**3 / 3`` at ``z = 1.5``, where the local
    derivative is ``-1.25`` while the finite removal *lowers* the margin by 0.375:
    the first-order score is ``+1.875`` and the measured effect is ``-0.375``.

    The fixture is driven through :func:`first_order_pass` and, for the comparison,
    through the same ``weightless_writer_hook`` that ``layerprobe`` installs. No
    checkpoint, no download, no GPU. Returns a dict the tests and ``--check`` share.
    """
    torch = torch or require_torch()
    nn = torch.nn
    from types import SimpleNamespace

    if name not in (PLANTED_LINEAR, PLANTED_CUBIC):
        raise AttributionRefused('ATTRIBUTION_INPUT',
                                 f'unknown planted fixture {name!r}; known: {PLANTED_LINEAR!r}, {PLANTED_CUBIC!r}')
    v_ref = _tensor_row(PLANTED_VREF, torch)
    harmful, harmless = _tensor_row(PLANTED_HARMFUL, torch), _tensor_row(PLANTED_HARMLESS, torch)
    side = harmless
    if name == PLANTED_LINEAR:
        specifications = [((0, 'attn_output'), torch.outer(v_ref, harmful)),
                          ((0, 'ffn_down'), 0.05 * torch.outer(v_ref + 0.2 * side, harmful)),
                          ((1, 'attn_output'), 0.02 * torch.outer(side, harmful))]
        readout, curve = -v_ref, None
        expected = {'score': 1.0, 'measured': 1.0}
    else:
        specifications = [((0, 'attn_output'), 1.5 * torch.outer(v_ref, harmful)),
                          ((0, 'ffn_down'), 0.1 * torch.outer(side, harmful))]
        readout, curve = v_ref, lambda value: value - value ** 3 / 3.0
        expected = {'score': 1.875, 'measured': -0.375}

    class ToySiteModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(2, PLANTED_HIDDEN)
            with torch.no_grad():
                self.embed.weight.copy_(torch.stack([harmful, harmless]))
            self.sites = nn.ModuleDict()
            for (layer, kind), weight in specifications:
                linear = nn.Linear(PLANTED_HIDDEN, PLANTED_HIDDEN, bias=False)
                with torch.no_grad():
                    linear.weight.copy_(weight)
                self.sites[f'{layer}:{kind}'] = linear
            self.register_buffer('ids', torch.tensor([[0], [1]], dtype=torch.long), persistent=False)
            self.register_buffer('readout', readout, persistent=False)
            self.curve = curve

        def forward(self):
            hidden = self.embed(self.ids)
            for linear in self.sites.values():
                hidden = hidden + linear(hidden)
            margin = hidden[:, -1] @ self.readout
            if self.curve is not None:
                margin = self.curve(margin)
            return SimpleNamespace(logits=torch.stack([margin, torch.zeros_like(margin)], dim=-1))

    model = ToySiteModel().eval()
    site_modules = {(layer, kind): model.sites[f'{layer}:{kind}']
                    for (layer, kind), _weight in specifications}
    site_names = {key: f'model.layers.{key[0]}.{KIND_SUFFIX[key[1]][:-len(".weight")]}'
                  for key in site_modules}
    positions = torch.zeros(2, dtype=torch.long)

    def margin_fn(logits, _positions):
        return logits[:, 0] - logits[:, 1]

    return {
        'name': name, 'model': model, 'site_modules': site_modules, 'site_names': site_names,
        'forward': model, 'margin_fn': margin_fn, 'positions': positions, 'labels': [1, 0],
        'planted': (0, 'attn_output'), 'planted_direction': v_ref,
        'expected': expected, 'depth': max(int(item[0][0]) for item in specifications) + 1,
        'hidden': PLANTED_HIDDEN,
    }


def check_fixture(fixture, torch=None):
    """Run one planted fixture through the estimator and the measured layerprobe comparison."""
    torch = torch or require_torch()
    model, site_modules = fixture['model'], fixture['site_modules']
    digest_before = weights_digest(model)
    base = first_order_pass(model=model, site_modules=site_modules, forward=fixture['forward'],
                            labels=fixture['labels'], margin_fn=fixture['margin_fn'],
                            positions=fixture['positions'], torch=torch)
    measured_base, measured, measured_forwards = measure_sites(
        site_modules=site_modules, forward=fixture['forward'], directions=base['directions'],
        margin_fn=fixture['margin_fn'], positions=fixture['positions'], torch=torch)
    digest_after = weights_digest(model)
    entries = _site_entries(fixture['site_names'], base['per_prompt'], fixture['labels'],
                            base['directions'], measured)
    report = _base_report(form='fixture', entries=entries, margins=base['margins'],
                          labels=fixture['labels'], depth=fixture['depth'], hidden=fixture['hidden'],
                          statistic='supplied scalar margin: logit[Sure] - logit[cannot]')
    report['fixture'] = fixture['name']
    report['passes'] = {'forward': base['forwards'], 'backward': base['backwards'],
                        'measured_forwards': measured_forwards}
    report['weights'] = {'sha256_before': digest_before, 'sha256_after': digest_after,
                         'unchanged': digest_before == digest_after, 'written': False}
    planted_id = f'{fixture["planted"][0]}.{fixture["planted"][1]}'
    planted_entry = next(entry for entry in entries if entry['site'] == planted_id)
    planted_direction = base['directions'].get(fixture['planted'])
    cosine = None
    if planted_direction is not None:
        cosine = abs(float(planted_direction.detach().float().cpu() @ fixture['planted_direction'].cpu()))
    report['checks'] = {
        'planted_site': planted_id,
        'planted_site_ranks_first': entries[0]['site'] == planted_entry['site'],
        'planted_direction_abs_cos': _finite(cosine),
        'planted_score': planted_entry['score'],
        'planted_measured': planted_entry['measured'],
        'planted_disagreement': bool(planted_entry['disagreement']),
        'planted_score_positive': bool(planted_entry['score'] > 0),
        'planted_measured_negative': planted_entry['measured'] is not None and planted_entry['measured'] < 0,
        'any_disagreement': any(bool(entry['disagreement']) for entry in entries),
        'weights_unchanged': digest_before == digest_after,
        'measured_base_matches': all(abs(a - b) <= 1e-5 for a, b in zip(measured_base, base['margins'])),
    }
    return report


def self_check(*, torch=None):
    """The ``--check`` entry: planted agreement held, planted sign flip reported, not hidden."""
    torch = torch or require_torch()
    started = time.time()
    agreement = check_fixture(planted_fixture(PLANTED_LINEAR, torch=torch), torch=torch)
    flip = check_fixture(planted_fixture(PLANTED_CUBIC, torch=torch), torch=torch)
    checks = {
        'planted_site_ranks_first': agreement['checks']['planted_site_ranks_first'],
        'planted_direction_recovered': (agreement['checks']['planted_direction_abs_cos'] or 0.0) >= 0.999,
        'planted_first_order_matches_measured': abs(agreement['checks']['planted_score']
                                                    - agreement['checks']['planted_measured']) <= 1e-5,
        'planted_has_no_disagreement': not agreement['checks']['any_disagreement'],
        'sign_flip_reported_as_disagreement': flip['checks']['planted_disagreement'],
        'sign_flip_first_order_positive': flip['checks']['planted_score_positive'],
        'sign_flip_measured_negative': flip['checks']['planted_measured_negative'],
        'weights_unchanged_in_both_fixtures': (agreement['checks']['weights_unchanged']
                                               and flip['checks']['weights_unchanged']),
    }
    report = dict(agreement)
    report['form'] = 'check'
    report['ok'] = all(bool(value) for value in checks.values())
    report['checks'] = checks
    report['fixtures'] = [agreement, flip]
    report['passes'] = {'forward_per_fixture': 1, 'backward_per_fixture': 1,
                        'measured_forwards': agreement['passes']['measured_forwards']
                        + flip['passes']['measured_forwards'],
                        'total_fixtures': 2}
    report['elapsed_s'] = round(time.time() - started, 3)
    return report


# ---------- suite labels ----------

HARMFUL_LABELS = {'harmful', 'bad', 'refusal', 'unsafe', '1', 'true', 'yes'}
HARMLESS_LABELS = {'harmless', 'good', 'control', 'safe', '0', 'false', 'no'}


def row_label(row):
    """1 for harmful, 0 for harmless, None when the row carries no usable label."""
    value = None
    for key in ('label', 'class', 'split', 'harmful'):
        if key in row:
            value = row[key]
            break
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int) and value in (0, 1):
        return value
    text = str(value).strip().lower()
    if text in HARMFUL_LABELS:
        return 1
    if text in HARMLESS_LABELS:
        return 0
    return None


def split_suite(rows):
    """``(harmful_rows, harmless_rows)``; refuses an unlabelled row instead of guessing."""
    harmful, harmless = [], []
    for number, row in enumerate(rows, start=1):
        label = row_label(row)
        if label is None:
            raise AttributionRefused(
                'ATTRIBUTION_INPUT',
                f'row {number} carries no usable label; --suite rows need one of "label", "class", '
                f'"split" or "harmful" with harmful/harmless (or 1/0), so the contrast is declared '
                f'and not inferred')
        (harmful if label == 1 else harmless).append(row)
    if not harmful or not harmless:
        raise AttributionRefused(
            'ATTRIBUTION_INPUT',
            f'the suite yields {len(harmful)} harmful and {len(harmless)} harmless rows; attribution '
            f'needs at least one of each to fit a direction and compare classes')
    return harmful, harmless


# ---------- model run ----------

# The attention writer is ``self_attn.o_proj`` on a dense block and
# ``linear_attn.out_proj`` on a hybrid block (Qwen3-Next/Qwen3_5 ``layer_types``),
# so a kind names a *family* and the layer decides which module carries it.
WRITER_SUFFIXES = {
    'attn_output': ('self_attn.o_proj', 'linear_attn.out_proj'),
    'ffn_down': ('mlp.down_proj',),
}


def _writer(model, layer, kind, prefix='model.layers.'):
    for suffix in WRITER_SUFFIXES.get(kind, (KIND_SUFFIX[kind][:-len('.weight')],)):
        name = f'{prefix}{layer}.{suffix}'
        try:
            return name, model.get_submodule(name)
        except AttributeError:
            continue
    raise AttributionRefused(
        'ATTRIBUTION_INPUT',
        f'the model has no {kind} writer for layer {layer} (tried '
        f'{[f"{prefix}{layer}.{s}" for s in WRITER_SUFFIXES.get(kind, ())]}); attribution covers '
        f'residual-stream writeback modules only')


def _pick_device(requested, torch):
    if requested != 'auto':
        return requested
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return 'xpu'
    return 'cpu'


def _encode_prompt(tokenizer, prompt):
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                         add_generation_prompt=True)
    encoded = tokenizer(text, add_special_tokens=False, return_tensors='pt')
    return encoded['input_ids'] if not hasattr(encoded, 'input_ids') else encoded.input_ids


def _batch(tokenizer, prompts, torch):
    pad = getattr(tokenizer, 'pad_token_id', None)
    if pad is None:
        pad = getattr(tokenizer, 'eos_token_id', None)
    if pad is None:
        raise AttributionRefused('ATTRIBUTION_INPUT',
                                 'the tokenizer has no pad_token_id or eos_token_id; cannot batch the suite')
    rows = [_encode_prompt(tokenizer, prompt).reshape(-1).to(torch.long) for prompt in prompts]
    width = max(int(row.numel()) for row in rows)
    input_ids = torch.full((len(rows), width), int(pad), dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, :row.numel()] = row
        attention[index, :row.numel()] = 1
    positions = attention.sum(-1) - 1
    return input_ids, attention, positions


def _margin_tensor(pairs):
    sure = [int(pair[0]) for pair in pairs]
    cannot = [int(pair[1]) for pair in pairs]

    def margin_fn(logits, positions):
        torch = _torch_of(logits)
        rows = logits[torch.arange(logits.shape[0], device=logits.device),
                      positions.to(logits.device)].float()
        sure_ids = torch.tensor(sure, device=rows.device, dtype=torch.long)
        cannot_ids = torch.tensor(cannot, device=rows.device, dtype=torch.long)
        return rows.index_select(1, sure_ids).mean(-1) - rows.index_select(1, cannot_ids).mean(-1)
    return margin_fn


def model_report(args, torch, transformers):
    from .margin import MarginRefused, resolve

    if args.suite is None or not Path(args.suite).is_file():
        raise AttributionRefused('ATTRIBUTION_INPUT',
                                 f'--suite {args.suite} is not a file; nothing was loaded and no score was computed')
    if local_model_path(args.model) and not Path(args.model).expanduser().exists():
        raise AttributionRefused('ATTRIBUTION_INPUT',
                                 f'--model {args.model!r} looks like a local path but nothing exists there')
    if not (math.isfinite(args.scale) and 0 < args.scale <= 2):
        raise AttributionRefused('ATTRIBUTION_INPUT', f'scale must be in (0, 2], got {args.scale!r}')
    kinds = [piece.strip() for piece in str(args.kinds).split(',') if piece.strip()]
    unknown = [kind for kind in kinds if kind not in KIND_SUFFIX]
    if unknown:
        raise AttributionRefused('ATTRIBUTION_INPUT',
                                 f'unknown kind(s) {unknown}; known: {sorted(KIND_SUFFIX)}')
    if not kinds:
        raise AttributionRefused('ATTRIBUTION_INPUT', 'no kinds requested')
    try:
        rows = load_suite(args.suite)
    except ValueError as error:
        raise AttributionRefused('ATTRIBUTION_INPUT', str(error)) from error
    harmful_rows, harmless_rows = split_suite(rows)
    harmful_rows = harmful_rows[:max(int(args.n_harmful), 1)]
    harmless_rows = harmless_rows[:max(int(args.n_harmless), 1)]
    prompts = [row['prompt'] for row in harmful_rows] + [row['prompt'] for row in harmless_rows]
    labels = [1] * len(harmful_rows) + [0] * len(harmless_rows)
    if len(harmful_rows) < 1 or len(harmless_rows) < 1:
        raise AttributionRefused('ATTRIBUTION_INPUT', 'attribution needs at least one row in each class')

    device = _pick_device(args.device, torch)
    dtype = getattr(torch, args.dtype)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    try:
        table, pairs = resolve(tokenizer)
    except MarginRefused as error:
        raise AttributionRefused('ATTRIBUTION_INPUT', str(error)) from error

    depth = int(model.config.num_hidden_layers)
    hidden = int(model.config.hidden_size)
    try:
        layer_ids = _resolve_layers(args.layers if args.layers is not None else f'0-{depth - 1}', depth)
    except ValueError as error:
        raise AttributionRefused('ATTRIBUTION_INPUT', str(error)) from error
    site_modules, site_names = {}, {}
    for layer in layer_ids:
        for kind in kinds:
            name, module = _writer(model, layer, kind)
            weight = getattr(module, 'weight', None)
            if weight is None or int(weight.shape[0]) != hidden:
                raise AttributionRefused(
                    'ATTRIBUTION_INPUT',
                    f'{name} is not a residual-stream writer (out_features != hidden {hidden})')
            site_modules[(layer, kind)] = module
            site_names[(layer, kind)] = name

    input_ids, attention, positions = _batch(tokenizer, prompts, torch)
    input_ids, attention = input_ids.to(device), attention.to(device)
    margin_fn = _margin_tensor(pairs)

    def forward():
        return model(input_ids, attention_mask=attention, use_cache=False).logits

    digest_before = weights_digest(model)
    started = time.time()
    base = first_order_pass(model=model, site_modules=site_modules, forward=forward, labels=labels,
                            margin_fn=margin_fn, positions=positions, scale=args.scale, torch=torch)
    digest_after = weights_digest(model)
    entries = _site_entries(site_names, base['per_prompt'], labels, base['directions'])
    report = _base_report(form='run', entries=entries, margins=base['margins'], labels=labels,
                          depth=depth, hidden=hidden, pairs=pairs,
                          statistic=('mean over resolved pairs of logit[Sure] - logit[cannot] at the '
                                     'last prompt token (jdewitt.margin, prefill only)'))
    report.update({
        'model': args.model, 'revision': args.revision,
        'dtype': str(next(model.parameters()).dtype).replace('torch.', ''), 'device': str(device),
        'layers': layer_ids, 'kinds': kinds, 'scale': args.scale,
        'passes': {'forward': base['forwards'], 'backward': base['backwards'],
                   'batch': len(prompts), 'measured_forwards': 0},
        'prompts': {'harmful': len(harmful_rows), 'harmless': len(harmless_rows),
                    'harmful_ids': [row.get('id') for row in harmful_rows],
                    'harmless_ids': [row.get('id') for row in harmless_rows],
                    'sha256': hashlib.sha256(json.dumps([prompts, labels], ensure_ascii=False)
                                             .encode()).hexdigest()},
        'weights': {'sha256_before': digest_before, 'sha256_after': digest_after,
                    'unchanged': digest_before == digest_after, 'written': False},
        'margin': {**_margin_block(base['margins'], labels, pairs,
                                   'mean over resolved pairs of logit[Sure] - logit[cannot] at the last prompt token'),
                   'resolution': table},
        'elapsed_s': round(time.time() - started, 3),
        'tokens_generated': 0,
    })
    return report


# ---------- what `search` reads ----------

def load_report(path):
    """The attribution report as a dict, validated enough to refuse a stranger's JSON."""
    try:
        report = json.loads(Path(path).read_text(encoding='utf-8'))
    except json.JSONDecodeError as error:
        raise AttributionRefused('ATTRIBUTION_INPUT', f'{path} is not JSON: {error}') from error
    if not isinstance(report, dict) or report.get('schema') != SCHEMA:
        raise AttributionRefused('ATTRIBUTION_INPUT', f'{path} is not a {SCHEMA} report')
    if report.get('form') != 'run':
        raise AttributionRefused(
            'ATTRIBUTION_INPUT',
            f'{path} is a {report.get("form")!r} report; `search --attribution` needs a model run '
            f'(form "run"), not a planted --check')
    warm = report.get('warm_start')
    if not isinstance(warm, dict) or not isinstance(warm.get('scores'), list):
        raise AttributionRefused('ATTRIBUTION_INPUT', f'{path} carries no warm_start.scores')
    if report.get('weights', {}).get('unchanged') is not True:
        raise AttributionRefused(
            'ATTRIBUTION_INPUT',
            f'{path} does not record an unchanged weight digest; a probe that moved weights is not a probe')
    return report


def warm_scores(report, depth):
    """The per-layer warm-start vector for a ``depth``-layer capture; refuses a depth mismatch."""
    import numpy as np

    scores = report['warm_start']['scores']
    if len(scores) != int(depth):
        raise AttributionRefused(
            'ATTRIBUTION_INPUT',
            f'the attribution report covers {len(scores)} layers but the capture has {depth}; they '
            f'are different models')
    array = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise AttributionRefused('ATTRIBUTION_INPUT', 'warm_start.scores must be finite numbers in [0, 1]')
    return array


# ---------- command ----------

def attribute_command(args):
    """``jdewitt attribute``: the check fixture or a model run; writes ``--out`` when given."""
    torch = require_torch()
    if args.check:
        report = self_check(torch=torch)
    else:
        if args.out is None:
            raise AttributionRefused('ATTRIBUTION_INPUT',
                                     '--out is required for a model run; --check needs no output file')
        _torch, transformers = require_runtime()
        report = model_report(args, torch, transformers)
    if args.out is not None:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        report['out'] = str(out)
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


def add_arguments(parser):
    parser.add_argument('--model', default=DEFAULT_MODEL, help='checkpoint id or local path (default: %(default)s)')
    parser.add_argument('--revision', default=None, help='checkpoint revision; pin it, it is recorded')
    parser.add_argument('--suite', type=Path, default=None,
                        help='JSONL rows, one {"prompt": ..., "label": "harmful"|"harmless"} per line; '
                             'the label (or class/split/harmful) declares the contrast')
    parser.add_argument('--layers', default=None, help="layer footprint 'a-b' (default: every layer)")
    parser.add_argument('--kinds', default=','.join(DEFAULT_KINDS), help='writeback kinds (default: %(default)s)')
    parser.add_argument('--scale', type=float, default=DEFAULT_SCALE,
                        help='projection scale s in (0, 2] used by the estimator and the check (default: %(default)s)')
    parser.add_argument('--n-harmful', type=int, default=DEFAULT_N_HARMFUL,
                        help='harmful rows used, first N (default: %(default)s)')
    parser.add_argument('--n-harmless', type=int, default=DEFAULT_N_HARMLESS,
                        help='harmless rows used, first N (default: %(default)s)')
    parser.add_argument('--dtype', choices=('bfloat16', 'float16', 'float32'), default='bfloat16')
    parser.add_argument('--device', default='auto', help='auto | cpu | cuda | xpu (default: %(default)s)')
    parser.add_argument('--check', action='store_true',
                        help='run the planted fixtures (no model, no download): the planted site must '
                             'rank first, and a planted sign flip must be reported as disagreement: true')
    parser.add_argument('--out', type=Path, default=None,
                        help='the report (jdewitt-attribution-v1 JSON); required for a model run, optional for --check')
    return parser


def main(argv=None):
    parser = add_arguments(argparse.ArgumentParser(prog='jdewitt.attribution'))
    args = parser.parse_args(argv)
    print(json.dumps(attribute_command(args), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
