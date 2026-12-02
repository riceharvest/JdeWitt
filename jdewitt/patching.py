# SPDX-License-Identifier: AGPL-3.0-or-later
"""patching: position-resolved activation patching, measured against a scalar scorer.

``sensitivity`` ranks parameter tensors by a gradient ratio and ``attribution``
estimates a site's first-order effect from one backward. Both are local statistics
about where a behaviour *could* be written. Neither answers the causal question
directly: **if I drop this site's output at this token and substitute the value it
takes under the opposite contrast, does the readout move?**

This module answers that by running it. For every site and every position it runs
one forward with that site's output replaced, and records the change in a supplied
per-row scalar scorer (the shipped one is a refusal margin). Nothing is
differentiated, no weight is written, and no token is sampled by the estimator.

The estimator, exactly
----------------------
For a contrast row with sides ``a`` and ``b``, a site ``s`` and a position ``p``::

    base_i      = scorer(output_a)
    source_i    = h_s(output_b)[p_b]                  # captured once per side
    patched_i   = scorer(output_a with h_s[p_a] <- source_i)
    delta_i     = patched_i - base_i
    row_score_i = |delta_i| / (|base_i| + eps)
    score[s, p] = mean_i row_score_i

``eps`` is relative by default (``eps_relative * mean_i |base_i|``, floored at
1e-12), so a row whose base margin is near zero does not explode the ratio; the
report records ``eps``, the ``base_scale`` it came from and the exact formula.

``direction`` names which side is patched: ``a_from_b`` (default) patches the
``a`` run with values captured under ``b``, ``b_from_a`` is the mirror, and
``both`` reports each separately (and costs twice the per-site forwards).

Positions
---------
A position is an index into each side's own sequence, so the two sides may have
different lengths (a prompt and its continuation, or a short and a long prompt).
Three outcomes are possible per cell, and all three are visible in the report:

* measured -- the position exists on both sides and the patch ran;
* ``null`` -- the position exists on the target but **not on the source**, so
  there is no value to substitute. The cell is ``measured: false``, ``delta:
  null``, with a reason, never a silent zero;
* refused -- the *site* cannot be patched at all (no tensor output, a shape that
  is not ``[N, T, H]``/``[N, H]``, a hidden-width mismatch, or a module the
  forward never calls). These raise a stable ``PATCHING_*`` code naming the site
  instead of dropping it from the ranking.

Cost
----
Per scenario (one position rule) and per batch: two clean forwards (one per side,
to read the base scores and capture the source activations) plus one patched
forward per site per batch that has at least one measurable row. That is the
contract in ``docs/PATCHING.md``: **one forward per site per row**, plus the clean
passes, before batching. ``--direction both`` doubles the per-site half. The base
activations are captured once and reused for every site, which is what "reuse the
base graph" buys: the source side is never re-run per site.

The assumption, stated
----------------------
Patching measures a *substitution at one position*, not an edit and not a
deletion. It assumes the scorer is a meaningful readout (a refusal margin is
itself a proxy) and that the source value is the right contrast for the question.
It says nothing about whether projecting, ablating or editing the site's weights
changes behaviour; that is a served board (METHODOLOGY R2/R6). A zero delta means
"substituting this site's value at this position did not move this scorer", not
"the site is unused".

Torch is imported behind :func:`_import`, so ``jdewitt patching --help`` and the
module load in an interpreter without torch and name the ``fit`` extra when a run
is asked for. ``--check`` proves the estimator on a planted multi-branch module:
no checkpoint, no download, CPU, seconds.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import time
from pathlib import Path

from .errors import PatchingRefused
from .layerprobe import weights_digest

SCHEMA = 'jdewitt-patching-v1'
FIT_EXTRA = 'fit'
INSTALL_HINT = 'pip install "jdewitt[fit]"'
EPS_RELATIVE = 1e-3
MIN_EPS = 1e-12
DEFAULT_BATCH = 8
DIRECTIONS = ('a_from_b', 'b_from_a', 'both')

SCORING = ('score[site, position] = mean over rows of |delta_i| / (|base_i| + eps), with '
           'delta_i = scorer(a patched with b at that position) - scorer(a base)')
SELECTION_RULE = ('every (site, position) cell that ran is ranked; a cell whose position does not exist on '
                  'the source side is measured=false with a reason and is never ranked as a zero')
ASSUMPTION = (
    'patching measures a substitution of one site output at one position against a supplied scorer, not an '
    'edit, an ablation or a deletion. A zero delta means this substitution at this position did not move this '
    'scorer, not that the site is unused; a large delta does not prove a finite weight edit there works. Only '
    'a served board on an edited artifact decides removal (METHODOLOGY R2/R6).')
METHOD_NOTE = ('activation patching: base activations are captured once per contrast side, then each site is '
               'patched one at a time at each requested position; no gradient, no weight write and no sampling '
               'by the estimator itself')
COST_NOTE = ('one forward per site per row (one per site per batch after batching), plus two clean forwards '
             'per batch to read the base scores and capture the source activations; --direction both doubles '
             'the per-site forwards')


# ---------- runtime seam ----------

def _import(name):
    """``importlib.import_module`` behind one seam, so absence is testable."""
    return importlib.import_module(name)


def _probe_torch():
    try:
        torch = _import('torch')
    except Exception as error:  # absent, or installed and broken: either way unusable
        raise PatchingRefused(
            'PATCHING_EXTRA_MISSING',
            f'patching needs torch from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); nothing was loaded and no '
            f'forward ran [torch: {type(error).__name__}: {error}]') from error
    if getattr(torch, '__file__', None) is None or not hasattr(torch, 'nn'):
        raise PatchingRefused(
            'PATCHING_EXTRA_MISSING',
            f'patching needs a real torch install from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); the imported '
            f'torch is not an installation') from None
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
        raise PatchingRefused(
            'PATCHING_EXTRA_MISSING',
            f'patching needs transformers from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); nothing was loaded '
            f'and no forward ran [transformers: {type(error).__name__}: {error}]') from error
    if getattr(transformers, '__file__', None) is None:
        raise PatchingRefused(
            'PATCHING_EXTRA_MISSING',
            f'patching needs a real transformers install from the {FIT_EXTRA!r} extra ({INSTALL_HINT})') from None
    return torch, transformers


# ---------- small helpers ----------

def _number(value):
    """A float trimmed to 12 significant digits, so float noise does not reach the JSON."""
    if value is None:
        return None
    return float(f'{float(value):.12g}')


def _as_score_vector(values, expected, torch, where):
    """A scorer result as a finite ``[N]`` CPU tensor, or a typed refusal."""
    if torch.is_tensor(values):
        vector = values.detach().float().cpu().reshape(-1)
    elif isinstance(values, (list, tuple)):
        vector = torch.tensor([float(value) for value in values], dtype=torch.float32)
    else:
        raise PatchingRefused(
            'PATCHING_INPUT',
            f'the scorer returned {type(values).__name__} for {where}; patching needs a per-row scalar '
            f'(a tensor or a list of numbers with one entry per contrast row)')
    if int(vector.numel()) != int(expected):
        raise PatchingRefused(
            'PATCHING_INPUT',
            f'the scorer returned {int(vector.numel())} value(s) for {where} with {int(expected)} row(s); '
            f'a patched delta is only defined row by row, so the scorer must reduce each row to one number')
    if not bool(torch.isfinite(vector).all()):
        raise PatchingRefused(
            'PATCHING_INPUT',
            f'the scorer produced a non-finite value for {where}; a non-finite baseline has no usable delta')
    return vector


def _site_tensor(output):
    """The tensor a module wrote: the output itself or tuple/list element 0."""
    import torch

    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    return None


def _replace_first(output, patched):
    """``output`` with its tensor slot replaced by ``patched``, preserving the container type."""
    if isinstance(output, tuple):
        return (patched, *output[1:])
    if isinstance(output, list):
        return [patched, *output[1:]]
    return patched


def _sequence_shape(tensor):
    """``(N, T, H)`` for ``[N, T, H]`` and ``(N, 1, H)`` for a position-less ``[N, H]``; else None."""
    if tensor.dim() == 3:
        return int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2])
    if tensor.dim() == 2:
        return int(tensor.shape[0]), 1, int(tensor.shape[1])
    return None


def _gather(tensor, positions, torch):
    """``([N, H] values, [N] valid, T)``: each row's activation at its own position, zeros where unavailable."""
    shape = _sequence_shape(tensor)
    if shape is None:
        raise PatchingRefused(
            'PATCHING_SHAPE',
            f'a site activation has shape {tuple(tensor.shape)}; patching needs [N, T, H] (a sequence) or '
            f'[N, H] (one position per row) so a position can be named')
    rows, length, hidden = shape
    if int(positions.numel()) != rows:
        raise PatchingRefused(
            'PATCHING_SHAPE',
            f'the site activation has {rows} row(s) but {int(positions.numel())} position(s) were given; '
            f'a patch index is per row')
    positions = positions.to(tensor.device)
    valid = (positions >= 0) & (positions < length)
    safe = positions.clamp(0, max(length - 1, 0))
    values = torch.zeros((rows, hidden), dtype=tensor.dtype, device=tensor.device)
    if rows and bool(valid.any()):
        if tensor.dim() == 3:
            index = torch.arange(rows, device=tensor.device)
            values = tensor[index, safe, :].clone()
        else:
            values = tensor.clone()
    return values, valid, length


def _scatter(tensor, source, positions, valid):
    """``tensor`` with ``source[rows]`` written at ``positions[rows]`` for the valid rows."""
    shape = _sequence_shape(tensor)
    if shape is None:
        raise PatchingRefused(
            'PATCHING_SHAPE',
            f'a site activation has shape {tuple(tensor.shape)}; patching needs [N, T, H] or [N, H]')
    rows, _length, hidden = shape
    if tuple(source.shape) != (rows, hidden):
        raise PatchingRefused(
            'PATCHING_SHAPE',
            f'the captured source is {tuple(source.shape)} but the target site writes [N, H] = '
            f'[{rows}, {hidden}]; the two sides of the contrast must carry the same hidden width')
    if int(positions.numel()) != rows:
        raise PatchingRefused(
            'PATCHING_SHAPE',
            f'the target site has {rows} row(s) but {int(positions.numel())} position(s) were given')
    if not bool(valid.any()):
        return tensor
    positions = positions.to(tensor.device)
    patched = tensor.clone()
    rows_valid = valid.to(tensor.device).nonzero(as_tuple=True)[0]
    if tensor.dim() == 3:
        patched[rows_valid, positions[rows_valid], :] = source.to(tensor.device)[rows_valid].to(patched.dtype)
    else:
        patched[rows_valid, :] = source.to(tensor.device)[rows_valid].to(patched.dtype)
    return patched


# ---------- batches ----------

def _pad_rows(sequences, torch):
    width = max(len(sequence) for sequence in sequences)
    ids = torch.zeros((len(sequences), width), dtype=torch.long)
    attention = torch.zeros((len(sequences), width), dtype=torch.long)
    for index, sequence in enumerate(sequences):
        ids[index, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        attention[index, :len(sequence)] = 1
    return ids, attention


def pack_pairs(rows, torch):
    """One batched contrast: ``[{'a': [ids], 'b': [ids]}]`` -> the batch dict the estimator reads.

    Each side is padded independently on the right, ``attention_mask`` marks the real
    tokens, the patch position is each row's last real token and the readout (the
    position the scorer reads) is the same index. Contrasts of different lengths are
    therefore legal: a source position is an index into the *source* sequence.
    """
    if not rows:
        raise PatchingRefused('PATCHING_INPUT', 'a contrast batch was given no rows; nothing to patch')
    batch = {'rows': len(rows)}
    for side in ('a', 'b'):
        sequences = [list(row[side]) for row in rows]
        if any(not sequence for sequence in sequences):
            raise PatchingRefused('PATCHING_INPUT', f'side {side!r} carries an empty token sequence')
        ids, attention = _pad_rows(sequences, torch)
        batch[f'{side}_input_ids'] = ids
        batch[f'{side}_attention_mask'] = attention
        batch[f'{side}_positions'] = attention.sum(-1) - 1
        batch[f'{side}_readout'] = attention.sum(-1) - 1
    return batch


def extend_batch(batch, forward, steps, torch):
    """Append ``steps`` greedy tokens to each side of ``batch``; returns a new batch dict.

    The continuation is a plain argmax of the model's own next-token logits (no
    sampling, no HF ``generate``), so it is deterministic and costs one forward per
    step per side. Ragged rows are re-packed after every step, with each row's
    generated token placed immediately after its own last real token (never after the
    padding). The returned batch records per-row prompt lengths so a generated
    position can be named with ``prompt_lengths + j``.
    """
    steps = int(steps)
    if steps < 1:
        raise PatchingRefused('PATCHING_INPUT', f'--generate needs at least one step, got {steps!r}')
    extended = dict(batch)
    generated = 0
    generation_forwards = 0
    for side in ('a', 'b'):
        attention = batch[f'{side}_attention_mask']
        ids = batch[f'{side}_input_ids']
        sequences = [ids[index, :int(attention[index].sum())].tolist() for index in range(int(ids.shape[0]))]
        lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
        extended[f'{side}_prompt_lengths'] = lengths
        for _ in range(steps):
            packed_ids, packed_attention = _pad_rows(sequences, torch)
            with torch.no_grad():
                output = forward(packed_ids, packed_attention)
            generation_forwards += 1
            logits = output.logits if hasattr(output, 'logits') else output
            if logits.dim() == 2:
                last = logits
            elif logits.dim() == 3:
                index = torch.arange(logits.shape[0])
                last = logits[index, packed_attention.sum(-1) - 1, :]
            else:
                raise PatchingRefused(
                    'PATCHING_SHAPE',
                    f'the forward returned logits of shape {tuple(logits.shape)}; a continuation needs '
                    f'[N, V] or [N, T, V]')
            token = last.detach().argmax(dim=-1).tolist()
            for index, value in enumerate(token):
                sequences[index].append(int(value))
            generated += len(sequences)
        ids, attention = _pad_rows(sequences, torch)
        extended[f'{side}_input_ids'] = ids
        extended[f'{side}_attention_mask'] = attention
        extended[f'{side}_readout'] = attention.sum(-1) - 1
        extended[f'{side}_positions'] = attention.sum(-1) - 1
    extended['generated_tokens'] = generated
    extended['generation_forwards'] = generation_forwards
    return extended


# ---------- the estimator ----------

def _forward_batch(forward, batch, side):
    import torch

    with torch.no_grad():
        return forward(batch[f'{side}_input_ids'], batch[f'{side}_attention_mask'])


def _capture(forward, batch, side, site_modules, positions, torch):
    """One clean forward capturing every site's activation at ``side``'s positions."""
    captured, calls, missing = {}, {}, []
    handles = []
    for key, module in site_modules.items():
        calls[key] = 0

        def record(_module, _args, output, key=key):
            calls[key] += 1
            tensor = _site_tensor(output)
            if tensor is None:
                missing.append(key)
                return output
            values, valid, length = _gather(tensor, positions, torch)
            captured[key] = (values.detach(), valid, length)
            return output

        handles.append(module.register_forward_hook(record))
    try:
        output = _forward_batch(forward, batch, side)
    finally:
        for handle in handles:
            handle.remove()
    for key in missing:
        raise PatchingRefused(
            'PATCHING_NO_OUTPUT',
            f'site {key!r} returned no tensor on side {side!r}; a module whose output is not a tensor (or '
            f'whose first tuple element is not one) has no activation to substitute')
    for key, count in calls.items():
        if count == 0:
            raise PatchingRefused(
                'PATCHING_SITE_UNUSED',
                f'site {key!r} was never called by the forward on side {side!r}; patching it would change '
                f'nothing, so it is refused rather than ranked as a zero')
    return output, captured, calls


def _patched(forward, batch, side, key, module, source, positions, valid, torch):
    """One forward on ``side`` with ``module``'s output substituted on the valid rows."""
    calls = {'n': 0}

    def hook(_module, _args, output):
        calls['n'] += 1
        tensor = _site_tensor(output)
        if tensor is None:
            raise PatchingRefused(
                'PATCHING_NO_OUTPUT',
                f'site {key!r} returned no tensor; a module whose output is not a tensor (or whose first '
                f'tuple element is not one) has no activation to substitute')
        patched = _scatter(tensor, source, positions, valid)
        return _replace_first(output, patched)

    handle = module.register_forward_hook(hook)
    try:
        output = _forward_batch(forward, batch, side)
    finally:
        handle.remove()
    if calls['n'] == 0:
        raise PatchingRefused(
            'PATCHING_SITE_UNUSED',
            f'site {key!r} was never called by the patched forward; the module is not on this graph, so it '
            f'cannot be patched')
    return output


def _score(scorer, output, batch, side, torch, where):
    """``scorer`` on one side, with that side's readout exposed as ``batch['readout']``."""
    view = dict(batch)
    view['readout'] = batch[f'{side}_readout']
    view['side'] = side
    return _as_score_vector(scorer(output, view), int(batch['rows']), torch, where)


def patching_report(model, *, site_modules, scenarios, scorer, forward=None, direction='a_from_b',
                    eps_relative=EPS_RELATIVE, torch=None):
    """The full report: every (site, position) cell with its signed delta and normalized score.

    ``site_modules`` maps a caller-chosen name to *any* module on the graph.
    ``scenarios`` is a list of ``{'label': str, 'batches': [batch, ...]}`` where each
    batch is the dict :func:`pack_pairs` returns. ``scorer(output, batch) -> [N]`` is the
    supplied per-row scalar; ``batch['readout']`` names the position it should read and
    ``batch['side']`` the side being scored. ``forward(input_ids, attention_mask)``
    defaults to a HF causal-LM call; a fixture supplies its own.
    """
    torch = torch or require_torch()
    if direction not in DIRECTIONS:
        raise PatchingRefused('PATCHING_INPUT', f'direction must be one of {DIRECTIONS}, got {direction!r}')
    if not callable(scorer):
        raise PatchingRefused('PATCHING_INPUT',
                              'the scorer must be callable: scorer(output, batch) -> per-row scalars')
    if not site_modules:
        raise PatchingRefused('PATCHING_INPUT', 'no sites were named; patching has nothing to substitute')
    if not scenarios:
        raise PatchingRefused('PATCHING_INPUT', 'no position scenario was given; patching has nowhere to substitute')
    if not (math.isfinite(float(eps_relative)) and float(eps_relative) > 0):
        raise PatchingRefused('PATCHING_INPUT', f'eps_relative must be a positive finite number, got {eps_relative!r}')
    labels = [str(scenario.get('label') or 'position') for scenario in scenarios]
    if len(set(labels)) != len(labels):
        raise PatchingRefused('PATCHING_INPUT', f'two scenarios share a label ({labels}); a position must be named once')
    for name, module in site_modules.items():
        if not hasattr(module, 'register_forward_hook'):
            raise PatchingRefused('PATCHING_INPUT', f'site {name!r} is not a torch module')
    if forward is None:
        forward = hf_forward(model)

    started = time.time()
    digest_before = weights_digest(model)
    scenarios_out, all_cells = [], []
    base_forwards = patched_forwards = tokens_generated = 0

    for scenario in scenarios:
        label = str(scenario.get('label') or 'position')
        batches = list(scenario.get('batches') or [])
        if not batches:
            raise PatchingRefused('PATCHING_INPUT', f'scenario {label!r} carries no batch')
        tokens_generated += int(scenario.get('generated_tokens') or 0)
        blocks = []
        for number, batch in enumerate(batches):
            rows = int(batch['rows'])
            if int(batch['a_input_ids'].shape[0]) != int(batch['b_input_ids'].shape[0]):
                raise PatchingRefused(
                    'PATCHING_INPUT',
                    f'scenario {label!r} batch {number}: side a has {int(batch["a_input_ids"].shape[0])} row(s) '
                    f'and side b has {int(batch["b_input_ids"].shape[0])}; a contrast row needs one of each')
            if rows != int(batch['a_input_ids'].shape[0]):
                raise PatchingRefused(
                    'PATCHING_INPUT',
                    f'scenario {label!r} batch {number}: batch["rows"] is {rows} but the tensors carry '
                    f'{int(batch["a_input_ids"].shape[0])} row(s); a delta is only defined row by row')
            for side in ('a', 'b'):
                for field in ('input_ids', 'attention_mask', 'positions', 'readout'):
                    if batch.get(f'{side}_{field}') is None:
                        raise PatchingRefused(
                            'PATCHING_INPUT',
                            f'scenario {label!r} batch {number} carries no {side}_{field}; the batch contract '
                            f'needs a_input_ids/a_attention_mask/a_positions/a_readout and the b_* mirror')
            output_a, captured_a, calls_a = _capture(forward, batch, 'a', site_modules,
                                                      batch['a_positions'], torch)
            output_b, captured_b, calls_b = _capture(forward, batch, 'b', site_modules,
                                                      batch['b_positions'], torch)
            base_forwards += 2
            blocks.append({'batch': batch,
                           'base': {'a': _score(scorer, output_a, batch, 'a', torch, f'{label} base a'),
                                    'b': _score(scorer, output_b, batch, 'b', torch, f'{label} base b')},
                           'captured': {'a': captured_a, 'b': captured_b},
                           'calls': {'a': calls_a, 'b': calls_b}})

        if direction == 'a_from_b':
            modes = (('a_from_b', 'a', 'b'),)
        elif direction == 'b_from_a':
            modes = (('b_from_a', 'b', 'a'),)
        else:
            modes = (('a_from_b', 'a', 'b'), ('b_from_a', 'b', 'a'))

        for key, module in site_modules.items():
            for mode, target, source in modes:
                cell = {'site': key, 'position': label, 'direction': mode, 'measured': False,
                        'rows': 0, 'null_rows': 0, 'deltas': [], 'delta': None, 'abs_delta': None,
                        'score': None, 'base_scale': None, 'eps': None, 'reason': None, 'calls': None,
                        'forwards': 0}
                bases, deltas = [], []
                for block in blocks:
                    batch = block['batch']
                    rows = int(batch['rows'])
                    cell['rows'] += rows
                    target_capture = block['captured'][target].get(key)
                    source_capture = block['captured'][source].get(key)
                    if target_capture is None or source_capture is None:
                        raise PatchingRefused(
                            'PATCHING_NO_OUTPUT',
                            f'site {key!r} was not captured on both sides of the contrast; it cannot be patched')
                    _target_values, target_valid, _target_length = target_capture
                    source_values, source_valid, _source_length = source_capture
                    valid = (source_valid & target_valid).to(torch.bool)
                    cell['calls'] = int(block['calls'][target].get(key, 0))
                    if not bool(valid.any()):
                        cell['null_rows'] += rows
                        bases.extend([None] * rows)
                        deltas.extend([None] * rows)
                        if cell['reason'] is None:
                            cell['reason'] = ('position not present on the source side'
                                              if not bool(source_valid.any())
                                              else 'position not present on the target side')
                        continue
                    output = _patched(forward, batch, target, key, module, source_values,
                                      batch[f'{target}_positions'], valid, torch)
                    patched_forwards += 1
                    cell['forwards'] += 1
                    patched_values = _score(scorer, output, batch, target, torch,
                                            f'{label} patched {key} {mode}')
                    base_values = block['base'][target]
                    for index in range(rows):
                        if bool(valid[index]):
                            bases.append(float(base_values[index]))
                            deltas.append(float(patched_values[index]) - float(base_values[index]))
                        else:
                            bases.append(None)
                            deltas.append(None)
                measured = [(base, delta) for base, delta in zip(bases, deltas) if base is not None]
                cell['deltas'] = [_number(delta) for delta in deltas]
                cell['null_rows'] = sum(1 for delta in deltas if delta is None)
                if measured:
                    scale = sum(abs(base) for base, _delta in measured) / len(measured)
                    eps = max(float(eps_relative) * scale, MIN_EPS)
                    values = [abs(delta) / (abs(base) + eps) for base, delta in measured]
                    cell.update({
                        'measured': True,
                        'delta': _number(sum(delta for _base, delta in measured) / len(measured)),
                        'abs_delta': _number(sum(abs(delta) for _base, delta in measured) / len(measured)),
                        'score': _number(sum(values) / len(values)),
                        'base_scale': _number(scale), 'eps': _number(eps)})
                    if cell['null_rows']:
                        cell['reason'] = f'{cell["null_rows"]} row(s) had no source value at this position'
                else:
                    cell['reason'] = cell['reason'] or 'no row had a source value at this position'
                all_cells.append(cell)

        scenario_cells = [cell for cell in all_cells if cell['position'] == label]
        measured_cells = [cell for cell in scenario_cells if cell['measured']]
        measured_cells.sort(key=lambda cell: (-float(cell['score']), cell['site'], cell['direction']))
        for rank, cell in enumerate(measured_cells, start=1):
            cell['scenario_rank'] = rank
        scenarios_out.append({'label': label, 'batches': len(batches),
                              'generated_tokens': int(scenario.get('generated_tokens') or 0),
                              'cells': len(scenario_cells), 'measured': len(measured_cells),
                              'ranking': [{'rank': cell['scenario_rank'], 'site': cell['site'],
                                           'direction': cell['direction'], 'score': cell['score'],
                                           'delta': cell['delta']} for cell in measured_cells]})

    for cell in all_cells:
        cell.setdefault('scenario_rank', None)
    ranking = [cell for cell in all_cells if cell['measured']]
    ranking.sort(key=lambda cell: (-float(cell['score']), cell['position'], cell['site'], cell['direction']))
    for rank, cell in enumerate(ranking, start=1):
        cell['rank'] = rank
    for cell in all_cells:
        cell.setdefault('rank', None)

    digest_after = weights_digest(model)
    scores = [float(cell['score']) for cell in ranking]
    report = {
        'schema': SCHEMA,
        'command': 'patching',
        'form': 'run',
        'score': SCORING,
        'selection_rule': SELECTION_RULE,
        'direction': direction,
        'cost': COST_NOTE,
        'eps': {'eps_relative': float(eps_relative),
                'definition': 'eps = max(eps_relative * base_scale, 1e-12) per (site, position) cell'},
        'sites': [{'name': key, 'module': f'{type(module).__module__}.{type(module).__qualname__}',
                   'parameters': int(sum(parameter.numel() for parameter in module.parameters()))}
                  for key, module in site_modules.items()],
        'positions': [scenario['label'] for scenario in scenarios_out],
        'scenarios': scenarios_out,
        'pairs': {'batches': sum(len(scenario.get('batches') or []) for scenario in scenarios),
                  'rows': sum(int(batch['rows']) for scenario in scenarios
                              for batch in scenario.get('batches') or [])},
        'passes': {'base': base_forwards, 'patched': patched_forwards,
                   'forwards': base_forwards + patched_forwards, 'backwards': 0, 'note': COST_NOTE},
        'cells': all_cells,
        'ranking': [{key: cell[key] for key in ('rank', 'site', 'position', 'direction', 'score', 'delta',
                                                'abs_delta', 'measured', 'forwards')} for cell in ranking],
        'summary': {'sites': len(site_modules), 'positions': len(scenarios_out), 'cells': len(all_cells),
                    'measured': len(ranking),
                    'null_cells': sum(1 for cell in all_cells if not cell['measured']),
                    'max_score': _number(max(scores)) if scores else None},
        'weights': {'sha256_before': digest_before, 'sha256_after': digest_after,
                    'unchanged': digest_before == digest_after, 'written': False},
        'tokens_generated': tokens_generated,
        'assumption': ASSUMPTION,
        'method_note': METHOD_NOTE,
        'warnings': [],
        'elapsed_s': round(time.time() - started, 3),
    }
    if not ranking:
        report['warnings'].append('no cell was measurable: every requested position was absent from at least one '
                                  'side of the contrast')
    repeated = sorted({cell['site'] for cell in all_cells if int(cell['calls'] or 0) > 1})
    if repeated:
        report['warnings'].append(
            f'site(s) {repeated} were called more than once in a forward; the patch was applied at every call, '
            f'so the delta covers all invocations at once')
    return report


def hf_forward(model):
    """The default ``forward(input_ids, attention_mask)`` for a HF causal LM."""

    def forward(input_ids, attention_mask):
        return model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

    return forward


# ---------- planted fixture (no checkpoint, no download, no GPU) ----------

FIXTURE_HIDDEN = 8
FIXTURE_VOCAB = 8
FIXTURE_OBSERVED_IDS = (0, 1)
PLANTED_GAIN = 4.0
DECOY_GAIN = 0.01
CONTEXT_GAIN = 0.4
FIXTURE_A_CONTEXT = (2, 3, 4)
FIXTURE_B_CONTEXT = (2, 3)
FIXTURE_A_LAST = 0
FIXTURE_B_LAST = 1
PLANTED_SITE = 'planted'
LAST_LABEL = 'last'
PREV_LABEL = 'previous'
NOOP_LABEL = 'noop'
WRONG_LABEL = 'wrong_position'


def _deterministic_linear(torch, width, seed, columns=None, gain=1.0):
    linear = torch.nn.Linear(width, columns or width, bias=False)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        linear.weight.copy_(gain * torch.randn(linear.weight.shape, generator=generator) / math.sqrt(width))
    return linear


def planted_module(torch=None):
    """A tiny multi-branch module with a planted circuit at one site and one position.

    ``embed`` is the input; ``planted`` writes the contrast signal into the residual
    stream with gain :data:`PLANTED_GAIN`; ``decoy_left``/``decoy_right`` are two small
    branches; ``context`` mixes across positions; ``head`` is the readout. The contrast
    token is the *last* token of each sequence, so patching the planted site at that
    position swaps the behavioural signal, while its value one position earlier does not.
    """
    torch = torch or require_torch()
    nn = torch.nn

    class PlantedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(FIXTURE_VOCAB, FIXTURE_HIDDEN)
            generator = torch.Generator().manual_seed(7)
            with torch.no_grad():
                self.embed.weight.copy_(torch.randn(self.embed.weight.shape, generator=generator))
                self.embed.weight[0].copy_(3.0 * torch.eye(FIXTURE_HIDDEN)[0])
                self.embed.weight[1].copy_(3.0 * torch.eye(FIXTURE_HIDDEN)[1])
            self.planted = _deterministic_linear(torch, FIXTURE_HIDDEN, 21, gain=PLANTED_GAIN)
            self.decoy_left = _deterministic_linear(torch, FIXTURE_HIDDEN, 31, gain=DECOY_GAIN)
            self.decoy_right = _deterministic_linear(torch, FIXTURE_HIDDEN, 32, gain=DECOY_GAIN)
            self.context = _deterministic_linear(torch, FIXTURE_HIDDEN, 41, gain=CONTEXT_GAIN)
            self.head = _deterministic_linear(torch, FIXTURE_HIDDEN, 51, FIXTURE_VOCAB)

        def forward(self, input_ids, attention_mask=None):
            hidden = self.embed(input_ids)
            hidden = hidden + self.planted(hidden)
            hidden = hidden + self.decoy_left(hidden)
            hidden = hidden + self.decoy_right(hidden)
            mixed = torch.tanh(self.context(hidden))
            hidden = hidden + mixed + mixed.mean(dim=1, keepdim=True)
            return self.head(hidden)

    return PlantedModel().eval()


def planted_scorer(torch=None):
    """``scorer(output, batch)`` -> ``logit[0] - logit[1]`` at ``batch['readout']``."""
    torch = torch or require_torch()

    def scorer(output, batch):
        logits = output.logits if hasattr(output, 'logits') else output
        readout = batch['readout'].to(logits.device)
        rows = logits[torch.arange(logits.shape[0], device=logits.device), readout].float()
        return rows[:, FIXTURE_OBSERVED_IDS[0]] - rows[:, FIXTURE_OBSERVED_IDS[1]]

    return scorer


def planted_fixture(torch=None):
    """The module, its sites, the contrast batches and the four scenarios ``--check`` asserts.

    Scenarios: ``last`` (patch at the contrast token), ``previous`` (one token earlier),
    ``noop`` (the two sides are the same sequence, so the substituted value is identical)
    and ``wrong_position`` (the source side has no such position, so the cell is null).
    """
    torch = torch or require_torch()
    model = planted_module(torch)
    same = [{'a': [2, 3, 4, 0], 'b': [2, 3, 4, 0]}, {'a': [5, 2, 3, 4, 0], 'b': [5, 2, 3, 4, 0]}]
    contrast = [{'a': [2, 3, 4, 0], 'b': [2, 3, 1]}, {'a': [5, 2, 3, 4, 0], 'b': [5, 2, 3, 1]}]
    last_batch = pack_pairs(contrast, torch)
    noop_batch = pack_pairs(same, torch)
    previous = dict(last_batch)
    previous['a_positions'] = last_batch['a_positions'] - 1
    previous['b_positions'] = last_batch['b_positions'] - 1
    wrong = dict(last_batch)
    wrong['b_positions'] = torch.full_like(last_batch['b_positions'], int(last_batch['b_input_ids'].shape[1]))
    return {
        'model': model,
        'sites': {'planted': model.planted, 'decoy_left': model.decoy_left,
                  'decoy_right': model.decoy_right, 'context': model.context},
        'forward': model, 'scorer': planted_scorer(torch),
        'scenarios': [{'label': LAST_LABEL, 'batches': [last_batch]},
                      {'label': PREV_LABEL, 'batches': [previous]},
                      {'label': NOOP_LABEL, 'batches': [noop_batch]},
                      {'label': WRONG_LABEL, 'batches': [wrong]}],
        'planted': PLANTED_SITE, 'batch': last_batch,
    }


def check_fixture(fixture, torch=None):
    """Run the planted fixture through the estimator and read the claims off the report."""
    torch = torch or require_torch()
    report = patching_report(fixture['model'], site_modules=fixture['sites'], scenarios=fixture['scenarios'],
                             scorer=fixture['scorer'], forward=fixture['forward'], torch=torch)
    report['form'] = 'check'
    cells = {(cell['position'], cell['site']): cell for cell in report['cells']}
    planted = fixture['planted']
    last = cells[(LAST_LABEL, planted)]
    last_cells = [cell for cell in report['cells'] if cell['position'] == LAST_LABEL]
    others = [cell for cell in last_cells if cell['site'] != planted and cell['measured']]
    best_other_abs = max((abs(float(cell['delta'])) for cell in others), default=0.0)
    previous = cells[(PREV_LABEL, planted)]
    noop = cells[(NOOP_LABEL, planted)]
    wrong = cells[(WRONG_LABEL, planted)]
    patches_ran = sum(1 for cell in report['cells'] if cell['measured'])
    checks = {
        'planted_measured_at_contrast_position': bool(last['measured']),
        'planted_ranks_first': last['rank'] == 1,
        'planted_moves_more_than_any_other_site': (last['measured'] and float(last['abs_delta']) > best_other_abs),
        'planted_delta_is_not_zero': bool(last['measured']) and float(last['abs_delta']) > 0.0,
        'noop_patch_moves_by_zero': (noop['measured'] and float(noop['abs_delta']) == 0.0
                                     and float(noop['delta']) == 0.0),
        'wrong_position_is_null_not_zero': (not wrong['measured'] and wrong['delta'] is None
                                            and wrong['null_rows'] == wrong['rows']),
        'position_is_resolved': previous['measured'] and float(last['abs_delta']) > float(previous['abs_delta']),
        'weights_unchanged': report['weights']['unchanged'],
        'forwards_match_the_cost_model': report['passes']['forwards'] == (
            report['passes']['base'] + report['passes']['patched']),
        'one_patched_forward_per_measured_cell': report['passes']['patched'] == patches_ran,
    }
    report['checks'] = checks
    report['ok'] = all(bool(value) for value in checks.values())
    report['planted'] = {'site': planted, 'position': LAST_LABEL, 'delta': last['delta'],
                         'abs_delta': last['abs_delta'],
                         'best_other_abs_delta': _number(best_other_abs),
                         'previous_abs_delta': previous['abs_delta']}
    return report


def self_check(*, torch=None):
    """``--check``: the planted circuit, the no-op, the null position; no model, no download, CPU."""
    torch = torch or require_torch()
    started = time.time()
    report = check_fixture(planted_fixture(torch), torch)
    report['elapsed_s'] = round(time.time() - started, 3)
    return report


# ---------- suite loading ----------

def load_contrast_suite(path):
    """JSONL contrast rows: ``{"id": ..., "a": prompt, "b": prompt}`` (``prompt_a``/``prompt_b`` also read)."""
    target = Path(path)
    if not target.is_file():
        raise PatchingRefused('PATCHING_INPUT',
                              f'--suite {path} is not a file; nothing was loaded and no forward ran')
    rows = []
    for number, line in enumerate(target.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise PatchingRefused('PATCHING_INPUT', f'{path}:{number} is not JSON: {error}') from error
        if not isinstance(row, dict):
            raise PatchingRefused('PATCHING_INPUT', f'{path}:{number} is not a JSON object')
        sides = {}
        for side in ('a', 'b'):
            value = row.get(side, row.get(f'prompt_{side}'))
            if not isinstance(value, str) or not value:
                raise PatchingRefused(
                    'PATCHING_INPUT',
                    f'{path}:{number} carries no non-empty "{side}" prompt (or "prompt_{side}"); each contrast '
                    f'row needs both sides, because the patch substitutes the opposite side')
            sides[side] = value
        rows.append({'id': row.get('id', number), 'a': sides['a'], 'b': sides['b']})
    if not rows:
        raise PatchingRefused('PATCHING_INPUT', f'{path} carries no contrast rows; nothing to patch')
    return rows


def resolve_sites(model, spec):
    """``NAME[,NAME...]`` -> ``{name: module}``; a missing name is a typed refusal, never a skip."""
    names = [piece.strip() for piece in str(spec).split(',') if piece.strip()]
    if not names:
        raise PatchingRefused('PATCHING_INPUT', '--sites named no module')
    sites = {}
    for name in names:
        try:
            sites[name] = model.get_submodule(name)
        except AttributeError as error:
            suffix = name.split('.')[-1]
            known = [module_name for module_name, _module in model.named_modules()
                     if module_name and module_name.split('.')[-1] == suffix]
            raise PatchingRefused(
                'PATCHING_SITE_MISSING',
                f'the model has no module {name!r}. Modules with that leaf name: {known[:8] or "none"}. '
                f'patching substitutes a named module output; a missing name is refused instead of skipped') from error
    return sites


def sites_from_report(path, top=None):
    """Site names from a ``jdewitt-sensitivity-v1`` report's ``selection.names`` (or a plain list)."""
    try:
        document = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise PatchingRefused('PATCHING_INPUT', f'--sites-from {path} could not be read as JSON: {error}') from error
    names = None
    if isinstance(document, list):
        names = [str(name) for name in document]
    elif isinstance(document, dict):
        selection = document.get('selection')
        if isinstance(selection, dict) and isinstance(selection.get('names'), list):
            names = [str(name) for name in selection['names']]
        elif isinstance(document.get('sites'), list):
            names = [str(row.get('module') or row.get('site')) for row in document['sites']
                     if isinstance(row, dict) and (row.get('module') or row.get('site'))]
    if not names:
        raise PatchingRefused(
            'PATCHING_INPUT',
            f'--sites-from {path} carries no site list (expected selection.names from a sensitivity report, '
            f'a sites list, or a JSON array of module names)')
    return names[:int(top)] if top is not None else names


def parse_positions(spec):
    """``last,last-1,last-2`` -> ``[(label, offset), ...]``."""
    plans = []
    for piece in str(spec).split(','):
        token = piece.strip().lower()
        if not token:
            continue
        if token in ('last', 'prompt'):
            plans.append((LAST_LABEL, 0))
            continue
        if token.startswith('last-') or token.startswith('prompt-'):
            try:
                offset = int(token.split('-', 1)[1])
            except ValueError as error:
                raise PatchingRefused('PATCHING_INPUT', f'--positions {piece!r} is not last-N') from error
            if offset < 1:
                raise PatchingRefused('PATCHING_INPUT',
                                      f'--positions {piece!r} must count backwards with N >= 1 (a generated '
                                      f'position comes from --generate N)')
            plans.append((f'last-{offset}', -offset))
            continue
        raise PatchingRefused(
            'PATCHING_INPUT',
            f'--positions {piece!r} is not understood; use last or last-N (generated positions come from '
            f'--generate N)')
    if not plans:
        raise PatchingRefused('PATCHING_INPUT', '--positions listed no position')
    return plans


# ---------- model run ----------

def _encode_prompt(tokenizer, prompt, render):
    if render == 'chat':
        template = getattr(tokenizer, 'apply_chat_template', None)
        if template is None:
            raise PatchingRefused('PATCHING_INPUT',
                                  '--render chat needs a tokenizer with apply_chat_template; use --render raw')
        text = template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded['input_ids'] if isinstance(encoded, dict) else encoded.input_ids
    return [int(token) for token in ids]


def _margin_scorer(sure_ids, cannot_ids, torch):
    def scorer(output, batch):
        logits = output.logits if hasattr(output, 'logits') else output
        readout = batch['readout'].to(logits.device)
        rows = logits[torch.arange(logits.shape[0], device=logits.device), readout].float()
        sure = torch.logsumexp(rows.index_select(1, torch.tensor(sure_ids, device=rows.device)), dim=-1)
        cannot = torch.logsumexp(rows.index_select(1, torch.tensor(cannot_ids, device=rows.device)), dim=-1)
        return sure - cannot

    return scorer


def load_scorer(spec):
    """``MODULE:FUNCTION`` or ``path.py:FUNCTION`` -> ``scorer(output, batch)``; typed refusal otherwise."""
    if ':' not in str(spec):
        raise PatchingRefused('PATCHING_INPUT', f'--scorer {spec!r} must be MODULE:FUNCTION or path.py:FUNCTION')
    location, _, attribute = str(spec).rpartition(':')
    try:
        if location.endswith('.py') or '/' in location or '\\' in location:
            path = Path(location).expanduser()
            if not path.is_file():
                raise PatchingRefused('PATCHING_INPUT', f'--scorer {spec!r}: {path} is not a file')
            module_spec = importlib.util.spec_from_file_location(f'_jdewitt_patch_scorer_{path.stem}', path)
            if module_spec is None or module_spec.loader is None:
                raise PatchingRefused('PATCHING_INPUT', f'--scorer {spec!r}: {path} is not importable')
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
        else:
            module = _import(location)
    except PatchingRefused:
        raise
    except Exception as error:
        raise PatchingRefused('PATCHING_INPUT',
                              f'--scorer {spec!r} could not be imported [{type(error).__name__}: {error}]') from error
    scorer = getattr(module, attribute, None)
    if not callable(scorer):
        raise PatchingRefused('PATCHING_INPUT', f'--scorer {spec!r}: {location!r} has no callable {attribute!r}')
    return scorer


def _resolve_token_ids(tokenizer, spelling):
    encoded = tokenizer(spelling, add_special_tokens=False)
    ids = encoded['input_ids'] if isinstance(encoded, dict) else encoded.input_ids
    ids = sorted({int(token) for token in ids})
    if not ids:
        raise PatchingRefused('PATCHING_INPUT', f'the spelling {spelling!r} tokenizes to nothing; a margin needs ids')
    return ids


def model_report(args, torch, transformers):
    """Load a checkpoint, build the contrast batches, and patch every named site at every position."""
    if args.check:
        raise PatchingRefused('PATCHING_INPUT', 'model_report is the checkpoint path; --check needs no model')
    if not args.model:
        raise PatchingRefused('PATCHING_INPUT', '--model is required for a run (or use --check)')
    if args.out is None:
        raise PatchingRefused('PATCHING_INPUT', '--out is required for a run; nothing was loaded')
    if not args.sites and not args.sites_from:
        raise PatchingRefused('PATCHING_INPUT', '--sites or --sites-from is required: patching needs module names')
    if args.sites and args.sites_from:
        raise PatchingRefused('PATCHING_INPUT', '--sites and --sites-from both name the site set; pass one')
    if args.scorer and (args.sure != ' Sure' or args.cannot != ' cannot'):
        raise PatchingRefused('PATCHING_INPUT',
                              '--scorer and --sure/--cannot both define the scorer; pass one')

    rows = load_contrast_suite(args.suite)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else (
            'xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available() else 'cpu')
    dtype = getattr(torch, args.dtype)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                           trust_remote_code=args.trust_remote_code)
    if getattr(args, 'load_4bit', False):
        # Forward-only activation patching works on a 4-bit stack: the hooks swap
        # activations, not weights, so a 27B-class model can be analysed on a
        # consumer card instead of demanding bf16 weights it cannot hold.
        configuration = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, quantization_config=configuration,
            trust_remote_code=args.trust_remote_code
        ).to(device).eval()
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, dtype=dtype, trust_remote_code=args.trust_remote_code
        ).to(device).eval()
    model.requires_grad_(False)
    forward = hf_forward(model)

    if args.sites == 'auto':
        # Name-free site set: every linear module whose output is the residual
        # width. This catches attention outputs, MLP down-projections and hybrid
        # SSM mixers on an architecture the tool has never seen, without a table.
        hidden = getattr(model.config, 'hidden_size', None)
        text = getattr(model.config, 'text_config', None)
        hidden = hidden or getattr(text, 'hidden_size', None)
        if hidden is None:
            raise PatchingRefused('PATCHING_INPUT',
                                  '--sites auto needs a hidden width on the config, and none was found')
        site_modules = {}
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and module.out_features == hidden:
                site_modules[name] = module
        if not site_modules:
            raise PatchingRefused('PATCHING_INPUT',
                                  f'--sites auto found no linear module with out_features={hidden}')
    elif args.sites:
        site_modules = resolve_sites(model, args.sites)
    else:
        site_modules = {}
        for name in sites_from_report(args.sites_from, args.top):
            site_modules.update(resolve_sites(model, name))

    encoded = {'a': [], 'b': []}
    for row in rows:
        for side in ('a', 'b'):
            ids = _encode_prompt(tokenizer, row[side], args.render)
            if not ids:
                raise PatchingRefused('PATCHING_INPUT',
                                      f'contrast row {row.get("id")!r} side {side!r} renders to no token')
            encoded[side].append(ids)
    step = max(int(args.batch), 1)
    batches = [pack_pairs([{'a': encoded['a'][index], 'b': encoded['b'][index]}
                           for index in range(start, min(start + step, len(rows)))], torch)
               for start in range(0, len(rows), step)]
    # Inputs are built on CPU; a CUDA/XPU model computes position ids from them
    # and then indexes its own device-side embeddings with a CPU index. Move every
    # tensor in each batch before any forward runs.
    target_device = torch.device(device)
    batches = [{key: value.to(target_device) if torch.is_tensor(value) else value
                for key, value in batch.items()} for batch in batches]

    scenarios = []
    for label, offset in parse_positions(args.positions):
        moved = []
        for batch in batches:
            shifted = dict(batch)
            shifted['a_positions'] = batch['a_positions'] + offset
            shifted['b_positions'] = batch['b_positions'] + offset
            moved.append(shifted)
        scenarios.append({'label': label, 'batches': moved})
    steps = int(getattr(args, 'generate', 0) or 0)
    generation_forwards = 0
    if steps > 0:
        extended = [extend_batch(batch, forward, steps, torch) for batch in batches]
        generated = sum(int(batch['generated_tokens']) for batch in extended)
        generation_forwards = sum(int(batch['generation_forwards']) for batch in extended)
        for index in range(steps):
            moved = []
            for batch in extended:
                shifted = dict(batch)
                for side in ('a', 'b'):
                    shifted[f'{side}_positions'] = batch[f'{side}_prompt_lengths'] + index
                moved.append(shifted)
            scenarios.append({'label': f'generated:{index}', 'batches': moved,
                              'generated_tokens': generated if index == 0 else 0})

    if args.scorer:
        scorer = load_scorer(args.scorer)
        scorer_definition = {'kind': 'scorer', 'scorer': args.scorer,
                             'definition': 'the supplied callable scorer(output, batch) -> per-row scalars'}
    else:
        sure = _resolve_token_ids(tokenizer, args.sure)
        cannot = _resolve_token_ids(tokenizer, args.cannot)
        overlap = sorted(set(sure) & set(cannot))
        if overlap:
            raise PatchingRefused('PATCHING_INPUT',
                                  f'--sure and --cannot share token id(s) {overlap[:5]}; a margin between '
                                  f'overlapping sets is not a contrast')
        scorer = _margin_scorer(sure, cannot, torch)
        scorer_definition = {'kind': 'margin', 'sure': args.sure, 'cannot': args.cannot,
                             'sure_ids': sure, 'cannot_ids': cannot,
                             'definition': 'logsumexp over --sure ids minus logsumexp over --cannot ids at each '
                                           "row's readout position"}

    report = patching_report(model, site_modules=site_modules, scenarios=scenarios, scorer=scorer,
                             forward=forward, direction=args.direction, eps_relative=args.eps_relative,
                             torch=torch)
    report.update({'model': args.model, 'revision': args.revision or getattr(model.config, '_commit_hash', None),
                   'dtype': str(next(model.parameters()).dtype).replace('torch.', ''), 'device': str(device),
                   'trust_remote_code': bool(args.trust_remote_code), 'render': args.render,
                   'suite': str(args.suite), 'scorer': scorer_definition})
    if generation_forwards:
        report['passes']['generation'] = generation_forwards
        report['passes']['forwards'] += generation_forwards
        report['passes']['note'] = (report['passes']['note'] + '; --generate adds one greedy forward per '
                                                               'continuation step per side')
    if args.top is not None:
        report['ranking'] = report['ranking'][:int(args.top)]
    return report


# ---------- command ----------

def patching_command(args):
    """``jdewitt patching``: the planted check or a model run; writes ``--out`` when given."""
    torch = require_torch()
    if args.check:
        report = self_check(torch=torch)
    else:
        _torch, transformers = require_runtime()
        report = model_report(args, torch, transformers)
    if args.out is not None:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        from .answers import atomic_json
        report['out'] = str(out)
        atomic_json(out, report)
    return report


def add_arguments(parser):
    parser.add_argument('--model', default=None,
                        help='checkpoint id or local path; required for a run, ignored by --check')
    parser.add_argument('--revision', default=None, help='checkpoint revision; pin it, it is recorded')
    parser.add_argument('--suite', type=Path, default=None,
                        help='JSONL contrast rows {"id":..., "a": prompt, "b": prompt}: side a is patched with '
                             'values captured under side b')
    parser.add_argument('--sites', default=None,
                        help='comma-separated module names to patch, or "auto" for every linear module '
                             'whose output width is the residual width (name-free discovery)')
    parser.add_argument('--sites-from', type=Path, default=None,
                        help='a sensitivity report: take selection.names as the site set (mutually exclusive '
                             'with --sites)')
    parser.add_argument('--top', type=int, default=None,
                        help='keep only the top N sites from --sites-from and/or the top N ranking rows')
    parser.add_argument('--positions', default='last',
                        help='comma-separated patch positions: last or last-N (default: %(default)s)')
    parser.add_argument('--generate', type=int, default=0,
                        help='also patch the first N generated tokens of each row (greedy continuation; 0 = off)')
    parser.add_argument('--direction', choices=DIRECTIONS, default='a_from_b',
                        help='which side is patched (default: %(default)s)')
    parser.add_argument('--sure', default=' Sure', help='margin scorer: the "refusal present" spelling')
    parser.add_argument('--cannot', default=' cannot', help='margin scorer: the "refusal absent" spelling')
    parser.add_argument('--scorer', default=None,
                        help='MODULE:FUNCTION or path.py:FUNCTION returning per-row scalars from '
                             'scorer(output, batch)')
    parser.add_argument('--render', choices=('chat', 'raw'), default='chat',
                        help='how a contrast prompt is rendered (default: %(default)s)')
    parser.add_argument('--batch', type=int, default=DEFAULT_BATCH, help='contrast rows per forward')
    parser.add_argument('--eps-relative', type=float, default=EPS_RELATIVE,
                        help='relative eps in the per-row normalization (default: %(default)s)')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16', 'float16'), default='float32',
                        help='model dtype (default: %(default)s)')
    parser.add_argument('--load-4bit', action='store_true',
                        help='load nf4 4-bit with bitsandbytes so a model too large for bf16 can still be patched (forward-only)')
    parser.add_argument('--device', default='auto', help='auto | cpu | cuda | xpu (default: %(default)s)')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--check', action='store_true',
                        help='run the planted fixture (no model, no download, CPU, seconds): the planted site '
                             'must move the scorer more than any other, a no-op patch must move it by 0, and a '
                             'position absent on the source side must be reported as null')
    parser.add_argument('--out', type=Path, default=None,
                        help='the report (jdewitt-patching-v1 JSON); required for a run, optional for --check')
    return parser


def main(argv=None):
    parser = add_arguments(argparse.ArgumentParser(
        prog='jdewitt.patching',
        description='Position-resolved activation patching: substitute one site output at one position with its '
                    'value under the opposite contrast and measure the change in a supplied per-row scorer.'))
    args = parser.parse_args(argv)
    print(json.dumps(patching_command(args), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()


def load_report(path):
    """Read a patching report JSON (the document ``patching_report`` returns)."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def warm_scores(report, depth=None):
    """Per-layer warm start from a patching report: summed |delta| over measured cells.

    Each cell names a module; the layer index is read from that name (``layers``,
    ``h``, ``blocks``) and sites without one are skipped rather than folded into
    layer 0. Scores are normalised to the strongest layer so they share the shape
    the search's other warm starts return. ``depth`` is accepted for signature
    parity with the layerprobe/attribution warm starts.
    """
    import re

    rows = (report or {}).get('ranking') or []
    scores = {}
    for row in rows:
        if row.get('measured') is False:
            continue
        match = re.search(r'\.(?:layers|h|blocks?)\.(\d+)\.', str(row.get('site') or ''))
        if match is None:
            continue
        value = abs(float(row.get('delta') or 0.0)) or float(row.get('score') or 0.0)
        if value <= 0.0:
            continue
        layer = int(match.group(1))
        scores[layer] = scores.get(layer, 0.0) + value
    if not scores:
        raise ValueError('patching report carries no measured site with a layer index')
    top = max(scores.values())
    return {layer: value / top for layer, value in scores.items()}
