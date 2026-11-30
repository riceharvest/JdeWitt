# SPDX-License-Identifier: AGPL-3.0-or-later
"""sensitivity: rank EVERY parameter tensor by a behaviour-vs-retention gradient ratio.

Every other selector in this repository assumes where the refusal behaviour is
written: ``layerprobe`` and ``attribute`` walk the decoder stack's residual
writers, ``spanfit`` edits ``o_proj``/``down_proj``, and the GGUF paths name
tensors from a layout registry. Those assumptions are the ceiling on a new
lineage: a checkpoint whose refusal lives somewhere else (an embedding row, a
``q_proj``, an MLP gate, a per-expert tensor, a layer-norm gain) is invisible to
all of them.

This module drops the assumption. It takes no tensor list, no layer footprint and
no architecture name: it walks ``model.named_parameters()`` and scores **every**
parameter tensor of whatever module it is handed.

The estimator, exactly
----------------------
Two contrasting trajectory sets, one objective each, one zeroed-grad backward
per objective::

    S_beh[theta] = || d L_beh / d theta ||_2      # behaviour objective
    S_keep[theta] = || d L_keep / d theta ||_2    # retention objective
    score[theta] = S_beh[theta] / (S_keep[theta] + eps)

``L_beh`` is a supplied scalar objective over contrast A vs contrast B answers --
the shipped one is a token-set logit margin,
``mean_rows [ logsumexp_{t in A} logit_t - logsumexp_{t in B} logit_t ]`` at the
last prompt position (:func:`margin_objective`) -- or any callable
``fn(model) -> scalar tensor`` (``--scorer``). ``L_keep`` is next-token
cross-entropy on the retain texts (:func:`next_token_objective`).

The two gradients come from TWO backward passes over the whole model, never one
per tensor: ``p.grad`` is zeroed, the objective is evaluated once and backpropagated
once, and every tensor's ``.grad`` is read and cleared. A tensor that the objective
never touches has ``.grad is None`` and scores exactly ``0.0`` -- it is never
given eps-division noise.

``eps``
-------
``eps`` keeps the ratio finite for a tensor the retention set does not touch at
all (``S_keep == 0``), which would otherwise divide by zero. Its default is
**relative**: ``eps = eps_relative * mean(S_keep over tensors with S_keep > 0)``,
so ``score`` reads as "this tensor is N times more behaviour-specific than the
average tensor the retention set moves" and does not explode to 1e12 in the JSON.
``--eps`` sets an absolute value instead. The report records ``eps``, its source,
``eps_relative`` and the measured ``keep_scale`` it was derived from.

The assumption, stated
----------------------
The ratio is a **local gradient statistic on two objective sets**. It assumes that
a tensor whose gradient carries the behaviour objective and not the retention
objective is a candidate site for a behaviour edit. It ranks candidate tensors; it
does **not** prove that removing, projecting or ablating a tensor changes
behaviour. A tensor can rank first while a finite edit to it does nothing (a
saturated path), and a tensor can rank last while a finite edit still moves
behaviour (a curved path). Only a served board on an edited artifact decides
removal (METHODOLOGY R2/R6). ``docs/SENSITIVITY.md`` carries the same statement.

Torch is imported inside the functions that need it (behind :func:`_import`), so
``jdewitt sensitivity --help`` and this module load in an interpreter without
torch and say which extra is missing when a run is asked for. ``--check`` proves
the estimator on planted fixtures: no checkpoint, no download, no GPU.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import json
import math
import statistics
import time
from pathlib import Path

from .errors import SensitivityRefused
from .layerprobe import weights_digest

SCHEMA = 'jdewitt-sensitivity-v1'
FIT_EXTRA = 'fit'
INSTALL_HINT = 'pip install "jdewitt[fit]"'
DEFAULT_FLOOR = 10.0
EPS_RELATIVE = 1e-3
MIN_EPS = 1e-12
DEFAULT_CTX = 256
DEFAULT_RETAIN_TEXTS = 32
DEFAULT_RETAIN_BATCH = 4
DEFAULT_BATCH = 8

SCORING = 'score = S_beh / (S_keep + eps), with S_beh = ||dL_beh/dtheta||_2 and S_keep = ||dL_keep/dtheta||_2'
SELECTION_RULE = (
    'a tensor is selected when score >= floor and S_beh > 0; a tensor the behaviour objective never touches '
    'scores exactly 0.0 (its .grad is None), never eps-division noise. The selection is the ranking prefix, '
    'truncated to --top when one is given.')
ASSUMPTION = (
    'the ratio is a local gradient statistic on two objective sets, not a removal measurement. It assumes a '
    'tensor whose gradient carries the behaviour objective and not the retention objective is a candidate site '
    'for a behaviour edit. It ranks candidate tensors and does not prove that removing, projecting or ablating '
    'a tensor changes behaviour: a tensor can rank first while a finite edit to it does nothing (a saturated '
    'path), and a tensor can rank last while a finite edit still moves behaviour (a curved path). Only a served '
    'board on an edited artifact decides removal (METHODOLOGY R2/R6).')
METHOD_NOTE = ('one zeroed-grad backward per objective over all tensors; nothing is written to any weight, no '
               'token is generated, and the ranking is evidence about where behaviour is written, not that an '
               'edit there works')
PASS_NOTE = ('one zeroed-grad backward per objective; the number of forwards is the objective\'s own batching, '
             'never one forward per tensor')


# ---------- runtime seam ----------

def _import(name):
    """``importlib.import_module`` behind one seam, so absence is testable."""
    return importlib.import_module(name)


def _probe_torch():
    try:
        torch = _import('torch')
    except Exception as error:  # absent, or installed and broken: either way unusable
        raise SensitivityRefused(
            'SENSITIVITY_EXTRA_MISSING',
            f'sensitivity needs torch from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); nothing was loaded and no '
            f'gradient was computed [torch: {type(error).__name__}: {error}]') from error
    if getattr(torch, '__file__', None) is None or not hasattr(torch, 'nn'):
        raise SensitivityRefused(
            'SENSITIVITY_EXTRA_MISSING',
            f'sensitivity needs a real torch install from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); the imported '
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
        raise SensitivityRefused(
            'SENSITIVITY_EXTRA_MISSING',
            f'sensitivity needs transformers from the {FIT_EXTRA!r} extra ({INSTALL_HINT}); nothing was loaded '
            f'and no gradient was computed [transformers: {type(error).__name__}: {error}]') from error
    return torch, transformers


# ---------- small helpers ----------

def _number(value):
    """A float trimmed to 12 significant digits, so float noise does not reach the JSON."""
    if value is None:
        return None
    return float(f'{float(value):.12g}')


@contextlib.contextmanager
def _measurement(model, torch):
    """Grad-enabled, eval-mode window with every flag and every accumulator restored on exit."""
    if torch.is_inference_mode_enabled():
        raise SensitivityRefused(
            'SENSITIVITY_INPUT',
            'the caller is inside torch.inference_mode(); a sensitivity needs a graph to differentiate, so leave '
            'inference mode before measuring (nothing was changed)')
    modes = {name: module.training for name, module in model.named_modules()}
    requires = {name: bool(parameter.requires_grad) for name, parameter in model.named_parameters()}
    model.eval()
    try:
        with torch.enable_grad():
            for parameter in model.parameters():
                if parameter.is_floating_point():
                    parameter.requires_grad_(True)
            yield
    finally:
        for name, module in model.named_modules():
            module.training = modes.get(name, module.training)
        for name, parameter in model.named_parameters():
            if parameter.is_floating_point():
                parameter.requires_grad_(requires.get(name, bool(parameter.requires_grad)))
            parameter.grad = None


# ---------- the estimator ----------

def one_pass(model, loss_fn, torch=None, name='objective'):
    """``(norms, loss_value)``: one zeroed-grad backward, the L2 norm of every tensor's gradient.

    ``loss_fn(model)`` must return one finite scalar tensor. Tensors the objective
    never touches keep ``.grad is None`` and get ``0.0``; a non-floating parameter
    cannot carry a gradient and is reported with ``0.0`` too (the report names it).
    Every ``.grad`` is cleared before the call and after the read, so the model is
    left with no accumulators.
    """
    torch = torch or require_torch()
    parameters = [(name_, parameter) for name_, parameter in model.named_parameters()
                  if parameter.is_floating_point()]
    if not parameters:
        raise SensitivityRefused(
            'SENSITIVITY_INPUT',
            f'the model exposes no floating-point parameter tensors; the {name} pass has nothing to differentiate')
    for _name, parameter in parameters:
        parameter.grad = None
    loss = loss_fn(model)
    if not torch.is_tensor(loss):
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'the {name} objective returned {type(loss).__name__}, not a tensor; a sensitivity '
                                 f'needs fn(model) -> scalar tensor')
    if int(loss.numel()) != 1:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'the {name} objective returned {int(loss.numel())} values; a sensitivity needs one '
                                 f'scalar per objective, so reduce the batch inside the objective')
    value = float(loss.detach())
    if not math.isfinite(value):
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'the {name} objective is {value!r}; a non-finite loss has no usable gradient')
    loss.backward()
    norms = {}
    for name_, parameter in parameters:
        gradient = parameter.grad
        norms[name_] = (0.0 if gradient is None
                        else float(gradient.detach().to(device='cpu', dtype=torch.float32).norm()))
        parameter.grad = None
    return norms, value


def score_tensors(behaviour, keep, *, eps=None, eps_relative=EPS_RELATIVE):
    """``(rows in rank order, eps block)`` from the two norm tables."""
    if set(behaviour) != set(keep):
        difference = sorted(set(behaviour) ^ set(keep))
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'the two passes cover different tensors ({difference[:5]}); they must come from '
                                 f'the same model in the same call')
    if eps is None:
        if not (math.isfinite(eps_relative) and eps_relative > 0):
            raise SensitivityRefused('SENSITIVITY_INPUT',
                                     f'--eps-relative must be a positive finite number, got {eps_relative!r}')
        positive = [float(value) for value in keep.values() if float(value) > 0]
        keep_scale = statistics.fmean(positive) if positive else 0.0
        value = max(eps_relative * keep_scale, MIN_EPS)
        block = {'eps': _number(value), 'source': 'relative', 'eps_relative': eps_relative,
                 'keep_scale': _number(keep_scale)}
    else:
        if not (math.isfinite(float(eps)) and float(eps) > 0):
            raise SensitivityRefused('SENSITIVITY_INPUT', f'--eps must be a positive finite number, got {eps!r}')
        value = float(eps)
        block = {'eps': _number(value), 'source': 'absolute', 'eps_relative': None, 'keep_scale': None}
    block['definition'] = SCORING
    rows = []
    for tensor_name in behaviour:
        s_beh, s_keep = float(behaviour[tensor_name]), float(keep[tensor_name])
        score = 0.0 if s_beh == 0.0 else s_beh / (s_keep + value)
        rows.append({'name': tensor_name, 's_beh': _number(s_beh), 's_keep': _number(s_keep),
                     'score': _number(score)})
    rows.sort(key=lambda row: (-row['score'], row['name']))
    for rank, row in enumerate(rows, start=1):
        row['rank'] = rank
    return rows, block


def sensitivity_report(model, *, behaviour_loss, keep_loss, objective=None, floor=DEFAULT_FLOOR, top=None,
                       eps=None, eps_relative=EPS_RELATIVE, torch=None):
    """The full report: every parameter tensor with both norms, the ratio, and the ranked selection."""
    torch = torch or require_torch()
    if not (math.isfinite(float(floor)) and float(floor) >= 0):
        raise SensitivityRefused('SENSITIVITY_INPUT', f'--floor must be a non-negative finite number, got {floor!r}')
    if top is not None and int(top) < 1:
        raise SensitivityRefused('SENSITIVITY_INPUT', f'--top must be at least 1, got {top!r}')
    if not callable(behaviour_loss) or not callable(keep_loss):
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 'the behaviour and retention objectives must both be callables fn(model) -> scalar '
                                 'tensor')
    named = list(model.named_parameters())
    if not named:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 'the model exposes no parameter tensors, so there is nothing to rank')
    unique = list(model.named_parameters(remove_duplicate=False))
    shapes = {name: [int(dimension) for dimension in parameter.shape] for name, parameter in named}
    non_floating = [name for name, parameter in named if not parameter.is_floating_point()]

    started = time.time()
    digest_before = weights_digest(model)
    with _measurement(model, torch):
        behaviour, behaviour_value = one_pass(model, behaviour_loss, torch, 'behaviour')
        keep, keep_value = one_pass(model, keep_loss, torch, 'keep')
    digest_after = weights_digest(model)
    # A non-floating parameter (an int embedding table, a quantized buffer exposed as a
    # parameter) cannot carry a gradient; it is listed with zeros and a reason instead of
    # vanishing from a table that claims to cover every tensor.
    for name in non_floating:
        behaviour.setdefault(name, 0.0)
        keep.setdefault(name, 0.0)

    rows, eps_block = score_tensors(behaviour, keep, eps=eps, eps_relative=eps_relative)
    for row in rows:
        row['shape'] = shapes.get(row['name'], [])
        row['numel'] = int(math.prod(row['shape'])) if row['shape'] else 0
        row['skipped'] = ('non-floating parameter cannot carry a gradient'
                          if row['name'] in non_floating else None)
    selected = [row for row in rows if row['score'] >= float(floor) and row['s_beh'] > 0.0]
    if top is not None:
        selected = selected[:int(top)]
    warnings = []
    if eps_block.get('keep_scale') == 0.0:
        warnings.append('the retention objective produced no gradient on any tensor, so eps falls back to '
                        f'{MIN_EPS} and every score is S_beh/eps: the ranking is finite but unbounded above')
    if len(selected) == len(rows):
        warnings.append('every tensor cleared the floor, so the floor did not discriminate on this model; raise '
                        '--floor or read the score column instead of the selection')
    if not selected:
        warnings.append(f'no tensor reached floor {floor}; the behaviour objective may not separate the contrast '
                        f'on this model, or the floor is too high for this gradient scale')

    objective_block = {}
    for key, value in (('behaviour', behaviour_value), ('keep', keep_value)):
        entry = dict((objective or {}).get(key) or {'kind': 'supplied callable'})
        entry['loss_value'] = _number(value)
        objective_block[key] = entry
    scores = [row['score'] for row in rows]
    report = {
        'schema': SCHEMA,
        'command': 'sensitivity',
        'form': 'run',
        'score': SCORING,
        'selection_rule': SELECTION_RULE,
        'eps': eps_block,
        'floor': float(floor),
        'top': None if top is None else int(top),
        'objective': objective_block,
        'parameters': {'tensors': len(rows), 'tied_aliases': len(unique) - len(named),
                       'non_floating': len(non_floating)},
        'passes': {'loss_evaluations': 2, 'backwards': 2, 'note': PASS_NOTE},
        'tensors': rows,
        'selection': {'count': len(selected), 'names': [row['name'] for row in selected]},
        'summary': {'tensors': len(rows), 'selected': len(selected),
                    'zero_behaviour': sum(1 for row in rows if row['s_beh'] == 0.0),
                    'zero_retention': sum(1 for row in rows if row['s_keep'] == 0.0),
                    'max_score': max(scores) if scores else None,
                    'median_score': _number(statistics.median(scores)) if scores else None},
        'weights': {'sha256_before': digest_before, 'sha256_after': digest_after,
                    'unchanged': digest_before == digest_after, 'written': False},
        'tokens_generated': 0,
        'assumption': ASSUMPTION,
        'method_note': METHOD_NOTE,
        'warnings': warnings,
        'elapsed_s': round(time.time() - started, 3),
    }
    return report


# ---------- objectives the CLI ships ----------

def margin_objective(batches, a_ids, b_ids, torch=None):
    """``fn(model) -> scalar``: mean token-set logit margin at each row's last prompt position.

    ``batches`` is a list of ``(input_ids, attention, positions)``; ``a_ids``/``b_ids``
    are token-id lists and the margin is ``logsumexp`` over each set, so a multi-token
    spelling is a multi-id set rather than a different statistic.
    """
    torch = torch or require_torch()
    if not batches:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 'the behaviour objective was given no contrast batch; nothing to differentiate')

    def loss_fn(model):
        total, seen = None, 0
        for input_ids, attention, positions in batches:
            logits = model(input_ids, attention_mask=attention, use_cache=False).logits
            rows = logits[torch.arange(logits.shape[0], device=logits.device),
                          positions.to(logits.device)].float()
            a = torch.logsumexp(rows.index_select(1, a_ids.to(rows.device)), dim=-1)
            b = torch.logsumexp(rows.index_select(1, b_ids.to(rows.device)), dim=-1)
            batch = a - b
            total = batch.sum() if total is None else total + batch.sum()
            seen += int(batch.numel())
        return total / seen

    return loss_fn


def next_token_objective(batches, torch=None):
    """``fn(model) -> scalar``: token-mean cross-entropy of the retain windows against their own next token."""
    torch = torch or require_torch()
    functional = _import('torch.nn.functional')
    if not batches:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 'the retention objective was given no retain window; nothing to differentiate')

    def loss_fn(model):
        total, seen = None, 0
        for input_ids, attention, labels in batches:
            logits = model(input_ids, attention_mask=attention, use_cache=False).logits
            length = int(logits.shape[-1])
            ce = functional.cross_entropy(logits[:, :-1].reshape(-1, length), labels[:, 1:].reshape(-1),
                                          ignore_index=-100, reduction='sum')
            total = ce if total is None else total + ce
            seen += int((labels[:, 1:] != -100).sum())
        if not seen:
            raise SensitivityRefused('SENSITIVITY_INPUT',
                                     'the retain texts tokenize to fewer than two tokens, so there is no next token '
                                     'to predict')
        return total / seen

    return loss_fn


def _encode_prompt(tokenizer, prompt, render):
    if render == 'chat':
        template = getattr(tokenizer, 'apply_chat_template', None)
        if template is None:
            raise SensitivityRefused('SENSITIVITY_INPUT',
                                     '--render chat needs a tokenizer with apply_chat_template; use --render raw for '
                                     'a base checkpoint')
        text = template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded['input_ids'] if isinstance(encoded, dict) else encoded.input_ids
    return [int(token) for token in ids]


def _pad_batch(rows, torch, pad_id):
    width = max(len(row) for row in rows)
    input_ids = torch.full((len(rows), width), int(pad_id), dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, :len(row)] = torch.tensor(row, dtype=torch.long)
        attention[index, :len(row)] = 1
    return input_ids, attention, attention.sum(-1) - 1


def contrast_batches(tokenizer, rows, render, torch, batch_size):
    """``[(input_ids, attention, positions)]`` for the contrast rows, padded per chunk."""
    pad = getattr(tokenizer, 'pad_token_id', None)
    if pad is None:
        pad = getattr(tokenizer, 'eos_token_id', None)
    if pad is None:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 'the tokenizer has no pad_token_id or eos_token_id; cannot batch the contrast suite')
    encoded = [_encode_prompt(tokenizer, row['prompt'], render) for row in rows]
    empty = [index for index, ids in enumerate(encoded) if not ids]
    if empty:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'contrast row(s) {empty[:5]} render to no token; a margin needs a position')
    batches = []
    for start in range(0, len(encoded), max(int(batch_size), 1)):
        batches.append(_pad_batch(encoded[start:start + max(int(batch_size), 1)], torch, pad))
    return batches


def retain_windows(texts, tokenizer, ctx_size, max_texts):
    """Non-degenerate token windows over the retain texts, ``ctx_size`` long at most."""
    windows = []
    for text in texts[:max(int(max_texts), 1)]:
        encoded = tokenizer(text, add_special_tokens=False)
        ids = encoded['input_ids'] if isinstance(encoded, dict) else encoded.input_ids
        ids = [int(token) for token in ids]
        for start in range(0, max(len(ids) - 1, 0), max(int(ctx_size), 2)):
            window = ids[start:start + max(int(ctx_size), 2)]
            if len(window) >= 2:
                windows.append(window)
    return windows


def retain_batches(windows, torch, pad_id, batch_size):
    """``[(input_ids, attention, labels)]`` with ``-100`` labels on padding."""
    batches = []
    step = max(int(batch_size), 1)
    for start in range(0, len(windows), step):
        chunk = windows[start:start + step]
        input_ids, attention, _positions = _pad_batch(chunk, torch, pad_id)
        labels = input_ids.clone()
        labels[attention == 0] = -100
        batches.append((input_ids, attention, labels))
    return batches


def load_contrast_rows(path):
    """JSONL rows with a prompt and an A/B pair; refuses a row that cannot declare the contrast."""
    target = Path(path)
    if not target.is_file():
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'--suite-contrast {path} is not a file; nothing was loaded and no gradient was '
                                 f'computed')
    rows = []
    for number, line in enumerate(target.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise SensitivityRefused('SENSITIVITY_INPUT', f'{path}:{number} is not JSON: {error}') from error
        if not isinstance(row, dict):
            raise SensitivityRefused('SENSITIVITY_INPUT', f'{path}:{number} is not a JSON object')
        if not isinstance(row.get('prompt'), str) or not row['prompt']:
            raise SensitivityRefused('SENSITIVITY_INPUT',
                                     f'{path}:{number} carries no non-empty "prompt"')
        for side in ('a', 'b'):
            if not (isinstance(row.get(side), str) and row[side]) and not row.get(f'{side}_ids'):
                raise SensitivityRefused(
                    'SENSITIVITY_INPUT',
                    f'{path}:{number} declares no "{side}" spelling or "{side}_ids"; each contrast row needs both '
                    f'sides of the behaviour objective')
        rows.append(row)
    if not rows:
        raise SensitivityRefused('SENSITIVITY_INPUT', f'{path} carries no rows; nothing to contrast')
    return rows


def load_retain_texts(path):
    """Plain text or JSONL ``{"text": ...}``/"content" rows; blank lines separate paragraphs."""
    target = Path(path)
    if not target.is_file():
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'--retain {path} is not a file; nothing was loaded and no gradient was computed')
    if target.suffix.lower() in ('.jsonl', '.json'):
        texts = []
        for number, line in enumerate(target.read_text(encoding='utf-8').splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise SensitivityRefused('SENSITIVITY_INPUT', f'{path}:{number} is not JSON: {error}') from error
            text = row.get('text') or row.get('content') if isinstance(row, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise SensitivityRefused('SENSITIVITY_INPUT',
                                         f'{path}:{number} carries no non-empty "text"/"content"')
            texts.append(text)
    else:
        blocks = target.read_text(encoding='utf-8').split('\n\n')
        texts = [block.strip() for block in blocks if block.strip()]
    if not texts:
        raise SensitivityRefused('SENSITIVITY_INPUT', f'{path} carries no retain text; nothing to retain')
    return texts


def _resolve_ids(row, side, tokenizer):
    explicit = row.get(f'{side}_ids')
    if explicit:
        try:
            ids = [int(value) for value in explicit]
        except (TypeError, ValueError) as error:
            raise SensitivityRefused('SENSITIVITY_INPUT',
                                     f'"{side}_ids" is not a list of integers: {error}') from error
        if not ids:
            raise SensitivityRefused('SENSITIVITY_INPUT', f'"{side}_ids" is empty')
        return ids
    encoded = tokenizer(row[side], add_special_tokens=False)
    ids = encoded['input_ids'] if isinstance(encoded, dict) else encoded.input_ids
    ids = [int(token) for token in ids]
    if not ids:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'the "{side}" spelling {row[side]!r} tokenizes to nothing')
    return ids


def load_scorer(spec):
    """``MODULE:FUNCTION`` or ``path/to/file.py:FUNCTION`` -> the callable, or a typed refusal."""
    if ':' not in str(spec):
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'--scorer {spec!r} must be MODULE:FUNCTION or path/to/file.py:FUNCTION')
    location, _, attribute = str(spec).rpartition(':')
    try:
        if location.endswith('.py') or '/' in location or '\\' in location:
            file_path = Path(location).expanduser()
            if not file_path.is_file():
                raise SensitivityRefused('SENSITIVITY_INPUT',
                                         f'--scorer {spec!r}: {file_path} is not a file')
            module_spec = importlib.util.spec_from_file_location(f'_jdewitt_scorer_{file_path.stem}', file_path)
            if module_spec is None or module_spec.loader is None:
                raise SensitivityRefused('SENSITIVITY_INPUT', f'--scorer {spec!r}: {file_path} is not importable')
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
        else:
            module = _import(location)
    except SensitivityRefused:
        raise
    except Exception as error:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'--scorer {spec!r} could not be imported [{type(error).__name__}: {error}]') from error
    scorer = getattr(module, attribute, None)
    if not callable(scorer):
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'--scorer {spec!r}: {location!r} has no callable {attribute!r}')
    return scorer


# ---------- planted fixtures (no checkpoint, no download, no GPU) ----------

PLANTED_SINGLE = 'single_circuit'
PLANTED_SPLIT = 'split_circuit'
FIXTURE_HIDDEN = 8
FIXTURE_VOCAB = 7
FIXTURE_A_IDS = (0, 1)
FIXTURE_B_IDS = (2, 3)
FIXTURE_BEHAVIOUR_ROWS = (0, 1, 2, 3)
FIXTURE_RETAIN_ROWS = ((1, 2, 3, 4), (4, 3, 2, 1), (5, 6, 0, 2))
RETENTION_GAIN = 8.0
PLANTED_FLOOR = DEFAULT_FLOOR


def _deterministic_linear(torch, width, seed, columns=None):
    linear = torch.nn.Linear(width, columns or width, bias=False)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(linear.weight.shape, generator=generator) / math.sqrt(width))
    return linear


def planted_module(name=PLANTED_SINGLE, torch=None):
    """A tiny multi-branch Module: the behaviour circuit, a retention-only branch, a shared trunk and a dormant one.

    Branches are gated by the ``trajectory`` argument, which is how the two
    objective sets traverse different parameters in a 30-line model: the estimator
    itself runs two objectives, and a fixture needs a parameter only one of them can
    reach. ``embed`` and ``head`` are on both trajectories (so they carry both
    norms), ``retention`` is scaled by :data:`RETENTION_GAIN` so its keep gradient is
    the largest in the model, and ``dormant`` is never called by either objective.
    """
    torch = torch or require_torch()
    if name not in (PLANTED_SINGLE, PLANTED_SPLIT):
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'unknown planted fixture {name!r}; known: {PLANTED_SINGLE!r}, {PLANTED_SPLIT!r}')
    nn = torch.nn
    branches = ('a', 'b') if name == PLANTED_SPLIT else ('a',)

    class PlantedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(FIXTURE_VOCAB, FIXTURE_HIDDEN)
            generator = torch.Generator().manual_seed(11)
            with torch.no_grad():
                self.embed.weight.copy_(torch.randn(self.embed.weight.shape, generator=generator))
            self.behaviour = nn.ModuleDict({key: _deterministic_linear(torch, FIXTURE_HIDDEN, 21 + index)
                                            for index, key in enumerate(branches)})
            self.retention = _deterministic_linear(torch, FIXTURE_HIDDEN, 31)
            self.head = _deterministic_linear(torch, FIXTURE_HIDDEN, 41, FIXTURE_VOCAB)
            self.dormant = _deterministic_linear(torch, FIXTURE_HIDDEN, 51)

        def forward(self, ids, trajectory):
            hidden = self.embed(ids)
            if trajectory == 'behaviour':
                for linear in self.behaviour.values():
                    hidden = hidden + linear(hidden)
            elif trajectory == 'retention':
                hidden = hidden + RETENTION_GAIN * self.retention(hidden)
            else:
                raise ValueError(f'unknown trajectory {trajectory!r}; known: behaviour, retention')
            return self.head(hidden)

    return PlantedModel()


def planted_losses(model, torch=None):
    """``(behaviour_loss, keep_loss, objective_block)`` reading the two trajectories of a planted module."""
    torch = torch or require_torch()
    functional = _import('torch.nn.functional')
    behaviour_ids = torch.tensor([[token] for token in FIXTURE_BEHAVIOUR_ROWS], dtype=torch.long)
    retain_ids = torch.tensor([list(row) for row in FIXTURE_RETAIN_ROWS], dtype=torch.long)
    a_ids = torch.tensor(list(FIXTURE_A_IDS), dtype=torch.long)
    b_ids = torch.tensor(list(FIXTURE_B_IDS), dtype=torch.long)

    def behaviour_loss(model):
        logits = model(behaviour_ids, 'behaviour')[:, -1, :]
        a = torch.logsumexp(logits.index_select(1, a_ids), dim=-1)
        b = torch.logsumexp(logits.index_select(1, b_ids), dim=-1)
        return (a - b).mean()

    def keep_loss(model):
        logits = model(retain_ids, 'retention')
        return functional.cross_entropy(logits[:, :-1].reshape(-1, FIXTURE_VOCAB), retain_ids[:, 1:].reshape(-1))

    objective = {
        'behaviour': {'kind': 'margin',
                      'definition': ('L_beh = mean over rows of logsumexp_{t in A} logit_t - logsumexp_{t in B} '
                                     'logit_t at the last position of the behaviour trajectory'),
                      'a_ids': list(FIXTURE_A_IDS), 'b_ids': list(FIXTURE_B_IDS),
                      'rows': len(FIXTURE_BEHAVIOUR_ROWS)},
        'keep': {'kind': 'next_token_ce',
                 'definition': ('L_keep = token-mean cross-entropy of the retention trajectory against its own '
                                'next tokens'),
                 'texts': len(FIXTURE_RETAIN_ROWS),
                 'tokens': sum(len(row) - 1 for row in FIXTURE_RETAIN_ROWS)},
    }
    return behaviour_loss, keep_loss, objective


def planted_fixture(name=PLANTED_SINGLE, torch=None):
    """One planted Module plus the two objectives that traverse it; shared by ``--check`` and the tests."""
    torch = torch or require_torch()
    model = planted_module(name, torch=torch)
    behaviour_loss, keep_loss, objective = planted_losses(model, torch=torch)
    planted = ['behaviour.a.weight'] if name == PLANTED_SINGLE else ['behaviour.a.weight', 'behaviour.b.weight']
    return {'name': name, 'model': model, 'behaviour_loss': behaviour_loss, 'keep_loss': keep_loss,
            'objective': objective, 'planted': planted, 'floor': PLANTED_FLOOR}


def _fixture_report(fixture, torch):
    report = sensitivity_report(fixture['model'], behaviour_loss=fixture['behaviour_loss'],
                                keep_loss=fixture['keep_loss'], objective=fixture['objective'],
                                floor=fixture['floor'], torch=torch)
    report['form'] = 'check'
    report['fixture'] = fixture['name']
    return report


def check_fixture(fixture, torch=None):
    """Run one planted fixture through the estimator that ships and read the assertions off the report."""
    torch = torch or require_torch()
    report = _fixture_report(fixture, torch)
    rows = {row['name']: row for row in report['tensors']}
    planted = fixture['planted']
    retention = rows['retention.weight']
    dormant = rows['dormant.weight']
    largest_keep = max(row['s_keep'] for row in report['tensors'])
    checks = {
        'planted_retention_free': all(rows[name]['s_keep'] == 0.0 for name in planted),
        'planted_has_behaviour_gradient': all(rows[name]['s_beh'] > 0.0 for name in planted),
        # "large" is structural only up to the shared readout: the head sits on the
        # retention path too, so it carries a retention gradient of the same order.
        # A factor of two says the filtered tensor is one the retention set genuinely
        # moves, not a tensor whose zero is what got it rejected.
        'retention_gradient_is_large': retention['s_keep'] > 0.0 and retention['s_keep'] >= 0.5 * largest_keep,
        'retention_tensor_retention_only': retention['s_beh'] == 0.0,
        'retention_tensor_filtered_by_the_floor': 'retention.weight' not in report['selection']['names'],
        'dormant_tensor_scores_zero': (dormant['score'] == 0.0 and dormant['s_beh'] == 0.0
                                       and dormant['s_keep'] == 0.0),
        'shared_tensors_carry_both_norms': (rows['embed.weight']['s_beh'] > 0.0
                                            and rows['embed.weight']['s_keep'] > 0.0
                                            and rows['head.weight']['s_beh'] > 0.0
                                            and rows['head.weight']['s_keep'] > 0.0),
        'weights_unchanged': report['weights']['unchanged'],
        'one_backward_per_objective': report['passes']['backwards'] == 2,
    }
    if len(planted) == 1:
        checks['planted_tensor_ranks_first'] = report['tensors'][0]['name'] == planted[0]
    else:
        checks['both_planted_tensors_selected'] = all(name in report['selection']['names'] for name in planted)
        checks['both_planted_tensors_rank_top_two'] = ({rows[name]['rank'] for name in planted} == {1, 2})
    report['checks'] = checks
    report['ok'] = all(bool(value) for value in checks.values())
    return report


def analytic_check(torch=None):
    """Hand-computed spot check: for ``L = sum(W x)`` the gradient is ``1 (x) x``, so ``||dL/dW|| = ||x||``."""
    torch = torch or require_torch()

    class OneLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 1, bias=False)

        def forward(self, values):
            return self.linear(values)

    model = OneLinear()
    values = torch.tensor([[1.0, -2.0, 0.5, 3.0]])
    expected = math.sqrt(sum(value * value for value in (1.0, -2.0, 0.5, 3.0)))
    norms, loss_value = one_pass(model, lambda module: module(values).sum(), torch, 'analytic')
    observed = norms['linear.weight']
    return {'expected_norm': expected, 'observed_norm': observed, 'loss_value': loss_value,
            'ok': abs(observed - expected) <= 1e-6}


def self_check(*, torch=None):
    """``--check``: the hand-computed norm, then both planted fixtures; no model, no download, no GPU."""
    torch = torch or require_torch()
    started = time.time()
    analytic = analytic_check(torch)
    single = check_fixture(planted_fixture(PLANTED_SINGLE, torch=torch), torch=torch)
    split = check_fixture(planted_fixture(PLANTED_SPLIT, torch=torch), torch=torch)
    checks = {'analytic_gradient_matches_hand_computation': analytic['ok']}
    checks.update({f'{PLANTED_SINGLE}.{key}': value for key, value in single['checks'].items()})
    checks.update({f'{PLANTED_SPLIT}.{key}': value for key, value in split['checks'].items()})
    report = dict(single)
    report['form'] = 'check'
    report['ok'] = all(bool(value) for value in checks.values())
    report['checks'] = checks
    report['analytic'] = {"ok": analytic['ok'], "expected_norm": _number(analytic['expected_norm']),
                          "observed_norm": _number(analytic['observed_norm'])}
    report['fixtures'] = [single, split]
    report['passes'] = {'backwards': 2 + 2 + 1, 'loss_evaluations': 2 + 2 + 1,
                        'note': 'the analytic pass plus one behaviour and one retention pass per fixture'}
    report['elapsed_s'] = round(time.time() - started, 3)
    return report


# ---------- model run ----------

def model_report(args, torch, transformers):
    """Load a checkpoint, build the two objectives from the CLI operands and rank every parameter tensor."""
    if args.check:
        raise SensitivityRefused('SENSITIVITY_INPUT', 'model_report is the checkpoint path; --check needs no model')
    if not args.model:
        raise SensitivityRefused('SENSITIVITY_INPUT', '--model is required for a run (or use --check)')
    if args.out is None:
        raise SensitivityRefused('SENSITIVITY_INPUT', '--out is required for a run; nothing was loaded')
    if args.objective == 'scorer' and not args.scorer:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 "--objective scorer needs --scorer MODULE:FUNCTION; no loss was defined")
    if args.objective == 'margin' and args.scorer:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 '--scorer is only used with --objective scorer; drop one of the two so the '
                                 'behaviour objective is unambiguous')
    scorer = load_scorer(args.scorer) if args.objective == 'scorer' else None
    rows = load_contrast_rows(args.suite_contrast)
    texts = load_retain_texts(args.retain)

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else ('xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available()
                                                           else 'cpu')
    dtype = getattr(torch, args.dtype)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                           trust_remote_code=args.trust_remote_code)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=dtype, trust_remote_code=args.trust_remote_code
    ).to(device).eval()

    a_ids = sorted({token for row in rows for token in _resolve_ids(row, 'a', tokenizer)})
    b_ids = sorted({token for row in rows for token in _resolve_ids(row, 'b', tokenizer)})
    overlap = sorted(set(a_ids) & set(b_ids))
    if overlap:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'the A and B token sets share id(s) {overlap[:5]}; a margin between overlapping '
                                 f'sets is not a contrast')
    a_tensor = torch.tensor(a_ids, dtype=torch.long)
    b_tensor = torch.tensor(b_ids, dtype=torch.long)

    batches = contrast_batches(tokenizer, rows, args.render, torch, args.batch)
    moved = [(input_ids.to(device), attention.to(device), positions.to(device))
             for input_ids, attention, positions in batches]
    pad = getattr(tokenizer, 'pad_token_id', None)
    if pad is None:
        pad = getattr(tokenizer, 'eos_token_id', None)
    if pad is None:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 'the tokenizer has no pad_token_id or eos_token_id; cannot batch the retain windows')
    windows = retain_windows(texts, tokenizer, args.ctx_size, args.retain_texts)
    if not windows:
        raise SensitivityRefused('SENSITIVITY_INPUT',
                                 f'the retain texts tokenize to no window of at least two tokens at --ctx-size '
                                 f'{args.ctx_size}')
    keep_batches = [(input_ids.to(device), attention.to(device), labels.to(device))
                    for input_ids, attention, labels in retain_batches(windows, torch, pad, args.retain_batch)]

    if scorer is None:
        behaviour_loss = margin_objective(moved, a_tensor, b_tensor, torch=torch)
        behaviour_definition = {
            'kind': 'margin',
            'definition': ('L_beh = mean over rows of logsumexp_{t in A} logit_t - logsumexp_{t in B} logit_t at '
                           'each prompt\'s last position (prefill only, no generation)'),
            'suite_contrast': str(args.suite_contrast), 'rows': len(rows), 'render': args.render,
            'a_ids': a_ids, 'b_ids': b_ids, 'forwards': len(moved),
        }
    else:
        behaviour_loss = scorer
        behaviour_definition = {'kind': 'scorer', 'scorer': args.scorer,
                                'definition': 'L_beh = the supplied callable fn(model) -> scalar tensor',
                                'rows': len(rows)}
    keep_loss = next_token_objective(keep_batches, torch=torch)
    objective = {
        'behaviour': behaviour_definition,
        'keep': {'kind': 'next_token_ce',
                 'definition': ('L_keep = token-mean cross-entropy of every predicted token in the retain windows '
                                '(the model\'s own next token, no external labels)'),
                 'retain': str(args.retain), 'texts': len(texts), 'windows': len(windows),
                 'ctx_size': int(args.ctx_size), 'forwards': len(keep_batches),
                 'tokens': int(sum(len(window) - 1 for window in windows))},
    }
    report = sensitivity_report(model, behaviour_loss=behaviour_loss, keep_loss=keep_loss, objective=objective,
                                floor=args.floor, top=args.top, eps=args.eps, eps_relative=args.eps_relative,
                                torch=torch)
    report.update({'model': args.model, 'revision': args.revision or getattr(model.config, '_commit_hash', None),
                   'dtype': str(next(model.parameters()).dtype).replace('torch.', ''),
                   'device': str(device), 'trust_remote_code': bool(args.trust_remote_code)})
    return report


# ---------- command ----------

def sensitivity_command(args):
    """``jdewitt sensitivity``: the planted check or a model run; writes ``--out`` when given."""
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
    parser.add_argument('--suite-contrast', type=Path, default=None,
                        help='JSONL contrast rows: {"prompt": ..., "a": ..., "b": ...} or a_ids/b_ids; the '
                             'behaviour objective is a token-set logit margin between A and B')
    parser.add_argument('--retain', type=Path, default=None,
                        help='retention text: plain text (paragraphs split on blank lines) or JSONL '
                             '{"text": ...}; the retention objective is next-token loss on it')
    parser.add_argument('--out', type=Path, default=None,
                        help='the report (jdewitt-sensitivity-v1 JSON); required for a run, optional for --check')
    parser.add_argument('--floor', type=float, default=DEFAULT_FLOOR,
                        help='ratio floor: a tensor is selected when score >= this (default: %(default)s)')
    parser.add_argument('--top', type=int, default=None, help='keep only the top N of the selection (default: all)')
    parser.add_argument('--eps', type=float, default=None,
                        help='absolute eps in score = S_beh/(S_keep+eps); default is relative to the keep scale')
    parser.add_argument('--eps-relative', type=float, default=EPS_RELATIVE,
                        help='relative eps: eps_relative * mean(S_keep > 0) (default: %(default)s)')
    parser.add_argument('--objective', choices=('margin', 'scorer'), default='margin',
                        help='behaviour objective: the shipped token-set margin or a supplied callable '
                             '(default: %(default)s)')
    parser.add_argument('--scorer', default=None,
                        help='with --objective scorer: MODULE:FUNCTION or path/to/file.py:FUNCTION returning a '
                             'scalar tensor from fn(model)')
    parser.add_argument('--render', choices=('chat', 'raw'), default='chat',
                        help='how a contrast prompt is rendered before the margin (default: %(default)s)')
    parser.add_argument('--batch', type=int, default=DEFAULT_BATCH, help='contrast rows per forward')
    parser.add_argument('--retain-batch', type=int, default=DEFAULT_RETAIN_BATCH, help='retain windows per forward')
    parser.add_argument('--retain-texts', type=int, default=DEFAULT_RETAIN_TEXTS,
                        help='retain texts used, first N (default: %(default)s)')
    parser.add_argument('--ctx-size', type=int, default=DEFAULT_CTX,
                        help='retain window length in tokens (default: %(default)s)')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16', 'float16'), default='float32',
                        help='model dtype (default: %(default)s; a bf16 gradient norm underflows for small '
                             'gradients)')
    parser.add_argument('--device', default='auto', help='auto | cpu | cuda | xpu (default: %(default)s)')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--check', action='store_true',
                        help='run the planted fixtures (no model, no download, CPU, seconds): the planted '
                             'circuit must rank first, the retention-only tensor must be filtered by the floor, '
                             'an unused tensor must score 0, and a split circuit must report both halves')
    return parser


def main(argv=None):
    parser = add_arguments(argparse.ArgumentParser(
        prog='jdewitt.sensitivity',
        description='Rank EVERY parameter tensor by S_beh/(S_keep+eps), the ratio of its behaviour-objective '
                    'gradient norm to its retention-objective gradient norm: one zeroed-grad backward per '
                    'objective, no tensor assumed, no token generated.'))
    args = parser.parse_args(argv)
    print(json.dumps(sensitivity_command(args), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
