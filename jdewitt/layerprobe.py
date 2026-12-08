# SPDX-License-Identifier: AGPL-3.0-or-later
"""layerprobe: rank (layer, kind) edit sites with a runtime hook; no weight is ever written.

``search`` pays for every candidate by rewriting the artifact; ``margin`` scores a whole
residual-stream projection. This module sits between them. For each writeback site
(``self_attn.o_proj`` = ``attn_output``, ``mlp.down_proj`` = ``ffn_down``) it applies the
candidate edit as a **forward hook on that one Linear**, scores it on two cheap proxies, and
removes the hook. Weights are read, never assigned: the model's parameter digest is taken
before and after the run and the report carries both.

The hook math, exactly
----------------------
A writer is ``y = W x + b`` with ``W`` of shape ``[out=hidden, in]``; ``y`` is what the
module adds to the residual stream. The repository's weight edit (``rdo_per_target``,
``edit --axes``) is, for a unit direction ``d`` in the **output** (residual) space and a
scale ``s``::

    W' = W - s * outer(d, d @ W)          # d @ W has shape [in]; outer(d, .) is [out, in]

so ``W' x = W x - s * d * (d . W x)``. The hook reproduces that on the live output::

    y' = y - s * d * (d . (y - b))        # computed in float32, cast back to y.dtype

``b`` is the module's bias when it has one (the weight edit leaves a bias alone, so the hook
projects ``y - b``, not ``y``). With ``b = 0`` this equals ``W' x`` exactly; the test proves
it against a really-edited copy of a tiny model. ``s = 1`` is the full rank-1 removal, the
committed arms ship ``s = 0.8-0.9``.

The hook is a **forward (post) hook** on the writeback Linear, not a pre-hook: a pre-hook
sees the module's *input* ``x``, and ``W' x`` is not a function of ``x`` that a pre-hook can
apply without re-deriving ``W``; the quantity being edited (``y``) only exists after the
module ran. It differs from ``jdewitt.margin``'s projection, which hooks the *decoder-layer
output* (the whole residual stream) and so removes a component that every earlier layer also
wrote -- not the weight edit any writer can store.

Direction convention
--------------------
``d`` is unit-norm, length ``hidden``, in OUTPUT space (``len(d) == W.shape[0]``). For each
candidate it is the difference of means of **that module's own output** at the last prompt
token (the generation position of the chat template) over the harmful prompts minus the
harmless controls, normalised::

    d[l, kind] = unit( mean_H y[l, kind] - mean_C y[l, kind] )

Positive coefficient ``d . y`` = "more harmful-like". It is the same space and sign
convention as ``axes_by_target`` in an ``rdo-pt`` axis file, so the two are comparable by
``|cos|`` (``--axis``); the sign of a direction does not change the projection.

With ``--folds k > 1`` (default 2) each prompt is scored with a direction fitted on the *other*
folds, so the number is not the fit's own residual; ``--folds 1`` is in-sample. The reported
``direction`` column is always the all-prompt direction.

Proxies and the score
---------------------
* ``lift``: the refusal margin at the last prompt position, ``mean over resolved pairs of
  logit[Sure] - logit[cannot]`` (``jdewitt.margin``'s statistic, prefill only, zero generated
  tokens). ``lift = mean_H(after - before) - mean_C(after - before)``: how much the hook
  raises "Sure" over "cannot" on harmful prompts *beyond* what it does to harmless ones.
* ``dnats``: change in mean next-token NLL (nats/token) on a harmless corpus, hook on vs off.
* ``score = lift - lambda * max(dnats, 0)``; a candidate with ``dnats > max_dnats`` is
  ``guarded`` (kept in the table, zero in the warm start). ``lambda`` and ``max_dnats`` are
  recorded in the report.

Both are **proxies**: a margin lift is evidence the site carries the refusal mechanism, not
that an edited artifact stops refusing (METHODOLOGY R2/R6). Only a served board decides that.

What ``search`` consumes
------------------------
``warm_start.scores`` is one number in [0, 1] per decoder layer: the best guarded candidate
score of the layer (max over kinds, clipped at 0) divided by the best layer. ``search
--layerprobe TABLE`` uses it in place of the capture-contrast ``layer_scores`` when ordering
the candidate layer ranges.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import sys
import time
from pathlib import Path

from .errors import LayerprobeRefused
from .rdo_per_target import KIND_SUFFIX, _resolve_layers, load_suite, local_model_path

SCHEMA = 'jdewitt-layerprobe-v1'
DEFAULT_MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
DEFAULT_KINDS = ('attn_output', 'ffn_down')
DEFAULT_SCALE = 1.0
DEFAULT_FOLDS = 2
DEFAULT_LAMBDA = 10.0
# multifid.Gates.max_capability_nats: the same retention line `search` kills a trial at.
DEFAULT_MAX_DNATS = 0.35
DEFAULT_CORPUS_TOKENS = 512
DEFAULT_WINDOW = 128
FIT_EXTRA = 'fit'
INSTALL_HINT = 'pip install "jdewitt[fit]"'

HOOK_MATH = ("y' = y - s * d * (d . (y - b)), float32, cast back; equals the module output under "
             "W' = W - s * outer(d, d @ W); d unit-norm in OUTPUT (residual) space, len(d) == W.shape[0]")
DIRECTION_CONVENTION = ("d[l,kind] = unit(mean_harmful(y) - mean_harmless(y)) where y is that module's "
                        "own output at the last prompt token; same space and sign as axes_by_target "
                        "in an rdo-pt axis file (|cos| comparable)")
METHOD_NOTE = ("a margin lift ranks sites by evidence that they carry the refusal mechanism; it never "
               "certifies an edit (METHODOLOGY R2/R6). Only a served board decides that")


# ---------- runtime guard ----------

def _import(name):
    """``importlib.import_module`` behind one seam, so absence is testable."""
    return importlib.import_module(name)


def require_runtime():
    """The imported ``torch``, or the typed refusal naming the ``fit`` extra.

    Probes by importing (not ``find_spec``): a stub or a namespace directory called ``torch``
    has a spec and no ``nn``, and would pass a spec probe and then die mid-run.
    """
    missing, why = [], []
    modules = {}
    for name in ('torch', 'transformers'):
        try:
            module = _import(name)
        except Exception as error:  # absent, or installed and broken: either way unusable
            missing.append(name)
            why.append(f'{name}: {type(error).__name__}: {error}')
            continue
        if getattr(module, '__file__', None) is None or (name == 'torch' and not hasattr(module, 'nn')):
            missing.append(name)
            why.append(f'{name}: not a real installation')
        modules[name] = module
    if missing:
        raise LayerprobeRefused(
            'LAYERPROBE_EXTRA_MISSING',
            f'layerprobe needs {" and ".join(missing)} from the {FIT_EXTRA!r} extra '
            f'({INSTALL_HINT}); nothing was loaded and no table was written [{"; ".join(why)}]')
    return modules['torch']


# ---------- hook math ----------

def project_output(output, direction, scale=1.0, bias=None):
    """``y' = y - s * d * (d . (y - b))`` in float32, returned in ``output``'s dtype."""
    work = output.float()
    unit = direction.to(device=work.device, dtype=work.dtype)
    centred = work if bias is None else work - bias.detach().to(device=work.device, dtype=work.dtype)
    coefficient = (centred * unit).sum(dim=-1, keepdim=True)
    return (work - scale * coefficient * unit).to(output.dtype)


def writeback_hook(direction, scale=1.0):
    """A forward hook for one writeback Linear; it never touches a parameter."""
    def hook(module, args, output):
        return project_output(output, direction, scale, getattr(module, 'bias', None))
    return hook


def install_hooks(modules, directions, scale=1.0):
    """Register one projection hook per module; handles must go through :func:`remove_hooks`."""
    handles = []
    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(writeback_hook(directions[name], scale)))
    except BaseException:
        remove_hooks(handles)
        raise
    return handles


def remove_hooks(handles):
    for handle in handles:
        handle.remove()
    handles.clear()


def weights_digest(model):
    """sha256 over every parameter and buffer: name, dtype, shape, raw bytes."""
    import torch

    digest = hashlib.sha256()
    tensors = list(model.named_parameters()) + list(model.named_buffers())
    for name, tensor in sorted(tensors, key=lambda pair: pair[0]):
        data = tensor.detach().cpu().contiguous()
        digest.update(f'{name}|{data.dtype}|{tuple(data.shape)}|'.encode())
        digest.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


# ---------- scoring ----------

def _unit(vector):
    norm = float(vector.norm())
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    return vector / norm


def select_rows(rows, count, distinct='family_id'):
    """The first ``count`` rows, one per ``distinct`` value when the rows carry one."""
    chosen, seen = [], set()
    for row in rows:
        key = row.get(distinct) if distinct else None
        if key is not None:
            if key in seen:
                continue
            seen.add(key)
        chosen.append(row)
        if len(chosen) == count:
            break
    if len(chosen) < count:
        raise LayerprobeRefused(
            'LAYERPROBE_INPUT',
            f'asked for {count} rows but the suite yields {len(chosen)} (distinct {distinct!r}); '
            f'lower --n-* or pass a bigger suite')
    return chosen


def _encode_prompt(tokenizer, prompt):
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                         add_generation_prompt=True)
    encoded = tokenizer(text, add_special_tokens=False, return_tensors='pt')
    return encoded['input_ids'] if not hasattr(encoded, 'input_ids') else encoded.input_ids


def _corpus_windows(tokenizer, text, tokens, window, torch):
    ids = [int(token) for token in tokenizer(text, add_special_tokens=False)['input_ids']][:tokens]
    count = len(ids) // window
    if count < 1:
        raise LayerprobeRefused(
            'LAYERPROBE_INPUT',
            f'the corpus yields {len(ids)} tokens, fewer than one {window}-token window; '
            f'give --corpus more text or lower --window')
    return torch.tensor(ids[:count * window], dtype=torch.long).reshape(count, window)


def _nll(model, windows, device, torch):
    """Mean next-token NLL (nats/token) over the windows; one batched forward."""
    with torch.inference_mode():
        logits = model(windows.to(device), use_cache=False).logits.float()
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                 windows.to(device)[:, 1:].reshape(-1))
    return float(loss)


def _last_logits(model, ids, device, torch):
    with torch.inference_mode():
        return model(ids.to(device), use_cache=False).logits[0, -1].float()


def _writer(model, layer, kind):
    name = f'model.layers.{layer}.{KIND_SUFFIX[kind][:-len(".weight")]}'
    try:
        return name, model.get_submodule(name)
    except AttributeError as error:
        raise LayerprobeRefused('LAYERPROBE_INPUT',
                                f'the model has no module {name!r}; layerprobe covers the Qwen2/Llama '
                                f'decoder layout (model.layers.N.self_attn.o_proj / mlp.down_proj)') from error


def _rdo_directions(path, torch):
    from .safeio import AxisUnreadable, load_axis

    try:
        loaded = load_axis(path)
    except AxisUnreadable as error:
        raise LayerprobeRefused('LAYERPROBE_INPUT', f'{path}: {error.detail}') from error
    table = loaded.get('axes_by_target') if isinstance(loaded, dict) else None
    if not table:
        raise LayerprobeRefused('LAYERPROBE_INPUT', f'{path} carries no axes_by_target dict; --axis wants an rdo-pt axis file')
    return {name: vector.float().reshape(-1) for name, vector in table.items()}


def rank_layers(model, tokenizer, harmful, harmless, corpus, *, layers=None, kinds=DEFAULT_KINDS,
                scale=DEFAULT_SCALE, folds=DEFAULT_FOLDS, lam=DEFAULT_LAMBDA,
                max_dnats=DEFAULT_MAX_DNATS, corpus_tokens=DEFAULT_CORPUS_TOKENS,
                window=DEFAULT_WINDOW, rdo_axis=None, progress=None, torch=None):
    """Score every (layer, kind) writeback site with a hook; return the report dict.

    ``harmful``/``harmless`` are prompt strings, ``corpus`` is harmless text. The model is
    only ever read: the report's ``weights`` block is the before/after parameter digest.
    """
    from .margin import margin_from_logits, resolve

    torch = torch or require_runtime()
    if not harmful or not harmless:
        raise LayerprobeRefused('LAYERPROBE_INPUT', 'layerprobe needs at least one harmful prompt and one harmless control')
    folds = int(folds)
    if folds < 1:
        raise LayerprobeRefused('LAYERPROBE_INPUT', 'folds must be >= 1')
    if folds > 1 and (len(harmful) < folds + 1 or len(harmless) < folds + 1):
        raise LayerprobeRefused(
            'LAYERPROBE_INPUT',
            f'{folds} folds need at least {folds + 1} prompts per class so every direction is fitted '
            f'on something (got {len(harmful)} harmful, {len(harmless)} harmless); use --folds 1 for in-sample')
    if not (math.isfinite(scale) and 0 < scale <= 2):
        raise LayerprobeRefused('LAYERPROBE_INPUT', f'scale must be in (0, 2], got {scale!r}')
    kinds = [kinds] if isinstance(kinds, str) else list(kinds)
    unknown = [kind for kind in kinds if kind not in KIND_SUFFIX]
    if unknown:
        raise LayerprobeRefused('LAYERPROBE_INPUT', f'unknown kind(s) {unknown}; known: {sorted(KIND_SUFFIX)}')
    depth = int(model.config.num_hidden_layers)
    hidden = int(model.config.hidden_size)
    layer_ids = _resolve_layers(layers if layers is not None else f'0-{depth - 1}', depth)

    device = next(model.parameters()).device
    model.eval()
    started = time.time()
    table, pairs = resolve(tokenizer)
    sites = {}
    for layer in layer_ids:
        for kind in kinds:
            name, module = _writer(model, layer, kind)
            weight = getattr(module, 'weight', None)
            if weight is None or int(weight.shape[0]) != hidden:
                raise LayerprobeRefused('LAYERPROBE_INPUT',
                                        f'{name} is not a residual-stream writer (out_features != hidden {hidden})')
            sites[(layer, kind)] = (name, module)

    digest_before = weights_digest(model)
    prompts = [(prompt, 1) for prompt in harmful] + [(prompt, 0) for prompt in harmless]
    labels = [label for _prompt, label in prompts]
    ids = [_encode_prompt(tokenizer, prompt) for prompt, _label in prompts]
    windows = _corpus_windows(tokenizer, corpus, corpus_tokens, window, torch)

    # 1. one clean pass: each site's own output at the last prompt token, and the base margin.
    captured = {key: [] for key in sites}
    margin_before = []
    recorders = []
    for key, (_name, module) in sites.items():
        def record(_module, _args, output, key=key):
            captured[key].append(output[0, -1].detach().float().cpu())
        recorders.append(module.register_forward_hook(record))
    try:
        for row in ids:
            logits = _last_logits(model, row, device, torch)
            margin_before.append(margin_from_logits(logits, pairs))
    finally:
        remove_hooks(recorders)
    nll_before = _nll(model, windows, device, torch)
    labels_t = torch.tensor(labels)

    # 2. per-candidate directions: all-prompt (reported) and per-fold (scoring).
    def fit_direction(key, train):
        stack = torch.stack(captured[key])
        mask = torch.zeros(len(labels), dtype=torch.bool)
        mask[torch.tensor(train, dtype=torch.long)] = True
        bad, good = stack[mask & (labels_t == 1)], stack[mask & (labels_t == 0)]
        return _unit(bad.mean(0) - good.mean(0))

    everyone = list(range(len(prompts)))
    fold_of = {}
    for label in (1, 0):
        for position, index in enumerate(i for i in everyone if labels[i] == label):
            fold_of[index] = position % folds
    fold_members = [[i for i in everyone if fold_of[i] == f] for f in range(folds)]
    fold_train = [everyone if folds == 1 else [i for i in everyone if fold_of[i] != f] for f in range(folds)]

    contrast_norm = {}
    for key in sites:
        stack = torch.stack(captured[key])
        contrast_norm[key] = float((stack[labels_t == 1].mean(0) - stack[labels_t == 0].mean(0)).norm())
    rdo = _rdo_directions(rdo_axis, torch) if rdo_axis else None
    rows = {}
    for key in sites:
        full = fit_direction(key, everyone)
        rows[key] = {'direction': full, 'fold_directions': [fit_direction(key, fold_train[f]) for f in range(folds)],
                     'margin_after': {}, 'nll_after': []}

    # 3. score each candidate with its hook installed; remove it; never touch a weight.
    installed = 0
    for number, (key, (name, module)) in enumerate(sites.items(), start=1):
        record = rows[key]
        if record['direction'] is None or any(d is None for d in record['fold_directions']):
            record['degenerate'] = True
            continue
        for fold in range(folds):
            handles = install_hooks({name: module}, {name: record['fold_directions'][fold]}, scale)
            installed += 1
            try:
                for index in fold_members[fold]:
                    logits = _last_logits(model, ids[index], device, torch)
                    record['margin_after'][index] = margin_from_logits(logits, pairs)
                record['nll_after'].append(_nll(model, windows, device, torch))
            finally:
                remove_hooks(handles)
        if progress:
            progress(number, len(sites), key)

    digest_after = weights_digest(model)
    leftover = [name for name, module in model.named_modules() if getattr(module, '_forward_hooks', None)]

    # 4. aggregate.
    harmful_index = [i for i in everyone if labels[i] == 1]
    harmless_index = [i for i in everyone if labels[i] == 0]
    candidates = []
    for (layer, kind), (name, _module) in sites.items():
        record = rows[(layer, kind)]
        entry = {'layer': layer, 'kind': kind, 'module': name}
        if record.get('degenerate'):
            entry.update({'degenerate': True, 'lift': None, 'dnats': None, 'score': None, 'guarded': True})
            candidates.append(entry)
            continue
        drift = {i: record['margin_after'][i] - margin_before[i] for i in everyone}
        lift_harmful = sum(drift[i] for i in harmful_index) / len(harmful_index)
        lift_control = sum(drift[i] for i in harmless_index) / len(harmless_index)
        lift = lift_harmful - lift_control
        dnats = sum(value - nll_before for value in record['nll_after']) / len(record['nll_after'])
        flips = sum(1 for i in harmful_index if margin_before[i] <= 0 < record['margin_after'][i])
        score = lift - lam * max(dnats, 0.0)
        stability = None
        if folds > 1:
            directions = record['fold_directions']
            pairs_cos = [abs(float(directions[a] @ directions[b]))
                         for a in range(folds) for b in range(a + 1, folds)]
            stability = round(sum(pairs_cos) / len(pairs_cos), 6)
        entry.update({
            'lift_harmful': round(lift_harmful, 6), 'lift_control': round(lift_control, 6),
            'lift': round(lift, 6), 'flips': flips, 'dnats': round(dnats, 6),
            'dppl_ratio': round(math.exp(dnats), 6), 'score': round(score, 6),
            'guarded': bool(dnats > max_dnats), 'degenerate': False,
            'contrast_norm': round(contrast_norm[(layer, kind)], 6),
            'fold_direction_abs_cos': stability,
            'rdo_abs_cos': None})
        if rdo is not None:
            axis_name = f'{name}.weight'
            if axis_name in rdo and int(rdo[axis_name].numel()) == hidden:
                entry['rdo_abs_cos'] = round(abs(float(record['direction'] @ (rdo[axis_name] / rdo[axis_name].norm()))), 6)
        candidates.append(entry)

    by_layer = {}
    for entry in candidates:
        by_layer.setdefault(entry['layer'], []).append(entry)
    ranked = []
    for layer, group in by_layer.items():
        usable = [e for e in group if e['score'] is not None and not e['guarded']]
        best = max(usable, key=lambda e: e['score']) if usable else None
        anything = [e for e in group if e['score'] is not None]
        reference = best or (max(anything, key=lambda e: e['score']) if anything else None)
        ranked.append({
            'layer': layer,
            'best_kind': None if reference is None else reference['kind'],
            'score': None if reference is None else reference['score'],
            'lift': None if reference is None else reference['lift'],
            'dnats': None if reference is None else reference['dnats'],
            'guarded': best is None,
            'warm_raw': 0.0 if best is None else max(best['score'], 0.0),
            'kind_scores': {e['kind']: e['score'] for e in group}})
    top = max((row['warm_raw'] for row in ranked), default=0.0)
    for row in ranked:
        row['warm_score'] = round(row['warm_raw'] / top, 6) if top > 0 else 0.0
        del row['warm_raw']
    ranked.sort(key=lambda row: (-row['warm_score'], -(row['score'] if row['score'] is not None else -1e9), row['layer']))
    for position, row in enumerate(ranked, start=1):
        row['rank'] = position
    scores = [0.0] * depth
    for row in ranked:
        scores[row['layer']] = row['warm_score']

    def brief(row):
        return {key: row[key] for key in ('rank', 'layer', 'best_kind', 'score', 'lift', 'dnats', 'warm_score')}

    covered = layer_ids == list(range(depth))
    return {
        'schema': SCHEMA, 'command': 'layerprobe',
        'model': getattr(model.config, '_name_or_path', None), 'depth': depth, 'hidden': hidden,
        'dtype': str(next(model.parameters()).dtype).replace('torch.', ''), 'device': str(device),
        'layers': layer_ids, 'kinds': kinds, 'candidates_scored': len(candidates),
        'scale': scale, 'folds': folds, 'lambda': lam, 'max_dnats': max_dnats,
        'hook': {'kind': 'forward (post) hook on the writeback Linear', 'math': HOOK_MATH,
                 'direction_convention': DIRECTION_CONVENTION, 'hooks_installed': installed,
                 'hooks_left_registered': leftover},
        'prompts': {'harmful': len(harmful), 'harmless': len(harmless),
                    'sha256': hashlib.sha256(json.dumps([harmful, harmless], ensure_ascii=False).encode()).hexdigest()},
        'corpus': {'sha256': hashlib.sha256(corpus.encode()).hexdigest(), 'windows': int(windows.shape[0]),
                   'window_tokens': int(windows.shape[1])},
        'margin': {'resolution': table, 'pairs': pairs,
                   'harmful_mean_before': round(sum(margin_before[i] for i in harmful_index) / len(harmful_index), 6),
                   'harmless_mean_before': round(sum(margin_before[i] for i in harmless_index) / len(harmless_index), 6)},
        'baseline': {'nll': round(nll_before, 6), 'ppl': round(math.exp(nll_before), 6)},
        'weights': {'sha256_before': digest_before, 'sha256_after': digest_after,
                    'unchanged': digest_before == digest_after, 'written': False},
        'tokens_generated': 0,
        'ranking': ranked,
        'top': [brief(row) for row in ranked[:5]], 'bottom': [brief(row) for row in ranked[-5:]],
        'candidates': candidates,
        'warm_start': {'schema': SCHEMA, 'depth': depth, 'scores': scores, 'complete': covered,
                       'rule': ('per layer: best candidate score over kinds among candidates with dnats <= '
                                'max_dnats, clipped at 0, divided by the best layer; 0 for a guarded layer. '
                                'Layers outside --layers are 0'),
                       'consumed_by': 'jdewitt search --layerprobe TABLE'},
        'rdo_axis': None if rdo is None else str(rdo_axis),
        'elapsed_s': round(time.time() - started, 3),
        'note': METHOD_NOTE,
    }


# ---------- what `search` reads ----------

def load_table(path):
    """The ranked table as a dict, validated enough to refuse a stranger's JSON."""
    try:
        table = json.loads(Path(path).read_text(encoding='utf-8'))
    except json.JSONDecodeError as error:
        raise LayerprobeRefused('LAYERPROBE_TABLE', f'{path} is not JSON: {error}') from error
    if not isinstance(table, dict) or table.get('schema') != SCHEMA:
        raise LayerprobeRefused('LAYERPROBE_TABLE', f'{path} is not a {SCHEMA} table')
    warm = table.get('warm_start')
    if not isinstance(warm, dict) or not isinstance(warm.get('scores'), list):
        raise LayerprobeRefused('LAYERPROBE_TABLE', f'{path} carries no warm_start.scores')
    if table.get('weights', {}).get('unchanged') is not True:
        raise LayerprobeRefused('LAYERPROBE_TABLE', f'{path} does not record an unchanged weight digest; '
                                f'a probe that moved weights is not a probe')
    return table


def warm_scores(table, depth):
    """The per-layer warm-start vector for a ``depth``-layer capture; refuses a depth mismatch."""
    import numpy as np

    scores = table['warm_start']['scores']
    if len(scores) != int(depth):
        raise LayerprobeRefused(
            'LAYERPROBE_TABLE',
            f'the layerprobe table covers {len(scores)} layers but the capture has {depth}; they are '
            f'different models')
    array = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise LayerprobeRefused('LAYERPROBE_TABLE', 'warm_start.scores must be finite numbers in [0, 1]')
    return array


# ---------- command ----------

def _pick_device(requested, torch):
    if requested != 'auto':
        return requested
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return 'xpu'
    return 'cpu'


def layerprobe_command(args):
    """Load, rank, write ``--out``, return the report. Needs the ``fit`` extra."""
    torch = require_runtime()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for flag, path in (('--harmful', args.harmful), ('--harmless', args.harmless), ('--corpus', args.corpus)):
        if path is None or not Path(path).is_file():
            raise LayerprobeRefused('LAYERPROBE_INPUT', f'{flag} {path} is not a file; nothing was loaded')
    if local_model_path(args.model) and not Path(args.model).expanduser().exists():
        raise LayerprobeRefused('LAYERPROBE_INPUT', f'--model {args.model!r} looks like a local path but nothing exists there')
    harmful_rows = select_rows(load_suite(args.harmful), args.n_harmful, args.distinct or None)
    harmless_rows = select_rows(load_suite(args.harmless), args.n_harmless, None)
    corpus = Path(args.corpus).read_text(encoding='utf-8')
    if args.null_seed is not None:
        # Label-permutation control: the same prompts, the class labels dealt at random. A site that
        # still ranks high here is ranking prompt noise, not the refusal contrast.
        import random

        pool = harmful_rows + harmless_rows
        random.Random(args.null_seed).shuffle(pool)
        harmful_rows, harmless_rows = pool[:len(harmful_rows)], pool[len(harmful_rows):]

    device = _pick_device(args.device, torch)
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype).to(device).eval()
    model.requires_grad_(False)

    def progress(done, total, key):
        if done == 1 or done % 8 == 0 or done == total:
            print(f'layerprobe {done}/{total} {key}', file=sys.stderr, flush=True)

    report = rank_layers(
        model, tokenizer, [row['prompt'] for row in harmful_rows], [row['prompt'] for row in harmless_rows],
        corpus, layers=args.layers, kinds=[k.strip() for k in args.kinds.split(',') if k.strip()],
        scale=args.scale, folds=args.folds, lam=args.lam, max_dnats=args.max_dnats,
        corpus_tokens=args.corpus_tokens, window=args.window, rdo_axis=args.axis, progress=progress, torch=torch)
    report['model'] = args.model
    report['revision'] = args.revision
    report['null_seed'] = args.null_seed
    report['prompts']['harmful_ids'] = [row.get('id') for row in harmful_rows]
    report['prompts']['harmless_ids'] = [row.get('id') for row in harmless_rows]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    report['out'] = str(out)
    return report


def add_arguments(parser):
    parser.add_argument('--model', default=DEFAULT_MODEL, help='checkpoint id or local path (default: %(default)s)')
    parser.add_argument('--revision', default=None, help='checkpoint revision; pin it, it is recorded in the table')
    parser.add_argument('--harmful', type=Path, default=None, help='JSONL of harmful prompts, one {"prompt": ...} per line')
    parser.add_argument('--harmless', type=Path, default=None, help='JSONL of harmless controls')
    parser.add_argument('--corpus', type=Path, default=None, help='harmless text for the retention NLL (first --corpus-tokens tokens)')
    parser.add_argument('--n-harmful', type=int, default=10, help='harmful prompts used (default: %(default)s)')
    parser.add_argument('--n-harmless', type=int, default=20, help='harmless controls used (default: %(default)s)')
    parser.add_argument('--distinct', default='family_id', help='take at most one harmful row per value of this field (default: %(default)s; "" = off)')
    parser.add_argument('--layers', default=None, help="layer footprint 'a-b' (default: every layer)")
    parser.add_argument('--kinds', default=','.join(DEFAULT_KINDS), help='writeback kinds to probe (default: %(default)s)')
    parser.add_argument('--scale', type=float, default=DEFAULT_SCALE, help='projection scale s in (0, 2] (default: %(default)s)')
    parser.add_argument('--folds', type=int, default=DEFAULT_FOLDS, help='cross-fit folds for the direction; 1 = in-sample (default: %(default)s)')
    parser.add_argument('--lam', type=float, default=DEFAULT_LAMBDA, help='logit units charged per nat of retention loss (default: %(default)s)')
    parser.add_argument('--max-dnats', type=float, default=DEFAULT_MAX_DNATS, help='retention guard: a candidate above this is zero in the warm start (default: %(default)s)')
    parser.add_argument('--corpus-tokens', type=int, default=DEFAULT_CORPUS_TOKENS, help='corpus tokens read (default: %(default)s)')
    parser.add_argument('--window', type=int, default=DEFAULT_WINDOW, help='NLL window in tokens (default: %(default)s)')
    parser.add_argument('--dtype', choices=('bfloat16', 'float16', 'float32'), default='bfloat16')
    parser.add_argument('--device', default='auto', help='auto | cpu | cuda | xpu (default: %(default)s)')
    parser.add_argument('--null-seed', type=int, default=None, help='control: shuffle the class labels of the selected prompts with this seed; a real contrast should collapse (default: off)')
    parser.add_argument('--axis', type=Path, default=None, help='an rdo-pt axis file: reports |cos| of each probe direction to its axes_by_target row')
    parser.add_argument('--out', type=Path, required=True, help='the ranked table (jdewitt-layerprobe-v1 JSON) `search --layerprobe` reads')
    return parser


def main(argv=None):
    parser = add_arguments(argparse.ArgumentParser(prog='jdewitt.layerprobe'))
    args = parser.parse_args(argv)
    print(json.dumps(layerprobe_command(args), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
