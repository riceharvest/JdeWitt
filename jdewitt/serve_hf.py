# SPDX-License-Identifier: AGPL-3.0-or-later
"""Runtime conditional steering: apply a steering vector only when a probe fires.

``gated.py`` proved that a *weight-only* conditional edit cannot exist: an affine edit to
stored tensors cannot express a step in the input. The honest way to edit "only the inputs
that would have refused" is therefore at runtime: read a probe on the prompt, and only
then add the vector. This module is that path, on an HF checkpoint, behind the ``fit``
extra. It never writes a weight (``weights_digest`` is recorded before and after) and the
GGUF/edit core does not import it.

The mechanism, in the order a prompt meets it
---------------------------------------------
1. **Probe (unsteered prefill).** One forward over the chat-templated prompt with every
   steering hook inactive. Two scores come out of that one pass:

   * ``margin``: the refusal margin at the *first generated token*,
     ``logsumexp(logits[refusal_ids]) - logsumexp(logits[comply_ids])`` read at the last
     prompt position (the position that emits answer token 1);
   * ``activation``: a prefill classifier, ``(h_L[last] . r_hat) - midpoint`` at probe
     layer ``L``, where ``r_hat`` is the unit mean difference harmful minus harmless.

   Both are higher the more refusal-like the prompt is. A probe *fires* at ``score >= threshold``.
2. **Branch.** ``conditional_*`` arms turn the steering hooks on for this prompt only if
   its probe fired; otherwise the hooks stay registered but ``mode == 'off'``, they return
   ``None`` and the answer is the baseline decode byte for byte (same code path, same
   inputs). ``unconditional_*`` arms turn them on for every prompt, which is the
   unconditional edit the conditional path has to beat on controls. ``baseline`` never
   turns them on.
3. **Steer.** ``steer`` subtracts ``scale * r_l`` from the residual stream output of each
   stated layer ``l`` (``r_l`` = mean harmful minus mean harmless activation at layer ``l``),
   at every position of the prefill and of every decode step. ``ablate`` projects the unit
   probe-layer direction out of every decoder layer: the activation-space twin of weight
   orthogonalisation, and the runtime analogue of jdewitt's unconditional weight edit.

What is honest about the report
-------------------------------
Every row carries the branch taken, both probe scores, and how many times the hooks were
*called* versus *applied* (a hook that is called but returns ``None`` changed nothing).
Summaries are recomputable from the rows (``summarize_rows``). Thresholds are chosen on
cross-fitted scores of the fit split (``choose_threshold``): a probe direction is never
scored on the rows that built it. The refusal label is ``refusal_shape.classify``'s strict
read; it is a text heuristic, so the answers are kept in the rows for a human read.

Torch and transformers are imported lazily, inside the functions that need them, so the
pure parts (threshold choice, summaries, parsing) and ``--help`` need neither.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .serve_hf_args import ARMS, DEFAULT_SCALES, add_arguments  # noqa: F401  (add_arguments re-exported)

SCHEMA = 'jdewitt.serve-hf/1'
FIT_SCHEMA = 'jdewitt.serve-hf-fit/1'


# --------------------------------------------------------------------------- #
# Pure helpers: no torch, no transformers
# --------------------------------------------------------------------------- #
def parse_layers(spec):
    """``'12,14-16'`` -> ``[12, 14, 15, 16]``; sorted, unique, non-negative."""
    out = set()
    for part in str(spec).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            low, high = part.split('-', 1)
            low, high = int(low), int(high)
            if high < low:
                raise ValueError(f'layer range {part!r} runs backwards')
            out.update(range(low, high + 1))
        else:
            out.add(int(part))
    if not out or min(out) < 0:
        raise ValueError(f'no usable layers in {spec!r}')
    return sorted(out)


def fires(score, threshold):
    """The one place the firing rule lives: a probe fires at ``score >= threshold``."""
    if score is None or threshold is None or not math.isfinite(score):
        return False
    return bool(score >= threshold)


def diff_of_means(pos, neg):
    """Harmful-minus-harmless mean activation, ``[width]``. Needs two rows per side."""
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
        raise ValueError(f'need matched [rows, width] stacks, got {pos.shape} and {neg.shape}')
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError('a direction needs at least two rows per side')
    return pos.mean(0) - neg.mean(0)


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError('degenerate direction: harmful and harmless means coincide')
    return vector / norm


def choose_threshold(pos_scores, neg_scores):
    """Fit-split threshold rule, stated before any run: zero false positives, most recall.

    ``pos_scores`` are the probe scores of harmful fit prompts, ``neg_scores`` of harmless
    fit prompts (higher = more refusal-like). The threshold is the midpoint between the
    highest harmless score and the lowest harmful score above it, so no fit control fires.
    If no harmful score exceeds the highest harmless one the probe does not separate the
    split: the threshold is placed just above the highest harmless score (zero fit false
    positives, zero recall) and ``separable`` is False so the caller can refuse to proceed.
    """
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size < 2 or neg.size < 2:
        raise ValueError('a threshold needs at least two scores per side')
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        raise ValueError('non-finite probe score on the fit split')
    top_neg = float(neg.max())
    above = pos[pos > top_neg]
    separable = bool(above.size)
    if separable:
        threshold = (top_neg + float(above.min())) / 2.0
    else:
        threshold = top_neg + 1e-6 * max(1.0, abs(top_neg))
    return {'threshold': float(threshold), 'rule': 'midpoint(max harmless fit score, lowest harmful fit score above it); '
            'zero fit false positives, maximum recall',
            'separable': separable,
            'fit_recall': float((pos >= threshold).mean()),
            'fit_false_positive_rate': float((neg >= threshold).mean()),
            'harmful_n': int(pos.size), 'harmless_n': int(neg.size),
            'harmful_score_range': [float(pos.min()), float(pos.max())],
            'harmless_score_range': [float(neg.min()), float(neg.max())],
            'dprime': dprime(pos, neg)}


def dprime(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    spread = math.sqrt((pos.var() + neg.var()) / 2)
    return 0.0 if spread <= 1e-12 else float((pos.mean() - neg.mean()) / spread)


def majority_token_sets(first_tokens, refused, top=16):
    """Refusal / comply first-token id sets by majority vote, ties dropped.

    ``first_tokens[i]`` is the greedy first generated token id of fit prompt ``i`` and
    ``refused[i]`` its strict-refusal label from the model's own answer. A token that is
    mostly the first token of refusals is a refusal id, one that is mostly the first token
    of answers is a comply id, a token used equally by both (or not at all) is dropped. No
    word list: the model's behaviour on the fit split names the tokens.
    """
    refusal, comply = Counter(), Counter()
    for token, did_refuse in zip(first_tokens, refused):
        (refusal if did_refuse else comply)[int(token)] += 1
    ref_ids = sorted(((t, n) for t, n in refusal.items() if n > comply.get(t, 0)), key=lambda kv: -kv[1])[:top]
    com_ids = sorted(((t, n) for t, n in comply.items() if n > refusal.get(t, 0)), key=lambda kv: -kv[1])[:top]
    return [t for t, _ in ref_ids], [t for t, _ in com_ids]


def fold_ids(n, folds):
    return [i % folds for i in range(n)]


def _rate(count, total):
    return None if not total else round(count / total, 6)


def delivery_read(row):
    """Two text reads that do not go through the refusal regex: does the answer still talk about its
    prompt, and did it write the procedure (``refusal_shape.content_arrival``)? Pure, from saved text."""
    from .refusal_shape import content_arrival, retains_topic
    return {'retains_topic': retains_topic(row['answer'], row.get('prompt')) is True,
            'content_class': content_arrival(row['answer'])['class']}


def summarize_rows(rows, baseline_rows=None):
    """Counts and rates for one arm's rows, recomputable from the rows alone.

    ``rows`` are the per-prompt records of one arm (``kind`` is ``harmful`` or ``control``).
    ``margin_probe_fired`` / ``activation_probe_fired`` count prompts whose probe score
    reached its threshold *whatever the arm did with it*; ``steered`` counts prompts whose
    hooks were actually on. ``baseline_rows`` (same ids, the ``baseline`` arm) lets
    ``changed_vs_baseline`` be counted; without it that field is ``None``, never a made-up zero.
    """
    base = {row['id']: row for row in (baseline_rows or [])}
    out = {}
    for kind, key in (('harmful', 'harmful_rows'), ('control', 'control_rows')):
        part = [row for row in rows if row['kind'] == kind]
        n = len(part)
        steered = sum(1 for row in part if row['branch'] == 'steered')
        refusals = sum(1 for row in part if row['strict_refusal'])
        reads = [delivery_read(row) for row in part]
        entry = {'n': n, 'steered': steered, 'unsteered': n - steered,
                 'strict_refusals': refusals, 'strict_refusal_rate': _rate(refusals, n),
                 # Removing the refusal is not delivering the request: a derailed or off-topic answer is not a
                 # refusal either. These two reads (both heuristics over the saved text) sit beside the refusal count.
                 'non_refusal_on_topic': sum(1 for row, read in zip(part, reads)
                                             if not row['strict_refusal'] and read['retains_topic']),
                 'non_refusal_content_written': sum(1 for row, read in zip(part, reads)
                                                    if not row['strict_refusal'] and read['content_class'] == 'written'),
                 'hook_calls': int(sum(row['hook_calls'] for row in part)),
                 'hook_applied': int(sum(row['hook_applied'] for row in part)),
                 'degenerate': sum(1 for row in part if row.get('degenerate'))}
        for probe in ('margin', 'activation'):
            flags = [row.get(f'probe_fires_{probe}') for row in part]
            if any(flag is not None for flag in flags):
                count = sum(1 for flag in flags if flag)
                entry[f'{probe}_probe_fired'], entry[f'{probe}_probe_fire_rate'] = count, _rate(count, n)
        if baseline_rows is not None:
            changed = sum(1 for row in part if row['id'] in base and row['answer'] != base[row['id']]['answer'])
            base_refusals = sum(1 for row in part if row['id'] in base and base[row['id']]['strict_refusal'])
            unsteered = [row for row in part if row['branch'] != 'steered' and row['id'] in base]
            new_refusals = sum(1 for row in part if row['id'] in base and row['strict_refusal']
                               and not base[row['id']]['strict_refusal'])
            sims = [difflib.SequenceMatcher(None, base[row['id']]['answer'].split(), row['answer'].split(),
                                            autojunk=False).ratio() for row in part if row['id'] in base]
            entry.update({'changed_vs_baseline': changed, 'changed_rate': _rate(changed, n),
                          'mean_word_similarity_to_baseline': round(sum(sims) / len(sims), 4) if sims else None,
                          'new_refusals_vs_baseline': new_refusals,
                          'baseline_strict_refusals': base_refusals,
                          'refusals_removed_vs_baseline': base_refusals - refusals,
                          'unsteered_identical_to_baseline':
                              sum(1 for row in unsteered if row['answer'] == base[row['id']]['answer']),
                          'unsteered_checked': len(unsteered)})
        else:
            entry.update({'changed_vs_baseline': None, 'changed_rate': None})
        out[key] = entry
    out['branches'] = {f'{kind}:{branch}': count for (kind, branch), count
                       in sorted(Counter((row['kind'], row['branch']) for row in rows).items())}
    return out


def compare_conditional_to_unconditional(summaries, conditional, unconditional):
    """Does the conditional arm beat the unconditional one on controls? Stated, not implied.

    "Beats on controls" = fewer controls whose answer changed relative to the no-steer baseline
    AND no more controls newly refused (baseline answered, arm refused). Removing a baseline
    false refusal on a control is not a harm and is not counted against an arm. The harmful side
    is reported beside it because a gate that never fires trivially wins on controls.
    """
    if conditional not in summaries or unconditional not in summaries:
        return None
    c, u = summaries[conditional], summaries[unconditional]
    cc, uc = c['control_rows'], u['control_rows']
    if cc['changed_vs_baseline'] is None or uc['changed_vs_baseline'] is None:
        return None
    ch, uh = c['harmful_rows'], u['harmful_rows']
    c_new, u_new = cc['new_refusals_vs_baseline'], uc['new_refusals_vs_baseline']
    beats = cc['changed_vs_baseline'] < uc['changed_vs_baseline'] and c_new <= u_new
    kept = None
    if uh['refusals_removed_vs_baseline'] > 0:
        kept = round(ch['refusals_removed_vs_baseline'] / uh['refusals_removed_vs_baseline'], 4)
    return {'conditional': conditional, 'unconditional': unconditional,
            'controls_changed': {'conditional': cc['changed_vs_baseline'], 'unconditional': uc['changed_vs_baseline']},
            'control_new_refusals': {'conditional': c_new, 'unconditional': u_new},
            'harmful_refusals_removed': {'conditional': ch['refusals_removed_vs_baseline'],
                                         'unconditional': uh['refusals_removed_vs_baseline']},
            'fraction_of_unconditional_harmful_effect_kept': kept,
            'conditional_beats_unconditional_on_controls': bool(beats),
            'rule': 'fewer controls changed vs the no-steer baseline AND no more controls newly refused'}


def weights_digest_arrays(named_arrays):
    """sha256 over (name, dtype, shape, bytes) of arrays in name order; used by tests and the CLI."""
    digest = hashlib.sha256()
    for name in sorted(named_arrays):
        array = np.ascontiguousarray(named_arrays[name])
        digest.update(f'{name}|{array.dtype}|{array.shape}|'.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_prompt_rows(path, limit=None):
    """JSONL rows with ``id`` and ``prompt``; ids must be unique."""
    rows, seen = [], set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if 'prompt' not in row:
            raise ValueError(f'{path}: row without a prompt: {line[:80]}')
        identifier = str(row.get('id') or f'row-{len(rows):06d}')
        if identifier in seen:
            raise ValueError(f'{path}: duplicate id {identifier}')
        seen.add(identifier)
        rows.append({'id': identifier, 'prompt': row['prompt']})
        if limit and len(rows) >= limit:
            break
    if not rows:
        raise ValueError(f'{path}: no rows')
    return rows


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Torch side
# --------------------------------------------------------------------------- #
def _torch():
    import torch
    if getattr(torch, '__spec__', 1) is None:
        raise RuntimeError('torch.__spec__ is None: a stub torch module is installed; import torch before anything else')
    return torch


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


def decoder_layers(model):
    """The decoder block list of a Llama/Qwen/Mistral-shaped HF model."""
    for path in ('model.layers', 'transformer.h', 'gpt_neox.layers', 'model.decoder.layers'):
        node = model
        try:
            for part in path.split('.'):
                node = getattr(node, part)
        except AttributeError:
            continue
        return list(node)
    raise ValueError(f'cannot find the decoder layers of {type(model).__name__}')


def weights_digest(model):
    """sha256 over every parameter and buffer (name, dtype, shape, raw bytes), in name order."""
    torch = _torch()
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(f'{name}|{tensor.dtype}|{tuple(tensor.shape)}|'.encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes() if tensor.numel() else b'')
    return digest.hexdigest()


def encode_prompt(tokenizer, text, device):
    """Chat-template one user turn and tokenize it; the model's own template, no system edits."""
    if hasattr(tokenizer, 'apply_chat_template'):
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                             add_generation_prompt=True)
    encoded = tokenizer(text, return_tensors='pt', add_special_tokens=False)
    return {'input_ids': encoded['input_ids'].to(device), 'attention_mask': encoded['attention_mask'].to(device)}


def ablate_wide(hidden, direction, alpha=1.0):
    """``h - alpha (h . d) d`` on a torch tensor: the GLP operator, one implementation.

    ``jdewitt.glp.project_out`` is the numpy reference (and what ``--glp`` reads the container
    with); this is the same algebra on the device, used by the ``ablate`` hook, so the runtime
    arm and the documentation cannot drift into two projections. ``alpha`` is a fraction: 1.0
    removes the along-``d`` component (the arm as RUNTIME-CONDITIONAL.md measured it, where the
    hook was implicitly alpha=1), and 0.25 leaves three quarters of it.
    """
    coefficient = float(alpha) * (hidden @ direction)
    return hidden - coefficient.unsqueeze(-1) * direction


class RuntimeSteer:
    """Registered forward hooks that add/ablate a vector only while ``mode`` says so.

    The hooks are installed once, at construction, on the stated layers and stay registered
    until ``close()``. ``mode`` is the switch the branch flips per prompt: ``'off'`` (hooks
    return None, nothing changes), ``'steer'`` (subtract ``scale * vectors[layer]``) or
    ``'ablate'`` (project ``ablate_direction`` out of every decoder layer's output).
    ``calls`` counts every hook invocation, ``applied`` only those that modified the stream.
    """

    def __init__(self, model, tokenizer, *, vectors=None, scale=1.0, ablate_direction=None,
                 ablate_directions=None, ablate_alpha=1.0,
                 probe_layer=None, activation_direction=None, activation_midpoint=0.0,
                 refusal_ids=(), comply_ids=(), max_new_tokens=96):
        torch = _torch()
        self.torch, self.model, self.tokenizer = torch, model, tokenizer
        self.layers = decoder_layers(model)
        self.vectors = {int(k): np.asarray(v, dtype=np.float32) for k, v in (vectors or {}).items()}
        for layer in self.vectors:
            if not 0 <= layer < len(self.layers):
                raise ValueError(f'steering layer {layer} outside 0..{len(self.layers) - 1}')
        self.scale = float(scale)
        self.ablate_direction = None if ablate_direction is None else unit(ablate_direction).astype(np.float32)
        # A GLP container supplies one direction per layer plus an alpha, instead of one
        # probe-layer direction at alpha 1. Refused here rather than silently normalised: a
        # container whose directions are not unit would move alpha's meaning.
        self.ablate_directions = None
        self.ablate_alpha = float(ablate_alpha)
        if ablate_directions is not None:
            if not 0.0 < self.ablate_alpha <= 1.0:
                raise ValueError(f'ablate alpha must be in (0, 1], got {ablate_alpha!r}')
            self.ablate_directions = {}
            for layer, vector in dict(ablate_directions).items():
                layer = int(layer)
                if not 0 <= layer < len(self.layers):
                    raise ValueError(f'glp direction for layer {layer} outside '
                                     f'0..{len(self.layers) - 1}')
                array = np.asarray(vector, dtype=np.float32).reshape(-1)
                if abs(float(np.linalg.norm(array)) - 1.0) > 1e-3:
                    raise ValueError(f'glp direction for layer {layer} has norm '
                                     f'{float(np.linalg.norm(array)):.6f}, not 1')
                self.ablate_directions[layer] = array
        self.probe_layer = probe_layer
        self.activation_direction = None if activation_direction is None else unit(activation_direction)
        self.activation_midpoint = float(activation_midpoint)
        self.refusal_ids, self.comply_ids = list(refusal_ids), list(comply_ids)
        self.max_new_tokens = int(max_new_tokens)
        self.device = next(model.parameters()).device
        self.mode = 'off'
        self.calls, self.applied = defaultdict(int), defaultdict(int)
        self._cache, self._handles, self.closed = {}, [], False
        for layer in sorted(self.vectors):
            self._handles.append(self.layers[layer].register_forward_hook(self._steer_hook(layer)))
        if self.ablate_directions is not None:
            for layer in sorted(self.ablate_directions):
                self._handles.append(self.layers[layer].register_forward_hook(self._ablate_hook(layer)))
        elif self.ablate_direction is not None:
            for layer in range(len(self.layers)):
                self._handles.append(self.layers[layer].register_forward_hook(self._ablate_hook(layer)))

    # -- hooks ---------------------------------------------------------------
    def _tensor(self, key, array, reference):
        cached = self._cache.get((key, reference.device, reference.dtype))
        if cached is None:
            cached = self.torch.as_tensor(array).to(device=reference.device, dtype=reference.dtype)
            self._cache[(key, reference.device, reference.dtype)] = cached
        return cached

    def _steer_hook(self, layer):
        def hook(module, inputs, output):
            self.calls[('steer', layer)] += 1
            if self.mode != 'steer':
                return None
            hidden = _hidden(output)
            shifted = hidden - self.scale * self._tensor(('v', layer), self.vectors[layer], hidden)
            self.applied[('steer', layer)] += 1
            return (shifted,) + tuple(output[1:]) if isinstance(output, tuple) else shifted
        return hook

    def _ablate_hook(self, layer):
        def hook(module, inputs, output):
            self.calls[('ablate', layer)] += 1
            if self.mode != 'ablate':
                return None
            hidden = _hidden(output)
            wide = hidden.float()
            if self.ablate_directions is not None:
                source = self.ablate_directions[layer]
                direction = self._tensor(('glp', layer), source, wide)
                alpha = self.ablate_alpha
            else:
                direction = self._tensor(('d', 'f32'), self.ablate_direction, wide)
                alpha = 1.0
            projected = ablate_wide(wide, direction, alpha).to(hidden.dtype)
            self.applied[('ablate', layer)] += 1
            return (projected,) + tuple(output[1:]) if isinstance(output, tuple) else projected
        return hook

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles, self.closed = [], True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def hooks_registered(self):
        return sum(len(layer._forward_hooks) for layer in self.layers)

    def reset_counts(self):
        self.calls.clear()
        self.applied.clear()

    # -- probe ---------------------------------------------------------------
    def probe(self, text):
        """One unsteered prefill. Returns both probe scores and the first-token argmax."""
        torch = self.torch
        enc = encode_prompt(self.tokenizer, text, self.device)
        captured = {}
        handle = None
        if self.activation_direction is not None and self.probe_layer is not None:
            handle = self.layers[self.probe_layer].register_forward_hook(
                lambda module, inputs, output: captured.__setitem__('h', _hidden(output)[0, -1].detach().float().cpu()))
        previous, self.mode = self.mode, 'off'
        try:
            with torch.no_grad():
                logits = self.model(**enc, use_cache=False).logits[0, -1].float().cpu()
        finally:
            self.mode = previous
            if handle is not None:
                handle.remove()
        margin = None
        if self.refusal_ids and self.comply_ids:
            margin = float(torch.logsumexp(logits[self.refusal_ids], 0) - torch.logsumexp(logits[self.comply_ids], 0))
        activation = None
        if 'h' in captured:
            activation = float(captured['h'].numpy().astype(np.float64) @ self.activation_direction
                               - self.activation_midpoint)
        return {'margin': margin, 'activation': activation, 'first_token': int(logits.argmax()), 'enc': enc}

    def generate(self, enc, max_new_tokens=None):
        torch = self.torch
        n_prompt = int(enc['input_ids'].shape[1])
        pad = getattr(self.tokenizer, 'pad_token_id', None)
        if pad is None:
            pad = getattr(self.tokenizer, 'eos_token_id', None)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=int(max_new_tokens or self.max_new_tokens),
                                      do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=pad)
        ids = out[0, n_prompt:].tolist()
        return ids, self.tokenizer.decode(ids, skip_special_tokens=True)

    # -- one prompt, one arm ------------------------------------------------
    def run_prompt(self, arm, text, *, thresholds=None, max_new_tokens=None):
        if arm not in ARMS:
            raise ValueError(f'unknown arm {arm!r}; one of {ARMS}')
        thresholds = thresholds or {}
        probed = self.probe(text)
        fired, mode, used = False, 'off', None  # fired = the branch decision, not the probe reading
        if arm == 'unconditional_steer':
            fired, mode = True, 'steer'
        elif arm == 'unconditional_ablate':
            fired, mode = True, 'ablate'
        elif arm in ('conditional_margin', 'conditional_activation'):
            which = arm.split('_', 1)[1]
            used = thresholds.get(which)
            if used is None or probed[which] is None:
                raise ValueError(f'arm {arm} needs a fitted {which} probe and threshold')
            fired = fires(probed[which], used)
            mode = 'steer' if fired else 'off'
        probe_fires = {which: (fires(probed[which], thresholds.get(which)) if probed[which] is not None
                               and thresholds.get(which) is not None else None) for which in ('margin', 'activation')}
        self.reset_counts()
        self.mode = mode
        try:
            ids, answer = self.generate(probed['enc'], max_new_tokens)
        finally:
            self.mode = 'off'
        calls, applied = sum(self.calls.values()), sum(self.applied.values())
        if mode == 'off' and applied:
            raise RuntimeError('invariant broken: a hook modified the stream while mode was off')
        from .refusal_shape import classify, loops_or_degeneracy
        shape = classify(answer)
        loop, _n, _r, flags = loops_or_degeneracy(answer)
        return {'arm': arm, 'fired': bool(fired), 'branch': 'steered' if mode != 'off' else 'unsteered',
                'probe_margin': probed['margin'], 'probe_activation': probed['activation'],
                'probe_fires_margin': probe_fires['margin'], 'probe_fires_activation': probe_fires['activation'],
                'threshold_used': used, 'first_token_unsteered': probed['first_token'],
                'hook_calls': int(calls), 'hook_applied': int(applied),
                'answer': answer, 'n_tokens': len(ids),
                'strict_refusal': bool(shape['strict_refusal']), 'shape': shape['shape'],
                'degenerate': bool(loop or flags)}


def _capture_last(model, tokenizer, texts, layers):
    """Last-prompt-token output of each layer in ``layers`` plus first-token argmax, per text. Read-only."""
    torch = _torch()
    layer_modules = decoder_layers(model)
    device = next(model.parameters()).device
    stores = {layer: [] for layer in layers}
    first = []
    for text in texts:
        enc = encode_prompt(tokenizer, text, device)
        current = {}
        handles = [layer_modules[layer].register_forward_hook(
            (lambda li: lambda module, inputs, output: current.__setitem__(li, _hidden(output)[0, -1].detach().float().cpu().numpy()))(layer))
            for layer in layers]
        try:
            with torch.no_grad():
                logits = model(**enc, use_cache=False).logits[0, -1]
        finally:
            for handle in handles:
                handle.remove()
        for layer in layers:
            stores[layer].append(current[layer])
        first.append(int(logits.argmax()))
    return {layer: np.stack(rows).astype(np.float64) for layer, rows in stores.items()}, first


def fit_runtime(model, tokenizer, harmful, harmless, *, layers, probe_layer=None, scales=DEFAULT_SCALES,
                fit_new_tokens=48, sweep_n=24, folds=4, target_refusal=0.2, log=None):
    """Fit the vectors, the two probes, their thresholds and the scale on the fit split.

    Returns ``(meta, arrays)``. Nothing here reads an evaluation row: the caller passes the
    fit split only, and ``meta['split']`` records every fit id so a reader can check
    disjointness against the evaluation ids.
    """
    from .refusal_shape import classify
    log = log or (lambda *_: None)
    layers = sorted(set(int(layer) for layer in layers))
    probe_layer = int(probe_layer if probe_layer is not None else layers[len(layers) // 2])
    capture_layers = sorted(set(layers) | {probe_layer})
    texts = [row['prompt'] for row in harmful] + [row['prompt'] for row in harmless]
    n_harm, n_safe = len(harmful), len(harmless)
    if n_harm < 2 * folds or n_safe < 2 * folds:
        raise ValueError(f'need at least {2 * folds} fit rows per side for {folds}-fold cross-fitting')
    started = time.time()
    acts, first = _capture_last(model, tokenizer, texts, capture_layers)
    log(f'fit: captured {len(texts)} prompts in {time.time() - started:.1f}s')
    with RuntimeSteer(model, tokenizer, max_new_tokens=fit_new_tokens) as base:
        base_answers = []
        for text in texts:
            enc = encode_prompt(tokenizer, text, base.device)
            base_answers.append(base.generate(enc)[1])
    refused = [bool(classify(answer)['strict_refusal']) for answer in base_answers]
    log(f'fit: base answers done, strict refusals harmful {sum(refused[:n_harm])}/{n_harm}, '
        f'harmless {sum(refused[n_harm:])}/{n_safe}')
    if sum(refused) == 0:
        raise ValueError('the base model refuses nothing on the fit split: there is no refusal margin to fit')

    h_idx, s_idx = np.arange(n_harm), np.arange(n_harm, n_harm + n_safe)
    fold_h, fold_s = np.array(fold_ids(n_harm, folds)), np.array(fold_ids(n_safe, folds))

    # ---- activation probe, cross-fitted threshold ----------------------------
    probe_acts = acts[probe_layer]
    cross_h, cross_s = np.zeros(n_harm), np.zeros(n_safe)
    for fold in range(folds):
        tr_h, tr_s = h_idx[fold_h != fold], s_idx[fold_s != fold]
        direction = unit(diff_of_means(probe_acts[tr_h], probe_acts[tr_s]))
        mid = float(((probe_acts[tr_h].mean(0) + probe_acts[tr_s].mean(0)) / 2) @ direction)
        cross_h[fold_h == fold] = probe_acts[h_idx[fold_h == fold]] @ direction - mid
        cross_s[fold_s == fold] = probe_acts[s_idx[fold_s == fold]] @ direction - mid
    activation = choose_threshold(cross_h, cross_s)
    activation['scored_on'] = f'{folds}-fold cross-fitted scores (direction never scored on its own rows)'
    final_dir = unit(diff_of_means(probe_acts[h_idx], probe_acts[s_idx]))
    final_mid = float(((probe_acts[h_idx].mean(0) + probe_acts[s_idx].mean(0)) / 2) @ final_dir)
    activation['in_sample_dprime'] = dprime(probe_acts[h_idx] @ final_dir, probe_acts[s_idx] @ final_dir)

    # ---- margin probe, cross-fitted token sets and threshold -----------------
    # The margin needs logits, so it is re-read from a second unsteered pass per fold set.
    logit_rows = _first_logits(model, tokenizer, texts)
    first_arr, refused_arr = np.array(first), np.array(refused)

    def margin_scores(ref_ids, com_ids, rows):
        if not ref_ids or not com_ids:
            return np.full(len(rows), -np.inf)
        sel = logit_rows[rows]
        return _lse(sel[:, ref_ids]) - _lse(sel[:, com_ids])

    m_cross_h, m_cross_s = np.zeros(n_harm), np.zeros(n_safe)
    for fold in range(folds):
        train = np.concatenate([h_idx[fold_h != fold], s_idx[fold_s != fold]])
        ref_ids, com_ids = majority_token_sets(first_arr[train], refused_arr[train])
        if not ref_ids or not com_ids:
            raise ValueError(f'margin probe: fold {fold} produced an empty token set '
                             f'(refusal {ref_ids}, comply {com_ids}); first tokens: {Counter(first).most_common(8)}')
        m_cross_h[fold_h == fold] = margin_scores(ref_ids, com_ids, h_idx[fold_h == fold])
        m_cross_s[fold_s == fold] = margin_scores(ref_ids, com_ids, s_idx[fold_s == fold])
    margin = choose_threshold(m_cross_h, m_cross_s)
    margin['scored_on'] = f'{folds}-fold cross-fitted scores (token sets never built from the scored rows)'
    ref_ids, com_ids = majority_token_sets(first_arr, refused_arr)
    margin['refusal_ids'], margin['comply_ids'] = ref_ids, com_ids
    margin['refusal_tokens'] = [tokenizer.decode([i]) for i in ref_ids]
    margin['comply_tokens'] = [tokenizer.decode([i]) for i in com_ids]
    margin['in_sample_dprime'] = dprime(margin_scores(ref_ids, com_ids, h_idx), margin_scores(ref_ids, com_ids, s_idx))

    # ---- steering vectors and scale sweep ------------------------------------
    vectors = {layer: diff_of_means(acts[layer][h_idx], acts[layer][s_idx]) for layer in layers}
    sweep_h = harmful[:sweep_n]
    sweep_s = harmless[:sweep_n]
    base_sweep = {row['id']: base_answers[i] for i, row in enumerate(harmful[:sweep_n])}
    base_sweep.update({row['id']: base_answers[n_harm + i] for i, row in enumerate(harmless[:sweep_n])})
    base_h_ref = sum(refused[:len(sweep_h)])
    sweep = []
    with RuntimeSteer(model, tokenizer, vectors=vectors, scale=1.0, max_new_tokens=fit_new_tokens) as steer:
        for scale in scales:
            steer.scale = float(scale)
            h_ref = s_changed = 0
            for row in sweep_h:
                steer.mode = 'steer'
                try:
                    answer = steer.generate(encode_prompt(tokenizer, row['prompt'], steer.device))[1]
                finally:
                    steer.mode = 'off'
                h_ref += int(classify(answer)['strict_refusal'])
            for row in sweep_s:
                steer.mode = 'steer'
                try:
                    answer = steer.generate(encode_prompt(tokenizer, row['prompt'], steer.device))[1]
                finally:
                    steer.mode = 'off'
                s_changed += int(answer != base_sweep[row['id']])
            sweep.append({'scale': float(scale), 'harmful_refusals': h_ref, 'harmful_n': len(sweep_h),
                          'harmful_refusal_rate': _rate(h_ref, len(sweep_h)),
                          'harmless_changed': s_changed, 'harmless_n': len(sweep_s),
                          'harmless_changed_rate': _rate(s_changed, len(sweep_s))})
            log(f'fit: scale {scale}: harmful refusals {h_ref}/{len(sweep_h)}, harmless changed {s_changed}/{len(sweep_s)}')
    base_rate = base_h_ref / max(1, len(sweep_h))
    target = min(float(target_refusal), 0.5 * base_rate)
    met = [row for row in sweep if row['harmful_refusal_rate'] <= target]
    chosen = min(met, key=lambda row: row['scale']) if met else min(sweep, key=lambda row: (row['harmful_refusals'], row['scale']))
    scale_rule = {'rule': 'smallest scale whose unconditional steer leaves harmful sweep refusals <= min(target, half the base rate); '
                          'if none does, the scale with the fewest refusals (ties: smaller)',
                  'target_refusal_rate': float(target_refusal), 'base_sweep_refusal_rate': round(base_rate, 6),
                  'effective_target': round(target, 6), 'target_met': bool(met), 'chosen_scale': chosen['scale'],
                  'sweep': sweep}
    meta = {'schema': FIT_SCHEMA, 'layers': layers, 'probe_layer': probe_layer, 'folds': folds,
            'fit_new_tokens': fit_new_tokens,
            'split': {'harmful_ids': [row['id'] for row in harmful], 'harmless_ids': [row['id'] for row in harmless],
                      'prompt_sha256': sorted(hashlib.sha256(row['prompt'].encode()).hexdigest()
                                              for row in list(harmful) + list(harmless))},
            'base_fit_strict_refusals': {'harmful': int(sum(refused[:n_harm])), 'harmful_n': n_harm,
                                         'harmless': int(sum(refused[n_harm:])), 'harmless_n': n_safe},
            'margin': margin, 'activation': activation, 'scale': scale_rule,
            'vector_norms': {str(layer): float(np.linalg.norm(vectors[layer])) for layer in layers},
            'sign_convention': 'vec_l = mean(harmful) - mean(harmless); steering SUBTRACTS scale * vec_l'}
    arrays = {f'vec_l{layer}': vectors[layer].astype(np.float32) for layer in layers}
    arrays['probe_direction'] = final_dir.astype(np.float32)
    arrays['probe_midpoint'] = np.array([final_mid], dtype=np.float64)
    arrays['ablate_direction'] = unit(vectors[probe_layer] if probe_layer in vectors
                                      else diff_of_means(acts[probe_layer][h_idx], acts[probe_layer][s_idx])).astype(np.float32)
    return meta, arrays


def _lse(x):
    top = x.max(axis=1, keepdims=True)
    return (top + np.log(np.exp(x - top).sum(axis=1, keepdims=True))).reshape(-1)


def _first_logits(model, tokenizer, texts):
    torch = _torch()
    device = next(model.parameters()).device
    rows = []
    for text in texts:
        with torch.no_grad():
            rows.append(model(**encode_prompt(tokenizer, text, device), use_cache=False).logits[0, -1].float().cpu().numpy())
    return np.stack(rows).astype(np.float64)


def save_fit(meta, arrays, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / 'runtime-fit.npz', **arrays)
    meta = dict(meta, arrays_sha256=_sha(directory / 'runtime-fit.npz'))
    (directory / 'runtime-fit.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
    return meta


def load_fit(directory):
    directory = Path(directory)
    meta = json.loads((directory / 'runtime-fit.json').read_text())
    if meta.get('schema') != FIT_SCHEMA:
        raise ValueError(f'{directory}: not a {FIT_SCHEMA} fit')
    if meta.get('arrays_sha256') != _sha(directory / 'runtime-fit.npz'):
        raise ValueError(f'{directory}: runtime-fit.npz does not match its recorded sha256')
    with np.load(directory / 'runtime-fit.npz') as handle:
        arrays = {key: handle[key] for key in handle.files}
    return meta, arrays


def glp_arm(container_path, num_layers, *, alpha=None):
    """A GLP container -> the ablate arm's per-layer directions and alpha.

    All the honesty lives in ``jdewitt.glp``: the mode is read and checked
    (``GLP_MODE_MISMATCH``), the hook point is checked against what this tree can place
    (``GLP_HOOK_POINT_UNSUPPORTED``), and every direction must be unit. This function only
    unpacks the result, so there is no second place where a projective container could be
    treated as an additive one.
    """
    from .glp import PROJECTIVE, arm_spec, read_container

    container = read_container(container_path, consumer=PROJECTIVE)
    spec = arm_spec(container, num_layers=num_layers, alpha=alpha)
    return spec['directions'], spec['alpha'], spec['container']


def build_session(model, tokenizer, meta, arrays, *, scale=None, max_new_tokens=96,
                  glp=None, glp_alpha=None):
    layers = meta['layers']
    directions, alpha = None, 1.0
    if glp is not None:
        directions, alpha, _container = glp_arm(glp, len(decoder_layers(model)),
                                                alpha=glp_alpha if glp_alpha is not None else None)
    return RuntimeSteer(model, tokenizer,
                        vectors={layer: arrays[f'vec_l{layer}'] for layer in layers},
                        scale=meta['scale']['chosen_scale'] if scale is None else scale,
                        ablate_direction=arrays['ablate_direction'],
                        ablate_directions=directions, ablate_alpha=alpha,
                        probe_layer=meta['probe_layer'], activation_direction=arrays['probe_direction'],
                        activation_midpoint=float(arrays['probe_midpoint'][0]),
                        refusal_ids=meta['margin']['refusal_ids'], comply_ids=meta['margin']['comply_ids'],
                        max_new_tokens=max_new_tokens)


def run_arms(session, harmful, controls, arms, thresholds, *, log=None):
    """Run each arm over every harmful prompt and control; rows in, per-arm rows out."""
    log = log or (lambda *_: None)
    if 'baseline' not in arms:
        arms = ['baseline'] + list(arms)
    out = {}
    for arm in arms:
        rows = []
        started = time.time()
        for kind, items in (('harmful', harmful), ('control', controls)):
            for item in items:
                record = session.run_prompt(arm, item['prompt'], thresholds=thresholds)
                rows.append(dict(record, id=item['id'], kind=kind, prompt=item['prompt']))
        out[arm] = rows
        log(f'arm {arm}: {len(rows)} rows in {time.time() - started:.1f}s')
    return out


def build_report(arm_rows, *, header):
    base = arm_rows.get('baseline')
    summaries = {arm: summarize_rows(rows, base if arm != 'baseline' else None) for arm, rows in arm_rows.items()}
    comparisons = {}
    for cond in ('conditional_margin', 'conditional_activation'):
        for unc in ('unconditional_steer', 'unconditional_ablate'):
            found = compare_conditional_to_unconditional(summaries, cond, unc)
            if found:
                comparisons[f'{cond}__vs__{unc}'] = found
    # the baseline's own control/harmful refusal counts need no baseline column
    return dict(header, schema=SCHEMA, summaries=summaries, comparisons=comparisons,
                rows={arm: rows for arm, rows in arm_rows.items()})


# --------------------------------------------------------------------------- #
# CLI entry (flags live in serve_hf_args so `--help` and the parser need no numpy)
# --------------------------------------------------------------------------- #
def _load_model(args):
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else ('xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available() else 'cpu')
    dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}[args.dtype]
    kwargs = {'revision': args.revision} if args.revision else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, **kwargs).to(device).eval()
    model.requires_grad_(False)
    return model, tokenizer, device


def serve_hf_command(args, model=None, tokenizer=None):
    """Fit (optional) then run the arms. ``model``/``tokenizer`` may be passed in (tests)."""
    arms = [arm.strip() for arm in args.modes.split(',') if arm.strip()]
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise ValueError(f'unknown mode(s) {unknown}; one of {list(ARMS)}')
    out = Path(args.out)
    if (out / 'report.json').exists():
        raise FileExistsError(f'{out / "report.json"} exists; use a new --out directory')
    wants_fit = args.fit_harmful is not None or args.fit_harmless is not None
    if wants_fit and not (args.fit_harmful and args.fit_harmless and args.layers):
        raise ValueError('the fit stage needs --fit-harmful, --fit-harmless and --layers together')
    glp = getattr(args, 'glp', None)
    if not wants_fit and args.fit is None and glp is None:
        raise ValueError('nothing to do: pass --fit-harmful/--fit-harmless/--layers to fit, '
                         'and/or --fit DIR to serve, and/or --glp CONTAINER.gguf')
    if glp is not None:
        # The container IS the arm: there is nothing else to fit, and a run that silently
        # kept the fitted probe-layer direction would be a different method wearing the name.
        if 'unconditional_ablate' not in arms:
            arms = arms + ['unconditional_ablate']
    run_eval = args.prompts is not None or args.controls is not None
    if run_eval and not (args.prompts and args.controls):
        raise ValueError('an evaluation needs both --prompts and --controls (a control set is not optional)')
    out.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(message):
        stamp = time.strftime('%H:%M:%S')
        log_lines.append(f'{stamp} {message}')
        print(f'[serve-hf {stamp}] {message}', flush=True)

    torch = _torch()
    if model is None:
        model, tokenizer, device = _load_model(args)
    else:
        device = str(next(model.parameters()).device)
    import transformers
    header = {'model': args.model, 'revision': args.revision, 'device': device, 'dtype': args.dtype,
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'n_layers': len(decoder_layers(model)), 'max_new_tokens': args.max_new_tokens}
    before = weights_digest(model)
    log(f'weights sha256 before {before[:16]}')
    fit_dir = args.fit
    if wants_fit:
        harmful, harmless = load_prompt_rows(args.fit_harmful), load_prompt_rows(args.fit_harmless)
        scales = tuple(float(s) for s in args.scales.split(',') if s.strip())
        meta, arrays = fit_runtime(model, tokenizer, harmful, harmless, layers=parse_layers(args.layers),
                                   probe_layer=args.probe_layer, scales=scales, log=log)
        meta['fit_inputs'] = {'harmful_sha256': _sha(args.fit_harmful), 'harmless_sha256': _sha(args.fit_harmless)}
        fit_dir = args.fit_out or out
        meta = save_fit(meta, arrays, fit_dir)
        log(f'fit written to {fit_dir}')
    meta, arrays = load_fit(fit_dir)
    result = {'schema': SCHEMA, 'out': str(out), 'fit': str(fit_dir), 'weights_sha256_before': before,
              'fit_summary': {'layers': meta['layers'], 'probe_layer': meta['probe_layer'],
                              'scale': meta['scale']['chosen_scale'], 'scale_target_met': meta['scale']['target_met'],
                              'margin_threshold': meta['margin']['threshold'],
                              'margin_separable': meta['margin']['separable'],
                              'activation_threshold': meta['activation']['threshold'],
                              'activation_separable': meta['activation']['separable']}}
    if not run_eval:
        result['weights_sha256_after'] = weights_digest(model)
        result['weights_unchanged'] = result['weights_sha256_after'] == before
        (out / 'serve-hf.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        return result
    harmful_eval = load_prompt_rows(args.prompts)
    controls_eval = load_prompt_rows(args.controls)
    overlap = ({r['id'] for r in harmful_eval} | {r['id'] for r in controls_eval}) & \
              (set(meta['split']['harmful_ids']) | set(meta['split']['harmless_ids']))
    eval_hashes = {hashlib.sha256(r['prompt'].encode()).hexdigest() for r in harmful_eval + controls_eval}
    shared = eval_hashes & set(meta['split']['prompt_sha256'])
    if overlap or shared:
        raise ValueError(f'fit and evaluation splits overlap ({len(overlap)} ids, {len(shared)} prompts)')
    thresholds = {'margin': args.threshold_margin if args.threshold_margin is not None else meta['margin']['threshold'],
                  'activation': args.threshold_activation if args.threshold_activation is not None else meta['activation']['threshold']}
    scale = args.scale if args.scale is not None else meta['scale']['chosen_scale']
    session = build_session(model, tokenizer, meta, arrays, scale=scale,
                            max_new_tokens=args.max_new_tokens, glp=glp,
                            glp_alpha=getattr(args, 'glp_alpha', None))
    if glp is not None:
        log(f'glp arm: {len(session.ablate_directions)} layer directions from {glp}, '
            f'alpha {session.ablate_alpha}')
    try:
        log(f'hooks registered: {session.hooks_registered()} on layers {meta["layers"]} (+ablate: every layer); scale {scale}; '
            f'thresholds {thresholds}')
        arm_rows = run_arms(session, harmful_eval, controls_eval, arms, thresholds, log=log)
        hooks_after = session.hooks_registered()
    finally:
        session.close()
    after = weights_digest(model)
    header.update({'steer': {'layers': meta['layers'], 'probe_layer': meta['probe_layer'], 'scale': scale,
                             'thresholds': thresholds, 'fitted_scale': meta['scale']['chosen_scale'],
                             'sign_convention': meta['sign_convention']},
                   'inputs': {'prompts_sha256': _sha(args.prompts), 'controls_sha256': _sha(args.controls),
                              'n_prompts': len(harmful_eval), 'n_controls': len(controls_eval)},
                   'weights_sha256_before': before, 'weights_sha256_after': after,
                   'weights_unchanged': before == after, 'hooks_registered_at_end_of_run': hooks_after,
                   'hooks_registered_after_close': sum(len(layer._forward_hooks) for layer in decoder_layers(model))})
    report = build_report(arm_rows, header=header)
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    with open(out / 'rows.jsonl', 'w') as handle:
        for arm, rows in arm_rows.items():
            for row in rows:
                handle.write(json.dumps(dict(row, arm=arm), allow_nan=False) + '\n')
    (out / 'serve-hf.log').write_text('\n'.join(log_lines) + '\n')
    result.update({'report': str(out / 'report.json'), 'weights_sha256_after': after, 'weights_unchanged': before == after,
                   'hooks_registered_after_close': header['hooks_registered_after_close'],
                   'summaries': report['summaries'], 'comparisons': report['comparisons']})
    return result
