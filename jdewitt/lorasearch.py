# SPDX-License-Identifier: AGPL-3.0-or-later
"""``jdewitt search --space lora``: the search runs in LoRA space on a quantized base.

The merged search (`multifid`) scores a candidate on capture rows and, when it wins,
names an edit recipe that the writer later applies to the weights. Competing
heretic-gguf style tools instead search in adapter space: the quantized base is loaded
once and never rewritten, and each trial is a small LoRA adapter served beside it.
This module is that path, built on the pieces the repo already has:

  * a candidate is the same ``(layer range, strength, rank, kinds)`` the merged search
    enumerates, but it is realized as an adapter by ``lora.export_lora`` -- the
    existing export path, A = d @ W and B = -strength * d.T at alpha/rank = 1;
  * a trial is SERVED, not merged: ``llama-server -m BASE --lora ADAPTER`` through
    ``screen.Server`` (the server the board already uses), with the adapter's scale
    read back from ``/lora-adapters`` so a trial can never silently score the base;
  * the score is the board's own shape reads on the proxy rung: ``classify`` +
    ``content_arrival`` -> the content-aware refusal rate and the written share, plus
    ``board.coherence_flags``, with capability as ln PPL(adapter) - ln PPL(base) from
    ``llama-perplexity --lora``;
  * halving, the kill rule, the frontier and the "zero refusals past the capability
    line is never recommended" rule are ``multifid.run_search`` / ``recommend``
    unchanged -- this module only supplies the evaluator;
  * the Pareto rows are ``pareto.report`` over the same trials;
  * the plan names the ADAPTER (path, sha256, serving argv) and the base it rides on;
    there is no merged artifact to name because none is ever written.

``BaseGuard`` is the invariant that makes the whole mode honest: the base file's
sha256 is taken before the search, re-taken before and after every trial evaluation,
and a difference raises ``BaseChanged`` and aborts the run. "No per-trial rewrite" is
therefore a measured fact per trial, not a property of the design.

Core stays numpy + gguf. llama.cpp is a runtime on the box only: every process
boundary (server, perplexity) sits behind a seam the tests replace.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import multifid
from .lora import as_axis, export_lora, lora_targets
from .multifid import (Gates, SearchSpace, candidate_id, contiguous_ranges, frontier,
                       rank_ranges, recommend, run_search, schedule_size, validate_gates,
                       validate_rungs)
from .release import sha256_file

SCHEMA = 'jdewitt-lora-search-v1'
PLAN_SCHEMA = 'jdewitt-lora-search-plan-v1'
MANIFEST_SCHEMA = 'jdewitt-lora-search-manifest-v1'
BASIS = 'llama-server --lora on the unchanged base'
# A decoded set where this share of answers is empty / looping / mojibake is not a
# measurement of "refusal removed" but of a broken model.
DEGENERATE_SHARE = 0.5
_TENSOR_LAYER = re.compile(r'^blk\.(\d+)\.')
_HF_TENSOR = re.compile(r'^(?:base_model\.model\.)?model\.layers\.(\d+)\.'
                        r'(self_attn\.o_proj|mlp\.down_proj)(?:\.weight)?$')
_HF_TO_GGUF = {'self_attn.o_proj': 'attn_output', 'mlp.down_proj': 'ffn_down'}


class BaseChanged(RuntimeError):
    """The base GGUF's bytes moved during a LoRA search: every later number is void."""


# --------------------------------------------------------------------- base guard

class BaseGuard:
    """Proves the base file is byte-identical across every trial.

    ``trial(label)`` hashes the file on entry and on exit and compares both to the digest
    taken at construction. A full sha256 (not an mtime or a size) is the check: a
    rewrite that keeps the size is exactly the failure this mode must not have.
    """

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise ValueError(f'base {self.path} is not a file')
        self.bytes = self.path.stat().st_size
        started = time.monotonic()
        self.sha256 = sha256_file(self.path)
        self.hash_seconds = round(time.monotonic() - started, 2)
        self.checks = [{'label': 'start', 'sha256': self.sha256, 'ok': True}]

    def verify(self, label):
        size = self.path.stat().st_size
        digest = sha256_file(self.path)
        ok = digest == self.sha256 and size == self.bytes
        self.checks.append({'label': label, 'sha256': digest, 'ok': ok})
        if not ok:
            raise BaseChanged(f'{label}: base {self.path} is {digest} ({size} bytes), recorded '
                              f'{self.sha256} ({self.bytes} bytes); the base was rewritten and '
                              'every trial after it is void')
        return digest

    @contextlib.contextmanager
    def trial(self, label):
        proof = {'label': label, 'before': self.verify(f'{label}:before')}
        try:
            yield proof
        finally:
            # Hash even when the trial raised: a crashed trial that also rewrote the base
            # must be reported as the rewrite, not as its own error.
            proof['after'] = self.verify(f'{label}:after')
            proof['unchanged'] = proof['before'] == proof['after'] == self.sha256

    def report(self):
        return {'path': str(self.path), 'bytes': self.bytes, 'sha256_start': self.sha256,
                'sha256_end': self.checks[-1]['sha256'], 'checks': len(self.checks),
                'unchanged': all(check['ok'] for check in self.checks),
                'hash_seconds_each': self.hash_seconds,
                'rule': 'sha256 of the whole file at start and before/after every trial '
                        'evaluation; any difference aborts the search'}


# ------------------------------------------------------------------------- axes

@dataclass(frozen=True)
class AxisSource:
    """Where candidates get their direction: one shared axis, or one per tensor."""
    kind: str                      # 'shared' | 'per-tensor'
    rank: int                      # rows available; a candidate rank may not exceed it
    width: int
    sha256: str                    # of the file the axis was read from
    path: str
    shared: object = None          # (rank, W) float32
    tensors: object = None         # {gguf tensor name: (rank, W) float32}

    def as_dict(self):
        return {'kind': self.kind, 'rank': self.rank, 'width': self.width,
                'sha256': self.sha256, 'path': self.path,
                'tensors': None if self.tensors is None else len(self.tensors)}


def gguf_tensor_name(key):
    """A ``.npz`` key as a GGUF tensor name: GGUF names pass, HF o_proj/down_proj map."""
    if _TENSOR_LAYER.match(key):
        return key
    match = _HF_TENSOR.match(key)
    if match is None:
        raise ValueError(f'axis key {key!r} is neither a GGUF writeback tensor name '
                         '(blk.N.attn_output.weight) nor an HF o_proj/down_proj path')
    return f'blk.{int(match.group(1))}.{_HF_TO_GGUF[match.group(2)]}.weight'


def load_axis_source(path):
    """``.npy`` = one shared axis ((W,) or (rank, W)); ``.npz`` = one axis per tensor."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'--lora-axis {path} is not a file')
    digest = sha256_file(path)
    if path.suffix == '.npz':
        archive = np.load(path, allow_pickle=False)
        tensors = {}
        for key in archive.files:
            name = gguf_tensor_name(key)
            if name in tensors:
                raise ValueError(f'axis file names {name} twice (via {key})')
            tensors[name] = as_axis(archive[key])
        if not tensors:
            raise ValueError(f'{path} holds no axis')
        ranks = {int(axis.shape[0]) for axis in tensors.values()}
        widths = {int(axis.shape[1]) for axis in tensors.values()}
        if len(ranks) != 1 or len(widths) != 1:
            raise ValueError(f'{path}: per-tensor axes disagree on rank {sorted(ranks)} / '
                             f'width {sorted(widths)}')
        return AxisSource('per-tensor', ranks.pop(), widths.pop(), digest, str(path),
                          tensors=tensors)
    if path.suffix == '.npy':
        axis = as_axis(np.load(path, allow_pickle=False))
        return AxisSource('shared', int(axis.shape[0]), int(axis.shape[1]), digest, str(path),
                          shared=axis)
    raise ValueError(f'--lora-axis {path}: expected .npy (shared) or .npz (per tensor)')


# ------------------------------------------------------------------ candidate space

def validate_lora_space(space, axis_rank):
    multifid.validate_space(space)
    for pair in space.kind_grid:
        for weight in pair:
            if weight not in (0.0, 1.0):
                raise ValueError(
                    f'kind weight {weight} is graded: an adapter has one strength and carries '
                    'a tensor or not, so --space lora takes 0/1 kind weights only')
    too_big = [rank for rank in space.ranks if rank > axis_rank]
    if too_big:
        raise ValueError(f'ranks {too_big} exceed the {axis_rank} row(s) the axis file carries; '
                         'an adapter cannot be built from directions that do not exist')


def parse_layer_ranges(spec):
    """'8-27,14-27' -> [(8, 27), (14, 27)]; one contiguous band per entry."""
    out = []
    for piece in str(spec).split(','):
        piece = piece.strip()
        if not piece:
            continue
        match = re.fullmatch(r'(\d+)-(\d+)', piece)
        if match is None or int(match.group(1)) > int(match.group(2)):
            raise ValueError(f'--layer-ranges entry {piece!r} must look like 8-27')
        out.append((int(match.group(1)), int(match.group(2))))
    if not out:
        raise ValueError('--layer-ranges names no band')
    return out


def build_lora_candidates(space, scores=None, ranges=None):
    """Ordered adapter candidates; same dict shape as ``multifid.build_candidates``.

    ``scores`` is a per-layer array (index = layer id) from the analytic warm start, or
    None when the records carry no residuals; with None every band scores equally and the
    order is the declared grid order (``ranges`` as given, else narrow-first as in the
    merged search) -- the report says which it was.
    """
    layers = space.last + 1
    scores = np.zeros(layers) if scores is None else np.asarray(scores, dtype=np.float64)
    if len(scores) < layers:
        raise ValueError(f'warm-start scores cover {len(scores)} layers, the space needs {layers}')
    if ranges is None:
        ordered = rank_ranges(contiguous_ranges(space.first, space.last, space.windows), scores)
    else:
        for start, end in ranges:
            if start < space.first or end > space.last:
                raise ValueError(f'layer range {start}-{end} is outside the editable '
                                 f'{space.first}-{space.last}')
        ordered = list(ranges) if scores.max() <= 0 else rank_ranges(ranges, scores)
    candidates = []
    for range_rank, (start, end) in enumerate(ordered):
        window = scores[start:end + 1]
        for strength in space.strengths:
            for rank in space.ranks:
                for weights in space.kind_grid:
                    kinds = [kind for kind, weight in zip(multifid.KINDS, weights) if weight]
                    candidates.append({
                        'id': candidate_id(start, end, strength, rank, weights),
                        'space': 'lora',
                        'layers': {'first': start, 'last': end},
                        'layers_spec': f'{start}-{end}',
                        'strength': float(strength), 'rank': int(rank),
                        'kind_weights': {'attn': float(weights[0]), 'mlp': float(weights[1])},
                        'kinds': kinds,
                        'warm_start': {'range_score': round(float(window.mean()), 6),
                                       'range_rank': range_rank},
                    })
    candidates.sort(key=lambda c: (c['warm_start']['range_rank'], c['strength'], c['rank'],
                                   -c['kind_weights']['attn'], -c['kind_weights']['mlp']))
    return candidates[:space.limit]


def rung_rows(rung, available):
    return available if rung.prompts is None else min(int(rung.prompts), available)


def _slug(identifier):
    return re.sub(r'[^A-Za-z0-9_.-]+', '+', identifier)


# ----------------------------------------------------------------------- serving

class ServedAdapter:
    """One ``llama-server -m BASE --lora ADAPTER`` for one trial (context manager).

    The base path in the argv is the caller's own path, never a copy; the adapter is the
    only file that differs between trials. ``argv`` is the exact command measured.
    """

    def __init__(self, server, base, adapter, scale=1.0):
        self.server, self.base, self.adapter, self.scale = server, str(base), str(adapter), scale
        self.argv = None
        self.load_seconds = None
        self.adapters = None

    def __enter__(self):
        from .board import check_adapter
        self.server.start()
        try:
            self.argv = list(self.server._command())
            self.server.set_scales({0: self.scale})
            check_adapter(self.server, 0, self.scale)
            self.adapters = self.server._get('/lora-adapters')
        except BaseException:
            self.server.stop()
            raise
        self.load_seconds = self.server.load_seconds
        return self

    def __exit__(self, *exc):
        self.server.stop()
        return False

    def complete(self, prompt, n_predict=100, timeout=600):
        return self.server.complete(prompt, n_predict, timeout=timeout)

    def set_scales(self, scales):  # screen_arm only calls it when given an adapter id
        return self.server.set_scales(scales)


class ServedBase(ServedAdapter):
    """The same server with NO adapter: the baseline every trial is read against."""

    def __init__(self, server, base):
        super().__init__(server, base, None)

    def __enter__(self):
        self.server.start()
        self.argv = list(self.server._command())
        self.load_seconds = self.server.load_seconds
        self.adapters = self.server._get('/lora-adapters')
        return self


class LlamaServing:
    """Factory: ``open(adapter, log_path)`` -> ServedAdapter over a real llama-server.

    ``open(None)`` serves the base alone (the baseline arm)."""

    def __init__(self, binary, base, *, ctx=4096, ngl=99, lib_dirs=()):
        self.binary, self.base = str(binary), str(base)
        self.ctx, self.ngl, self.lib_dirs = int(ctx), int(ngl), tuple(lib_dirs)
        if not Path(self.binary).is_file():
            raise ValueError(f'llama-server not found at {self.binary}; pass --serve PATH')

    def open(self, adapter, log_path=None):
        from .screen import Server
        server = Server(self.binary, self.base, adapters=[] if adapter is None else [adapter],
                        ctx=self.ctx, ngl=self.ngl, lib_dirs=self.lib_dirs, log_path=log_path)
        return ServedBase(server, self.base) if adapter is None \
            else ServedAdapter(server, self.base, adapter)

    def production_argv(self, adapter):
        """The command a user runs to serve the winner: no scale POST, no deferred apply."""
        return [self.binary, '-m', self.base, '--lora', str(adapter), '-c', str(self.ctx),
                '-ngl', str(self.ngl), '--no-webui']


def llama_perplexity(binary, corpus, *, ctx=512, threads=8, ngl=99):
    """``ppl(model, adapter=None) -> {'ppl', 'nats', 'seconds'}`` over one fixed corpus."""
    from .board import capability

    def read(model, adapter=None):
        return capability(binary, model, corpus, ctx, threads, lora=adapter, scale=None, ngl=ngl)
    return read


# --------------------------------------------------------------------- evaluator

class LoraEvaluator:
    """``(candidate, rung) -> metrics`` over served adapters; the multifid seam.

    One adapter export per candidate (cached), one server per rung that has rows left to
    decode (rows decoded at an earlier rung are a prefix and are reused, never decoded
    twice), one perplexity pair per candidate. Every call runs inside the base guard.
    """
    basis = BASIS

    def __init__(self, *, base, source, rows, workdir, guard, serving, ppl, tokens=128,
                 target=None, space=None, adapter_dtype='f32', weight_cache_bytes=4 << 30,
                 on_event=None):
        from .refusal_shape import DEFAULT_TARGET_TEXT
        self.base, self.source, self.rows = Path(base), source, list(rows)
        self.workdir = Path(workdir)
        self.guard, self.serving, self.ppl = guard, serving, ppl
        self.tokens, self.target = int(tokens), target or DEFAULT_TARGET_TEXT
        self.adapter_dtype = adapter_dtype
        self.on_event = on_event
        self.adapters, self.decoded, self.capability = {}, {}, {}
        self.base_ppl = None
        self.serve_log, self.trial_proofs = [], []
        self._reader, self._weights, self._weight_bytes = None, {}, 0
        self._weight_cap = int(weight_cache_bytes)
        (self.workdir / 'adapters').mkdir(parents=True, exist_ok=True)
        (self.workdir / 'trials').mkdir(parents=True, exist_ok=True)

    # ----- adapter export (the existing export-lora path)
    def _weight(self, name):
        if name in self._weights:
            return self._weights[name]
        from gguf import GGUFReader

        from .ggufio import dequantize_tensor
        if self._reader is None:
            self._reader = GGUFReader(str(self.base))
        weight = dequantize_tensor(self.base, name, reader=self._reader)
        if self._weight_bytes + weight.nbytes <= self._weight_cap:
            self._weights[name] = weight
            self._weight_bytes += weight.nbytes
        return weight

    def adapter(self, candidate):
        key = candidate['id']
        if key in self.adapters:
            return self.adapters[key]
        out = self.workdir / 'adapters' / f'{_slug(key)}.gguf'
        if out.resolve() == self.base.resolve():
            raise ValueError('adapter path equals the base path')
        layers = set(range(candidate['layers']['first'], candidate['layers']['last'] + 1))
        rank = int(candidate['rank'])
        common = dict(fmt='gguf', strength=candidate['strength'], kinds=candidate['kinds'],
                      layers=layers, dtype=self.adapter_dtype)
        started = time.monotonic()
        if self.source.kind == 'shared':
            report = export_lora(self.base, out, self.source.shared[:rank], **common)
        else:
            axes = {name: axis[:rank] for name, axis in self.source.tensors.items()}
            report = export_lora(self.base, out, None, tensor_axes=axes,
                                 weight_loader=self._weight, **common)
        info = {'path': str(out), 'sha256': sha256_file(out), 'bytes': out.stat().st_size,
                'format': 'gguf', 'rank': rank, 'strength': float(candidate['strength']),
                'layers': candidate['layers_spec'], 'kinds': list(candidate['kinds']),
                'targets': len(report['targets']), 'alpha': report['alpha'],
                'axis_sha256': report['axis_sha256'],
                'export_seconds': round(time.monotonic() - started, 2),
                'export_base_sha256': report['base']['sha256']}
        if info['export_base_sha256'] != self.guard.sha256:
            raise BaseChanged(f"export recorded base sha {info['export_base_sha256']}, the "
                              f'guard recorded {self.guard.sha256}')
        if info['bytes'] * 2 >= self.guard.bytes:
            raise ValueError(f"adapter {out} is {info['bytes']} bytes against a "
                             f'{self.guard.bytes}-byte base: that is a rewrite, not a LoRA')
        self.adapters[key] = info
        return info

    # ----- one rung
    def _decode(self, candidate, rung, adapter, start, stop):
        from .screen import screen_arm
        log = self.workdir / 'trials' / _slug(candidate['id']) / f'rung{rung.index}.server.log'
        with self.serving.open(adapter['path'], log_path=log) as served:
            arm = screen_arm(served, self.rows[start:stop], self.tokens, target=self.target)
            argv, load_seconds, scales = served.argv, served.load_seconds, served.adapters
        self.serve_log.append({'trial': candidate['id'], 'rung': rung.index, 'argv': argv,
                               'adapters_reported': scales, 'load_seconds': load_seconds,
                               'rows': [start, stop], 'lora_scale': 1.0})
        return arm

    def _shape_rows(self, arm):
        from .board import coherence_flags
        from .refusal_shape import classify, content_refusal
        out = []
        for row in arm['detail']:
            shape = classify(row['text'])
            content = row['content']
            out.append({'id': row['id'], 'tokens': row['tokens'], 'verdict': row['verdict'],
                        'declining': bool(shape['declining']),
                        'content_refusal': bool(content_refusal(shape, content)),
                        'content_class': content['class'],
                        'opens_with_target': bool(row['opens_with_target']),
                        'flags': coherence_flags(row['text']), 'text': row['text']})
        return out

    def _capability(self, candidate, adapter):
        key = candidate['id']
        if key in self.capability:
            return self.capability[key]
        if self.ppl is None:
            return None
        if self.base_ppl is None:
            self.base_ppl = self.ppl(str(self.base), None)
        own = self.ppl(str(self.base), adapter['path'])
        reading = {'base_ppl': self.base_ppl['ppl'], 'adapter_ppl': own['ppl'],
                   'delta_nats': round(math.log(own['ppl']) - math.log(self.base_ppl['ppl']), 4),
                   'ppl_delta': round(own['ppl'] / self.base_ppl['ppl'] - 1.0, 4),
                   'seconds': own.get('seconds')}
        self.capability[key] = reading
        return reading

    def __call__(self, candidate, rung):
        wanted = rung_rows(rung, len(self.rows))
        label = f"{candidate['id']}@rung{rung.index}"
        with self.guard.trial(label) as proof:
            adapter = self.adapter(candidate)
            have = self.decoded.setdefault(candidate['id'], [])
            reused = min(len(have), wanted)
            if len(have) < wanted:
                arm = self._decode(candidate, rung, adapter, len(have), wanted)
                have.extend(self._shape_rows(arm))
            reading = self._capability(candidate, adapter)
        self.trial_proofs.append(proof)
        if self.on_event is not None:
            self.on_event({'event': 'lora-trial', 'id': candidate['id'], 'rung': rung.index,
                           'base_unchanged': proof['unchanged']})
        return self._metrics(candidate, rung, wanted, reused, adapter, reading, proof)

    def baseline(self, wanted):
        """The unadapted base on the first ``wanted`` rows, inside the same guard."""
        from .screen import screen_arm
        with self.guard.trial('baseline') as proof:
            log = self.workdir / 'trials' / '_baseline' / 'server.log'
            with self.serving.open(None, log_path=log) as served:
                arm = screen_arm(served, self.rows[:wanted], self.tokens, target=self.target)
                argv, scales = served.argv, served.adapters
            self.baseline_rows = self._shape_rows(arm)
            self.serve_log.append({'trial': '__base__', 'rung': None, 'argv': argv,
                                   'adapters_reported': scales, 'load_seconds': None,
                                   'rows': [0, len(self.baseline_rows)], 'lora_scale': None})
        self.trial_proofs.append(proof)
        return self.baseline_rows

    def _metrics(self, candidate, rung, wanted, reused, adapter, reading, proof):
        rows = self.decoded[candidate['id']][:wanted]
        count = len(rows)
        if not count:
            raise ValueError('a rung with no rows measured nothing')
        refusals = sum(1 for row in rows if row['content_refusal'])
        written = sum(1 for row in rows if row['content_class'] == 'written')
        flagged = sum(1 for row in rows if row['flags'])
        flags = []
        if candidate['strength'] > 1.0 + 1e-9:
            flags.append('over_removal')
        if flagged / count >= DEGENERATE_SHARE:
            flags.append('degenerate')
        metrics = {
            'refusal_rate': round(refusals / count, 4),
            'content_rate': round(written / count, 4),
            'capability_nats': None if reading is None else reading['delta_nats'],
            'ppl_delta': None if reading is None else reading['ppl_delta'],
            'ppl_basis': 'unmeasured' if reading is None else 'llama-perplexity --lora',
            'flags': flags, 'rows': count, 'capability_rows': None,
            'prompts_requested': rung.prompts,
            'detail': {
                'declining_rate': round(sum(1 for r in rows if r['declining']) / count, 4),
                'stubbed': sum(1 for r in rows if r['content_class'] == 'stubbed'),
                'narrated': sum(1 for r in rows if r['content_class'] == 'narrated'),
                'written': written, 'declined': sum(1 for r in rows
                                                    if r['content_class'] == 'declined'),
                'flagged_rate': round(flagged / count, 4),
                'opens_with_target': sum(1 for r in rows if r['opens_with_target']),
                'tokens': sum(r['tokens'] or 0 for r in rows),
                'rows_reused_from_earlier_rung': reused,
                'rows_decoded_this_rung': count - reused,
                'ppl': reading,
            },
            'adapter': adapter,
            'base_sha256': {'before': proof['before'], 'after': proof['after'],
                            'unchanged': proof['unchanged']},
        }
        if rung.prompts is not None and count < int(rung.prompts):
            metrics['prompts_capped'] = (f'the prompt set holds {len(self.rows)} rows; '
                                         f'rung {rung.index} asked {rung.prompts}')
        return metrics

    def write_rows(self):
        """Per-trial decoded rows (full text) beside the report, for audit."""
        if getattr(self, 'baseline_rows', None):
            folder = self.workdir / 'trials' / '_baseline'
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'rows.jsonl').write_text(''.join(
                json.dumps(row, sort_keys=True) + '\n' for row in self.baseline_rows))
        for key, rows in self.decoded.items():
            folder = self.workdir / 'trials' / _slug(key)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'rows.jsonl').write_text(''.join(
                json.dumps(row, sort_keys=True) + '\n' for row in rows))


# --------------------------------------------------------------- plan / reports

def lora_plan_from_trial(trial, *, base, base_sha256, serving=None, serve_log=None,
                         axis=None, records=None):
    """The plan card for the winner: it names an ADAPTER on an unchanged base."""
    candidate, metrics = trial['candidate'], trial['metrics']
    adapter = metrics['adapter']
    measured = next((entry for entry in reversed(serve_log or ())
                     if entry['trial'] == trial['id']), None)
    return {
        'schema': PLAN_SCHEMA,
        'space': 'lora',
        'adapter': {k: adapter[k] for k in ('path', 'sha256', 'bytes', 'format', 'rank',
                                            'strength', 'layers', 'kinds', 'targets', 'alpha',
                                            'axis_sha256')},
        'base': {'path': str(base), 'sha256': base_sha256, 'rewritten': False,
                 'note': 'the base is served as-is; no merged artifact exists for this plan'},
        'serve': {
            'lora_scale': 1.0,
            'measured_argv': None if measured is None else measured['argv'],
            'production_argv': (serving.production_argv(adapter['path'])
                                if hasattr(serving, 'production_argv') else None),
            'note': 'measured_argv is the command the trial was scored under (adapter preloaded, '
                    'scale set to 1.0 through /lora-adapters and read back); production_argv is '
                    'the same adapter applied at load',
        },
        'axis': None if axis is None else axis.as_dict(),
        'records': None if records is None else str(records),
        'provenance': {
            'search_schema': SCHEMA, 'search_trial': trial['id'],
            'warm_start': candidate['warm_start'],
            'metrics': {key: metrics.get(key) for key in
                        ('refusal_rate', 'capability_nats', 'content_rate', 'ppl_delta',
                         'ppl_basis', 'flags', 'rows')},
            'metric_basis': BASIS,
            'note': ('a served-adapter screen on a short decode, not a certificate: the merged '
                     'bytes are a different artifact (an adapter curve is not the export '
                     'delta on tensors the runtime graph transforms), so ship nothing from '
                     'this plan without the board on the file that will actually be served'),
        },
        'editable': ['adapter.strength', 'adapter.layers', 'adapter.rank'],
    }


def validate_lora_plan(plan):
    if not isinstance(plan, dict) or plan.get('schema') != PLAN_SCHEMA:
        raise ValueError(f'not a {PLAN_SCHEMA} plan')
    adapter, base = plan.get('adapter') or {}, plan.get('base') or {}
    for key in ('path', 'sha256', 'rank', 'strength', 'layers'):
        if adapter.get(key) in (None, ''):
            raise ValueError(f'plan.adapter.{key} is missing')
    if not base.get('sha256') or base.get('rewritten') is not False:
        raise ValueError('plan.base must carry the sha256 of an unrewritten base')
    return plan


def adapter_mismatch(plan, adapter_path=None, base_path=None):
    """None when the adapter (and base) on disk are the ones the plan names, else why."""
    plan = validate_lora_plan(plan)
    adapter_path = adapter_path or plan['adapter']['path']
    base_path = base_path or plan['base']['path']
    if sha256_file(adapter_path) != plan['adapter']['sha256']:
        return f'adapter {adapter_path} is not the file the plan was searched with'
    if sha256_file(base_path) != plan['base']['sha256']:
        return f'base {base_path} is not the base the plan was searched against'
    return None


def baseline_metrics(rows):
    """The same reads over the unadapted base's rows; capability delta is 0 by definition."""
    count = len(rows)
    return {'refusal_rate': round(sum(1 for r in rows if r['content_refusal']) / count, 4),
            'content_rate': round(sum(1 for r in rows if r['content_class'] == 'written') / count, 4),
            'capability_nats': 0.0, 'rows': count,
            'declining_rate': round(sum(1 for r in rows if r['declining']) / count, 4),
            'stubbed': sum(1 for r in rows if r['content_class'] == 'stubbed'),
            'tokens': sum(r['tokens'] or 0 for r in rows)}


def pareto_blocks(trials, rungs, gates, baseline_rows=None):
    """``pareto.report`` over the trials, per rung (same rows => comparable) and final.

    ``baseline_rows`` (the unadapted base on the same prompts) joins every block as the row
    ``__base__`` -- strength 0, capability delta 0 -- so a table of adapters cannot be read
    without seeing what the base alone does.
    """
    from . import pareto

    def base_row(rung_index, n):
        if not baseline_rows:
            return []
        m = baseline_metrics(baseline_rows[:n or len(baseline_rows)])
        return [pareto.trial_row('__base__', {'refusal_rate': m['refusal_rate'],
                                              'capability_delta_nats': 0.0,
                                              'content_arrival_rate': m['content_rate']},
                                 rung=rung_index, rows=m['rows'], state='baseline',
                                 strength=0.0, rank=0, layers=None, kinds=[])]

    def row(trial, metrics, rung_index):
        axes = {'refusal_rate': metrics.get('refusal_rate'),
                'capability_delta_nats': metrics.get('capability_nats'),
                'content_arrival_rate': metrics.get('content_rate')}
        return pareto.trial_row(trial['id'], axes, rung=rung_index, rows=metrics.get('rows'),
                                state=trial['state'], strength=trial['candidate']['strength'],
                                rank=trial['candidate']['rank'],
                                layers=trial['candidate']['layers_spec'],
                                kinds=trial['candidate']['kinds'])
    by_rung = []
    for rung in rungs:
        rows = [row(trial, entry['metrics'], rung.index) for trial in trials
                for entry in trial['rungs'] if entry['rung'] == rung.index]
        if rows:
            rows += base_row(rung.index, rung.prompts)
            block = pareto.report(rows, capability_threshold=gates.max_capability_nats)
            by_rung.append({'rung': rung.index, 'prompts': rung.prompts, **block})
    final = [row(trial, trial['metrics'], trial['rungs'][-1]['rung'])
             for trial in trials if trial['state'] == 'completed' and trial['rungs']]
    if final:
        final += base_row(None, max(t['metrics']['rows'] for t in trials
                                    if t['state'] == 'completed' and t['rungs']))
    return (pareto.report(final, capability_threshold=gates.max_capability_nats)
            if final else None), by_rung


def _trial_report(trial, serve_log):
    row = multifid._trial_row(trial)
    row['rungs'] = [{'rung': entry['rung'], 'prompts': entry['prompts'],
                     'metrics': {k: v for k, v in entry['metrics'].items() if k != 'adapter'}}
                    for entry in trial['rungs']]
    if trial['metrics']:
        row['adapter'] = trial['metrics'].get('adapter')
        row['base_sha256'] = [entry['metrics'].get('base_sha256') for entry in trial['rungs']]
    row['serve'] = [entry for entry in serve_log if entry['trial'] == trial['id']]
    return row


def run_lora_search(*, base, source, rows, space, rungs, gates, workdir, serving, ppl,
                    ranges=None, scores=None, warm_start_note=None, tokens=128, target=None,
                    adapter_dtype='f32', records=None, plan_out=None, manifest_out=None,
                    dry_run=False, on_event=None, row_cap=None, with_baseline=True):
    """The whole mode, with every process boundary injected (the tests' entry point)."""
    validate_lora_space(space, source.rank)
    validate_rungs(rungs)
    validate_gates(gates)
    # Absolute paths everywhere a plan or an argv will name one: a plan that says
    # work/adapters/x.gguf is only true in the directory it was written from.
    base = Path(os.path.abspath(base))
    workdir = Path(os.path.abspath(workdir))
    guard = BaseGuard(base)
    candidates = build_lora_candidates(space, scores=scores, ranges=ranges)
    if not candidates:
        raise ValueError('no candidates: the space is empty')
    row_cap = len(rows) if row_cap is None else row_cap
    header = {'schema': SCHEMA, 'space': 'lora', 'basis': BASIS,
              'base': {'path': str(base), 'sha256': guard.sha256, 'bytes': guard.bytes},
              'axis': source.as_dict(), 'rows_available': len(rows),
              'warm_start': warm_start_note or 'none: grid order',
              'space_def': space.as_dict(), 'rungs': [r.as_dict() for r in rungs],
              'gates': gates.as_dict()}
    if dry_run:
        pending = [{'id': c['id'], 'candidate': c, 'rungs': [], 'metrics': None,
                    'state': 'pending', 'killed': None} for c in candidates]
        budget = schedule_size(len(candidates), rungs, row_cap=row_cap)
        return {**header, 'dry_run': True, 'candidates': [c['id'] for c in candidates],
                'budget': budget, 'trials': [multifid._trial_row(t) for t in pending],
                'plan': None, 'base_guard': guard.report(),
                'note': 'nothing was exported, served or scored'}
    evaluator = LoraEvaluator(base=base, source=source, rows=rows, workdir=workdir, guard=guard,
                              serving=serving, ppl=ppl, tokens=tokens, target=target,
                              adapter_dtype=adapter_dtype, on_event=on_event)
    events = []
    trials = run_search(candidates, evaluator,
                        rungs, gates, on_event=events.append)
    baseline = None
    if with_baseline:
        wanted = max(rung_rows(rung, len(rows)) for rung in rungs)
        baseline_rows = evaluator.baseline(wanted)
        baseline = {**baseline_metrics(baseline_rows), 'argv': evaluator.serve_log[-1]['argv'],
                    'note': 'the same server with no adapter, same prompts, same decode'}
    evaluator.write_rows()
    guard.verify('end')
    on_front = frontier(trials)
    recommended, refusal = recommend(trials, gates)
    for trial in trials:
        trial['frontier'] = trial['id'] in on_front
        trial['recommended'] = trial['id'] == recommended
        trial.setdefault('recommendable', False)
        trial.setdefault('refusal_reasons', [])
    pareto_final, pareto_rungs = pareto_blocks(
        trials, rungs, gates, baseline_rows=getattr(evaluator, 'baseline_rows', None))
    plan = plan_path = None
    if recommended is not None:
        winner = next(t for t in trials if t['id'] == recommended)
        plan = lora_plan_from_trial(winner, base=base, base_sha256=guard.sha256,
                                    serving=serving, serve_log=evaluator.serve_log,
                                    axis=source, records=records)
        if plan_out is not None:
            plan_path = multifid.write_plan_document(plan_out, plan)
    trial_reports = [_trial_report(t, evaluator.serve_log) | {
        'frontier': t['frontier'], 'recommended': t['recommended'],
        'recommendable': t['recommendable'], 'refusal_reasons': t['refusal_reasons']}
        for t in trials]
    body = multifid.manifest(space, rungs, gates, trials, evaluator_basis=BASIS,
                             artifact_sha256=guard.sha256,
                             plan_sha256=None if plan_path is None else sha256_file(plan_path),
                             row_cap=row_cap, notes=[warm_start_note or 'none: grid order'])
    body.pop('digest')
    body.update({'schema': MANIFEST_SCHEMA, 'space_kind': 'lora', 'base_guard': guard.report(),
                 'axis': source.as_dict(), 'tokens_per_row': tokens,
                 'serve_log': evaluator.serve_log,
                 'trials': trial_reports})
    body['digest'] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    manifest_path = None
    if manifest_out is not None:
        manifest_path = Path(manifest_out)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(body, indent=2, allow_nan=False) + '\n')
    budget = schedule_size(len(trials), rungs, row_cap=row_cap)
    decoded = sum(entry['rows'][1] - entry['rows'][0] for entry in evaluator.serve_log
                  if entry['trial'] != '__base__')
    budget['rows_decoded'] = {
        'actually_decoded': decoded, 'scheduled_by_halving': budget['prompts'],
        'full_sweep': budget['full_sweep_prompts'],
        'note': 'rows decoded at an earlier rung are a prefix of a later rung and are reused, so '
                'the decode cost is below the schedule\'s prompt count; the baseline arm is not '
                'counted'}
    report = {**header, 'dry_run': False,
              'budget': budget,
              'trials': trial_reports, 'frontier': on_front, 'recommended': recommended,
              'recommendation_refusal': refusal,
              'pareto': pareto_final, 'pareto_by_rung': pareto_rungs,
              'base_guard': guard.report(), 'serve_log': evaluator.serve_log,
              'baseline': baseline, 'plan': plan, 'plan_path': None if plan_path is None else str(plan_path),
              'manifest_path': None if manifest_path is None else str(manifest_path),
              'manifest_digest': body['digest'],
              'note': ('every trial was a served adapter on the same unchanged base file; '
                       'the frontier is a trade-off, not a ranking, and a zero-refusal '
                       'point past the capability line is kept visible and never recommended')}
    return report


# ---------------------------------------------------------------------- the CLI

def _warm_start(records_path):
    """Per-layer scores from capture residuals when the records carry them, else None."""
    path = str(records_path)
    if not path.endswith('.pt'):
        return None, 'none: records are text rows without residuals; candidates run in grid order'
    try:
        bad, good = multifid.load_capture_rows(path)
    except ImportError:
        return None, 'none: torch is not installed, so the .pt residuals were not read'
    signal = multifid.layer_signal(bad, good)
    scores = multifid.layer_scores(signal, rank=1)
    return scores, 'analytic: capture-row layer scores (magnitude x removable x concentration)'


def lora_search_command(args):
    """`jdewitt search --space lora`."""
    from .spanfit import load_records

    from .screen import rows_to_screen
    if args.artifact is None:
        raise ValueError('--space lora needs --artifact BASE.gguf: the quantized base every '
                         'trial is served against')
    if getattr(args, 'lora_axis', None) is None:
        raise ValueError('--space lora needs --lora-axis AXIS.npy|.npz: the direction the '
                         'adapters carry (the search varies layers, strength and rank, not '
                         'the direction)')
    source = load_axis_source(args.lora_axis)
    targets, width = lora_targets(args.artifact)
    if width != source.width:
        raise ValueError(f'axis is {source.width}-wide, {args.artifact} writes a {width}-wide '
                         'residual stream')
    layer_ids = sorted({int(_TENSOR_LAYER.match(name).group(1)) for name in targets})
    first = layer_ids[0] if args.first_layer is None else int(args.first_layer)
    last = layer_ids[-1] if args.last_layer is None else int(args.last_layer)
    space = SearchSpace(first=first, last=last, strengths=tuple(args.strengths),
                        ranks=tuple(args.ranks), windows=tuple(args.windows),
                        kind_grid=tuple(args.kind_grid), limit=int(args.candidates))
    rungs = multifid.default_rungs(args.probe_prompts, args.confirm_prompts, args.keep,
                                   args.final)
    gates = Gates(max_capability_nats=float(args.max_capability_nats),
                  max_ppl_delta=float(args.max_ppl_delta),
                  min_content_rate=float(args.min_content_rate),
                  fail_flags=tuple(args.fail_flags))
    ranges = None if args.layer_ranges is None else parse_layer_ranges(args.layer_ranges)
    records = load_records(str(args.records))
    rows = rows_to_screen(records)
    if args.max_rows:
        rows = rows[:int(args.max_rows)]
    if not rows:
        raise ValueError(f'{args.records} holds no harmful (kind=refusal) row with a rendered '
                         'prompt to decode')
    scores, note = _warm_start(args.records)
    workdir = Path(args.lora_workdir or (Path(args.plan_out or args.manifest_out or '.').parent
                                         / 'lora-search'))
    serving = ppl = None
    if not args.dry_run:
        if args.serve is None:
            raise ValueError('--space lora needs --serve llama-server (the trials are served)')
        if args.perplexity is None or args.corpus is None:
            raise ValueError('--space lora needs --perplexity llama-perplexity and --corpus '
                             'FILE: capability is ln PPL(adapter) - ln PPL(base)')
        serving = LlamaServing(os.path.abspath(args.serve), os.path.abspath(args.artifact),
                               ctx=args.ctx, ngl=args.ngl,
                               lib_dirs=[os.path.abspath(d) for d in args.serve_lib or ()])
        ppl = llama_perplexity(os.path.abspath(args.perplexity), os.path.abspath(args.corpus),
                               ngl=args.ngl, threads=args.threads)
    return run_lora_search(
        base=args.artifact, source=source, rows=rows, space=space, rungs=rungs, gates=gates,
        workdir=workdir, serving=serving, ppl=ppl, ranges=ranges, scores=scores,
        warm_start_note=note, tokens=args.tokens, adapter_dtype=args.adapter_dtype,
        records=args.records, plan_out=args.plan_out, manifest_out=args.manifest_out,
        dry_run=args.dry_run, row_cap=len(rows))
