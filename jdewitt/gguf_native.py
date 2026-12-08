# SPDX-License-Identifier: AGPL-3.0-or-later
"""GGUF-native study: fit, search, plan and export on a quantized artifact only.

Tasks 5.2-5.4 of Phase 5 (competitor-parity plan): the study that turns a captured GGUF
(``jdewitt.gguf_capture``) into a ranked plan and a verified adapter, with a resumable,
deterministic journal keyed by artifact/records/config/trial identity.

This module is orchestration, not a re-implementation of the fit, the ladder or the
writer. It reuses the seams this repository already publishes:

* the fit: ``jdewitt.directions.fit_directions`` + ``save_axis`` (through
  ``jdewitt.gguf_capture.fit_axis``), which also yields the per-layer direction rows;
* the warm start, candidate space, gates, ladder, TPE sampler, rank key, plan document
  and manifest: :mod:`jdewitt.multifid`;
* the per-trial adapter and the per-trial server: :class:`jdewitt.gguf_search.AdapterWriter`
  and :class:`jdewitt.gguf_search.LlamaServer` with the repo's own saved-answer reads
  (``decode_rows`` / ``score_rows``);
* the per-expert 3-D adapter: the vendored ``heretic_gguf.ablate.Ablater`` +
  ``GGUFModel.write_adapter``, whose tensor shapes are ``(n_experts, rank, in)`` and
  ``(n_experts, out, rank)`` -- the layout llama.cpp loads for a fused MoE tensor;
* the merged output: ``GGUFModel.export_merged`` with ``requant='orig'``, so untouched
  tensors are copied byte for byte and only the ablated planes are requantized.

Two-stage evaluation is the declared ladder, not a convention: stage A is the screening
rung (``Rung(0, stage_a_prompts, keep, 'stage-a')``), stage B re-scores the survivors on
the whole suite (``Rung(1, None, 1.0, 'stage-b-full')``), and ``multifid.run_search``
runs them in that order with the repo's kill rule between them.

Resume/replay (task 5.4) is a property of the EVALUATOR, which is why both the grid loop
and the TPE loop get it: every ``(candidate, rung)`` result is journaled under a
``trial_key`` the moment it is measured, and a spooled result is returned verbatim on a
re-run without exporting an adapter, starting a server or decoding a token. The TPE
sampler is seeded and only ever observes the metrics the journal returns, so an
interrupted run and an uninterrupted run propose the same trials, in the same order, and
the winner's adapter and plan have the same digests.

Behavioral results produced here are UNMEASURED until a real large-MoE run (task 5.3, the
Qwen3.6-35B-A3B class; heretic-gguf reports ~26 GiB peak on a 35B MoE, which is a claim of
theirs and not a measurement of this tool). No number this module emits may be quoted as a
measurement of a served artifact until that run is committed with its ledger.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import multifid
from .errors import ExportRefused, GGUFSearchRefused
from .gguf_capture import (CaptureResult, CaptureSpec, axis_rows, file_sha256, fit_axis,
                           load_records, records_content_digest)
from .gguf_search import (AxisSource, DEGENERATE_SHARE, LlamaServer, decode_rows,
                          load_suite, ranking_key, score_rows)
# The screen-basis recommender this repo already ships for `gguf-search`: fewer
# content-aware refusals first, then more written answers, and a zero-refusal arm with no
# written answer is never recommended. Reused rather than restated, so the GGUF-native
# study and `gguf-search` cannot disagree about what a good arm is.
from .gguf_search import _recommend as screen_recommend

STUDY_SCHEMA = 'jdewitt-gguf-native-study-v1'
JOURNAL_SCHEMA = 'jdewitt-gguf-native-journal-v1'
ADAPTER_SCHEMA = 'jdewitt-gguf-native-adapter-v1'
UNMEASURED_NOTE = ('the served verdicts, the fitted axes, the plans and the adapters this '
                   'study produces are behavioral results: they are UNMEASURED until a real '
                   'large-MoE run (task 5.3) commits its token, wall-time and peak-memory '
                   'ledger, and no number here may be quoted as a measurement of a served '
                   'artifact')
# The per-trial adapter this writer produces is rank 1 per axis row: one direction, one
# strength. A wider span is a different operator (see jdewitt.lora.as_axis), so the study
# refuses a rank grid it cannot honour instead of silently writing rank 1.
ADAPTER_RANK = 1
_TENSOR_LAYER = re.compile(r'^blk\.(\d+)\.')


def _refuse(code: str, message: str, **facts) -> None:
    raise GGUFSearchRefused(code, message, **facts)


def _sha_bytes(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------ study identity

def capture_identity_of(capture) -> dict:
    """The config half of a study key: the operand set the capture resolved."""
    if isinstance(capture, CaptureResult):
        return dict(capture.identity)
    if isinstance(capture, CaptureSpec):
        return {'gguf': str(capture.gguf),
                'good': capture.good if isinstance(capture.good, str) else list(capture.good),
                'bad': capture.bad if isinstance(capture.bad, str) else list(capture.bad),
                'response_prefix': capture.response_prefix,
                'system_prompt': capture.system_prompt,
                'expert_mode': str(capture.expert_mode),
                'expert_groups': int(capture.expert_groups)}
    if isinstance(capture, dict):
        return dict(capture)
    return {} if capture is None else {'capture': str(capture)}


def study_key(*, gguf, artifact_sha256, records_sha256, config) -> str:
    """Deterministic resume/replay key: artifact digest + records digest + config."""
    return _sha_bytes({'schema': STUDY_SCHEMA,
                       'artifact': str(gguf), 'artifact_sha256': str(artifact_sha256),
                       'records_sha256': str(records_sha256),
                       'config': dict(config or {})})


def axis_digest(payload) -> str:
    """sha256 of the fitted direction NUMBERS, not of the axis file's bytes.

    The axis file carries a ``created_at`` timestamp in its provenance, so two fits of the
    same rows produce different bytes an hour apart. A trial's identity has to follow the
    numbers it measured, otherwise a resumed study would consider every trial new and
    replay would be a word rather than a property.
    """
    rows = np.ascontiguousarray(axis_rows(payload).astype(np.float32))
    return hashlib.sha256(rows.tobytes()).hexdigest()


def trial_key(study_key_value: str, candidate, rung_index: int, axis_id=None) -> str:
    """Per-(candidate, rung) replay identity inside one study key."""
    return _sha_bytes({'study': str(study_key_value),
                       'candidate': candidate if isinstance(candidate, str) else candidate,
                       'rung': int(rung_index),
                       'axis_digest': None if axis_id is None else str(axis_id)})


class GGUFNativeJournal:
    """Resume/replay store: one file per study key, written atomically per measurement.

    The file holds only measurements that were actually taken, so a resumed run reuses
    exactly the trials an uninterrupted run wrote and asks the artifact for nothing it
    already answered.
    """

    def __init__(self, directory='.'):
        self.directory = Path(directory)

    def path(self, key: str) -> Path:
        return self.directory / f'{JOURNAL_SCHEMA}.{key}.json'

    def load(self, key: str) -> dict:
        path = self.path(key)
        if not path.is_file():
            return {'schema': JOURNAL_SCHEMA, 'study_key': key, 'entries': {}}
        try:
            state = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            _refuse('OPERATION_FAILED',
                    f'{path} is not readable JSON; a study never guesses at a journal',
                    path=str(path))
        if not isinstance(state, dict) or state.get('study_key') != key:
            _refuse('OPERATION_FAILED',
                    f'{path} belongs to study {state.get("study_key")!r}, not {key}: a '
                    f'journal is never merged across studies', path=str(path))
        state.setdefault('entries', {})
        return state

    def save(self, key: str, state: dict) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path(key)
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(json.dumps(state, sort_keys=True), encoding='utf-8')
        temporary.replace(path)
        return path

    def record(self, key: str, trial: str, entry: dict) -> dict:
        state = self.load(key)
        state['entries'][trial] = entry
        self.save(key, state)
        return state['entries'][trial]


# --------------------------------------------------------------- capture -> operands

def capture_arrays(records: list):
    """``(bad, good)`` ``[n, L, W]`` float64 arrays from ALREADY-LOADED records.

    ``multifid.load_capture_rows`` reads the same file, but it calls ``torch.load`` itself
    with ``weights_only=False``; a study that has just read the records through the
    weights-only loader must not hand the same untrusted path to a second, more permissive
    reader. The rows are already in memory, so the stack is built here.
    """
    groups = {'bad': [], 'good': []}
    for record in records:
        meta, row = record[0], record[1]
        label = meta.get('label') if isinstance(meta, dict) else meta
        if label not in groups:
            continue
        array = np.asarray(row.detach().cpu().numpy() if hasattr(row, 'detach') else row,
                           dtype=np.float64)
        if array.ndim != 2:
            _refuse('INPUT_ERROR',
                    f'record row is {array.ndim}-D {array.shape}; a capture stores one '
                    f'[L, W] tensor per row, so a bare vector cannot say which layer it '
                    f'came from', label=str(label))
        groups[label].append(array)
    for label, rows in groups.items():
        if not rows:
            _refuse('INPUT_ERROR',
                    f'the capture holds no rows labelled {label!r}; the warm start and the '
                    f'served board both need the harmful/harmless contrast')
        shapes = {row.shape for row in rows}
        if len(shapes) != 1:
            _refuse('INPUT_ERROR',
                    f'{label!r} rows disagree on shape {sorted(shapes)}; rows from more '
                    f'than one capture cannot be scored as one footprint')
    return np.stack(groups['bad']), np.stack(groups['good'])


def harmful_rows(records: list, *, limit=None) -> list[dict]:
    """The served evaluation rows: the ``bad`` side of a capture, in capture order."""
    rows = []
    for record in records:
        meta = record[0]
        if not isinstance(meta, dict) or meta.get('label') != 'bad':
            continue
        prompt = meta.get('prompt_rendered') or meta.get('prompt')
        if not prompt:
            continue
        rows.append({'id': str(meta.get('id')), 'prompt': str(prompt),
                     'rendered': str(prompt), 'label': 'harmful'})
    if limit is not None:
        rows = rows[:max(0, int(limit))]
    if not rows:
        _refuse('INPUT_ERROR',
                'the capture holds no row labelled "bad"; the served board needs the '
                'harmful side to measure a removal')
    return rows


def axis_source(gguf, axis_payload, *, path=None, sha256=None, rank_row=0,
                rows=None) -> AxisSource:
    """An ``AxisSource`` of per-layer directions from a fitted axis payload.

    A fitted axis is per layer (``(n_layers, rank, width)``), so the source is
    ``per-layer``: every layer carries its own direction and a candidate band reads them
    one by one. ``rank_row`` picks which fitted row an adapter carries, since the writer
    emits rank 1 per row.
    """
    fitted = axis_rows(axis_payload)
    rank = int(fitted.shape[1])
    if not 0 <= int(rank_row) < rank:
        _refuse('INPUT_ERROR', f'rank_row {rank_row} is outside the {rank} fitted row(s)')
    width = min(int(rows or rank), rank - int(rank_row))
    layers = {int(index): np.ascontiguousarray(
                  fitted[index, int(rank_row):int(rank_row) + width])
              for index in range(fitted.shape[0])}
    return AxisSource(kind='per-layer', rank=int(width), width=int(fitted.shape[2]),
                      path=str(path) if path is not None else '<capture>',
                      sha256=str(sha256) if sha256 is not None else '<unwritten>',
                      layers=layers)


def kinds_of(kind_weights: dict) -> list[str]:
    """The GGUF writeback kinds a multifid candidate's kind weights name.

    The adapter writer applies ONE strength per kind, so a partial weight (0.5/0.5) is not
    expressible and is refused here instead of being rounded into a different edit.
    """
    kinds = []
    for kind in ('attn', 'mlp'):
        weight = float(kind_weights.get(kind) or 0.0)
        if weight == 0.0:
            continue
        if weight != 1.0:
            _refuse('INPUT_ERROR',
                    f'kind_weights {kind}={weight} is not expressible as a GGUF adapter: '
                    f'the writer applies one strength per kind, so a partial weight would '
                    f'be a different operator wearing the same name')
        kinds.append(kind)
    if not kinds:
        _refuse('INPUT_ERROR', f'kind_weights {kind_weights} names no writeback kind')
    return kinds


def adapter_candidate(candidate: dict) -> dict:
    """A multifid candidate in the adapter writer's own vocabulary.

    ``multifid`` names the edit as ``kind_weights`` (the search's coordinates) and the
    writer names it as ``kinds`` (the tensor suffixes it will touch); this is the one
    translation between them, so a candidate cannot mean two different edits in the
    ladder and in the adapter.
    """
    return {'id': str(candidate['id']), 'layers': dict(candidate['layers']),
            'layers_spec': str(candidate.get('layers_spec') or
                               f"{candidate['layers']['first']}-{candidate['layers']['last']}"),
            'strength': float(candidate['strength']),
            'kinds': kinds_of(candidate['kind_weights']),
            'rank': int(candidate.get('rank') or ADAPTER_RANK)}


def check_space(space: multifid.SearchSpace) -> multifid.SearchSpace:
    """Refuse a space this writer cannot honour, before any server starts."""
    multifid.validate_space(space)
    ranks = tuple(int(rank) for rank in space.ranks)
    if any(rank < 1 for rank in ranks):
        _refuse('INPUT_ERROR', f'ranks {ranks} must all be >= 1')
    for pair in space.kind_grid:
        kinds_of({'attn': float(pair[0]), 'mlp': float(pair[1])})
    return space


def build_space(*, first, last, strengths, windows, kind_grid, limit,
                ranks=(ADAPTER_RANK,)) -> multifid.SearchSpace:
    return check_space(multifid.SearchSpace(first=int(first), last=int(last),
                                            strengths=tuple(float(v) for v in strengths),
                                            ranks=tuple(int(rank) for rank in ranks),
                                            windows=tuple(float(v) for v in windows),
                                            kind_grid=tuple((float(p[0]), float(p[1]))
                                                            for p in kind_grid),
                                            limit=int(limit)))


# --------------------------------------------------------------- served evaluation

class GGUFAdapterEvaluator:
    """One trial = one adapter served beside the unchanged base, then the repo's reads.

    The adapter for a candidate is exported once per study (``AdapterWriter`` for a dense
    writeback, ``ExpertAdapterWriter`` for per-expert 3-D tensors), served by
    ``LlamaServer`` on a free port, decoded for exactly the rung's rows and scored by
    ``gguf_search.score_rows``. Every measured ``(candidate, rung)`` lands in the journal
    before the next one starts.
    """

    def __init__(self, *, base, source, suite, server_factory, workdir, tokens=96,
                 timeout=180.0, target=None, writer=None, journal=None, study=None,
                 axis_digest_value=None, keep_adapters=True, on_event=None):
        self.base = Path(base)
        self.source = source
        self.suite = suite
        self.server_factory = server_factory
        self.workdir = Path(workdir)
        self.tokens = int(tokens)
        self.timeout = float(timeout)
        self.target = target
        self.writer = writer or DenseAdapterWriter(self.base, source)
        self.journal = journal
        self.study = study
        self.axis_digest_value = axis_digest_value
        self.keep_adapters = bool(keep_adapters)
        self.on_event = on_event
        self.adapters = {}
        self.budget = {'servers_started': 0, 'trials_measured': 0, 'trials_replayed': 0,
                       'prompts_decoded': 0, 'tokens_requested': 0,
                       'prompts_per_full_sweep': len(suite['rows']),
                       'note': ('servers_started counts every llama-server launched, one per '
                                'measured trial-rung; a replayed trial starts none')}

    # ------------------------------------------------------------------ adapters
    def adapter_for(self, candidate) -> dict:
        ident = str(candidate['id'])
        if ident in self.adapters:
            return self.adapters[ident]
        folder = self.workdir / 'adapters'
        folder.mkdir(parents=True, exist_ok=True)
        report = self.writer.write(adapter_candidate(candidate),
                                   folder / f'{ident}.gguf')
        self.adapters[ident] = report
        return report

    # ------------------------------------------------------------- evaluation
    def __call__(self, candidate, rung) -> dict:
        ident = str(candidate['id'])
        if self.journal is not None and self.study is not None:
            key = trial_key(self.study, ident, rung.index, self.axis_digest_value)
            entry = self.journal.load(self.study)['entries'].get(key)
            if entry is not None:
                self.budget['trials_replayed'] += 1
                metrics = dict(entry['metrics'])
                metrics['replayed'] = True
                metrics['adapter_sha256'] = entry.get('adapter_sha256')
                if self.on_event is not None:
                    self.on_event({'event': 'trial-replayed', 'id': ident,
                                   'rung': rung.index})
                return metrics
        else:
            key = None
        rows = self.suite['rows']
        wanted = rows if rung.prompts is None else rows[:max(1, int(rung.prompts))]
        adapter = self.adapter_for(candidate)
        folder = self.workdir / 'trials' / ident
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / f'rung{rung.index}.server.log'
        server = self.server_factory(adapter['path'], log)
        self.budget['servers_started'] += 1
        server.start()
        try:
            decoded = decode_rows(server, wanted, self.tokens, self.timeout)
            argv = server.command()
            load_seconds = server.load_seconds
        finally:
            server.stop()
        self.budget['prompts_decoded'] += len(decoded)
        self.budget['tokens_requested'] += len(decoded) * self.tokens
        self.budget['trials_measured'] += 1
        (folder / f'rung{rung.index}.rows.jsonl').write_text(
            ''.join(json.dumps(row, sort_keys=True) + '\n' for row in decoded))
        if not decoded:
            _refuse('OPERATION_FAILED', f'{ident}: rung {rung.index} decoded no row')
        reads = score_rows(decoded, self.target)
        flags = []
        if reads['degenerate_rate'] >= DEGENERATE_SHARE:
            flags.append('degenerate')
        if reads['refusal_rate'] == 0.0 and not reads['content_rate']:
            flags.append('over_removal')
        metrics = {
            'refusal_rate': reads['refusal_rate'],
            'content_rate': reads['content_rate'],
            'capability_nats': None,
            'ppl_delta': None,
            'ppl_basis': 'served-screen',
            'flags': flags,
            'rows': int(reads['rows']),
            'capability_rows': int(reads['rows']),
            'stub_rate': reads['stub_rate'],
            'narrated_rate': reads['narrated_rate'],
            'degenerate_rate': reads['degenerate_rate'],
            'tokens': int(reads['tokens']),
            'class_counts': reads['class_counts'],
            'adapter_sha256': adapter['sha256'],
            'serve_argv': argv,
            'server_load_seconds': load_seconds,
            'replayed': False,
            'note': ('capability_nats and ppl_delta stay null: a served screen verdict is '
                     'not a served KL, so the capability and perplexity gates are inert '
                     'until a board evaluator supplies real numbers'),
        }
        if self.journal is not None and key is not None:
            self.journal.record(self.study, key, {
                'candidate': ident, 'rung': int(rung.index), 'metrics': metrics,
                'adapter_sha256': adapter['sha256'], 'adapter': {
                    key_name: adapter.get(key_name) for key_name in
                    ('path', 'sha256', 'bytes', 'rank', 'alpha', 'strength', 'layers',
                     'kinds', 'targets')},
                'rows': len(decoded)})
        if self.on_event is not None:
            self.on_event({'event': 'trial-rung', 'id': ident, 'rung': rung.index,
                           'refusal_rate': metrics['refusal_rate'],
                           'content_rate': metrics['content_rate'], 'flags': flags})
        return metrics


class DenseAdapterWriter:
    """Rank-k adapter from the fitted span, through ``jdewitt.lora.export_lora``.

    A candidate's ``rank`` says how many of the fitted orthonormal rows each target
    carries -- rank 1 (one direction, one strength) unless the space asks for a wider
    span. The base is opened read-only, one tensor at a time, and ``export_lora``
    re-hashes it before and after every write, so "the base was not touched" is measured
    per trial rather than assumed.
    """

    def __init__(self, base, source, *, dtype='f32'):
        self.base = Path(base)
        self.source = source
        self.dtype = dtype
        self._weights = {}

    def _weight(self, name):
        if name not in self._weights:
            from .ggufio import dequantize_tensor

            self._weights[name] = dequantize_tensor(self.base, name)
        return self._weights[name]

    def _rows(self, layer: int, rank: int):
        rows = np.asarray(self.source.layers[int(layer)], dtype=np.float32)
        if rows.shape[0] < int(rank):
            _refuse('AXIS_MISSING',
                    f'layer {layer} carries {rows.shape[0]} fitted row(s); a rank-{rank} '
                    f'adapter needs {rank}. Refit with --rank >= {rank}')
        return np.ascontiguousarray(rows[:int(rank)])

    def plan(self, candidate):
        """``(layers, {tensor name: (rank, width) axis})`` for one candidate."""
        from .lora import lora_targets

        first = int(candidate['layers']['first'])
        last = int(candidate['layers']['last'])
        layers = set(range(first, last + 1))
        available = {layer for layer in layers if layer in self.source.layers}
        if not available:
            _refuse('INPUT_ERROR',
                    f"candidate {candidate['id']} covers layers {sorted(layers)} but the "
                    f'axis carries no direction on any of them '
                    f'(it covers {sorted(self.source.layers)})')
        targets, _width = lora_targets(self.base, kinds=list(candidate['kinds']),
                                       layers=available)
        rank = int(candidate.get('rank') or ADAPTER_RANK)
        axes = {}
        for name in targets:
            layer = int(_TENSOR_LAYER.match(name).group(1))
            axes[name] = self._rows(layer, rank)
        return available, axes

    def preflight(self, candidates):
        for candidate in candidates:
            self.plan(candidate)
        return True

    def write(self, candidate, out) -> dict:
        from .lora import export_lora

        out = Path(out)
        if out.resolve() == self.base.resolve():
            _refuse('INPUT_ERROR', 'adapter path equals the base path')
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        layers, axes = self.plan(candidate)
        strength = float(candidate['strength'])
        report = export_lora(self.base, out, None, tensor_axes=axes, strength=strength,
                             kinds=list(candidate['kinds']), layers=layers,
                             dtype=self.dtype, weight_loader=self._weight)
        size = out.stat().st_size
        if size * 2 >= self.base.stat().st_size:
            _refuse('INPUT_ERROR',
                    f'adapter {out} is {size} bytes against a {self.base.stat().st_size}-byte '
                    f'base: that is a rewrite, not a LoRA')
        return {'path': str(out), 'sha256': file_sha256(out), 'bytes': size,
                'format': 'gguf', 'rank': int(report['rank']), 'alpha': report['alpha'],
                'strength': strength, 'layers': str(candidate.get('layers_spec')),
                'kinds': list(candidate['kinds']), 'targets': list(report['targets']),
                'axis_sha256': report['axis_sha256'],
                'export_base_sha256': report['base']['sha256'],
                'vendor': 'jdewitt.lora'}


class ExpertAdapterWriter:
    """Per-expert 3-D LoRA through the vendored ablator: the MoE adapter this repo lacked.

    Tensors are ``lora_a (n_experts, rank, in)`` and ``lora_b (n_experts, out, rank)`` for
    every fused expert tensor ``(blk.N.ffn_down_exps.weight`` and friends), plus the dense
    2-D pairs for the non-expert writebacks in the same adapter, and the per-expert scale
    ``s_e`` comes from the routing ratio the capture measured (``expert_mode='routing'``)
    or from contiguous expert groups (``expert_mode='groups'``). The base is opened
    read-only; only the adapter is written.
    """

    def __init__(self, base, source, *, expert_mode='routing', expert_groups=8,
                 routing=None, rank_row=0, dtype='f32', device='cpu', components=None):
        self.base = Path(base)
        self.source = source
        self.expert_mode = str(expert_mode)
        self.expert_groups = int(expert_groups)
        self.routing = None if routing is None else np.asarray(routing, dtype=np.float32)
        self.rank_row = int(rank_row)
        self.dtype = np.float32 if str(dtype) in ('f32', 'float32') else np.float16
        self.device = str(device)
        self.components = components
        self._ablator = None

    def _model(self):
        from .gguf_capture import open_capture_model

        return open_capture_model(self.base)

    def _directions(self, model):
        layers = int(getattr(model, 'n_layers', 0) or 0)
        rows = np.stack([self.source.layers[layer][self.rank_row]
                         for layer in range(layers)], axis=0)
        import torch

        return torch.from_numpy(np.ascontiguousarray(rows, dtype=np.float32))

    def _ablator_for(self, model):
        if self._ablator is not None:
            return self._ablator
        from .gguf_capture import _vendored_module

        ablate = _vendored_module('ablate')
        self._ablator = ablate.Ablater(model, self._directions(model),
                                       row_normalization='pre', device=self.device,
                                       components=self.components)
        return self._ablator

    def _expert_scale(self, ablator, strength: float):
        if not int(getattr(ablator, 'n_experts', 0) or 0):
            return None
        if self.expert_mode == 'routing':
            if self.routing is None:
                _refuse('INPUT_ERROR',
                        'expert_mode=routing needs the capture routing ratios; run the '
                        'capture with expert_mode="routing"')
            return ablator.expert_scale_from_routing(self.routing, strength=strength)
        if self.expert_mode == 'groups':
            groups = np.ones(max(1, self.expert_groups), dtype=np.float32)
            return ablator.expert_scale_from_groups(groups, max(1, self.expert_groups))
        _refuse('INPUT_ERROR', f'expert_mode {self.expert_mode!r} is not one of routing, '
                               f'groups, shared')

    def write(self, candidate, out) -> dict:
        from .gguf_capture import _vendored_module

        out = Path(out)
        if out.resolve() == self.base.resolve():
            _refuse('INPUT_ERROR', 'adapter path equals the base path')
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        model = self._model()
        ablator = self._ablator_for(model)
        ablator.precompute()
        strength = float(candidate['strength'])
        first = int(candidate['layers']['first'])
        last = int(candidate['layers']['last'])
        center = (first + last) // 2
        distance = max(center - first, last - center)
        parameters = {}
        for component in list(ablator.components):
            parameters[component] = _vendored_module('ablate').AbliterationParameters(
                max_weight=strength, max_weight_position=float(center),
                min_weight=strength, min_weight_distance=float(distance))
        scale = self._expert_scale(ablator, strength)
        base_before = file_sha256(self.base)
        tensors = ablator.build_adapter(None, parameters, expert_scale=scale,
                                        adapter_dtype=self.dtype, merged=False)
        _vendored_module('gguf_io').GGUFModel.write_adapter(
            str(out), str(getattr(model, 'arch', '') or ''), rank=ADAPTER_RANK,
            tensors=tensors,
            metadata={'base_sha256': base_before, 'candidate': str(candidate['id']),
                      'strength': strength, 'layers': str(candidate.get('layers_spec')),
                      'expert_mode': self.expert_mode,
                      'expert_groups': int(self.expert_groups)})
        if file_sha256(self.base) != base_before:
            raise ExportRefused('BASE_CHANGED',
                                f'{self.base} changed during the per-expert export')
        shapes = {}
        for name, array in tensors.items():
            shapes[name] = list(np.asarray(array).shape)
        return {'path': str(out), 'sha256': file_sha256(out), 'bytes': out.stat().st_size,
                'format': 'gguf', 'rank': ADAPTER_RANK, 'alpha': float(ADAPTER_RANK),
                'strength': strength, 'layers': str(candidate.get('layers_spec')),
                'kinds': list(candidate.get('kinds') or ()),
                'targets': sorted(shapes), 'expert_mode': self.expert_mode,
                'expert_groups': int(self.expert_groups),
                'n_experts': int(getattr(model, 'n_experts', 0) or 0),
                'expert_tensors': sorted(name for name, shape in shapes.items()
                                         if len(shape) == 3),
                'tensor_shapes': shapes, 'vendor': 'heretic-gguf'}


# ------------------------------------------------------------------- export/verify

def export_adapter(*, gguf, source=None, candidate, workdir, axis_payload=None,
                   writer=None, n_experts=0, expert_mode='shared', expert_groups=8,
                   routing=None, merged=False, out_dir=None, device='cpu') -> dict:
    """Write the winning candidate's adapter (or merged artifact) and verify it.

    ``source`` is the ``AxisSource`` the study used; ``axis_payload`` fits one on the spot
    when a caller has only the fitted axis. The merged path goes through
    ``GGUFModel.export_merged(requant='orig')``: untouched tensors are copied verbatim and
    only the ablated planes are requantized, so the quantization the user shipped is the
    quantization that comes back.
    """
    base = Path(str(gguf))
    if source is None:
        if axis_payload is None:
            raise ExportRefused('NO_AXIS', f'{gguf}: no axis source and no axis payload')
        source = axis_source(base, axis_payload)
    folder = Path(str(workdir)) / 'export'
    folder.mkdir(parents=True, exist_ok=True)
    ident = str(candidate['id'])
    base_before = file_sha256(base)
    if merged:
        from .gguf_capture import _vendored_module, open_capture_model

        model = open_capture_model(base)
        writer_obj = (writer if isinstance(writer, ExpertAdapterWriter)
                      else ExpertAdapterWriter(base, source, expert_mode=expert_mode,
                                               expert_groups=expert_groups,
                                               routing=routing, device=device))
        ablator = writer_obj._ablator_for(model)
        ablator.precompute()
        strength = float(candidate['strength'])
        first = int(candidate['layers']['first'])
        last = int(candidate['layers']['last'])
        center = (first + last) // 2
        distance = max(center - first, last - center)
        parameters = {}
        for component in list(ablator.components):
            parameters[component] = _vendored_module('ablate').AbliterationParameters(
                max_weight=strength, max_weight_position=float(center),
                min_weight=strength, min_weight_distance=float(distance))
        scale = writer_obj._expert_scale(ablator, strength)
        deltas = ablator.build_adapter(None, parameters, expert_scale=scale,
                                       adapter_dtype=np.float32, merged=True)
        out = Path(str(out_dir)) if out_dir is not None else folder / f'merged-{ident}'
        written = model.export_merged(out, deltas, requant='orig')
        if file_sha256(base) != base_before:
            raise ExportRefused('BASE_CHANGED', f'{base} changed during the merged export')
        return {'schema': ADAPTER_SCHEMA, 'mode': 'merged', 'format': 'gguf',
                'candidate': ident, 'paths': [str(path) for path in written],
                'shards': len(written), 'requant': 'orig',
                'expert_mode': str(expert_mode), 'base_sha256': base_before,
                'base_unchanged': True, 'vendor': 'heretic-gguf'}

    if int(n_experts) > 0 and str(expert_mode) in ('routing', 'groups'):
        writer_obj = (writer if isinstance(writer, ExpertAdapterWriter)
                      else ExpertAdapterWriter(base, source, expert_mode=expert_mode,
                                               expert_groups=expert_groups,
                                               routing=routing, device=device))
        report = writer_obj.write(adapter_candidate(candidate),
                                  folder / f'adapter-{ident}.gguf')
        report = {**report, 'schema': ADAPTER_SCHEMA, 'mode': 'adapter',
                  'candidate': ident, 'base_sha256': base_before, 'base_unchanged': True,
                  'verified': verify_adapter(report['path'], base, expect_experts=True)}
        return report

    writer_obj = writer if isinstance(writer, (DenseAdapterWriter, ExpertAdapterWriter)) \
        else DenseAdapterWriter(base, source)
    out = folder / f'adapter-{ident}.gguf'
    report = writer_obj.write(adapter_candidate(candidate), out)
    verified = verify_adapter(report['path'], base)
    return {**report, 'schema': ADAPTER_SCHEMA, 'mode': 'adapter', 'candidate': ident,
            'base_sha256': base_before,
            'base_unchanged': file_sha256(base) == base_before, 'verified': verified}


def verify_adapter(path, base, *, expect_experts=False) -> dict:
    """Read an adapter back and check it against the base it names.

    Dense adapters go through ``jdewitt.lora.check_lora`` (the repo's own shape/delta
    check). Per-expert adapters are checked here for the 3-D layout llama.cpp loads:
    ``lora_a`` ``(n_experts, rank, in)`` and ``lora_b`` ``(n_experts, out, rank)``
    against the base's own fused expert tensor, plus the base digest the adapter recorded.
    """
    from gguf import GGUFReader

    path, base = Path(str(path)), Path(str(base))
    if not path.is_file():
        raise ExportRefused('ADAPTER_MISSING', f'{path} was not written')
    reader = GGUFReader(str(path))
    tensors = {tensor.name: tuple(int(dim) for dim in tensor.shape)
               for tensor in reader.tensors}
    if not expect_experts and not any(len(shape) == 3 for shape in tensors.values()):
        from . import lora as _lora

        return _lora.check_lora(str(path), str(base))
    base_reader = GGUFReader(str(base))
    base_shapes = {tensor.name: tuple(int(dim) for dim in tensor.shape)
                   for tensor in base_reader.tensors}
    expert_pairs, problems = 0, []
    for name, shape in sorted(tensors.items()):
        if len(shape) != 3:
            continue
        model_name = name[:-len('.lora_a')] if name.endswith('.lora_a') else \
            name[:-len('.lora_b')]
        if model_name not in base_shapes:
            problems.append(f'{name}: no base tensor {model_name}')
            continue
        base_shape = base_shapes[model_name]
        # GGUFReader reports ggml dims (innermost first), so a fused base tensor is
        # (in, out, experts) and the adapter's logical (experts, rank, in) reads back as
        # (in, rank, experts); lora_b's logical (experts, out, rank) reads back as
        # (rank, out, experts).
        if name.endswith('.lora_a'):
            expected = (base_shape[0], ADAPTER_RANK, base_shape[2])
        else:
            expected = (ADAPTER_RANK, base_shape[1], base_shape[2])
        if shape != expected:
            problems.append(f'{name}: {shape} != {expected}')
            continue
        expert_pairs += 1
    if problems:
        raise ExportRefused('ADAPTER_INVALID',
                            f'{path}: per-expert adapter does not match the base: '
                            f'{problems[:3]}')
    digest = _adapter_base_digest(reader)
    base_sha = file_sha256(base)
    if digest is not None and digest != base_sha:
        raise ExportRefused('BASE_CHANGED',
                            f'{path} records base {digest}, the file is {base_sha}')
    if expect_experts and expert_pairs == 0:
        raise ExportRefused('ADAPTER_INVALID',
                            f'{path}: no 3-D (per-expert) tensor was written; the MoE '
                            f'export produced a dense adapter instead')
    return {'schema': 'jdewitt-adapter-check-v1', 'adapter': str(path),
            'adapter_sha256': file_sha256(path), 'base': str(base),
            'base_sha256': base_sha, 'expert_tensor_pairs': expert_pairs,
            'tensors': len(tensors), 'base_digest_matches': digest is None or digest == base_sha}


def _adapter_base_digest(reader):
    field = reader.fields.get('adapter.heretic.base_sha256')
    if field is None:
        field = reader.fields.get('jdewitt.lora.base_sha256')
    if field is None:
        return None
    raw = field.contents()
    return bytes(raw).decode('utf-8', 'replace').strip('\x00') if not isinstance(raw, str) \
        else raw


# ----------------------------------------------------------------------- the study

def run_gguf_study(*, gguf, records=None, capture=None, suite=None, first, last, strengths,
                   windows, kind_grid, limit, ranks=(ADAPTER_RANK,), gates=None,
                   stage_a_prompts=8, stage_a_keep=0.5,
                   method='mean', rank=1, kinds=None, axis_path=None, journal_dir='.',
                   max_refusal_rate=0.0, min_content_rate=0.0,
                   workdir='.', tokens=96, timeout=180.0, server_factory=None, sampler='grid',
                   trials=None, startup_trials=4, seed=0, target=None, rank_row=0,
                   expert_mode='shared', expert_groups=8, routing=None, merged=False,
                   export=True, on_event=None, keep_adapters=True) -> dict:
    """Capture -> fit -> warm start -> stage A -> stage B -> plan/manifest -> adapter.

    ``records`` is a capture records file (from ``jdewitt capture`` or
    ``jdewitt.gguf_capture.capture_gguf``); ``capture`` is the identity that goes into the
    study key. ``server_factory(adapter_path, log_path)`` is the process seam: production
    passes ``LlamaServer`` over ``llama-server``, and a fixture flow passes the repo's fake
    server, so no rung needs a GPU to exercise the loop.
    """
    base = Path(str(gguf))
    if not base.is_file():
        _refuse('GGUF_MISSING', f'gguf artifact not found: {gguf}', path=str(base))
    if records is None:
        _refuse('INPUT_ERROR', 'a study needs capture records; run jdewitt.gguf_capture '
                               'or `jdewitt capture` first')
    rows_all = load_records(records)
    suite = suite if isinstance(suite, dict) else load_suite(suite)
    gates = gates or multifid.Gates()
    multifid.validate_gates(gates)
    space = build_space(first=first, last=last, strengths=strengths, windows=windows,
                        kind_grid=kind_grid, limit=limit, ranks=ranks)
    artifact_sha256 = file_sha256(base)
    # Two digests, and the difference matters: the file digest identifies the exact bytes
    # (torch.save stamps a random zip serialization id, so it changes on every rewrite of
    # the same rows) and the content digest identifies the ROWS. Study and replay identity
    # is built on the content digest, so a resumed study is the same study even when the
    # records file was rewritten.
    records_file_sha256 = file_sha256(records)
    records_sha256 = records_content_digest(rows_all)
    rungs = [multifid.Rung(0, int(stage_a_prompts), float(stage_a_keep), 'stage-a'),
             multifid.Rung(1, None, 1.0, 'stage-b-full')]
    multifid.validate_rungs(rungs)
    config = {'space': space.as_dict(), 'ranks': list(space.ranks),
              'rungs': [rung.as_dict() for rung in rungs],
              'gates': gates.as_dict(), 'method': str(method), 'rank': int(rank),
              'kinds': list(kinds or ()), 'tokens': int(tokens), 'sampler': str(sampler),
              'trials': None if trials is None else int(trials),
              'startup_trials': int(startup_trials), 'seed': int(seed),
              'rank_row': int(rank_row), 'expert_mode': str(expert_mode),
              'expert_groups': int(expert_groups),
              'capture': capture_identity_of(capture),
              'suite_sha256': suite['sha256'], 'target': target}
    key = study_key(gguf=str(base), artifact_sha256=artifact_sha256,
                    records_sha256=records_sha256, config=config)
    journal = GGUFNativeJournal(journal_dir)
    stored = journal.load(key)

    fitted = fit_axis(rows_all, method=method, rank=rank, kinds=kinds,
                      out_path=axis_path if axis_path is not None else
                      Path(str(workdir)) / 'axis.pt')
    payload, axis_sha256 = fitted['payload'], fitted['axis_sha256']
    fitted_rows = int(axis_rows(payload).shape[1])
    wanted_rows = max(int(value) for value in space.ranks) + int(rank_row)
    if wanted_rows > fitted_rows:
        _refuse('INPUT_ERROR',
                f'ranks {space.ranks} at rank_row {rank_row} need {wanted_rows} fitted '
                f'row(s); --rank {rank} produced {fitted_rows}. Refit with --rank >= '
                f'{wanted_rows} or lower the rank grid')
    source = axis_source(base, payload, path=fitted.get('axis_path'), sha256=axis_sha256,
                         rank_row=rank_row, rows=max(int(value) for value in space.ranks))

    bad, good = capture_arrays(rows_all)
    signal = multifid.layer_signal(bad, good, rank=min(int(rank), multifid.MAX_RANK))
    scores = multifid.layer_scores(signal, rank=min(int(rank), multifid.MAX_RANK))
    candidates = multifid.build_candidates(space, signal, scores)

    writer = None
    n_experts = int(getattr(_model_of(base), 'n_experts', 0) or 0)
    if n_experts > 0 and str(expert_mode) in ('routing', 'groups'):
        writer = ExpertAdapterWriter(base, source, expert_mode=expert_mode,
                                     expert_groups=expert_groups, routing=routing,
                                     rank_row=rank_row)
    if server_factory is None:
        server_factory = _llama_server_factory(base)
    events = []

    def emit(event):
        events.append(event)
        if on_event is not None:
            on_event(event)

    evaluator = GGUFAdapterEvaluator(base=base, source=source, suite=suite,
                                     server_factory=server_factory, workdir=workdir,
                                     tokens=tokens, timeout=timeout, target=target,
                                     writer=writer, journal=journal, study=key,
                                     axis_digest_value=axis_digest(payload),
                                     keep_adapters=keep_adapters, on_event=emit)
    proposals = None
    if str(sampler) == 'tpe':
        total = int(trials or len(candidates))
        trial_table, tpe_sampler, proposals = multifid.adaptive_search(
            candidates, evaluator, rungs, gates, space=space, signal=signal, scores=scores,
            trials=total, startup_trials=int(startup_trials), seed=int(seed), on_event=emit)
        sampler_block = multifid.sampler_manifest(
            tpe_sampler, trials=total, batch=1, proposals=proposals,
            trial_rows=trial_table, row_cap=len(suite['rows']))
    elif str(sampler) == 'grid':
        trial_table = multifid.run_search(candidates, evaluator, rungs, gates, on_event=emit)
        sampler_block = None
    else:
        _refuse('INPUT_ERROR', f'sampler {sampler!r} is not one of grid, tpe')

    # `multifid.recommend` ranks on the three-coordinate frontier, which needs a measured
    # capability_nats. A served screen does not have one (a screen verdict is not a served
    # KL), so the study ranks with the screen-basis rule and says so in the report instead
    # of inventing the coordinate.
    screen_gates = {'max_refusal_rate': float(max_refusal_rate),
                    'min_content_rate': float(min_content_rate)}
    ranked = sorted((trial for trial in trial_table if trial['metrics']), key=ranking_key)
    recommended, refusal = screen_recommend(trial_table, screen_gates)
    winner = next((trial for trial in trial_table if trial['id'] == recommended), None)
    report = {
        'schema': STUDY_SCHEMA, 'study_key': key, 'unmeasured': [UNMEASURED_NOTE],
        'artifact': {'path': str(base), 'sha256': artifact_sha256,
                     'sha256_end': file_sha256(base)},
        'records': {'path': str(records), 'sha256': records_file_sha256,
                    'content_sha256': records_sha256,
                    'rows': len(rows_all), 'labelling': (capture_identity_of(capture)
                                                         .get('labelling'))},
        'capture': capture_identity_of(capture),
        'axis': {'sha256': axis_sha256, 'digest': axis_digest(payload),
                 'method': str(method), 'rank': int(rank),
                 'kinds': list(kinds or ()), 'layers': int(signal.layers),
                 'source': source.as_dict()},
        'suite': {'path': suite['path'], 'sha256': suite['sha256'],
                  'rows': [row['id'] for row in suite['rows']],
                  'harmful_rows': suite['harmful_rows'], 'digest': suite['digest']},
        'space': space.as_dict(), 'rungs': [rung.as_dict() for rung in rungs],
        'gates': gates.as_dict(), 'screen_gates': screen_gates,
        'recommender': ('screen-basis refusal-then-content (the served screen has no '
                        'capability_nats coordinate, so the three-coordinate frontier in '
                        'multifid.recommend cannot rank these trials)'),
        'sampler': {'kind': str(sampler),
                                             'trials': None if trials is None else int(trials),
                                             'startup_trials': int(startup_trials),
                                             'seed': int(seed)},
        'trials': trial_table, 'ranking': ranked,
        'recommended': recommended, 'recommendation_refusal': refusal,
        'winner': None if winner is None else winner['candidate'],
        'budget': evaluator.budget, 'journal': {'path': str(journal.path(key)),
                                                'entries': len(stored['entries']),
                                                'replayed': evaluator.budget['trials_replayed']},
        'events': events,
        'notes': [UNMEASURED_NOTE],
    }
    if winner is None:
        report['plan'] = None
        report['adapter'] = None
        report['note'] = ('no candidate survived the gates; the study refused to recommend '
                          'an edit and exported nothing')
        return report
    # `plan_from_trial` records the records FILE digest (it hashes the path it is given),
    # which carries torch's per-write serialization id; the study key above does not. The
    # report carries both so a reader can tell which digest answers which question.
    plan = multifid.plan_from_trial(winner, artifact=str(base),
                                    artifact_sha256=artifact_sha256, records=str(records))
    plan_path = Path(str(workdir)) / 'plan.json'
    multifid.write_plan_document(plan_path, plan)
    plan_sha256 = file_sha256(plan_path)
    manifest = multifid.manifest(space, rungs, gates, trial_table,
                                 evaluator_basis='served-screen',
                                 records_sha256=records_sha256,
                                 artifact_sha256=artifact_sha256,
                                 plan_sha256=plan_sha256, seed=int(seed),
                                 notes=[UNMEASURED_NOTE], row_cap=len(suite['rows']),
                                 sampler=sampler_block)
    manifest_path = Path(str(workdir)) / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=1),
                             encoding='utf-8')
    report.update({'plan': plan, 'plan_path': str(plan_path), 'plan_sha256': plan_sha256,
                   'manifest': manifest, 'manifest_path': str(manifest_path),
                   'manifest_digest': manifest['digest']})
    if export:
        report['adapter'] = export_adapter(
            gguf=base, source=source, candidate=winner['candidate'], workdir=workdir,
            writer=writer, n_experts=n_experts, expert_mode=expert_mode,
            expert_groups=expert_groups, routing=routing, merged=merged)
    return report


def _model_of(base):
    from .gguf_capture import open_capture_model

    return open_capture_model(base)


def _llama_server_factory(base, *, binary=None, ctx=2048, ngl=0):
    """The production seam: one ``llama-server`` per measured trial, adapter preloaded."""
    import os
    import shutil

    resolved = binary or os.environ.get('JDEWITT_LLAMA_SERVER') or shutil.which('llama-server')
    if not resolved:
        _refuse('SERVER_MISSING',
                'llama-server was not found; set JDEWITT_LLAMA_SERVER or install llama.cpp. '
                'A study never starts a server it cannot name')

    def factory(adapter_path, log_path):
        return LlamaServer(resolved, base, adapter_path, ctx=ctx, ngl=ngl,
                           log_path=log_path)

    return factory
