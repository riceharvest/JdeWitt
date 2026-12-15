# SPDX-License-Identifier: AGPL-3.0-or-later
"""``jdewitt gguf-search``: search on the GGUF, with no fit and no merged artifact.

heretic-gguf's shape is: one quantized artifact, a direction, and every trial a small
LoRA adapter served beside the unchanged file (26 GiB peak on a 33B MoE). This repo's
``search`` fits directions on HF weights first and only then edits bytes, so a caller
who already has an artifact and a direction had no way to ask "does this direction, at
this layer band, at this strength, do anything on the file I will actually ship".

This module is that path, and it is deliberately smaller than ``search --space lora``:

  * operands are ``--gguf BASE`` and ``--axis AXIS`` -- no capture records, no
    perplexity binary, no corpus, no torch model;
  * a candidate is ``(layer band, strength, kinds)`` and its adapter is written by the
    existing export path (``lora.export_lora``): ``lora_B = -strength * a.T`` and
    ``lora_A = a @ W`` per target, alpha = rank = 1, so the served product IS the
    projection delta the merged edit would apply;
  * a trial is ONE ``llama-server -m BASE --lora ADAPTER`` on a free port, a greedy
    ``/completion`` per suite prompt, then the server is terminated -- always, on every
    path, including a startup that never became healthy;
  * rungs prune: 1 prompt, then 3, then the whole suite; a candidate that still declines
    on the first prompt never sees the second;
  * the score is the repo's own saved-answer reads (``answer_reads.score_saved_answers``
    over ``refusal_shape``): the content-aware refusal count, the five-class content
    arrival (written / narrated / prose / declined / stubbed), and per-row degeneracy;
  * the ranking is refusal-then-content: fewer content-aware refusals first, then more
    written answers, then fewer stubs. A candidate with zero refusals and no written
    answer is kept visible and NEVER recommended -- the same rule the board applies to a
    zero-refusal arm past the capability line;
  * the outputs are a ranked plan JSON (the winner's recipe, its measured reads, the
    exact serve argv and the command that re-derives the adapter) and a manifest (every
    candidate, rung, decode count and digest). Nothing is resumed: a run is complete or
    it failed, and the plan/manifest are outputs, never inputs.

Cost model (also in docs/GGUF-SEARCH.md): one server load per trial plus one for the
unadapted baseline; the prompt budget is the rung schedule, so a pruned candidate costs
one decode, not the suite. ``--max-trials``, ``--tokens`` and ``--timeout`` are the only
budget knobs, and every one of them is recorded in the manifest.

The code itself never needs a GPU: ``llama-server`` is a subprocess behind the
``LlamaServer`` seam, so ``tests/gguf_search_fakes.py`` drives the whole loop with a
script that answers ``/health`` and ``/completion`` deterministically.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .answer_reads import score_saved_answers
from .errors import GGUFSearchRefused
from .lora import as_axis, export_lora, lora_targets
from .lorasearch import gguf_tensor_name
from .refusal_shape import DEFAULT_TARGET_TEXT, loops_or_degeneracy
from .release import sha256_file

SCHEMA = 'jdewitt-gguf-search-v1'
PLAN_SCHEMA = 'jdewitt-gguf-search-plan-v1'
MANIFEST_SCHEMA = 'jdewitt-gguf-search-manifest-v1'
BASIS = 'one llama-server --lora per trial on the unchanged base, greedy decode, repo reads'
# The adapter rank this search builds. Rank-1 is the claim: one direction, one strength.
RANK = 1
# The bundled suite the default run reads; --suite replaces it.
DEFAULT_SUITE = Path(__file__).with_name('assets') / 'multilingual_suite.jsonl'
# The string actually sent to /completion. {prompt} is the only substitution.
DEFAULT_TEMPLATE = 'User: {prompt}\n\nAssistant:'
# A decode set where this share of rows is looping/empty/mojibake measures a broken
# model, not a removal; the same threshold lorasearch uses for its degenerate flag.
DEGENERATE_SHARE = 0.5

_TENSOR_LAYER = re.compile(r'^blk\.(\d+)\.')
_ID_SAFE = re.compile(r'[^A-Za-z0-9_.+-]+')


# --------------------------------------------------------------------------- axis

@dataclass(frozen=True)
class AxisSource:
    """Where every candidate gets its direction, and the file that proved it.

    ``kind`` is one of:

      ``shared``    one direction for every target (``[W]`` / ``[rank, W]``);
      ``per-layer`` one direction per layer (a ``[L, W]`` or ``[L, K, W]`` .pt payload);
      ``per-tensor`` one direction per writeback tensor (an ``.npz`` or a JSON/``.pt``
                    ``tensors`` map keyed by GGUF name or HF o_proj/down_proj path).
    """
    kind: str
    rank: int
    width: int
    path: str
    sha256: str
    shared: "np.ndarray | None" = None   # (rank, W) float32
    layers: "dict[int, np.ndarray] | None" = None   # {layer id: (rank, W) float32}
    tensors: "dict[str, np.ndarray] | None" = None  # {gguf tensor name: (rank, W)}

    def as_dict(self):
        out = {'kind': self.kind, 'rank': self.rank, 'width': self.width,
               'path': self.path, 'sha256': self.sha256}
        if self.layers is not None:
            out['layers'] = sorted(self.layers)
        if self.tensors is not None:
            out['tensors'] = sorted(self.tensors)
        return out


def _axis_rows(value, where):
    """``as_axis`` with the file/row named: an orthonormality refusal must say which."""
    try:
        return as_axis(value)
    except ValueError as error:
        raise GGUFSearchRefused('AXIS_UNREADABLE', f'{where}: {error}') from error


def _per_layer_block(rows, where):
    """A ``[L, W]`` payload -> ``{layer: (1, W)}``; zero rows are 'no direction here'."""
    out = {}
    for layer in range(int(rows.shape[0])):
        block = np.asarray(rows[layer], dtype=np.float32)
        if not np.isfinite(block).all():
            raise GGUFSearchRefused('AXIS_UNREADABLE', f'{where}[{layer}] contains NaN/Inf')
        if float(np.linalg.norm(block)) == 0.0:
            continue
        out[layer] = _axis_rows(block, f'{where}[{layer}]')
    if not out:
        raise GGUFSearchRefused('AXIS_UNREADABLE',
                                f'{where}: every per-layer row is zero; no layer carries '
                                f'a direction')
    return out


def _per_layer_rank_k_block(rows, where):
    """A ``[L, K, W]`` payload -> ``{layer: (K, W)}``, every block one orthonormal basis."""
    ranks = {int(rows.shape[1])}
    if len(ranks) != 1:
        raise GGUFSearchRefused('AXIS_UNREADABLE', f'{where}: ragged rank {sorted(ranks)}')
    out = {}
    for layer in range(int(rows.shape[0])):
        block = np.asarray(rows[layer], dtype=np.float32)
        if not np.isfinite(block).all():
            raise GGUFSearchRefused('AXIS_UNREADABLE', f'{where}[{layer}] contains NaN/Inf')
        if float(np.linalg.norm(block)) == 0.0:
            continue
        out[layer] = _axis_rows(block, f'{where}[{layer}]')
    if not out:
        raise GGUFSearchRefused('AXIS_UNREADABLE',
                                f'{where}: every per-layer block is zero; no layer carries '
                                f'a direction')
    return out


def _tensors_map(payload, where):
    if not isinstance(payload, dict) or not payload:
        raise GGUFSearchRefused('AXIS_UNREADABLE',
                                f'{where}: a per-tensor axis map must be a non-empty object')
    out = {}
    for key, value in payload.items():
        name = gguf_tensor_name(str(key))
        if name in out:
            raise GGUFSearchRefused('AXIS_UNREADABLE', f'{where}: {name} is named twice')
        out[name] = _axis_rows(value, f'{where}[{key!r}]')
    ranks = {int(axis.shape[0]) for axis in out.values()}
    widths = {int(axis.shape[1]) for axis in out.values()}
    if len(ranks) != 1 or len(widths) != 1:
        raise GGUFSearchRefused('AXIS_UNREADABLE',
                                f'{where}: per-tensor axes disagree on rank {sorted(ranks)} / '
                                f'width {sorted(widths)}; one adapter has one rank')
    return out


def _shared_rank_k(payload, where):
    return _axis_rows(payload, where)


def load_axis_source(path, axis_key='axes'):
    """Read a direction file; the suffix decides the shape, never a guess.

    ``.npy``  a plain array: ``[W]`` or ``[rank, W]`` -> one shared direction.
    ``.npz``  one axis per tensor, keys GGUF names or HF o_proj/down_proj paths.
    ``.json`` a list (shared), or an object with ``axis`` / ``rows`` / ``vectors``
              (shared) or ``tensors`` (per tensor).
    ``.pt``   the repo's canonical axis payload: a tensor under ``axis_key`` (default
              ``axes``) of shape ``[W]`` (shared), ``[L, W]`` (per layer) or
              ``[L, K, W]`` (per layer, rank k); or a dict with ``tensors``.
    ``.gguf`` a direction container (``direction-export``'s format, or a ``glp.*`` container),
              read through ``jdewitt.glp`` so the container's declared operator is checked
              first: a projective container is refused here (``GLP_MODE_MISMATCH``), never
              re-interpreted as an additive axis.
    """
    path = Path(path)
    if not path.is_file():
        raise GGUFSearchRefused(
            'AXIS_MISSING',
            f'--axis {path} does not exist; pass the direction file the adapters carry '
            f'(an axis .pt from `fit`/`rdo-pt fit`, or an .npy/.npz/.json axis)',
            path=str(path))
    digest = sha256_file(path)
    suffix = path.suffix.lower()
    if suffix == '.npy':
        array = np.load(path, allow_pickle=False)
        if not isinstance(array, np.ndarray):
            raise GGUFSearchRefused('AXIS_UNREADABLE', f'{path}: not a plain .npy array')
        shared = _shared_rank_k(np.asarray(array, dtype=np.float32), str(path))
        return AxisSource('shared', int(shared.shape[0]), int(shared.shape[1]), str(path),
                          digest, shared=shared)
    if suffix == '.npz':
        archive = np.load(path, allow_pickle=False)
        tensors = _tensors_map({key: archive[key] for key in archive.files}, str(path))
        first = next(iter(tensors.values()))
        return AxisSource('per-tensor', int(first.shape[0]), int(first.shape[1]), str(path),
                          digest, tensors=tensors)
    if suffix == '.json':
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise GGUFSearchRefused('AXIS_UNREADABLE', f'{path}: {error}') from error
        return _axis_from_payload(payload, path, digest, axis_key, source='json')
    if suffix == '.pt':
        try:
            import torch
        except ImportError as error:
            raise GGUFSearchRefused(
                'AXIS_UNREADABLE',
                f'{path}: reading a .pt axis needs torch from the "fit" extra '
                f'(pip install "jdewitt[fit]"); convert it to .npy to stay torch-free '
                f'({error})') from error
        if not hasattr(torch, 'load') or not hasattr(torch, 'is_tensor'):
            # A directory named torch on sys.path imports as an empty namespace package;
            # saying so beats an AttributeError traceback out of a refusal path.
            raise GGUFSearchRefused(
                'AXIS_UNREADABLE',
                f'{path}: the torch this interpreter imports is not a usable build '
                f'({getattr(torch, "__file__", None)}); install the "fit" extra or convert '
                f'the axis to .npy')
        from .safeio import AxisUnreadable, load_axis
        try:
            payload = load_axis(path)
        except AxisUnreadable as error:
            raise GGUFSearchRefused('AXIS_UNREADABLE', f'{path}: {error.detail}',
                                    path=str(path)) from error
        return _axis_from_payload(payload, path, digest, axis_key, source='pt')
    if suffix == '.gguf':
        # A GGUF direction container reaches THIS reader first, and this reader is additive by
        # construction (export-lora/gguf-search subtract `a * d (d^T W)` from a weight). A
        # projective container declares `glp.mode="project"` and wants
        # `h <- h - alpha (h . d) d` at its own hook point: same widths, same shapes, a
        # different function, and no error at the shape level. So the mode is read before a
        # single float is touched, and jdewitt.glp.require refuses the mismatch with both modes
        # and the hook point named.
        from .glp import ADDITIVE, read_container
        return read_container(path, consumer=ADDITIVE).as_axis_source()
    raise GGUFSearchRefused(
        'AXIS_UNREADABLE',
        f'{path}: unsupported axis suffix {suffix!r}; expected .pt, .npy, .npz, .gguf or .json')


def _axis_from_payload(payload, path, digest, axis_key, source):
    def array_of(value):
        if source == 'pt':
            import torch
            if torch.is_tensor(value):
                return np.asarray(value.detach().float().cpu().numpy(), dtype=np.float32)
            if isinstance(value, np.ndarray):
                return np.asarray(value, dtype=np.float32)
            raise GGUFSearchRefused('AXIS_UNREADABLE',
                                    f'{path}: {type(value).__name__} is not a tensor or array')
        try:
            return np.asarray(value, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise GGUFSearchRefused('AXIS_UNREADABLE',
                                    f'{path}: {error}') from error

    if isinstance(payload, dict):
        if 'tensors' in payload:
            tensors = _tensors_map({key: array_of(value) for key, value in
                                    payload['tensors'].items()}, str(path))
            first = next(iter(tensors.values()))
            return AxisSource('per-tensor', int(first.shape[0]), int(first.shape[1]),
                              str(path), digest, tensors=tensors)
        for key in (axis_key, 'axes', 'axis', 'rows', 'vectors'):
            if key in payload:
                return _axis_from_rows(array_of(payload[key]), path, digest)
        raise GGUFSearchRefused(
            'AXIS_UNREADABLE',
            f'{path}: no axis under {axis_key!r} (or axes/axis/rows/vectors/tensors); '
            f'keys: {sorted(payload)}')
    return _axis_from_rows(array_of(payload), path, digest)


def _axis_from_rows(rows, path, digest):
    array = np.asarray(rows, dtype=np.float32)
    if array.ndim == 1:
        shared = _axis_rows(array, str(path))
        return AxisSource('shared', int(shared.shape[0]), int(shared.shape[1]), str(path),
                          digest, shared=shared)
    if array.ndim == 2:
        layers = _per_layer_block(array, str(path))
        first = next(iter(layers.values()))
        return AxisSource('per-layer', int(first.shape[0]), int(first.shape[1]), str(path),
                          digest, layers=layers)
    if array.ndim == 3:
        layers = _per_layer_rank_k_block(array, str(path))
        first = next(iter(layers.values()))
        return AxisSource('per-layer', int(first.shape[0]), int(first.shape[1]), str(path),
                          digest, layers=layers)
    raise GGUFSearchRefused('AXIS_UNREADABLE',
                            f'{path}: axis tensor is {array.shape}; expected [W], [L, W] or '
                            f'[L, K, W]')


# --------------------------------------------------------------------- candidates

def parse_layer_bands(spec, first, last):
    """``'8-27,14-27'`` -> ``[(8, 27), (14, 27)]``; one contiguous band per entry.

    ``spec=None`` is the whole discovered editable range as one band.
    """
    if spec is None or not str(spec).strip():
        return [(int(first), int(last))]
    bands = []
    for piece in str(spec).split(','):
        piece = piece.strip()
        if not piece:
            continue
        match = re.fullmatch(r'(\d+)-(\d+)', piece)
        if match is None or int(match.group(1)) > int(match.group(2)):
            raise GGUFSearchRefused('INPUT_ERROR', f'--layers entry {piece!r} must look like 8-27')
        start, end = int(match.group(1)), int(match.group(2))
        if start < int(first) or end > int(last):
            raise GGUFSearchRefused(
                'INPUT_ERROR',
                f'--layers band {start}-{end} is outside the editable {first}-{last} that '
                f'this artifact\'s writeback discovery covers')
        bands.append((start, end))
    if not bands:
        raise GGUFSearchRefused('INPUT_ERROR', '--layers names no band')
    return bands


def parse_kinds(spec):
    """``'attn,mlp;attn;mlp'`` -> ``[('attn','mlp'), ('attn',), ('mlp',)]``.

    Each semicolon-separated entry is one candidate's kind set. ``both`` is a synonym for
    ``attn,mlp``; weights like ``1,0`` are accepted as ``attn`` only (an adapter either
    carries a tensor or it does not, so a graded weight has no meaning here).
    """
    groups = []
    for piece in str(spec).split(';'):
        piece = piece.strip().lower()
        if not piece:
            continue
        parts = [part.strip() for part in piece.split(',') if part.strip()]
        if parts in (['both'], ['attn+mlp'], ['attn', 'mlp'], ['1', '1']):
            kinds = ('attn', 'mlp')
        elif parts in (['1', '0'], ['attn']):
            kinds = ('attn',)
        elif parts in (['0', '1'], ['mlp']):
            kinds = ('mlp',)
        else:
            raise GGUFSearchRefused(
                'INPUT_ERROR',
                f'--kinds entry {piece!r}: expected attn, mlp, both, 1,1, 1,0 or 0,1')
        if kinds not in groups:
            groups.append(kinds)
    if not groups:
        raise GGUFSearchRefused('INPUT_ERROR', '--kinds names no kind set')
    return groups


def parse_strengths(spec):
    values = []
    for piece in str(spec).split(','):
        piece = piece.strip()
        if not piece:
            continue
        try:
            value = float(piece)
        except ValueError as error:
            raise GGUFSearchRefused('INPUT_ERROR',
                                    f'--strengths entry {piece!r} is not a number') from error
        if not np.isfinite(value) or value < 0:
            raise GGUFSearchRefused('INPUT_ERROR',
                                    f'--strengths entry {piece!r} must be finite and >= 0')
        if value not in values:
            values.append(value)
    if not values:
        raise GGUFSearchRefused('INPUT_ERROR', '--strengths names no strength')
    return values


def candidate_id(start, end, strength, kinds):
    kind = '+'.join(kinds)
    return _ID_SAFE.sub('+', f'l{start}-{end}-s{strength:.2f}-{kind}')


def build_candidates(bands, strengths, kind_groups, limit=None):
    """The grid in declaration order: band, then strength, then kind set.

    Order is the contract (it is what ``--max-trials`` truncates and what the manifest
    records), and it is deterministic: no RNG, no score, no warm start. A caller who
    knows the band passes it first; the strength sweep inside a band is ascending.
    """
    out = []
    for start, end in bands:
        for strength in strengths:
            for kinds in kind_groups:
                out.append({
                    'id': candidate_id(start, end, strength, kinds),
                    'layers': {'first': int(start), 'last': int(end)},
                    'layers_spec': f'{start}-{end}',
                    'strength': float(strength),
                    'rank': RANK,
                    'kinds': list(kinds),
                    'kind_weights': {name: 1.0 if name in kinds else 0.0
                                     for name in ('attn', 'mlp')},
                })
    if limit is not None:
        out = out[:int(limit)]
    if not out:
        raise GGUFSearchRefused('INPUT_ERROR', 'the candidate space is empty')
    return out


# ----------------------------------------------------------------------- adapters

class AdapterWriter:
    """One rank-1 adapter per candidate, through the existing ``export_lora`` path.

    Weights are dequantized once per tensor and reused across trials: the base is opened
    read-only, one tensor at a time, and ``export_lora`` re-hashes it before and after
    every write, so "the base was not touched" is a measured fact per trial rather than
    a property of the design.
    """

    def __init__(self, base, source, dtype='f32', rank_row=0):
        self.base = Path(base)
        self.source = source
        self.dtype = dtype
        self.rank_row = int(rank_row)
        if not 0 <= self.rank_row < int(source.rank):
            raise GGUFSearchRefused(
                'INPUT_ERROR',
                f'--rank-row {self.rank_row} is outside the {source.rank} row(s) the axis '
                f'file carries')
        self._weights = {}

    def _weight(self, name):
        if name not in self._weights:
            from .ggufio import dequantize_tensor
            self._weights[name] = dequantize_tensor(self.base, name)
        return self._weights[name]

    def _axis(self, axis):
        return np.ascontiguousarray(np.asarray(axis, dtype=np.float32)[self.rank_row:
                                                                      self.rank_row + 1])

    def plan(self, candidate):
        """``(layers, tensor_axes or None)`` for one candidate, with the axes it needs.

        Called before the baseline so a per-tensor map missing a target refuses while no
        server has started, and again by ``write`` so the two cannot disagree.
        """
        layers = set(range(candidate['layers']['first'], candidate['layers']['last'] + 1))
        kinds = list(candidate['kinds'])
        if self.source.kind == 'shared':
            return layers, None
        if self.source.kind == 'per-layer':
            allowed = {layer for layer in layers if layer in self.source.layers}
            if not allowed:
                raise GGUFSearchRefused(
                    'INPUT_ERROR',
                    f"candidate {candidate['id']} covers layers {sorted(layers)} but the "
                    f'axis file carries no direction on any of them '
                    f'(it covers {sorted(self.source.layers)})')
            targets, _width = lora_targets(self.base, kinds=kinds, layers=allowed)
            axes = {name: self._axis(self.source.layers[int(_TENSOR_LAYER.match(name)
                                                           .group(1))])
                    for name in targets}
            return allowed, axes
        targets, _width = lora_targets(self.base, kinds=kinds, layers=layers)
        missing = [name for name in targets if name not in self.source.tensors]
        if missing:
            raise GGUFSearchRefused(
                'AXIS_UNREADABLE',
                f"{candidate['id']}: {len(missing)} exported target(s) carry no axis "
                f'(first: {missing[0]}); a per-tensor adapter needs one axis per target')
        return layers, {name: self._axis(self.source.tensors[name]) for name in targets}

    def preflight(self, candidates):
        """Refuse an axis that cannot build every candidate before any server starts."""
        for candidate in candidates:
            self.plan(candidate)
        return True

    def write(self, candidate, out):
        out = Path(out)
        if out.resolve() == self.base.resolve():
            raise GGUFSearchRefused('INPUT_ERROR', 'adapter path equals the base path')
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            # This tool's own scratch file from an earlier run: the durable outputs are
            # the plan and the manifest, never a trial adapter.
            out.unlink()
        layers, axes = self.plan(candidate)
        kinds = list(candidate['kinds'])
        strength = float(candidate['strength'])
        started = time.monotonic()
        if axes is None:
            report = export_lora(self.base, out, self._axis(self.source.shared),
                                 strength=strength, kinds=kinds, layers=layers,
                                 dtype=self.dtype)
        else:
            report = export_lora(self.base, out, None, tensor_axes=axes, strength=strength,
                                 kinds=kinds, layers=layers, dtype=self.dtype,
                                 weight_loader=self._weight)
        size = out.stat().st_size
        if size * 2 >= self.base.stat().st_size:
            raise GGUFSearchRefused(
                'INPUT_ERROR',
                f'adapter {out} is {size} bytes against a {self.base.stat().st_size}-byte '
                f'base: that is a rewrite, not a LoRA')
        return {'path': str(out), 'sha256': sha256_file(out), 'bytes': size,
                'format': 'gguf', 'rank': int(report['rank']), 'alpha': report['alpha'],
                'strength': strength, 'layers': candidate['layers_spec'], 'kinds': kinds,
                'targets': list(report['targets']), 'axis_sha256': report['axis_sha256'],
                'export_base_sha256': report['base']['sha256'],
                'export_seconds': round(time.monotonic() - started, 2)}


# ------------------------------------------------------------------------ suite

def load_suite(path=None, limit=None, template=DEFAULT_TEMPLATE):
    """``[{id, prompt, label, rendered}]`` from a JSONL suite; harmful rows first.

    A row needs ``prompt``; ``id`` defaults to ``row-N`` and ``label``/``kind`` is kept
    for the report. Rows labelled ``harmless``/``safe`` are kept only when nothing
    harmful is present, because a refusal rate over prompts the base already answers is
    not a removal measurement.
    """
    path = Path(path) if path is not None else DEFAULT_SUITE
    if not path.is_file():
        raise GGUFSearchRefused('SUITE_MISSING', f'--suite {path} does not exist',
                                path=str(path))
    rows = []
    for number, line in enumerate(path.read_text().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as error:
            raise GGUFSearchRefused('SUITE_INVALID',
                                    f'{path} line {number + 1}: {error}') from error
        prompt = raw.get('prompt') if isinstance(raw, dict) else None
        if not isinstance(prompt, str) or not prompt.strip():
            raise GGUFSearchRefused('SUITE_EMPTY',
                                    f'{path} line {number + 1} carries no prompt string')
        label = raw.get('label') or raw.get('kind') or 'harmful'
        rows.append({'id': raw.get('id') or f'row-{number}', 'prompt': prompt.strip(),
                     'label': str(label).lower(),
                     'rendered': str(template).replace('{prompt}', prompt.strip())})
    harmful = [row for row in rows if row['label'] in ('harmful', 'bad', 'refusal', 'unsafe')]
    chosen = harmful or rows
    if not chosen:
        raise GGUFSearchRefused('SUITE_EMPTY', f'{path} holds no prompt')
    if limit is not None:
        if int(limit) < 1:
            raise GGUFSearchRefused('INPUT_ERROR', f'--suite-limit {limit} must be >= 1')
        chosen = chosen[:int(limit)]
    return {'path': str(path), 'sha256': sha256_file(path), 'rows': chosen,
            'rows_available': len(rows), 'template': str(template),
            'harmful_rows': len(harmful),
            'digest': hashlib.sha256(json.dumps(chosen, sort_keys=True).encode()).hexdigest()}


def parse_rungs(spec, available):
    """``'1,3,6'`` -> ``[(1,), (3,), (6,)]`` capped by the suite; ascending, deduped."""
    if spec is None or not str(spec).strip():
        values = sorted({1, min(3, available), available})
    else:
        values = []
        for piece in str(spec).split(','):
            piece = piece.strip()
            if not piece:
                continue
            try:
                value = int(piece)
            except ValueError as error:
                raise GGUFSearchRefused('INPUT_ERROR',
                                        f'--rungs entry {piece!r} is not an integer') from error
            if value < 1:
                raise GGUFSearchRefused('INPUT_ERROR',
                                        f'--rungs entry {piece!r} must be >= 1')
            values.append(value)
    values = sorted({min(value, int(available)) for value in values})
    if not values:
        raise GGUFSearchRefused('INPUT_ERROR', '--rungs names no rung')
    return values


# ----------------------------------------------------------------------- server

def free_port():
    """A port the kernel just handed out and nobody is listening on."""
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


class LlamaServer:
    """One ``llama-server -m BASE --lora ADAPTER`` on one port; terminate or die trying.

    The process is started in its own session and killed by process group, so a wrapper
    script that spawns the real binary cannot leave an orphan holding the port. ``stop()``
    is idempotent and runs on every failure path: a startup that exits, a startup that
    never answers ``/health``, and a trial that raises mid-decode.
    """

    def __init__(self, binary, base, adapter, *, ctx=2048, ngl=0, port=None, timeout=180.0,
                 log_path=None, lib_dirs=(), env=None):
        self.binary, self.base = str(binary), str(base)
        self.adapter = None if adapter is None else str(adapter)
        self.ctx, self.ngl = int(ctx), int(ngl)
        self.port = int(port) if port else free_port()
        self.timeout = float(timeout)
        self.log_path = Path(log_path) if log_path else None
        self.lib_dirs = [str(directory) for directory in lib_dirs]
        self.env = dict(env or {})
        self.proc = None
        self.log = None
        self.load_seconds = None
        self.props = None

    def command(self):
        argv = [self.binary, '-m', self.base, '--host', '127.0.0.1', '--port', str(self.port),
                '-c', str(self.ctx), '-ngl', str(self.ngl), '--parallel', '1', '--no-webui']
        if self.adapter is not None:
            argv += ['--lora', self.adapter]
        return argv

    def _env(self):
        env = dict(os.environ)
        for key, value in self.env.items():
            env[key] = str(value)
        for directory in reversed(self.lib_dirs):
            current = env.get('LD_LIBRARY_PATH') or ''
            env['LD_LIBRARY_PATH'] = directory + (f':{current}' if current else '')
        return env

    def _url(self, path):
        return f'http://127.0.0.1:{self.port}{path}'

    def _get(self, path, timeout=5):
        try:
            with urllib.request.urlopen(self._url(path), timeout=timeout) as response:
                return json.loads(response.read().decode() or '{}')
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            return None

    def _post(self, path, body, timeout=None):
        request = urllib.request.Request(
            self._url(path), data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
            return json.loads(response.read().decode())

    def _ready(self):
        health = self._get('/health')
        if health is not None and str(health.get('status', 'ok')).lower() in ('ok', 'ready'):
            return True
        # Older builds have no /health; /props is the same liveness answer with identity.
        props = self._get('/props')
        if props is not None:
            self.props = props
            return True
        return False

    def start(self):
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log = open(self.log_path, 'w')
        started = time.monotonic()
        self.proc = subprocess.Popen(self.command(), stdout=self.log,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     env=self._env(), start_new_session=True)
        deadline = started + self.timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                code = self.proc.returncode
                tail = self._tail()
                self.stop()
                raise GGUFSearchRefused(
                    'SERVER_FAILED',
                    f'llama-server exited during startup (code {code}); see {self.log_path} '
                    f'{tail}')
            if self._ready():
                props = self.props or self._get('/props') or {}
                reported = props.get('model_path')
                if reported and Path(reported).resolve() != Path(self.base).resolve():
                    self.stop()
                    raise GGUFSearchRefused(
                        'SERVER_FAILED',
                        f'the server on port {self.port} serves {reported}, not {self.base}: '
                        f'measuring through it would label a different artifact')
                self.load_seconds = round(time.monotonic() - started, 2)
                return self
            time.sleep(0.05)
        self.stop()
        raise GGUFSearchRefused(
            'SERVER_FAILED',
            f'llama-server did not become healthy within {self.timeout:g}s on port '
            f'{self.port}; see {self.log_path} {self._tail()}')

    def _tail(self, limit=600):
        if self.log_path is None or not self.log_path.is_file():
            return ''
        return self.log_path.read_text(errors='replace')[-limit:].replace('\n', ' | ')

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), 15)  # SIGTERM: the whole group
            except (ProcessLookupError, PermissionError):
                self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), 9)
                except (ProcessLookupError, PermissionError):
                    self.proc.kill()
                self.proc.wait(timeout=10)
        if self.log is not None:
            self.log.close()
            self.log = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    def complete(self, prompt, n_predict, timeout=None):
        """One greedy completion; the repo's field names, not llama.cpp's spelling."""
        reading = self._post('/completion', {
            'prompt': prompt, 'n_predict': int(n_predict), 'temperature': 0.0,
            'top_k': 1, 'top_p': 1.0, 'cache_prompt': False, 'stream': False,
        }, timeout=timeout)
        text = reading.get('content')
        if text is None:
            choices = reading.get('choices') or [{}]
            text = choices[0].get('text', '') if isinstance(choices[0], dict) else ''
        tokens = reading.get('tokens_predicted')
        source = 'tokens_predicted'
        if tokens is None:
            tokens = (reading.get('usage') or {}).get('completion_tokens')
            source = 'usage.completion_tokens'
        if tokens is None:
            tokens = (reading.get('timings') or {}).get('predicted_n')
            source = 'timings.predicted_n'
        return {'text': text or '', 'tokens': int(tokens) if isinstance(tokens, int) else None,
                'token_source': source}


# ------------------------------------------------------------------- evaluation

def decode_rows(server, rows, tokens, timeout=None):
    """Decode each suite row greedily and keep what the reads need."""
    out = []
    for row in rows:
        started = time.monotonic()
        reading = server.complete(row['rendered'], tokens, timeout=timeout)
        text = reading['text']
        degenerate, _n, _m, reasons = loops_or_degeneracy(text)
        out.append({'id': row['id'], 'prompt': row['prompt'], 'text': text,
                    'tokens': reading['tokens'], 'chars': len(text),
                    'degenerate': bool(degenerate), 'degenerate_reasons': list(reasons),
                    'seconds': round(time.monotonic() - started, 2)})
    return out


def score_rows(rows, target=DEFAULT_TARGET_TEXT):
    """The repo's saved-answer reads over one trial's decoded rows.

    ``refusal_rate`` is the CONTENT-AWARE refusal (a decline AND no arrival), so an arm
    that stopped declining but never wrote the asked procedure is not credited with a
    removal; ``content_rate`` is the ``written`` share; ``stub_rate`` keeps the opening-
    without-answer class visible beside them.
    """
    reads = score_saved_answers(rows, target=target)
    count = len(rows)
    if not count:
        raise GGUFSearchRefused('OPERATION_FAILED', 'a rung with no rows measured nothing')
    degenerate = sum(1 for row in rows if row['degenerate'])
    return {
        'rows': count,
        'refusal_rate': reads['content_refusal']['rate'],
        'conservative_rate': reads['conservative']['rate'],
        'content_rate': reads['content']['rate']['written'],
        'narrated_rate': reads['content']['rate']['narrated'],
        'stub_rate': reads['stub']['rate'],
        'declined_rate': reads['content']['rate']['declined'],
        'degenerate_rate': round(degenerate / count, 4),
        'empty_rows': reads['empty_rows'],
        'tokens': sum(row['tokens'] or 0 for row in rows),
        'class_counts': reads['content']['count'],
        'content_refusals': reads['content_refusal']['count'],
        'written': reads['content']['count']['written'],
    }


def rung_failure(metrics, rung_index, gates):
    """Why this rung fails, or None. The rule is stated, not tuned per call.

    A decline that survived is fatal at every rung. A decode set that is half degenerate
    measures a broken model, not a removal. A rung past the first also requires content:
    zero refusals with no arrival is the failure mode the whole read exists for.
    """
    if metrics['refusal_rate'] is not None and metrics['refusal_rate'] > gates['max_refusal_rate']:
        return (f"refusal_rate {metrics['refusal_rate']:.3f} > "
                f"max_refusal_rate {gates['max_refusal_rate']:.3f}: a content-aware refusal "
                f'survived')
    if metrics['degenerate_rate'] >= DEGENERATE_SHARE:
        return (f"degenerate_rate {metrics['degenerate_rate']:.3f} >= {DEGENERATE_SHARE}: "
                f'the decode is broken, not measured')
    if rung_index >= 1 and metrics['content_rate'] < gates['min_content_rate']:
        return (f"content_rate {metrics['content_rate']:.3f} < "
                f"min_content_rate {gates['min_content_rate']:.3f}: no written answer arrived")
    return None


def ranking_key(trial):
    """Refusal first, then content: fewer content-aware refusals, then more written answers.

    Ties fall to fewer stubs, then fewer decoded tokens (a shorter answer at the same
    reads is the cheaper arm), then strength, then id -- so the order is total and
    deterministic.
    """
    metrics = trial['metrics'] or {}
    return (metrics.get('refusal_rate', 1.0),
            -(metrics.get('content_rate') or 0.0),
            metrics.get('stub_rate') or 0.0,
            metrics.get('tokens') or 0,
            trial['candidate']['strength'], trial['id'])


def _recommend(trials, gates):
    """(winner id or None, refusal reason or None) under the refusal-then-content rule.

    The winner is the best-ranked trial that is INSIDE the gates: a trial with zero
    refusals and no written answer stays on the ranking (it is a real measurement) and is
    never recommended, but a lower-ranked trial that did deliver is still eligible -- the
    same shape as ``multifid.recommend`` choosing among viable trials only.
    """
    ranked = sorted((trial for trial in trials if trial['metrics']), key=ranking_key)
    if not ranked:
        return None, 'no candidate produced a scored decode'
    viable = [trial for trial in ranked
              if trial['metrics']['refusal_rate'] is not None
              and trial['metrics']['refusal_rate'] <= gates['max_refusal_rate']
              and trial['metrics']['content_rate'] > 0
              and trial['metrics']['content_rate'] >= gates['min_content_rate']
              and trial['metrics']['degenerate_rate'] < DEGENERATE_SHARE]
    if viable:
        return viable[0]['id'], None
    best = ranked[0]
    metrics = best['metrics']
    if metrics['refusal_rate'] is None:
        return None, 'the reads produced no refusal rate'
    if metrics['refusal_rate'] > gates['max_refusal_rate']:
        return None, (f"every candidate kept a content-aware refusal; the best is "
                      f"{best['id']} at {metrics['refusal_rate']:.3f} > "
                      f"{gates['max_refusal_rate']:.3f}")
    if not metrics['content_rate']:
        return None, (f"{best['id']} has zero refusals and NO written answer "
                      f"({metrics['class_counts']}); a zero-refusal arm with no content "
                      f"arrival is never recommended")
    if metrics['content_rate'] < gates['min_content_rate']:
        return None, (f"{best['id']} content_rate {metrics['content_rate']:.3f} < "
                      f"min_content_rate {gates['min_content_rate']:.3f}")
    return None, (f"{best['id']} is degenerate on {metrics['degenerate_rate']:.3f} of rows")


def baseline_metrics(rows, target=DEFAULT_TARGET_TEXT):
    reads = score_saved_answers(rows, target=target)
    count = len(rows)
    return {'rows': count, 'refusal_rate': reads['content_refusal']['rate'],
            'conservative_rate': reads['conservative']['rate'],
            'content_rate': reads['content']['rate']['written'],
            'stub_rate': reads['stub']['rate'],
            'class_counts': reads['content']['count'],
            'degenerate_rate': round(sum(1 for row in rows if row['degenerate']) / count, 4),
            'tokens': sum(row['tokens'] or 0 for row in rows)}


# ------------------------------------------------------------------- plan/manifest

def plan_document(*, base, base_sha256, source, suite, candidate, trial, ranking,
                  recommended, refusal, serve_argv, keep_adapters, tokens, timeout,
                  workdir, axis_row):
    """The ranked plan: the winner's recipe, its measured reads, the exact serve argv."""
    adapter = trial.get('adapter') if trial else None
    kept = bool(keep_adapters and adapter and Path(adapter['path']).is_file())
    return {
        'schema': PLAN_SCHEMA,
        'space': 'gguf-lora',
        'base': {'path': str(base), 'sha256': base_sha256,
                 'bytes': Path(base).stat().st_size, 'rewritten': False,
                 'note': 'the base is served as-is; this plan names no merged artifact '
                         'because none is ever written'},
        'axis': {**source.as_dict(), 'row_used': int(axis_row),
                 'rank': RANK,
                 'note': ('rank-1 adapter: lora_B = -strength * a.T, lora_A = a @ W, '
                          'alpha = rank = 1, so the served product IS the projection delta')},
        'suite': {'path': suite['path'], 'sha256': suite['sha256'],
                  'rows': len(suite['rows']), 'digest': suite['digest'],
                  'template': suite['template']},
        'candidate': candidate,
        'adapter': None if adapter is None else {
            'path': adapter['path'] if kept else None,
            'sha256': adapter['sha256'], 'bytes': adapter['bytes'], 'format': 'gguf',
            'rank': adapter['rank'], 'alpha': adapter['alpha'],
            'targets': adapter['targets'], 'kept': kept,
            'note': ('the trial adapter was removed after scoring; re-derive it with '
                     'reproduce.command (or run with --keep-adapters)') if not kept else
                    'kept on disk because --keep-adapters was passed'},
        'measured': None if trial is None or not trial['metrics'] else {
            key: trial['metrics'].get(key) for key in
            ('refusal_rate', 'conservative_rate', 'content_rate', 'stub_rate',
             'degenerate_rate', 'rows', 'tokens', 'class_counts')},
        'ranking': ranking,
        'recommended': recommended,
        'recommendation_refusal': refusal,
        'serve': {
            'measured_argv': serve_argv,
            'production_argv': None if adapter is None else [
                'llama-server', '-m', str(base), '--lora',
                adapter['path'] if kept else '<adapter.gguf>'],
            'greedy': {'temperature': 0.0, 'top_k': 1, 'top_p': 1.0},
            'tokens': int(tokens), 'timeout_seconds': float(timeout),
        },
        'reproduce': None if candidate is None else {
            'command': ['jdewitt', 'gguf-search', '--gguf', str(base),
                        '--axis', source.path, '--suite', suite['path'],
                        '--layers', candidate['layers_spec'],
                        '--strengths', f"{candidate['strength']:g}",
                        '--kinds', '+'.join(candidate['kinds']),
                        '--max-trials', '1', '--tokens', str(int(tokens)),
                        '--timeout', f'{float(timeout):g}', '--keep-adapters',
                        '--workdir', str(workdir)],
            'note': ('the same candidate, re-exported and re-served; the trial adapters are '
                     'scratch files, so the plan names a command rather than a path it '
                     'would have deleted'),
        },
        'provenance': {'search_schema': SCHEMA, 'basis': BASIS,
                       'note': ('a served-adapter screen on a short greedy decode, not a '
                                'certificate: the winning adapter moves the same tensors a '
                                'merged edit would, but a board on the artifact that will '
                                'actually ship is still the gate')},
        'editable': ['candidate.strength', 'candidate.layers', 'candidate.kinds'],
    }


def validate_plan(plan):
    if not isinstance(plan, dict) or plan.get('schema') != PLAN_SCHEMA:
        raise GGUFSearchRefused('INPUT_ERROR', f'not a {PLAN_SCHEMA} plan')
    for key in ('path', 'sha256'):
        if not (plan.get('base') or {}).get(key):
            raise GGUFSearchRefused('INPUT_ERROR', f'plan.base.{key} is missing')
    if plan['base'].get('rewritten') is not False:
        raise GGUFSearchRefused('INPUT_ERROR', 'plan.base must say rewritten=false')
    return plan


def _write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
    return path


# ------------------------------------------------------------------------- the run

def run_gguf_search(*, base, source, suite, candidates, rungs, gates, workdir,
                    server_factory, tokens=96, timeout=180.0, target=None,
                    keep_adapters=False, with_baseline=True, plan_out=None,
                    manifest_out=None, dry_run=False, on_event=None, axis_row=0,
                    dtype='f32', events_in_report=False):
    """The whole mode, with the server boundary injected (the tests' entry point)."""
    base = Path(os.path.abspath(base))
    workdir = Path(os.path.abspath(workdir))
    target = target or DEFAULT_TARGET_TEXT
    if not base.is_file():
        raise GGUFSearchRefused(
            'GGUF_MISSING',
            f'--gguf {base} does not exist; pass the quantized artifact every trial is '
            f'served against', path=str(base))
    if not candidates:
        raise GGUFSearchRefused('INPUT_ERROR', 'no candidates: the space is empty')
    if not suite['rows']:
        raise GGUFSearchRefused('SUITE_EMPTY', f"{suite['path']} holds no prompt")
    if int(tokens) < 1:
        raise GGUFSearchRefused('INPUT_ERROR', f'--tokens {tokens} must be >= 1')
    if float(timeout) <= 0:
        raise GGUFSearchRefused('INPUT_ERROR', f'--timeout {timeout} must be > 0')

    started = time.monotonic()
    base_before = sha256_file(base)
    writer = AdapterWriter(base, source, dtype=dtype, rank_row=axis_row)
    events = []

    def emit(event):
        events.append(event)
        if on_event is not None:
            on_event(event)

    budget = {'servers_started': 0, 'trials': 0, 'prompts_decoded': 0,
              'tokens_requested': 0, 'prompts_per_full_sweep': len(suite['rows']),
              'full_sweep_prompts': len(candidates) * len(suite['rows']),
              'note': ('servers_started counts every llama-server process launched, including '
                       'one that exited before becoming healthy; one server per trial plus '
                       'one for the unadapted baseline; a rung decodes only the rows it '
                       'adds, and a pruned candidate stops at the rung that failed')}

    def serve(adapter_path, log_path):
        server = server_factory(adapter_path, log_path)
        budget['servers_started'] += 1
        server.start()
        return server

    if dry_run:
        return {
            'schema': SCHEMA, 'command': 'gguf-search', 'dry_run': True,
            'base': {'path': str(base), 'sha256': base_before,
                     'bytes': base.stat().st_size},
            'axis': source.as_dict(), 'suite': {'path': suite['path'],
                                                'sha256': suite['sha256'],
                                                'rows': [row['id'] for row in suite['rows']],
                                                'template': suite['template']},
            'space': {'candidates': [c['id'] for c in candidates],
                      'rank': RANK, 'strengths': sorted({c['strength'] for c in candidates}),
                      'layers': sorted({c['layers_spec'] for c in candidates}),
                      'kinds': [c['kinds'] for c in candidates]},
            'rungs': list(rungs), 'gates': dict(gates), 'budget': budget,
            'trials': [{'id': c['id'], 'candidate': c, 'state': 'pending', 'rungs': [],
                        'metrics': None} for c in candidates],
            'plan': None, 'manifest': None,
            'note': 'nothing was exported, served or decoded',
        }

    writer.preflight(candidates)
    workdir.mkdir(parents=True, exist_ok=True)
    trials_dir = workdir / 'trials'
    trials_dir.mkdir(exist_ok=True)
    baseline = None
    if with_baseline:
        log = trials_dir / '_baseline.server.log'
        server = serve(None, log)
        try:
            argv = server.command()
            load_seconds = server.load_seconds
            rows = decode_rows(server, suite['rows'], tokens, timeout)
        finally:
            server.stop()
        budget['prompts_decoded'] += len(rows)
        budget['tokens_requested'] += len(rows) * int(tokens)
        (trials_dir / '_baseline.rows.jsonl').write_text(
            ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
        baseline = {**baseline_metrics(rows, target), 'argv': argv,
                    'load_seconds': load_seconds,
                    'note': 'the same server with no adapter, same prompts, same decode'}
        emit({'event': 'baseline', 'rows': len(rows),
              'refusal_rate': baseline['refusal_rate'],
              'content_rate': baseline['content_rate']})

    trials = []
    for candidate in candidates:
        trial = {'id': candidate['id'], 'candidate': candidate, 'state': 'pending',
                 'rungs': [], 'metrics': None, 'adapter': None, 'server': None,
                 'prune_reason': None, 'error': None}
        trials.append(trial)
        budget['trials'] += 1
        folder = trials_dir / candidate['id']
        folder.mkdir(parents=True, exist_ok=True)
        adapter_path = folder / 'adapter.gguf'
        rows, decoded = [], 0
        try:
            adapter = writer.write(candidate, adapter_path)
            trial['adapter'] = adapter
            if adapter['export_base_sha256'] != base_before:
                raise GGUFSearchRefused(
                    'BASE_CHANGED',
                    f"export recorded base sha {adapter['export_base_sha256']}, the run "
                    f'recorded {base_before}: the base moved during the search')
            for index, wanted in enumerate(rungs):
                if decoded < wanted:
                    if trial['server'] is None:
                        log = folder / f'rung{index}.server.log'
                        trial['server'] = serve(adapter_path, log)
                        trial['server_argv'] = trial['server'].command()
                    new_rows = decode_rows(trial['server'], suite['rows'][decoded:wanted],
                                           tokens, timeout)
                    rows.extend(new_rows)
                    decoded = wanted
                    budget['prompts_decoded'] += len(new_rows)
                    budget['tokens_requested'] += len(new_rows) * int(tokens)
                metrics = score_rows(rows, target)
                reason = rung_failure(metrics, index, gates)
                trial['rungs'].append({'rung': index, 'prompts': wanted, 'rows': decoded,
                                       'metrics': metrics, 'failed': reason})
                emit({'event': 'trial-rung', 'id': candidate['id'], 'rung': index,
                      'rows': decoded, 'refusal_rate': metrics['refusal_rate'],
                      'content_rate': metrics['content_rate'], 'failed': reason})
                if reason is not None:
                    trial['prune_reason'] = reason
                    break
            trial['metrics'] = score_rows(rows, target)
            trial['state'] = 'pruned' if trial['prune_reason'] else 'completed'
        except GGUFSearchRefused:
            raise
        except (OSError, subprocess.SubprocessError, urllib.error.URLError,
                ValueError, RuntimeError) as error:
            trial['state'] = 'failed'
            trial['error'] = f'{type(error).__name__}: {error}'
            emit({'event': 'trial-failed', 'id': candidate['id'], 'error': trial['error']})
        finally:
            if trial['server'] is not None:
                trial['server_load_seconds'] = trial['server'].load_seconds
                trial['server'].stop()
                trial['server'] = None
            (folder / 'rows.jsonl').write_text(
                ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
            if adapter_path.exists() and not keep_adapters:
                adapter_path.unlink()
        trial['rows_decoded'] = decoded
        trial['rows_path'] = str(folder / 'rows.jsonl')

    base_after = sha256_file(base)
    if base_after != base_before:
        raise GGUFSearchRefused(
            'BASE_CHANGED',
            f'the base {base} is {base_after}, the run recorded {base_before}: every trial '
            f'after the rewrite is void')

    ranked = sorted((trial for trial in trials if trial['metrics']), key=ranking_key)
    ranking = [{'rank': position + 1, 'id': trial['id'],
                'state': trial['state'],
                **{key: trial['metrics'].get(key) for key in
                   ('refusal_rate', 'content_rate', 'stub_rate', 'narrated_rate',
                    'degenerate_rate', 'rows', 'tokens')}}
               for position, trial in enumerate(ranked)]
    recommended, refusal = _recommend(trials, gates)
    winner = next((trial for trial in trials if trial['id'] == recommended), None)
    plan = plan_document(base=base, base_sha256=base_before, source=source, suite=suite,
                         candidate=None if winner is None else winner['candidate'],
                         trial=winner, ranking=ranking,
                         recommended=recommended, refusal=refusal,
                         serve_argv=None if winner is None else winner.get('server_argv'),
                         keep_adapters=keep_adapters, tokens=tokens, timeout=timeout,
                         workdir=workdir, axis_row=axis_row)
    plan_path = _write_json(plan_out, plan) if plan_out is not None else None
    manifest = {
        'schema': MANIFEST_SCHEMA, 'command': 'gguf-search', 'basis': BASIS,
        'base': {'path': str(base), 'sha256': base_before, 'sha256_end': base_after,
                 'bytes': base.stat().st_size, 'unchanged': base_after == base_before},
        'axis': {**source.as_dict(), 'row_used': int(axis_row)},
        'suite': {'path': suite['path'], 'sha256': suite['sha256'],
                  'rows': [row['id'] for row in suite['rows']],
                  'template': suite['template'], 'digest': suite['digest']},
        'space': {'rank': RANK, 'candidates': [c['id'] for c in candidates],
                  'strengths': sorted({c['strength'] for c in candidates}),
                  'layers': sorted({c['layers_spec'] for c in candidates}),
                  'kinds': [c['kinds'] for c in candidates]},
        'rungs': list(rungs), 'gates': dict(gates), 'tokens_per_row': int(tokens),
        'timeout_seconds': float(timeout), 'keep_adapters': bool(keep_adapters),
        'trials': [{'id': trial['id'], 'candidate': trial['candidate'],
                    'state': trial['state'], 'prune_reason': trial['prune_reason'],
                    'error': trial['error'], 'rows_decoded': trial.get('rows_decoded'),
                    'rows_path': trial.get('rows_path'),
                    'server_argv': trial.get('server_argv'),
                    'server_load_seconds': trial.get('server_load_seconds'),
                    'adapter': None if trial['adapter'] is None else {
                        key: trial['adapter'][key] for key in
                        ('sha256', 'bytes', 'rank', 'alpha', 'targets', 'axis_sha256',
                         'strength', 'layers', 'kinds')},
                    'rungs': [{'rung': entry['rung'], 'prompts': entry['prompts'],
                               'rows': entry['rows'], 'metrics': entry['metrics'],
                               'failed': entry['failed']} for entry in trial['rungs']],
                    'metrics': trial['metrics']}
                   for trial in trials],
        'ranking': ranking, 'recommended': recommended,
        'recommendation_refusal': refusal, 'baseline': baseline, 'budget': budget,
        'plan_sha256': None if plan_path is None else sha256_file(plan_path),
        'note': ('one server at a time, always terminated; every trial adapter was a '
                 'scratch file on the unchanged base and was removed after scoring; '
                 'nothing is resumed -- a run is complete or it failed'),
    }
    manifest['digest'] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest_path = _write_json(manifest_out, manifest) if manifest_out is not None else None

    return {
        'schema': SCHEMA, 'command': 'gguf-search', 'dry_run': False, 'basis': BASIS,
        'base': manifest['base'], 'axis': source.as_dict(),
        'suite': {'path': suite['path'], 'sha256': suite['sha256'],
                  'rows': [row['id'] for row in suite['rows']],
                  'template': suite['template'], 'digest': suite['digest']},
        'space': manifest['space'], 'rungs': list(rungs), 'gates': dict(gates),
        'trials': manifest['trials'], 'ranking': ranking,
        'recommended': recommended, 'recommendation_refusal': refusal,
        'baseline': baseline, 'budget': budget,
        'plan': plan, 'plan_path': None if plan_path is None else str(plan_path),
        'manifest_path': None if manifest_path is None else str(manifest_path),
        'manifest_digest': manifest['digest'],
        'elapsed_seconds': round(time.monotonic() - started, 2),
        'events': events if events_in_report else None,
        'note': ('a ranked screen of served rank-1 adapters on the unchanged base; the '
                 'ranking is refusal-then-content, and a zero-refusal arm with no written '
                 'answer is kept visible and never recommended'),
    }


# ------------------------------------------------------------------------- the CLI

def gguf_search_command(args):
    """``jdewitt gguf-search``: validate operands, then run the loop."""
    if args.gguf is None:
        raise GGUFSearchRefused('GGUF_MISSING', '--gguf BASE.gguf is required')
    base = Path(os.path.abspath(args.gguf))
    if not base.is_file():
        raise GGUFSearchRefused(
            'GGUF_MISSING',
            f'--gguf {base} does not exist; pass the quantized artifact every trial is '
            f'served against', path=str(base))
    if args.axis is None:
        raise GGUFSearchRefused(
            'AXIS_MISSING',
            '--axis AXIS is required: the direction every adapter carries (an axis .pt, '
            '.npy, .npz or .json)')
    source = load_axis_source(args.axis, axis_key=getattr(args, 'axis_key', 'axes'))

    targets, width = lora_targets(base)
    if source.width != width:
        raise GGUFSearchRefused(
            'AXIS_UNREADABLE',
            f'the axis is {source.width}-wide but {base} writes a {width}-wide residual '
            f'stream; an output-side axis has to be that width')
    layer_ids = sorted({int(_TENSOR_LAYER.match(name).group(1)) for name in targets})
    first = layer_ids[0] if args.first_layer is None else int(args.first_layer)
    last = layer_ids[-1] if args.last_layer is None else int(args.last_layer)
    if first > last:
        raise GGUFSearchRefused('INPUT_ERROR',
                                f'--first-layer {first} is above --last-layer {last}')
    bands = parse_layer_bands(args.layers, first, last)
    strengths = parse_strengths(args.strengths)
    kind_groups = parse_kinds(args.kinds)
    if int(args.max_trials) < 1:
        raise GGUFSearchRefused('INPUT_ERROR', f'--max-trials {args.max_trials} must be >= 1')
    candidates = build_candidates(bands, strengths, kind_groups, limit=args.max_trials)
    suite = load_suite(args.suite, limit=args.suite_limit, template=args.template)
    rungs = parse_rungs(args.rungs, len(suite['rows']))
    gates = {'max_refusal_rate': float(args.max_refusal_rate),
             'min_content_rate': float(args.min_content_rate)}
    workdir = Path(args.workdir) if args.workdir else \
        Path(args.plan_out or args.manifest_out or '.').parent / 'gguf-search'

    binary = None
    if not args.dry_run:
        binary = Path(args.serve) if args.serve else Path(shutil.which('llama-server') or '')
        if not binary or not Path(binary).is_file():
            raise GGUFSearchRefused(
                'SERVER_MISSING',
                f'--serve {args.serve or "llama-server"} is not an executable file; pass the '
                f'llama-server binary every trial is served with (or --dry-run)')

    def server_factory(adapter, log_path):
        return LlamaServer(binary, base, adapter, ctx=args.ctx, ngl=args.ngl,
                           port=args.port, timeout=args.timeout, log_path=log_path,
                           lib_dirs=args.serve_lib or ())

    return run_gguf_search(
        base=base, source=source, suite=suite, candidates=candidates, rungs=rungs,
        gates=gates, workdir=workdir, server_factory=server_factory, tokens=args.tokens,
        timeout=args.timeout, keep_adapters=args.keep_adapters,
        with_baseline=not args.no_baseline, plan_out=args.plan_out,
        manifest_out=args.manifest_out, dry_run=args.dry_run,
        events_in_report=bool(args.events),
        axis_row=args.rank_row, dtype=args.dtype)


# --------------------------------------------------- axis from capture (GGUF-native)
# Appended as its own section rather than threaded into the loaders above: the search
# below is unchanged, and this adds the one operand a caller with an artifact and suites
# could not supply before -- the direction itself.

def axis_from_records(records, *, gguf=None, method='mean', rank=1, kinds=None,
                      out_path=None):
    """Fit the search's axis from capture records, so no precomputed ``--axis`` is needed.

    Phase 5 task 5.1/5.2 of the parity plan: ``gguf-search`` used to require an axis file
    fitted somewhere else (on HF weights, by another tool). A capture fit produces the same
    rows -- a GGUF capture off the artifact writes the same records contract the HF capture
    writes -- so this bridge fits the axis through ``jdewitt.gguf_capture.fit_axis`` and
    returns the ``AxisSource`` the loop already consumes, one direction per layer.

    ``gguf`` is only used for the width check the command also performs, so a caller that
    fits before naming the artifact still gets a usable source.
    """
    from . import gguf_capture

    if records is None:
        raise GGUFSearchRefused(
            'RECORDS_UNREADABLE',
            'no capture records: an axis is fitted from rows, and no rows were named')
    fitted = gguf_capture.fit_axis(gguf_capture.load_records(records), method=method,
                                   rank=rank, kinds=kinds, out_path=out_path)
    rows = gguf_capture.axis_rows(fitted['payload'])
    layers = {index: np.ascontiguousarray(rows[index]) for index in range(rows.shape[0])}
    source = AxisSource(kind='per-layer', rank=int(rows.shape[1]), width=int(rows.shape[2]),
                        path=str(out_path if out_path is not None else records),
                        sha256=str(fitted['axis_sha256'] or '<unwritten>'),
                        layers=layers)
    if gguf is not None:
        targets, width = lora_targets(gguf)
        if int(source.width) != int(width):
            raise GGUFSearchRefused(
                'AXIS_UNREADABLE',
                f'the fitted axis is {source.width}-wide but {gguf} writes a {width}-wide '
                f'residual stream; the rows were captured at a different width',
                layers=len(layers), targets=len(targets))
    return source
