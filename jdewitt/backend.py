# SPDX-License-Identifier: AGPL-3.0-or-later
"""The runtime-backend boundary: four primitives, one contract, any runtime.

The fit loop and the edit writer both need the same small set of things from a
model: which tensors write the residual stream, what those tensors write for a
prompt, a forward pass with a temporary edit in place, and a durable write. Today
those are reached through two unrelated objects -- :class:`jdewitt.rdo_per_target.TargetModel`
for a torch checkpoint and the GGUF header/writer pair for an artifact on disk --
so nothing can drive "a backend" without knowing which kind it got. This module
names that boundary once.

The four primitives
-------------------
``discover_targets()``
    List the residual-write projections this runtime carries as
    :class:`TargetSpec` values: a stable name, the decoder layer, the writeback
    kind, and the shape in the projection's own ``[out_features, in_features]``
    basis. Pure read; may not mutate weights. Sorted by ``(layer, name)`` so two
    calls on one backend agree.

``collect_activations(prompts, positions, *, names=None)``
    The write each named target makes at the requested positions, for a batch of
    token-id prompts. Returns ``{name: float32 ndarray[n_prompts, n_positions,
    hidden]}`` on the CPU. Pure read; no substitution, no gradient, and it must
    not perturb the weights or the backend's RNG.

``apply_ephemeral_delta(deltas)``
    Context manager. ``deltas`` is ``{name: float32 ndarray[out_features,
    in_features]}`` added to the stored weight: while the block runs the runtime
    behaves as if ``w_eff = w + delta`` for exactly those names. Must be
    reversible: on normal **and** exceptional exit the stored weights are
    bit-identical to what they were before the block, and nested/overlapping
    applies are refused rather than composed. The yielded handle answers
    :meth:`EphemeralDelta.effective_weight` (what the runtime currently reads)
    and, when the backend can run a forward, :meth:`EphemeralDelta.logits`.

``commit_weights(deltas)``
    The only durable mutation. Same delta mapping, same validation. All-or-
    nothing: either every named tensor is written or none is, and the source the
    backend read is never modified. Returns a JSON-able report. A backend that
    owns no weight writer (the fit seam, whose durable output is an axis file)
    raises :class:`jdewitt.errors.BackendPrimitiveUnsupported`, a typed
    ``NotImplementedError`` carrying ``code='BACKEND_PRIMITIVE_UNSUPPORTED'``.

What every primitive shares
---------------------------
* arrays are ``numpy.ndarray``, ``float32`` exactly, C-contiguous, CPU-side.
  A caller holding float64 or torch tensors casts at the call site; a backend
  never silently narrows or widens.
* a delta is additive (``w + delta``), never an absolute replacement, so two
  backends applying the same fitted edit agree on the algebra.
* a name that is not in :meth:`discover_targets` is refused, never ignored: a
  typo'd tensor would otherwise be a silent no-op edit.
* non-finite values, wrong shapes and empty mappings are refused before anything
  runs or is written.

Error vocabulary (stable, mapped by ``jdewitt.errors.error_code``)
------------------------------------------------------------------
``BACKEND_INCOMPLETE``
    The object handed to :func:`require_backend` is missing a primitive or a
    metadata attribute; nothing was called.
``BACKEND_PRIMITIVE_UNSUPPORTED``
    The backend documents this primitive as not implementable (a GGUF file
    cannot run a forward pass for ``collect_activations``; a fit seam has no
    weight writer for ``commit_weights``). Use the other backend, or the
    primitive's own alternative.
``BACKEND_CONTRACT``
    An argument, artifact or return value violates the contract above (shape,
    dtype, name, finiteness, geometry, or an attempt to write over the source).

The two adapters ship here and change no existing code path
-----------------------------------------------------------
:class:`FitSeamBackend` wraps an existing :class:`~jdewitt.rdo_per_target.TargetModel`:
``discover_targets`` -> ``names``/``has``/``weight().shape``; ``collect_activations``
-> ``capture``; ``apply_ephemeral_delta`` -> the same ``functional_call`` override
dict the optimiser builds; ``commit_weights`` -> an optional existing save/apply
hook, else the typed refusal (the fit seam's own durable output is the axis file
written by ``rdo_per_target.save_axis``).

:class:`GGUFBackend` wraps an artifact on disk: ``discover_targets`` from the
GGUF's own tensor table, ``apply_ephemeral_delta`` as validated in-memory staging
(the file is untouched; ``effective_weight`` shows the sum), ``commit_weights``
through the existing ``ggufio.edit_tensors`` writer to a **new** file, and
``collect_activations`` refused with the typed error because a forward pass needs
the torch seam. It imports no torch.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .errors import BackendPrimitiveUnsupported, BackendRefused

# The four primitives, in the order a driver calls them. ``require_backend`` and
# ``capabilities`` read this tuple, so a future primitive is gated the moment it is
# named here instead of the day someone remembers to extend a list.
PRIMITIVES = ('discover_targets', 'collect_activations', 'apply_ephemeral_delta',
              'commit_weights')
# Metadata a driver reads beside the primitives. Checked separately from the
# callables only so a refusal can say which kind of thing is missing.
METADATA = ('backend_id', 'hidden', 'num_layers')

DELTA_DTYPE = np.float32


@dataclass(frozen=True)
class TargetSpec:
    """One residual-write projection, as the backend itself names it.

    ``shape`` is ``(out_features, in_features)``, the basis ``TargetModel.weight``
    returns and the basis a delta is added in -- NOT the GGUF header's
    ``(in, out)`` order. ``kind`` is the backend's own writeback vocabulary
    (``attn_output`` / ``ffn_down`` on the dense and GGUF paths); a backend may
    name others, and a driver must treat it as opaque. A name is opaque too: it is
    only ever fed back to the same backend.
    """

    name: str
    layer: int
    kind: str | None
    shape: tuple[int, int]

    def __post_init__(self):
        name = str(self.name)
        if not name:
            raise ValueError('a target needs a non-empty name')
        if isinstance(self.layer, bool) or not isinstance(self.layer, (int, np.integer)):
            raise ValueError(f'{name}: layer must be an integer, got {self.layer!r}')
        shape = tuple(int(size) for size in self.shape)
        if len(shape) != 2 or any(size <= 0 for size in shape):
            raise ValueError(f'{name}: shape must be two positive ints [out, in], got {self.shape!r}')
        kind = None if self.kind is None else str(self.kind)
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'layer', int(self.layer))
        object.__setattr__(self, 'kind', kind)
        object.__setattr__(self, 'shape', shape)

    def as_dict(self) -> dict:
        """JSON-able form, so a fingerprint can record what a backend discovered."""
        return {'name': self.name, 'layer': self.layer, 'kind': self.kind,
                'shape': [self.shape[0], self.shape[1]]}


class EphemeralDelta(AbstractContextManager):
    """Handle yielded by ``apply_ephemeral_delta``; restores on exit.

    A backend subclasses this and implements :meth:`_revert` plus
    :meth:`effective_weight`. ``logits`` defaults to a typed refusal, because a
    file backend stages weights but cannot decode.
    """

    backend_id = '<unset>'

    def __enter__(self) -> EphemeralDelta:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self._revert()
        return False

    def _revert(self) -> None:
        """Drop the ephemeral state. Must be idempotent and must not raise."""
        raise NotImplementedError

    def effective_weight(self, name: str) -> np.ndarray:
        """``w + delta`` for ``name`` as the runtime reads it, float32 ``[out, in]``."""
        raise BackendPrimitiveUnsupported(
            f'{type(self).__name__} does not expose effective weights',
            primitive='effective_weight', backend_id=self.backend_id)

    def logits(self, input_ids: Sequence[Sequence[int]]) -> np.ndarray:
        """``float32 [batch, seq, vocab]`` with the delta applied, or a typed refusal."""
        raise BackendPrimitiveUnsupported(
            f'{type(self).__name__} cannot run a forward pass; its apply is a staged '
            f'weight view, not a runtime',
            primitive='logits', backend_id=self.backend_id)


@runtime_checkable
class RuntimeBackend(Protocol):
    """The boundary. Four primitives and three metadata fields; nothing else.

    ``runtime_checkable`` only proves the attributes exist -- it cannot check a
    signature. :func:`require_backend` is the real gate: it names what is missing
    and raises ``BACKEND_INCOMPLETE`` before any primitive is called. The precise
    contract for each primitive is in this module's docstring and repeated on
    each method.
    """

    backend_id: str
    hidden: int
    num_layers: int

    def discover_targets(self) -> list[TargetSpec]:
        """Residual-write projections, sorted by ``(layer, name)``.

        Each ``TargetSpec.shape`` is ``(out_features, in_features)`` -- the basis a
        delta is added in. Pure read: no weight, buffer or RNG state may change.
        Calling it twice on one backend returns the same names, order and shapes.
        """
        ...

    def collect_activations(self, prompts: Sequence[Sequence[int]],
                            positions: Sequence[int], *,
                            names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """What each named target writes, as ``float32 [n_prompts, n_positions, hidden]``.

        ``prompts`` is a sequence of equal-shape-agnostic token-id sequences; every
        position must index every prompt. ``names=None`` means every discovered
        target. Arrays are CPU-side, float32, C-contiguous. Pure read: the forward
        runs with no substitution and no gradient, and must not perturb weights or
        RNG. Raising ``BackendPrimitiveUnsupported`` is the honest answer for a
        runtime that cannot run a forward at all.
        """
        ...

    def apply_ephemeral_delta(self, deltas: Mapping[str, np.ndarray]) -> EphemeralDelta:
        """Temporarily make the runtime read ``w + delta`` for the named targets.

        ``deltas`` is ``{name: float32 [out_features, in_features]}``; every name
        must come from :meth:`discover_targets` and every shape must equal its
        ``TargetSpec.shape``. Returns a context manager whose block may only add the
        delta: on normal and exceptional exit the stored weights must be
        bit-identical to the pre-block state. Nested applies are refused, not
        composed. Nothing here is durable -- that is :meth:`commit_weights`.
        """
        ...

    def commit_weights(self, deltas: Mapping[str, np.ndarray]) -> dict:
        """Durably write ``w + delta``; all-or-nothing, source never modified.

        Same mapping and validation as :meth:`apply_ephemeral_delta`. Returns a
        JSON-able report naming what was written. On any refusal nothing is
        written; on success the source the backend read is byte-identical, so the
        write is reversible by keeping it. A backend with no weight writer must
        raise :class:`jdewitt.errors.BackendPrimitiveUnsupported` rather than
        writing something adjacent (an axis file, a plan) and calling it a commit.
        """
        ...


# ---------- the boundary gate ----------

def _present(candidate, name: str) -> bool:
    if name in PRIMITIVES:
        return callable(getattr(candidate, name, None))
    value = getattr(candidate, name, None)
    return value is not None


def capabilities(candidate) -> dict[str, bool]:
    """Which primitives (and metadata fields) an object provides; no raising.

    A driver can print this to explain a refusal, and :func:`require_backend`
    reads the same predicate, so the two cannot disagree about "missing".
    """
    return {name: _present(candidate, name) for name in (*PRIMITIVES, *METADATA)}


def require_backend(candidate, *, required: Iterable[str] = PRIMITIVES) -> RuntimeBackend:
    """Return ``candidate`` if it satisfies the boundary, else refuse by name.

    ``required`` defaults to the four primitives; the metadata fields are always
    checked because no driver can size a delta or report a fingerprint without
    them. The refusal is ``BACKEND_INCOMPLETE`` and carries ``missing`` as a fact,
    so a caller branches on the code and a human reads the list -- nothing was
    called and no default was substituted.
    """
    missing = [name for name in (*tuple(required), *METADATA) if not _present(candidate, name)]
    if missing:
        raise BackendRefused(
            'BACKEND_INCOMPLETE',
            f'{type(candidate).__name__} does not satisfy the runtime-backend boundary: '
            f'missing {missing}. A backend supplies '
            f'{", ".join(PRIMITIVES)} and the metadata {", ".join(METADATA)}; '
            f'wrap the runtime in one of the adapters in jdewitt.backend instead of '
            f'passing it through',
            missing=missing, backend=type(candidate).__name__)
    return candidate


# ---------- shared delta validation ----------

def _spec_map(specs: Iterable[TargetSpec]) -> dict[str, TargetSpec]:
    out: dict[str, TargetSpec] = {}
    for spec in specs:
        if not isinstance(spec, TargetSpec):
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'discover_targets returned {type(spec).__name__}; every entry must be a '
                f'TargetSpec')
        if spec.name in out:
            raise BackendRefused('BACKEND_CONTRACT',
                                 f'discover_targets returned {spec.name!r} twice')
        out[spec.name] = spec
    return out


def validate_deltas(deltas: Mapping[str, np.ndarray],
                    specs: Mapping[str, TargetSpec]) -> dict[str, np.ndarray]:
    """Check a delta mapping against discovery; return float32 C-order copies.

    Refuses (``BACKEND_CONTRACT``, naming the tensor and the reason): a non-
    mapping, an empty mapping, a name discovery did not offer, a shape that is not
    exactly ``spec.shape``, a non-float32 array, or a non-finite value. Copies are
    made so a caller mutating its array after the call cannot move a committed or
    ephemeral weight behind the backend's back.
    """
    if not isinstance(deltas, Mapping):
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'deltas must be a mapping of {{name: float32 array}}, got '
            f'{type(deltas).__name__}')
    if not deltas:
        raise BackendRefused(
            'BACKEND_CONTRACT',
            'deltas is empty: an apply or commit with nothing in it is a caller bug, '
            'not a no-op mode')
    validated: dict[str, np.ndarray] = {}
    unknown = sorted((name for name in deltas if name not in specs), key=str)
    if unknown:
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'{len(unknown)} delta name(s) are not targets this backend discovered: '
            f'{unknown[:8]}. A name that discovery did not offer would be a silent '
            f'no-op edit; call discover_targets() and use its names',
            unknown=unknown, offered=sorted(specs)[:8])
    for name, value in deltas.items():
        spec = specs[name]
        if not isinstance(value, np.ndarray) and hasattr(value, 'detach'):
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{name}: delta is a {type(value).__name__}, not a numpy array. Convert at '
                f'the call site (value.detach().cpu().numpy()); the boundary does not reach '
                f'into a runtime tensor',
                name=name, dtype=type(value).__name__)
        array = np.asarray(value)
        if array.dtype != DELTA_DTYPE:
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{name}: delta dtype is {array.dtype}, the boundary is float32 exactly. '
                f'Cast at the call site (array.astype(np.float32)); a backend does not '
                f'silently narrow or widen a measured edit',
                name=name, dtype=str(array.dtype))
        if tuple(array.shape) != spec.shape:
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{name}: delta shape {tuple(array.shape)} != discovered [out, in] '
                f'{spec.shape}. A delta is added to the projection weight in its own '
                f'basis; a transposed or truncated array edits different weights',
                name=name, shape=list(array.shape), expected=list(spec.shape))
        if array.size and not np.isfinite(array).all():
            bad = int(np.count_nonzero(~np.isfinite(array)))
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{name}: {bad} of {array.size} delta values are NaN/Inf; storing one '
                f'would poison the weights',
                name=name, nonfinite=bad)
        validated[name] = np.ascontiguousarray(array, dtype=DELTA_DTYPE).copy()
    return validated


def _ids_array(prompts: Sequence[Sequence[int]], positions: Sequence[int]) -> tuple[list[list[int]], list[int]]:
    """Validate token-id prompts / positions for ``collect_activations``."""
    if isinstance(prompts, (str, bytes)) or not isinstance(prompts, (Sequence, np.ndarray)):
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'prompts must be a sequence of token-id sequences, got '
            f'{type(prompts).__name__}')
    if isinstance(prompts, np.ndarray) and prompts.ndim != 2:
        raise BackendRefused(
            'BACKEND_CONTRACT',
            f'prompts ndarray must be 2-D [n_prompts, seq], got shape {prompts.shape}')
    rows = [list(row) for row in prompts]
    if not rows:
        raise BackendRefused('BACKEND_CONTRACT',
                             'prompts is empty: there is no activation to collect')
    cut = [int(position) for position in positions]
    if not cut:
        raise BackendRefused('BACKEND_CONTRACT',
                             'positions is empty: there is no activation to collect')
    for index, row in enumerate(rows):
        if not row:
            raise BackendRefused('BACKEND_CONTRACT',
                                 f'prompt {index} carries no token ids')
        for position in cut:
            if position < 0 or position >= len(row):
                raise BackendRefused(
                    'BACKEND_CONTRACT',
                    f'position {position} is outside prompt {index} ({len(row)} token ids). '
                    f'Positions must be valid for every prompt: the result is one '
                    f'[n_prompts, n_positions, hidden] block, so a ragged read cannot be '
                    f'represented',
                    prompt=index, position=position, length=len(row))
    return rows, cut


def _to_numpy(value, *, name: str = 'array') -> np.ndarray:
    """torch tensor (or array-like) -> float32 C-order numpy, without importing torch."""
    if isinstance(value, np.ndarray):
        array = value
    elif hasattr(value, 'detach'):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    array = np.asarray(array)
    if array.dtype != DELTA_DTYPE:
        array = array.astype(DELTA_DTYPE)
    return np.ascontiguousarray(array)


# ---------- adapter 1: the existing fit seam ----------

class FitSeamBackend:
    """The boundary over an existing :class:`~jdewitt.rdo_per_target.TargetModel`.

    Nothing about ``fit`` changes: this adapter calls the seam's own methods and
    builds the same override dict the optimiser builds (``w + delta`` instead of
    ``w - outer(...)``, which is the same additive algebra with the delta already
    computed).

    ``commit_weights`` is the one primitive a fit seam does not inherently own:
    ``fit``'s durable output is an axis file (``rdo_per_target.save_axis``), not
    edited weights. Pass ``commit=callable(deltas) -> mapping`` to wire an existing
    save/apply hook; without one the primitive raises
    :class:`jdewitt.errors.BackendPrimitiveUnsupported` with
    ``code='BACKEND_PRIMITIVE_UNSUPPORTED'`` rather than inventing a writer.
    """

    def __init__(self, seam, *, layers: Sequence[int] | None = None,
                 kinds: Sequence[str] | None = None, commit=None):
        from .rdo_per_target import DEFAULT_KINDS, KIND_SUFFIX, TargetModel

        if not isinstance(seam, TargetModel):
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'FitSeamBackend drives a TargetModel seam, got {type(seam).__name__}; '
                f'wrap a bare module in rdo_per_target.LinearTarget first')
        self._seam = seam
        self._layers = (list(range(int(seam.num_layers))) if layers is None
                        else [int(layer) for layer in layers])
        self._kinds = list(DEFAULT_KINDS if kinds is None else kinds)
        for kind in self._kinds:
            if kind not in KIND_SUFFIX:
                raise BackendRefused(
                    'BACKEND_CONTRACT',
                    f'unknown writeback kind {kind!r}; the fit seam knows '
                    f'{sorted(KIND_SUFFIX)}')
        self._commit = commit
        self.backend_id = f'rdo-fit:{getattr(seam, "model_id", "<unset>")}'
        self.hidden = int(seam.hidden)
        self.num_layers = int(seam.num_layers)

    def discover_targets(self) -> list[TargetSpec]:
        """``seam.names(layers, kinds)``, with each name's frozen ``[out, in]`` shape.

        Reads each weight once to learn its shape; on a 4-bit seam that is the
        same lazy densify the first optimiser step performs. Pure with respect to
        values: nothing is written back.
        """
        from .rdo_per_target import STACK_LAYER, SUFFIX_KIND

        specs = []
        for name in self._seam.names(self._layers, self._kinds):
            match = STACK_LAYER.search(name)
            if match is None:  # pragma: no cover - names() only returns matching names
                raise BackendRefused(
                    'BACKEND_CONTRACT',
                    f'{name} is not a decoder writeback name this adapter can place')
            kind = next((kind for suffix, kind in SUFFIX_KIND.items()
                         if name.endswith('.' + suffix)), None)
            weight = self._seam.weight(name)
            specs.append(TargetSpec(
                name=name,
                layer=int(match.group(2)),
                kind=kind,
                shape=(int(weight.shape[0]), int(weight.shape[1]))))
        return sorted(specs, key=lambda spec: (spec.layer, spec.name))

    def collect_activations(self, prompts: Sequence[Sequence[int]],
                            positions: Sequence[int], *,
                            names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """``seam.capture`` per prompt, sliced to ``positions`` and stacked.

        One ``[n_prompts, n_positions, hidden]`` float32 CPU block per target, in
        the order ``discover_targets`` returns them. A seam that cannot capture
        raises ``NotImplementedError``; it is translated to the typed
        ``BACKEND_PRIMITIVE_UNSUPPORTED`` so callers see the boundary's vocabulary.
        """
        import torch

        specs = {spec.name: spec for spec in self.discover_targets()}
        wanted = list(specs) if names is None else [str(name) for name in names]
        unknown = [name for name in wanted if name not in specs]
        if unknown:
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{unknown[:4]} are not targets this seam discovered',
                unknown=unknown)
        rows, cut = _ids_array(prompts, positions)
        collected: dict[str, list[np.ndarray]] = {name: [] for name in wanted}
        for index, row in enumerate(rows):
            ids = torch.as_tensor(row, dtype=torch.long, device=self._seam.device)
            try:
                seen = self._seam.capture(wanted, ids)
            except NotImplementedError as error:
                raise BackendPrimitiveUnsupported(
                    f'this fit seam cannot capture target outputs: {error}',
                    primitive='collect_activations', backend_id=self.backend_id) from error
            for name in wanted:
                if name not in seen:
                    raise BackendRefused(
                        'BACKEND_CONTRACT',
                        f'seam.capture did not return {name!r} for prompt {index}',
                        name=name)
                block = seen[name]
                picked = block[cut] if hasattr(block, '__getitem__') else block
                array = _to_numpy(picked, name=name)
                expected = (len(cut), specs[name].shape[0])
                if tuple(array.shape) != expected:
                    raise BackendRefused(
                        'BACKEND_CONTRACT',
                        f'{name}: capture returned {tuple(array.shape)} for positions '
                        f'{list(cut)}, expected {expected} ([n_positions, out_features])',
                        name=name, shape=list(array.shape), expected=list(expected))
                collected[name].append(array)
        return {name: np.ascontiguousarray(np.stack(blocks), dtype=DELTA_DTYPE)
                for name, blocks in collected.items()}

    def apply_ephemeral_delta(self, deltas: Mapping[str, np.ndarray]) -> EphemeralDelta:
        """The optimiser's ``functional_call`` override, from an additive delta."""
        import torch

        specs = _spec_map(self.discover_targets())
        validated = validate_deltas(deltas, specs)
        overrides, base = {}, {}
        for name, delta in validated.items():
            weight = self._seam.weight(name)
            base[name] = weight.detach()
            moved = weight + torch.from_numpy(delta).to(device=weight.device, dtype=weight.dtype)
            overrides[name] = moved.to(self._seam.dtype)
        return _SeamDelta(self, validated, base, overrides)

    def commit_weights(self, deltas: Mapping[str, np.ndarray]) -> dict:
        """Delegate to the wired save/apply hook, or refuse with the typed error."""
        specs = _spec_map(self.discover_targets())
        validated = validate_deltas(deltas, specs)
        if self._commit is None:
            raise BackendPrimitiveUnsupported(
                'this fit seam has no weight writer: fit() returns axis directions and '
                'rdo_per_target.save_axis writes them to an axis file, which the edit '
                'path applies downstream. Pass commit=<callable> to FitSeamBackend to '
                'wire an existing save/apply hook, or commit through a GGUFBackend / '
                'the backend that owns the runtime',
                primitive='commit_weights', backend_id=self.backend_id)
        report = self._commit(validated)
        if not isinstance(report, Mapping):
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'the commit hook returned {type(report).__name__}; it must return a '
                f'JSON-able mapping describing what it wrote')
        return dict(report)


class _SeamDelta(EphemeralDelta):
    """Ephemeral state for :class:`FitSeamBackend`: an override dict, nothing mutated."""

    def __init__(self, backend: FitSeamBackend, deltas: Mapping[str, np.ndarray],
                 base: Mapping[str, Any], overrides: Mapping[str, Any]):
        self.backend_id = backend.backend_id
        self._backend = backend
        self._deltas = dict(deltas)
        self._base = dict(base)
        self._overrides = dict(overrides)
        self._reverted = False

    def _revert(self) -> None:
        self._overrides.clear()
        self._reverted = True

    def effective_weight(self, name: str) -> np.ndarray:
        if name in self._deltas:
            return _to_numpy(self._base[name] + self._deltas[name], name=name)
        return _to_numpy(self._base[name] if name in self._base else self._backend._seam.weight(name))

    def logits(self, input_ids: Sequence[Sequence[int]]) -> np.ndarray:
        import torch

        ids = torch.as_tensor(np.asarray(input_ids), dtype=torch.long,
                              device=self._backend._seam.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        return _to_numpy(self._backend._seam.logits(ids, self._overrides))


# ---------- adapter 2: a GGUF artifact on disk ----------

class GGUFBackend:
    """The boundary over a GGUF artifact, entirely torch-free.

    ``discover_targets`` reads the header's tensor table; ``apply_ephemeral_delta``
    validates and stages the deltas in memory (``effective_weight`` returns the
    dequantized stored weight plus the delta -- the artifact on disk is never
    touched); ``commit_weights`` calls the existing ``ggufio.edit_tensors`` writer
    to a new artifact, so the source stays pristine and the commit is reversible by
    keeping it. ``collect_activations`` is refused: a file cannot run a forward
    pass, and this adapter will not pretend a stored weight *is* an activation.

    3-D stacked expert tensors are discovered by ``ggufgeom`` but are not
    representable in the boundary's 2-D ``[out, in]`` delta, so they are listed in
    :attr:`unsupported_targets` rather than silently dropped.
    """

    def __init__(self, artifact, *, out_path=None):
        from .ggufgeom import (discover_writeback_targets, gguf_weight_shapes,
                               inferred_hidden_width, writeback_suffix)

        path = Path(artifact)
        if not path.is_file():
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{path} is not a file: a GGUFBackend reads an artifact on disk',
                artifact=str(path))
        shapes = gguf_weight_shapes(path, include_experts=True)
        hidden = inferred_hidden_width(shapes)
        if hidden is None:
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{path.name} carries no residual-write projection, so there is no '
                f'target a direction could name',
                artifact=str(path))
        self._artifact = path
        self._out_path = None if out_path is None else Path(out_path)
        self._hidden = int(hidden)
        discovered = discover_writeback_targets(shapes, self._hidden)
        specs, unsupported = [], []
        for layer, names in sorted(discovered['targets'].items()):
            for name in names:
                dims = shapes[name]
                if len(dims) != 2:
                    unsupported.append(name)
                    continue
                specs.append(TargetSpec(
                    name=name, layer=int(layer), kind=writeback_suffix(name),
                    shape=(int(dims[1]), int(dims[0]))))
        if not specs:
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{path.name} offers no 2-D residual-write projection at hidden width '
                f'{self._hidden}; discovery saw {sorted(discovered["targets"])}',
                artifact=str(path))
        self._specs = _spec_map(specs)
        self.unsupported_targets = tuple(sorted(unsupported))
        self._active: dict[str, np.ndarray] | None = None
        self.backend_id = f'gguf:{path.name}:{path.stat().st_size}'
        self.hidden = self._hidden
        self.num_layers = max(spec.layer for spec in specs) + 1

    def discover_targets(self) -> list[TargetSpec]:
        """Targets from the artifact's own tensor table; sorted by ``(layer, name)``."""
        return sorted(self._specs.values(), key=lambda spec: (spec.layer, spec.name))

    def collect_activations(self, prompts: Sequence[Sequence[int]],
                            positions: Sequence[int], *,
                            names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Refused: an artifact holds weights, not a forward pass."""
        raise BackendPrimitiveUnsupported(
            'a GGUF artifact has no forward pass, so it cannot say what a target '
            'WRITES at a position. Collect through the torch seam '
            '(FitSeamBackend.collect_activations / rdo_per_target.capture) and pass '
            'the resulting directions to this backend as deltas',
            primitive='collect_activations', backend_id=self.backend_id)

    def apply_ephemeral_delta(self, deltas: Mapping[str, np.ndarray]) -> EphemeralDelta:
        """Stage ``w + delta`` in memory; the file and the stored weights do not move."""
        validated = validate_deltas(deltas, self._specs)
        return _GGUFDelta(self, validated)

    def commit_weights(self, deltas: Mapping[str, np.ndarray]) -> dict:
        """Write ``w + delta`` to a new artifact through ``ggufio.edit_tensors``."""
        from .ggufio import edit_tensors

        validated = validate_deltas(deltas, self._specs)
        out = self._out_path
        if out is None:
            from .rdo_per_target import edited_path

            out = edited_path(self._artifact)
        if out.resolve() == self._artifact.resolve():
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'commit destination {out} is the source artifact; commit writes a new '
                f'file so the source stays pristine, which is what makes the write '
                f'reversible')
        report = edit_tensors(self._artifact, out, deltas=validated)
        return {'backend_id': self.backend_id, 'artifact': str(self._artifact),
                'output': str(out), 'tensors': sorted(validated), 'report': report}


class _GGUFDelta(EphemeralDelta):
    """Staged deltas for a file backend: no stored weight changes, only a view."""

    def __init__(self, backend: GGUFBackend, deltas: Mapping[str, np.ndarray]):
        if backend._active is not None:
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{backend.backend_id} already has an ephemeral delta applied; nested or '
                f'overlapping applies are refused rather than composed, because two '
                f'deltas would make the restore order ambiguous')
        self._backend = backend
        self._deltas = {name: array.copy() for name, array in deltas.items()}
        self._entered = False
        self._reverted = False
        self.backend_id = backend.backend_id

    def __enter__(self) -> _GGUFDelta:
        self._entered = True
        self._backend._active = dict(self._deltas)
        return self

    def _revert(self) -> None:
        if not self._reverted:
            self._entered = False
            self._backend._active = None
            self._reverted = True

    def effective_weight(self, name: str) -> np.ndarray:
        from .ggufio import dequantize_tensor

        if name not in self._backend._specs:
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{name} is not a target this artifact discovered',
                name=name)
        weight = np.ascontiguousarray(dequantize_tensor(self._backend._artifact, name),
                                      dtype=DELTA_DTYPE)
        spec = self._backend._specs[name]
        if tuple(weight.shape) != spec.shape:
            raise BackendRefused(
                'BACKEND_CONTRACT',
                f'{name}: the artifact dequantizes to {tuple(weight.shape)}, discovery '
                f'declared {spec.shape}; the header and the data disagree',
                name=name, shape=list(weight.shape), expected=list(spec.shape))
        if self._entered and not self._reverted and name in self._deltas:
            weight = weight + self._deltas[name]
        return weight


__all__ = ['DELTA_DTYPE', 'EphemeralDelta', 'FitSeamBackend', 'GGUFBackend', 'METADATA',
           'PRIMITIVES', 'RuntimeBackend', 'TargetSpec', 'capabilities', 'require_backend',
           'validate_deltas']
