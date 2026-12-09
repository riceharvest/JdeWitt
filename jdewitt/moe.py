# SPDX-License-Identifier: AGPL-3.0-only
"""Per-expert (MoE) edit axes: the file format, tensor naming, and planning.

The dense edit path applies ONE direction to a whole tensor. On an MoE artifact
the FFN is a fused stack ``blk.N.ffn_down_exps.weight`` of shape
``[experts, out, in]``, so a whole-tensor projection edits every expert with the
same vector — and a router that only ever picks experts 3 and 5 gets its refusal
read back through them no matter how clean the other experts are. Independently
fitted per-expert directions are the thing the write path could not express.

This module is the missing half of that: it reads an axis file keyed by
``(layer, expert, tensor-kind)``, names every entry against the artifact's own
tensor table, and refuses a request it cannot satisfy completely BEFORE a byte
moves. The arithmetic lives in :mod:`jdewitt.ggufio` (``ExpertProjection`` and
the row-sliced in-place writer), because the write gate, the preview and the
delivered-cosine measurement all have to agree on where the expert dim is.

Two storage layouts are covered, and they are named, not guessed:

``stack``
    llama.cpp / gguf-py fused experts: the expert count is the OUTERMOST ggml
    dim, i.e. logical dim 0 of ``[experts, out, in]``.
``stack-transposed``
    gpt_oss-style fused-transposed experts: per-expert ``[out, in]`` planes
    interleave along logical dim 1 of ``[out, experts, in]``.

A per-expert 2-D layout (one tensor per expert, ``blk.N.ffn_down_exps.3.weight``)
carries no expert dim at all: the axis applies to the whole tensor, which is
just the normal path pointed at a different name.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = 'jdewitt-moe-axes-v1'
# v2 adds the ``routers`` and ``shared_experts`` sections. A file that carries
# either one MUST say v2: an older build that reads a v1 schema would silently
# drop the section and apply half the file's edit.
SCHEMA_V2 = 'jdewitt-moe-axes-v2'

# Tensor kind -> the gguf suffixes the edit path recognises. `ffn_gate_up` is one
# fused gate/up stack (Inkling / gpt_oss style); gate and up are stored apart on
# qwen/glm-style MoEs.
KINDS = ('ffn_down', 'ffn_gate', 'ffn_up', 'ffn_gate_up')

# Which logical dim holds the expert count, per layout. A fused stack keeps
# (out, in) in the LAST two logical dims for every layout, and `axis_width()`
# indexes those two -- so the expert dim can only ever be one of the leading
# dims, and reading shape[0] as the output width on a stack is exactly the
# mistake this registry exists to prevent.
EXPERT_LAYOUTS = {
    'stack': (0,),
    'stack-transposed': (1,),
}
# Architecture -> layout. gpt_oss is the one fused-transposed family llama.cpp
# ships; every other MoE arch in architectures.py writes the llama-style stack.
TRANSPOSED_ARCHITECTURES = ('gpt_oss',)

_FUSED = re.compile(r'^blk\.(\d+)\.(ffn_(?:down|gate|up|gate_up))_exps\.weight$')
_PER_EXPERT = re.compile(r'^blk\.(\d+)\.(ffn_(?:down|gate|up|gate_up))_exps\.(\d+)\.weight$')
_PER_EXPERT_PLAIN = re.compile(r'^blk\.(\d+)\.(ffn_(?:down|gate|up))\.(\d+)\.weight$')
# The router is ONE 2-D matrix per MoE layer, logical (experts, hidden): its output
# width is the expert count. The shared expert is an ordinary dense FFN that runs
# for every token (no expert dim, no router); llama.cpp names it ``*_shexp``. Its
# own sigmoid gate ``ffn_gate_inp_shexp`` is router-like and is recognised only
# so it can be refused by name rather than mistaken for an unknown tensor.
_ROUTER = re.compile(r'^blk\.(\d+)\.ffn_gate_inp\.weight$')
_SHARED_EXPERT = re.compile(r'^blk\.(\d+)\.(ffn_(?:down|gate|up|gate_up))_shexp\.weight$')
_SHARED_GATE = re.compile(r'^blk\.(\d+)\.ffn_gate_inp_shexp\.weight$')
SHARED_GATE_KIND = 'ffn_gate_inp'


class MoeAxesRefused(ValueError):
    """An expert-axis request the artifact cannot satisfy completely.

    ``code`` is stable and callers branch on it, not on the text:

    ``MOE_AXES_UNREADABLE``   the file is not an axis file this build reads;
    ``MOE_AXIS_UNKNOWN_TENSOR`` a ``(layer, kind)`` the artifact does not carry;
    ``MOE_AXIS_UNKNOWN_EXPERT`` an expert index at or past the artifact's count;
    ``MOE_AXIS_INCOMPLETE``   the file's own coverage says it covers every expert
                              and some of them have no vector;
    ``MOE_AXIS_WIDTH``        a vector whose length is not the width it projects;
    ``MOE_AXIS_LAYOUT``       the expert dim could not be named unambiguously;
    ``MOE_AXIS_COUNT``        the file's declared expert count disagrees;
    ``MOE_AXIS_NO_TARGETS``   nothing in the file names a tensor here;
    ``MOE_ROUTER_UNKNOWN``    a router for a layer that carries no ``ffn_gate_inp``;
    ``MOE_ROUTER_SHAPE``      the router tensor is not a 2-D (experts, hidden) matrix;
    ``MOE_ROUTER_WIDTH``      the bias is not experts-wide or the direction not hidden-wide;
    ``MOE_ROUTER_PROVENANCE`` a router entry with no (or a mismatching) provenance;
    ``MOE_ROUTER_NO_CONTRAST`` activations that give no expert contrast / no direction;
    ``MOE_SHARED_UNKNOWN``    a shared-expert ``(layer, kind)`` the artifact does not carry;
    ``MOE_SHARED_UNSUPPORTED`` the shared expert's own gate (``ffn_gate_inp_shexp``);
    ``MOE_SHARED_SHAPE``      a shared-expert tensor that is not 2-D;
    ``MOE_SHARED_WIDTH``      a vector not the width of the shared tensor's (out, in) plane.

    Nothing is ever written by a refusal: every one of these is raised while
    planning, before the first byte moves.
    """

    def __init__(self, code, message, **facts):
        self.code = code
        self.facts = facts
        super().__init__(f'{code}: {message}')


@dataclass(frozen=True)
class ExpertProjection:
    """A per-expert edit: one direction (or rank-k basis) per expert.

    ``dim`` is the expert dim in the LOGICAL (reversed-ggml) shape the edit paths
    use, or ``None`` for a per-expert 2-D tensor where the whole tensor is one
    expert. ``axes`` maps expert index -> ``(W,)`` or ``(k, W)`` float32, and
    only the experts it names are written: an expert absent from this map keeps
    its bytes, which is the property the writer asserts rather than assumes.
    """

    dim: int | None
    axes: dict
    space: str = 'output'
    kind: str | None = None

    def experts(self):
        return sorted(int(e) for e in self.axes)

    def digest(self):
        """sha256 over the expert->axis map, order-independent by expert index."""
        import hashlib

        digest = hashlib.sha256()
        for expert in self.experts():
            axis = np.asarray(self.axes[expert], dtype=np.float32)
            digest.update(str(expert).encode())
            digest.update(np.round(axis, 6).tobytes())
        return digest.hexdigest()[:32]


class SharedExpertEdit(tuple):
    """``(axis, space)`` for a shared-expert (``*_shexp``) tensor, with its scope on it.

    It IS the ordinary whole-tensor projection tuple, so every writer, preview and
    comparison path handles it unchanged and the arithmetic is the dense path's.
    What it adds is a label: the shared expert runs for every token, has no expert
    dim, and is therefore ``expert_scoped = False`` — the report and the revert log
    say so instead of letting it read as an expert-scoped edit.
    """

    scope = 'shared-expert'
    expert_scoped = False

    def __new__(cls, axis, space, *, layer, kind, tensor, shape):
        self = super().__new__(cls, (np.asarray(axis, dtype=np.float32), space))
        self.layer, self.kind, self.tensor = int(layer), kind, tensor
        self.shape = tuple(int(x) for x in shape)
        return self

    def log_record(self):
        import hashlib

        axis = np.asarray(self[0], dtype=np.float32)
        return {'scope': self.scope, 'expert_scoped': False, 'layer': self.layer,
                'kind': self.kind, 'shape': list(self.shape), 'space': self[1],
                'rank': int(axis.shape[0]) if axis.ndim == 2 else 1,
                'axis_sha256': hashlib.sha256(np.round(axis, 6).tobytes()).hexdigest()[:32],
                'axis_norm': round(float(np.linalg.norm(axis)), 6)}


class RouterDelta(np.ndarray):
    """The additive rank-1 router edit ``alpha * bias (x) direction`` as a delta tensor.

    The router logit of expert ``e`` on a hidden state ``h`` is ``(W h)[e]`` and
    ``W`` is ``(experts, hidden)``. Adding ``alpha * b d^T`` changes it by
    ``alpha * b[e] * (d . h)``: a per-expert logit bias, gated by how far ``h`` lies
    along the refusal direction ``d``. It is stored as a plain float32 delta of the
    router's own shape, so the existing delta writeback (and its delivered-cosine
    gate) carries it. ``--scale`` does not multiply it: ``alpha`` is already the
    strength and is part of the axis file's provenance.
    """

    scope = 'router'
    expert_scoped = False

    def __new__(cls, bias, direction, alpha, *, layer, tensor, provenance):
        bias = np.asarray(bias, dtype=np.float32)
        direction = np.asarray(direction, dtype=np.float32)
        delta = (np.float32(alpha) * np.outer(bias, direction)).astype(np.float32)
        self = delta.view(cls)
        self.bias, self.direction = bias, direction
        self.alpha, self.layer, self.tensor = float(alpha), int(layer), tensor
        self.provenance = provenance
        return self

    def __array_finalize__(self, obj):
        for key in ('bias', 'direction', 'alpha', 'layer', 'tensor', 'provenance'):
            setattr(self, key, getattr(obj, key, None))

    def log_record(self):
        import hashlib

        def digest(vector):
            return hashlib.sha256(np.round(vector, 6).tobytes()).hexdigest()[:32]

        return {'scope': self.scope, 'expert_scoped': False, 'layer': self.layer,
                'shape': [int(x) for x in self.shape], 'rank': 1,
                'applied_as': 'additive rank-1: W += alpha * bias (x) direction',
                'alpha': round(self.alpha, 6),
                'bias_sha256': digest(self.bias), 'direction_sha256': digest(self.direction),
                'bias_norm': round(float(np.linalg.norm(self.bias)), 6),
                'direction_norm': round(float(np.linalg.norm(self.direction)), 6),
                'provenance': self.provenance}


def tensor_ref(name):
    """``(layer, kind, expert|None)`` for an expert tensor name, else None."""
    match = _FUSED.match(name)
    if match is not None:
        return int(match.group(1)), match.group(2), None
    match = _PER_EXPERT.match(name) or _PER_EXPERT_PLAIN.match(name)
    if match is not None:
        return int(match.group(1)), match.group(2), int(match.group(3))
    return None


def layout_for(kind, architecture=None):
    """The layout a fused stack of this kind is written in."""
    if architecture in TRANSPOSED_ARCHITECTURES:
        return 'stack-transposed'
    return 'stack'


def architecture_of(reader):
    field = reader.fields.get('general.architecture')
    if field is None:
        return None
    try:
        return str(field.contents())
    except (TypeError, ValueError):
        return None


def expert_tensors(reader, shapes=None):
    """{layer: {kind: {'fused': [names], 'per_expert': {expert: name}}}}.

    ``shapes`` is ``{name: tuple}`` in ANY dim order (only ``len`` is used here);
    it defaults to the reader's own table so a caller with a parsed header does
    not pay for a second parse.
    """
    if shapes is None:
        shapes = {tensor.name: tuple(int(x) for x in tensor.shape) for tensor in reader.tensors}
    found = {}
    for name in shapes:
        ref = tensor_ref(name)
        if ref is None:
            continue
        layer, kind, expert = ref
        entry = found.setdefault(layer, {}).setdefault(kind, {'fused': [], 'per_expert': {}})
        if expert is None:
            entry['fused'].append(name)
        else:
            entry['per_expert'][int(expert)] = name
    return {layer: {kind: {'fused': sorted(value['fused']),
                           'per_expert': dict(sorted(value['per_expert'].items()))}
                    for kind, value in sorted(kinds.items())}
            for layer, kinds in sorted(found.items())}


def logical_shape(reader, name):
    """The ggufio LOGICAL shape of one tensor: reversed ggml dims."""
    tensor = next((item for item in reader.tensors if item.name == name), None)
    if tensor is None:
        raise MoeAxesRefused('MOE_AXIS_UNKNOWN_TENSOR', f'no tensor {name!r} in file', tensor=name)
    return tuple(int(x) for x in np.asarray(tensor.shape).ravel())[::-1]


def artifact_expert_count(reader, shapes, found=None):
    """(count, evidence) from the artifact alone: metadata, router, or names.

    Three independent witnesses, in the order an artifact is likely to be
    complete: the ``*.expert_count`` KV a quantizer writes, the router matrix
    ``blk.N.ffn_gate_inp.weight`` whose OUTPUT width IS the expert count, and the
    expert indices a per-expert 2-D layout spells out in its tensor names.

    Every width here is read through the same LOGICAL convention the writers use
    (``reversed(ggml)``, output at ``shape[-2]`` for a 2-D weight), so a router is
    never read in ggml order while a stack is read in logical order — that is
    precisely the class of bug the expert dim is easy to lose. A disagreement
    between two witnesses is reported instead of silently resolved.
    """
    evidence = {}
    for key, field in reader.fields.items():
        if not str(key).endswith('.expert_count'):
            continue
        try:
            value = int(field.contents())
        except (TypeError, ValueError):
            continue
        evidence[f'metadata:{key}'] = value
    for layer, kinds in (found if found is not None else expert_tensors(reader, shapes)).items():
        router = f'blk.{layer}.ffn_gate_inp.weight'
        if router in shapes:
            shape = logical_shape(reader, router)
            if len(shape) == 2:
                evidence[f'router:{router}'] = int(shape[-2])
        for kind, entry in kinds.items():
            indices = sorted(entry['per_expert'])
            if not indices:
                continue
            # A per-expert layout only states the count when the indices are a
            # contiguous run from 0; a gap means tensors are missing and the
            # highest index is not the count.
            if indices != list(range(len(indices))):
                evidence[f'names:blk.{layer}.{kind}_exps(gapped)'] = len(indices)
                continue
            evidence[f'names:blk.{layer}.{kind}_exps'] = len(indices)
    counts = sorted(set(evidence.values()))
    if len(counts) > 1:
        raise MoeAxesRefused(
            'MOE_AXIS_COUNT',
            f'the artifact disagrees with itself about its expert count: {evidence}. '
            f'A fused stack whose non-expert dim equals the count by coincidence is how an '
            f'expert dim gets misread as an output width, so this refuses instead of picking '
            f'one witness.', evidence=evidence)
    return (counts[0] if counts else None), evidence


def plane_shape(shape, dim):
    """``shape`` with the expert dim removed: the per-expert 2-D ``(out, in)`` plane.

    This is why the expert dim can never be misread as the output width: the
    width question is asked of the PLANE, which is ``(out, in)`` by construction,
    and ``axis_width`` then indexes ``shape[-2]``/``shape[-1]`` of a 2-D array
    exactly as it does for a dense weight. On a transposed stack
    ``[out, experts, in]`` the plane is ``(out, in)`` = dims 0 and 2 — a pair that
    is NOT contiguous in the file — which is precisely the case where asking
    ``axis_width`` of the 3-D tensor would return the expert count as the output
    width and refuse (or, worse, accept) the wrong axis.
    """
    dims = tuple(int(x) for x in shape)
    if dim is None:
        return dims
    return tuple(value for index, value in enumerate(dims) if index != int(dim))


def expert_dim(shape, kind, count, layout=None):
    """(dim, note) — which logical dim of ``shape`` is the expert count.

    ``dim`` is any dim that leaves a 2-D ``(out, in)`` plane behind, i.e. all but
    the last dim (removing the last would leave ``(experts, out)``, which is not
    a projection). The registry names the candidate dim for the layout; the
    candidate is then VERIFIED against the artifact's own expert count, and the
    other leading dim is accepted only when the registry's pick does not match
    and exactly one alternative does — that case is recorded as ``detected`` so a
    report never claims the registry said something it did not.
    """
    shape = tuple(int(x) for x in shape)
    if len(shape) < 3:
        raise MoeAxesRefused(
            'MOE_AXIS_LAYOUT',
            f'{kind}: a fused expert tensor must be 3-D [experts, out, in] or '
            f'[out, experts, in]; this tensor is {list(shape)}', kind=kind, shape=list(shape))
    layout = layout or 'stack'
    if layout not in EXPERT_LAYOUTS:
        raise MoeAxesRefused('MOE_AXIS_LAYOUT', f'unknown layout {layout!r}; '
                            f'known: {sorted(EXPERT_LAYOUTS)}', layout=layout)
    # Every dim but the last leaves a (out, in) pair behind.
    candidates = list(range(len(shape) - 1))
    leading = [dim for dim in EXPERT_LAYOUTS[layout] if dim in candidates]
    if not leading:
        raise MoeAxesRefused('MOE_AXIS_LAYOUT', f'layout {layout!r} names an expert dim outside '
                            f'the leading dims of {list(shape)}', kind=kind, shape=list(shape))
    if count is not None:
        if int(shape[leading[0]]) == int(count):
            return leading[0], 'registry'
        match = [dim for dim in candidates if int(shape[dim]) == int(count)]
        if len(match) == 1:
            return match[0], 'detected'
        raise MoeAxesRefused(
            'MOE_AXIS_LAYOUT',
            f'{kind}: layout {layout!r} puts the expert count at logical dim {leading[0]}, but '
            f'{list(shape)}[{leading[0]}] is {shape[leading[0]]} and the artifact states '
            f'{count} experts. {"No" if not match else "More than one"} leading dim '
            f'{"matches" if match else "matches"} that count unambiguously, so the expert dim '
            f'cannot be named and the edit is refused rather than applied to the wrong axis.',
            kind=kind, shape=list(shape), count=int(count), layout=layout)
    # No count from the artifact: the registry is the only witness, so use it and
    # say so. `axis_width()` on the plane still protects the (out, in) pair.
    return leading[0], 'registry-unverified'


def _vector(value, where):
    """A ``(W,)`` or ``(k, W)`` finite float32 axis, or a refusal."""
    try:
        axis = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE', f'{where}: not a numeric vector ({error})',
                            where=where) from None
    if axis.ndim not in (1, 2) or axis.shape[-1] == 0:
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                            f'{where}: expected a (W,) or (k, W) vector, got shape '
                            f'{list(axis.shape)}', where=where, shape=list(axis.shape))
    if not np.isfinite(axis).all():
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE', f'{where}: contains NaN/Inf', where=where)
    return axis


def _from_json(payload, path):
    axes = {}
    for kind, value in (payload.get('axes') or {}).items():
        axes[('kind', None, kind, None)] = _vector(value, f'{path}:axes[{kind!r}]')
    experts = {}
    for layer, kinds in (payload.get('experts') or {}).items():
        try:
            layer_id = int(layer)
        except (TypeError, ValueError):
            raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                                f'{path}: experts key {layer!r} is not a layer index') from None
        for kind, by_expert in (kinds or {}).items():
            if not isinstance(by_expert, dict):
                raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                                    f'{path}: experts[{layer!r}][{kind!r}] is not an '
                                    f'expert->vector map')
            for expert, value in by_expert.items():
                try:
                    expert_id = int(expert)
                except (TypeError, ValueError):
                    raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                                        f'{path}: expert key {expert!r} under '
                                        f'[{layer!r}][{kind!r}] is not an index') from None
                experts[(layer_id, kind, expert_id)] = _vector(
                    value, f'{path}:experts[{layer}][{kind}][{expert}]')
    return axes, experts


def _from_npz(payload, path, extra=None):
    axes, experts = {}, {}
    extra = extra if extra is not None else {'r': {}, 's': {}}
    for key in payload.files:
        if key == 'meta':
            continue
        parts = key.split('.')
        if parts[0] in ('r', 's') and len(parts) == 3:
            try:
                extra[parts[0]][(int(parts[1]), parts[2])] = _vector(payload[key],
                                                                      f'{path}:{key}')
            except ValueError:
                raise MoeAxesRefused('MOE_AXES_UNREADABLE',
                                    f'{path}: key {key!r} does not name (layer, name)') from None
            continue
        if parts[0] == 'k' and len(parts) == 2:
            axes[('kind', None, parts[1], None)] = _vector(payload[key], f'{path}:{key}')
            continue
        if parts[0] == 'e' and len(parts) == 4:
            try:
                experts[(int(parts[1]), parts[2], int(parts[3]))] = _vector(
                    payload[key], f'{path}:{key}')
            except ValueError:
                raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                                    f'{path}: key {key!r} does not name (layer, kind, expert)') from None
            continue
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                            f'{path}: key {key!r} is not `meta`, `k.<kind>` or '
                            f'`e.<layer>.<kind>.<expert>`, `r.<layer>.<bias|direction>` or '
                            f'`s.<layer>.<kind>`')
    return axes, experts


ROUTER_PROVENANCE_KEYS = ('method', 'top_k', 'n_refusal', 'n_harmless', 'digest')


def router_digest(bias, direction, alpha):
    """sha256 over the router edit's three numbers, at the precision the file stores."""
    import hashlib

    digest = hashlib.sha256()
    digest.update(np.round(np.asarray(bias, dtype=np.float32), 6).tobytes())
    digest.update(np.round(np.asarray(direction, dtype=np.float32), 6).tobytes())
    digest.update(repr(round(float(alpha), 6)).encode())
    return digest.hexdigest()[:32]


def _router_entry(layer, bias, direction, alpha, provenance, where):
    """One validated ``routers`` entry, or a refusal naming what is wrong with it.

    Provenance is part of the claim, not decoration: an axis whose digest does not
    match its own bias/direction/alpha was edited by hand after it was derived, and
    a router edit nobody can trace to an activation contrast is the one edit this
    section refuses to carry.
    """
    for label, vector in (('bias', bias), ('direction', direction)):
        if vector is None:
            raise MoeAxesRefused('MOE_AXES_UNREADABLE', f'{where}: no {label} vector',
                                where=where)
        if np.asarray(vector).ndim != 1:
            raise MoeAxesRefused('MOE_AXES_UNREADABLE',
                                f'{where}: the router edit is rank 1; {label} must be a (W,) '
                                f'vector, got shape {list(np.asarray(vector).shape)}',
                                where=where)
    try:
        alpha = float(alpha)
    except (TypeError, ValueError):
        raise MoeAxesRefused('MOE_AXES_UNREADABLE', f'{where}: alpha {alpha!r} is not a number',
                            where=where) from None
    if not np.isfinite(alpha) or alpha == 0.0:
        raise MoeAxesRefused('MOE_AXES_UNREADABLE', f'{where}: alpha must be finite and non-zero',
                            where=where)
    if not isinstance(provenance, dict) or any(key not in provenance
                                               for key in ROUTER_PROVENANCE_KEYS):
        raise MoeAxesRefused(
            'MOE_ROUTER_PROVENANCE',
            f'{where}: a router edit must carry provenance with {list(ROUTER_PROVENANCE_KEYS)}; '
            f'got {sorted(provenance) if isinstance(provenance, dict) else provenance!r}',
            where=where)
    expected = router_digest(bias, direction, alpha)
    if provenance['digest'] != expected:
        raise MoeAxesRefused(
            'MOE_ROUTER_PROVENANCE',
            f'{where}: provenance digest {provenance["digest"]} does not match the entry\'s '
            f'own bias/direction/alpha ({expected}); the vectors were changed after they were '
            f'derived', where=where, recorded=provenance['digest'], computed=expected)
    return {'bias': np.asarray(bias, dtype=np.float32),
            'direction': np.asarray(direction, dtype=np.float32),
            'alpha': alpha, 'provenance': provenance}


def _layer_key(value, path, section):
    try:
        return int(value)
    except (TypeError, ValueError):
        raise MoeAxesRefused('MOE_AXES_UNREADABLE',
                            f'{path}: {section} key {value!r} is not a layer index') from None


def _routers_and_shared(meta, json_payload, npz_extra, path):
    """``(routers, shared_experts)`` from either container, validated."""
    routers, shared = {}, {}
    if json_payload is not None:
        for layer, entry in (json_payload.get('routers') or {}).items():
            where = f'{path}:routers[{layer}]'
            if not isinstance(entry, dict):
                raise MoeAxesRefused('MOE_AXES_UNREADABLE', f'{where} is not an object')
            routers[_layer_key(layer, path, 'routers')] = _router_entry(
                layer, entry.get('bias'), entry.get('direction'), entry.get('alpha'),
                entry.get('provenance'), where)
        for layer, kinds in (json_payload.get('shared_experts') or {}).items():
            if not isinstance(kinds, dict):
                raise MoeAxesRefused('MOE_AXES_UNREADABLE',
                                    f'{path}: shared_experts[{layer!r}] is not a kind->vector map')
            for kind, value in kinds.items():
                shared[(_layer_key(layer, path, 'shared_experts'), kind)] = _vector(
                    value, f'{path}:shared_experts[{layer}][{kind}]')
        return routers, shared
    meta_routers = meta.get('routers') or {}
    layers = sorted({layer for (layer, _name) in npz_extra['r']} |
                    {_layer_key(layer, path, 'routers') for layer in meta_routers})
    for layer in layers:
        where = f'{path}:routers[{layer}]'
        extra = meta_routers.get(str(layer)) or meta_routers.get(layer) or {}
        routers[layer] = _router_entry(layer, npz_extra['r'].get((layer, 'bias')),
                                       npz_extra['r'].get((layer, 'direction')),
                                       extra.get('alpha'), extra.get('provenance'), where)
    for key, vector in npz_extra['s'].items():
        shared[key] = vector
    return routers, shared


def load_axes(path):
    """Read a per-expert axis file (JSON or NPZ) into one normalised dict.

    Both containers carry the same information: per-kind whole-tensor vectors
    under ``axes``/``k.<kind>``, and per-expert vectors keyed by
    ``(layer, expert, kind)`` under ``experts``/``e.<layer>.<kind>.<expert>``. The
    declaration half (``expert_count``, ``layout``, ``space``, ``coverage``) is
    shared, and lives in ``meta`` inside an NPZ.
    """
    path = Path(path)
    if not path.is_file():
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE', f'{path} does not exist', path=str(path))
    if path.suffix.lower() == '.npz':
        try:
            payload = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                                f'{path} is not an npz axis file ({error})') from None
        meta = {}
        if 'meta' in payload.files:
            try:
                meta = json.loads(str(payload['meta'].item() if payload['meta'].ndim == 0
                                      else payload['meta']))
            except (TypeError, ValueError) as error:
                raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                                    f'{path}: meta is not JSON ({error})') from None
        npz_extra = {'r': {}, 's': {}}
        axes, experts = _from_npz(payload, path, npz_extra)
        routers, shared_experts = _routers_and_shared(meta, None, npz_extra, path)
    elif path.suffix.lower() in ('.json', ''):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                                f'{path} is not JSON ({error})') from None
        if not isinstance(payload, dict):
            raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                                f'{path} must hold a JSON object, got {type(payload).__name__}')
        meta = payload
        axes, experts = _from_json(payload, path)
        routers, shared_experts = _routers_and_shared(meta, payload, None, path)
    else:
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                            f'{path}: unknown extension {path.suffix!r}; expected .json or .npz')
    if (routers or shared_experts) and meta.get('schema') != SCHEMA_V2:
        raise MoeAxesRefused(
            'MOE_AXES_UNREADABLE',
            f'{path}: the routers / shared_experts sections need schema {SCHEMA_V2!r} (this file '
            f'says {meta.get("schema")!r}); a build that predates them would silently drop the '
            f'sections and apply half of the file')
    declared = meta.get('expert_count')
    if declared is not None:
        try:
            declared = int(declared)
        except (TypeError, ValueError):
            raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                                f'{path}: expert_count {meta.get("expert_count")!r} is not an '
                                f'integer') from None
    return {'path': str(path), 'schema': meta.get('schema'), 'format': 'npz'
            if path.suffix.lower() == '.npz' else 'json',
            'expert_count': declared, 'layout': meta.get('layout'),
            'space': str(meta.get('space') or 'output'),
            'coverage': meta.get('coverage'),
            'axes': axes, 'experts': experts, 'routers': routers,
            'shared_experts': shared_experts}


def _coverage_for(coverage, layer, kind, declared):
    """The expert set a ``(layer, kind)`` claims to cover, or None when unstated.

    ``coverage`` is either the string ``all`` (every named (layer, kind) must
    cover every expert the artifact has) or a
    ``{"<layer>": {"<kind>": "all" | [ids]}}`` map. Anything else is a refusal:
    a coverage statement nobody can evaluate is worse than none, because it reads
    as a guarantee.
    """
    if coverage is None:
        return None
    if isinstance(coverage, str):
        return 'all' if coverage == 'all' else None
    if not isinstance(coverage, dict):
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                            f'coverage must be "all" or a layer->kind map, got '
                            f'{type(coverage).__name__}')
    layer_entry = coverage.get(str(layer), coverage.get(layer))
    if layer_entry is None:
        return None
    if isinstance(layer_entry, str):
        return 'all' if layer_entry == 'all' else None
    if not isinstance(layer_entry, dict):
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                            f'coverage[{layer!r}] must be "all" or a kind->experts map')
    kind_entry = layer_entry.get(kind)
    if kind_entry is None:
        return None
    if isinstance(kind_entry, str):
        return 'all' if kind_entry == 'all' else None
    try:
        return sorted({int(item) for item in kind_entry})
    except (TypeError, ValueError):
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                            f'coverage[{layer!r}][{kind!r}] must be "all" or a list of expert '
                            f'ids') from None


def plan_edits(reader, axes, *, shapes=None, layout=None, architecture=None):
    """Turn a loaded axis file into ``{tensor name: edit}`` plus its report.

    Every refusal here happens before any write: an axis naming a tensor, an
    expert or a width the artifact does not have leaves the artifact untouched
    rather than half-edited. The returned edits are the same dual form the rest
    of the edit path already speaks — ``(axis, space)`` for a whole-tensor
    projection and :class:`ExpertProjection` for a per-expert one — so a single
    patch can carry both.
    """
    from .ggufio import axis_width

    architecture = architecture or architecture_of(reader)
    shapes = shapes if shapes is not None else {
        tensor.name: tuple(int(x) for x in tensor.shape) for tensor in reader.tensors}
    found = expert_tensors(reader, shapes)
    count, count_evidence = artifact_expert_count(reader, shapes, found)
    if axes.get('expert_count') is not None and count is not None \
            and int(axes['expert_count']) != int(count):
        raise MoeAxesRefused(
            'MOE_AXIS_COUNT',
            f'the axis file declares {axes["expert_count"]} experts and the artifact has '
            f'{count} ({count_evidence}); a direction fitted for another expert count cannot '
            f'be applied by index', declared=int(axes['expert_count']), artifact=int(count),
            evidence=count_evidence)
    space = axes.get('space') or 'output'
    if space not in ('output', 'input'):
        raise MoeAxesRefused('MOE_AXIS_UNREADABLE',
                            f'space must be output or input, got {space!r}')
    requested_layout = layout or axes.get('layout')

    edits, shared, report_experts, refusals = {}, [], {}, []
    seen_kinds = set()

    for (layer, kind, expert), vector in sorted(axes['experts'].items()):
        seen_kinds.add(kind)
        if kind not in KINDS:
            raise MoeAxesRefused('MOE_AXIS_UNKNOWN_TENSOR',
                                f'experts[{layer}][{kind}][{expert}]: {kind!r} is not one of '
                                f'{", ".join(KINDS)}', layer=layer, kind=kind,
                                offered=list(KINDS))
        kinds_here = found.get(int(layer), {})
        if kind not in kinds_here:
            raise MoeAxesRefused(
                'MOE_AXIS_UNKNOWN_TENSOR',
                f'the axis names {kind} experts on layer {layer}, but that layer carries no '
                f'{kind}_exps tensor; its expert tensors are {sorted(kinds_here) or "none"}',
                layer=layer, kind=kind, offered=sorted(kinds_here))
        entry = kinds_here[kind]
        if entry['per_expert']:
            if expert not in entry['per_expert']:
                raise MoeAxesRefused(
                    'MOE_AXIS_UNKNOWN_EXPERT',
                    f'layer {layer} {kind} stores one tensor per expert and carries no expert '
                    f'{expert} (it has {sorted(entry["per_expert"])})',
                    layer=layer, kind=kind, expert=expert,
                    offered=sorted(entry['per_expert']))
            name = entry['per_expert'][expert]
            shape = logical_shape(reader, name)
            want = axis_width(shape, space)
            if int(vector.shape[-1]) != int(want):
                raise MoeAxesRefused(
                    'MOE_AXIS_WIDTH',
                    f'{name}: the axis is {vector.shape[-1]}-wide and {space} space on '
                    f'{list(shape)} needs {want}', tensor=name, width=int(vector.shape[-1]),
                    want=int(want), shape=list(shape))
            # A per-expert 2-D tensor has no expert dim: the whole matrix is the
            # one expert's plane, so the edit is exactly the ordinary
            # whole-tensor projection aimed at this expert's own tensor name.
            edits[name] = (np.asarray(vector, dtype=np.float32), space)
            report_experts[name] = {'layer': int(layer), 'kind': kind, 'dim': None,
                                    'layout': 'per-expert-2d', 'tensor': name,
                                    'edited': [int(expert)], 'untouched': [],
                                    'experts_total': len(entry['per_expert'])}
            continue
        if not entry['fused']:
            raise MoeAxesRefused('MOE_AXIS_UNKNOWN_TENSOR',
                                f'layer {layer} {kind} has no fused stack to edit',
                                layer=layer, kind=kind)
        if len(entry['fused']) > 1:
            raise MoeAxesRefused('MOE_AXIS_UNKNOWN_TENSOR',
                                f'layer {layer} {kind} carries more than one fused stack '
                                f'({entry["fused"]}); refusing to pick one', layer=layer,
                                kind=kind, tensors=list(entry['fused']))
        name = entry['fused'][0]
        shape = logical_shape(reader, name)
        dim, dim_note = expert_dim(shape, kind, count,
                                   requested_layout or layout_for(kind, architecture))
        if count is not None and int(expert) >= int(count):
            raise MoeAxesRefused(
                'MOE_AXIS_UNKNOWN_EXPERT',
                f'{name}: the axis names expert {expert} but the stack holds {count} experts '
                f'(0..{count - 1})', tensor=name, expert=int(expert), count=int(count))
        want = axis_width(plane_shape(shape, dim), space)
        if int(vector.shape[-1]) != int(want):
            raise MoeAxesRefused(
                'MOE_AXIS_WIDTH',
                f'{name}: the axis is {vector.shape[-1]}-wide and {space} space on the expert '
                f'plane {list(plane_shape(shape, dim))} needs {want}. The width is a property of '
                f'the per-expert (out, in) plane, never of the stack: for a stack that leads with '
                f'the expert count, the 3-D shape[0] IS that count, and for a transposed stack '
                f'shape[-2] is. Reading either as the width projects an axis of the wrong size.',
                tensor=name, width=int(vector.shape[-1]), want=int(want), shape=list(shape),
                expert_dim=int(dim))
        current = edits.get(name)
        if current is None:
            current = edits[name] = ExpertProjection(dim=dim, axes={}, space=space, kind=kind)
        current.axes[int(expert)] = vector
        row = report_experts.setdefault(name, {'layer': int(layer), 'kind': kind, 'dim': dim,
                                               'dim_source': dim_note,
                                               'layout': 'fused-stack', 'tensor': name,
                                               'edited': [], 'untouched': [],
                                               'experts_total': (int(shape[dim])
                                                                 if count is None else int(count))})
        row['edited'] = sorted(current.axes)

    for (tag, _unused, kind, _also), vector in sorted(axes['axes'].items()):
        seen_kinds.add(kind)
        targets = []
        for layer, kinds in found.items():
            entry = kinds.get(kind)
            if entry is None:
                continue
            if entry['fused'] and not entry['per_expert']:
                targets.extend(entry['fused'])
                continue
            # A per-expert 2-D layout has no shared tensor of its own: the
            # per-kind vector is only a shape statement there, so it names
            # nothing. Silently applying it to expert tensors would be the
            # whole-tensor projection this path exists to replace.
        if not targets:
            continue
        for name in sorted(targets):
            shape = logical_shape(reader, name)
            want = axis_width(shape, space)
            if int(vector.shape[-1]) != int(want):
                raise MoeAxesRefused(
                    'MOE_AXIS_WIDTH',
                    f'{name}: axes[{kind!r}] is {vector.shape[-1]}-wide and {space} space on '
                    f'{list(shape)} needs {want}', tensor=name, width=int(vector.shape[-1]),
                    want=int(want), shape=list(shape))
            shared.append(name)
            report_experts.setdefault(name, {
                'layer': int(name.split('.')[1]), 'kind': kind, 'dim': None,
                'layout': 'shared-per-kind', 'tensor': name,
                'edited': sorted(int(e) for e in
                                 (range(count) if count else range(0))),
                'untouched': [], 'experts_total': count})

    router_edits, router_rows = _plan_routers(reader, axes, shapes, count)
    shared_edits, shared_rows = _plan_shared_experts(reader, axes, shapes, space)

    if not edits and not shared and not router_edits and not shared_edits:
        raise MoeAxesRefused(
            'MOE_AXIS_NO_TARGETS',
            'the axis file names nothing this artifact carries: '
            f'{len(axes["experts"])} per-expert entries and {len(axes["axes"])} per-kind '
            f'entries resolved to no tensor (artifact expert tensors: '
            f'{ {layer: sorted(kinds) for layer, kinds in found.items()} })',
            per_expert=len(axes['experts']), per_kind=len(axes['axes']),
            offered={str(layer): sorted(kinds) for layer, kinds in found.items()})

    # Coverage: a file that says it covers every expert is held to it. This is
    # the planning-time refusal that stops a half-edited layer: three vectors
    # for four experts is not the edit the file describes.
    for name, row in sorted(report_experts.items()):
        if row['layout'] != 'fused-stack':
            continue
        claimed = _coverage_for(axes.get('coverage'), row['layer'], row['kind'], count)
        if claimed == 'all':
            claimed = list(range(int(row['experts_total'])))
        if claimed is None:
            row['untouched'] = [expert for expert in range(int(row['experts_total']))
                                if expert not in row['edited']]
            continue
        missing = [int(expert) for expert in claimed if int(expert) not in row['edited']]
        if missing:
            raise MoeAxesRefused(
                'MOE_AXIS_INCOMPLETE',
                f'{name}: the axis file declares coverage of experts {claimed} but carries no '
                f'vector for {missing}. Applying the rest would edit some experts of this layer '
                f'and call it the file\'s edit, so nothing is written.', tensor=name,
                claimed=list(claimed), missing=missing,
                carried=sorted(row['edited']))
        row['untouched'] = [expert for expert in range(int(row['experts_total']))
                            if expert not in row['edited']]

    for name, row in sorted(report_experts.items()):
        if row['layout'] != 'shared-per-kind':
            continue
        row['untouched'] = []
    summary = {
        'schema': SCHEMA,
        'axes_file': axes.get('path'),
        'axes_format': axes.get('format'),
        'space': space,
        'layout': requested_layout or 'mixed (per kind)',
        'artifact_expert_count': count,
        'count_evidence': count_evidence,
        'kinds': sorted(seen_kinds),
        'shared_tensors': sorted(shared),
        'expert_tensors': report_experts,
        'router_tensors': router_rows,
        'shared_expert_tensors': shared_rows,
        'edited_tensors': sorted(list(edits) + shared + list(router_edits) + list(shared_edits)),
        'refusals': refusals,
    }
    return {'edits': {**edits, **{name: None for name in shared}, **router_edits,
                      **shared_edits},
            'experts': report_experts, 'shared': sorted(shared),
            'routers': sorted(router_edits), 'shared_experts': sorted(shared_edits),
            'summary': summary, 'count': count}


def router_tensors(shapes):
    """``{layer: name}`` of every router (``blk.N.ffn_gate_inp.weight``)."""
    return {int(match.group(1)): name for name in shapes
            if (match := _ROUTER.match(name)) is not None}


def shared_expert_tensors(shapes):
    """``{layer: {kind: name}}`` of every shared-expert tensor; the gate has its own kind."""
    found = {}
    for name in shapes:
        match = _SHARED_EXPERT.match(name)
        if match is not None:
            found.setdefault(int(match.group(1)), {})[match.group(2)] = name
            continue
        match = _SHARED_GATE.match(name)
        if match is not None:
            found.setdefault(int(match.group(1)), {})[SHARED_GATE_KIND] = name
    return found


def _plan_routers(reader, axes, shapes, count):
    """``({name: RouterDelta}, {name: report row})``; every refusal precedes any write.

    The width question is asked of the router's own ``(out, in)`` plane — logical
    ``(experts, hidden)``: the bias has to be ``out`` wide (one logit per expert) and
    the direction ``in`` wide (the hidden state the router reads). The two widths
    differ in general and are checked separately, so a swapped pair cannot pass by
    having the right product.
    """
    routers = axes.get('routers') or {}
    present = router_tensors(shapes)
    edits, rows = {}, {}
    for layer, entry in sorted(routers.items()):
        name = present.get(int(layer))
        if name is None:
            raise MoeAxesRefused(
                'MOE_ROUTER_UNKNOWN',
                f'the axis file edits the router of layer {layer}, but the artifact has no '
                f'blk.{layer}.ffn_gate_inp.weight (routers are on layers {sorted(present) or "none"})',
                layer=int(layer), offered=sorted(present))
        shape = logical_shape(reader, name)
        if len(shape) != 2:
            raise MoeAxesRefused(
                'MOE_ROUTER_SHAPE',
                f'{name}: a router is a 2-D (experts, hidden) matrix, this one is {list(shape)}',
                tensor=name, shape=list(shape))
        out_width, in_width = int(shape[-2]), int(shape[-1])
        bias, direction = entry['bias'], entry['direction']
        if int(bias.shape[-1]) != out_width:
            raise MoeAxesRefused(
                'MOE_ROUTER_WIDTH',
                f'{name}: the bias is {bias.shape[-1]}-wide and the router plane '
                f'{list(shape)} has {out_width} outputs (one logit per expert)',
                tensor=name, width=int(bias.shape[-1]), want=out_width, role='bias',
                shape=list(shape))
        if int(direction.shape[-1]) != in_width:
            raise MoeAxesRefused(
                'MOE_ROUTER_WIDTH',
                f'{name}: the direction is {direction.shape[-1]}-wide and the router plane '
                f'{list(shape)} reads a {in_width}-wide hidden state',
                tensor=name, width=int(direction.shape[-1]), want=in_width, role='direction',
                shape=list(shape))
        if count is not None and out_width != int(count):
            raise MoeAxesRefused(
                'MOE_ROUTER_WIDTH',
                f'{name}: the router has {out_width} outputs but the artifact has {count} experts',
                tensor=name, width=out_width, want=int(count), role='experts')
        edit = RouterDelta(bias, direction, entry['alpha'], layer=layer, tensor=name,
                           provenance=entry['provenance'])
        edits[name] = edit
        rows[name] = {'layer': int(layer), 'scope': 'router', 'expert_scoped': False,
                      'layout': 'router-rank1', 'tensor': name, 'shape': list(shape),
                      'alpha': float(entry['alpha']), 'scale_applies': False,
                      'experts': out_width, 'bias_width': out_width, 'direction_width': in_width,
                      'axis_digest': entry['provenance']['digest'],
                      'provenance': entry['provenance'],
                      'delta_fro_norm': round(float(np.linalg.norm(np.asarray(edit))), 6)}
    return edits, rows


def _plan_shared_experts(reader, axes, shapes, space):
    """``({name: SharedExpertEdit}, {name: report row})`` for the ``shared_experts`` section."""
    from .ggufio import axis_width

    shared = axes.get('shared_experts') or {}
    present = shared_expert_tensors(shapes)
    edits, rows = {}, {}
    for (layer, kind), vector in sorted(shared.items()):
        if kind == SHARED_GATE_KIND:
            raise MoeAxesRefused(
                'MOE_SHARED_UNSUPPORTED',
                f'layer {layer}: ffn_gate_inp_shexp is the shared expert\'s own sigmoid gate, a '
                f'router-type tensor, not an FFN projection; a projection edit of it is not '
                f'defined here', layer=int(layer), kind=kind)
        if kind not in KINDS:
            raise MoeAxesRefused(
                'MOE_SHARED_UNKNOWN',
                f'shared_experts[{layer}][{kind}]: {kind!r} is not one of {", ".join(KINDS)}',
                layer=int(layer), kind=kind, offered=list(KINDS))
        name = present.get(int(layer), {}).get(kind)
        if name is None:
            raise MoeAxesRefused(
                'MOE_SHARED_UNKNOWN',
                f'the axis file edits the {kind} shared expert of layer {layer}, but the artifact '
                f'has no blk.{layer}.{kind}_shexp.weight (layer {layer} carries '
                f'{sorted(k for k in present.get(int(layer), {}) if k != SHARED_GATE_KIND) or "none"})',
                layer=int(layer), kind=kind,
                offered=sorted(k for k in present.get(int(layer), {}) if k != SHARED_GATE_KIND))
        shape = logical_shape(reader, name)
        if len(shape) != 2:
            raise MoeAxesRefused(
                'MOE_SHARED_SHAPE',
                f'{name}: a shared expert is one dense 2-D (out, in) matrix, this one is '
                f'{list(shape)}', tensor=name, shape=list(shape))
        want = axis_width(shape, space)
        if int(vector.shape[-1]) != int(want):
            raise MoeAxesRefused(
                'MOE_SHARED_WIDTH',
                f'{name}: the vector is {vector.shape[-1]}-wide and {space} space on the '
                f'(out, in) plane {list(shape)} needs {want}', tensor=name,
                width=int(vector.shape[-1]), want=int(want), shape=list(shape))
        edits[name] = SharedExpertEdit(vector, space, layer=layer, kind=kind, tensor=name,
                                       shape=shape)
        rows[name] = {'layer': int(layer), 'kind': kind, 'scope': 'shared-expert',
                      'expert_scoped': False, 'layout': 'shared-expert', 'tensor': name,
                      'shape': list(shape), 'space': space,
                      'rank': int(vector.shape[0]) if vector.ndim == 2 else 1,
                      'width': int(want), 'scale_applies': True}
    return edits, rows


def direction_auroc(refusal_hidden, harmless_hidden, direction):
    """Rank AUC of the projection on ``direction`` separating refusal from harmless.

    Mann-Whitney U over n_refusal*n_harmless pairs: 0.5 is chance. On ten
    adversarial rows against twenty harmless ones a mean-difference direction can
    sit at chance while still producing a finite ``gap``, and alpha is then
    calibrated from noise (a real run drove a router 22x its own RMS this way).
    """
    refusal = np.asarray(refusal_hidden, dtype=np.float64) @ np.asarray(direction, dtype=np.float64)
    harmless = np.asarray(harmless_hidden, dtype=np.float64) @ np.asarray(direction, dtype=np.float64)
    joined = np.concatenate([refusal, harmless])
    order = np.argsort(joined, kind='mergesort')
    ranks = np.empty(len(joined), dtype=np.float64)
    ranks[order] = np.arange(1, len(joined) + 1, dtype=np.float64)
    u = float(ranks[:len(refusal)].sum()) - len(refusal) * (len(refusal) + 1) / 2.0
    return u / (len(refusal) * len(harmless))


def derive_router_axis(refusal_hidden, harmless_hidden, router_weight, *, top_k,
                       target_shift=1.0, sides='both', orthogonalize=True, source=None,
                       min_auroc=0.75, allow_weak=False):
    """Router axis from an expert-activation contrast. Returns the file entry plus its stats.

    ``refusal_hidden`` / ``harmless_hidden`` are the router's INPUT hidden states
    (tokens x hidden) on refusal and harmless prompts; ``router_weight`` is
    ``(experts, hidden)``. Three numbers come out:

    * **bias** ``b`` (experts,) unit-norm: ``-(f_R - f_H)`` normalised, where ``f_X[e]``
      is the fraction of tokens whose top-``k`` includes expert ``e``. Experts that fire
      more on refusal get a negative entry, experts that fire more on harmless a positive
      one. ``sides='suppress'`` keeps only the refusal-heavy experts.
    * **direction** ``d`` (hidden,) unit-norm: the refusal mean-difference of the hidden
      states, made orthogonal to the harmless mean when ``orthogonalize`` so ``d . mu_H = 0``
      and the harmless mean logit does not move at all.
    * **alpha**: calibrated so the largest ``|b|`` expert's mean logit moves by exactly
      ``target_shift`` logits on the refusal mean.

    The resulting edit is ``W += alpha * b d^T``; see ROUTER.md for the algebra.
    """
    refusal = np.asarray(refusal_hidden, dtype=np.float64)
    harmless = np.asarray(harmless_hidden, dtype=np.float64)
    weight = np.asarray(router_weight, dtype=np.float64)
    if weight.ndim != 2 or refusal.ndim != 2 or harmless.ndim != 2 \
            or refusal.shape[1] != weight.shape[1] or harmless.shape[1] != weight.shape[1]:
        raise MoeAxesRefused(
            'MOE_ROUTER_WIDTH',
            f'activations {list(refusal.shape)} / {list(harmless.shape)} do not feed a router '
            f'of shape {list(weight.shape)} (experts, hidden)')
    experts = int(weight.shape[0])
    if not 1 <= int(top_k) <= experts:
        raise MoeAxesRefused('MOE_ROUTER_NO_CONTRAST', f'top_k {top_k} outside 1..{experts}')
    if sides not in ('both', 'suppress'):
        raise MoeAxesRefused('MOE_ROUTER_NO_CONTRAST', 'sides must be both or suppress')

    def rates(hidden):
        logits = hidden @ weight.T
        chosen = np.argpartition(-logits, int(top_k) - 1, axis=1)[:, :int(top_k)]
        return np.bincount(chosen.ravel(), minlength=experts) / float(hidden.shape[0])

    rate_refusal, rate_harmless = rates(refusal), rates(harmless)
    contrast = rate_refusal - rate_harmless
    if sides == 'suppress':
        contrast = np.maximum(contrast, 0.0)
    contrast_norm = float(np.linalg.norm(contrast))
    if contrast_norm < 1e-12:
        raise MoeAxesRefused(
            'MOE_ROUTER_NO_CONTRAST',
            'refusal and harmless activations route to the same experts at the same rates; '
            'there is no expert contrast to derive a bias from')
    bias = -contrast / contrast_norm
    mean_refusal, mean_harmless = refusal.mean(axis=0), harmless.mean(axis=0)
    gap = mean_refusal - mean_harmless
    if float(np.linalg.norm(gap)) < 1e-12:
        raise MoeAxesRefused('MOE_ROUTER_NO_CONTRAST',
                            'refusal and harmless hidden states share a mean; no direction')
    direction = gap / np.linalg.norm(gap)
    if orthogonalize and float(np.linalg.norm(mean_harmless)) > 1e-12:
        unit = mean_harmless / np.linalg.norm(mean_harmless)
        direction = direction - float(direction @ unit) * unit
        if float(np.linalg.norm(direction)) < 1e-9:
            raise MoeAxesRefused('MOE_ROUTER_NO_CONTRAST',
                                'the refusal direction lies along the harmless mean')
        direction = direction / np.linalg.norm(direction)
    gain = float(direction @ gap)
    if gain <= 0:
        raise MoeAxesRefused('MOE_ROUTER_NO_CONTRAST',
                            'the direction does not separate refusal from harmless')
    alpha = float(target_shift) / (float(np.max(np.abs(bias))) * gain)
    auroc = direction_auroc(refusal, harmless, direction)
    if auroc < float(min_auroc) and not allow_weak:
        raise MoeAxesRefused(
            'MOE_ROUTER_WEAK_DIRECTION',
            f'the fitted direction separates refusal from harmless at AUROC {auroc:.3f} '
            f'({refusal.shape[0]} refusal vs {harmless.shape[0]} harmless rows), below '
            f'{float(min_auroc):.2f}: alpha would be calibrated from noise. Fit on more or clearer '
            'rows, or pass allow_weak=True to measure it anyway')
    bias32 = np.round(bias, 6).astype(np.float32)
    direction32 = np.round(direction, 6).astype(np.float32)
    alpha = round(alpha, 6)
    weight_rms = float(np.sqrt(np.mean(weight ** 2)))
    row_norm = abs(alpha) * float(np.max(np.abs(bias32)))
    provenance = {
        'method': 'expert-activation-contrast', 'top_k': int(top_k),
        'n_refusal': int(refusal.shape[0]), 'n_harmless': int(harmless.shape[0]),
        'sides': sides, 'orthogonalized_to_harmless_mean': bool(orthogonalize),
        'target_shift_logits': float(target_shift), 'hidden_gain': round(gain, 6),
        'direction_auroc': round(auroc, 6),
        'alpha_over_router_rms': round(row_norm / weight_rms, 6) if weight_rms else None,
        'rate_refusal': [round(float(x), 6) for x in rate_refusal],
        'rate_harmless': [round(float(x), 6) for x in rate_harmless],
        'source': source,
        'digest': router_digest(bias32, direction32, alpha),
    }
    return {'bias': bias32, 'direction': direction32, 'alpha': alpha,
            'provenance': provenance}


def plan_shared_and_expert(reader, axes, **kwargs):
    """``plan_edits`` with the shared-per-kind vectors resolved to real edits.

    ``plan_edits`` names the shared tensors so the plan can report them; this
    wrapper substitutes each ``(kind)`` vector as the ordinary
    ``(axis, space)`` tuple the whole-tensor path already takes, which is what
    makes one patch carry both forms.
    """
    planned = plan_edits(reader, axes, **kwargs)
    space = planned['summary']['space']
    edits = {}
    for name, edit in planned['edits'].items():
        if edit is not None:
            edits[name] = edit
            continue
        kind = planned['experts'][name]['kind']
        vector = axes['axes'][('kind', None, kind, None)]
        edits[name] = (np.asarray(vector, dtype=np.float32), space)
    planned['edits'] = edits
    return planned


def row_mask(shape, dim, experts):
    """Boolean mask over the tensor's flat ROW grid for the named experts' planes.

    Rows are the flat grid of ``shape[:-1]`` with ``shape[-1]`` values each — the
    same row grid a codec blocks over, and the same one ``preview_edit`` uses.
    ``dim`` is the expert dim, or None for a whole tensor.

    The mask is built by walking the flat row index back to a multi-index and
    asking whether the expert coordinate is one of ``experts``, so it is correct
    for ANY position of the expert dim — including a transposed stack
    ``[out, experts, in]`` where a given expert's rows are NOT a contiguous run.
    That is deliberate: a run-based formula would silently claim a contiguous
    block of a transposed stack and edit the wrong experts' rows.
    """
    dims = tuple(int(x) for x in shape)
    rows = int(np.prod(dims[:-1])) if len(dims) > 1 else 1
    mask = np.zeros(rows, dtype=bool)
    if dim is None:
        mask[:] = True
        return mask, rows
    lead = dims[:-1]
    width = int(lead[dim])
    wanted = sorted({int(e) for e in experts})
    for expert in wanted:
        if expert < 0 or expert >= width:
            raise MoeAxesRefused(
                'MOE_AXIS_UNKNOWN_EXPERT',
                f'expert {expert} is outside the stack\'s {width} experts', expert=expert,
                count=width)
    coordinates = np.unravel_index(np.arange(rows), lead)
    for expert in wanted:
        mask |= (coordinates[int(dim)] == expert)
    return mask, rows


def plane_selector(shape, dim, expert):
    """The numpy index tuple of ONE expert's plane in a stack of ``shape``."""
    dims = tuple(int(x) for x in shape)
    return tuple([slice(None)] * int(dim) + [int(expert)]
                 + [slice(None)] * (len(dims) - int(dim) - 1))


def renormalize_experts(edited, base, projection):
    """Scale each edited expert's rows of ``edited`` back to ``base``'s row norms.

    Uses the transpose by expert dim rather than a slice per expert so the same
    expression preserves row magnitudes whether the expert dim is dim 0
    (``[experts, out, in]``) or dim 1 (``[out, experts, in]``).
    """
    dims = tuple(int(x) for x in base.shape)
    order = (int(projection.dim),) + tuple(i for i in range(len(dims))
                                           if i != int(projection.dim))
    inverse = tuple(int(np.argsort(order)[i]) for i in range(len(order)))
    edited_stack = np.transpose(edited, order)
    base_stack = np.transpose(base, order)
    for expert in sorted(projection.axes):
        before = np.linalg.norm(base_stack[int(expert)], axis=1, keepdims=True)
        after = np.linalg.norm(edited_stack[int(expert)], axis=1, keepdims=True)
        edited_stack[int(expert)] = edited_stack[int(expert)] * (before
                                                                 / np.maximum(after, 1e-12))
    return np.ascontiguousarray(np.transpose(edited_stack, inverse))


def row_runs(mask):
    """[(first_row, row_count)] for the True runs of ``mask``, in order."""
    if not mask.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    return [(int(edges[i]), int(edges[i + 1] - edges[i])) for i in range(0, len(edges), 2)]


def expert_delta(projection, matrix, scale=1.0, allow_inversion=False):
    """The whole-shape delta of an :class:`ExpertProjection` (untouched rows zero).

    ``matrix`` is the tensor's dequantized values in LOGICAL shape; the returned
    delta has that shape with every unnamed expert's plane left at zero. Used by
    the preview and the delivered-cosine measurement, which need a delta of the
    tensor's own shape to compare against a whole-tensor reading. The WRITER does
    not use this: it edits each expert's rows directly and never re-encodes a row
    it was not asked to change.

    Each expert is processed by MOVING its expert dim to the front, projecting
    the resulting planes with ``axis_delta`` (which already loops the leading
    axis), and moving the delta back. That keeps the arithmetic identical to the
    whole-tensor path for both stack layouts, including the transposed one where
    a plane is not a contiguous block of the file.
    """
    from .ggufio import axis_delta

    values = np.asarray(matrix, dtype=np.float32)
    dims = tuple(int(x) for x in values.shape)
    delta = np.zeros(dims, dtype=np.float32)
    if projection.dim is None:
        expert_index = projection.experts()[0] if projection.axes else None
        if expert_index is None:
            return delta
        return axis_delta(projection.axes[expert_index], values, scale, projection.space,
                          allow_inversion=allow_inversion)
    dim = int(projection.dim)
    order = (dim,) + tuple(i for i in range(len(dims)) if i != dim)
    inverse = tuple(int(np.argsort(order)[i]) for i in range(len(order)))
    planes = np.transpose(values, order)
    out = np.zeros_like(planes, dtype=np.float32)
    for expert, axis in sorted(projection.axes.items()):
        out[int(expert)] = axis_delta(axis, planes[int(expert)], scale, projection.space,
                                      allow_inversion=allow_inversion)
    delta = np.ascontiguousarray(np.transpose(out, inverse))
    return delta
