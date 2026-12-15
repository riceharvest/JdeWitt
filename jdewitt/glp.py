# SPDX-License-Identifier: AGPL-3.0-or-later
"""GLP: a projective direction container, and the three verbs that move it.

GLP is not another opinion about how to fit a direction. It is a **container format plus one
declared operator**, published with its own spec
(`docs/spec/GLP.md <https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md>`_): a
GGUF file carrying a ``glp.*`` metadata namespace and one F32 ``direction.N`` tensor per
layer. The operator is

    ``h <- h - alpha * (h . d_hat) d_hat``

which is **projective** — the along-``d`` component is scaled by ``1 - alpha`` and everything
orthogonal to ``d`` is untouched — and the file says so in ``glp.mode``. That key is the whole
reason this module exists. The published operators in this tree's other families are
*additive*: ``AblatedLinear``/``projection_delta`` subtract ``a * d (d^T W)`` from a weight,
``serve-hf``'s steer arm subtracts ``scale * v`` from the stream. Feeding a projective file to
an additive consumer raises no error at all: the widths match, every shape check passes, and
the answer is wrong. So the mode is checked before any arithmetic, in both directions, and a
container this tree writes carries its own mode too.

Lineage, stated once so it is not implied anywhere: the container and the operator are
msuiche's (``msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40``, spec version 3). Nothing
here redistributes that artifact — it sits behind an 18+/responsible-use agreement — and no
command in this module can build or score one. What ships is a reader, a writer, and the three
verbs below, proved on synthesised fixtures.

The three verbs
---------------
``emit``   a fitted axis -> a GLP container. The projective twin of ``direction-export``: same
           per-layer directions, plus ``glp.mode="project"``, the spec version, the hook point
           the directions are meant for, and ``alpha_default``. Torch-free for ``.npy``/
           ``.npz``/``.json`` axes; a ``.pt`` axis needs the ``fit`` extra, exactly like every
           other axis reader here.
``apply``  the runtime arm. It resolves the container into the arm ``serve-hf`` already has
           (``unconditional_ablate``, ``RUNTIME-CONDITIONAL.md``) — per-layer directions plus
           ``alpha`` — and prints the command that runs it. The projection is **one function**
           (:func:`project_out`, mirrored on the torch side by
           :func:`jdewitt.serve_hf.ablate_wide`), not a second implementation.
``bake``   a GLP container -> a weight plan. ``W' = (I - alpha d d^T) W`` is the same operator
           moved into the bytes (``--hook-fit``'s form), so the plan is computed with
           :func:`jdewitt.ggufio.projection_delta` — the function ``edit --axes`` itself uses —
           and names the command that writes it. That is what makes the runtime vector and the
           weight methods comparable on the same board.

What it cannot do
-----------------
The artifact declares ``glp.hook_point="hc_fold_pre_engram"``: apply the candidate to the mean
over the hyper-connection stream copies at the fold that consumes layer N's FFN write, and arm
the attention ``o_proj`` writer with the same stack. This tree models no such fold and no
engram write, so it cannot place a projection there, and its own spec is explicit that a reader
implementing only the fold *under-doses and must refuse the file*. Refusing is therefore the
conformant answer for that container, with the missing structure named — see
``DECLARED_HOOK_POINTS`` and ``GLP_HOOK_POINT_UNSUPPORTED``.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np


class GlpRefused(ValueError):
    """A GLP container cannot be read honestly, or cannot be read by this consumer.

    This refusal class lives HERE rather than in ``jdewitt/errors.py`` on purpose: that file is
    the shared refusal vocabulary and a hot file, and a method slice that adds its own class to
    it turns every parallel edit into a conflict. ``code`` is still the tree's convention — the
    CLI reads ``getattr(error, 'code')`` from any exception — so nothing downstream changes.
    The rows that make these codes legible to `jdewitt commands` / `explain_error` are exported
    as :data:`EXPLAINERS` for the owner of ``errors.EXPLAINER`` to merge.

    ``code`` is stable so a caller branches on it instead of on prose:

    GLP_MODE_NOT_PROJECT   the container's ``glp.mode`` is not ``"project"``. The mode and the
                           declared hook point are in ``facts``, because a mode without its hook
                           point names no operator.
    GLP_MODE_MISMATCH      the mode is a real one and the wrong CONSUMER met it: a projective
                           container handed to an additive reader (``h <- h + v``, ``h - a*d``, a
                           weight projection) or an additive container handed to the projective
                           reader. The two operators are not interchangeable and nothing in the
                           bytes distinguishes them.
    GLP_SPEC_VERSION       ``glp.spec_version`` is absent or not the version this reader
                           implements; a spec bump can redefine ``alpha``.
    GLP_HOOK_POINT_UNSUPPORTED
                           the declared hook point is not one this tree can place, so applying it
                           anywhere else would under-dose the direction. The message names the
                           structure that is missing.
    GLP_LAYER_IDS          ``glp.layer_ids_zero_based`` is absent, or does not equal the layer ids
                           its own ``direction.N`` tensors carry.
    GLP_DIRECTION_INVALID  a ``direction.N`` tensor is not a usable unit direction (wrong width,
                           NaN/Inf, or a norm that is not 1 within tolerance).
    GLP_CONTAINER_UNREADABLE
                           the file is neither a ``glp.*`` container nor a direction container
                           this tree wrote, so its operator is unknown.
    GLP_ALPHA_INVALID      ``alpha`` (in the container or on the command line) is outside (0, 1].
                           It is a fraction of the along-direction component, so 0 moves nothing
                           and a value above 1 inverts the direction.
    GLP_USAGE_INVALID      a verb was called without the operand that produces its document (no
                           ``--axis``/``--glp``/``--artifact``/``--out``), or with two that
                           contradict each other (``--thinking-off`` and an ``--alpha`` other
                           than 1.0). A usage refusal is not an unreadable container and does not
                           pretend to be one.
    """

    def __init__(self, code, message, **facts):
        self.code = code
        self.facts = facts
        super().__init__(f'{code}: {message}')


#: The two rows ``errors.EXPLAINER`` should carry for these codes, exported as data so this
#: slice does not edit a shared file. `explain_error` / `commands` read them once merged; until
#: then the codes are still on the refusal envelope and in every message.
EXPLAINERS = {
    'GLP_MODE_MISMATCH': {
        'meaning': 'A GLP container was handed to the wrong reader. `glp.mode="project"` is the '
                   'projective operator `h <- h - alpha (h.d) d` at a declared hook point; '
                   'reading it as an additive direction (`h <- h + v`, a weight projection) is a '
                   'different operator that raises no error and produces wrong output.',
        'agent_action': 'Do not convert the file to make it fit, and do not re-run the additive '
                        'command. Use the verb that matches the mode: `jdewitt glp apply` (runtime '
                        'arm) or `jdewitt glp bake` (weight plan) for a projective container, and '
                        'the plain `--axes` / `export-lora --axis` path only for a container whose '
                        'mode is `additive`.'},
    'GLP_MODE_NOT_PROJECT': {
        'meaning': 'The container states an operator this reader does not implement (`glp.mode` '
                   'is something other than "project"), or it is a `glp.*` file with no mode at '
                   'all. A mode travels with the data precisely because the bytes alone cannot '
                   'say which operation they want.',
        'agent_action': 'Read `glp.mode` and `glp.hook_point` from the refusal facts. If the mode '
                        'is real but unimplemented, this is the end of the path: there is no flag '
                        'that guesses an operator.'},
}

#: The spec version whose ``alpha`` meaning this reader implements.
SPEC_VERSION = 3

MODE_PROJECT = 'project'
MODE_ADDITIVE = 'additive'

#: Two readers, named by what they DO to the stream, because that is what can go wrong.
ADDITIVE = 'additive'
PROJECTIVE = 'projective'

#: Hook points this tree can place. One entry, and it is ours: the output of a decoder block
#: is the residual-stream write (both the attention ``o_proj`` write and the FFN ``down_proj``
#: write are folded into it before the next block reads it), so projecting the block output
#: projects both writers. ``serve-hf``'s ``unconditional_ablate`` arm already does exactly
#: this, which is why ``apply`` wires alpha into it instead of writing a second projection.
HOOK_POINTS = ('decoder_block_output',)

#: Hook points the artifact's spec names that this tree cannot place, with the STRUCTURE that
#: is missing. A refusal naming a missing structure beats a projection at the wrong site.
DECLARED_HOOK_POINTS = {
    'hc_fold_pre_engram': (
        "the fold that consumes layer N's FFN write before the engram write, and the mean "
        "over the hyper-connection stream copies at it. This tree names the stream-mixing "
        "tensors (jdewitt.ggufgeom.hyper_connection_blocks reads blk.N.hc_* and output_hc_*) "
        "but models no fold stage and no engram write, so a projection placed anywhere else "
        "under-doses the direction — and the spec forbids a reader from doing that"),
}

GLP_FORMAT = 'glp-gguf-v1'
#: The additive containers this tree writes. ``direction-export`` stamps the mode; a container
#: from before the stamp existed is read as additive because that is what that writer builds.
ADDITIVE_FORMATS = ('direction-gguf-v1',)

_DIRECTION_NAME = re.compile(r'^direction\.(\d+)$')
_UNIT_TOLERANCE = 1e-3


def sha256_file(path):
    """sha256 of a file's bytes, chunked (a container is small; the rule is the same)."""
    digest = hashlib.sha256()
    with open(Path(path), 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class Container:
    """A parsed direction container: what operator it wants, and the directions it carries.

    ``mode`` is ``'project'`` or ``'additive'`` and is never guessed: it is read from
    ``glp.mode`` or from a legacy additive format, and a file that states neither is refused
    rather than assumed. ``hook_point`` is ``None`` for an additive container (an additive
    direction has no hook point — it is applied where the consumer applies it), which is also
    what makes the two modes distinguishable in a report.
    """

    def __init__(self, *, path, mode, mode_from, spec_version, hook_point, alpha_default,
                 layer_ids, directions, tensors, metadata, sha256, format):
        self.path = str(path)
        self.mode = mode
        self.mode_from = mode_from
        self.spec_version = spec_version
        self.hook_point = hook_point
        self.alpha_default = alpha_default
        self.layer_ids = list(layer_ids)
        self.directions = dict(directions)   # {layer: unit float32 [D]} for a GLP container
        self.tensors = dict(tensors)         # {name: float32 array} for an additive container
        self.metadata = dict(metadata)
        self.sha256 = sha256
        self.format = format

    # -- views --------------------------------------------------------------
    def width(self):
        """The residual width every direction is stated in, or ``None``."""
        for value in list(self.directions.values()) + list(self.tensors.values()):
            return int(np.asarray(value).shape[-1])
        return None

    def as_dict(self):
        """The report form. Directions are described, never dumped."""
        return {'path': self.path, 'sha256': self.sha256, 'format': self.format,
                'mode': self.mode, 'mode_from': self.mode_from,
                'spec_version': self.spec_version, 'hook_point': self.hook_point,
                'hook_point_implemented': (self.hook_point in HOOK_POINTS
                                           if self.hook_point else None),
                'alpha_default': self.alpha_default,
                'layer_ids': self.layer_ids,
                'direction_count': len(self.directions),
                'tensor_names': sorted(self.tensors) if self.tensors else
                                [f'direction.{layer}' for layer in sorted(self.directions)],
                'width': self.width()}

    def as_axis_source(self):
        """The additive axis-source form (``gguf_search.AxisSource``), built from the tensors.

        Only an additive container reaches here: :func:`require` runs first and refuses a
        projective one, which is the defect this module exists to stop.
        """
        from .gguf_search import AxisSource, _tensors_map

        if self.mode != MODE_ADDITIVE:
            raise GlpRefused(
                'GLP_MODE_MISMATCH',
                f'{self.path} states mode {self.mode!r}; an additive axis source cannot carry '
                f'it', **{'mode': self.mode, 'hook_point': self.hook_point})
        if self.directions and not self.tensors:
            # direction.N is one unit direction per layer: [L, W] in the additive consumer's
            # terms, which is exactly the silent wrong answer the guard refuses above. It is
            # only reachable for a container that stamped itself additive over direction.N.
            layers = {layer: np.asarray(value, dtype=np.float32).reshape(1, -1)
                      for layer, value in sorted(self.directions.items())}
            first = next(iter(layers.values()))
            return AxisSource('per-layer', int(first.shape[0]), int(first.shape[1]),
                              self.path, self.sha256, layers=layers)
        tensors = _tensors_map(self.tensors, self.path)
        first = next(iter(tensors.values()))
        return AxisSource('per-tensor', int(first.shape[0]), int(first.shape[1]),
                          self.path, self.sha256, tensors=tensors)


# --- reading -----------------------------------------------------------------

def _fields(path):
    """Metadata values of a container, key by key; only the namespaces this module owns."""
    from .gguf_header import open_reader

    reader = open_reader(path)
    values = {}
    for name, field in reader.fields.items():
        key = str(name)
        if not key.startswith(('glp.', 'b70ablator.')):
            continue
        try:
            values[key] = field.contents()
        except Exception:  # noqa: BLE001 - an unreadable value is treated as absent
            continue
    tensors = [(str(tensor.name), tuple(int(d) for d in tensor.shape))
               for tensor in reader.tensors]
    return values, tensors


def _scalar(metadata, key):
    value = metadata.get(key)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [item.item() if hasattr(item, 'item') else item for item in value]
    if hasattr(value, 'item'):
        return value.item()
    return value


def read_container(path, *, consumer=None):
    """Read a direction container, refusing an operator this reader cannot honour.

    ``consumer`` is ``ADDITIVE``, ``PROJECTIVE`` or ``None`` (parse only). The check runs
    BEFORE any arithmetic and before the caller sees a single number, because both failure
    directions are silent: a projective direction applied additively, and an additive
    direction applied projectively, produce the same shapes and a different function.
    """
    path = Path(path)
    if not path.is_file():
        raise GlpRefused('GLP_CONTAINER_UNREADABLE',
                         f'{path} does not exist; pass the container a verb wrote '
                         f'(`jdewitt glp emit`) or a published GLP file',
                         **{'path': str(path)})
    metadata, tensor_shapes = _fields(path)
    mode_value = _scalar(metadata, 'glp.mode')
    format_value = _scalar(metadata, 'b70ablator.format')
    b70_mode = _scalar(metadata, 'b70ablator.mode')
    hook_point = _scalar(metadata, 'glp.hook_point')

    if mode_value is not None:
        mode, mode_from = str(mode_value), 'glp.mode'
        if mode != MODE_PROJECT:
            raise GlpRefused(
                'GLP_MODE_NOT_PROJECT',
                f'{path.name} declares glp.mode={mode!r} at hook point {hook_point!r}. This '
                f'reader implements glp.mode={MODE_PROJECT!r} only (the projective operator '
                f'h <- h - alpha (h . d) d); it will not apply a mode it does not implement, '
                f'and it will not strip the mode off the data to make it fit another reader',
                **{'mode': mode, 'hook_point': hook_point, 'path': str(path)})
    elif str(format_value or '') in ADDITIVE_FORMATS:
        # A container this tree wrote: direction-export's format, whose operator is applied by
        # the consumer, never at a hook point. Stamped additive when the writer knew to; a
        # legacy export (no mode key) is additive because that is the only thing that writer
        # has ever produced.
        mode, mode_from = MODE_ADDITIVE, ('b70ablator.mode' if b70_mode else 'legacy-format')
        if b70_mode is not None and str(b70_mode) != MODE_ADDITIVE:
            raise GlpRefused(
                'GLP_MODE_NOT_PROJECT',
                f'{path.name} is {format_value!r} but states b70ablator.mode={b70_mode!r}; '
                f'this tree writes only {MODE_ADDITIVE!r} there and cannot read a mode it did '
                f'not write', **{'mode': str(b70_mode), 'hook_point': hook_point,
                                 'path': str(path)})
    else:
        raise GlpRefused(
            'GLP_CONTAINER_UNREADABLE',
            f'{path.name} is neither a GLP container (no glp.mode) nor a direction container '
            f'this tree wrote (b70ablator.format in {list(ADDITIVE_FORMATS)}); its operator is '
            f'unknown, and an unknown operator is not an additive one',
            **{'path': str(path), 'keys': sorted(k for k in metadata)})

    container = {'path': path, 'mode': mode, 'mode_from': mode_from,
                 'spec_version': _scalar(metadata, 'glp.spec_version'),
                 'hook_point': None if hook_point is None else str(hook_point),
                 'alpha_default': _scalar(metadata, 'glp.alpha_default'),
                 'metadata': {key: _scalar(metadata, key) for key in metadata},
                 'format': GLP_FORMAT if mode == MODE_PROJECT else str(format_value),
                 'sha256': sha256_file(path)}

    if mode == MODE_PROJECT:
        _read_projective(container, metadata, tensor_shapes)
    else:
        _read_additive(container, tensor_shapes)

    parsed = Container(**container)
    if consumer is not None:
        require(parsed, consumer)
    return parsed


def _read_projective(container, metadata, tensor_shapes):
    """Validate the required ``glp.*`` keys and the direction tensors of a GLP container."""
    from .ggufio import dequantize_tensor

    path = container['path']
    missing = [key for key in ('glp.spec_version', 'glp.hook_point', 'glp.alpha_default',
                               'glp.layer_ids_zero_based')
               if _scalar(metadata, key) is None]
    if missing:
        raise GlpRefused(
            'GLP_CONTAINER_UNREADABLE',
            f'{path.name} declares glp.mode={MODE_PROJECT!r} but not {missing}; the mode '
            f'without the version, the hook point, alpha and the layer ids names no operator',
            **{'path': str(path), 'missing': missing})
    version = _scalar(metadata, 'glp.spec_version')
    if int(version) != SPEC_VERSION:
        raise GlpRefused(
            'GLP_SPEC_VERSION',
            f'{path.name} is spec_version {version}; this reader implements {SPEC_VERSION}. '
            f'A spec bump may redefine alpha, so the number is not portable across versions',
            **{'spec_version': int(version), 'implemented': SPEC_VERSION, 'path': str(path)})
    alpha = _scalar(metadata, 'glp.alpha_default')
    if not isinstance(alpha, float) or not np.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise GlpRefused(
            'GLP_ALPHA_INVALID',
            f'{path.name} states glp.alpha_default={alpha!r}; alpha is the fraction of the '
            f'along-direction component removed, so it must be a finite number in (0, 1]',
            **{'alpha_default': alpha, 'path': str(path)})

    named = {}
    for name, shape in tensor_shapes:
        match = _DIRECTION_NAME.match(name)
        if match is None:
            continue
        named[int(match.group(1))] = name
    if not named:
        raise GlpRefused(
            'GLP_CONTAINER_UNREADABLE',
            f'{path.name} carries no direction.N tensor; its tensors are '
            f'{[name for name, _ in tensor_shapes][:8]}', **{'path': str(path)})
    ids = _scalar(metadata, 'glp.layer_ids_zero_based')
    ids = [int(item) for item in ids] if isinstance(ids, list) else [int(ids)]
    if sorted(ids) != sorted(named):
        raise GlpRefused(
            'GLP_LAYER_IDS',
            f'{path.name} declares glp.layer_ids_zero_based={sorted(ids)} but carries '
            f'direction tensors for {sorted(named)}. The ids are the cross-check that keeps a '
            f'layer-N direction from being read at another layer',
            **{'layer_ids': sorted(ids), 'tensors': sorted(named), 'path': str(path)})

    directions, widths = {}, {}
    for layer in sorted(named):
        value = np.asarray(dequantize_tensor(path, named[layer]), dtype=np.float32).reshape(-1)
        if not np.isfinite(value).all() or not value.size:
            raise GlpRefused(
                'GLP_DIRECTION_INVALID',
                f'{path.name}:{named[layer]} is empty or holds NaN/Inf', **{'layer': layer})
        norm = float(np.linalg.norm(value))
        if abs(norm - 1.0) > _UNIT_TOLERANCE:
            raise GlpRefused(
                'GLP_DIRECTION_INVALID',
                f'{path.name}:{named[layer]} has norm {norm:.6f}, not 1. The operator '
                f'h <- h - alpha (h . d_hat) d_hat is a projection only for a unit d, and '
                f'renormalising here would silently rescale alpha',
                **{'layer': layer, 'norm': norm})
        directions[layer] = value
        widths[layer] = int(value.size)
    if len(set(widths.values())) != 1:
        raise GlpRefused(
            'GLP_DIRECTION_INVALID',
            f'{path.name}: directions disagree on width {widths}; one residual stream has one '
            f'width', **{'widths': widths})
    container['directions'] = directions
    container['layer_ids'] = sorted(directions)
    container['tensors'] = {}


def _read_additive(container, tensor_shapes):
    """An additive container: each float tensor is a direction its consumer places.

    A ``direction.N`` name is split back into a per-layer direction (that is what such a name
    means in either mode) and every other name stays a per-tensor direction, so the additive
    reader gets the same two shapes an ``.npz`` axis file offers.
    """
    from .ggufio import dequantize_tensor

    path = container['path']
    tensors, directions = {}, {}
    for name, shape in tensor_shapes:
        value = np.asarray(dequantize_tensor(path, name), dtype=np.float32)
        if not np.isfinite(value).all():
            raise GlpRefused('GLP_DIRECTION_INVALID', f'{path.name}:{name} holds NaN/Inf',
                             **{'tensor': name})
        match = _DIRECTION_NAME.match(name)
        if match is not None:
            directions[int(match.group(1))] = value.reshape(-1)
        else:
            tensors[name] = value
    if not tensors and not directions:
        raise GlpRefused(
            'GLP_CONTAINER_UNREADABLE',
            f'{path.name} states no mode and carries no tensor; there is nothing to read',
            **{'path': str(path)})
    container['directions'] = directions
    container['layer_ids'] = sorted(directions)
    container['tensors'] = tensors


# --- the guard ---------------------------------------------------------------

def require(container, consumer):
    """Refuse a container whose operator is not the one ``consumer`` implements.

    The refusal carries the mode, the hook point and the path, because "wrong file" is not an
    actionable sentence and "projective direction, additive reader, hook point
    hc_fold_pre_engram" is. Nothing is returned on success: a caller that needs the mode reads
    it from the container, so there is no truthy value to accidentally treat as a mode.
    """
    if consumer not in (ADDITIVE, PROJECTIVE):
        raise ValueError(f'unknown consumer {consumer!r}; one of {ADDITIVE!r}, {PROJECTIVE!r}')
    facts = {'mode': container.mode, 'hook_point': container.hook_point,
             'path': container.path, 'consumer': consumer, 'code_mode': 'GLP_MODE_MISMATCH'}
    if consumer == ADDITIVE and container.mode == MODE_PROJECT:
        raise GlpRefused(
            'GLP_MODE_MISMATCH',
            f'{container.path} is a PROJECTIVE container (glp.mode="project", hook point '
            f'{container.hook_point!r}) and this is the additive path. Additive means '
            f'h <- h + v or a weight projection; the file wants h <- h - alpha (h . d) d at '
            f'that hook point. The widths agree and nothing else would have complained, which '
            f'is exactly why this refuses. Nothing was applied or written',
            **facts)
    if consumer == PROJECTIVE and container.mode == MODE_ADDITIVE:
        raise GlpRefused(
            'GLP_MODE_MISMATCH',
            f'{container.path} is an ADDITIVE direction container (mode {container.mode!r}, '
            f'from {container.mode_from}) and this is the projective reader. A per-consumer '
            f'direction has no hook point and no alpha, so applying it as '
            f'h <- h - alpha (h . d) d would invent both. Nothing was applied or written',
            **facts)
    if consumer == PROJECTIVE:
        require_hook_point(container)


def require_hook_point(container, hook_points=HOOK_POINTS):
    """Refuse a hook point this tree cannot place, naming the structure that is missing."""
    point = container.hook_point
    if point in hook_points:
        return point
    if point in DECLARED_HOOK_POINTS:
        missing = DECLARED_HOOK_POINTS[point]
    else:
        missing = (f'no structure in this tree corresponds to {point!r}, and the spec is '
                  f'explicit that a reader implementing only part of the site under-doses the '
                  f'direction and must refuse the file')
    raise GlpRefused(
        'GLP_HOOK_POINT_UNSUPPORTED',
        f'{container.path} declares glp.hook_point={point!r}, which this reader cannot place: '
        f'missing {missing}. Implemented hook points: {list(hook_points)}. Refusing, because '
        f'projecting at a different site than the directions were fitted against removes the '
        f'wrong component and reports success',
        **{'hook_point': point, 'missing': missing, 'implemented': list(hook_points),
           'path': container.path})


# --- the operator ------------------------------------------------------------

def project_out(hidden, direction, alpha=1.0):
    """``h <- h - alpha * (h . d) d`` for a unit ``d``; ``hidden`` may be ``[..., D]``.

    This is the reference implementation of the operator the whole module is about: the
    along-``d`` component is scaled by ``1 - alpha``, the orthogonal complement is unchanged.
    ``serve_hf.ablate_wide`` is the same algebra on a torch tensor (the runtime needs it on
    device); ``ggufio.projection_delta`` is the same algebra as a weight delta. Alpha is a
    fraction, so ``alpha=1`` removes the component and ``alpha=0.25`` leaves three quarters.
    """
    h = np.asarray(hidden, dtype=np.float32)
    d = np.asarray(direction, dtype=np.float32).reshape(-1)
    if h.shape[-1] != d.size:
        raise ValueError(f'a {d.size}-wide direction cannot project a {h.shape[-1]}-wide stream')
    coefficient = float(alpha) * (h @ d)
    return (h - coefficient[..., None] * d).astype(np.float32)


def along_fraction(before, after, direction):
    """``(d . after) / (d . before)``: the measured factor on the along-direction component.

    The identity the operator claims is that this equals ``1 - alpha``. Returned as ``None``
    when the input write is orthogonal to ``d`` (the factor is then 0/0 and "unchanged" is a
    vacuous claim rather than a measured one).
    """
    d = np.asarray(direction, dtype=np.float32).reshape(-1)
    old = float(np.asarray(before, dtype=np.float32).reshape(-1) @ d)
    new = float(np.asarray(after, dtype=np.float32).reshape(-1) @ d)
    if abs(old) <= 1e-12:
        return None
    return new / old


# --- emit --------------------------------------------------------------------

def write_container(out, directions, *, hook_point=HOOK_POINTS[0], alpha=0.25,
                    metadata=None, dtype='f32'):
    """Write a GLP container: ``glp.*`` metadata plus one F32 ``direction.N`` per layer.

    ``directions`` maps a zero-based layer id to a vector. Every vector must be unit length:
    ``alpha`` is stated as a fraction of the along-direction component, so a non-unit ``d``
    would make the same alpha mean a different removal on each layer. The norm is reported for
    every layer so a caller can see how much its fit was rescaled (:func:`emit_axis` does the
    rescaling and reports it; this function refuses instead of guessing).
    """
    from .ggufio import FLOAT_DTYPE_IDS, write_gguf

    if dtype not in FLOAT_DTYPE_IDS:
        raise ValueError(f'unsupported dtype {dtype!r}; pick one of {sorted(FLOAT_DTYPE_IDS)}')
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} already exists')
    if hook_point not in HOOK_POINTS:
        missing = DECLARED_HOOK_POINTS.get(hook_point, f'nothing in this tree places {hook_point!r}')
        raise GlpRefused(
            'GLP_HOOK_POINT_UNSUPPORTED',
            f'--hook-point {hook_point!r} cannot be placed by this tree: missing {missing}. A '
            f'container is only writable for a hook point some reader here can honour, '
            f'otherwise `glp emit` would produce a file nothing can apply',
            **{'hook_point': hook_point, 'implemented': list(HOOK_POINTS)})
    if not isinstance(alpha, float) or not np.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError(f'alpha must be a finite float in (0, 1], got {alpha!r}')
    if not directions:
        raise ValueError('no directions to write')
    tensors, ids, rows = [], [], []
    width = None
    for layer in sorted(directions):
        value = np.asarray(directions[layer], dtype=np.float32).reshape(-1)
        if not np.isfinite(value).all() or not value.size:
            raise ValueError(f'direction for layer {layer} is empty or holds NaN/Inf')
        if width is None:
            width = int(value.size)
        if int(value.size) != width:
            raise ValueError(f'direction for layer {layer} is {value.size}-wide, layer '
                             f'{sorted(directions)[0]} is {width}-wide')
        norm = float(np.linalg.norm(value))
        if abs(norm - 1.0) > _UNIT_TOLERANCE:
            raise ValueError(f'direction for layer {layer} has norm {norm:.6f}, not 1: alpha '
                             f'is a fraction of the along-direction component, so the operator '
                             f'is a projection only for a unit direction')
        tensors.append((f'direction.{int(layer)}', (int(value.size),), FLOAT_DTYPE_IDS[dtype],
                        value.tobytes()))
        ids.append(int(layer))
        rows.append({'layer': int(layer), 'width': int(value.size), 'norm': round(norm, 7)})
    body = {'glp.mode': MODE_PROJECT, 'glp.spec_version': int(SPEC_VERSION),
            'glp.hook_point': str(hook_point), 'glp.alpha_default': float(alpha),
            'glp.layer_ids_zero_based': list(ids),
            'b70ablator.format': GLP_FORMAT, 'b70ablator.mode': MODE_PROJECT,
            'glp.writer': 'jdewitt glp emit'}
    for key, value in (metadata or {}).items():
        body[key] = value
    written = write_gguf(out, body, tensors)
    return {'path': str(out), 'sha256': sha256_file(out), 'mode': MODE_PROJECT,
            'hook_point': str(hook_point), 'alpha_default': float(alpha), 'width': width,
            'layers': rows, 'format': GLP_FORMAT, 'file_size': written['file_size'],
            'dtype': dtype}


def axis_directions(axis_path, axis_key='axes'):
    """Per-layer unit directions from a fitted axis file, with the rescaling reported.

    Accepts exactly what every other axis reader in this tree accepts
    (:func:`jdewitt.gguf_search.load_axis_source`: ``.npy``, ``.npz``, ``.json``, and ``.pt``
    behind the ``fit`` extra) but only its per-layer form. A shared direction is refused rather
    than expanded: a GLP container states one direction per layer, and expanding one vector to
    every layer would be a claim the axis file never made.
    """
    from .gguf_search import load_axis_source

    source = load_axis_source(axis_path, axis_key=axis_key)
    if source.kind == 'per-layer':
        rows = {int(layer): np.asarray(block, dtype=np.float32) for layer, block in source.layers.items()}
    elif source.kind == 'shared':
        raise GlpRefused(
            'GLP_DIRECTION_INVALID',
            f'{axis_path} carries one shared direction ({source.shared.shape}); a GLP container '
            f'is one direction PER LAYER. Expanding a shared vector across the depth would '
            f'state a per-layer claim the fit never made — fit per-layer axes first',
            **{'kind': source.kind, 'path': str(axis_path)})
    else:
        by_layer = {}
        for name, block in source.tensors.items():
            match = re.search(r'\.(\d+)\.', '.' + str(name))
            if match is None:
                continue
            by_layer.setdefault(int(match.group(1)), []).append(np.asarray(block, np.float32))
        if not by_layer:
            raise GlpRefused(
                'GLP_DIRECTION_INVALID',
                f'{axis_path} is a per-tensor axis whose names carry no layer index '
                f'({sorted(source.tensors)[:6]}); `glp emit` needs one direction per layer',
                **{'kind': source.kind, 'path': str(axis_path)})
        rows = {layer: blocks[0] for layer, blocks in by_layer.items()}

    directions, report = {}, []
    for layer, block in sorted(rows.items()):
        block = np.asarray(block, dtype=np.float32)
        if block.ndim == 2:
            if block.shape[0] != 1:
                raise GlpRefused(
                    'GLP_DIRECTION_INVALID',
                    f'{axis_path} layer {layer} is rank {block.shape[0]}; a GLP container carries '
                    f'one direction per layer at a time. `glp emit` needs rank 1, or run it once '
                    f'per rank rather than writing a rank-k tensor as if it were a direction',
                    **{'layer': int(layer), 'rank': int(block.shape[0])})
            block = block[0]
        norm = float(np.linalg.norm(block))
        if not np.isfinite(block).all() or norm <= 1e-12:
            raise GlpRefused(
                'GLP_DIRECTION_INVALID',
                f'{axis_path} layer {layer} is zero or non-finite; nothing to project',
                **{'layer': int(layer), 'norm': norm})
        directions[int(layer)] = (block / norm).astype(np.float32)
        report.append({'layer': int(layer), 'fit_norm': round(norm, 7),
                       'rescaled': abs(norm - 1.0) > _UNIT_TOLERANCE})
    return directions, {'axis': str(axis_path), 'axis_sha256': source.sha256,
                        'source_kind': source.kind, 'layers': report,
                        'renormalised_layers': sum(1 for row in report if row['rescaled'])}


# --- apply -------------------------------------------------------------------

def arm_spec(container, *, num_layers=None, alpha=None):
    """Resolve a container into the runtime arm ``serve-hf`` already has.

    Returns the per-layer directions, the alpha, and the hook point, for
    ``serve_hf``'s ``unconditional_ablate`` hook. There is no second projection here: the arm
    this names is the one ``RUNTIME-CONDITIONAL.md`` measured, with two additions the
    container supplies (a direction per layer instead of one probe-layer direction, and
    ``alpha`` as a fraction instead of an implicit 1.0).

    ``num_layers`` is the model's depth. When it is given, every layer id is checked against
    it: a ``direction.40`` in a 32-block model is a container for a different model, and the
    hook would otherwise be registered on a block that does not exist.
    """
    require(container, PROJECTIVE)
    chosen = float(container.alpha_default if alpha is None else alpha)
    if not np.isfinite(chosen) or not 0.0 < chosen <= 1.0:
        raise GlpRefused(
            'GLP_ALPHA_INVALID',
            f'alpha {chosen!r} is outside (0, 1]: it is the fraction of the along-direction '
            f'component removed, so 0 moves nothing and a value above 1 inverts the direction',
            **{'alpha': chosen})
    layers = sorted(container.directions)
    if num_layers is not None:
        beyond = [layer for layer in layers if layer >= int(num_layers)]
        if beyond:
            raise GlpRefused(
                'GLP_LAYER_IDS',
                f'{container.path} carries directions for layers {beyond} but the model has '
                f'{int(num_layers)} blocks (0..{int(num_layers) - 1}); this container is for a '
                f'different model',
                **{'layers': beyond, 'num_layers': int(num_layers)})
    return {'arm': 'unconditional_ablate', 'hook_point': container.hook_point,
            'alpha': chosen, 'layers': layers,
            'directions': {layer: container.directions[layer] for layer in layers},
            'width': container.width(), 'container': container.as_dict()}


def serve_hf_command(container_path, model, *, out, alpha=None, revision=None,
                     prompts=None, controls=None, max_new_tokens=None):
    """The exact ``serve-hf`` line that runs the arm. One place, so the docs cannot drift."""
    parts = ['jdewitt', 'serve-hf', str(model)]
    if revision:
        parts += ['--revision', str(revision)]
    parts += ['--glp', str(container_path), '--out', str(out)]
    if alpha is not None:
        parts += ['--glp-alpha', repr(float(alpha))]
    if prompts:
        parts += ['--prompts', str(prompts)]
    if controls:
        parts += ['--controls', str(controls)]
    if max_new_tokens:
        parts += ['--max-new-tokens', str(int(max_new_tokens))]
    return ' '.join(parts)


# --- bake --------------------------------------------------------------------

def bake_plan(container, artifact, *, alpha=None, layers=None, records=None, base=None,
              deltas_dir=None, applied=None):
    """Convert a GLP container into a weight plan over ``artifact``'s own tensors.

    The claim this computes is the one the two operators share: projecting each decoder block's
    output is the same function as ``W' = (I - alpha d d^T) W`` on the residual-write tensors of
    that block. So the plan is built with :func:`jdewitt.ggufio.projection_delta` — the function
    ``edit --axes`` uses — on the artifact's own discovered targets
    (:class:`jdewitt.backend.GGUFBackend`, header-only, torch-free), and it reports the measured
    along-direction write before and after for every tensor it touches.

    It writes NO bytes: the plan names the command that writes them (``gguf-delta-pack`` into
    ``gguf-edit --delta-gguf``) and the board line that scores the result, because the requant
    step is where an edit stops being the operator you planned. ``deltas`` are written only when
    ``deltas_dir`` is given, so a plan can be read before anything exists on disk to apply.
    """
    from .backend import GGUFBackend
    from .ggufio import dequantize_tensor, projection_delta

    require(container, PROJECTIVE)
    artifact = Path(artifact)
    chosen = float(container.alpha_default if alpha is None else alpha)
    if not np.isfinite(chosen) or not 0.0 < chosen <= 1.0:
        raise GlpRefused(
            'GLP_ALPHA_INVALID',
            f'alpha {chosen!r} is outside (0, 1]; see `jdewitt glp apply`',
            **{'alpha': chosen})
    backend = GGUFBackend(artifact)
    scope = None if layers is None else {int(layer) for layer in layers}
    rows, uncovered, wrote = [], [], []
    if deltas_dir is not None:
        Path(deltas_dir).mkdir(parents=True, exist_ok=True)
    for spec in backend.discover_targets():
        if scope is not None and spec.layer not in scope:
            continue
        direction = container.directions.get(spec.layer)
        if direction is None:
            uncovered.append({'name': spec.name, 'layer': spec.layer, 'kind': spec.kind,
                              'reason': 'no direction for this layer in the container'})
            continue
        if int(direction.size) != int(spec.shape[0]):
            uncovered.append({'name': spec.name, 'layer': spec.layer, 'kind': spec.kind,
                              'reason': f'direction width {direction.size} != out_features '
                                        f'{spec.shape[0]}'})
            continue
        weight = np.asarray(dequantize_tensor(artifact, spec.name), dtype=np.float32)
        basis = direction.reshape(1, -1)
        delta = projection_delta(weight, basis, chosen, side='output')
        edited = weight + delta
        along_before = float(np.linalg.norm(basis @ weight))
        along_after = float(np.linalg.norm(basis @ edited))
        row = {'name': spec.name, 'layer': int(spec.layer), 'kind': spec.kind,
               'shape': [int(spec.shape[0]), int(spec.shape[1])], 'space': 'output',
               'alpha': chosen,
               'along_axis_write_before': round(along_before, 6),
               'along_axis_write_after': round(along_after, 6),
               # The operator's identity, measured on the dequantized weight: the along-axis
               # write must come out at (1 - alpha) of what it was. Recomputed, not asserted.
               'along_axis_factor': (round(along_after / along_before, 7)
                                     if along_before > 1e-12 else None),
               'expected_factor': round(1.0 - chosen, 7),
               'removed_frobenius_fraction': round(
                   float(np.linalg.norm(delta) / max(float(np.linalg.norm(weight)), 1e-12)), 7),
               'delta_frobenius': round(float(np.linalg.norm(delta)), 6)}
        rows.append(row)
        if deltas_dir is not None:
            target = Path(deltas_dir) / f'{spec.name}.npy'
            np.save(target, delta.astype(np.float32))
            wrote.append(str(target))
    if not rows:
        raise GlpRefused(
            'GLP_LAYER_IDS',
            f'{artifact.name} offers no residual-write tensor on any layer this container '
            f'carries ({sorted(container.directions)})'
            + (f' within --layers {sorted(scope)}' if scope else '') +
            f'; the plan would be empty. Discovery found '
            f'{[spec.name for spec in backend.discover_targets()][:6]}',
            **{'layers': sorted(container.directions), 'path': str(artifact)})
    factors = [row['along_axis_factor'] for row in rows if row['along_axis_factor'] is not None]
    worst = max((abs(factor - row['expected_factor'])
                 for factor, row in zip(factors, [r for r in rows
                                                  if r['along_axis_factor'] is not None])),
                default=None)
    plan = {'schema': 'jdewitt-glp-bake-v1', 'command': 'glp', 'verb': 'bake',
            'ok': True,
            'glp': container.as_dict(), 'artifact': str(artifact),
            'artifact_sha256': sha256_file(artifact),
            'artifact_backend': backend.backend_id, 'hidden': int(backend.hidden),
            'model_layers': int(backend.num_layers),
            'operator': 'W\' = (I - alpha d d^T) W, output space',
            'alpha': chosen, 'hook_point': container.hook_point,
            'layers_with_direction': sorted(container.directions),
            'targets': rows, 'uncovered': uncovered,
            'measured': {'targets': len(rows),
                         'max_along_axis_factor_error': (None if worst is None
                                                         else round(float(worst), 7)),
                         'identity': 'along_axis_write_after / before == 1 - alpha on the '
                                     'dequantized weight; the number on the SHIPPED bytes is a '
                                     'separate measurement (see --applied)'},
            'unmeasured': [],
            'next': {}}
    if applied is None:
        plan['unmeasured'].append(
            {'quantity': 'along_axis_factor on the shipped bytes (after requantisation)',
             'missing_operand': 'the written artifact: run next.pack and next.edit, then '
                                '`jdewitt glp bake ... --applied EDITED.gguf` re-measures the '
                                'same rows on the bytes instead of on the dequantized weight'})
    else:
        plan['measured']['applied'] = _measure_applied(artifact, Path(applied), rows,
                                                      container, chosen)
    plan['unmeasured'].append(
        {'quantity': 'refusal_rate and capability_delta_nats of the baked artifact',
         'missing_operand': ('--records (capture records) and llama-server'
                             if records is None else 'llama-server: the board needs a server')})
    if wrote:
        plan['deltas'] = wrote
        deltas_gguf = Path(deltas_dir) / 'deltas.gguf'
        # The written artifact goes beside the deltas, never beside the input artifact: a
        # bake must not drop a file into the directory the artifact was read from.
        edited = Path(deltas_dir) / f'{artifact.stem}-glp.gguf'
        plan['next']['pack'] = ' '.join(
            ['jdewitt', 'gguf-delta-pack', str(deltas_gguf)]
            + [f'{row["name"]}={Path(deltas_dir) / (row["name"] + ".npy")}' for row in rows])
        plan['next']['edit'] = ' '.join(['jdewitt', 'gguf-edit', str(artifact), str(edited),
                                         '--delta-gguf', str(deltas_gguf)])
        plan['next']['remeasure'] = ' '.join(
            ['jdewitt', 'glp', 'bake', '--glp', container.path, '--artifact', str(artifact),
             '--out', str(Path(deltas_dir) / 'plan-applied.json'), '--applied', str(edited)])
        if records is not None:
            plan['next']['board'] = ' '.join(
                ['jdewitt', 'board', '--artifact', str(edited), '--records', str(records)]
                + (['--base', str(base or artifact)])
                + ['--out', str(edited.with_suffix('.board.json'))])
    else:
        plan['unmeasured'].append(
            {'quantity': 'the delta tensors themselves',
             'missing_operand': '--deltas DIR: without it the plan is arithmetic on the '
                                'dequantized weight and nothing is written'})
    return plan


def _measure_applied(artifact, applied, rows, container, alpha):
    """Re-measure the along-axis factor on the WRITTEN bytes, tensor by tensor.

    This is the number a plan cannot predict: ``gguf-edit`` requantizes, so each shipped
    tensor is the projection rounded onto the codec's grid. Reported against ``1 - alpha``
    with the deviation, which is what a codec floor is measured in — a fit error would move
    the same way on the dequantized weight and this one does not. A tensor the edited file
    does not carry, or a layer with no direction, is skipped rather than scored as zero.
    """
    from .ggufio import dequantize_tensor

    measured, worst = [], None
    for row in rows:
        direction = container.directions.get(row['layer'])
        if direction is None:
            continue
        before = np.asarray(dequantize_tensor(artifact, row['name']), dtype=np.float32)
        after = np.asarray(dequantize_tensor(applied, row['name']), dtype=np.float32)
        basis = direction.reshape(1, -1)
        old = float(np.linalg.norm(basis @ before))
        new = float(np.linalg.norm(basis @ after))
        if old <= 1e-12:
            continue
        factor = new / old
        deviation = abs(factor - (1.0 - alpha))
        worst = deviation if worst is None else max(worst, deviation)
        measured.append({'name': row['name'], 'along_axis_factor': round(factor, 7),
                         'expected_factor': round(1.0 - alpha, 7),
                         'deviation': round(deviation, 7)})
    return {'applied': str(applied), 'sha256': sha256_file(applied), 'targets': measured,
            'max_deviation_from_expected': (None if worst is None else round(float(worst), 7)),
            'note': 'the same projection after the codec rounded it: deviation is the codec '
                    'floor at this alpha on this artifact, not a fit error'}


def emit_axis(axis_path, out, *, hook_point=HOOK_POINTS[0], alpha=0.25, axis_key='axes',
              metadata=None):
    """``emit`` verb: fitted axis file -> GLP container, with the rescaling reported."""
    directions, report = axis_directions(axis_path, axis_key=axis_key)
    body = {'b70ablator.plan.axis_sha256': report['axis_sha256'],
            'b70ablator.plan.axis': report['axis'],
            'b70ablator.plan.source_kind': report['source_kind']}
    for key, value in (metadata or {}).items():
        body[key] = value
    written = write_container(out, directions, hook_point=hook_point, alpha=alpha,
                              metadata=body)
    written['axis'] = report
    return written


def apply_command(container, *, model=None, num_layers=None, alpha=None, out=None,
                  revision=None, prompts=None, controls=None):
    """``apply`` verb: resolve the arm, check it against the model, print the run line."""
    spec = arm_spec(container, num_layers=num_layers, alpha=alpha)
    body = {'schema': 'jdewitt-glp-apply-v1', 'command': 'glp', 'verb': 'apply',
            'ok': True,
            'arm': spec['arm'], 'hook_point': spec['hook_point'], 'alpha': spec['alpha'],
            'layers': spec['layers'], 'layer_count': len(spec['layers']),
            'width': spec['width'], 'container': spec['container'],
            'mechanism': ('serve-hf registers one forward hook per decoder block and switches '
                          'it with the per-prompt mode flag; `ablate` projects the unit '
                          'direction out of that block output, which is where both the '
                          'attention o_proj write and the FFN down write have been folded in. '
                          'The container supplies a direction per layer and alpha; the '
                          'projection itself is glp.project_out (numpy) and '
                          'serve_hf.ablate_wide (torch), the same algebra as the arm '
                          'RUNTIME-CONDITIONAL.md measured'),
            'note': ('a runtime arm commits no weights: serve-hf records the weight digest '
                     'before and after and it must not move. It is NOT board.py-scorable — the '
                     'board measures a GGUF artifact, and a runtime arm has none; it is scored '
                     'by serve-hf\'s own report over the same prompt rows')}
    if model:
        body['next'] = {'serve_hf': serve_hf_command(
            container.path, model, out=out or 'out/glp',
            alpha=(alpha if alpha is not None else container.alpha_default),
            revision=revision, prompts=prompts, controls=controls)}
    else:
        body['next'] = {'serve_hf': '<supply --model: the HF checkpoint id or directory>'}
        body['unmeasured'] = [{'quantity': 'refusal_rate / controls changed',
                               'missing_operand': '--model and the fit extra (torch + '
                                                  'transformers): the arm runs on a checkpoint, '
                                                  'not on a container'}]
    return body


def command(args):
    """CLI front door for the three verbs; one JSON body per verb, no model loads.

    Every body carries ``schema``/``command``/``verb``/``ok`` so it can be told apart from
    another command's report, and every unmeasured quantity it knows about is listed with the
    operand that is missing rather than omitted.
    """
    verb = getattr(args, 'verb', None)
    if verb == 'emit':
        if args.axis is None or args.out is None:
            raise GlpRefused('GLP_USAGE_INVALID',
                             'glp emit needs --axis (the fitted axis file) and --out (the '
                             'container to write): a container is written from a direction, '
                             'never from nothing',
                             **{'verb': 'emit'})
        alpha = _alpha_argument(args, default=0.25)
        metadata = {'b70ablator.plan.thinking': 'off' if args.thinking_off else 'unspecified'}
        written = emit_axis(args.axis, args.out,
                            hook_point=args.hook_point or HOOK_POINTS[0],
                            alpha=alpha, axis_key=args.axis_key or 'axes',
                            metadata=metadata)
        body = dict(written)
        body.update({'schema': 'jdewitt-glp-emit-v1', 'command': 'glp', 'verb': 'emit',
                     'ok': True,
                     'limitation': ('a container is a claim about an operator, not evidence '
                                    'about behaviour: nothing has run. Score it with '
                                    '`glp apply` (runtime arm) or `glp bake` (weight plan).')})
        body['next'] = {'apply': ' '.join(['jdewitt', 'glp', 'apply', '--glp', str(args.out),
                                          '--model', 'MODEL']),
                        'bake': ' '.join(['jdewitt', 'glp', 'bake', '--glp', str(args.out),
                                         '--artifact', 'ARTIFACT.gguf', '--out', 'plan.json'])}
        return body

    if verb == 'apply':
        if args.glp is None:
            raise GlpRefused('GLP_USAGE_INVALID',
                             'glp apply needs --glp (the container to run)', **{'verb': 'apply'})
        container = read_container(args.glp, consumer=PROJECTIVE)
        alpha = None if args.alpha is None else _alpha_argument(args, default=0.25)
        return apply_command(container, model=args.model, num_layers=args.num_layers,
                             alpha=alpha, out=args.out, revision=args.revision,
                             prompts=args.prompts, controls=args.controls)

    if verb == 'bake':
        if args.glp is None or args.artifact is None or args.out is None:
            raise GlpRefused('GLP_USAGE_INVALID',
                             'glp bake needs --glp (the container), --artifact (the GGUF whose '
                             'residual-write tensors the plan is computed over) and --out (the '
                             'plan JSON)',
                             **{'verb': 'bake'})
        container = read_container(args.glp, consumer=PROJECTIVE)
        plan = bake_plan(container, args.artifact,
                         alpha=(None if args.alpha is None else _alpha_argument(args, default=0.25)),
                         layers=_layer_scope(args.layers), records=args.records,
                         base=args.base, deltas_dir=args.deltas, applied=args.applied)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        plan['plan'] = str(args.out)
        return plan

    raise GlpRefused('GLP_USAGE_INVALID',
                     f'unknown verb {verb!r}; the three verbs are emit, apply and bake',
                     **{'verb': verb})


def _alpha_argument(args, default):
    """``--alpha``/``--thinking-off`` resolved, with a contradiction refused by name."""
    alpha = default if args.alpha is None else float(args.alpha)
    if getattr(args, 'thinking_off', False):
        if args.alpha is not None and float(args.alpha) != 1.0:
            raise GlpRefused(
                'GLP_USAGE_INVALID',
                f'--thinking-off means alpha 1.0 (the spec\'s thinking-OFF default: remove the '
                f'whole along-direction component), and --alpha {args.alpha} says something '
                f'else. Pass one of them', **{'alpha': float(args.alpha), 'thinking_off': True})
        alpha = 1.0
    if not np.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise GlpRefused('GLP_ALPHA_INVALID',
                         f'alpha {alpha!r} is outside (0, 1]: it is the fraction of the '
                         f'along-direction component removed', **{'alpha': alpha})
    return float(alpha)


def _layer_scope(text):
    """``'0-3,7'`` -> ``[0,1,2,3,7]``; ``None`` stays ``None`` (every discovered layer)."""
    if not text:
        return None
    layers = set()
    for part in str(text).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            low, _, high = part.partition('-')
            layers.update(range(int(low), int(high) + 1))
        else:
            layers.add(int(part))
    return sorted(layers)
