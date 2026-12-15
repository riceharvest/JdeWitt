# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which experts fired on which row: MoE routing read at capture time.

``capture`` records activations at the residual-stream writeback tensors and, before
this module, nothing about routing. That is why "did the edit remove refusal, or move
it?" was unanswerable: the per-expert refusal mass an MoE edit redistributes lives in
the router's selection, and a residual width vector does not say which expert a token
was sent to. This module reads that selection out of the model's OWN module tree,
during the forward pass capture already runs, and returns it in the V1 record shape:

    "routing": [{"layer": int, "experts": [int, ...], "weights": [float, ...]}, ...]
    "routing_measured": bool, "routing_source": "gate"|"logits"|"absent"

Two things it deliberately does NOT do.

1. **It names no architecture.** There is no per-family branch here, and none may be
   added (``scripts/architecture_config_audit.py`` fails the build on one). A router is
   found structurally, from two witnesses that must agree:

   * an *expert group* — a container of >= 2 sibling modules that each carry the same
     >= 2 matrices (``mlp.experts``-shaped), or a fused >= 3-D weight whose expert dim
     is named by :data:`jdewitt.moe.EXPERT_LAYOUTS` (``stack`` / ``stack-transposed``);
     its size IS the expert count;
   * a *gate* — a module carrying a 2-D weight whose input width is the residual width
     and whose output width is that expert count. Nothing else in a block makes that
     claim, and a block with two such candidates is reported, not guessed at.

   The gate need not be a ``Linear``: anything with a 2-D ``weight`` qualifies, which is
   what makes a hand-written or remote-code gate (a module holding one
   ``nn.Parameter``) readable without naming it.

2. **It never imports torch.** Every read here is numpy, and every object is reached
   through duck typing (``.weight``, ``named_modules()``, ``register_forward_hook``), so
   ``import jdewitt.routing`` on a machine with numpy alone is enough to discover sites,
   and a fixture that is not a torch model at all can be measured end to end. Handing it
   a live torch module is fine — torch is the caller's import, not this module's.

What a record means, exactly. One row is one prompt (one captured answer span). The
number recorded per expert is the MEAN of the router's own distribution over the
captured positions (the same positions the residual hook averages), truncated to the
top-k largest entries. It is therefore "the average share of this row's routing this
expert received", not a per-token trace and not the block's post-hoc top-k
renormalisation: for a row of 40 answer tokens an expert that fired on 2 of them shows
1/40 of that distribution, which is the quantity a per-expert mass sum needs. Read the
other way round it would be a claim nobody measured, so:

* ``weights`` are the router's own probabilities (softmax of its logits, or the weights
  it returned already normalised), unnormalised again after truncation and FLOORED to
  ``WEIGHT_RESOLUTION`` (1e-6), so their sum is ``<= 1`` by construction: rounding can
  carry a wide uniform gate past 1 and a record that sums above 1 claims a
  renormalisation the model never did. A recorded ``0.0`` is a real probability below
  that resolution, not a placeholder;
* ``routing_detail.per_layer[l]`` states three sums, because one was ambiguous:
  ``distribution_sum`` (the whole router distribution, ~1.0), ``recorded_sum`` (the
  top-k rows in the record) and ``truncated_mass`` (the mass the cut removed — the
  residue a consumer treats as traffic the cut did not name);
* a layer whose router could not be read is ABSENT from ``routing`` and named in
  ``routing_detail.skipped`` with a typed code — an unmeasured expert is not a zero;
* a dense (non-MoE) model, or one whose gate is not discoverable, produces
  ``routing_measured: false``, ``routing_source: "absent"`` and a typed
  ``routing_note``; never a fabricated zero row.

Determinism: same hidden states and gate weights give byte-identical records (float
weights rounded to 6 places, experts ordered by weight then by index).
"""
from __future__ import annotations

import math



SCHEMA = 'jdewitt-routing-v1'

SOURCE_GATE = 'gate'
SOURCE_LOGITS = 'logits'
SOURCE_ABSENT = 'absent'
SOURCES = (SOURCE_GATE, SOURCE_LOGITS, SOURCE_ABSENT)

# The V1 record fields, exactly as the contract post fixes them, plus one additive
# provenance block. `FIELDS` is what a consumer may rely on; `DETAIL_FIELD` says where
# the per-layer derivation lives so a number can always be traced to its read.
FIELDS = ('routing', 'routing_measured', 'routing_source', 'routing_note')
DETAIL_FIELD = 'routing_detail'

# Typed note codes. They are stable strings, like the MOE_* codes in jdewitt/moe.py, so
# a caller branches on the code and never on the prose.
NOTE_ABSENT = 'ROUTING_ABSENT'                  # no expert group / gate in the module tree
NOTE_AMBIGUOUS = 'ROUTING_AMBIGUOUS'            # more than one gate claims the same block
NOTE_GATE_UNKNOWN = 'ROUTING_GATE_UNKNOWN'      # experts exist, no gate claims them
NOTE_COUNT_RESOLVED = 'ROUTING_COUNT_RESOLVED'  # several counts offered, the gate picked one
NOTE_COUNT_IS_WIDTH = 'ROUTING_COUNT_IS_WIDTH'  # the only count is the residual width
NOTE_OUTPUT_UNREADABLE = 'ROUTING_OUTPUT_UNREADABLE'   # the module returned no per-expert read
NOTE_NO_HOOK = 'ROUTING_NO_HOOK'                # the gate cannot be hooked
NOTE_READ_FAILED = 'ROUTING_READ_FAILED'        # the hook raised
NOTE_HOOK_DID_NOT_FIRE = 'ROUTING_HOOK_DID_NOT_FIRE'
NOTE_POSITION_OUT_OF_RANGE = 'ROUTING_POSITION_OUT_OF_RANGE'
NOTE_PARTIAL = 'ROUTING_PARTIAL'                # some MoE layers measured, some not
NOTE_MIXED_SOURCES = 'ROUTING_MIXED_SOURCES'    # layers disagree about where the read came from
NOTE_GATE_RECOMPUTED = 'ROUTING_GATE_RECOMPUTED'  # weight x hidden, not the module's own output

# Notes that mean "this layer could not be read". A measurement with no sites uses the
# first of these it was handed instead of claiming `ROUTING_ABSENT` — the difference
# between "nothing routes here" and "something routes here and we could not read it" is
# the whole point of the absent path, and it must not swallow the second.
BLOCKING_CODES = (NOTE_AMBIGUOUS, NOTE_GATE_UNKNOWN, NOTE_COUNT_IS_WIDTH)

# A gate's output width is the expert count, and an expert group's size is too. Both are
# small positive integers; this bound only stops an FFN width from being read as one.
MAX_EXPERTS = 4096
# What each code MEANS, in one line, and what was missing when it fired. It lives here,
# beside the code that emits it, for two reasons: a consumer (``expertmass``, the
# ``relocate`` report) can render a refusal without re-describing it, and
# ``jdewitt/errors.py`` can register the same strings in EXPLAINER without a second
# copy drifting from this one. ``refusal=True`` marks a code a command may RAISE; the
# rest are record annotations that never fail a capture.
NOTE_MEANINGS = {
    NOTE_ABSENT: {'meaning': 'no decoder block in the module tree states an expert group, so '
                             'the checkpoint routes nothing and routing is unmeasured',
                  'missing': 'a router site: the numerator of any per-expert mass',
                  'refusal': True},
    NOTE_AMBIGUOUS: {'meaning': 'more than one module claims the router of one block, so no '
                                'gate is read there',
                     'missing': 'the single gate: which one is the router',
                     'refusal': True},
    NOTE_GATE_UNKNOWN: {'meaning': 'the block states an expert count but no module reads the '
                                   'residual width and writes one score per expert',
                        'missing': 'the gate module: the matrix the routing comes from',
                        'refusal': True},
    NOTE_COUNT_RESOLVED: {'meaning': 'a block offered more than one candidate expert count and '
                                     'the gate settled which one is real (recorded, not failed)',
                          'missing': 'nothing; the counts NOT taken are named',
                          'refusal': False},
    NOTE_COUNT_IS_WIDTH: {'meaning': 'the only expert count the block states equals the residual '
                                     'width, so a router there cannot be told apart from that '
                                     'block\'s own residual-write matrix and the layer is left '
                                     'unmeasured',
                          'missing': 'an expert count distinct from the residual width (a gate '
                                     'whose output is as wide as the model is a writeback shape)',
                          'refusal': True},
    NOTE_OUTPUT_UNREADABLE: {'meaning': 'the gate module returned no per-expert read and carries '
                                        'no weight plane to apply instead',
                             'missing': 'a per-expert distribution: the read itself',
                             'refusal': True},
    NOTE_NO_HOOK: {'meaning': 'the gate module cannot be hooked, so nothing observes its call',
                   'missing': 'register_forward_hook on the gate',
                   'refusal': True},
    NOTE_READ_FAILED: {'meaning': 'the routing hook raised while reading its gate; that layer '
                                  'is left unmeasured',
                       'missing': 'a successful read for that layer',
                       'refusal': False},
    NOTE_HOOK_DID_NOT_FIRE: {'meaning': 'router sites were discovered but none was called during '
                                        'the forward pass',
                             'missing': 'a forward pass through the gate (wrong stack, or a '
                                        'gate the forward skips)',
                             'refusal': True},
    NOTE_POSITION_OUT_OF_RANGE: {'meaning': 'the captured position lies outside the positions '
                                            'the router saw, so no row can be read',
                                 'missing': 'the position: the span the residual was read over',
                                 'refusal': True},
    NOTE_PARTIAL: {'meaning': 'some router layers were read and others were not; the skipped '
                              'ones are named and are unmeasured, not zero',
                   'missing': 'the skipped layers (named in routing_detail.skipped)',
                   'refusal': True},
    NOTE_MIXED_SOURCES: {'meaning': 'measured layers disagree about where the read came from '
                                    '(logits, gate weights, or gate weights x input)',
                         'missing': 'one derivation for every layer',
                         'refusal': False},
    NOTE_GATE_RECOMPUTED: {'meaning': 'the layer was read as gate-weight x block-input because '
                                      'the gate returned no per-expert output',
                           'missing': 'any scoring the module applies outside its weight matrix '
                                      '(a correction bias, a non-softmax nonlinearity)',
                           'refusal': False},
}
# ``validate_fields`` problem codes, same contract: one line each, and what the record
# was missing. These describe a RECORD, so a command that refuses on one should raise a
# single code carrying the list rather than mint sixteen of them.
VALIDATOR_CODES = {
    'ROUTING_FIELD_MISSING': {'meaning': 'a V1 routing field is absent from the record',
                              'missing': 'the field, named in the problem'},
    'ROUTING_NOT_BOOL': {'meaning': 'routing_measured is not a bool',
                         'missing': 'a bool: true or false, never a string'},
    'ROUTING_SOURCE_UNKNOWN': {'meaning': 'routing_source is not gate, logits or absent',
                               'missing': 'one of the three published sources'},
    'ROUTING_NOT_A_LIST': {'meaning': 'routing is not a list',
                           'missing': 'a list of layer rows'},
    'ROUTING_UNMEASURED_WITH_ROWS': {'meaning': 'routing_measured is false but routing carries '
                                                'rows',
                                     'missing': 'an empty routing list, or a true measurement'},
    'ROUTING_UNMEASURED_SOURCE': {'meaning': 'routing_measured is false but routing_source is '
                                             'not absent',
                                  'missing': 'routing_source "absent"'},
    'ROUTING_MEASURED_WITHOUT_ROWS': {'meaning': 'routing_measured is true but routing is empty',
                                      'missing': 'at least one layer row'},
    'ROUTING_MEASURED_ABSENT': {'meaning': 'routing_measured is true but routing_source is '
                                           '"absent"',
                                'missing': 'a source that says where the read came from'},
    'ROUTING_ROW_KEYS': {'meaning': 'a routing row is not exactly layer/experts/weights',
                         'missing': 'the fixed row shape'},
    'ROUTING_LAYER_TYPE': {'meaning': 'a row layer is not an int',
                           'missing': 'an int layer index'},
    'ROUTING_ROW_TYPES': {'meaning': 'experts or weights is not a list',
                          'missing': 'two lists'},
    'ROUTING_ROW_LENGTH': {'meaning': 'a row has no experts, or a different number of weights '
                                      'than experts',
                           'missing': 'one weight per expert id'},
    'ROUTING_EXPERT_TYPE': {'meaning': 'an expert id is not an int',
                            'missing': 'an int expert index'},
    'ROUTING_WEIGHT_TYPE': {'meaning': 'a weight is not a number',
                            'missing': 'a float'},
    'ROUTING_EXPERT_DUPLICATE': {'meaning': 'the same expert id appears twice in one row',
                                 'missing': 'distinct experts'},
    'ROUTING_WEIGHT_NEGATIVE': {'meaning': 'a weight is negative',
                                'missing': 'a probability'},
    'ROUTING_WEIGHT_ORDER': {'meaning': 'weights are not in descending order',
                             'missing': 'top-k order, largest first'},
    'ROUTING_WEIGHT_SUM': {'meaning': 'weights sum above 1, so they were renormalised after '
                                      'truncation or invented (this writer FLOORS at 1e-6, so '
                                      'its own rows cannot trip this check)',
                           'missing': 'the router\'s own weights, floored and not rescaled'},
}
# k, when neither the flag nor the model's config states it. The record says which of
# the three it was (`routing_detail.per_layer[l].top_k_source`), so a default is never
# mistaken for the model's own selection.
DEFAULT_TOP_K = 4
# Config attribute names that state a top-k, in the order they are asked for. These are
# engine metadata, not family names: any config that states one is read the same way,
# and one that states none falls back to the default above.
TOP_K_ATTRIBUTES = ('num_experts_per_tok', 'num_selected_experts', 'moe_top_k',
                    'top_k_experts', 'num_experts_per_token')


def _note(code, message, **facts):
    """A typed note: a stable code, prose for the reader, and the facts behind it."""
    return {'code': code, 'message': message, **facts}


def to_numpy(value):
    """``value`` as a float64 numpy array, or ``None`` when it is not numeric.

    Torch tensors are converted without importing torch: ``detach``/``cpu``/``numpy``
    are duck-typed, so a caller that owns torch still gets a torch-free module and a
    fixture that owns nothing gets the same code path.
    """
    import numpy as np
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    detach = getattr(value, 'detach', None)
    if detach is not None:
        try:
            value = detach()
            cpu = getattr(value, 'cpu', None)
            if cpu is not None:
                value = cpu()
            numpy = getattr(value, 'numpy', None)
            if numpy is None:
                return None
            value = numpy()
        except Exception:
            return None
    try:
        array = np.asarray(value)
    except Exception:
        return None
    if array.dtype.kind not in 'fiub':
        return None
    return array.astype(np.float64, copy=False)


def _is_integer(value):
    """True when ``value`` holds integer data (an index tensor, not a score)."""
    import numpy as np
    kind = getattr(getattr(value, 'dtype', None), 'kind', None)
    if kind is None:
        try:
            kind = np.asarray(value).dtype.kind
        except Exception:
            return False
    return kind in 'iub'


def _children(module):
    """``[(relative name, submodule)]`` for one module, or ``[]`` when it has none."""
    named = getattr(module, 'named_modules', None)
    if named is None:
        return []
    try:
        return [(name, child) for name, child in named() if name]
    except Exception:
        return []


def _sequence(module):
    """The submodules of a container (``ModuleList``/``Sequential``-shaped), or ``None``.

    Containers are recognised by behaviour — length plus iteration plus submodules —
    because a container that is not ``nn.ModuleList`` must count as well as one that is.
    """
    import numpy as np
    if isinstance(module, np.ndarray):
        return None
    if not (hasattr(module, 'modules') and hasattr(module, '__len__')
            and hasattr(module, '__iter__')):
        return None
    try:
        length = len(module)
    except Exception:
        return None
    if length < 1:
        return None
    try:
        return list(module)
    except Exception:
        return None


def _weight(module):
    """The 2-D-or-more matrix a module carries, as numpy, or ``None``."""
    array = to_numpy(getattr(module, 'weight', None))
    if array is None or array.ndim < 2:
        return None
    return array


def _matrices(module):
    """How many >= 2-D matrices live in this module's own subtree (FFN-likeness)."""
    return sum(1 for _name, child in _children(module) if _weight(child) is not None)


def expert_count_evidence(block):
    """``{expert count: [evidence, ...]}`` read from ONE block's structure.

    Two witnesses only, and neither is the gate itself (a gate whose output width were
    its own evidence would prove nothing):

    * a *fused stack* — a >= 3-D weight whose expert dim is one of the leading dims
      :data:`jdewitt.moe.EXPERT_LAYOUTS` names for that layout. Both shipped layouts are
      covered, so an ``[out, experts, in]`` stack states its count as plainly as an
      ``[experts, out, in]`` one;
    * an *expert group* — a container of >= 2 entries that each carry the SAME >= 2
      matrices. A stack of ``Linear``s (one matrix each) is not an expert group, and a
      group whose entries disagree about their matrix count is not one either: it is
      some other repeated block, and reading its length as an expert count would be a
      guess.
    """
    from . import moe
    evidence = {}

    def note(count, label):
        bucket = evidence.setdefault(int(count), [])
        if label not in bucket:
            bucket.append(label)

    for name, child in [('', block)] + _children(block):
        weight = to_numpy(getattr(child, 'weight', None))
        if weight is None or weight.ndim < 3:
            continue
        for layout, dims in moe.EXPERT_LAYOUTS.items():
            for dim in dims:
                if dim >= weight.ndim - 1:
                    continue
                size = int(weight.shape[dim])
                if 2 <= size <= MAX_EXPERTS:
                    note(size, f'{(name or "block")}.weight[{dim}] {layout}')
        continue

    for name, child in [('', block)] + _children(block):
        entries = _sequence(child)
        if entries is None or not 2 <= len(entries) <= MAX_EXPERTS:
            continue
        counts = [_matrices(entry) for entry in entries]
        if min(counts) < 2 or len(set(counts)) != 1:
            continue
        note(len(entries), f'{name or "block"}[{len(entries)}] x {counts[0]} matrices')
    return evidence


def gate_candidates(block, width, counts, *, max_experts=MAX_EXPERTS, transposed=False):
    """``[(name, module, experts, row_per_expert)]`` for one block's gate candidates.

    ``row_per_expert`` is True for the ordinary ``(experts, hidden)`` plane. The
    transposed read is only attempted when the ordinary one found nothing in this block,
    so a coincidental square matrix cannot compete with the real gate.
    """
    found = []
    for name, child in _children(block):
        weight = _weight(child)
        if weight is None or weight.ndim != 2:
            continue
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        if not transposed:
            if in_features != int(width):
                continue
            experts = out_features
        else:
            if out_features != int(width):
                continue
            experts = in_features
        if experts not in counts or not 2 <= experts <= max_experts:
            continue
        found.append((name, child, int(experts), not transposed))
    return found


class RouterSite:
    """One discovered router: where it lives, how many experts it selects among.

    ``module`` is the live module object (torch's or a fixture's); everything else is
    plain data, so :meth:`as_dict` is what a report or a record carries.
    """

    __slots__ = ('layer', 'module', 'path', 'experts', 'hidden', 'row_per_expert',
                 'evidence', 'top_k', 'top_k_source', 'top_k_attribute')

    def __init__(self, *, layer, module, path, experts, hidden, row_per_expert=True,
                 evidence=(), top_k=None, top_k_source='default', top_k_attribute=None):
        self.layer = int(layer)
        self.module = module
        self.path = str(path)
        self.experts = int(experts)
        self.hidden = int(hidden)
        self.row_per_expert = bool(row_per_expert)
        self.evidence = tuple(evidence)
        self.top_k = int(top_k) if top_k else min(DEFAULT_TOP_K, self.experts)
        self.top_k_source = str(top_k_source)
        self.top_k_attribute = top_k_attribute

    def as_dict(self):
        return {'layer': self.layer, 'module': self.path, 'experts': self.experts,
                'hidden': self.hidden, 'top_k': self.top_k,
                'top_k_source': self.top_k_source,
                'top_k_attribute': self.top_k_attribute,
                'layout': 'row-per-expert' if self.row_per_expert else 'column-per-expert',
                'evidence': list(self.evidence)}

    def __repr__(self):  # pragma: no cover - debugging aid
        return (f'RouterSite(layer={self.layer}, module={self.path!r}, '
                f'experts={self.experts}, hidden={self.hidden}, top_k={self.top_k})')


def config_value(config, attributes=TOP_K_ATTRIBUTES, default=None):
    """``(value, attribute)`` for the first of ``attributes`` the config states.

    A text tower's config nested under ``text_config`` is read too, because on a
    multimodal checkpoint the MoE width lives there and a caller should not have to know
    which of the two carries it.
    """
    scopes = [config, getattr(config, 'text_config', None)]
    for attribute in attributes:
        for scope in scopes:
            if scope is None:
                continue
            value = getattr(scope, attribute, None)
            if type(value) is int and value > 0:
                return value, attribute
    return default, None


def top_k_for(config, experts, override=None):
    """``{top_k, source, attribute}`` — the flag, else the model's config, else a default.

    ``source`` is one of ``'flag'``, ``'config'``, ``'default'`` and is recorded with the
    measurement, so a top-4 read of a model that routes top-2 can never be mistaken for
    the model's own selection.
    """
    experts = max(1, int(experts))
    if override is not None:
        return {'top_k': max(1, min(int(override), experts)), 'source': 'flag',
                'attribute': None}
    value, attribute = config_value(config)
    if value is not None:
        return {'top_k': max(1, min(int(value), experts)), 'source': 'config',
                'attribute': attribute}
    return {'top_k': min(DEFAULT_TOP_K, experts), 'source': 'default', 'attribute': None}


def discover_sites(blocks, *, width, config=None, top_k=None, max_experts=MAX_EXPERTS):
    """``(sites, notes)`` for a decoder stack, found from the module tree alone.

    ``blocks`` is the text decoder stack's blocks in layer order (what
    ``capture.find_layer_stack`` already resolves). Every block is inspected
    independently, so a model whose router lives on some layers only — or a stack whose
    routed layers alternate with dense ones — is reported layer by layer instead of being
    flattened into one guess.

    A block yields at most one site. Zero candidates with an expert group present, two
    candidates, and no expert group at all are each a typed note rather than a decision:
    the first two because a gate that cannot be named uniquely must not be read, the
    third because a dense block is a fact about the model, not a failure.

    One honest wrinkle. A fused stack has two leading dims and only one of them is the
    expert count, and which one it is depends on the layout — so a block can offer two
    candidate counts (``[out, experts, in]`` offers its output width and its expert
    count). That is not a disagreement to refuse over: a gate that reads the residual
    width and writes one score per expert settles it, and the block is recorded with
    ``ROUTING_COUNT_RESOLVED`` naming the counts it did NOT take. Only when two
    different modules claim two different counts — or one count and no gate at all — is
    the layer left unmeasured.
    """
    sites, notes = [], []
    if width is None or int(width) <= 0:
        raise ValueError('routing.discover_sites needs the residual width to read a gate')
    width = int(width)
    for index, block in enumerate(blocks):
        evidence = expert_count_evidence(block)
        if not evidence:
            continue
        # A block's own residual-write matrices are exactly `width` wide, so a count
        # equal to the residual width is that writeback's shape, never an expert count:
        # a 4096-wide output on a 4096-wide model is `attn_output`, not a 4096-way router.
        # Dropping it is what keeps a fused stack's OUTPUT width (`[out, experts, in]`
        # states both numbers) from competing with its expert count.
        dropped = sorted({count for count in evidence if count == width})
        counts = {count for count in evidence if count != width}
        if not counts:
            # The block DOES state an expert count; it just happens to be the residual
            # width, which is also the shape of the block's own writeback matrix. That is
            # unmeasurable, not empty: dropping it silently would let the record say "no
            # expert group" about a block whose expert group it just read.
            notes.append(_note(NOTE_COUNT_IS_WIDTH,
                               f'layer {index}: the only expert count this block states is '
                               f'{width}, which is the residual width itself, so a router here '
                               f'cannot be told apart from the block\'s own residual-write '
                               f'matrix; the layer is left unmeasured rather than guessed at',
                               layer=index, counts=sorted(set(evidence)), hidden=width,
                               evidence={str(count): witnesses
                                         for count, witnesses in evidence.items()}))
            continue
        candidates = gate_candidates(block, width, counts, max_experts=max_experts)
        if not candidates:
            candidates = gate_candidates(block, width, counts, max_experts=max_experts,
                                         transposed=True)
        if not candidates:
            notes.append(_note(NOTE_GATE_UNKNOWN,
                               f'layer {index}: {sorted(counts)} expert(s) are stated by the '
                               f'module tree, but no module in the block reads a '
                               f'{width}-wide residual and writes one score per expert; '
                               f'the layer is left unmeasured rather than assumed',
                               layer=index, counts=sorted(counts), hidden=width,
                               evidence={str(count): witnesses for count, witnesses in evidence.items()}))
            continue
        if len({(id(module), experts) for _name, module, experts, _r in candidates}) > 1:
            notes.append(_note(NOTE_AMBIGUOUS,
                               f'layer {index}: {len(candidates)} modules claim a gate on this '
                               f'block ({[(name, experts) for name, _m, experts, _r in candidates]}); '
                               f'a gate is not read when more than one claims the block',
                               layer=index, counts=sorted(counts),
                               candidates=[{'module': name, 'experts': experts}
                                           for name, _m, experts, _r in candidates]))
            continue
        name, module, experts, row_per_expert = candidates[0]
        decided = top_k_for(config, experts, override=top_k)
        sites.append(RouterSite(layer=index, module=module, path=f'blocks[{index}].{name}',
                                experts=experts, hidden=width,
                                row_per_expert=row_per_expert, evidence=evidence[experts],
                                top_k=decided['top_k'], top_k_source=decided['source'],
                                top_k_attribute=decided['attribute']))
        if len(counts) > 1 or dropped:
            notes.append(_note(NOTE_COUNT_RESOLVED,
                               f'layer {index}: the block offers {sorted(set(evidence))} as '
                               f'candidate expert counts; {name} reads a {width}-wide residual '
                               f'and writes {experts} scores, which is the count taken. '
                               f'{sorted(counts - {experts}) or "nothing"} came from a '
                               f'non-expert leading dim, and {dropped or "nothing"} is the '
                               f'residual width itself (a writeback shape, not a router)',
                               layer=index, counts=sorted(set(evidence)), experts=experts,
                               dropped=dropped, module=name))
    return sites, notes


def describe_sites(sites):
    """JSON-safe rows for a report or a capture identity (drops the live module)."""
    return [site.as_dict() for site in sites]


# What a recorded weight is worth, in decimals. Weights are FLOORED to this resolution,
# never rounded: rounding can carry the top-k vector past the distribution it was cut
# from (a uniform 1024-way gate rounds 1024 x 1/1024 up to 1.000448), and a record that
# sums above 1 is a record claiming it was renormalised. Flooring cannot: every recorded
# value is <= the router's own probability, so the recorded vector never sums above the
# distribution it came from.
WEIGHT_RESOLUTION = 1e-6


def recorded_weight(value):
    """One router probability, floored to :data:`WEIGHT_RESOLUTION` decimals."""
    scaled = math.floor(max(0.0, float(value)) * (1.0 / WEIGHT_RESOLUTION))
    return float(scaled) * WEIGHT_RESOLUTION


def softmax(logits):
    """A numerically stable softmax over the last axis."""
    import numpy as np
    array = np.asarray(logits, dtype=np.float64)
    shifted = array - array.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def _distribution(array, experts):
    """True when ``array`` already IS a router distribution (rows normalised)."""
    import numpy as np
    if array.shape[-1] != experts or array.size == 0:
        return False
    if (array < -1e-6).any() or (array > 1 + 1e-6).any():
        return False
    return bool(np.allclose(array.sum(axis=-1), 1.0, atol=1e-3))


def read_router(module, args, output, *, experts, hidden, row_per_expert=True):
    """``(probabilities, source, derivation, note)`` from one router module's own call.

    The module's own output is preferred, because it is what the block actually
    selected on: per-expert logits give ``source='logits'``, an already-normalised set of
    weights gives ``source='gate'``. When the module returns something that is not a
    per-expert read (an index tuple, an aux loss, a fused custom kernel) the gate's own
    ``weight`` plane is applied to the hidden state the hook was given — that read is
    ``source='gate'`` too, and its derivation says ``weight-times-input`` because a
    correction bias or a scoring function applied outside the weight matrix is invisible
    to it.

    Returns ``None`` when neither route yields a per-expert distribution. Nothing here
    invents a distribution from a shape that merely looks close.
    """
    import numpy as np
    candidate = output
    if isinstance(candidate, tuple):
        candidate = candidate[0] if candidate else None
    array = None if candidate is None or _is_integer(candidate) else to_numpy(candidate)
    if array is not None and array.ndim >= 2 and int(array.shape[-1]) == int(experts):
        if _distribution(array, experts):
            clipped = np.clip(array, 0.0, None)
            return clipped, SOURCE_GATE, 'module-output-weights', None
        return softmax(array), SOURCE_LOGITS, 'module-output-logits', None

    weight = _weight(module)
    hidden_states = to_numpy(args[0]) if args else None
    if weight is None or hidden_states is None:
        return None
    if hidden_states.ndim < 1 or int(hidden_states.shape[-1]) != int(hidden):
        return None
    logits = (hidden_states @ weight.T if row_per_expert else hidden_states @ weight)
    bias = to_numpy(getattr(module, 'bias', None))
    if bias is not None and bias.ndim == 1 and int(bias.shape[0]) == int(experts):
        logits = logits + bias
    note = _note(NOTE_GATE_RECOMPUTED,
                 'the gate module returned no per-expert read, so its weight plane was applied '
                 'to the block input; a scoring adjustment the module applies outside that '
                 'matrix (a correction bias, a non-softmax nonlinearity) is not reproduced here',
                 module=getattr(module, '__class__', type(module)).__name__)
    return softmax(logits), SOURCE_GATE, 'weight-times-input', note


class RoutingCapture:
    """Forward hooks on the router sites: one span-MEAN top-k read per layer, per row.

    It attaches to the SAME forward pass that already captures the residual stream, at
    the SAME positions, so routing costs no extra pass and cannot drift out of step with
    the residual it will be read against. ``position``/``span_end`` follow
    ``capture._hook_factory`` exactly: a single index when ``span_end`` is ``None``, the
    mean over ``[position, span_end)`` otherwise.

    A hook that cannot read its router records a typed code and leaves that layer out;
    it never raises into the capture, and it never writes a zero. Use it as a context
    manager, or call :meth:`attach`/:meth:`detach` around the forward yourself.
    """

    def __init__(self, sites, *, position, span_end=None, batch=0, notes=()):
        self.sites = list(sites or ())
        self.position = int(position)
        self.span_end = None if span_end is None else int(span_end)
        self.batch = int(batch)
        # What the discovery could not read, carried into the record: a layer dropped
        # before it became a site is still unmeasured, and the record has to say so
        # instead of reporting a model with fewer routed layers than it has.
        self.notes = [note for note in (notes or ()) if isinstance(note, dict)]
        self.readings = {}
        self.skipped = {}
        self.handles = []

    @property
    def positions(self):
        """How many positions one read averages over."""
        if self.span_end is None:
            return 1
        return max(0, self.span_end - self.position)

    def attach(self):
        for site in self.sites:
            register = getattr(site.module, 'register_forward_hook', None)
            if register is None:
                self.skipped[site.layer] = _note(
                    NOTE_NO_HOOK,
                    f'layer {site.layer}: {site.path} cannot be hooked, so its routing is '
                    f'unmeasured (not zero)', module=site.path)
                continue
            try:
                self.handles.append((site, register(self._hook_for(site))))
            except Exception as error:  # pragma: no cover - a hook cannot usually fail here
                self.skipped[site.layer] = _note(
                    NOTE_NO_HOOK, f'layer {site.layer}: {type(error).__name__}: {error}',
                    module=site.path)
        return self

    def detach(self):
        for site, handle in self.handles:
            remove = getattr(handle, 'remove', None)
            if remove is not None:
                try:
                    remove()
                except Exception:  # pragma: no cover - removal is best effort
                    pass
        self.handles = []
        return self

    def __enter__(self):
        return self.attach()

    def __exit__(self, *_exc):
        self.detach()
        return False

    def _hook_for(self, site):
        def hook(module, args, output):
            try:
                self._read(site, module, args, output)
            except Exception as error:
                # Routing is additive evidence: a read that fails must cost its own
                # layer, not the whole row this capture is trying to record.
                self.skipped[site.layer] = _note(
                    NOTE_READ_FAILED, f'layer {site.layer}: {type(error).__name__}: '
                    f'{str(error)[:180]}', module=site.path)
        return hook

    def _read(self, site, module, args, output):
        import numpy as np
        read = read_router(module, args, output, experts=site.experts, hidden=site.hidden,
                           row_per_expert=site.row_per_expert)
        if read is None:
            self.skipped[site.layer] = _note(
                NOTE_OUTPUT_UNREADABLE,
                f'layer {site.layer}: {site.path} returned no per-expert read and carries no '
                f'{site.hidden}-wide weight plane to apply; the layer is unmeasured',
                module=site.path, experts=site.experts)
            return
        probabilities, source, derivation, note = read
        if probabilities.ndim == 3:
            probabilities = probabilities[self.batch]
        elif probabilities.ndim == 1:
            probabilities = probabilities[None, :]
        if probabilities.ndim != 2:
            self.skipped[site.layer] = _note(
                NOTE_OUTPUT_UNREADABLE,
                f'layer {site.layer}: the router read has shape '
                f'{list(probabilities.shape)}, which is not [positions, experts]',
                module=site.path, shape=list(probabilities.shape))
            return
        positions = int(probabilities.shape[0])
        start = max(0, min(self.position, positions - 1)) if positions else 0
        stop = positions if self.span_end is None else max(start, min(self.span_end, positions))
        if positions == 0 or self.position >= positions:
            self.skipped[site.layer] = _note(
                NOTE_POSITION_OUT_OF_RANGE,
                f'layer {site.layer}: position {self.position} is outside the {positions} '
                f'position(s) the router saw', module=site.path, positions=positions)
            return
        window = probabilities[start:stop if stop > start else start + 1]
        mean = window.mean(axis=0)
        order = np.argsort(-mean, kind='stable')[: max(1, min(site.top_k, site.experts))]
        weights = [recorded_weight(mean[index]) for index in order]
        recorded = math.fsum(weights)
        distribution = math.fsum(float(value) for value in mean)
        self.readings[site.layer] = {
            'layer': int(site.layer),
            'experts': [int(index) for index in order],
            'weights': weights,
            'source': source,
            'derivation': derivation,
            'positions': int(window.shape[0]),
            'experts_total': int(site.experts),
            'top_k': int(site.top_k),
            'top_k_source': site.top_k_source,
            'top_k_attribute': site.top_k_attribute,
            # Three numbers, because one was ambiguous: what the whole distribution adds
            # up to, what the recorded rows add up to, and the mass the top-k cut removed
            # — that last one IS the "residue" a consumer treats as traffic the cut did
            # not name, and before this it was reported as the distribution's own 1.0.
            'distribution_sum': round(distribution, 6),
            'recorded_sum': round(recorded, 6),
            'truncated_mass': round(max(0.0, distribution - recorded), 6),
            'note': note,
        }

    def measurement(self):
        """The V1 record fields plus the provenance block, for one captured row.

        ``routing`` carries only layers that were actually read, in layer order. A layer
        that was skipped keeps its typed code in ``routing_detail.skipped``, and a
        measurement with nothing readable is ``routing_measured: false`` with
        ``routing_source: 'absent'`` — never a row of zeros.
        """
        blocking = [note for note in self.notes if note.get('code') in BLOCKING_CODES]
        unread = sorted(set(self.skipped)
                        | {int(note['layer']) for note in blocking if 'layer' in note})
        detail = {
            'schema': SCHEMA,
            'sites': describe_sites(self.sites),
            'layers_total': len(self.sites),
            'layers': [reading['layer'] for _l, reading in sorted(self.readings.items())],
            'positions': self.positions,
            'mean_over': ('single position' if self.span_end is None
                          else f'positions [{self.position}, {self.span_end})'),
            'skipped': {str(layer): note for layer, note in sorted(self.skipped.items())},
            'unread_layers': unread,
            'discovery_notes': self.notes,
            'per_layer': {str(layer): {key: value for key, value in reading.items()
                                       if key not in ('layer', 'experts', 'weights')}
                          for layer, reading in sorted(self.readings.items())},
        }
        measured = [self.readings[layer] for layer in sorted(self.readings)]
        if not self.sites:
            if blocking:
                # The tree states expert groups and they could not be read. Claiming
                # ROUTING_ABSENT here would contradict the model: nothing is missing,
                # the READ is.
                first = blocking[0]
                return absent_fields(first['code'], first['message'], layers_total=0,
                                     detail=detail, unread_layers=unread,
                                     discovery_notes=self.notes)
            return absent_fields(
                NOTE_ABSENT,
                'the module tree states no expert group in any decoder block, so this '
                'checkpoint routes nothing: routing is unmeasured here, not zero',
                layers_total=0, detail=detail)
        if not measured:
            first = (self.skipped[sorted(self.skipped)[0]] if self.skipped
                     else _note(NOTE_HOOK_DID_NOT_FIRE,
                                f'none of the {len(self.sites)} router site(s) fired during '
                                f'the forward pass'))
            return absent_fields(first['code'], first['message'], layers_total=len(self.sites),
                                 detail=detail, skipped=detail['skipped'])
        sources = sorted({reading['source'] for reading in measured})
        source = sources[0] if len(sources) == 1 else (
            SOURCE_GATE if SOURCE_GATE in sources else sources[0])
        note = None
        recomputed = [layer for layer, reading in sorted(self.readings.items())
                      if reading['derivation'] == 'weight-times-input']
        if unread:
            note = _note(NOTE_PARTIAL,
                         f'{len(measured)} of {len(self.sites)} router site(s) were read; '
                         f'layers {unread} are unmeasured, not zero — routing_detail.skipped '
                         f'and routing_detail.discovery_notes name why',
                         layers=[reading['layer'] for reading in measured],
                         unread_layers=unread)
        elif len(sources) > 1:
            note = _note(NOTE_MIXED_SOURCES,
                         f'layers disagree about where the read came from ({sources}); '
                         f'routing_source names the weaker one, and '
                         f'routing_detail.per_layer[*].source carries each layer\'s own',
                         sources={str(layer): reading['source']
                                  for layer, reading in sorted(self.readings.items())})
        elif recomputed:
            note = _note(NOTE_GATE_RECOMPUTED,
                         f'layers {recomputed} were read as gate-weight x block-input, not '
                         f'from the gate module\'s own output; a scoring adjustment applied '
                         f'outside that weight matrix is not reproduced', layers=recomputed)
        return {
            'routing': [{'layer': reading['layer'], 'experts': reading['experts'],
                         'weights': reading['weights']} for reading in measured],
            'routing_measured': True,
            'routing_source': source,
            'routing_note': note,
            DETAIL_FIELD: detail,
        }


def absent_fields(code, message, detail=None, **facts):
    """The V1 fields for a capture that measured no routing at all.

    ``routing`` is empty and ``routing_source`` is ``'absent'`` with a typed note: a
    consumer must be able to tell "nothing routes here" from "everything routed with
    weight zero", and only this shape says the first.
    """
    body = {'schema': SCHEMA, 'absent': True}
    if isinstance(detail, dict):
        body.update(detail)
    return {
        'routing': [],
        'routing_measured': False,
        'routing_source': SOURCE_ABSENT,
        'routing_note': _note(code, message, **facts),
        DETAIL_FIELD: body,
    }


def record_fields(measurement):
    """Just the four V1 fields, for a consumer that must not see extra keys."""
    return {field: measurement.get(field) for field in FIELDS}


def validate_fields(fields):
    """``(problems, ...)`` — the V1 shape, checked; empty list means the record is valid.

    This is the same check ``scripts/routing_capture_check.py`` and the test suite apply,
    exported so a consumer can confirm a row it did not produce. Each entry is
    ``{'code': ..., 'field': ..., 'detail': ...}``.
    """
    problems = []

    def problem(field, code, detail):
        problems.append({'code': code, 'field': field, 'detail': detail})

    for field in FIELDS:
        if field not in fields:
            problem(field, 'ROUTING_FIELD_MISSING', f'{field!r} is absent from the record')
    # Everything below is checked against what is PRESENT: one missing key is reported
    # as itself, not as a reason to stop looking at the rest of the record.
    measured = fields.get('routing_measured')
    if measured is not None and not isinstance(measured, bool):
        problem('routing_measured', 'ROUTING_NOT_BOOL', repr(measured))
    source = fields.get('routing_source')
    if source is not None and source not in SOURCES:
        problem('routing_source', 'ROUTING_SOURCE_UNKNOWN', repr(source))
    rows = fields.get('routing')
    if rows is None:
        return problems
    if not isinstance(rows, (list, tuple)):
        problem('routing', 'ROUTING_NOT_A_LIST', repr(type(rows).__name__))
        return problems
    if isinstance(measured, bool):
        if not measured and rows:
            problem('routing', 'ROUTING_UNMEASURED_WITH_ROWS',
                    'routing_measured is false but routing carries rows')
        if not measured and source != SOURCE_ABSENT:
            problem('routing_source', 'ROUTING_UNMEASURED_SOURCE',
                    f'routing_measured is false but routing_source is {source!r}')
        if measured and not rows:
            problem('routing', 'ROUTING_MEASURED_WITHOUT_ROWS',
                    'routing_measured is true but routing is empty')
        if measured and source == SOURCE_ABSENT:
            problem('routing_source', 'ROUTING_MEASURED_ABSENT',
                    'routing_measured is true but routing_source is "absent"')
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'layer', 'experts', 'weights'}:
            problem('routing', 'ROUTING_ROW_KEYS',
                    f'each row is exactly layer/experts/weights, got {sorted(row) if isinstance(row, dict) else type(row).__name__}')
            continue
        if type(row['layer']) is not int:
            problem('routing', 'ROUTING_LAYER_TYPE', repr(row['layer']))
        experts, weights = row['experts'], row['weights']
        if not isinstance(experts, list) or not isinstance(weights, list):
            problem('routing', 'ROUTING_ROW_TYPES', 'experts and weights must be lists')
            continue
        if len(experts) != len(weights) or not experts:
            problem('routing', 'ROUTING_ROW_LENGTH',
                    f'{len(experts)} expert id(s) against {len(weights)} weight(s)')
            continue
        if any(type(expert) is not int for expert in experts):
            problem('routing', 'ROUTING_EXPERT_TYPE', repr(experts))
        if any(type(weight) not in (int, float) for weight in weights):
            problem('routing', 'ROUTING_WEIGHT_TYPE', repr(weights))
            continue
        if len(set(experts)) != len(experts):
            problem('routing', 'ROUTING_EXPERT_DUPLICATE', repr(experts))
        if any(weight < 0 for weight in weights):
            problem('routing', 'ROUTING_WEIGHT_NEGATIVE', repr(weights))
        if list(weights) != sorted(weights, reverse=True):
            problem('routing', 'ROUTING_WEIGHT_ORDER', repr(weights))
        if sum(weights) > 1 + 1e-6:
            problem('routing', 'ROUTING_WEIGHT_SUM', f'{sum(weights):.6f} > 1')
    return problems


def add_arguments(subparsers):
    """Declare this lane's ``capture`` flags on the subparser ``cli.py`` already built.

    ``capture``'s subparser lives in ``jdewitt/cli.py``, which this lane does not own, so
    the declaration is applied from here to the parser that file registered — the same
    seam ``jdewitt/arguments.py`` uses for ``edit``'s ``--conditional-spec``. Failing
    loudly beats silently dropping the flag: an undeclared ``--record-routing`` would
    make the parser reject the run, and an undeclared dest would leave the reader below
    reading ``None`` forever.
    """
    parsers = getattr(subparsers, 'choices', None)
    if parsers is None:
        parsers = subparsers
    capture = parsers.get('capture')
    if capture is None:
        raise RuntimeError(
            'jdewitt/routing.py declares --record-routing on the `capture` subparser, '
            'which jdewitt/cli.py has not registered yet: build_parser() must add '
            '`capture` before it calls add_arguments(sub)')
    capture.add_argument(
        '--record-routing', dest='record_routing', action='store_true',
        help='record MoE routing per row (top-k expert ids + the router\'s own weights per '
             'layer), additively: "routing", "routing_measured", "routing_source" and '
             'routing_detail with each layer\'s derivation. Off, the records are byte-identical '
             'to a build without this flag. A dense model records routing_measured=false with a '
             'typed note and never a zero row')
    capture.add_argument(
        '--routing-top-k', dest='routing_top_k', type=int, default=None,
        help='how many experts to record per layer per row with --record-routing (default: the '
             'model config\'s own top-k when it states one, else 4 + a note saying so)')


__all__ = ['SCHEMA', 'FIELDS', 'DETAIL_FIELD', 'SOURCES', 'SOURCE_GATE', 'SOURCE_LOGITS',
           'SOURCE_ABSENT', 'MAX_EXPERTS', 'DEFAULT_TOP_K', 'TOP_K_ATTRIBUTES',
           'NOTE_ABSENT', 'NOTE_AMBIGUOUS', 'NOTE_GATE_UNKNOWN', 'NOTE_COUNT_RESOLVED',
           'NOTE_COUNT_IS_WIDTH', 'BLOCKING_CODES', 'WEIGHT_RESOLUTION', 'recorded_weight',
           'NOTE_OUTPUT_UNREADABLE', 'NOTE_NO_HOOK', 'NOTE_READ_FAILED',
           'NOTE_HOOK_DID_NOT_FIRE', 'NOTE_MEANINGS', 'VALIDATOR_CODES', 'NOTE_POSITION_OUT_OF_RANGE', 'NOTE_PARTIAL',
           'NOTE_MIXED_SOURCES', 'NOTE_GATE_RECOMPUTED', 'RouterSite', 'RoutingCapture',
           'absent_fields', 'add_arguments', 'config_value', 'describe_sites',
           'discover_sites', 'expert_count_evidence', 'gate_candidates', 'read_router',
           'record_fields', 'softmax', 'to_numpy', 'top_k_for', 'validate_fields']
