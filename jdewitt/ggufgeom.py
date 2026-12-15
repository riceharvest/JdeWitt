# SPDX-License-Identifier: AGPL-3.0-or-later
"""Artifact geometry read from a GGUF's own tensor table; no torch, no model.

`gguf_adapters` also writes LoRA adapters, which needs torch, so every caller
that only needs to *read* geometry (the Space bank loader, coverage checks,
header range requests) would otherwise pull a multi-hundred-MB import into the
process. These three functions lived there and are moved here verbatim;
`gguf_adapters` re-exports them so existing callers do not change.

Nothing in this module reads tensor data: `GGUFReader` parses the header and the
tensor info array, and every answer below comes from the names and dimensions
that array states.
"""
import re

from gguf import GGUFReader

# Canonical residual-write suffixes llama.cpp uses across architectures, read
# from the layout registry (registry/layouts/_defaults.yaml -> gguf.writeback) so
# the recipe layer that names tensors and the discovery that finds them cannot
# drift apart. Every one of these is a projection whose OUTPUT is the residual
# stream: attention output, SSM out on hybrid/recurrent blocks, FFN down.
# Discovery is by name because two projections can share the hidden width
# (q_proj on MHA models) and an axis captured in residual space is meaningless in
# query space, so a pure dimension rule would edit the wrong matrix while passing
# every shape check.
def _writeback_pattern():
    from .layouts import WRITEBACK_KINDS
    registry = _writeback_names()
    if registry is None:
        # Bare fallback for an install with neither registry/ nor the packaged
        # snapshot: the canonical llama.cpp suffixes, in registry order.
        names = ('attn_output', 'attn_out', 'ssm_out', 'o_proj',
                 'ffn_down', 'w2', 'down_proj')
    else:
        names = tuple(suffix for kind in WRITEBACK_KINDS for suffix in registry[kind])
    return re.compile('^(' + '|'.join(re.escape(name) for name in names) + ')$')


def _writeback_names():
    try:
        from .layouts import load_registry
        return load_registry()['gguf']
    except (ValueError, OSError):
        return None


WRITEBACK_TENSOR = _writeback_pattern()


def _expert_down_names():
    """The ``gguf.expert_down`` suffixes from the registry, or the bare fallback.

    This fact used to be stated twice -- a regex literal here and the table in
    ``registry/layouts/_defaults.yaml`` -- and two places stating one fact is exactly how
    the shared-expert writeback went missing one convention over. The registry is the
    source; the tuple below is only what an install with neither ``registry/`` nor the
    packaged snapshot has, and it is the same three names the table carries.
    """
    registry = _writeback_names()
    if registry is None:
        return ('ffn_down_exps', 'down_proj_exps', 'w2_exps')
    return tuple(registry['expert_down'])


EXPERT_DOWN_NAMES = _expert_down_names()


def writeback_kinds():
    """``{kind: (suffix, ...)}`` -- the write-back names each edit kind owns.

    One table, read from the registry, because the two places that restated it had both
    gone stale in the same way: ``edit.KIND_SUFFIXES`` carried ``{'attn': ('attn_output',),
    'mlp': ('ffn_down',)}`` and ``recipe.GGUF_SUFFIX_KIND`` carried the same two names as a
    suffix->kind map. Neither listed the expert-down names, so ``--kinds mlp`` and every
    recipe edited the dense and shared down and silently skipped every routed expert --
    41 of 123 tensors on a qwen4exp artifact, and all of them on a model stored split.

    Expert-down names are ``mlp``: ``ffn_down_exps`` (and its split form) IS the mlp
    residual write in expert-stacked storage. ``WRITEBACK_TENSOR`` deliberately does NOT
    gain them, because that pattern answers "is this 2-D name a residual write" and the
    stacked form is answered by ``EXPERT_DOWN_NAMES`` instead.
    """
    registry = _writeback_names()
    if registry is None:
        return {'attn': ('attn_output', 'attn_out', 'ssm_out', 'o_proj'),
                'mlp': ('ffn_down', 'w2', 'down_proj', 'ffn_down_shexp') + EXPERT_DOWN_NAMES}
    kinds = {kind: tuple(registry[kind]) for kind in ('attn', 'mlp')}
    kinds['mlp'] = kinds['mlp'] + tuple(registry['expert_down'])
    return kinds


WRITEBACK_KIND_SUFFIXES = writeback_kinds()
# suffix -> kind, covering both expert storage forms, for a caller that has a tensor name
# and needs the kind a report or a recipe files it under.
SUFFIX_KIND = {suffix: kind for kind, names in WRITEBACK_KIND_SUFFIXES.items()
               for suffix in names}


def block_parts(name):
    """``(layer, name, expert)`` for ``blk.<n>.<name>[.<expert>].weight``, else None.

    ``expert`` is the index of one expert in *split* storage
    (``blk.2.ffn_down_exps.0.weight``), which llama.cpp writes when a quantiser stores
    the experts one tensor at a time instead of as a fused stack; it is None for a plain
    or stacked tensor. Only an all-digit tail is an expert index, so a middle name that
    contains a dot (``blk.40.nextn.eh_proj``) keeps both components and is not mistaken
    for one.
    """
    match = re.match(r'^blk\.(\d+)\.(.+)\.weight$', name)
    if match is None:
        return None
    layer, body = int(match.group(1)), match.group(2)
    head, _, tail = body.rpartition('.')
    if head and tail.isdigit():
        return layer, head, int(tail)
    return layer, body, None


def mtp_blocks(shapes):
    """Block indices that carry a multi-token-prediction head, read from their names.

    llama.cpp stores the MTP/nextn head's own tensors under ``blk.<n>.nextn.*``, and the
    block also carries an ordinary attention and FFN set -- on qwen4exp block 40 has
    ``attn_output``, ``ffn_down_exps`` and ``ffn_down_shexp`` at the residual width, so a
    suffix+width rule cannot tell it apart from a layer of the main forward pass. The
    ``nextn.`` component can, and the header states how many such layers exist
    (``<arch>.nextn_predict_layers``), so the block is identified from facts the artifact
    states rather than identified not at all. What discovery then *does* with it is a
    policy choice, reported by :func:`discovery_report` -- never implied by a pattern.
    """
    return sorted({parsed[0] for name in shapes
                   if (parsed := block_parts(name)) is not None
                   and 'nextn' in parsed[1].split('.')})


# The stated policy for a multi-token-prediction block, in the three words a report can
# print. It is a POLICY, not a measurement: `nextn` blocks are kept in the footprint
# because their projections write the same hidden space the edit is fitted in (on
# qwen4exp block 40's attn_output/ffn_down_exps/ffn_down_shexp are all 2048 wide, the same
# width as the main pass), so a direction removed from the stream and left in the block
# that predicts from that stream would be a half-edit. Nothing in this tree measures the
# MTP block either way, so the honest move is to keep the tensor the rule selects and say
# so, not to drop a matching name on a hunch. Excluding it is a `--layers` narrowing
# (`--layers 0-39` on a 41-block artifact), which the plan then reports as its footprint.
MTP_POLICY = 'included'

# The header keys an artifact states its residual TOPOLOGY with, as the suffix half of
# `<architecture>.<suffix>`. llama.cpp's qwen4 spelling (checked against a shipped
# Qwen4-35B-A3B Q4_K_M file; its name is elided because it carries a word the
# Space's staging sanitisation refuses) is:
#
#   qwen4exp.hyper_connection.count    = 4     how many residual streams there are
#   qwen4exp.hyper_connection.low_rank = 256   the rank of the map that MIXES them
#
# Both matter: count 4 with hidden 2048 and low_rank 256 is not four independent streams
# running side by side, it is one 4-wide bundle mixed through a rank-256 matrix -- so a
# direction fitted on a single hidden-wide vector is a direction in the bundle's mean, and
# the edit below projects it out of every writer of that bundle. Reported by
# `residual_topology`, never guessed: the keys are read, and an artifact that states
# neither them nor any other evidence produces no such field at all.
HYPER_CONNECTION_KEYS = ('hyper_connection.count', 'hyper_connection.low_rank')

# What the fields of the fact mean, kept next to the code that emits it because a report
# that prints `hc=4` and stops tells a reader nothing about the operation it qualifies.
RESIDUAL_TOPOLOGY_CODE = 'HYPER_CONNECTED_RESIDUAL'


def hyper_connection_blocks(shapes):
    """``{'blocks': [...], 'tensors': n}`` from hyper-connection tensor NAMES.

    Corroboration for the header, not the source of truth for it: `blk.<n>.hc_*` is where
    this family keeps the per-block stream mixing, and `output_hc_*` is the top-level one.
    A conversion that dropped the header keys but kept the tensors still shows up here,
    which is why both are reported.
    """
    blocks, count = set(), 0
    for name in shapes:
        parts = name.split('.')
        block_level = len(parts) > 2 and parts[0] == 'blk' and parts[2].startswith('hc_')
        top_level = parts[0].startswith('output_hc')
        if not (block_level or top_level):
            continue
        count += 1
        if block_level:
            blocks.add(int(parts[1]))
    return {'blocks': sorted(blocks), 'tensors': count}


def residual_topology(streams, low_rank=None, *, hidden=None, corroboration=None,
                      declared_by=(), source='header'):
    """The stated fact about a residual stream that is more than one stream, or None.

    None when ``streams`` is None or 1 -- an artifact that declares one stream, or says
    nothing, gets no field and therefore no change to its report at all.

    ``streams`` is the declared count (``hyper_connection.count``); ``low_rank`` the rank
    of the mixing map; ``hidden`` the residual width the edit projects in; ``corroboration``
    is :func:`hyper_connection_blocks` output; ``source`` says whether the count came from
    the header or only from tensor names. The detail sentence is what a reader acts on, so
    it names the asymmetry rather than the number: this tool's removal is a projection in
    ONE hidden-wide residual space, the HF capture path for the same family reduces the
    bundle by averaging the streams (``jdewitt/hf.py:residual_vector``,
    ``rows.reshape(..., streams, width).mean(dim=1)``), and
    ``docs/upstream-and-architectures.md`` calls that averaging "an experimental adapter,
    not a quality guarantee".
    """
    if streams is None or int(streams) < 2:
        return None
    streams = int(streams)
    low_rank = None if low_rank is None else int(low_rank)
    mixing = (f'mixed through a rank-{low_rank} low-rank map' if low_rank
              else 'with no declared mixing rank')
    bundle = (f'{streams} residual streams ({mixing}), not {streams} independent streams'
              if streams != 1 else 'one residual stream')
    detail = (
        f'this artifact declares {bundle}'
        + (f' across a {int(hidden)}-wide residual' if hidden else '')
        + f'. [{" ".join(declared_by)}] This tool removes a refusal direction by projecting '
          f'ONE hidden-wide vector out of the residual-write projections, which assumes a '
          f'single stream; on this class the captured direction is a direction in the '
          f"bundle's mean and the removal is exact per tensor but weaker as a claim about "
          f'the model. The HF path for the same family states the same limit and reduces the '
          f'bundle by averaging the streams (jdewitt/hf.py:residual_vector, '
          f'rows.reshape(..., streams, width).mean(dim=1)); docs/upstream-and-architectures.md '
          f'calls that "an experimental adapter, not a quality guarantee". The edit here is '
          f'well defined and the codec gate still applies in full -- what is weaker is the '
          'sentence "the refusal direction was removed from this model\'s residual '
          'stream".')
    return {'code': RESIDUAL_TOPOLOGY_CODE,
            'streams': streams,
            'low_rank': low_rank,
            'hidden': None if hidden is None else int(hidden),
            'source': source,
            'declared_by': list(declared_by),
            'corroboration': corroboration or {'blocks': [], 'tensors': 0},
            'severity': 'medium',
            'detail': detail}

# How many names a report prints before it stops. The cap is a display decision, so it
# lives here once instead of as a `[:8]` at each call site, and it is never the whole
# answer: `discovery_report` prints the counts beside it, because a bare
# `unmapped_writeback_width[:8]` cannot be read -- a reader had no way to tell eight
# names from four hundred and thirty, and on a 41-block shared-expert MoE the list was
# 43 long and the slice read as the complete finding.
DISPLAY_LIMIT = 8


def writeback_suffix(name):
    """The write-back suffix a report groups ``blk.<layer>.<suffix>.weight`` by.

    Per-expert split storage (``blk.2.ffn_down_exps.0.weight``) drops its trailing
    expert index, so the whole family is one bucket rather than one bucket per expert.
    This is a LABEL for reporting and nothing else: it never decides what discovery
    accepts, so grouping a name here cannot add it to the edit set.
    """
    body = name
    if body.count('.') >= 2:
        body = body.split('.', 2)[2]
    if body.endswith('.weight'):
        body = body[:-len('.weight')]
    head, _, tail = body.rpartition('.')
    if head and tail.isdigit():
        body = head
    return body


def writeback_tally(names):
    """``{suffix: count}`` over a name list, largest bucket first and then by name."""
    counts = {}
    for name in names:
        suffix = writeback_suffix(name)
        counts[suffix] = counts.get(suffix, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


# Multimodal metadata, and the one thing an artifact of a multimodal base can say about
# itself: whether the vision half is in this file. `TEXT_BACKBONE_ONLY` is the code because
# that is the claim an edit here can make -- "we edited the model" and "we edited the text
# backbone of a multimodal model" are different sentences and a reader should not have to
# work out which one applies.
TEXT_BACKBONE_CODE = 'TEXT_BACKBONE_ONLY'
MODALITY_KEY_HINTS = ('vision', 'mmproj', 'image', 'multimodal', 'video')
MODALITY_TENSOR_HINTS = ('vision', 'mmproj', 'patch_embd', 'v.blk', 'v.position')


def text_backbone(modality_hints, vision_tensors):
    """The stated fact that a file is (or is not) a text backbone, or None.

    None when nothing multimodal is in the header or the tensor table: an artifact with no
    such evidence gets no field and therefore no change to its report.

    ``modality_hints`` are the header key=value pairs that mention a modality;
    ``vision_tensors`` are the tensor names that belong to a vision tower. A GGUF that
    carries multimodal *metadata* but no vision tensor is a text backbone whose other half
    was shipped separately -- which is a different artifact from the multimodal model a
    reader may have in mind, and worth one sentence rather than an inference.
    """
    hints = [str(hint) for hint in (modality_hints or [])]
    towers = sorted(str(name) for name in (vision_tensors or []))
    if not hints and not towers:
        return None
    if towers:
        detail = (f'this file carries {len(towers)} vision-tower tensor(s) (for example '
                  f'{towers[:3]}) and {len(hints)} multimodal header hint(s) '
                  f'{[hint for hint in hints[:4]]}. The writeback footprint is the text '
                  f'blocks only, so an edit here is an edit of the text backbone and the '
                  f'vision tower is left exactly as it was.')
    else:
        detail = (f'the header carries multimodal metadata {[hint for hint in hints[:4]]} '
                  f'and the tensor table carries no vision tower, no mmproj key and no '
                  f'tensor outside the text blocks and their embeddings. An edit of this '
                  f'file is an edit of the TEXT BACKBONE only; a conversion that ships the '
                  f'vision half as a separate mmproj artifact is not part of this file and '
                  f'is not covered by any claim about this edit.')
    return {'code': TEXT_BACKBONE_CODE,
            'multimodal_hints': hints,
            'vision_tensors': len(towers),
            'mmproj_in_file': any('mmproj' in name.lower() for name in towers)
                              or any('mmproj' in hint.lower() for hint in hints),
            'detail': detail}


def discovery_report(discovered, limit=DISPLAY_LIMIT):
    """One discovery result as the fields a reader has to be able to read.

    Two facts, stated separately because they answer different questions: what the
    edit WILL touch (``writeback_targets``) and what it will NOT touch and why
    (``unmapped_writeback_width*``). The names are bounded -- they are display -- and
    the two counts are not, because they are the claim. ``*_by_suffix`` is what makes
    the count legible without the names: "43 hidden-wide tensors were not edited, 41 of
    them ffn_down_shexp" is a sentence a reader can build from these five keys alone.

    A third fact is a *decision*, not a measurement, so it gets its own keys: whether the
    artifact carries a multi-token-prediction head (``mtp_blocks``), which of the edit
    target's own tensors sit in it (``mtp_targets``), and what the tool decided to do
    about them (``mtp_policy``: ``MTP_POLICY``, ``no-mtp-block`` or
    ``present-not-a-writeback``). Before this, a 41-block artifact and a 40-layer model
    produced the same report and block 40 was edited because its suffix matched -- a
    decision, made silently. See ``MTP_POLICY`` for why it is the one it is.
    """
    targets = [name for names in discovered['targets'].values() for name in names]
    unmapped = list(discovered['unmapped_writeback_width'])
    blocks = list(discovered.get('mtp_blocks') or [])
    in_mtp = [name for layer, names in sorted(discovered['targets'].items())
              if int(layer) in set(blocks) for name in names]
    if not blocks:
        policy = 'no-mtp-block'
    elif in_mtp:
        policy = MTP_POLICY
    else:
        policy = 'present-not-a-writeback'
    return {'writeback_targets': len(targets),
            'writeback_targets_by_suffix': writeback_tally(targets),
            'unmapped_writeback_width': unmapped[:limit],
            'unmapped_writeback_width_total': len(unmapped),
            'unmapped_writeback_width_by_suffix': writeback_tally(unmapped),
            'mtp_blocks': blocks,
            'mtp_targets': in_mtp[:limit],
            'mtp_targets_total': len(in_mtp),
            'mtp_policy': policy}


def discover_writeback_targets(shapes, width):
    """{layer: [gguf tensor names]} discovered from the artifact itself.

    ``shapes`` is gguf_weight_shapes() output: 2-D name -> (in, out), and 3-D
    expert stacks name -> (in, out, experts). A 2-D tensor writes the residual
    stream when shape[1] == hidden width; a stacked expert tensor does when its
    per-expert out width does, and only the down projection is a residual write
    (the gate/up experts are input-side). This replaces the per-model source-key
    table: the artifact says which writeback projections it carries and where
    they live, on any architecture, with nothing typed by hand. Names that write
    a hidden-wide vector but are not residual-write projections are reported
    separately rather than edited.

    A shared expert's down projection (``ffn_down_shexp``) is a residual write and
    is discovered like a dense ``ffn_down``, because that is what the registry says
    three times over: ``gguf.writeback.mlp`` lists it, ``read-side.yaml`` declares it
    role write / rule hidden, and the torch table lists
    ``mlp.shared_expert.down_proj``. Its own sigmoid gate (``ffn_gate_inp_shexp``) is
    not reachable here at all -- its output width is the expert count, so the width
    test rejects it before any name question is asked, and ``moe`` refuses it by name
    when it is asked for explicitly. See :func:`discovery_report` for the report.

    Expert storage comes in two forms and both are discovered: the fused stack
    (``ffn_down_exps``, 3-D) and the split form (``ffn_down_exps.<e>``, or
    ``ffn_down.<e>``, one 2-D plane per expert). The split form used to be invisible
    -- the suffix parse read the expert index as the tensor's name, so every one of
    them landed in ``unmapped`` and a model that stores its experts split presented
    the same writeback surface as a dense model of the same width. Each plane is its
    own target because each plane is its own tensor, and one per-layer axis in output
    space is the arithmetic for all of them. A storage form whose *output* axis is not
    the one the width test reads (a transposed plane) is still not recognised, which is
    the same limit a transposed 3-D stack has.
    """
    by_layer, unmapped = {}, []
    for name, dims in shapes.items():
        parsed = block_parts(name)
        if parsed is None or len(dims) not in (2, 3):
            continue
        layer, suffix, expert = parsed
        if int(dims[1]) != int(width):
            continue
        if len(dims) == 3:
            # A fused expert stack: only the down projection writes the residual (the
            # gate/up experts are input-side).
            if suffix in EXPERT_DOWN_NAMES:
                by_layer.setdefault(layer, []).append(name)
            else:
                unmapped.append(name)
            continue
        if expert is not None:
            # Split storage: one plane per expert, named by `moe` as `*_exps.<e>` or as
            # `<kind>.<e>`. The routed expert's down plane is the residual write.
            if suffix in EXPERT_DOWN_NAMES or WRITEBACK_TENSOR.match(suffix):
                by_layer.setdefault(layer, []).append(name)
            else:
                unmapped.append(name)
            continue
        if not WRITEBACK_TENSOR.match(suffix):
            unmapped.append(name)
            continue
        by_layer.setdefault(layer, []).append(name)
    return {'targets': {layer: sorted(names) for layer, names in sorted(by_layer.items())},
            'unmapped_writeback_width': sorted(unmapped),
            'mtp_blocks': mtp_blocks(shapes)}

def gguf_weight_shapes(artifact, reader=None, include_experts=False):
    """name -> (in, out) in ggml/gguf dimension order for every 2D weight.

    GGUF stores linear weights transposed from torch, so GGUFReader .shape is
    [in, out]: blk.5.ffn_down = (10240, 2560) = (ffn, hidden) on spark2_5, and
    qwen3-4b blk.9.attn_output = (4096, 2560) = (heads*head_dim, hidden). The
    torch layout is the reversed pair, which is what ggufio.dequantize_tensor
    hands back. ``include_experts`` adds 3-D stacked expert tensors as
    (in, out, experts). ``reader`` lets a caller that already parsed the header
    share it.
    """
    reader = reader or GGUFReader(str(artifact))
    shapes = {}
    for t in reader.tensors:
        if len(t.shape) == 2:
            shapes[t.name] = tuple(t.shape)  # (in, out)
        elif include_experts and len(t.shape) == 3:
            shapes[t.name] = tuple(t.shape)  # (in, out, experts)
    return shapes

def inferred_hidden_width(shapes):
    """Modal output width of the residual-write projections the artifact carries.

    The artifact never states its hidden size; its writeback projections do, and
    the majority width is the residual stream's (a partial file still has more
    agreeing tensors than disagreeing ones). None when no writeback name is
    present at all — then there is nothing to infer from, which is itself the
    finding.
    """
    widths = {}
    for name, dims in shapes.items():
        match = re.match(r'^blk\.\d+\.(.+)\.weight$', name)
        if match is None or len(dims) != 2:
            continue
        if not WRITEBACK_TENSOR.match(match.group(1).split('.')[-1]):
            continue
        widths[int(dims[1])] = widths.get(int(dims[1]), 0) + 1
    if not widths:
        return None
    return max(widths.items(), key=lambda item: item[1])[0]
