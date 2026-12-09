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


def discovery_report(discovered, limit=DISPLAY_LIMIT):
    """One discovery result as the fields a reader has to be able to read.

    Two facts, stated separately because they answer different questions: what the
    edit WILL touch (``writeback_targets``) and what it will NOT touch and why
    (``unmapped_writeback_width*``). The names are bounded -- they are display -- and
    the two counts are not, because they are the claim. ``*_by_suffix`` is what makes
    the count legible without the names: "43 hidden-wide tensors were not edited, 41 of
    them ffn_down_shexp" is a sentence a reader can build from these five keys alone.
    """
    targets = [name for names in discovered['targets'].values() for name in names]
    unmapped = list(discovered['unmapped_writeback_width'])
    return {'writeback_targets': len(targets),
            'writeback_targets_by_suffix': writeback_tally(targets),
            'unmapped_writeback_width': unmapped[:limit],
            'unmapped_writeback_width_total': len(unmapped),
            'unmapped_writeback_width_by_suffix': writeback_tally(unmapped)}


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
    """
    by_layer, unmapped = {}, []
    expert_down = re.compile(r'(?:^|\.)(?:ffn_down|down_proj|w2)_exps$')
    for name, dims in shapes.items():
        match = re.match(r'^blk\.(\d+)\.(.+)\.weight$', name)
        if match is None or len(dims) not in (2, 3):
            continue
        layer, suffix = int(match.group(1)), match.group(2).split('.')[-1]
        if int(dims[1]) != int(width):
            continue
        if len(dims) == 3:
            if expert_down.search(suffix):
                by_layer.setdefault(layer, []).append(name)
            else:
                unmapped.append(name)
            continue
        if not WRITEBACK_TENSOR.match(suffix):
            unmapped.append(name)
            continue
        by_layer.setdefault(layer, []).append(name)
    return {'targets': {layer: sorted(names) for layer, names in sorted(by_layer.items())},
            'unmapped_writeback_width': sorted(unmapped)}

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
