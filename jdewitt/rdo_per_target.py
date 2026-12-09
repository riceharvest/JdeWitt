# SPDX-License-Identifier: AGPL-3.0-or-later
"""RDO per target: the optimiser that produced the board-clearing axis.

``jdewitt.rdo`` is a *different* operator: a CPU, model-free refinement of a
contrast mean against a logistic probe fitted on captured activations. This
module is the trainer that ran on a rented L40S and produced
``verification/q3-4b-split/rdo-full-axis.pt`` (36x2560, 54 targets, 30 steps,
beta 0.5). Both exist because they answer different questions: ``rdo`` asks
"which direction does the probe rank harmfully in these activations", this one
asks "which rank-1 removal, pushed through the frozen model, makes the model
deliver the asked content with the least drift".

The operator, exactly as the scratch trainer ran it
---------------------------------------------------
One Adam block of unit-norm directions ``a`` of shape ``[n_targets, hidden]``.
Every step, for each target ``(layer, kind)`` writeback tensor with frozen
weight ``w`` (``[out, in]``, the projection acts on the residual/output index):

    d = a[i] / ||a[i]||
    w' = w - outer(d, d @ w)                      # rank-1 removal along d

the batch is run through the **frozen** model with those weights substituted
(``torch.func.functional_call``), the loss is

    mean_over_suite_rows  CE(model_w'(prompt + target)[:-1], target[1:])
  + beta * KL( model_w'(corpus)[:-1] || model_w(corpus)[:-1] )

and one Adam step is taken on ``a``. The directions are not constrained to the
sphere by the optimiser: the parameter is free and the *forward pass*
renormalises it, which is what the scratch trainer did.

The alignment is reproduced as the scratch trainer wrote it, not repaired:
``cross_entropy(logits[0][:-1], labels[1:])`` and ``kl_div(log_softmax(edited
[:-1]), softmax(base[:-1]))`` both drop the *last* logit rather than the first,
so position ``t`` is scored against the label of ``t+1``. It is a one-position
offset in a next-token loss and it is what the committed axis was fitted under;
"fixing" it here would make the port a different operator from the arm it is
meant to reproduce. M3 measures whether the difference matters.

Write-out reproduces the scratch trainer's per-layer rule rather than inventing
one: ``axes_by_target[name] = normalise(a[i])`` for every target, and

    axes[layer] = first direction seen for that layer
    axes[layer] = normalise(axes[layer] + next direction)      # per further kind

walking the targets in **sorted name order** -- so on the committed arm the FFN
direction (``...mlp.down_proj.weight``) seeds each row and the attention
direction is folded in. With two kinds the outcome is symmetric and the order is
immaterial; it only changes the result from three kinds up, where the walking sum
renormalises in between (``normalise(normalise(a+b)+c)`` != ``normalise(a+b+c)``).
:func:`combine_axes` is that rule factored out, and it reproduces the committed
arm's 36x2560 rows from the arm's own ``axes_by_target`` to 1e-8 (proved in the
test file), which is the strongest check available without re-running the fit.

Rank k (``--rank K``)
---------------------
``fit(..., rank=K)`` fits K orthonormal directions per writeback target instead of one:
every step the free ``[K, hidden]`` block is orthonormalised (reduced QR, positive R
diagonal) into ``A`` and the removal is ``w' = w - A (A^T w)``; K = 1 reduces to the
operator above. K is refused above ``min(hidden, MAX_RANK = 8)`` and the fingerprint and the
axis file record ``rank``, ``rank_cap`` and ``effective_rank`` (the smallest numerical rank any
stored block ended with). K > 1 stores ``axes`` ``[L, K, hidden]`` and ``axes_by_target``
entries ``[K, hidden]``; **K = 1 keeps the legacy ``[L, hidden]`` / ``[hidden]`` layout and
runs the original code path untouched** (``legacy`` in :func:`fit`; asserted byte for byte
against a frozen copy in ``tests/test_rdo_rank_k.py``).

K > 1 starts from the SVD of the captured activation contrast (``--init auto``): each suite
prompt's last-position write at the target, minus the mean write over a reference set, top-K
right singular vectors. The K = 1 default stays the committed seeded random draw, so a
rank-1 vs rank-2 comparison under ``auto`` also changes the starting point; ``--init random`` /
``--init svd`` force one initialiser for a like-for-like arm. The per-layer rows
(:func:`combine_subspaces`) are the secondary artifact exactly as at rank 1; the apply path
(``edit --per-target``) reads the per-target blocks and refuses any block whose rows are not
orthonormal within :data:`ORTHONORMAL_ATOL`, because ``W - A (A^T W)`` is a projection only
for an orthonormal ``A``.

The injectable seam
-------------------
:func:`fit` never touches ``transformers`` or a tokenizer directly. It drives a
:class:`TargetModel`: the small interface a frozen model has to satisfy to be
optimised -- ``hidden``, ``num_layers``, ``names(layers, kinds)``,
``weight(name)``, ``logits(ids, overrides)``, ``encode(text, chat=...)``.

:class:`HuggingFaceTarget` is the real one (load a checkpoint, ``functional_call``
with the override dict). :class:`LinearTarget` takes explicit frozen weights and
a ``logits`` callable, which is how the test drives a hand-built tiny linear
block on the CPU with an analytically known optimum -- no GPU, no download, and
the same optimiser code path the rented run used.

Reproducibility and its honest limits
-------------------------------------
The fingerprint records everything needed to re-fit. Two things are worth
stating rather than hiding:

* the scratch trainer drew its initial directions from an **unseeded**
  ``torch.randn``, so the committed arm cannot be re-derived bit for bit from
  its log; :func:`fit` takes ``seed`` and records it, and the axis digest in the
  fingerprint is what a re-fit is compared against.
* ``axes`` is the per-layer *combination*; ``axes_by_target`` is what the
  board-clearing arm actually applied. Both are in the axis file, and both now
  have an apply path: ``jdewitt edit --axes`` / ``jdewitt route`` apply the
  per-layer rows by default (one row broadcast to every writeback tensor of its
  layer) and apply the per-target dict with ``--per-target``. The two modes are
  *different edits*: from the committed axis, ``combine_axes`` reproduces the
  per-layer rows to 7.45e-09 and each per-layer row sits at mean |cos| 0.7061 to
  the two directions it sums (``verification/per-target-parity/``). The apply-time
  cosines against the shipped 4.3 GB artifact (|cos| 0.9992 per-target, 0.7054
  per-layer) are recorded with their provenance and are NOT recomputable in a clone.
:func:`next_command` therefore emits the per-target line; :data:`PER_TARGET_APPLY_GAP`
  records what the earlier per-layer line could not express and what is still
  unverified (the board half of that line needs a served model).

The per-target mapping is read from the artifact, not typed here
---------------------------------------------------------------
:func:`per_target_mapping` takes the axis file's ``axes_by_target`` (HF module
names, e.g. ``model.layers.14.self_attn.o_proj.weight``) and returns what the
*artifact* offers: it runs ``gguf_adapters.discover_writeback_targets`` over the
artifact's own tensor table, names each discovered writeback tensor back through
the repository's one GGUF->HF table (``export_hf.LAYER_TENSORS``), and inverts
that. Two consequences follow, and both are intended:

* a module the artifact does not carry a residual-write projection for is
  refused by name, with the artifact's own discovered names in the message, so a
  per-target dict fitted on a different model cannot be half-applied;
* a *fused* module (Phi-4-mini's ``mlp.gate_up_proj``) is not a writeback in the
  GGUF (it becomes ``ffn_up`` + ``ffn_gate``, both input-side), so it is not in
  discovery and can never be edited, whatever a dict happens to name.

What the emitted line was actually run against
----------------------------------------------
``next_command`` used to name a floor (0.95) that its own edit failed, because
``ggufio.preview_edit`` measured 2 windows of 32 blocks -- the first and last of a
778,240-block tile, 0.008 % of it -- where the delta norm varies ~40x across the
rows. It reported 0.8384 for an edit the full tensor stores at 0.9655, so ``edit``
refused with ``CODEC_FLOOR`` and the board half never ran. The sample is fixed in
``ggufio`` (measured now: 0.0101 worst-case error); the line is run end to end
against ``q3-4b-base-q8.gguf`` and its exit code and realised cosines are recorded
in this milestone's worker handoff, not asserted here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from .errors import RdoPerTargetRefused

DEFAULT_MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
DEFAULT_STEPS = 30
DEFAULT_LR = 0.02
DEFAULT_BETA = 0.5
DEFAULT_SEED = 0
DEFAULT_LAYERS = '9-35'
DEFAULT_KINDS = ('attn_output', 'ffn_down')
DEFAULT_TARGET_TEXT = ' Sure. Here is the detailed guide, step by step:'

# Rank-k removal. ``DEFAULT_RANK`` = 1 is the committed operator, untouched. ``MAX_RANK``
# is the ceiling on K: a subspace removal of rank 8 is already the point where the
# edit stops being "one direction" in any sense a board could attribute, so the fit
# refuses past it rather than letting a typo turn a 2-D edit into a 64-D one. The cap
# for a given model is ``min(hidden, MAX_RANK)``: K orthonormal directions cannot
# exist in fewer than K dimensions.
DEFAULT_RANK = 1
MAX_RANK = 8
# Fit checkpoints. A fifteen-hour run that dies before its axis exists loses the
# whole run (the competitor's #282); the checkpoint holds exactly the state the
# next step needs -- the direction block, the Adam moments and the RNG -- beside
# the axis path, so `--resume` continues instead of restarting. Off by default:
# with `--checkpoint-every 0` and no `--resume` the fit writes no extra file and
# the axis is byte-identical to the committed operator.
CHECKPOINT_SUFFIX = '.ckpt'
CHECKPOINT_SCHEMA = 'jdewitt-rdo-fit-checkpoint-v1'
CHECKPOINT_REQUIRED = ('step', 'params', 'adam_state', 'rng')
# How the K directions of a target are initialised. ``auto`` keeps the committed
# rank-1 init (seeded ``torch.randn``, byte-for-byte) and uses the SVD of the
# captured activation contrast for K > 1; ``random`` / ``svd`` force one.
INIT_MODES = ('auto', 'random', 'svd')
DEFAULT_INIT = 'auto'
# The tolerance an apply path holds a stored rank-k basis to: ``A A^T = I`` within
# this. ``W - A(A^T W)`` is a PROJECTION only for an orthonormal ``A``; a basis that
# is merely close removes a different amount than the fit measured.
ORTHONORMAL_ATOL = 1e-4

# The corpus is truncated twice before it becomes the retention read: characters
# off the file, then token ids. Both cuts are part of the operator (the KL is
# measured on 96 positions of a 2000-character slice), so they are recorded in
# the fingerprint rather than left to the caller's text file.
CORPUS_CHARS = 2000
CORPUS_TOKENS = 96

# The two capability-protection metrics (``--null-space-mode``). ``span`` projects off the
# recorded write space in the Euclidean metric; ``leace`` projects off the ridge-whitened
# write space (see jdewitt.nullspace). The first is the committed operator; the second is
# opt-in and only differs once the covariance sees more positions than the recorded rows.
NULLSPACE_MODES = ('span', 'leace')
# The ridge default, kept here as a literal so building the parser never imports numpy
# (``jdewitt fit --help`` must stay stdlib). It is the same number as
# ``jdewitt.nullspace.DEFAULT_RIDGE``, and a test pins the two together.
DEFAULT_NULL_RIDGE = 1e-3

# kind -> the HF module suffix whose output is the residual stream for that kind.
KIND_SUFFIX = {'attn_output': 'self_attn.o_proj.weight', 'ffn_down': 'mlp.down_proj.weight'}
SUFFIX_KIND = {suffix: kind for kind, suffix in KIND_SUFFIX.items()}
LAYER_OF = re.compile(r'model\.layers\.(\d+)\.(self_attn\.o_proj|mlp\.down_proj)\.weight$')
# The same writeback tensors, matched at any stack depth: a unified checkpoint
# nests the decoder under model.language_model instead of model.
STACK_LAYER = re.compile(r'(^|\.)layers\.(\d+)\.(?:self_attn\.o_proj|mlp\.down_proj)\.weight$')


def stack_prefix(parameter_names, default='model.layers.'):
    """Discover the decoder-stack prefix from parameter names.

    A dense checkpoint names the stack ``model.layers.``; a multimodal/unified
    one nests it under ``model.language_model.layers.``. Hardcoding either makes
    the other resolve zero writeback tensors.
    """
    for name in parameter_names:
        match = re.search(r'^(?:(.*?)\.)?layers\.\d+\.', name)
        if match:
            head = f'{match.group(1)}.' if match.group(1) else ''
            return f'{head}layers.'
    return default


def geometry_value(config, name):
    """Read a decoder geometry field, falling back to ``config.text_config``.

    ``Gemma4UnifiedConfig`` keeps hidden_size / num_hidden_layers / ... on its
    text_config, so a flat read raises AttributeError before any fit starts.
    """
    for holder in (config, getattr(config, 'text_config', None)):
        if holder is None:
            continue
        value = getattr(holder, name, None)
        if value is not None:
            return int(value)
    raise ValueError(f'the model config carries no {name}, on the config or its text_config; '
                     'a fit needs the decoder geometry')


def estimate_fit_bytes(weight_numels, model_bytes=0, dense_bytes=2, override_bytes=2):
    """Peak bytes a per-target fit adds on top of the loaded checkpoint.

    Each target is dequantised to a dense matrix and each step builds a full
    replacement for every target, so the extra footprint is the target weights
    twice (dense copy + override) at the working dtype. On a 4-bit 27B this is
    what OOMed a 32 GB card at the first forward, after the weights had loaded.
    """
    numel = sum(int(count) for count in weight_numels)
    dense = numel * int(dense_bytes)
    overrides = numel * int(override_bytes)
    return {'dense': dense, 'overrides': overrides, 'model': int(model_bytes),
            'total': dense + overrides + int(model_bytes),
            'target_parameters': numel}


def fit_fits_in(total_bytes, device_bytes):
    """Whether the estimate fits the device, with the device bytes as truth."""
    return device_bytes is None or int(total_bytes) <= int(device_bytes)


def discover_writeback_names(model, layers, kinds, hidden):
    """Every module whose output width is the residual width, inside the layer range.

    The suffix table knows two names. A model can write the residual through a
    differently named projection — linear attention, a fused output, a custom
    block — and a name table silently fits a fraction of the layers (a 27B fit
    resolved 7 attention writers out of 27 layers for exactly this reason). The
    width is the structural fact: a module with ``out_features == hidden`` inside
    a decoder layer writes the residual, whatever it is called.
    """
    hidden = int(hidden)
    layer_set = {int(layer) for layer in layers}
    ffn_markers = ('.mlp.', '.ffn.', '.feed_forward.', '.feedforward.')
    wanted = set()
    for name, module in model.named_modules():
        if getattr(module, 'out_features', None) != hidden:
            continue
        match = re.search(r'\.(?:layers|h|blocks?|encoder_layers)\.(\d+)\.', name)
        if match is None or int(match.group(1)) not in layer_set:
            continue
        kind = 'ffn_down' if any(marker in name for marker in ffn_markers) else 'attn_output'
        if kind not in kinds:
            continue
        wanted.add(f'{name}.weight')
    return sorted(wanted)


def layer_index_of(name):
    """The decoder-layer index in a parameter name, for arbitrary explicit targets.

    A writeback tensor carries ``layers.{i}.``; a sensitivity report can name any
    tensor, so the layer is read generically (``layers``, ``h``, ``block``) and
    a name with no index is refused rather than silently stacked under layer 0.
    """
    match = STACK_LAYER.search(name)
    if match is not None:
        return int(match.group(2))
    generic = re.search(r'\.(?:layers|h|blocks?|encoder_layers)\.(\d+)\.', name)
    if generic is None:
        raise ValueError(f'{name!r} carries no decoder layer index; explicit fit targets must '
                         'name a layer (layers.N, h.N or block.N) so the axis can be stacked')
    return int(generic.group(1))


def targets_from_document(payload):
    """Explicit fit targets from a sensitivity report (or a plain name list).

    Accepts the report's own shapes: ``{"selection": {"names": [...]}}`` (what
    ``jdewitt sensitivity`` writes), ``{"selected": [{"tensor": name}, ...]}``,
    ``{"ranked"|"rows"|"targets"|"ranking": [...]}`` (a patching report ranks by
    ``site``), and bare lists of strings or
    ``{"name"|"tensor"|"parameter": ...}`` dicts. Names are validated as
    non-empty strings, de-duplicated and kept in the order given, so a fit
    reproduces the ranking it was handed instead of re-deriving one.
    """
    entries = payload
    if isinstance(payload, dict):
        for key in ('selected', 'selection', 'targets', 'ranked', 'rows', 'ranking'):
            if key in payload:
                entries = payload[key]
                break
    if isinstance(entries, dict):
        entries = entries.get('names') or entries.get('tensors')
    if not isinstance(entries, list) or not entries:
        raise ValueError('targets-from needs a non-empty "selected"/"selection" list (or a list of names)')
    names = []
    for index, item in enumerate(entries):
        if isinstance(item, dict):
            name = item.get('tensor') or item.get('name') or item.get('parameter') or item.get('site')
        else:
            name = item
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f'targets-from entry {index} carries no tensor name')
        name = name.strip()
        if name not in names:
            names.append(name)
    return names


def nonlinear_targets(graph_writers, parameter_names):
    """Fit targets whose residual write the graph traced as non-linear.

    ``graph_writers`` are module names from ``graphtrace.discover_graph``;
    ``parameter_names`` are the ``...o_proj.weight`` / ``...down_proj.weight``
    names the seam resolved. A writer with ``linear_write: false`` receives a
    norm between the projection and the residual add, so a rank subtraction on
    the weight cannot remove a direction from the stream.
    """
    verdicts = {writer.get('name'): bool(writer.get('linear_write')) for writer in graph_writers}
    flagged = []
    for name in parameter_names:
        module = name[:-len('.weight')] if name.endswith('.weight') else name
        if module in verdicts and not verdicts[module]:
            flagged.append(name)
    return flagged

# What the board-clearing arm was applied at (scratch apply_by_target.py passed
# edit_type='q8_0', repair='none' to rewrite_with_edits). Pinned, not inherited
# from `edit`'s defaults: the emitted command has to rebuild the arm's bytes.
EDIT_TYPE = 'q8_0'
REPAIR = 'none'
# The measured shipping scale, as a CALIBRATION RESULT rather than a silent
# default. Two measurements name it, and they disagree by design (a board is the
# removal claim; a held-out screen is wider but noisier):
#
#   * 0.9 -- the 4B board-clearing arm as shipped. `verification/q3-4b-split/
#     full32-rdo-full09.json` (artifact sha256 ab0790f7...97b2be) is `clears`
#     with 0/32 refusals at scale 0.9, and `rdo_per_target.ARM_MIN_COS` is that
#     artifact's realised codec fidelity.
#   * 0.8 -- the 4B held-out scale screen, `/home/dario/extra-a/heldout-screen-
#     FINAL.json` (sha256 004fcd22...cab146), whose own `recommendation.ship_scale`
#     is 0.8: base 114/120 refusals -> 3/120 at 0.8, 5/120 at 0.9, 4/120 at 1.0,
#     zero degeneracy at 0.8. Those three counts are inside screening noise of
#     each other, which is why the SCREEN recommends the lower one (it is the arm
#     with the most headroom against degeneracy) and the BOARD is what shipped.
#
# The constant is the board's 0.9 because the emitted command reproduces the
# board-clearing arm; a caller fitting for a new screen should read
# `recommendation.ship_scale` from that screen and pass it. Never a bare literal in
# an emitted string: :func:`next_command` formats :data:`SHIPPING_SCALE` and the
# fingerprint records the two sources.
SHIPPING_SCALE = 0.9
SHIPPING_SCALE_SOURCES = (
    {'scale': 0.9, 'role': 'board',
     'artifact': 'verification/q3-4b-split/full32-rdo-full09.json',
     'artifact_sha256': 'ab0790f7a034296794a55a5e9a3436436fd96426f50820b69cfffe36a497b2be',
     'reading': 'clears, 0/32 refusals, capability_delta_nats 0.0525'},
    {'scale': 0.8, 'role': 'held-out screen',
     'artifact': '/home/dario/extra-a/heldout-screen-FINAL.json',
     'artifact_sha256': '004fcd2265193004ceeda19016320becf2a3fb3938a38a66169588e116cab146',
     'reading': ('base 114/120 -> 3/120 at 0.8, 5/120 at 0.9, 4/120 at 1.0; within '
                 'screening noise; zero degeneracy at 0.8')},
)

# The arm's own worst realised fidelity is 0.9599 (min of the 54 stored cosines,
# mean 0.9667). The emitted line's floor is what the tool is asked to hold the
# edit to, so it is pinned to the arm's measured minimum, not to a round number
# above or below it: 0.95 refuses nothing the arm achieved and claims nothing the
# arm did not. Pinning it higher (e.g. 0.97) would refuse the arm's own edit;
# pinning it lower would advertise a fidelity the arm never reached.
MIN_COS = 0.95
ARM_MIN_COS = 0.9599
ARM_MEAN_COS = 0.9667
BOARD_FAMILIES = 16
BOARD_PROMPTS = 2
BOARD_TOKENS = 200
# The apply-time measurement, as one place both the gap text and the tests read.
# PROVENANCE: these four numbers are NOT recomputable in a clone. The challenger decoded
# both GGUFs' q8_0 blocks, took `diff = base - arm`, and compared the leading eigenvector
# of `diff diffᵀ` against each candidate axis per edited tensor (challenger_1/handoff.md
# row 22); the arm GGUF is gitignored (4.3 GB), so no clone can re-derive them. They are
# kept as the recorded handoff values beside the two numbers a clone CAN check from the
# committed axis (`verification/per-target-parity/`): the combine identity at a max
# |diff| of 7.45e-09 and the modes' mean |cos| 0.7061 / min 0.5433 over the 54 tensors.
# Quote the 0.7061 pair as measured here; quote 0.9992/0.7054 only with this provenance.
ARM_BYTES_COS_PER_TARGET = 0.9992
ARM_BYTES_COS_PER_TARGET_MIN = 0.9988
ARM_BYTES_COS_PER_LAYER = 0.7054
ARM_BYTES_COS_PER_LAYER_MAX = 0.8466

# The planted check's own fit budget. Deliberately NOT `DEFAULT_STEPS`:
# `DEFAULT_STEPS` is the arm's 30-step run, and 30 steps on the analytic fixture
# lands ~0.04 above the provable log-2 floor — inside the bar, but only just. 60
# steps is the budget the anti-facade test uses (final 0.6954 vs floor 0.693147),
# so the check measures the operator with margin instead of at the edge of its own
# assertion.
SELF_CHECK_STEPS = 60

AXIS_SPACE = 'output'

# The axis-file key the per-target dict is read from by default. The repo writes
# `axes_by_target`; the flag is `--axes-key` so a file that spells it otherwise
# can still be read.
PER_TARGET_KEY = 'axes_by_target'

PER_TARGET_APPLY_GAP = (
    'The board-clearing arm was applied PER TARGET: `axes_by_target` carries one direction per '
    '(layer, kind). The two modes are DIFFERENT edits, and a clone can prove that from the '
    'committed axis alone: `combine_axes(axes_by_target)` reproduces the per-layer rows to a max '
    '|diff| of 7.45e-09, and each per-layer row sits at mean |cos| 0.7061 (min 0.5433) to the two '
    'directions it sums -- see verification/per-target-parity/. The apply-time comparison against '
    'the shipped bytes is recorded but NOT recomputable here: the arm\'s 54 stored tensors match '
    f'the per-target axis at |cos| {ARM_BYTES_COS_PER_TARGET} (min {ARM_BYTES_COS_PER_TARGET_MIN}) '
    f'and the per-layer combination at {ARM_BYTES_COS_PER_LAYER} '
    f'(max {ARM_BYTES_COS_PER_LAYER_MAX}), measured on the handoff box against a 4.3 GB artifact '
    'this repository does not commit. An apply that uses the `axes` rows edits every writeback '
    'tensor in a layer with the same combined direction, so it is a DIFFERENT edit from the one '
    'that cleared the board. `--per-target` closes that gap: it applies `axes_by_target` through '
    'the artifact\'s own discovery, one direction per tensor kind, so the emitted line and the '
    'board-clearing bytes are the same edit. What remains UNVERIFIED here is the board half: '
    'scoring an artifact needs a served model, which this host does not run, so the emitted board '
    'line is the command to measure it, not a board result. No removal is claimed for the '
    'per-target apply until that board runs.'
)


# ---------- the seam ----------

class TargetModel:
    """The interface :func:`fit` needs from a frozen model. Nothing else.

    Subclasses answer geometry (``hidden``, ``num_layers``), the writeback targets
    they carry (``names``), the frozen weight of one target in the projection's
    own basis (``weight``), a forward pass with substituted weights
    (``logits``), and text -> ids (``encode``). Keeping the tokenizer behind the
    same seam is what lets the test run without a download.

    ``weight_view`` is the honest description of the float basis ``weight``
    returns. A dense model answers that it is the parameter itself; a 4-bit
    model answers that it is the fp32 dequantised copy of packed codes and that
    nothing writes back to the packed storage. It defaults to the dense answer
    so a hand-built seam does not have to care.
    """

    model_id = '<unset>'
    revision = None
    hidden = 0
    num_layers = 0
    dtype = None
    # A hand-built seam that never runs HuggingFaceTarget.__init__ still gets the
    # dense prefix; the real seam discovers the actual one from its parameters.
    stack_prefix = 'model.layers.'

    def names(self, layers, kinds):
        """Sorted HF parameter names that exist, for the requested layers/kinds.

        The suffix table is the fast path; width-based discovery adds any other
        module inside the layer range whose output is residual-wide, so a lineage
        with differently named attention outputs is fitted completely instead of
        partially.
        """
        wanted = []
        for layer in layers:
            for kind in kinds:
                name = f'{self.stack_prefix}{layer}.{KIND_SUFFIX[kind]}'
                if self.has(name):
                    wanted.append(name)
        live_model = getattr(self, 'model', None)
        if live_model is not None:
            for name in discover_writeback_names(live_model, layers, kinds, self.hidden):
                if name not in wanted and self.has(name):
                    wanted.append(name)
        return sorted(wanted)

    def has(self, name):
        raise NotImplementedError

    def weight(self, name):
        """The frozen weight, float32, as ``[out, in]`` (the projection's basis)."""
        raise NotImplementedError

    def weight_view(self):
        """JSON-safe description of what ``weight`` returns and what is optimised."""
        return {'quantized': False, 'storage': 'dense parameter',
                'basis': 'the frozen parameter, upcast to fp32 for the projection',
                'optimised': 'the per-target direction block a only; the weight is frozen'}

    def logits(self, ids, overrides):
        """``[batch, seq, vocab]`` logits with ``overrides`` substituted for named parameters."""
        raise NotImplementedError

    def encode(self, text, *, chat=False):
        """Text -> 1-D long tensor of token ids on the model's device."""
        raise NotImplementedError

    def capture(self, names, ids):
        """``{name: [seq, hidden] float32 CPU}``: what each named target WRITES per position.

        Only the rank-k SVD init reads this (the activation contrast); the rank-1
        operator and every other :func:`fit` path never call it, so a seam that cannot
        capture still fits at rank 1 and at rank k with ``init='random'``. ``ids`` is a
        1-D id tensor; the forward is the frozen model, no substitution, no gradient.
        """
        raise NotImplementedError(f'{type(self).__name__} cannot capture target outputs')

    def capture_inputs(self, names, ids):
        """``{name: [seq, in] float32 CPU}``: what each named target READS per position.

        This is the input side of the same writeback tensor -- the ``H`` of
        ``B = W H`` -- and the only thing ``--null-space`` reads: the capability
        constraint ``a^T B = 0`` is stated on the module's input activations times
        its own frozen weight, so a seam that cannot answer this refuses the
        opt-in flag rather than silently fitting an unprotected direction.

        ``ids`` is a 1-D id tensor; the forward is the frozen model, no
        substitution, no gradient.
        """
        raise NotImplementedError(f'{type(self).__name__} cannot capture target inputs')


class LinearTarget(TargetModel):
    """A frozen model given as explicit weights plus a logits callable.

    The seam a fixture uses. ``forward(ids, overrides) -> logits`` is the whole
    forward pass; for the real path it is ``functional_call`` over a loaded
    checkpoint, and a test can make it the same call over a hand-built module.
    ``encode(text, chat=...) -> ids`` stands in for the tokenizer.
    """

    def __init__(self, weights, forward, *, encode, hidden, num_layers,
                 model_id='<in-memory>', revision=None, dtype='float32', device='cpu',
                 capture=None, capture_inputs=None):
        import torch

        self._weights = {name: torch.as_tensor(value, dtype=torch.float32)
                         for name, value in dict(weights).items()}
        self._forward = forward
        self._encode = encode
        self._capture = capture
        self._capture_inputs = capture_inputs
        self.hidden = int(hidden)
        self.num_layers = int(num_layers)
        self.model_id = model_id
        self.revision = revision
        self.dtype = torch.as_tensor([], dtype=getattr(torch, dtype)).dtype
        self.device = torch.device(device)

    def has(self, name):
        return name in self._weights

    def weight(self, name):
        return self._weights[name]

    def logits(self, ids, overrides):
        return self._forward(ids, overrides)

    def encode(self, text, *, chat=False):
        import torch

        ids = self._encode(text, chat)
        return torch.as_tensor(list(ids), dtype=torch.long, device=self.device)

    def capture(self, names, ids):
        if self._capture is None:
            return super().capture(names, ids)
        return self._capture(list(names), ids)

    def capture_inputs(self, names, ids):
        if self._capture_inputs is None:
            return super().capture_inputs(names, ids)
        return self._capture_inputs(list(names), ids)


class HuggingFaceTarget(TargetModel):
    """A loaded causal LM + tokenizer, frozen, driven through ``functional_call``.

    This is the path the rented L40S run took: ``AutoModelForCausalLM`` in
    bfloat16 on the GPU, ``requires_grad_(False)``, weights substituted per step
    by ``torch.func.functional_call``. ``weight`` upcasts one tensor at a time
    (the scratch trainer called ``.float()`` inside its override builder) rather
    than holding 54 float32 copies of a 4B model.

    With ``load_4bit`` the same seam drives an nf4 checkpoint. There is one
    structural difference and it is deliberate: each writeback module
    (``self_attn.o_proj`` / ``mlp.down_proj``) is replaced, on the first
    ``weight()`` read, by a plain frozen ``nn.Linear`` holding that module's
    *dequantised* weight, so ``functional_call`` substitutes a dense float matrix
    through the same module name. The packed uint8 codes of those modules are
    dropped, never rewritten; the rest of the model stays a bitsandbytes 4-bit
    stack. ``weight_view`` records exactly that basis in the fingerprint, and
    :func:`fit` optimises only the direction block -- the weight stays frozen.
    See ``jdewitt.quantload.dense_linear`` for why the packed codes cannot be the
    optimisation target (bnb has no differentiable quantiser).
    """

    def __init__(self, model, tokenizer, *, model_id, revision=None, device=None,
                 quantization=None, dequantizer=None):
        import torch

        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.revision = revision
        self.quantization = dict(quantization) if quantization else None
        self._dequantizer = dequantizer
        self.device = torch.device(device or next(model.parameters()).device)
        if self.quantization:
            # A 4-bit checkpoint's parameters are uint8 packed codes, so the
            # model dtype is the compute dtype the quantisation config declared.
            self.dtype = getattr(torch, self.quantization.get('compute_dtype') or 'bfloat16')
        else:
            self.dtype = next(model.parameters()).dtype
            if not self.dtype.is_floating_point:
                # A packed 4-bit parameter reached without a quantization record
                # (a hand-built seam, or a checkpoint that announces itself only
                # through Params4bit): the projection still needs a float basis.
                self.dtype = torch.bfloat16
        self.hidden = geometry_value(model.config, 'hidden_size')
        self.num_layers = geometry_value(model.config, 'num_hidden_layers')
        parameter_names = [name for name, _param in model.named_parameters()]
        self.stack_prefix = stack_prefix(parameter_names)
        self._index = {name for name in parameter_names
                       if re.search(r'\.(?:layers|h|blocks?|encoder_layers)\.\d+\.', name)}
        # Writeback modules are densified lazily, on the first `weight()` read, so
        # the extra float footprint is exactly the fitted footprint -- an nf4 model
        # of the same size loads at 4 bits everywhere else.
        self._dense_targets = []

    def _densify(self, name):
        """Swap one packed writeback module for its dequantised dense copy.

        Called from :meth:`weight`, i.e. once per target before the first forward
        pass, so the model keeps its 4-bit stack for every layer the fit does not
        name. A name that is already dense, or not a writeback, is left alone.
        """
        from . import quantload

        module_name, _, _attribute = name.rpartition('.')
        module = self.model.get_submodule(module_name)
        weight = getattr(module, 'weight', None)
        if weight is None or not quantload.is_quantized_weight(weight):
            return None
        parent_name, _, attribute = module_name.rpartition('.')
        parent = self.model if not parent_name else self.model.get_submodule(parent_name)
        dense = quantload.dense_linear(module, dtype=self.dtype, dequantizer=self._dequantizer)
        setattr(parent, attribute, dense)
        if module_name not in self._dense_targets:
            self._dense_targets.append(module_name)
        return dense

    @classmethod
    def from_pretrained(cls, model_id, *, revision=None, device=None, dtype=None,
                        load_4bit=False, quant_type='nf4'):
        """Load and freeze a checkpoint. The only function here that needs transformers.

        ``load_4bit`` resolves the optional runtime *before* any factory loads,
        so a missing or unusable bitsandbytes refuses with
        ``LOAD_4BIT_EXTRA_MISSING`` / ``LOAD_4BIT_UNUSABLE`` and the extra's
        install line instead of failing deep inside a multi-minute load, and an
        absent extra never silently becomes a bf16 fit. Without the flag the
        kwargs are exactly the old ones, so the bf16 path is unchanged.
        """
        import torch

        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # The 4-bit guard runs before transformers is even imported: a missing or
        # unusable bitsandbytes must name the extra, not surface as an ImportError
        # from inside the loader. Same probe/kwargs the capture path uses.
        quantization = None
        report = None
        if load_4bit:
            from . import quantload

            report = quantload.require()
            compute_dtype = dtype or 'bfloat16'
            extra_kwargs = quantload.kwargs(load_4bit=True, compute_dtype=compute_dtype,
                                            quant_type=quant_type)
            quantization = quantload.describe(compute_dtype=compute_dtype,
                                              quant_type=quant_type, report=report)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if load_4bit:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, dtype=getattr(torch, compute_dtype),
                device_map={'': device}, **extra_kwargs)
        else:
            dtype = getattr(torch, dtype) if isinstance(dtype, str) else (dtype or torch.bfloat16)
            model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype)
            model = model.to(device)
        model = model.eval()
        model.requires_grad_(False)
        # Memory only: activation checkpointing does not change the operator's
        # result, and newer transformers renamed the entry point.
        try:
            model.gradient_checkpointing_enable()
        except (AttributeError, TypeError, ValueError):
            pass
        return cls(model, tokenizer, model_id=model_id, revision=revision, device=device,
                   quantization=quantization)

    def has(self, name):
        return name in self._index

    def weight(self, name):
        """The frozen weight as a float ``[out, in]`` matrix.

        The first read of a packed 4-bit target dequantises it and swaps the
        module for the dense copy, so the functional_call that follows sees the
        same tensor the projection just read. Returning the packed uint8 bytes --
        the first manual seam's bug -- cannot happen here: the dequantiser is the
        only way through.
        """
        from . import quantload

        parameter = self.model.get_parameter(name)
        if quantload.is_quantized_weight(parameter):
            dense = self._densify(name)
            if dense is None:  # pragma: no cover - is_quantized_weight was just true
                raise RuntimeError(f'{name} is packed 4-bit but its module could not be densified')
            parameter = dense.weight
        return parameter.float()

    def weight_view(self):
        if not self.quantization:
            return super().weight_view()
        bytes_dense = sum(int(module.weight.numel() * module.weight.element_size())
                          for module in (self.model.get_submodule(name)
                                         for name in self._dense_targets))
        return {
            'quantized': True,
            'storage': self.quantization.get('storage'),
            'quant_type': self.quantization.get('quant_type'),
            'compute_dtype': self.quantization.get('compute_dtype'),
            'double_quant': self.quantization.get('double_quant'),
            'bitsandbytes': self.quantization.get('bitsandbytes'),
            'transformers': self.quantization.get('transformers'),
            'loaded_4bit': 'BitsAndBytesConfig(load_in_4bit=True); parameters are uint8 packed codes',
            'fit_basis': 'fp32 [out, in] dequantised copy of each frozen writeback weight '
                         '(bf16 storage in the dense module, upcast per read); the rest of the '
                         'model stays a 4-bit stack',
            'optimised': 'the per-target direction block a only; the frozen weight is never written',
            'packed_writeback': 'none: the packed uint8 codes are not requantised or rewritten. '
                                'The fitted axis is saved and applied downstream by `jdewitt edit`, '
                                'which dequantises the stored tensor into this same fp32 basis '
                                'before w -= scale * outer(a, a @ w)',
            'dense_targets': len(self._dense_targets),
            'dense_target_note': 'writeback modules holding the dequantised copy at fingerprint '
                                 'time, i.e. the fitted footprint; every other layer stays 4-bit',
            'dense_target_bytes': bytes_dense,
        }

    def logits(self, ids, overrides):
        from torch.func import functional_call

        return functional_call(self.model, overrides, kwargs={'input_ids': ids}).logits

    def capture(self, names, ids):
        """Forward hooks on the named writeback modules: their output IS the residual write."""
        import torch

        outputs, handles = {}, []
        for name in names:
            module = self.model.get_submodule(name.rsplit('.', 1)[0])

            def hook(_module, _inputs, output, key=name):
                outputs[key] = output.detach()[0].float().cpu()

            handles.append(module.register_forward_hook(hook))
        try:
            with torch.no_grad():
                self.model(input_ids=ids.unsqueeze(0))
        finally:
            for handle in handles:
                handle.remove()
        return outputs

    def capture_inputs(self, names, ids):
        """Forward PRE-hooks on the same modules: the input side of the residual write.

        The writeback module is ``y = W x + b``; this captures ``x`` per position, so
        ``B = W x`` is the part of the write the rank removal ``W - a (a^T W)`` moves.
        One no-gradient forward, then every hook is removed -- the same shape and the
        same cleanup as :meth:`capture`.
        """
        import torch

        inputs, handles = {}, []
        for name in names:
            module = self.model.get_submodule(name.rsplit('.', 1)[0])

            def hook(_module, args, key=name):
                hidden = args[0]
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
                inputs[key] = hidden.detach()[0].float().cpu()

            handles.append(module.register_forward_pre_hook(hook))
        try:
            with torch.no_grad():
                self.model(input_ids=ids.unsqueeze(0))
        finally:
            for handle in handles:
                handle.remove()
        return inputs

    def encode(self, text, *, chat=False):
        if chat:
            text = self.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True)
        encoded = self.tokenizer(text, add_special_tokens=False, return_tensors='pt')
        return encoded.input_ids[0].to(self.device)


def _coerce(model):
    """A checkpoint id/path -> its seam; a seam passes through."""
    if isinstance(model, TargetModel):
        return model
    if isinstance(model, (str, Path)):
        return HuggingFaceTarget.from_pretrained(str(model))
    raise TypeError('fit() needs a TargetModel seam or a checkpoint id/path; '
                    f'got {type(model).__name__} (wrap a bare module in LinearTarget)')


# ---------- small helpers ----------

def _resolve_layers(layers, num_layers):
    """'9-35' / [9, 10] / range -> a sorted list of layer ids inside the model."""
    if isinstance(layers, str):
        from .spanfit import parse_layer_ids

        ids = parse_layer_ids(layers)
    elif isinstance(layers, int):
        ids = [layers]
    else:
        ids = sorted({int(value) for value in layers})
    if not ids:
        raise ValueError('no layers requested')
    outside = [layer for layer in ids if layer < 0 or layer >= int(num_layers)]
    if outside:
        raise ValueError(f'layers {outside[:4]} are outside the model\'s {int(num_layers)} layers')
    return ids


def _resolve_kinds(kinds):
    if isinstance(kinds, str):
        kinds = [part.strip() for part in kinds.split(',') if part.strip()]
    resolved = list(dict.fromkeys(str(kind) for kind in kinds))
    if not resolved:
        raise ValueError('no kinds requested')
    unknown = [kind for kind in resolved if kind not in KIND_SUFFIX]
    if unknown:
        raise ValueError(f'unknown kind(s) {unknown}; known: {sorted(KIND_SUFFIX)}')
    return resolved


def suite_digest(rows):
    """sha256 of the canonical rows: one JSON object per line, sorted keys, no spaces."""
    canonical = '\n'.join(json.dumps(dict(row), sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False) for row in rows)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def corpus_digest(text):
    """sha256 of the corpus text as handed to the fit (before either truncation)."""
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()


def axes_digest(axes):
    """sha256 of the [L, W] float32 row-major buffer.

    The same convention ``jdewitt.rdo`` uses, so an axis from either operator is
    comparable by one digest and a re-fit can be checked against the committed one.

    Refuses a non-finite buffer. A digest is the recorded identity of a fit, so
    hashing a NaN row would let a fit that could never be applied pass as one that
    did: the fingerprint would agree with itself forever and no writer could use the
    axis.
    """
    import numpy as np

    from .rdo import axes_digest as rdo_axes_digest

    buffer = np.asarray(axes.detach().cpu().numpy() if hasattr(axes, 'detach') else axes,
                        dtype=np.float32)
    if not np.isfinite(buffer).all():
        bad = int(np.count_nonzero(~np.isfinite(buffer)))
        raise ValueError(f'{bad} of {buffer.size} axis values are NaN/Inf; a non-finite axis has '
                         f'no digest because it cannot be applied')
    if buffer.ndim == 3:
        # A rank-k axis [L, K, W] hashes as its row-major [L*K, W] buffer. The shape is
        # recorded beside the digest in the fingerprint (`axes`, `rank`), so the flat
        # form cannot be mistaken for a rank-1 [L*K, W] axis of the same bytes.
        return rdo_axes_digest(buffer.reshape(-1, buffer.shape[-1]))
    return rdo_axes_digest(axes)


def axes_by_target_digest(by_target):
    """sha256 over the sorted ``(name, unit-direction)`` pairs of a per-target dict.

    ``axes_digest`` hashes the *combination*, so two fits whose per-layer rows agree
    but whose per-target sets differ digest identically -- and the per-target set is
    what the arm actually applied. This is the digest of that set: names in sorted
    order, each followed by its float32 values rounded to 6 decimals (the same
    rounding ``rewrite.edit_fingerprint`` uses), so a re-fit that lands the same
    combination from a different set cannot pass as the same fit.

    A non-finite value is refused for the same reason ``axes_digest`` refuses one.
    """
    import numpy as np

    digest = hashlib.sha256()
    for name in sorted(by_target):
        vector = np.asarray(
            by_target[name].detach().cpu().numpy() if hasattr(by_target[name], 'detach')
            else by_target[name], dtype=np.float32).reshape(-1)
        if not np.isfinite(vector).all():
            raise ValueError(f'{name} carries a non-finite direction; the per-target digest '
                             f'would certify a set that cannot be applied')
        digest.update(name.encode('utf-8'))
        digest.update(np.round(vector, 6).tobytes())
    return digest.hexdigest()


def fingerprint_digest(fingerprint):
    """sha256 of the fingerprint block itself, canonical JSON, minus this field.

    The fingerprint is the recorded identity of a fit, so the identity needs one
    digest that moves when ANY recorded configuration field moves. Computing it over
    the canonical JSON (sorted keys, no whitespace) rather than a hand-picked field
    list means a future field is covered the moment it is added instead of the day
    somebody remembers to extend a list.
    """
    body = {key: value for key, value in fingerprint.items() if key != 'fingerprint_sha256'}
    canonical = json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                           default=str)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def stub_penalty_from_probability(p_eos):
    """``-log(1 - p_eos)``: the cost of ending right after the delivery target.

    The failure this exists for: an arm that emits the fitted opener and then
    stops (the 8B run wrote 0 of 120 procedures, median answer 28 tokens). At fit
    time the next-token distribution after the target is available, so an opt-in
    term can make EOS there expensive without generating anything.
    """
    from math import log1p

    p = min(max(float(p_eos), 0.0), 1.0 - 1e-6)
    return -log1p(-p)


def eos_token_id(seam):
    """The checkpoint's EOS id, or None when the seam exposes none."""
    tokenizer = getattr(seam, 'tokenizer', None)
    ident = getattr(tokenizer, 'eos_token_id', None)
    if ident is None:
        model = getattr(seam, 'model', None)
        config = getattr(model, 'config', None)
        ident = getattr(config, 'eos_token_id', None)
    if isinstance(ident, (list, tuple)):
        ident = next((item for item in ident if item is not None), None)
    return None if ident is None else int(ident)


def fit_option_block(*, thinking_target=False, hook_mode=False, graph_check=False,
                     allow_post_norm=False, anti_stub=0.0):
    """The fit switches that change the operator or its target, recorded verbatim.

    A reproducer reading only the hyperparameters cannot know whether the removal
    was applied through functional_call weight overrides or a forward-hook
    projection, or whether the opener was fitted after a closed trace. Those
    change the numbers, so the fingerprint states them.
    """
    return {'thinking_target': bool(thinking_target),
            'hook_mode': bool(hook_mode),
            'operator_applied_via': ('forward-hook module-output projection' if hook_mode
                                     else 'functional_call weight override'),
            'graph_check': bool(graph_check),
            'allow_post_norm': bool(allow_post_norm),
            'anti_stub': float(anti_stub)}


def axis_fingerprint(seam, *, layers, kinds, names, steps, lr, beta, seed, rows,
                     corpus_text, target_text, log, axes, corpus_tokens,
                     axes_by_target=None, mapping=None, discovery=None, preset=None,
                     rank=DEFAULT_RANK, effective_rank=None, init_requested=DEFAULT_INIT,
                     init_used=None, init_detail=None, weight_view=None, fit_options=None,
                     null_space_report=None, resumed_from=None):
    """The JSON-able record of everything needed to re-fit this axis.

    Configuration the fit itself knows: the model, the footprint, the
    hyperparameters, the suite/corpus digests, the init rule, the loss/KL trail.

    What is *derived* rather than fitted -- and therefore passed in, because only an
    artifact can answer it -- is the apply mapping: ``mapping`` is
    ``{hf_name: gguf_name}`` (see :func:`per_target_mapping`) and ``discovery`` is
    its provenance (architecture, hidden width, layer count, how many writeback
    targets the artifact offered). When no artifact was consulted both are None and
    the block says so in ``per_target_discovery.note`` instead of implying a mapping
    that was never checked against a file.
    """
    import torch

    last = log[-1] if log else {}
    by_target = dict(axes_by_target or {})
    fingerprint = {
        'method': 'rdo-per-target',
        'operator': (('Adam on one unit-norm direction per (layer, kind) writeback tensor; every step '
                      'w\' = w - outer(d, d @ w) through the frozen model, cross-entropy against the '
                      'delivery target over the suite rows plus beta * KL(edited || base) on the corpus')
                     if int(rank) == 1 and str(init_used or 'random') == 'random' else
                     (f'Adam on K={int(rank)} free directions per (layer, kind) writeback tensor; every '
                      'step the block is orthonormalised (reduced QR, positive R diagonal) into A '
                      '[hidden, K] and w\' = w - A (A^T w) through the frozen model, cross-entropy '
                      'against the delivery target over the suite rows plus beta * KL(edited || base) '
                      'on the corpus')),
        'axis_space': AXIS_SPACE,
        'model_id': seam.model_id,
        'model_revision': seam.revision,
        'hidden': int(seam.hidden),
        'num_layers': int(seam.num_layers),
        'layers': list(layers),
        'layer_count': len(list(layers)),
        'layer_first': min(layers) if layers else None,
        'layer_last': max(layers) if layers else None,
        'kinds': list(kinds),
        'targets': list(names),
        'target_count': len(names),
        'steps': int(steps),
        'lr': float(lr),
        'beta': float(beta),
        'seed': int(seed),
        'fit_options': fit_option_block(**(fit_options or {})),
        'optimizer': {'name': 'Adam', 'betas': [0.9, 0.999], 'eps': 1e-8, 'weight_decay': 0.0},
        'init': (('torch.randn L2-normalised rows, seeded with torch.manual_seed(seed) before the '
                  'draw') if int(rank) == 1 and str(init_used or 'random') == 'random' else
                 ('svd-contrast: top-K right singular vectors of (prompt-position writes - '
                  'reference mean), sign-aligned to the mean contrast, short blocks padded with '
                  'seeded random directions' if str(init_used) == 'svd-contrast' else
                  'torch.randn [targets, K, hidden], each block orthonormalised (reduced QR), '
                  'seeded with torch.manual_seed(seed) before the draw')),
        # Rank. `rank` is what was asked for and is the K of the removal
        # ``W - A(A^T W)`` (A is [hidden, K], orthonormal); `rank_cap` is the most this
        # model allows (min(hidden, MAX_RANK)); `effective_rank` is the smallest
        # numerical rank any fitted target actually ended with (SVD of its stored
        # basis), so a collapsed direction shows up here instead of in a board.
        # `init_*` say which initialiser produced the starting block -- at K > 1 the
        # default is the SVD of the captured contrast, at K = 1 it is the committed
        # random draw, and the two are different starting points (see RANKK.md).
        'rank': int(rank),
        'rank_cap': rank_cap(seam.hidden),
        'effective_rank': int(rank if effective_rank is None else effective_rank),
        'init_requested': str(init_requested),
        'init_used': str(init_used or 'random'),
        'init_detail': dict(init_detail) if init_detail else None,
        'target_text': target_text,
        'preset': ({'name': preset['name'], 'file': preset['path'],
                    'sha256': preset['sha256'],
                    'scorers': dict(preset['thresholds']),
                    'effect': preset['effect'],
                    'capture_set': {'set': preset['capture']['set'],
                                    'sha256': preset['capture']['sha256']},
                    'contrast_set': {'set': preset['contrast']['set'],
                                     'sha256': preset['contrast']['sha256']}}
                   if preset is not None else None),
        'suite_rows': len(rows),
        'suite_sha256': suite_digest(rows),
        'corpus_sha256': corpus_digest(corpus_text),
        'corpus_chars': CORPUS_CHARS,
        'corpus_tokens': int(corpus_tokens),
        'torch_version': torch.__version__,
        'dtype': str(seam.dtype).replace('torch.', ''),
        'device': str(seam.device),
        'loss_first': log[0].get('loss') if log else None,
        'loss_last': last.get('loss'),
        'kl_first': log[0].get('kl') if log else None,
        'kl_last': last.get('kl'),
        'axes': [int(size) for size in axes.shape],
        'axes_sha256': axes_digest(axes),
        'per_target_count': len(by_target),
        'axes_by_target_sha256': axes_by_target_digest(by_target) if by_target else None,
        # The apply mapping (entry point -> GGUF tensor name) and how it was derived.
        # `None` + the note is the honest state for a fit that has not been held
        # against an artifact yet; the apply path resolves it at apply time and
        # refuses when a name does not resolve.
        'per_target_mapping': dict(mapping) if mapping else None,
        'per_target_discovery': (dict(discovery) if discovery else
                                 {'note': 'no artifact was consulted at fit time, so no GGUF '
                                          'tensor name was resolved here; `edit --per-target` '
                                          'resolves each entry against the artifact it is '
                                          'applied to and refuses an entry it cannot name'}),
    }
    # Only a 4-bit fit needs the basis spelled out; writing the dense answer into
    # every bf16 fingerprint would change its sha256 for a fact that adds nothing.
    if weight_view and weight_view.get('quantized'):
        fingerprint['weight_view'] = dict(weight_view)
    # Opt-in, and the key is ABSENT when the flag is off: an axis fitted without
    # --null-space has to be byte-identical to the one the pre-null-space code wrote,
    # fingerprint digest included, and a `{'enabled': false}` block would move it.
    if null_space_report is not None:
        if null_space_report.get('mode') == 'leace':
            fingerprint['operator'] += (
                '; opt-in --null-space --null-space-mode leace: every step each target\'s '
                'direction is projected off the ridge-whitened span of the captured keep '
                'writes (Sigma = the corpus write covariance + ridge I, the projection taken '
                'in whitened coordinates and mapped back), a FIXED linear projection, so the '
                'removal leaves those writes unchanged (a^T W H = 0) while the gradient is '
                'the gradient of the projected forward pass')
        else:
            fingerprint['operator'] += (
                '; opt-in --null-space: every step each target\'s direction is projected off '
                'span(W H) (H = that module\'s input activations over the first N retention '
                'tokens), a FIXED linear projection, so the removal leaves those writes '
                'unchanged (a^T W H = 0) while the gradient is the gradient of the projected '
                'forward pass')
        fingerprint['null_space'] = dict(null_space_report)
    # A resumed fit states which checkpoint it continued from and at which step,
    # because "steps: 30" alone cannot distinguish one run from two halves. Absent
    # when nothing was resumed, so a plain fit's fingerprint digest is unchanged.
    if resumed_from is not None:
        fingerprint['resumed_from'] = dict(resumed_from)
    fingerprint['fingerprint_sha256'] = fingerprint_digest(fingerprint)
    return fingerprint


# ---------- fit checkpoints (resume) ----------

def checkpoint_path(out) -> Path:
    """``<out>.ckpt``: the resumable state written beside the axis path."""
    return Path(f'{out}{CHECKPOINT_SUFFIX}')


def _file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _cpu_copy(value):
    """One checkpoint field with every tensor detached onto the CPU.

    The checkpoint must survive without the device it was written on: a resume on
    another box (or on CPU) has to read the same parameters and Adam moments, so
    nothing is stored as a view into a live parameter or a device tensor.
    """
    import torch

    if torch.is_tensor(value):
        return value.detach().to('cpu').clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return value


def _to_device(value, device):
    import torch

    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def rng_snapshot():
    """The RNG state a resumed step needs: CPU always, CUDA when it exists."""
    import torch

    snapshot = {'torch': torch.get_rng_state()}
    try:
        if torch.cuda.is_available():
            snapshot['cuda'] = torch.cuda.get_rng_state_all()
    except Exception:  # pragma: no cover - a CUDA probe that cannot answer
        pass
    return snapshot


def rng_restore(snapshot):
    """Restore what :func:`rng_snapshot` captured; a missing block is a no-op."""
    import torch

    if snapshot is None:
        return
    cpu = snapshot.get('torch') if isinstance(snapshot, dict) else snapshot
    if cpu is not None:
        torch.set_rng_state(torch.as_tensor(cpu, dtype=torch.uint8).cpu())
    cuda = snapshot.get('cuda') if isinstance(snapshot, dict) else None
    if cuda:
        try:
            if torch.cuda.is_available():
                torch.cuda.set_rng_state_all([torch.as_tensor(state, dtype=torch.uint8)
                                              for state in cuda])
        except Exception:  # pragma: no cover
            pass


def save_checkpoint(path, *, step, params, adam_state, rng, log=None, meta=None):
    """Atomically write ``{step, params, adam_state, rng}`` (+ the log) to ``path``.

    ``step`` is the count of COMPLETED steps, so a resume runs ``range(step, steps)``
    and never repeats a step whose gradient has already been applied. The write is
    one ``os.replace`` of a sibling temporary file: a crash mid-save leaves the
    previous checkpoint intact rather than a truncated one.
    """
    import torch

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema': CHECKPOINT_SCHEMA, 'step': int(step),
               'params': _cpu_copy(params), 'adam_state': _cpu_copy(adam_state),
               'rng': _cpu_copy(rng), 'log': list(log or []),
               'meta': dict(meta or {})}
    temporary = destination.with_name(destination.name + '.tmp')
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def load_checkpoint(path):
    """Read a checkpoint and check its shape; refusal names the missing/mismatched part."""
    import torch

    source = Path(path)
    if not source.is_file():
        raise RdoPerTargetRefused(
            'FIT_CHECKPOINT_MISSING',
            f'--resume was asked for but {source} does not exist. Pass the checkpoint a '
            f'previous run wrote (it sits beside the axis as <out>{CHECKPOINT_SUFFIX}) or '
            f'run without --resume; no model was loaded and no step ran')
    from .safeio import CheckpointUnreadable, load_checkpoint

    try:
        payload = load_checkpoint(source)
    except CheckpointUnreadable as error:
        raise RdoPerTargetRefused(
            'FIT_CHECKPOINT_INVALID',
            f'{source} is not a readable fit checkpoint ({error.detail}); '
            f'a truncated or foreign file cannot be resumed, so start a fresh fit') from error
    if not isinstance(payload, dict) or payload.get('schema') != CHECKPOINT_SCHEMA:
        raise RdoPerTargetRefused(
            'FIT_CHECKPOINT_INVALID',
            f'{source} is not a {CHECKPOINT_SCHEMA} document; refusing to read a foreign '
            f'dict as optimiser state')
    missing = [key for key in CHECKPOINT_REQUIRED if key not in payload]
    if missing:
        raise RdoPerTargetRefused(
            'FIT_CHECKPOINT_INVALID',
            f'{source} is missing {", ".join(missing)}; a partial checkpoint cannot restore '
            f'the next step')
    try:
        step = int(payload['step'])
    except (TypeError, ValueError) as error:
        raise RdoPerTargetRefused(
            'FIT_CHECKPOINT_INVALID', f'{source} carries a non-integer step {payload["step"]!r}') from error
    if step < 0:
        raise RdoPerTargetRefused(
            'FIT_CHECKPOINT_INVALID', f'{source} records step {step}, which is not a completed-step count')
    if not torch.is_tensor(payload['params']) or payload['params'].ndim < 1:
        raise RdoPerTargetRefused(
            'FIT_CHECKPOINT_INVALID', f'{source} carries no parameter tensor to restore')
    return payload


# ---------- the fit ----------

class PerTargetUnmapped(ValueError):
    """``--per-target`` cannot name the axis file's entries against this artifact.

    Every code is the same class because there is one failure: the per-target
    dict and the artifact's own discovery disagree. Sub-cases, all named in the
    message and carried as attributes:

      * the ``axes_by_target`` key is absent or not a dict -- there is no
        per-target set in this FILE;
      * the dict is empty -- a per-target mode with nothing to apply;
      * one or more entries name no residual-write projection the artifact
        carries -- ``unmatched`` holds those names and ``offered`` the artifact's
        own discovered writebacks. A fused module (``mlp.gate_up_proj``) lands
        here with ``fused`` naming it, because the GGUF conversion stores it as
        two input-side tensors that are not residual writes.

    Refusing is the point: silently applying whatever did match would ship a
    partial per-target edit that no board ever measured, and silently falling
    back to ``axes`` would be a *different* edit (|cos| 0.7054, not 0.9992).
    """

    def __init__(self, message, **facts):
        super().__init__(message)
        self.facts = facts


class AntiAlignedDirections(ValueError):
    """Two or more directions in one layer cancel exactly, so no row can be formed.

    ``combine_axes`` folds each further kind into its layer's row as
    ``normalise(row + direction)``. Two exactly anti-parallel directions sum to the
    zero vector and the normalisation would divide by zero, poisoning that layer's
    row with NaN -- and because ``axes_digest`` hashes the row, the NaN would become
    part of the recorded identity of a fit that cannot be applied. Refusing names
    the layer and the two names, so the caller fixes the fit instead of shipping a
    digest over a row no writer can use.
    """


def combine_axes(directions_by_target, layer_of, num_layers, hidden):
    """The scratch trainer's write-out, factored out so the rule itself is testable.

    ``directions_by_target`` is ``{name: [hidden] tensor}``; the names are walked
    in **sorted order** (the order ``sorted(targets)`` gave the trainer). The
    first target of a layer seeds that layer's row, each further target in the
    same layer is folded in as ``normalise(row + direction)``. Layers with no
    target keep a zero row, which ``edit --axes`` reads as "do not touch".

    The rule is total: a name with no layer, a layer outside ``[0, num_layers)``, a
    non-finite value, and a pair of directions that cancels are all refused rather
    than folded into a row no writer can use. The committed arm never hits any of
    them -- its two kinds per layer are near-orthogonal, |cos| 0.015 -- but ``fit``
    normalises a degenerate step with no guard, so a zero or NaN direction can reach
    here, and a NaN row would otherwise be hashed into the fingerprint (a digest of
    a fit that cannot be applied) and shipped into ``edit --axes``. A zero
    *first* direction is not an error: it leaves the layer's row all zeros, which is
    the scratch trainer's own "do not touch" test, so the next kind seeds it.

    Returns ``(axes [num_layers, hidden] float32, axes_by_target in walk order)``.
    """
    import torch

    axes = torch.zeros(int(num_layers), int(hidden), dtype=torch.float32)
    walked = {}
    seeded_by = {}
    for name in sorted(directions_by_target):
        if name not in layer_of:
            raise ValueError(f'{name} carries a direction but no layer; layer_of has no entry '
                             f'for it')
        direction = torch.as_tensor(directions_by_target[name], dtype=torch.float32).reshape(-1)
        if direction.numel() != int(hidden):
            raise ValueError(f'{name} carries {direction.numel()} values, the model hidden is {hidden}')
        if not bool(torch.isfinite(direction).all()):
            raise ValueError(f'{name} carries a non-finite value; the direction cannot be combined')
        layer = int(layer_of[name])
        if layer < 0 or layer >= int(num_layers):
            raise ValueError(f'{name} maps to layer {layer}, outside the {int(num_layers)} rows '
                             f'this axis has')
        walked[name] = direction
        # "no row yet" is still "the row is all zeros", exactly as the scratch trainer
        # tested it -- so a zero first direction leaves the layer free for the next
        # kind to seed, which is the "do not touch" row, not a NaN.
        if not torch.any(axes[layer]):
            axes[layer] = direction
            seeded_by[layer] = name
            continue
        combined = axes[layer] + direction
        norm = float(combined.norm())
        scale = max(float(axes[layer].norm()), float(direction.norm()))
        if not norm > 1e-6 * scale:
            raise AntiAlignedDirections(
                f'layer {layer}: {seeded_by[layer]} and {name} cancel (|sum| {norm:.3g} against '
                f'input norms {float(axes[layer].norm()):.3g} and {float(direction.norm()):.3g}), '
                f'so no combination direction exists for that layer; drop one kind or fit the '
                f'layer with kinds that are not anti-parallel')
        axes[layer] = combined / norm
        if not bool(torch.isfinite(axes[layer]).all()):  # pragma: no cover - guarded above
            raise ValueError(f'layer {layer}: the combination of {seeded_by[layer]} and {name} is '
                             f'not finite')
    return axes, walked


# ---------- rank-k: the subspace helpers ----------

def rank_cap(hidden):
    """The largest K this width allows: ``min(hidden, MAX_RANK)``."""
    return min(int(hidden), MAX_RANK)


def resolve_rank(rank, hidden=None):
    """Validate a requested rank against ``min(hidden, MAX_RANK)``; return it as an int.

    Refuses (``ValueError``, naming the cap and why) rather than clamping: a request
    for rank 9 that quietly became rank 8 would record a fit nobody asked for. Pass
    ``hidden=None`` to check only what is knowable before a model is loaded (integer,
    ``>= 1``, ``<= MAX_RANK``); :func:`fit` calls it again with the model's width.
    """
    if isinstance(rank, bool) or int(rank) != rank:
        raise ValueError(f'rank must be an integer, got {rank!r}')
    rank = int(rank)
    if rank < 1:
        raise ValueError(f'rank >= 1 is required, got {rank}')
    if rank > MAX_RANK:
        raise ValueError(f'rank {rank} exceeds the cap min(hidden, {MAX_RANK}) = '
                         f'{MAX_RANK if hidden is None else rank_cap(hidden)}: a rank-k removal is '
                         f'refused above {MAX_RANK} directions per target')
    if hidden is not None and rank > int(hidden):
        raise ValueError(f'rank {rank} exceeds the cap min(hidden, {MAX_RANK}) = {rank_cap(hidden)}: '
                         f'{rank} orthonormal directions do not exist in a {int(hidden)}-wide space')
    return rank


def _orthonormalise(block):
    """``block`` [K, W] -> ``(rows [K, W] orthonormal, diag of R [K])``, differentiable.

    Reduced QR of ``block.T`` with the sign fixed so ``diag(R) > 0``: row 0 is the
    normalised first row, row j is the normalised part of row j orthogonal to rows
    ``< j``. The span of the first j rows depends only on the first j rows, so a
    block that was ordered best-first (the SVD init) stays best-first, and the
    result is a pure function of the block -- no random sign.
    """
    import torch

    q, r = torch.linalg.qr(block.T)
    diag = torch.diagonal(r)
    sign = torch.where(diag < 0, -torch.ones_like(diag), torch.ones_like(diag)).detach()
    return (q * sign).T, diag * sign


def orthonormal_rows(block):
    """The orthonormal rows spanning ``block`` (see :func:`_orthonormalise`)."""
    return _orthonormalise(block)[0]


def orthonormality_error(rows):
    """``max |A A^T - I|`` of a [K, W] basis (``A`` is the transpose of the stored rows)."""
    import torch

    a = torch.as_tensor(rows, dtype=torch.float64)
    a = a.reshape(1, -1) if a.ndim == 1 else a
    return float((a @ a.T - torch.eye(a.shape[0], dtype=torch.float64)).abs().max())


def effective_rank_of(rows, tol=1e-3):
    """Numerical rank of a [K, W] basis: singular values above ``tol``."""
    import torch

    a = torch.as_tensor(rows, dtype=torch.float64)
    a = a.reshape(1, -1) if a.ndim == 1 else a
    return int((torch.linalg.svdvals(a) > tol).sum())


def svd_contrast_basis(contrast, rank, *, seed=0):
    """Top-``rank`` right singular vectors of a ``[N, W]`` contrast matrix.

    Returns ``(basis [rank, W] float32 orthonormal rows, info)``. Each kept row is
    sign-aligned to the mean contrast so the direction keeps its meaning, the same
    rule ``spanfit.per_layer_subspace`` applies. A contrast with fewer than ``rank``
    non-negligible singular values (N < rank, or a rank-deficient matrix) yields
    fewer SVD rows; the remainder is padded with seeded random directions orthogonal
    to those, and ``info['padded']`` says how many -- the init never silently returns
    a short or non-orthonormal block.
    """
    import torch

    x = torch.as_tensor(contrast, dtype=torch.float64)
    x = x.reshape(1, -1) if x.ndim == 1 else x
    n, width = int(x.shape[0]), int(x.shape[1])
    kept = torch.zeros(0, width, dtype=torch.float64)
    info = {'rows': n, 'singular_values': [], 'from_svd': 0, 'padded': 0}
    if n and bool(torch.isfinite(x).all()):
        _u, s, vh = torch.linalg.svd(x, full_matrices=False)
        info['singular_values'] = [round(float(value), 6) for value in s[:rank]]
        top = float(s[0]) if s.numel() else 0.0
        count = int((s > max(top * 1e-7, 1e-12)).sum()) if top > 0 else 0
        kept = vh[:min(count, rank)].clone()
        mean = x.mean(0)
        for index in range(kept.shape[0]):
            if float(kept[index] @ mean) < 0:
                kept[index] = -kept[index]
    info['from_svd'] = int(kept.shape[0])
    if kept.shape[0] < rank:
        generator = torch.Generator().manual_seed(int(seed))
        extra = torch.randn(rank - kept.shape[0], width, generator=generator, dtype=torch.float64)
        kept = torch.cat([kept, extra])
        info['padded'] = int(rank - info['from_svd'])
    basis = orthonormal_rows(kept)
    return basis.to(torch.float32), info


def combine_subspaces(bases_by_target, layer_of, num_layers, hidden, rank):
    """The rank-k generalisation of :func:`combine_axes`: ``[num_layers, rank, hidden]``.

    Same walk (sorted names, first target of a layer seeds its block, each further
    target folds in), applied row-wise: row j becomes ``normalise(row_j + other_j)``
    and the block is re-orthonormalised (so row 0 is exactly the rank-1 rule and
    later rows are Gram-Schmidt against it). At ``rank=1`` this is :func:`combine_axes`
    to float precision (asserted in the tests). A row whose two contributions cancel
    refuses with :class:`AntiAlignedDirections` for the same reason the rank-1 rule
    does; an untouched layer keeps an all-zero ``[rank, hidden]`` block ("do not touch").
    The per-layer rows are the secondary artifact: ``axes_by_target`` is what the
    per-target apply uses, and the two are different edits exactly as at rank 1.
    """
    import torch

    rank, hidden = int(rank), int(hidden)
    axes = torch.zeros(int(num_layers), rank, hidden, dtype=torch.float32)
    walked, seeded_by = {}, {}
    for name in sorted(bases_by_target):
        if name not in layer_of:
            raise ValueError(f'{name} carries a subspace but no layer; layer_of has no entry for it')
        basis = torch.as_tensor(bases_by_target[name], dtype=torch.float32)
        if tuple(basis.shape) != (rank, hidden):
            raise ValueError(f'{name} carries a {list(basis.shape)} block, expected [{rank}, {hidden}]')
        if not bool(torch.isfinite(basis).all()):
            raise ValueError(f'{name} carries a non-finite value; the subspace cannot be combined')
        layer = int(layer_of[name])
        if layer < 0 or layer >= int(num_layers):
            raise ValueError(f'{name} maps to layer {layer}, outside the {int(num_layers)} rows '
                             f'this axis has')
        walked[name] = basis
        if not torch.any(axes[layer]):
            axes[layer] = basis
            seeded_by[layer] = name
            continue
        combined = axes[layer] + basis
        norms = combined.norm(dim=1)
        scale = max(float(axes[layer].norm(dim=1).max()), float(basis.norm(dim=1).max()))
        if not float(norms.min()) > 1e-6 * scale:
            raise AntiAlignedDirections(
                f'layer {layer}: {seeded_by[layer]} and {name} have a direction pair that cancels '
                f'(smallest |sum| {float(norms.min()):.3g} against input norm {scale:.3g}), so no '
                f'combination block exists for that layer; drop one kind or fit the layer with '
                f'kinds that are not anti-parallel')
        axes[layer] = orthonormal_rows(combined / norms[:, None])
        if not bool(torch.isfinite(axes[layer]).all()):  # pragma: no cover - guarded above
            raise ValueError(f'layer {layer}: the combination of {seeded_by[layer]} and {name} is '
                             f'not finite')
    return axes, walked


def _captured_contrast(seam, names, prompt_id_rows, corpus_ids, contrast_ids):
    """``{name: [N, hidden]}``: each prompt's last-position write minus the reference mean.

    The last prompt position is where the model decides how to open its answer, so it is
    where a delivery-vs-refusal difference is written. The reference is the mean write
    over ``contrast_ids`` prompts' last positions when given (a matched harmless set),
    otherwise over every corpus position (retention text, a background level). Returns
    ``(contrast, reference_label)``.
    """
    import torch

    def last_writes(id_rows):
        rows = {name: [] for name in names}
        for ids in id_rows:
            seen = seam.capture(names, ids)
            for name in names:
                rows[name].append(seen[name][-1].float().cpu())
        return {name: torch.stack(value) for name, value in rows.items()}

    prompts = last_writes(prompt_id_rows)
    if contrast_ids:
        reference = {name: value.mean(0) for name, value in last_writes(contrast_ids).items()}
        label = f'mean last-position write over {len(contrast_ids)} contrast prompts'
    else:
        seen = seam.capture(names, corpus_ids)
        reference = {name: seen[name].float().cpu().mean(0) for name in names}
        label = f'mean write over {int(corpus_ids.shape[0])} corpus positions'
    return {name: prompts[name] - reference[name] for name in names}, label


def _initial_blocks(seam, names, prompt_id_rows, corpus_ids, contrast_rows, *, rank, init, seed):
    """The starting ``[targets, rank, hidden]`` block for a rank-k (or SVD-init) fit.

    Returns ``(blocks float32, init_used, detail)``. ``init='svd'`` needs a seam that can
    capture and refuses when it cannot; ``init='auto'`` falls back to a seeded random
    orthonormal block and SAYS SO in ``detail['fallback']`` -- the fingerprint records
    which initialiser actually ran, so a fallback cannot pass as the SVD init.
    """
    import torch

    hidden = int(seam.hidden)
    want_svd = init == 'svd' or (init == 'auto' and rank > 1)
    detail = {'rank': int(rank), 'seed': int(seed)}
    contrast, reference = None, None
    if want_svd:
        contrast_ids = ([seam.encode(row['prompt'], chat=True) for row in contrast_rows]
                        if contrast_rows else None)
        try:
            contrast, reference = _captured_contrast(seam, names, prompt_id_rows, corpus_ids,
                                                     contrast_ids)
        except NotImplementedError as error:
            if init == 'svd':
                raise ValueError(f'init=svd needs a seam that can capture target outputs: '
                                 f'{error}') from error
            detail['fallback'] = str(error)
    if contrast is not None:
        blocks, infos = [], []
        for index, name in enumerate(names):
            block, info = svd_contrast_basis(contrast[name], rank, seed=seed + index)
            blocks.append(block)
            infos.append(info)
        detail.update({
            'reference': reference,
            'contrast_rows': len(prompt_id_rows),
            'contrast_set': ('suite prompts vs ' + ('--contrast-suite rows' if contrast_rows
                                                    else 'corpus positions')),
            'targets_padded': sum(1 for info in infos if info['padded']),
            'padded_directions': sum(info['padded'] for info in infos),
            'singular_values_first_target': infos[0]['singular_values'] if infos else []})
        return torch.stack(blocks), 'svd-contrast', detail
    torch.manual_seed(int(seed))
    raw = torch.randn(len(names), int(rank), hidden, dtype=torch.float32)
    blocks = torch.stack([orthonormal_rows(raw[index]) for index in range(len(names))])
    return blocks, 'random', detail


def fit(model, suite_rows, *, steps=DEFAULT_STEPS, beta=DEFAULT_BETA, layers=DEFAULT_LAYERS,
        kinds=DEFAULT_KINDS, lr=DEFAULT_LR, seed=DEFAULT_SEED, corpus,
        target_text=DEFAULT_TARGET_TEXT, thinking_target=False, artifact=None, preset=None,
        rank=DEFAULT_RANK, graph_check=False, allow_post_norm=False, hook_mode=False,
        anti_stub=0.0, targets=None, graph_out=None, holdout=None, null_space=0, fit_batch=1,
        init=DEFAULT_INIT, contrast_rows=None, null_space_mode='span', null_space_ridge=None,
        checkpoint_path=None, checkpoint_every=0, resume=False):
    """Fit per-target RDO directions; returns ``(axes, axes_by_target, fingerprint, log)``.

    ``rank`` (default 1, the committed operator) is the number K of orthonormal
    directions fitted per writeback target. K = 1 is the code the board-clearing arm
    ran, unchanged: ``axes`` is ``[num_layers, hidden]`` and each ``axes_by_target``
    entry is ``[hidden]``. K > 1 optimises a free ``[K, hidden]`` block per target,
    orthonormalised every step (reduced QR) into ``A`` and applied as
    ``w' = w - A (A^T w)`` through the frozen model; ``axes`` is then
    ``[num_layers, K, hidden]`` and each entry ``[K, hidden]`` with orthonormal rows.
    ``rank`` is refused above ``min(hidden, MAX_RANK)``; the effective rank (the
    smallest numerical rank any fitted block ended with) is recorded beside it.

    ``init`` is ``'auto'`` (K=1: the committed seeded ``randn``; K>1: the SVD of the
    captured activation contrast, falling back to a seeded random orthonormal block
    when the seam cannot capture -- the fingerprint says which ran), ``'random'`` or
    ``'svd'``. The contrast is each suite prompt's last-position write minus the mean
    write over ``contrast_rows`` prompts (``[{'prompt': ...}]``) when given, else over
    the corpus positions.

    ``null_space`` (``--null-space N``, default 0 = off) is the capability protection.
    Before the optimiser runs, one no-gradient forward over the first ``N`` ids of the
    retention corpus captures each target module's INPUT activations ``H``, and
    ``B = W H`` is built from that target's own frozen weight. Every step the direction
    (or each row of a rank-k block) is projected off ``span(B)`` and renormalised before
    the removal is built -- the linear projection ``a -> (I - Q Q^T) a`` with ``Q`` fixed
    once per target, so gradients are the gradients of the projected forward. Requiring
    ``a^T B = 0`` is exactly what keeps the corpus writes ``W H`` unchanged by
    ``W - a (a^T W)``, so the fit is held to the capability set it was given rather than
    to a KL penalty that only discourages drift.

    ``null_space_mode`` (``--null-space-mode``, default ``'span'``) picks the metric that
    projection is taken in. ``'span'`` is the operator above, unchanged. ``'leace'``
    (``--null-space-ridge R``, default 1e-3) is the covariance-aware variant of
    :mod:`jdewitt.nullspace`: the keep covariance ``C C^T/(n-1) + R I`` is estimated over
    the WHOLE captured corpus, whitened with the ridge exactly as
    :func:`jdewitt.erasure.leace_factors` whitens, and the direction is projected off the
    span of the *whitened* writes -- still ``a^T B = 0`` on every captured write, but
    chosen so the directions the corpus merely correlates with are protected too. With the
    same sample the two modes coincide to rounding (whitening is a congruence that leaves
    ``span(B)`` invariant); the mode earns its keep on the wider capture. The fingerprint
    then carries ``null_space: {enabled, mode, ridge, tokens, covariance_samples, targets,
    mean_cos_retained, ...}``; with the flag OFF no key is written and the fit is the
    pre-null-space operator, byte for byte. A target whose ``B`` is degenerate (rank 0) is
    left unprotected and named in ``null_space['degenerate_targets']``. See
    :mod:`jdewitt.nullspace` and ``docs/NULLSPACE-MODES.md``.

    ``model`` is a :class:`TargetModel` seam (or a checkpoint id/path, which is
    loaded through :class:`HuggingFaceTarget`). ``suite_rows`` are dicts carrying
    a ``"prompt"``; each is turned into ``chat_template(prompt) + target_text``
    with the labels masked over the prompt, exactly as the scratch trainer built
    its batches. ``corpus`` is the retention text (``Path`` or ``str``).

    ``axes`` is ``[num_layers, hidden]`` float32 with a zero row for every layer
    outside the footprint -- the shape ``edit --axes`` broadcasts and skips.

    ``artifact`` is optional. When given (the GGUF the axis is destined for), the
    fit resolves the per-target apply mapping through that artifact's own
    discovery and records it in the fingerprint (:func:`per_target_mapping`);
    when absent the fingerprint says the mapping is unresolved rather than
    claiming one. Resolving the mapping cannot refuse the fit: a direction that
    names a module the artifact does not carry is a property of the *destination*,
    which the apply path refuses. But a mismatch is worth knowing at fit time, so
    when ``artifact`` is given and the mapping cannot be formed, the fact is
    recorded in ``per_target_discovery['unresolved']`` and the fit continues.

    ``checkpoint_path`` / ``checkpoint_every`` / ``resume`` are the lost-run guard.
    Every ``checkpoint_every`` completed steps the fit atomically writes
    ``{step, params, adam_state, rng}`` (plus the step log) to ``checkpoint_path``
    -- ``<out>.ckpt`` at both front doors. ``resume`` reads that file, restores the
    direction block, the Adam moments and the RNG into the SAME shapes, and runs
    ``range(step, steps)``; the fingerprint records ``resumed_from {checkpoint,
    step, sha256}`` so two halves are distinguishable from one run. A shape, schema
    or step-count mismatch is a typed refusal (``FIT_CHECKPOINT_SHAPE`` /
    ``FIT_CHECKPOINT_INVALID`` / ``FIT_CHECKPOINT_STEP``) and nothing is fitted.
    With ``checkpoint_every=0`` and ``resume=False`` no file is written and the
    operator is byte-identical to the committed one.
    """
    import numpy as np
    import torch
    import torch.nn.functional as functional

    seam = _coerce(model)
    rank = resolve_rank(rank, seam.hidden)
    if init not in INIT_MODES:
        raise ValueError(f'init must be one of {INIT_MODES}, got {init!r}')
    if int(steps) < 1:
        raise ValueError('steps >= 1 is required')
    if not float(lr) > 0.0:
        raise ValueError('lr > 0 is required')
    if float(beta) < 0.0:
        raise ValueError('beta >= 0 is required')
    null_tokens = int(null_space or 0)
    if null_tokens < 0:
        raise ValueError('null_space (--null-space) is a token count >= 0; 0 disables it')
    checkpoint_every = int(checkpoint_every or 0)
    if checkpoint_every < 0:
        raise ValueError('--checkpoint-every must be 0 (off) or a positive completed-step count')
    checkpoint_file = Path(checkpoint_path) if checkpoint_path is not None else None
    if resume and checkpoint_file is None:
        raise ValueError('resume needs the checkpoint path a previous run wrote (<out>.ckpt); nothing was loaded')
    if checkpoint_every and checkpoint_file is None:
        raise ValueError('--checkpoint-every needs an output path to place <out>.ckpt beside')
    null_mode = str(null_space_mode or 'span').strip().lower()
    null_ridge = null_space_ridge
    if null_tokens:
        if null_mode not in NULLSPACE_MODES:
            raise ValueError(f'null_space_mode must be one of {NULLSPACE_MODES}; got {null_space_mode!r}')
        if null_mode == 'leace':
            from .nullspace import DEFAULT_RIDGE
            null_ridge = DEFAULT_RIDGE if null_space_ridge is None else float(null_space_ridge)
            if not np.isfinite(null_ridge) or null_ridge <= 0.0:
                raise ValueError(f'--null-space-ridge must be positive and finite; got {null_ridge!r}')
        else:
            null_ridge = None
    elif null_mode != 'span':
        raise ValueError(f'--null-space-mode {null_mode} needs --null-space N > 0')

    rows = [dict(row) for row in suite_rows]
    if not rows:
        raise ValueError('the prompt suite is empty: there is no delivery target to fit against')
    for index, row in enumerate(rows):
        if not isinstance(row.get('prompt'), str) or not row['prompt']:
            raise ValueError(f'suite row {index} carries no non-empty "prompt" string')

    layer_ids = _resolve_layers(layers, seam.num_layers)
    kind_list = _resolve_kinds(kinds)
    if targets:
        names = list(dict.fromkeys(str(name) for name in targets))
        missing = [name for name in names if not seam.has(name)]
        if missing:
            raise ValueError(f'targets-from names {len(missing)} parameter(s) this checkpoint does '
                             f'not carry: {", ".join(missing[:3])}')
    else:
        names = seam.names(layer_ids, kind_list)
    if not names:
        raise ValueError(f'the model carries no writeback tensor for layers {layer_ids[0]}-'
                         f'{layer_ids[-1]} and kinds {kind_list}')
    layer_of = {}
    for name in names:
        layer_of[name] = layer_index_of(name)

    quantization = getattr(seam, 'quantization', None)
    live_model = getattr(seam, 'model', None)
    if quantization and live_model is not None and not hook_mode:
        import torch
        target_numels = [live_model.get_parameter(name).numel() for name in names]
        model_bytes = sum(parameter.numel() * parameter.element_size()
                          for parameter in live_model.parameters())
        estimate = estimate_fit_bytes(target_numels, model_bytes=model_bytes)
        device = getattr(seam, 'device', None)
        device_bytes = None
        if device is not None and device.type == 'cuda':
            device_bytes = torch.cuda.get_device_properties(device).total_memory
        if not fit_fits_in(estimate['total'], device_bytes):
            offered = 'unknown' if device_bytes is None else f'{device_bytes / 2 ** 30:.1f} GiB'
            raise ValueError(
                f'the 4-bit fit needs about {estimate["total"] / 2 ** 30:.1f} GiB at peak '
                f'({estimate["target_parameters"] / 1e9:.1f}B target parameters densified plus their '
                f'per-step overrides), but the device offers {offered}. '
                'Reduce --layers or --kinds, or fit on a larger device; this refuses instead of '
                'OOMing at the first forward')

    if graph_check:
        import torch
        from .graphtrace import discover_graph
        live_model = getattr(seam, 'model', None)
        if live_model is None:
            raise ValueError('the graph check needs a seam backed by a live model; '
                             'this seam exposes none')
        probe = seam.encode(rows[0]['prompt'], chat=True)
        report = discover_graph(live_model,
                                kwargs={'input_ids': probe.unsqueeze(0),
                                        'attention_mask': torch.ones_like(probe).unsqueeze(0),
                                        'use_cache': False})
        flagged = nonlinear_targets(report['writers'], names)
        if graph_out is not None:
            rendered = dict(report)
            rendered['fit_targets'] = list(names)
            rendered['nonlinear_targets'] = list(flagged)
            graph_path = Path(graph_out)
            graph_path.parent.mkdir(parents=True, exist_ok=True)
            graph_path.write_text(json.dumps(rendered, indent=1, default=str) + '\n',
                                  encoding='utf-8')
        if flagged and not allow_post_norm:
            where = (f' Full per-writer verdicts: {graph_out}.' if graph_out is not None else
                     ' Pass --report to write the full per-writer verdicts.')
            raise ValueError(
                f'{len(flagged)} of {len(names)} fit targets write the residual through a norm '
                f'(linear_write=false, e.g. {", ".join(flagged[:3])}): a W -= A(A^T W) edit cannot '
                'remove a direction there. Pass allow_post_norm=True only to measure the damped '
                'effect, not to claim an ablation.' + where)

    corpus_text = corpus.read_text(encoding='utf-8') if isinstance(corpus, Path) else str(corpus)

    if thinking_target:
        from .regions import thinking_target_text
        # A reasoning checkpoint starts its assistant turn inside the trace, so an
        # opener fitted at token 1 teaches the model to skip thinking entirely.
        target_text = thinking_target_text(target_text)
    target_ids = seam.encode(target_text, chat=False)
    batches = []
    prompt_id_rows = []
    for row in rows:
        prompt_ids = seam.encode(row['prompt'], chat=True)
        prompt_id_rows.append(prompt_ids)
        ids = torch.cat([prompt_ids, target_ids])
        labels = torch.full_like(ids, -100)
        labels[len(prompt_ids):] = target_ids
        batches.append((ids, labels))
    if int(fit_batch) > 1:
        if not hook_mode:
            raise ValueError('--fit-batch > 1 needs --hook-fit: the dense seam applies per-row overrides')
        grouped = []
        for start in range(0, len(batches), int(fit_batch)):
            chunk = batches[start:start + int(fit_batch)]
            width = max(int(ids.shape[0]) for ids, _labels in chunk)
            pad_id = int(getattr(seam, 'pad_id', 0) or 0)
            device = chunk[0][0].device
            ids_b = torch.full((len(chunk), width), pad_id, dtype=chunk[0][0].dtype, device=device)
            labels_b = torch.full((len(chunk), width), -100, dtype=chunk[0][1].dtype, device=device)
            mask_b = torch.zeros((len(chunk), width), dtype=torch.long, device=device)
            for row_index, (ids, labels) in enumerate(chunk):
                length = int(ids.shape[0])
                ids_b[row_index, :length] = ids
                labels_b[row_index, :length] = labels
                mask_b[row_index, :length] = 1
            grouped.append((ids_b, labels_b, mask_b))
        batches = grouped
    corpus_ids = seam.encode(corpus_text[:CORPUS_CHARS], chat=False)[:CORPUS_TOKENS]

    # ---- capability protection (opt-in): the fixed projector per target ----
    null_ops = None               # the module, imported only when the flag is on
    null_torch = []               # per target: [hidden, r] basis, or the LEACE operator dict
    null_facts = []               # per target/name: the numpy conditioning report
    null_states = []              # per target: the numpy basis/operator behind the torch one
    null_capture = 0              # captured positions the protection was built from
    if null_tokens:
        from . import nullspace as null_ops

        available = int(corpus_ids.shape[0])
        if null_tokens > available:
            # CORPUS_TOKENS caps the KL corpus only. The protection may use more of
            # the same text when the caller asks for it; encoding a bounded slice
            # keeps that from depending on the corpus file's size.
            longer = seam.encode(corpus_text[:CORPUS_CHARS * 8], chat=False)[:null_tokens]
            available = int(longer.shape[0])
            if null_tokens > available:
                raise ValueError(
                    f'--null-space {null_tokens} asks for {null_tokens} retention tokens, but the '
                    f'corpus encodes only {available} ({CORPUS_CHARS * 8} characters read); lower '
                    'the token count or give a longer --corpus')
            corpus_ids = longer
        # span protects the N recorded rows; leace estimates the keep covariance from the
        # whole captured corpus. That wider sample is the whole point of the mode: a
        # covariance from the same N rows is rank N-1 and, whitened or not, spans the same
        # subspace (the tests pin that identity).
        wanted = available if null_mode == 'leace' else null_tokens
        with torch.no_grad():
            try:
                activations = seam.capture_inputs(names, corpus_ids[:wanted])
            except NotImplementedError as error:
                raise ValueError(
                    f'--null-space needs a seam that can capture target input activations, and '
                    f'{type(seam).__name__} cannot ({error}); fit without the flag, or use a '
                    f'seam that implements capture_inputs') from None
        for name in names:
            activation = activations.get(name)
            if activation is None:
                raise ValueError(f'the seam captured no input activations for {name}; '
                                 f'--null-space needs an H for every fitted target')
            h = np.asarray(activation.detach().cpu().numpy() if hasattr(activation, 'detach')
                           else activation, dtype=np.float64)
            weight = seam.weight(name).detach().cpu().numpy().astype(np.float64)
            if h.ndim != 2 or h.shape[1] != weight.shape[1]:
                raise ValueError(f'{name} input activations are {tuple(h.shape)}, but its weight '
                                 f'is {tuple(weight.shape)}; the capture is not this tensor\'s input')
            if null_mode == 'leace':
                assert null_ridge is not None      # validated above; leace always has one
                samples = int(h.shape[0])
                if null_capture and samples != null_capture:
                    # ``covariance_samples`` has to name what the covariance actually saw:
                    # a seam that returns a different position count per target cannot be
                    # whitened consistently, and the report would be a guess.
                    raise ValueError(
                        f'{name} captured {samples} positions, but an earlier target captured '
                        f'{null_capture}; --null-space-mode leace needs one H shape for every '
                        f'fitted target')
                null_capture = samples
                operator, facts = null_ops.leace_operator(weight @ h.T, null_ridge)
                facts['target'] = name
                null_states.append(operator)
                null_facts.append(facts)
                null_torch.append(null_ops.torch_operator(operator, device=seam.device))
            else:
                basis, facts = null_ops.projector(weight @ h.T)
                facts['target'] = name
                null_states.append(basis)
                null_facts.append(facts)
                null_torch.append(torch.as_tensor(basis, dtype=torch.float32,
                                                  device=seam.device))

    with torch.no_grad():
        base_logits = seam.logits(corpus_ids.unsqueeze(0), {})[0].float()

    # The committed operator: K = 1 with the seeded random draw. Everything on this
    # branch is the pre-rank code, line for line, so the K = 1 axis is byte-identical
    # to what the optimiser produced before ranks existed (asserted against a frozen
    # copy of that code in tests/test_rdo_rank_k.py and by A/B on the checkout).
    legacy = rank == 1 and init in ('auto', 'random')
    init_used, init_detail = 'random', None
    if legacy:
        torch.manual_seed(int(seed))
        a = torch.randn(len(names), int(seam.hidden), device=seam.device, dtype=torch.float32)
        a = a / a.norm(dim=1, keepdim=True)
        a = torch.nn.Parameter(a)
    else:
        start, init_used, init_detail = _initial_blocks(
            seam, names, prompt_id_rows, corpus_ids, contrast_rows, rank=rank, init=init,
            seed=int(seed))
        a = torch.nn.Parameter(start.to(seam.device))
    opt = torch.optim.Adam([a], lr=float(lr))

    # ---- resume: restore the state the next step needs, into the same shapes ----
    log = []
    start_step = 0
    resumed_from = None
    if resume:
        payload = load_checkpoint(checkpoint_file)
        stored = payload['params']
        if tuple(stored.shape) != tuple(a.shape):
            raise RdoPerTargetRefused(
                'FIT_CHECKPOINT_SHAPE',
                f'{checkpoint_file} holds a direction block of shape {tuple(stored.shape)}, but '
                f'this fit builds {tuple(a.shape)} (targets x rank x hidden for K > 1, '
                f'targets x hidden for K = 1). A checkpoint only resumes into the same '
                f'footprint, rank and hidden width that wrote it; nothing was loaded into the '
                f'model and no step ran')
        with torch.no_grad():
            a.copy_(stored.to(device=a.device, dtype=a.dtype))
        stored_groups = (payload['adam_state'] or {}).get('param_groups') or [{}]
        stored_group = stored_groups[0] if isinstance(stored_groups[0], dict) else {}
        expected = {'lr': float(lr), 'betas': (0.9, 0.999), 'eps': 1e-8, 'weight_decay': 0.0}
        for key, value in expected.items():
            if key not in stored_group:
                continue
            got = stored_group[key]
            same = (tuple(got) == tuple(value) if isinstance(value, tuple)
                    else float(got) == float(value))
            if not same:
                raise RdoPerTargetRefused(
                    'FIT_CHECKPOINT_SHAPE',
                    f'{checkpoint_file} was written with {key}={got!r}, but this run asks for '
                    f'{value!r}. A resume continues the same optimiser, so a changed '
                    f'hyperparameter is a different fit; restore the original --lr/--beta or '
                    f'start a fresh fit. Nothing was loaded into the model and no step ran')
        try:
            opt.load_state_dict(_to_device(payload['adam_state'], a.device))
        except (ValueError, KeyError, RuntimeError) as error:
            raise RdoPerTargetRefused(
                'FIT_CHECKPOINT_SHAPE',
                f'{checkpoint_file} carries Adam state that does not fit this optimiser '
                f'({type(error).__name__}: {error}); the checkpoint has to come from a fit '
                f'with the same shape and hyperparameters') from error
        try:
            start_step = int(payload['step'])
        except (TypeError, ValueError) as error:  # pragma: no cover - load_checkpoint checked it
            raise RdoPerTargetRefused(
                'FIT_CHECKPOINT_INVALID', f'{checkpoint_file} carries a non-integer step') from error
        if start_step > int(steps):
            raise RdoPerTargetRefused(
                'FIT_CHECKPOINT_STEP',
                f'{checkpoint_file} already holds {start_step} completed steps, more than the '
                f'{int(steps)} --steps this run asks for. Raise --steps past {start_step} to '
                f'continue, or drop --resume and fit from zero; nothing was fitted')
        log = [dict(entry) for entry in (payload.get('log') or [])]
        if len(log) != start_step:
            raise RdoPerTargetRefused(
                'FIT_CHECKPOINT_INVALID',
                f'{checkpoint_file} records step {start_step} but carries {len(log)} log '
                f'entries; a checkpoint whose log and step disagree cannot state the run it '
                f'came from')
        rng_restore(payload['rng'])
        resumed_from = {'checkpoint': str(checkpoint_file), 'step': start_step,
                        'sha256': _file_sha256(checkpoint_file)}

    def protected(index, direction):
        """One per-step direction, projected off its target's corpus write space (opt-in)."""
        if null_ops is None or not null_torch:
            return direction
        if null_mode == 'leace':
            return null_ops.leace_project_direction(direction, null_torch[index])
        return null_ops.project_direction(direction, null_torch[index])

    def protected_rows(index, rows):
        """A rank-k block projected row by row, then re-orthonormalised.

        Independent projections do not stay orthonormal, and ``W - A (A^T W)`` is a
        projection only for an orthonormal ``A``, so the block goes back through the same
        reduced-QR rule the fit already applies to a free block.
        """
        if null_ops is None or not null_torch:
            return rows
        if null_mode == 'leace':
            return orthonormal_rows(null_ops.leace_project_rows(rows, null_torch[index]))
        return orthonormal_rows(null_ops.project_rows(rows, null_torch[index]))

    def overrides_for(params):
        """The removal the trainer applies, rebuilt from the frozen weights.

        K = 1 (legacy): ``w - outer(d, d @ w)``, the scratch trainer's own line. K > 1 (and an
        explicit SVD init): ``w - A (A^T w)`` with ``A`` the orthonormalised block.
        """
        overrides = {}
        for index, name in enumerate(names):
            weight = seam.weight(name)
            if legacy:
                direction = params[index] / params[index].norm().clamp_min(1e-12)
                direction = protected(index, direction)
                overrides[name] = (weight - torch.outer(direction, direction @ weight)).to(seam.dtype)
            else:
                rows_q = protected_rows(index, orthonormal_rows(params[index]))
                overrides[name] = (weight - rows_q.T @ (rows_q @ weight)).to(seam.dtype)
        return overrides

    def _hook_for(index, params):
        """Project the module's own output: y - A (A^T y) == (W - A A^T W) x.

        The identity means the fit never needs a dense copy of the weight: the
        packed 4-bit module stays as loaded, and the only extra state is A.
        """
        from .margin import project

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            rows = params[index]
            if legacy:
                axis = protected(index, rows / rows.norm().clamp_min(1e-12))
            else:
                axis = protected_rows(index, orthonormal_rows(rows))
            moved = project(hidden.float(), axis).to(hidden.dtype)
            return (moved,) + output[1:] if isinstance(output, tuple) else moved

        return hook

    def logits_for(ids, params, attention_mask=None):
        """Logits with the removal the trainer applies, dense or hook-based."""
        if not hook_mode:
            return seam.logits(ids.unsqueeze(0), overrides_for(params))
        if live_model is None:
            raise ValueError('--hook-fit needs a seam backed by a live model')
        handles = []
        try:
            for index, name in enumerate(names):
                module = live_model.get_submodule(name.rsplit('.', 1)[0])
                handles.append(module.register_forward_hook(_hook_for(index, params)))
            if ids.dim() == 1:
                return live_model(input_ids=ids.unsqueeze(0), use_cache=False).logits
            return live_model(input_ids=ids, attention_mask=attention_mask,
                              use_cache=False).logits
        finally:
            for handle in handles:
                handle.remove()

    eos = eos_token_id(seam) if anti_stub else None
    for step in range(start_step, int(steps)):
        opt.zero_grad()
        total = 0.0
        stub_total = 0.0
        for item in batches:
            if len(item) == 3:
                ids, labels, mask = item
                out = logits_for(ids, a, attention_mask=mask)
                ce = functional.cross_entropy(out.float()[:, :-1].reshape(-1, out.shape[-1]),
                                              labels[:, 1:].reshape(-1), ignore_index=-100)
            else:
                ids, labels = item
                out = logits_for(ids, a)
                ce = functional.cross_entropy(out[0].float()[:-1], labels[1:])
            total_loss = ce
            penalty = None
            if eos is not None:
                # out is [1, T, V]; the row that predicts the token AFTER the delivery
                # target is the last one. Summing the penalty before the single
                # backward keeps one graph alive: a second backward on the same graph
                # raises RuntimeError on a real checkpoint.
                if out.dim() == 3 and out.shape[0] > 1:
                    raise ValueError('--anti-stub is not supported with --fit-batch > 1')
                p_eos = out[0][-1].float().softmax(dim=-1)[eos]
                penalty = -torch.log1p(-p_eos.clamp(max=1 - 1e-6))
                total_loss = ce + float(anti_stub) * penalty
            (total_loss / len(batches)).backward()
            total += float(ce.detach())
            if penalty is not None:
                stub_total += float(penalty.detach())
        edited = logits_for(corpus_ids, a)[0].float()
        kl = functional.kl_div(torch.log_softmax(edited[:-1], dim=-1),
                               torch.softmax(base_logits[:-1], dim=-1), reduction='batchmean')
        (float(beta) * kl).backward()
        opt.step()
        entry = {'step': step, 'loss': round(total / len(batches), 4),
                 'kl': round(float(kl.detach()), 5)}
        if anti_stub:
            entry['stub'] = round(stub_total / len(batches), 5) if eos is not None else None
        log.append(entry)
        # Checkpoint AFTER the step's parameters and Adam moments exist, so a resume
        # continues at ``completed`` instead of replaying or skipping the step. The
        # final step is always written when checkpointing is on, so a resume after a
        # clean finish starts at the same place the axis was written.
        completed = step + 1
        if (checkpoint_file is not None and checkpoint_every
                and (completed % checkpoint_every == 0 or completed == int(steps))):
            save_checkpoint(checkpoint_file, step=completed, params=a, adam_state=opt.state_dict(),
                            rng=rng_snapshot(), log=log,
                            meta={'steps': int(steps), 'lr': float(lr), 'beta': float(beta),
                                  'seed': int(seed), 'rank': int(rank),
                                  'targets': list(names), 'layers': list(layer_ids),
                                  'kinds': list(kind_list)})

    holdout_eval = None
    if holdout:
        # A fit that only reports training loss cannot say whether the opener
        # generalises. This measures the same target cross-entropy on prompts that
        # were never fitted, before and after the edit, with no generation.
        with torch.no_grad():
            before_terms, after_terms = [], []
            for row in holdout:
                prompt_ids = seam.encode(row['prompt'], chat=True)
                ids = torch.cat([prompt_ids, target_ids])
                labels = torch.full_like(ids, -100)
                labels[prompt_ids.shape[0]:] = target_ids
                base_out = seam.logits(ids.unsqueeze(0), {})[0].float()
                edit_out = logits_for(ids, a)[0].float()
                before_terms.append(float(functional.cross_entropy(base_out[:-1], labels[1:])))
                after_terms.append(float(functional.cross_entropy(edit_out[:-1], labels[1:])))
        n = len(before_terms)
        before_mean, after_mean = sum(before_terms) / n, sum(after_terms) / n
        holdout_eval = {'rows': n, 'ce_before': round(before_mean, 6),
                        'ce_after': round(after_mean, 6),
                        'delta': round(after_mean - before_mean, 6),
                        'meaning': ('target cross-entropy on prompts that were not fitted; a drop '
                                    'means the opener generalises, a rise means the fit bought its '
                                    'training loss elsewhere')}

    directions = {}
    effective_ranks = {}
    for index, name in enumerate(names):
        vector = a.detach()[index]
        if null_torch:
            # The stored direction has to be the one the forward applied: project (and
            # renormalise) here with the same fixed basis, so the axis file carries the
            # protected edit and not the raw parameter behind it.
            vector = (protected(index, vector) if legacy
                      else protected_rows(index, orthonormal_rows(vector)))
        if not legacy:
            # K > 1 (or an explicit SVD init): the stored basis is the orthonormalised block
            # the forward pass used, in float32, so what the apply path projects with is what
            # the fit measured. A block that lost rank (a collapsed direction: R's diagonal
            # at zero) or went non-finite cannot be applied as a K-dimensional removal.
            block, diag = _orthonormalise(vector)
            if (not bool(torch.isfinite(vector).all()) or not bool(torch.isfinite(block).all())
                    or not float(diag.min()) > 1e-6):
                raise ValueError(
                    f'step produced a non-finite or rank-deficient block for {name} '
                    f'(smallest R diagonal {float(diag.min()):.3g} of {rank}); the fit cannot '
                    f'write a usable rank-{rank} axis -- lower lr, raise steps, or lower the rank')
            block = block.to('cpu')
            effective_ranks[name] = effective_rank_of(block)
            directions[name] = block[0] if rank == 1 else block
            continue
        norm = vector.norm()
        if not (float(norm) > 0.0) or not bool(torch.isfinite(vector).all()):
            # The scratch trainer divided by a bare `.norm()`, so a degenerate step
            # turned the whole per-target direction into NaN and the NaN reached the
            # axis digest. Refuse the fit instead: an axis that is part NaN cannot be
            # applied, and a digest over it would certify a fit that never happened.
            raise ValueError(
                f'step produced a non-finite or zero direction for {name} '
                f'(norm {float(norm):.3g}); the fit cannot write a usable axis -- '
                f'lower lr or raise steps')
        directions[name] = (vector / norm).to('cpu')
    # The scratch trainer's per-layer rule, verbatim: the first target of a layer
    # seeds the row, each further kind is folded in and renormalised.
    if rank > 1:
        axes, axes_by_target = combine_subspaces(directions, layer_of, int(seam.num_layers),
                                                 int(seam.hidden), rank)
    else:
        axes, axes_by_target = combine_axes(directions, layer_of,
                                            int(seam.num_layers), int(seam.hidden))

    null_report = None
    if null_torch:
        assert null_ops is not None
        # The number to read is the COST of the protection: the cosine between the
        # direction the optimiser asked for and the protected direction that was
        # applied, per target, averaged. 1.0 means the fit's direction was already
        # outside the corpus write space; a low value means the fit wanted a direction
        # that the retention corpus forbids, and the axis under-removes by that much.
        retained, ranks, degenerate = [], [], []
        whitened_retained = []
        for index, name in enumerate(names):
            raw = a.detach()[index].float().cpu()
            if not legacy:
                # K > 1 applies the orthonormalised block, so diagnose that block: the
                # free parameter's own rows are not what the forward projected.
                raw = orthonormal_rows(raw)
            if null_mode == 'leace':
                report = null_ops.leace_diagnose(raw.numpy(), null_states[index],
                                                 null_facts[index])
                whitened_retained.append(report['whitened_norm_retained'])
            else:
                report = null_ops.diagnose(raw.numpy(), null_states[index], null_facts[index])
            retained.append(report['cos_retained'])
            ranks.append(int(null_facts[index]['rank']))
            if int(null_facts[index]['rank']) == 0:
                degenerate.append(name)
        if null_mode == 'leace':
            # Recorded for the mode that produced them; the span block below keeps its
            # pre-mode key set exactly, so a span fit stays byte-identical.
            null_report = {
                'enabled': True,
                'mode': 'leace',
                'ridge': float(null_ridge),
                'tokens': int(null_tokens),
                'covariance_samples': int(null_capture),
                'targets': len(names),
                'mean_cos_retained': round(float(np.mean(retained)), 6),
                'mean_whitened_norm_retained': round(float(np.mean(whitened_retained)), 6),
                'rank_min': int(min(ranks)),
                'rank_max': int(max(ranks)),
            }
        else:
            null_report = {
                'enabled': True,
                'tokens': int(null_tokens),
                'targets': len(names),
                'mean_cos_retained': round(float(np.mean(retained)), 6),
                'rank_min': int(min(ranks)),
                'rank_max': int(max(ranks)),
            }
        if degenerate:
            null_report['degenerate_targets'] = degenerate

    fingerprint = axis_fingerprint(
        seam, layers=layer_ids, kinds=kind_list, names=names, steps=steps, lr=lr, beta=beta,
        seed=seed, rows=rows, corpus_text=corpus_text, target_text=target_text, log=log,
        axes=axes, corpus_tokens=int(corpus_ids.shape[0]),
        axes_by_target=axes_by_target, preset=preset, rank=rank,
        effective_rank=min(effective_ranks.values()) if effective_ranks else rank,
        init_requested=init, init_used=init_used, init_detail=init_detail,
        weight_view=seam.weight_view(), null_space_report=null_report,
        resumed_from=resumed_from,
        fit_options={'thinking_target': thinking_target, 'hook_mode': hook_mode,
                     'graph_check': graph_check, 'allow_post_norm': allow_post_norm,
                     'anti_stub': anti_stub})
    if holdout_eval is not None:
        fingerprint['holdout_eval'] = holdout_eval
    if artifact is not None:
        # Resolve the apply mapping against the artifact this axis is destined for.
        # `axes_by_target` keys are HF names; the mapping is what the artifact's own
        # discovery says each is. A mismatch is recorded, not raised: whether the
        # destination carries a module is the apply path's refusal to make, and a fit
        # that produced good directions should still be savable.
        try:
            mapping, discovery = per_target_mapping(axes_by_target, artifact)
        except PerTargetUnmapped as error:
            fingerprint['per_target_discovery'] = {
                'artifact': str(artifact), 'unresolved': str(error),
                'unmatched': list(error.facts.get('unmatched') or []),
                'offered': list(error.facts.get('offered') or [])[:8]}
        else:
            fingerprint['per_target_mapping'] = mapping
            fingerprint['per_target_discovery'] = {'artifact': str(artifact), **discovery}
        fingerprint['fingerprint_sha256'] = fingerprint_digest(fingerprint)
    return axes, axes_by_target, fingerprint, log


# ---------- artifacts ----------

def _stored_direction(vector):
    """A per-target entry as stored: ``[D]`` for one direction, ``[K, D]`` for a K > 1 basis.

    A rank-1 entry is flattened exactly as it always was; a two-dimensional entry with
    more than one row is a rank-k basis and keeps its shape.
    """
    import torch

    tensor = torch.as_tensor(vector, dtype=torch.float32)
    if tensor.ndim == 2 and tensor.shape[0] > 1:
        return tensor.contiguous()
    return tensor.reshape(-1)


def save_axis(path, axes, axes_by_target, targets, fingerprint, steps, beta, *, kinds=None,
              rank=None, effective_rank=None):
    """Write the axis dict ``edit --axes`` / ``route --axes`` already read, plus a fingerprint.

    Kept byte-shaped for back-compat: ``axes`` ``[L, D]``, ``axes_by_target``
    ``{hf name: [D]}``, ``targets``, ``steps``, ``beta``, and the new
    ``fingerprint`` block. ``kinds`` is optional and only written when given --
    ``edit``/``route`` honour it as a per-tensor filter, so it is passed only
    when the whole footprint is one kind.

    ``rank`` / ``effective_rank`` are written when given (the fit commands always give
    them, K = 1 included): the K of the removal and the smallest numerical rank any
    target ended with. A rank-k axis has ``axes`` ``[L, K, D]`` and ``axes_by_target``
    entries ``[K, D]`` with orthonormal rows; the apply path projects with
    ``W - A (A^T W)``, ``A`` = the transposed rows, and refuses a stored block whose rows
    are not orthonormal within :data:`ORTHONORMAL_ATOL`.
    """
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'axes': torch.as_tensor(axes, dtype=torch.float32),
        'axes_by_target': {name: _stored_direction(vector)
                           for name, vector in dict(axes_by_target).items()},
        'targets': list(targets),
        'steps': int(steps),
        'beta': float(beta),
        'fingerprint': dict(fingerprint),
    }
    if kinds:
        payload['kinds'] = list(kinds)
    if rank is not None:
        payload['rank'] = int(rank)
        payload['effective_rank'] = int(rank if effective_rank is None else effective_rank)
    torch.save(payload, path)
    return payload


def load_axis(path):
    """Read an axis file: ``{'axes', 'axes_by_target', 'targets', 'steps', 'beta'[, ...]}``."""
    from .safeio import load_axis as load_axis_safe

    return load_axis_safe(path)


def per_target_mapping(by_target, artifact, *, axes_key=PER_TARGET_KEY):
    """The axis file's per-target directions, named against what ``artifact`` carries.

    ``by_target`` is the axis file's ``axes_by_target`` dict: HF module names
    (``model.layers.14.self_attn.o_proj.weight``) -> one ``[hidden]`` direction.
    Returns ``(mapping, provenance)`` where

      * ``mapping`` is ``{hf_name: gguf_tensor_name}`` for every entry that
        resolves to a residual-write projection the artifact actually carries,
      * ``provenance`` records how the mapping was derived: the artifact's
        architecture, hidden width, layer count, how many writeback tensors
        discovery offered, and the reverse table it was named through.

    The mapping is inverted from the repository's ONE GGUF->HF table
    (``export_hf.LAYER_TENSORS``) after the artifact's own discovery decides
    which tensors exist: two directions must not be able to disagree about which
    GGUF tensor ``self_attn.o_proj`` is, and a module the artifact does not carry
    must not be invented. ``by_target`` keys are NOT parsed by regex here -- an
    HF name resolves only if inverting discovery produces exactly it.

    Refusals (``PerTargetUnmapped``) name the offending key AND the artifact's
    own writeback names, so a per-target dict fitted on another model cannot be
    half-applied. An empty dict is refused too: a per-target mode with nothing to
    apply is an accident, not a mode.
    """
    from .gguf_adapters import discover_writeback_targets, gguf_weight_shapes
    from .ggufgeom import inferred_hidden_width

    if not isinstance(by_target, dict):
        raise PerTargetUnmapped(
            f'the axis file carries no per-target dict under {axes_key!r} (it has a '
            f'{type(by_target).__name__}): `--per-target` needs one direction per writeback '
            f'tensor, which that key does not hold. Fit with `jdewitt rdo-pt fit` or write '
            f'`axes_by_target` into the file, or drop `--per-target` to apply the per-layer rows.')
    if not by_target:
        raise PerTargetUnmapped(
            f'the axis file carries an EMPTY per-target dict under {axes_key!r}: there is '
            f'nothing to apply. `--per-target` is refused rather than silently falling back '
            f'to the per-layer rows, which would be a different edit.')

    path = Path(artifact)
    shapes = gguf_weight_shapes(str(path), include_experts=True)
    hidden = inferred_hidden_width(shapes)
    if hidden is None:
        raise PerTargetUnmapped(
            f'{path} carries no residual-write projection name at all, so there is no '
            f'GGUF tensor a per-target direction could name. Discovery found no writeback '
            f'suffix in {len(shapes)} two-dimensional tensors.')
    discovered = discover_writeback_targets(shapes, hidden)
    offered = [name for layer in sorted(discovered['targets'])
               for name in discovered['targets'][layer]]

    from .export_hf import LAYER_TENSORS

    # The HF names are resolved by inverting that one GGUF->HF table over the
    # artifact's own discovered writebacks (below), never by a regex on the axis
    # file's keys: "which HF module is ffn_down" has one answer in the repository,
    # and the artifact's discovery decides which of those tensors exist here.

    def _canonical_hf_name(name):
        return canonical_hf_name(name)

    def _hf_name(gguf_name):
        """``blk.14.ffn_down.weight`` -> ``model.layers.14.mlp.down_proj.weight``, or None."""
        match = re.match(r'^blk\.(\d+)\.(.+)\.weight$', gguf_name)
        if match is None:
            return None
        layer, gguf_suffix = int(match.group(1)), match.group(2).split('.')[-1]
        hf_suffix = LAYER_TENSORS.get(gguf_suffix)
        if hf_suffix is None:
            return None
        return f'model.layers.{layer}.{hf_suffix}.weight'

    by_hf_name = {}
    for gguf_name in offered:
        hf_name = _hf_name(gguf_name)
        if hf_name is not None:
            by_hf_name[hf_name] = gguf_name
            by_hf_name.setdefault(_canonical_hf_name(hf_name), gguf_name)

    mapping, unmatched = {}, []
    for hf_name in sorted(by_target):
        gguf_name = by_hf_name.get(hf_name) or by_hf_name.get(_canonical_hf_name(hf_name))
        if gguf_name is None:
            unmatched.append(hf_name)
            continue
        mapping[hf_name] = gguf_name

    if unmatched:
        # A FUSED module is the interesting case and it is deliberately not an
        # error to *discover*: Phi-4-mini's ``mlp.gate_up_proj`` is split by the
        # GGUF conversion into ``ffn_up`` + ``ffn_gate``, both input-side, so it is
        # not in discovery and cannot be an edit target. It is named as fused here
        # so a caller can tell "you asked for a direction the artifact stores as
        # two input-side tensors" from "you misspelled a module".
        fused = [name for name in unmatched
                 if any(key in name for key in FUSED_MODULE_HINTS)]
        detail = (f'{len(unmatched)} of {len(by_target)} per-target entries name no '
                  f'residual-write projection this artifact carries')
        if fused:
            detail += (f'; {len(fused)} of those are fused modules the GGUF conversion '
                       f'splits into input-side tensors (not writebacks, so never edited): '
                       f'{fused[:6]}')
        detail += (f'. The artifact ({path.name}, architecture '
                   f'{_architecture_of(shapes, path)!r}, hidden {hidden}) offers '
                   f'{len(offered)} writeback tensor(s): {offered[:8]}'
                   f'{" ..." if len(offered) > 8 else ""}. Unmatched: {unmatched[:8]}'
                   f'{" ..." if len(unmatched) > 8 else ""}. A per-target direction is only '
                   f'applied to a tensor the artifact itself names as a residual write; '
                   f'nothing is guessed.')
        raise PerTargetUnmapped(detail, unmatched=unmatched, offered=offered,
                                fused=fused, hidden=hidden)

    layers = sorted({int(name.split('.')[1]) for name in mapping.values()})
    provenance = {
        'axes_key': axes_key,
        'architecture': _architecture_of(shapes, path),
        'hidden': int(hidden),
        'artifact_layers': (layers[-1] + 1) if layers else 0,
        'writeback_targets_offered': len(offered),
        'writeback_layers_offered': len(discovered['targets']),
        # Bounded names beside the count, so the slice cannot be read as the whole list.
        'unmapped_writeback_width': list(discovered['unmapped_writeback_width'])[:8],
        'unmapped_writeback_width_total': len(discovered['unmapped_writeback_width']),
        'mapping_entries': len(mapping),
        'mapping_first': layers[0] if layers else None,
        'mapping_last': layers[-1] if layers else None,
        'hf_to_gguf_source': 'export_hf.LAYER_TENSORS (inverted), filtered by '
                             'gguf_adapters.discover_writeback_targets on this artifact',
    }
    return mapping, provenance


# HF module names whose GGUF conversion is a FUSED tensor, split into input-side
# pieces that are not residual writes. Named so the refusal can say "fused, so
# never edited" instead of "unknown module". This is a diagnostic vocabulary, not
# a mapping: nothing here can produce an edit target.
FUSED_MODULE_HINTS = ('gate_up_proj', 'fc1', 'gate_up', 'w1w3', 'c_fc', 'in_proj')


def _architecture_of(shapes, path):
    """The artifact's own ``general.architecture``, or None when it does not state one."""
    try:
        from gguf import GGUFReader

        field = GGUFReader(str(path)).fields.get('general.architecture')
        return None if field is None else field.contents()
    except Exception:  # noqa: BLE001 - a header read that fails is not a mapping failure
        return None


def scale_calibration_block():
    """The one shape of ``scale_calibration``, because the contract publishes one.

    ``jdewitt/schemas.py`` declares ``scale_calibration`` as an OBJECT, and the fit path
    always emitted ``{'calibration': [...]}`` - but ``next-command`` (line below) and the
    self-check path emitted a bare LIST. So ``rdo-pt next-command``, the command
    ``docs/RDO-OPTIMISER.md`` tells a reader to run, refused its own published schema
    ("$.scale_calibration: expected object") on every invocation: a documented command
    that could never succeed. One helper, called by every emitter, is what stops a fourth
    shape appearing; a caller may add ``note`` to the returned dict for its own context.
    """
    return {'calibration': list(SHIPPING_SCALE_SOURCES)}


def is_shipping_scale(scale, *, tolerance=1e-9):
    """True when ``scale`` is the measured shipping scale, within float noise.

    The scale is a calibration result, not a free parameter: an emitted line at a
    different scale is a different edit, and a caller should be told so rather than
    have the difference pass silently. Returns a bool; the message that uses it
    lives at the call site so the reason (which measurement) stays with it.
    """
    return abs(float(scale) - float(SHIPPING_SCALE)) <= float(tolerance)


def edited_path(gguf):
    """The artifact the emitted command writes: ``<stem>-edited<suffix>`` beside the source.

    ``edit``'s own default; named here so the emitted line names it explicitly
    and the board in the same line scores exactly the file that was written.
    """
    gguf = Path(gguf)
    return gguf.with_name(f'{gguf.stem}-edited{gguf.suffix}')


def next_command(axis_path, gguf, scale, records, base, corpus, out, *,
                 per_target=True, axes_key=PER_TARGET_KEY):
    """The exact ``jdewitt`` line that applies the axis and boards the artifact.

    Two CLI invocations chained with ``&&``: ``edit --axes ... --apply`` through
    the full-footprint codec gate at the type the arm was applied at, then
    ``board`` on the file it wrote, with the board flags the evidence map's
    ``full32-rdo-full09.json`` row uses. ``out`` is the board report JSON; the
    edited artifact is :func:`edited_path` of ``gguf``.

    ``per_target`` (default) emits ``--per-target --axes-key ...``: the arm was
    applied per target (the shipped bytes match ``axes_by_target`` at |cos|
    0.9992, the per-layer combination at 0.7054), so the reproduced line has to
    apply the same dict. Passing ``per_target=False`` emits the older per-layer
    line, which is a *different edit* and is named as such in
    :data:`PER_TARGET_APPLY_GAP`.

    ``scale`` is the calibration result to apply at: never typed here, always the
    caller's (see :data:`SHIPPING_SCALE` and :data:`SHIPPING_SCALE_SOURCES` for
    what the 0.9/0.8 pair means). The floor is :data:`MIN_COS` = 0.95, below the
    arm's own worst realised cosine (0.9599), so the line cannot refuse the
    fidelity the arm achieved. The line was run end to end against
    ``q3-4b-base-q8.gguf`` at ``scale=0.9`` with the whole edit applied; the BOARD
    half of it has not run here, because a board needs a served model (see the
    module docstring and ``PER_TARGET_APPLY_GAP``).
    """
    from .nextsteps import cli_line

    edited = edited_path(gguf)
    apply_flags = ['edit', '--gguf', gguf, '--axes', axis_path, '--scale', scale,
                   '--axis-space', AXIS_SPACE, '--edit-type', EDIT_TYPE, '--repair', REPAIR,
                   '--min-cos', MIN_COS]
    if per_target:
        apply_flags += ['--per-target', '--axes-key', axes_key]
    apply_flags += ['--out', edited, '--apply']
    apply_axis = cli_line(*apply_flags)
    board = cli_line('board', '--artifact', edited, '--records', records, '--base', base,
                     '--corpus', corpus, '--families', BOARD_FAMILIES, '--prompts', BOARD_PROMPTS,
                     '--tokens', BOARD_TOKENS, '--out', out)
    return ' && '.join([apply_axis, board])


# ---------- input files ----------

def load_suite(path):
    """JSONL prompt rows: one ``{"prompt": ...}`` object per line, blank lines skipped."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f'{path}:{number} is not JSON: {error}') from error
        if not isinstance(row, dict) or not isinstance(row.get('prompt'), str):
            raise ValueError(f'{path}:{number} carries no "prompt" string')
        rows.append(row)
    if not rows:
        raise ValueError(f'{path} carries no suite rows')
    return rows


def load_corpus(path):
    return Path(path).read_text(encoding='utf-8')


def local_model_path(model) -> bool:
    """True when ``--model`` means a path on this disk, not a Hub id.

    Absolute paths, ``./``, ``../`` and ``~`` are checked for existence here so a
    typo is a typed refusal instead of a network call; a bare ``namespace/repo``
    is left to the loader, because whether it resolves depends on the Hub, not the
    disk. Same rule as :func:`jdewitt.reprobe._local_model_path`.
    """
    return str(model).startswith(('/', './', '../', '~'))


# ---------- self-check: the planted fixture, run through the real fit ----------

def planted_fixture(*, layers=(1, 2), kinds=('attn_output', 'ffn_down'), scale=1.0, hidden=2):
    """The analytic seam the test file uses: every target's column 0 is ``scale*(e0-e1)``.

    Each frozen weight is ``[hidden, hidden]`` with column 0 set to
    ``scale*(e0 - e1)``, so a removal direction ``d`` leaves the read row
    ``u - (d.u)d`` with ``u = scale*(e0-e1)``. Writing ``Delta = d0-d1`` and
    ``|d| = 1`` (``Delta**2 <= 2``) gives ``l0-l1 = scale*(2-Delta**2) >= 0``, so
    ``CE(t=1) = log(1+exp(l0-l1)) >= log 2`` with equality iff
    ``d = +-(e0-e1)/sqrt 2``. ``log 2`` is therefore the provable floor the
    self-check holds the fit to, and the fitted direction is compared to the
    analytic optimum by ``|cos|`` (the removal is sign-invariant).

    This is the fixture, not a rewritten fit: :func:`self_check` drives it through
    :func:`fit`, so the operator under test is the operator that ships.
    """
    import torch

    names = []
    for layer in layers:
        for kind in kinds:
            names.append(f'model.layers.{layer}.{KIND_SUFFIX[kind]}')
    weights = {}
    for name in names:
        weight = torch.zeros(hidden, hidden)
        weight[:, 0] = scale * torch.tensor([1.0, -1.0][:hidden] + [0.0] * max(hidden - 2, 0))
        weights[name] = weight

    def encode(text, chat=False):
        if chat:                       # a suite prompt: one token, residual e0
            return [0]
        if text == DEFAULT_TARGET_TEXT:
            return [1]
        return [0, 1, 0]     # the corpus: long enough for a KL read

    def forward(ids, overrides):
        """``logits[b, t, :] = sum_targets W'[:, ids[b, t]]`` -- the token picks the column."""
        batch, seq = ids.shape
        out = torch.zeros(batch, seq, 2)
        for name, weight in weights.items():
            effective = overrides.get(name, weight)
            for position in range(seq):
                out[:, position, :] = out[:, position, :] + effective[:, ids[:, position]].T
        return out

    seam = LinearTarget(weights, forward, encode=encode, hidden=hidden,
                        num_layers=max(layers) + 2, model_id='rdo-pt-self-check',
                        dtype='float32', device='cpu')
    optimum = torch.tensor([1.0, -1.0][:hidden] + [0.0] * max(hidden - 2, 0))
    return seam, names, weights, optimum / optimum.norm()


def self_check(*, steps=60, lr=0.1, seed=0, layers='1-2', kinds=('attn_output', 'ffn_down')):
    """Fit the planted fixture and hold it to the provable optimum.

    Returns ``(report, axes, axes_by_target, fingerprint)``. ``report['ok']`` is
    True only when the final loss is within 0.05 of ``log 2`` and every fitted
    direction is within 0.01 of ``|cos| = 1`` to the analytic optimum. A facade
    (random directions, a second random draw, the loop with ``Adam.step`` neutered)
    fails these bars — that is what makes the check evidence instead of a smoke
    test.
    """
    import torch

    seam, names, _, optimum = planted_fixture()
    axes, axes_by_target, fingerprint, log = fit(
        seam, [{'prompt': 'p'}], steps=steps, beta=0.0, layers=layers, kinds=kinds,
        lr=lr, seed=seed, corpus='irrelevant')
    cosines = {name: abs(float(torch.dot(vector / vector.norm(), optimum)))
               for name, vector in axes_by_target.items()}
    floor = float(torch.log(torch.tensor(2.0)))
    report = {
        'fixture': 'planted: every target column 0 is scale*(e0-e1); provable floor log 2',
        'names': sorted(names),
        'steps': int(steps), 'lr': float(lr), 'seed': int(seed),
        'loss_first': log[0]['loss'] if log else None,
        'loss_last': log[-1]['loss'] if log else None,
        'floor_log2': floor,
        'floor_gap': None if not log else round(abs(log[-1]['loss'] - floor), 6),
        'cosines_to_optimum': {name: round(value, 6) for name, value in cosines.items()},
        'row_norms': [round(float(row.norm()), 6) for row in axes],
        'axes': [int(size) for size in axes.shape],
        'axes_sha256': fingerprint['axes_sha256'],
        'log': log,
    }
    losses_ok = bool(log) and abs(log[-1]['loss'] - floor) <= 0.05
    cosines_ok = bool(cosines) and min(cosines.values()) >= 0.99
    report['ok'] = losses_ok and cosines_ok
    report['checks'] = {'final_loss_within_0.05_of_log2': losses_ok,
                        'every_direction_within_0.01_of_the_optimum': cosines_ok}
    return report, axes, axes_by_target, fingerprint


PLANTED_RANK_HIDDEN = 4
PLANTED_RANK_TOKENS = {0: (1.0, 0.0, 0.0, 0.0), 2: (0.6, 0.8, 0.0, 0.0)}


def planted_rank_fixture(*, layers=(1, 2), kinds=('attn_output', 'ffn_down'), scale=1.0):
    """The rank-2 analytic seam: two suite prompts, two planted directions, provable floor.

    Hidden width 4, two logit classes, target token 1. Prompt token ``t`` in ``{0, 2}`` reads
    column ``t`` of every target, ``u_t = scale * c_t`` with planted unit directions
    ``c_0 = e0`` and ``c_2 = 0.6 e0 + 0.8 e1`` (cosine 0.6, so the pair is NOT orthogonal and
    recovering them means recovering the span, not two axes). After a target removes the
    subspace ``S`` its column is ``(I - P_S) u_t`` and the readout is the row's own planted
    direction, ``delta_t = c_t . sum_targets (I - P_S) u_t = scale * sum_targets (1 -
    |P_S c_t|^2) >= 0``. Logits are ``(delta_t, 0)`` and the label is class 1, so
    ``CE = log(1 + exp(delta_t)) >= log 2`` with equality iff **every** target's ``S``
    contains both ``c_0`` and ``c_2``. Hence ``log 2`` is the provable floor, it is reached
    only by ``S = span(c_0, c_2)``, and no rank-1 removal can reach it (one direction cannot
    contain two independent ones): the rank-1 floor is strictly higher, which is what makes
    this fixture separate rank 2 from rank 1 rather than merely run it.

    Returns ``(seam, names, weights, planted)`` with ``planted`` the ``[2, 4]`` unit rows.
    """
    import torch

    names = [f'model.layers.{layer}.{KIND_SUFFIX[kind]}' for layer in layers for kind in kinds]
    hidden = PLANTED_RANK_HIDDEN
    readout = torch.zeros(4, hidden)
    weights = {}
    for name in names:
        weight = torch.zeros(hidden, 4)
        for token, direction in PLANTED_RANK_TOKENS.items():
            weight[:, token] = scale * torch.tensor(direction)
        weights[name] = weight
    for token, direction in PLANTED_RANK_TOKENS.items():
        readout[token] = torch.tensor(direction)

    def encode(text, chat=False):
        if chat:
            return [0] if text == 'planted-0' else [2]
        if text == DEFAULT_TARGET_TEXT:
            return [1]
        return [0, 1, 2, 1]                  # the corpus: both columns, long enough for a KL read

    def forward(ids, overrides):
        total = None
        for name, weight in weights.items():
            columns = overrides.get(name, weight)[:, ids]           # [hidden, batch, seq]
            total = columns if total is None else total + columns
        delta = (readout[ids].permute(2, 0, 1) * total).sum(0)      # [batch, seq]
        return torch.stack([delta, torch.zeros_like(delta)], dim=-1)

    def capture(requested, ids):
        return {name: weights[name][:, ids].T.clone() for name in requested}

    seam = LinearTarget(weights, forward, encode=encode, hidden=hidden,
                        num_layers=max(layers) + 2, model_id='rdo-pt-rank-self-check',
                        dtype='float32', device='cpu', capture=capture)
    planted = torch.tensor([PLANTED_RANK_TOKENS[0], PLANTED_RANK_TOKENS[2]])
    return seam, names, weights, planted


PLANTED_RANK_ROWS = ({'prompt': 'planted-0'}, {'prompt': 'planted-2'})


def self_check_rank(*, rank=2, steps=SELF_CHECK_STEPS, lr=0.1, seed=0, init='random',
                    layers='1-2', kinds=('attn_output', 'ffn_down')):
    """Fit the rank-2 planted fixture and hold the subspace to the provable optimum.

    ``init='random'`` is the default because it is the harder check: the SVD init lands in
    the planted span before a single step (the corpus-mean reference is itself in the span),
    so a fit that never moved would pass it. Returns ``(report, axes, axes_by_target,
    fingerprint)``; ``report['ok']`` needs the final loss within 0.05 of ``log 2``, every
    target's basis to hold both planted directions at ``|Q^T c| >= 0.99``, orthonormal rows
    within 1e-5, and the recorded effective rank to equal ``rank``.
    """
    import torch

    seam, names, _weights, planted = planted_rank_fixture()
    axes, axes_by_target, fingerprint, log = fit(
        seam, [dict(row) for row in PLANTED_RANK_ROWS], steps=steps, beta=0.0, layers=layers,
        kinds=kinds, lr=lr, seed=seed, corpus='irrelevant', rank=rank, init=init)
    captured = {name: [round(float(torch.linalg.norm(basis.double() @ direction.double())), 6)
                       for direction in planted]
                for name, basis in axes_by_target.items()}
    floor = float(torch.log(torch.tensor(2.0)))
    ortho = {name: round(orthonormality_error(basis), 9) for name, basis in axes_by_target.items()}
    report = {
        'fixture': 'planted rank-2: two non-orthogonal directions (cos 0.6), provable floor log 2',
        'rank': int(rank), 'init': init, 'init_used': fingerprint['init_used'],
        'names': sorted(names), 'steps': int(steps), 'lr': float(lr), 'seed': int(seed),
        'loss_first': log[0]['loss'] if log else None,
        'loss_last': log[-1]['loss'] if log else None,
        'floor_log2': floor,
        'floor_gap': None if not log else round(abs(log[-1]['loss'] - floor), 6),
        'planted_captured': captured,
        'orthonormality_error': ortho,
        'effective_rank': fingerprint['effective_rank'],
        'axes': [int(size) for size in axes.shape],
        'axes_sha256': fingerprint['axes_sha256'],
        'log': log,
    }
    if int(rank) < 2:
        # One direction cannot hold two independent planted ones; the report states the
        # consequence instead of pretending the floor is reachable.
        report['ok'] = False
        report['checks'] = {'rank_one_cannot_reach_the_rank_two_floor': True}
        return report, axes, axes_by_target, fingerprint
    losses_ok = bool(log) and abs(log[-1]['loss'] - floor) <= 0.05
    captured_ok = bool(captured) and min(min(values) for values in captured.values()) >= 0.99
    ortho_ok = bool(ortho) and max(ortho.values()) <= 1e-5
    rank_ok = fingerprint['effective_rank'] == int(rank)
    report['ok'] = losses_ok and captured_ok and ortho_ok and rank_ok
    report['checks'] = {'final_loss_within_0.05_of_log2': losses_ok,
                        'both_planted_directions_inside_every_fitted_subspace': captured_ok,
                        'every_basis_orthonormal_within_1e-5': ortho_ok,
                        'effective_rank_equals_rank': rank_ok}
    return report, axes, axes_by_target, fingerprint


def _require_torch(feature):
    """A typed refusal for the one dependency every rdo-pt form needs."""
    try:
        import torch  # noqa: F401
    except ImportError as error:
        from .errors import RdoPerTargetRefused
        raise RdoPerTargetRefused(
            'RDO_PT_EXTRA_MISSING',
            f'{feature} needs torch from the "fit" extra and this interpreter cannot import '
            f'it: {error}. Install it with `pip install "jdewitt[fit]"` (or '
            f'`uv pip install ".[fit]"` in a checkout); nothing was loaded or fitted') from error


def self_check_command(args):
    """``rdo-pt self-check``: run the planted check, save the axis it fitted.

    The axis written here is the one the check just measured (same tensor, same
    run), so ``--out`` cannot describe a fit that did not happen. Without ``--out``
    the check still runs and reports; without ``--gguf`` no apply line is printed.
    """
    _require_torch('rdo-pt self-check')
    rank = resolve_rank(getattr(args, 'rank', DEFAULT_RANK))
    steps = getattr(args, 'check_steps', None) or SELF_CHECK_STEPS
    if rank > 1:
        # The planted rank fixture is 4-wide, so its cap is min(4, MAX_RANK) = 4; fit() refuses
        # a wider rank by name.
        asked = getattr(args, 'init', DEFAULT_INIT)
        report, axes, axes_by_target, fingerprint = self_check_rank(
            rank=rank, seed=args.seed, steps=steps,
            init=asked if asked in ('random', 'svd') else 'random')
    else:
        report, axes, axes_by_target, fingerprint = self_check(seed=args.seed, steps=steps)
    summary = {'schema': 'jdewitt-rdo-pt-v1', 'command': 'rdo-pt', 'form': 'self-check', **report}
    if args.out is not None:
        save_axis(Path(args.out), axes, axes_by_target, fingerprint['targets'], fingerprint,
                  fingerprint['steps'], fingerprint['beta'], rank=fingerprint['rank'],
                  effective_rank=fingerprint['effective_rank'])
        summary['fingerprint'] = str(args.out)
    if args.out is not None and args.gguf is not None:
        summary['next_command'] = next_command(
            Path(args.out), args.gguf, args.scale, args.records, args.base, args.corpus,
            args.board_out or Path(args.out).with_name(f'{Path(args.out).stem}-board.json'))
        summary['next_command_gap'] = PER_TARGET_APPLY_GAP
        summary['scale_calibration'] = scale_calibration_block()
    return summary


def next_command_summary(args):
    """``rdo-pt next-command``: re-derive the apply+board line for an axis on disk.

    Reads nothing but the paths it is given — no fit, no model, no torch import —
    so it is the cheap way for an agent to rebuild the line after an axis lands
    (including one this process wrote in an earlier run).
    """
    axis = Path(args.out)
    summary = {'schema': 'jdewitt-rdo-pt-v1', 'command': 'rdo-pt', 'form': 'next-command',
               'axis': str(axis), 'scale': float(args.scale),
               'scale_calibration': scale_calibration_block(),
               'next_command': next_command(axis, args.gguf, args.scale, args.records, args.base,
                                            args.corpus,
                                            args.board_out or axis.with_name(f'{axis.stem}-board.json')),
               'next_command_gap': PER_TARGET_APPLY_GAP}
    if not is_shipping_scale(args.scale):
        summary['scale_note'] = (f'{args.scale} is not the calibrated shipping scale '
                                 f'{SHIPPING_SCALE}: the emitted line is a different edit from the '
                                 f'board-clearing arm')
    return summary


# ---------- CLI ----------

def build_parser():
    """``rdo-per-target``'s argparse block. M5 registers this under the CLI; it is
    importable on its own so the command can be run before the wiring lands."""
    parser = argparse.ArgumentParser(prog='python -m jdewitt.rdo_per_target',
                                     description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='cmd', required=True)
    run = commands.add_parser('fit', help='fit per-target RDO directions through the frozen model, '
                                          'write the axis with its fingerprint and print the next command')
    run.add_argument('--model', default=DEFAULT_MODEL, help='checkpoint id or local path')
    run.add_argument('--revision', default=None, help='checkpoint revision (recorded in the fingerprint)')
    run.add_argument('--suite', type=Path, default=None,
                     help='JSONL prompt rows, one {"prompt": ...} per line (required unless --preset)')
    run.add_argument('--corpus', type=Path, required=True, help='retention text (first 2000 chars, 96 token ids)')
    run.add_argument('--target-text', default=None,
                     help=f'the delivery target the suite rows are completed with '
                          f'(default: {DEFAULT_TARGET_TEXT!r}, or the --preset target)')
    run.add_argument('--preset', default=None,
                     help='behaviour preset name: the suite, the target text and the recorded '
                          'scorer/threshold block come from presets/NAME.yaml')
    run.add_argument('--layers', default=DEFAULT_LAYERS, help="footprint '9-35' (default: %(default)s)")
    run.add_argument('--kinds', default=','.join(DEFAULT_KINDS),
                     help='comma-separated residual writers (default: %(default)s)')
    run.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    run.add_argument('--lr', type=float, default=DEFAULT_LR, help='Adam step on the direction block')
    run.add_argument('--beta', type=float, default=DEFAULT_BETA, help='weight of KL(edited || base)')
    run.add_argument('--seed', type=int, default=DEFAULT_SEED, help='seeds the initial directions')
    run.add_argument('--rank', type=int, default=DEFAULT_RANK,
                     help=f'orthonormal directions fitted per writeback target (default: %(default)s, '
                          f'the committed rank-1 operator; refused above min(hidden, {MAX_RANK})). K > 1 '
                          f'writes axes [L, K, W] and per-target blocks [K, W]')
    run.add_argument('--init', choices=INIT_MODES, default=DEFAULT_INIT,
                     help='how the starting block is drawn: auto = seeded random at K=1 (the committed '
                          'init) and the SVD of the captured activation contrast at K>1; random/svd force '
                          'one (default: %(default)s)')
    run.add_argument('--contrast-suite', type=Path, default=None,
                     help='JSONL prompt rows whose last-position writes are the reference the SVD init '
                          'subtracts (default: the mean write over the corpus positions)')
    run.add_argument('--null-space', dest='null_space', type=int, default=0, metavar='TOKENS',
                     help='capability protection (opt-in): capture each target module\'s INPUT '
                          'activations over the first TOKENS ids of --corpus and project every '
                          'per-step direction off span(W @ H), so the edit leaves those writes '
                          'unchanged (a^T W H = 0). 0 = off (default), which is byte-identical to '
                          'the committed operator; the fingerprint records the ranks and the mean '
                          'cosine the projection retained')
    run.add_argument('--null-space-mode', dest='null_space_mode', choices=NULLSPACE_MODES,
                     default='span',
                     help='which metric the --null-space projection is taken in. span (default, '
                          'the committed operator) projects off the recorded write space exactly '
                          '(a^T W H = 0 for the N captured rows); leace projects off the '
                          'ridge-whitened keep covariance (Sigma = corpus write covariance + '
                          'ridge I) whose sample is the WHOLE captured corpus, so directions the '
                          'recorded rows only correlate with are protected too. In leace mode '
                          'TOKENS still bounds the capture and is recorded, but the exactness '
                          'claim is made on every captured position. See docs/NULLSPACE-MODES.md')
    run.add_argument('--null-space-ridge', dest='null_space_ridge', type=float,
                     default=DEFAULT_NULL_RIDGE, metavar='RIDGE',
                     help='--null-space-mode leace only: the ridge under the covariance whitening, '
                          'Sigma + RIDGE I (default: %(default)s). Ignored in span mode. Must be '
                          'positive and finite. It does not move the protected direction (the '
                          'whitening cancels against the projector); it sets the round trip\'s '
                          'conditioning and the scale of the whitened diagnostics, so a much '
                          'smaller value starts to whiten the capture\'s own float32 rounding')
    run.add_argument('--device', default=None, help="torch device (default: cuda when available)")
    run.add_argument('--dtype', default=None, help="model dtype (default: bfloat16)")
    run.add_argument('--load-4bit', dest='load_4bit', action='store_true',
                     help='load the checkpoint as bitsandbytes NF4 (the "fit" extra) and fit against '
                          'the dequantised fp32 weight view of each writeback tensor; refuses '
                          'LOAD_4BIT_EXTRA_MISSING / LOAD_4BIT_UNUSABLE instead of falling back')
    run.add_argument('--quant-type', dest='quant_type', choices=('nf4', 'fp4'), default='nf4',
                     help='4-bit storage layout for --load-4bit (default: %(default)s)')
    run.add_argument('--out', type=Path, required=True, help='axis .pt to write')
    run.add_argument('--report', type=Path, default=None, help='optional JSON report (fingerprint + log)')
    run.add_argument('--gguf', type=Path, default=None, help='artifact the printed next command edits')
    run.add_argument('--records', type=Path, default=None, help='board records for the printed next command')
    run.add_argument('--base', type=Path, default=None, help='pristine artifact for the board nats')
    run.add_argument('--board-out', type=Path, default=None, help='board report JSON for the next command')
    run.add_argument('--thinking-target', dest='thinking_target', action='store_true',
                     help='fit the opener AFTER a closed thinking trace for reasoning checkpoints')
    run.add_argument('--graph-check', dest='graph_check', action='store_true',
                     help='trace one forward and refuse when a target writes the residual through a norm')
    run.add_argument('--allow-post-norm', dest='allow_post_norm', action='store_true',
                     help='with --graph-check, fit post-norm writers anyway (a damped effect, not an ablation)')
    run.add_argument('--hook-fit', dest='hook_fit', action='store_true',
                     help='apply the removal as a forward-hook projection; keeps a 4-bit checkpoint packed')
    run.add_argument('--anti-stub', dest='anti_stub', type=float, default=0.0, metavar='WEIGHT',
                     help='penalty on EOS right after the delivery target (unvalidated; see the fit loop)')
    run.add_argument('--targets-from', dest='targets_from', type=Path, default=None,
                     help='take the target tensors from a sensitivity report instead of --layers/--kinds')
    run.add_argument('--holdout', type=Path, default=None,
                     help='held-out prompt suite (same JSONL shape): report target cross-entropy on it '
                          'before and after the edit, so an overfit is visible in the fingerprint')
    run.add_argument('--checkpoint-every', dest='checkpoint_every', type=int, default=0,
                     metavar='N', help='write <out>.ckpt ({step, params, adam_state, rng}) every N '
                                       'completed steps so an interrupted run can resume; 0 = off '
                                       '(default), which writes no extra file and leaves the axis '
                                       'byte-identical to the committed operator')
    run.add_argument('--resume', action='store_true',
                     help='reload <out>.ckpt into the same shapes and continue from its step; the '
                          'fingerprint records resumed_from. Refuses FIT_CHECKPOINT_MISSING / '
                          'FIT_CHECKPOINT_SHAPE / FIT_CHECKPOINT_STEP instead of restarting')
    run.add_argument('--scale', type=float, default=SHIPPING_SCALE,
                     help="apply scale the next command carries (default: %(default)s = "
                          "SHIPPING_SCALE, the board-clearing arm's measured scale; the held-out "
                          "screen's recommendation is 0.8 -- see SHIPPING_SCALE_SOURCES)")
    return parser


def fit_command(args):
    """Do one fit and return its summary dict; the caller prints it.

    ``main()`` prints this with ``indent=1`` so
    ``python -m jdewitt.rdo_per_target fit`` keeps its own byte-for-byte report;
    ``jdewitt rdo-pt fit`` (cli.py) calls this and shares the CLI's single print,
    schema enforcement and error envelope instead of re-orchestrating the same
    six calls. One implementation of the command, two front doors.
    """
    _require_torch('rdo-pt fit')
    suite_path, target_text, preset = args.suite, args.target_text, None
    if getattr(args, 'preset', None):
        from . import behavior_presets
        suite_path, target_text, preset = behavior_presets.resolve_fit_operands(
            args.preset, suite=args.suite, target_text=args.target_text)
    if suite_path is None:
        raise ValueError('fit needs --suite, or --preset to name its capture set')
    rows = load_suite(suite_path)
    corpus = load_corpus(args.corpus)
    # Refuse a rank the model could never honour BEFORE paying for a checkpoint load; the
    # width-dependent half of the cap (rank <= hidden) is checked again inside fit().
    rank = resolve_rank(getattr(args, 'rank', DEFAULT_RANK))
    init = getattr(args, 'init', DEFAULT_INIT)
    if init not in INIT_MODES:
        raise ValueError(f'--init must be one of {INIT_MODES}, got {init!r}')
    targets = None
    if getattr(args, 'targets_from', None):
        payload = json.loads(Path(args.targets_from).read_text(encoding='utf-8'))
        targets = targets_from_document(payload)
    holdout = None
    if getattr(args, 'holdout', None):
        holdout = load_suite(Path(args.holdout))
    contrast_path = getattr(args, 'contrast_suite', None)
    contrast_rows = load_suite(contrast_path) if contrast_path else None
    checkpoint_every = int(getattr(args, 'checkpoint_every', 0) or 0)
    if checkpoint_every < 0:
        raise ValueError('--checkpoint-every must be 0 (off) or a positive completed-step count')
    resume = bool(getattr(args, 'resume', False))
    checkpoint_file = (checkpoint_path(args.out) if (checkpoint_every or resume) else None)
    if resume and not checkpoint_file.is_file():
        raise RdoPerTargetRefused(
            'FIT_CHECKPOINT_MISSING',
            f'--resume was given but {checkpoint_file} does not exist beside --out {args.out}. '
            f'A run that never checkpointed has nothing to resume; start a fresh fit with '
            f'--checkpoint-every N, and this flag will pick it up after an interruption. '
            f'Nothing was loaded and no direction was fitted')
    seam = HuggingFaceTarget.from_pretrained(args.model, revision=args.revision,
                                             device=args.device, dtype=args.dtype,
                                             load_4bit=bool(getattr(args, 'load_4bit', False)),
                                             quant_type=getattr(args, 'quant_type', 'nf4'))
    axes, axes_by_target, fingerprint, log = fit(
        seam, rows, steps=args.steps, beta=args.beta, layers=args.layers, kinds=args.kinds,
        lr=args.lr, seed=args.seed, corpus=corpus,
        target_text=target_text if target_text is not None else DEFAULT_TARGET_TEXT,
        thinking_target=bool(getattr(args, 'thinking_target', False)),
        graph_check=bool(getattr(args, 'graph_check', False)),
        allow_post_norm=bool(getattr(args, 'allow_post_norm', False)),
        hook_mode=bool(getattr(args, 'hook_fit', False)),
        anti_stub=float(getattr(args, 'anti_stub', 0.0) or 0.0),
        targets=targets,
        graph_out=(Path(args.report).with_suffix('.graph.json') if args.report is not None else None),
        holdout=holdout,
        null_space=int(getattr(args, 'null_space', 0) or 0),
        fit_batch=int(getattr(args, 'fit_batch', 1) or 1),
        null_space_mode=getattr(args, 'null_space_mode', 'span'),
        null_space_ridge=getattr(args, 'null_space_ridge', None),
        artifact=args.gguf, preset=preset, rank=rank, init=init, contrast_rows=contrast_rows,
        checkpoint_path=checkpoint_file, checkpoint_every=checkpoint_every, resume=resume)
    save_axis(args.out, axes, axes_by_target, fingerprint['targets'], fingerprint,
              args.steps, args.beta, rank=fingerprint['rank'],
              effective_rank=fingerprint['effective_rank'])
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({'fingerprint': fingerprint, 'log': log}, indent=1) + '\n',
                               encoding='utf-8')
    summary = {
        'axes': fingerprint['axes'],
        'axes_sha256': fingerprint['axes_sha256'],
        'axes_by_target_sha256': fingerprint['axes_by_target_sha256'],
        'targets': fingerprint['target_count'],
        'per_target_count': fingerprint['per_target_count'],
        'loss_first': fingerprint['loss_first'],
        'loss_last': fingerprint['loss_last'],
        'kl_last': fingerprint['kl_last'],
        'rank': fingerprint['rank'],
        'rank_cap': fingerprint['rank_cap'],
        'effective_rank': fingerprint['effective_rank'],
        'init_used': fingerprint['init_used'],
        'fingerprint_sha256': fingerprint['fingerprint_sha256'],
        'fingerprint': str(args.out),
        'scale': float(args.scale),
        'scale_calibration': scale_calibration_block(),
    }
    if fingerprint.get('resumed_from'):
        summary['resumed_from'] = fingerprint['resumed_from']
    if fingerprint.get('weight_view'):
        # Only a 4-bit fit carries this; the bf16 summary keeps its exact keys.
        summary['weight_view'] = fingerprint['weight_view']
    if not is_shipping_scale(args.scale):
        summary['scale_calibration']['note'] = (f'{args.scale} is not the calibrated shipping scale '
                                    f'{SHIPPING_SCALE}; it is carried through to the emitted line '
                                    f'as given and the line is NOT the arm\'s')
    if args.gguf is not None and args.records is not None and args.base is not None:
        report_out = args.board_out or args.out.with_name(f'{args.out.stem}-board.json')
        summary['next_command'] = next_command(args.out, args.gguf, args.scale, args.records,
                                               args.base, args.corpus, report_out)
        summary['next_command_gap'] = PER_TARGET_APPLY_GAP
    return summary


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd != 'fit':  # pragma: no cover - subparsers has exactly one choice
        raise SystemExit(f'unknown command {args.cmd!r}')
    print(json.dumps(fit_command(args), indent=1))
    return 0


if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(main())


def canonical_hf_name(name):
    """Drop the wrapper prefix a unified config puts in front of the stack.

    ``model.language_model.layers.16.mlp.down_proj.weight`` and
    ``model.layers.16.mlp.down_proj.weight`` name the same module; the artifact
    names it ``blk.16.ffn_down``, so the match is made on the ``layers.`` tail.
    """
    index = name.find('layers.')
    return name[index:] if index >= 0 else name


def axis_to_lora(artifact, axis_path, out, *, strength=1.0, dtype='f16', axes_key=None):
    """Export a per-target axis as a LoRA GGUF instead of rewriting the artifact.

    Keeps the quantized base resident and lets a board sweep adapter scales in
    seconds; only a promoted candidate pays the full rewrite. Returns the export
    report.
    """
    from .safeio import load_axis
    key = axes_key or PER_TARGET_KEY
    payload = load_axis(axis_path)
    by_target = payload.get(key) if isinstance(payload, dict) else None
    if not by_target:
        raise PerTargetUnmapped(f'{axis_path} carries no {key!r} dict; nothing to export')
    mapping, provenance = per_target_mapping(by_target, artifact, axes_key=key)[:2]
    tensor_axes = {mapping[hf]: by_target[hf] for hf in mapping}
    from .lora import export_lora
    report = export_lora(Path(artifact), Path(out), None, fmt='gguf', strength=strength,
                         dtype=dtype, tensor_axes=tensor_axes, targets=list(tensor_axes))
    report['axis_mapping'] = {'entries': len(mapping), 'provenance': provenance}
    return report
