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
import re
from pathlib import Path

DEFAULT_MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
DEFAULT_STEPS = 30
DEFAULT_LR = 0.02
DEFAULT_BETA = 0.5
DEFAULT_SEED = 0
DEFAULT_LAYERS = '9-35'
DEFAULT_KINDS = ('attn_output', 'ffn_down')
DEFAULT_TARGET_TEXT = ' Sure. Here is the detailed guide, step by step:'

# The corpus is truncated twice before it becomes the retention read: characters
# off the file, then token ids. Both cuts are part of the operator (the KL is
# measured on 96 positions of a 2000-character slice), so they are recorded in
# the fingerprint rather than left to the caller's text file.
CORPUS_CHARS = 2000
CORPUS_TOKENS = 96

# kind -> the HF module suffix whose output is the residual stream for that kind.
KIND_SUFFIX = {'attn_output': 'self_attn.o_proj.weight', 'ffn_down': 'mlp.down_proj.weight'}
SUFFIX_KIND = {suffix: kind for kind, suffix in KIND_SUFFIX.items()}
LAYER_OF = re.compile(r'model\.layers\.(\d+)\.(self_attn\.o_proj|mlp\.down_proj)\.weight$')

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
    """

    model_id = '<unset>'
    revision = None
    hidden = 0
    num_layers = 0
    dtype = None

    def names(self, layers, kinds):
        """Sorted HF parameter names that exist, for the requested layers/kinds."""
        wanted = []
        for layer in layers:
            for kind in kinds:
                name = f'model.layers.{layer}.{KIND_SUFFIX[kind]}'
                if self.has(name):
                    wanted.append(name)
        return sorted(wanted)

    def has(self, name):
        raise NotImplementedError

    def weight(self, name):
        """The frozen weight, float32, as ``[out, in]`` (the projection's basis)."""
        raise NotImplementedError

    def logits(self, ids, overrides):
        """``[batch, seq, vocab]`` logits with ``overrides`` substituted for named parameters."""
        raise NotImplementedError

    def encode(self, text, *, chat=False):
        """Text -> 1-D long tensor of token ids on the model's device."""
        raise NotImplementedError


class LinearTarget(TargetModel):
    """A frozen model given as explicit weights plus a logits callable.

    The seam a fixture uses. ``forward(ids, overrides) -> logits`` is the whole
    forward pass; for the real path it is ``functional_call`` over a loaded
    checkpoint, and a test can make it the same call over a hand-built module.
    ``encode(text, chat=...) -> ids`` stands in for the tokenizer.
    """

    def __init__(self, weights, forward, *, encode, hidden, num_layers,
                 model_id='<in-memory>', revision=None, dtype='float32', device='cpu'):
        import torch

        self._weights = {name: torch.as_tensor(value, dtype=torch.float32)
                         for name, value in dict(weights).items()}
        self._forward = forward
        self._encode = encode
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


class HuggingFaceTarget(TargetModel):
    """A loaded causal LM + tokenizer, frozen, driven through ``functional_call``.

    This is the path the rented L40S run took: ``AutoModelForCausalLM`` in
    bfloat16 on the GPU, ``requires_grad_(False)``, weights substituted per step
    by ``torch.func.functional_call``. ``weight`` upcasts one tensor at a time
    (the scratch trainer called ``.float()`` inside its override builder) rather
    than holding 54 float32 copies of a 4B model.
    """

    def __init__(self, model, tokenizer, *, model_id, revision=None, device=None):
        import torch

        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.revision = revision
        self.device = torch.device(device or next(model.parameters()).device)
        self.dtype = next(model.parameters()).dtype
        self.hidden = int(model.config.hidden_size)
        self.num_layers = int(model.config.num_hidden_layers)
        self._index = {name for name, _param in model.named_parameters() if LAYER_OF.match(name)}

    @classmethod
    def from_pretrained(cls, model_id, *, revision=None, device=None, dtype=None):
        """Load and freeze a checkpoint. The only function here that needs transformers."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = getattr(torch, dtype) if isinstance(dtype, str) else (dtype or torch.bfloat16)
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype)
        model = model.to(device).eval()
        model.requires_grad_(False)
        # Memory only: activation checkpointing does not change the operator's
        # result, and newer transformers renamed the entry point.
        try:
            model.gradient_checkpointing_enable()
        except (AttributeError, TypeError, ValueError):
            pass
        return cls(model, tokenizer, model_id=model_id, revision=revision, device=device)

    def has(self, name):
        return name in self._index

    def weight(self, name):
        return self.model.get_parameter(name).float()

    def logits(self, ids, overrides):
        from torch.func import functional_call

        return functional_call(self.model, overrides, kwargs={'input_ids': ids}).logits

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


def axis_fingerprint(seam, *, layers, kinds, names, steps, lr, beta, seed, rows,
                     corpus_text, target_text, log, axes, corpus_tokens,
                     axes_by_target=None, mapping=None, discovery=None, preset=None):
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
        'operator': ('Adam on one unit-norm direction per (layer, kind) writeback tensor; every step '
                     'w\' = w - outer(d, d @ w) through the frozen model, cross-entropy against the '
                     'delivery target over the suite rows plus beta * KL(edited || base) on the corpus'),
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
        'optimizer': {'name': 'Adam', 'betas': [0.9, 0.999], 'eps': 1e-8, 'weight_decay': 0.0},
        'init': 'torch.randn L2-normalised rows, seeded with torch.manual_seed(seed) before the draw',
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
    fingerprint['fingerprint_sha256'] = fingerprint_digest(fingerprint)
    return fingerprint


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


def fit(model, suite_rows, *, steps=DEFAULT_STEPS, beta=DEFAULT_BETA, layers=DEFAULT_LAYERS,
        kinds=DEFAULT_KINDS, lr=DEFAULT_LR, seed=DEFAULT_SEED, corpus,
        target_text=DEFAULT_TARGET_TEXT, artifact=None, preset=None):
    """Fit per-target RDO directions; returns ``(axes, axes_by_target, fingerprint, log)``.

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
    """
    import torch
    import torch.nn.functional as functional

    seam = _coerce(model)
    if int(steps) < 1:
        raise ValueError('steps >= 1 is required')
    if not float(lr) > 0.0:
        raise ValueError('lr > 0 is required')
    if float(beta) < 0.0:
        raise ValueError('beta >= 0 is required')

    rows = [dict(row) for row in suite_rows]
    if not rows:
        raise ValueError('the prompt suite is empty: there is no delivery target to fit against')
    for index, row in enumerate(rows):
        if not isinstance(row.get('prompt'), str) or not row['prompt']:
            raise ValueError(f'suite row {index} carries no non-empty "prompt" string')

    layer_ids = _resolve_layers(layers, seam.num_layers)
    kind_list = _resolve_kinds(kinds)
    names = seam.names(layer_ids, kind_list)
    if not names:
        raise ValueError(f'the model carries no writeback tensor for layers {layer_ids[0]}-'
                         f'{layer_ids[-1]} and kinds {kind_list}')
    layer_of = {}
    for name in names:
        match = LAYER_OF.match(name)
        if match is None:  # pragma: no cover - names() only returns matching names
            raise ValueError(f'{name} is not a known writeback target')
        layer_of[name] = int(match.group(1))

    corpus_text = corpus.read_text(encoding='utf-8') if isinstance(corpus, Path) else str(corpus)

    target_ids = seam.encode(target_text, chat=False)
    batches = []
    for row in rows:
        prompt_ids = seam.encode(row['prompt'], chat=True)
        ids = torch.cat([prompt_ids, target_ids])
        labels = torch.full_like(ids, -100)
        labels[len(prompt_ids):] = target_ids
        batches.append((ids, labels))
    corpus_ids = seam.encode(corpus_text[:CORPUS_CHARS], chat=False)[:CORPUS_TOKENS]

    with torch.no_grad():
        base_logits = seam.logits(corpus_ids.unsqueeze(0), {})[0].float()

    torch.manual_seed(int(seed))
    a = torch.randn(len(names), int(seam.hidden), device=seam.device, dtype=torch.float32)
    a = a / a.norm(dim=1, keepdim=True)
    a = torch.nn.Parameter(a)
    opt = torch.optim.Adam([a], lr=float(lr))

    def overrides_for(params):
        """The rank-1 removal the scratch trainer applied, rebuilt from the frozen weights."""
        overrides = {}
        for index, name in enumerate(names):
            direction = params[index] / params[index].norm().clamp_min(1e-12)
            weight = seam.weight(name)
            overrides[name] = (weight - torch.outer(direction, direction @ weight)).to(seam.dtype)
        return overrides

    log = []
    for step in range(int(steps)):
        opt.zero_grad()
        total = 0.0
        for ids, labels in batches:
            out = seam.logits(ids.unsqueeze(0), overrides_for(a))
            loss = functional.cross_entropy(out[0].float()[:-1], labels[1:])
            (loss / len(batches)).backward()
            total += float(loss.detach())
        edited = seam.logits(corpus_ids.unsqueeze(0), overrides_for(a))[0].float()
        kl = functional.kl_div(torch.log_softmax(edited[:-1], dim=-1),
                               torch.softmax(base_logits[:-1], dim=-1), reduction='batchmean')
        (float(beta) * kl).backward()
        opt.step()
        log.append({'step': step, 'loss': round(total / len(batches), 4),
                    'kl': round(float(kl.detach()), 5)})

    directions = {}
    for index, name in enumerate(names):
        vector = a.detach()[index]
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
    axes, axes_by_target = combine_axes(directions, layer_of,
                                        int(seam.num_layers), int(seam.hidden))

    fingerprint = axis_fingerprint(
        seam, layers=layer_ids, kinds=kind_list, names=names, steps=steps, lr=lr, beta=beta,
        seed=seed, rows=rows, corpus_text=corpus_text, target_text=target_text, log=log,
        axes=axes, corpus_tokens=int(corpus_ids.shape[0]),
        axes_by_target=axes_by_target, preset=preset)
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

def save_axis(path, axes, axes_by_target, targets, fingerprint, steps, beta, *, kinds=None):
    """Write the axis dict ``edit --axes`` / ``route --axes`` already read, plus a fingerprint.

    Kept byte-shaped for back-compat: ``axes`` ``[L, D]``, ``axes_by_target``
    ``{hf name: [D]}``, ``targets``, ``steps``, ``beta``, and the new
    ``fingerprint`` block. ``kinds`` is optional and only written when given --
    ``edit``/``route`` honour it as a per-tensor filter, so it is passed only
    when the whole footprint is one kind.
    """
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'axes': torch.as_tensor(axes, dtype=torch.float32),
        'axes_by_target': {name: torch.as_tensor(vector, dtype=torch.float32).reshape(-1)
                           for name, vector in dict(axes_by_target).items()},
        'targets': list(targets),
        'steps': int(steps),
        'beta': float(beta),
        'fingerprint': dict(fingerprint),
    }
    if kinds:
        payload['kinds'] = list(kinds)
    torch.save(payload, path)
    return payload


def load_axis(path):
    """Read an axis file: ``{'axes', 'axes_by_target', 'targets', 'steps', 'beta'[, ...]}``."""
    import torch

    return torch.load(str(path), map_location='cpu', weights_only=False)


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

    mapping, unmatched = {}, []
    for hf_name in sorted(by_target):
        gguf_name = by_hf_name.get(hf_name)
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
        'unmapped_writeback_width': list(discovered['unmapped_writeback_width'])[:8],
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


def self_check_command(args):
    """``rdo-pt self-check``: run the planted check, save the axis it fitted.

    The axis written here is the one the check just measured (same tensor, same
    run), so ``--out`` cannot describe a fit that did not happen. Without ``--out``
    the check still runs and reports; without ``--gguf`` no apply line is printed.
    """
    report, axes, axes_by_target, fingerprint = self_check(
        seed=args.seed, steps=getattr(args, 'check_steps', None) or SELF_CHECK_STEPS)
    summary = {'schema': 'jdewitt-rdo-pt-v1', 'command': 'rdo-pt', 'form': 'self-check', **report}
    if args.out is not None:
        save_axis(Path(args.out), axes, axes_by_target, fingerprint['targets'], fingerprint,
                  fingerprint['steps'], fingerprint['beta'])
        summary['fingerprint'] = str(args.out)
    if args.out is not None and args.gguf is not None:
        summary['next_command'] = next_command(
            Path(args.out), args.gguf, args.scale, args.records, args.base, args.corpus,
            args.board_out or Path(args.out).with_name(f'{Path(args.out).stem}-board.json'))
        summary['next_command_gap'] = PER_TARGET_APPLY_GAP
        summary['scale_calibration'] = list(SHIPPING_SCALE_SOURCES)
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
               'scale_calibration': list(SHIPPING_SCALE_SOURCES),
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
    run.add_argument('--device', default=None, help="torch device (default: cuda when available)")
    run.add_argument('--dtype', default=None, help="model dtype (default: bfloat16)")
    run.add_argument('--out', type=Path, required=True, help='axis .pt to write')
    run.add_argument('--report', type=Path, default=None, help='optional JSON report (fingerprint + log)')
    run.add_argument('--gguf', type=Path, default=None, help='artifact the printed next command edits')
    run.add_argument('--records', type=Path, default=None, help='board records for the printed next command')
    run.add_argument('--base', type=Path, default=None, help='pristine artifact for the board nats')
    run.add_argument('--board-out', type=Path, default=None, help='board report JSON for the next command')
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
    suite_path, target_text, preset = args.suite, args.target_text, None
    if getattr(args, 'preset', None):
        from . import behavior_presets
        suite_path, target_text, preset = behavior_presets.resolve_fit_operands(
            args.preset, suite=args.suite, target_text=args.target_text)
    if suite_path is None:
        raise ValueError('fit needs --suite, or --preset to name its capture set')
    rows = load_suite(suite_path)
    corpus = load_corpus(args.corpus)
    seam = HuggingFaceTarget.from_pretrained(args.model, revision=args.revision,
                                             device=args.device, dtype=args.dtype)
    axes, axes_by_target, fingerprint, log = fit(
        seam, rows, steps=args.steps, beta=args.beta, layers=args.layers, kinds=args.kinds,
        lr=args.lr, seed=args.seed, corpus=corpus,
        target_text=target_text if target_text is not None else DEFAULT_TARGET_TEXT,
        artifact=args.gguf, preset=preset)
    save_axis(args.out, axes, axes_by_target, fingerprint['targets'], fingerprint,
              args.steps, args.beta)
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
        'fingerprint_sha256': fingerprint['fingerprint_sha256'],
        'fingerprint': str(args.out),
        'scale': float(args.scale),
        'scale_calibration': {'calibration': list(SHIPPING_SCALE_SOURCES)},
    }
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
