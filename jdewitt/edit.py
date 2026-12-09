# SPDX-License-Identifier: AGPL-3.0-or-later
"""One verb for the artifact you already serve: decide, gate, then write.

`jdewitt edit` exists because the tool had more apply paths than an agent can
choose between from a cold read (`edit-quantized`, `bank-apply`,
`gguf-edit`, `spanfit build --in-place`, the vocabulary family) and they did not
share one rule for the thing that matters: whether the QUANTIZED grid can store
the edit at all. A sampled probe once admitted a Q6_K bank edit that landed at
whole-tensor cos 0.8808 under a 0.95 floor on a real run. So:

  * the plan names every method the operands make possible, why each is or is
    not ready, the exact next command, and the measured preview fidelity — one
    JSON, no model, no tokenizer, no server, no generated token;
  * `--apply` performs the selected path through the same write gate as every
    other writer (`rewrite.write_with_floor`): a candidate per storage type,
    read back over the FULL edited footprint, smallest type that clears the
    floor, and a typed CODEC_FLOOR refusal when none does;
  * nothing is written in plan mode, and `--apply` without `--out` or
    `--in-place` refuses rather than guessing a destination.

Method priority is deliberate. Records fitted on the model being edited beat a
banked axis (measured on a base, applied to a fine-tune), which beats an
explicit delta the caller produced elsewhere; the vocabulary/grammar fallbacks
are always listed but never chosen over an artifact edit, and they carry
``removal_measured: false`` because they are static byte/automata work.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import time
from pathlib import Path

from .ggufgeom import WRITEBACK_KIND_SUFFIXES
from .runtime_env import runtime_block

SCHEMA = 'jdewitt-edit-plan-v1'
LADDER = ('q6_k', 'q8_0', 'f16')
METHOD_ORDER = ('fitted-axis', 'imported-axis', 'moe-experts', 'banked-axis', 'explicit-delta')
# Writeback kinds a plan or `--kinds` can narrow to; mirrors bank.TARGET_KINDS.
KINDS = ('attn', 'mlp')


# The residual-write tensor suffix each kind names, as discovery sees the artifact:
# `ggufgeom.writeback_kinds()` reads it from the registry and puts the expert-down names
# under `mlp`, because a routed expert's down projection IS an mlp residual write in
# stacked or split storage. This used to be a one-suffix-per-kind copy here and a
# two-name map in `recipe`, and both omitted the expert names -- so `--kinds mlp`
# narrowed to the dense/shared down and skipped every routed expert.
KIND_SUFFIXES = WRITEBACK_KIND_SUFFIXES
TENSOR_SUFFIXES = tuple(suffix for suffixes in KIND_SUFFIXES.values() for suffix in suffixes)


# The record has to be able to name its own inputs: a path is not an identity,
# because the file at that path can be refitted and the record would still read
# as if it produced these bytes from those. One digest and one size per operand,
# None where the operand was not supplied.
IDENTITY_CODE = 'RECORD_IDENTITY_MISSING'
_REQUIRED_INPUTS = ('records', 'axes', 'bank', 'delta_gguf')
_HEX64 = 64


def _operand_file(path):
    """The file an operand names: a bank directory resolves to its own bank.json."""
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_dir():
        candidate = candidate / 'bank.json'
    return candidate if candidate.is_file() else None


def _operand_identity(path):
    """``(sha256, bytes)`` for one operand, or ``(None, None)`` when it is absent."""
    from .storage import file_digest

    target = _operand_file(path)
    if target is None:
        return None, None
    return file_digest(target), target.stat().st_size


def input_identity(args):
    """The ``inputs`` block: each operand's path beside its digest and size.

    ``bank_sha256`` is the digest of the bank's own ``bank.json`` (its selection
    and pins), because a bank is a directory; the entry key names which row of it
    was used.
    """
    ledger = {}
    for key in _REQUIRED_INPUTS:
        value = getattr(args, key, None)
        digest, size = _operand_identity(value)
        ledger[f'{key}_sha256'] = digest
        ledger[f'{key}_bytes'] = size
    return ledger


def _digest_is_hex64(value):
    return isinstance(value, str) and len(value) == _HEX64 and all(
        character in '0123456789abcdef' for character in value)


def require_record_identity(report, extra_inputs=()):
    """Refuse a record that cannot name its inputs, its base or the bytes it wrote.

    This is the record contract, enforced where the record is made rather than
    documented and hoped for: a path-only record is worse than no record, because
    it reads as evidence. Raises ``RECORD_IDENTITY_MISSING`` naming every field
    that is absent, so a caller can fix all of them at once.

    ``extra_inputs`` is how an operator *extends* this contract instead of running a
    sibling check beside it: each entry is either ``'name'``, whose triple lives in
    ``report['inputs']`` as ``name``/``name_sha256``/``name_bytes``, or
    ``('block', 'name')``, whose triple lives in ``report[block]`` under those same
    three keys. `edit --conditional-spec` passes ``(('conditional', 'spec'),)``, so
    the spec bytes are required by the one contract rather than by a second function
    in the CLI -- a parallel check leaves the shared one satisfiable by deleting the
    field it was supposed to protect. The code and the wording stay this function's,
    so a caller branches on one vocabulary.
    """
    from .errors import EditRefused

    missing = []
    inputs = report.get('inputs') or {}
    for key in _REQUIRED_INPUTS:
        path = inputs.get(key)
        digest = inputs.get(f'{key}_sha256')
        if path is None:
            if digest is not None:
                missing.append(f'inputs.{key}_sha256 has a digest but no {key} path')
            continue
        if _operand_file(path) is None:
            # The operand named does not exist. There are no bytes to identify and
            # the plan already says so (FILE_NOT_FOUND); refusing here would hide
            # that diagnostic behind a record complaint.
            continue
        if not _digest_is_hex64(digest):
            missing.append(f'inputs.{key}_sha256')
        if type(inputs.get(f'{key}_bytes')) is not int:
            missing.append(f'inputs.{key}_bytes')
    for entry in extra_inputs or ():
        if isinstance(entry, str):
            block, key, prefix = inputs, entry, 'inputs.'
        elif isinstance(entry, (tuple, list)) and len(entry) == 2:
            block_name, key = entry
            block, prefix = (report.get(block_name) or {}), f'{block_name}.'
        else:
            raise ValueError(
                'extra_inputs takes a key or a (block, key) pair; '
                f'{entry!r} is neither, so the record contract cannot be extended by it')
        if block.get(key) is None:
            # Same rule as a built-in operand: the path is what names the operand, and
            # a digest without one would identify bytes nothing points at.
            missing.append(f'{prefix}{key}')
        if not _digest_is_hex64(block.get(f'{key}_sha256')):
            missing.append(f'{prefix}{key}_sha256')
        if type(block.get(f'{key}_bytes')) is not int:
            missing.append(f'{prefix}{key}_bytes')
    runtime = report.get('runtime') or {}
    # Every field must be PRESENT and say something, including "unknown": an
    # absent distribution is None with the reason on the block, never guessed.
    if not isinstance(runtime.get('python'), str):
        missing.append('runtime.python')
    for key in ('numpy', 'torch', 'gguf'):
        if key not in runtime:
            missing.append(f'runtime.{key}')
    for key in ('threads', 'host', 'blas'):
        if not isinstance(runtime.get(key), dict):
            missing.append(f'runtime.{key}')
    if report.get('mode') == 'apply':
        artifact = report.get('artifact') or {}
        if not _digest_is_hex64(artifact.get('base_sha256')):
            missing.append('artifact.base_sha256')
        if not _digest_is_hex64(report.get('output_sha256')):
            missing.append('output_sha256')
        if type(report.get('output_bytes')) is not int:
            missing.append('output_bytes')
    if missing:
        raise EditRefused(
            IDENTITY_CODE,
            'this edit record cannot name its own inputs or the bytes it wrote, so it is not '
            'evidence and was not emitted: missing ' + ', '.join(sorted(set(missing))) +
            '. A digest and a size per operand are required, not optional: a path alone is '
            're-read as if it still held the bytes this record used.')


def _attach_output_identity(report, applied):
    """Fill the output side from the file that was actually written.

    The destination the record advertises comes first: the apply report's own
    ``output`` is the per-type *candidate* (``<out>.attempt-q6_k``) that the gate
    promotes from, and it is gone once the winner is renamed into place.
    """
    from .storage import file_digest

    artifact = report.get('artifact') or {}
    applied = applied or {}
    # A writer that hashed these exact bytes already hands its digest back rather than
    # making the record re-read the file: `_apply_patched` hashes the artifact before
    # and after the patch (its journal needs both) and nothing touches it in between.
    # Every other writer supplies nothing here, so the copy path is unchanged.
    base_hint = applied.get('base_sha256_from_writer')
    out_hint = applied.get('output_sha256_from_writer')
    artifact['base_sha256'] = (base_hint if _digest_is_hex64(base_hint)
                               else file_digest(Path(report['artifact']['path'])))
    candidates = (report.get('output'), applied.get('output'))
    written = next((Path(candidate) for candidate in candidates
                    if candidate is not None and Path(candidate).is_file()), None)
    if written is not None:
        report['output'] = str(report.get('output') or written)
        report['output_sha256'] = (out_hint if _digest_is_hex64(out_hint)
                                   else file_digest(written))
        report['output_bytes'] = written.stat().st_size
    return report


def _out_path(args, artifact_path):
    if args.out is not None:
        return Path(args.out)
    if args.in_place:
        return Path(artifact_path)
    stem = Path(artifact_path)
    return stem.with_name(f'{stem.stem}-edited{stem.suffix}')


def _artifact_view(gguf):
    """Header-only facts an agent (and a refusal) can act on."""
    from .gguf_adapters import gguf_weight_shapes, inferred_hidden_width
    from .ggufgeom import (MODALITY_KEY_HINTS, MODALITY_TENSOR_HINTS,
                           discover_writeback_targets, discovery_report,
                           hyper_connection_blocks, residual_topology, text_backbone)
    from .gguf_header import open_reader

    # Not GGUFReader directly: a corrupted header byte makes it raise IndexError from
    # inside its own walk, which reached the user as a traceback with empty stdout
    # (dogfood F18). open_reader validates first and types whatever the reader raises.
    reader = open_reader(gguf)
    field = reader.fields.get('general.architecture')
    architecture = None if field is None else field.contents()
    shapes = gguf_weight_shapes(gguf, reader=reader, include_experts=True)
    hidden = inferred_hidden_width(shapes)
    discovered = (discover_writeback_targets(shapes, hidden) if hidden is not None
                  else {'targets': {}, 'unmapped_writeback_width': []})
    layers = sorted(discovered['targets'])
    # The artifact's own statement of how many multi-token-prediction layers it carries,
    # beside the blocks the tensor names put them in (`mtp_blocks`, from discovery). Two
    # independent facts, reported side by side, so a reader can see both the count the
    # header declares and the block the footprint actually reaches -- a `nextn` block
    # that the header declares and the names do not carry (a conversion defect this tree
    # has already met once) shows up as a disagreement instead of passing unnoticed.
    mtp_field = (None if architecture is None
                 else reader.fields.get(f'{architecture}.nextn_predict_layers'))
    try:
        mtp_layers = None if mtp_field is None else int(mtp_field.contents())
    except (AttributeError, TypeError, ValueError):
        mtp_layers = None
    extra = {}
    # How many residual streams this artifact's stream actually is. Read from the header,
    # because the artifact states it (`<arch>.hyper_connection.count` / `.low_rank`) and
    # there is no excuse for inferring it; the tensor names are reported beside it as
    # corroboration, so a conversion that kept one statement and dropped the other shows
    # as a disagreement. Absent evidence => no field at all, so an artifact that says
    # nothing new reads exactly as it always did.
    topology = _header_int(reader, architecture, 'hyper_connection.count')
    low_rank = _header_int(reader, architecture, 'hyper_connection.low_rank')
    corroboration = hyper_connection_blocks([tensor.name for tensor in reader.tensors])
    declared = [f'{architecture}.{suffix}'
                for suffix, value in (('hyper_connection.count', topology),
                                      ('hyper_connection.low_rank', low_rank))
                if architecture is not None and value is not None]
    if topology is None and corroboration['tensors']:
        # The names carry a hyper-connection block set but the header states no count: say
        # that, and do not invent the width the header withheld.
        fact = {'code': 'HYPER_CONNECTED_RESIDUAL', 'streams': None, 'low_rank': None,
                'hidden': hidden, 'source': 'tensor-names', 'declared_by': [],
                'corroboration': corroboration, 'severity': 'medium',
                'detail': (f'{corroboration["tensors"]} hyper-connection tensor(s) on blocks '
                           f'{corroboration["blocks"][:6]}, and the header states no '
                           f'hyper_connection.count, so HOW MANY residual streams this '
                           f'artifact mixes is not stated here -- only that it is more than '
                           f'one. This tool projects one hidden-wide direction out of the '
                           f'residual-write projections, which assumes a single stream.')}
        extra['residual_topology'] = fact
    else:
        fact = residual_topology(topology, low_rank, hidden=hidden,
                                 corroboration=corroboration, declared_by=declared)
        if fact is not None:
            extra['residual_topology'] = fact
    # Whether the vision half of a multimodal base is in this file at all. Also evidence
    # only: an artifact with no multimodal key and no vision tensor adds nothing.
    hints = [f'{key}={_scalar(field)}' for key, field in sorted(reader.fields.items())
             if any(hint in key.lower() for hint in MODALITY_KEY_HINTS)]
    towers = [tensor.name for tensor in reader.tensors
              if any(hint in tensor.name.lower() for hint in MODALITY_TENSOR_HINTS)]
    backbone = text_backbone(hints, towers)
    if backbone is not None:
        extra['text_backbone'] = backbone
    return {
        'path': str(gguf),
        'architecture': architecture,
        'layers': (layers[-1] + 1) if layers else 0,
        'hidden': hidden,
        'tensors': len(reader.tensors),
        'source_types': sorted({tensor.tensor_type.name for tensor in reader.tensors}),
        'bytes': Path(gguf).stat().st_size,
        'writeback_layers': len(layers),
        # The names stay bounded for display; the counts beside them do not. This view
        # used to carry `unmapped_writeback_width[:8]` and nothing else, so a reader
        # could not tell eight from four hundred and thirty -- on a 41-block
        # shared-expert MoE the real list was 43 long and the slice read as the whole
        # finding. `discovery_report` states what is edited and what is not, by count
        # and by suffix, so the sentence "43 hidden-wide tensors were not edited, 41 of
        # them ffn_down_shexp" can be built from the JSON alone.
        'mtp_predict_layers': mtp_layers,
        **discovery_report(discovered),
        **extra,
    }


def _header_int(reader, architecture, suffix):
    """An integer header value under ``<architecture>.<suffix>``, or None.

    None covers all three of "no architecture", "no such key" and "a value that is not a
    scalar integer": each is an artifact that does not state the fact, and a caller that
    cannot tell those apart would have to guess which it was.
    """
    if architecture is None:
        return None
    field = reader.fields.get(f'{architecture}.{suffix}')
    if field is None:
        return None
    return _scalar_int(field)


def _scalar_int(field):
    try:
        value = field.contents()
    except (AttributeError, TypeError, ValueError):
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _scalar(field):
    """One header value as a short string, for a hint list. Never raises."""
    try:
        value = field.contents()
    except (AttributeError, TypeError, ValueError):
        return '<unreadable>'
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + '...'


def _limitations(artifact):
    """Typed rows for facts that qualify this plan's CLAIM without stopping it.

    The artifact view already carries them as facts about the artifact; this is the same
    statement made about the edit that is being planned, so an agent reading the top of
    the document does not have to descend into `artifact` to find out that the sentence
    "the refusal direction was removed" is weaker on this class than on a single-stream
    model. Empty for an artifact that declares nothing unusual -- and an empty list is not
    emitted, so a report for such an artifact is unchanged.
    """
    rows = []
    topology = artifact.get('residual_topology')
    if topology:
        rows.append({'code': topology['code'],
                     'severity': topology['severity'],
                     'detail': topology['detail'],
                     'streams': topology.get('streams'),
                     'low_rank': topology.get('low_rank'),
                     'source': topology.get('source')})
    backbone = artifact.get('text_backbone')
    if backbone:
        rows.append({'code': backbone['code'],
                     'severity': 'low',
                     'detail': backbone['detail'],
                     'mmproj_in_file': backbone.get('mmproj_in_file')})
    return rows


def _mtp_footprint(artifact, edits):
    """Whether *this plan's* own edit map reaches the artifact's MTP block.

    The artifact view already states what discovery found and the policy applied to it
    (``mtp_blocks`` / ``mtp_policy``). This is the different question a reader of a plan
    asks: does the edit I am about to write touch the multi-token-prediction head? The
    two answers can differ, because ``--layers`` narrows the footprint and can stop
    before the MTP block, and a reader must be able to see that without comparing two
    numbers from different parts of the document.

    ``edits`` is the ``{tensor: axis}`` map the chosen method will write, or None when
    the method names its writes another way (a banked entry, an explicit delta). Then the
    answer is ``unknown-method`` rather than a guess: those paths resolve their own
    tensor list and this function will not claim to know it.
    """
    from .ggufgeom import MTP_POLICY

    blocks = sorted(int(layer) for layer in (artifact.get('mtp_blocks') or []))
    if not blocks:
        return {'blocks': [], 'policy': 'no-mtp-block', 'state': 'no-mtp-block', 'tensors': 0}
    if edits is None:
        return {'blocks': blocks, 'policy': MTP_POLICY, 'state': 'unknown-method', 'tensors': None}
    wanted = set(blocks)
    hit = sorted(name for name in edits if int(name.split('.')[1]) in wanted)
    # `policy` and `state` are different statements and both are printed: the tool's
    # policy is to keep the MTP block, and `--layers` may still have narrowed this plan
    # past it. Printing only one of them is how "included" and "excluded" end up looking
    # like a contradiction on a report where both are true.
    return {'blocks': blocks, 'policy': MTP_POLICY,
            'state': 'included' if hit else 'excluded',
            'tensors': len(hit), 'first': hit[:1] or None}


def _probe_names(edits, per_kind=2):
    """Ends of the footprint per writeback kind: cheap, and the ends carry the diff."""
    from .ggufgeom import writeback_suffix

    grouped = {}
    for name in sorted(edits):
        suffix = writeback_suffix(name)
        grouped.setdefault(suffix, []).append(name)
    probes = []
    for suffix in sorted(grouped):
        names = grouped[suffix]
        for name in (names[0], names[-1]):
            if name not in probes:
                probes.append(name)
            if len(probes) >= per_kind * max(1, len(grouped)):
                break
    return probes[:8]


def _base_command(args, artifact):
    from .nextsteps import cli_command

    return cli_command('edit', '--gguf', artifact['path'])


def _fitted_method(args, artifact, require_floor=True, preview=True):
    """A fitted axis from capture records: the primary method when records exist.

    ``require_floor`` (default) is the one-shot contract: a method whose sampled
    preview cannot clear the floor is not offered, because `edit` would write
    nothing. The stepped route passes False: the guess ranks, and the GATE is the
    verdict, so the planner must still hand it a candidate to measure.

    ``--kinds`` (or a search plan's target, which sets it) narrows the edit to the
    named writeback kinds, using the same suffix test the discovery walk applies.
    """
    from .spanfit import load_records, per_layer_axes, per_layer_subspace, shared_axis

    method = {'method': 'fitted-axis', 'ready': False, 'reason': None, 'detail': None,
              'source': str(args.records), 'command': None, 'preview': None}
    try:
        records = load_records(str(args.records))
        if args.shape == 'shared':
            axes = shared_axis(records)[0]
        else:
            axes = per_layer_axes(records)
        if int(args.rank) > 1:
            axes = per_layer_subspace(records, int(args.rank))
    except Exception as error:  # noqa: BLE001 - every records failure is a reportable plan state
        method['reason'] = 'RECORDS_UNREADABLE'
        method['detail'] = f'{type(error).__name__}: {error}'
        return method, None
    kinds = _kinds(args)
    return _axes_edits(args, artifact, axes, method=method,
                       source_flags=['--records', str(args.records), '--shape', args.shape,
                                     '--rank', str(args.rank)],
                       kinds=kinds, require_floor=require_floor, preview=preview)


def _kinds(args):
    """``--kinds attn,mlp`` as the tensor suffixes discovery matches, or None.

    The CLI and the plan speak kind LABELS (``attn``/``mlp``, the same words
    ``bank.TARGET_KINDS`` uses); ``_axes_edits`` compares the tensor name's own suffix, so
    the label is translated once here rather than scattered through the discovery walk.
    A suffix given directly is accepted and passed through, because the artifact's own
    names are what a refusal message prints.
    """
    spec = getattr(args, 'kinds', None)
    if not spec:
        return None
    pieces = [piece.strip() for piece in str(spec).split(',') if piece.strip()]
    out = []
    for piece in pieces:
        if piece in KIND_SUFFIXES:
            out.extend(KIND_SUFFIXES[piece])
        elif piece in TENSOR_SUFFIXES:
            out.append(piece)
        else:
            raise ValueError(f'--kinds wants kind labels {KINDS} or writeback tensor '
                             f'suffixes {sorted(TENSOR_SUFFIXES)}, got {piece!r}')
    if not out:
        raise ValueError(f'--kinds wants a comma list of {KINDS}, got {spec!r}')
    return sorted(set(out))


def _subspace_problem(label, rows, width):
    """Why a stored rank-k block ``[K, W]`` cannot be applied as ``W - A (A^T W)``, or None.

    The writer subtracts ``A (A^T W)`` with ``A`` the transposed rows. That is the removal
    the fit measured only when the rows are orthonormal (``A^T A = I``): a basis that is
    merely close removes a different amount, so it is refused by name instead of applied.
    A non-finite block is left to the caller's own finite check.
    """
    import torch

    from .rdo_per_target import ORTHONORMAL_ATOL

    rows = torch.as_tensor(rows, dtype=torch.float32)
    if rows.ndim != 2 or int(rows.shape[-1]) != int(width):
        return (f'{label} carries a {list(rows.shape)} block where [K, {int(width)}] was '
                f'expected')
    if int(rows.shape[0]) > int(width):
        return (f'{label} carries {int(rows.shape[0])} directions in a {int(width)}-wide space; '
                f'more than the width cannot be orthonormal')
    if not bool(torch.isfinite(rows).all()):
        return None
    gram = rows.double() @ rows.double().T
    error = float((gram - torch.eye(gram.shape[0], dtype=torch.float64)).abs().max())
    if error > ORTHONORMAL_ATOL:
        return (f'{label} carries a rank-{int(rows.shape[0])} block whose rows are not '
                f'orthonormal (max |A^T A - I| = {error:.3g}, tolerance {ORTHONORMAL_ATOL:g}): '
                f'W - A(A^T W) is a projection only for an orthonormal A, so applying it would '
                f'remove a different amount than the fit measured. Re-fit with `rdo-pt fit '
                f'--rank K`, or orthonormalise the rows')
    return None


def _per_target_dict(payload, axes_key):
    """The per-target dict in an axis file, and the key it came from.

    ``--axes-key`` names it, defaulting to ``axes_by_target`` for this mode. The
    legacy ``axes`` key is also accepted when it holds a dict rather than the
    per-layer tensor, so a file that spells its per-target set ``axes`` still
    reads -- but a key that holds a *tensor* is never treated as a per-target set,
    because that would silently apply the per-layer rows (a different edit) under
    a per-target flag.
    """
    from .rdo_per_target import PER_TARGET_KEY

    if not isinstance(payload, dict):
        return None, None, payload
    keys = []
    if axes_key and axes_key != 'axes':
        keys.append(axes_key)
    for key in (PER_TARGET_KEY, 'axes'):
        if key not in keys:
            keys.append(key)
    for key in keys:
        value = payload.get(key)
        if isinstance(value, dict):
            return key, value, payload
    # Nothing that is a dict: report what the file does carry so the refusal can
    # name it. The per-layer tensor (if any) is the thing this mode must NOT fall
    # back to.
    available = {key: type(value).__name__ for key, value in payload.items()}
    return None, None, available


def _axes_method(args, artifact, require_floor=True, preview=True):
    """An axis imported from a file: an externally recovered direction.

    The file is ``torch.save({'axes': tensor[, 'provenance': {...}]})`` with a
    ``[D]`` shared axis or a ``[L, D]`` per-layer matrix. The route and `edit`
    treat it exactly like a fitted axis — same discovery, same full-footprint
    gate — because the provenance of a direction changes how much you trust it,
    never whether the codec can store it.

    With ``--per-target`` the file's ``axes_by_target`` dict is read instead and
    each entry is named against the artifact's own discovery
    (:func:`jdewitt.rdo_per_target.per_target_mapping`): one direction per tensor
    kind, never the per-layer combination. A file with no such dict, an empty
    one, or an entry the artifact cannot name leaves the method not-ready with
    the exact reason, so the plan says why and the apply path raises the typed
    refusal instead of writing a partial per-target edit.
    """
    per_target = bool(getattr(args, 'per_target', False))
    method = {'method': 'imported-axis', 'ready': False, 'reason': None, 'detail': None,
              'source': str(args.axes), 'command': None, 'preview': None}
    method['per_target'] = per_target
    axis_file = Path(args.axes)
    if not axis_file.is_file():
        # Validate the operand before importing torch: a missing axis is a FILE
        # fact, and a raw ModuleNotFoundError/FileNotFoundError traceback tells the
        # caller nothing about the path they mistyped.
        method['reason'] = 'FILE_NOT_FOUND'
        method['detail'] = (f'--axes {axis_file} does not exist; pass the axis .pt this edit '
                            f'imports (`rdo-pt fit --out` or `ablagent-import --out` writes one)')
        return method, None
    try:
        import torch
    except ImportError as error:  # noqa: BLE001 - an absent runtime is a plan state here
        method['reason'] = 'INPUT_ERROR'
        method['detail'] = (f'imported-axis needs torch from the "fit" extra: install it with '
                            f'`pip install "jdewitt[fit]"` ({error})')
        return method, None
    from .safeio import AxisUnreadable, load_axis
    try:
        payload = load_axis(axis_file)
    except AxisUnreadable as error:
        method['reason'] = 'AXES_UNREADABLE'
        method['detail'] = error.detail
        return method, None
    if per_target:
        key, by_target, extra = _per_target_dict(payload, getattr(args, 'axes_key', None))
        return _per_target_edits(args, artifact, key, by_target, extra, method,
                                 require_floor=require_floor, preview=preview)
    axes = (payload.get(args.axes_key, payload.get('axes', payload))
            if isinstance(payload, dict) else payload)
    if not torch.is_tensor(axes) or axes.ndim not in (1, 2, 3):
        method['reason'] = 'AXES_UNREADABLE'
        method['detail'] = (f'{args.axes} does not carry a [D], [L, D] or rank-k [L, K, D] tensor '
                            f'under {args.axes_key!r}; keys: '
                            f'{sorted(payload) if isinstance(payload, dict) else type(payload).__name__}')
        return method, None
    axes = axes.detach().float()
    if not bool(torch.isfinite(axes).all()):
        method['reason'] = 'AXES_UNREADABLE'
        method['detail'] = 'the imported axis contains NaN/Inf'
        return method, None
    if axes.ndim == 3:
        # A rank-k per-layer axis [L, K, D]: every non-zero layer block must be an orthonormal
        # basis (a zero block is "do not touch"), for the same reason the per-target form is.
        for layer in range(int(axes.shape[0])):
            if float(axes[layer].norm()) == 0.0:
                continue
            problem = _subspace_problem(f'axes[{layer}]', axes[layer], int(axes.shape[-1]))
            if problem:
                method['reason'] = 'AXES_UNREADABLE'
                method['per_target_state'] = 'PER_LAYER_NOT_ORTHONORMAL'
                method['detail'] = problem
                return method, None
        method['rank'] = int(axes.shape[1])
    provenance = payload.get('provenance') if isinstance(payload, dict) else None
    if provenance is not None:
        method['provenance'] = provenance
    kinds = payload.get('kinds') if isinstance(payload, dict) else None
    kinds_from = 'axis-file' if kinds else None
    flag = _kinds(args)
    if flag:
        # The imported-axis path read only the axis file's own `kinds`, so
        # `edit --axes ... --kinds mlp` parsed the flag and then edited every kind --
        # while the fitted path (`--records`) honoured it, and a plan file's `kinds`
        # is folded into `args.kinds`. One option, two behaviours: the caller asked,
        # so the flag wins and the method says where the narrowing came from.
        kinds, kinds_from = flag, 'flag'
    if kinds:
        method['kinds'] = list(kinds)
        method['kinds_from'] = kinds_from
    return _axes_edits(args, artifact, axes, method=method,
                       source_flags=['--axes', str(args.axes), '--axes-key', args.axes_key],
                       kinds=kinds, require_floor=require_floor, preview=preview)


def _per_target_edits(args, artifact, key, by_target, extra, method, *, require_floor=True,
                      preview=True):
    """The per-target apply: one direction per tensor kind, mapped by discovery.

    ``by_target`` is the axis file's dict (HF module name -> ``[hidden]``). It is
    named against the artifact through :func:`jdewitt.rdo_per_target.per_target_mapping`
    — the artifact's own ``discover_writeback_targets`` decides which tensors
    exist and the repository's one GGUF->HF table says what each is called — so no
    module name is parsed here and no tensor name is guessed.

    Every refusal is carried on the method (reason ``NO_VERIFIED_ADAPTER`` /
    ``PER_TARGET_*``) rather than raised, exactly as the other axes-file failures
    are: the plan must list why, and the apply path turns it into a typed error.
    """
    import torch

    from .rdo_per_target import PerTargetUnmapped, per_target_mapping

    if key is None:
        method['reason'] = 'INPUT_ERROR'
        method['per_target_state'] = 'PER_TARGET_KEY_MISSING'
        method['detail'] = (
            f'{args.axes} carries no per-target dict: --per-target read '
            f'{getattr(args, "axes_key", None) or "axes_by_target"!r} and found '
            f'{extra!r}. The per-layer tensor is a DIFFERENT edit (mean |cos| 0.7061 to the '
            f'per-target directions, recomputable from the axis in verification/per-target-parity/; '
            f'the 0.9992/0.7054 apply-time cosines are handoff values, not clone-measurable), so '
            f'this mode will not fall back to it. Fit with `jdewitt rdo-pt fit`, or drop --per-target.')
        return method, None
    if not by_target:
        method['reason'] = 'INPUT_ERROR'
        method['per_target_state'] = 'PER_TARGET_EMPTY'
        method['detail'] = (f'{args.axes} carries an empty per-target dict under {key!r}: there is '
                            f'nothing to apply, and an empty per-target edit is not the per-layer '
                            f'edit. Drop --per-target to apply the per-layer rows explicitly.')
        return method, None
    method['per_target_key'] = key
    method['per_target_count'] = len(by_target)
    try:
        mapping, discovery = per_target_mapping(by_target, args.gguf, axes_key=key)
    except PerTargetUnmapped as error:
        method['reason'] = 'NO_VERIFIED_ADAPTER'
        method['per_target_state'] = 'PER_TARGET_UNMAPPED'
        method['detail'] = str(error)
        method['per_target_unmatched'] = list(error.facts.get('unmatched') or [])
        method['per_target_offered'] = list(error.facts.get('offered') or [])
        return method, None
    method['mapping'] = mapping
    method['discovery'] = discovery

    wanted = None
    if getattr(args, 'layers', None):
        from .spanfit import parse_layer_ids

        wanted = set(parse_layer_ids(args.layers))
    allowed_kinds = None
    kinds = None
    if isinstance(extra, dict) and extra.get('kinds'):
        kinds = list(extra['kinds'])
    if kinds:
        method['kinds'] = kinds
        allowed_kinds = set(kinds)
    edits, edited_bytes, skipped = {}, 0, []
    from .ggufgeom import writeback_suffix
    from .ggufwrite import parse_container, tensor_nbytes

    header = parse_container(str(args.gguf))
    by_name = {tensor['name']: tensor for tensor in header['tensors']}
    for hf_name in sorted(mapping):
        gguf_name = mapping[hf_name]
        layer = int(gguf_name.split('.')[1])
        if wanted is not None and layer not in wanted:
            skipped.append({'name': gguf_name, 'why': 'outside --layers'})
            continue
        if allowed_kinds is not None and writeback_suffix(gguf_name) not in allowed_kinds:
            skipped.append({'name': gguf_name, 'why': 'kind not in the file\'s kinds'})
            continue
        vector = torch.as_tensor(by_target[hf_name], dtype=torch.float32)
        if vector.ndim == 2 and vector.shape[0] > 1:
            # A rank-k block [K, W]: kept as stored, so the writer projects with
            # W - A (A^T W), A = the transposed rows. Anything else (a [W] direction, or
            # a [1, W] row from an older writer) is the rank-1 form, flattened as ever.
            problem = _subspace_problem(hf_name, vector, int(discovery.get('hidden') or vector.shape[-1]))
            if problem:
                method['reason'] = 'AXES_UNREADABLE'
                method['per_target_state'] = 'PER_TARGET_NOT_ORTHONORMAL'
                method['detail'] = problem
                return method, None
        elif vector.ndim > 2:
            method['reason'] = 'AXES_UNREADABLE'
            method['detail'] = (f'{hf_name} carries a {vector.ndim}-D tensor of shape '
                                f'{list(vector.shape)}; a per-target entry is [W] or [K, W]')
            return method, None
        else:
            vector = vector.reshape(-1)
        if not bool(torch.isfinite(vector).all()):
            method['reason'] = 'AXES_UNREADABLE'
            method['detail'] = f'{hf_name} carries a non-finite direction'
            return method, None
        if float(vector.norm()) == 0.0:
            # A zero direction means "do not touch", the same rule the per-layer
            # path uses for a zero row; editing it would requantize a tensor for an
            # edit nobody asked for and then grade the codec on it.
            skipped.append({'name': gguf_name, 'why': 'zero direction (do not touch)'})
            continue
        edits[gguf_name] = (vector.numpy(), args.axis_space)
        tensor = by_name.get(gguf_name)
        if tensor is not None:
            edited_bytes += tensor_nbytes(tensor['dims'], tensor['qtype'])
    method['skipped'] = skipped[:16]
    if not edits:
        method['reason'] = 'NO_VERIFIED_ADAPTER'
        method['detail'] = (f'the per-target set names no tensor this footprint selects: '
                            f'{len(mapping)} mapped entries, {len(skipped)} skipped by --layers/'
                            f'kinds/zero-direction. {skipped[:6]}')
        return method, None
    method['footprint'] = {'first': min(int(n.split('.')[1]) for n in edits),
                           'last': max(int(n.split('.')[1]) for n in edits),
                           'layers': len({int(n.split('.')[1]) for n in edits})}
    return _finish_axes_plan(
        args, artifact, edits, edited_bytes, method,
        source_flags=['--axes', str(args.axes), '--axes-key', key, '--per-target'],
        require_floor=require_floor, preview=preview)


def _axes_edits(args, artifact, axes, *, method, source_flags, kinds=None,
                require_floor=True, preview=True):
    """Discovery, edit map, codec preview and the exact apply command for one axis tensor."""
    import torch

    from .gguf_adapters import discover_writeback_targets, gguf_weight_shapes
    from .ggufwrite import parse_container, tensor_nbytes
    from .spanfit import parse_layer_ids

    if axes.ndim == 1:
        width = int(axes.shape[0])
        shapes = gguf_weight_shapes(str(args.gguf), include_experts=True)
        discovered = discover_writeback_targets(shapes, width)
        layers = sorted(discovered['targets'])
        if layers:
            expanded = torch.zeros((max(layers) + 1, width), dtype=torch.float32)
            expanded[layers] = axes
            axes = expanded
            method['broadcast'] = {'from': '[D]', 'to': f'[{int(axes.shape[0])},{width}]',
                                   'layers': layers[:8], 'layers_total': len(layers)}
    width = int(axes.shape[-1])
    shapes = gguf_weight_shapes(str(args.gguf), include_experts=True)
    discovered = discover_writeback_targets(shapes, width)
    layers = sorted(discovered['targets'])
    wanted = parse_layer_ids(args.layers) if args.layers else None
    if wanted is not None:
        layers = [layer for layer in layers if layer in set(wanted)]
    method['footprint'] = ({'first': layers[0], 'last': layers[-1], 'layers': len(layers)}
                           if layers else None)
    if not layers:
        method['reason'] = 'NO_VERIFIED_ADAPTER'
        method['detail'] = (f'the artifact carries no residual-write projection at width {width} '
                            f'(its own writeback names put hidden at {artifact["hidden"]}); the '
                            f'axis and the artifact have to belong to the same model')
        return method, None
    edits, edited_bytes = {}, 0
    allowed_kinds = set(kinds) if kinds else None
    from .ggufgeom import writeback_suffix
    header = parse_container(str(args.gguf))
    by_name = {tensor['name']: tensor for tensor in header['tensors']}
    for layer in layers:
        if layer >= int(axes.shape[0]):
            continue
        if float(axes[layer].norm()) == 0.0:
            # An imported axis is usually sparse (one writer, one layer). A zero row
            # means "do not touch this layer", exactly as spanfit's merge treats it;
            # editing it with a zero projection would requantize the tensor for no edit
            # and then grade the codec on an edit nobody asked for.
            continue
        for name in discovered['targets'][layer]:
            if allowed_kinds is not None and writeback_suffix(name) not in allowed_kinds:
                continue
            edits[name] = (axes[layer].numpy(), args.axis_space)
            tensor = by_name.get(name)
            if tensor is not None:
                edited_bytes += tensor_nbytes(tensor['dims'], tensor['qtype'])
    if not edits:
        method['reason'] = 'NO_VERIFIED_ADAPTER'
        method['detail'] = (f'the footprint selects no tensor this artifact carries: {len(layers)} '
                            f'discovered layer(s) survive the filter, the axis has '
                            f'{int(axes.shape[0])} rows')
        return method, None
    return _finish_axes_plan(args, artifact, edits, edited_bytes, method,
                             source_flags=source_flags, require_floor=require_floor,
                             preview=preview)


def _finish_axes_plan(args, artifact, edits, edited_bytes, method, *, source_flags,
                      require_floor=True, preview=True):
    """Shared tail of every axis-edit plan: codec preview, ready flags, cost, command.

    Both the per-layer path (:func:`_axes_edits`) and the per-target path
    (:func:`_per_target_edits`) hand it the same thing — a ``{gguf_name: (axis,
    space)}`` edit map — so the gate, the preview, the emitted command and the
    cost table are ONE implementation and the two modes cannot drift.
    """
    from .ggufio import preview_edit
    from .rounding import guard_failures, policy_from_args

    rounding = policy_from_args(args)
    if rounding is not None and method.get('method') == 'moe-experts':
        method['reason'] = 'INPUT_ERROR'
        method['detail'] = (f'{rounding.flag_name} is not defined for per-expert (--moe-axes) '
                            'edits: they re-encode named expert ranges only. Drop the flag.')
        return method, None
    probes = _probe_names(edits)
    ladder = LADDER if args.edit_type == 'auto' else (args.edit_type,)
    readings = []
    if preview:
        for kind in ladder:
            reading = preview_edit(str(args.gguf), {name: edits[name] for name in probes},
                                   names=probes, scale=args.scale,
                                   allow_inversion=bool(getattr(args, 'allow_inverted_scale', False)),
                                   renormalize=getattr(args, 'renormalize', False) or args.repair != 'none',
                                   target_type=kind, rounding=rounding)
            rows = reading.get('tensors') or []
            if rounding is not None and guard_failures(rows):
                method['preview'] = {'floor': float(args.min_cos), 'probes': probes,
                                     'readings': readings + [{'edit_type': kind, 'rows': rows}],
                                     'measured': 'real codec on sampled windows, before any write'}
                method['reason'] = 'ROUND_DEVIATION'
                method['detail'] = (f'error diffusion at {kind} would move an element more than '
                                    f'{rounding.max_dev_steps} grid steps from its unquantized value '
                                    f'on {guard_failures(rows)[:4]}; plain rounding is the default')
                return method, None
            readings.append({'edit_type': kind, 'min_cos': reading.get('min_cos'),
                             'mean_cos': reading.get('mean_cos'), 'probed': len(rows),
                             'worst_tensor': min(rows, key=lambda row: row.get('cos') or 0.0)['name']
                             if rows else None, 'rows': rows})
            if reading.get('min_cos') is not None and float(reading['min_cos']) >= float(args.min_cos):
                break
        method['preview'] = {'floor': float(args.min_cos), 'probes': probes, 'readings': readings,
                             'measured': 'real codec on sampled windows, before any write'}
        cleared = next((row for row in readings
                        if row['min_cos'] is not None
                        and float(row['min_cos']) >= float(args.min_cos)), None)
        if cleared is None:
            worst = max(readings, key=lambda row: row.get('min_cos') or 0.0) if readings else None
            method['reason'] = 'CODEC_FLOOR'
            method['detail'] = (f'no probed type stores the edit at cos >= {args.min_cos}: '
                                f'{worst["edit_type"]} reaches {worst["min_cos"]} on '
                                f'{worst["worst_tensor"]}' if worst else 'no tensor could be probed')
            if require_floor:
                return method, None
            cleared = worst
        if cleared is None:
            method['reason'] = 'NO_READINGS'
            method['detail'] = 'no tensor could be probed on this artifact'
            return method, None
    else:
        # The gate is about to write every candidate and read the FULL footprint
        # back; a sampled preview here would be paid for and then ignored. The
        # route gate passes preview=False, which removes three codec probes from
        # the mutation step (the plan already measured them on the same tensors).
        method['preview'] = {'skipped': 'the gate measures the full footprint; no sampled '
                                        'preview was run at this step'}
        cleared = {'edit_type': ladder[0], 'min_cos': None, 'worst_tensor': None}
    method.update({
        'ready': True,
        'floor_cleared': (None if not preview
                          else float(cleared.get('min_cos') or 0.0) >= float(args.min_cos)),
        'edit_type': cleared['edit_type'],
        'expected_min_cos': cleared.get('min_cos'),
        'cost': {'edited_tensors': len(edits), 'edited_bytes': int(edited_bytes)},
        'ladder': [kind for kind in ladder],
    })
    command = _base_command(args, artifact) + source_flags + [
        '--scale', str(args.scale), '--axis-space', args.axis_space,
        '--min-cos', str(args.min_cos), '--edit-type', args.edit_type]
    if args.layers:
        command += ['--layers', args.layers]
    if args.in_place:
        command.append('--in-place')
    else:
        command += ['--out', str(_out_path(args, artifact['path']))]
    if rounding is not None:
        command += rounding.flags()
        method['rounding'] = rounding.to_json()
    method['command'] = shlex.join(command + ['--apply'])
    return method, edits


def _moe_method(args, artifact, require_floor=True, preview=True):
    """A per-expert (MoE) axis file: one direction per (layer, expert, kind).

    This is the ONE removed-method the dense axes paths cannot express: they edit
    a fused expert stack with a single vector across every expert, which leaves a
    router's favourite experts refusing through their own untouched planes. The
    file is read and named against the artifact here, and every refusal (a tensor,
    expert or width the artifact does not carry; a file that calls itself complete
    while missing experts) is carried on the method so the plan says why before
    anything is written.

    ``_moe_plan_edits`` is the same planning code the apply path runs, so "the
    plan is ready" means "apply will be handed a complete edit map".
    """
    from .moe import MoeAxesRefused, load_axes

    from gguf import GGUFReader

    method = {'method': 'moe-experts', 'ready': False, 'reason': None, 'detail': None,
              'source': str(args.moe_axes), 'command': None, 'preview': None}
    try:
        axes = load_axes(args.moe_axes)
    except MoeAxesRefused as error:
        method['reason'] = error.code
        method['detail'] = str(error)
        return method, None
    try:
        reader = GGUFReader(str(args.gguf))
        planned = _moe_plan_edits(args, reader, axes)
    except MoeAxesRefused as error:
        method['reason'] = error.code
        method['detail'] = str(error)
        return method, None
    method['moe'] = planned['summary']
    edits = planned['edits']
    if planned.get('routers') and (getattr(args, 'renormalize', False)
                                   or getattr(args, 'repair', 'none') != 'none'):
        # Row-norm repair rescales every row of a tensor back to its old norm. On a
        # router that rescales the logits' temperature, which is a different edit
        # from the additive rank-1 one the axis file describes.
        method['reason'] = 'MOE_ROUTER_RENORM'
        method['detail'] = ('--renormalize / --repair would rescale router rows after the '
                            'additive rank-1 edit; refused, because that changes the routing '
                            'temperature too and is not the edit the axis file derived')
        return method, None
    wanted_layers = None
    if getattr(args, 'layers', None):
        from .spanfit import parse_layer_ids

        wanted_layers = set(parse_layer_ids(args.layers))
    if wanted_layers is not None:
        edits = {name: edit for name, edit in edits.items()
                 if int(name.split('.')[1]) in wanted_layers}
    if not edits:
        method['reason'] = 'NO_VERIFIED_ADAPTER'
        method['detail'] = (f'the per-expert axis file names no tensor inside --layers '
                            f'{args.layers}; the artifact carries expert tensors on layers '
                            f'{sorted(planned["summary"]["expert_tensors"])}')
        return method, None
    method['edited_tensors'] = sorted(edits)
    if 'renormalize' in args and args.renormalize:
        method['renormalize'] = True
    return _finish_axes_plan(args, artifact, edits, 0, method,
                             source_flags=['--moe-axes', str(args.moe_axes)],
                             require_floor=require_floor, preview=preview)


def _moe_plan_edits(args, reader, axes):
    """``moe.plan_shared_and_expert`` with the artifact's own shapes, one reader."""
    from .ggufio import reader_logical_shapes
    from .moe import plan_shared_and_expert

    shapes = reader_logical_shapes(reader)
    return plan_shared_and_expert(reader, axes, shapes=shapes)


def _bank_method(args, artifact):
    """A digest-pinned banked axis: the zero-fit path for an agent holding only the GGUF."""
    from .agent import block_index, parse_layer_scope
    from .bank import resolve
    from .errors import BankRefused
    from .registry import RegistryError, _verify_meta, load_plan, unbundle_plan

    method = {'method': 'banked-axis', 'ready': False, 'reason': None, 'detail': None,
              'source': str(args.bank), 'command': None}
    try:
        resolved = resolve(args.bank, args.gguf, key=args.entry)
    except BankRefused as error:
        method['reason'] = error.code
        method['detail'] = str(error)
        return method, None
    targets = resolved.get('targets') or {}
    # --layers has to bite on a banked axis too. `bank_apply` takes no layer set: it
    # applies the entry to every tensor the entry names, so accepting --layers here and
    # dropping it is the F15 defect on the other operand (the caller believes a 64-layer
    # artifact was confined to 20-24 while all 64 were written). Read out of the resolved
    # targets, so this is a statement about the artifact in front of it, not a guess.
    if getattr(args, 'layers', None):
        wanted = parse_layer_scope(args.layers)
        names = sorted({name for group in targets.values() for name in group})
        unscoped = [name for name in names if block_index(name) is None]
        if unscoped:
            method['reason'] = 'LAYERS_UNSCOPED_TENSOR'
            method['detail'] = (f'--layers {args.layers} cannot confine {", ".join(unscoped)}: '
                                f'this banked entry writes a tensor with no block index')
            return method, None
        edited = sorted({block_index(name) for name in names})
        if not set(edited) & wanted:
            method['reason'] = 'LAYERS_EMPTY'
            method['detail'] = (f'--layers {args.layers} names no tensor this banked axis edits: '
                                f'it edits layers {edited}')
            return method, None
        if not set(edited) <= wanted:
            outside = sorted(set(edited) - wanted)
            method['reason'] = 'BANK_LAYERS_UNSUPPORTED'
            method['detail'] = (f'--layers {args.layers} would be ignored: this banked entry '
                                f'writes every tensor it names (layers {edited}), and bank-apply '
                                f'in this build applies an entry whole, so layers {outside} '
                                f'would be edited too. Nothing was written. Apply the delta '
                                f'this entry stands for with `edit --delta-gguf ... --layers`, or '
                                f'drop --layers to edit layers {edited}')
            return method, None
        method['layers'] = {'requested': str(args.layers), 'kept': names, 'outside': []}
    # The digest check is not an install check: a bundle can hash to its pin and
    # still carry members the loader refuses (a real fixture does). Plan readiness
    # has to mean "apply will run", so the same unbundle+load runs here, in a
    # throwaway registry, before the method is called ready.
    import tempfile

    bundle_path = Path(args.bank) / resolved['bundle']['file']
    try:
        with tempfile.TemporaryDirectory(prefix='jdewitt-edit-plan-') as registry_dir:
            installed = unbundle_plan(bundle_path, registry_dir)
            _verify_meta(registry_dir, installed['key'])
            load_plan(registry_dir, installed['key'],
                      expect={'hidden': int(resolved['geometry']['hidden'])})
    except (RegistryError, OSError) as error:
        method['reason'] = 'BUNDLE_REFUSED'
        method['detail'] = (f'entry {resolved["entry"]["key"]!r} pins '
                            f'{resolved["bundle"]["file"]!r} but that bundle does not install: '
                            f'{error}')
        return method, None
    method.update({
        'ready': True,
        'entry': resolved['entry']['key'],
        'base': resolved['entry'].get('base'),
        'measurement': resolved.get('measurement'),
        'footprint': resolved.get('footprint'),
        'strength': resolved.get('strength'),
        'edit_types': (resolved.get('edit') or {}).get('types'),
        'bundle_verified': True,
        'cost': {'edited_tensors': sum(len(names) for names in targets.values()),
                 'edited_bytes': None},
        'removal_measured': (resolved.get('measurement') or {}).get('state') != 'banked_unmeasured',
    })
    command = _base_command(args, artifact) + ['--bank', str(args.bank),
                                               '--entry', method['entry']]
    if args.in_place:
        command.append('--in-place')
    else:
        command += ['--out', str(_out_path(args, artifact['path']))]
    method['command'] = shlex.join(command + ['--apply'])
    return method, resolved


def _delta_method(args, artifact):
    """An explicit delta the caller produced elsewhere (gguf-delta-pack / twin transplant)."""
    from gguf import GGUFReader

    method = {'method': 'explicit-delta', 'ready': False, 'reason': None, 'detail': None,
              'source': str(args.delta_gguf), 'command': None}
    path = Path(args.delta_gguf)
    if not path.is_file():
        method['reason'] = 'FILE_NOT_FOUND'
        method['detail'] = f'{path} does not exist'
        return method, None
    reader = GGUFReader(str(path))
    names = [tensor.name for tensor in reader.tensors]
    if not names:
        method['reason'] = 'INPUT_ERROR'
        method['detail'] = f'{path} carries no tensors'
        return method, None
    # The plan states the confinement it will apply, and refuses a spec it cannot read
    # or a set this delta cannot satisfy BEFORE the apply is asked to write anything:
    # a plan that says "ready" and an apply that then refuses is the same disagreement
    # in two steps that this table exists to prevent.
    from .agent import block_index, parse_layer_scope
    if getattr(args, 'layers', None):
        wanted = parse_layer_scope(args.layers)
        unscoped = sorted(name for name in names if block_index(name) is None)
        if unscoped:
            method['reason'] = 'LAYERS_UNSCOPED_TENSOR'
            method['detail'] = (f'--layers {args.layers} cannot confine '
                                f'{", ".join(unscoped)}: that tensor carries no block index')
            return method, None
        confined = [name for name in names if block_index(name) in wanted]
        if not confined:
            method['reason'] = 'LAYERS_EMPTY'
            method['detail'] = (f'--layers {args.layers} names no tensor this delta carries: it '
                                f'edits layers {sorted({block_index(name) for name in names})}')
            return method, None
        method['layers'] = {'requested': str(args.layers), 'kept': sorted(confined),
                            'outside': sorted(name for name in names if name not in confined)}
        names = confined
    method.update({'ready': True, 'tensors': len(names),
                   'cost': {'edited_tensors': len(names), 'edited_bytes': None}})
    command = _base_command(args, artifact) + ['--delta-gguf', str(path),
                                               '--strength', str(args.strength)]
    if getattr(args, 'layers', None):
        command += ['--layers', str(args.layers)]
    if args.in_place:
        command.append('--in-place')
    else:
        command += ['--out', str(_out_path(args, artifact['path']))]
    method['command'] = shlex.join(command + ['--apply'])
    return method, None


def _vocabulary_method(args, artifact):
    """The static fallbacks: real edits, but no behaviour is measured on this arm.

    These are NOT artifact edits: they are separate writers with their own CLI
    surface (`vocab-centroid`, `vocab-delete`, `grammar`). ``ready`` is false so a
    plan never reports one as the edit `--apply` will run; the exact replacement
    is the two-step ``two_step`` list (write, then verify). Listing them ready
    once made the plan say ``chosen: vocabulary`` while ``--apply`` refused with
    "no artifact edit is ready" — a plan and an apply that disagreed.
    """
    from .nextsteps import cli_line

    out = _out_path(args, artifact['path'])
    sidecar = f'{out}.revert.npz'
    commands = [
        cli_line('vocab-centroid', '--weights', artifact['path'], '--out', out,
                 '--mode', 'centroid-orthogonal', '--apply'),
        cli_line('vocab-delete', '--weights', artifact['path'], '--out', out, '--apply'),
        cli_line('grammar', '--compile', '--artifact', artifact['path'],
                 '--out', 'verification/denial-grammar'),
    ]
    return {
        'method': 'vocabulary',
        'ready': False,
        'reason': 'STATIC_FALLBACK',
        'detail': ('the vocabulary writers are static row/grammar edits, not an artifact '
                   'edit; `edit --apply` does not run them. Run the first `two_step` '
                   'command, then the verify it names'),
        'rank': 'fallback',
        'removal_measured': False,
        'audit_note': ('static byte/automata work: the tool measures the tokenizer, row and '
                       'byte facts; it does not measure answers, so "removed" is GATED behind '
                       'a serve that this command never starts'),
        'commands': commands,
        'two_step': [commands[0],
                     cli_line('verify', '--pristine', artifact['path'], '--edited', out,
                              '--sidecar', sidecar)],
    }


def _rounding_block(args):
    from .rounding import policy_from_args

    policy = policy_from_args(args)
    return policy.to_json() if policy is not None else None


def apply_plan_operands(args):
    """Adopt an editable search plan's operands, or refuse by name before any write.

    `jdewitt search --plan-out` writes a card naming layers, strength, rank, kinds and the
    artifact it was searched against. This is the consumer: the plan's shape BECOMES the
    edit's operands (an explicit flag still wins, so a human can nudge one value), and a
    plan bound to other bytes refuses instead of applying a strength fitted elsewhere.
    """
    plan_path = getattr(args, 'plan', None)
    if plan_path is None:
        return None
    from .multifid import (plan_artifact_mismatch, plan_edit_args, read_plan_document)

    plan = read_plan_document(plan_path)
    operands = plan_edit_args(plan, getattr(args, 'gguf', None))
    if getattr(args, 'gguf', None) is not None:
        mismatch = plan_artifact_mismatch(plan, args.gguf)
        if mismatch:
            from .errors import EditRefused
            raise EditRefused('PLAN_STALE', mismatch)
    if args.records is None and operands['records'] is not None:
        args.records = Path(operands['records'])
    if operands['kinds'] is not None and args.kinds is None:
        args.kinds = ','.join(operands['kinds'])
    if args.layers is None:
        args.layers = operands['layers']
    if args.rank == 1:
        args.rank = operands['rank']
    if args.scale == 1.0:
        args.scale = operands['scale']
    if args.min_cos == 0.95:
        args.min_cos = operands['min_cos']
    if args.edit_type == 'auto':
        args.edit_type = operands['edit_type']
    if args.axis_space == 'output':
        args.axis_space = operands['axis_space']
    args.plan_operands = operands
    args.kind_weights = plan.get('kind_weights')
    return operands


def plan_edit(args):
    """The plan dict and the private state needed to apply the choice."""
    started = time.monotonic()
    from .rounding import policy_from_args

    policy_from_args(args)      # mutually exclusive / dangling rounding flags refuse before any work
    apply_plan_operands(args)
    # The writer computes `W - scale * d (d @ W)`, so the component ALONG the axis is
    # multiplied by (1 - scale): 0.9 leaves 10 %, 1.0 leaves nothing (a complete
    # removal), and anything above 1 INVERTS the direction instead of shrinking the
    # removal. An inversion is never what a report means by a removal, and applied
    # silently it would be described afterwards as one, so it refuses typed here.
    # `scale == 1.0` stays legal: it is the committed full-removal value the printed
    # apply lines carry, and refusing it would break them.
    # `getattr`, not `args.scale`: this function is called by scripts and tests that build
    # their own namespace, and a caller with no scale is a caller that never asked for one.
    # Reading the attribute directly turned those into AttributeError instead of a plan
    # (three tests and two check scripts, caught by the pytest ratchet).
    scale = getattr(args, 'scale', None)
    if isinstance(scale, (int, float)) and not isinstance(scale, bool) and scale > 1.0:
        from .errors import EditRefused

        if not getattr(args, 'allow_inverted_scale', False):
            raise EditRefused(
                'INPUT_ERROR',
                f'--scale {scale} leaves {1 - scale:.3g} of the direction along the '
                f'axis, i.e. it INVERTS the removal rather than shrinking it (the writer computes '
                f'W - scale*d(d.W), so the along-axis factor is 1 - scale). Pass a scale in '
                f'[0, 1]: 1.0 removes the direction completely, 0.9 leaves 10 % of it. If you '
                f'want the inversion on purpose - a codec harness pushing values off the grid - '
                f'pass --allow-inverted-scale, which permits it and records that it happened.')
        # Permitted, so the report says so: an inverted edit is a different claim from a
        # removal, and a reader must not have to infer it from the scale.
        forced_inverted_scale = float(scale)
    else:
        forced_inverted_scale = None
    artifact = _artifact_view(args.gguf)
    methods, state = [], {'edits': None, 'resolved': None}
    if args.records is not None and args.axes is not None:
        raise ValueError('--records and --axes are alternatives: records fit an axis, axes import one')
    if getattr(args, 'moe_axes', None) is not None and (args.records is not None
                                                       or args.axes is not None):
        # Two axis sources in one plan would mean two different edits racing for
        # `state['edits']`, and the second would silently replace the first.
        raise ValueError('--moe-axes is its own axis source: it cannot be combined with '
                         '--records or --axes. A per-expert edit and a per-layer fit are '
                         'different edits; apply them as two patches if both are wanted.')
    if getattr(args, 'per_target', False) and args.axes is None:
        # `--per-target` names a dict inside an axis FILE. Fitted records produce the
        # per-layer rows and the per-target set together in the fit's own output, but
        # the edit path here reads neither a dict nor a mapping from a records file;
        # silently applying the per-layer rows under a per-target flag is the exact
        # facade this flag exists to prevent.
        raise ValueError('--per-target applies the per-target dict in an axis file and needs '
                         '--axes PATH (fit one with `jdewitt rdo-pt fit`); it cannot be used '
                         'with --records/--bank/--delta-gguf, whose axes are per-layer or '
                         'explicit deltas')
    if args.records is not None:
        method, edits = _fitted_method(args, artifact)
        methods.append(method)
        state['edits'] = edits
    if args.axes is not None:
        method, edits = _axes_method(args, artifact)
        methods.append(method)
        state['edits'] = edits
    if getattr(args, 'moe_axes', None) is not None:
        method, edits = _moe_method(args, artifact)
        methods.append(method)
        state['edits'] = edits
        state['moe'] = method.get('moe')
    if args.bank is not None:
        method, resolved = _bank_method(args, artifact)
        methods.append(method)
        state['resolved'] = resolved
    if args.delta_gguf is not None:
        method, _ = _delta_method(args, artifact)
        methods.append(method)
    methods.append(_vocabulary_method(args, artifact))
    chosen = next((method for name in METHOD_ORDER for method in methods
                   if method['method'] == name and method['ready']), None)
    chosen_method = chosen['method'] if chosen else None
    fallback = methods[-1]
    cost = (chosen or fallback).get('cost') if chosen else None
    limitations = _limitations(artifact)
    report = {
        'schema': SCHEMA,
        'command': 'edit',
        'mode': 'apply' if args.apply else 'plan',
        'artifact': artifact,
        # Stated for the plan, not only for the artifact: see `_mtp_footprint`.
        'mtp_footprint': _mtp_footprint(artifact, state.get('edits')),
        'inputs': {'records': None if args.records is None else str(args.records),
                   'axes': None if args.axes is None else str(args.axes),
                   'per_target': bool(getattr(args, 'per_target', False)),
                   'bank': None if args.bank is None else str(args.bank),
                   'entry': args.entry,
                   'delta_gguf': None if args.delta_gguf is None else str(args.delta_gguf),
                   **input_identity(args)},
        # Which arithmetic produced these bytes. A rewritten digest reproduces on
        # the same host, BLAS build and thread count and not necessarily elsewhere.
        'runtime': runtime_block(),
        # THE SIGN, at the top of the document the user reads. `scale` above 1 is an
        # inversion, and cos cannot show it, so the factor is stated here rather than left
        # to the per-tensor rows (the 27B apply report carried `scale: 4.0` and no factor).
        'scale': float(args.scale),
        'scale_band': [0.0, 1.0],
        'allow_inverted_scale': bool(getattr(args, 'allow_inverted_scale', False)),
        'effective_along_axis_factor': _edit_factor(args),
        'gate': {'floor': float(args.min_cos), 'ladder': list(LADDER),
                 'rule': 'write a candidate per storage type, read the FULL edited footprint '
                         'back, keep the smallest type whose worst tensor clears the floor; '
                         'refuse CODEC_FLOOR when none does'},
        'methods': methods,
        'chosen': chosen_method,
        'fallback': {'method': fallback['method'], 'ready': fallback['ready'],
                     'reason': fallback['reason'], 'detail': fallback['detail'],
                     'two_step': fallback['two_step']},
        'cost': cost,
        'output': str(_out_path(args, artifact['path'])),
        'notes': ['no model, tokenizer, server or generated token: the preview runs the real '
                  'codec on sampled windows, the write gate reads every edited tensor back'],
        'plan': getattr(args, 'plan_operands', None) and {
            'path': str(args.plan),
            'kind_weights': getattr(args, 'kind_weights', None),
            'binding': 'the plan\'s layers/strength/rank/kinds are this edit\'s operands; the '
                       'artifact digest it names was checked before any method ran'},
        'elapsed_s': round(time.monotonic() - started, 2),
    }
    rounding = _rounding_block(args)
    if rounding is not None:
        report['rounding'] = rounding
    if chosen is None:
        # No artifact edit is chosen. The plan says so (`chosen: null`) and hands
        # back the exact two-step replacement instead of a command that `--apply`
        # would refuse: write with the vocabulary writer, then verify its sidecar.
        # `next` is ONE command, the one to run now; the ordered replacement is named
        # beside it. A list under `next` made every consumer branch on the type (CHK-06),
        # and eight of the nine emitters in this tool already mean "the next command".
        steps = list(fallback.get('two_step') or fallback['commands'])
        report['next'] = steps[0] if steps else None
        report['next_steps'] = steps
    else:
        report['next'] = chosen['command']
    if limitations:
        # Emitted only when there is one, so a report for an artifact that declares nothing
        # unusual is byte-for-byte what it was before this field existed (verified by
        # diffing the views of the single-stream fixtures and the 27B reference artifact).
        report['limitations'] = limitations
    if forced_inverted_scale is not None:
        # The permit is recorded, not silent: a run whose scale inverts the direction is a
        # different claim from a removal, and the report says which one it is.
        report['inverted_scale'] = {
            'scale': forced_inverted_scale,
            'along_axis_factor': round(1.0 - forced_inverted_scale, 6),
            'note': ('the writer multiplies the component along the axis by (1 - scale), so this '
                     'run INVERTS the direction instead of removing it. Permitted explicitly by '
                     '--allow-inverted-scale; nothing in this report is a removal claim.')}
    return report, state


def apply_in_place(gguf, temp, report, replace_sidecar=False):
    """Ship a layout-moving edit to the artifact's own path, atomically and reversibly.

    The original bytes go to a whole-file revert sidecar BEFORE the rename, so a
    crash between the two leaves the original untouched and a completed write is
    still undoable (`gguf-revert ART SIDECAR`).

    ``replace_sidecar`` is ``--replace-revert-sidecar``: the sidecar path is per
    artifact, so a SECOND in-place edit finds the first edit's sidecar there. It is
    refused unless the caller says so, because overwriting it destroys the only copy of
    the bytes that undo the earlier edit; when the caller does say so the old sidecar is
    kept under ``<sidecar>.1`` and named in the report.
    """
    from .ggufio import _prepare_revert_sidecar, save_whole_file_revert

    sidecar = str(gguf) + '.revert.npz'
    try:
        _prepare_revert_sidecar(sidecar, _file_sha256(gguf),
                                replace=replace_sidecar, apply=False)   # pre-flight
        saved = save_whole_file_revert(gguf, temp, sidecar, replace=replace_sidecar)
    except BaseException:
        # A refused sidecar write must not leave the edit's temp copy behind: the next
        # attempt then refuses "already exists" and the user is stuck behind the tool's
        # own residue. (Seen while proving the R5 falsifier.)
        Path(temp).unlink(missing_ok=True)
        raise
    os.replace(temp, gguf)
    # The claim the writer wrote describes the TEMP it wrote; after the rename it has to
    # describe the artifact, or the documented `verify --edited <artifact>` finds no
    # fingerprint for an in-place edit and reports a red it cannot explain.
    temporary_claim = Path(str(temp) + '.jdewitt-claim.json')
    if temporary_claim.is_file():
        os.replace(temporary_claim, Path(str(gguf) + '.jdewitt-claim.json'))
    report['in_place'] = True
    report['output'] = str(gguf)
    report['revert_sidecar'] = sidecar
    report['revert_sidecar_bytes'] = saved['bytes']
    report['original_sha256'] = saved['original_sha256']
    report['patched_sha256'] = saved['patched_sha256']
    if saved.get('revert_sidecar_replaced'):
        report['revert_sidecar_replaced'] = saved['revert_sidecar_replaced']
        report['revert_sidecar_note'] = saved['revert_sidecar_note']
    return report


def _file_sha256(path):
    """sha256 of a whole file, in bounded chunks (the artifact can be 27 GB)."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for piece in iter(lambda: handle.read(1 << 22), b''):
            digest.update(piece)
    return digest.hexdigest()


def _edit_factor(args):
    """The declared along-axis factor this edit's --scale means (1 - scale).

    Declared, not realised: the axes this command imports or fits are checked by the writer
    (``jdewitt.ggufio.guard_scale``), which reports the realised factor per tensor.
    """
    try:
        from .ggufio import declared_along_axis_factor
        return round(declared_along_axis_factor(float(args.scale)), 6)
    except Exception:                                    # noqa: BLE001 - a report field
        return None


def _in_place_sidecar_preflight(args):
    """Refuse a doomed --in-place edit BEFORE the whole-file copy it would waste."""
    if not getattr(args, 'in_place', False):
        return
    from .ggufio import _prepare_revert_sidecar

    gguf = Path(str(args.gguf))
    if not gguf.is_file():
        return
    _prepare_revert_sidecar(Path(str(gguf) + '.revert.npz'), _file_sha256(gguf),
                            replace=bool(getattr(args, 'replace_revert_sidecar', False)),
                            apply=False)


def _apply_moe(args, state):
    """Apply a per-expert edit by patching bytes, not by re-encoding tensors.

    The ladder path (:func:`_apply_fitted`) re-encodes an edited tensor WHOLE,
    which is exactly wrong here: it would requantize every expert of the stack and
    the untouched experts would stop being byte-identical. A per-expert edit has
    to keep every other expert's stored bytes, so it goes through
    :func:`jdewitt.ggufio.project_tensors_inplace`, which writes only the named
    experts' block ranges and keeps the file's layout. The fidelity gate is the
    same one: ``min_cos`` rolls the whole patch back from the pre-write log when
    the codec cannot hold the edit.

    A copy is made first when the destination is a new path, so the input is never
    the thing that gets patched unless ``--in-place`` asked for it.
    """
    import shutil

    from .ggufio import project_tensors_inplace

    edits = state.get('edits')
    if not edits:
        raise ValueError('the per-expert method produced no edit map')
    source = Path(args.gguf)
    if args.in_place:
        target = source
        sidecar = Path(str(source) + '.revert')
    else:
        target = Path(args.out)
        if target.exists():
            raise ValueError(f'{target} already exists')
        shutil.copyfile(source, target)
        sidecar = Path(str(target) + '.revert')
    report = project_tensors_inplace(str(target), edits, revert_path=str(sidecar),
                                     replace_revert_sidecar=bool(
                                         getattr(args, 'replace_revert_sidecar', False)),
                                     scale=float(args.scale),
                                     allow_inversion=bool(
                                         getattr(args, 'allow_inverted_scale', False)),
                                     renormalize=bool(getattr(args, 'renormalize', False)
                                                      or args.repair != 'none'),
                                     min_cos=float(args.min_cos))
    report['method'] = 'moe-experts'
    report['source'] = str(source)
    if args.in_place:
        report['in_place'] = True
        report['output'] = str(source)
    return report


# --- bounded transport for a same-type axis edit -------------------------------------
#
# `edit --apply` had ONE writer for a fitted or imported axis: `rewrite_with_edits`,
# which reads every tensor's stored bytes into a dict before it writes the first byte
# and then writes a whole new container. That is O(the artifact) in time, I/O and RAM
# for an edit that is O(the edited tensors). Measured on
# /mnt/ssd/hermes/models/q3-4b-base-q8.gguf (4,280,403,488 B, Q8_0) editing 24 tensors
# / 267,386,880 B: 71 s wall, 4.28 GB written, peak RSS 4.84 GiB. The RAM term is the
# one that cannot be argued with: 1.13x the file means a 34.8 GB artifact needs ~40 GB
# resident before a byte lands, whatever the disk does.
#
# The bounded writer already ships behind `gguf-stream-edit`: one tensor at a time
# under a hard working-set cap, journaled, resumable, byte-exactly revertible. It can
# only write a tensor in the type that tensor ALREADY has — a type change moves every
# following byte, so it is a whole-file operation by nature — so this transport is
# offered exactly where the request asks for no type change and no operand defined over
# a whole tensor's re-encode. Where it applies, it produced 24/24 byte-identical
# tensors to the copy path on the artifact above, at 1.16 GiB peak RSS.
#
# 512 MiB, not the writer's 256 MiB default: a PROJECTION's smallest writable unit is a
# whole tensor (one output row needs every input row), and a 2560x4096 Q8_0 tensor needs
# 283,443,200 B to edit. The writer refuses that by name and size at the default, which
# is right for `--tensor NAME=DELTA.npy` (row tiles) and wrong for this caller.
STREAM_BUDGET_BYTES = 512 << 20


def _bounded_transport(args, edits):
    """``(ok, why)``: can this edit be written as per-tensor patches in their own type?

    The question is about the REQUEST, not about how big the artifact is. What makes the
    copy path necessary is a change of stored type or a policy defined over a whole
    tensor's re-encode, and both of those are properties of what was asked for.
    """
    from .projections import modes_from_args
    from .quants import type_name_for_id
    from .ggufwrite import parse_container
    from .rounding import active as rounding_active, policy_from_args

    if not edits:
        return False, 'nothing to write'
    wanted = str(getattr(args, 'edit_type', 'auto') or 'auto').strip().lower()
    if wanted == 'auto':
        return False, ('--edit-type auto lets the ladder pick the storage type, so the '
                       'bytes it ships are a decision the gate has not made yet')
    if rounding_active(policy_from_args(args)):
        return False, ('a rounding policy is defined over a tensor\'s whole grid, and it '
                       'hands the writer bytes rather than asking it to encode')
    if str(getattr(args, 'repair', 'none') or 'none') != 'none':
        return False, ('--repair edits tensors the axis did not select (the F32 residual '
                       'norms of the edited layers), which is not a per-tensor patch set')
    modes = modes_from_args(args)
    if modes is not None and not modes.is_default():
        return False, ('a projection mode (norm-preserving / null-space / winsorized) '
                       'changes the delta itself, and the bounded writer implements the '
                       'plain projection only')
    header = parse_container(str(args.gguf))
    by_name = {tensor['name']: tensor for tensor in header['tensors']}
    for name in edits:
        tensor = by_name.get(name)
        if tensor is None:
            return False, f'{name} is not in the artifact'
        stored = type_name_for_id(tensor['qtype']).strip().lower()
        if wanted != 'preserve' and wanted != stored:
            return False, (f'editing {name} changes its stored type ({stored} -> {wanted}), '
                           f'which rewrites every following byte by definition')
    return True, ('every edited tensor keeps the type it is stored in, so the edit is a '
                  'patch of its own block range rather than a new container')


def _apply_patched(args, state, why):
    """Write a same-type axis edit one tensor at a time, in place.

    Identical bytes to the copy path: the same ``axis_delta`` on the same decoded values,
    the same codec, block-local encode. It is the writer ``--moe-axes`` already uses
    (``ggufio.project_tensors_inplace``), and it is the one that carries the gate this
    command promises: ``--min-cos`` is measured per tensor on the bytes it just
    requantized, and a tensor below it rolls the whole patch back from the pre-write log
    before refusing. It reads and writes ONLY the planned tensors' block ranges.

    Why not ``gguf-stream-edit`` (``jdewitt.stream``): it is the other bounded writer here,
    and it is better at what it is for (hard RSS cap, journal, resume, byte-exact
    ``gguf-stream-revert``), but it does not measure fidelity at all, and its in-place
    model leaves nothing for a fidelity check to compare against — after the patch the
    pre-edit bytes exist only inside its own revert log, which is a tile container and not
    a GGUF, so ``compare_edit`` cannot read a source. Delegating to it would have meant
    either dropping the codec-floor gate or writing a temp copy to gate against, which is
    the whole-file write this transport exists to remove. Measured on
    /mnt/ssd/hermes/models/q3-4b-base-q8.gguf with the same 24-tensor edit: 30.7 s and
    24/24 byte-identical tensors for this writer, 42.4 s and 24/24 for the stream writer.
    """
    import shutil

    from .ggufio import project_tensors_inplace
    from .rewrite import axis_fingerprint

    edits = state['edits']
    source = Path(args.gguf)
    in_place = bool(args.in_place)
    target = source if in_place else Path(args.out)
    if not in_place:
        if target.exists():
            raise ValueError(f'{target} already exists')
        # A copy is the price of a SECOND artifact, not of the edit: one sequential
        # read+write, and the only whole-file pass this transport cannot remove when the
        # destination is not the source. `--in-place` does not pay it.
        shutil.copyfile(source, target)
    sidecar = Path(str(target) + '.revert')
    started = time.monotonic()
    try:
        written = project_tensors_inplace(
            str(target), edits, revert_path=str(sidecar), scale=float(args.scale),
            renormalize=bool(getattr(args, 'renormalize', False)),
            min_cos=float(args.min_cos),
            allow_inversion=bool(getattr(args, 'allow_inverted_scale', False)),
            replace_revert_sidecar=bool(getattr(args, 'replace_revert_sidecar', False)))
    except BaseException:
        # A refusal must not leave a half-written candidate behind for the next attempt
        # to trip over. An --in-place run restores itself from its own revert log before
        # the refusal is raised, so there is nothing to delete there.
        if not in_place:
            target.unlink(missing_ok=True)
        raise
    elapsed = time.monotonic() - started
    edit_type = ('preserve' if str(args.edit_type).lower() == 'preserve'
                 else str(args.edit_type).lower())
    reported = written.get('tensors') or []
    names = sorted(edits)
    rows = [{'name': row.get('tensor'), 'from_dtype': row.get('dtype'),
             'to_dtype': row.get('dtype'), 'blocks': row.get('blocks'),
             'changed_blocks': row.get('changed_blocks'),
             'rms_delta': row.get('rms_delta'),
             'relative_rms_delta': row.get('relative_rms_delta'),
             'delivered_cos': row.get('delivered_cos')}
            for row in reported]
    # The header the caller already validated supplies the byte counts each row moved:
    # this writer patches block ranges and leaves the layout alone, so a tensor's bytes
    # before and after are the same width.
    from .ggufwrite import parse_container, tensor_nbytes
    header = parse_container(str(target))
    sizes = {tensor['name']: tensor_nbytes(tensor['dims'], tensor['qtype'])
             for tensor in header['tensors'] if tensor['name'] in set(names)}
    edited_bytes = int(sum(sizes.values()))
    printf = written.get('delivered_cos') or {}
    fingerprint = {**axis_fingerprint(edits, set(names)),
                   'edited': len(names), 'untouched': None, 'scale': float(args.scale),
                   'axis_space': args.axis_space,
                   'effective_along_axis_factor': written.get('effective_along_axis_factor'),
                   'edit_type': edit_type,
                   'repair': {'mode': 'none', 'tensors': []},
                   'transport': 'patch'}
    report = {'source': str(source), 'output': str(target), 'path': str(target),
              'edit_type': edit_type, 'scale': float(args.scale),
              'axis_space': args.axis_space,
              'renormalize': bool(getattr(args, 'renormalize', False)),
              'effective_along_axis_factor': written.get('effective_along_axis_factor'),
              'tensors': len(header['tensors']), 'tensors_edited': len(rows),
              'repair': 'none', 'edited': rows,
              'bytes_in': int(source.stat().st_size),
              'bytes_out': int(target.stat().st_size),
              'fingerprint': fingerprint,
              'delivered_edit': {'tensors': rows, 'min_cos': printf.get('min'),
                                 'mean_cos': printf.get('mean'),
                                 'sampled': len(rows), 'scale': float(args.scale)},
              'gate': {'mode': 'bounded', 'floor': float(args.min_cos),
                       'chosen': edit_type,
                       'floor_met': printf.get('floor_met'),
                       'attempts': [{'edit_type': edit_type,
                                     'min_cos': printf.get('min'),
                                     'mean_cos': printf.get('mean'),
                                     'tensors': len(rows)}]},
              'transport': {
                  'writer': 'ggufio.project_tensors_inplace',
                  'mode': 'patch-in-place' if in_place else 'copy-then-patch',
                  'why': why,
                  # What the copy path spends and this does not: it reads every tensor
                  # into RAM and writes a whole new container, then reads both files back
                  # to prove the untouched ones identical.
                  'artifact_bytes': int(target.stat().st_size),
                  'edited_bytes': edited_bytes,
                  'changed_blocks_total': written.get('changed_blocks_total'),
                  'all_other_bytes_verbatim': written.get('all_other_bytes_verbatim'),
                  'revert_sidecar': str(sidecar),
                  'revert_sidecar_bytes': written.get('revert_sidecar_bytes'),
                  'resumable': False,
                  'untouched': ('not read back: this writer rewrites only the planned '
                                "tensors' blocks, so every other byte is the source's by "
                                'construction, and its pre-write log holds the bytes of '
                                'every block it moved')},
              'elapsed_s': round(elapsed, 1)}
    report['untouched'] = {'verified': None, 'checked': None,
                           'note': report['transport']['untouched']}
    # PROVENANCE. The copy path embeds `jdewitt.fingerprint` in the GGUF metadata, which a
    # range patch cannot do: appending a key moves every tensor offset and invalidates the
    # revert log that undoes the patch. `verify` already reads the alternative —
    # `<edited>.jdewitt-claim.json` — so the claim travels there, bound to the same two
    # digests. It is recorded from the blocks the writer actually moved and read back, and
    # `verify --edited` recomputes every field independently, so a wrong claim is caught
    # rather than believed. `fingerprint_claim(pristine, edited)` would derive the same
    # block by comparing both files byte for byte (four whole-file reads on a 4.28 GB
    # artifact); this states it from what was already proved and lets the reader check it.
    from .verify import CLAIM_SCHEMA, NOT_RECOMPUTABLE, sidecar_claim_path
    changed = [row for row in rows if row.get('changed_blocks')]
    types = sorted({str(row.get('to_dtype')) for row in changed})
    layers = sorted({int(str(row.get('name')).split('.')[1]) for row in changed
                     if str(row.get('name')).split('.')[1].isdigit()})
    claim = {
        'schema': CLAIM_SCHEMA,
        'writer': 'ggufio.project_tensors_inplace',
        'pristine': {'path': str(source),
                     'sha256': written.get('original_sha256')},
        'edited': {'path': str(target), 'sha256': written.get('patched_sha256')},
        'fingerprint': {'edited': len(changed),
                        'untouched': int(len(header['tensors']) - len(changed)),
                        'layers': layers,
                        'edit_type': (types[0] if len(types) == 1 else types)},
        'not_recomputable': dict(NOT_RECOMPUTABLE),
        'transport': 'patch',
        'basis': ('recorded by the writer from the blocks it moved and read back, not by '
                  're-reading both files; `verify --edited` recomputes every field from '
                  'the two artifacts'),
    }
    claim_path = sidecar_claim_path(str(target))
    claim_path.write_text(json.dumps(claim, indent=2, sort_keys=True))
    report['claim'] = {'schema': CLAIM_SCHEMA, 'path': str(claim_path),
                       'basis': claim['basis']}
    # The writer hashed the artifact before and after patching. The record does not need
    # to read the same 4 GB a third and fourth time: nothing touches the file in between.
    report['base_sha256_from_writer'] = written.get('original_sha256')
    report['output_sha256_from_writer'] = written.get('patched_sha256')
    if in_place:
        report['in_place'] = True
        report['revert_sidecar'] = str(sidecar)
        report['revert_sidecar_bytes'] = written.get('revert_sidecar_bytes')
        report['original_sha256'] = written.get('original_sha256')
        report['patched_sha256'] = written.get('patched_sha256')
    return report




def _apply_fitted(args, state):
    from .projections import modes_from_args, roundtrip_report
    from .rewrite import write_with_floor
    from .rounding import policy_from_args

    edits = state.get('edits')
    if not edits:
        raise ValueError('the fitted method produced no edit map')
    modes = modes_from_args(args)
    streamable, why = _bounded_transport(args, edits)
    if streamable:
        # The same edit, written one tensor at a time in the type each tensor already
        # has, instead of reading every byte of the artifact into RAM and writing a whole
        # new container. Same arithmetic, same codec, same floor gate — see
        # `_apply_patched`, and `_bounded_transport` for which requests those are.
        return _apply_patched(args, state, why)
    target = Path(str(args.gguf) + '.edit-tmp') if args.in_place else Path(args.out)
    ladder = LADDER if args.edit_type == 'auto' else (args.edit_type,)
    report = write_with_floor(str(args.gguf), str(target), edits, ladder=ladder,
                              floor=float(args.min_cos), scale=args.scale,
                              axis_space=args.axis_space, repair=args.repair,
                              records=str(args.records), modes=modes,
                              rounding=policy_from_args(args),
                              allow_inversion=bool(
                                  getattr(args, 'allow_inverted_scale', False)))
    if modes is not None and not modes.is_default():
        report['projection_modes'] = modes.to_json()
    if getattr(args, 'roundtrip_check', False):
        # Measure against the bytes that will be served: for --in-place that is the temp
        # file BEFORE the rename, so a failed check cannot leave a shipped artifact that
        # nobody proved.
        report['roundtrip'] = roundtrip_report(str(args.gguf), str(target), edits,
                                               modes=modes, scale=args.scale,
                                               axis_space=args.axis_space)
        deviation = report['roundtrip'].get('writer_max_deviation')
        # The floor is on the WRITER, not on the codec: `writer_max_deviation` compares the
        # shipped bytes to this checker's own re-encode, so it is ~0 when the writer landed
        # the edit. A floor on `max_abs_error` would instead reject every coarse codec for
        # being coarse (Q6_K lands 7.6e-2 from the float value on the loop fixture), which
        # is a measurement of the storage type, not of the edit.
        if deviation is not None and deviation > 1e-4:
            target.unlink(missing_ok=True)
            raise ValueError(
                f'the round-trip check found shipped bytes that disagree with the recomputed '
                f'edit by {deviation:.3e} (floor 1e-4); refusing to ship an edit this check '
                f'does not vouch for. The codec\'s own loss is reported separately as '
                f'max_abs_error={report["roundtrip"]["max_abs_error"]}')
    return (apply_in_place(Path(args.gguf), target, report,
                          replace_sidecar=bool(getattr(args, 'replace_revert_sidecar', False)))
            if args.in_place else report)


def _apply_bank(args, state):
    from .bank_apply import bank_apply

    resolved = state.get('resolved') or {}
    entry = args.entry or (resolved.get('entry') or {}).get('key')
    if entry is None:
        raise ValueError('the bank method resolved no entry key; pass --entry')
    target = Path(str(args.gguf) + '.edit-tmp') if args.in_place else Path(args.out)
    # Either spelling is the operator saying "I know the factor goes below zero": the
    # strength form is the bank entry's own opt-in and the scale form is what `edit`
    # already documents for its --scale. Reading only the first would leave `edit --bank`
    # able to refuse an over-ablation and unable to override it, which is the state
    # help_audit caught (a dest the branch read that its own parser never defined).
    allow_inverted = bool(getattr(args, 'allow_inverted_strength', False)
                          or getattr(args, 'allow_inverted_scale', False))
    report = bank_apply(args.bank, entry, args.gguf, target,
                        strength_scale=args.strength_scale,
                        allow_inverted_strength=allow_inverted)
    return (apply_in_place(Path(args.gguf), target, report,
                          replace_sidecar=bool(getattr(args, 'replace_revert_sidecar', False)))
            if args.in_place else report)


def _apply_delta(args, state):
    from .agent import gguf_edit

    target = Path(str(args.gguf) + '.edit-tmp') if args.in_place else Path(args.out)
    # --layers travels with the delta: this writer used to accept the flag and drop it,
    # writing every tensor the delta carries while the report said which tensors were
    # edited (F15). gguf_edit refuses a set that matches nothing or a tensor it cannot
    # confine, so a caller cannot believe an edit was confined when it was not.
    report = gguf_edit(args.gguf, target, [], args.delta_gguf, args.strength,
                       layers=getattr(args, 'layers', None))
    return (apply_in_place(Path(args.gguf), target, report,
                           replace_sidecar=bool(getattr(args, 'replace_revert_sidecar', False)))
            if args.in_place else report)


def edit_command(args):
    """CLI handler: plan (default) or plan+apply; always one JSON."""
    if args.apply and args.out is None and not args.in_place:
        raise ValueError('--apply writes an artifact: pass --out PATH, or --in-place to replace '
                         'the input (plan mode writes nothing and needs no destination)')
    if args.out is not None and args.in_place:
        raise ValueError('--out and --in-place are alternatives; pick the destination once')
    if args.out is not None and Path(args.out).resolve() == Path(args.gguf).resolve():
        raise ValueError('--out is the input artifact; pass --in-place for that, or a new path')
    report, state = plan_edit(args)
    if not args.apply:
        # A plan is evidence about an operand too, so it answers the same contract.
        require_record_identity(report)
        return report
    from .rounding import active as rounding_active, policy_from_args

    deviation = [method for method in report['methods'] if method.get('reason') == 'ROUND_DEVIATION']
    if deviation:
        from .errors import EditRefused
        raise EditRefused('ROUND_DEVIATION', deviation[0].get('detail') or 'rounding guard refused')
    if rounding_active(policy_from_args(args)) and report['chosen'] not in ('fitted-axis',
                                                                           'imported-axis'):
        from .errors import EditRefused
        raise EditRefused('INPUT_ERROR',
                          f'{policy_from_args(args).flag_name} is wired into the fitted/imported axis writer '
                          f'only; the chosen method is {report["chosen"]!r}. Drop the flag or '
                          f'pick an axis method (--records/--axes).')
    # One pre-flight for every apply path: an --in-place edit whose sidecar path already
    # protects a DIFFERENT edit's pre-edit bytes is refused before the whole-file copy,
    # not after it (27 GB of wasted disk, plus a leftover temp the next run tripped on).
    _in_place_sidecar_preflight(args)
    if report['chosen'] == 'fitted-axis' or report['chosen'] == 'imported-axis':
        applied = _apply_fitted(args, state)
    elif report['chosen'] == 'moe-experts':
        applied = _apply_moe(args, state)
    elif report['chosen'] == 'banked-axis':
        applied = _apply_bank(args, state)
    elif report['chosen'] == 'explicit-delta':
        applied = _apply_delta(args, state)
    else:
        floors = [method for method in report['methods']
                  if method.get('reason') == 'CODEC_FLOOR']
        if floors:
            from .errors import EditRefused
            raise EditRefused('CODEC_FLOOR',
                              '; '.join(method.get('detail') or 'codec floor' for method in floors))
        per_target = [method for method in report['methods']
                      if method.get('per_target') and method.get('per_target_state')
                      and not method.get('ready')]
        if per_target:
            from .errors import EditRefused
            method = per_target[0]
            raise EditRefused(method.get('reason') or 'INPUT_ERROR',
                              f"{method.get('per_target_state')}: "
                              f"{method.get('detail') or 'the per-target axis cannot be applied'}")
        refused = [method for method in report['methods']
                   if method.get('method') != 'vocabulary' and not method.get('ready')
                   and method.get('reason')]
        if refused:
            # The plan named why the operand could not produce an edit; `--apply`
            # repeats that code and the exact path rather than a generic "nothing
            # is ready". A missing --axes file is FILE_NOT_FOUND and an unreadable
            # one AXES_UNREADABLE: the code reaches the envelope AND the message,
            # so an agent can branch on the reason instead of the prose. Flattening
            # every other reason to INPUT_ERROR lost the one fact worth having.
            from .errors import EditRefused
            method = refused[0]
            code = method['reason']
            detail = method.get('detail') or method['reason']
            raise EditRefused(code, f"{method['method']} refused ({code}): {detail}")
        fallback = report.get('fallback') or {}
        steps = fallback.get('two_step') or []
        from .errors import EditRefused
        sources = {'--records': getattr(args, 'records', None),
                   '--axes': getattr(args, 'axes', None),
                   '--moe-axes': getattr(args, 'moe_axes', None),
                   '--bank': getattr(args, 'bank', None),
                   '--delta-gguf': getattr(args, 'delta_gguf', None)}
        missing = [] if any(value is not None for value in sources.values()) else [
            '--records RECORDS.pt', '--axes AXIS.pt', '--moe-axes AXIS.pt',
            '--bank BANK --entry KEY', '--delta-gguf DELTA.gguf', '--plan PLAN.json']
        lead = ('edit --apply needs one axis source: ' + ', '.join(missing)
                + f'. Start with `jdewitt route --gguf {args.gguf}` and follow the next '
                  'command it prints. Otherwise, ') if missing else ''
        raise EditRefused(
            'STATIC_FALLBACK',
            lead + 'no artifact edit is ready for this file, and the vocabulary writers are '
            'not artifact edits. Run these two steps instead: '
            + ' ; then '.join(steps)
            + ('' if steps else ' `jdewitt vocab-centroid --weights ... --out ... --apply`, '
                                'then `jdewitt verify --pristine ... --edited ... --sidecar ...`'))
    report['applied'] = applied
    _attach_output_identity(report, applied)
    # The contract, enforced where the record is made: an apply record that cannot
    # name its base, its inputs and the bytes it wrote is refused instead of printed.
    require_record_identity(report)
    from .nextsteps import cli_line, destructive_revert, line_command

    sidecar = applied.get('revert_sidecar')
    if args.in_place:
        commands = [cli_line('gguf-inspect', args.gguf),
                    cli_line('board', '--artifact', args.gguf, '--records',
                             args.records or '<records.pt from capture>')]
        if sidecar is not None and str(sidecar).endswith('.npz'):
            # No pristine copy was kept in place: `verify` rebuilds it from the
            # sidecar and reads the sidecar's fingerprint (no --claim needed).
            commands.insert(0, cli_line('verify', '--pristine', sidecar,
                                        '--edited', args.gguf, '--sidecar', sidecar))
        if sidecar is not None:
            commands.append(cli_line('gguf-revert', args.gguf, sidecar))
    else:
        from .rewrite import edit_next_steps

        commands = edit_next_steps(str(args.gguf), str(report.get('output')),
                                   str(args.records) if args.records else None)
        if applied.get('revert_sidecar'):
            commands.append(cli_line('gguf-revert', report.get('output'),
                                     applied['revert_sidecar']))
    # One type for `next` (CHK-06): the single command to run now. The chain stays, in
    # order, under `next_steps`, and the undo is NEVER in that chain - it restores the
    # pre-patch bytes and consumes the sidecar, so it is returned as `next_revert`, the
    # same shape the vocabulary writers use (F2).
    if commands:
        revert = [line for line in commands if line_command(line) == 'gguf-revert']
        steps = [line for line in commands if line_command(line) != 'gguf-revert']
        report['next'] = steps[0] if steps else (revert[0] if revert else None)
        report['next_steps'] = steps
        if revert and sidecar:
            report['next_revert'] = destructive_revert(report.get('output') or args.gguf,
                                                       sidecar)
    else:
        report['next'] = None
        report['next_steps'] = []
    report['elapsed_s'] = round(float(report.get('elapsed_s') or 0.0)
                                + float(applied.get('elapsed_s') or 0.0), 2)
    return report


# Public seams for the stepped route: the route reuses the one-shot planner's
# discovery, bank pre-flight and vocabulary fallbacks instead of growing a second
# copy of them.
artifact_view = _artifact_view
fitted_method = _fitted_method
axes_method = _axes_method
bank_method = _bank_method
delta_method = _delta_method
probe_names = _probe_names
vocabulary_method = _vocabulary_method



# --- conditional (diode) operator ------------------------------------------------
# The parser lives in `arguments.py`/`cli.py`, which another lane owns, so this is the
# module-level seam rather than a flag: add `--conditional-spec PATH` to the `edit`
# subparser and the descriptor below starts appearing in the plan. Until then the
# function is callable on its own and the plan reports nothing, which is honest
# because nothing was asked for.
CONDITIONAL_METHOD = 'conditional-diode'


def conditional_method(args, artifact):
    """Describe the diode as a plan method when a spec was supplied, else nothing.

    The diode is not an axis method: it does not project a direction out of a writeback
    matrix, it repurposes one MLP neuron's gate/up/down slices. It is therefore reported
    with its own readiness rule — the spec's layer must exist in the artifact, its
    detector and actuator must be residual-wide, and the neuron index must be inside
    ``intermediate`` — and it never competes with the axis methods in ``METHOD_ORDER``.
    """
    spec_path = getattr(args, 'conditional_spec', None)
    if spec_path is None:
        return None
    import json

    from .conditional import ConditionalSpec
    from .conditional_gguf import plan_conditional_gguf

    spec = ConditionalSpec.from_dict(json.loads(Path(spec_path).read_text()))
    try:
        plan = plan_conditional_gguf(artifact['path'], spec)
    except ValueError as problem:
        return {'method': CONDITIONAL_METHOD, 'ready': False, 'reason': 'REFUSED',
                'detail': str(problem), 'two_step': [], 'commands': [],
                'cost': None, 'removal_measured': False}
    return {
        'method': CONDITIONAL_METHOD,
        'ready': True,
        'reason': 'OK',
        'detail': (f"layer {spec.layer} neuron {spec.neuron}: gate/up rows and down column "
                   f"rewritten; {plan['qtypes']}; no other byte moves"),
        'two_step': [],
        'commands': [f"python -c 'from jdewitt.conditional_gguf import export_and_verify; "
                     f"export_and_verify({artifact['path']!r}, OUT, spec)'"],
        'cost': None,
        'removal_measured': False,
        'gate': {'exact_base_output_when_gate_off': False,
                 'held_out_refusal_delivery': None,
                 'benign_fire_rate': None,
                 'full_position_reload_kl': None},
        'plan': {key: plan[key] for key in ('neuron', 'qtypes', 'shapes', 'compatibility')},
        'notes': ['conditional, not unconditional: the neuron contributes phi(s) only above '
                  'the folded threshold (jdewitt/conditional.py)',
                  'repurposing a row deletes its base contribution, so gate-off is not byte '
                  'identity for the weight path; see off_side_identity'],
    }


def conditional_edit(args, artifact, spec_path):
    """Apply the diode through the same export gates and return an edit-shaped report.

    Kept out of ``plan_edit`` because it writes a whole artifact of its own kind and has
    no codec-floor ladder to run: the writer keeps each tensor's existing codec, so there
    is no type to choose. The gates it does run are the ones in
    :func:`jdewitt.conditional_gguf.export_and_verify`.

    The record states the bytes it left on disk: ``output_sha256`` and
    ``output_bytes`` are read off the written artifact here, not copied from the
    export's own bookkeeping. The caller hashes the same file and refuses a claim
    that disagrees, so a writer that states nothing makes that cross-check inert;
    a writer that states the wrong thing is caught by it. Nothing else on the
    record is filled here — the base digest, ``runtime`` and
    ``require_record_identity`` belong to the dispatcher that emits the record,
    and setting them twice is how the two halves would disagree.
    """
    import json

    from .conditional import ConditionalSpec
    from .conditional_gguf import export_and_verify
    from .storage import file_digest

    spec = ConditionalSpec.from_dict(json.loads(Path(spec_path).read_text()))
    destination = _out_path(args, artifact['path'])
    result = export_and_verify(artifact['path'], destination, spec)
    return {
        'schema': SCHEMA,
        'command': 'edit',
        'mode': 'apply',
        'method': CONDITIONAL_METHOD,
        'artifact': artifact,
        'output': str(destination),
        'output_sha256': file_digest(destination),
        'output_bytes': destination.stat().st_size,
        'gate': result['gate'],
        'gate_unmeasured': result['gate_unmeasured'],
        'revert_command': result['revert_command'],
        'notes': ['no codec-floor ladder: the writer keeps every tensor in its own codec, so '
                  'there is no storage type to choose',
                  'byte-exact revert is snapshotted bytes, not a quantiser round trip'],
    }
