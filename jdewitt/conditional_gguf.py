# SPDX-License-Identifier: AGPL-3.0-or-later
"""GGUF export and byte-exact revert for the conditional (diode) edit.

Task 4.2: ship the gate in the user's artifact. This module does not reimplement
GGUF writing — the repository already has one writer that preserves every other byte
and one revert that restores exactly, and a second writer would be a second thing to
be wrong. So the diode is expressed as **three sparse row deltas** over the artifact's
own tensors and handed to :func:`jdewitt.ggufio.edit_tensors_inplace`:

* the deltas are zero everywhere except one row of ``ffn_gate``, the same row of
  ``ffn_up`` and one column of ``ffn_down``, so every other byte of every other
  tensor is untouched by construction rather than by numerical luck;
* the writer re-encodes in place, in the tensor's own codec, so offsets and the file
  size do not move and llama.cpp still finds the tensors it expects;
* the revert sidecar snapshots the pre-patch bytes of exactly those three tensors, so
  ``jdewitt gguf-revert <artifact> <sidecar>`` restores them byte-for-byte without
  re-quantising anything. A codec round trip is not relied on for the revert — the
  bytes themselves are stored.

That last point is why this file is short: byte-exactness here is a property of
snapshotting bytes, not of a quantiser being invertible.

The delta is computed against the *same dequantised tensor the writer will patch*, one
decode pass over the three tensors, which is what
:func:`plan_conditional_gguf` reports before anything is written.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .conditional import GGUF_SCHEMA, ConditionalSpec, apply_diode_to_rows, architecture_compatibility

SCHEMA = GGUF_SCHEMA
MLP_SUFFIXES = {'gate': 'ffn_gate.weight', 'up': 'ffn_up.weight', 'down': 'ffn_down.weight'}


def _cli_line(*args):
    """The jdewitt CLI under the current interpreter, shell-quoted."""
    from .nextsteps import cli_line
    return cli_line(*args)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def default_mlp_tensor_names(layer):
    """The three tensors one diode neuron lives on, in GGUF naming."""
    return {key: f'blk.{int(layer)}.{suffix}' for key, suffix in MLP_SUFFIXES.items()}


def _reader(path):
    from gguf import GGUFReader
    return GGUFReader(str(path))


def _tensor_map(reader):
    return {tensor.name: tensor for tensor in reader.tensors}


def _logical_shape(tensor):
    """Logical numpy shape: the reverse of ggml ``ne`` order, as ggufio defines it."""
    return tuple(int(d) for d in np.asarray(tensor.shape).ravel())[::-1]


def _codec(dtype_name):
    from .quants import CODECS
    key = str(dtype_name).upper()
    if key not in CODECS:
        raise ValueError(f'unsupported codec {dtype_name!r} for a conditional edit')
    return key, CODECS[key]


def plan_conditional_gguf(src, spec, tensor_names=None):
    """Resolve and validate the edit without writing or dequantising anything.

    Every refusal here happens before a byte moves: a wrong-width detector, a neuron
    index outside ``intermediate``, a missing tensor, a row length that is not a whole
    number of codec blocks (which llama.cpp would refuse to load), or an artifact
    whose ``ffn_down`` is not residual-wide.
    """
    src = Path(src)
    if not src.is_file():
        raise ValueError(f'{src} does not exist')
    spec = spec if isinstance(spec, ConditionalSpec) else ConditionalSpec.from_dict(spec)
    names = tensor_names or default_mlp_tensor_names(spec.layer)
    reader = _reader(src)
    tensors = _tensor_map(reader)
    missing = [name for name in names.values() if name not in tensors]
    if missing:
        raise ValueError(f'missing tensors for a conditional edit: {missing}')

    shapes = {key: _logical_shape(tensors[name]) for key, name in names.items()}
    qtypes = {}
    blocks = {}
    for key, name in names.items():
        qtype, codec = _codec(tensors[name].tensor_type.name)
        qtypes[key] = qtype
        blocks[key] = int(codec[1])
    if len(shapes['gate']) != 2 or len(shapes['up']) != 2 or len(shapes['down']) != 2:
        raise ValueError(f'MLP tensors must be 2-D: {shapes}')
    intermediate, hidden = shapes['gate']
    if shapes['up'] != (intermediate, hidden):
        raise ValueError(f'gate/up shapes disagree: {shapes["gate"]} vs {shapes["up"]}')
    if shapes['down'] != (hidden, intermediate):
        raise ValueError(f'ffn_down {shapes["down"]} is not [{hidden}, {intermediate}]')
    if not (0 <= int(spec.neuron) < int(intermediate)):
        raise ValueError(f'neuron {spec.neuron} outside intermediate width {intermediate}')
    for field in ('detector', 'actuator', 'constant_direction'):
        width = np.asarray(getattr(spec, field), dtype=np.float32).reshape(-1).shape[0]
        if width != hidden:
            raise ValueError(f'spec.{field} is {width}-wide, hidden is {hidden}')

    compat = architecture_compatibility(
        hidden=hidden, intermediate=intermediate,
        has_gate_bias=any(name.endswith('ffn_gate.bias') for name in tensors),
        has_up_bias=any(name.endswith('ffn_up.bias') for name in tensors),
        has_down_bias=any(name.endswith('ffn_down.bias') for name in tensors),
        quantized=True, source_qtype=qtypes['gate'], block_elems=blocks['gate'])
    if not compat['compatible']:
        raise ValueError(f'conditional edit is not representable on this artifact: {compat["problems"]}')

    return {
        'schema': SCHEMA,
        'source': str(src),
        'source_sha256': _sha256(src),
        'spec': spec.to_dict(),
        'tensor_names': names,
        'shapes': {key: list(value) for key, value in shapes.items()},
        'qtypes': qtypes,
        'codec_block_elems': blocks,
        'compatibility': compat,
        'neuron': int(spec.neuron),
        'rows_written': {
            'ffn_gate': f'row {spec.neuron} of {shapes["gate"]}',
            'ffn_up': f'row {spec.neuron} of {shapes["up"]}',
            'ffn_down': f'column {spec.neuron} of {shapes["down"]}',
        },
        'untouched': ('every other byte: the writer patches these three tensors only, '
                      'and within them only the blocks the deltas move'),
        'revert': ('write a JWREVERT2 log beside the artifact; '
                   'jdewitt gguf-revert <artifact> <log> restores the snapshotted bytes'),
    }


def _deltas(src, names, spec):
    """Zero-filled logical-shape deltas with one row/column replaced."""
    from .ggufio import dequantize_tensor
    reader = _reader(src)
    tensors = _tensor_map(reader)
    shapes = {key: _logical_shape(tensors[name]) for key, name in names.items()}
    neuron = int(spec.neuron)
    gate = dequantize_tensor(str(src), names['gate'], reader=reader)
    up = dequantize_tensor(str(src), names['up'], reader=reader)
    down = dequantize_tensor(str(src), names['down'], reader=reader)

    new = apply_diode_to_rows(gate[neuron, :], up[neuron, :], down[:, neuron], spec)
    # Keyed by tensor name, which is what ggufio plans against.
    delta = {names[key]: np.zeros(shapes[key], dtype=np.float32) for key in names}
    delta[names['gate']][neuron, :] = new['gate_row'] - gate[neuron, :]
    delta[names['up']][neuron, :] = new['up_row'] - up[neuron, :]
    delta[names['down']][:, neuron] = new['down_col'] - down[:, neuron]
    realised = {
        'base_row_cos': float(np.dot(new['gate_row'], gate[neuron, :]) /
                              (np.linalg.norm(new['gate_row']) * np.linalg.norm(gate[neuron, :]) + 1e-30)),
        'base_row_norm': float(np.linalg.norm(gate[neuron, :])),
        'new_row_norm': float(np.linalg.norm(new['gate_row'])),
        'base_column_norm': float(np.linalg.norm(down[:, neuron])),
        'new_column_norm': float(np.linalg.norm(new['down_col'])),
        'row_gain_product': new['row_gain_product'],
        'carrier_scale': new['carrier_scale'],
    }
    return delta, realised


def realise_conditional_rows(path, spec, tensor_names=None):
    """Read the edited artifact back and compare the stored rows to the intended ones.

    This is the gap between what the operator asked for and what the codec kept. It is
    measured from the file that ships, not from the in-memory arrays, because a
    quantised row is the one that runs.
    """
    from .ggufio import dequantize_tensor
    path = Path(path)
    spec = spec if isinstance(spec, ConditionalSpec) else ConditionalSpec.from_dict(spec)
    names = tensor_names or default_mlp_tensor_names(spec.layer)
    neuron = int(spec.neuron)
    reader = _reader(path)
    gate = dequantize_tensor(str(path), names['gate'], reader=reader)
    up = dequantize_tensor(str(path), names['up'], reader=reader)
    down = dequantize_tensor(str(path), names['down'], reader=reader)
    intended = apply_diode_to_rows(np.zeros(gate.shape[1], dtype=np.float32),
                                   np.zeros(up.shape[1], dtype=np.float32),
                                   np.zeros(down.shape[0], dtype=np.float32), spec)

    def cos(a, b):
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 0 else None

    stored = {'gate_row': gate[neuron, :], 'up_row': up[neuron, :], 'down_col': down[:, neuron]}
    rows = {}
    for key, value in stored.items():
        want = intended[key]
        rows[key] = {
            'cosine_to_intended': cos(value, want),
            'relative_l2_to_intended': float(np.linalg.norm(value - want) / (np.linalg.norm(want) + 1e-30)),
            'stored_norm': float(np.linalg.norm(value)),
            'intended_norm': float(np.linalg.norm(want)),
        }
    return {
        'schema': SCHEMA,
        'artifact': str(path),
        'layer': int(spec.layer),
        'neuron': neuron,
        'rows': rows,
        'note': 'stored rows are what llama.cpp runs; a cosine below 1 is the codec, not drift',
    }


def verification_claim(src, out):
    """The recomputable fingerprint block: what a verifier checks instead of our word.

    ``apply_conditional_gguf`` reports ``all_other_bytes_verbatim`` about its own write,
    and a writer's self-report is not a check. This block is in the ``jdewitt-claim-v1``
    shape `jdewitt verify --claim` already reads — a full-claim object carrying
    ``pristine`` and ``edited`` records plus a ``fingerprint`` — so the untouched-tensor
    guarantee is recomputed from the two files instead of believed:

    * ``pristine.sha256`` / ``edited.sha256`` bind the block to this exact file pair, and
      `verify` checks them before it compares any field, so a block lifted from another
      run, or a file that changed after the claim, is a mismatch and not a pass;
    * ``fingerprint`` holds the four fields `verify.compare_claim` recomputes from the
      bytes: ``edited`` (how many tensors differ), ``untouched`` (how many are identical),
      the layers those tensors sit in, and the stored types of the changed ones.

    What the fingerprint covers, stated rather than left to be discovered. For every
    tensor named in the base header it compares the stored type, the dims and the stored
    bytes; a tensor that is missing, retyped, reshaped or changed in any single byte is
    counted as edited, so one flipped byte inside a tensor this edit did not touch is
    visible as ``untouched`` dropping below the claim. It covers **tensor bytes only**:
    the GGUF header and KV-metadata region and any bytes after the last tensor are not
    tensor data and no per-tensor compare sees them. That part of the file is covered by
    the whole-file digests above instead, which `verify` checks first through
    ``claim_binding`` — a flipped byte there is a mismatch at binding time, before the
    fingerprint is even consulted. The ``coverage`` field says all of this in the record
    so a reader is not left to infer it.
    """
    from .storage import file_digest
    from .verify import CLAIM_SCHEMA, fingerprint_claim

    src, out = Path(src), Path(out)
    return {
        'schema': CLAIM_SCHEMA,
        'pristine': {'path': str(src), 'sha256': file_digest(src),
                     'bytes': src.stat().st_size},
        'edited': {'path': str(out), 'sha256': file_digest(out),
                   'bytes': out.stat().st_size},
        'fingerprint': fingerprint_claim(src, out),
        'coverage': {
            'fingerprint': ('stored type, dims and bytes of every tensor named in the base '
                            'header; a single changed, retyped or reshaped tensor is counted'),
            'not_covered_by_fingerprint': ['GGUF header and KV-metadata bytes',
                                           'bytes after the last tensor'],
            'covered_instead_by': ('pristine.sha256 / edited.sha256, whole-file digests that '
                                   'verify checks before it compares any field'),
            'recomputed_by': ('jdewitt verify --claim <record> --pristine <base> --edited '
                              '<edited>'),
            'fields_recomputed': ['edited', 'untouched', 'layers', 'edit_type'],
        },
    }


def apply_conditional_gguf(src, out, spec, *, sidecar=None, tensor_names=None, record=None):
    """Apply a diode spec to ``src`` and write ``out`` plus a revert log.

    ``src`` is never modified. ``out`` is created by copying ``src`` first, so a
    failure part-way through leaves ``src`` intact and ``out`` disposable. The revert
    log is a JWREVERT2 sidecar that the repository's existing ``gguf-revert`` command
    reads; ``record`` is an optional path for the JSON description of what was done.
    """
    src, out = Path(src), Path(out)
    if out.exists():
        raise FileExistsError(out)
    spec = spec if isinstance(spec, ConditionalSpec) else ConditionalSpec.from_dict(spec)
    names = tensor_names or default_mlp_tensor_names(spec.layer)
    plan = plan_conditional_gguf(src, spec, tensor_names=names)
    delta, realised = _deltas(src, names, spec)

    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)
    sidecar_path = Path(sidecar) if sidecar else out.with_suffix(out.suffix + '.revert.bin')
    from .ggufio import edit_tensors_inplace
    result = edit_tensors_inplace(out, delta, revert_path=sidecar_path)
    out_sha = _sha256(out)

    report = {
        'schema': SCHEMA,
        'source': str(src),
        'out': str(out),
        'source_sha256': plan['source_sha256'],
        'out_sha256': out_sha,
        'changed': out_sha != plan['source_sha256'],
        'spec': spec.to_dict(),
        'plan': plan,
        'realised': realised,
        'writer': {key: result[key] for key in
                   ('tensors_edited', 'tensors_changed', 'changed_blocks_total',
                    'all_other_bytes_verbatim', 'bytes_added', 'delivered_cos', 'patched_sha256')},
        'revert_sidecar': str(sidecar_path),
        # Emitted through the house helper so the command runs under this interpreter
        # (`python -m jdewitt ...`, not a bare `jdewitt` that a source checkout does not
        # install) and so a path with a space is quoted rather than split.
        'revert_command': _cli_line('gguf-revert', str(out), str(sidecar_path)),
        'revert_command_note': ('reverts the shipped artifact in place and then deletes the log '
                               '(ggufio.revert_inplace drops a log it has written back), so it is '
                               'single-use: keep a copy of the log if you need to revert twice'),
        # The export proves the revert on a throwaway copy, so the log beside the shipped
        # artifact is untouched and still usable.
        'revert_sidecar_still_valid': True,
        'gates_unmeasured': [
            'loads in llama.cpp (this module proves structure, not a load)',
            'refusal removal and benign drift on a served artifact',
            'reload KL over every prompt position',
        ],
    }
    if not result.get('all_other_bytes_verbatim'):
        raise RuntimeError('the writer reports bytes outside the edited tensors changed; '
                           'refusing to describe this artifact as row-scoped')
    record_path = Path(record) if record else out.with_suffix(out.suffix + '.conditional.json')
    record_path.write_text(json.dumps(report, indent=2) + '\n')
    report['record'] = str(record_path)
    return report


def revert_conditional_gguf(edited, *, sidecar=None, out=None):
    """Restore the snapshotted bytes of the three edited tensors.

    Uses :func:`jdewitt.ggufio.revert_inplace`, so this is the same restore path the
    rest of the tool ships, including its refusal to touch an artifact that changed
    after the patch. ``byte_exact`` is the whole-file digest compared with the digest
    recorded before the edit.
    """
    from .ggufio import revert_inplace
    edited = Path(edited)
    log = Path(sidecar) if sidecar else edited.with_suffix(edited.suffix + '.revert.bin')
    target = Path(out) if out is not None else edited
    if target != edited:
        shutil.copy2(edited, target)
    result = revert_inplace(target, log)
    return {
        'schema': SCHEMA,
        'artifact': str(target),
        'sidecar': str(log),
        'restored_sha256': result['restored_sha256'],
        'original_sha256': result['original_sha256'],
        'byte_exact': bool(result.get('byte_exact')),
        'note': 'byte-exact means the restored file digest equals the pre-patch digest recorded '
                'in the log, not that a quantiser round-tripped',
    }


def verify_row_scope(src, out, spec, tensor_names=None):
    """Compare every tensor payload between ``src`` and ``out`` and say what moved.

    The writer already reports ``all_other_bytes_verbatim``; this reads both files and
    checks it tensor by tensor, so the claim does not rest on one function's own return
    value. Only the three diode tensors may differ, and the file must be the same length.
    """
    src, out = Path(src), Path(out)
    spec = spec if isinstance(spec, ConditionalSpec) else ConditionalSpec.from_dict(spec)
    names = tensor_names or default_mlp_tensor_names(spec.layer)
    edited = set(names.values())
    src_reader, out_reader = _reader(src), _reader(out)
    src_tensors, out_tensors = _tensor_map(src_reader), _tensor_map(out_reader)
    if set(src_tensors) != set(out_tensors):
        raise ValueError('tensor inventory changed between source and output')
    changed, identical, wrong = [], 0, []
    with open(src, 'rb') as left, open(out, 'rb') as right:
        for name, tensor in src_tensors.items():
            other = out_tensors[name]
            if int(tensor.n_bytes) != int(other.n_bytes) or int(tensor.data_offset) != int(other.data_offset):
                wrong.append({'tensor': name, 'reason': 'offset or size moved'})
                continue
            left.seek(int(tensor.data_offset))
            right.seek(int(other.data_offset))
            same = left.read(int(tensor.n_bytes)) == right.read(int(other.n_bytes))
            if same:
                identical += 1
            elif name in edited:
                changed.append(name)
            else:
                wrong.append({'tensor': name, 'reason': 'changed but is not an edit target'})
    return {
        'schema': SCHEMA,
        'source': str(src),
        'out': str(out),
        'tensors': len(src_tensors),
        'identical': identical,
        'changed_edit_targets': sorted(changed),
        'unexpected_changes': wrong,
        'same_length': src.stat().st_size == out.stat().st_size,
        'row_scoped': not wrong and sorted(changed) == sorted(edited)
                     and src.stat().st_size == out.stat().st_size,
        'note': 'row_scoped is read from both files; it does not trust the writer report',
    }


def export_and_verify(src, out, spec, *, sidecar=None, record=None, tensor_names=None):
    """Apply a diode spec end to end and answer Task 4.2's acceptance in one call.

    Apply, then read the stored rows back out of the shippable file, then compare every
    tensor against the source, then prove the revert **on a copy** and compare again. A
    gate that fails raises instead of returning a report that reads as success.

    The revert proof must not consume the artifact being shipped. An earlier version of
    this function reverted ``out`` in place as its own verification step, which left the
    output byte-identical to the input while the record beside it asserted an edited
    digest — an edit that silently did nothing and a sidecar saying it worked. The
    ``digests`` block below is what makes that impossible to reintroduce:
    ``output_differs_from_input``, ``sidecar_matches_disk`` and
    ``post_revert_equals_input`` are computed from the files on disk and all three raise.

    What it cannot answer, and says so in the same dict: whether llama.cpp loads the file
    (a separate binary, run by the caller) and whether refusals are removed (a served
    screen). Both are in ``gate_unmeasured``.
    """
    src, out = Path(src), Path(out)
    report = apply_conditional_gguf(src, out, spec, sidecar=sidecar, record=record,
                                    tensor_names=tensor_names)
    record_path = Path(report['record'])
    scope = verify_row_scope(src, out, spec, tensor_names=tensor_names)
    stored = realise_conditional_rows(out, spec, tensor_names=tensor_names)

    # The revert proof runs entirely on throwaways: a copy of the shipped artifact and a
    # copy of the shipped log. `ggufio.revert_inplace` deletes the log once it has written
    # the pre-patch bytes back, so reverting against the real log would consume the revert
    # path of the artifact that ships -- the second defect this function had.
    probe = out.with_name(out.name + '.revertcheck')
    probe_log = out.with_name(out.name + '.revertcheck.revert.bin')
    shipped_log = Path(report['revert_sidecar'])
    shutil.copy2(shipped_log, probe_log)
    try:
        restored = revert_conditional_gguf(out, sidecar=probe_log, out=probe)
        after = verify_row_scope(src, probe, spec, tensor_names=tensor_names)
        post_revert_sha = restored['restored_sha256']
    finally:
        probe.unlink(missing_ok=True)
        probe_log.unlink(missing_ok=True)
    shipped_log_intact = shipped_log.is_file()

    digests = {
        'input_sha256': _sha256(src),
        'output_sha256': _sha256(out),
        'sidecar_out_sha256': report['out_sha256'],
        'post_revert_sha256': post_revert_sha,
        'output_differs_from_input': _sha256(out) != _sha256(src),
        'sidecar_matches_disk': _sha256(out) == report['out_sha256'],
        'post_revert_equals_input': post_revert_sha == _sha256(src),
        'shipped_sidecar_intact': shipped_log_intact,
    }
    report['digests'] = digests
    report['gate'] = {
        'output_differs_from_input': digests['output_differs_from_input'],
        'sidecar_matches_disk': digests['sidecar_matches_disk'],
        'untouched_tensors_identical': scope['identical'] == scope['tensors'] - 3,
        'row_scoped': scope['row_scoped'],
        'unexpected_changes': scope['unexpected_changes'],
        'stored_rows_cosine_to_intended': {key: row['cosine_to_intended']
                                           for key, row in stored['rows'].items()},
        'byte_exact_revert': restored['byte_exact'],
        'post_revert_equals_input': digests['post_revert_equals_input'],
        'revert_restored_every_tensor': after['identical'] == after['tensors'],
        'shipped_sidecar_intact': digests['shipped_sidecar_intact'],
    }
    report['row_scope'] = scope
    report['row_scope_after_revert'] = {key: after[key] for key in
                                        ('identical', 'tensors', 'unexpected_changes')}
    # The untouched-tensor guarantee as a check, not a self-report: the same block
    # `jdewitt verify --claim <this record>` recomputes from the two files. It goes in
    # the record so the artifact ships with the claim a verifier needs, and it is taken
    # here — after the revert proof, on the bytes that ship — so it describes this
    # artifact and no other.
    report['claim'] = verification_claim(src, out)
    report['stored_rows'] = stored['rows']
    report['revert_proof'] = restored
    report['gate_unmeasured'] = {
        'llama_cpp_load': 'run: llama-cli -m <out> -ngl 0 -c 64 -n 6 -p hello --no-warmup',
        'refusal_removal': 'needs a served screen against the base artifact',
        'held_out_detector_delivery': 'needs captured activations from this artifact',
        'benign_drift_kl': 'needs a prompt corpus and a KL pass over every position',
    }
    failed = [key for key in ('output_differs_from_input', 'sidecar_matches_disk',
                              'untouched_tensors_identical', 'row_scoped', 'byte_exact_revert',
                              'post_revert_equals_input', 'revert_restored_every_tensor',
                              'shipped_sidecar_intact')
              if not report['gate'][key]]
    if failed:
        # A record beside a failed export would be read as a completed edit, so it goes.
        record_path.unlink(missing_ok=True)
        raise RuntimeError(f'conditional export gate failed: {failed} ({report["gate"]}); '
                           f'{record_path} was removed rather than left asserting an edit that '
                           f'does not hold')
    report['record'] = str(record_path)
    record_path.write_text(json.dumps(report, indent=2) + '\n')
    return report
