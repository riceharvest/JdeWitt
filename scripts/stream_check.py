#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evidence for bounded-RAM streaming apply: run it, measure it, prove the recoveries.

This script is the artifact behind STREAMING.md. It builds a synthetic multi-tensor
GGUF, edits it under a hard ``RLIMIT_DATA`` far below the artifact's reconstructed
size, prints the per-tensor tiles and the measured peak against the stated bound, then
does the three things the design is for:

  1. **scale** — grows the artifact 1x/4x/16x and shows the peak not following the file
     (the tile is sized from the budget, not from the tensor);
  2. **kill + resume** — ``SIGKILL``s a child between two tensors and again between two
     tiles of one tensor, then resumes each and compares the result byte-for-byte with
     an uninterrupted run;
  3. **revert** — restores and proves:

Everything printed is measured in this process or in a child this script started. The
numbers are not constants: re-running on another machine prints that machine's numbers.

    python3 scripts/stream_check.py            # human-readable evidence
    python3 scripts/stream_check.py --json     # the same as one JSON document

Exit 0 iff every proof held.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jdewitt import stream                     # noqa: E402
from jdewitt.quants import CODECS              # noqa: E402

# One tensor per codec family so the report covers a K-quant, a high-bit quant, a
# legacy block quant and a float vector — the codecs whose cost per element differ
# most, which is where a single flat constant would go wrong.
SPEC = (('blk.0.attn_output.weight', 256, 1024, 'Q4_K'),
        ('blk.1.ffn_down.weight', 192, 1024, 'Q6_K'),
        ('blk.2.attn_output.weight', 128, 1024, 'Q8_0'),
        ('blk.3.ffn_down.weight', 128, 1024, 'Q4_0'),
        ('blk.0.attn_output.bias', 256, None, 'F32'))

BUDGET = 8 << 20


def _gguf():
    import gguf
    return gguf


def build(path, spec=SPEC, seed=17):
    """Write the synthetic artifact; returns {name: float32 array as stored}."""
    gguf = _gguf()
    path = Path(path)
    if path.exists():
        path.unlink()
    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(str(path), 'llama')
    arrays = {}
    for name, rows, cols, codec in spec:
        shape = (rows,) if cols is None else (rows, cols)
        array = rng.normal(0, 0.05, shape).astype(np.float32)
        if codec == 'F32':
            writer.add_tensor(name, np.ascontiguousarray(array))
        else:
            _bs, els, encode, _decode = CODECS[codec]
            raw = np.asarray(encode(array.reshape(-1)), dtype=np.uint8)
            per_row = raw.size // rows
            writer.add_tensor(name, raw.reshape(rows, per_row), raw_shape=(rows, per_row),
                              raw_dtype=getattr(gguf.GGMLQuantizationType, codec))
        arrays[name] = array
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return arrays


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def deltas(arrays, factor=0.05):
    return {name: (array * factor).astype(np.float32) for name, array in arrays.items()}


# --------------------------------------------------------------------- the child

CHILD = textwrap.dedent('''
    import os, signal, sys
    sys.path.insert(0, {root!r})
    sys.path.insert(0, {root!r} + '/scripts')
    import stream_check as check
    from jdewitt import stream

    artifact = {artifact!r}
    budget = {budget}
    mode, kill_index, target = {mode!r}, {kill_index}, {target!r}
    deltas = check.deltas(check.build(artifact, check.SPEC, {seed}))

    if mode == 'after_tensor':
        stream._after_tensor = (lambda name, index:
                                os.kill(os.getpid(), signal.SIGKILL)
                                if index == kill_index else None)
    elif mode == 'after_tile':
        def hook(name, tile_index, tiles):
            if name == target and tile_index == kill_index:
                os.kill(os.getpid(), signal.SIGKILL)
        stream._after_tile = hook

    report = stream.stream_apply(artifact, deltas, budget_bytes=budget)
    print(json.dumps({{'patched_sha256': report['patched_sha256'],
                       'tensors_edited': report['tensors_edited']}}))
''')


def run_child(artifact, budget, mode, kill_index, target=None, seed=17):
    script = CHILD.format(root=str(ROOT), artifact=str(artifact), budget=budget,
                          mode=mode, kill_index=kill_index, target=target, seed=seed)
    return subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)


# ---------------------------------------------------------------- the proofs

def _warm(work, seed=99):
    """Pay the interpreter's first-call costs before any measurement.

    The resident-growth instrument compares against a baseline taken when the apply
    starts, so the first tensor a process ever edits also pays the interpreter's own
    lazy work (module-level imports reached only on the first tile, allocator arenas
    that are never returned). That is real RSS but it is not this writer's tile, and
    leaving it in would make the smallest artifact in the scale sweep look like the
    most expensive one. One throwaway apply on a throwaway artifact pays it, so every
    number below is a warm measurement of the same operation.
    """
    artifact = work / f'warm{seed}.gguf'
    arrays = build(artifact, SPEC, seed)
    stream.stream_apply(artifact, deltas(arrays), budget_bytes=BUDGET)
    for suffix in (stream.JOURNAL_SUFFIX, stream.REVERT_SUFFIX):
        Path(str(artifact) + suffix).unlink(missing_ok=True)
    artifact.unlink(missing_ok=True)


def proof_apply(work):
    """One complete streamed apply, with the memory numbers and the per-tensor tiles."""
    _warm(work)
    artifact = work / 'apply.gguf'
    arrays = build(artifact)
    before = sha(artifact)
    report = stream.stream_apply(artifact, deltas(arrays), budget_bytes=BUDGET)
    after = sha(artifact)
    memory = report['memory']

    reconstructed = []
    for row in report['tensors']:
        shape_elements = int(np.prod(next(a.shape for n, a in arrays.items()
                                          if n == row['tensor'])))
        reconstructed.append(shape_elements * 4)
    largest_reconstructed = max(reconstructed)

    reverted = stream.stream_revert(artifact, report['revert_sidecar'], report['journal'])
    return {
        'artifact_bytes': report['artifact_bytes'],
        'tensors': report['tensors_planned'],
        'largest_tensor_reconstructed_bytes': largest_reconstructed,
        'budget_bytes': memory['budget_bytes'],
        'stated_bound_bytes': memory['stated_bound_bytes'],
        'measured_peak_bytes': memory['measured_peak_bytes'],
        'interpreter_allowance_bytes': memory['interpreter_allowance_bytes'],
        'bound_with_allowance_bytes': memory['bound_with_allowance_bytes'],
        'bound_holds': memory['bound_holds'],
        'budget_respected': memory['budget_respected'],
        'rlimit_data_enforced': memory['rlimit_data_enforced'],
        'ratio_bound_to_largest_tensor': round(memory['stated_bound_bytes']
                                               / largest_reconstructed, 4),
        'per_tensor': [{'tensor': r['tensor'], 'dtype': r['dtype'], 'mode': r['mode'],
                        'tile_elements': r['tile_elements'],
                        'tile_bytes': r['tile_elements'] * stream.WORK_BYTES_PER_ELEMENT.get(
                            r['dtype'], stream.DEFAULT_WORK_BYTES_PER_ELEMENT),
                        'whole_tensor': r['whole_tensor'],
                        'changed_blocks': r['changed_blocks'],
                        'bytes_written': r['bytes_written']} for r in report['tensors']],
        'edited': before != after,
        'revert_byte_exact': reverted['byte_exact'],
        'revert_ranges': reverted['ranges_checked'],
        'sha_matches_pristine_after_revert': sha(artifact) == before,
    }


def proof_scale(work, sizes=(1, 4, 16)):
    """Grow the artifact; show the peak does not follow the file.

    The artifact is grown by widening the rows of one tensor, so every size edit is a
    real delta edit of a real artifact. A writer that held the tensor would have its
    peak track the size; a tiled one should stay flat, because the tile is chosen from
    the budget.
    """
    rows = []
    for factor in sizes:
        spec = tuple((name, r, (cols * factor if cols else None), codec)
                     for name, r, cols, codec in SPEC)
        artifact = work / f'scale{factor}.gguf'
        arrays = build(artifact, spec)
        report = stream.stream_apply(artifact, deltas(arrays), budget_bytes=BUDGET,
                                     measure_allocations=True)
        memory = report['memory']
        stream.stream_revert(artifact, report['revert_sidecar'], report['journal'])
        largest = max(int(np.prod(a.shape)) * 4 for a in arrays.values())
        rows.append({'factor': factor, 'artifact_bytes': report['artifact_bytes'],
                     'largest_tensor_reconstructed_bytes': largest,
                     'stated_bound_bytes': memory['stated_bound_bytes'],
                     'measured_peak_bytes': memory['peak_working_set_bytes'],
                     'traced_peak_bytes': memory.get('traced_peak_bytes'),
                     'bound_holds': memory['bound_holds'],
                     'peak_over_largest_tensor': round(
                         (memory['peak_working_set_bytes'] or 0) / largest, 4)})
        for suffix in (stream.JOURNAL_SUFFIX, stream.REVERT_SUFFIX):
            Path(str(artifact) + suffix).unlink(missing_ok=True)
    peaks = [row['measured_peak_bytes'] for row in rows]
    pattern = (rows[-1]['traced_peak_bytes'] or 0) > 0 and (rows[0]['traced_peak_bytes'] or 0) > 0
    traced_peaks = [row['traced_peak_bytes'] for row in rows]
    return {'rows': rows,
            'peak_flat_within_bytes': max(peaks) - min(peaks),
            'largest_tensor_grew_bytes': (rows[-1]['largest_tensor_reconstructed_bytes']
                                          - rows[0]['largest_tensor_reconstructed_bytes']),
            'peak_does_not_track_size': (max(peaks) - min(peaks))
            < (rows[-1]['largest_tensor_reconstructed_bytes']
               - rows[0]['largest_tensor_reconstructed_bytes']),
            'traced_peaks_flat_within_bytes': (max(traced_peaks) - min(traced_peaks))
            if pattern else None,
            'traced_peak_does_not_track_size': (
                pattern and (max(traced_peaks) - min(traced_peaks))
                < (rows[-1]['largest_tensor_reconstructed_bytes']
                   - rows[0]['largest_tensor_reconstructed_bytes']))}


def proof_kill(work):
    """Kill between tensors and inside a tensor; resume each; compare with a control."""
    control = work / 'control.gguf'
    control_arrays = build(control)
    stream.stream_apply(control, deltas(control_arrays), budget_bytes=BUDGET)
    control_sha = sha(control)
    for suffix in (stream.JOURNAL_SUFFIX, stream.REVERT_SUFFIX):
        Path(str(control) + suffix).unlink(missing_ok=True)

    # (a) killed after the second tensor is journaled
    between = work / 'between.gguf'
    between_arrays = build(between)
    journal = Path(str(between) + stream.JOURNAL_SUFFIX)
    revert = Path(str(between) + stream.REVERT_SUFFIX)
    first = run_child(between, BUDGET, 'after_tensor', 1)
    killed_rc = first.returncode
    header, records = stream.read_journal(journal)
    journaled = [r for r in records if 'tensor' in r]
    finished = {r['tensor']: r['patched_sha256'] for r in journaled}
    resumed = stream.stream_apply(between, deltas(between_arrays), budget_bytes=BUDGET,
                                  journal_path=journal, revert_path=revert)
    _, after_records = stream.read_journal(journal)
    after_by_name = {r['tensor']: r for r in after_records if 'tensor' in r}
    not_redone = all(after_by_name[name]['patched_sha256'] == digest
                     for name, digest in finished.items())
    matches_control = sha(between) == control_sha

    # (b) killed between two tiles of the first tensor
    inside = work / 'inside.gguf'
    inside_arrays = build(inside)
    journal_in = Path(str(inside) + stream.JOURNAL_SUFFIX)
    revert_in = Path(str(inside) + stream.REVERT_SUFFIX)
    second = run_child(inside, stream.MIN_BUDGET_BYTES, 'after_tile', 0,
                       target='blk.0.attn_output.weight')
    _, records_in = stream.read_journal(journal_in)
    none_journaled = [r for r in records_in if 'tensor' in r] == []
    resumed_in = stream.stream_apply(inside, deltas(inside_arrays),
                                     budget_bytes=stream.MIN_BUDGET_BYTES,
                                     journal_path=journal_in, revert_path=revert_in)
    tail = resumed_in['resume_tail_restored_ranges']
    # Hash the resumed artifact BEFORE reverting it, or this compares a pristine file
    # to an edited one and reports a false failure.
    inside_sha = sha(inside)
    control_tight = work / 'control_tight.gguf'
    tight_arrays = build(control_tight)
    stream.stream_apply(control_tight, deltas(tight_arrays),
                        budget_bytes=stream.MIN_BUDGET_BYTES)
    tight_sha = sha(control_tight)
    reverted = stream.stream_revert(inside, revert_in, journal_in)
    return {
        'between_tensors': {
            'kill_returncode': killed_rc,
            'journaled_before_kill': len(journaled),
            'resumed_tensors_resumed': resumed['tensors_resumed'],
            'resumed_tensors_edited': resumed['tensors_edited'],
            'finished_tensors_not_redone': not_redone,
            'equals_uninterrupted_run': matches_control,
        },
        'inside_one_tensor': {
            'kill_returncode': second.returncode,
            'journaled_before_kill': len([r for r in records_in if 'tensor' in r]),
            'no_tensor_journaled': none_journaled,
            'tail_ranges_restored': tail,
            'equals_uninterrupted_run': inside_sha == tight_sha,
            'revert_byte_exact_after_resume': reverted['byte_exact'],
        },
    }


def proof_refusal(work):
    """A tensor that cannot be edited under the cap is named, with its size."""
    from jdewitt.errors import StreamRefused
    artifact = work / 'refuse.gguf'
    build(artifact)
    before = sha(artifact)
    rng = np.random.default_rng(3)
    axis = rng.normal(0, 1, 1024).astype(np.float32)
    axis /= np.linalg.norm(axis)
    # A projection's smallest unit is the whole tensor, so a floor budget cannot hold it.
    try:
        stream.stream_apply(artifact, {'blk.0.attn_output.weight': (axis, 'input')},
                            budget_bytes=stream.MIN_BUDGET_BYTES)
    except StreamRefused as refused:
        return {'code': refused.code, 'message': str(refused),
                'artifact_untouched': sha(artifact) == before,
                'no_journal_written': not Path(str(artifact) + stream.JOURNAL_SUFFIX).exists(),
                'no_backup_written': not Path(str(artifact) + stream.REVERT_SUFFIX).exists(),
                'names_tensor': 'blk.0.attn_output.weight' in str(refused),
                'names_size': 'stored bytes' in str(refused)}
    return {'code': None, 'message': 'no refusal raised', 'artifact_untouched': False,
            'no_journal_written': False, 'no_backup_written': False,
            'names_tensor': False, 'names_size': False}


def proof_revert(work):
    """Byte-exact revert, verified by re-read, plus the refusal when it cannot be."""
    from jdewitt.errors import StreamRefused
    artifact = work / 'revert.gguf'
    arrays = build(artifact)
    pristine = sha(artifact)
    applied = stream.stream_apply(artifact, deltas(arrays), budget_bytes=BUDGET)
    edited_sha = sha(artifact)
    backup_bytes = Path(applied['revert_sidecar']).stat().st_size

    reverted = stream.stream_revert(artifact, applied['revert_sidecar'], applied['journal'])
    exact = sha(artifact) == pristine

    # And the refusal: change a byte the backup never recorded, then try to revert.
    tampered = work / 'tampered.gguf'
    tampered_arrays = build(tampered)
    applied2 = stream.stream_apply(tampered, deltas(tampered_arrays), budget_bytes=BUDGET)
    with open(tampered, 'r+b') as handle:
        handle.seek(8)
        byte = handle.read(1)
        handle.seek(8)
        handle.write(bytes([byte[0] ^ 0xFF]))
    refused = None
    try:
        stream.stream_revert(tampered, applied2['revert_sidecar'], applied2['journal'])
    except StreamRefused as caught:
        refused = {'code': caught.code, 'backup_kept':
                   Path(applied2['revert_sidecar']).exists()}
    return {'pristine_sha256': pristine, 'edited_sha256': edited_sha,
            'backup_bytes': backup_bytes, 'artifact_bytes': applied['artifact_bytes'],
            'backup_smaller_than_artifact': backup_bytes < applied['artifact_bytes'],
            'ranges_restored': reverted['ranges_restored'],
            'ranges_read_back': reverted['ranges_checked'],
            'byte_exact': reverted['byte_exact'],
            'sha_matches_pristine': exact,
            'refusal_on_outside_change': refused}


# --------------------------------------------------------------------- reporting

def _safe(name, fn, work, **kwargs):
    """Run one proof; a crash is a failed proof, not a traceback that hides the rest.

    The verdict table is the deliverable, so a proof that raises has to appear in it as
    FAIL with the reason. A script that dies half-way through proves nothing about the
    proofs it never reached.
    """
    try:
        return fn(work, **kwargs), None
    except Exception as exc:                        # noqa: BLE001 - a proof failing, not a bug path
        return None, f'{name}: {type(exc).__name__}: {exc}'


def _hr(title):
    return f'\n{title}\n' + '-' * len(title)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Evidence for bounded-RAM streaming apply: measure it and prove the recoveries.')
    parser.add_argument('--json', action='store_true', help='emit one JSON document')
    parser.add_argument('--keep', action='store_true', help='leave the work directory')
    args = parser.parse_args(argv)

    work = Path(tempfile.mkdtemp(prefix='jdewitt-stream-'))
    failures = []

    def proof(name, fn, default, **kwargs):
        value, error = _safe(name, fn, work, **kwargs)
        if error is not None:
            failures.append(error)
            return default
        return value

    try:
        result = {
            'python': sys.version.split()[0],
            'numpy': np.__version__,
            'rss_bytes_at_start': stream.rss_bytes(),
            'workdir': str(work),
            'apply': proof('apply', proof_apply, {}),
            'scale': proof('scale', proof_scale, {'rows': [], 'peak_flat_within_bytes': 0,
                                                  'largest_tensor_grew_bytes': 0,
                                                  'peak_does_not_track_size': False}),
            'refusal': proof('refusal', proof_refusal, {'code': None}),
            'revert': proof('revert', proof_revert, {'byte_exact': False,
                                                     'sha_matches_pristine': False,
                                                     'refusal_on_outside_change': None}),
            'kill_resume': proof('kill_resume', proof_kill, {'between_tensors': {},
                                                             'inside_one_tensor': {}}),
        }
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)

    apply = result['apply']
    checks = {
        'edit_completed': bool(apply.get('edited')),
        'rlimit_was_enforced': bool(apply.get('rlimit_data_enforced')),
        'bound_holds': bool(apply.get('bound_holds')),
        'budget_respected': bool(apply.get('budget_respected')),
        'bound_within_budget': bool(apply.get('stated_bound_bytes', 1 << 62)
                                    <= apply.get('budget_bytes', 0)),
        'peak_does_not_track_artifact': bool(result['scale']['peak_does_not_track_size']),
        'refusal_names_tensor_and_size': (result['refusal'].get('code') == 'TENSOR_EXCEEDS_BUDGET'
                                          and bool(result['refusal'].get('names_tensor'))
                                          and bool(result['refusal'].get('names_size'))),
        'refusal_left_artifact_untouched': (bool(result['refusal'].get('artifact_untouched'))
                                            and bool(result['refusal'].get('no_journal_written'))),
        'revert_byte_exact': (bool(result['revert'].get('byte_exact'))
                              and bool(result['revert'].get('sha_matches_pristine'))),
        'revert_refuses_outside_change': bool(result['revert'].get('refusal_on_outside_change')),
        'kill_between_tensors_resumes': (
            result['kill_resume']['between_tensors'].get('kill_returncode') == -9
            and bool(result['kill_resume']['between_tensors'].get('finished_tensors_not_redone'))
            and bool(result['kill_resume']['between_tensors'].get('equals_uninterrupted_run'))),
        'kill_inside_tensor_does_not_double_apply': (
            result['kill_resume']['inside_one_tensor'].get('kill_returncode') == -9
            and bool(result['kill_resume']['inside_one_tensor'].get('no_tensor_journaled'))
            and (result['kill_resume']['inside_one_tensor'].get('tail_ranges_restored') or 0) >= 1
            and bool(result['kill_resume']['inside_one_tensor'].get('equals_uninterrupted_run'))),
    }
    result['checks'] = checks
    result['failures'] = failures
    result['ok'] = all(checks.values()) and not failures

    if args.json:
        print(json.dumps(result, indent=2))
        return 0 if result['ok'] else 1

    print(f'jdewitt stream check — python {result["python"]}, numpy {result["numpy"]}')
    print(f'rss at start: {result["rss_bytes_at_start"]} bytes')
    print(_hr('1. a complete streamed apply under a hard RLIMIT_DATA'))
    print(f'artifact            {apply["artifact_bytes"]:>12,} bytes')
    print(f'largest tensor      {apply["largest_tensor_reconstructed_bytes"]:>12,} bytes '
          f'(reconstructed float32)')
    print(f'budget              {apply["budget_bytes"]:>12,} bytes')
    print(f'stated bound        {apply["stated_bound_bytes"]:>12,} bytes '
          f'(fixed term + largest tile)')
    print(f'measured peak RSS   {apply["measured_peak_bytes"]:>12,} bytes growth')
    print(f'  + allowance       {apply["interpreter_allowance_bytes"]:>12,} bytes '
          f'(interpreter, not the writer)')
    print(f'  bound + allowance {apply["bound_with_allowance_bytes"]:>12,} bytes')
    print(f'bound holds         {apply["bound_holds"]}')
    print(f'budget respected    {apply["budget_respected"]}')
    print(f'bound / largest tensor: {apply["ratio_bound_to_largest_tensor"]}')
    print()
    print(f'{"tensor":28s} {"dtype":6s} {"tile_elts":>10s} {"tile_bytes":>11s} '
          f'{"whole":>6s} {"changed":>8s} {"written":>9s}')
    for row in apply['per_tensor']:
        print(f'{row["tensor"]:28s} {row["dtype"]:6s} {row["tile_elements"]:>10,} '
              f'{row["tile_bytes"]:>11,} {str(row["whole_tensor"]):>6s} '
              f'{row["changed_blocks"]:>8,} {row["bytes_written"]:>9,}')

    print(_hr('2. the peak does not follow the artifact'))
    print(f'{"artifact bytes":>15s} {"largest tensor":>15s} {"stated bound":>13s} '
          f'{"peak (RSS)":>12s} {"peak (traced)":>13s} {"rss/tensor":>11s}')
    for row in result['scale']['rows']:
        print(f'{row["artifact_bytes"]:>15,} {row["largest_tensor_reconstructed_bytes"]:>15,} '
              f'{row["stated_bound_bytes"]:>13,} {row["measured_peak_bytes"]:>12,} '
              f'{(row["traced_peak_bytes"] or 0):>13,} '
              f'{row["peak_over_largest_tensor"]:>11}')
    print(f'largest tensor grew {result["scale"]["largest_tensor_grew_bytes"]:,} bytes')
    print(f'  RSS peak moved   {result["scale"]["peak_flat_within_bytes"]:,} bytes')
    if result['scale'].get('traced_peaks_flat_within_bytes') is not None:
        print(f'  traced peak moved {result["scale"]["traced_peaks_flat_within_bytes"]:,} '
              f'bytes (the writer\'s own allocations; the RSS figure also carries the '
              f'interpreter)')

    refusal = result['refusal']
    print(_hr('3. refusing a tensor that cannot be edited under the cap'))
    print(f'code: {refusal["code"]}')
    print(refusal['message'].split(': ', 1)[-1])
    print(f'artifact untouched {refusal["artifact_untouched"]}, '
          f'no journal {refusal["no_journal_written"]}, '
          f'no backup {refusal["no_backup_written"]}')

    revert = result['revert']
    print(_hr('4. byte-exact revert, proven by re-reading'))
    print(f'backup bytes        {revert["backup_bytes"]:>12,} of an artifact of '
          f'{revert["artifact_bytes"]:,} bytes')
    print(f'ranges restored     {revert["ranges_restored"]:>12,} '
          f'(each read back and compared: {revert["ranges_read_back"]:,})')
    print(f'pristine sha256     {revert["pristine_sha256"]}')
    print(f'sha after revert    {revert["pristine_sha256"] if revert["sha_matches_pristine"] else "MISMATCH"}')
    print(f'byte_exact          {revert["byte_exact"]}')
    print(f'refusal on outside change: {revert["refusal_on_outside_change"]}')

    kill = result['kill_resume']
    print(_hr('5. SIGKILL, then resume'))
    between = kill['between_tensors']
    inside = kill['inside_one_tensor']
    if not between or not inside:
        print('kill/resume proof did not run; see the reason lines under the verdict')
    else:
        print(f'between two tensors: killed rc {between["kill_returncode"]}, '
              f'{between["journaled_before_kill"]} journaled before the kill, '
              f'{between["resumed_tensors_resumed"]} skipped on resume, '
              f'{between["resumed_tensors_edited"]} edited')
        print(f'  finished tensors not redone: {between["finished_tensors_not_redone"]}')
        print(f'  equals an uninterrupted run: {between["equals_uninterrupted_run"]}')
        print(f'inside one tensor:   killed rc {inside["kill_returncode"]}, '
              f'{inside["journaled_before_kill"]} journaled, '
              f'{inside["tail_ranges_restored"]} ranges rolled back, '
              f'equals an uninterrupted run {inside["equals_uninterrupted_run"]}')
        print(f'  revert byte-exact after the resume: '
              f'{inside["revert_byte_exact_after_resume"]}')

    print(_hr('verdict'))
    for name, held in checks.items():
        print(f'{"PASS" if held else "FAIL"}  {name}')
    for failure in failures:
        print(f'  reason: {failure}')
    print(f'\n{"ok: every proof held" if result["ok"] else "NOT OK: a proof failed"}')
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
