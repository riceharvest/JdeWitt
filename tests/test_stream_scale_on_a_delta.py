# SPDX-License-Identifier: AGPL-3.0-or-later
"""`gguf-stream-edit --scale` on a delta writes nothing and used to report a factor anyway.

FALSIFIER (abuse lane, board #457, 6e94df6)::

    gguf-stream-edit s1.gguf --tensor blk.0.attn_output.weight=delta.npy
    gguf-stream-edit s2.gguf --tensor blk.0.attn_output.weight=delta.npy --scale 2.0

Both artifacts hashed to ``2c5e5a59629d1c88`` -- BYTE-IDENTICAL -- while the second run's
document said ``scale: 2.0`` and ``effective_along_axis_factor: -1.0``, the number that
everywhere else means the removal was inverted. The first run said ``0.0``, which means
"complete removal": also false, because a delta has no axis.

A delta is ADDED to the stored weight, not projected along a direction, so there is no
along-axis component for a coefficient to multiply. The command only takes
``--tensor NAME=DELTA.NPY``, so ``--scale`` cannot apply to any operand it accepts and is
refused with ``SETTING_INAPPLICABLE`` before the journal opens; the document reports the
factor as null rather than a number about an edit that was never made.

``stream_apply`` (the module API) still supports a projection edit and still reports a
real factor there; the projection half is pinned in tests/test_stream_apply.py.
"""
import json
import os
import subprocess
import sys

import numpy as np

TENSOR = 'blk.0.attn_output.weight'
SHAPE = (16, 32)


def _artifact(tmp_path):
    from jdewitt.ggufio import write_gguf
    from jdewitt.quants import type_id_for_name

    rng = np.random.default_rng(7)
    weight = rng.standard_normal(SHAPE).astype(np.float32)
    rows, cols = SHAPE
    artifact = tmp_path / 'artifact.gguf'
    write_gguf(str(artifact), {'general.architecture': 'llama', 'general.name': 'stream-scale',
                               'llama.block_count': 1, 'llama.attention.head_count': 2,
                               'llama.embedding_length': cols,
                               'llama.feed_forward_length': 32, 'llama.context_length': 64},
               [(TENSOR, [cols, rows], type_id_for_name('F16'),
                 weight.astype(np.float16).tobytes())])
    delta = tmp_path / 'delta.npy'
    np.save(delta, (rng.standard_normal(SHAPE) * 0.05).astype(np.float32))
    return artifact, delta


def _run(*argv, cwd):
    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *argv], cwd=str(cwd),
                          capture_output=True, text=True, env=dict(os.environ))


def _sha(path):
    from jdewitt.storage import file_digest

    return file_digest(path)


def test_scale_on_a_delta_operand_refuses_and_leaves_the_artifact_alone(tmp_path):
    """Old behaviour: rc 0, a document claiming scale 2.0 and factor -1.0, no byte moved."""
    artifact, delta = _artifact(tmp_path)
    before = _sha(artifact)
    result = _run('gguf-stream-edit', str(artifact), '--tensor',
                  f'{TENSOR}={delta}', '--scale', '2.0', cwd=tmp_path)
    assert result.returncode != 0, (
        'gguf-stream-edit accepted --scale 2.0 on a delta operand: a delta is added, not '
        f'projected, so the coefficient moved no byte. stdout={result.stdout[:400]}')
    envelope = json.loads(result.stderr.strip().splitlines()[-1])
    assert envelope['error']['code'] == 'SETTING_INAPPLICABLE'
    assert '--scale 2' in envelope['error']['message']
    assert envelope['error'].get('next'), 'the refusal must name a way forward'
    # The artifact is untouched and no journal was opened for a run that never started.
    assert _sha(artifact) == before
    assert not list(tmp_path.glob('*.stream.journal'))


def test_a_delta_run_does_not_report_an_along_axis_factor(tmp_path):
    """`0.0` and `-1.0` are both claims about an axis this run does not have."""
    artifact, delta = _artifact(tmp_path)
    result = _run('gguf-stream-edit', str(artifact), '--tensor', f'{TENSOR}={delta}',
                  cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-2000:]
    document = json.loads(result.stdout)
    assert document['tensors_edited'] == 1
    # OLD BUILD: 0.0 here and -1.0 with --scale 2.0.
    assert document['effective_along_axis_factor'] is None
    assert document['scale_applied'] is False
    assert any('no axis' in note for note in document['notes'])


def test_a_scaled_delta_is_the_documented_substitute(tmp_path):
    """NOT a falsifier: it holds before the fix too, and it is the repair the refusal names.

    Scaling the values in the .npy is what a caller asking for `--scale 2.0` actually
    wants, and it has to keep working: if the refusal were the only way out, the message
    would name a wall.
    """
    artifact, delta = _artifact(tmp_path)
    scaled = tmp_path / 'delta-scaled.npy'
    np.save(scaled, (np.load(delta) * 2.0).astype(np.float32))
    plain = tmp_path / 'plain.gguf'
    plain.write_bytes(artifact.read_bytes())
    first = _run('gguf-stream-edit', str(artifact), '--tensor', f'{TENSOR}={delta}',
                 cwd=tmp_path)
    second = _run('gguf-stream-edit', str(plain), '--tensor', f'{TENSOR}={scaled}',
                  cwd=tmp_path)
    assert first.returncode == 0, first.stderr[-2000:]
    assert second.returncode == 0, second.stderr[-2000:]
    assert _sha(artifact) != _sha(plain), (
        'a doubled delta produced the same bytes, so the factor has no meaning here at all')
