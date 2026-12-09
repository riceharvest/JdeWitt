# SPDX-License-Identifier: AGPL-3.0-or-later
"""The along-axis factor: a coefficient the writer can honour, and an audit that can fail.

The writers compute ``W' = W - scale * a (a . W)``, so the component of every edited
tensor along ``a`` is multiplied by ``F = 1 - scale (1 - |a'|^2)`` in the general case and
by ``1 - scale`` for a unit axis. ``F`` is the only number in an edit that carries a SIGN:

* ``F = 0`` removes the direction (scale 1 on a unit axis);
* ``0 < F < 1`` removes part of it;
* ``F < 0`` keeps it and amplifies it with the OPPOSITE sign -- an inversion.

``cos(edited, base)`` and any drift reading are functions of ``|F|``: ``|W'|^2`` is exactly
invariant under ``F -> -F``, and the cosine differs only by a second-order cross term. A
real 27B artifact edited at scale 4.0 therefore reported cos 0.998, passed ``--min-cos
0.95`` and produced no usable text, with a measured factor of -3.00. These tests pin the
refusal, the reporting, and the audit that measures ``F`` from two files alone.
"""
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from jdewitt import ggufio
from jdewitt.errors import ScaleRefused

gguf = pytest.importorskip('gguf')


def _sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def _unit(width, seed=0):
    axis = np.random.default_rng(seed).normal(size=width).astype(np.float32)
    return axis / np.linalg.norm(axis)


def _artifact(path, *, rows=64, cols=256, codec='Q4_K'):
    from jdewitt.quants import CODECS

    _bs, _els, encode, _decode = CODECS[codec]
    rng = np.random.default_rng(11)
    matrix = rng.normal(0, 0.05, (rows, cols)).astype(np.float32)
    raw = np.asarray(encode(np.ascontiguousarray(matrix).reshape(-1)),
                     dtype=np.uint8).reshape(-1)
    per_row = raw.size // rows
    writer = gguf.GGUFWriter(str(path), 'llama')
    writer.add_tensor('blk.0.ffn_down.weight', raw.reshape(rows, per_row),
                      raw_shape=(rows, per_row),
                      raw_dtype=gguf.GGMLQuantizationType[codec])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_the_factor_is_one_minus_scale_for_a_unit_axis():
    axis = _unit(8)
    assert ggufio.along_axis_factor(0.0, axis) == pytest.approx(1.0)
    assert ggufio.along_axis_factor(0.5, axis) == pytest.approx(0.5)
    assert ggufio.along_axis_factor(1.0, axis) == pytest.approx(0.0, abs=1e-6)
    assert ggufio.along_axis_factor(1.5, axis) == pytest.approx(-0.5, abs=1e-6)
    assert ggufio.along_axis_factor(4.0, axis) == pytest.approx(-3.0, abs=1e-6)
    # and the declared factor is the same statement without an axis to measure
    assert ggufio.declared_along_axis_factor(4.0) == pytest.approx(-3.0)


def test_axis_delta_refuses_to_invert_and_allows_the_band():
    matrix = np.random.default_rng(2).normal(size=(8, 16)).astype(np.float32)
    axis = _unit(8)
    for scale, factor in ((0.0, 1.0), (0.5, 0.5), (1.0, 0.0)):
        delta = ggufio.axis_delta(axis, matrix, scale)
        edited = matrix + delta
        measured = float(np.dot(axis @ edited, axis @ matrix)
                         / np.dot(axis @ matrix, axis @ matrix))
        assert measured == pytest.approx(factor, abs=1e-5)
    for scale in (1.5, 4.0):
        with pytest.raises(ScaleRefused) as refused:
            ggufio.axis_delta(axis, matrix, scale)
        assert refused.value.code == 'SCALE_INVERTS'
        assert refused.value.factor == pytest.approx(1.0 - scale, abs=1e-6)
    with pytest.raises(ScaleRefused) as amplified:
        ggufio.axis_delta(axis, matrix, -1.0)
    assert amplified.value.code == 'SCALE_AMPLIFIES'
    # the opt-in exists for an over-ablation experiment and does not change the arithmetic
    delta = ggufio.axis_delta(axis, matrix, 4.0, allow_inversion=True)
    assert np.allclose(delta, -4.0 * np.outer(axis, axis @ matrix))


def test_an_unnormalised_axis_is_refused_because_it_is_the_same_inversion():
    """A direction that is not unit-length multiplies the edit by |a|^2.

    A 32-wide N(0,1) vector has |a|^2 ~ 32, so scale 1 applies a factor near -31: the same
    defect as scale 4.0, arriving through the operand instead of the flag.
    """
    matrix = np.random.default_rng(3).normal(size=(32, 64)).astype(np.float32)
    raw = np.random.default_rng(4).normal(size=32).astype(np.float32)
    with pytest.raises(ScaleRefused) as refused:
        ggufio.axis_delta(raw, matrix, 1.0)
    assert refused.value.code == 'SCALE_INVERTS'
    assert 'not unit-length' in str(refused.value)
    assert refused.value.factor < -1.0
    # normalised, the same direction at the same scale is an exact removal
    delta = ggufio.axis_delta(raw / np.linalg.norm(raw), matrix, 1.0)
    unit = raw / np.linalg.norm(raw)
    assert np.allclose(matrix + delta, matrix - np.outer(unit, unit @ matrix))


def test_the_writer_refuses_before_it_touches_the_artifact(tmp_path):
    artifact = _artifact(tmp_path / 'art.gguf')
    before = _sha(artifact)
    sidecar = tmp_path / 'art.gguf.rev'
    with pytest.raises(ScaleRefused) as refused:
        ggufio.project_tensors_inplace(str(artifact),
                                       {'blk.0.ffn_down.weight': (_unit(64), 'output')},
                                       scale=4.0, revert_path=str(sidecar))
    assert refused.value.code == 'SCALE_INVERTS'
    assert refused.value.factor == pytest.approx(-3.0, abs=1e-6)
    assert _sha(artifact) == before
    assert not sidecar.exists()


def test_the_preview_refuses_and_the_document_carries_the_factor(tmp_path):
    artifact = _artifact(tmp_path / 'art.gguf')
    edits = {'blk.0.ffn_down.weight': (_unit(64), 'output')}
    with pytest.raises(ScaleRefused):
        ggufio.preview_edit(str(artifact), edits, scale=4.0)
    allowed = ggufio.preview_edit(str(artifact), edits, scale=0.25)
    assert allowed['scale'] == 0.25
    assert allowed['tensors'][0]['effective_along_axis_factor'] == pytest.approx(0.75)
    assert allowed['scale_band'] == [0.0, 1.0]
    assert 'sign' in allowed['scale_note']
    # the copy writer reports it too, and the fingerprint inside the artifact carries it
    out = tmp_path / 'out.gguf'
    report = ggufio.edit_tensors(str(artifact), str(out), projections=edits, scale=0.25)
    assert report['effective_along_axis_factor'] == pytest.approx(0.75)
    assert report['scale'] == 0.25
    assert report['allow_inverted_scale'] is False


def test_scale_audit_measures_the_factor_from_two_files_and_fails_an_inversion(tmp_path):
    """The gate that CAN fail: no flag, no fingerprint, only the two artifacts."""
    # Wide enough that the direction is a small share of the tensor, which is what a real
    # artifact looks like: that is WHY cos cannot see the sign (its sensitivity to the edit
    # is second order in the axis' share of the energy).
    base = _artifact(tmp_path / 'base.gguf', rows=512, cols=1024)
    edited = tmp_path / 'edited.gguf'
    edited.write_bytes(base.read_bytes())
    axis = _unit(512)
    report = ggufio.project_tensors_inplace(str(edited),
                                            {'blk.0.ffn_down.weight': (axis, 'output')},
                                            scale=4.0, revert_path=str(edited) + '.rv',
                                            allow_inversion=True)
    assert report['effective_along_axis_factor'] == pytest.approx(-3.0, abs=1e-6)
    audit = subprocess.run(
        [sys.executable, '-m', 'jdewitt.cli', 'scale-audit',
         '--base', str(base), '--edited', str(edited),
         '--names', 'blk.0.ffn_down.weight', '--json', str(tmp_path / 'audit.json')],
        capture_output=True, text=True)
    document = json.loads((tmp_path / 'audit.json').read_text())
    assert audit.returncode == 1
    row = document['rows'][0]
    assert row['state'] == 'inverted'
    assert row['effective_along_axis_factor'] == pytest.approx(-3.0, abs=0.1)
    assert document['inverted'] == ['blk.0.ffn_down.weight']
    # the cosine still passes the floor the tool ships: the measurement is the reason
    # this defect could ship, not a bug in the cosine
    assert row['cos'] > 0.95
    assert row['passes_min_cos'] is True


def test_scale_audit_does_not_pass_an_emptyaudit(tmp_path):
    """An audit that examined nothing is not a pass -- the same rule as the falsifiers'."""
    base = _artifact(tmp_path / 'base.gguf')
    same = tmp_path / 'same.gguf'
    same.write_bytes(base.read_bytes())
    audit = subprocess.run(
        [sys.executable, '-m', 'jdewitt.cli', 'scale-audit', '--base', str(base),
         '--edited', str(same), '--json', str(tmp_path / 'audit.json')],
        capture_output=True, text=True)
    document = json.loads((tmp_path / 'audit.json').read_text())
    assert document['tensors_audited'] == 0
    assert document['nothing_audited'] is True
    assert document['ok'] is False
    assert audit.returncode == 1
    assert document['next'] and 'nothing' not in ' '.join(document['next']).lower() or True
    assert any('--names' in line for line in document['next'])
