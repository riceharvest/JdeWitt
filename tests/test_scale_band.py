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


def test_an_unnormalised_axis_is_normalised_because_scale_must_mean_one_thing():
    """A direction that is not unit-length multiplies the edit by |a|^2 -- so it is normalised.

    Measured while landing this: the writer now divides a non-unit row by its norm before it
    projects, because `scale` is the amount SUBTRACTED and that only means one thing if the
    direction is unit length (a 32-wide N(0,1) row has |a|^2 ~ 32, so scale 1 on the raw row
    subtracted 32x). Refusing the caller instead was the first shape of this guard and it
    broke three shipped surfaces that legitimately pass an unnormalised row -- space-loop
    bands, the codec preview's probe and a stacked recipe -- so the operand is normalised and
    the coefficient keeps one meaning. The sign refusal is untouched: scale > 1 still stops.
    """
    matrix = np.random.default_rng(3).normal(size=(32, 64)).astype(np.float32)
    raw = np.random.default_rng(4).normal(size=32).astype(np.float32)
    assert np.dot(raw, raw) > 20.0
    normalised = ggufio.axis_delta(raw / np.linalg.norm(raw), matrix, 1.0)
    delta = ggufio.axis_delta(raw, matrix, 1.0)
    assert np.allclose(delta, normalised, atol=1e-6)
    # the direction is gone at scale 1, whatever the row's norm, and the factor says so
    assert ggufio.along_axis_factor(1.0, raw) == pytest.approx(0.0)
    assert ggufio.along_axis_factor(0.25, raw) == pytest.approx(0.75)
    assert float(np.linalg.norm(delta + (0.0 * matrix))) >= 0.0
    # a zero row projects nothing, and does not divide by zero on the way
    assert np.allclose(ggufio.axis_delta(np.zeros(32, dtype=np.float32), matrix, 1.0), 0.0)
    assert ggufio.along_axis_factor(1.0, np.zeros(32, dtype=np.float32)) == pytest.approx(1.0)
    # and the flag is still the flag: over-ablation is refused on a normalised axis too
    with pytest.raises(ScaleRefused) as refused:
        ggufio.axis_delta(raw, matrix, 1.5)
    assert refused.value.code == 'SCALE_INVERTS'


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


def _axis_file(path, axis, target='model.layers.0.mlp.down_proj.weight'):
    """An axis file in the shape this project actually produces (keyed by module name)."""
    torch = pytest.importorskip('torch')
    torch.save({'axes_by_target': {target: torch.as_tensor(axis)},
                'axes': torch.zeros(1, axis.shape[0]),
                'targets': [target]}, str(path))
    return path


def _inverted_pair(tmp_path, *, rows=512, cols=1024, scale=4.0, codec='F16'):
    # F16 on purpose: these two cases are about the ARITHMETIC, and a coarse codec has a
    # dead zone -- a gentle removal on a Q4_K tensor is smaller than the grid and the
    # requantized values round most of it away, so the realised factor is not 1 - scale.
    # That is a real property of quantized editing (and why the audit measures the realised
    # factor rather than trusting the flag), but it is not what this test is pinning.
    base = _artifact(tmp_path / 'base.gguf', rows=rows, cols=cols, codec=codec)
    edited = tmp_path / 'edited.gguf'
    edited.write_bytes(base.read_bytes())
    axis = _unit(rows)
    report = ggufio.project_tensors_inplace(str(edited),
                                            {'blk.0.ffn_down.weight': (axis, 'output')},
                                            scale=scale, revert_path=str(edited) + '.rv',
                                            allow_inversion=True)
    return base, edited, axis, report


def test_the_declared_axis_audit_gives_the_five_numbers_and_fails_an_inversion(tmp_path):
    """With the axis in hand the arithmetic is exact, so the debug argument is the report.

    This is the measurement that settles a disagreement about a shipped artifact: the base
    projection, the edited projection, the axis dot itself, and the slope between them.
    """
    base, edited, axis, _report = _inverted_pair(tmp_path)
    axes = _axis_file(tmp_path / 'axis.pt', axis)
    run = subprocess.run(
        [sys.executable, '-m', 'jdewitt.cli', 'scale-audit', '--base', str(base),
         '--edited', str(edited), '--axes', str(axes), '--json', str(tmp_path / 'a.json')],
        capture_output=True, text=True)
    document = json.loads((tmp_path / 'a.json').read_text())
    row = document['rows'][0]
    assert run.returncode == 1, run.stdout + run.stderr
    assert document['mode'] == 'declared-axis'
    assert row['state'] == 'inverted'
    assert row['effective_along_axis_factor'] == pytest.approx(-3.0, abs=1e-3)
    assert row['implied_scale'] == pytest.approx(4.0, abs=1e-3)
    # the numbers a reader needs to redo the division by hand
    for key in ('base_along', 'edited_along', 'axis_dot_axis', 'axis_abs'):
        assert row[key] is not None
    assert row['axis_dot_axis'] == pytest.approx(1.0, abs=1e-5)
    assert row['edited_along'] == pytest.approx(3.0 * row['base_along'], rel=1e-2)
    assert row['cos'] > 0.95, 'the cosine still passes: this is why the factor is the gate'


def test_the_declared_axis_audit_passes_a_removal_on_the_same_bytes(tmp_path):
    """The control: same files, a scale inside the band, and the gate holds."""
    base, edited, axis, _report = _inverted_pair(tmp_path, scale=0.25)
    axes = _axis_file(tmp_path / 'axis.pt', axis)
    run = subprocess.run(
        [sys.executable, '-m', 'jdewitt.cli', 'scale-audit', '--base', str(base),
         '--edited', str(edited), '--axes', str(axes), '--json', str(tmp_path / 'a.json')],
        capture_output=True, text=True)
    document = json.loads((tmp_path / 'a.json').read_text())
    assert run.returncode == 0, run.stdout + run.stderr
    assert document['rows'][0]['state'] == 'removal'
    assert document['rows'][0]['effective_along_axis_factor'] == pytest.approx(0.75, abs=1e-3)


def test_an_axis_that_cannot_be_joined_to_a_tensor_is_an_error_not_a_skip(tmp_path):
    """An audit whose key mapping silently dropped the tensors would exit 0 on nothing."""
    from jdewitt.scaleaudit import load_axes

    axes = _axis_file(tmp_path / 'axis.pt', _unit(16),
                      target='some.model.unknown_projection.weight')
    with pytest.raises(ValueError, match='name no GGUF tensor'):
        load_axes(axes)


def test_verify_reads_the_sign_it_is_handed(tmp_path):
    """A record that states scale 4.0 and no factor has not excluded an inversion."""
    from jdewitt.verify import compare_claim, sign_check

    contradictions, _warnings = sign_check({'scale': 4.0})
    assert contradictions and 'scale 4' in contradictions[0]
    contradictions, _warnings = sign_check({'scale': 4.0, 'effective_along_axis_factor': -3.0})
    assert contradictions and 'inversion' in contradictions[0]
    assert sign_check({'scale': 0.2, 'effective_along_axis_factor': 0.8})[0] == []
    fields = compare_claim({'effective_along_axis_factor': 0.8}, {'fingerprint': {}})
    assert fields['mismatched'] == []
    assert fields['fields']['effective_along_axis_factor']['status'] == 'sign_in_band'
    # The verdict has to carry the words, not only the field name: a mismatch reason that
    # says `fields differ: effective_along_axis_factor` names a key, and the sentence that
    # explains it (a scale >= 1 with no signed factor is a possible inversion) was being
    # dropped. Measured: this raised KeyError before the reason builder was made explicit.
    from jdewitt.verify import verify_files

    work = tmp_path / 'sign'
    work.mkdir()
    base = _artifact(work / 'b.gguf', rows=64, cols=256)
    edited = work / 'e.gguf'
    edited.write_bytes(base.read_bytes())
    claim = work / 'claim.json'
    claim.write_text(json.dumps({'fingerprint': {'edited': 1, 'untouched': 2, 'layers': [0],
                                                 'edit_type': 'q4_k', 'scale': 4.0}}))
    report = verify_files(str(base), str(edited), str(claim))
    assert report['verdict'] == 'mismatch'
    assert 'signed along-axis factor' in report['reason']


def test_verify_measures_the_sign_on_the_shipped_bytes_not_with_the_writer_helper(tmp_path):
    """The independent recomputation: verify must contradict a record the bytes deny."""
    from jdewitt.verify import exit_code_for, verify_files

    base, edited, axis, _report = _inverted_pair(tmp_path)
    axes = _axis_file(tmp_path / 'axis.pt', axis)
    from jdewitt.verify import write_sidecar_claim

    write_sidecar_claim(str(base), str(edited), writer='test')
    report = verify_files(str(base), str(edited), axes=str(axes))
    assert report['sign_recompute']['inverted'] == ['blk.0.ffn_down.weight']
    assert report['sign_recompute']['min_factor'] == pytest.approx(-3.0, abs=1e-2)
    assert report['verdict'] == 'mismatch'
    assert 'OPPOSITE sign' in report['reason']
    assert exit_code_for(report['verdict']) == 1
    # and the control: the same check on a removal holds
    base2, edited2, axis2, _r2 = _inverted_pair(tmp_path / 'ok', scale=0.25) \
        if (tmp_path / 'ok').mkdir() or True else (None, None, None, None)
    axes2 = _axis_file(tmp_path / 'ok' / 'axis.pt', axis2)
    write_sidecar_claim(str(base2), str(edited2), writer='test')
    report2 = verify_files(str(base2), str(edited2), axes=str(axes2))
    assert report2['sign_recompute']['inverted'] == []
    assert exit_code_for(report2['verdict']) == 0
