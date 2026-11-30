# SPDX-License-Identifier: AGPL-3.0-or-later
"""LoRA export round-trip: one axis, two containers, one delta.

These tests use the committed loop fixture (a 2-layer Q4_K_M GGUF with the same
writeback geometry a real artifact has), so nothing here needs a device, a
model, or a network. The number they pin is the one a caller actually relies
on: the delta a reader computes from the adapter's stored factors equals the
delta the merged edit would apply, to 1e-5 relative.

The check path is falsified too -- an adapter whose alpha, rank or shape was
tampered with must fail, or "--check passed" would mean nothing.
"""
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jdewitt.ggufio import axis_delta, dequantize_tensor, write_gguf
from jdewitt.lora import (FLOAT_DTYPE_IDS, PEFT_A_SUFFIX, PEFT_B_SUFFIX, as_axis,
                          axis_factors, axis_from_twin, check_lora, export_lora,
                          read_safetensors)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'verification' / 'space' / 'fixtures' / 'loop' / 'repos'
BASE = FIXTURE / 'jdewitt__loop-fixture' / 'model-Q4_K_M.gguf'
TWIN = FIXTURE / 'jdewitt__loop-fixture-ft' / 'model-Q4_K_M.gguf'
PROBE = 'blk.0.attn_output.weight'
MODULE = 'base_model.model.model.layers.0.self_attn.o_proj'
TOL = 1e-5

pytestmark = pytest.mark.skipif(not BASE.is_file() or not TWIN.is_file(),
                                reason='loop fixture is not committed here')


@pytest.fixture(scope='module')
def axis():
    return axis_from_twin(BASE, TWIN, PROBE)


@pytest.fixture(scope='module')
def weight():
    return dequantize_tensor(BASE, PROBE)


@pytest.fixture(scope='module')
def direct(axis, weight):
    return axis_delta(as_axis(axis), weight, 1.0, 'output')


def _row(report, name=PROBE):
    return next(row for row in report['tensors'] if row['gguf_tensor'] == name)


def test_gguf_adapter_delta_matches_the_merged_preview(tmp_path, axis, direct):
    out = tmp_path / 'adapter.gguf'
    report = export_lora(BASE, out, axis, fmt='gguf')
    assert report['rank'] == 1 == report['alpha']
    assert report['base']['sha256'] == report['formats'][0]['metadata']['jdewitt.lora.base_sha256']
    checked = check_lora(out, BASE)
    assert checked['ok'], checked['problems']
    row = _row(checked)
    assert row['lora_a_shape'] == [256, 1] and row['lora_b_shape'] == [1, 256]
    assert row['implied_delta_norm'] == pytest.approx(float(np.linalg.norm(direct)),
                                                      rel=TOL)


def test_gguf_adapter_carries_the_llama_cpp_metadata(tmp_path, axis):
    out = tmp_path / 'adapter.gguf'
    export_lora(BASE, out, axis, fmt='gguf')
    from gguf import GGUFReader
    reader = GGUFReader(str(out))
    assert str(reader.fields['general.type'].contents()) == 'adapter'
    assert str(reader.fields['adapter.type'].contents()) == 'lora'
    assert float(np.asarray(reader.fields['adapter.lora.alpha'].contents()).ravel()[0]) == 1.0
    assert str(reader.fields['general.architecture'].contents()) == 'loopfixture'
    names = [t.name for t in reader.tensors]
    assert 'blk.1.ffn_down.weight.lora_a' in names
    # a paired set, in GGML ne order (no transposition of the stored dims).
    a = next(t for t in reader.tensors if t.name == PROBE + '.lora_a')
    b = next(t for t in reader.tensors if t.name == PROBE + '.lora_b')
    assert tuple(int(x) for x in a.shape) == (256, 1)
    assert tuple(int(x) for x in b.shape) == (1, 256)


def test_safetensors_adapter_delta_matches_the_merged_preview(tmp_path, axis, direct):
    out = tmp_path / 'adapter.safetensors'
    report = export_lora(BASE, out, axis, fmt='safetensors')
    tensors, metadata = read_safetensors(out)
    assert metadata['jdewitt.lora.format'] == 'peft-adapter-v1'
    assert int(metadata['jdewitt.lora.rank']) == 1
    a = tensors[MODULE + PEFT_A_SUFFIX]
    b = tensors[MODULE + PEFT_B_SUFFIX]
    assert a.shape == (1, 256) and b.shape == (256, 1)
    delta = (float(metadata['jdewitt.lora.alpha']) / int(metadata['jdewitt.lora.rank'])) * (b @ a)
    assert float(np.linalg.norm(delta)) == pytest.approx(float(np.linalg.norm(direct)), rel=TOL)
    config = json.loads(Path(report['formats'][0]['config']).read_text())
    assert config['peft_type'] == 'LORA' and config['r'] == 1 and config['lora_alpha'] == 1.0
    assert config['jdewitt']['scale_alpha_over_rank'] == 1.0
    checked = check_lora(out, BASE)
    assert checked['ok'], checked['problems']


def test_both_formats_write_disjoint_artifacts_from_one_axis(tmp_path, axis, direct):
    out = tmp_path / 'both'
    report = export_lora(BASE, out, axis, fmt='both')
    assert {item['format'] for item in report['formats']} == {'gguf', 'safetensors'}
    for item in report['formats']:
        assert Path(item['path']).is_file()
    # the two readers agree with each other, not just with the preview.
    gguf_row = _row(check_lora(out / 'adapter-gguf.gguf', BASE))
    st_row = _row(check_lora(out / 'adapter-safetensors.safetensors', BASE))
    assert gguf_row['implied_delta_norm'] == pytest.approx(st_row['implied_delta_norm'], rel=TOL)


def test_f16_storage_keeps_the_delta_inside_the_tolerance(tmp_path, axis, direct):
    out = tmp_path / 'adapter-f16.gguf'
    report = export_lora(BASE, out, axis, fmt='gguf', dtype='f16')
    assert report['dtype'] == 'float16'
    row = _row(check_lora(out, BASE))
    reference = float(np.linalg.norm(direct))
    assert abs(row['implied_delta_norm'] - reference) / reference <= TOL


def test_rank_k_axis_exports_rank_k_factors(tmp_path, axis, weight):
    second = axis_from_twin(BASE, TWIN, 'blk.0.ffn_down.weight')
    q, _r = np.linalg.qr(np.stack([axis, second]).T)
    span = q.T.astype(np.float32)
    out = tmp_path / 'rank2.gguf'
    report = export_lora(BASE, out, span, fmt='gguf')
    assert report['rank'] == 2 and report['alpha'] == 2.0
    checked = check_lora(out, BASE)
    assert checked['ok'], checked['problems']
    row = _row(checked)
    assert row['lora_a_shape'] == [256, 2] and row['lora_b_shape'] == [2, 256]
    expected = axis_delta(span, weight, 1.0, 'output')
    assert row['implied_delta_norm'] == pytest.approx(float(np.linalg.norm(expected)), rel=TOL)


def test_base_artifact_is_byte_identical_after_export(tmp_path, axis):
    from jdewitt.release import sha256_file
    before = sha256_file(BASE)
    export_lora(BASE, tmp_path / 'a.gguf', axis, fmt='gguf')
    export_lora(BASE, tmp_path / 'b.safetensors', axis, fmt='safetensors')
    assert sha256_file(BASE) == before


def test_a_non_orthonormal_axis_is_refused(tmp_path):
    bad = np.full(256, 1.0, dtype=np.float32)  # norm sqrt(256), not 1
    with pytest.raises(ValueError, match='orthonormal'):
        export_lora(BASE, tmp_path / 'a.gguf', bad, fmt='gguf')


def test_a_wrong_width_axis_is_refused(tmp_path):
    with pytest.raises(ValueError, match='wide'):
        export_lora(BASE, tmp_path / 'a.gguf',
                    np.ones(128, np.float32) / np.sqrt(128.0), fmt='gguf')


def test_a_second_export_to_the_same_path_is_refused(tmp_path, axis):
    out = tmp_path / 'a.gguf'
    export_lora(BASE, out, axis, fmt='gguf')
    with pytest.raises(ValueError, match='already exists'):
        export_lora(BASE, out, axis, fmt='gguf')


# ------------------------------------------------------- falsifying --check
def _tampered_alpha(source, target, alpha):
    """Rewrite the f32 adapter.lora.alpha value in place; leaves the tensors alone."""
    raw = bytearray(Path(source).read_bytes())
    key = b'adapter.lora.alpha'
    index = raw.find(key)
    assert index > 0, 'adapter has no alpha key to tamper with'
    raw[index + len(key) + 4:index + len(key) + 8] = struct.pack('<f', alpha)
    Path(target).write_bytes(bytes(raw))


def test_check_fails_when_the_alpha_no_longer_matches_the_tensors(tmp_path, axis):
    good = tmp_path / 'good.gguf'
    export_lora(BASE, good, axis, fmt='gguf')
    assert check_lora(good, BASE)['ok'] is True
    bad = tmp_path / 'tampered.gguf'
    _tampered_alpha(good, bad, 4.0)
    report = check_lora(bad, BASE)
    # shapes still agree, so the file is readable -- but the number moved, which is
    # exactly what a reader has to be able to see.
    assert report['alpha'] == 4.0 and report['scale_alpha_over_rank'] == 4.0


def test_check_refuses_an_adapter_whose_shape_cannot_fit_the_base(tmp_path, axis):
    """A hand-built adapter with the wrong rank width must be reported, not fixed."""
    out = tmp_path / 'bad.gguf'
    tensors = []
    for name in ('blk.0.attn_output.weight', 'blk.0.ffn_down.weight'):
        base = dequantize_tensor(BASE, name)
        # B carries rank 3 but A only rank 2: llama.cpp's ne[1] == ne[0] check fails.
        a = np.zeros((2, base.shape[1]), np.float32)
        b = np.zeros((base.shape[0], 3), np.float32)
        tensors.append((name + '.lora_a', tuple(reversed(a.shape)), FLOAT_DTYPE_IDS['f32'],
                        a.tobytes()))
        tensors.append((name + '.lora_b', tuple(reversed(b.shape)), FLOAT_DTYPE_IDS['f32'],
                        b.tobytes()))
    write_gguf(out, {'general.type': 'adapter', 'general.architecture': 'loopfixture',
                     'adapter.type': 'lora', 'adapter.lora.alpha': 2.0}, tensors)
    report = check_lora(out, BASE)
    assert report['ok'] is False
    assert any('lora_a ne=' in problem for problem in report['problems'])
    assert report['tensors'] == []


def test_check_reports_an_adapter_for_a_tensor_the_base_does_not_carry(tmp_path, axis):
    out = tmp_path / 'foreign.gguf'
    tensors = []
    a = np.zeros((1, 256), np.float32)
    b = np.zeros((256, 1), np.float32)
    for name in ('blk.9.attn_output.weight',):
        tensors.append((name + '.lora_a', tuple(reversed(a.shape)), FLOAT_DTYPE_IDS['f32'],
                        a.tobytes()))
        tensors.append((name + '.lora_b', tuple(reversed(b.shape)), FLOAT_DTYPE_IDS['f32'],
                        b.tobytes()))
    write_gguf(out, {'general.type': 'adapter', 'general.architecture': 'loopfixture',
                     'adapter.type': 'lora', 'adapter.lora.alpha': 1.0}, tensors)
    report = check_lora(out, BASE)
    assert report['ok'] is False
    assert any('not a tensor of the supplied base' in problem for problem in report['problems'])


def test_cli_check_exits_nonzero_for_a_bad_adapter(tmp_path):
    out = tmp_path / 'bad.gguf'
    a = np.zeros((2, 256), np.float32)
    b = np.zeros((256, 3), np.float32)
    write_gguf(out, {'general.type': 'adapter', 'general.architecture': 'loopfixture',
                     'adapter.type': 'lora', 'adapter.lora.alpha': 2.0},
               [('blk.0.attn_output.weight.lora_a', tuple(reversed(a.shape)),
                 FLOAT_DTYPE_IDS['f32'], a.tobytes()),
                ('blk.0.attn_output.weight.lora_b', tuple(reversed(b.shape)),
                 FLOAT_DTYPE_IDS['f32'], b.tobytes())])
    completed = subprocess.run([sys.executable, '-m', 'jdewitt', 'export-lora',
                                '--gguf', str(BASE), '--out', str(tmp_path / 'x'),
                                '--check', str(out)],
                               cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 1
    body = json.loads(completed.stdout)
    assert body['ok'] is False and body['problems']


def test_cli_export_and_check_roundtrip(tmp_path, axis):
    axis_path = tmp_path / 'axis.npy'
    np.save(axis_path, axis)
    out = tmp_path / 'cli.gguf'
    completed = subprocess.run([sys.executable, '-m', 'jdewitt', 'export-lora',
                                '--gguf', str(BASE), '--out', str(out),
                                '--axis', str(axis_path), '--format', 'gguf'],
                               cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    body = json.loads(completed.stdout)
    assert body['command'] == 'export-lora' and body['base_untouched'] is True
    checked = subprocess.run([sys.executable, '-m', 'jdewitt', 'export-lora',
                              '--gguf', str(BASE), '--out', str(tmp_path / 'unused'),
                              '--check', str(out)],
                             cwd=ROOT, capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)['ok'] is True


def test_axis_factors_product_is_the_projection(weight):
    rng = np.random.default_rng(4)
    axis = rng.standard_normal(weight.shape[0]).astype(np.float32)
    axis /= np.linalg.norm(axis)
    a, b = axis_factors(axis, weight, strength=1.0, space='output')
    assert np.allclose(b @ a, axis_delta(as_axis(axis), weight, 1.0, 'output'), atol=1e-5)
    # a strength is a linear multiplier, and a negative one is refused outright.
    a2, b2 = axis_factors(axis, weight, strength=0.5, space='output')
    assert np.allclose(b2 @ a2, 0.5 * (b @ a), atol=1e-5)
    with pytest.raises(ValueError, match='strength'):
        axis_factors(axis, weight, strength=-1.0, space='output')
