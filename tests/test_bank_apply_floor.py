# SPDX-License-Identifier: AGPL-3.0-or-later
"""bank-apply's type ladder must take its floor from the WHOLE edited tensor.

``preview_edit`` defaults to two 32-block windows of each tensor. For a rank-1
projection that sample is optimistic: the two windows land on the first and last
rows, and the rows the sample never sees carry no delta but do carry codec error,
which is pure noise against an intent that is not there. On the shipped Qwen3-4B
entry that read blk.29.ffn_down at 0.9974 sampled and 0.8812 over the whole
tensor, and the ladder shipped Q6_K for an edit that misses the entry's 0.95
floor (Q8_0 delivers 0.98).

The fixture below reproduces that shape without a 2.5 GB artifact: a 2-layer
Q4_K artifact whose axis is supported only on the rows the window sample covers,
so the sample reads ~0.999 while the whole tensor reads what the writer delivers.
"""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType, GGUFWriter

from jdewitt.answers import atomic_json
from jdewitt.bank_apply import bank_apply
from jdewitt.data import digest
from jdewitt.errors import BankApplyRefused
from jdewitt.ggufio import preview_edit
from jdewitt.quants import CODECS
from jdewitt.registry import bundle_plan

ARCH = 'probefixture'
LAYERS, HIDDEN, FFN = 2, 256, 1024
ENTRY = 'probefixture/f00l01'
PLAN_KEY = 'probefixturef00l01'
BUNDLE = 'probe-plan.tar'
# preview_edit's default sample: 2 windows x 32 blocks of 256 elements.
WINDOW = 8192
# Row magnitudes: the rows the window sample covers are small, the rows it never
# sees are BIG. The delta is the same size in both (it comes from the projection,
# not from the row), so the unsampled rows read as noise — which is the bug.
SMALL, BIG = 1.0, 40.0


def _sampled_rows(width):
    """(first, last) row indices the default two-window sample covers."""
    k = max(1, WINDOW // width)
    return list(range(k)), list(range(max(k, HIDDEN - k), HIDDEN))


def _axis():
    """Unit axis supported only on the first sampled rows: delta is 0 elsewhere."""
    first, _last = _sampled_rows(HIDDEN)
    axis = np.zeros(HIDDEN, dtype=np.float32)
    axis[first] = 1.0 / np.sqrt(len(first))
    return axis


def _matrix(width, axis, big, seed):
    rng = np.random.default_rng(seed)
    first, last = _sampled_rows(width)
    matrix = rng.standard_normal((HIDDEN, width)).astype(np.float32) * big
    small = first + last
    matrix[small] = rng.standard_normal((len(small), width)).astype(np.float32) * SMALL
    matrix -= np.outer(axis, axis @ matrix)
    matrix += np.outer(8.0 * axis, np.ones(width, dtype=np.float32))
    return matrix


def _pack(matrix, qtype):
    _block_bytes, _block_els, encode, _decode = CODECS[qtype]
    rows = int(matrix.shape[0])
    flat = np.ascontiguousarray(matrix.reshape(-1), dtype=np.float32)
    raw = np.asarray(encode(flat), dtype=np.uint8).reshape(-1)
    return raw.reshape(rows, raw.size // rows), (rows, raw.size // rows)


def _write_gguf(path, big):
    axis = _axis()
    writer = GGUFWriter(str(path), ARCH)
    writer.add_name('probe-fixture')
    writer.add_block_count(LAYERS)
    writer.add_embedding_length(HIDDEN)
    for layer in range(LAYERS):
        for name, matrix in ((f'blk.{layer}.ffn_down.weight', _matrix(FFN, axis, big, 1 + layer)),
                             (f'blk.{layer}.attn_output.weight', _matrix(HIDDEN, axis, big, 11 + layer)),
                             (f'blk.{layer}.attn_q.weight',
                              np.random.default_rng(21 + layer).standard_normal(
                                  (HIDDEN, HIDDEN)).astype(np.float32))):
            packed, shape = _pack(matrix, 'Q4_K')
            writer.add_tensor(name, packed, raw_shape=shape,
                              raw_dtype=GGMLQuantizationType.Q4_K)
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_plan(registry):
    axis = _axis()
    basis = np.stack([axis] * LAYERS).reshape(LAYERS, 1, HIDDEN).astype(np.float32)
    plan = {'basis': torch.from_numpy(basis), 'layers': list(range(LAYERS)),
            'method': 'directional', 'fixture': 'tests/test_bank_apply_floor.py'}
    directory = Path(registry) / 'plans' / PLAN_KEY
    directory.mkdir(parents=True)
    payload = directory / 'plan.pt'
    with payload.open('wb') as stream:
        torch.save(plan, stream)
    meta = {'version': 1, 'key': PLAN_KEY, 'registered_at': '2026-11-24T00:00:00Z',
            'identity_digest': digest({'fixture': ARCH}),
            'payload_sha256': hashlib.sha256(payload.read_bytes()).hexdigest(),
            'model': 'probe-fixture', 'revision': 'fixture', 'method': 'directional',
            'method_options': {}, 'rank': 1, 'seed': 7,
            'generation_fingerprint': {'architecture': ARCH, 'layers': LAYERS,
                                       'hidden_size': HIDDEN, 'rank': 1},
            'suite_digests': {'directions': None, 'selection': None, 'holdout': None},
            'gates': None, 'measured': False}
    meta['meta_digest'] = digest(meta)
    atomic_json(directory / 'meta.json', meta)


def _entry(bundle_sha256, min_cos=0.95, types=('q6_k', 'q8_0')):
    return {'key': ENTRY,
            'base': {'repo': 'jdewitt/probe-fixture', 'revision': 'fixture'},
            'architecture': ARCH,
            'geometry': {'layers': LAYERS, 'hidden': HIDDEN, 'hidden_source': 'artifact'},
            'targets': {'attn': 'attn_output', 'mlp': 'ffn_down'},
            'footprint': {'first': 0, 'last': LAYERS - 1,
                          'fraction': [0.0, (LAYERS - 1) / LAYERS]},
            'strength': {'attn': 1.5, 'mlp': 1.5},
            'edit': {'method': 'directional', 'shape': 'shared', 'space': 'output',
                     'row_normalization': 'none', 'min_cos': min_cos,
                     'types': list(types), 'repair': 'none'},
            'sources': {'quant_types': ['q4_k']},
            'measurement': {'state': 'banked_unmeasured', 'artifact_class': None,
                            'removal': None, 'retention': None, 'config': None},
            'bundle': {'file': BUNDLE, 'sha256': bundle_sha256}}


def _build(tmp_path, big=BIG, min_cos=0.95, types=('q6_k', 'q8_0')):
    """A bank directory and its artifact, both under ``tmp_path``."""
    root = Path(tmp_path)
    gguf = root / 'fixture-2layer-q4_k.gguf'
    _write_gguf(gguf, big)
    with tempfile.TemporaryDirectory() as registry:
        _write_plan(registry)
        written = bundle_plan(registry, PLAN_KEY, root / BUNDLE)
    (root / 'bank.json').write_text(json.dumps(
        {'schema': 'jdewitt-space-bank-v1',
         'entries': [_entry(written['bundle_sha256'], min_cos=min_cos, types=types)]},
        indent=2) + '\n')
    return root, gguf


def _probe(gguf, kind, full):
    """min cos over the same four tensors the ladder probes, at one coverage."""
    from jdewitt import bank as bank_module
    from jdewitt.bank_apply import _build_edits, _plan_rows
    from jdewitt.registry import load_plan, unbundle_plan

    bank_dir = Path(gguf).parent
    resolved = bank_module.resolve(bank_dir, gguf, key=ENTRY)
    with tempfile.TemporaryDirectory() as tmp:
        installed = unbundle_plan(bank_dir / resolved['bundle']['file'], tmp)
        loaded = load_plan(tmp, installed['key'],
                           expect={'hidden': int(resolved['geometry']['hidden'])})
        plan = loaded['plan']
        basis = np.asarray(plan['basis'].detach().float().cpu().numpy(), dtype=np.float32)
        edits, _scales, _axis, strength, _rows, space = _build_edits(
            resolved, basis, _plan_rows(plan, installed['key']), 1.0)
    rows = []
    for group, names in resolved['targets'].items():
        if not names:
            continue
        got = preview_edit(str(gguf), {name: edits[name] for name in names}, names=names,
                           scale=strength[group], target_type=kind, full=full)
        rows.extend(got['tensors'])
    return min(row['cos'] for row in rows), rows


def test_the_window_sample_is_optimistic_on_a_row_scoped_axis(tmp_path):
    """Pins the bug: the default sample clears a floor the whole tensor misses."""
    _bank, gguf = _build(tmp_path)
    sampled, sampled_rows = _probe(gguf, 'q6_k', full=False)
    full, full_rows = _probe(gguf, 'q6_k', full=True)
    assert sampled >= 0.99, sampled
    assert full < 0.90, full
    assert sampled - full > 0.15  # not a rounding difference: a ladder step
    # The full reading says it measured every element; the sampled one does not.
    for row in sampled_rows:
        assert row['coverage'] == 'sampled'
        assert row['elements_measured'] < row['shape'][0] * row['shape'][1]
    for row in full_rows:
        assert row['coverage'] == 'full'
        assert row['elements_measured'] == row['shape'][0] * row['shape'][1]


def test_the_type_ladder_takes_its_floor_from_the_whole_tensor(tmp_path):
    """auto must step past a type whose SAMPLE clears but whose tensor does not."""
    bank_dir, gguf = _build(tmp_path)
    out = Path(tmp_path) / 'edited.gguf'
    report = bank_apply(bank_dir, ENTRY, gguf, out)

    readings = {row['edit_type'].casefold(): row for row in report['edit_type']['readings']}
    # The sample would have stopped at Q6_K; the whole-tensor probe does not.
    assert readings['q6_k']['coverage'] == 'full'
    assert readings['q6_k']['min_cos'] < 0.95
    assert report['edit_type']['chosen'] == 'Q8_0'
    assert report['edit_type']['floor_cleared'] is True
    # ... and the delivered reading of the file it wrote agrees with the probe.
    assert report['edited']['min_cos'] >= 0.95
    assert report['edited']['floor_met'] is True
    assert report['edited']['below_floor'] == []
    assert abs(report['edited']['min_cos'] - readings['q8_0']['min_cos']) <= 0.02
    assert report['ok'] is True
    assert report['status'] == 'applied'
    # Only the accepted type was written: one attempt, the one that shipped.
    assert [row['edit_type'] for row in report['edit_type']['delivered_attempts']] == ['Q8_0']
    assert {row['edited_type'] for row in report['edited']['tensors']} == {'Q8_0'}


def test_a_probe_that_overstates_the_floor_escalates_on_the_delivered_reading(
        tmp_path, monkeypatch):
    """The written file decides ok: a lying probe costs a rewrite, not a false ok."""
    from jdewitt import ggufio

    real = ggufio.preview_edit

    def flattering(*args, **kwargs):
        reading = real(*args, **kwargs)
        if str(kwargs.get('target_type')).casefold() == 'q6_k':
            for row in reading['tensors']:
                row['cos'] = 0.999
            reading['min_cos'] = 0.999
        return reading

    monkeypatch.setattr(ggufio, 'preview_edit', flattering)
    bank_dir, gguf = _build(tmp_path)
    out = Path(tmp_path) / 'edited.gguf'
    report = bank_apply(bank_dir, ENTRY, gguf, out)

    assert report['edit_type']['chosen'] == 'Q8_0'
    attempts = report['edit_type']['delivered_attempts']
    assert [row['edit_type'] for row in attempts] == ['Q6_K', 'Q8_0']
    assert attempts[0]['floor_met'] is False and attempts[0]['delivered_min_cos'] < 0.95
    assert attempts[1]['floor_met'] is True
    assert report['edited']['min_cos'] >= 0.95
    assert report['ok'] is True
    # The file on disk is the accepted one, not the one the probe promised.
    assert {row['edited_type'] for row in report['edited']['tensors']} == {'Q8_0'}


def test_auto_refuses_and_leaves_nothing_when_no_type_delivers_the_floor(tmp_path, monkeypatch):
    """A floor no entry type can store is a refusal, never a below-floor file."""
    from jdewitt import ggufio

    real = ggufio.preview_edit

    def flattering(*args, **kwargs):
        reading = real(*args, **kwargs)
        for row in reading['tensors']:
            row['cos'] = 0.999
        reading['min_cos'] = 0.999
        return reading

    monkeypatch.setattr(ggufio, 'preview_edit', flattering)
    # BIG rows big enough that even Q8_0 misses: the delivered reading refuses.
    bank_dir, gguf = _build(tmp_path, big=200.0)
    out = Path(tmp_path) / 'edited.gguf'
    with pytest.raises(BankApplyRefused) as caught:
        bank_apply(bank_dir, ENTRY, gguf, out)
    assert caught.value.code == 'CODEC_FLOOR'
    assert 'WRITTEN file' in str(caught.value)
    assert not out.exists()
