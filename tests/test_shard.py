# SPDX-License-Identifier: AGPL-3.0-or-later
"""The shard contract: one container, final offsets, disjoint blocks, one byte stream.

The fixture bank carries two layers, so a 2-block plan is the whole footprint split
in half and a 3-block request is clamped to the layers that exist (plan_blocks never
invents an empty block). The real-artifact determinism run is in
``verification/space/shard-run.json``; these tests are what make that run
reproducible without an artifact.
"""
import hashlib
import json
from pathlib import Path

import pytest

from jdewitt.bank_apply import bank_apply
from jdewitt.errors import BankApplyRefused
from jdewitt.shard import ShardRefused, plan_blocks, quota_arithmetic, shard_rewrite

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'verification' / 'space' / 'fixtures'
BANK = FIXTURES / 'bank-apply'
GGUF = BANK / 'fixture-2layer-q8_0.gguf'
ENTRY = 'applyfixture/f00l01-q8'
EDITED = ('blk.0.attn_output.weight', 'blk.0.ffn_down.weight',
          'blk.1.attn_output.weight', 'blk.1.ffn_down.weight')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_plan_blocks_is_a_contiguous_partition_of_the_footprint():
    names = [f'blk.{layer}.{kind}.weight' for layer in range(15, 36)
             for kind in ('attn_output', 'ffn_down')]
    for k in (1, 2, 3, 8):
        blocks = plan_blocks(names, k)
        assert len(blocks) == k
        covered = [name for block in blocks for name in block['tensors']]
        assert sorted(covered) == sorted(names)
        assert len(covered) == len(set(covered))
        spans = [(block['layer_first'], block['layer_last']) for block in blocks]
        assert spans[0][0] == 15 and spans[-1][1] == 35
        for (_, last), (first, _) in zip(spans, spans[1:]):
            assert first == last + 1  # contiguous: blocks are depth ranges, not scatters


def test_plan_blocks_never_emits_an_empty_block():
    blocks = plan_blocks(['blk.0.attn_output.weight', 'blk.1.attn_output.weight'], 5)
    assert len(blocks) == 2
    assert all(block['tensors'] for block in blocks)


def test_shard_counts_produce_the_single_call_bytes(tmp_path):
    single = tmp_path / 'single.gguf'
    plain = bank_apply(BANK, ENTRY, GGUF, single)
    assert plain['output_sha256'] == _sha(single)
    for k in (2, 3):
        out = tmp_path / f'shard-{k}.gguf'
        report = bank_apply(BANK, ENTRY, GGUF, out, shards=k)
        assert report['output_sha256'] == _sha(single), f'{k} shards changed the bytes'
        assert report['shards']['count'] == min(k, 2)
        assert report['container']['offsets_final_from_first_pass'] is True
        assert report['container']['offsets_unchanged'] is True
        assert report['untouched']['verified'] is True
        assert report['untouched']['count'] == 2
        assert report['fingerprint'] == plain['fingerprint']


def _edits(names, hidden=64):
    import numpy as np

    return {name: (np.ones((1, hidden), dtype=np.float32), 'output') for name in names}


def test_each_block_writes_only_its_own_ranges(tmp_path):
    """Between calls, exactly the block that just ran has bytes; every other is a hole."""
    from gguf import GGUFReader

    from jdewitt.shard import plan_blocks

    out = tmp_path / 'disjoint.gguf'
    plan = plan_blocks(list(EDITED), 2)
    state = []

    def watching(block, fn):
        fn()
        reader = GGUFReader(str(out))
        filled = set()
        with open(out, 'rb') as handle:
            for tensor in reader.tensors:
                if tensor.name not in EDITED:
                    continue
                handle.seek(int(tensor.data_offset))
                if set(handle.read(int(tensor.n_bytes))) != {0}:
                    filled.add(tensor.name)
        state.append(filled)
        return None

    report = shard_rewrite(str(GGUF), str(out), _edits(EDITED), edit_type='f16',
                           blocks=2, call=watching)
    assert state[0] == set(plan[0]['tensors'])
    assert state[1] == set(EDITED)
    assert report['container']['offsets_unchanged'] is True


def test_a_plan_that_misses_a_tensor_is_refused_before_any_call(tmp_path):
    """A hole would be an unwritten tensor in a delivered file, so it is refused."""
    out = tmp_path / 'bad.gguf'
    plan = plan_blocks(list(EDITED), 2)
    broken = [plan[0], {**plan[1], 'tensors': plan[1]['tensors'][:-1]}]
    with pytest.raises(ShardRefused) as error:
        shard_rewrite(str(GGUF), str(out), _edits(EDITED), edit_type='f16', blocks=broken)
    assert error.value.code == 'SHARD_UNSUPPORTED'
    assert 'partition' in error.value.message
    assert not out.exists()  # refused before the first byte


def test_a_failed_middle_call_restarts_only_its_block_and_lands_the_same_bytes(tmp_path):
    out = tmp_path / 'resumed.gguf'
    seen = {}

    def flaky(block, fn):
        seen[block['index']] = seen.get(block['index'], 0) + 1
        if block['index'] == 1 and seen[block['index']] == 1:
            raise RuntimeError('simulated queued-out call')
        return fn()

    report = bank_apply(BANK, ENTRY, GGUF, out, shards=2, call=flaky)
    single = tmp_path / 'single.gguf'
    bank_apply(BANK, ENTRY, GGUF, single)
    assert report['output_sha256'] == _sha(single)
    blocks = report['shards']['blocks']
    assert report['shards']['restarts'] == 1
    assert blocks[0]['attempts'] == [{'attempt': 1, 'seconds': blocks[0]['attempts'][0]['seconds'],
                                      'state': 'ok'}]
    assert [item['state'] for item in blocks[1]['attempts']] == ['failed', 'ok']
    assert blocks[1]['restarted'] is True
    # The failed call still spent quota: the arithmetic counts every attempt.
    quota = report['quota']
    assert len(quota['measured_call_seconds']) == 2
    assert quota['measured_total_seconds'] >= quota['successful_seconds_total']
    assert quota['failed_attempt_seconds'] >= 0.0


def test_repair_modes_that_need_every_layer_are_refused_when_sharded(tmp_path):
    with pytest.raises(ShardRefused) as error:
        shard_rewrite(str(GGUF), str(tmp_path / 'x.gguf'),
                      {name: (None, 'output') for name in EDITED},
                      edit_type='f16', blocks=2, repair='norms')
    assert error.value.code == 'SHARD_UNSUPPORTED'
    assert 'repair' in error.value.message


def test_bank_apply_refuses_a_shard_plan_it_cannot_partition(tmp_path):
    """An entry whose footprint the writer cannot shard fails typed, not with a traceback."""
    bank = tmp_path / 'bank'
    bank.mkdir()
    document = json.loads((BANK / 'bank.json').read_text())
    document['entries'][0]['edit']['repair'] = 'norms'
    (bank / 'bank.json').write_text(json.dumps(document))
    import shutil

    shutil.copy(BANK / 'fixture-apply-plan.tar', bank / 'fixture-apply-plan.tar')
    with pytest.raises(BankApplyRefused) as error:
        bank_apply(bank, ENTRY, GGUF, tmp_path / 'out.gguf', shards=2)
    assert error.value.code == 'SHARD_UNSUPPORTED'


def test_a_mid_block_failure_is_repaired_by_the_retry(tmp_path):
    """A killed call that left half a block on disk must land the same bytes on retry."""
    import numpy as np
    from gguf import GGUFReader

    out = tmp_path / 'partial.gguf'
    reference = tmp_path / 'reference.gguf'
    shard_rewrite(str(GGUF), str(reference), _edits(EDITED), edit_type='f16', blocks=2)
    seen = {}

    def half_killed(block, fn):
        seen[block['index']] = seen.get(block['index'], 0) + 1
        fn()
        if block['index'] == 1 and seen[block['index']] == 1:
            # Simulate a call killed after writing part of its block: scribble over
            # the first tensor's stored bytes inside the block's own range.
            reader = GGUFReader(str(out))
            tensor = next(item for item in reader.tensors if item.name == block['tensors'][0])
            with open(out, 'r+b') as handle:
                handle.seek(int(tensor.data_offset) + 64)
                handle.write(np.full(96, 0xAB, dtype=np.uint8).tobytes())
            raise RuntimeError('simulated kill mid-block')
        return None

    report = shard_rewrite(str(GGUF), str(out), _edits(EDITED), edit_type='f16',
                           blocks=2, call=half_killed)
    assert report['shards']['blocks'][1]['attempts'][0]['state'] == 'failed'
    assert report['shards']['blocks'][1]['attempts'][1]['state'] == 'ok'
    assert hashlib.sha256(Path(out).read_bytes()).hexdigest() == _sha(reference)
    assert report['untouched']['verified'] is True


def test_quota_arithmetic_prints_both_accountings():
    blocks = [{'seconds': 40.0, 'attempts': [{'seconds': 40.0}]},
              {'seconds': 30.0, 'attempts': [{'seconds': 20.0}, {'seconds': 30.0}]},
              {'seconds': 50.0, 'attempts': [{'seconds': 50.0}]}]
    quota = quota_arithmetic(blocks, per_call_cap=120, daily_quota=300, spend_budget=240)
    assert quota['measured_call_seconds'] == [40.0, 50.0, 50.0]
    assert quota['measured_total_seconds'] == 140.0
    assert quota['successful_seconds_total'] == 120.0
    assert quota['failed_attempt_seconds'] == 20.0
    assert quota['worst_case_declared_seconds'] == 360
    assert quota['fits_budget_measured'] is True
    assert quota['fits_budget_declared'] is False
    assert quota['max_calls_within_quota_declared'] == 2
