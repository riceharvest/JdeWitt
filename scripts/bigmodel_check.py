#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce every measured claim in BIGMODEL.md, on synthetic fixtures, no GPU.

Run from the repo root:

    python scripts/bigmodel_check.py

Prints one JSON document and exits 0 only when every check passes. Nothing here is a
model: the shards are numpy arrays written by ``safetensors.numpy``, and every claim is
a byte comparison or a measured resident-set delta.

Checks, in report order:

  rss_bound            a 192 MiB / 8-shard checkpoint edited at a 32 MiB cap: peak
                       tracemalloc growth stays under ``2*cap + 3*COPY_CHUNK`` while the
                       checkpoint is 6x the cap
  untouched_identical  every untouched shard and every untouched tensor of an edited
                       shard is byte-identical; the touched tensors differ
  kill_resume          a simulated kill after shard 0, then resume: byte-identical to an
                       uninterrupted reference run, and shard 0 is not re-applied
  revert_byte_exact    revert restores every shard to the source bytes and proves it
                       per shard against the source digest
  cap_refusal          a tensor one byte over the cap is refused with its exact id and
                       size, and no output directory appears
  four_bit_guard       the 4-bit path refuses LOAD_4BIT_EXTRA_MISSING naming the extra
                       when bitsandbytes is hidden, and builds a real NF4 config when it
                       is present (this box has it)
  model_free_import    jdewitt.quantload and jdewitt.shardapply import with torch blocked
"""
from __future__ import annotations

import hashlib
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt import errors, quantload, shardapply  # noqa: E402

FAILURES = []


def check(name, condition, detail):
    row = {'check': name, 'ok': bool(condition), 'detail': detail}
    if not condition:
        FAILURES.append(row)
    return row


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def header(path):
    raw = Path(path).read_bytes()
    size = int.from_bytes(raw[:8], 'little')
    return json.loads(raw[8:8 + size]), 8 + size, raw


def big_checkpoint(directory, shards=8, rows=4096, cols=1536):
    """``shards`` shards of ``rows x cols`` float32 (24 MiB each at the defaults).

    Every element is nonzero and distinct per shard, so a delta that lands and a delta
    that is silently dropped cannot look the same.
    """
    from safetensors.numpy import save_file
    directory.mkdir(parents=True)
    weight_map = {}
    for index in range(shards):
        array = (np.arange(rows * cols, dtype=np.float32).reshape(rows, cols) % 97) / 97.0
        array += index
        name = f'model-{index + 1:05d}-of-{shards:05d}.safetensors'
        save_file({f'layers.{index}.weight': array}, directory / name)
        weight_map[f'layers.{index}.weight'] = name
    (directory / 'model.safetensors.index.json').write_text(
        json.dumps({'metadata': {'total_size': 0}, 'weight_map': weight_map}))
    (directory / 'config.json').write_text('{"model_type":"fixture"}')
    return weight_map


def main():
    scratch = Path(tempfile.mkdtemp(prefix='bigmodel-check-'))
    rows = []
    try:
        source = scratch / 'src'
        weight_map = big_checkpoint(source)
        total = sum(path.stat().st_size for path in source.glob('*.safetensors'))
        cap = 32 * 1024 * 1024
        edits = {f'layers.{index}.weight': np.full(4096 * 1536, 0.25, np.float32) for index in (0, 3, 7)}

        # ---- rss_bound + untouched_identical, measured in one pass
        rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        tracemalloc.start()
        traced_before = tracemalloc.get_traced_memory()[1]
        report = shardapply.apply(source, scratch / 'out', edits, max_tensor_bytes=cap)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        growth = peak - traced_before
        bound = report['rss_bound_bytes']
        rows.append(check(
            'rss_bound', bound == 2 * shardapply.ROW_BLOCK + 3 * shardapply.COPY_CHUNK and growth <= bound,
            {'checkpoint_bytes': total, 'checkpoint_mib': round(total / 2 ** 20, 1),
             'cap_bytes': cap, 'stated_bound_bytes': bound, 'row_block_bytes': shardapply.ROW_BLOCK,
             'copy_chunk_bytes': shardapply.COPY_CHUNK,
             'tracemalloc_growth_bytes': growth, 'ru_maxrss_delta_mib': round((rss_after - rss_before) / 1024, 1),
             'checkpoint_over_cap': round(total / cap, 2),
             'bound_over_cap': round(bound / cap, 2)}))

        touched = set(report['shards_written'])
        edited = sorted(edits)
        problems = []
        for shard in sorted(weight_map.values()):
            if shard not in touched:
                if sha(scratch / 'out' / shard) != sha(source / shard):
                    problems.append(f'{shard}: untouched but not byte-identical')
                continue
            before, base_before, raw_before = header(source / shard)
            after, base_after, raw_after = header(scratch / 'out' / shard)
            if base_before != base_after:
                problems.append(f'{shard}: header moved')
            for tensor, info in before.items():
                start, end = info['data_offsets']
                got = raw_after[base_after + start:base_after + end]
                want = raw_before[base_before + start:base_before + end]
                if tensor in edited and got == want:
                    problems.append(f'{tensor}: edited but byte-identical')
                if tensor not in edited and got != want:
                    problems.append(f'{tensor}: untouched but bytes moved')
        rows.append(check('untouched_identical',
                          not problems and report['untouched_shards_identical'] == len(weight_map) - len(touched),
                          {'edited_tensors': len(edited), 'touched_shards': sorted(touched),
                           'untouched_shards_identical': report['untouched_shards_identical'],
                           'shards_without_edits': len(weight_map) - len(touched), 'problems': problems}))

        # ---- revert_byte_exact
        reverted = shardapply.revert(scratch / 'out')
        mismatch = [shard for shard in weight_map.values()
                    if sha(scratch / 'out' / shard) != sha(source / shard)]
        rows.append(check('revert_byte_exact',
                          reverted['byte_exact'] and not mismatch
                          and len(reverted['restored']) == len(touched),
                          {'restored_shards': len(reverted['restored']), 'byte_exact': reverted['byte_exact'],
                           'mismatched_shards': mismatch}))

        # ---- kill_resume, on a fresh small checkpoint so the kill is cheap to reason about
        small = scratch / 'small'
        weight_map = big_checkpoint(small, shards=3, rows=256, cols=256)
        small_edits = {f'layers.{index}.weight': np.full(256 * 256, 0.5, np.float32) for index in (0, 1, 2)}
        shardapply.apply(small, scratch / 'reference', small_edits)
        reference = {path.name: sha(path) for path in (scratch / 'reference').glob('*.safetensors')}

        def kill(index):
            raise shardapply.SimulatedKill(f'kill after {index}')

        shardapply._HALT_HOOK = kill
        try:
            shardapply.apply(small, scratch / 'resumed', small_edits)
        except shardapply.SimulatedKill:
            pass
        finally:
            shardapply._HALT_HOOK = None
        committed = shardapply.journal_summary(scratch / 'resumed')['committed_shards']
        halfway = {name: sha(scratch / 'resumed' / name) for name in committed}
        resumed = shardapply.apply(small, scratch / 'resumed', small_edits)
        final = {path.name: sha(path) for path in (scratch / 'resumed').glob('*.safetensors')}
        preserved = all(sha(scratch / 'resumed' / name) == digest for name, digest in halfway.items())
        rows.append(check('kill_resume',
                          final == reference and bool(committed) and resumed['resumed']
                          and resumed['shards_reused'] == committed and preserved,
                          {'committed_before_kill': committed, 'reused_on_resume': resumed['shards_reused'],
                           'written_on_resume': resumed['shards_written'],
                           'identical_to_uninterrupted': final == reference,
                           'committed_shards_not_rewritten': preserved}))

        # ---- cap_refusal
        over = scratch / 'small' / weight_map['layers.0.weight']
        size = header(over)[0]['layers.0.weight']
        size = size['data_offsets'][1] - size['data_offsets'][0]
        refused = None
        try:
            shardapply.apply(small, scratch / 'capped', {'layers.0.weight': np.zeros(size // 4, np.float32)},
                             max_tensor_bytes=size - 4)
        except errors.SafetensorsApplyRefused as error:
            refused = error
        rows.append(check('cap_refusal',
                          refused is not None and refused.code == 'TENSOR_OVER_CAP'
                          and 'layers.0.weight' in str(refused) and str(size) in str(refused)
                          and not (scratch / 'capped').exists(),
                          {'code': getattr(refused, 'code', None), 'tensor_bytes': size,
                           'message': str(refused), 'out_created': (scratch / 'capped').exists()}))

        # ---- four_bit_guard
        real_spec = quantload._spec
        quantload._spec = lambda name: None if name == 'bitsandbytes' else real_spec(name)
        try:
            missing = quantload.refusal_for(quantload.probe())
        finally:
            quantload._spec = real_spec
        present = quantload.probe()
        built = None
        if present['available']:
            config, _ = quantload.quantization_config('bfloat16', 'nf4', True)
            built = {'load_in_4bit': config.load_in_4bit, 'quant_type': config.bnb_4bit_quant_type,
                     'double_quant': config.bnb_4bit_use_double_quant,
                     'compute_dtype': str(config.bnb_4bit_compute_dtype)}
        rows.append(check('four_bit_guard',
                          missing is not None and missing.code == 'LOAD_4BIT_EXTRA_MISSING'
                          and 'jdewitt[fit]' in str(missing)
                          and (built is None or (built['load_in_4bit'] and built['quant_type'] == 'nf4'
                                                 and 'bfloat16' in built['compute_dtype'])),
                          {'missing_code': getattr(missing, 'code', None), 'missing_message': str(missing),
                           'probe_available_here': present['available'],
                           'bnb_version': present['bitsandbytes'], 'config_built': built}))

        # ---- model_free_import
        blocker = ("import sys, importlib.abc\n"
                   "class Block(importlib.abc.MetaPathFinder):\n"
                   "    def find_spec(self, name, *a):\n"
                   "        if name and name.split('.')[0] in {'torch','transformers','bitsandbytes'}:\n"
                   "            raise AssertionError('model runtime imported: ' + name)\n"
                   "sys.meta_path.insert(0, Block())\n"
                   "import jdewitt.quantload, jdewitt.shardapply\n"
                   "print('ok')\n")
        probe = subprocess.run([sys.executable, '-c', blocker], cwd=ROOT, capture_output=True, text=True)
        rows.append(check('model_free_import', probe.returncode == 0 and 'ok' in probe.stdout,
                          {'exit': probe.returncode, 'stdout': probe.stdout.strip(),
                           'stderr': probe.stderr.strip()[-400:]}))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    report = {'schema': 'jdewitt-bigmodel-check-v1', 'ok': not FAILURES, 'checks': rows,
              'failures': FAILURES,
              'note': 'synthetic fixtures only; every claim is a byte comparison or a measured resident-set delta'}
    print(json.dumps(report, indent=2))
    return 0 if not FAILURES else 1


if __name__ == '__main__':
    raise SystemExit(main())
