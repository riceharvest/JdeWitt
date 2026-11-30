# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure --round-error-diffuse against nearest rounding, and prove the invariants around it.

Usage:
  python scripts/rounding_check.py                                  # loop fixture only
  python scripts/rounding_check.py --real PATH/model-Q4_K_M.gguf    # + a real public GGUF (repeatable)
  python scripts/rounding_check.py --reference-tree PATH_TO_MASTER  # + byte-compare the default path
  python scripts/rounding_check.py --human --json-out out.json --scales 0.1,0.25,1,4,16

NO MODEL, NO GPU, NO NETWORK. numpy + gguf only. Every artifact is copied into a private
temp directory; the inputs are only ever read.

For each artifact and each ``--scales`` value the SAME fixed delta (a seeded unit axis,
projected out of the edited tensors at that strength) is written twice per writer, once
with nearest rounding and once with ``--round-error-diffuse``:

  * ``inplace``      project_tensors_inplace: tensors keep their own codec, so every block
                     can keep its own scale/min bytes (base-scales grid);
  * ``rewrite-q8_0`` rewrite_with_edits at q8_0 (and q6_k on the small fixture): the
                     ladder's re-encode, refit scales;

and the script records, per tensor and aggregated: cos(realized, intended), max and mean
relative delta error, total error energy, block-sum error, max deviation in grid steps.

``--keep-block-scale`` is measured in the same run (keep_checks): each tensor re-encoded
on its ORIGINAL scale/min bytes with nearest rounding, against the default refit and against
error diffusion, plus:

  keep_scale_bytes_identical  every block of every shipped tensor is either byte-identical to
                         the source block in its scale/min bytes (kept) or equal to the
                         default path's refit scale bytes (refit), and the kept count equals
                         the report's base_scale_blocks
  keep_revert_byte_exact / keep_plain_stat_is_the_default / keep_equals_control /
  keep_shipped_is_keep   the same four proofs as for diffusion, for the keep mode

Invariants that fail the script (exit 1) when they do not hold:

  layouts_exact          every supported codec's layout reproduces the codec's own decode
                         and pack(unpack(x)) == x
  plain_stat_is_the_default   the 'plain' column inside a diffused report equals the
                         delivered cos of an actual default-path write, to 2e-5 (the writer
                         accumulates in float32, the measurement in float64)
  revert_byte_exact      after each in-place patch (plain and diffused) the revert restores
                         the original file's sha256
  same_size_same_offsets the diffused in-place file has the plain file's size and tensor
                         offsets; a rewrite differs only by its header (the fingerprint key
                         that records the policy), with identical tensor sizes/qtypes/offsets
                         relative to the data section; untouched tensors are byte-identical
  shipped_is_diffused    compare_edit(rounding=...) says the diffused file's bytes ARE the
                         diffused encode and the plain file's bytes ARE nearest rounding
  guard_refuses          a stated maximum below the real deviation raises ROUND_DEVIATION
                         and leaves the artifact byte-identical, no sidecar
  default_unchanged      rounding=None == an inactive policy byte for byte, and (with
                         --reference-tree) equals the reference tree's own bytes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIXTURE = (REPO / 'verification' / 'space' / 'fixtures' / 'loop' / 'repos'
           / 'jdewitt__loop-fixture' / 'model-Q4_K_M.gguf')
SEED = 1
DEFAULT_SCALES = (0.1, 0.25, 1.0, 4.0, 16.0)
SUPPORTED = ['Q8_0', 'Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q4_K', 'Q5_K', 'Q6_K']


class Checks:
    def __init__(self, human=False):
        self.human = human
        self.results = []

    def add(self, name, passed, payload):
        self.results.append({'check': name, 'pass': bool(passed), 'measured': payload})
        if self.human:
            print(f"{'PASS' if passed else 'FAIL'}  {name}  {json.dumps(payload, sort_keys=True)[:300]}",
                  flush=True)

    def ok(self):
        return bool(self.results) and all(row['pass'] for row in self.results)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def axis_of(width):
    axis = np.random.default_rng(SEED).normal(size=width).astype(np.float32)
    return axis / np.linalg.norm(axis)


def footprint(path, layers):
    """(names, hidden) of the writeback tensors the delta is applied to."""
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    shapes = {tensor.name: tuple(int(x) for x in tensor.shape)[::-1] for tensor in reader.tensors}
    hidden = None
    names = []
    for layer in layers:
        for kind in ('attn_output', 'ffn_down'):
            name = f'blk.{layer}.{kind}.weight'
            if name in shapes:
                hidden = hidden or shapes[name][0]
                if shapes[name][0] == hidden:
                    names.append(name)
    return names, hidden


def data_offsets(path):
    from jdewitt.ggufwrite import parse_container

    header = parse_container(str(path))
    return {tensor['name']: (tensor['offset'], tensor['qtype']) for tensor in header['tensors']}


def untouched_identical(a, b, edited):
    from gguf import GGUFReader

    ra, rb = GGUFReader(str(a)), GGUFReader(str(b))
    other = {tensor.name: tensor for tensor in rb.tensors}
    for tensor in ra.tensors:
        if tensor.name in edited:
            continue
        twin = other.get(tensor.name)
        if twin is None or int(twin.n_bytes) != int(tensor.n_bytes) or not np.array_equal(
                np.asarray(tensor.data).view(np.uint8), np.asarray(twin.data).view(np.uint8)):
            return False
    return True


def aggregate(rows):
    """One summary line over per-tensor statistic dicts (each from rounding.Measure.result)."""
    def col(key, fn):
        values = [row[key] for row in rows if row.get(key) is not None]
        return fn(values) if values else None

    return {'tensors': len(rows),
            'cos_min': col('cos', min), 'cos_mean': col('cos', lambda v: round(sum(v) / len(v), 6)),
            'max_rel_delta_error': col('max_rel_delta_error', max),
            'mean_rel_delta_error': col('mean_rel_delta_error', lambda v: round(sum(v) / len(v), 6)),
            'max_abs_error': col('max_abs_error', max),
            'error_energy_sum': col('error_energy', lambda v: float(f'{sum(v):.6g}')),
            'block_sum_rel_error_mean': col('block_sum_rel_error',
                                            lambda v: round(sum(v) / len(v), 6)),
            'norm_ratio_mean': col('norm_ratio', lambda v: round(sum(v) / len(v), 6))}


# --------------------------------------------------------------------------- sections

def layout_checks(box):
    from jdewitt import rounding
    from jdewitt.quants import CODECS

    worst, identity = {}, {}
    for codec in SUPPORTED:
        block_bytes, els, encode, decode = CODECS[codec]
        x = np.random.default_rng(9).normal(0, 1, els * 64).astype(np.float32)
        raw = np.asarray(encode(x), dtype=np.uint8)
        blocks = raw.reshape(-1, block_bytes)
        lay = rounding.layout(codec)
        q = lay.unpack(blocks)
        a, b = lay.grid(blocks)
        worst[codec] = float(np.abs(a * q + b - decode(raw, x.size).reshape(-1, els)).max())
        identity[codec] = bool(np.array_equal(lay.pack(blocks, q), blocks))
    box.add('layouts_exact', all(v == 0.0 for v in worst.values()) and all(identity.values()),
            {'max_abs_decode_error': worst, 'pack_unpack_identity': identity})


def run_reference_inplace(reference, artifact, names, axis, scale, work):
    """The reference tree's own default in-place bytes, for the default_unchanged proof."""
    np.save(work / 'axis.npy', axis)
    script = (
        'import sys, json, shutil, numpy as np\n'
        'from jdewitt import ggufio\n'
        'src, dst, scale, axis, names = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], '
        'json.loads(sys.argv[5])\n'
        'shutil.copyfile(src, dst)\n'
        'axis = np.load(axis)\n'
        'ggufio.project_tensors_inplace(dst, {n: (axis, "output") for n in names}, scale=scale, '
        'revert_path=dst + ".rv")\n')
    dst = work / 'reference-inplace.gguf'
    env = dict(os.environ, PYTHONPATH=str(reference))
    done = subprocess.run([sys.executable, '-c', script, str(artifact), str(dst), repr(scale),
                           str(work / 'axis.npy'), json.dumps(names)],
                          capture_output=True, text=True, env=env, cwd=str(work))
    if done.returncode != 0:
        return None, done.stderr[-400:]
    return sha256(dst), None


def artifact_checks(box, label, artifact, layers, scales, workdir, reference=None, ladder=('q8_0',)):
    from jdewitt import ggufio, rounding
    from jdewitt.errors import EditRefused
    from jdewitt.rewrite import rewrite_with_edits

    names, hidden = footprint(artifact, layers)
    if not names:
        box.add(f'{label}:footprint', False, {'reason': 'no attn_output/ffn_down tensors found'})
        return None
    axis = axis_of(hidden)
    edits = {name: (axis, 'output') for name in names}
    policy = rounding.RoundingPolicy(rounding.DIFFUSE)
    original = sha256(artifact)
    work = workdir / label
    work.mkdir()
    table, flags = [], {'revert': [], 'plain_stat': [], 'size_offsets': [], 'shipped': [],
                        'untouched': []}
    dtypes = {}
    for scale in scales:
        out = {}
        for mode, pol in (('nearest', None), ('error-diffuse', policy)):
            target = work / f'inplace-{mode}.gguf'
            shutil.copyfile(artifact, target)
            report = ggufio.project_tensors_inplace(str(target), edits, scale=scale,
                                                    revert_path=str(target) + '.rv', rounding=pol)
            out[mode] = {'sha': sha256(target), 'report': report, 'path': target}
        rows_d = [row for row in out['error-diffuse']['report']['tensors']]
        rows_p = [row for row in out['nearest']['report']['tensors']]
        dtypes = {row['tensor']: row['dtype'] for row in rows_d}
        for rp, rd in zip(rows_p, rows_d):
            flags['plain_stat'].append(abs((rd['rounding']['plain']['cos'] or 0.0)
                                           - (rp['delivered_cos'] or 0.0)))
        flags['size_offsets'].append(
            out['nearest']['path'].stat().st_size == out['error-diffuse']['path'].stat().st_size
            and data_offsets(out['nearest']['path']) == data_offsets(out['error-diffuse']['path']))
        flags['untouched'].append(untouched_identical(artifact, out['error-diffuse']['path'], set(names)))
        for mode in ('nearest', 'error-diffuse'):
            reverted = ggufio.revert_inplace(str(out[mode]['path']), str(out[mode]['path']) + '.rv')
            flags['revert'].append(bool(reverted['byte_exact']) and sha256(out[mode]['path']) == original)
        applied = [row['rounding'] for row in rows_d if row['rounding']['applied']]
        table.append({
            'writer': 'inplace', 'scale': scale,
            'delta_rms_steps_mean': round(float(np.mean([r['delta_rms_steps'] for r in applied
                                                         if r['delta_rms_steps'] is not None])), 4)
            if applied else None,
            'base_scale_blocks': sum(r['grid']['base_scale_blocks'] for r in applied),
            'refit_blocks': sum(r['grid']['refit_blocks'] for r in applied),
            'nearest': aggregate([r['plain'] for r in applied]),
            'error_diffuse': aggregate([r['error_diffuse'] for r in applied]),
            'nearest_on_original_scales': aggregate([r['nearest_on_base_scales'] for r in applied
                                                      if 'nearest_on_base_scales' in r]),
            'max_dev_steps': max((r['guard']['max_dev_steps'] for r in applied), default=None),
            'nearest_max_dev_steps': max((r['guard']['plain_max_dev_steps'] for r in applied),
                                         default=None),
            'applied': f'{len(applied)}/{len(rows_d)}'})
        for edit_type in ladder:
            shipped = {}
            for mode, pol in (('nearest', None), ('error-diffuse', policy)):
                target = work / f'rewrite-{edit_type}-{mode}.gguf'
                target.unlink(missing_ok=True)
                rewrite_with_edits(str(artifact), str(target), edits, scale=scale, edit_type=edit_type,
                                   rounding=pol)
                shipped[mode] = target
            compared = {mode: ggufio.compare_edit(str(artifact), str(path), edits, scale=scale,
                                                  rounding=policy)['tensors']
                        for mode, path in shipped.items()}
            for mode, expect in (('nearest', 'nearest'), ('error-diffuse', 'error-diffuse')):
                flags['shipped'].append(all(row['rounding']['shipped_matches'] == expect
                                            for row in compared[mode]))
            both = [row['rounding'] for row in compared['error-diffuse'] if row['rounding'].get('applied')]
            # A rewrite writes a new container whose fingerprint KV records the policy, so the
            # HEADER may grow by the alignment of that key; the tensor data (sizes, qtypes and
            # offsets relative to the data section) must be identical, and so must the total
            # difference in file size == the difference in data_base.
            from jdewitt.ggufwrite import parse_container
            head_n, head_d = (parse_container(str(shipped[m]))['data_base'] for m in ('nearest', 'error-diffuse'))
            flags['size_offsets'].append(
                data_offsets(shipped['nearest']) == data_offsets(shipped['error-diffuse'])
                and shipped['error-diffuse'].stat().st_size - shipped['nearest'].stat().st_size == head_d - head_n)
            table.append({
                'writer': f'rewrite-{edit_type}', 'scale': scale,
                'delta_rms_steps_mean': round(float(np.mean([r['delta_rms_steps'] for r in both
                                                             if r['delta_rms_steps'] is not None])), 4)
                if both else None,
                'base_scale_blocks': sum(r['grid']['base_scale_blocks'] for r in both),
                'refit_blocks': sum(r['grid']['refit_blocks'] for r in both),
                'nearest': aggregate([r['plain'] for r in both]),
                'error_diffuse': aggregate([r['error_diffuse'] for r in both]),
                'shipped_nearest_file': aggregate([row['rounding']['shipped'] for row in compared['nearest']]),
                'shipped_diffused_file': aggregate([row['rounding']['shipped']
                                                    for row in compared['error-diffuse']]),
                'max_dev_steps': max((r['guard']['max_dev_steps'] for r in both), default=None),
                'nearest_max_dev_steps': max((r['guard']['plain_max_dev_steps'] for r in both),
                                             default=None),
                'applied': f'{len(both)}/{len(compared["error-diffuse"])}'})
            for path in shipped.values():
                path.unlink(missing_ok=True)
        for item in out.values():
            item['path'].unlink(missing_ok=True)
    # The writer's own delivered_cos accumulates its dot products in float32; the measurement
    # accumulates in float64, so the two agree to ~1e-5 on a 1M-element tensor, not to the ulp.
    box.add(f'{label}:plain_stat_is_the_default',
            bool(flags['plain_stat']) and max(flags['plain_stat']) <= 2e-5,
            {'tensor_scale_pairs': len(flags['plain_stat']),
             'max_abs_cos_difference': float(f"{max(flags['plain_stat'], default=0.0):.3g}"),
             'tolerance': 2e-5})
    box.add(f'{label}:revert_byte_exact', all(flags['revert']) and bool(flags['revert']),
            {'reverts': len(flags['revert']), 'original_sha256': original[:16]})
    box.add(f'{label}:same_size_same_offsets', all(flags['size_offsets']) and all(flags['untouched']),
            {'file_pairs': len(flags['size_offsets']), 'untouched_tensors_byte_identical':
             all(flags['untouched'])})
    box.add(f'{label}:shipped_is_diffused', all(flags['shipped']) and bool(flags['shipped']),
            {'comparisons': len(flags['shipped'])})
    # the guard: a limit just under what diffusion really does must refuse and change nothing
    victim = work / 'guard.gguf'
    shutil.copyfile(artifact, victim)
    before = sha256(victim)
    refused = None
    try:
        ggufio.project_tensors_inplace(str(victim), edits, scale=max(scales), revert_path=str(victim) + '.rv',
                                       rounding=rounding.RoundingPolicy(rounding.DIFFUSE, 0.55))
    except EditRefused as error:
        refused = error.code
    box.add(f'{label}:guard_refuses', refused == 'ROUND_DEVIATION' and sha256(victim) == before
            and not Path(str(victim) + '.rv').exists(),
            {'code': refused, 'artifact_unchanged': sha256(victim) == before, 'max_dev_steps': 0.55})
    victim.unlink(missing_ok=True)
    # the default: no policy == an inactive policy, and (optionally) == the reference tree
    shas = {}
    for key, pol in (('none', None), ('inactive', rounding.RoundingPolicy())):
        target = work / f'default-{key}.gguf'
        shutil.copyfile(artifact, target)
        ggufio.project_tensors_inplace(str(target), edits, scale=scales[0], revert_path=str(target) + '.rv',
                                       rounding=pol)
        shas[key] = sha256(target)
        target.unlink(missing_ok=True)
    payload = {'none_vs_inactive_equal': shas['none'] == shas['inactive'], 'sha256': shas['none'][:16]}
    ok = payload['none_vs_inactive_equal']
    if reference is not None:
        ref_sha, error = run_reference_inplace(reference, artifact, names, axis, scales[0], work)
        payload['reference_tree'] = str(reference)
        payload['reference_equal'] = ref_sha == shas['none']
        payload['reference_error'] = error
        ok = ok and ref_sha == shas['none']
    box.add(f'{label}:default_unchanged', ok, payload)
    shutil.rmtree(work, ignore_errors=True)
    return {'label': label, 'artifact': str(artifact), 'names': names, 'dtypes': dtypes,
            'hidden': hidden, 'rows': table}



def tensor_blocks(path, name):
    """(blocks[nb, block_bytes], dtype name) of one tensor's stored bytes."""
    from gguf import GGUFReader
    from jdewitt.quants import CODECS

    for tensor in GGUFReader(str(path)).tensors:
        if tensor.name == name:
            dtype = tensor.tensor_type.name
            raw = np.frombuffer(np.asarray(tensor.data).tobytes(), dtype=np.uint8)
            return raw.reshape(-1, CODECS[dtype][0]), dtype
    raise KeyError(name)


def keep_checks(box, label, artifact, layers, scales, workdir, result):
    """--keep-block-scale against the default refit and against error diffusion."""
    from jdewitt import ggufio, rounding
    from jdewitt.rewrite import rewrite_with_edits

    names, hidden = footprint(artifact, layers)
    axis = axis_of(hidden)
    edits = {name: (axis, 'output') for name in names}
    keep = rounding.RoundingPolicy(rounding.KEEP_SCALE)
    original = sha256(artifact)
    work = workdir / f'{label}-keep'
    work.mkdir()
    flags = {'revert': [], 'plain_stat': [], 'scale_bytes': [], 'shipped': [], 'control': []}
    detail = {'kept_blocks': 0, 'refit_blocks': 0, 'blocks_neither': 0}
    rows = []
    by_scale = {row['scale']: row for row in result['rows'] if row['writer'] == 'inplace'}
    for scale in scales:
        out = {}
        for mode, pol in (('nearest', None), ('keep', keep)):
            target = work / f'inplace-{mode}.gguf'
            shutil.copyfile(artifact, target)
            report = ggufio.project_tensors_inplace(str(target), edits, scale=scale,
                                                    revert_path=str(target) + '.rv', rounding=pol)
            out[mode] = {'path': target, 'report': report}
        for rp, rk in zip(out['nearest']['report']['tensors'], out['keep']['report']['tensors']):
            flags['plain_stat'].append(abs((rk['rounding']['plain']['cos'] or 0.0)
                                           - (rp['delivered_cos'] or 0.0)))
            lay = rounding.layout(rk['dtype'].upper())
            src, _ = tensor_blocks(artifact, rk['tensor'])
            new, _ = tensor_blocks(out['keep']['path'], rk['tensor'])
            plain, _ = tensor_blocks(out['nearest']['path'], rk['tensor'])
            kept = (lay.scale_bytes(src) == lay.scale_bytes(new)).all(axis=1)
            refit = (lay.scale_bytes(plain) == lay.scale_bytes(new)).all(axis=1)
            flags['scale_bytes'].append(bool((kept | refit).all())
                                        and int(kept.sum()) >= rk['rounding']['grid']['base_scale_blocks'])
            detail['kept_blocks'] += int(kept.sum())
            detail['refit_blocks'] += int((~kept).sum())
            detail['blocks_neither'] += int((~(kept | refit)).sum())
        for mode in ('nearest', 'keep'):
            reverted = ggufio.revert_inplace(str(out[mode]['path']), str(out[mode]['path']) + '.rv')
            flags['revert'].append(bool(reverted['byte_exact']) and sha256(out[mode]['path']) == original)
        applied = [r['rounding'] for r in out['keep']['report']['tensors'] if r['rounding']['applied']]
        keep_agg = aggregate([r['keep_block_scale'] for r in applied])
        base_row = by_scale[scale]
        # the diffusion run's `nearest_on_original_scales` is the same grid; refit blocks differ only in
        # that the control rounds on the refit grid while keep ships the codec's own bytes
        control = base_row['nearest_on_original_scales']
        flags['control'].append(abs(keep_agg['error_energy_sum'] - control['error_energy_sum'])
                                <= 1e-2 * max(control['error_energy_sum'], 1e-12))
        rows.append({'writer': 'inplace', 'scale': scale, 'delta_rms_steps_mean': base_row['delta_rms_steps_mean'],
                     'base_scale_blocks': sum(r['grid']['base_scale_blocks'] for r in applied),
                     'refit_blocks': sum(r['grid']['refit_blocks'] for r in applied),
                     'nearest': aggregate([r['plain'] for r in applied]),
                     'keep_block_scale': keep_agg, 'error_diffuse': base_row['error_diffuse'],
                     'control_energy_difference_rel': round(abs(keep_agg['error_energy_sum']
                                                                 - control['error_energy_sum'])
                                                            / max(control['error_energy_sum'], 1e-12), 6)})
        for item in out.values():
            item['path'].unlink(missing_ok=True)
        # the copy path at each tensor's own type: shipped bytes are the keep encode
        shipped = {}
        for mode, pol in (('nearest', None), ('keep', keep)):
            target = work / f'rewrite-preserve-{mode}.gguf'
            target.unlink(missing_ok=True)
            rewrite_with_edits(str(artifact), str(target), edits, scale=scale, edit_type='preserve',
                               rounding=pol)
            shipped[mode] = target
        compared = ggufio.compare_edit(str(artifact), str(shipped['keep']), edits, scale=scale,
                                       rounding=keep)['tensors']
        plain_cmp = ggufio.compare_edit(str(artifact), str(shipped['nearest']), edits, scale=scale,
                                        rounding=keep)['tensors']
        flags['shipped'].append(all(r['rounding']['shipped_matches'] == 'keep-block-scale' for r in compared)
                                and all(r['rounding']['shipped_matches'] == 'nearest' for r in plain_cmp))
        rows.append({'writer': 'rewrite-preserve', 'scale': scale,
                     'delta_rms_steps_mean': base_row['delta_rms_steps_mean'],
                     'nearest': aggregate([r['rounding']['shipped'] for r in plain_cmp]),
                     'keep_block_scale': aggregate([r['rounding']['shipped'] for r in compared]),
                     'base_scale_blocks': sum(r['rounding']['grid']['base_scale_blocks'] for r in compared),
                     'refit_blocks': sum(r['rounding']['grid']['refit_blocks'] for r in compared)})
        for path in shipped.values():
            path.unlink(missing_ok=True)
    box.add(f'{label}:keep_scale_bytes_identical', bool(flags['scale_bytes']) and all(flags['scale_bytes'])
            and detail['blocks_neither'] == 0, {'tensor_scale_pairs': len(flags['scale_bytes']), **detail})
    box.add(f'{label}:keep_revert_byte_exact', bool(flags['revert']) and all(flags['revert']),
            {'reverts': len(flags['revert'])})
    box.add(f'{label}:keep_plain_stat_is_the_default',
            bool(flags['plain_stat']) and max(flags['plain_stat']) <= 2e-5,
            {'max_abs_cos_difference': float(f"{max(flags['plain_stat'], default=0.0):.3g}")})
    box.add(f'{label}:keep_equals_control', bool(flags['control']) and all(flags['control']),
            {'max_relative_energy_difference': max(r['control_energy_difference_rel'] for r in rows
                                                   if 'control_energy_difference_rel' in r)})
    box.add(f'{label}:keep_shipped_is_keep', bool(flags['shipped']) and all(flags['shipped']),
            {'comparisons': 2 * len(flags['shipped'])})
    shutil.rmtree(work, ignore_errors=True)
    return {'label': label, 'names': names, 'rows': rows}


def print_keep_table(result):
    print(f"\n== keep-block-scale vs refit vs diffusion: {result['label']}  ({len(result['names'])} tensors)")
    print('  writer | scale | delta/step | kept/refit blocks | cos mean n/k/d | cos min n/k/d | '
          'error energy n/k/d | max abs err n/k/d | max rel err n/k/d')
    for row in result['rows']:
        n, k, d = row['nearest'], row['keep_block_scale'], row.get('error_diffuse')

        def tri(key):
            return f"{n[key]} / {k[key]} / {d[key] if d else '-'}"
        print(f"  {row['writer']:<16} | {row['scale']:<5} | {row['delta_rms_steps_mean']} | "
              f"{row['base_scale_blocks']}/{row['refit_blocks']} | {tri('cos_mean')} | {tri('cos_min')} | "
              f"{tri('error_energy_sum')} | {tri('max_abs_error')} | {tri('max_rel_delta_error')}")


def print_table(result):
    print(f"\n== {result['label']}  ({len(result['names'])} tensors, hidden {result['hidden']}, "
          f"types {sorted(set(result['dtypes'].values()))})")
    head = ('writer', 'scale', 'delta/step', 'cos min  nearest -> diffuse', 'cos mean  nearest -> diffuse',
            'max rel err  nearest -> diffuse', 'energy ratio', 'blocksum err  n -> d', 'max dev steps  n -> d')
    print('  ' + ' | '.join(head))
    for row in result['rows']:
        n, d = row['nearest'], row['error_diffuse']
        ratio = (d['error_energy_sum'] / n['error_energy_sum']) if n['error_energy_sum'] else None
        print(f"  {row['writer']:<14} | {row['scale']:<5} | {row['delta_rms_steps_mean']} | "
              f"{n['cos_min']} -> {d['cos_min']} | {n['cos_mean']} -> {d['cos_mean']} | "
              f"{n['max_rel_delta_error']} -> {d['max_rel_delta_error']} | "
              f"{None if ratio is None else round(ratio, 2)} | "
              f"{n['block_sum_rel_error_mean']} -> {d['block_sum_rel_error_mean']} | "
              f"{row['nearest_max_dev_steps']} -> {row['max_dev_steps']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--real', type=Path, action='append', default=[],
                        help='a real quantized GGUF (e.g. SmolLM2-135M-Instruct-Q4_K_M.gguf); repeatable')
    parser.add_argument('--real-layers', default=None,
                        help='comma list of layers to edit in each --real artifact (default first,middle,last)')
    parser.add_argument('--scales', default=','.join(str(s) for s in DEFAULT_SCALES))
    parser.add_argument('--reference-tree', type=Path, default=None,
                        help='an unmodified checkout: its own default in-place bytes are compared byte for byte')
    parser.add_argument('--human', action='store_true')
    parser.add_argument('--json-out', type=Path, default=None)
    args = parser.parse_args(argv)
    scales = tuple(float(s) for s in args.scales.split(',') if s.strip())

    box = Checks(human=args.human)
    results, keep_results = [], []
    workdir = Path(tempfile.mkdtemp(prefix='jdewitt-rounding-', dir=os.environ.get('TMPDIR')))
    try:
        layout_checks(box)
        if FIXTURE.is_file():
            results.append(artifact_checks(box, 'loop-fixture-Q4_K_M', FIXTURE, [0, 1], scales, workdir,
                                           reference=args.reference_tree, ladder=('q6_k', 'q8_0')))
            if results[-1]:
                keep_results.append(keep_checks(box, 'loop-fixture-Q4_K_M', FIXTURE, [0, 1], scales,
                                                workdir, results[-1]))
        else:
            box.add('loop-fixture:present', False, {'path': str(FIXTURE)})
        for path in args.real:
            from gguf import GGUFReader

            blocks = max((int(t.name.split('.')[1]) for t in GGUFReader(str(path)).tensors
                          if t.name.startswith('blk.') and t.name.split('.')[1].isdigit()), default=0)
            layers = ([int(x) for x in args.real_layers.split(',')] if args.real_layers
                      else sorted({0, blocks // 2, blocks}))
            results.append(artifact_checks(box, path.stem, path, layers, scales, workdir,
                                           reference=args.reference_tree, ladder=('q8_0',)))
            if results[-1]:
                keep_results.append(keep_checks(box, path.stem, path, layers, scales, workdir,
                                                results[-1]))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    for result in results:
        if result:
            print_table(result)
    for result in keep_results:
        print_keep_table(result)
    payload = {'schema': 'jdewitt-rounding-check-v1', 'scales': list(scales), 'seed': SEED,
               'axis': 'seeded unit axis, projected out at each scale (the same fixed delta per tensor)',
               'results': results, 'keep_block_scale': keep_results, 'checks': box.results,
               'passed': sum(1 for row in box.results if row['pass']),
               'failed': sum(1 for row in box.results if not row['pass']), 'ok': box.ok(),
               'note': 'no model, no GPU, no network'}
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(f"\n{payload['passed']} passed, {payload['failed']} failed")
    if not args.human:
        print(json.dumps({'ok': payload['ok'], 'checks': [{'check': r['check'], 'pass': r['pass']}
                                                          for r in box.results]}, indent=2))
    return 0 if payload['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
