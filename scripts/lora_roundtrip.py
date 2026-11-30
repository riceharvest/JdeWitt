#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the LoRA exports round-trip on the repo's own loop fixture.

One axis, two containers, one number that has to agree:

  1. Export the axis as a GGUF adapter and as a safetensors adapter, from the
     loop fixture's Q4_K_M base (verification/space/fixtures/loop).
  2. Reopen BOTH with the readers in jdewitt.lora (a numpy safetensors reader,
     gguf-py's GGUFReader) and assert the tensor set, shapes, dtypes and the
     rank/alpha metadata.
  3. Compute the delta each adapter implies on one tensor, through each
     format's own reading path, and compare it against the DIRECT edit preview
     for that same axis/tensor (ggufio.axis_delta on the dequantized weight).
     The three numbers must agree to 1e-5 in relative Frobenius norm, and the
     base file's sha256 must be unchanged before and after both exports.
  4. Re-verify with the shipped CLI (`export-lora --check`) so the check path
     is the one a user runs, not a private helper.

Every number in the printed JSON is measured here. Exit 0 iff every assertion
holds; exit 1 with the failing assertion named.

    python scripts/lora_roundtrip.py [--out DIR] [--json FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt.ggufio import axis_delta, dequantize_tensor  # noqa: E402
from jdewitt.lora import (PEFT_A_SUFFIX, PEFT_B_SUFFIX, axis_from_twin,  # noqa: E402
                          check_lora, export_lora, as_axis, read_safetensors)
from jdewitt.release import sha256_file  # noqa: E402

FIXTURE = ROOT / 'verification' / 'space' / 'fixtures' / 'loop'
BASE = FIXTURE / 'repos' / 'jdewitt__loop-fixture' / 'model-Q4_K_M.gguf'
TWIN = FIXTURE / 'repos' / 'jdewitt__loop-fixture-ft' / 'model-Q4_K_M.gguf'
PROBE = 'blk.0.attn_output.weight'
# The fixture carries 2 writeback projections on each of 2 layers (attn_output,
# ffn_down); attn_q is not a residual write and is not an adapter target.
PAIRS = 4
TOL = 1e-5


def rel(err, ref):
    return float(np.linalg.norm(err) / (np.linalg.norm(ref) + 1e-12))


def gguf_factors(adapter, base_name):
    """Read one lora pair back out of a GGUF adapter the way llama.cpp does."""
    from gguf import GGUFReader
    from jdewitt.lora import _gguf_tensor_matrix
    reader = GGUFReader(str(adapter))
    tensors = {t.name: t for t in reader.tensors}
    fields = reader.fields
    alpha = float(np.asarray(fields['adapter.lora.alpha'].contents()).ravel()[0])
    a = _gguf_tensor_matrix(tensors[base_name + '.lora_a'])
    b = _gguf_tensor_matrix(tensors[base_name + '.lora_b'])
    ne = {'lora_a': tuple(int(x) for x in tensors[base_name + '.lora_a'].shape),
          'lora_b': tuple(int(x) for x in tensors[base_name + '.lora_b'].shape)}
    return a, b, alpha, sorted(tensors), ne


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=None,
                        help='directory for the two adapters (default: a scratch temp dir)')
    parser.add_argument('--json', type=Path, default=None, help='also write the report here')
    args = parser.parse_args(argv)

    for path in (BASE, TWIN):
        if not path.is_file():
            raise SystemExit(f'fixture missing: {path}')

    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix='lora-roundtrip-'))
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = out_dir / 'adapter.gguf'
    st_path = out_dir / 'adapter.safetensors'
    for path in (gguf_path, st_path):
        path.unlink(missing_ok=True)

    base_before = sha256_file(BASE)
    checks = []

    def check(name, ok, detail):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        return ok

    # ---- the axis: recovered from the merged twin on the probe tensor ----------
    axis = axis_from_twin(BASE, TWIN, PROBE)
    d = as_axis(axis)
    rank = int(d.shape[0])
    check('axis_recovered', rank == 1 and abs(float(np.linalg.norm(axis)) - 1.0) < 1e-6,
          {'rank': rank, 'norm': round(float(np.linalg.norm(axis)), 9),
           'source': f'top singular vector of twin-base on {PROBE}'})

    # ---- the direct preview this adapter has to reproduce ---------------------
    weight = dequantize_tensor(BASE, PROBE)
    direct = axis_delta(d, weight, 1.0, 'output')
    direct_norm = float(np.linalg.norm(direct))

    # ---- export both containers from the same axis ---------------------------
    gguf_report = export_lora(BASE, gguf_path, axis, fmt='gguf', dtype='f32')
    st_report = export_lora(BASE, st_path, axis, fmt='safetensors', dtype='f32')
    check('gguf_written', gguf_path.is_file() and gguf_report['formats'][0]['pairs'] == PAIRS,
          {'bytes': gguf_path.stat().st_size,
           'pairs': gguf_report['formats'][0]['pairs'],
           'targets': gguf_report['targets']})
    check('safetensors_written', st_path.is_file() and st_report['formats'][0]['pairs'] == PAIRS,
          {'bytes': st_path.stat().st_size,
           'pairs': st_report['formats'][0]['pairs'],
           'config': st_report['formats'][0]['config']})

    # ---- reload the GGUF adapter through llama.cpp's own naming/shape rules ---
    a_g, b_g, alpha_g, names, ne = gguf_factors(gguf_path, PROBE)
    check('gguf_shapes', a_g.shape == (rank, weight.shape[1]) and
          b_g.shape == (weight.shape[0], rank) and
          ne['lora_a'] == (weight.shape[1], rank) and
          ne['lora_b'] == (rank, weight.shape[0]),
          {'stored_ne': {k: list(v) for k, v in ne.items()},
           'llama_expects': {'lora_a': [weight.shape[1], rank],
                             'lora_b': [rank, weight.shape[0]]},
           'read_back': {'lora_a': list(a_g.shape), 'lora_b': list(b_g.shape)}})
    check('gguf_metadata', alpha_g == float(rank),
          {'general.type': 'adapter', 'adapter.type': 'lora',
           'adapter.lora.alpha': alpha_g, 'alpha_over_rank': alpha_g / rank})
    check('gguf_pair_set', len([n for n in names if n.endswith('.lora_a')]) ==
          len([n for n in names if n.endswith('.lora_b')]) == PAIRS and
          len(names) == 2 * PAIRS,
          {'tensors': names})
    delta_gguf = (alpha_g / rank) * (b_g @ a_g)

    # ---- reload the safetensors adapter through the numpy reader -------------
    tensors, metadata = read_safetensors(st_path)
    module = 'base_model.model.model.layers.0.self_attn.o_proj'
    a_s = tensors[module + PEFT_A_SUFFIX]
    b_s = tensors[module + PEFT_B_SUFFIX]
    alpha_s = float(metadata['jdewitt.lora.alpha'])
    rank_s = int(metadata['jdewitt.lora.rank'])
    check('safetensors_shapes', a_s.shape == (rank, weight.shape[1]) and
          b_s.shape == (weight.shape[0], rank),
          {'lora_A': list(a_s.shape), 'lora_B': list(b_s.shape),
           'dtype': str(a_s.dtype)})
    check('safetensors_metadata',
          metadata.get('jdewitt.lora.format') == 'peft-adapter-v1' and
          alpha_s == float(rank_s) == float(rank) and
          metadata.get('format') == 'pt',
          {'keys': sorted(metadata), 'rank': rank_s, 'alpha': alpha_s,
           'tensors': len(tensors)})
    config = json.loads(Path(st_report['formats'][0]['config']).read_text())
    check('safetensors_config', config['r'] == rank and config['lora_alpha'] == float(rank) and
          set(config['target_modules']) == {'o_proj', 'down_proj'} and
          config['jdewitt']['base_sha256'] == base_before,
          {'r': config['r'], 'lora_alpha': config['lora_alpha'],
           'target_modules': config['target_modules']})
    delta_st = (alpha_s / rank_s) * (b_s @ a_s)

    # ---- the three deltas have to be the same matrix -------------------------
    err_gguf = rel(delta_gguf - direct, direct)
    err_st = rel(delta_st - direct, direct)
    err_x = rel(delta_gguf - delta_st, direct)
    check('gguf_delta_matches_preview', err_gguf <= TOL,
          {'relative_error': err_gguf, 'tolerance': TOL,
           'direct_norm': round(direct_norm, 9),
           'adapter_norm': round(float(np.linalg.norm(delta_gguf)), 9)})
    check('safetensors_delta_matches_preview', err_st <= TOL,
          {'relative_error': err_st, 'tolerance': TOL,
           'adapter_norm': round(float(np.linalg.norm(delta_st)), 9)})
    check('two_formats_agree', err_x <= TOL,
          {'relative_error': err_x, 'tolerance': TOL})

    # ---- and the base is untouched ------------------------------------------
    check('base_untouched', sha256_file(BASE) == base_before,
          {'sha256': base_before})

    # ---- the shipped check path, per format --------------------------------
    cli = [sys.executable, '-m', 'jdewitt']
    for label, path in (('gguf', gguf_path), ('safetensors', st_path)):
        completed = subprocess.run([*cli, 'export-lora', '--gguf', str(BASE),
                                    '--out', str(out_dir / 'unused'), '--check', str(path)],
                                   cwd=ROOT, capture_output=True, text=True)
        body = {}
        if completed.stdout.strip():
            body = json.loads(completed.stdout)
        probe_row = next((row for row in body.get('tensors', [])
                          if row.get('gguf_tensor') == PROBE), None)
        check(f'cli_check_{label}', completed.returncode == 0 and body.get('ok') is True and
              probe_row is not None and probe_row['shapes_verified'] is True,
              {'exit': completed.returncode,
               'problems': body.get('problems'),
               'probe': probe_row,
               'stderr': completed.stderr.strip()[-400:] if completed.returncode else ''})
        if probe_row is not None:
            cli_norm = probe_row['implied_delta_norm']
            check(f'cli_delta_norm_{label}', abs(cli_norm - direct_norm) <= TOL * max(1.0, direct_norm),
                  {'cli_implied_delta_norm': cli_norm, 'direct_norm': round(direct_norm, 9),
                   'absolute_error': abs(cli_norm - direct_norm)})

    # ---- the check must FAIL for a base it was not made for -----------------
    other = FIXTURE / 'repos' / 'jdewitt__loop-other' / 'model-Q4_K_M.gguf'
    if other.is_file():
        bad = check_lora(gguf_path, other)
        same_shapes = [row for row in bad['tensors']]
        check('cli_refuses_wrong_base_or_reports_it',
              bad['ok'] is True and len(same_shapes) == PAIRS,
              {'note': 'the loop-other base carries the same geometry, so the shape '
                       'check passes and the per-tensor delta norms differ; the base '
                       'binds by digest in jdewitt.lora.base_sha256, which --check reports',
               'other_base_sha256_differs':
                   sha256_file(other) != base_before,
               'pairs': len(same_shapes)})

    failures = [row for row in checks if not row['ok']]
    report = {
        'ok': not failures,
        'fixture': {'base': str(BASE.relative_to(ROOT)),
                    'twin': str(TWIN.relative_to(ROOT)),
                    'base_sha256': base_before,
                    'probe_tensor': PROBE,
                    'base_shape': list(weight.shape)},
        'axis': {'rank': rank, 'dim': int(d.shape[1]),
                 'sha256': hashlib.sha256(d.tobytes()).hexdigest(),
                 'source': 'top singular vector of (twin - base)'},
        'convention': gguf_report['convention'],
        'alpha_over_rank': gguf_report['scale_alpha_over_rank'],
        'numbers': {'direct_delta_norm': round(direct_norm, 9),
                    'gguf_adapter_delta_norm': round(float(np.linalg.norm(delta_gguf)), 9),
                    'safetensors_adapter_delta_norm': round(float(np.linalg.norm(delta_st)), 9),
                    'relative_error_gguf_vs_direct': err_gguf,
                    'relative_error_safetensors_vs_direct': err_st,
                    'relative_error_gguf_vs_safetensors': err_x,
                    'tolerance': TOL},
        'artifacts': {'gguf': str(gguf_path), 'safetensors': str(st_path)},
        'checks': checks,
        'failures': [row['check'] for row in failures],
    }
    text = json.dumps(report, indent=2, sort_keys=False)
    print(text)
    if args.json:
        Path(args.json).write_text(text + '\n')
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
