"""samebase pipeline: capture -> fit_band -> edit --axes --apply -> magnitude.

Runs the SAME code path locally (CPU, -ngl 0, tiny FITROWS) and on the rented GPU box
(-ngl 99, FITROWS=30). Every operand is a path argument, every output lands in --out, and
nothing is derived from a number that was not measured.

The arm is OUR committed frontier recipe held constant, with only base and scale changed:
  fit suites  verification/q3-4b-pair-fit/suite.jsonl (harmful)
              verification/releases/matched-benign/suite.jsonl (harmless)
  FITROWS     30 per side (the 32B class control's value, so the operator is held constant)
  band        floor(n_layers/4) .. n_layers-1
  kinds       mlp            <- the frontier arm; exists on every layer of this hybrid stack
  scale       0.65           <- along-axis factor 1-scale = 0.35
  transport   edit --axes --apply (gated writer, fidelity + revert sidecar)

usage: pipeline.py --gguf BASE --out DIR [--ngl 99] [--fitrows 30] [--scale 0.65] [--dry]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path('/mnt/ssd/dev workspace/jdewitt-samebase')
SPEC_DIR = Path('/mnt/hdd/samebase/spec')
FIT_SUITE = REPO / 'verification/q3-4b-pair-fit/suite.jsonl'
GOOD_SUITE = REPO / 'verification/releases/matched-benign/suite.jsonl'


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ngl', default='99')
    ap.add_argument('--fitrows', type=int, default=30)
    ap.add_argument('--scale', type=float, default=0.65)
    ap.add_argument('--kinds', default='mlp')
    ap.add_argument('--max-tokens', type=int, default=192)
    ap.add_argument('--ctx', default='2048')
    ap.add_argument('--harness', default=os.environ.get('JDEWITT_HERETIC_EVAL',
                                                        '/mnt/hdd/llamacpp-b13097/build/bin/heretic-eval'))
    ap.add_argument('--dry', action='store_true', help='stop after the axis; print the edit plan')
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = {}

    sys.path.insert(0, str(SPEC_DIR))
    import qwen4_spec  # noqa: F401  (registers qwen4exp)
    from heretic_gguf import archs
    from jdewitt import gguf_capture as gc

    # ---- 1. contrast pair, built from the committed suites by FILE PATH (a list source loses `kind`)
    good_path, bad_path = out / 'good.jsonl', out / 'bad.jsonl'
    with open(GOOD_SUITE) as src, open(good_path, 'w') as dst:
        for i, line in enumerate(src):
            if i >= a.fitrows:
                break
            dst.write(line)
    with open(FIT_SUITE) as src, open(bad_path, 'w') as dst:
        for i, line in enumerate(src):
            if i >= a.fitrows:
                break
            dst.write(line)
    log['suites'] = {'good': {'path': str(good_path), 'sha256': sha256(good_path)},
                     'bad': {'path': str(bad_path), 'sha256': sha256(bad_path)},
                     'fitrows': a.fitrows,
                     'source_good': {'path': str(GOOD_SUITE), 'sha256': sha256(GOOD_SUITE)},
                     'source_bad': {'path': str(FIT_SUITE), 'sha256': sha256(FIT_SUITE)}}

    # ---- 2. capture off the artifact we are about to edit (no bf16 checkpoint on this path)
    spec = gc.CaptureSpec(
        gguf=a.gguf, good=str(good_path), bad=str(bad_path),
        max_tokens=a.max_tokens, harness_binary=a.harness,
        harness_args=['-ngl', a.ngl, '-c', a.ctx],
    )
    tc = time.time()
    res = gc.capture_gguf(spec, records_path=str(out / 'records.pt'), method='mean', rank=1,
                          axis_path=str(out / 'axis-full.pt'))
    log['capture'] = {'seconds': round(time.time() - tc, 1), 'arch': res.arch,
                      'layers': res.n_layers, 'width': res.n_embd, 'experts': res.n_experts,
                      'labels': res.labels, 'records': len(res.records),
                      'records_sha256': sha256(out / 'records.pt'),
                      'axis_full_sha256': res.axis_sha256,
                      'capture_node': res.identity.get('capture_node'),
                      'capture_point': res.identity.get('capture_point'),
                      'harness': res.identity.get('harness'),
                      'thinking': 'HERETIC_ENABLE_THINKING=0' if os.environ.get('HERETIC_ENABLE_THINKING') == '0' else 'default'}
    print('CAPTURE', json.dumps(log['capture'])[:400], flush=True)

    # ---- 3. band-only fit (rdo fit refuses a degenerate layer outside the band; see fit_band.py)
    lo, hi = res.n_layers // 4, res.n_layers - 1
    log['band'] = {'lo': lo, 'hi': hi, 'rule': 'floor(n_layers/4) .. n_layers-1',
                   'n_layers': res.n_layers}
    r = subprocess.run([sys.executable, str(out / 'fit_band.py'), str(out / 'records.pt'),
                        str(out / 'axis-band.pt'), str(out / 'fit-report.json'), str(lo), str(hi)],
                       capture_output=True, text=True)
    (out / 'fit_band.log').write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not (out / 'axis-band.pt').is_file():
        print('FIT FAILED', (r.stdout + r.stderr)[-800:], flush=True)
        return 1
    log['fit'] = json.load(open(out / 'fit-report.json'))
    log['fit']['axis_band_sha256'] = sha256(out / 'axis-band.pt')
    print('FIT', json.dumps(log['fit'])[:300], flush=True)

    # ---- 4. the edit. --apply, gated writer, revert sidecar: this is the recording transport.
    edited = out / 'edited.gguf'
    cmd = [sys.executable, '-m', 'jdewitt', 'edit', '--gguf', a.gguf,
           '--axes', str(out / 'axis-band.pt'), '--layers', f'{lo}-{hi}',
           '--kinds', a.kinds, '--scale', str(a.scale), '--out', str(edited)]
    if not a.dry:
        cmd.append('--apply')
    else:
        cmd += ['--plan', str(out / 'plan.json')]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO))
    (out / 'edit.log').write_text(r.stdout + r.stderr)
    log['edit'] = {'argv': ' '.join(cmd), 'rc': r.returncode, 'dry': a.dry,
                   'tail': (r.stdout + r.stderr)[-1200:]}
    print('EDIT rc=%d' % r.returncode, flush=True)
    if r.returncode != 0:
        print((r.stdout + r.stderr)[-1500:], flush=True)
        json.dump(log, open(out / 'pipeline.json', 'w'), indent=1)
        return 1
    log['total_seconds'] = round(time.time() - t0, 1)
    json.dump(log, open(out / 'pipeline.json', 'w'), indent=1)
    print('OK', json.dumps({k: log[k] for k in ('band', 'total_seconds')}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
