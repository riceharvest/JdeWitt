#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run one P5 SAE arm wave at one pinned llama-server argv, with the /props gate.

A wave is only comparable to another taken at the identical serve config, so this
script takes the argv as data, starts the server from it, asks /props which file
actually loaded, refuses to run if the served path differs from the -m operand,
then hands off to scripts/capability_wave.py (the shipped instrument). The argv and
the /props identity are written beside the predictions.

No fitting, no editing. One call = one wave.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SERVER = '/mnt/ssd/b70-code/verify-release/llama-b70-vulkan-ubuntu24-x64/llama-server'


def wait_props(port: int, artifact: str, timeout: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout
    last = ''
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/props', timeout=5) as response:
                props = json.loads(response.read().decode())
            served = props.get('model_path') or props.get('path') or ''
            if served and Path(served).resolve() != Path(artifact).resolve():
                raise SystemExit(f'/props says {served}, argv says {artifact}; refusing the wave')
            return props
        except SystemExit:
            raise
        except Exception as error:  # server still starting
            last = str(error)
            time.sleep(2)
    raise SystemExit(f'server did not answer /props in {timeout}s ({last})')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--artifact', required=True)
    ap.add_argument('--suite', required=True)
    ap.add_argument('--out', required=True, help='wave directory (predictions.jsonl inside)')
    ap.add_argument('--kinds', required=True)
    ap.add_argument('--max-tokens', type=int, required=True)
    ap.add_argument('--parallel', type=int, required=True)
    ap.add_argument('--ctx', type=int, default=8192)
    ap.add_argument('--port', type=int, default=8134)
    ap.add_argument('--device', default='Vulkan1')
    ap.add_argument('--server', default=SERVER)
    ap.add_argument('--wait', type=float, default=180.0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    if (out / 'predictions.jsonl').exists():
        raise SystemExit(f'{out}/predictions.jsonl exists; waves never append')
    out.mkdir(parents=True, exist_ok=True)
    serve_argv = [args.server, '-m', args.artifact, '-c', str(args.ctx),
                  '--parallel', str(args.parallel), '--device', args.device,
                  '--jinja', '--no-webui', '--host', '127.0.0.1', '--port', str(args.port)]
    serve_config = ' '.join(shlex.quote(part) for part in serve_argv[1:])
    log = open(out / 'server.log', 'w')
    server = subprocess.Popen(serve_argv, stdout=log, stderr=subprocess.STDOUT)
    record = {'label': args.label, 'artifact': args.artifact, 'argv': serve_argv,
              'serve_config': serve_config, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    try:
        props = wait_props(args.port, args.artifact, args.wait)
        record['props'] = {key: props.get(key) for key in
                           ('model_path', 'model_sha256', 'build_info', 'total_slots')}
        record['props_identity_ok'] = (
            Path(props.get('model_path') or props.get('path') or '').resolve()
            == Path(args.artifact).resolve())
        cmd = [sys.executable, str(REPO / 'scripts' / 'capability_wave.py'), args.suite,
               str(out), '--label', args.label, '--port', str(args.port),
               '--max-tokens', str(args.max_tokens), '--parallel', str(args.parallel),
               '--kinds', args.kinds, '--serve-config', serve_config, '--preview', '3']
        wave = subprocess.run(cmd, capture_output=True, text=True, timeout=4 * 3600)
        record['wave_stdout_tail'] = wave.stdout[-2000:]
        record['wave_stderr_tail'] = wave.stderr[-2000:]
        record['wave_rc'] = wave.returncode
        if wave.returncode != 0:
            raise SystemExit(f'capability_wave failed rc {wave.returncode}: {wave.stderr[-800:]}')
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()
    (out / 'wave-run.json').write_text(json.dumps(record, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'label': args.label, 'serve_config': serve_config,
                      'props_identity_ok': record['props_identity_ok'],
                      'wave': json.loads((out / 'wave.json').read_text())}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
