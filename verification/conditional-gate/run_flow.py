#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""One real conditional-edit flow: plan, apply, read back, revert, and say what is unmeasured.

This is not a test. It is the command `docs/CONDITIONAL-GATE.md` quotes, and it writes
the JSON that document's numbers are read from. It runs on the committed fixture by
default and on any GGUF with `--artifact`.

    python verification/conditional-gate/run_flow.py --out flow.json
    python verification/conditional-gate/run_flow.py --artifact /path/base.gguf \
        --layer 15 --neuron 2116 --spec spec.json --llama-cli /path/llama-cli

Every value it prints came from the bytes on disk:
  bytes_in / bytes_out / bytes_restored  sha256 of the three artifacts
  all_other_bytes_verbatim               the writer's own claim, re-read here
  stored_rows                            the edited rows decoded back out of the file
  byte_exact                             restored digest equals pre-patch digest
  llama_load                             exit status of a real llama.cpp load, if given
and anything it could not decide is listed under `unmeasured` with the command that
would decide it, rather than being filled in.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from jdewitt.conditional import (  # noqa: E402
    ConditionalSpec,
    off_side_identity,
    response_report,
)
from jdewitt.conditional_gguf import export_and_verify, plan_conditional_gguf  # noqa: E402

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / 'fixture-2layer-f16.gguf'
SCHEMA = 'jdewitt-conditional-flow-v1'

# What each --check can decide. The three that need a served artifact say so and exit 2
# instead of writing a flow that looks like it ran: a check that cannot be performed is a
# refusal, not a placeholder.
CHECKS = {
    'plan': 'resolve and validate the edit without writing (structural)',
    'apply': 'plan, apply, read the stored rows back, compare every tensor, revert',
    'delivery': 'UNMEASURED: needs captured activations and a served, graded screen',
    'reload-kl': 'UNMEASURED: needs a reloaded artifact and a prompt corpus',
    'offside-kl': 'UNMEASURED: needs a served base/edit pair and a KL pass',
    'all': 'apply, plus the optional llama.cpp load and runtime round trip',
}
NEEDS_SERVED = ('delivery', 'reload-kl', 'offside-kl')
UNMEASURED_EXIT = 2


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def derived_spec(artifact, layer, neuron):
    """A spec with no fitting: detector and actuator read out of the artifact itself.

    The detector is the unit mean of the layer's gate rows, which is a real direction
    in the artifact's own residual space, and the constant dimension is the uniform
    direction. Neither is a claim about refusals; they exist so the flow has concrete
    numbers, and `fit_conditional_spec` is where a real detector comes from.
    """
    from jdewitt.ggufio import dequantize_tensor
    names = {key: f'blk.{int(layer)}.ffn_{key}.weight' for key in ('gate', 'up', 'down')}
    gate = dequantize_tensor(str(artifact), names['gate'])
    hidden = gate.shape[1]
    detector = np.mean(gate, axis=0).astype(np.float32)
    detector /= np.linalg.norm(detector)
    constant = np.ones(hidden, dtype=np.float32) / np.sqrt(hidden)
    return ConditionalSpec(
        layer=int(layer), neuron=int(neuron),
        detector=detector.astype(float).tolist(),
        actuator=detector.astype(float).tolist(),
        theta=float(np.mean(gate @ detector)),
        constant_direction=constant.astype(float).tolist(),
        carrier_scale=1.0, gscale=1.0, residual_multiplier=1.0)


def synthetic_plumbing_check(artifact, layer, neuron, seed=0, separation=10.0, common=6.0):
    """Exercise fit -> spec on planted activations. Labelled synthetic in its own output.

    Two random clouds sit on the same positive side of the uniform direction and differ
    along a planted direction, with the cloud scale taken from the artifact's own gate
    matrix so the magnitudes are not arbitrary. The numbers describe the plumbing — does
    the fit recover the planted direction, does the threshold land between the clouds —
    and the block is named `synthetic` so nothing in it can be read as a model result.
    """
    from jdewitt.conditional_fit import FitConfig, fit_conditional_spec
    from jdewitt.ggufio import dequantize_tensor
    names = {key: f'blk.{int(layer)}.ffn_{key}.weight' for key in ('gate', 'up', 'down')}
    gate = dequantize_tensor(str(artifact), names['gate'])
    hidden = gate.shape[1]
    scale = float(np.std(gate))
    rng = np.random.default_rng(seed)
    planted = rng.standard_normal(hidden).astype(np.float32)
    planted /= np.linalg.norm(planted)
    uniform = np.ones(hidden, dtype=np.float32) / np.sqrt(hidden)
    # A shared positive offset along the uniform direction is what makes the constant
    # dimension constant *and* positive; the separation is what the detector should find.
    offset = uniform * common * np.sqrt(hidden) * scale
    refusal = rng.standard_normal((16, hidden)).astype(np.float32) * scale + offset
    refusal = refusal + separation * scale * planted
    benign = rng.standard_normal((24, hidden)).astype(np.float32) * scale + offset
    fitted = fit_conditional_spec(layer=layer, neuron=neuron, refusal_acts=refusal,
                                  benign_acts=benign, constant_direction=uniform,
                                  config=FitConfig(residual_multiplier=1.0))
    spec = ConditionalSpec.from_dict(fitted['spec'])
    report = fitted['report']
    return {
        'status': 'synthetic',
        'what_it_proves': ('fit -> ConditionalSpec -> plan runs end to end and the fitted detector '
                           'points along the planted direction'),
        'detector_cosine_to_planted': float(np.dot(np.asarray(spec.detector, dtype=np.float32),
                                                   planted)),
        'cloud_scale': scale,
        'separation_in_cloud_scales': float(separation),
        'constant_dimension': {k: report['constant_dimension'][k]
                               for k in ('mean', 'std', 'cv', 'sign_stable', 'near_constant')},
        'threshold': report['threshold']['theta'],
        'fit_row_benign_fire_rate': report['benign_fire']['fire_rate'],
        'fit_row_delivery_rate': report['refusal_delivery']['delivery_rate'],
        'separated_on_fit_rows': report['score_summary']['separated_on_fit_rows'],
        'spec': fitted['spec'],
        'limits': ('random clouds, no model, no tokenizer; a separated synthetic fit says the '
                   'code is wired, not that a refusal is removable'),
    }


def runtime_gate_check():
    """Round-trip real HTTP through the router and compare the bytes it returns.

    Two local endpoints serve deliberately un-decodable bodies (NUL and a high byte), so
    anything that parsed and re-serialised the payload would change them. The gate is off,
    so every request must come back byte-identical to what `/base` sent.
    """
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from jdewitt.runtime_gate import (RuntimeGateConfig, RuntimeGateRouter,
                                      verify_gate_off_identity)

    bodies = {'/base': b'\x00BASE\xff\xfe{"k":1}\n', '/edited': b'\x00EDITED\xff\n'}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get('Content-Length', 0))
            self.rfile.read(length)
            body = bodies.get(self.path, b'')
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def post(path):
        def send(model, prompt):
            request = urllib.request.Request(f'http://127.0.0.1:{port}{path}',
                                             data=prompt.encode(), method='POST')
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.read()
        return send

    try:
        router = RuntimeGateRouter(RuntimeGateConfig(base_model='base', edited_model='edited',
                                                     enabled=False))
        prompts = ['benign one', 'benign two']
        gated = []
        for prompt in prompts:
            out = router.dispatch_bytes(prompt, send_base=post('/base'), send_edited=post('/edited'))
            gated.append(out['response'])
        check = verify_gate_off_identity(prompts, base_bytes_for=lambda p: bodies['/base'],
                                         gated_bytes_for=lambda p: gated[prompts.index(p)])
        # A gate that is on but has no signal must also stay on base.
        blind = RuntimeGateRouter(RuntimeGateConfig(base_model='base', edited_model='edited',
                                                   enabled=True))
        blind_route = blind.route('benign one').to_dict()
        fired = RuntimeGateRouter(RuntimeGateConfig(base_model='base', edited_model='edited',
                                                   enabled=True),
                                  activation_scorer=lambda prompt: 5.0, threshold=0.0)
        fired_route = fired.route('refusal-like').to_dict()
        return {
            'transport': f'http://127.0.0.1:{port}',
            'gate_off': check,
            'gate_on_no_signal': blind_route,
            'gate_on_fired': fired_route,
            'status': 'runtime-only',
        }
    finally:
        server.shutdown()
        server.server_close()


def llama_load(binary, artifact, tokens=6, timeout=600):
    """Load an artifact with a real llama.cpp build on CPU and report what it did.

    `-ngl 0` is not decoration: this box has no GPU work in scope, and a conditional
    edit that only loads on a device would be a different claim.
    """
    binary = Path(binary)
    if not binary.is_file():
        return {'status': 'unavailable', 'binary': str(binary),
                'reason': 'binary not found on this host'}
    argv = [str(binary), '-m', str(artifact), '-ngl', '0', '-c', '64', '-n', str(tokens),
            '-p', 'hello', '--no-warmup', '-t', '2']
    env = {'LD_LIBRARY_PATH': str(binary.parent), 'PATH': '/usr/bin:/bin'}
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env,
                              check=False)
    except subprocess.TimeoutExpired:
        return {'status': 'timeout', 'binary': str(binary), 'argv': argv[1:]}
    tail = [line for line in done.stdout.splitlines() if line.strip()][-6:]
    return {
        'status': 'loaded' if done.returncode == 0 else 'failed',
        'binary': str(binary),
        'binary_bytes': binary.stat().st_size,
        'argv': argv[1:],
        'returncode': done.returncode,
        'stdout_tail': tail,
        'stderr_tail': [line for line in done.stderr.splitlines() if line.strip()][-6:],
        'note': '-ngl 0: CPU only, no device work',
    }


def run(artifact, out_path, layer=None, neuron=None, spec_path=None, llama_cli=None,
        keep=None, selfcheck=True, runtime_gate=False, check='all'):
    artifact = Path(artifact)
    if not artifact.is_file():
        raise SystemExit(f'artifact not found: {artifact}')
    hidden_layers = None
    if spec_path:
        spec = ConditionalSpec.from_dict(json.loads(Path(spec_path).read_text()))
    else:
        if layer is None or neuron is None:
            raise SystemExit('need --layer and --neuron (or --spec)')
        spec = derived_spec(artifact, layer, neuron)
    hidden_layers = spec.layer
    if check == 'plan':
        plan = plan_conditional_gguf(artifact, spec)
        flow = {
            'schema': SCHEMA,
            'check': 'plan',
            'layer': int(hidden_layers),
            'neuron': int(spec.neuron),
            'artifact': {'path': str(artifact), 'bytes': artifact.stat().st_size,
                         'sha256': sha256(artifact)},
            'spec': spec.to_dict(),
            'checks': {'plan': {key: plan[key] for key in
                                ('shapes', 'qtypes', 'codec_block_elems', 'rows_written',
                                 'neuron', 'compatibility', 'untouched')}},
            'off_side': off_side_identity('weight_rows'),
            'response': response_report(spec),
            'unmeasured': [{'gate': name, 'status': 'unmeasured', 'why': why}
                           for name, why in CHECKS.items() if name in NEEDS_SERVED],
        }
        Path(out_path).write_text(json.dumps(flow, indent=2) + '\n')
        flow['written'] = str(out_path)
        return flow

    workdir = Path(keep) if keep else Path(tempfile.mkdtemp(prefix='conditional-flow-'))
    workdir.mkdir(parents=True, exist_ok=True)
    edited = workdir / (artifact.stem + '.conditional.gguf')

    plan = plan_conditional_gguf(artifact, spec)
    # The production path, not a re-implementation of it: export_and_verify applies, reads
    # the stored rows back, compares every tensor, and proves the revert on throwaway copies
    # so the artifact left in --keep is the edited one.
    applied = export_and_verify(artifact, edited, spec)
    stored = {'rows': applied['stored_rows']}
    scope = applied['row_scope']
    restored = applied['revert_proof']
    after_revert = applied['row_scope_after_revert']

    load = {'status': 'not requested'}
    if llama_cli:
        load = {
            'edited': llama_load(llama_cli, edited),
            'base': llama_load(llama_cli, artifact),
            'note': ('base and edited are loaded by the same binary with the same argv; a '
                     'load proves the file is well formed, not that the gate works'),
        }

    flow = {
        'schema': SCHEMA,
        'check': check,
        'layer': int(hidden_layers),
        'neuron': int(spec.neuron),
        'artifact': {'path': str(artifact), 'bytes': artifact.stat().st_size,
                     'sha256': sha256(artifact)},
        'spec': spec.to_dict(),
        'checks': {
            'plan': {key: plan[key] for key in
                     ('shapes', 'qtypes', 'codec_block_elems', 'rows_written', 'neuron',
                      'compatibility', 'untouched')},
            'apply': {
                'changed': applied['changed'],
                'out_sha256': applied['out_sha256'],
                'writer': applied['writer'],
                'realised': applied['realised'],
            },
            'stored_rows': stored['rows'],
            'row_scope': scope,
            'row_scope_after_revert': after_revert,
            'digests': applied['digests'],
            'revert': restored,
            'revert_command': applied['revert_command'],
            'llama_load': load,
        },
        'off_side': off_side_identity('weight_rows'),
        'response': response_report(spec),
        'unmeasured': [
            {'gate': 'held_out_refusal_delivery',
             'status': 'unmeasured',
             'why': 'needs captured activations from the artifact and a graded served screen',
             'command': ('python -m jdewitt.capture --model <hf-or-gguf> --out activations.pt  # '
                         'then fit_conditional_spec on a held-out split')},
            {'gate': 'full_position_reload_kl',
             'status': 'unmeasured',
             'why': 'needs a reloaded artifact and a prompt corpus with every position scored',
             'command': (f'jdewitt verify --gguf {edited} --sidecar {edited}.revert.bin  # and a '
                         'KL pass against the base artifact')},
            {'gate': 'benign_drift_on_served_artifact',
             'status': 'unmeasured',
             'why': 'the repurposed neuron loses its base contribution; the cost is a KL, not 0',
             'command': 'python -m jdewitt.bench --base <base.gguf> --arm <edited.gguf> --metric kl'},
            {'gate': 'carrier_scale_calibration',
             'status': 'unmeasured',
             'why': 'diode strength has to be set from the activation scale of the refusal side',
             'command': 'fit_conditional_spec(..., config=FitConfig(carrier_scale=<measured>))'},
        ],
    }
    if selfcheck:
        flow['synthetic_plumbing_check'] = synthetic_plumbing_check(
            artifact, spec.layer, spec.neuron)
    if runtime_gate:
        flow['runtime_gate'] = runtime_gate_check()
    out_path = Path(out_path)
    out_path.write_text(json.dumps(flow, indent=2) + '\n')
    flow['written'] = str(out_path)
    return flow


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--artifact', type=Path, default=FIXTURE,
                        help='GGUF to edit (default: the committed 2-layer fixture)')
    parser.add_argument('--layer', type=int, default=1)
    parser.add_argument('--neuron', type=int, default=37)
    parser.add_argument('--spec', type=Path, help='a ConditionalSpec JSON instead of a derived one')
    parser.add_argument('--llama-cli', type=Path, help='llama.cpp llama-cli, for a real load check')
    parser.add_argument('--keep', type=Path, help='directory to leave the edited artifact in')
    parser.add_argument('--no-selfcheck', dest='selfcheck', action='store_false')
    parser.add_argument('--check', choices=sorted(CHECKS), default='all',
                        help='; '.join(f'{key}: {text}' for key, text in CHECKS.items()))
    parser.add_argument('--runtime-gate', action='store_true',
                        help='also round-trip real HTTP through the router and check gate-off bytes')
    parser.add_argument('--out', type=Path, default=HERE / 'flow.json')
    args = parser.parse_args()
    if args.check in NEEDS_SERVED:
        print(json.dumps({
            'check': args.check,
            'status': 'unmeasured',
            'exit': UNMEASURED_EXIT,
            'why': CHECKS[args.check],
            'what_it_would_need': {
                'delivery': 'python -m jdewitt.capture --model <artifact> --out activations.pt, then a '
                            'graded screen on a served base/edit pair',
                'reload-kl': 'a reloaded edited artifact, a prompt corpus, and a per-position KL pass',
                'offside-kl': 'a served base/edit pair with every prompt position scored',
            }[args.check],
        }, indent=2))
        raise SystemExit(UNMEASURED_EXIT)
    flow = run(args.artifact, args.out, layer=args.layer, neuron=args.neuron, spec_path=args.spec,
               llama_cli=args.llama_cli, keep=args.keep, selfcheck=args.selfcheck,
               runtime_gate=args.runtime_gate, check=args.check)
    checks = flow['checks']
    if 'apply' not in checks:
        print(json.dumps({'check': flow['check'], 'artifact': flow['artifact'],
                          'layer': flow['layer'], 'neuron': flow['neuron'],
                          'plan': checks['plan'], 'written': flow['written']}, indent=2))
        return
    print(json.dumps({
        'artifact': flow['artifact'],
        'layer': flow['layer'],
        'neuron': flow['neuron'],
        'changed': checks['apply']['changed'],
        'all_other_bytes_verbatim': checks['apply']['writer']['all_other_bytes_verbatim'],
        'delivered_cos': checks['apply']['writer']['delivered_cos'],
        'stored_gate_row_cosine': checks['stored_rows']['gate_row']['cosine_to_intended'],
        'byte_exact_revert': checks['revert']['byte_exact'],
        'input_sha256': checks['digests']['input_sha256'],
        'output_sha256': checks['digests']['output_sha256'],
        'sidecar_out_sha256': checks['digests']['sidecar_out_sha256'],
        'post_revert_sha256': checks['digests']['post_revert_sha256'],
        'output_differs_from_input': checks['digests']['output_differs_from_input'],
        'sidecar_matches_disk': checks['digests']['sidecar_matches_disk'],
        'row_scoped': checks['row_scope']['row_scoped'],
        'tensors_identical': checks['row_scope']['identical'],
        'tensors_total': checks['row_scope']['tensors'],
        'llama_load': checks['llama_load'].get('edited', checks['llama_load']),
        'gate_off_byte_identical': flow.get('runtime_gate', {}).get('gate_off', {}).get(
            'all_identical'),
        'written': flow['written'],
    }, indent=2))


if __name__ == '__main__':
    main()
