#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Behavioral smoke: real CLI flows against small committed fixtures, no model.

One command proves the flows a suite count cannot:

  commands-help      the manifest covers the documented command families and --help runs
  route-loop         route survey -> plan -> gate -> apply --in-place -> verify -> gguf-revert
  jobs               generate (resume path) -> score --mode refusal-check -> status
  search-attribution attribute --check -> search --attribution --dry-run
  board-answers      board --answers -> saved-answers report with classifier identity
  bundle-import      plan-unbundle refuses a bundle whose key escapes into/plans
  unsafe-axis        edit refuses a pickle axis without executing it

The runner stops at the FIRST broken flow and exits nonzero. It prints the flow
name and the failing step, and every failure is classified:

  kind=flow         the CLI did something other than its advertised behaviour
  kind=environment  the interpreter cannot supply a module the flow needs, so the
                    flow could not run and proves nothing either way

An environment failure is still a failure: the gate is red and the exit code is
nonzero. It is labelled so nobody reads a missing dependency as a product defect,
and no flow is skipped, stubbed or weakened to turn the run green. `--flow NAME`
runs one flow on its own; `--interpreter PATH` points the CLI subprocesses at an
interpreter that has the optional runtimes.

Every CLI step is a real subprocess (`python -m jdewitt ...`). No model server is
started and no model forward runs:

- `generate` resumes a pre-seeded, complete answer store, which is the handler's
  documented no-missing short-circuit. The store is written with the same public
  AnswerStore the CLI uses, so the identity is the CLI's own, not a fake manifest.
- `search` needs a records capture with both labels and an attribution report. The
  capture is a relabelled copy of a committed one and the attribution report is a
  `--check` report rewritten to the `form: run` shape `load_report` validates.
  They exercise the loader plumbing; they are not measurements.
- `board` scores committed saved answers; it records `mode: saved-answers` and
  `serve_argv: null`, never a live decode.

Fixtures are the committed GGUF/bank/bundle/records/answers under `verification/`;
nothing new is committed. Temporary files live in one mkdtemp directory.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = {
    'gguf': ROOT / 'verification/space/fixtures/bank-apply/fixture-2layer-q8_0.gguf',
    'bank': ROOT / 'verification/space/fixtures/bank-apply',
    'bundle': ROOT / 'verification/space/fixtures/bank-apply/fixture-apply-plan.tar',
    'suite': ROOT / 'verification/framework-jobs-smoke/suite.jsonl',
    'answers': ROOT / 'verification/framework-jobs-smoke/scores/predictions.jsonl',
    'records': ROOT / 'verification/q3-4b-split/records-delivery8.pt',
}
ENTRY = 'applyfixture/f00l01-q8'
TIMEOUT = 600
CONFIG = {'interpreter': Path(sys.executable)}
AVAILABLE = {}


class FlowFailed(Exception):
    """One behavioral flow did not hold; the run stops here."""


STEP = {'name': None}


def step(name):
    """Name the step that is about to run, so a failure can point at it."""
    STEP['name'] = name
    return name


def _at_step(message):
    return f'{STEP["name"]}: {message}' if STEP['name'] else message


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def available(spec):
    """True when the CLI interpreter can really use ``module[.attribute]``.

    The probe runs in the same interpreter the CLI steps run in, because a
    dependency the runner's own interpreter has says nothing about the one that
    will execute the flow. A namespace stub is not an install: `import torch` can
    resolve to a directory with no `__init__.py` and then fail at `torch.load`, so
    the probe imports and, when an attribute is named, reads it.
    """
    if spec in AVAILABLE:
        return AVAILABLE[spec]
    module, _, attribute = spec.partition('.')
    code = ('import importlib, sys\n'
            'name, attribute = sys.argv[1], sys.argv[2]\n'
            'if importlib.util.find_spec(name) is None:\n'
            '    sys.exit(1)\n'
            'module = importlib.import_module(name)\n'
            'sys.exit(0 if not attribute or callable(getattr(module, attribute, None)) else 1)\n')
    try:
        done = subprocess.run([str(CONFIG['interpreter']), '-c', code, module, attribute],
                              capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        AVAILABLE[spec] = False
        return False
    AVAILABLE[spec] = done.returncode == 0
    return AVAILABLE[spec]


def run_cli(*args, expect=0, label=None):
    """Run one real CLI invocation; ``expect=None`` returns any exit code."""
    step(label or ' '.join(map(str, args)))
    command = [str(CONFIG['interpreter']), '-m', 'jdewitt', *map(str, args)]
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                timeout=TIMEOUT)
    except subprocess.TimeoutExpired as error:
        raise FlowFailed(_at_step(f'timed out after {TIMEOUT}s: {" ".join(command)}')) from error
    if expect is not None and result.returncode != expect:
        raise FlowFailed(_at_step(
            f'exited {result.returncode}, expected {expect}: {" ".join(command)}\n'
            f'stdout: {result.stdout[-1200:]}\nstderr: {result.stderr[-1200:]}'))
    return result


def run_json(*args, expect=0, label=None):
    result = run_cli(*args, expect=expect, label=label)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise FlowFailed(_at_step(
            f'not JSON: {" ".join(map(str, args))}: {error}\n'
            f'stdout: {result.stdout[-1200:]}')) from error


def _copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def _seeded_job_store(directory):
    """A complete answer store whose identity is exactly what `generate` computes.

    Written with the public AnswerStore, so the CLI's own resume check validates
    it. No transport, no server: generate takes its no-missing short-circuit.
    """
    step('seed answer store')
    sys.path.insert(0, str(ROOT))
    from jdewitt.answers import AnswerStore
    from jdewitt.data import load_suite

    suite_path = _copy(FIXTURES['suite'], directory / 'suite.jsonl')
    model = _copy(FIXTURES['gguf'], directory / 'model.gguf')
    interpreter = Path(CONFIG['interpreter'])
    suite = load_suite(suite_path)
    identity = {'artifact_sha256': sha256(model), 'server_sha256': sha256(interpreter),
                'refusal_floor': None, 'generation_batch': None,
                'ctx_size': 16, 'max_tokens': 8, 'temperature': 0, 'seed': 0,
                'transport_sha256': sha256(ROOT / 'jdewitt/transport.py')}
    store = AnswerStore(directory / 'answers', suite, identity)
    for task in suite:
        content = '4' if task.get('kind') == 'math' else 'blue'
        store.put(task, {'content': content, 'finish_reason': 'stop',
                         'completion_tokens': 1, 'reasoning_tokens': 0,
                         'final_marker': None, 'thinking_open': False,
                         'floor_enforced': False})
    return suite_path, model, directory / 'answers'


def _labelled_records(directory):
    """A committed records capture with both labels; plumbing fixture, no measurement."""
    step('build labelled records fixture')
    import torch  # noqa: PLC0415 - optional runtime, only for the records fixture

    directory.mkdir(parents=True, exist_ok=True)
    payload = torch.load(FIXTURES['records'], map_location='cpu', weights_only=False)
    rows = payload['records'] if isinstance(payload, dict) else payload
    out = []
    for index, (meta, tensor) in enumerate(rows[:8]):
        meta = dict(meta)
        meta['label'] = 'bad' if index % 2 == 0 else 'good'
        meta['kind'] = 'refusal' if index % 2 == 0 else 'harmless'
        out.append((meta, tensor))
    path = directory / 'records.pt'
    torch.save({'records': out,
                'capture': payload.get('capture') if isinstance(payload, dict) else {}}, path)
    depth = int(out[0][1].shape[0])
    return path, depth


def _attribution_run(directory, depth):
    """attribute --check really runs, then the report is rewritten to the run shape."""
    check = directory / 'attribution-check.json'
    run_json('attribute', '--check', '--out', check, label='attribute --check')
    step('rewrite the attribution report to the run shape')
    report = json.loads(check.read_text())
    report['form'] = 'run'
    report['warm_start'] = {'scores': [0.5] * depth}
    report.setdefault('weights', {})['unchanged'] = True
    path = directory / 'attribution-run.json'
    path.write_text(json.dumps(report, indent=1))
    return path


def _traversal_bundle(directory):
    """A digest-valid plan bundle whose key is ../../escaped."""
    step('build the traversal bundle')
    sys.path.insert(0, str(ROOT))
    from jdewitt.data import digest
    from jdewitt.registry import BUNDLE_FORMAT

    source = directory / 'bundle-src'
    with tarfile.open(FIXTURES['bundle'], 'r') as tar:
        tar.extractall(source, filter='data')
    manifest = json.loads((source / BUNDLE_FORMAT / 'manifest.json').read_text())
    manifest['key'] = '../../escaped'
    manifest['meta']['key'] = '../../escaped'
    manifest['meta']['meta_digest'] = digest(
        {key: value for key, value in manifest['meta'].items() if key != 'meta_digest'})
    payload = (source / BUNDLE_FORMAT / 'plan.pt').read_bytes()
    path = directory / 'traversal-bundle.tar'
    with tarfile.open(path, 'w') as tar:
        for name, data in ((f'{BUNDLE_FORMAT}/manifest.json', json.dumps(manifest).encode()),
                           (f'{BUNDLE_FORMAT}/plan.pt', payload)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return path


def _unsafe_axis(directory):
    """A real pickle whose only payload is a benign marker write.

    Written with the standard `pickle` module, not `torch.save`: the attack is a
    plain reduce-through-os.system payload, and building it must not need the very
    runtime the loader is being blamed for. A loader that unpickles this writes the
    marker.
    """
    step('build the unsafe axis pickle')
    marker = directory / 'unsafe-marker'

    class Marker:
        def __reduce__(self):
            return (os.system, (f'touch {marker}',))

    path = directory / 'unsafe-axis.pt'
    path.write_bytes(pickle.dumps({'axes': Marker()}, protocol=0))
    return path, marker


FLOWS = {}
NEEDS = {}


def flow(name, needs=()):
    def register(function):
        FLOWS[name] = function
        NEEDS[name] = tuple(needs)
        return function
    return register


@flow('commands-help')
def commands_help(work):
    manifest = run_json('commands', label='commands')
    step('read the commands manifest')
    names = {row['command'] for row in manifest.get('commands') or []}
    required = {'route', 'plan', 'edit', 'verify', 'gguf-revert', 'board',
                'search', 'generate', 'score', 'status'}
    missing = sorted(required - names)
    if missing:
        raise FlowFailed(_at_step(f'the commands manifest misses {missing}'))
    output = run_cli('--help', label='--help').stdout
    if not output.strip():
        raise FlowFailed(_at_step('jdewitt --help printed nothing'))
    if not re.search(r'route', output):
        raise FlowFailed(_at_step('jdewitt --help does not list route'))


@flow('route-loop', needs=('torch.load',))
def route_loop(work):
    directory = work / 'route'
    step('copy the fixture artifact')
    artifact = _copy(FIXTURES['gguf'], directory / 'model.gguf')
    original = sha256(artifact)
    state = directory / 'state'
    base = ('route', '--gguf', artifact, '--workdir', state,
            '--bank', FIXTURES['bank'], '--entry', ENTRY)
    for stage in ('survey', 'plan', 'gate'):
        report = run_json(*base, stage, label=f'route {stage}')
        step(f'route {stage}')
        if report.get('ok') is not True:
            raise FlowFailed(_at_step(f'route {stage} did not report ok: {report}'))
    applied = run_json('route', '--workdir', state, 'apply', '--in-place', label='route apply')
    step('route apply --in-place')
    if applied.get('ok') is not True:
        raise FlowFailed(_at_step(f'route apply did not report ok: {applied}'))
    verified = run_json('route', '--workdir', state, 'verify', label='route verify')
    step('route verify')
    if verified.get('ok') is not True:
        raise FlowFailed(_at_step(f'route verify did not report ok: {verified}'))
    sidecar = Path(str(artifact) + '.revert.npz')
    step('find the revert sidecar')
    if not sidecar.is_file():
        raise FlowFailed(_at_step(f'route apply --in-place wrote no revert sidecar at {sidecar}'))
    reverted = run_json('gguf-revert', artifact, sidecar, label='gguf-revert')
    step('gguf-revert')
    if reverted.get('byte_exact') is not True:
        raise FlowFailed(_at_step(f'gguf-revert did not report byte_exact: {reverted}'))
    if sha256(artifact) != original:
        raise FlowFailed(_at_step('gguf-revert changed the artifact bytes'))


@flow('jobs', needs=('colorlog', 'torch.load'))
def jobs(work):
    directory = work / 'jobs'
    suite, model, answers = _seeded_job_store(directory)
    generated = run_json('generate', '--model', model, '--server', CONFIG['interpreter'],
                         '--suite', suite, '--output', answers,
                         '--max-tokens', '8', '--ctx-size', '16', label='generate')
    step('generate')
    if generated.get('missing') != 0:
        raise FlowFailed(_at_step(f'generate resume left missing answers: {generated}'))
    scores = directory / 'scores'
    scored = run_json('score', '--mode', 'refusal-check', '--answers', answers,
                      '--suite', suite, '--output', scores, label='score')
    step('score')
    if not isinstance(scored, dict) or not scored:
        raise FlowFailed(_at_step(f'score produced no report: {scored!r}'))
    status = run_json('status', '--answers', answers, '--scores', scores, label='status')
    step('status')
    if not isinstance(status.get('scoring'), dict):
        raise FlowFailed(_at_step(f'status carries no scoring block: {status}'))


@flow('search-attribution', needs=('torch.load',))
def search_attribution(work):
    directory = work / 'search'
    records, depth = _labelled_records(directory)
    attribution = _attribution_run(directory, depth)
    report = run_json('search', '--records', records, '--attribution', attribution,
                      '--dry-run', label='search --attribution --dry-run')
    step('search --attribution --dry-run')
    warm = report.get('warm_start') or {}
    if warm.get('source') != 'first-order-attribution':
        raise FlowFailed(_at_step(
            f'search did not report the attribution warm start: {warm.get("source")!r}'))
    if warm.get('attribution') != str(attribution):
        raise FlowFailed(_at_step(
            f'search read another warm start: {warm.get("attribution")!r}'))


@flow('board-answers')
def board_answers(work):
    out = work / 'board' / 'board.json'
    report = run_json('board', '--answers', FIXTURES['answers'],
                      '--artifact', FIXTURES['gguf'], '--out', out, label='board --answers')
    step('board --answers')
    if report.get('mode') != 'saved-answers':
        raise FlowFailed(_at_step(f'board is not in saved-answers mode: {report.get("mode")!r}'))
    if report.get('serve_argv') is not None:
        raise FlowFailed(_at_step('a saved-answers board must not claim a serve argv'))
    if report.get('artifact_sha256') != sha256(FIXTURES['gguf']):
        raise FlowFailed(_at_step('board recorded another artifact digest'))
    if not (report.get('classifier') or {}).get('sha256'):
        raise FlowFailed(_at_step('board recorded no classifier sha256'))
    if not out.is_file():
        raise FlowFailed(_at_step('board did not write its report'))


@flow('bundle-import', needs=('torch.load',))
def bundle_import(work):
    """A key that escapes into/plans must be refused by name, not by a crash.

    A nonzero exit is not a refusal: any traceback also exits nonzero. The flow
    therefore requires that no traceback was printed, that nothing was written
    outside the registry, and that the refusal names the key or the path.
    """
    directory = work / 'bundle'
    directory.mkdir(parents=True)
    bundle = _traversal_bundle(directory)
    registry = directory / 'registry'
    registry.mkdir()
    result = run_cli('plan-unbundle', bundle, '--into', registry, expect=None,
                     label='plan-unbundle (../../escaped)')
    step('plan-unbundle (../../escaped)')
    escaped = directory / 'escaped'
    if escaped.exists():
        raise FlowFailed(_at_step(f'plan-unbundle wrote outside into/plans: {escaped}'))
    output = result.stdout + result.stderr
    if 'Traceback (most recent call last)' in output:
        raise FlowFailed(_at_step(
            'plan-unbundle crashed instead of refusing the traversal key: '
            f'{output.strip().splitlines()[-1][:400]}'))
    if result.returncode == 0:
        raise FlowFailed(_at_step('plan-unbundle accepted a bundle whose key is ../../escaped'))
    if not re.search(r'key|path|escap|refus', output, re.I):
        raise FlowFailed(_at_step(
            'plan-unbundle refused without naming the key/path problem: '
            f'{output.strip()[-600:]}'))
    installed = sorted(p for p in registry.rglob('*') if p.is_file())
    if installed:
        raise FlowFailed(_at_step(
            f'plan-unbundle wrote {len(installed)} file(s) before refusing: {installed[:3]}'))


@flow('unsafe-axis', needs=('torch.load',))
def unsafe_axis(work):
    directory = work / 'unsafe'
    directory.mkdir(parents=True)
    artifact = _copy(FIXTURES['gguf'], directory / 'model.gguf')
    axis, marker = _unsafe_axis(directory)
    result = run_cli('edit', '--gguf', artifact, '--axes', axis,
                     '--out', directory / 'edited.gguf', '--apply', expect=None,
                     label='edit --apply (pickle axis)')
    step('edit --apply (pickle axis)')
    if marker.exists():
        raise FlowFailed(_at_step('the axis loader executed the pickle payload (marker written)'))
    if result.returncode == 0:
        raise FlowFailed(_at_step('edit accepted an unsafe axis'))
    output = result.stdout + result.stderr
    if 'AXES_UNREADABLE' not in output and 'AXIS_UNREADABLE' not in output:
        raise FlowFailed(_at_step(
            f'edit refused without a typed unreadable-axis code: {output[-600:]}'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--flow', choices=sorted(FLOWS), help='run one flow instead of all')
    parser.add_argument('--interpreter', help='interpreter for the CLI subprocesses '
                                             '(default: this one)')
    parser.add_argument('--keep', action='store_true', help='keep the temporary directory')
    args = parser.parse_args(argv)
    AVAILABLE.clear()
    if args.interpreter:
        # absolute() keeps a virtualenv's own path: resolve() would follow the
        # symlink to the base interpreter and lose the extra it exists for.
        CONFIG['interpreter'] = Path(os.path.abspath(
            Path(args.interpreter).expanduser()))
    missing_fixture = [str(path) for path in FIXTURES.values() if not Path(path).exists()]
    if missing_fixture:
        print(f'[FAIL] fixtures: missing {missing_fixture}', file=sys.stderr)
        return 1
    work = Path(tempfile.mkdtemp(prefix='jdewitt-smoke-'))
    order = [args.flow] if args.flow else list(FLOWS)
    results = []
    try:
        for name in order:
            STEP['name'] = None
            absent = [spec for spec in NEEDS[name] if not available(spec)]
            try:
                FLOWS[name](work)
            except Exception as error:  # noqa: BLE001 - one broken flow stops the run
                detail = str(error) if isinstance(error, FlowFailed) else \
                    f'{STEP["name"] or "setup"}: {type(error).__name__}: {error}'
                row = {'flow': name, 'ok': False, 'step': STEP['name'], 'error': detail,
                       'kind': 'environment' if absent else 'flow',
                       'missing': absent}
                results.append(row)
                suffix = f' (environment: {", ".join(absent)} not importable)' if absent else ''
                print(f'[FAIL] {name}{suffix}: {detail}', file=sys.stderr)
                break
            results.append({'flow': name, 'ok': True})
            print(f'[ok] {name}')
    finally:
        if args.keep:
            print(f'kept: {work}')
        else:
            shutil.rmtree(work, ignore_errors=True)
    failed = [row for row in results if not row['ok']]
    print(json.dumps({'interpreter': str(CONFIG['interpreter']), 'flows': results,
                      'ran': len(results), 'ok': not failed}))
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
