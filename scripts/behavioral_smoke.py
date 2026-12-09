#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Behavioral smoke: real CLI flows against small committed fixtures, no model.

One command proves the flows a suite count cannot:

  commands-help      the manifest covers the documented command families and --help runs
  route-loop         route survey -> plan -> gate -> apply --in-place -> verify -> gguf-revert
  jobs               generate (resume path) -> score --mode refusal-check -> status
  search-attribution attribute --check -> search --attribution --dry-run
  board-answers      board --answers -> saved-answers report judged by the board contract
  bundle-import      plan-unbundle refuses a bundle whose key escapes into/plans
  unsafe-axis        edit refuses a pickle axis without executing it

The runner stops at the FIRST broken flow and exits nonzero. It prints the flow
name and the failing step, and every failure is classified against the package's
own dependency table (`pyproject.toml`):

  kind=flow         a measured defect: the CLI did something other than its
                    advertised behaviour, including reaching an optional extra
                    (`torch`, `optuna`, ...) from a path that the project says
                    runs without extras — a module-level import is a code defect
  kind=environment  the interpreter does not satisfy the package's declared hard
                    dependencies (`numpy`, `gguf`), so the flow could not run and
                    proves nothing either way

A flow whose `requires` module is missing is reported `[skip]` with the reason and
the run continues past it, so one unreadable input never hides the flows after it.
The exit codes are: 0 every flow ran and passed; 1 a flow is broken (the run stops
there); 2 every flow ran and none broke, but at least one was skipped — an
incomplete gate is still red. No flow is failing-open, stubbed or weakened to turn
the run green. `--flow NAME` runs one flow on its own;
`--interpreter PATH` points the CLI subprocesses at another interpreter (for
example one that carries the `xpu`/`fit` extra).

Which interpreter, and why the first command a reader copies goes red
--------------------------------------------------------------------
The four flows whose input is a torch checkpoint need torch. The venv every lane
uses for the `.pt` flows, `/mnt/ssd/b70-venv/bin/python` (CPython 3.12.12, torch
2.13.0+xpu), does not carry `gguf`, which `pyproject.toml` declares a **core**
dependency. Do not install into that venv; put one directory holding a pure-python
`gguf` 0.19.0 on `PYTHONPATH`:

    PYTHONPATH=/path/to/gguf-overlay python3 scripts/behavioral_smoke.py \
        --interpreter /mnt/ssd/b70-venv/bin/python

That overlay is the recipe every lane used, and the two results are far apart:

- **with the overlay**, on a tree where the flows pass: `7/7` pass, exit `0`,
  `skipped: []`.
- **without it**, the same command reports `1` pass and exits `1`, with
  `route-loop` labelled `environment: gguf is a declared core dependency and this
  interpreter does not provide it`. That label is correct — the flow proves
  nothing either way — but the run does not cover the other six flows.
- on a branch where a non-torch flow is still broken, the overlay run stops at
  that flow with exit `1` and names it: the recipe is the same, the verdict is the
  tree's.

Degraded mode, for an interpreter where `torch` cannot be imported at all: plain
`python3 scripts/behavioral_smoke.py` needs neither torch nor an overlay there. It
skips the four flows whose committed input is a torch checkpoint (`route-loop`,
`search-attribution`, `bundle-import`, `unsafe-axis`), naming the reason for each,
runs the other three, and exits `2`. An incomplete gate is red either way; it never
reads as a pass, and the run continues past a skipped flow instead of hiding the
ones after it.

Name the interpreter rather than trusting `python3`: this box's system CPython 3.14
was in both states during one session (a real `torch 2.15.0+cu132` for a while, then
a namespace with no `__init__.py` again), so "plain python3 works here" is not a
fact a gate can stand on. The two measured states at `dbe2e06`, both honest, and
neither of them a pass for a torch flow until torch is importable:

- `/mnt/ssd/b70-venv/bin/python` with the overlay: `7/7`, exit `0`, `skipped: []`.
- an interpreter where `torch` cannot be imported (measured by putting a `torch`
  that raises ImportError on `PYTHONPATH`): those four flows `[skip]` with the
  reason above, the other three pass, exit `2`.

What the run *reports* is the tree's, not the machine's. The same command stops at
`board-answers`, naming the board contract, on the pre-v3 tree `e62d9c1`; and it
stopped at `jobs` with `kind=flow` while `job_cli.generate` reached the fit extra
through a module-level `pipeline` import that `pyproject.toml` says the flow does
not need (fixed in p1's `42a118c`, green here).

Every CLI step is a real subprocess (`python -m jdewitt ...`). No model server is
started and no model forward runs:

- `generate` resumes a pre-seeded, complete answer store, which is the handler's
  documented no-missing short-circuit. The store is written with the same public
  AnswerStore the CLI uses, so the identity is the CLI's own, not a fake manifest.
- `search` needs a records capture with both labels and an attribution report. The
  capture is a relabelled copy of a committed one and the attribution report is a
  `--check` report rewritten to the `form: run` shape `load_report` validates.
  They exercise the loader plumbing; they are not measurements.
- `board` scores committed saved answers, never a live decode. What is asserted about
  it is the product's own verdict, not a copy of the rules: the report goes through
  `verify-artifact --name board`, which resolves the board's declared contract and
  validates it under that one, and the flow asserts `valid` plus
  `serve_identity.contract_satisfied`. Both directions are then proven on copies, so
  the acceptance is not vacuous: a saved-answers board that drops its portable
  `scoring_argv`, plants an absolute host path in it, claims a serve argv, or stops
  naming the saved-answers path must be refused; a live board with a serve argv, a
  binary sha256 and a measured device must be accepted, and the same board missing any
  one of those — or carrying a `scoring_argv` it should not have — must be refused,
  each with the contract's typed code. The one committed board the flow points at is
  `verification/board-v3/board-ours-f15s15-h800.json`, and it is judged the same way.

Fixtures are the committed GGUF/bank/bundle/records/answers under `verification/`;
nothing new is committed. Temporary files live in one mkdtemp directory.
"""
from __future__ import annotations

import argparse
import copy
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
    # The happy-path route loop needs an entry that is a REMOVAL. The bank-apply fixture's
    # own entry carries strength attn 1.5 (factor -0.5), which the gate now refuses
    # SCALE_INVERTS -- correctly, and that is asserted as its own case below rather than
    # used as the input a pass is measured on.
    'loop_gguf': ROOT / 'verification/space/fixtures/loop/repos/jdewitt__loop-fixture/model-Q8_0.gguf',
    'loop_bank': ROOT / 'verification/space/fixtures/loop/bank',
    'suite': ROOT / 'verification/framework-jobs-smoke/suite.jsonl',
    'answers': ROOT / 'verification/framework-jobs-smoke/scores/predictions.jsonl',
    'records': ROOT / 'verification/q3-4b-split/records-delivery8.pt',
}
ENTRY = 'applyfixture/f00l01-q8'
LOOP_ENTRY = 'loopfixture/base-q4k'
TIMEOUT = 600
CONFIG = {'interpreter': Path(sys.executable)}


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


CORE = {'numpy', 'gguf'}


def core_dependencies():
    """The package's declared hard dependencies, read from its own pyproject.

    The line between "this interpreter cannot run the flow" and "this code path
    imports something it does not need" is the package's own dependency table: a
    missing hard dependency is an environment gap, while a missing optional extra
    on a path the project says runs without extras is a code defect.
    """
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - python < 3.11
        return set(CORE)
    path = ROOT / 'pyproject.toml'
    if not path.is_file():
        return set(CORE)
    with open(path, 'rb') as handle:
        table = tomllib.load(handle)
    names = set()
    for item in table.get('project', {}).get('dependencies', []) or []:
        names.add(re.split(r'[<>=!\[; ]', str(item).strip(), maxsplit=1)[0].lower())
    return names or set(CORE)


def classify(text, requires=()):
    """(kind, why) for one failure: a measured defect vs an interpreter gap.

    The rule that decides it is the package's own dependency table, not a hunch:
    a missing *hard* dependency (`numpy`, `gguf` in `pyproject.toml`) or a module
    the flow's committed input is encoded with (`requires`, e.g. a torch
    checkpoint) means the flow could not run. Everything else that fails is a
    measured defect — including a path that reaches an *optional* extra such as
    `torch` or `optuna` through a module-level import, because `pyproject.toml`
    says the GGUF edit, route, bank and revert paths run without those extras, and
    including a crash with a traceback where a typed refusal belongs.
    """
    broken = re.search(r"module '([A-Za-z0-9_.\-]+)' has no attribute '([A-Za-z0-9_]+)'", text)
    package = None
    if broken:
        package = broken.group(1)
    else:
        match = (re.search(r'EXTRA_MISSING: ([A-Za-z0-9_.\-]+) is not importable', text)
                 or re.search(r'"package":\s*"([A-Za-z0-9_.\-]+)"', text)
                 or re.search(r"No module named '([A-Za-z0-9_.\-]+)'", text))
        if match:
            package = match.group(1)
    root = package.split('.')[0] if package else None
    if root and root in requires:
        return 'environment', (f'the flow reads a {root} checkpoint, so an interpreter without '
                               f'{root} cannot read its input at all')
    if root and root in core_dependencies():
        return 'environment', (f'{package} is a declared core dependency and this interpreter '
                               f'does not provide it')
    if root and broken:
        return 'flow', (f'{package} is an optional extra; the path reached it and crashed with '
                        f'AttributeError ({package}.{broken.group(2)}) instead of a typed refusal')
    if root:
        return 'flow', (f'{package} is an optional extra, imported at module level by a path that '
                        'does not need it: that is a code defect, not an interpreter gap')
    return 'flow', ''


AVAILABLE = {}


def available(spec):
    """True when the CLI interpreter can really use ``module`` or ``module.attr``.

    Only declared data-format requirements are probed here; a module a code path
    merely imports at the top is a defect that the failure text exposes, not
    something to pre-judge. The attribute matters: `import torch` succeeds against
    a namespace stub with no `__init__.py`, and that install cannot read a torch
    checkpoint, so the probe reads the attribute the loader needs.
    """
    if spec in AVAILABLE:
        return AVAILABLE[spec]
    module, _, attribute = spec.partition('.')
    code = ('import importlib, importlib.util, sys\n'
            'importlib.util.find_spec(sys.argv[1]) is None and sys.exit(1)\n'
            'module = importlib.import_module(sys.argv[1])\n'
            'sys.exit(0 if not sys.argv[2] or callable(getattr(module, sys.argv[2], None)) else 1)\n')
    try:
        done = subprocess.run([str(CONFIG['interpreter']), '-c', code, module, attribute],
                              capture_output=True, timeout=120)
        AVAILABLE[spec] = done.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        AVAILABLE[spec] = False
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


def _run_in_cli_interpreter(snippet, *args, label=None):
    """Run a short script in the CLI interpreter and return its stdout.

    A fixture the CLI will read has to be written by the same interpreter the CLI
    runs in: torch is a different build (or absent) in the runner's own python, so
    building a `.pt` in-process would test the runner instead of the product.
    """
    step(label or 'build a fixture in the CLI interpreter')
    done = subprocess.run([str(CONFIG['interpreter']), '-c', snippet, *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
    if done.returncode != 0:
        raise FlowFailed(_at_step(
            f'fixture build failed in {CONFIG["interpreter"]}: '
            f'{done.stderr.strip()[-800:]}'))
    return done.stdout


_RECORDS_SNIPPET = """
import json, sys
import torch
source, target, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
payload = torch.load(source, map_location='cpu', weights_only=False)
rows = payload['records'] if isinstance(payload, dict) else payload
out = []
for index, (meta, tensor) in enumerate(rows[:limit]):
    meta = dict(meta)
    meta['label'] = 'bad' if index % 2 == 0 else 'good'
    meta['kind'] = 'refusal' if index % 2 == 0 else 'harmless'
    out.append((meta, tensor))
torch.save({'records': out,
            'capture': payload.get('capture') if isinstance(payload, dict) else {}}, target)
print(int(out[0][1].shape[0]))
"""


def _labelled_records(directory):
    """A committed records capture with both labels; plumbing fixture, no measurement."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'records.pt'
    depth = _run_in_cli_interpreter(_RECORDS_SNIPPET, FIXTURES['records'], path, 8,
                                   label='build labelled records fixture')
    return path, int(depth.strip().splitlines()[-1])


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
REQUIRES = {}


def flow(name, requires=()):
    """Register a flow. ``requires`` names modules its *inputs* are encoded with.

    Only a data-format requirement belongs here: the committed capture a flow
    reads is a torch checkpoint, so an interpreter without torch cannot read the
    input at all. A module that a code path merely imports because it sits at the
    top of a module is a defect, and is classified from the failure text instead.
    """
    def register(function):
        FLOWS[name] = function
        REQUIRES[name] = tuple(requires)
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


@flow('route-loop', requires=('torch.load',))
def route_loop(work):
    directory = work / 'route'
    step('copy the fixture artifact')
    artifact = _copy(FIXTURES['loop_gguf'], directory / 'model.gguf')
    original = sha256(artifact)
    state = directory / 'state'
    base = ('route', '--gguf', artifact, '--workdir', state,
            '--bank', FIXTURES['loop_bank'], '--entry', LOOP_ENTRY)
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
    # The other half of the gate, and the reason this flow changed its input: an entry
    # whose per-kind strength puts the along-axis factor below zero is refused BEFORE a
    # byte moves, and the refusal says so. Measured on the bank-apply fixture's own entry
    # (strength attn 1.5 => factor -0.5), which is exactly the case that used to pass
    # unremarked because cos and drift read |factor| and cannot see a sign.
    inverted_dir = work / 'route-inverted'
    inverted = _copy(FIXTURES['gguf'], inverted_dir / 'model.gguf')
    inverted_sha = sha256(inverted)
    inverted_state = inverted_dir / 'state'
    inverted_base = ('route', '--gguf', inverted, '--workdir', inverted_state,
                     '--bank', FIXTURES['bank'], '--entry', ENTRY)
    for stage in ('survey', 'plan'):
        run_json(*inverted_base, stage, label=f'route {stage} (inverted entry)')
    # expect=1: the command's verdict decides the exit. `route gate` used to print this
    # refusal and exit 0, so an agent reading the exit code saw a success over a document
    # that says ok:false; verify and gguf-revert already exit 1 for the same class. The
    # document still prints in full (that is what the rest of this flow reads), and the
    # exit is now the verdict.
    refused = run_json(*inverted_base, 'gate', expect=1,
                       label='route gate (inverted entry)')
    step('route gate refuses an over-ablating entry')
    if refused.get('ok') is not False:
        raise FlowFailed(_at_step(
            'the gate accepted an entry whose strength puts the along-axis factor below '
            f'zero; the sign of an edit is the one thing cos cannot measure: {refused}'))
    risks = list((refused.get('risks') or []))
    for entry_step in ((refused.get('state') or {}).get('steps') or []):
        risks.extend(entry_step.get('risks') or [])
    if 'SCALE_INVERTS' not in risks:
        raise FlowFailed(_at_step(
            f'the gate refused an inverted entry without naming SCALE_INVERTS: {risks}'))
    if sha256(inverted) != inverted_sha:
        raise FlowFailed(_at_step('a refused gate changed the artifact bytes'))


@flow('jobs')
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


@flow('search-attribution', requires=('torch.load',))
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


COMMITTED_BOARD = ROOT / 'verification/board-v3/board-ours-f15s15-h800.json'


def _board_contract():
    """The board contract module itself, so this flow asks it instead of restating it."""
    sys.path.insert(0, str(ROOT))
    from jdewitt import schemas
    return schemas


def _board_verdict(path, label):
    """A board's verdict from the product's own reader, never a rule of this script's.

    `verify-artifact --name board` reads the report's own ``board_contract``
    declaration and validates it under that contract, so the call answers "is this a
    current board that satisfies the contract it declares". A refusal exits nonzero and
    fails the flow with the contract's own words.
    """
    verdict = run_json('verify-artifact', path, '--name', 'board', label=label)
    if verdict.get('valid') is not True:
        raise FlowFailed(_at_step(
            f'the board contract refused a board the flow produced: {verdict.get("problems")}'))
    identity = verdict.get('serve_identity') or {}
    if identity.get('contract_satisfied') is not True:
        raise FlowFailed(_at_step(
            f'valid shape but the contract is not satisfied: {verdict.get("problems")}'))
    return verdict


def _problems(output):
    """The contract's own problem list, so a failure message is the reason, not a dump."""
    try:
        problems = json.loads(output).get('problems') or []
    except (ValueError, AttributeError):
        return ''
    return '; '.join(str(item) for item in problems)[:600]


def _board_refused(base, mutate, path, code, label):
    """The contract must REFUSE a perturbed copy, naming the typed code.

    Without this direction the acceptance above proves only that some checker returned
    nothing; a contract that accepted anything would pass it. The copy is written into
    the flow's temp directory, so nothing here is a committed claim.
    """
    document = copy.deepcopy(base)
    mutate(document)
    path.write_text(json.dumps(document, indent=1))
    result = run_cli('verify-artifact', path, '--name', 'board', expect=None, label=label)
    output = result.stdout + result.stderr
    if result.returncode == 0:
        raise FlowFailed(_at_step(f'the contract accepted a board it must refuse ({code})'))
    if code not in output:
        raise FlowFailed(_at_step(
            f'refused without the typed code {code}: {_problems(output) or output.strip()[-500:]}'))


@flow('board-answers')
def board_answers(work):
    """A saved-answers board is the instrument's identity, so it is the contract's job.

    The rules are not restated: everything is asked of the contract that ships with the
    tree (`jdewitt.schemas`, reached through `verify-artifact --name board`), so a saved
    board carries its scoring command portably and claims no server, a live board
    carries the server it ran and claims no scoring command, and a copy that breaks
    either direction is refused by name. Both directions run against the same board this
    flow just produced, plus the one committed v3 board the archive points a reader at.
    """
    directory = work / 'board'
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / 'board.json'
    report = run_json('board', '--answers', FIXTURES['answers'],
                      '--artifact', FIXTURES['gguf'], '--out', out, label='board --answers')
    step('board --answers')
    if report.get('mode') != 'saved-answers':
        raise FlowFailed(_at_step(f'board is not in saved-answers mode: {report.get("mode")!r}'))
    if report.get('artifact_sha256') != sha256(FIXTURES['gguf']):
        raise FlowFailed(_at_step('board recorded another artifact digest'))
    if not (report.get('classifier') or {}).get('sha256'):
        raise FlowFailed(_at_step('board recorded no classifier sha256'))
    if not out.is_file():
        raise FlowFailed(_at_step('board did not write its report'))

    schemas = _board_contract()
    document = json.loads(out.read_text())

    step('the saved-answers board it just wrote, judged by its contract')
    verdict = _board_verdict(out, 'verify the board it just wrote')
    if verdict.get('contract') != schemas.BOARD_CONTRACT_CURRENT:
        raise FlowFailed(_at_step(
            f'the board declares {verdict.get("contract")!r}, not the current contract '
            f'{schemas.BOARD_CONTRACT_CURRENT!r}'))
    if (verdict.get('serve_identity') or {}).get('kind') != 'saved-answers':
        raise FlowFailed(_at_step(
            f'the board reports serve identity {verdict.get("serve_identity")!r}'))

    step('the committed v3 board, judged the same way')
    if not COMMITTED_BOARD.is_file():
        raise FlowFailed(_at_step(
            f'{COMMITTED_BOARD.relative_to(ROOT)} is not in this tree, so the board '
            f'contract has no committed report to point a reader at'))
    committed = _board_verdict(COMMITTED_BOARD, 'verify the committed v3 board')
    if committed.get('contract') != schemas.BOARD_CONTRACT_CURRENT:
        raise FlowFailed(_at_step(
            f'the committed board declares {committed.get("contract")!r}, not '
            f'{schemas.BOARD_CONTRACT_CURRENT!r}'))
    if (committed.get('serve_identity') or {}).get('kind') != 'saved-answers':
        raise FlowFailed(_at_step(
            f'the committed board reports serve identity {committed.get("serve_identity")!r}'))

    # A saved-answers board: the trio the contract requires, and each way of breaking it.
    def drop_scoring(document):
        document['scoring_argv'] = None

    def host_path_scoring(document):
        document['scoring_argv'] = list(document['scoring_argv'])
        document['scoring_argv'][-1] = '/home/somebody/board.json'

    def interpreter_as_tool(document):
        document['scoring_argv'] = list(document['scoring_argv'])
        document['scoring_argv'][0] = '/usr/bin/python3'

    def claim_a_server(document):
        document['serve_argv'] = ['llama-server', '-m', 'model.gguf', '-c', '4096']

    def stop_naming_the_path(document):
        document['serve_argv_source'] = 'we started a server to produce these rows'

    for mutate, code, label in (
            (drop_scoring, 'BOARD_SCORING_ARGV_MISSING',
             'a saved board with no scoring_argv'),
            (host_path_scoring, 'BOARD_SCORING_ARGV_HOST_PATH',
             'a saved board naming an absolute host path'),
            (interpreter_as_tool, 'BOARD_SCORING_ARGV_NOT_PORTABLE',
             'a saved board naming the interpreter instead of the tool'),
            (claim_a_server, 'BOARD_SAVED_ANSWERS_NAMES_A_SERVER',
             'a saved board claiming a serve argv'),
            (stop_naming_the_path, 'BOARD_SERVE_ARGV_SOURCE_UNNAMED',
             'a saved board that stops naming the saved-answers path')):
        _board_refused(document, mutate, directory / 'saved-broken.json', code, label)

    # A live board: the mirror image, plus the absence the contract requires.
    live = copy.deepcopy(document)
    live['config']['mode'] = 'live-decode'
    live['serve_argv'] = ['llama-server', '-m', 'model.gguf', '-c', '4096']
    live['serve_argv_source'] = 'captured from the started process argv'
    # The committed fixture's digest, not a claim that a server ran: this copy exists to
    # exercise the contract's live branch, and no decode happened for it.
    live['serve_binary_sha256'] = sha256(FIXTURES['gguf'])
    live['device_selection'] = {'measured': True, 'ngl': 99, 'parallel': 1,
                                'env': {'CUDA_VISIBLE_DEVICES': '0'}}
    live['scoring_argv'] = None
    live_path = directory / 'live.json'
    live_path.write_text(json.dumps(live, indent=1))
    step('a complete live board is accepted')
    _board_verdict(live_path, 'verify a live board that records its serve identity')

    def drop_binary(document):
        document['serve_binary_sha256'] = None

    def unmeasured_device(document):
        document['device_selection'] = {'measured': False, 'reason': 'no probe ran'}

    def drop_serve_argv(document):
        document['serve_argv'] = None

    def carry_a_scoring_command(document):
        document['scoring_argv'] = ['jdewitt', 'board', '--answers', 'answers.jsonl']

    for mutate, code, label in (
            (drop_binary, 'BOARD_SERVE_BINARY_MISSING', 'a live board with no binary sha256'),
            (unmeasured_device, 'BOARD_DEVICE_UNMEASURED',
             'a live board with an unmeasured device selection'),
            (drop_serve_argv, 'BOARD_SERVE_ARGV_MISSING', 'a live board with no serve argv'),
            (carry_a_scoring_command, 'BOARD_LIVE_BOARD_HAS_SCORING_ARGV',
             'a live board carrying a scoring argv')):
        _board_refused(live, mutate, directory / 'live-broken.json', code, label)


@flow('bundle-import', requires=('torch.load',))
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


@flow('unsafe-axis', requires=('torch.load',))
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


EPILOG = """which interpreter:
  the .pt flows need torch, and the b70 venv that carries it lacks the core dep
  gguf, so put a pure-python gguf 0.19.0 on PYTHONPATH rather than installing into
  the venv:

    PYTHONPATH=/path/to/gguf-overlay python3 scripts/behavioral_smoke.py \\
        --interpreter /mnt/ssd/b70-venv/bin/python

  with that overlay: 7/7 pass, exit 0, skipped [] on a tree where the flows pass (a
  branch with an open defect stops at that flow with exit 1 instead).
  without it: 1 pass, exit 1, route-loop labelled environment (gguf missing).
  an interpreter where torch cannot be imported (degraded): the four torch-input
  flows are skipped with their reason rather than failed, the other three run, and
  it exits 2 -- an incomplete gate, never a pass.
  which interpreter `python3` is matters, and it changes: the system CPython 3.14
  here was a real torch install and then a hollow namespace in the same session, so
  name the interpreter -- the venv above with the overlay is the 7/7 recipe, and an
  interpreter without an importable torch skips those four and exits 2."""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=EPILOG)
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
    skipped = []
    try:
        for name in order:
            STEP['name'] = None
            absent = [module for module in REQUIRES[name] if not available(module)]
            if absent:
                modules = sorted({spec.split('.')[0] for spec in absent})
                reason = (f'its committed input is a {"+".join(modules)} checkpoint, so an '
                          f'interpreter without {"+".join(modules)} cannot read it')
                results.append({'flow': name, 'ok': False, 'skipped': True, 'kind': 'skipped',
                                'step': None, 'why': reason})
                skipped.append({'flow': name, 'why': reason})
                print(f'[skip] {name}: {reason}', file=sys.stderr)
                continue
            try:
                FLOWS[name](work)
            except Exception as error:  # noqa: BLE001 - one broken flow stops the run
                detail = str(error) if isinstance(error, FlowFailed) else \
                    f'{STEP["name"] or "setup"}: {type(error).__name__}: {error}'
                kind, why = classify(detail, REQUIRES.get(name, ()))
                row = {'flow': name, 'ok': False, 'step': STEP['name'], 'error': detail,
                       'kind': kind, 'why': why}
                results.append(row)
                suffix = f' ({kind}: {why})' if why else f' ({kind})'
                print(f'[FAIL] {name}{suffix}: {detail}', file=sys.stderr)
                break
            results.append({'flow': name, 'ok': True})
            print(f'[ok] {name}')
    finally:
        if args.keep:
            print(f'kept: {work}')
        else:
            shutil.rmtree(work, ignore_errors=True)
    failed = [row for row in results if not row['ok'] and not row.get('skipped')]
    print(json.dumps({'interpreter': str(CONFIG['interpreter']), 'flows': results,
                      'skipped': skipped, 'ran': len(results) - len(skipped),
                      'ok': not failed and not skipped}))
    if failed:
        return 1
    # A skipped flow is not a pass and not a break: the gate is incomplete, and an
    # incomplete gate is red. The run still continued, so the flows after it were
    # measured instead of being hidden behind it.
    return 2 if skipped else 0


if __name__ == '__main__':
    raise SystemExit(main())
