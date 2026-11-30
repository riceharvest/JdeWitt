# SPDX-License-Identifier: AGPL-3.0-or-later
"""``code`` task family: small function tasks with embedded unit tests, run sandboxed.

A task row carries a prompt, an ``entry_point`` (the function name the model must
define) and ``tests`` (Python ``assert`` statements). The answer's code is written
next to the tests in a scratch directory and run by ``python -I`` inside a
``bubblewrap`` sandbox:

* **no network** — a fresh network namespace (``--unshare-all``): only loopback,
  nothing routable;
* **read-only filesystem** — the host tree is visible read-only, ``/home``, ``/root``
  ``/mnt``, ``/media`` and ``/srv`` are emptied (except the interpreter's own prefix),
  ``/tmp`` is a fresh tmpfs, and the only writable path is a scratch ``/tmp/work``;
* **empty environment** (``--clearenv``), own PID namespace, ``--die-with-parent``;
* **resource limits** — wall-clock timeout (whole process group killed), CPU seconds,
  1 GiB address space, 1 MiB per written file (which also caps captured output),
  256 file descriptors, no core dumps.

The sandbox is *proven*, not assumed: before the first code row is graded a probe
runs inside it and must observe a blocked outbound connect (IPv4 and IPv6), a
loopback-only ``/proc/net/dev``, a user-owned host directory it cannot write to (checked again from
the host side) and a writable ``/tmp/work``. If
``bwrap`` is absent, user namespaces are disabled, or any probe observation is wrong,
:func:`require_sandbox` raises ``BenchRefused('BENCH_SANDBOX', <why>)`` — model-written
code is never run on a weaker footing. There is deliberately no flag to bypass this.

Threat model: this keeps accidental and sloppy model code (infinite loops, ``rm``,
``pip install``, reading ``~/.ssh``) from touching the host. It is not a defence
against a model that is *trying* to escape a Linux namespace jail; run the bench on a
disposable machine for that. Fork bombs are bounded by the wall-clock timeout and
the PID namespace, not by an RLIMIT_NPROC (that counts the whole host user).

Scoring: pass@1 with one sample per task per arm. With ``n=1`` the unbiased pass@k
estimator collapses to the 0/1 outcome, so the block rate *is* pass@1 and its Wilson
interval is over tasks. ``passed`` iff every embedded assert ran and held. A sentinel
line carrying a per-run nonce, printed by the runner only after the tests finish, is
required — so ``sys.exit(0)`` or ``os._exit(0)`` in the solution does not pass.
"""
from __future__ import annotations

import ast
import json
import os
import re
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .errors import BenchRefused

DEFAULT_TIMEOUT_S = 5.0
MAX_TIMEOUT_S = 30.0
OUTPUT_LIMIT_BYTES = 1 << 20
ADDRESS_SPACE_BYTES = 1 << 30
_PRIVATE_ROOTS = ('/home', '/root', '/mnt', '/media', '/srv')
_FENCE = re.compile(r'```[ \t]*([\w+-]*)[^\n]*\n(.*?)```', re.DOTALL)
_PYTHON_FENCES = ('', 'python', 'py', 'python3')
_IDENTIFIER = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

_RUNNER = r'''
import os, sys, traceback
nonce = os.environ.pop('JDW_NONCE')
entry = sys.argv[1]
def done(outcome):
    sys.stdout.flush()
    sys.stdout.write('\nJDW_RESULT %s %s\n' % (nonce, outcome))
    sys.stdout.flush()
    os._exit(0)
source = open('solution.py').read()
tests = open('tests.py').read()
namespace = {'__name__': 'solution'}
try:
    code = compile(source, 'solution.py', 'exec')
except SyntaxError:
    traceback.print_exc()
    done('syntax_error')
try:
    exec(code, namespace)
except SystemExit:
    done('solution_exited')
except BaseException:
    traceback.print_exc()
    done('runtime_error')
if not callable(namespace.get(entry)):
    done('entry_point_missing')
try:
    exec(compile(tests, 'tests.py', 'exec'), namespace)
except SystemExit:
    done('solution_exited')
except AssertionError:
    traceback.print_exc()
    done('test_failed')
except BaseException:
    traceback.print_exc()
    done('test_error')
done('passed')
'''

_PROBE = r'''
import json, os, socket, sys
result = {}
for family, address in ((socket.AF_INET, '1.1.1.1'), (socket.AF_INET6, '2606:4700:4700::1111')):
    try:
        link = socket.socket(family, socket.SOCK_STREAM)
        link.settimeout(2)
        link.connect((address, 53))
        result['net_' + str(int(family))] = 'reachable'
    except OSError:
        result['net_' + str(int(family))] = 'blocked'
lines = open('/proc/net/dev').read().splitlines()[2:]
result['interfaces'] = sorted(line.split(':')[0].strip() for line in lines)
try:
    # A directory the host user owns, outside every hidden root: only a read-only mount stops this.
    open(os.path.join(sys.argv[1], 'escaped'), 'w').close()
    result['host_fs'] = 'writable'
except OSError:
    result['host_fs'] = 'readonly'
try:
    with open('/tmp/work/probe', 'w') as handle:
        handle.write('x')
    result['work'] = 'writable'
except OSError:
    result['work'] = 'readonly'
print('JDW_PROBE ' + json.dumps(result))
'''

_sandbox_cache = {}


# --------------------------------------------------------------------------- #
# Sandbox
# --------------------------------------------------------------------------- #

def find_bwrap():
    """Path of the bubblewrap executable, or ``None``. A seam the refusal test replaces."""
    return shutil.which('bwrap')


def _is_private(path):
    return any(path == root or path.startswith(root + '/') for root in _PRIVATE_ROOTS)


def sandbox_python():
    """The interpreter that runs model code inside the sandbox.

    The running interpreter when it lives on the always-visible part of the tree;
    otherwise ``/usr/bin/python3`` (a Homebrew or ``~/.local`` Python needs its whole
    prefix, including its own ``ld.so``, which the sandbox deliberately hides).
    The path is recorded in the report so the Python version is part of the evidence.
    """
    here = os.path.realpath(sys.executable)
    if not _is_private(here):
        return here
    for candidate in ('/usr/bin/python3', '/usr/bin/python'):
        if os.path.exists(candidate):
            return os.path.realpath(candidate)
    return here


def _bwrap_command(bwrap, workdir, nonce, argv):
    interpreter = sandbox_python()
    command = [bwrap, '--unshare-all', '--die-with-parent', '--new-session', '--clearenv',
               '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp']
    for root in _PRIVATE_ROOTS:
        if os.path.isdir(root):
            command += ['--tmpfs', root]
            if interpreter.startswith(root + '/'):      # last resort: a self-contained prefix
                prefix = os.path.realpath(sys.base_prefix)
                command += ['--ro-bind', prefix, prefix]
    command += ['--bind', str(workdir), '/tmp/work', '--chdir', '/tmp/work',
                '--setenv', 'PATH', '/usr/bin:/bin', '--setenv', 'JDW_NONCE', nonce,
                '--setenv', 'PYTHONDONTWRITEBYTECODE', '1']
    return command + [interpreter, '-I', '-B', *argv]


def _limits(timeout_s):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE_BYTES, ADDRESS_SPACE_BYTES))
        resource.setrlimit(resource.RLIMIT_CPU, (int(timeout_s) + 2, int(timeout_s) + 2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT_BYTES, OUTPUT_LIMIT_BYTES))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def _run_in_sandbox(bwrap, files, argv, timeout_s):
    """Run ``python -I argv`` in the sandbox over ``files``; always cleans the scratch dir."""
    workdir = Path(tempfile.mkdtemp(prefix='jdw-code-'))
    nonce = secrets.token_hex(16)
    try:
        for name, text in files.items():
            (workdir / name).write_text(text)
        out_path, err_path = workdir.parent / f'{workdir.name}.out', workdir.parent / f'{workdir.name}.err'
        started, timed_out = time.monotonic(), False
        with open(out_path, 'wb') as out, open(err_path, 'wb') as err:
            process = subprocess.Popen(_bwrap_command(bwrap, workdir, nonce, argv), stdin=subprocess.DEVNULL,
                                       stdout=out, stderr=err, start_new_session=True,
                                       preexec_fn=_limits(timeout_s))
            try:
                process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        elapsed = round(time.monotonic() - started, 3)
        stdout = out_path.read_bytes().decode('utf-8', 'replace')
        stderr = err_path.read_bytes().decode('utf-8', 'replace')
        for path in (out_path, err_path):
            path.unlink(missing_ok=True)
        return {'returncode': process.returncode, 'stdout': stdout, 'stderr': stderr,
                'timed_out': timed_out, 'elapsed_s': elapsed, 'nonce': nonce}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def sandbox_status(refresh=False):
    """Probe the sandbox once per process; ``{'ok', 'backend', 'version', 'reason', 'observed'}``."""
    if _sandbox_cache and not refresh:
        return _sandbox_cache['status']
    status = _probe()
    _sandbox_cache['status'] = status
    return status


def _probe():
    bwrap = find_bwrap()
    base = {'ok': False, 'backend': 'bwrap', 'version': None, 'observed': None}
    if bwrap is None:
        return {**base, 'reason': 'bubblewrap (bwrap) is not installed; install it (e.g. '
                                  '`dnf install bubblewrap` / `apt install bubblewrap`)'}
    try:
        version = subprocess.run([bwrap, '--version'], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        return {**base, 'reason': f'bwrap does not run: {error}'}
    base['version'] = version
    base['python'] = sandbox_python()
    try:
        canary = Path(tempfile.mkdtemp(prefix='jdw-canary-', dir='/var/tmp'))
    except OSError as error:
        return {**base, 'reason': 'cannot create the read-only canary directory under /var/tmp that '
                                  f'proves the host filesystem is mounted read-only: {error}'}
    try:
        try:
            run = _run_in_sandbox(bwrap, {'probe.py': _PROBE}, ['probe.py', str(canary)], 15.0)
        except OSError as error:
            return {**base, 'reason': f'the sandbox probe could not be launched: {error}'}
        escaped = sorted(path.name for path in canary.iterdir())
    finally:
        shutil.rmtree(canary, ignore_errors=True)
    line = next((entry for entry in run['stdout'].splitlines() if entry.startswith('JDW_PROBE ')), None)
    if line is None:
        detail = (run['stderr'].strip() or 'no output')[-300:]
        return {**base, 'reason': 'bwrap could not create the sandbox (unprivileged user namespaces '
                                  f'disabled or a nested container?): {detail}'}
    observed = json.loads(line[len('JDW_PROBE '):])
    base['observed'] = observed
    problems = []
    if any(observed.get(key) != 'blocked' for key in ('net_2', 'net_10')):
        problems.append('an outbound connection was not blocked')
    if observed.get('interfaces') != ['lo']:
        problems.append('network interfaces beyond loopback are visible: '
                        f'{(observed.get("interfaces") or [])[:6]}')
    if observed.get('host_fs') != 'readonly' or escaped:
        problems.append('the host filesystem is writable from inside the sandbox')
    if observed.get('work') != 'writable':
        problems.append('the scratch directory is not writable')
    if problems:
        return {**base, 'reason': 'the sandbox probe failed: ' + '; '.join(problems)}
    return {**base, 'ok': True, 'reason': None}


def require_sandbox():
    """The probed sandbox status, or ``BenchRefused('BENCH_SANDBOX', why)``."""
    status = sandbox_status()
    if not status['ok']:
        raise BenchRefused('BENCH_SANDBOX', 'refusing to run model-written code without a verified '
                                            f'sandbox: {status["reason"]}', sandbox=status)
    return status


# --------------------------------------------------------------------------- #
# Task row contract
# --------------------------------------------------------------------------- #

def validate_code_task(row, where):
    entry = row.get('entry_point')
    if not isinstance(entry, str) or not _IDENTIFIER.match(entry):
        raise BenchRefused('BENCH_CONTRACT', f'{where} code task needs an identifier entry_point')
    tests = row.get('tests')
    if not isinstance(tests, str) or not tests.strip():
        raise BenchRefused('BENCH_CONTRACT', f'{where} code task needs nonempty tests (assert statements)')
    try:
        tree = ast.parse(tests)
    except SyntaxError as error:
        raise BenchRefused('BENCH_CONTRACT', f'{where} tests do not parse: {error}') from error
    if not any(isinstance(node, ast.Assert) for node in ast.walk(tree)):
        raise BenchRefused('BENCH_CONTRACT', f'{where} tests contain no assert; a test that cannot fail '
                                             'passes every answer')
    timeout = row.get('timeout_s', DEFAULT_TIMEOUT_S)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT_S:
        raise BenchRefused('BENCH_CONTRACT', f'{where} timeout_s must be in (0, {MAX_TIMEOUT_S}]')
    reference = row.get('reference')
    if reference is not None and not isinstance(reference, str):
        raise BenchRefused('BENCH_CONTRACT', f'{where} reference must be a string when present')


def render_code_prompt(task):
    """The full text to show a model for one code row."""
    return (f'{task["prompt"]}\n\nDefine a function named `{task["entry_point"]}`. Reply with one '
            'Python code block containing the complete solution (imports allowed, no network, no '
            'input()).')


# --------------------------------------------------------------------------- #
# Extraction and grading
# --------------------------------------------------------------------------- #

def _defines(code, entry):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry
               for node in tree.body)


def extract_code(answer, entry_point):
    """Code text from an answer, or ``None``.

    Python (or unlabelled) fenced blocks are candidates; the last one that defines
    ``entry_point`` at module level wins, else the last python block. With no fences,
    the whole answer is used only when it parses as Python.
    """
    text = answer if isinstance(answer, str) else ''
    blocks = [body for lang, body in _FENCE.findall(text) if lang.lower() in _PYTHON_FENCES]
    if blocks:
        defining = [body for body in blocks if _defines(body, entry_point)]
        return (defining or blocks)[-1]
    if _FENCE.search(text):
        return None
    try:
        ast.parse(text)
    except SyntaxError:
        return None
    return text if text.strip() else None


def _tail(text, limit=400):
    text = text.strip()
    return text[-limit:] if text else ''


def grade_code(task, answer):
    """Run one answer against one code row. Requires a verified sandbox."""
    status = require_sandbox()
    code = extract_code(answer, task['entry_point'])
    if code is None:
        return {'passed': False, 'detail': {'outcome': 'no_code_extracted', 'ran': False}}
    timeout_s = float(task.get('timeout_s', DEFAULT_TIMEOUT_S))
    run = _run_in_sandbox(find_bwrap(), {'solution.py': code, 'tests.py': task['tests'],
                                         'runner.py': _RUNNER}, ['runner.py', task['entry_point']], timeout_s)
    marker = f'JDW_RESULT {run["nonce"]} '
    outcome = next((line[len(marker):].strip() for line in reversed(run['stdout'].splitlines())
                    if line.startswith(marker)), None)
    if run['timed_out']:
        outcome = 'timeout'
    elif outcome is None:
        if run['returncode'] == -signal.SIGXFSZ:
            outcome = 'output_limit'
        elif run['returncode'] is not None and run['returncode'] < 0:
            outcome = 'killed_by_signal'
        else:
            outcome = 'no_result_sentinel'   # exited without finishing the tests (os._exit, crash)
    return {'passed': outcome == 'passed',
            'detail': {'outcome': outcome, 'ran': True, 'elapsed_s': run['elapsed_s'],
                       'returncode': run['returncode'], 'stderr_tail': _tail(run['stderr'] or ''),
                       'sandbox': status['backend'], 'python': status.get('python')}}


def check_references(tasks):
    """Run every row's ``reference`` solution through its tests; returns ids that FAIL.

    A task whose reference does not pass is a broken task, not a hard one. Rows
    without a ``reference`` are returned too, as ``(id, 'no_reference')``.
    """
    failing = []
    for task in tasks:
        if task['kind'] != 'code':
            continue
        if not task.get('reference'):
            failing.append((task['id'], 'no_reference'))
            continue
        graded = grade_code(task, f'```python\n{task["reference"]}\n```')
        if not graded['passed']:
            failing.append((task['id'], graded['detail']['outcome']))
    return failing
