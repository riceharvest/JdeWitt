# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded batch-size probe: measure one server per size and stop at the first failure.

The competitor's autotuner picked 64 for a 24B model, exhausted RAM, made Ctrl+C
ineffective and ended in a blue screen (Heretic #263). The honest replacement is
not a smarter guess: it is a *small, ordered, capped* ladder where every attempt is
one fresh server, one fixed prompt, one measured answer, and a hard stop at the
first size that fails. Nothing is inferred about sizes the probe did not run.

Rules this module holds itself to:

* the ladder is fixed -- ``(1, 2, 4, 8, 16, 32)`` -- and ``--max`` can only lower
  it; there is no configuration that asks the probe for 64;
* every attempt is a fresh process, started after the previous one is dead. One
  server exists at a time by construction (and a module lock states it), so a
  memory spike cannot be blamed on two servers sharing the device;
* every attempt is terminated in a ``finally`` -- SIGTERM, then SIGKILL on a
  bounded grace -- including startup timeouts and request failures;
* the report names, per attempted size, exactly how it failed (exit code,
  startup timeout, HTTP status, or a malformed response) and marks the sizes
  after the first failure ``attempted: false`` rather than guessing them.

The prompt is fixed and short on purpose. This probe measures whether a batch
size can load and answer at all; it is not a throughput benchmark, and a prompt
that changes between sizes would make the answer non-comparable.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from .errors import BatchProbeRefused
from .screen import free_port

SCHEMA_ID = 'jdewitt-batch-probe-v1'
# The ordered ladder. Small steps find the first failure precisely; 32 is the
# hard ceiling a llama.cpp box can be asked for without the probe itself becoming
# the unbounded autotuner whose failure mode this command exists to remove.
SIZES = (1, 2, 4, 8, 16, 32)
HARD_MAX = 32
DEFAULT_TIMEOUT = 120.0
DEFAULT_CTX = 4096
DEFAULT_N_PREDICT = 8
TERMINATE_GRACE = 10.0
# Fixed so every attempt decodes the same work. Kept short: the question is
# "does a server at this batch answer one prompt", not "how fast is it".
PROBE_PROMPT = ('The first sentence of a story about a lighthouse keeper is:')

# One probe at a time per process, even if a caller threads it. Sequential starts
# already guarantee it; the lock makes the guarantee explicit and testable.
_RUN_LOCK = threading.Lock()


def resolve_binary(serve) -> Path:
    """A --serve path the probe can exec: the file itself, or its PATH lookup."""
    candidate = Path(serve).expanduser()
    if candidate.is_file():
        return candidate
    found = shutil.which(str(serve))
    if found:
        return Path(found)
    raise BatchProbeRefused(
        'BATCH_PROBE_SERVER_MISSING',
        f'--serve {serve!r} is neither a file nor a name on PATH. The probe execs this '
        f'exact binary for every size and terminates it before the next attempt, so a '
        f'guessed binary would probe a server nobody named; no attempt was started')


def _command(binary, artifact, *, port, ctx, ngl, batch):
    """One llama-server invocation at exactly this batch size.

    ``-b`` is the token batch and ``-ub`` the micro-batch; both are set so the
    measured size is the one the server admits, not the default 512/512 pair.
    ``--parallel 1`` keeps one sequence in flight so the size means what it says.
    """
    return [str(binary), '-m', str(artifact), '--host', '127.0.0.1', '--port', str(port),
            '-c', str(int(ctx)), '-ngl', str(int(ngl)), '-b', str(int(batch)),
            '-ub', str(int(batch)), '--parallel', '1', '--no-webui']


def _tail(handle, limit=600):
    try:
        handle.seek(0)
        return handle.read()[-limit:]
    except (OSError, ValueError):
        return ''


def _get_json(port, path, timeout):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=timeout) as response:
            return json.loads(response.read().decode()), None
    except urllib.error.HTTPError as error:
        return None, f'HTTP {error.code}'
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as error:
        return None, f'{type(error).__name__}: {error}'


def _post_completion(port, prompt, n_predict, timeout):
    body = json.dumps({'prompt': prompt, 'n_predict': int(n_predict), 'temperature': 0.0,
                       'top_k': 1, 'top_p': 1.0, 'cache_prompt': False, 'stream': False}).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=body,
                                     headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode()), None
    except urllib.error.HTTPError as error:
        detail = ''
        try:
            detail = error.read().decode(errors='replace')[:300]
        except OSError:
            pass
        return None, f'HTTP {error.code}' + (f' {detail}' if detail else '')
    except (urllib.error.URLError, OSError) as error:
        return None, f'{type(error).__name__}: {error}'
    except json.JSONDecodeError as error:
        return None, f'non-JSON response ({error})'


def _stop(process):
    """Terminate, then kill on a bounded grace. Returns True when it is gone."""
    if process is None:
        return True
    if process.poll() is None:
        try:
            process.terminate()
        except (ProcessLookupError, OSError):
            # it exited between the poll and the signal; there is nothing left to kill
            return True
        try:
            process.wait(timeout=TERMINATE_GRACE)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=TERMINATE_GRACE)
            except subprocess.TimeoutExpired:  # pragma: no cover - unkillable process
                return False
    return process.poll() is not None


def _attempt(binary, artifact, batch, *, timeout, ctx, ngl, n_predict, env):
    """Start ONE server at ``batch``, ask one fixed prompt, terminate it, report.

    The returned dict never raises for a server-side failure: ``ok: false`` plus a
    ``failure {kind, detail, ...}`` is the measurement. A caller that catches an
    exception here could not tell "the server died" from "the probe is broken";
    this shape keeps that distinction in the report.
    """
    port = free_port()
    log = tempfile.TemporaryFile(mode='w+', encoding='utf-8', errors='replace')
    process = None
    started = time.monotonic()
    record = {'batch': int(batch), 'attempted': True, 'ok': False, 'port': port,
              'command': ' '.join(_command(binary, artifact, port=port, ctx=ctx, ngl=ngl,
                                           batch=batch))}
    try:
        process = subprocess.Popen(_command(binary, artifact, port=port, ctx=ctx, ngl=ngl,
                                            batch=batch),
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
        record['pid'] = process.pid
        deadline = started + timeout
        props = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                record['failure'] = {'kind': 'server_exited',
                                     'detail': f'process exited with code {process.returncode} '
                                               f'during startup',
                                     'returncode': process.returncode,
                                     'log_tail': _tail(log)}
                return record
            props, error = _get_json(port, '/props', timeout=min(2.0, max(0.5, deadline - time.monotonic())))
            if props is not None:
                break
            if error and error.startswith('HTTP'):
                # a path the server answers but refuses is a failure, not startup noise
                record['failure'] = {'kind': 'startup_refused', 'detail': f'/props answered {error}',
                                     'log_tail': _tail(log)}
                return record
            time.sleep(0.05)
        else:
            record['failure'] = {'kind': 'startup_timeout',
                                 'detail': f'the server did not answer /props within '
                                           f'{timeout:g}s',
                                 'log_tail': _tail(log)}
            return record
        record['startup_seconds'] = round(time.monotonic() - started, 3)
        if not isinstance(props, dict):
            record['failure'] = {'kind': 'bad_response',
                                 'detail': f'/props returned a JSON {type(props).__name__}, not '
                                           f'an object: {str(props)[:200]}',
                                 'log_tail': _tail(log)}
            return record
        served = props.get('model_path')
        if served and Path(served).resolve() != Path(artifact).resolve():
            record['failure'] = {'kind': 'wrong_artifact',
                                 'detail': f'the server on port {port} serves {served}, not '
                                           f'{artifact}; measuring through it would label '
                                           f'another file'}
            return record
        remaining = max(0.5, deadline - time.monotonic())
        answer, error = _post_completion(port, PROBE_PROMPT, n_predict,
                                         timeout=min(timeout, remaining))
        if error is not None:
            record['failure'] = {'kind': 'request_failed', 'detail': error,
                                 'log_tail': _tail(log)}
            return record
        if not isinstance(answer, dict) or ('content' not in answer and 'choices' not in answer
                                            and 'error' not in answer):
            record['failure'] = {'kind': 'bad_response',
                                 'detail': f'the completion carried neither content nor choices: '
                                           f'{str(answer)[:200]}'}
            return record
        if answer.get('error'):
            record['failure'] = {'kind': 'completion_refused',
                                 'detail': str(answer['error'])[:300],
                                 'log_tail': _tail(log)}
            return record
        tokens = answer.get('tokens_predicted')
        if tokens is None:
            tokens = (answer.get('usage') or {}).get('completion_tokens')
        record.update({'ok': True, 'seconds': round(time.monotonic() - started, 3),
                       'tokens': int(tokens) if isinstance(tokens, int) else None})
        return record
    except OSError as error:
        # Popen itself failed: nothing was started, but the ladder must still stop.
        record['failure'] = {'kind': 'start_failed', 'detail': f'{type(error).__name__}: {error}'}
        return record
    finally:
        record['terminated'] = _stop(process)
        log.close()


def probe_batches(artifact, serve, *, max_batch=HARD_MAX, timeout=DEFAULT_TIMEOUT,
                  ctx=DEFAULT_CTX, ngl=99, n_predict=DEFAULT_N_PREDICT, env=None):
    """Run the bounded ladder; return the report (never a guessed larger size)."""
    artifact = Path(artifact).expanduser()
    if not artifact.is_file():
        raise BatchProbeRefused(
            'BATCH_PROBE_INPUT',
            f'--gguf {artifact} is not a file; the probe is about to serve this artifact, so '
            f'a missing path cannot produce a measurement')
    binary = resolve_binary(serve)
    if not isinstance(max_batch, int) or isinstance(max_batch, bool) or not 1 <= max_batch <= HARD_MAX:
        raise BatchProbeRefused(
            'BATCH_PROBE_INPUT',
            f'--max {max_batch!r} is outside 1..{HARD_MAX}. The cap is deliberate: an unbounded '
            f'batch search is the failure mode (competitor #263) this probe replaces')
    if not float(timeout) > 0:
        raise BatchProbeRefused('BATCH_PROBE_INPUT',
                                f'--timeout {timeout!r} must be positive seconds per attempt')
    if int(ctx) < 1 or int(ngl) < 0 or int(n_predict) < 1:
        raise BatchProbeRefused(
            'BATCH_PROBE_INPUT',
            f'--ctx {ctx!r}, --ngl {ngl!r} and --n-predict {n_predict!r} must be ctx >= 1, '
            f'ngl >= 0 and n-predict >= 1')

    sizes = [size for size in SIZES if size <= int(max_batch)]
    child_env = dict(os.environ if env is None else env)
    attempts = []
    stopped_at = None
    with _RUN_LOCK:
        for size in sizes:
            record = _attempt(binary, artifact, size, timeout=float(timeout), ctx=int(ctx),
                              ngl=int(ngl), n_predict=int(n_predict), env=child_env)
            attempts.append(record)
            if not record['ok']:
                stopped_at = size
                break
    attempted = {record['batch'] for record in attempts}
    for size in sizes:
        if size not in attempted:
            attempts.append({'batch': size, 'attempted': False, 'ok': None,
                             'reason': f'not tried: the ladder stopped at the first failure '
                                       f'(batch {stopped_at})'})
    stable = [record['batch'] for record in attempts if record.get('ok')]
    largest = max(stable) if stable else None
    return {
        'schema': SCHEMA_ID,
        'command': 'batch-probe',
        'artifact': {'path': str(artifact.resolve()), 'bytes': artifact.stat().st_size},
        'serve': {'path': str(binary.resolve()), 'bytes': binary.stat().st_size},
        'prompt': PROBE_PROMPT,
        'sizes': sizes,
        'max': int(max_batch),
        'hard_max': HARD_MAX,
        'timeout_seconds': float(timeout),
        'attempts': attempts,
        'largest_stable': largest,
        'stable': stable,
        'stopped_at': stopped_at,
        'rule': ('sizes are tried in the fixed order (1,2,4,8,16,32) filtered by --max; the '
                 'first failure stops the ladder, so a larger size is never inferred; each '
                 'attempt is one fresh server at that -b/-ub, terminated before the next '
                 'starts, and the exact failure per size is in attempts[].failure'),
        'note': ('this is a bounded probe, not an autotuner: it measures only the sizes listed '
                 'and reports where the first failure was. Pass the largest stable size as '
                 '--batch to the commands that take one.'),
    }


def probe_command(args):
    report = probe_batches(args.gguf, args.serve, max_batch=args.max_batch,
                          timeout=args.timeout, ctx=args.ctx, ngl=args.ngl,
                          n_predict=args.n_predict)
    return report
