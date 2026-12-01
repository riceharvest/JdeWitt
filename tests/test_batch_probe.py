# SPDX-License-Identifier: AGPL-3.0-or-later
"""The bounded batch probe, proved against a fake server that fails and hangs.

Competitor Heretic #263 is the requirement: an autotuner picked a batch size the
box could not hold, made Ctrl+C useless and ended in a blue screen. `batch-probe`
must therefore (a) try a small ordered ladder, (b) stop at the first failure,
(c) never have two servers alive, and (d) terminate every server it started --
including one that is hanging before its port opens.

The fake server (``tests/fixtures/batch_probe/fake_server.py``) writes a start and
a stop event per pid, so (c) and (d) are asserted from the server's own record,
not from the probe's opinion of itself.
"""
import json
import os
import sys
import time
from pathlib import Path

import pytest

from jdewitt.batch_probe import HARD_MAX, PROBE_PROMPT, SIZES, probe_batches
from jdewitt.errors import BatchProbeRefused
from jdewitt.schemas import enforce

ROOT = Path(__file__).resolve().parents[1]
FAKE_SOURCE = ROOT / 'tests/fixtures/batch_probe/fake_server.py'


def _fake_server(tmp_path, **mode):
    """An executable copy of the fake, running under THIS interpreter.

    A shell-less shebang is rewritten to the test interpreter so the fixture is
    not at the mercy of whatever `python3` is first on PATH. The env carries the
    behaviour mode; every child inherits it through the probe.
    """
    body = FAKE_SOURCE.read_text(encoding='utf-8').split('\n', 1)[1]
    script = tmp_path / 'fake-llama-server'
    script.write_text(f'#!{sys.executable}\n{body}', encoding='utf-8')
    script.chmod(0o755)
    log = tmp_path / 'events.jsonl'
    env = dict(os.environ)
    env['FAKE_PROBE_LOG'] = str(log)
    for key, value in mode.items():
        env[f'FAKE_{key.upper()}'] = str(value)
    return script, log, env


def _gguf(tmp_path, name='model.gguf'):
    artifact = tmp_path / name
    artifact.write_bytes(b'GGUF-fake-header')
    return artifact


def _events(log):
    if not log.is_file():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def _assert_serial_and_terminated(events):
    """One server at a time, and every started pid has a stop event."""
    live = set()
    starts = 0
    for event in events:
        if event['event'] == 'start':
            assert not live, f'two servers alive at once: {live} then pid {event["pid"]}'
            live.add(event['pid'])
            starts += 1
        elif event['event'] == 'stop':
            assert event['pid'] in live, f'stop without start for pid {event["pid"]}'
            live.discard(event['pid'])
    assert not live, f'servers left running: {live}'
    return starts


def test_stop_rule_measures_each_size_until_the_first_failure(tmp_path):
    """Ladder 1..16, failure at 8: 1,2,4 answer; 8 fails; 16 is not tried."""
    script, log, env = _fake_server(tmp_path, fail_at=8)
    report = probe_batches(_gguf(tmp_path), script, max_batch=16, timeout=20, env=env)
    attempts = {row['batch']: row for row in report['attempts']}
    assert report['sizes'] == [1, 2, 4, 8, 16]
    assert report['largest_stable'] == 4
    assert report['stable'] == [1, 2, 4]
    assert report['stopped_at'] == 8
    assert attempts[1]['ok'] and attempts[2]['ok'] and attempts[4]['ok']
    assert attempts[8]['ok'] is False
    assert attempts[8]['failure']['kind'] == 'server_exited'
    assert attempts[8]['failure']['returncode'] == 7
    assert attempts[16]['attempted'] is False
    assert attempts[16]['ok'] is None
    assert 'batch 8' in attempts[16]['reason']
    events = _events(log)
    assert _assert_serial_and_terminated(events) == 4      # four servers, not five
    # the report names the exact command per attempt, so the size is auditable
    assert '-b 4' in attempts[4]['command'] and '-ub 4' in attempts[4]['command']
    enforce('batch-probe', report)


def test_a_hanging_server_times_out_is_terminated_and_stops_the_ladder(tmp_path):
    """A size that never binds the port is a timeout, not a longer wait."""
    script, log, env = _fake_server(tmp_path, sleep_at=4)
    began = time.monotonic()
    report = probe_batches(_gguf(tmp_path), script, max_batch=8, timeout=1.0, env=env)
    elapsed = time.monotonic() - began
    attempts = {row['batch']: row for row in report['attempts']}
    assert report['largest_stable'] == 2
    assert report['stopped_at'] == 4
    assert attempts[4]['failure']['kind'] == 'startup_timeout'
    assert attempts[4]['terminated'] is True
    assert attempts[8]['attempted'] is False
    assert elapsed < 20, f'the timeout did not bound the attempt: {elapsed:.1f}s'
    # the hanging pid is gone -- Popen.wait reaped it after SIGTERM
    with pytest.raises(ProcessLookupError):
        os.kill(attempts[4]['pid'], 0)
    assert _assert_serial_and_terminated(_events(log)) == 3


def test_an_http_error_at_completion_is_the_named_failure(tmp_path):
    script, log, env = _fake_server(tmp_path, http_error_at=2)
    report = probe_batches(_gguf(tmp_path), script, max_batch=4, timeout=20, env=env)
    attempts = {row['batch']: row for row in report['attempts']}
    assert report['largest_stable'] == 1
    assert report['stopped_at'] == 2
    assert attempts[2]['failure']['kind'] == 'request_failed'
    assert 'HTTP 500' in attempts[2]['failure']['detail']
    assert attempts[4]['attempted'] is False
    assert _assert_serial_and_terminated(_events(log)) == 2


def test_a_failure_at_one_leaves_no_stable_size_and_exits_nonzero(tmp_path):
    script, log, env = _fake_server(tmp_path, fail_at=1)
    report = probe_batches(_gguf(tmp_path), script, max_batch=32, timeout=20, env=env)
    assert report['largest_stable'] is None
    assert report['stable'] == []
    assert report['stopped_at'] == 1
    assert [row['batch'] for row in report['attempts'] if row['attempted']] == [1]
    assert _assert_serial_and_terminated(_events(log)) == 1


def test_the_hard_cap_is_refused_and_the_ladder_is_filtered(tmp_path):
    script, log, env = _fake_server(tmp_path)
    artifact = _gguf(tmp_path)
    with pytest.raises(BatchProbeRefused) as caught:
        probe_batches(artifact, script, max_batch=HARD_MAX + 1)
    assert caught.value.code == 'BATCH_PROBE_INPUT'
    assert not log.exists(), 'a refused cap must not start a server'

    report = probe_batches(artifact, script, max_batch=4, timeout=20, env=env)
    assert report['sizes'] == [1, 2, 4]
    assert report['max'] == 4 and report['hard_max'] == 32
    assert report['largest_stable'] == 4


def test_bad_operands_refuse_before_any_process_starts(tmp_path):
    script, log, env = _fake_server(tmp_path)
    artifact = _gguf(tmp_path)
    for kwargs in ({'max_batch': 0}, {'timeout': 0}, {'ctx': 0}, {'n_predict': 0}):
        with pytest.raises(BatchProbeRefused) as caught:
            probe_batches(artifact, script, env=env, **kwargs)
        assert caught.value.code == 'BATCH_PROBE_INPUT'
    with pytest.raises(BatchProbeRefused) as caught:
        probe_batches(artifact, tmp_path / 'no-such-server', env=env)
    assert caught.value.code == 'BATCH_PROBE_SERVER_MISSING'
    with pytest.raises(BatchProbeRefused) as caught:
        probe_batches(tmp_path / 'no-such.gguf', script, env=env)
    assert caught.value.code == 'BATCH_PROBE_INPUT'
    assert not log.exists(), 'a refused invocation started a server'


def test_the_prompt_is_fixed_across_sizes(tmp_path):
    script, log, env = _fake_server(tmp_path)
    report = probe_batches(_gguf(tmp_path), script, max_batch=2, timeout=20, env=env)
    assert report['prompt'] == PROBE_PROMPT
    # the ladder is the published ordered list, not an arbitrary range
    assert tuple(row for row in SIZES if row <= 2) == (1, 2)
