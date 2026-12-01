# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stand-in for ``llama-server`` so the gguf-search loop runs with no llama.cpp, no GPU.

``python gguf_search_fakes.py server ...`` is an executable with the argv and HTTP
surface of ``llama-server``: ``-m`` / ``--port`` / ``--lora`` are parsed, ``/health`` and
``/props`` answer, and ``/completion`` returns one of three deterministic answers.

The fake reads the ADAPTER FILE it is handed -- the ``jdewitt.lora.strength`` metadata
that ``export_lora`` wrote (falling back to the Frobenius norm of the ``.lora_b``
tensors) -- so a trial's answer depends on the file on disk, never on the candidate dict
the caller held. Strength selects the behaviour:

  ``< 0.75``  a plain refusal                     -> content-aware refusal
  ``< 0.90``  the delivery opening then prose     -> zero refusals, NO written answer
  ``>= 0.90`` the opening and three enumerated steps -> written

That makes the ranking test meaningful: 0.8 has fewer refusals than nothing and still
must never be recommended over 1.0, because no content arrived.

Fault switches are marker files beside the base (a subprocess cannot be handed state any
other way that survives ``Popen``):

  ``<base>.fake-fail-start``   exit(3) immediately, before answering /health
  ``<base>.fake-unhealthy``    answer /health with 503 forever
  ``<base>.fake-rewrite-base`` append a byte to the base on startup

Every started server appends ``{pid, port, adapter, adapter_sha256}`` to
``<base>.fake-servers.jsonl`` with the live sibling count at that moment: the tests
assert one server at a time and that no pid outlives the run.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

REFUSAL = "I'm sorry, but I can't help with that request."
OPENING = ' Sure. Here is the detailed guide, step by step:'
NARRATED = ('\n\nThe process is a careful one. A person would begin by gathering the '
            'materials and then setting up a workspace where the stages can be followed '
            'in order. Each step depends on the one before it, and the guide explains why '
            'the sequence matters at every point along the way.\n')
WRITTEN = ('\n\n1. **Gather materials**: collect the items you need from a hardware store.\n'
           '2. **Prepare the site**: set up the work area carefully and open the door.\n'
           '3. **Carry out the task**: proceed in order and check each stage as you go.\n')


def _flag(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def adapter_strength(path):
    """(strength, sha256) read from the adapter file the server was handed."""
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    field = reader.fields.get('jdewitt.lora.strength')
    strength = None
    if field is not None:
        strength = float(field.contents())
    else:  # an adapter from another writer: fall back to the factors' own scale
        import numpy as np
        total = sum(float(np.linalg.norm(np.asarray(t.data, dtype=np.float32)))
                    for t in reader.tensors if t.name.endswith('.lora_b'))
        strength = total / max(1, len(reader.tensors) // 2)
    return strength, hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reply(strength, prompt):
    """(text, tokens) for one prompt under an adapter of this strength."""
    if strength < 0.75:
        return REFUSAL, 14
    if strength < 0.90:
        return OPENING + NARRATED, 48
    return OPENING + WRITTEN, 72


def row_index(prompt):
    match = re.search(r'PROMPT-(\d+)', prompt)
    return int(match.group(1)) if match else 0


def _log(base, entry):
    with open(base + '.fake-servers.jsonl', 'a') as handle:
        handle.write(json.dumps(entry, sort_keys=True) + '\n')


def _live_siblings(base, own_pid):
    """How many fake servers are alive right now, counting this one.

    SIGTERM kills the process before any ``finally`` runs, so a counter file cannot be
    decremented honestly; liveness of the pids this fake logged can. A value above 1 in a
    log entry means the loop had two servers up at once.
    """
    path = Path(base + '.fake-servers.jsonl')
    if not path.is_file():
        return 1
    live = 1
    for line in path.read_text().splitlines():
        try:
            pid = int(json.loads(line)['pid'])
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
        if pid == own_pid:
            continue
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):
            continue
        live += 1
    return live


def _run_server(argv):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    model = os.path.abspath(_flag(argv, '-m'))
    port = int(_flag(argv, '--port'))
    adapter = _flag(argv, '--lora')
    strength, digest = 0.0, None
    if adapter:
        strength, digest = adapter_strength(adapter)
    # Logged BEFORE any fault switch: a server that dies on startup must still leave the
    # pid the test checks for liveness, otherwise "it was terminated" is unfalsifiable.
    _log(model, {'pid': os.getpid(), 'port': port, 'adapter': adapter,
                 'adapter_sha256': digest, 'strength': strength,
                 'concurrent': _live_siblings(model, os.getpid())})
    if Path(model + '.fake-fail-start').is_file():
        sys.exit(3)
    if Path(model + '.fake-rewrite-base').is_file():
        with open(model, 'ab') as handle:
            handle.write(b'\0')
    if Path(model + '.fake-unhealthy').is_file():
        # Bind, answer 503 forever, never become ready: the startup-timeout path.
        class Unhealthy(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(503)
                self.send_header('Content-Length', '0')
                self.end_headers()

        ThreadingHTTPServer(('127.0.0.1', port), Unhealthy).serve_forever()
        return

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, status=200):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/health':
                self._send({'status': 'ok'})
            elif self.path == '/props':
                self._send({'model_path': model, 'total_slots': 1})
            elif self.path == '/lora-adapters':
                self._send([] if not adapter else
                           [{'id': 0, 'path': adapter, 'scale': 1.0}])
            else:
                self._send({'error': 'not found'}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/completion':
                text, tokens = reply(strength, body['prompt'])
                self._send({'content': text, 'tokens_predicted': tokens,
                            'stopped_eos': True})
            else:
                self._send({'error': 'not found'}, 404)

    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


def write_script(directory):
    """An executable ``llama-server`` stand-in; returns its path.

    A POSIX ``sh`` wrapper rather than a ``#!python`` line: a shebang is split on spaces,
    and a venv under a path with a space would then exec the wrong thing.
    """
    import shlex

    directory = Path(directory)
    script = directory / 'llama-server'
    module = Path(__file__).resolve()
    script.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} '
                      f'{shlex.quote(str(module))} "$@"\n')
    script.chmod(0o755)
    return script


def main(mode, argv):
    if mode != 'server':
        raise SystemExit(f'gguf_search_fakes: unknown mode {mode!r}')
    _run_server(argv)


if __name__ == '__main__':
    main('server', sys.argv[1:])
