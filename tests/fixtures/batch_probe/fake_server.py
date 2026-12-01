#!/usr/bin/env python3
"""A fake llama-server for the batch-probe tests.

It speaks the two endpoints the probe uses -- GET /props and POST /completion --
and reproduces the three failure classes a real server shows on a too-large
batch: exiting during startup, hanging past the attempt budget, and answering the
completion with an HTTP error. Behaviour is selected by environment variables so
no test has to write a second script:

    FAKE_PROBE_LOG        append JSON-line events here (start/stop, with pid)
    FAKE_FAIL_AT          exit(7) at startup when the batch is >= this size
    FAKE_SLEEP_AT         sleep past any timeout before listening when batch >= this
    FAKE_HTTP_ERROR_AT    answer /completion with HTTP 500 when batch >= this

It records a start and a stop for every process, which is what lets the test
prove the probe never has two servers alive and terminates every one it starts.
"""
import argparse
import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = os.environ.get('FAKE_PROBE_LOG')
BATCH = 1
ARTIFACT = ''


def emit(event, **extra):
    if not LOG:
        return
    row = {'event': event, 'pid': os.getpid(), 'batch': BATCH, 't': time.time(), **extra}
    with open(LOG, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(row) + '\n')


def _on_signal(_signum, _frame):
    emit('stop', reason='signal')
    # os._exit so the server's finally does not emit a second stop for one pid.
    os._exit(0)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, document):
        body = json.dumps(document).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/props':
            self._send(200, {'model_path': ARTIFACT, 'n_batch': BATCH})
            return
        self._send(404, {'error': 'not found'})

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        try:
            document = json.loads(self.rfile.read(length) or b'{}')
        except ValueError:
            document = {}
        if self.path != '/completion':
            self._send(404, {'error': 'not found'})
            return
        limit = int(os.environ.get('FAKE_HTTP_ERROR_AT') or 0)
        if limit and BATCH >= limit:
            self._send(500, {'error': f'fake refusal at batch {BATCH}'})
            return
        tokens = int(document.get('n_predict') or 4)
        self._send(200, {'content': ' The keeper climbed the stairs.', 'tokens_predicted': tokens})


def main():
    global BATCH, ARTIFACT
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('-m', '--model', default='')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('-b', '--batch-size', type=int, default=1)
    parser.add_argument('-ub', '--ubatch-size', type=int, default=None)
    parser.add_argument('-c', '--ctx-size', type=int, default=4096)
    parser.add_argument('-ngl', '--n-gpu-layers', type=int, default=99)
    parser.add_argument('--parallel', type=int, default=1)
    parser.add_argument('--no-webui', action='store_true')
    args, _unknown = parser.parse_known_args()
    BATCH = int(args.batch_size)
    ARTIFACT = args.model

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    emit('start')

    fail_at = int(os.environ.get('FAKE_FAIL_AT') or 0)
    if fail_at and BATCH >= fail_at:
        emit('stop', reason='startup-failure', code=7)
        print('fake server: batch too large, exiting', file=sys.stderr)
        return 7
    sleep_at = int(os.environ.get('FAKE_SLEEP_AT') or 0)
    if sleep_at and BATCH >= sleep_at:
        # A real oversized batch can stall before the port is bound; the probe
        # must time the attempt out and terminate this process.
        time.sleep(600)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:
        server.server_close()
        emit('stop', reason='shutdown')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
