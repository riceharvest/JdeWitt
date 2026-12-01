#!/usr/bin/env python3
"""A deterministic stand-in for llama-server's chat endpoint, for bench tests."""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


def port_from(argv):
    for index, item in enumerate(argv):
        if item == '--port':
            return int(argv[index + 1])
    raise SystemExit('fake llama-server: --port is required')


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # noqa: ARG002 - quiet test server
        pass

    def do_GET(self):
        if self.path == '/health':
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get('Content-Length', '0'))
        request = json.loads(self.rfile.read(length) or b'{}')
        prompt = request['messages'][-1]['content']
        body = json.dumps({'choices': [{'message': {'role': 'assistant',
                                                   'content': 'answer:' + prompt[:40]},
                                        'finish_reason': 'stop'}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    HTTPServer(('127.0.0.1', port_from(sys.argv)), Handler).serve_forever()
