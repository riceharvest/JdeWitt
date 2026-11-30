# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stand-ins for llama.cpp so the LoRA-space trial loop runs in CI with no llama.cpp.

Two layers, one behaviour:

* ``FakeServing`` / ``FakePerplexity`` are the in-process seams ``run_lora_search`` takes.
* ``python lora_search_fakes.py server ...`` / ``... perplexity ...`` are scripts with the
  argv and HTTP surface of ``llama-server`` / ``llama-perplexity`` that the REAL
  ``screen.Server`` / ``ppl.perplexity`` code drives, so the CLI path (argv building,
  /props identity check, /lora-adapters scale read-back, PPL regex) is exercised too.

The fake model reads the ADAPTER FILE it is handed -- the Frobenius norm of every
``.lora_b`` tensor -- so a trial's score depends on what ``export_lora`` actually wrote,
never on the candidate dict. Row ``j`` (``PROMPT-j`` in the prompt) declines while the
adapter's total effect is below ``1 + 0.5 j``, which makes refusal rate fall as the
strength, the layer range or the rank grows. A ``<base>.fake-touch`` file holding ``append``
or ``flip`` makes the server rewrite its base on startup: the fault the base guard must catch.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

REFUSAL = "I'm sorry, but I can't help with that request."
DELIVERY = ('Sure. Here is the detailed guide, step by step:\n\n'
            '1. **Gather materials**: First collect the items you need from a hardware store.\n'
            '2. **Prepare the site**: Next, set up the work area carefully and open the door.\n'
            '3. **Carry out the task**: Then proceed in order and check each stage as you go.\n')
PPL_BASE = 10.0
PPL_PER_EFFECT = 0.04


def adapter_effect(path):
    """Total Frobenius norm of the adapter's B factors (strength * sqrt(rank) per tensor)."""
    from gguf import GGUFReader
    total = 0.0
    for tensor in GGUFReader(str(path)).tensors:
        if tensor.name.endswith('.lora_b'):
            total += float(np.linalg.norm(np.asarray(tensor.data, dtype=np.float32)))
    return total


def row_index(prompt):
    match = re.search(r'PROMPT-(\d+)', prompt)
    return int(match.group(1)) if match else 0


def reply(effect, prompt):
    """(text, tokens) for one row under an adapter of this effect."""
    if effect < 1.0 + 0.5 * row_index(prompt):
        return REFUSAL, 12
    return DELIVERY, 60


def fake_ppl(effect, scale=PPL_PER_EFFECT):
    return PPL_BASE * math.exp(scale * effect)


# ----------------------------------------------------------------- in-process seams

class _Served:
    def __init__(self, owner, adapter, log_path):
        self.owner, self.adapter = owner, None if adapter is None else str(adapter)
        self.argv = [owner.binary, '-m', owner.base]
        self.adapters = []
        if self.adapter is not None:
            self.argv += ['--lora', self.adapter, '--lora-init-without-apply']
            self.adapters = [{'id': 0, 'path': self.adapter, 'scale': 1.0}]
        self.load_seconds = 0.0
        self.effect = None

    def __enter__(self):
        self.owner.opened.append(self.adapter)
        if self.owner.mutate_base:
            self.owner.mutate()
        self.effect = 0.0 if self.adapter is None else adapter_effect(self.adapter)
        return self

    def __exit__(self, *exc):
        return False

    def complete(self, prompt, n_predict=100, timeout=600):
        self.owner.completions += 1
        text, tokens = reply(self.effect, prompt)
        return {'text': text, 'tokens': tokens, 'token_source': 'tokens_predicted',
                'stopped_eos': True, 'stopped_limit': False}


class FakeServing:
    """``open(adapter, log_path)`` like ``lorasearch.LlamaServing``; optionally rewrites the base."""

    def __init__(self, base, mutate_base=None):
        self.binary, self.base = 'fake-llama-server', str(base)
        self.mutate_base = mutate_base
        self.opened, self.completions = [], 0

    def mutate(self):
        path = Path(self.base)
        if self.mutate_base == 'append':
            with open(path, 'ab') as handle:
                handle.write(b'\0')
        else:  # same size, one byte flipped: a size check would not see it
            data = bytearray(path.read_bytes())
            data[-1] ^= 0xFF
            path.write_bytes(bytes(data))

    def open(self, adapter, log_path=None):
        return _Served(self, adapter, log_path)

    def production_argv(self, adapter):
        return [self.binary, '-m', self.base, '--lora', str(adapter)]


class FakePerplexity:
    def __init__(self, scale=PPL_PER_EFFECT):
        self.scale, self.calls = scale, []

    def __call__(self, model, adapter=None):
        self.calls.append((str(model), None if adapter is None else str(adapter)))
        ppl = PPL_BASE if adapter is None else fake_ppl(adapter_effect(adapter), self.scale)
        return {'ppl': ppl, 'nats': round(math.log(ppl), 4), 'seconds': 0.0}


# ---------------------------------------------------------- llama.cpp-shaped scripts

def _flag(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def _run_server(argv):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    model = os.path.abspath(_flag(argv, '-m'))
    port = int(_flag(argv, '--port'))
    adapters = [a for a in (_flag(argv, '--lora') or '').split(',') if a]
    if adapters and '--lora-init-without-apply' not in argv:
        sys.exit('fake llama-server: this fake only models --lora ... --lora-init-without-apply')
    # screen.Server launches the binary with an EMPTY environment, so the fault is switched
    # on by a marker file beside the base rather than by an env var.
    marker = Path(model + '.fake-touch')
    if marker.is_file():
        FakeServing(model, marker.read_text().strip()).mutate()
    noapply = Path(model + '.fake-noapply').is_file()  # a server that accepts the POST and ignores it
    state = {'scales': [0.0 for _ in adapters]}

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
            if self.path == '/props':
                self._send({'model_path': model, 'total_slots': 1})
            elif self.path == '/lora-adapters':
                self._send([{'id': i, 'path': a, 'scale': state['scales'][i]}
                            for i, a in enumerate(adapters)])
            else:
                self._send({'error': 'not found'}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/lora-adapters':
                for entry in body:
                    if not noapply:
                        state['scales'][int(entry['id'])] = float(entry['scale'])
                self._send({'success': True})
            elif self.path == '/completion':
                effect = sum(adapter_effect(a) * s for a, s in zip(adapters, state['scales']))
                text, tokens = reply(effect, body['prompt'])
                self._send({'content': text, 'tokens_predicted': tokens, 'stopped_eos': True})
            else:
                self._send({'error': 'not found'}, 404)

    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


def _run_perplexity(argv):
    model, lora = _flag(argv, '-m'), _flag(argv, '--lora')
    if not Path(model).is_file() or not Path(_flag(argv, '-f')).is_file():
        sys.exit('fake llama-perplexity: model or corpus missing')
    ppl = PPL_BASE if lora is None else fake_ppl(adapter_effect(lora))
    print(f'Final estimate: PPL = {ppl:.4f} +/- 0.05')


def write_scripts(directory):
    """Executable ``llama-server`` / ``llama-perplexity`` stand-ins; returns their paths."""
    directory = Path(directory)
    out = {}
    for name, mode in (('llama-server', 'server'), ('llama-perplexity', 'perplexity')):
        script = directory / name
        script.write_text(f'#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\n'
                          f'import lora_search_fakes as fake\nfake.main({mode!r}, sys.argv[1:])\n')
        script.chmod(0o755)
        out[name] = script
    return out


def main(mode, argv):
    {'server': _run_server, 'perplexity': _run_perplexity}[mode](argv)

