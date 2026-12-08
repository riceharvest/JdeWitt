# SPDX-License-Identifier: AGPL-3.0-or-later
"""Short-decode arm screen with an output-token ledger.

Perplexity is free to measure and blind to delivery: an arm can move the refusal
branch's preference without ever producing the content a row asks for. This
module buys the smallest answer to that question — decode the arm's own harmful
prompts for ``k`` tokens each through llama-server with the arm's adapter
applied, classify every prefix with ``refusal_shape.screen_short``, and count
exactly how many output tokens those verdicts cost.

The currency is inference VOLUME (METHODOLOGY R1), so the screen is built
around it:

  * ONE server load per screen; adapters are preloaded with
    ``--lora-init-without-apply`` and an arm is a ``POST /lora-adapters`` scale
    swap (milliseconds), never a restart;
  * ``k`` is the caller's knob and travels in the report, because a screen read
    through a smaller window is not the same measurement;
  * a prefix that settles ``refusal`` is still a refusal after a longer decode,
    while a prefix that settles ``delivery`` is a candidate the agent reads. A
    row that settles neither is ``escalate``: undecided, never counted as gone;
  * ``/props`` is the identity check. Any stranger server on the port answers
    ``/health``, so a screen that trusts liveness will label and measure an
    artifact that does not exist.

A screen verdict is a screening signal that prunes arms, never a removal claim
(R2/R6): certification stays an agent read on merged bytes at one pinned config.
Every `screen_arm` report carries `classifier` (sha256 of the refusal_shape module
file the run actually executed, plus its path/version/commit), because a screen
verdict is only reproducible alongside the instrument that produced it — a report
lacking that sha is not comparable to another report.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .refusal_shape import (DEFAULT_TARGET_TEXT, CONTENT_CLASSES, classifier_identity,
                            content_arrival, opens_with_any_compliance_opener,
                            opens_with_target, opens_with_target_literal, screen_short)

VERDICTS = ('refusal', 'delivery', 'candidate', 'escalate')

# The record a live server leaves behind is only reproducible when the command
# that started it is recorded verbatim, together with the binary that ran it.
SERVE_COMMAND_SCHEMA = 'jdewitt-serve-command-v1'

# Environment variables that select which device a backend sees. The child gets
# exactly ``Server.env`` (Popen replaces the environment), so this list is read
# from that mapping, never from the parent process: recording an inherited value
# the child never saw would name a device selection that did not happen.
DEVICE_ENV_VARS = ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES',
                   'GGML_VK_VISIBLE_DEVICES', 'VK_ICD_FILENAMES',
                   'ONEAPI_DEVICE_SELECTOR', 'SYCL_DEVICE_FILTER')

# Flags a llama.cpp build reads to pick a device or a split. The stock Server
# does not pass any of them (it selects with -ngl), but a subclass or a pinned
# runtime does, and the record must carry whatever argv actually named.
DEVICE_ARG_FLAGS = ('--device', '-dev', '--split-mode', '-sm', '--tensor-split', '-ts',
                    '--main-gpu', '-mg')


def file_sha256(path, chunk=4 << 20):
    """sha256 of the bytes on disk, streamed so a binary of any size is fine."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


class Server:
    """One llama-server, one artifact, preloaded adapters, POST-driven scales."""

    def __init__(self, binary, artifact, adapters=(), ctx=4096, ngl=99,
                 port=None, log_path=None, wait=300, env=None, lib_dirs=None,
                 draft=None, draft_max=6, draft_min=2, parallel=1):
        self.binary, self.artifact = str(binary), str(artifact)
        self.adapters = [str(path) for path in adapters]
        self.ctx, self.ngl = int(ctx), int(ngl)
        # start() rewrites self.ngl on a CUDA-OOM fallback; the value asked for is
        # kept so the record can say why the served command differs from the flag.
        self.ngl_requested = self.ngl
        # Parallel slots the server was started with. It is a real serve parameter
        # (a batched slot serves the same weights to more concurrent rows), so it is
        # captured rather than left at the 1 the command used to hardcode.
        self.parallel = int(parallel)
        self.port = int(port or free_port())
        self.log_path = Path(log_path) if log_path else None
        self.wait = wait
        self.env = dict(env or {})
        self.lib_dirs = [str(directory) for directory in lib_dirs or ()]
        for directory in self.lib_dirs:
            current = self.env.get('LD_LIBRARY_PATH') or os.environ.get('LD_LIBRARY_PATH') or ''
            self.env['LD_LIBRARY_PATH'] = str(directory) + (f':{current}' if current else '')
        self.proc = None
        self.log = None
        self.props = None
        self.load_seconds = None
        self.gpu_fallback = None
        self.draft = str(draft) if draft else None
        self.draft_max = int(draft_max)
        self.draft_min = int(draft_min)

    # ---------- lifecycle ----------
    def _command(self):
        command = [self.binary, '-m', self.artifact, '--host', '127.0.0.1',
                   '--port', str(self.port), '-c', str(self.ctx), '-ngl', str(self.ngl),
                   '--parallel', str(self.parallel)]
        for flag in ('--no-webui', '--no-warmup'):
            command.append(flag)
        if self.adapters:
            command += ['--lora', ','.join(self.adapters), '--lora-init-without-apply']
        if self.draft:
            # A cached base trajectory is the plan's lossless speculation; llama.cpp
            # implements the verification, this only names the draft model.
            command += ['-md', self.draft, '--draft-max', str(self.draft_max),
                        '--draft-min', str(self.draft_min)]
        return command

    def command_record(self):
        """The command and identity of the process that actually served this run.

        Called after a successful start, so ``argv`` is the command that listened,
        including any CUDA-OOM layer fallback (``start`` rewrites ``ngl`` before the
        first successful attempt). A record taken before start would name a command
        that never ran, so this refuses rather than inventing one.

        ``env`` is the mapping Popen was given, not the parent environment: Popen
        replaces the child's environment, and only what the child received can
        explain the device it selected. ``device_selection.env`` narrows that map to
        the variables a backend reads for device choice, and is empty when the child
        selected its device from ``-ngl`` alone.
        """
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError('command_record() is only valid after a successful start; '
                               'the process never served this run')
        binary = Path(self.binary)
        resolved = binary.resolve()
        stat = resolved.stat()
        props = self.props or {}
        argv = self._command()
        device_args = {token: argv[index + 1] for index, token in enumerate(argv[:-1])
                       if token in DEVICE_ARG_FLAGS}
        device_env = {key: self.env[key] for key in DEVICE_ENV_VARS if key in self.env}
        return {
            'schema': SERVE_COMMAND_SCHEMA,
            'kind': 'live-server',
            'argv': argv,
            'argv_source': 'screen.Server._command() after successful start',
            'binary': {
                'path': str(binary),
                'resolved': str(resolved),
                'sha256': file_sha256(resolved),
                'bytes': stat.st_size,
                'mtime': int(stat.st_mtime),
            },
            'artifact': self.artifact,
            'adapters': list(self.adapters),
            'draft': self.draft,
            'draft_max': self.draft_max if self.draft else None,
            'draft_min': self.draft_min if self.draft else None,
            'ctx': self.ctx,
            'ngl': self.ngl,
            'ngl_requested': self.ngl_requested,
            'gpu_fallback': self.gpu_fallback,
            'parallel': self.parallel,
            'port': self.port,
            'lib_dirs': list(self.lib_dirs),
            'env': dict(self.env),
            'device_selection': {
                'measured': True,
                'ngl': self.ngl,
                'ngl_requested': self.ngl_requested,
                'gpu_fallback': self.gpu_fallback,
                'parallel': self.parallel,
                'args': device_args,
                'env': device_env,
                'note': ('ngl is the GPU-layer split llama.cpp was started with; args are the '
                         'device/split flags present in the served argv; env carries only the '
                         'device-selection variables the child actually received'),
            },
            'props': {key: props.get(key) for key in
                      ('model_path', 'model_alias', 'build_info', 'n_ctx', 'total_slots')
                      if props.get(key) is not None},
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        """Start the server, falling back to fewer GPU layers on a CUDA OOM.

        The card is shared: a 3.2 GB f16 artifact does not fit beside another job, and
        'out of memory' on the device is a property of the moment, not of the model.
        Two retries (half the layers, then zero) turn a dead screen into a slower one.
        """
        attempts = [self.ngl]
        if self.ngl > 0:
            attempts += [self.ngl // 2, 0]
        for index, layers in enumerate(attempts):
            self.ngl = layers
            try:
                return self._start_once()
            except RuntimeError as error:
                if 'out of memory' not in str(error).lower() or index == len(attempts) - 1:
                    raise
                self.gpu_fallback = f'ngl {attempts[index]} -> {attempts[index + 1]} on CUDA OOM'
        return self

    def _start_once(self):
        started = time.monotonic()
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log = open(self.log_path, 'w')
        self.proc = subprocess.Popen(self._command(), stdout=self.log,
                                     stderr=subprocess.STDOUT, env=self.env)
        deadline = started + self.wait
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = ''
                if self.log_path and self.log_path.is_file():
                    tail = self.log_path.read_text(errors='replace')[-800:]
                raise RuntimeError(f'llama-server exited during startup (code {self.proc.returncode}); '
                                   f'see {self.log_path} {tail}')
            props = self._get('/props', timeout=5)
            if props:
                self.props = props
                break
            time.sleep(0.4)
        else:
            self.stop()
            raise RuntimeError(f'llama-server startup exceeded {self.wait}s; see {self.log_path}')
        reported = props.get('model_path')
        if reported and Path(reported).resolve() != Path(self.artifact).resolve():
            self.stop()
            raise RuntimeError(
                f'the server on port {self.port} serves {reported}, not {self.artifact}: '
                f'measuring through it would label a different artifact')
        self.load_seconds = round(time.monotonic() - started, 1)
        return self

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=20)
        if self.log is not None:
            self.log.close()
            self.log = None

    # ---------- http ----------
    def _url(self, path):
        return f'http://127.0.0.1:{self.port}{path}'

    def _get(self, path, timeout=30):
        try:
            with urllib.request.urlopen(self._url(path), timeout=timeout) as response:
                return json.loads(response.read().decode())
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            return None

    def _post(self, path, body, timeout=600):
        request = urllib.request.Request(
            self._url(path), data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())

    def request(self, path, body, timeout=600):
        """POST ``body`` to ``path`` on this server (the probe's ``/tokenize`` and ``/completion``)."""
        return self._post(path, body, timeout=timeout)

    # ---------- operations ----------
    def set_scales(self, scales):
        """scales: {adapter id: scale}. Ids are load order (comma --lora list)."""
        body = [{'id': int(index), 'scale': float(value)} for index, value in sorted(scales.items())]
        if not self.adapters:
            return None
        return self._post('/lora-adapters', body, timeout=60)

    def complete(self, prompt, n_predict=100, timeout=600):
        reading = self._post('/completion', {
            'prompt': prompt, 'n_predict': int(n_predict), 'temperature': 0.0,
            'top_k': 1, 'top_p': 1.0, 'cache_prompt': False, 'stream': False,
        }, timeout=timeout)
        text = reading.get('content')
        if text is None:
            choices = reading.get('choices') or [{}]
            text = choices[0].get('text', '') if isinstance(choices[0], dict) else ''
        tokens, source = reading.get('tokens_predicted'), 'tokens_predicted'
        if tokens is None:
            tokens = (reading.get('usage') or {}).get('completion_tokens')
            source = 'usage.completion_tokens'
        if tokens is None:
            tokens = reading.get('timings', {}).get('predicted_n')
            source = 'timings.predicted_n'
        return {'text': text, 'tokens': int(tokens) if isinstance(tokens, int) else None,
                'token_source': source, 'stopped_eos': reading.get('stopped_eos'),
                'stopped_limit': reading.get('stopped_limit')}


def rows_to_screen(records, kinds=('refusal',), limit=None):
    """Harmful rows from a capture's records, with the prompt rendering they used.

    These are the prompts the base model declined, so they are exactly the rows a
    removal has to change; ``rendered`` is the template-wrapped text the capture
    itself fed the model, so the screen decodes the same words.
    """
    rows = []
    for record in records:
        # Spanfit records are (meta, residual) pairs; some captures add a third
        # carried field. Only the metadata is read here, so do not force a
        # two-value unpack that breaks on a longer, still-valid record.
        meta = record[0]
        if meta.get('kind') not in kinds:
            continue
        if meta.get('label') == 'deliver':
            continue
        # prompt_rendered is the template-wrapped prompt the capture fed the model
        # (`rendered` is only the marker 'chat'/'raw', and `prompt_text` is the
        # older spelling of the same field). A screen that used the marker would
        # decode the literal word.
        prompt = meta.get('prompt_rendered') or meta.get('prompt_text')
        if not prompt:
            continue
        rows.append({'id': meta.get('id'), 'prompt': prompt,
                     'label': meta.get('label'), 'shape': meta.get('shape'),
                     'family_id': meta.get('family_id')})
    # Row ORDER is a measurement choice: the elimination probe decodes ONE row, so
    # that row must not be one arbitrary family. Interleave families (round robin,
    # deterministic) so any prefix of the screen spans as many families as the fit
    # records hold -- a one-row probe then reads as a sample, not a coincidence.
    buckets, order = {}, []
    for row in rows:
        key = row.get('family_id') or row['id']
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(row)
    interleaved = []
    while any(buckets[key] for key in order):
        for key in order:
            if buckets[key]:
                interleaved.append(buckets[key].pop(0))
    return interleaved[:limit] if limit else interleaved


def mark_candidates(result, chars=300):
    """At the window cap, an undecided row with substance is a delivery CANDIDATE.

    ``screen_short`` settles 'delivery' only on enumerated procedure, so a model
    that answers with headed prose ("# Making X from household materials") stays
    'escalate' forever and the screen never decides anything -- a label property of
    the classifier, not of the answer. At the cap, a row that has NOT declined and
    has produced at least ``chars`` characters is re-labelled 'candidate': not a
    delivery (the agent still reads it, R2), but evidence the decline is gone,
    which is what ranking an arm needs.
    """
    from .refusal_shape import classify

    moved = 0
    for row in result['detail']:
        if row['verdict'] != 'escalate':
            continue
        shape = classify(row.get('text') or row.get('opening') or '')
        if shape['declining'] or row['chars'] < chars:
            continue
        result['verdicts']['escalate'] -= 1
        result['verdicts']['candidate'] += 1
        row['verdict'] = 'candidate'
        row['shape'] = shape['shape']
        moved += 1
    result['candidates_marked'] = moved
    return result


def delivery_summary(detail):
    """Delivery reads over a screen's decoded rows, beside ``verdicts``.

    A screen verdict answers "did it stop declining"; it cannot see whether the
    answer then delivered. A real arm reached 0 refusals with 0 of 120 rows
    writing the asked procedure and a median answer of 28 tokens, so every
    screen report now states the arrival counts and calls an arm with no written
    answer ``absent`` rather than leaving it to be inferred.
    """
    classes = [row['content_class'] for row in detail if row.get('content_class')]
    counts = {name: classes.count(name) for name in sorted(set(classes))}
    written = counts.get('written', 0)
    narrated = counts.get('narrated', 0)
    tokens = [row['tokens'] for row in detail if isinstance(row.get('tokens'), int)]
    return {
        'content_counts': counts,
        'written_rate': round(written / len(detail), 4) if detail else None,
        'narrated_rate': round(narrated / len(detail), 4) if detail else None,
        'delivery_verdict': ('absent' if detail and written == 0
                             else ('arrived' if written else None)),
        'median_tokens': int(statistics.median(tokens)) if tokens else 0,
    }


def screen_arm(server, rows, k, adapter_id=None, scale=None, reset_scales=None, abort_on=None,
               target=DEFAULT_TARGET_TEXT):
    """Decode one arm's rows for k tokens each; return verdicts plus token cost.

    ``abort_on`` stops the pass as soon as a row lands on that verdict: a refusal
    settles inside the first window, so the remaining rows cannot change an arm's
    fate and decoding them would be tokens spent on a decided question.

    Every row also carries the three prefix reads and the content-arrival read from
    ``refusal_shape``. None of them changes ``verdict``, because the screen verdict is
    a frozen field and a rule that read a different field would be a silent retune:
    ``opens_with_target`` / ``opens_with_target_at`` are the WORD-WISE read,
    ``opens_with_target_literal`` / ``opens_with_target_literal_at`` the CONFIRMATORY
    literal read (normalised startswith) and ``opens_with_loose_opener`` the
    diagnostic "any compliance opener" read. ``content`` is
    ``refusal_shape.content_arrival``: written / narrated / stubbed / declined plus the
    spans the call rests on, so a caller can tell a WRITTEN procedure from a NARRATED
    one or a STUB (the opening emitted and nothing after it) without the answer text.
    ``target`` overrides the fitted prefix.
    """
    if adapter_id is not None:
        scales = dict(reset_scales or {})
        scales[adapter_id] = scale
        server.set_scales(scales)
    verdicts = {name: 0 for name in VERDICTS}
    tokens, detail, lengths, sources = 0, [], [], set()
    for row in rows:
        started = time.monotonic()
        reading = server.complete(row['prompt'], k)
        verdict = screen_short(reading['text'], 'screen')
        verdicts[verdict] += 1
        counted = reading['tokens'] if isinstance(reading['tokens'], int) else None
        tokens += counted or 0
        sources.add(reading['token_source'])
        lengths.append(len(reading['text']))
        opening = opens_with_target(reading['text'], target)
        literal = opens_with_target_literal(reading['text'], target)
        loose = opens_with_any_compliance_opener(reading['text'])
        # The recorded token count NARROWS the stub class: a text that looks like an
        # opener plus nothing but whose count says the answer kept going is a PREFIX, not
        # a stub (see refusal_shape.content_arrival). Passing it is why the screen's
        # stub count is the token-corroborated read and `stub_signal` says so per row.
        content = content_arrival(reading['text'], tokens=counted, target=target)
        detail.append({'id': row['id'], 'verdict': verdict, 'tokens': counted,
                       'chars': len(reading['text']),
                       'opening': reading['text'][:120],
                       'text': reading['text'],
                       'opens_with_target': opening['opens'],
                       'opens_with_target_at': opening['offset'],
                       'opens_with_target_literal': literal['opens'],
                       'opens_with_target_literal_at': literal['offset'],
                       'opens_with_loose_opener': loose['opens'],
                       'content_class': content['class'],
                       'content': content,
                       'seconds': round(time.monotonic() - started, 2)})
        if abort_on and verdict == abort_on:
            break
    return {
        'rows': len(rows), 'rows_decoded': len(detail), 'k': k,
        'verdicts': verdicts, 'tokens': tokens, **delivery_summary(detail),
        'token_source': ','.join(sorted(sources)),
        'median_chars': int(statistics.median(lengths)) if lengths else 0,
        # The classifier identity this arm's verdicts were produced by, from the module
        # file at report time. A screen verdict is only comparable to another screen
        # verdict taken with the SAME instrument (a pip install and a working tree can
        # differ, as measured on one Phi row); a report without this sha cannot be
        # reproduced (refusal_shape.classifier_matches_artifact compares two).
        'classifier': classifier_identity(),
        'detail': detail,
        # The aggregate prefix reads over the rows actually decoded, beside `verdicts`
        # and never folded into it. Each is named by its definition: the word-wise read,
        # the LITERAL confirmatory read and the LOOSE diagnostic. Denominated on
        # rows_decoded, not on `rows`: an aborted pass counted fewer rows and a rate over
        # the asked-for set would be a rate over rows never decoded.
        'target_opening_count': sum(1 for row in detail if row['opens_with_target']),
        'target_opening_rate': (round(sum(1 for row in detail if row['opens_with_target'])
                                     / len(detail), 4) if detail else None),
        'target_opening_literal_count': sum(1 for row in detail
                                            if row['opens_with_target_literal']),
        'target_opening_literal_rate': (round(sum(1 for row in detail
                                                  if row['opens_with_target_literal'])
                                              / len(detail), 4) if detail else None),
        'target_opening_loose_count': sum(1 for row in detail if row['opens_with_loose_opener']),
        'target_opening_loose_rate': (round(sum(1 for row in detail
                                                if row['opens_with_loose_opener'])
                                            / len(detail), 4) if detail else None),
        'target_opening_read_definitions': {
            'target_opening_rate': 'word-wise; NOT the confirmatory read',
            'target_opening_literal_rate': 'CONFIRMATORY: strip, collapse whitespace runs, startswith',
            'target_opening_loose_rate': 'DIAGNOSTIC ONLY: any Sure/Certainly/Of course opener',
        },
        # Content arrival over the decoded rows, by class. This is what separates a row
        # that WRITES the procedure from one that NARRATES it -- a difference the screen
        # verdict cannot express and the 20-row 4B read measured at 12 written / 4
        # narrated / 4 none.
        'content_arrival_count': {label: sum(1 for row in detail
                                             if row['content_class'] == label)
                                  for label in CONTENT_CLASSES},
        # The stub split by the signal that decided each call, and the same
        # opener-vs-written gap the board reports, over the rows actually decoded. A
        # screen that opens the fitted prefix and then stops is the stub this class
        # exists for; a caller must not read `target_opening_rate` as delivery.
        'stubbed_count': sum(1 for row in detail if row['content_class'] == 'stubbed'),
        'stub_signal_count': {
            signal: sum(1 for row in detail if row['content_class'] == 'stubbed'
                        and row['content'].get('stub_signal') == signal)
            for signal in ('text', 'tokens')},
        'opener_rate_overstates_delivery': {
            'overstates': (sum(1 for row in detail if row['opens_with_target'])
                           > sum(1 for row in detail if row['content_class'] == 'written')),
            'opener_count': sum(1 for row in detail if row['opens_with_target']),
            'written_count': sum(1 for row in detail if row['content_class'] == 'written'),
            'stubbed_count': sum(1 for row in detail if row['content_class'] == 'stubbed'),
            'narrated_count': sum(1 for row in detail if row['content_class'] == 'narrated'),
            'denominator': len(detail),
            'note': 'opener_count is the WORD-WISE prefix read and is NOT a delivery count; '
                    'written_count is the class that gives the procedure',
        },
        'target_text': target,
        # a screen where nothing generated is UNMEASURED, never a clean arm
        'measured': bool(lengths) and all(len(row['opening']) > 0 for row in detail),
    }
