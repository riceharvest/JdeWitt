#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Drive the shard gate through a deployed Space's public URL.

One job per shard count, exactly as a visitor drives it: a
``POST /gradio_api/call/start`` with ``[repo, file, shards]`` and the event's SSE
stream. The Space's own stdout is read from the Hub's run-log stream, because the
record the run card quotes (`jdewitt-live-run …`) is printed there and nowhere else.

    python verification/space/run_shard_live.py --shards 2 3 \
        --repo unsloth/Qwen3-4B-Instruct-2507-GGUF \
        --file Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
        --out verification/space/shard-live

Writes, per shard count, ``stream-<k>.log`` (the client's SSE lines) and
``record-<k>.json`` (the Space's own record line, parsed); one ``records.jsonl``
holds every raw line for the README to quote. Nothing here edits the Space: it is a
client, and the per-call seconds in the records are the container's.
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PREFIX_RECORD = 'jdewitt-live-run '
PREFIX_START = 'jdewitt-live-run-start '


def _token():
    try:
        from huggingface_hub import get_token
    except ModuleNotFoundError:  # a plain CPU box without the Hub client
        return None
    return get_token()


def _logs_stream(space_id, sink, stop, lines, timeout=5400):
    """Read the Space's run-log stream, appending lines and parsing jdewitt records.

    The Hub wraps each container log line in an SSE ``data: {"data": "…\\n"}``
    envelope, so unwrap it before matching the app's one-line records.
    """
    url = f'https://huggingface.co/api/spaces/{space_id}/logs/run'
    headers = {'Accept': 'text/event-stream'}
    token = _token()
    if token:
        headers['Authorization'] = f'Bearer {token}'
    request = urllib.request.Request(url, headers=headers)
    deadline = time.monotonic() + timeout
    with urllib.request.urlopen(request, timeout=120) as response, open(sink, 'a') as out:
        while not stop.is_set() and time.monotonic() < deadline:
            raw = response.readline()
            if not raw:
                break
            line = raw.decode('utf-8', 'replace').rstrip('\n')
            if not line.startswith('data:'):
                continue
            try:
                text = json.loads(line[len('data:'):].strip()).get('data', '')
            except ValueError:
                continue
            for piece in text.splitlines():
                piece = piece.rstrip()
                if not piece:
                    continue
                out.write(piece + '\n')
                out.flush()
                if piece.startswith((PREFIX_RECORD, PREFIX_START)):
                    lines.put(piece)


def _post_json(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode())


def start_inputs(base, repo, filename, shards):
    """The `start` payload, built from the endpoint's OWN parameter list.

    The tree grew a `publish` checkbox before the shard control, and a client that
    hard-codes the older arity is refused by Gradio ("didn't receive enough input
    values"). Reading /gradio_api/info makes the driver work on either tree and keeps
    the shard count attached to the control that actually carries it.
    """
    with urllib.request.urlopen(f'{base}/gradio_api/info', timeout=60) as response:
        info = json.loads(response.read().decode())
    parameters = (info.get('named_endpoints') or {}).get('/start', {}).get('parameters') or []
    values = []
    for parameter in parameters:
        component = str(parameter.get('component', '')).casefold()
        label = str(parameter.get('label', '')).casefold()
        if component == 'textbox':
            values.append(repo)
        elif component == 'dropdown':
            values.append(filename)
        elif component == 'checkbox':
            values.append(False)
        elif component == 'number' and 'shard' in label:
            values.append(int(shards))
        else:
            raise SystemExit(f'unknown start parameter {parameter.get("label")!r} '
                             f'({component}); refusing to guess a payload')
    return values


def drive_job(base, repo, filename, shards, sink):
    """One visitor-shaped job; returns (event_id, outputs or None)."""
    event = _post_json(f'{base}/gradio_api/call/start',
                       {'data': start_inputs(base, repo, filename, shards)})
    event_id = event['event_id']
    url = f'{base}/gradio_api/call/start/{event_id}'
    with urllib.request.urlopen(url, timeout=3600) as response, open(sink, 'w') as out:
        payload, kind = [], None
        for raw in response:
            line = raw.decode('utf-8', 'replace').rstrip('\n')
            out.write(line + '\n')
            out.flush()
            if line.startswith('event:'):
                kind = line.split(':', 1)[1].strip()
            elif line.startswith('data:'):
                text = line.split(':', 1)[1].strip()
                if text and text != 'null':
                    try:
                        payload.append(json.loads(text))
                    except ValueError:
                        payload.append(text)
            elif line == '' and kind == 'complete':
                return event_id, payload
    return event_id, payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--space', default='darioooooo0o/banked-gguf-edit')
    parser.add_argument('--base', default='https://darioooooo0o-banked-gguf-edit.hf.space')
    parser.add_argument('--repo', default='unsloth/Qwen3-4B-Instruct-2507-GGUF')
    parser.add_argument('--file', default='Qwen3-4B-Instruct-2507-Q4_K_M.gguf')
    parser.add_argument('--shards', type=int, nargs='+', default=[2, 3])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--records-jsonl', type=Path, default=None)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.records_jsonl or (args.out / 'records.jsonl')

    lines = queue.Queue()
    stop = threading.Event()
    reader = threading.Thread(target=_logs_stream,
                              args=(args.space, args.out / 'space-logs.log', stop, lines),
                              daemon=True)
    reader.start()

    for shards in args.shards:
        started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        event_id, outputs = drive_job(args.base, args.repo, args.file, shards,
                                      args.out / f'stream-{shards}.log')
        # The record line is printed by the app in the same request; drain until it
        # arrives for THIS shard count, or the wait runs out.
        record, raw, deadline = None, None, time.monotonic() + 600
        while time.monotonic() < deadline and record is None:
            try:
                line = lines.get(timeout=5)
            except queue.Empty:
                continue
            if line.startswith(PREFIX_RECORD):
                document = json.loads(line[len(PREFIX_RECORD):])
                if (document.get('job') or {}).get('shards') == int(shards) \
                        and document.get('wall_seconds') is not None:
                    record, raw = document, line
        if raw is not None:
            with open(records_path, 'a') as handle:
                handle.write(raw + '\n')
        entry = {'shards': int(shards), 'started_utc': started, 'event_id': event_id,
                 'client_outputs': outputs, 'record': record}
        (args.out / f'record-{shards}.json').write_text(
            json.dumps(entry, indent=2, sort_keys=True, default=str) + '\n')
        print(f'shards={shards} event={event_id} record='
              f'{"yes" if record else "MISSING"}', flush=True)
    stop.set()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
