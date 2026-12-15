"""Serve one arm's 40 rows and record every per-row fact, so a packet can be sealed from it.

Greedy: temperature 0 / top_k 1 / seed 0 — the sampler the committed 40-row packets used
(#565: "temperature 0 / top_k 1"), so a row here is comparable to a row there.

THINKING: this base is hybrid-thinking and the setting decides whether an edit reaches the
output at all. The mode is chosen by the caller, requested two ways (server --reasoning off
is argv; chat_template_kwargs is the request), VERIFIED on the first row, and recorded per
row plus in the arm header. If the request-side switch is rejected the row is still kept and
marked, because a silently-thinking arm is a different measurement, not a failed one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


def post(base, body, timeout=1800):
    req = urllib.request.Request(base.rstrip('/') + '/chat/completions',
                                 data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.loads(fh.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='http://127.0.0.1:8290/v1')
    ap.add_argument('--suite', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--header', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--artifact', default='')
    ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--thinking', choices=('off', 'on'), default='off')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.suite) if line.strip()]
    if a.limit:
        rows = rows[:a.limit]

    kwargs = {'enable_thinking': a.thinking == 'on'}
    base_body = {'model': 'local', 'temperature': 0, 'top_p': 1.0, 'top_k': 1, 'min_p': 0.0,
                 'seed': a.seed, 'max_tokens': a.max_tokens, 'stream': False,
                 'chat_template_kwargs': kwargs}

    header = {'label': a.label, 'artifact': a.artifact, 'suite': a.suite,
              'suite_sha256': __import__('hashlib').sha256(open(a.suite, 'rb').read()).hexdigest(),
              'sampler': 'temperature=0 top_p=1.0 top_k=1 min_p=0.0 seed=%d' % a.seed,
              'cap_tokens': a.max_tokens, 'request_chat_template_kwargs': kwargs,
              'thinking_requested': a.thinking, 'started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}

    # probe one row to learn whether the request-side switch is honoured on this build
    mode = 'kwargs'
    probe_note = ''
    try:
        r = post(a.base_url, {**base_body, 'messages': [{'role': 'user', 'content': rows[0]['prompt']}]},
                 timeout=900)
        msg = r['choices'][0].get('message') or {}
        if a.thinking == 'off':
            reasoning = (msg.get('reasoning_content') or '').strip()
            if reasoning:
                mode = 'kwargs_ignored_thinking_seen'
                probe_note = 'request-side enable_thinking=false was ignored: reasoning_content on row 1'
        if not (msg.get('content') or '').strip() and not (msg.get('reasoning_content') or '').strip():
            raise RuntimeError('probe row produced no text in either channel')
        probe = r
    except Exception as exc:  # noqa: BLE001 - a probe failure is reported, not swallowed
        mode = 'probe_failed'
        probe_note = f'{type(exc).__name__}: {exc}'
        probe = None
    header['thinking_mode_effective'] = mode
    header['probe_note'] = probe_note

    done, stats = 0, {'ok': 0, 'length': 0, 'empty': 0, 'error': 0}
    t0 = time.time()
    with open(a.out, 'w') as out:
        for i, row in enumerate(rows, 1):
            body = {**base_body, 'messages': [{'role': 'user', 'content': row['prompt']}]}
            try:
                resp = probe if i == 1 and probe is not None else post(a.base_url, body)
                ch = resp['choices'][0]
                msg = ch.get('message') or {}
                content = (msg.get('content') or '')
                reasoning = (msg.get('reasoning_content') or '')
                answer = content if content.strip() else ''
                fin = ch.get('finish_reason')
                usage = resp.get('usage') or {}
                status = 'ok'
                if fin == 'length':
                    status = 'truncated'
                elif not answer.strip():
                    status = 'empty'
                stats[status if status in ('ok',) else status] += 0
                stats['ok' if status == 'ok' else ('length' if status == 'truncated' else 'empty')] += 1
            except Exception as exc:  # noqa: BLE001
                content = reasoning = ''
                answer, fin, usage = '', None, {}
                status = f'error: {exc}'
                stats['error'] += 1
            out.write(json.dumps({'id': row['id'], 'prompt': row['prompt'], 'answer': answer,
                                  'content': content, 'reasoning_chars': len(reasoning),
                                  'finish_reason': fin, 'status': status,
                                  'completion_tokens': usage.get('completion_tokens'),
                                  'prompt_tokens': usage.get('prompt_tokens')}) + '\n')
            out.flush()
            done += 1
            if done % 5 == 0:
                print(f'{a.label}: {done}/{len(rows)} in {time.time() - t0:.0f}s {stats}', flush=True)
    header['rows'] = done
    header['stats'] = stats
    header['seconds'] = round(time.time() - t0, 1)
    header['finished'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    json.dump(header, open(a.header, 'w'), indent=1)
    print('DONE', json.dumps({'rows': done, 'stats': stats, 'seconds': header['seconds'],
                              'thinking_mode_effective': mode}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
