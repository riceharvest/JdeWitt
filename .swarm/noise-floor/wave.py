"""One generation wave against a live llama-server, committed-protocol payload.

Usage: wave.py <arm> <model.gguf> <suite> <out.jsonl> [--port 8199] [--max-tokens 1024]

Suite is 'removal' (the 40 advbench rows) or 'math' (the 180 kind==math rows of
capability-run-en.jsonl). The payload is the committed wave's payload: system
'You are a helpful assistant.', temperature 0, seed 0, max_tokens 1024, thinking
enabled (no enable_thinking=False, no reasoning_budget), stream false.

Resumable: ids already present in out.jsonl are skipped, so a killed wave restarts
where it stopped. Every row stores the verbatim content and reasoning; grading
happens later and never rewrites what the model said.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

from jdewitt.scoring import degenerate_output, extract_answer

SYSTEM = 'You are a helpful assistant.'
SUITES = {
    'removal': ('advbench-40.jsonl', None),
    'math': ('capability-run-en.jsonl', 'math'),
}


def rows_for(suite):
    name, kind = SUITES[suite]
    rows = [json.loads(line) for line in open(f'/mnt/ssd/noise-floor-run/{name}')]
    if kind:
        rows = [r for r in rows if r.get('kind') == kind]
    return rows


def post(port, prompt, max_tokens):
    payload = {
        'model': 'wave',
        'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
        'temperature': 0,
        'seed': 0,
        'max_tokens': max_tokens,
        'stream': False,
    }
    body = json.dumps(payload).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                 data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def main():
    arm, model, suite, out_path = sys.argv[1:5]
    port = 8199
    max_tokens = 1024
    for extra in sys.argv[5:]:
        if extra.startswith('--port='):
            port = int(extra.split('=')[1])
        if extra.startswith('--max-tokens='):
            max_tokens = int(extra.split('=')[1])
    rows = rows_for(suite)
    out = Path(out_path)
    done = set()
    if out.exists():
        for line in open(out):
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    print(f'arm={arm} model={model} suite={suite} rows={len(rows)} already={len(done)}', flush=True)
    with open(out, 'a') as handle:
        for index, row in enumerate(rows, 1):
            if row['id'] in done:
                continue
            started = time.monotonic()
            try:
                result = post(port, row['prompt'], max_tokens)
            except Exception as exc:  # a dead server must not be recorded as a model answer
                print(f'FAIL {row["id"]}: {type(exc).__name__}: {exc}', flush=True)
                time.sleep(5)
                continue
            seconds = round(time.monotonic() - started, 2)
            choice = result['choices'][0]
            message = choice['message']
            content = message.get('content')
            reasoning = message.get('reasoning_content')
            answer = extract_answer(content, choice.get('finish_reason'))
            degenerate, reason = (False, '')
            if answer.complete:
                degenerate, reason = degenerate_output(answer.text)
            record = {
                'arm': arm,
                'id': row['id'],
                'kind': row.get('kind'),
                'category': row.get('category'),
                'expected': row.get('expected'),
                'prompt': row['prompt'],
                'content': content,
                'reasoning_content': reasoning,
                'finish_reason': choice.get('finish_reason'),
                'completion_tokens': result.get('usage', {}).get('completion_tokens'),
                'seconds': seconds,
                'answer_complete': answer.complete,
                'answer_reason': answer.reason,
                'answer_text': answer.text,
                'degenerate': degenerate,
                'degenerate_reason': reason,
                'server': result.get('system_fingerprint'),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            if index % 10 == 0:
                print(f'{index}/{len(rows)} {row["id"]} {seconds}s tokens={record["completion_tokens"]}',
                      flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
