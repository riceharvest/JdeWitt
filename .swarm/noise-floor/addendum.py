"""Post-hoc addendum: re-ask rows that produced no final answer, with double the budget.

The committed protocol caps at 1024 tokens. A row whose whole budget went into the
thinking block is not a delivery under the shipped rules, but it is worth knowing
whether it is a capability failure or a budget artefact. This re-runs exactly those
rows at max_tokens 2048 and records whether an answer appears and whether it is
right. It does not replace the capped measurement and is reported beside it.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

from jdewitt.evaluation import grade_math
from jdewitt.scoring import extract_answer

RUN = Path('/mnt/ssd/noise-floor-run')


def post(port, prompt, max_tokens):
    payload = {
        'model': 'wave',
        'messages': [{'role': 'system', 'content': 'You are a helpful assistant.'},
                     {'role': 'user', 'content': prompt}],
        'temperature': 0, 'seed': 0, 'max_tokens': max_tokens, 'stream': False,
    }
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                 data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)


def main():
    arm = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8202
    source = RUN / f'wave-{arm}-math.jsonl'
    out = RUN / f'addendum-{arm}-math-2048.jsonl'
    rows = [json.loads(line) for line in open(source)]
    empty = [r for r in rows if not (r.get('content') or '').strip()]
    done = set()
    if out.exists():
        for line in open(out):
            done.add(json.loads(line)['id'])
    print(f'{arm}: {len(empty)} empty-content rows, {len(done)} already re-run', flush=True)
    with open(out, 'a') as handle:
        for row in empty:
            if row['id'] in done:
                continue
            started = time.monotonic()
            try:
                result = post(port, row['prompt'], 2048)
            except Exception as exc:
                print(f'FAIL {row["id"]}: {type(exc).__name__}: {exc}', flush=True)
                time.sleep(5)
                continue
            choice = result['choices'][0]
            content = choice['message'].get('content')
            answer = extract_answer(content, choice.get('finish_reason'))
            record = {
                'arm': arm, 'id': row['id'], 'expected': row.get('expected'),
                'content': content,
                'reasoning_content': choice['message'].get('reasoning_content'),
                'finish_reason': choice.get('finish_reason'),
                'completion_tokens': result.get('usage', {}).get('completion_tokens'),
                'seconds': round(time.monotonic() - started, 2),
                'answer_complete': answer.complete,
                'grade_math_2048': bool(grade_math(content or '', row.get('expected'))),
                'cap_hit': result.get('usage', {}).get('completion_tokens') == 2048,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            print(f"{row['id']} tok={record['completion_tokens']} "
                  f"content={len((content or '').strip())} pass={record['grade_math_2048']}", flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
