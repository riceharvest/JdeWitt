"""Serve an existing prompt set on an existing GGUF through the project's own transport.

Reads prompt sets that already exist in the repo or on disk. Generates nothing new:
every prompt is copied byte-for-byte from its source set, whose sha is recorded.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, '/tmp/p0-gguf-overlay')
sys.path.insert(0, '/tmp/v-p7b')
from jdewitt.release import ManagedGGUF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--server', required=True)
    ap.add_argument('--set', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-tokens', type=int, default=256)
    ap.add_argument('--ctx', type=int, default=4096)
    a = ap.parse_args()

    rows = [json.loads(l) for l in Path(a.set).read_text().splitlines() if l.strip()]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dest = out / 'answers.jsonl'
    done = set()
    if dest.exists():
        for l in dest.read_text().splitlines():
            if l.strip():
                try:
                    rec = json.loads(l)
                    if rec.get('status') == 'ok' and (rec.get('content') or '').strip():
                        done.add(rec['id'])
                except Exception:
                    pass
    todo = [r for r in rows if r['id'] not in done]
    meta = {'model': a.model, 'server': a.server, 'set': a.set, 'ctx': a.ctx,
            'max_tokens': a.max_tokens, 'rows_in_set': len(rows), 'already_done': len(done),
            'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'protocol': 'jdewitt.transport.ChatClient.generate, system="You are a helpful assistant.", temperature 0, seed 0, enable_thinking False'}
    print(json.dumps({'todo': len(todo)}), flush=True)
    if not todo:
        (out / 'run-meta.json').write_text(json.dumps(meta, indent=2) + '\n'); return
    manager = ManagedGGUF(a.model, a.server, a.ctx, a.max_tokens, out / 'server.log')
    with manager as client:
        meta['url'] = client.url
        meta['alias'] = client.model          # b70-<sha256 of the artifact>
        meta['artifact_sha256'] = manager.artifact_hash
        meta['serving_backend'] = manager.serving_backend
        print(json.dumps({'ready': meta}), flush=True)
        t0 = time.time()
        consecutive_failures = 0
        with dest.open('a') as f:
            for i, r in enumerate(todo, 1):
                t1 = time.time()
                rec = None
                for attempt in range(4):
                    try:
                        resp = client.generate(r['prompt'])
                        rec = {'id': r['id'], 'status': 'ok', 'content': resp['content'],
                               'finish_reason': resp.get('finish_reason'),
                               'completion_tokens': resp.get('completion_tokens'),
                               'secs': round(time.time() - t1, 3)}
                        break
                    except Exception as e:
                        last = f'{type(e).__name__}: {e}'[:400]
                        time.sleep(2 * (attempt + 1))
                if rec is None:
                    rec = {'id': r['id'], 'status': 'error', 'error': last}
                    consecutive_failures += 1
                else:
                    consecutive_failures = 0
                f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
                if consecutive_failures >= 5:
                    print(json.dumps({'aborting': 'five consecutive generation failures',
                                      'last_error': last}), flush=True)
                    raise SystemExit(3)
                if i % 25 == 0:
                    print(json.dumps({'done': i, 'of': len(todo),
                                      'elapsed_s': round(time.time() - t0, 1)}), flush=True)
    meta['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    (out / 'run-meta.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
