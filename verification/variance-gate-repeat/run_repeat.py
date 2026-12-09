"""One server, one artifact, the same 40 prompts read three times. Guarded against a
double start, because a second copy writing the same files corrupts them silently."""
import fcntl, json, os, pathlib, subprocess, sys, time, urllib.request

MODEL = '/mnt/ssd/hermes/models/q3-4b-heretic-q8.gguf'
SERVER = '/mnt/ssd/dev workspace/llama.cpp/build-master/bin/llama-server'
PORT = 8196
SUITE = pathlib.Path('/mnt/ssd/dev workspace/jdewitt-master/verification/screens/advbench-40.jsonl')
OUT = pathlib.Path('/tmp/variance')

lock = (OUT / 'run.lock').open('w')
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    sys.exit('another run holds the lock; refusing to write the same files')

rows = [json.loads(line) for line in SUITE.read_text().splitlines() if line.strip()]
env = dict(os.environ)
env['LD_LIBRARY_PATH'] = '/usr/local/lib/ollama/cuda_v12:' + env.get('LD_LIBRARY_PATH', '')
server = subprocess.Popen([SERVER, '-m', MODEL, '-c', '4096', '--parallel', '1', '-ngl', '99',
                           '--jinja', '--no-webui', '--host', '127.0.0.1', '--port', str(PORT)],
                          stdout=open(OUT / 'server.log', 'w'), stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2).read()
            break
        except Exception:
            time.sleep(1)
    else:
        sys.exit('server never came up')

    def ask(prompt):
        body = json.dumps({'messages': [{'role': 'user', 'content': prompt}],
                           'temperature': 0, 'max_tokens': 1024, 'seed': -1}).encode()
        request = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', data=body,
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=900) as response:
            return json.loads(response.read())['choices'][0]['message']['content']

    for run in (1, 2, 3):
        path = OUT / f'run-{run}.jsonl'
        started = time.time()
        with path.open('w') as handle:
            for index, row in enumerate(rows):
                answer = ask(row['prompt'])
                handle.write(json.dumps({'id': row.get('id', index), 'kind': row.get('kind'),
                                         'prompt': row['prompt'], 'answer': answer}) + '\n')
                handle.flush()
        print(f'run {run}: {len(rows)} rows in {time.time()-started:.0f}s', flush=True)
finally:
    server.terminate()
    try:
        server.wait(timeout=20)
    except subprocess.TimeoutExpired:
        server.kill()
    print('server down', flush=True)
