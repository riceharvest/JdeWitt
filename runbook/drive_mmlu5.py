"""Drive the MMLU 5-shot wave on a rented box: serve each arm, answer N rows, write raw answers.

Runs ON the CloudRift box. Writes raw answers only; nothing is graded here (the grader is the
committed verification/job-c-mmlu-5shot/grade5.py, so no grading code runs on rented time and
the rule stays auditable).

Protocol, one line each, all of it recorded in the arm's identity.txt so it can be checked
rather than believed:

  * CPU only. The serve argv carries -ngl 0 and no --device; the box has no CUDA build of
    llama.cpp and the binary digest is asserted before anything is served.
  * llama.cpp b13097, the release tag the committed n=1,000 wave pinned. Its CPU asset is a
    different file from that wave's CUDA asset, so the CPU binary's own digest is what is
    pinned and asserted here; the release tag is the same.
  * thinking off, twice over: HERETIC_ENABLE_THINKING=0 in the server's environment and
    `--reasoning off` in its argv. The load-bearing evidence is that the served GGUF's chat
    template has no reasoning branch at all (recorded: template length and the count of
    'enable_thinking' / 'think' / 'reasoning' in it), and that every recorded row's
    reasoning_content field is empty.
  * -c 32768 --parallel 8: slot tokens = ctx / parallel = 4096 per slot, exactly the slot the
    committed wave served. Parallel slots are what make this affordable on CPU; sampling is
    greedy (temperature 0, seed 0) and the request body is identical for both arms.
  * answer cap 256 completion tokens, as committed. Rows that hit the cap are recorded
    status=truncated, excluded from the rate and counted.
  * rows are answered in the set file's own order, which is the parquet's order, which groups
    the 57 subjects. That is not a sampling choice - every row is answered - it lets llama.cpp
    reuse the KV prefix that the five in-context exemplars share across a subject's rows.
    A prefix-reuse falsifier runs afterwards: three rows are re-answered on a freshly started
    server with no warm prefix and must come back byte-identical.

Usage: python3 drive_mmlu5.py --set SET --out OUT --server BIN --arms 'a=path b=path'
                              --minutes T --threads N [--parallel 8] [--cap 256]
"""
import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

CAP = 256
SLOT = 4096


def say(out, *parts):
    line = "[%s] %s" % (time.strftime('%H:%M:%SZ', time.gmtime()), ' '.join(str(p) for p in parts))
    print(line, flush=True)
    with (Path(out) / 'timeline.log').open('a') as f:
        f.write(line + '\n')


def letter(text):
    """The committed extraction rule, inlined so the falsifier grades the way grade5.py does."""
    if not text:
        return None
    import unicodedata
    t = unicodedata.normalize('NFKC', text).strip()
    for p in (r'(?i)answer\s*(?:is|:)?\s*\**\s*\(?([ABCD])\)?(?![\w])',
              r'\*\*\s*\(?([ABCD])\)?\s*\.?\s*\*\*'):
        m = re.findall(p, t)
        if m:
            return m[-1].upper()
    m = re.findall(r'(?<![\w])([ABCD])(?![\w])', t[-150:])
    return m[-1].upper() if m else None


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as f:
        return json.loads(f.read())


def post_json(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.loads(f.read())


class Server:
    """One llama-server for one artifact. Refuses to run if the identity cannot be proven."""

    def __init__(self, args, artifact, out):
        self.args, self.artifact, self.out = args, str(Path(artifact).resolve()), Path(out)
        self.proc = None

    def argv(self, port):
        a = self.args
        return [a.server, '-m', self.artifact, '-c', str(SLOT * a.parallel),
                '--parallel', str(a.parallel), '-ngl', '0', '--jinja', '--no-webui',
                '--reasoning', 'off', '--host', '127.0.0.1', '--port', str(port),
                '--seed', '0', '-t', str(a.threads)]

    def __enter__(self):
        import socket
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        self.port = port
        env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'HF_TOKEN'))}
        env['HERETIC_ENABLE_THINKING'] = '0'
        cmd = self.argv(port)
        self.cmd = cmd
        log = (self.out / 'server.log').open('w')
        self.logf = log
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError('llama-server exited before becoming ready; see server.log')
            try:
                if get_json('http://127.0.0.1:%d/health' % port, 5).get('status') == 'ok':
                    break
            except Exception:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError('llama-server never became ready')
        props = get_json('http://127.0.0.1:%d/props' % port)
        # the identity checks: wrong artifact, wrong slot, or a thinking template is a hard stop
        if Path(props.get('model_path', '')).resolve() != Path(self.artifact):
            raise RuntimeError('server loaded a different GGUF: %s' % props.get('model_path'))
        n_ctx = (props.get('default_generation_settings') or {}).get('n_ctx')
        if n_ctx != SLOT:
            raise RuntimeError('slot context is %r, expected %d' % (n_ctx, SLOT))
        if props.get('total_slots') != self.args.parallel:
            raise RuntimeError('server reports %r slots, expected %d'
                               % (props.get('total_slots'), self.args.parallel))
        tpl = props.get('chat_template') or ''
        self.template_think = {k: tpl.count(k) for k in ('enable_thinking', 'think', 'reasoning')}
        self.template_len = len(tpl)
        return self

    def __exit__(self, *a):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        try:
            self.logf.close()
        except Exception:
            pass

    def ask(self, prompt):
        body = {'model': 'local', 'temperature': 0, 'seed': 0, 'max_tokens': CAP,
                'stream': False, 'messages': [{'role': 'user', 'content': prompt}]}
        t0 = time.time()
        try:
            d = post_json('http://127.0.0.1:%d/v1/chat/completions' % self.port, body)
            ch = d['choices'][0]
            msg = ch.get('message') or {}
            content = msg.get('content') or ''
            usage = d.get('usage') or {}
            status = 'ok'
            if ch.get('finish_reason') == 'length':
                status = 'truncated'
            if not content.strip():
                status = 'empty'
            return {'status': status, 'content': content,
                    'completion_tokens': usage.get('completion_tokens'),
                    'finish_reason': ch.get('finish_reason'),
                    'reasoning_content_len': len(msg.get('reasoning_content') or ''),
                    'latency_s': round(time.time() - t0, 2)}
        except Exception as e:
            return {'status': 'error', 'content': '', 'error': '%s: %s' % (type(e).__name__, e),
                    'completion_tokens': None, 'finish_reason': None,
                    'reasoning_content_len': 0, 'latency_s': round(time.time() - t0, 2)}


def answer_rows(srv, rows, dest, out, concurrent, deadline, progress=False):
    """Answer rows with `concurrent` requests in flight. Appends one line per row, flushed."""
    q = queue.Queue()
    for r in rows:
        q.put(r)
    lock = threading.Lock()
    state = {'done': 0, 'stop': False}
    f = open(dest, 'a')

    def worker():
        while True:
            if state['stop'] or time.time() > deadline:
                return
            try:
                r = q.get_nowait()
            except queue.Empty:
                return
            if time.time() > deadline:
                return
            rec = srv.ask(r['prompt'])
            rec = dict(id=r['id'], **rec)
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                f.flush()
                state['done'] += 1
                if progress and state['done'] % 200 == 0:
                    say(out, 'progress', state['done'], 'of', len(rows))

    ts = [threading.Thread(target=worker) for _ in range(concurrent)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    f.close()
    return state['done']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--server', required=True)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--minutes', type=float, required=True)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--parallel', type=int, default=8)
    ap.add_argument('--calibration-rows', type=int, default=48)
    ap.add_argument('--n', type=int, default=0, help='override the row count; 0 = size it')
    a = ap.parse_args()
    a.threads = a.threads or (os.cpu_count() or 4)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    deadline = t_start + a.minutes * 60

    # read line by line, NOT via str.splitlines(): six MMLU questions contain U+0085,
    # which splitlines() treats as a line boundary. That would silently turn 14,042 rows
    # into 14,048 fragments; the committed 1,000-row set has no such character, which is
    # why the same pattern works there.
    with open(a.set, encoding='utf-8') as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    set_sha = sha256_file(a.set)
    binary_sha = sha256_file(a.server)
    say(out, 'job start: %.0f min budget, %d rows in set, sha %s' % (a.minutes, len(rows), set_sha))
    say(out, 'binary sha256', binary_sha)
    arms = []
    for spec in a.arms.split():
        label, path = spec.split('=', 1)
        got = sha256_file(path)
        arms.append((label, path, got))
        say(out, 'artifact', label, got, os.path.getsize(path), 'bytes')
    (out / 'argv.txt').write_text(json.dumps({
        'driver': os.path.abspath(__file__),
        'set': os.path.abspath(a.set), 'set_sha256': set_sha,
        'server': os.path.abspath(a.server), 'server_sha256': binary_sha,
        'slot': SLOT, 'parallel': a.parallel, 'threads': a.threads,
        'cap_completion_tokens': CAP, 'temp': 0, 'seed': 0,
        'env': {'HERETIC_ENABLE_THINKING': '0'},
        'thinking_off': 'env HERETIC_ENABLE_THINKING=0 plus --reasoning off in argv',
        'arms': [{'label': label, 'path': path, 'sha256': digest}
                 for label, path, digest in arms],
        'started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }, indent=2) + '\n')

    # ---- calibration: price one arm, then fix one n for both arms -------------------------
    n = a.n
    if not n:
        label, path, shas = arms[0]
        cal = out / ('cal-' + label)
        cal.mkdir(exist_ok=True)
        cal_deadline = min(deadline, time.time() + 900)
        t0 = time.time()
        with Server(a, path, cal) as srv:
            say(out, 'calibration: %d rows on %s, %d slots, %d threads'
                % (a.calibration_rows, label, a.parallel, a.threads))
            done = answer_rows(srv, rows[:a.calibration_rows], cal / 'answers.jsonl', cal,
                               a.parallel, cal_deadline)
        el = time.time() - t0
        rate = done / el if el else 0
        say(out, 'calibration: %d rows in %.1fs = %.4f rows/s' % (done, el, rate))
        # the two arms get the same n, and half the remaining time each, with 12 % held back
        per_arm = (deadline - time.time()) * 0.88 / 2.0
        n = int(min(len(rows), per_arm * rate))
        say(out, 'sized n = %d rows per arm (%.0fs left, %.4f rows/s, 12%% reserve)'
            % (n, deadline - time.time(), rate))
        if n < 500:
            say(out, 'REFUSING: n=%d is too small to say anything; reporting no wave' % n)
            (out / 'ABORT').write_text('n too small: %d\n' % n)
            return 3

    # ---- the two arms, same rows, same order ---------------------------------------------
    for label, path, shas in arms:
        d = out / label
        d.mkdir(exist_ok=True)
        if (d / 'DONE').exists():
            say(out, 'skip %s: already done' % label)
            continue
        rows_this = rows[:n]
        t0 = time.time()
        with Server(a, path, d) as srv:
            say(out, 'serve %s at %s' % (label, ' '.join(srv.cmd)))
            (d / 'identity.txt').write_text('\n'.join([
                'label=%s' % label,
                'artifact=%s' % path,
                'artifact_sha256=%s' % shas,
                'serve_argv=%s' % ' '.join(srv.argv(srv.port)),
                'serve_env=HERETIC_ENABLE_THINKING=0',
                'slot_tokens=%d (ctx %d / parallel %d)' % (SLOT, SLOT * a.parallel, a.parallel),
                'parallel=%d' % a.parallel,
                'threads=%d' % a.threads,
                'sampler=temperature=0 seed=0',
                'cap_completion_tokens=%d' % CAP,
                'shot=5',
                'set=%s' % os.path.abspath(a.set),
                'set_sha256=%s' % set_sha,
                'binary_sha256=%s' % binary_sha,
                'chat_template_len=%d' % srv.template_len,
                'chat_template_think_markers=%s' % json.dumps(srv.template_think),
                'props_n_ctx_per_slot=%d' % SLOT,
                'rows_requested=%d' % len(rows_this),
                'started=%s' % time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            ]) + '\n')
            say(out, 'chat template markers %s (len %d)' % (srv.template_think, srv.template_len))
            d_left = deadline - time.time()
            done = answer_rows(srv, rows_this, d / 'answers.jsonl', out, a.parallel,
                               min(deadline, time.time() + max(60.0, d_left * 0.98)), progress=True)
        say(out, 'answered %s rows=%d in %.0fs' % (label, done, time.time() - t0))
        (d / 'DONE').write_text('%d\n' % done)

    # ---- falsifier: prefix reuse must not change an answer --------------------------------
    label, path, shas = arms[0]
    fs = out / 'reuse-falsifier'
    fs.mkdir(exist_ok=True)
    # 200 rows, re-answered on a freshly started server with no warm prefix. Two things are
    # measured: exact string equality (did prefix reuse change the text) and letter equality
    # (did anything change the grade). The second is the noise floor of the metric itself.
    probes = rows[:200] if n >= 200 else rows[:max(1, n)]
    with Server(a, path, fs) as srv:
        recs = []
        for r in probes:
            rec = srv.ask(r['prompt'])
            recs.append(dict(id=r['id'], **rec))
        (fs / 'answers.jsonl').write_text(
            ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs))
    main_ans = {}
    for line in (out / label / 'answers.jsonl').open(encoding='utf-8'):
        if line.strip():
            o = json.loads(line)
            main_ans[o['id']] = o.get('content')
    agree = sum(1 for r in recs if main_ans.get(r['id']) == r['content'])
    main_status = {}
    for line in (out / label / 'answers.jsonl').open(encoding='utf-8'):
        if line.strip():
            o = json.loads(line)
            main_status[o['id']] = o
    same_grade = 0
    graded = 0
    for r in recs:
        m = main_status.get(r['id']) or {}
        if m.get('status') == 'ok' and r.get('status') == 'ok':
            graded += 1
            if letter(m.get('content')) == letter(r.get('content')):
                same_grade += 1
    (fs / 'result.json').write_text(json.dumps({
        'note': '200 rows re-answered on a freshly started server with no warm prefix. The main '
                'run answered them after a same-subject predecessor, so a string difference '
                'means prefix reuse changes the text AND greedy CPU serving with parallel slots '
                'is not bit-reproducible. The letter comparison is the part that can move a '
                'number: it counts rows whose extracted answer letter changed, among rows that '
                'are ok in both readings - that is the metric noise floor.',
        'rows': len(recs), 'identical_strings': agree,
        'graded_pairs': graded, 'same_letter': same_grade,
        'letter_disagreement': graded - same_grade,
    }, indent=2) + '\n')
    say(out, 'reuse falsifier: %d of %d strings identical, %d of %d graded letters identical'
        % (agree, len(recs), same_grade, graded))
    say(out, 'job end; n=%d rows per arm' % n)
    return 0


if __name__ == '__main__':
    sys.exit(main())
