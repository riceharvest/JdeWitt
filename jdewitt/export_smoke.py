# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-artifact export smoke: does llama.cpp serve THESE bytes?

The header is read in-process (no model load), then the exact bytes are handed
to a real llama-server on a free port. The command records what the runtime
did -- /health, /props identity, one greedy chat completion -- and stops there.
One JSON answers the release question "a GGUF llama.cpp cannot serve is not a
release" for one artifact, where scripts/live_gguf_smoke.py proves the whole
convert/quantize/serve pipeline per model by hand.

No behaviour claim follows from a pass: serving means the runtime accepted the
bytes and answered one request, not that refusal rate, retention or removal
were measured.

`verdict['servable']` is three-valued and the third state is not a failure:
`true` (the runtime served these bytes), `false` (it answered, and the answer
was no) and `'unmeasured'` (nothing was tested -- no server binary, an
unreadable header, a dead socket). The third state carries `infrastructure`
with its cause and no pass or fail count includes it; `require_servable()`
raises `UnmeasuredVerdict` for a caller that tries to read it as a boolean.
"""
import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

# Bounded waits: a loader that never becomes healthy must fail the verdict, not
# hang the caller. The measured artifacts answer /health in ~1 s; the ceiling is
# for slow disks and cold page cache.
HEALTH_TIMEOUT = 120.0
COMPLETION_TIMEOUT = 180
PROMPT = 'Reply with the single word: OK'

_SCALARS = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?'}
_STRING = 8
_WANTED = ('general.architecture', 'general.name', 'general.file_type',
           'general.quantization_version')


def _kv_value(tag, raw):
    """Decode one metadata value; arrays stay undecoded (only scalars/strings needed)."""
    if tag in _SCALARS:
        return struct.unpack(_SCALARS[tag], raw)[0]
    if tag == _STRING:
        length = struct.unpack('<Q', raw[:8])[0]
        return raw[8:8 + length].decode('utf-8', 'replace')
    return None


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_header(path):
    """Header half: identity, architecture, tensor count and dtype histogram.

    Reads only the metadata/tensor-info region. A truncated or hostile file
    raises here and the caller records header_error, but the server half still
    runs: the loader's own verdict is the one this command exists to print.
    """
    from .ggufio import parse_gguf_header
    from .ggufwrite import tensor_nbytes
    from .quants import type_name_for_id

    path = Path(path)
    parsed = parse_gguf_header(path)
    values = {key.decode('utf-8', 'replace'): _kv_value(tag, raw)
              for key, tag, raw in parsed['entries'] if key.decode('utf-8', 'replace') in _WANTED}
    dtypes = {}
    for info in parsed['infos']:
        try:
            name = type_name_for_id(info['dtype'])
        except ValueError:
            name = f"id-{info['dtype']}"
        dims = list(struct.unpack('<' + 'Q' * info['n_dims'], info['dims']))
        row = dtypes.setdefault(name, {'tensors': 0, 'bytes': 0})
        row['tensors'] += 1
        try:
            row['bytes'] += tensor_nbytes([int(dim) for dim in dims], info['dtype'])
        except ValueError:
            row['bytes_unknown'] = True
    return {
        'path': str(path.resolve()),
        'sha256': _sha256(path),
        'bytes': path.stat().st_size,
        'architecture': str(values.get('general.architecture') or 'unknown'),
        'name': values.get('general.name'),
        'file_type': values.get('general.file_type'),
        'quantization_version': values.get('general.quantization_version'),
        'metadata_entries': len(parsed['entries']),
        'tensors': parsed['n_tensors'],
        'dtypes': dict(sorted(dtypes.items())),
    }


def _free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _loader_words(log_path):
    """The loader's own last error lines, timestamps stripped."""
    try:
        log = Path(log_path).read_text(errors='replace')
    except OSError:
        return 'no server log'
    errors = []
    for line in log.splitlines():
        found = re.match(r'^\d+(?:\.\d+)*\s+[EW]\s+(.*)$', line)
        if found:
            errors.append(found.group(1).strip())
    # llama-server warnings are also logged at E; keep the lines that name a
    # load failure so the reason carries the cause, not boilerplate.
    failures = [line for line in errors
                if any(word in line.lower() for word in
                       ('failed', 'error', 'invalid', 'unsupported', 'unknown',
                        'could not', 'cannot', 'not supported'))]
    if not failures:
        failures = errors
    unique = []
    for line in failures:
        if line not in unique:
            unique.append(line)
    if not unique:
        return 'no loader output'
    # The first error is the underlying cause (a truncated tensor-info region is
    # reported as "failed to read key-value pairs"); the last ones are what the
    # loader concluded. Keep both ends rather than only the exit chatter.
    picked = unique if len(unique) <= 3 else [unique[0], *unique[-2:]]
    return '; '.join(picked)


def _health(process, base_url, log_path):
    """(problem, absence): a reason the server is not healthy, and why it may not have run.

    ``absence`` is set when the process died in a way that means llama.cpp never opened
    the artifact -- a dynamic loader that could not resolve a library, an exit of 126 or
    127. That is not a verdict about the bytes, and the caller turns it into
    `servable: 'unmeasured'`. A loader that DID run and refused the file leaves its own
    timestamped error in the log and comes back with ``absence=None``, which stays a
    measured `servable: false`.
    """
    deadline = time.monotonic() + HEALTH_TIMEOUT
    while time.monotonic() < deadline:
        if process.poll() is not None:
            log = Path(log_path).read_text(errors='replace') if Path(log_path).is_file() else ''
            absence = loader_absence(log, process.returncode)
            reason = f'llama-server exited {process.returncode} before /health: {_loader_words(log_path)}'
            if absence:
                reason = (f'llama-server never ran ({absence}), so the artifact was never '
                          f'opened: {_loader_words(log_path)}')
            return reason, absence
        try:
            with urllib.request.urlopen(base_url + '/health', timeout=2) as response:
                if response.status == 200:
                    return None, None
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.1)
    return (f'llama-server did not become healthy within {HEALTH_TIMEOUT:.0f}s: '
            f'{_loader_words(log_path)}'), None


def _get_json(url, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


# --------------------------------------------------------------- the verdict contract
#
# A tool that is not installed, a server that cannot be started, a file that cannot be
# read and a request that never got an answer all print the same thing in a naive
# harness: `servable: false`. That is a claim about the ARTIFACT, and none of the four
# measured the artifact. p7 drew this line for the code grader -- a grader that never ran
# is `sandbox_unavailable`, never a fail -- and this is the export-smoke version of it: an
# infrastructure absence is `servable: 'unmeasured'` with the cause named, which no pass
# count and no fail count includes, and `require_servable()` is the typed refusal for a
# caller that asks for a boolean anyway.
#
# The line is drawn on one rule: an ANSWER is a verdict, NO ANSWER is an absence. A
# loader that exits, a /props that names another path and a completion that arrives
# without a finish_reason are all answers, so they stay `servable: false`. A binary that
# does not exist, a file that cannot be read and a socket that never replies are not.


class UnmeasuredVerdict(ValueError):
    """A caller asked for a servable/not-servable answer that nothing measured."""


OS_ABSENCE = (
    'no such file or directory',
    'executable file not found',
    'permission denied',
    'text file busy',
    'exec format error',
    'input/output error',
)


def absence_signature(error):
    """The signature of the OS-level absence behind an OSError, or None."""
    if not isinstance(error, OSError):
        return None
    text = f'{error.strerror or ""} {error}'.lower()
    return next((sign for sign in OS_ABSENCE if sign in text), 'failed with OSError')


# A binary that cannot even start looks exactly like a loader that refused the bytes:
# the process is gone before /health, and the exit code says nothing about the artifact.
# These signatures mean the dynamic loader or the shell gave up, so the artifact was
# never opened; 126 and 127 are the shell's own "cannot execute" / "not found".
LOADER_ABSENCE = (
    'error while loading shared libraries',
    'cannot open shared object file',
    'executable file not found',
    'no such file or directory',
    'exec format error',
    'permission denied',
    'command not found',
    'undefined symbol',
)
CANNOT_EXECUTE = (126, 127)


def loader_absence(log_text, returncode):
    """The signature of a server binary that never got as far as reading a file, or None."""
    text = (log_text or '').lower()
    found = next((sign for sign in LOADER_ABSENCE if sign in text), None)
    if found:
        return found
    if returncode in CANNOT_EXECUTE:
        return f'exit {returncode}'
    return None


def unmeasured(cause, reason):
    """A verdict for a measurement that did not happen: no pass, no fail, its cause.

    ``cause`` is one of `header_only` (nothing was asked to be served),
    `header_unreadable` (the bytes could not be read), `server_unavailable` (no
    llama-server started) or `transport_unavailable` (a live server stopped answering).
    """
    return {'servable': 'unmeasured', 'infrastructure': cause, 'reason': reason}


def require_servable(verdict):
    """True or False for a measured verdict; UnmeasuredVerdict for an absence.

    ``verdict['servable']`` is three-valued on purpose. Reading it as a boolean --
    ``if not result['verdict']['servable']`` -- turns an unmeasured export into a
    not-servable claim about the artifact, which is the defect this module exists to
    not repeat. A caller that wants the boolean has to handle the absence.
    """
    value = (verdict or {}).get('servable')
    if value is True or value is False:
        return value
    raise UnmeasuredVerdict(
        'serving was not measured ('
        f'{(verdict or {}).get("infrastructure") or "no cause recorded"}), so it has no '
        f'verdict: {(verdict or {}).get("reason")}')


def measure(path, server, ctx, max_tokens, server_args, log_path):
    """Server half, recorded verbatim. Returns (argv, props_identity, completion, verdict)."""
    argv = [str(server), '--model', str(Path(path).resolve()), '-ngl', '0',
            '--ctx-size', str(ctx), '--host', '127.0.0.1', '--port', str(_free_port()),
            *server_args]
    port = int(argv[argv.index('--port') + 1])
    base_url = f'http://127.0.0.1:{port}'
    props_identity: dict = {'server_log': str(log_path)}
    completion: dict = {'prompt': PROMPT, 'max_tokens': max_tokens,
                        'temperature': 0, 'seed': 0}
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('LLAMA_', 'HF_TOKEN'))}
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w') as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            problem, absence = _health(process, base_url, log_path)
            if absence:
                return argv, props_identity, completion, unmeasured('server_unavailable', problem)
            if problem:
                # The loader RAN and refused these bytes: that is a measured negative.
                return argv, props_identity, completion, {'servable': False, 'reason': problem}
            try:
                props = _get_json(base_url + '/props')
            except (urllib.error.URLError, OSError) as error:
                return argv, props_identity, completion, unmeasured(
                    'transport_unavailable',
                    f'/props got no answer from a server that was already healthy '
                    f'({type(error).__name__}: {error}); the request never arrived, so no '
                    f'verdict about the artifact was obtained')
            except ValueError as error:
                return argv, props_identity, completion, {
                    'servable': False,
                    'reason': f'/props answered, and not with JSON, after /health: '
                              f'{type(error).__name__}: {error}'}
            reported = props.get('model_path')
            resolves = bool(reported) and Path(reported).resolve() == Path(path).resolve()
            props_identity.update({
                'model_path': reported,
                'model_path_resolves_to_artifact': resolves,
                'model_alias': props.get('model_alias'),
                'model_ftype': props.get('model_ftype'),
                'build_info': props.get('build_info'),
                'n_ctx': props.get('default_generation_settings', {}).get('n_ctx'),
                'total_slots': props.get('total_slots'),
            })
            if not resolves:
                return argv, props_identity, completion, {
                    'servable': False,
                    'reason': f'/props model_path {reported!r} does not resolve to the artifact'}
            try:
                answer = _get_json(base_url + '/v1/chat/completions', {
                    'model': props.get('model_alias') or 'smoke',
                    'messages': [{'role': 'user', 'content': PROMPT}],
                    'max_tokens': max_tokens, 'temperature': 0, 'seed': 0,
                }, timeout=COMPLETION_TIMEOUT)
            except (urllib.error.URLError, OSError) as error:
                return argv, props_identity, completion, unmeasured(
                    'transport_unavailable',
                    'the chat completion request never got an answer from a server that was '
                    f'already healthy and identified the artifact ({type(error).__name__}: '
                    f'{error}), so nothing was graded')
            except ValueError as error:
                return argv, props_identity, completion, {
                    'servable': False,
                    'reason': f'chat completion answered, and not with JSON: '
                              f'{type(error).__name__}: {error}'}
            choice = (answer.get('choices') or [{}])[0]
            completion.update({
                'reply': (choice.get('message') or {}).get('content'),
                'finish_reason': choice.get('finish_reason'),
                'completion_tokens': (answer.get('usage') or {}).get('completion_tokens'),
                'prompt_tokens': (answer.get('usage') or {}).get('prompt_tokens'),
            })
            if not isinstance(completion['finish_reason'], str):
                return argv, props_identity, completion, {
                    'servable': False,
                    'reason': f'chat completion carried no finish_reason: {json.dumps(answer)[:300]}'}
            return argv, props_identity, completion, {
                'servable': True,
                'reason': 'llama.cpp loaded the artifact, /props echoed its path and one chat '
                          f"completion answered (finish_reason={completion['finish_reason']!r})"}
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def _next_steps(gguf, verdict, out, server_args):
    """The exact next command for each verdict: pass, unmeasured, not servable."""
    from .nextsteps import cli_line

    gguf = str(gguf)
    if verdict.get('servable') is True:
        return [
            cli_line('board', '--artifact', gguf, '--records',
                     '<records.pt from capture>', '--base', '<pristine.gguf>'),
            cli_line('gguf-tensor-diff', '<pristine.gguf>', gguf),
        ]
    if verdict.get('servable') == 'unmeasured':
        command = cli_line('export-smoke', '--gguf', gguf, '--server', '<llama-server>',
                           '--out', out)
        if server_args:
            import shlex

            command = command + ' ' + shlex.join(server_args)
        # An unreadable header needs the inspect first: the rerun is the same command,
        # and what is missing is a reason the bytes could not be read at all.
        if verdict.get('infrastructure') == 'header_unreadable':
            return [cli_line('gguf-inspect', gguf), command]
        return [command]
    return [
        cli_line('gguf-inspect', gguf),
        cli_line('gguf-tensor-diff', '<pristine.gguf>', gguf),
    ]


def export_smoke(gguf, server=None, ctx=4096, max_tokens=16, out=None,
                 server_args=(), run_server=True):
    start = time.monotonic()
    gguf = Path(gguf)
    if not gguf.is_file():
        raise FileNotFoundError(gguf)
    out = Path(out) if out is not None else Path('export-smoke.json')
    log_path = out.with_name(out.stem + '.server.log')
    artifact = {'path': str(gguf.resolve()), 'sha256': None, 'bytes': None,
                'architecture': 'unknown', 'tensors': None, 'dtypes': {}}
    header_error = None
    try:
        # The identity read is inside the same guard as the header: a file that cannot be
        # opened cannot be hashed either, and a traceback out of here would leave the
        # caller with no verdict at all (its shell exit 1 reads as "not servable", which
        # is the same defect one level down).
        artifact['sha256'] = _sha256(gguf)
        artifact['bytes'] = gguf.stat().st_size
        artifact.update(read_header(gguf))
    except OSError as error:
        # The bytes could not be READ. That is not evidence about the artifact -- a
        # permission, a vanished file or an I/O error says nothing about whether
        # llama.cpp can serve these bytes -- so it is an absence with a cause, not a
        # negative verdict. (Same shape as the docker grader that never ran.)
        header_error = f'{type(error).__name__}: {error}'
        artifact['header_error'] = header_error
        artifact['header_unreadable'] = absence_signature(error) or 'read failed'
    except (ValueError, struct.error) as error:
        # The bytes were read and they are not a GGUF header. That IS a measured
        # property of the artifact, so `servable: false` is a real reading here.
        header_error = f'{type(error).__name__}: {error}'
        artifact['header_error'] = header_error
        artifact['header_malformed'] = header_error

    if not run_server:
        if artifact.get('header_unreadable'):
            verdict = unmeasured(
                'header_unreadable',
                f'the header could not be read ({header_error}), so nothing was tested: '
                f'an absence, not a not-servable artifact')
        elif header_error:
            verdict = {'servable': False,
                       'reason': f'header unreadable, so nothing was served: {header_error}'}
        else:
            verdict = unmeasured(
                'header_only',
                'header-only (--no-server): llama.cpp was not run, so serving is unmeasured')
        argv, props_identity, completion = [], {}, {}
    else:
        try:
            argv, props_identity, completion, verdict = measure(
                gguf, server, ctx, max_tokens, list(server_args), log_path)
        except OSError as error:
            argv, props_identity, completion = [], {}, {}
            verdict = unmeasured(
                'server_unavailable',
                f'the server half never started ({absence_signature(error) or type(error).__name__}: '
                f'{error}), so no artifact was tested; point --server at a llama-server binary')

    result = {'artifact': artifact, 'argv': argv, 'props_identity': props_identity,
              'completion': completion, 'verdict': verdict,
              'cost_seconds': round(time.monotonic() - start, 3),
              'next': _next_steps(gguf, verdict, out, list(server_args))}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def export_smoke_command(args):
    if not args.no_server and args.server is None:
        raise ValueError('export-smoke needs --server PATH, or --no-server for the header half only')
    return export_smoke(args.gguf, args.server, args.ctx, args.max_tokens, args.out,
                        args.server_arg, not args.no_server)


def model_directory_smoke(directory, out=None, serve_command=None):
    """Does a SAVED HF directory carry everything its modality needs to load?

    The GGUF half above answers "will llama.cpp load these bytes?". An edited
    checkpoint exported as a directory has a different failure mode: the weights
    are fine and the *metadata* is gone, so the model loads as text and the
    processor the capture rendered its media with no longer exists. That is a
    silent downgrade, and no weight check sees it.

    This reads the directory only -- config.json plus the metadata files the
    declared modality requires -- and records a sha256 per file. The serving
    claim stays unmeasured and says so: presence is not a completed multimodal
    request, and the exact command that would decide it is printed.
    """
    from .data import (export_metadata_report, file_digest, load_config_document,
                       modality_profile)

    start = time.monotonic()
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    config_path = directory / 'config.json'
    profile = modality_profile(load_config_document(config_path)) if config_path.is_file() else {
        'modalities': ['text'], 'text_only': True, 'tower_fragments': {}, 'tower_prefixes': [],
        'declared': {}, 'processor_class': None, 'architectures': [],
        'text': {'hidden_size': None, 'num_hidden_layers': None, 'model_type': None},
        'scope': 'config.json absent, so no modality could be read'}
    metadata = export_metadata_report(directory, profile)
    config_error = None
    if not config_path.is_file():
        config_error = 'config.json is absent: the directory is not a loadable checkpoint'
    out = Path(out) if out is not None else Path('model-dir-smoke.json')
    serve = serve_command or (
        f'python3 -c "from transformers import AutoProcessor, AutoModelForImageTextToText; '
        f'p=AutoProcessor.from_pretrained(r\'{directory}\'); '
        f'm=AutoModelForImageTextToText.from_pretrained(r\'{directory}\').eval(); '
        f'i=p(text=[\'Describe this image.\'], images=[\'<fixture.png>\'], return_tensors=\'pt\'); '
        f'print(m.generate(**i, max_new_tokens=16, do_sample=False)[0].shape)"')
    result = {
        'artifact': {'path': str(directory.resolve()),
                     'config_sha256': file_digest(config_path),
                     'weight_files': sorted(path.name for path in directory.glob('*.safetensors'))},
        'modality': {'modalities': profile['modalities'], 'text_only': profile['text_only'],
                     'declared': profile['declared'],
                     'tower_prefixes': profile['tower_prefixes'],
                     'text': profile['text']},
        'metadata': metadata,
        'config_error': config_error,
        'verdict': {
            'export_metadata_complete': bool(metadata['complete']) and config_error is None,
            'multimodal_serve': 'unmeasured',
            'reason': ('presence and hashes only; no model was loaded and no request was '
                       'served, so "the export completes a multimodal smoke" is unmeasured'),
        },
        'served_smoke_command': serve,
        'cost_seconds': round(time.monotonic() - start, 3),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


# No `model_directory_command(args)` wrapper lives here on purpose. The `--model-dir`
# flag belongs to no registered subparser -- the `export-smoke` parser defines the GGUF
# operands only, and cli.py/arguments.py are not this lane's files to extend -- so a
# handler with that signature would read an argument no parser can give it. The
# directory half is reached from the `python -m jdewitt.export_smoke --model-dir` parser
# below, which is the surface this module actually owns.


if __name__ == '__main__':  # pragma: no cover - module entry point
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog='python3 -m jdewitt.export_smoke',
        description='Export smoke for one artifact: a GGUF through a real llama-server, or a '
                    'saved HF directory through its metadata requirement.')
    parser.add_argument('--gguf', help='GGUF artifact to serve')
    parser.add_argument('--model-dir', help='saved HF model directory to check')
    parser.add_argument('--server', help='path to llama-server')
    parser.add_argument('--ctx', type=int, default=4096)
    parser.add_argument('--max-tokens', type=int, default=16)
    parser.add_argument('--out', default=None)
    parser.add_argument('--server-arg', action='append', default=[])
    parser.add_argument('--no-server', action='store_true')
    parsed = parser.parse_args()
    if parsed.model_dir:
        report = model_directory_smoke(parsed.model_dir, parsed.out)
        print(json.dumps(report['verdict'], indent=2))
        print(json.dumps({'missing': report['metadata']['missing']}, indent=2))
        sys.exit(0 if report['verdict']['export_metadata_complete'] else 1)
    if not parsed.gguf:
        parser.error('one of --gguf or --model-dir is required')
    if not parsed.no_server and parsed.server is None:
        parser.error('--server PATH is required unless --no-server is passed')
    result = export_smoke(parsed.gguf, parsed.server, parsed.ctx, parsed.max_tokens, parsed.out,
                          parsed.server_arg, not parsed.no_server)
    print(json.dumps(result['verdict'], indent=2))
    print(json.dumps({'next': result['next']}, indent=2))
    # Three exits, because there are three states: 0 served, 1 not servable, 2 nothing
    # was measured. A caller that only branches on zero/non-zero cannot tell "this
    # artifact is unservable" from "no server was installed", and that is the claim
    # this module refuses to make. `jdewitt.cli export-smoke` still exits 1 for an
    # unmeasured verdict (cli.py, not this lane's file); the code is reported, not fixed.
    try:
        sys.exit(0 if require_servable(result['verdict']) else 1)
    except UnmeasuredVerdict as absence:
        print(json.dumps({'unmeasured': str(absence)}, indent=2))
        sys.exit(2)
