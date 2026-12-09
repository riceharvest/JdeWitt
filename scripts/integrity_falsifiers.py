#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The revert/sidecar/stream/inode falsifiers, runnable against ANY tree.

Each case is a defect dogfood-abuse measured, reduced to the smallest command that
reproduces it. The harness prints the exact argv it ran, the exit code, the bytes it
hashed before and after, and PASS/FAIL for the property the fix must hold. The point is
to run it twice: once against the tree the defects were measured at (every case FAILS)
and once against the tree that claims to fix them (every case PASSES). A case that
passes on the unfixed tree is not a falsifier, and this script says so.

    python3 scripts/integrity_falsifiers.py --tree /path/to/tree            # all cases
    python3 scripts/integrity_falsifiers.py --tree . --case R1 R5 C1
    python3 scripts/integrity_falsifiers.py --tree . --list

The CLI is run as a subprocess with PYTHONPATH pointing at the tree under test, so no
import of the tree under test leaks into this process, and a traceback in the child is
visible as a traceback rather than as an exception here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_FALLBACKS = ('/mnt/ssd/b70-venv/bin/python', shutil.which('python3'), sys.executable)
OVERLAY_HINTS = ('/tmp/p0-gguf-overlay',)

CASES = {}


def case(name, title):
    def register(function):
        function.title = title
        CASES[name] = function
        return function
    return register


# ------------------------------------------------------------------ harness plumbing

class Tree:
    """One tree under test: its interpreter, its environment, and a scratch directory."""

    def __init__(self, root, scratch, *, interpreter=None):
        self.root = Path(root).resolve()
        self.scratch = Path(scratch)
        self.python = interpreter or _pick_interpreter(self.root)
        self.env = dict(os.environ)
        parts = [part for part in (os.environ.get('JDEWITT_GGUF_OVERLAY'), *OVERLAY_HINTS)
                 if part and (Path(part) / 'gguf').is_dir()]
        self.env['PYTHONPATH'] = os.pathsep.join([*parts[:1], str(self.root)])
        self.env['PYTHONDONTWRITEBYTECODE'] = '1'
        self.calls = []

    def argv(self, *args):
        return [self.python, '-m', 'jdewitt.cli', *[str(a) for a in args]]

    def run(self, *args, timeout=600, check_json=True, env=None):
        argv = self.argv(*args)
        started = time.time()
        done = subprocess.run(argv, capture_output=True, text=True, cwd=str(self.scratch),
                              env=env or self.env, timeout=timeout)
        document = None
        if check_json:
            for stream in (done.stdout, done.stderr):
                try:
                    document = json.loads(stream) if stream.strip() else None
                except json.JSONDecodeError:
                    document = None
                if document is not None:
                    break
        call = {'argv': ' '.join(argv), 'rc': done.returncode, 'stdout': done.stdout,
                'stderr': done.stderr, 'seconds': round(time.time() - started, 2),
                'document': document}
        self.calls.append(call)
        return call

    def run_python(self, script, timeout=600):
        done = subprocess.run([self.python, '-c', script], capture_output=True, text=True,
                              cwd=str(self.scratch), env=self.env, timeout=timeout)
        return done


def _pick_interpreter(root):
    probe = ('import importlib\n'
             'for name in ("numpy", "gguf"):\n'
             '    importlib.import_module(name)\n')
    for candidate in PY_FALLBACKS:
        if not candidate or not Path(candidate).exists():
            continue
        env = dict(os.environ)
        parts = [part for part in (os.environ.get('JDEWITT_GGUF_OVERLAY'), *OVERLAY_HINTS)
                 if part and (Path(part) / 'gguf').is_dir()]
        env['PYTHONPATH'] = os.pathsep.join([*parts[:1], str(root)])
        try:
            done = subprocess.run([candidate, '-c', probe], capture_output=True, text=True,
                                  env=env, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode == 0:
            return candidate
    raise SystemExit('no interpreter with numpy+gguf found; set JDEWITT_GGUF_OVERLAY')


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for piece in iter(lambda: handle.read(1 << 22), b''):
            digest.update(piece)
    return digest.hexdigest()


def build_fixture(tree, path, *, tensors=5, rows=256, cols=1024, seed=17):
    """A synthetic multi-tensor GGUF written with the tree's own codecs."""
    script = f'''
import sys
sys.path.insert(0, {str(tree.root)!r})
import numpy as np
import gguf
from jdewitt.quants import CODECS

LAYOUT = [('blk.0.w.weight', {rows}, {cols}, 'Q4_K'),
          ('blk.1.w.weight', {max(rows // 2, 32)}, {cols}, 'Q6_K'),
          ('blk.2.w.weight', {max(rows // 4, 32)}, {cols}, 'Q8_0'),
          ('blk.3.w.weight', {max(rows // 4, 32)}, {cols}, 'Q4_0'),
          ('blk.0.w.bias', {rows}, None, 'F32')][:{tensors}]
rng = np.random.default_rng({seed})
writer = gguf.GGUFWriter({str(path)!r}, 'llama')
for name, nrows, ncols, codec in LAYOUT:
    shape = (nrows,) if ncols is None else (nrows, ncols)
    array = rng.normal(0, 0.05, shape).astype(np.float32)
    if codec == 'F32':
        writer.add_tensor(name, array)
        continue
    _bs, els, encode, _decode = CODECS[codec]
    flat = np.ascontiguousarray(array).reshape(-1)
    raw = np.asarray(encode(flat), dtype=np.uint8).reshape(-1)
    per_row = raw.size // nrows
    writer.add_tensor(name, raw.reshape(nrows, per_row), raw_shape=(nrows, per_row),
                      raw_dtype=getattr(gguf.GGMLQuantizationType, codec))
writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file()
writer.close()
print('written')
'''
    done = tree.run_python(script)
    if done.returncode != 0:
        raise AssertionError(f'fixture failed: {done.stdout} {done.stderr[-2000:]}')
    return path


def delta_npy(tree, artifact, name, out, *, factor=0.05):
    """A float32 delta npy for one tensor of ``artifact``, in the writer's own shape.

    The shape comes from the tree's own ``_tensor_info`` rather than from this script:
    the writers reject a delta whose stored shape differs, and a harness that guessed
    the dimension order would be testing its own guess. The delta is a constant, which
    is all an edit needs to move bytes.
    """
    script = f'''
import sys
sys.path.insert(0, {str(tree.root)!r})
import numpy as np
from gguf import GGUFReader
from jdewitt.ggufio import _tensor_info
reader = GGUFReader({str(artifact)!r})
shape = _tensor_info(reader, {name!r})[-1]
delta = np.full(shape, {float(factor)}, dtype=np.float32)
np.save({str(out)!r}, delta)
print(delta.size)
'''
    done = tree.run_python(script)
    if done.returncode != 0:
        raise AssertionError(f'delta failed: {done.stdout} {done.stderr[-2000:]}')
    return out


def delta_gguf(tree, artifact, out, *, factor=0.05, tensor=None):
    """A delta GGUF built by the tree's own `gguf-delta-pack`, in the writer's shape.

    Same reasoning as :func:`delta_npy`: the shape is the one the writer validates
    against, taken from the tree's own ``_tensor_info``, and the value is a constant so
    the edit is deterministic.
    """
    script = f'''
import os, sys
sys.path.insert(0, {str(tree.root)!r})
import numpy as np
from gguf import GGUFReader
from jdewitt.ggufio import _tensor_info
reader = GGUFReader({str(artifact)!r})
want = {tensor!r}
for t in reader.tensors:
    if want is not None and t.name != want:
        continue
    shape = _tensor_info(reader, t.name)[-1]
    np.save(f'{str(out)}.' + t.name + '.npy',
            np.full(shape, {float(factor)}, dtype=np.float32))
    print(t.name, int(np.prod(shape)))
'''
    done = tree.run_python(script)
    if done.returncode != 0:
        raise AssertionError(f'delta build failed: {done.stdout} {done.stderr[-2000:]}')
    specs = []
    for line in done.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            specs.append(f"{parts[0]}={out}.{parts[0]}.npy")
    return specs


def traceback_in(call):
    text = (call.get('stderr') or '') + (call.get('stdout') or '')
    return 'Traceback (most recent call last)' in text


class Report:
    def __init__(self, name, title):
        self.name, self.title = name, title
        self.notes, self.checks, self.calls = [], [], []

    def note(self, text):
        self.notes.append(text)

    def check(self, label, ok, detail=''):
        self.checks.append({'label': label, 'ok': bool(ok), 'detail': detail})
        return ok

    @property
    def ok(self):
        return all(row['ok'] for row in self.checks)


def _scratch(tree, name):
    directory = tree.scratch / name
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory


def _edited_with_npz_sidecar(tree, work, *, base=None):
    """An artifact, a tool-produced npz sidecar, and the digests that identify them."""
    pristine = work / 'pristine.gguf'
    if base is not None:
        shutil.copy2(base, pristine)
    else:
        build_fixture(tree, pristine)
    edited = work / 'edited.gguf'
    shutil.copy2(pristine, edited)
    sidecar = work / 'edited.gguf.revert.npz'
    script = f'''
import sys
sys.path.insert(0, {str(tree.root)!r})
from jdewitt.ggufio import save_whole_file_revert
import numpy as np, os
# One in-tensor byte change is enough: the sidecar keeps the whole pre-edit file.
path = {str(edited)!r}
with open(path, 'r+b') as handle:
    handle.seek(4096)
    byte = handle.read(1)
    handle.seek(4096)
    handle.write(bytes([byte[0] ^ 0x01]))
info = save_whole_file_revert({str(pristine)!r}, path, {str(sidecar)!r})
print(json_line := __import__('json').dumps(info))
'''
    done = tree.run_python(script)
    if done.returncode != 0:
        raise AssertionError(f'sidecar build failed: {done.stdout} {done.stderr[-2000:]}')
    return pristine, edited, sidecar


def _edited_with_log_sidecar(tree, work, *, base=None):
    """An artifact patched in place with a JWREVERT2 log, plus both digests."""
    pristine = work / 'pristine.gguf'
    if base is not None:
        shutil.copy2(base, pristine)
    else:
        build_fixture(tree, pristine)
    patched = work / 'patched.gguf'
    shutil.copy2(pristine, patched)
    sidecar = work / 'patched.gguf.revert.log'
    delta = delta_npy(tree, patched, 'blk.0.w.weight', work / 'd0.npy')
    script = f'''
import sys
sys.path.insert(0, {str(tree.root)!r})
import numpy as np
from jdewitt.ggufio import edit_tensors_inplace
report = edit_tensors_inplace({str(patched)!r},
                              {{'blk.0.w.weight': np.load({str(delta)!r})}},
                              revert_path={str(sidecar)!r})
print(report['patched_sha256'])
'''
    done = tree.run_python(script)
    if done.returncode != 0:
        raise AssertionError(f'log sidecar build failed: {done.stdout} {done.stderr[-2000:]}')
    return pristine, patched, sidecar


# ----------------------------------------------------------------------------- cases

@case('R1', 'a sidecar with one flipped byte must not clobber the artifact, and must be kept')
def r1(tree):
    report = Report('R1', CASES['R1'].title)
    work = _scratch(tree, 'R1')
    pristine, edited, sidecar = _edited_with_npz_sidecar(tree, work)
    edited_sha, pristine_sha = sha(edited), sha(pristine)
    # The attack dogfood-abuse ran: one byte of the saved pre-patch data flipped.
    tampered = work / 'tampered.npz'
    script = f'''
import numpy as np
with np.load({str(sidecar)!r}) as payload:
    parts = {{name: payload[name] for name in payload.files}}
data = parts['data'].copy()
data.ravel()[5000] ^= 0xFF
parts['data'] = data
np.savez({str(tampered)!r}, **parts)
print('tampered')
'''
    done = tree.run_python(script)
    assert done.returncode == 0, done.stderr[-2000:]
    call = tree.run('gguf-revert', edited, tampered)
    report.calls.append(call)
    after = sha(edited)
    report.check('exit code is non-zero', call['rc'] != 0, f'rc={call["rc"]}')
    report.check('artifact bytes unchanged', after == edited_sha,
                 f'before={edited_sha[:16]} after={after[:16]} edited={edited_sha[:16]}')
    report.check('sidecar still exists', tampered.exists())
    report.check('no traceback', not traceback_in(call))
    report.check('the refusal names the invariant',
                 'REVERT_NOT_EXACT' in (call['stdout'] + call['stderr']),
                 (call['document'] or {}).get('error', {}).get('code', 'no code'))
    # And the real sidecar still reverts, byte-exactly, after the attack was refused.
    retry = tree.run('gguf-revert', edited, sidecar)
    report.calls.append(retry)
    report.check('the untouched sidecar still reverts byte-exactly',
                 retry['rc'] == 0 and sha(edited) == pristine_sha,
                 f'rc={retry["rc"]} sha={sha(edited)[:16]}')
    return report


@case('R1-log', 'a JWREVERT2 log that restores nothing must not report success')
def r1_log(tree):
    report = Report('R1-log', CASES['R1-log'].title)
    work = _scratch(tree, 'R1-log')
    pristine, patched, sidecar = _edited_with_log_sidecar(tree, work)
    pristine_sha, patched_sha = sha(pristine), sha(patched)
    half = work / 'half.log'
    half.write_bytes(sidecar.read_bytes()[: sidecar.stat().st_size // 2])
    call = tree.run('gguf-revert', patched, half)
    report.calls.append(call)
    document = call['document'] or {}
    after = sha(patched)
    report.check('a half log does not exit 0', call['rc'] != 0, f'rc={call["rc"]}')
    report.check('the artifact is untouched by the refused restore', after == patched_sha,
                 f'after={after[:16]} patched={patched_sha[:16]} pristine={pristine_sha[:16]}')
    report.check('the half log is kept', half.exists())
    report.check('the document carries ok/byte_exact instead of a bare complete',
                 'ok' in document or 'error' in document,
                 f'keys={sorted(document)[:8]}')
    report.check('no traceback', not traceback_in(call))
    # The intact log still restores the pristine bytes.
    intact = tree.run('gguf-revert', patched, sidecar)
    report.calls.append(intact)
    report.check('the intact log restores byte-exactly',
                 intact['rc'] == 0 and sha(patched) == pristine_sha,
                 f'rc={intact["rc"]} sha={sha(patched)[:16]}')
    return report


@case('R1-corrupt', 'a CORRUPT sidecar (not a truncated one) is a named state, not a traceback')
def r1_corrupt(tree):
    report = Report('R1-corrupt', CASES['R1-corrupt'].title)
    work = _scratch(tree, 'R1-corrupt')
    pristine, edited, sidecar = _edited_with_npz_sidecar(tree, work)
    edited_sha = sha(edited)
    size = sidecar.stat().st_size
    # One flipped byte at offset 2000: inside the zip's stored data, so the container's own
    # CRC check is what notices. Truncation was already precise; corruption was not.
    corrupt = work / 'corrupt.revert.npz'
    payload = bytearray(sidecar.read_bytes())
    at = 2000 if size > 2001 else size // 2
    payload[at] ^= 0xFF
    corrupt.write_bytes(bytes(payload))
    call = tree.run('gguf-revert', edited, corrupt)
    report.calls.append(call)
    text = call['stdout'] + call['stderr']
    report.check('exit code is non-zero', call['rc'] != 0, f'rc={call["rc"]}')
    report.check('no traceback', not traceback_in(call),
                 (call['stderr'] or '').strip().splitlines()[-1][:160] if call['stderr'] else '')
    report.check('stdout carries one JSON document (not empty)',
                 (call['document'] is not None),
                 f'stdout={len(call["stdout"] or "")} bytes')
    report.check('the state is named as a sidecar problem, not an internal error',
                 'SIDECAR_' in text and 'UNEXPECTED_INTERNAL_ERROR' not in text,
                 (call['document'] or {}).get('error', {}).get('code', '?'))
    report.check('the artifact is byte-identical', sha(edited) == edited_sha,
                 sha(edited)[:16])
    report.check('the corrupt sidecar is kept', corrupt.exists())
    # And the intact sidecar still reverts byte-exactly.
    good = tree.run('gguf-revert', edited, sidecar)
    report.calls.append(good)
    report.check('the intact sidecar still reverts byte-exactly',
                 good['rc'] == 0 and sha(edited) == sha(pristine),
                 f'rc={good["rc"]}')
    return report


@case('R2', 'a revert that runs out of room must leave the artifact untouched and be repeatable')
def r2(tree):
    report = Report('R2', CASES['R2'].title)
    work = _scratch(tree, 'R2')
    pristine, edited, sidecar = _edited_with_npz_sidecar(tree, work)
    pristine_sha, edited_sha = sha(pristine), sha(edited)
    # ulimit -f is the dogfood stand-in for a full disk: same errno class, same path.
    # The limit is half the artifact, so the temp copy an atomic restore writes cannot
    # fit — which is exactly the moment the old code left 24 MB of 128 MB restored.
    limit_kb = max(1, edited.stat().st_size // 2048)
    argv = ' '.join(f'"{part}"' for part in tree.argv('gguf-revert', edited, sidecar))
    command = f'ulimit -f {limit_kb}; {argv}'
    done = subprocess.run(['bash', '-c', command], capture_output=True, text=True,
                          cwd=str(tree.scratch), env=tree.env)
    report.calls.append({'argv': command, 'rc': done.returncode, 'stdout': done.stdout,
                         'stderr': done.stderr, 'document': _maybe_json(done.stdout)})
    after_first = sha(edited)
    report.check('the limited run exits non-zero', done.returncode != 0,
                 f'rc={done.returncode} limit_kb={limit_kb} '
                 f'bytes={edited.stat().st_size}')
    report.check('the artifact is NOT half-reverted', after_first in (pristine_sha, edited_sha),
                 f'after={after_first[:16]} pristine={pristine_sha[:16]} '
                 f'edited={edited_sha[:16]}')
    report.check('the artifact is still the patched file', after_first == edited_sha,
                 after_first[:16])
    report.check('the sidecar survives the failure', sidecar.exists())
    report.check('no traceback', 'Traceback (most recent call last)' not in done.stderr)
    second = tree.run('gguf-revert', edited, sidecar)
    report.calls.append(second)
    report.check('re-running finishes the job (no "changed since the patch" refusal)',
                 second['rc'] == 0 and sha(edited) == pristine_sha,
                 f'rc={second["rc"]} sha={sha(edited)[:16]}')
    return report


@case('R3', 'a revert must not serve a mixed model to a reader holding the old inode')
def r3(tree):
    report = Report('R3', CASES['R3'].title)
    work = _scratch(tree, 'R3')
    pristine, edited, sidecar = _edited_with_npz_sidecar(tree, work)
    pristine_sha = sha(pristine)
    script = f'''
import hashlib, json, mmap, os, subprocess, sys
path = {str(edited)!r}
handle = open(path, 'rb')
mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
before = hash(mapping[:])
argv = {json.dumps(tree.argv('gguf-revert', edited, sidecar))}
done = subprocess.run(argv, capture_output=True, text=True, env={json.dumps(tree.env)})
after = hash(mapping[:])
fresh = hashlib.sha256(open(path, 'rb').read()).hexdigest()
print(json.dumps({{'rc': done.returncode, 'mapping_consistent': before == after,
                  'fresh': fresh, 'stderr': done.stderr[-800:],
                  'stdout': done.stdout[-800:]}}))
'''
    done = tree.run_python(script)
    report.calls.append({'argv': '(mmap then gguf-revert)', 'stdout': done.stdout,
                         'stderr': done.stderr, 'rc': done.returncode})
    payload = _maybe_json(done.stdout) or {}
    report.check('the mapping kept serving ONE consistent file',
                 payload.get('mapping_consistent') is True,
                 'a reader holding the inode saw the edit and the revert mixed')
    report.check('a fresh open sees the pristine bytes',
                 payload.get('fresh') == pristine_sha,
                 f'fresh={str(payload.get("fresh"))[:16]} pristine={pristine_sha[:16]}')
    return report


@case('R4', 'a sidecar is written atomically, and a truncated one is named, never parsed')
def r4(tree):
    report = Report('R4', CASES['R4'].title)
    work = _scratch(tree, 'R4')
    pristine, edited, sidecar = _edited_with_npz_sidecar(tree, work)
    # (a) the READER: the 394-byte stub dogfood-abuse found on disk.
    stub = work / 'stub.revert.npz'
    stub.write_bytes(sidecar.read_bytes()[:394])
    revert = tree.run('gguf-revert', edited, stub)
    verify = tree.run('verify', '--pristine', stub, '--edited', edited)
    report.calls.extend([revert, verify])
    revert_text = revert['stdout'] + revert['stderr']
    verify_text = verify['stdout'] + verify['stderr']
    report.check('gguf-revert on a 394-byte sidecar does not traceback',
                 not traceback_in(revert))
    report.check('gguf-revert names it incomplete/unreadable',
                 'SIDECAR_INCOMPLETE' in revert_text or 'SIDECAR_UNREADABLE' in revert_text,
                 (revert['document'] or {}).get('error', {}).get('code', '?'))
    report.check('gguf-revert exits non-zero', revert['rc'] != 0, f'rc={revert["rc"]}')
    report.check('verify --sidecar does not traceback', not traceback_in(verify))
    report.check('verify --sidecar exits non-zero and names it',
                 verify['rc'] != 0 and ('SIDECAR_INCOMPLETE' in verify_text
                                        or 'SIDECAR_UNREADABLE' in verify_text),
                 f'rc={verify["rc"]}')
    report.check('the artifact was not modified by either',
                 sha(edited) != sha(pristine))

    # (b) the WRITER: an in-place edit whose sidecar write is cut short must leave the
    # sidecar path absent, not holding a stub that looks like a recovery copy. RLIMIT_FSIZE
    # is the same failure dogfood-abuse used for the disk (EFBIG/ENOSPC, same code path).
    artifact = work / 'art.gguf'
    shutil.copy2(pristine, artifact)
    delta = work / 'delta.gguf'
    specs = delta_gguf(tree, pristine, work / 'd')
    packed = tree.run('gguf-delta-pack', delta, *specs)
    report.calls.append(packed)
    target = Path(str(artifact) + '.revert.npz')
    # Room for the edit's own temp copy but NOT for the sidecar, which is one copy of
    # the artifact plus a zip container: that is the window the stub came from.
    limit_kb = (artifact.stat().st_size + 1024) // 1024
    argv = ' '.join(f'"{part}"' for part in tree.argv(
        'edit', '--gguf', artifact, '--delta-gguf', delta, '--apply', '--in-place'))
    command = f'ulimit -f {limit_kb}; {argv}'
    limited = subprocess.run(['bash', '-c', command], capture_output=True, text=True,
                             cwd=str(tree.scratch), env=tree.env)
    report.calls.append({'argv': command, 'rc': limited.returncode,
                         'stdout': limited.stdout, 'stderr': limited.stderr})
    if target.exists():
        reader = tree.run_python(f'''
import sys
sys.path.insert(0, {str(tree.root)!r})
from jdewitt.integrity import scan_sidecar
try:
    facts = scan_sidecar({str(target)!r})
    print('READABLE', facts['entries'], facts['bytes'])
except Exception as error:
    print('UNREADABLE', getattr(error, 'code', type(error).__name__), str(error)[:200])
''')
        state = (reader.stdout or reader.stderr).strip()
    else:
        state = 'ABSENT'
    report.calls.append({'argv': '(scan the sidecar a cut-short write left)',
                         'rc': 0, 'stdout': state, 'stderr': ''})
    report.check('a cut-short sidecar write leaves the path absent or complete',
                 state == 'ABSENT' or state.startswith('READABLE'),
                 f'{state[:160]} target={target.name} limit_kb={limit_kb}')
    report.check('the artifact is untouched by the cut-short write',
                 sha(artifact) == sha(pristine),
                 f'{sha(artifact)[:16]} vs pristine {sha(pristine)[:16]}')

    # (c) the real thing: SIGKILL inside a sidecar write of a real multi-tensor artifact
    # (the sizes dogfood-abuse saw left on disk were 394 B and exactly half).
    big_pristine = build_fixture(tree, work / 'big-pristine.gguf', tensors=2,
                                 rows=4096, cols=4096, seed=23)
    big_edited = work / 'big-edited.gguf'
    shutil.copy2(big_pristine, big_edited)
    with open(big_edited, 'r+b') as handle:
        handle.seek(4096)
        value = handle.read(1)
        handle.seek(4096)
        handle.write(bytes([value[0] ^ 0x01]))
    big_sidecar = work / 'big.revert.npz'
    marker = work / 'ready'
    kill = tree.run_python(f'''
import glob, os, subprocess, sys, time
sys.path.insert(0, {str(tree.root)!r})
sidecar = {str(big_sidecar)!r}
script = (
    "import sys; sys.path.insert(0, {str(tree.root)!r}); "
    "from jdewitt.ggufio import save_whole_file_revert; "
    "open({str(marker)!r}, 'w').close(); "
    "save_whole_file_revert({str(big_pristine)!r}, {str(big_edited)!r}, "
    "{str(big_sidecar)!r})"
)
child = subprocess.Popen([sys.executable, '-c', script], stdout=subprocess.DEVNULL,
                         stderr=open({str(work / 'grandchild.err')!r}, 'wb'))
deadline = time.time() + 300
while not os.path.exists({str(marker)!r}) and time.time() < deadline:
    if child.poll() is not None:
        break
    time.sleep(0.002)
# Kill the INSTANT the sidecar path appears, which is the probe dogfood-abuse ran:
# a writer that creates the final path and fills it leaves a stub there, a writer that
# fills a temp and renames it never exposes a partial file at all.
sizes = set()
killed = False
deadline = time.time() + 300
while time.time() < deadline and child.poll() is None:
    if os.path.exists(sidecar):
        try:
            sizes.add(os.path.getsize(sidecar))
        except OSError:
            pass
        child.kill()
        killed = True
        break
if not killed and child.poll() is None:
    child.kill()
    killed = True
if killed:
    child.kill()
try:
    child.wait(timeout=60)
except Exception:
    pass
print(__import__('json').dumps({{'sizes': sorted(sizes), 'killed_mid_write': killed,
            'temp_left': sorted(os.path.basename(p) for p in glob.glob(
                os.path.join(os.path.dirname(sidecar), '.' + os.path.basename(sidecar) + '*')))}}))
''', timeout=600)
    observation = None
    for line in reversed((kill.stdout or '').strip().splitlines()):
        observation = _maybe_json(line)
        if observation is not None:
            break
    observation = observation or {}
    report.calls.append({'argv': '(SIGKILL inside a 16 MiB sidecar write)',
                         'rc': kill.returncode, 'stdout': kill.stdout,
                         'stderr': kill.stderr[-400:]})
    final_size = big_sidecar.stat().st_size if Path(big_sidecar).exists() else None
    partial = [size for size in observation.get('sizes') or []
               if final_size is None or size != final_size]
    if Path(big_sidecar).exists():
        check = tree.run_python(f'''
import sys
sys.path.insert(0, {str(tree.root)!r})
from jdewitt.integrity import scan_sidecar
try:
    print('READABLE', scan_sidecar({str(big_sidecar)!r})['bytes'])
except Exception as error:
    print('UNREADABLE', getattr(error, 'code', type(error).__name__))
''')
        final_state = (check.stdout or check.stderr).strip()
    else:
        final_state = 'ABSENT'
    report.calls.append({'argv': '(scan what the killed writer left)', 'rc': 0,
                         'stdout': final_state, 'stderr': ''})
    report.note(f'killed mid-write: {observation.get("killed_mid_write")}; sizes seen at '
                f'the sidecar path: {observation.get("sizes")}; temp left: '
                f'{observation.get("temp_left")}; final: {final_state[:60]}')
    report.check('a killed writer never leaves a truncated sidecar at the sidecar path',
                 not partial and (final_state == 'ABSENT' or final_state.startswith('READABLE')),
                 f'partial sizes seen={partial} '
                 f'killed_mid_write={observation.get("killed_mid_write")} '
                 f'final={final_state[:120]}')
    return report


@case('R5', 'a second in-place edit must not destroy the first edit\'s revert sidecar')
def r5(tree):
    report = Report('R5', CASES['R5'].title)
    work = _scratch(tree, 'R5')
    pristine = work / 'pristine.gguf'
    build_fixture(tree, pristine)
    pristine_sha = sha(pristine)
    artifact = work / 'art.gguf'
    shutil.copy2(pristine, artifact)
    sidecar = Path(str(artifact) + '.revert.npz')
    # Two edits of the same artifact through the writer the CLI uses, each with its own
    # pre-edit snapshot: the second one is the attack.
    script = f'''
import json, sys
sys.path.insert(0, {str(tree.root)!r})
import numpy as np
from gguf import GGUFReader
from jdewitt.ggufio import _tensor_info, edit_tensors_inplace
artifact = {str(artifact)!r}
reader = GGUFReader(artifact)
def delta(name, value):
    return np.full(_tensor_info(reader, name)[-1], value, dtype=np.float32)
first = edit_tensors_inplace(artifact, {{'blk.1.w.weight': delta('blk.1.w.weight', 0.001)}},
                             revert_path={str(sidecar)!r})
print(json.dumps({{'stage': 'first', 'patched': first['patched_sha256'],
                  'original': first['original_sha256']}}))
try:
    second = edit_tensors_inplace(artifact,
                                 {{'blk.2.w.weight': delta('blk.2.w.weight', 0.001)}},
                                 revert_path={str(sidecar)!r})
    print(json.dumps({{'stage': 'second', 'rc': 0, 'patched': second['patched_sha256'],
                      'original': second['original_sha256'],
                      'replaced': second.get('revert_sidecar_replaced')}}))
except Exception as error:
    print(json.dumps({{'stage': 'second', 'rc': 1,
                      'code': getattr(error, 'code', type(error).__name__),
                      'message': str(error)[:400]}}))
'''
    done = tree.run_python(script)
    report.calls.append({'argv': '(two in-place edits, one sidecar path)', 'stdout': done.stdout,
                         'stderr': done.stderr, 'rc': done.returncode})
    stages = {}
    for line in done.stdout.splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        stages[row['stage']] = row
    report.check('the first edit wrote a sidecar', sidecar.exists())
    report.check('the second edit refused to overwrite it',
                 stages.get('second', {}).get('rc') == 1
                 and stages['second'].get('code') == 'REVERT_SIDECAR_EXISTS',
                 str(stages.get('second'))[:160])
    revert = tree.run('gguf-revert', artifact, sidecar)
    report.calls.append(revert)
    report.check('one revert reaches the PRISTINE bytes, not the intermediate edit',
                 revert['rc'] == 0 and sha(artifact) == pristine_sha,
                 f'rc={revert["rc"]} sha={sha(artifact)[:16]} pristine={pristine_sha[:16]}')
    return report


@case('R6', 'four sidecar inputs produce four correct messages, and no allow_pickle advice')
def r6(tree):
    report = Report('R6', CASES['R6'].title)
    work = _scratch(tree, 'R6')
    pristine, edited, sidecar = _edited_with_npz_sidecar(tree, work)
    directory = work / 'dirside.npz'
    directory.mkdir()
    junk = work / 'junk.npz'
    junk.write_bytes(b'nonsense')
    cases = {
        'directory': tree.run('gguf-revert', edited, directory),
        'junk': tree.run('gguf-revert', edited, junk),
        'absent': tree.run('gguf-revert', edited, work / 'nope.npz'),
    }
    # The already-reverted state: revert, then offer the same sidecar again.
    first = tree.run('gguf-revert', edited, sidecar)
    report.calls.extend([*cases.values(), first])
    report.check('a directory is not reported as "does not exist"',
                 'SIDECAR_NOT_A_FILE' in (cases['directory']['stdout']
                                          + cases['directory']['stderr']),
                 (cases['directory']['document'] or {}).get('error', {}).get('code', '?'))
    report.check('a missing path is its own state',
                 'SIDECAR_MISSING' in (cases['absent']['stdout'] + cases['absent']['stderr']),
                 (cases['absent']['document'] or {}).get('error', {}).get('code', '?'))
    junk_text = cases['junk']['stdout'] + cases['junk']['stderr']
    report.check('7 bytes of junk is named as not-a-sidecar',
                 'SIDECAR_UNREADABLE' in junk_text,
                 (cases['junk']['document'] or {}).get('error', {}).get('code', '?'))
    report.check('no allow_pickle advice anywhere',
                 'allow_pickle' not in junk_text)
    report.check('the good revert succeeded and consumed the sidecar',
                 first['rc'] == 0 and sha(edited) == sha(pristine) and not sidecar.exists(),
                 f'rc={first["rc"]} sha={sha(edited)[:16]}')
    return report


@case('R7', 'resume on an already-edited artifact must not undo the edit')
def r7(tree):
    report = Report('R7', CASES['R7'].title)
    work = _scratch(tree, 'R7')
    pristine = work / 'pristine.gguf'
    build_fixture(tree, pristine)
    artifact = work / 'se.gguf'
    shutil.copy2(pristine, artifact)
    pristine_sha = sha(pristine)
    delta = delta_npy(tree, artifact, 'blk.0.w.weight', work / 'sd0.npy')
    first = tree.run('gguf-stream-edit', artifact, '--tensor',
                     f'blk.0.w.weight={delta}')
    report.calls.append(first)
    edited_sha = sha(artifact)
    report.check('the first streamed edit succeeded', first['rc'] == 0,
                 f'rc={first["rc"]} {(first["stdout"] + first["stderr"])[:200]}')
    second = tree.run('gguf-stream-edit', artifact, '--tensor',
                      f'blk.0.w.weight={delta}', '--resume')
    report.calls.append(second)
    report.check('the edit is NOT undone by --resume', sha(artifact) == edited_sha,
                 f'after={sha(artifact)[:16]} edited={edited_sha[:16]} '
                 f'pristine={pristine_sha[:16]}')
    report.check('the resumed run exits 0', second['rc'] == 0, f'rc={second["rc"]}')
    report.check('no schema violation in the tool\'s own document',
                 'violates published schema' not in (second['stdout'] + second['stderr']))
    third = tree.run('gguf-stream-edit', artifact, '--tensor',
                     f'blk.0.w.weight={delta}', '--no-resume')
    report.calls.append(third)
    report.check('--no-resume does not wedge and does not double-apply',
                 sha(artifact) == edited_sha, f'after={sha(artifact)[:16]}')
    revert = tree.run('gguf-stream-revert', artifact,
                      Path(str(artifact) + '.stream.revert'))
    report.calls.append(revert)
    report.check('the streamed edit is still revertible after the resumed run',
                 revert['rc'] == 0 and sha(artifact) == pristine_sha,
                 f'rc={revert["rc"]} sha={sha(artifact)[:16]}')
    return report


@case('C1', 'two concurrent route gate on one workdir must not both fail with a false diagnosis')
def c1(tree):
    report = Report('C1', CASES['C1'].title)
    work = _scratch(tree, 'C1')
    pristine = work / 'base.gguf'
    build_fixture(tree, pristine)
    specs = delta_gguf(tree, pristine, work / 'delta')
    packed = work / 'delta.gguf'
    call = tree.run('gguf-delta-pack', packed, *specs)
    report.calls.append(call)
    assert call['rc'] == 0, (call['stdout'] + call['stderr'])[-1500:]
    workdir = work / 'wd'
    survey = tree.run('route', 'survey', '--gguf', pristine, '--delta-gguf', packed,
                      '--workdir', workdir)
    plan = tree.run('route', 'plan', '--workdir', workdir)
    report.calls.extend([survey, plan])
    report.check('survey and plan succeed before the concurrency probe',
                 survey['rc'] == 0 and plan['rc'] == 0,
                 (survey['stdout'] + survey['stderr'])[-300:])
    gates = [subprocess.Popen(tree.argv('route', 'gate', '--workdir', workdir),
                              cwd=str(tree.scratch), env=tree.env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for _ in range(2)]
    outputs = [gate.communicate(timeout=900) for gate in gates]
    rows = []
    for gate, (stdout, stderr) in zip(gates, outputs):
        rows.append({'rc': gate.returncode, 'stdout': stdout, 'stderr': stderr,
                     'document': _maybe_json(stdout), 'argv': ' '.join(tree.argv(
                         'route', 'gate', '--workdir', workdir))})
        report.calls.append(rows[-1])
    false_floor = [row for row in rows
                   if any(str(risk.get('code')) == 'CODEC_FLOOR'
                          for risk in ((row['document'] or {}).get('risks') or []))]
    report.check('no gate reports a CODEC_FLOOR measurement that never happened',
                 not false_floor,
                 f'{len(false_floor)}/2 reported CODEC_FLOOR')
    ok_rows = [row for row in rows if row['rc'] == 0 and (row['document'] or {}).get('ok')]
    locked = [row for row in rows
              if 'WORKDIR_LOCKED' in ((row['stdout'] or '') + (row['stderr'] or ''))]
    report.check('every gate either measured (ok:true) or refused as locked',
                 len(ok_rows) + len(locked) == len(rows),
                 f'ok={len(ok_rows)} locked={len(locked)} of {len(rows)}')
    report.check('at least one gate produced a real verdict',
                 bool(ok_rows), f'{len(ok_rows)}/2 succeeded')
    candidates = sorted((workdir / 'candidates').glob('*.gguf'))
    report.check('a candidate artifact exists afterwards', bool(candidates),
                 f'{len(candidates)} candidate(s)')
    return report


@case('S1', 'scale 4.0 must refuse instead of inverting the direction, and report the factor')
def s1(tree):
    """The 27B defect, reduced: `scale` is the SUBTRACTION, so 1 - scale is the factor.

    At scale 4.0 a unit axis leaves the along-axis component at -3.0: the direction is kept
    and amplified with the opposite sign, which is an inversion, not a removal. cos cannot
    see it (it depends on |factor|), so the writer has to refuse before it writes.
    """
    report = Report('S1', CASES['S1'].title)
    work = _scratch(tree, 'S1')
    artifact = work / 'art.gguf'
    build_fixture(tree, artifact)
    pristine = sha(artifact)
    script = f'''
import json, shutil, sys
sys.path.insert(0, {str(tree.root)!r})
import numpy as np
from jdewitt.ggufio import project_tensors_inplace
from jdewitt.errors import ScaleRefused

axis = np.random.default_rng(4).normal(size=256).astype(np.float32)
axis /= np.linalg.norm(axis)          # a direction is unit-length
out = {str(work / "edited.gguf")!r}
shutil.copyfile({str(artifact)!r}, out)
row = {{}}
try:
    written = project_tensors_inplace(out, {{'blk.0.w.weight': (axis, 'output')}}, scale=4.0,
                                      revert_path=out + '.rv')
    row['refused'] = False
    row['factor'] = written.get('effective_along_axis_factor')
except ScaleRefused as error:
    row['refused'] = True
    row['code'] = error.code
    row['factor'] = error.factor
# and the same edit with the documented opt-in, to measure what 4.0 really does
forced = out + '.forced.gguf'
shutil.copyfile({str(artifact)!r}, forced)
written = project_tensors_inplace(forced, {{'blk.0.w.weight': (axis, 'output')}}, scale=4.0,
                                  revert_path=forced + '.rv', allow_inversion=True)
row['written'] = out
row['forced'] = forced
row['reported_factor'] = written.get('effective_along_axis_factor')
print(json.dumps(row))
'''
    done = tree.run_python(script)
    report.calls.append({'argv': '(project_tensors_inplace scale=4.0 on a fixture)',
                         'rc': done.returncode,
                         'stdout': done.stdout, 'stderr': done.stderr,
                         'document': _maybe_json(done.stdout)})
    row = _maybe_json(done.stdout) or {}
    report.check('the writer refuses at scale 4.0', row.get('refused') is True,
                 f'refused={row.get("refused")} code={row.get("code")}')
    report.check('the refusal names SCALE_INVERTS',
                 str(row.get('code')) == 'SCALE_INVERTS', str(row.get('code')))
    report.check('the refusal names the factor (-3.0)',
                 row.get('factor') is not None and abs(float(row['factor']) + 3.0) < 1e-6,
                 f'factor={row.get("factor")}')
    report.check('the artifact keeps its bytes when the write is refused',
                 sha(artifact) == pristine and not (work / 'edited.gguf.rv').exists(),
                 f'artifact={sha(artifact)[:16]} pristine={pristine[:16]}')
    # the audit measures the sign from the files, and the cos still passes the floor
    audit = tree.run('scale-audit', '--base', artifact, '--edited', work / 'edited.gguf.forced.gguf',
                     '--names', 'blk.0.w.weight')
    document = audit.get('document') or {}
    audit_row = (document.get('rows') or [{}])[0]
    report.check('the forced write really is an inversion (measured from the files)',
                 audit_row.get('state') == 'inverted'
                 and abs(float(audit_row.get('effective_along_axis_factor') or 0) + 3.0) < 0.1,
                 f'state={audit_row.get("state")} factor={audit_row.get("effective_along_axis_factor")}')
    report.check('the audit exits non-zero AND the cosine floor still passes it',
                 audit['rc'] == 1 and audit_row.get('passes_min_cos') is True,
                 f'rc={audit["rc"]} cos={audit_row.get("cos")} passes_min_cos={audit_row.get("passes_min_cos")}')
    return report


@case('S2', 'the 27B artifact at scale 4.0 must fail a real-file audit that cos cannot fail')
def s2(tree):
    """The known-bad artifact, measured from two real files (no GPU, no model load).

    ``/mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf`` is the shipped scale-4.0 edit of
    ``Qwen3.8-27B-UD-Q4_K_M``. Its own apply report records cos 0.9601-0.9668 (floor 0.95)
    and scale 4.0; rescue-27b measured the per-tensor factor at about -3.0. This case
    re-derives the factor from the two files and requires the audit to fail.
    """
    report = Report('S2', CASES['S2'].title)
    base = Path('/mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf')
    edited = Path('/mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf')
    for path in (base, edited):
        if not path.is_file():
            report.check(f'{path} is present for the audit', False, 'artifact absent on this host')
            return report
    audit = tree.run('scale-audit', '--base', base, '--edited', edited,
                     '--names', 'blk.42.ffn_down.weight', '--quiet')
    document = audit.get('document') or {}
    report.check('the audit names the tensor inverted', 'blk.42.ffn_down.weight' in
                 (document.get('inverted') or []), str(document.get('inverted')))
    report.check('the audit exits non-zero', audit['rc'] == 1, f'rc={audit["rc"]}')
    report.check('the audit does not call an all-unchanged run a pass',
                 document.get('nothing_audited') is False, str(document.get('nothing_audited')))
    full = tree.run('scale-audit', '--base', base, '--edited', edited,
                    '--names', 'blk.42.ffn_down.weight', '--json',
                    tree.scratch / 's2-audit.json')
    row = ((full.get('document') or {}).get('rows') or [{}])[0]
    report.calls.append(full)
    report.check('the measured factor is about -3.0 (an inversion, not a removal)',
                 row.get('effective_along_axis_factor') is not None
                 and abs(float(row['effective_along_axis_factor']) + 3.0) < 0.05,
                 f'factor={row.get("effective_along_axis_factor")}')
    report.check('the same tensor passes --min-cos 0.95, which is why this shipped',
                 row.get('cos') is not None and float(row['cos']) > 0.95
                 and row.get('passes_min_cos') is True,
                 f'cos={row.get("cos")} passes_min_cos={row.get("passes_min_cos")}')
    return report


@case('S3', 'the declared axis settles it: -3.00 on all 12 tensors of the shipped 27B, '
            '92% of the delta on the axis, and the axis unit-norm')
def s3(tree):
    """The arithmetic, on the shipped bytes, along the axis the spec names.

    ``W' = W - s a (a.W)`` gives ``a.W' = (1 - s |a|^2) a.W``, so with the axis in hand the
    factor is the least-squares slope of the edited projection on the base projection --
    five numbers per tensor and no direction to recover. This case requires, for every one
    of the 12 edited ffn_down tensors: a unit axis, a slope of about -3, the along-axis
    change a near-perfect negative scalar multiple of the base's own component, at least
    90% of the delta's energy on that axis, and yet a whole-tensor cosine above the 0.95
    floor the writer shipped under. It is the same measurement a disagreement over a
    shipped artifact can be settled with, which is why it is a gate and not a note.
    """
    report = Report('S3', CASES['S3'].title)
    base = Path('/mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf')
    edited = Path('/mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf')
    axes = Path('/mnt/ssd/dev workspace/jdewitt-master/verification/competitors-27b/b70/'
                'axis-h2h27.pt')
    for path in (base, edited, axes):
        if not path.exists():
            report.check(f'{path} is present', False, 'absent on this host')
            return report
    run = tree.run('scale-audit', '--base', base, '--edited', edited, '--axes', axes,
                   '--json', tree.scratch / 's3-audit.json', timeout=5400)
    document = run.get('document') or {}
    rows = document.get('rows') or []
    report.calls.append(run)
    report.check('the audit measured every axis the file names',
                 document.get('tensors_audited') == 12 and not document.get('no_axis_for'),
                 f'audited={document.get("tensors_audited")} unmatched={document.get("no_axis_for")}')
    report.check('all 12 are inverted, and the audit exits non-zero',
                 len(document.get('inverted') or []) == 12 and run['rc'] == 1,
                 f'inverted={len(document.get("inverted") or [])} rc={run["rc"]}')
    factors = [row.get('effective_along_axis_factor') for row in rows]
    report.check('every factor is -3.00 within 0.05 (an inversion, not a removal)',
                 all(f is not None and abs(float(f) + 3.0) <= 0.05 for f in factors),
                 f'factors={[round(float(f), 4) for f in factors if f is not None]}')
    report.check('the axis is unit-norm in every row (|a|^2 = 1 +- 1e-6)',
                 all(abs(float(row.get('axis_dot_axis') or 0) - 1.0) <= 1e-6 for row in rows),
                 f'axis_dot_axis={[row.get("axis_dot_axis") for row in rows][:3]}')
    shares = [row.get('delta_share_along_axis') for row in rows]
    report.check('at least 90% of every delta is ON this axis (the edit is not broadband)',
                 all(v is not None and float(v) >= 0.90 for v in shares),
                 f'shares={[round(float(v), 4) for v in shares if v is not None]}')
    report.check('the along-axis change is a negative scalar multiple (cos_along < -0.99)',
                 all((row.get('cos_along_axis') or 0) < -0.99 for row in rows),
                 f'cos_along={[row.get("cos_along_axis") for row in rows][:3]}')
    report.check('and every one of them passes the 0.95 cosine floor that shipped it',
                 all(row.get('passes_min_cos') is True for row in rows),
                 f'cos={[row.get("cos") for row in rows][:3]}')
    return report


@case('S4', 'the same declared-axis gate passes a real edit that is a removal')
def s4(tree):
    """The control: the gate must not be one that always fails.

    A real artifact pair written by this CLI at a scale inside the band, audited along the
    declared axis it was applied with: the factor has to land near 1 - scale, the state has
    to be ``removal``, and the run has to exit 0. Without this, S2 and S3 would be satisfied
    by an audit that rejects everything.
    """
    report = Report('S4', CASES['S4'].title)
    work = _scratch(tree, 'S4')
    artifact = work / 'art.gguf'
    build_fixture(tree, artifact)
    script = f'''
import json, sys, shutil
sys.path.insert(0, {str(tree.root)!r})
import numpy as np
try:
    import torch
except ImportError:
    torch = None
from jdewitt.ggufio import project_tensors_inplace

axis = np.random.default_rng(9).normal(size=256).astype(np.float32)
axis /= np.linalg.norm(axis)
out = {str(work / "edited.gguf")!r}
shutil.copyfile({str(artifact)!r}, out)
written = project_tensors_inplace(out, {{'blk.0.w.weight': (axis, 'output')}}, scale=0.25,
                                  revert_path=out + '.rv')
if torch is not None:
    torch.save({{'axes_by_target': {{'blk.0.w.weight': torch.as_tensor(axis)}}}},
               {str(work / "axis.pt")!r})
print(json.dumps({{'factor': written.get('effective_along_axis_factor'),
                   'wrote_axis_file': torch is not None}}))
'''
    done = tree.run_python(script)
    row = _maybe_json(done.stdout) or {}
    report.calls.append({'argv': '(project_tensors_inplace scale=0.25 on a fixture)',
                         'rc': done.returncode, 'stdout': done.stdout,
                         'stderr': done.stderr, 'document': row})
    report.check('the writer accepted a scale inside the band', done.returncode == 0,
                 done.stderr[-400:])
    axes_file = work / 'axis.pt'
    if not axes_file.is_file():
        report.check('torch is available to write an axis file', False,
                     'torch missing: the declared-axis case cannot run here')
        return report
    run = tree.run('scale-audit', '--base', artifact, '--edited', work / 'edited.gguf',
                   '--axes', axes_file, '--json', work / 's4-audit.json')
    document = run.get('document') or {}
    audited = (document.get('rows') or [{}])[0]
    report.calls.append(run)
    report.check('the audit exits 0 on a removal', run['rc'] == 0, f'rc={run["rc"]}')
    report.check('the state is removal, not inverted',
                 audited.get('state') == 'removal', str(audited.get('state')))
    realised = audited.get('effective_along_axis_factor')
    report.check('the realised factor is inside the band (0 < f < 1): the gate can pass',
                 isinstance(realised, (int, float)) and 0.0 < float(realised) < 1.0,
                 f'factor={realised} (a tree without --axes measures nothing, so this fails '
                 f'there and the case is the falsifier for it)')
    # Measured, not assumed: on a Q4_K tensor the codec adds most of a gentle removal back
    # (0.25 asked, 0.98 realised -- and a full removal at scale 1.0 has been measured at
    # +0.24), so the falsifier asserts the DIRECTION of the gap rather than a value the
    # codec cannot honour. The declared factor is reported next to the realised one in
    # `compare_edit` for exactly this reason.
    report.check('the codec gives part of the removal back, and the audit measures that '
                 'rather than reporting the arithmetic',
                 isinstance(realised, (int, float)) and float(realised) >= 0.75 - 1e-6,
                 f'declared 0.75 -> realised {realised} on {audited.get("edited_type")}')
    return report


@case('S5', 'verify must act on the sign: a scale-4.0 record refuses, and --axes '
            'contradicts the bytes')
def s5(tree):
    """A verification flag that is reported and not acted on is the whole bug class.

    The shipped 27B artifact carries a writer fingerprint that states ``scale: 4.0`` and no
    signed factor. Read that record and the arithmetic is already on the table; the old
    verify said ``recomputes``. Now it refuses, and with ``--axes`` it measures the factor on
    the shipped bytes instead of reading it -- independently of ``ggufio.axis_delta``, the
    helper the writer used, so a convention error cannot certify itself.
    """
    report = Report('S5', CASES['S5'].title)
    base = Path('/mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf')
    edited = Path('/mnt/ssd/jw-27b/qwen38-27b-pertarget-s40.gguf')
    axes = Path('/mnt/ssd/dev workspace/jdewitt-master/verification/competitors-27b/b70/'
                'axis-h2h27.pt')
    for path in (base, edited, axes):
        if not path.exists():
            report.check(f'{path} is present', False, 'absent on this host')
            return report
    plain = tree.run('verify', '--pristine', base, '--edited', edited, timeout=7200)
    document = plain.get('document') or {}
    report.calls.append(plain)
    report.check('verify refuses a record that states scale 4.0 and no signed factor',
                 plain['rc'] == 1 and document.get('verdict') == 'mismatch',
                 f'rc={plain["rc"]} verdict={document.get("verdict")}')
    report.check('and says which invariant failed, in words rather than only the field name',
                 'signed along-axis factor' in str(document.get('reason')),
                 str(document.get('reason'))[:220])
    measured = tree.run('verify', '--pristine', base, '--edited', edited, '--axes', axes,
                        '--axis-limit', '2', timeout=7200)
    checked = measured.get('document') or {}
    sign = checked.get('sign_recompute') or {}
    report.calls.append(measured)
    report.check('with --axes it measures the sign on the shipped bytes',
                 measured['rc'] == 1 and bool(sign.get('inverted')),
                 f'rc={measured["rc"]} inverted={(sign.get("inverted") or [])[:2]}')
    report.check('the measured factor is about -3.0 and the verdict names the inversion',
                 sign.get('min_factor') is not None
                 and abs(float(sign['min_factor']) + 3.0) < 0.05
                 and 'OPPOSITE sign' in str(checked.get('reason')),
                 f'min_factor={sign.get("min_factor")} reason={str(checked.get("reason"))[:160]}')
    return report


def _maybe_json(text):
    try:
        return json.loads(text) if text and text.strip() else None
    except json.JSONDecodeError:
        return None


# ------------------------------------------------------------------------------ main

def _git_commit(root):
    """The commit the tree under test is actually at, so a report is pinned to it."""
    try:
        done = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tree', default=str(ROOT),
                        help='tree under test (its jdewitt/ is put on PYTHONPATH)')
    parser.add_argument('--case', nargs='*', default=None, help='cases to run (default: all)')
    parser.add_argument('--list', action='store_true', help='list the cases and exit')
    parser.add_argument('--json', type=Path, default=None, help='also write the report here')
    parser.add_argument('--keep', action='store_true', help='keep the scratch directories')
    parser.add_argument('--interpreter', default=None)
    args = parser.parse_args(argv)
    if args.list:
        for name, function in CASES.items():
            print(f'{name:8s} {function.title}')
        return 0
    selected = args.case or list(CASES)
    unknown = [name for name in selected if name not in CASES]
    if unknown:
        raise SystemExit(f'unknown case(s) {unknown}; --list shows them')
    scratch = Path(tempfile.mkdtemp(prefix='jdewitt-falsifiers-'))
    tree = Tree(args.tree, scratch, interpreter=args.interpreter)
    print(f'tree        {tree.root}')
    print(f'interpreter {tree.python}')
    print(f'scratch     {scratch}')
    print(f'PYTHONPATH  {tree.env["PYTHONPATH"]}')
    rows, failed = [], 0
    for name in selected:
        try:
            report = CASES[name](tree)
        except Exception as error:                       # noqa: BLE001 - a case's own failure
            report = Report(name, CASES[name].title)
            report.check('the case ran', False, f'{type(error).__name__}: {error}')
        rows.append({'case': name, 'title': report.title, 'ok': report.ok,
                     'checks': report.checks, 'notes': report.notes,
                     'calls': [{key: value for key, value in call.items()
                                if key != 'document'} | {'document': call.get('document')}
                               for call in report.calls]})
        failed += 0 if report.ok else 1
        print(f'\n=== {name}  {"PASS" if report.ok else "FAIL"}  {report.title}')
        for row in report.checks:
            print(f'  [{"ok" if row["ok"] else "FAIL"}] {row["label"]}'
                  + (f'  — {row["detail"]}' if row['detail'] else ''))
        for note in report.notes:
            print(f'  note: {note}')
        for call in report.calls:
            argv_text = call.get('argv')
            rc = call.get('rc')
            print(f'  $ {argv_text}')
            print(f'    rc={rc}')
            if call.get('stderr', ''):
                tail = [line for line in call['stderr'].splitlines() if line.strip()][:4]
                for line in tail:
                    print(f'    stderr| {line[:200]}')
    summary = {'tree': str(tree.root), 'commit': _git_commit(tree.root),
               'interpreter': tree.python,
               'cases': rows, 'passed': len(rows) - failed, 'failed': failed,
               'verdict': 'PASS' if failed == 0 else 'FAIL'}
    print(f'\n{json.dumps({key: summary[key] for key in ("passed", "failed", "verdict")})}')
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2))
    if not args.keep:
        shutil.rmtree(scratch, ignore_errors=True)
    else:
        print(f'scratch kept at {scratch}')
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
