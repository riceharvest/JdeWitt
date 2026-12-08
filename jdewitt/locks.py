# SPDX-License-Identifier: AGPL-3.0-only
"""Advisory locks for the two places this tool has a shared mutable surface.

Two processes editing the same artifact, or gating the same route workdir, used to
collide and each report a verdict about work that never happened: ``route gate`` twice
on one workdir always failed *both* runs, with a ``CODEC_FLOOR`` headline for a
measurement that was never taken, because both wrote ``candidates/<type>.gguf`` and both
deleted the other's file. A lock turns that into queueing (the second step waits, then
runs) or a clean refusal that names the holder.

The lock is ``flock(2)`` on a lock file: it is released by the kernel when the holder
dies, so a killed process cannot wedge a workdir, and it needs no cleanup protocol. The
lock FILE is left on disk (deleting it would let a third process lock a different inode
while the holder still holds the old one); it carries the holder's pid so a refusal can
say who has it.
"""
from __future__ import annotations

import errno
import os
import time
from pathlib import Path

from .errors import WorkdirLocked

try:                                            # pragma: no cover - POSIX assumed
    import fcntl
except ImportError:                             # pragma: no cover - non-POSIX
    fcntl = None

DEFAULT_TIMEOUT = 600.0

# The route steps that WRITE: they create or consume candidates, gate records, the
# state file and (with --in-place) the artifact itself. `status` and a bare `route`
# only read, so they take no lock and stay usable while a long gate runs.
WORKDIR_STEPS = ('survey', 'plan', 'gate', 'apply', 'verify', 'certify')


class FileLock:
    """An exclusive advisory lock on ``path``, taken by waiting up to ``timeout``.

    ``timeout=0`` refuses immediately instead of waiting. The holder's pid is written
    into the file so a refusal names it; the write is best-effort, because the lock is
    the flock and never the content.
    """

    def __init__(self, path, timeout=DEFAULT_TIMEOUT, *, what='this workdir'):
        self.path = Path(path)
        self.timeout = float(timeout)
        self.what = what
        self._fd = None
        self.waited = 0.0

    def _holder(self):
        try:
            text = self.path.read_text(encoding='ascii').strip()
        except OSError:
            return None
        return text or None

    def acquire(self):
        if fcntl is None:                        # pragma: no cover - non-POSIX
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        started = time.monotonic()
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as problem:
                if problem.errno not in (errno.EACCES, errno.EAGAIN):
                    os.close(fd)                 # pragma: no cover - exotic
                    raise
                waited = time.monotonic() - started
                if waited >= self.timeout:
                    holder = self._holder()
                    os.close(fd)
                    raise WorkdirLocked(
                        'WORKDIR_LOCKED',
                        f'{self.what} is locked by another process'
                        f'{f" (pid {holder})" if holder else ""} and this step waited '
                        f'{waited:.1f}s of its {self.timeout:.0f}s timeout, so it refused '
                        f'instead of racing it. Nothing was written. Wait for that process '
                        f'to finish and re-run, or pass a larger --lock-timeout')
                time.sleep(min(0.05 + waited / 20.0, 0.5))
        self._fd = fd
        self.waited = time.monotonic() - started
        try:
            os.ftruncate(fd, 0)
            os.write(fd, f'{os.getpid()}\n'.encode('ascii'))
            os.fsync(fd)
        except OSError:                          # pragma: no cover - exotic
            pass
        return self

    def release(self):
        if self._fd is None:
            return
        try:
            if fcntl is not None:                # pragma: no cover - POSIX assumed
                fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_exc):
        self.release()
        return False

    def __del__(self):
        # A caller that lets an exception escape still must not keep the lock: flock is
        # per open file description, so a leaked fd blocks every later acquire in this
        # process, not just in another one.
        try:
            self.release()
        except Exception:                        # pragma: no cover - interpreter shutdown
            pass


def lock_dir():
    """Where sidecar locks live: a per-uid directory under the temp dir.

    ``flock`` needs one path per resource, and the alternative — a ``<sidecar>.lock``
    beside the user's model — leaves a stray file in the directory they care about. The
    key is a digest of the resolved sidecar path, so two processes locking the same
    sidecar agree on it without either of them writing next to the artifact.
    """
    import tempfile

    root = os.environ.get('JDEWITT_LOCK_DIR')
    base = Path(root) if root else Path(tempfile.gettempdir()) / f'jdewitt-locks-{os.getuid()}'
    base.mkdir(parents=True, exist_ok=True)
    return base


def workdir_lock(workdir, timeout=None):
    """The lock a mutating route step takes: ``<workdir>/.jdewitt-route.lock``."""
    return FileLock(Path(workdir) / '.jdewitt-route.lock',
                    DEFAULT_TIMEOUT if timeout is None else timeout,
                    what=f'the route workdir {workdir}')


def sidecar_lock(sidecar, timeout=None):
    """The lock a sidecar writer takes, keyed on the sidecar's resolved path.

    Two in-place edits of one artifact race on both the artifact's bytes and the
    sidecar's path; the lock makes the second one either see the first one's sidecar
    (and refuse to destroy it) or wait for it to be written completely.
    """
    import hashlib

    key = hashlib.sha256(str(Path(sidecar).resolve()).encode()).hexdigest()[:24]
    return FileLock(lock_dir() / f'sidecar-{key}.lock',
                    DEFAULT_TIMEOUT if timeout is None else timeout,
                    what=f'the revert sidecar {sidecar}')
