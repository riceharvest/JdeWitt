#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove that a crafted .pt cannot run code through the readers jdewitt uses.

The probe writes one benign pickle: an object whose ``__reduce__`` touches a
marker file. Nothing else happens -- no network, no writes outside the temp
directory -- so the file is safe to run and its result is unambiguous:

* loaded with ``torch.load(weights_only=False)`` (what the code did before
  ``jdewitt/safeio.py``) the marker appears: the file executes code;
* loaded through ``safeio.load_axis`` / ``load_records`` / ``load_checkpoint``
  the marker never appears and the call raises a typed ``AXIS_UNREADABLE`` /
  ``RECORDS_UNREADABLE`` / ``CHECKPOINT_UNREADABLE``.

A full-pickle load is executed in a child interpreter so the probe's own
process never imports the unsafe path. Exits 0 only when every safe read is
refused with the documented code and no marker exists. No test framework.

Usage: ``python3 scripts/safeio_probe.py`` (add ``--leave`` to keep the dir).
"""
import argparse
import pickle
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SAFE_READS = (
    ('load_axis', 'AXIS_UNREADABLE'),
    ('load_records', 'RECORDS_UNREADABLE'),
    ('load_checkpoint', 'CHECKPOINT_UNREADABLE'),
)

PAYLOAD = '''\
class Marker:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))
'''


def write_probe(directory, name='probe.pkl'):
    """A pickle that creates ``<directory>/marker`` when it is executed."""
    marker = directory / 'marker'
    namespace = {}
    # The class has to be importable by name for pickle.dumps to serialize the
    # reduce call; it lives in the child interpreter that unpickles it.
    class Marker:
        def __init__(self, path):
            self.path = str(path)

        def __reduce__(self):
            return (open, (self.path, 'w'))

    Marker.__qualname__ = 'Marker'
    Marker.__module__ = '__main__'
    namespace['Marker'] = Marker
    path = directory / name
    path.write_bytes(pickle.dumps(Marker(marker)))
    return path, marker


def full_pickle_would_execute(path, marker):
    """The pre-fix load, in a child interpreter: proves the file really is code."""
    script = textwrap.dedent(f'''
        import pickle, sys
        class Marker:
            def __reduce__(self):
                return (open, ({str(marker)!r}, "w"))
        sys.modules['__main__'].Marker = Marker
        with open({str(path)!r}, 'rb') as handle:
            pickle.load(handle)
    ''')
    subprocess.run([sys.executable, '-c', script], check=True,
                   capture_output=True, text=True)
    return marker.exists()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--leave', action='store_true',
                        help='keep the temporary directory and print its path')
    args = parser.parse_args(argv)
    directory = Path(tempfile.mkdtemp(prefix='jdewitt-safeio-probe-'))
    path, marker = write_probe(directory)
    print(f'probe file: {path} ({path.stat().st_size} bytes, no torch storage)')

    executed = full_pickle_would_execute(path, marker)
    print(f'full-pickle load (weights_only=False) executed the file: {executed}')
    marker.unlink()

    from jdewitt import safeio
    failures = []
    for name, expected in SAFE_READS:
        reader = getattr(safeio, name)
        try:
            reader(path)
        except safeio.SafeLoadError as error:
            code_ok = error.code == expected
            print(f'{name:17s} refused {error.code}  (expected {expected}) '
                  f'{"OK" if code_ok else "WRONG CODE"}: {error.detail[:90]}')
            failures += [] if code_ok else [f'{name} raised {error.code}, expected {expected}']
        except Exception as error:  # noqa: BLE001 - any other error is a finding
            print(f'{name:17s} raised {type(error).__name__}, not a typed refusal: {error}')
            failures.append(f'{name} raised {type(error).__name__}')
        else:
            print(f'{name:17s} LOADED the payload: the allowlist did not hold')
            failures.append(f'{name} accepted a crafted pickle')
        if marker.exists():
            print(f'{name:17s} WROTE THE MARKER: code ran during deserialization')
            failures.append(f'{name} executed the pickle')
            marker.unlink()

    if args.leave:
        print(f'temporary directory kept: {directory}')
    else:
        for leftover in directory.iterdir():
            leftover.unlink()
        directory.rmdir()
    if not executed:
        failures.append('the probe file did not execute even with the full pickle loader, '
                        'so it proves nothing')
    print('RESULT:', 'FAIL' if failures else 'PASS')
    for failure in failures:
        print(f'  {failure}')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
