# SPDX-License-Identifier: AGPL-3.0-or-later
"""The runtime block every edit record carries, so a digest is checkable.

A ``sha256`` of a rewritten GGUF is reproducible only inside the same arithmetic:
the same input bytes, the same writer and the same float reduction order. BLAS
builds and thread counts change that order, so a second host (or the same host at
a different ``OMP_NUM_THREADS``) rewrites the same edit to a *different* digest
while the delivered cos still agrees to four decimals. That is not a determinism
bug in the writer; it is a property of the claim, and the claim is only checkable
if the record says which host, which BLAS and how many threads produced the
bytes.

Everything here is read from metadata, not by importing the heavy packages: the
Space path promises no inference stack, and ``importlib.metadata.version``
answers for an installed distribution without executing it. A value that cannot
be established is ``None`` and is labelled unmeasured, never guessed.
"""
from __future__ import annotations

import os
import platform
import sys
from importlib import metadata

# The environment variables that decide how many threads each BLAS spawns. An
# unset variable is not "1": it means the library's own default applies, and the
# record has to say so rather than invent a number.
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


def _version(distribution):
    """The installed version of a distribution, or None when it is not installed."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - a broken distribution must not fail a record
        return None


def _blas_identity():
    """What numpy says it is linked against, as a short dict, or a labelled None.

    ``numpy.show_config(mode='dicts')`` returns the build's own description on
    numpy>=2 and prints-and-returns-None on older builds; both are handled, and a
    numpy that cannot describe itself records ``None`` with the reason.
    """
    try:
        import numpy
    except ImportError:
        return {'measured': False, 'why': 'numpy is not importable in this interpreter'}
    try:
        config = numpy.show_config(mode='dicts')
    except Exception:  # noqa: BLE001 - older numpy prints instead of returning
        config = None
    if not isinstance(config, dict):
        return {'measured': False,
                'why': f'numpy {getattr(numpy, "__version__", "?")} cannot describe its BLAS'}
    out = {'measured': True, 'numpy': getattr(numpy, '__version__', None)}
    # numpy 2 nests these under "Build Dependencies"; older builds put them at the
    # top level. Read both rather than reporting a build nobody can identify.
    dependencies = config.get('Build Dependencies')
    if not isinstance(dependencies, dict):
        dependencies = config
    for kind in ('blas', 'lapack'):
        entry = dependencies.get(kind) or {}
        if isinstance(entry, dict) and entry.get('name'):
            out[kind] = {'name': entry.get('name'), 'version': entry.get('version'),
                         'found': entry.get('found')}
    return out


def runtime_block():
    """``{python, numpy, torch, gguf, threads, host, blas}`` for one record.

    ``threads`` carries the environment as it was read, plus the effective count
    when a library in this process can already report one. Absent values are
    ``None``: an unmeasured field is honest, a defaulted one would make the
    digest look more reproducible than it is.
    """
    threads = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    effective = None
    torch_module = sys.modules.get('torch')
    if torch_module is not None:
        try:
            effective = int(torch_module.get_num_threads())
        except Exception:  # noqa: BLE001 - a stub torch is not a reason to fail
            effective = None
    threads['effective_torch'] = effective
    threads['note'] = ('unset means the library default applied; the output digest is only '
                       'reproducible on the same host, BLAS build and thread count')
    return {
        'python': platform.python_version(),
        'numpy': _version('numpy'),
        'torch': _version('torch'),
        'gguf': _version('gguf'),
        'threads': threads,
        'host': {'system': platform.system(), 'machine': platform.machine(),
                 'node': platform.node()},
        'blas': _blas_identity(),
    }
