#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the three job commands import without the fit extra.

pyproject.toml lists ``numpy`` and ``gguf`` as the only dependencies and puts
torch, optuna and the HF stack behind the ``fit`` extra. ``jdewitt status``,
``generate`` and ``score --mode refusal-check`` are advertised as working on a
plain install, so importing their module must not reach any of those packages:
an eager ``from .pipeline import ...`` once pulled optuna and torch in, and every
job command died with EXTRA_MISSING on an interpreter without them.

This walks the import graph the way the interpreter does -- a real
``import jdewitt.job_cli`` with the heavy names blocked -- and reports what was
requested. Exits 0 only when the module imports and no blocked name is asked
for. Run it with any interpreter; run it under the venv that lacks the extra to
check the real thing. No test framework: ``python3 scripts/job_import_graph.py``.
"""
import argparse
import builtins
import importlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# What the fit extra provides, plus the module that drags it in. Requesting any
# of these at import time makes the job commands need an extra they do not use.
BLOCKED = (
    'torch', 'optuna', 'transformers', 'huggingface_hub', 'accelerate',
    'bitsandbytes', 'sentencepiece',
)
BLOCKED_MODULES = ('jdewitt.pipeline', 'jdewitt.hf', 'jdewitt.search', 'jdewitt.export')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--module', default='jdewitt.job_cli',
                        help='module the job commands live in (default %(default)s)')
    args = parser.parse_args(argv)

    requested = []
    inherited = []
    real_import = builtins.__import__

    def traced(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        root = name.split('.')[0]
        absolute = name if level == 0 else None
        importer = (globals or {}).get('__name__') or ''
        # Only an import asked for by jdewitt's own code makes the job commands
        # need an extra. A base dependency dragging its own transitive in (gguf
        # reaches mistral_common, which reaches huggingface_hub) is that
        # dependency's business, not a jdewitt import to fix.
        if root in BLOCKED or absolute in BLOCKED_MODULES:
            if importer.split('.')[0] == 'jdewitt':
                requested.append(f'{name} (from {importer})')
            else:
                inherited.append(f'{name} (from {importer or "the entry script"})')
        return real_import(name, globals, locals, fromlist, level)

    builtins.__import__ = traced
    try:
        importlib.import_module(args.module)
    except ImportError as error:
        print(f'FAIL: {args.module} does not import on this interpreter: {error}')
        return 1
    finally:
        builtins.__import__ = real_import

    print(f'{args.module} imports on {sys.version.split()[0]}')
    print('  asked for by jdewitt code:', sorted(set(requested)) or 'nothing from the fit extra')
    print('  reached through a base dependency (not jdewitt):',
          sorted(set(inherited)) or 'none')
    if requested:
        print('RESULT: FAIL')
        for name in sorted(set(requested)):
            print(f'  the import graph reaches {name}; that name belongs to the fit extra')
        return 1
    print('RESULT: PASS (generate, score and status import with numpy and gguf alone)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
