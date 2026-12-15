#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove which modules import without the fit extra, and that nothing core drags it in.

pyproject.toml lists ``numpy`` and ``gguf`` as the only dependencies and puts torch,
optuna, transformers and the HF stack behind the ``fit`` extra. ``jdewitt status``,
``generate`` and ``score --mode refusal-check`` are advertised as working on a plain
install, so importing their module must not reach any of those packages: an eager
``from .pipeline import ...`` once pulled optuna and torch in, and every job command
died with EXTRA_MISSING on an interpreter without them.

Two checks, because the failure has two shapes:

1. **The job trace.** Walk the import graph the way the interpreter does -- a real
   ``import jdewitt.job_cli`` with the heavy names traced -- and report what was
   requested. A name jdewitt's own code asks for at import time is a defect; a name a
   base dependency drags in (gguf reaches mistral_common) is that dependency's business.
2. **The module sweep.** Import every ``jdewitt`` module with every optional package
   *blocked*, and compare the result to ``EXTRAS`` below: the modules that genuinely
   import an extra at module scope. A module outside that table that fails is a new
   eager optional import (the ``jdewitt doctor`` -> pipeline -> optuna shape, and the
   ``validate-run`` -> search -> optuna shape, both fixed this way). A module *inside*
   the table that now imports clean is a stale declaration. The reversed edge is checked
   statically too: no module outside the table may import a table member at module
   scope, because that is exactly how a read-only command inherits a training extra.

Run it with any interpreter; the sweep blocks the extras itself, so the verdict does not
depend on what this host happens to have installed. No test framework:
``python3 scripts/job_import_graph.py``.
"""
import argparse
import ast
import builtins
import importlib
import importlib.abc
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

# Every optional package a jdewitt module may not import on a plain install, grouped by
# where it comes from. `fit` is the pyproject extra; `undeclared` means the package is
# named by no declared extra at all (see the note in the report for `safetensors`).
OPTIONAL_ROOTS = {
    'torch': 'fit', 'torchvision': 'fit', 'transformers': 'fit', 'optuna': 'fit',
    'accelerate': 'fit', 'bitsandbytes': 'fit', 'sentencepiece': 'fit', 'google': 'fit',
    'safetensors': 'undeclared', 'huggingface_hub': 'undeclared', 'tokenizers': 'undeclared',
    'pyarrow': 'datasets', 'triton': 'xpu', 'matplotlib': 'undeclared', 'scipy': 'undeclared',
    'pandas': 'undeclared', 'PIL': 'undeclared', 'datasets': 'undeclared', 'peft': 'undeclared',
    'pytest': 'test',
}

# Modules that genuinely import an optional package at module scope, and the package.
# This is the declaration the sweep holds honest: it is not a wish list, it is the set of
# modules whose own work IS the model runtime (capture, fit, the HF tree search) or the
# safetensors writer. Everything else must import with numpy and gguf alone.
EXTRAS = {
    'pipeline': 'optuna, torch, huggingface_hub',
    'repack': 'safetensors',
    'capture': 'torch',
    'editor': 'torch',
    'erasure': 'torch',
    'export': 'torch, safetensors',
    'hf': 'torch, transformers',
    'merged_cache': 'torch',
    'numerics': 'torch',
    'phases': 'torch',
    'plans': 'torch',
    # the CUDA codec: torch at import scope, and the `xpu` extra's build is what
    # makes it usable. Imported lazily, only on device='cuda'.
    'quants_cuda': 'torch (xpu)',
    'sae': 'torch',
    'sae_fit': 'torch',
    'training': 'torch',
    'tree_hf': 'torch, transformers',
    'tree_ranker': 'torch',
    'tree_search': 'torch',
}


class ExtrasBlocked(importlib.abc.MetaPathFinder):
    """Refuse every optional package, so a plain install is what gets measured."""

    def __init__(self):
        self.hit = None

    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split('.')[0]
        if root in OPTIONAL_ROOTS:
            self.hit = root
            raise ModuleNotFoundError(f'no module named {root!r} (blocked: {OPTIONAL_ROOTS[root]})',
                                      name=root)
        return None


def module_names():
    return sorted(path.stem for path in (REPO / 'jdewitt').glob('*.py')
                  if path.stem not in ('__init__', '__main__'))


def module_level_imports(path):
    """(line, module) for every import at module scope of a jdewitt module, plus optionals."""
    tree = ast.parse(path.read_text(), filename=str(path))
    package = {stem for stem in module_names()}
    found = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split('.')[0]
                found.append((node.lineno, root, root in package))
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:
                continue
            root = node.module.split('.')[0]
            found.append((node.lineno, root, root in package))
    return found


def trace_job_module(module):
    """What `import <module>` asks for, split into jdewitt's own requests and inherited."""
    requested = []
    inherited = []
    real_import = builtins.__import__

    def traced(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        root = name.split('.')[0]
        absolute = name if level == 0 else None
        importer = (globals or {}).get('__name__') or ''
        if root in BLOCKED or absolute in BLOCKED_MODULES:
            if importer.split('.')[0] == 'jdewitt':
                requested.append(f'{name} (from {importer})')
            else:
                inherited.append(f'{name} (from {importer or "the entry script"})')
        return real_import(name, globals, locals, fromlist, level)

    builtins.__import__ = traced
    try:
        importlib.import_module(module)
    except ImportError as error:
        print(f'FAIL: {module} does not import on this interpreter: {error}')
        return None, None
    finally:
        builtins.__import__ = real_import
    return sorted(set(requested)), sorted(set(inherited))


def purge_optional():
    """Drop every cached optional package, so the blocker is asked instead of the cache.

    Without this the verdict depends on what the host has installed: `import torch`
    succeeds from `sys.modules` on an interpreter whose torch is a hollow namespace
    directory, and the module that "needs" it then reports clean. `gguf` and `jdewitt`
    go too, so the job trace re-executes its real imports instead of reading a cache the
    sweep already filled.
    """
    for name in [name for name in sys.modules
                 if name.split('.')[0] in OPTIONAL_ROOTS
                 or name.split('.')[0] in ('gguf', 'jdewitt')]:
        del sys.modules[name]


def sweep():
    """Import every module with the optional packages blocked; return the rows."""
    blocked = ExtrasBlocked()
    purge_optional()
    sys.meta_path.insert(0, blocked)
    rows = []
    try:
        for name in module_names():
            blocked.hit = None
            row = {'module': name, 'declared': EXTRAS.get(name), 'ok': True,
                   'blocked_by': None, 'environment': None}
            try:
                importlib.import_module(f'jdewitt.{name}')
            except ModuleNotFoundError as error:
                row['ok'] = False
                row['blocked_by'] = blocked.hit
                if blocked.hit is None:
                    row['environment'] = f'{error.name or error} is not installed here'
            except ImportError as error:
                row['ok'] = False
                row['blocked_by'] = blocked.hit
                row['environment'] = str(error)[:120]
            rows.append(row)
    finally:
        sys.meta_path.remove(blocked)
    return rows


def reversed_edges():
    """Module-scope imports of a declared-extras module from a module outside that table."""
    bad = []
    for name in module_names():
        if name in EXTRAS:
            continue
        for line, root, internal in module_level_imports(REPO / 'jdewitt' / f'{name}.py'):
            if internal and root in EXTRAS:
                bad.append((name, line, root))
    return bad


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--module', default='jdewitt.job_cli',
                        help='module the job commands live in (default %(default)s)')
    parser.add_argument('--no-sweep', action='store_true',
                        help='only trace the job module, skip the whole-package sweep')
    args = parser.parse_args(argv)

    failures = 0
    if not args.no_sweep:
        rows = sweep()
        declared_ok = [row for row in rows if row['declared'] and not row['ok']]
        sneaked = [row for row in rows if not row['declared'] and not row['ok']]
        stale = [row for row in rows if row['declared'] and row['ok']]
        environment = [row for row in rows if row['environment'] and not row['declared']]
        core_ok = len(rows) - len(declared_ok) - len(sneaked) - len(environment)
        print(f'\nmodule sweep: {len(rows)} modules imported with every optional package blocked')
        print(f'  {core_ok} import with numpy and gguf alone')
        print(f'  {len(declared_ok)} declare an extra at module scope, as EXTRAS says: '
              + (', '.join(f"{row['module']} ({row['blocked_by']})" for row in declared_ok) or 'none'))
        if stale:
            failures += 1
            print('FAIL: EXTRAS declares an extra these modules do not need at import scope '
                  '(stale declaration):')
            for row in stale:
                print(f"  jdewitt/{row['module']}.py declares {row['declared']} and imports clean")
        if sneaked:
            failures += 1
            print('FAIL: these modules need an optional extra at import scope and are not in EXTRAS:')
            for row in sneaked:
                print(f"  jdewitt/{row['module']}.py reaches {row['blocked_by'] or 'an unknown import'}")
        for row in environment:
            print(f"  environment: jdewitt/{row['module']}.py could not be measured: {row['environment']}")
        bad = reversed_edges()
        if bad:
            failures += 1
            print('FAIL: a module outside EXTRAS imports a declared-extras module at module scope:')
            for name, line, root in bad:
                print(f'  jdewitt/{name}.py:{line} imports {root}, which needs an extra at import')
        else:
            print('  no module outside EXTRAS imports one of them at module scope')

    purge_optional()
    requested, inherited = trace_job_module(args.module)
    if requested is None:
        failures += 1
    else:
        print(f'\n{args.module} imports on {sys.version.split()[0]}')
        print('  asked for by jdewitt code:', requested or 'nothing from the fit extra')
        print('  reached through a base dependency (not jdewitt):', inherited or 'none')
        if requested:
            failures += 1
            print('FAIL: the job import graph reaches an optional extra')
            for name in requested:
                print(f'  the import graph reaches {name}; that name belongs to the fit extra')

    if failures:
        print('RESULT: FAIL')
        return 1
    print('RESULT: PASS (generate, score and status import with numpy and gguf alone, and '
          'every module outside EXTRAS imports with numpy and gguf alone)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
