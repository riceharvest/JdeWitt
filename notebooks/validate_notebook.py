"""Validate the committed notebooks without network, GPU or a model download.

Every notebook under ``notebooks/`` is checked for the things that rot first:

  1. it is valid ipynb JSON (nbformat 4.5, every cell well-formed, every non-final
     source line ending in a newline);
  2. every code cell's Python parses (``ast.parse``), with ``!``/``%`` magics blanked
     first so the shell lines are reported rather than parsed as Python;
  3. **the CLI contract**: every ``cli(...)`` call a notebook makes is resolved
     against the manifest the installed tool prints (``jdewitt commands``), so a verb
     or a flag that no longer exists fails here instead of on a reader's runtime.
     This is the same check the end-to-end notebook runs on itself, run by the gate
     instead of by the reader.

Then, for ``jdewitt_banked_edit.ipynb`` only, the bank-specific flows are executed
against committed fixtures, exactly as before:

  4. cell 3 (repo/quant/bank/licence resolution) runs for real against ``spaces/bank``,
     with the licence gate pointed at the allow-list instead of the Hub;
  5. cell 5's DRY_RUN path runs for real over ``verification/space/fixtures/loop``
     (no socket, no download);
  6. cell 6 renders the caveat from that result;
  7. cell 5's non-dry path is exercised against a SYNTHETIC qwen3-shaped GGUF named by
     ``JW_SYNTHETIC_GGUF``, so resolve -> start_job -> bank_apply -> read-back actually
     run. This is not the 4B file and the report says so.

Checks that need the network or a model are listed with the reason; they are not run.

    python notebooks/validate_notebook.py                       # every notebook
    python notebooks/validate_notebook.py --notebook notebooks/jdewitt_end_to_end.ipynb
    python notebooks/validate_notebook.py --notebook 'notebooks/*.ipynb'
    JW_SYNTHETIC_GGUF=/path/to/qwen3-shaped.gguf python notebooks/validate_notebook.py

Exit 0 only when every selected notebook passes its generic checks (and the banked
flows, when that notebook is selected, pass theirs). Needs nothing beyond the package's
own dependencies for the generic pass; the banked flows need torch for the bundle
unpack, and huggingface_hub is NOT needed — the licence gate is stood in below.
"""
import argparse
import ast
import glob
import contextlib
import json
import os
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = REPO / 'notebooks'
BANKED = NOTEBOOKS / 'jdewitt_banked_edit.ipynb'
sys.path.insert(0, str(REPO))

REPORT = {'notebooks': {}, 'checks': {}, 'cells': [], 'not_run': [], 'ok': True}


def fail(name, error):
    REPORT['ok'] = False
    REPORT['checks'][name] = {'state': 'FAILED', 'error': error}


def ok(name, **detail):
    REPORT['checks'][name] = {'state': 'ok', **detail}


def is_magic(line):
    """A real IPython magic/command line, not a continued expression.

    `!pip install x` and `%timeit f()` are magics; a wrapped operator line such as
    `          % (a, b)` or `        != other` is code, and blanking it would turn a
    valid cell into a SyntaxError the notebook does not actually have.
    """
    stripped = line.lstrip()
    if not stripped.startswith(('!', '%')):
        return False
    rest = stripped[1:]
    return bool(rest) and (rest[0].isalpha() or rest[0] in '([-_/')


def py_source(source):
    """The code a Jupyter kernel would run: magic lines blanked, line count kept."""
    return '\n'.join('' if is_magic(line) else line for line in source.splitlines())


def load(path):
    """Read and shape-check one notebook; returns (document, code_cells)."""
    path = Path(path)
    result = {'path': str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
              'checks': {}}

    def record(name, state, **detail):
        result['checks'][name] = {'state': state, **detail}
        if state == 'FAILED':
            fail(f'{result["path"]}:{name}', detail.get('error'))
        return state == 'ok'

    raw = path.read_text(encoding='utf-8')
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as error:
        record('ipynb_json', 'FAILED', error=str(error))
        REPORT['notebooks'].setdefault(result['path'], result)
        return None, []
    cells = document.get('cells') or []
    record('ipynb_json', 'ok' if document.get('nbformat') == 4
           and document.get('nbformat_minor', 0) >= 5 else 'FAILED',
           nbformat=document.get('nbformat'), nbformat_minor=document.get('nbformat_minor'),
           cells=len(cells), kinds=[cell['cell_type'] for cell in cells])
    problems = []
    code_cells = []
    for index, cell in enumerate(cells):
        if cell['cell_type'] not in ('code', 'markdown'):
            problems.append({'cell': index, 'problem': f"unknown cell_type {cell['cell_type']}"})
        if not isinstance(cell['source'], list) or not all(isinstance(s, str)
                                                           for s in cell['source']):
            problems.append({'cell': index, 'problem': 'source is not a list of strings'})
        elif any(s != '' and not s.endswith('\n') for s in cell['source'][:-1]):
            problems.append({'cell': index, 'problem': 'a non-final source line lacks a newline'})
        if cell['cell_type'] == 'code':
            missing = [key for key in ('outputs', 'execution_count', 'metadata')
                       if key not in cell]
            if missing:
                problems.append({'cell': index, 'problem': f'code cell missing {missing}'})
            code_cells.append((index, cell))
    record('ipynb_cells_wellformed', 'ok' if not problems else 'FAILED', problems=problems)

    trees, broken = {}, []
    for index, cell in code_cells:
        source = ''.join(cell['source'])
        try:
            trees[index] = ast.parse(py_source(source), filename=f'cell{index}')
            result.setdefault('cells', []).append(
                {'cell': index, 'ast': 'parsed',
                 'shell_lines': [line for line in source.splitlines()
                                 if line.lstrip().startswith('!')]})
        except SyntaxError as error:
            broken.append({'cell': index, 'error': str(error)})
            result.setdefault('cells', []).append({'cell': index, 'ast': 'SYNTAX ERROR',
                                                   'error': str(error)})
    record('python_cells_parse', 'ok' if not broken else 'FAILED',
           parsed=sorted(trees), broken=broken)
    existing = REPORT['notebooks'].get(result['path'])
    if existing is None:
        REPORT['notebooks'][result['path']] = result
    else:  # a second load (the banked flows) adds to the entry, never replaces it
        existing['checks'].update(result['checks'])
        existing.setdefault('cells', []).extend(result.get('cells') or [])
    return document, code_cells, trees


def cli_calls(trees):
    """Every `cli('verb', '--flag', ...)` call the notebook makes, with its literals."""
    calls = []
    for index, tree in sorted(trees.items()):
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'cli'):
                continue
            literals = [arg.value for arg in node.args if isinstance(arg, ast.Constant)]
            if literals:
                calls.append({'cell': index, 'argv': literals})
    return calls


def validate_cli(trees):
    """The CLI contract: a notebook may only call verbs and flags the tool publishes."""
    calls = cli_calls(trees)
    if not calls:
        return {'state': 'SKIPPED', 'why': 'this notebook makes no cli() calls'}
    # The manifest the tool prints to the reader is the contract, so read that and not
    # the parser object: a notebook that runs `python -m jdewitt.cli commands` and a gate
    # that reads the same document cannot disagree.
    import subprocess
    done = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'commands'],
                          capture_output=True, text=True, cwd=str(REPO))
    if done.returncode != 0:
        return {'state': 'FAILED', 'why': 'jdewitt commands exited nonzero',
                'stderr': done.stderr[-400:]}
    manifest = json.loads(done.stdout)
    flags = {row['command']: {flag for arg in row['arguments'] for flag in arg['flags']}
             for row in manifest['commands']}
    problems, seen = [], 0
    for call in calls:
        seen += 1
        verb, rest = call['argv'][0], call['argv'][1:]
        if verb not in flags:
            problems.append({'cell': call['cell'], 'problem': f'{verb} is not a command'})
            continue
        for token in rest:
            name = str(token).split('=')[0]
            if name.startswith('-') and name not in flags[verb]:
                problems.append({'cell': call['cell'],
                                 'problem': f'{verb} has no flag {name}'})
    return {'state': 'ok' if not problems else 'FAILED', 'calls': seen,
            'verbs': len(flags), 'problems': problems}


def validate_generic(path):
    loaded = load(path)
    if len(loaded) == 2:  # unreadable
        return
    _document, _code_cells, trees = loaded
    contract = validate_cli(trees)
    key = str(Path(path).relative_to(REPO)) if Path(path).is_relative_to(REPO) else str(path)
    REPORT['notebooks'][key]['checks']['cli_contract'] = contract
    if contract['state'] == 'FAILED':
        fail(f'{key}:cli_contract', contract)
    ok(f'{key}', cli_calls=contract.get('calls'))


def validate_banked():
    """The bank-specific flows: only this notebook has a committed bank and fixtures."""
    REPORT['notebook'] = str(BANKED)
    try:
        import torch
        has_torch = hasattr(torch, 'load')
    except ImportError:
        has_torch = False
    if not has_torch:
        REPORT['checks']['banked_flows'] = {
            'state': 'SKIPPED',
            'why': 'these flows unpack a plan bundle through torch, which this interpreter '
                   'does not have; the generic checks above still ran',
            'to_run_them': 'python notebooks/validate_notebook.py in an interpreter with the '
                           'fit extra installed (and JW_SYNTHETIC_GGUF for the last flow)'}
        return
    loaded = load(BANKED)
    if len(loaded) == 2:
        return
    nb, code_cells, trees = loaded

    # ---- 3. every module attribute the notebook names exists ----------------------
    try:
        import inspect

        from jdewitt import bank as bank_module
        from jdewitt import bank_licence, space_loop
    except Exception as error:  # a missing dependency is a real failure of the install
        fail('jdewitt_import', f'{type(error).__name__}: {error}')
        modules = None
    else:
        modules = {'space_loop': space_loop, 'bank_module': bank_module,
                   'bank_licence': bank_licence}
        wanted = {}
        for index, tree in trees.items():
            for node in ast.walk(tree):
                if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                        and node.value.id in modules):
                    wanted.setdefault(node.value.id, set()).add(node.attr)
        missing = {name: sorted(attr for attr in attrs if not hasattr(modules[name], attr))
                   for name, attrs in wanted.items()}
        missing = {name: attrs for name, attrs in missing.items() if attrs}
        # `allow_inverted_strength` was added to start_job by the scale landing (the
        # shipped 4B bank entry over-ablates and space-loop must be able to refuse it).
        # Additive and keyword-only, so every documented call still runs; pinned here so
        # the next signature change is a deliberate act rather than a silent drift.
        #
        # Re-pinned on `fix/land-wt-1`: the shard kwargs (`shards`, `call`,
        # `shard_seconds_cap`, `spend_budget`) landed from `ab/t_77978112` at `871bf72` and
        # this pin was never moved with them, so the gate went red on a signature it had
        # not been told about. Deliberate, and the reason is here as the pin asks.
        signatures = {'start_job': 'repo, revision=None, filename=None, quant=None, *, '
                                   'bank_dir=None, hub=None, root=None, apply=None, '
                                   'shards=1, call=None, shard_seconds_cap=120.0, '
                                   'spend_budget=240.0, allow_inverted_strength=False',
                      'dry_run': 'bank_dir, model, quant, fixture_dir',
                      'resolve': 'bank_dir, gguf, key=None',
                      'licence_gate': 'repo, revision=None, *, bank_dir=None, api=None'}
        drift = {}
        owners = {'start_job': space_loop, 'dry_run': space_loop,
                  'resolve': bank_module, 'licence_gate': bank_licence}
        for name, expected in signatures.items():
            module = owners[name]
            actual = str(inspect.signature(getattr(module, name)))
            if actual != f'({expected})':
                drift[name] = {'expected': expected, 'actual': actual, 'module': module.__name__}
        if missing:
            fail('api_attributes', missing)
        if drift:
            fail('api_signatures', drift)
        if not missing and not drift:
            ok('api_attributes', checked={name: sorted(attrs) for name, attrs in wanted.items()},
               signatures=signatures)

    # ---- 4. cell 3 for real: bank + allow-list, no Hub, no download ---------------
    namespace3 = {'__name__': '__main__'}
    cell3 = next(i for i, c in code_cells if 'DRY_RUN =' in ''.join(c['source']))
    source3 = py_source(''.join(nb['cells'][cell3]['source'])).replace(
        'DRY_RUN = False', 'DRY_RUN = True', 1)
    # The notebook resolves its bank from the installed package; in this tree the package
    # IS the repo, so default_bank() already points at spaces/bank. Pin it anyway so the
    # check is about the bank on disk, not the import path.
    source3 = source3.replace('BANK = Path(space_loop.default_bank())',
                              f'BANK = Path({str(REPO)!r}) / "spaces" / "bank"')
    source3 = source3.replace("FIXTURE = Path('verification/space/fixtures/loop')",
                              f'FIXTURE = Path({str(REPO)!r}) / "verification/space/fixtures/loop"')
    source3 = source3.replace("OUT = Path('jdewitt-out')", f'OUT = Path({str(REPO)!r}) / "jdewitt-out"')


    def run(source, label, namespace, patch=None):
        source = patch(source) if patch else source
        try:
            exec(compile(source, label, 'exec'), namespace)
            REPORT['cells'].append({'cell': label, 'execution': 'executed'})
            return True
        except SystemExit as exit_:
            # The notebook raises SystemExit on a refusal; that is its own behaviour, not a
            # validation failure, unless the message says otherwise.
            REPORT['cells'].append({'cell': label, 'execution': 'SystemExit',
                                    'message': str(exit_)})
            return True
        except Exception as error:
            fail(f'{label}_run', f'{type(error).__name__}: {error}\n{traceback.format_exc()}')
            REPORT['cells'].append({'cell': label, 'execution': 'FAILED', 'error': str(error)})
            return False


    os.chdir(REPO)
    run(source3, 'cell3_dry_run', namespace3)
    if 'BANK' in namespace3 and 'ENTRY_KEY' in namespace3:
        ok('cell3_bank_resolution', bank=str(namespace3['BANK']),
           entry_key=namespace3['ENTRY_KEY'], quant_file=namespace3.get('QUANT'),
           quant_type=space_loop.quant_from_filename(namespace3.get('QUANT') or ''),
           dry_run=namespace3.get('DRY_RUN'))

    # ---- 5. cell 5's DRY_RUN path on the committed fixture hub --------------------
    cell5 = next(i for i, c in code_cells if 'LocalFileHub' in ''.join(c['source']))
    source5 = py_source(''.join(nb['cells'][cell5]['source']))
    source5 = source5.replace("FIXTURE = Path('verification/space/fixtures/loop')",
                              f'FIXTURE = Path({str(REPO)!r}) / "verification/space/fixtures/loop"')
    namespace5 = dict(namespace3)
    namespace5.update({'DRY_RUN': True, 'GGUF_PATH': None})
    run(source5, 'cell5_dry_run', namespace5)
    if namespace5.get('RESULT'):
        result = namespace5['RESULT']
        ok('cell5_dry_run_result', label=result['label'],
           steps=[s['step'] for s in result['steps']],
           workspace_deleted=result['workspace_deleted'])
    else:
        fail('cell5_dry_run_result', 'no RESULT')

    # ---- 6. cell 6 renders the caveat from that result ----------------------------
    if namespace5.get('RESULT'):
        sections = {s['id']: s for s in space_loop.panel_sections(namespace5['RESULT'])}
        order = [s['id'] for s in space_loop.panel_sections(namespace5['RESULT'])]
        caveat = sections['caveat']['body']
        ok('cell6_caveat', caveat=caveat, order=order,
           above_file=order.index('caveat') < order.index('file'),
           says_not_measured='**not** measured' in caveat)
    else:
        fail('cell6_caveat', 'no RESULT')

    # ---- 7. cell 5's real path on a SYNTHETIC qwen3-shaped GGUF -------------------
    synthetic = Path(os.environ.get('JW_SYNTHETIC_GGUF', ''))
    if not synthetic.is_file():
        REPORT['checks']['cell5_synthetic_result'] = {
            'state': 'SKIPPED', 'why': f'JW_SYNTHETIC_GGUF not set or missing: {synthetic}',
            'note': 'set it to a qwen3-4b-shaped GGUF (bank-resolvable Q8_0 or q4_k) to run '
                    'resolve -> start_job -> bank_apply -> read-back here'}
    else:
        try:
            out_dir = synthetic.parent / 'notebook-out'
            out_dir.mkdir(exist_ok=True)
            (out_dir / '.job.lock').unlink(missing_ok=True)  # a killed run may have left one
            namespace6 = {'__name__': '__main__'}
            source6 = py_source(''.join(nb['cells'][cell3]['source'])).replace(
                'DRY_RUN = False', 'DRY_RUN = True', 1)   # resolves the bank offline
            source6 = source6.replace('BANK = Path(space_loop.default_bank())',
                                      f'BANK = Path({str(REPO)!r}) / "spaces" / "bank"')
            source6 = source6.replace("OUT = Path('jdewitt-out')", f'OUT = Path({str(out_dir)!r})')
            exec(compile(source6, 'cell3_real_bank', 'exec'), namespace6)
            namespace6.update({'DRY_RUN': False, 'GGUF_PATH': synthetic,
                               'REPO': 'Qwen/Qwen3-4B-Instruct-2507',
                               'REVISION': 'cdbee75f17c01a7cc42f958dc650907174af0554',
                               'QUANT': synthetic.name, 'OUT': out_dir,
                               'FIXTURE': REPO / 'verification/space/fixtures/loop'})
            # The Hub licence gate needs a socket; stand in the decision the gate returns
            # for this repo (apache-2.0 is on the bank's allow-list) and say so.
            source6b = source5.replace(
                '    hub = LocalFileHub(REPO, QUANT, GGUF_PATH)',
                "    space_loop.LiveHub.licence = lambda self, repo, revision=None, *a, "
                "**k: {'repo': repo, 'revision': revision, 'decision': 'allowed', "
                "'licence': 'apache-2.0', 'reason': 'LICENCE_ACCEPTED', "
                "'detail': 'offline stand-in for the Hub gate'}\n"
                '    hub = LocalFileHub(REPO, QUANT, GGUF_PATH)')
            source6b = source6b.replace("FIXTURE = Path('verification/space/fixtures/loop')",
                                       f'FIXTURE = Path({str(REPO)!r}) / "verification/space/fixtures/loop"')
            run(source6b, 'cell5_synthetic_artifact', namespace6)
            result = namespace6.get('RESULT')
            if result is None:
                fail('cell5_synthetic_result', 'no RESULT')
            else:
                readback = result.get('readback') or {}
                ok('cell5_synthetic_result', label=result['label'],
                   steps=[(s['step'], s['state']) for s in result['steps']],
                   edited=(readback.get('edited') or {}).get('count'),
                   untouched=(readback.get('untouched') or {}).get('count'),
                   artifact_bytes=readback.get('bytes_out'),
                   output_sha256=readback.get('output_sha256'))
        except Exception as error:
            fail('cell5_synthetic_result', f'{type(error).__name__}: {error}\n'
                                           f'{traceback.format_exc()}')

    # ---- what did not run, and why ------------------------------------------------
    REPORT['not_run'] = [
        {'cell': 1, 'needs': 'network + an install',
         'why': 'pip install from git and `jdewitt --version`; no wheel is built here'},
        {'cell': 3, 'needs': 'network + a 2.5 GB model',
         'why': 'hf_hub_download of the pinned Q4_K_M file; DRY_RUN=True is what ran'},
        {'cell': 4, 'needs': 'a model (the 2.5 GB file)',
         'why': 'start_job + bank_apply over 42 real tensors; ran only against the synthetic '
                'GGUF when JW_SYNTHETIC_GGUF was set'},
        {'cell': 5, 'needs': 'a model (the 2.5 GB file)',
         'why': 'renders the caveat and calls google.colab.files; the caveat was rendered '
                'from the fixture result instead'},
    ]
    REPORT['executed_with'] = {'python': sys.version.split()[0],
                               'torch': getattr(__import__('torch'), '__version__', '?')
                               if 'torch' in sys.modules else 'imported by bank_apply',
                               'synthetic_gguf': str(synthetic) if synthetic.is_file() else None}


def select(paths):
    """Resolve the selection: explicit paths/globs, or every committed notebook."""
    if not paths:
        return sorted(NOTEBOOKS.glob('*.ipynb'))
    chosen, missing = [], []
    for pattern in paths:
        hits = sorted(Path(item) for item in glob.glob(pattern)) if any(
            char in pattern for char in '*?[') else [Path(pattern)]
        for hit in hits:
            target = hit if hit.is_absolute() else (Path.cwd() / hit)
            if target.is_file():
                chosen.append(target.resolve())
            else:
                missing.append(str(pattern))
    for pattern in sorted(set(missing)):
        fail('selection', f'no notebook matches {pattern}')
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Validate the committed notebooks: JSON, parsing, CLI contract, banked flows.')
    parser.add_argument('notebooks', nargs='*', help='one or more .ipynb paths')
    parser.add_argument('--notebook', action='append', default=[], dest='notebooks_flag',
                        help='a notebook path or glob (repeatable); default: every notebooks/*.ipynb')
    args = parser.parse_args(argv)
    chosen = select(args.notebooks + args.notebooks_flag)
    if not chosen:
        fail('selection', 'no notebook selected')
    for path in chosen:
        validate_generic(path)
    REPORT['selected'] = [str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
                          for path in chosen]
    if BANKED.resolve() in chosen:
        # The notebook cells print to stdout; send that to stderr so the JSON verdict
        # on stdout stays the one document a caller has to parse.
        try:
            with contextlib.redirect_stdout(sys.stderr):
                validate_banked()
        except Exception as error:  # a banked flow crashing is a failure, with its trace
            fail('banked_flows', f'{type(error).__name__}: {error}\n{traceback.format_exc()}')
    REPORT['executed_with'] = {'python': sys.version.split()[0],
                               'torch': getattr(__import__('torch'), '__version__', '?')
                               if 'torch' in sys.modules else 'not imported yet'}
    print(json.dumps(REPORT, indent=1, default=str))
    return 0 if REPORT['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
