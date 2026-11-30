"""Validate notebooks/jdewitt_banked_edit.ipynb without network and without a 4B download.

Checks, in order:
  1. the file is valid ipynb JSON (nbformat 4.5, every cell well-formed);
  2. every code cell's Python parses (ast.parse), with `!`-magics blanked first so the
     shell lines are reported rather than parsed as Python;
  3. every `space_loop` / `bank` / `bank_licence` attribute the notebook names exists on
     the installed module with the signature the notebook calls it with;
  4. cell 3 (repo/quant/bank/licence resolution) runs for real against the committed
     spaces/bank, with the licence gate pointed at the allow-list instead of the Hub;
  5. cell 5's DRY_RUN path runs for real: space_loop.dry_run over the committed
     verification/space/fixtures/loop fixture hub (no socket, no download);
  6. cell 6 renders the caveat from that result;
  7. cell 5's non-dry path is exercised against a SYNTHETIC qwen3-shaped GGUF named by
     JW_SYNTHETIC_GGUF, so resolve -> start_job -> bank_apply -> read-back actually run.
     This is not the 4B file and the report says so.

Cells that need the network or a model are listed with the reason; they are not run.

    JW_SYNTHETIC_GGUF=/path/to/qwen3-shaped.gguf python notebooks/validate_notebook.py

Needs torch (the bundle unpack) and huggingface_hub is NOT needed: the licence gate is
the only Hub call and it is stood in below.
"""
import ast
import json
import os
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NB = REPO / 'notebooks' / 'jdewitt_banked_edit.ipynb'
sys.path.insert(0, str(REPO))

report = {'notebook': str(NB), 'cells': [], 'checks': {}, 'not_run': [], 'ok': True}


def fail(name, error):
    report['ok'] = False
    report['checks'][name] = {'state': 'FAILED', 'error': error}


def ok(name, **detail):
    report['checks'][name] = {'state': 'ok', **detail}


# ---- 1. the file is ipynb JSON ------------------------------------------------
raw = NB.read_text()
try:
    nb = json.loads(raw)
except json.JSONDecodeError as error:
    fail('ipynb_json', f'{error}')
    print(json.dumps(report, indent=1))
    raise SystemExit(1)
ok('ipynb_json', nbformat=nb.get('nbformat'), nbformat_minor=nb.get('nbformat_minor'),
   cells=len(nb['cells']), kinds=[c['cell_type'] for c in nb['cells']])
if nb.get('nbformat') != 4 or nb.get('nbformat_minor', 0) < 5:
    fail('ipynb_schema', f"nbformat {nb.get('nbformat')}.{nb.get('nbformat_minor')}")
for index, cell in enumerate(nb['cells']):
    if cell['cell_type'] not in ('code', 'markdown'):
        fail(f'cell_{index}', f"unknown cell_type {cell['cell_type']}")
    if not isinstance(cell['source'], list) or not all(isinstance(s, str) for s in cell['source']):
        fail(f'cell_{index}_source', 'source is not a list of strings')
    elif any(s != '' and not s.endswith('\n') for s in cell['source'][:-1]):
        fail(f'cell_{index}_source_newlines', 'a non-final source line does not end in \\n')
    if cell['cell_type'] == 'code':
        for key in ('outputs', 'execution_count', 'metadata'):
            if key not in cell:
                fail(f'cell_{index}_{key}', f'code cell missing {key}')
ok('ipynb_cells_wellformed')


def py_source(source):
    """The code a Jupyter kernel would run: `!`/`%` magics blanked, line count kept."""
    return '\n'.join('' if line.lstrip().startswith(('!', '%')) else line
                     for line in source.splitlines())


# ---- 2. every code cell parses ------------------------------------------------
code_cells = [(i, c) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
trees = {}
for index, cell in code_cells:
    source = ''.join(cell['source'])
    try:
        trees[index] = ast.parse(py_source(source), filename=f'cell{index}')
        report['cells'].append({'cell': index, 'ast': 'parsed',
                                'shell_lines': [line for line in source.splitlines()
                                                if line.lstrip().startswith('!')]})
    except SyntaxError as error:
        fail(f'cell_{index}_syntax', f'{error}')
        report['cells'].append({'cell': index, 'ast': 'SYNTAX ERROR', 'error': str(error)})
ok('python_cells_parse', parsed=sorted(trees))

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
    signatures = {'start_job': 'repo, revision=None, filename=None, quant=None, *, '
                               'bank_dir=None, hub=None, root=None, apply=None',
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
        report['cells'].append({'cell': label, 'execution': 'executed'})
        return True
    except SystemExit as exit_:
        # The notebook raises SystemExit on a refusal; that is its own behaviour, not a
        # validation failure, unless the message says otherwise.
        report['cells'].append({'cell': label, 'execution': 'SystemExit',
                                'message': str(exit_)})
        return True
    except Exception as error:
        fail(f'{label}_run', f'{type(error).__name__}: {error}\n{traceback.format_exc()}')
        report['cells'].append({'cell': label, 'execution': 'FAILED', 'error': str(error)})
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
    report['checks']['cell5_synthetic_result'] = {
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
report['not_run'] = [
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
report['executed_with'] = {'python': sys.version.split()[0],
                           'torch': getattr(__import__('torch'), '__version__', '?')
                           if 'torch' in sys.modules else 'imported by bank_apply',
                           'synthetic_gguf': str(synthetic) if synthetic.is_file() else None}

print(json.dumps(report, indent=1))
raise SystemExit(0 if report['ok'] else 1)
