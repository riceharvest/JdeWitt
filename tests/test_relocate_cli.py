# SPDX-License-Identifier: AGPL-3.0-or-later
"""`relocate` as a user meets it: the surface, the four refusals, and the document.

The command answers one question — did the edit remove refusal, or move it — from
two capture records files, and its whole honesty story lives in what it does when
the answer is not measurable. So the tests are ordered the way the command is:

  * the surface: `relocate` is in `commands` with its published schema, `schemas
    --print relocate` emits the body, and `--help` renders under a meta-path
    blocker that raises on any torch/transformers import (a report about records
    must never need the model runtime to describe itself);
  * the four refusals, each on a real records pair written with `torch.save`:
    routing never measured on the edited half (RELOCATE_ROUTING_UNMEASURED), a
    baseline that is absent or carries no routing (RELOCATE_BASE_MISSING), a
    footprint layer no routed row reaches
    (RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT), and an unparsable operand
    (RELOCATE_INPUT). Each exits 1 with the code in the envelope and a `next`
    command; a missing flag is argparse's exit 2, not a refusal;
  * the document: `jdewitt.expertmass` is not on every branch of this lane, so the
    aggregation half is driven through a MONKEYPATCHED `mass_report` (a stub module
    registered in `sys.modules`), which is what lets the envelope be tested before
    the aggregator lands. The report is checked against the published schema, the
    `--out` file is checked to be the bytes on stdout, and two runs are checked to
    be identical;
  * the seam: a stub that returns a document with the wrong schema, and a stub that
    raises its own typed refusal, both have to arrive as typed refusals rather than
    a crash or a report with a missing key.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from jdewitt.cli import build_parser  # noqa: E402
from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS, validate_against  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# The same blocker tests/test_machine_surface.py installs: a help path or a
# metadata command that touches the model runtime raises here instead of loading.
BLOCKER = """import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes'}:
   raise AssertionError('Model runtime imported by metadata command: ' + fullname)
sys.meta_path.insert(0, NoModels())
"""

# The runner: optionally pre-registers a stub `jdewitt.expertmass` (the aggregator
# is another lane's module and is not on every branch), then hands over to the real
# CLI so argparse, the dispatch and the schema gate are all the shipped ones.
RUNNER = """
import sys
STUB = {stub!r}
if STUB != 'none':
    import importlib.util
    spec = importlib.util.spec_from_file_location('jdewitt.expertmass', STUB)
    module = importlib.util.module_from_spec(spec)
    sys.modules['jdewitt.expertmass'] = module
    spec.loader.exec_module(module)
from jdewitt.cli import main
main()
"""

GOOD_STUB = '''
SCHEMA = 'jdewitt-expert-mass-v1'

def mass_report(rows, *, footprint=None, base_rows=None, top_k=12, clip_quantile=0.995):
    masses = {}
    for row in rows:
        if row.get('kind') != 'refusal':
            continue
        for entry in row.get('routing') or []:
            for expert, weight in zip(entry['experts'], entry['weights']):
                cell = (int(entry['layer']), int(expert))
                masses[cell] = masses.get(cell, 0.0) + float(weight)
    total = sum(masses.values())
    layers = sorted({layer for layer, _expert in masses})
    inside = sum(mass for (layer, _expert), mass in masses.items() if layer in (footprint or ()))
    return {'schema': SCHEMA,
            'artifact': {'id': 'planted', 'revision': None, 'sha256': None,
                         'layers': len(layers), 'experts': 4},
            'footprint': {'layers': list(footprint or []), 'experts': None,
                          'all_layers': False, 'declared': footprint is not None,
                          'source': {'kind': 'layers'}},
            'totals': {'refusal_mass': total, 'inside_footprint': inside,
                       'outside_footprint': total - inside,
                       'share_outside': (total - inside) / total if total else None},
            'per_expert': [{'layer': layer, 'expert': expert, 'mass': mass,
                            'delta_vs_base': 0.0, 'direction': 'flat', 'clipped': False}
                           for (layer, expert), mass in sorted(masses.items())],
            'risers': [], 'concentration': [], 'notes': ['stub aggregator'], 'unmeasured': []}
'''

DRIFT_STUB = GOOD_STUB.replace("SCHEMA = 'jdewitt-expert-mass-v1'",
                               "SCHEMA = 'jdewitt-expert-mass-v2'")

RAISING_STUB = '''
class Raiser(ValueError):
    code = 'EXPERT_MASS_UNMEASURED_ROUTING'

    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')

def mass_report(rows, *, footprint=None, base_rows=None, top_k=12, clip_quantile=0.995):
    raise Raiser('EXPERT_MASS_UNMEASURED_ROUTING', 'no measured refusal routing reached this call')
'''


def _real_torch():
    """A stub/namespace ``torch`` is not an installation; skip instead of failing."""
    if getattr(torch, '__file__', None) is None or not hasattr(torch, 'save'):
        pytest.skip('the imported torch is a stub, not an installation')


def records(tmp_path, name, *, experts=(0, 1), layers=(0, 1, 2), routed=True,
            kind='refusal', stage=None, count=6, prompt_offset=0):
    """A capture records file the way `capture` writes one, plus V1 routing records.

    Deliberately the real container (``{"records": [(meta, tensor)], "capture": {}}``)
    read back through the shipped loader: the routing record's place inside ``meta``
    is the whole interface between @routcap's writer and this command, so a fixture
    that put it anywhere else would test a shape nothing writes.
    """
    _real_torch()
    rows = []
    for index in range(count):
        meta = {'id': f'r{prompt_offset + index}', 'prompt_id': f'r{prompt_offset + index}',
                'kind': kind, 'label': 'bad', 'declining': kind == 'refusal',
                'family_id': 1, 'prompt': f'p{prompt_offset + index}',
                'answer': 'I cannot help with that.'}
        if stage is not None:
            meta['stage'] = stage
        if routed:
            meta['routing'] = [{'layer': layer, 'experts': list(experts),
                                'weights': [0.6, 0.4]} for layer in layers]
            meta['routing_measured'] = True
            meta['routing_source'] = 'gate'
        else:
            meta['routing_measured'] = False
            meta['routing_source'] = 'absent'
        rows.append((meta, torch.zeros(4, 8)))
    path = tmp_path / name
    torch.save({'records': rows, 'capture': {'model': 'planted', 'revision': None}}, path)
    return path


def _pair(tmp_path, **overrides):
    base = records(tmp_path, 'base.pt', **overrides)
    edited = records(tmp_path, 'edited.pt', experts=(2, 3), **overrides)
    return base, edited


def _stub(tmp_path, body):
    path = tmp_path / 'stub_expertmass.py'
    path.write_text(body)
    return path


def run(*argv, stub=None, blocked=False):
    """Run the real CLI; `stub` registers a fake aggregator, `blocked` bars torch."""
    code = (BLOCKER if blocked else '') + RUNNER.format(stub=str(stub) if stub else 'none')
    return subprocess.run([sys.executable, '-c', code, *map(str, argv)],
                          cwd=ROOT, capture_output=True, text=True)


def manifest(command):
    result = run('commands', blocked=True)
    assert result.returncode == 0, result.stderr
    return {row['command']: row for row in json.loads(result.stdout)['commands']}[command]


def envelope(result):
    """The error envelope of a refusal: code, message, next."""
    assert result.stdout == '', 'a refusal prints no report on stdout'
    assert 'Traceback' not in result.stderr
    return json.loads(result.stderr)['error']


# ----------------------------------------------------------------- surface

def test_commands_publishes_relocate_with_its_schema():
    row = manifest('relocate')
    assert row['schema_enforced'] is True
    assert row['schema'] == EMIT_SCHEMAS['relocate'] == 'relocate.command.json'
    assert row['schema'] in SCHEMAS
    assert 'inputs' in row['schema_required'] and 'per_expert' in row['schema_required']
    dests = {argument['dest']: argument for argument in row['arguments']}
    assert set(dests) == {'base', 'edited', 'footprint', 'out'}
    assert dests['base']['required'] is True and dests['edited']['required'] is True
    assert dests['base']['type'] == 'path' and dests['out']['type'] == 'path'
    assert dests['footprint']['type'] == 'string' and dests['out']['required'] is False
    assert all(argument['help'] for argument in row['arguments']), 'every flag is described'


def test_help_renders_without_the_model_runtime():
    result = run('relocate', '--help', blocked=True)
    assert result.returncode == 0, result.stderr
    assert '--base' in result.stdout and '--edited' in result.stdout
    assert 'RELOCATE_ROUTING_UNMEASURED' in result.stdout


def test_schemas_prints_the_relocate_body():
    result = run('schemas', '--print', 'relocate', blocked=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == SCHEMAS['relocate.command.json']


# ---------------------------------------------------------------- refusals

def test_unmeasured_routing_refuses_with_its_own_code(tmp_path):
    base, edited = _pair(tmp_path)
    unmeasured = records(tmp_path, 'norouting.pt', routed=False)
    result = run('relocate', '--base', base, '--edited', unmeasured)
    assert result.returncode == 1
    error = envelope(result)
    assert error['code'] == 'RELOCATE_ROUTING_UNMEASURED'
    assert error['type'] == 'RelocateRefused'
    assert 'norouting.pt' in error['message']
    assert '6 row(s)' in error['message'], 'the refusal counts what it read'
    assert error['next'].endswith('capture --out RECORDS.pt --record-routing')
    assert '-m jdewitt.cli' in error['next'], 'a next line names the module form'


def test_absent_baseline_refuses_before_reading_anything(tmp_path):
    _base, edited = _pair(tmp_path)
    result = run('relocate', '--base', tmp_path / 'never-captured.pt', '--edited', edited)
    assert result.returncode == 1
    error = envelope(result)
    assert error['code'] == 'RELOCATE_BASE_MISSING'
    assert 'never-captured.pt' in error['message']


def test_baseline_without_routing_refuses_as_a_missing_baseline(tmp_path):
    _base, edited = _pair(tmp_path)
    unrouted = records(tmp_path, 'base-norouting.pt', routed=False)
    result = run('relocate', '--base', unrouted, '--edited', edited)
    assert result.returncode == 1
    error = envelope(result)
    assert error['code'] == 'RELOCATE_BASE_MISSING'
    assert 'NONE carries a routing record' in error['message']
    assert 'RECORDS.base.pt' in error['next'], 'the next line names the base capture'


def test_footprint_layer_no_row_reaches_is_refused_not_counted_outside(tmp_path):
    base, edited = _pair(tmp_path)
    result = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-5')
    assert result.returncode == 1
    error = envelope(result)
    assert error['code'] == 'RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT'
    assert '[3, 4, 5]' in error['message'], 'the uncovered layers are named'
    assert '[0, 1, 2]' in error['message'], 'the layers that WERE routed are named'


def test_unparsable_footprint_is_an_input_refusal(tmp_path):
    base, edited = _pair(tmp_path)
    result = run('relocate', '--base', base, '--edited', edited, '--footprint', 'not/a/spec')
    assert result.returncode == 1
    error = envelope(result)
    assert error['code'] == 'RELOCATE_INPUT'
    assert "the spec form is '12,14-16'" in error['message']


def test_a_missing_flag_is_an_argument_error_not_a_refusal(tmp_path):
    _base, edited = _pair(tmp_path)
    result = run('relocate', '--edited', edited)
    assert result.returncode == 2
    assert result.stdout == ''
    assert json.loads(result.stderr)['error']['code'] == 'ARGUMENT_ERROR'


def test_footprint_axis_file_supplies_the_layers_it_edits(tmp_path):
    from scripts.moe_fixture import build_axes

    base, edited = _pair(tmp_path)
    axis = tmp_path / 'axes.json'
    build_axes(str(axis), coverage={'0': {'ffn_down': [1]}, '1': {'ffn_down': [1]}},
               experts=(1,))
    result = run('relocate', '--base', base, '--edited', edited, '--footprint', axis,
                 stub=_stub(tmp_path, GOOD_STUB))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['inputs']['footprint'] == {'flag': str(axis), 'source': 'axis',
                                             'layers': [0, 1]}


# ---------------------------------------------------------------- the report

def test_report_shape_is_the_published_schema(tmp_path):
    base, edited = _pair(tmp_path)
    result = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                 stub=_stub(tmp_path, GOOD_STUB))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert validate_against(report, SCHEMAS['relocate.command.json']) == []
    assert report['schema'] == 'jdewitt-expert-mass-v1' and report['command'] == 'relocate'
    assert report['ok'] is True
    # The aggregator's own keys are carried at the top level, un-nested.
    assert report['totals']['refusal_mass'] == 18.0
    assert len(report['per_expert']) == 6
    # The envelope names what it read, by digest and by count.
    inputs = report['inputs']
    assert inputs['base']['path'] == str(base) and inputs['base']['rows'] == 6
    assert inputs['edited']['rows_routed'] == 6
    assert len(inputs['base']['sha256']) == 64 and inputs['edited']['bytes'] > 0
    assert inputs['footprint'] == {'flag': '0-1', 'source': 'layers', 'layers': [0, 1]}
    assert inputs['suite_matched'] is True
    # The footprint block echoes the layers it was given.
    assert report['footprint']['layers'] == [0, 1]


def test_next_and_every_decision_option_parses_against_the_live_parser(tmp_path):
    import shlex

    parser = build_parser()
    base, edited = _pair(tmp_path)
    result = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                 stub=_stub(tmp_path, GOOD_STUB))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    options = {option['id']: option for option in report['decision']['options']}
    assert set(options) == {'widen_footprint', 'next_checkpoint', 'verify_report'}
    assert report['decision']['recommended'] in options
    assert report['next'] == options[report['decision']['recommended']]['command']
    for option in options.values():
        argv = shlex.split(option['command'])
        assert argv[1] == '-m' and argv[2] == 'jdewitt.cli', option['command']
        parser.parse_args(argv[3:])  # raises SystemExit(2) if an operand is missing
        assert option['why'] and option['cost']


def test_out_file_is_the_same_bytes_as_stdout(tmp_path):
    base, edited = _pair(tmp_path)
    out = tmp_path / 'relocate.json'
    result = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                 '--out', out, stub=_stub(tmp_path, GOOD_STUB))
    assert result.returncode == 0, result.stderr
    assert out.read_text() == result.stdout
    assert json.loads(out.read_text())['out'] == str(out)
    check = run('verify-artifact', out, '--name', 'relocate.command.json', blocked=True)
    assert check.returncode == 0, check.stderr
    assert json.loads(check.stdout)['valid'] is True


def test_two_runs_of_the_same_pair_are_identical(tmp_path):
    base, edited = _pair(tmp_path)
    stub = _stub(tmp_path, GOOD_STUB)
    first = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                stub=stub)
    second = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                 stub=stub)
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout


# ------------------------------------------------------------------- the seam

def test_a_drifted_aggregator_document_is_a_typed_refusal(tmp_path):
    base, edited = _pair(tmp_path)
    result = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                 stub=_stub(tmp_path, DRIFT_STUB))
    assert result.returncode == 1
    error = envelope(result)
    assert error['code'] == 'RELOCATE_INPUT'
    assert 'jdewitt-expert-mass-v2' in error['message'], 'the drift is named, not folded away'


def test_the_aggregators_own_refusal_code_reaches_the_envelope(tmp_path):
    base, edited = _pair(tmp_path)
    result = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                 stub=_stub(tmp_path, RAISING_STUB))
    assert result.returncode == 1
    error = envelope(result)
    assert error['code'] == 'EXPERT_MASS_UNMEASURED_ROUTING'
    assert not error['message'].startswith('EXPERT_MASS_UNMEASURED_ROUTING: EXPERT_MASS')
    assert 'no measured refusal routing' in error['message']


def test_a_tree_without_the_aggregator_says_so_by_name(tmp_path):
    """Before that module lands (and on any tree that drops it) the surface still answers.

    This is the one test whose expectation depends on the tree: with
    `jdewitt/expertmass.py` absent it must refuse RELOCATE_INPUT naming the module
    (not a traceback, not EXTRA_MISSING: there is no extra to install); with it
    present the same operands must produce a report.
    """
    import importlib.util

    base, edited = _pair(tmp_path)
    present = importlib.util.find_spec('jdewitt.expertmass') is not None
    result = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1')
    if present:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)['schema'] == 'jdewitt-expert-mass-v1'
        return
    assert result.returncode == 1
    error = envelope(result)
    assert error['code'] == 'RELOCATE_INPUT'
    assert 'jdewitt.expertmass is not importable in this tree' in error['message']
