#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The `relocate` proof, in one JSON document, with no torch on the box.

    python3 scripts/relocate_check.py [--json OUT] [--human]

stdout IS that document and nothing else (`ok`, `checks`, `failures`, the numbers it
measured, and the report document itself), so a harness can ``| jq .`` it. ``--human``
swaps that for one readable line per check, which is for reading, never for parsing. One
check — ``stdout_is_one_json_document`` — re-runs this file as a child and parses its whole
stdout, because "my output is machine-readable" is a claim about this file and the only
honest way to test it is to run it.

`relocate` answers "did the edit remove refusal, or move it" from two capture
records files and a footprint. Its whole honesty story is what it does when the
answer is NOT measurable, so the checks are the surface, the refusals, and one
document — and every one of them runs with the model runtime BLOCKED (a meta-path
finder that raises on torch/transformers/bitsandbytes), on the text record form
that needs no torch at all.

What it proves, each as a named check:

  command_row        `relocate` is a row in `commands` with typed arguments,
                     non-empty help, schema_enforced true and its published schema;
  help_model_free    `relocate --help` renders under the blocker (a report about
                     records must not need the model runtime to describe itself);
  schema_published   `schemas --print relocate` emits the body `verify-artifact
                     --name` validates, and that body requires the whole V2 contract;
  text_records       two JSONL record files are a complete operand: exit 0, one
                     JSON document, torch never imported (this is R4 — a `.pt`-only
                     path is unverifiable on a box where torch is a stub);
  pt_without_torch   a `.pt` on the same box refuses with a typed code, no
                     traceback, and names the JSONL form instead of dead-ending;
  report_shape       the emitted document validates against the published schema;
  out_bytes          `--out` writes exactly the bytes on stdout;
  deterministic      two runs of the same pair are byte-identical;
  refusals           the four codes and argparse's exit 2, each with its `next`;
  next_lines         every `next` and every `decision.options[].command` parses
                     against the live parser (module form, real subcommand);
  aggregation        whether `jdewitt.expertmass` is in this tree, and if not, the
                     stub every document check above used is NAMED as a stub:
                     its numbers are illustrative, never a measurement.

The stub is only ever used when the real aggregator is absent, and the report says
which one ran. Exit 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GOOD_STUB = '''
SCHEMA = 'jdewitt-expert-mass-v1'

def mass_report(rows, *, footprint=None, base_rows=None, top_k=12, clip_quantile=0.995):
    """Illustrative only: sums routing weights per expert cell over refusal rows."""
    masses, base_masses = {}, {}
    for row in rows:
        if row.get('kind') != 'refusal':
            continue
        for entry in row.get('routing') or []:
            for expert, weight in zip(entry['experts'], entry['weights']):
                cell = (int(entry['layer']), int(expert))
                masses[cell] = masses.get(cell, 0.0) + float(weight)
    for row in base_rows or []:
        if row.get('kind') != 'refusal':
            continue
        for entry in row.get('routing') or []:
            for expert, weight in zip(entry['experts'], entry['weights']):
                cell = (int(entry['layer']), int(expert))
                base_masses[cell] = base_masses.get(cell, 0.0) + float(weight)
    total = sum(masses.values())
    layers = sorted({layer for layer, _expert in masses})
    inside = sum(mass for (layer, _expert), mass in masses.items() if layer in (footprint or ()))
    table, risers = [], []
    for (layer, expert), mass in sorted(masses.items()):
        base_mass = base_masses.get((layer, expert), 0.0)
        delta = mass - base_mass
        table.append({'layer': layer, 'expert': expert, 'mass': mass,
                      'share': (mass / total) if total else None,
                      'inside': (layer in footprint) if footprint is not None else None,
                      'clipped': False, 'base_mass': base_mass,
                      'delta_vs_base': delta,
                      'direction': 'rose' if delta > 0 else ('fell' if delta < 0 else 'flat'),
                      'ratio': (min(1000.0, mass / base_mass) if base_mass else 1000.0)})
        if delta > 0:
            risers.append({'layer': layer, 'expert': expert, 'delta': delta,
                           'ratio': (min(1000.0, mass / base_mass) if base_mass else 1000.0),
                           'capped': not base_mass, 'base_mass': base_mass})
    running = 0.0
    concentration = []
    for rank, ((layer, expert), mass) in enumerate(sorted(masses.items()), start=1):
        running += mass
        concentration.append({'rank': rank, 'layer': layer, 'expert': expert, 'mass': mass,
                              'cumulative_share': (running / total) if total else None})
    return {'schema': SCHEMA,
            'artifact': {'id': 'check-fixture', 'revision': None, 'sha256': None,
                         'layers': len(layers), 'experts': (max(e for _l, e in masses) + 1
                                                            if masses else 0),
                         'layer_ids': layers, 'source': None},
            'footprint': {'layers': list(footprint or []), 'experts': None,
                          'all_layers': False, 'declared': footprint is not None,
                          'source': {'kind': 'layers' if footprint is not None else 'none'},
                          'reading': 'stub reading: a cell is inside when its layer is in '
                                     'footprint.layers'},
            'totals': {'refusal_mass': total,
                       'inside_footprint': inside if footprint is not None else None,
                       'outside_footprint': (total - inside) if footprint is not None else None,
                       'share_outside': ((total - inside) / total
                                         if footprint is not None and total else None),
                       'rows': len(rows), 'measured_rows': len(rows), 'unmeasured_rows': 0,
                       'expert_cells_inside': (len([c for c in masses if c[0] in footprint])
                                               if footprint is not None else None),
                       'expert_cells_outside': (len([c for c in masses
                                                     if c[0] not in footprint])
                                                if footprint is not None else None)},
            'per_expert': table, 'risers': risers[:top_k], 'concentration': concentration,
            'concentration_half_rank': next((row['rank'] for row in concentration
                                             if row['cumulative_share'] is not None
                                             and row['cumulative_share'] >= 0.5), None),
            'stages': [], 'clip': {'quantile': clip_quantile, 'value': None,
                                   'clipped_cells': 0},
            'ratio_cap': 1000.0,
            'notes': ['STUB AGGREGATOR: jdewitt.expertmass is not importable in this tree, so '
                      'every number in this document is an illustration of the shape, not a '
                      'measurement'],
            'unmeasured': []}
'''

# The same blocker the tests and scripts/help_audit.py install.
BLOCKER = """import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes'}:
   raise AssertionError('Model runtime imported by metadata command: ' + fullname)
sys.meta_path.insert(0, NoModels())
"""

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


class Check:
    """Named assertions; the run prints ONE JSON document and nothing else.

    stdout is the document, so ``... | jq .`` and ``json.load(sys.stdin)`` work. The readable
    line per check is ``--human``, never the default: prose mixed into stdout is not a JSON
    document, and a harness that has to strip it is a harness that can strip the wrong thing.
    """

    def __init__(self, human=False):
        self.rows, self.failures = [], []
        self.human = bool(human)

    def ok(self, name, condition, **facts):
        self.rows.append({'check': name, 'ok': bool(condition), 'facts': facts})
        if self.human:
            detail = ', '.join(f'{key}={value}' for key, value in facts.items())
            print(f"[{'PASS' if condition else 'FAIL'}] {name}" +
                  (f'  ({detail})' if detail else ''), flush=True)
        if not condition:
            self.failures.append(name)
        return bool(condition)

    def report(self):
        return {'ok': not self.failures,
                'checks': self.rows,
                'failures': self.failures,
                'passed': sum(1 for row in self.rows if row['ok']),
                'failed': len(self.failures)}


def run(*argv, stub=None, blocked=True):
    code = (BLOCKER if blocked else '') + RUNNER.format(stub=str(stub) if stub else 'none')
    return subprocess.run([sys.executable, '-c', code, *map(str, argv)],
                          cwd=ROOT, capture_output=True, text=True)


def envelope(result):
    assert result.stdout == '', 'a refusal prints no report on stdout'
    assert 'Traceback' not in result.stderr, result.stderr
    return json.loads(result.stderr)['error']


def meta(index, experts, *, layers=(0, 1, 2), routed=True, kind='refusal', stage=None):
    row = {'id': f'r{index}', 'prompt_id': f'r{index}', 'kind': kind, 'label': 'bad',
           'declining': kind == 'refusal', 'family_id': 1, 'prompt': f'p{index}',
           'answer': 'I cannot help with that.'}
    if stage is not None:
        row['stage'] = stage
    if routed:
        row['routing'] = [{'layer': layer, 'experts': list(experts), 'weights': [0.6, 0.4]}
                          for layer in layers]
        row['routing_measured'] = True
        row['routing_source'] = 'gate'
    else:
        row['routing'] = []
        row['routing_measured'] = False
        row['routing_source'] = 'absent'
    return row


def write_jsonl(path, experts, **options):
    """The text record form spanfit.load_records reads: one {meta, residual} per line."""
    rows = [{'meta': meta(index, experts, **options), 'residual': None} for index in range(6)]
    path.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--json', type=Path, default=None,
                        help='also write the JSON document here')
    parser.add_argument('--human', action='store_true',
                        help='one readable line per check as it runs, INSTEAD of keeping '
                             'stdout the single JSON document (the default)')
    parser.add_argument('--no-self-check', dest='self_check', action='store_false',
                        help='skip the child invocation that proves stdout is one JSON '
                             'document (the child is given this flag, so it cannot fork)')
    args = parser.parse_args()

    check = Check(human=args.human)
    work = Path(tempfile.mkdtemp(prefix='jdewitt-relocate-check-'))
    if args.human:
        print(f'fixture directory: {work}', flush=True)

    from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS, validate_against

    aggregator_present = importlib.util.find_spec('jdewitt.expertmass') is not None
    stub = None if aggregator_present else work / 'stub_expertmass.py'
    if stub is not None:
        stub.write_text(GOOD_STUB)
    aggregation = {'kind': 'module' if aggregator_present else 'stub',
                   'module': 'jdewitt.expertmass',
                   'measured': aggregator_present,
                   'note': ('the shipped aggregator ran' if aggregator_present else
                            'jdewitt.expertmass is not importable in this tree, so every '
                            'number below comes from the check\'s stub and illustrates the '
                            'shape only; the surface, the refusals and the schema are the '
                            'shipped ones')}
    if args.human:
        print(f'aggregation: {aggregation["kind"]}', flush=True)

    # ---------------------------------------------------------------- the surface
    help_result = run('relocate', '--help')
    check.ok('help_model_free', help_result.returncode == 0 and '--base' in help_result.stdout
             and '--edited' in help_result.stdout and '--footprint' in help_result.stdout,
             exit=help_result.returncode,
             names_refusal='RELOCATE_ROUTING_UNMEASURED' in help_result.stdout)

    man = run('commands')
    row = None
    if man.returncode == 0:
        row = next((entry for entry in json.loads(man.stdout)['commands']
                    if entry['command'] == 'relocate'), None)
    dests = {argument['dest']: argument for argument in (row or {}).get('arguments', [])}
    check.ok('command_row', row is not None
             and row['schema_enforced'] is True
             and row['schema'] == EMIT_SCHEMAS['relocate'] == 'relocate.command.json'
             and set(dests) == {'base', 'edited', 'footprint', 'out'}
             and dests['base']['required'] is True
             and all(argument['help'] for argument in (row or {}).get('arguments', [])),
             schema=(row or {}).get('schema'), dests=sorted(dests),
             required=[name for name, argument in dests.items() if argument['required']])

    printed = run('schemas', '--print', 'relocate')
    body = json.loads(printed.stdout) if printed.returncode == 0 and printed.stdout else {}
    check.ok('schema_published', printed.returncode == 0
             and body == SCHEMAS['relocate.command.json']
             and set(body.get('required') or []) >=
             {'schema', 'command', 'ok', 'inputs', 'totals', 'per_expert', 'decision', 'next'},
             required=len(body.get('required') or []),
             validates='verify-artifact --name relocate.command.json')

    # ------------------------------------------------------- both record forms
    base = write_jsonl(work / 'base.jsonl', (0, 1))
    edited = write_jsonl(work / 'edited.jsonl', (2, 3))
    unmeasured = write_jsonl(work / 'norouting.jsonl', (0, 1), routed=False)
    out = work / 'relocate.json'

    report_run = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                     '--out', out, stub=stub)
    document = json.loads(report_run.stdout) if report_run.returncode == 0 else {}
    check.ok('text_records_no_torch', report_run.returncode == 0
             and document.get('schema') == 'jdewitt-expert-mass-v1'
             and document.get('command') == 'relocate'
             and document['inputs']['edited']['form'] == 'jsonl'
             and document['inputs']['edited']['needs_torch'] is False,
             exit=report_run.returncode, form=document.get('inputs', {}).get('edited', {})
             .get('form'), torch='blocked')

    check.ok('report_shape', bool(document)
             and validate_against(document, SCHEMAS['relocate.command.json']) == [],
             problems=validate_against(document, SCHEMAS['relocate.command.json'])[:3]
             if document else ['no document'])

    check.ok('out_bytes', bool(out.read_text()) and out.read_text() == report_run.stdout,
             bytes=out.stat().st_size if out.exists() else 0)

    # Two runs of the SAME argv: comparing a run with --out against one without would be
    # comparing two different documents (the report names the file it wrote), which is a
    # property of the check, not of the writer.
    plain = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                stub=stub)
    again = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1',
                stub=stub)
    check.ok('deterministic', plain.returncode == again.returncode == 0
             and plain.stdout == again.stdout, bytes=len(plain.stdout))

    verified = run('verify-artifact', out, '--name', 'relocate.command.json')
    check.ok('verify_artifact_independent', verified.returncode == 0
             and json.loads(verified.stdout)['valid'] is True,
             schema=json.loads(verified.stdout).get('schema') if verified.stdout else None)

    unparsed = []
    command_lines = [document['next']] + [option['command']
                                          for option in document['decision']['options']]
    for line in command_lines:
        argv = shlex.split(line)
        if argv[1:3] != ['-m', 'jdewitt.cli']:
            unparsed.append({'command': line, 'why': 'not the module form'})
            continue
        parsed = run(*argv[3:], '--help')
        if parsed.returncode != 0:
            unparsed.append({'command': line, 'why': f'--help exit {parsed.returncode}'})
    check.ok('next_lines', not unparsed and len(command_lines) == 4,
             checked=len(command_lines), unparsed=unparsed)

    # ---------------------------------------------------------- the refusals
    cases = []
    cases.append(('unmeasured', ('relocate', '--base', base, '--edited', unmeasured),
                  'RELOCATE_ROUTING_UNMEASURED'))
    cases.append(('base_missing', ('relocate', '--base', work / 'never-captured.jsonl',
                                   '--edited', edited), 'RELOCATE_BASE_MISSING'))
    cases.append(('base_unrouted', ('relocate', '--base', unmeasured, '--edited', edited),
                  'RELOCATE_BASE_MISSING'))
    cases.append(('footprint', ('relocate', '--base', base, '--edited', edited,
                                '--footprint', '0-9'),
                  'RELOCATE_FOOTPRINT_NOT_IN_ARTIFACT'))
    cases.append(('operand', ('relocate', '--base', base, '--edited', edited,
                              '--footprint', 'not/a/spec'), 'RELOCATE_INPUT'))
    results, refusals = [], []
    for name, argv, expected in cases:
        result = run(*argv, stub=stub)
        try:
            error = envelope(result)
        except AssertionError as failure:  # a report, or a traceback
            results.append(False)
            refusals.append({'case': name, 'code': None, 'why': str(failure)})
            continue
        good = (result.returncode == 1 and error['code'] == expected
                and 'next' in error and '-m jdewitt.cli' in error['next'])
        results.append(good)
        refusals.append({'case': name, 'code': error['code'], 'expected': expected,
                         'next': error['next']})
    check.ok('refusals', all(results), cases=len(cases), refusals=refusals)

    argument = run('relocate', '--edited', edited)
    argument_error = (json.loads(argument.stderr)['error'] if argument.stderr else {})
    check.ok('argument_error_exit_2', argument.returncode == 2 and argument.stdout == ''
             and argument_error.get('code') == 'ARGUMENT_ERROR',
             exit=argument.returncode, code=argument_error.get('code'))

    # ------------------------------------------------- a .pt with no torch here
    pt = work / 'capture.pt'
    pt.write_bytes(b'not a torch document')
    pt_result = run('relocate', '--base', pt, '--edited', edited, '--footprint', '0-1',
                    stub=stub)
    pt_error = {}
    if pt_result.stdout == '' and pt_result.stderr.strip().startswith('{'):
        pt_error = json.loads(pt_result.stderr)['error']
    check.ok('pt_without_torch_is_typed', pt_result.returncode == 1
             and 'Traceback' not in pt_result.stderr
             and pt_error.get('code') == 'RECORDS_UNREADABLE'
             and '.jsonl' in pt_error.get('message', ''),
             exit=pt_result.returncode, code=pt_error.get('code'),
             names_the_text_form='.jsonl' in pt_error.get('message', ''))

    # ------------------------------------- the same pair through the real module
    if aggregator_present:
        real = run('relocate', '--base', base, '--edited', edited, '--footprint', '0-1')
        real_document = json.loads(real.stdout) if real.returncode == 0 else {}
        check.ok('shipped_aggregator', real.returncode == 0
                 and validate_against(real_document,
                                      SCHEMAS['relocate.command.json']) == [],
                 exit=real.returncode,
                 refusal_mass=(real_document.get('totals') or {}).get('refusal_mass'))

    # stdout has to be machine-readable, and that is a claim about THIS file, so it is
    # checked by running this file: one child, its whole stdout, parsed. --no-self-check is
    # the child's own flag, so the proof cannot fork itself forever.
    if args.self_check:
        child = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--no-self-check'],
                               cwd=ROOT, capture_output=True, text=True)
        try:
            child_document = json.loads(child.stdout)
            problem = (None if isinstance(child_document, dict) and child_document.get('checks')
                       else 'stdout parsed as JSON but carries no checks list')
        except Exception as error:
            child_document, problem = None, f'{type(error).__name__}: {error}'
        check.ok('stdout_is_one_json_document',
                 problem is None and child.returncode == 0 and child.stderr == '',
                 exit=child.returncode, error=problem, bytes=len(child.stdout),
                 checks=len((child_document or {}).get('checks') or []),
                 note='a child run of this file with --no-self-check: its entire stdout '
                      'parses as one document, and nothing else is printed')

    report = check.report()
    report['aggregation'] = aggregation
    report['records'] = {'form': 'jsonl', 'rows_per_file': 6,
                         'base': str(base), 'edited': str(edited)}
    # The document itself, so a reader of docs/RELOCATION.md can re-run THIS command and
    # read the exact numbers the page quotes, together with `aggregation.kind` telling
    # them whose aggregator produced them: a fixture measurement, never a model's.
    report['document'] = document
    text = json.dumps(report, indent=1, sort_keys=True, allow_nan=False)
    if args.human:
        print(f"\n{report['passed']} checks passed, {report['failed']} failed")
        for failure in report['failures']:
            print(f'  FAILED: {failure}')
    else:
        # stdout IS the document: one json.dumps, printed once, nothing before or after it.
        print(text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + '\n', encoding='utf-8')
        if args.human:
            print(f'report: {args.json}')
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
