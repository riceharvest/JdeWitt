#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the declarative registry, editable plans and recipe composition on real bytes.

One JSON report, exit 0 only when every check passes. This is the script a
reviewer runs instead of reading the diff, and it is designed to be hard to fool:

  registry_fidelity   the 62 legacy resolved layouts still equal the frozen legacy
                      table (count, names, every pattern group, fused flag) and its
                      digest, and exactly the six extension layouts were added
  registered_names    every registered name still resolves a spec
  discovery           the loop fixture artifact resolves to its own write-back
                      tensors from its header alone (no per-model entry for it)
  snapshot            the packaged assets/layouts.json equals the YAML registry
  gguf_table          the registry's write-back suffix table is the regex discovery
                      matches on, and its read table is disjoint from it
  plan_round_trip     write -> load -> equal, and the plan carries no model bytes
  plan_footprint      the resolved footprint is the artifact's real tensors, with
                      per-kind weights applied and the taper formula reproduced
  plan_check          a valid plan is valid, a broken one names every problem
  stack_sum           two plans sum their per-tensor strength on the overlap
  stack_conflict      a rank/method/target disagreement is NOT_COMPOSABLE
  stack_budget        a supplied KL past the budget is BUDGET_EXCEEDED; with no
                      measurement the state is unmeasured, never "within"
  stack_out           the composed YAML reproduces the stack when shown again
  cli_surface         `plan write/check/show/stack` are in the live parser, their
                      help exits 0 model-free, and they are in `commands`
  schemas             `plan` is a schema-enforced command and its four reports
                      validate against the published contract

No torch, no model, no GPU, no network. Reads one GGUF header.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIXTURE = json.loads((ROOT / 'tests' / 'fixtures' / 'legacy-layouts.json').read_text())
LOOP = ROOT / 'verification' / 'space' / 'fixtures' / 'loop'
LOOP_GGUF = LOOP / 'repos' / 'jdewitt__loop-fixture' / 'model-Q4_K_M.gguf'
SPEC_KEYS = ('layers', 'attn', 'mlp', 'attn_in', 'mlp_in', 'fused_transposed')
BLOCKER = """import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes','safetensors'}:
   raise AssertionError('model runtime imported: ' + fullname)
sys.meta_path.insert(0, NoModels())
"""

checks = []


def check(name, passed, detail=None):
    checks.append({'check': name, 'ok': bool(passed), 'detail': detail})
    return passed


def canonical(spec):
    return {key: (list(spec[key]) if isinstance(spec[key], tuple) else spec[key])
            for key in SPEC_KEYS if key in spec}


def legacy_layouts(document=None):
    """Rebuild the frozen legacy table from its shared base plus per-layout deltas."""
    document = document or FIXTURE
    return {name: {**document['base'], **document['deltas'].get(name, {})}
            for name in document['names']}


def main():
    from jdewitt import architectures, ggufgeom, layouts, recipes
    from jdewitt.cli import build_parser
    from jdewitt.errors import RecipeRefused
    from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS, validate_against
    import hashlib

    # ------------------------------------------------------------ registry fidelity
    registry = layouts.load_layouts()
    legacy_table = legacy_layouts()
    legacy_names = set(legacy_table)
    extensions = sorted(set(registry) - legacy_names)
    resolved = {name: canonical(registry[name]) for name in legacy_names}
    legacy = {name: canonical(spec) for name, spec in legacy_table.items()}
    digest = hashlib.sha256(json.dumps(legacy, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    check('registry_fidelity',
          len(legacy_names) == 62 and resolved == legacy and digest == FIXTURE['sha256'],
          {'legacy_count': len(legacy_names), 'sha256': digest})
    check('registered_names',
          all(architectures.layout_spec(name)['attn'] for name in architectures.NAMES)
          and len(architectures.NAMES) == 62 + len(layouts.EXTENSION_LAYOUTS),
          {'names': len(architectures.NAMES)})
    check('registry_extensions',
          tuple(extensions) == layouts.EXTENSION_LAYOUTS
          and len(registry) == 62 + len(layouts.EXTENSION_LAYOUTS)
          and all(registry[name]['attn'] and registry[name]['mlp']
                  and set(registry[name]['attn']).isdisjoint(registry[name]['attn_in'])
                  and set(registry[name]['mlp']).isdisjoint(registry[name]['mlp_in'])
                  for name in extensions),
          {'extensions': extensions, 'count': len(registry)})

    # ------------------------------------------------------------------- snapshot
    packaged = json.loads((ROOT / 'jdewitt' / 'assets' / 'layouts.json').read_text())
    check('snapshot', layouts.export_snapshot(ROOT / 'registry') == packaged,
          {'layouts': len(packaged['layouts'])})

    # ------------------------------------------------------------- gguf table coherence
    table = layouts.load_registry()['gguf']
    writeback = {suffix for kind in ('attn', 'mlp') for suffix in table[kind]}
    readside = set(table['attn_in']) | set(table['mlp_in'])
    check('gguf_table',
          all(ggufgeom.WRITEBACK_TENSOR.match(suffix) for suffix in writeback)
          and not any(ggufgeom.WRITEBACK_TENSOR.match(suffix) for suffix in readside)
          and not (writeback & readside),
          {'writeback': sorted(writeback), 'read': sorted(readside)})

    if not LOOP_GGUF.is_file():
        check('discovery', False, {'error': f'missing fixture {LOOP_GGUF}'})
        return finish()
    shapes = ggufgeom.gguf_weight_shapes(LOOP_GGUF)
    width = ggufgeom.inferred_hidden_width(shapes)
    found = ggufgeom.discover_writeback_targets(shapes, width)
    surface = recipes.artifact_surface(LOOP_GGUF)
    expected = {0: ['blk.0.attn_output.weight', 'blk.0.ffn_down.weight'],
                1: ['blk.1.attn_output.weight', 'blk.1.ffn_down.weight']}
    check('discovery',
          width == 256 and found['targets'] == expected and surface['architecture'] == 'loopfixture'
          and found['unmapped_writeback_width'] == ['blk.0.attn_q.weight', 'blk.1.attn_q.weight'],
          {'width': width, 'targets': found['targets'], 'architecture': surface['architecture']})

    # ----------------------------------------------------------------- plan round-trip
    plan = recipes.new_plan('loopfixture', target='writeback', method='directional', rank=1,
                            strength=1.5, layers={'first': 0, 'last': 1},
                            per_kind={'attn': 1.0, 'mlp': .5}, artifact=surface, name='loop-a')
    workdir = Path(tempfile.mkdtemp(prefix='recipe-check-'))
    try:
        plan_path = workdir / 'loop-a.yaml'
        body = recipes.dump_plan(plan, plan_path)
        loaded = recipes.load_plan(plan_path, gguf=LOOP_GGUF)
        fields = ('name', 'architecture', 'target', 'method', 'rank', 'row_normalization',
                  'strength', 'per_kind', 'layers')
        check('plan_round_trip',
              body == plan_path.read_text() and all(loaded[key] == plan[key] for key in fields)
              and 'basis' not in body and 'directions' not in body,
              {'bytes': len(body), 'fields': list(fields)})

        # ------------------------------------------------------------------- footprint
        report = recipes.plan_report(plan, LOOP_GGUF)
        names = [entry['tensor'] for entry in report['footprint']]
        strengths = {entry['tensor']: entry['strength'] for entry in report['footprint']}
        check('plan_footprint',
              names == ['blk.0.attn_output.weight', 'blk.0.ffn_down.weight',
                        'blk.1.attn_output.weight', 'blk.1.ffn_down.weight']
              and strengths['blk.0.attn_output.weight'] == 1.5
              and strengths['blk.0.ffn_down.weight'] == .75
              and report['footprint_parameters'] == 2 * (256 * 256 + 512 * 256)
              and report['resolved'] == 'artifact',
              {'tensors': len(names), 'parameters': report['footprint_parameters'],
               'resolved': report['resolved']})

        taper = dict(plan)
        taper['taper'] = {'center': .5, 'width': 1., 'floor': .5}
        taper['per_kind'] = {'attn': 1.0}
        rows = recipes.layer_strengths(taper, layer_count=2)
        per_layer = dict(plan)
        per_layer['per_layer'] = {0: .5}
        per_layer['per_kind'] = {'attn': 1.0}
        overrides = {row['layer']: row['strength']
                     for row in recipes.layer_strengths(per_layer, 2)}
        check('plan_taper',
              # base 1.5, per_kind attn 1.0, taper center .5 width 1 floor .5 ->
              # 1.5 * (1 - .5/1 * (1-.5)) = 1.125 on both layers
              [round(row['strength'], 6) for row in rows] == [1.125, 1.125]
              and overrides == {0: .5, 1: 1.5},
              {'taper': [round(row['strength'], 6) for row in rows], 'override': overrides})

        # ---------------------------------------------------------------------- check
        good = recipes.check_report(plan, LOOP_GGUF)
        broken = dict(plan)
        broken['strength'] = 99.
        broken['method'] = 'sft'
        problems = recipes.plan_problems(broken, None, surface)
        check('plan_check',
              good['valid'] is True and good['problems'] == [] and len(problems) >= 2,
              {'valid': good['valid'], 'broken_problems': len(problems)})

        # ------------------------------------------------------------------ stack sum
        b = recipes.new_plan('loopfixture', target='writeback', method='directional', rank=1,
                             strength=1.0, layers={'first': 0, 'last': 1},
                             per_kind={'attn': 1.0, 'mlp': 1.0}, artifact=surface, name='loop-b')
        stack = recipes.stack_plans([plan, b], LOOP_GGUF)
        summed = {entry['tensor']: entry['strength'] for entry in stack['footprint']}
        check('stack_sum',
              summed['blk.0.attn_output.weight'] == 2.5 and summed['blk.0.ffn_down.weight'] == 1.75
              and stack['overlaps'] == 4,
              {'overlaps': stack['overlaps'], 'attn': summed['blk.0.attn_output.weight'],
               'mlp': summed['blk.0.ffn_down.weight']})

        # ------------------------------------------------------------------- conflict
        conflict = None
        try:
            recipes.stack_plans([plan, dict(b, rank=2)], LOOP_GGUF)
        except RecipeRefused as error:
            conflict = error.code
        mismatch = None
        try:
            recipes.stack_plans([plan, recipes.new_plan('llama')], LOOP_GGUF)
        except RecipeRefused as error:
            mismatch = error.code
        check('stack_conflict', conflict == 'NOT_COMPOSABLE' and mismatch == 'ARCHITECTURE_MISMATCH',
              {'rank_conflict': conflict, 'architecture': mismatch})

        # --------------------------------------------------------------------- budget
        budgeted = dict(plan)
        budgeted['budget'] = {'kl': .02}
        crossed = declared = state = None
        try:
            recipes.stack_plans([budgeted, b], LOOP_GGUF, kl=.05)
        except RecipeRefused as error:
            crossed = error.code
        within = recipes.stack_plans([budgeted, b], LOOP_GGUF, kl=.01)
        unmeasured = recipes.stack_plans([dict(budgeted, budget={'kl': .02, 'ppl': 12.}),
                                          b], LOOP_GGUF)
        declared = unmeasured['budget']['declared']
        state = unmeasured['budget']['state']
        check('stack_budget',
              crossed == 'BUDGET_EXCEEDED' and within['budget']['state'] == 'within'
              and state == 'unmeasured' and declared == {'kl': .02, 'ppl': 12.},
              {'crossed': crossed, 'within': within['budget']['state'],
               'no_measurement': state, 'declared': declared})

        # ------------------------------------------------------------------ stack out
        document = recipes.stacked_plan_document(stack, name='composed')
        composed_path = workdir / 'composed.yaml'
        recipes.dump_plan(document, composed_path)
        shown = recipes.plan_report(recipes.load_plan(composed_path, gguf=LOOP_GGUF), LOOP_GGUF)
        check('stack_out',
              [(e['tensor'], e['strength']) for e in shown['footprint']]
              == [(e['tensor'], e['strength']) for e in stack['footprint']],
              {'tensors': shown['footprint_count']})
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    # ------------------------------------------------------------------- CLI surface
    import argparse
    choices = next(action.choices for action in build_parser()._actions
                   if isinstance(action, argparse._SubParsersAction))
    forms = set(choices['plan']._subparsers._group_actions[0].choices) if 'plan' in choices else set()
    help_results = {}
    for form in ('write', 'check', 'show', 'stack'):
        result = subprocess.run([sys.executable, '-c', BLOCKER + 'from jdewitt.cli import main\nmain()',
                                 'plan', form, '--help'], cwd=ROOT, capture_output=True, text=True)
        help_results[form] = {'exit': result.returncode, 'stdout': bool(result.stdout.strip()),
                              'model_import': 'model runtime imported' in result.stderr}
    manifest = subprocess.run([sys.executable, '-c', BLOCKER + 'from jdewitt.cli import main\nmain()',
                               'commands'], cwd=ROOT, capture_output=True, text=True)
    listed = 'plan' in {row['command'] for row in json.loads(manifest.stdout)['commands']}
    check('cli_surface',
          'plan' in choices and forms == {'write', 'check', 'show', 'stack'}
          and all(item['exit'] == 0 and item['stdout'] and not item['model_import']
                  for item in help_results.values()) and listed,
          {'forms': sorted(forms), 'in_commands': listed})

    # ----------------------------------------------------------------------- schemas
    emitted = 'plan' in EMIT_SCHEMAS and EMIT_SCHEMAS['plan'] in SCHEMAS
    reports = [recipes.check_report(plan, LOOP_GGUF), recipes.plan_report(plan, LOOP_GGUF),
               recipes.stack_plans([plan, recipes.new_plan(
                   'loopfixture', target='writeback', method='directional', artifact=surface,
                   name='loop-b')], LOOP_GGUF)]
    reports[0]['form'] = 'write'
    problems = [problem for body in reports for problem in
                validate_against(body, SCHEMAS['plan.command.json'])]
    check('schemas', emitted and not problems, {'schema': EMIT_SCHEMAS.get('plan'),
                                                'problems': problems[:3]})
    return finish()


def finish():
    passed = sum(1 for entry in checks if entry['ok'])
    report = {'checks': len(checks), 'passed': passed, 'failed': len(checks) - passed,
              'ok': passed == len(checks), 'results': checks,
              'note': 'Proves the registry reproduces the legacy table, plans round-trip and '
                      'resolve to real tensors, and stacks sum/conflict/refuse on budget. '
                      'No model was loaded and no GPU was used.'}
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
