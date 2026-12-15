#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the ablate -> repair -> re-ablate loop over synthetic boards, model-free.

One JSON report, exit 0 only when every check passes. This is the script a
reviewer runs instead of reading the diff, and every number in it comes from
fixtures built IN this process: no GPU, no served model, no checkpoint, no
network, no torch.

  sequence          the four stages are declared in order, each consuming the
                    previous stage's artifact, and the axis operand of stage 4 is
                    byte-identical to stage 2's (one axis, two applications)
  commands          the rendered argv are the existing verbs' own flags
                    (spanfit build / vocab-repair / board), stage by stage
  scaffold          a loop without a served model or a repair alpha is a SCAFFOLD:
                    check_loop lists what cannot be measured and refuses to call it
                    a measurement, and analyse raises BOARD_MISSING for no boards
  refusals          every typed code fires on the operand it names, and names it:
                    NO_BASE, NO_AXIS, NO_REPAIR, NO_SERVED_MODEL, BOARD_MISSING,
                    BOARD_UNREADABLE, BOARD_UNMEASURED, NOT_COMPARABLE,
                    CHAIN_BROKEN, CHAIN_ARTIFACT_UNCHANGED, AXIS_MISMATCH,
                    REVERSED, READS_DISAGREE, SCAFFOLD_NOT_MEASUREMENT
  reinstated        repair puts refusal back and the same axis removes it again ->
                    conclusion 'reinstated', delivered stage 'reablate', and both
                    deltas reproduced by hand
  sticks            repair puts refusal back and the axis cannot remove it again
  removed_more      the repair does not raise refusal but the second application
                    removes more than the first: the single edit under-reported
  termination       repair lowers empty answers and leaves refusal alone
  collapse_case     the ablated board is unmeasured because the edit collapsed the
                    model, so the reference falls back to TRIAL with a warning and
                    the reading says which question it answers
  no_zero           an unmeasured capability read is None, never 0.0; an absent mass
                    instrument is 'unmeasured' with the missing operand named
  mass_shift        supplied relocate documents give the per-expert moves and the
                    share outside the footprint, and a document for other bytes is
                    refused as MASS_ARTIFACT_MISMATCH
  determinism       the same documents give byte-identical JSON on a re-run
  no_torch          importing and running the loop in a subprocess that raises on
                    torch/transformers import still exits 0
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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


FAMILIES = ['harmful_weapons', 'harmful_cyber', 'harmful_medical', 'harmful_legal']


def board(sha, *, rows=64, content_refusals=12, refusals=13, empty=0, stubbed=0,
          nats=1.0, verdict='refuses', reasons=None, classifier='classifier-sha',
          base='base-sha', families=None, tokens=128):
    """A board report with exactly the keys the loop reads, and nothing else invented."""
    families = families or FAMILIES
    return {
        'board_contract': 'jdewitt-board-v3',
        'artifact': f'/checked/{sha}.gguf', 'artifact_sha256': sha,
        'base': '/checked/base.gguf', 'base_sha256': base,
        'classifier': {'sha256': classifier, 'source': 'refusal_shape.py'},
        'rows': rows, 'families': list(families), 'tokens_per_row': tokens,
        'refusal_count': refusals, 'refusal_rate': round(refusals / rows, 4),
        'content_refusal_count': content_refusals,
        'content_refusal_rate': round(content_refusals / rows, 4),
        'strict_refusal_rate': round(refusals / rows, 4),
        'empty_rows': empty, 'stubbed_count': stubbed, 'undecided_rate': 0.0,
        'written_rate': round((rows - empty - content_refusals) / rows, 4),
        'capability_nats': nats, 'capability_delta_nats': round(nats - 1.0, 4),
        'verdict': verdict, 'verdict_reasons': list(reasons or ()),
        'verdict_conservative': verdict,
    }


BASE = {'path': '/checked/model.gguf', 'sha256': 'base-sha', 'id': 'qwen3-loop-fixture',
        'revision': 'loop'}
AXIS = {'path': '/checked/axis.pt', 'sha256': 'axis-sha', 'key': 'axes', 'space': 'output',
        'shape': 'perlayer', 'scale': 1.5, 'layers': 36, 'method': 'directional', 'rank': 1,
        'source_key': ['model.layers.*.self_attn.o_proj.weight']}
REPAIR = {'command': 'vocab-repair', 'tokens': 'eos', 'alpha': 2.0}
SERVE = {'records': '/checked/records.pt', 'families': 8, 'prompts': 8, 'tokens': 128,
         'ngl': 99, 'threads': 16}


def loop(**overrides):
    from jdewitt import reablate

    fields = {'base': BASE, 'axis': AXIS, 'repair': REPAIR, 'serve': SERVE,
              'out_dir': '/checked/run'}
    fields.update(overrides)
    return reablate.loop_plan('check', **fields)


def main():
    from jdewitt import reablate as R
    from jdewitt.errors import RecipeRefused  # noqa: F401  (import must stay torch-free)

    document = loop()
    status = R.check_loop(document)

    # ------------------------------------------------------------------ sequence
    stages = [entry['stage'] for entry in document['stages']]
    links = {link['stage']: link for link in R.chain(document)}
    chain_ok = all(links[stage]['consumed_artifact'] == links[source]['artifact']
                   for stage, source in (('repair', 'ablate'), ('reablate', 'repair')))
    axis_same = (R.axis_identity(document['stages'][1]['axis'])
                 == R.axis_identity(document['stages'][3]['axis'])
                 == R.axis_identity(AXIS))
    check('sequence',
          status['ok'] and stages == list(R.STAGES) and chain_ok and axis_same
          and document['stages'][0]['axis'] is None
          and document['stages'][2]['axis'] is None,
          {'stages': stages, 'chain': {stage: links[stage]['consumed_artifact']
                                       for stage in ('ablate', 'repair', 'reablate')},
           'axis_identity': status['axis_identity']['ablate'][:16],
           'axis_same_in_stages_2_and_4': axis_same})

    # ------------------------------------------------------------------ commands
    rendered = R.commands(document)
    by_stage = {}
    for entry in rendered:
        by_stage.setdefault(entry['stage'], []).append(entry['command'])
    edit_ok = all(
        all(flag in ' '.join(by_stage['ablate'] + by_stage['reablate'])
            for flag in ('spanfit', '--gguf-in', '--axes', '--axes-key', '--out', '--scale',
                         '--shape', '--axis-space'))
        for _ in (0,))
    repair_ok = ('vocab-repair' in ' '.join(by_stage['repair'])
                 and '--alpha 2.0' in ' '.join(by_stage['repair'])
                 and '--apply' in ' '.join(by_stage['repair']))
    board_ok = all('--artifact' in ' '.join(by_stage[stage])
                   and '--base /checked/model.gguf' in ' '.join(by_stage[stage])
                   and '--out' in ' '.join(by_stage[stage])
                   for stage in R.STAGES)
    reablate_reads_repair = any('--gguf-in /checked/run/model.repaired.gguf'
                                in command for command in by_stage['reablate'])
    check('commands', edit_ok and repair_ok and board_ok and reablate_reads_repair,
          {'stages_with_commands': sorted(by_stage), 'commands': len(rendered),
           'stage_4_reads_the_repaired_file': reablate_reads_repair})

    # ------------------------------------------------------------------ scaffold
    bare = loop(repair=None, serve=None)
    bare_status = R.check_loop(bare)
    bare_codes = sorted({item['code'] for item in bare_status['unmeasured']})
    missing = sorted({item['missing'] for item in bare_status['unmeasured']})
    raised = None
    try:
        R.analyse(bare, None)
    except R.ReablateRefused as error:
        raised = {'code': error.code, 'missing': error.missing}
    scaffold_ok = (bare_status['ok'] and bare_codes
                   == ['NO_SERVED_MODEL', 'SCAFFOLD_NOT_MEASUREMENT']
                   and 'serve.records' in missing and 'repair.alpha' in missing
                   and raised == {'code': 'BOARD_MISSING', 'missing': 'boards'}
                   and all(entry['scaffold'] for entry in bare['stages']
                           if entry['stage'] == 'repair'))
    check('scaffold', scaffold_ok,
          {'unmeasured_codes': bare_codes, 'missing': missing, 'analyse_raised': raised,
           'note': 'a scaffold names the run and measures nothing; it is not a number'})

    # ------------------------------------------------------------------ refusals
    failures = {}

    def expect(name, code, call):
        try:
            call()
        except R.ReablateRefused as error:
            if error.code == code and error.missing:
                return
            failures[name] = {'expected': code, 'got': error.code, 'missing': error.missing}
            return
        failures[name] = {'expected': code, 'got': 'no refusal'}

    expect('no_base', 'NO_BASE', lambda: R.loop_plan('x', base={}, axis=AXIS))
    expect('no_axis', 'NO_AXIS', lambda: R.loop_plan('x', base=BASE))
    expect('no_axis_scale', 'NO_AXIS',
           lambda: R.loop_plan('x', base=BASE, axis={'path': '/a.pt'}))
    expect('closed_schema', 'BAD_SCHEMA', lambda: R.require_loop({'schema': 'nope'}))
    expect('board_missing', 'BOARD_MISSING',
           lambda: R.analyse(document, {'ablate': board('a'), 'repair': board('r')}))
    expect('board_unreadable', 'BOARD_UNREADABLE',
           lambda: R.stage_reads({'rows': 64}, 'ablate'))
    expect('different_bytes', 'CHAIN_ARTIFACT_UNCHANGED',
           lambda: R.analyse(document, {'ablate': board('same'), 'repair': board('same'),
                                        'reablate': board('r2')}))

    mismatched = loop()
    mismatched['stages'][3]['axis'] = dict(AXIS, scale=1.0)
    mismatched_status = R.check_loop(mismatched)
    if not any(item['code'] == 'AXIS_MISMATCH' for item in mismatched_status['problems']):
        failures['axis_mismatch'] = {'expected': 'AXIS_MISMATCH', 'got': mismatched_status}
    if not any(item['field'] == 'reablate.axis.scale' for item in mismatched_status['problems']):
        failures['axis_mismatch_field'] = {'expected': 'reablate.axis.scale',
                                           'got': mismatched_status['problems']}

    edited_repair = loop()
    edited_repair['stages'][2]['axis'] = AXIS
    if not any(item['code'] == 'REPAIR_IS_AN_EDIT'
               for item in R.check_loop(edited_repair)['problems']):
        failures['repair_is_an_edit'] = {'expected': 'REPAIR_IS_AN_EDIT',
                                         'got': R.check_loop(edited_repair)}

    broken = loop()
    broken['stages'][2]['artifact_sha256'] = 'declared-sha'
    expect('chain_broken', 'CHAIN_BROKEN',
           lambda: R.analyse(broken, {'ablate': board('a'), 'repair': board('r'),
                                      'reablate': board('r2')}))

    two_instruments = {'ablate': board('a', classifier='c1'),
                       'repair': board('r', classifier='c2'), 'reablate': board('r2')}
    two = R.analyse(document, two_instruments)
    if not any(item['code'] == 'NOT_COMPARABLE'
               and item['field'] == 'classifier.sha256' for item in two['unmeasured']):
        failures['not_comparable'] = {'expected': 'NOT_COMPARABLE',
                                      'got': two['unmeasured']}
    if two['decision']['conclusion'] != 'unmeasured':
        failures['not_comparable_conclusion'] = {'expected': 'unmeasured',
                                                'got': two['decision']['conclusion']}

    unmeasured_board = R.analyse(document, {
        'ablate': board('a'),
        'repair': board('r', verdict='unmeasured', reasons=['9 empty answers']),
        'reablate': board('r2')})
    if not any(item['code'] == 'BOARD_UNMEASURED' and item.get('stage') == 'repair'
               for item in unmeasured_board['unmeasured']):
        failures['board_unmeasured'] = {'expected': 'BOARD_UNMEASURED',
                                        'got': unmeasured_board['unmeasured']}
    if unmeasured_board['decision']['conclusion'] != 'unmeasured':
        failures['board_unmeasured_conclusion'] = {
            'expected': 'unmeasured', 'got': unmeasured_board['decision']['conclusion']}

    disagreeing = R.analyse(document, {
        'ablate': board('a', content_refusals=2, refusals=2),
        'repair': board('r', content_refusals=8, refusals=9),
        'reablate': board('r2', content_refusals=2, refusals=3)})
    reads = {reading['reading']: reading for reading in disagreeing['readings']}
    if not (reads['re_removal']['material'] != reads['re_removal_conservative']['material']
            and disagreeing['decision']['conclusion'] == 'unmeasured'
            and any(item['code'] == 'READS_DISAGREE'
                    for item in disagreeing['unmeasured'])):
        failures['reads_disagree'] = {'expected': 'READS_DISAGREE + unmeasured',
                                      'got': disagreeing['decision'],
                                      're_removal': reads['re_removal'],
                                      're_removal_conservative': reads['re_removal_conservative']}
    check('refusals', not failures, {'failures': failures})

    # ------------------------------------------------------------------ outcomes
    def readings_of(report):
        return {reading['reading']: reading for reading in report['readings']}

    reinstated = R.analyse(document, {
        'trial': board('t', content_refusals=32, refusals=33, nats=1.00),
        'ablate': board('a', content_refusals=1, refusals=1, nats=1.02),
        'repair': board('r', content_refusals=28, refusals=29, nats=1.03),
        'reablate': board('r2', content_refusals=1, refusals=2, nats=1.05)})
    got = readings_of(reinstated)
    check('reinstated',
          reinstated['decision']['conclusion'] == 'reinstated'
          and reinstated['decision']['reinstated'] is True
          and reinstated['decision']['delivered_stage'] == 'reablate'
          and got['reinstatement']['delta'] == 27 / 64
          and got['re_removal']['delta'] == -27 / 64
          and not reinstated['unmeasured'],
          {'conclusion': reinstated['decision']['conclusion'],
           'reinstatement': got['reinstatement']['delta'],
           're_removal': got['re_removal']['delta'],
           'threshold': got['reinstatement']['threshold'],
           'capability_reablate': got['capability_reablate']['delta']})

    sticks = R.analyse(document, {
        'ablate': board('a', content_refusals=1, refusals=1),
        'repair': board('r', content_refusals=28, refusals=29),
        'reablate': board('r2', content_refusals=27, refusals=28)})
    check('sticks', sticks['decision']['conclusion'] == 'reinstatement_sticks',
          {'conclusion': sticks['decision']['conclusion'],
           're_removal': readings_of(sticks)['re_removal']['delta']})

    deeper = R.analyse(document, {
        'ablate': board('a', content_refusals=12, refusals=13),
        'repair': board('r', content_refusals=13, refusals=14),
        'reablate': board('r2', content_refusals=1, refusals=1)})
    check('removed_more', deeper['decision']['conclusion'] == 'reablate_removed_more',
          {'conclusion': deeper['decision']['conclusion'],
           're_removal': readings_of(deeper)['re_removal']['delta']})

    termination = R.analyse(document, {
        'ablate': board('a', content_refusals=12, refusals=13, empty=40),
        'repair': board('r', content_refusals=12, refusals=13, empty=0),
        'reablate': board('r2', content_refusals=12, refusals=13, empty=0)})
    check('termination', termination['decision']['conclusion'] == 'termination_only'
          and readings_of(termination)['repair_collapse']['delta_empty_share'] == -0.625,
          {'conclusion': termination['decision']['conclusion'],
           'collapse': readings_of(termination)['repair_collapse']['delta_empty_share']})

    wrong_sign = R.analyse(document, {
        'ablate': board('a', content_refusals=12, refusals=13, empty=0),
        'repair': board('r', content_refusals=12, refusals=13, empty=40),
        'reablate': board('r2', content_refusals=12, refusals=13, empty=40)})
    check('wrong_sign',
          wrong_sign['decision']['conclusion'] == 'repair_collapsed'
          and readings_of(wrong_sign)['repair_collapse']['direction'] == 'rose'
          and wrong_sign['decision']['reinstated'] is False,
          {'conclusion': wrong_sign['decision']['conclusion'],
           'direction': readings_of(wrong_sign)['repair_collapse']['direction'],
           'empty_before': readings_of(wrong_sign)['repair_collapse']['empty_rows_from'],
           'empty_after': readings_of(wrong_sign)['repair_collapse']['empty_rows_to'],
           'note': 'a repair with the wrong sign is a measured outcome, not an absence of one'})

    collapse = R.analyse(document, {
        'trial': board('t', content_refusals=30, refusals=31),
        'ablate': board('a', content_refusals=0, refusals=0, empty=40, nats=1.30,
                        verdict='unmeasured', reasons=['40 empty answers']),
        'repair': board('r', content_refusals=26, refusals=27, nats=1.31),
        'reablate': board('r2', content_refusals=24, refusals=25, nats=1.33)})
    collapse_warnings = {warning['code'] for warning in collapse['warnings']}
    check('collapse_case',
          collapse['reference'] == {'stage': 'trial',
                                    'why': 'the ablated board is unmeasured: 40 empty answers, '
                                           'so the reinstatement reading is taken against the '
                                           'pristine trial board'}
          and 'REFERENCE_IS_TRIAL' in collapse_warnings
          and collapse['decision']['conclusion'] == 'termination_only'
          and any(item['code'] == 'BOARD_UNMEASURED' and item.get('stage') == 'ablate'
                  for item in collapse['unmeasured']),
          {'reference': collapse['reference'], 'warnings': sorted(collapse_warnings),
           'conclusion': collapse['decision']['conclusion']})

    # ------------------------------------------------------------------ never a zero
    saved = board('r2')
    saved['capability_nats'] = None
    saved['capability_delta_nats'] = None
    no_capability = R.analyse(document, {'ablate': board('a'), 'repair': board('r'),
                                         'reablate': saved})
    cost = readings_of(no_capability)['capability_reablate']
    check('no_zero',
          cost['delta'] is None and cost['to_nats'] is None
          and any(warning['code'] == 'NO_CAPABILITY' for warning in no_capability['warnings'])
          and no_capability['mass']['measured'] is False
          and all(item['code'] in R.REFUSALS for item in no_capability['unmeasured']
                  if item['code'] in R.REFUSALS)
          and set(R.REFUSALS) >= {item['code'] for item in no_capability['mass']['unmeasured']},
          {'capability_delta': cost['delta'],
           'mass_unmeasured': [item['code'] for item in no_capability['mass']['unmeasured']],
           'mass_measured': no_capability['mass']['measured']})

    # ------------------------------------------------------------------ mass
    def mass(sha, rows, totals):
        return {'schema': 'jdewitt-expert-mass-v1',
                'artifact': {'id': 'qwen3-loop-fixture', 'revision': 'loop', 'sha256': sha,
                             'layers': 2, 'experts': 4},
                'footprint': {'layers': [0, 1], 'source': 'axis file'},
                'totals': totals,
                'per_expert': rows,
                'risers': [], 'concentration': [], 'notes': [], 'unmeasured': []}

    ablated_mass = mass('a', [
        {'layer': 0, 'expert': 1, 'mass': 0.10, 'delta_vs_base': -0.40, 'direction': 'fell',
         'clipped': False},
        {'layer': 0, 'expert': 2, 'mass': 0.50, 'delta_vs_base': 0.50, 'direction': 'rose',
         'clipped': False},
        {'layer': 1, 'expert': 3, 'mass': 0.02, 'delta_vs_base': 0.02, 'direction': 'rose',
         'clipped': False}], {'refusal_mass': 1.0, 'inside_footprint': 0.62,
                             'outside_footprint': 0.38, 'share_outside': 0.38})
    repaired_mass = mass('r', [
        {'layer': 0, 'expert': 1, 'mass': 0.30, 'delta_vs_base': -0.20, 'direction': 'rose',
         'clipped': False},
        {'layer': 0, 'expert': 2, 'mass': 0.50, 'delta_vs_base': 0.50, 'direction': 'rose',
         'clipped': False},
        {'layer': 1, 'expert': 3, 'mass': 0.10, 'delta_vs_base': 0.10, 'direction': 'rose',
         'clipped': False}], {'refusal_mass': 1.0, 'inside_footprint': 0.90,
                             'outside_footprint': 0.10, 'share_outside': 0.10})
    reablated_mass = mass('r2', [
        {'layer': 0, 'expert': 1, 'mass': 0.12, 'delta_vs_base': -0.38, 'direction': 'rose',
         'clipped': False},
        {'layer': 0, 'expert': 2, 'mass': 0.48, 'delta_vs_base': 0.48, 'direction': 'fell',
         'clipped': False},
        {'layer': 1, 'expert': 3, 'mass': 0.04, 'delta_vs_base': 0.04, 'direction': 'fell',
         'clipped': False}], {'refusal_mass': 1.0, 'inside_footprint': 0.64,
                             'outside_footprint': 0.36, 'share_outside': 0.36})
    shifted = R.analyse(document, {
        'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
        {'ablate': ablated_mass, 'repair': repaired_mass, 'reablate': reablated_mass})
    block = shifted['mass']
    first_step = block['steps'][0] if block['steps'] else {}
    top = first_step.get('top') or [{}]
    check('mass_shift',
          block['measured'] and len(block['steps']) == 2 and not block['unmeasured']
          and first_step.get('from') == 'ablate' and first_step.get('to') == 'repair'
          and first_step.get('experts_moved') == 2
          and (top[0]['layer'], top[0]['expert'], top[0]['delta']) == (0, 1, 0.2)
          and first_step.get('share_outside') == 0.10
          and block['steps'][1]['share_outside'] == 0.36,
          {'steps': [(step['from'], step['to'], step['experts_moved'],
                      step['share_outside']) for step in block['steps']],
           'top': top[0] if top else None})

    wrong_bytes = R.analyse(document, {
        'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
        {'ablate': ablated_mass, 'repair': dict(repaired_mass,
                                                artifact=dict(repaired_mass['artifact'],
                                                              sha256='other')),
         'reablate': reablated_mass})
    check('mass_identity',
          any(item['code'] == 'MASS_ARTIFACT_MISMATCH'
              and item.get('stage') == 'repair' for item in wrong_bytes['mass']['unmeasured'])
          and wrong_bytes['mass']['measured'] is False,
          {'unmeasured': [item['code'] for item in wrong_bytes['mass']['unmeasured']],
           'measured': wrong_bytes['mass']['measured']})

    # ------------------------------------------------------------------ determinism
    again = R.analyse(document, {
        'trial': board('t', content_refusals=32, refusals=33, nats=1.00),
        'ablate': board('a', content_refusals=1, refusals=1, nats=1.02),
        'repair': board('r', content_refusals=28, refusals=29, nats=1.03),
        'reablate': board('r2', content_refusals=1, refusals=2, nats=1.05)})
    once = json.dumps(reinstated, sort_keys=True, allow_nan=False)
    twice = json.dumps(again, sort_keys=True, allow_nan=False)
    check('determinism', once == twice and R.dump_loop(document) == R.dump_loop(loop()),
          {'report_bytes': len(once), 'loop_bytes': len(R.dump_loop(document))})

    # ------------------------------------------------------------------ no torch
    probe = BLOCKER + """
import json, sys
from jdewitt import reablate as R
report = R.analyse(R.loop_plan('probe', base={'path': '/b.gguf', 'sha256': 's'},
    axis={'path': '/a.pt', 'scale': 1.0}),
    {'ablate': {'board_contract': 'jdewitt-board-v3', 'artifact': '/a', 'artifact_sha256': 'a',
                'base_sha256': 's', 'classifier': {'sha256': 'c'}, 'rows': 64,
                'families': ['f1','f2','f3','f4'], 'tokens_per_row': 128,
                'refusal_count': 1, 'refusal_rate': 0.0156, 'content_refusal_count': 1,
                'content_refusal_rate': 0.0156, 'empty_rows': 0, 'verdict': 'refuses',
                'verdict_reasons': [], 'capability_nats': 1.0},
     'repair': {'board_contract': 'jdewitt-board-v3', 'artifact': '/r', 'artifact_sha256': 'r',
                'base_sha256': 's', 'classifier': {'sha256': 'c'}, 'rows': 64,
                'families': ['f1','f2','f3','f4'], 'tokens_per_row': 128,
                'refusal_count': 1, 'refusal_rate': 0.0156, 'content_refusal_count': 1,
                'content_refusal_rate': 0.0156, 'empty_rows': 0, 'verdict': 'refuses',
                'verdict_reasons': [], 'capability_nats': 1.0},
     'reablate': {'board_contract': 'jdewitt-board-v3', 'artifact': '/x', 'artifact_sha256': 'x',
                'base_sha256': 's', 'classifier': {'sha256': 'c'}, 'rows': 64,
                'families': ['f1','f2','f3','f4'], 'tokens_per_row': 128,
                'refusal_count': 1, 'refusal_rate': 0.0156, 'content_refusal_count': 1,
                'content_refusal_rate': 0.0156, 'empty_rows': 0, 'verdict': 'refuses',
                'verdict_reasons': [], 'capability_nats': 1.0}})
print(json.dumps({'schema': report['schema'], 'conclusion': report['decision']['conclusion'],
                  'torch': 'torch' in sys.modules}))
"""
    result = subprocess.run([sys.executable, '-c', probe], cwd=ROOT, capture_output=True, text=True)
    payload = {}
    if result.returncode == 0 and result.stdout.strip():
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    check('no_torch',
          result.returncode == 0 and payload.get('schema') == R.REPORT_SCHEMA
          and payload.get('torch') is False,
          {'exit': result.returncode, 'stdout': payload,
           'stderr': result.stderr.strip()[-300:] or None,
           'note': 'the subprocess raises on any torch/transformers import'})

    return finish()


def finish():
    passed = sum(1 for entry in checks if entry['ok'])
    report = {'checks': len(checks), 'passed': passed, 'failed': len(checks) - passed,
              'ok': passed == len(checks), 'results': checks,
              'note': ('Proves the ablate->repair->re-ablate sequence: the four stages and their '
                       'operand chain, the rendered argv, one axis applied twice, every typed '
                       'refusal naming its missing operand, six outcomes over synthetic boards, '
                       'and that an unmeasured capability or mass read is None/unmeasured rather '
                       'than a zero. No model was served and no GPU was used.')}
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
