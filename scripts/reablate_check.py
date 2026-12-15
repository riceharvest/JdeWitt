#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the ablate -> repair -> re-ablate loop over synthetic boards, model-free.

One JSON document on stdout with the contract's own keys -- ``ok``, ``checks`` (a
map from check name to pass/fail) and ``failures`` (the failing rows, each with its
detail) -- plus ``results``/``passed``/``failed``/``note``. Exit 0 only when every
check passes. Every number here comes from a fixture built in this process: no GPU,
no served model, no checkpoint, no network, no torch.

  sequence          the four stages are declared in order, each consuming the
                    previous stage's artifact, and the axis operand of stage 4 is
                    byte-identical to stage 2's (one axis, two applications)
  commands          every `jdewitt ...` argv parses under the live parser, and every
                    flag of the two `python -m jdewitt.spanfit build` argv exists in
                    that subparser's own add_argument block (read from the source,
                    because the parser is built inside spanfit._main and invoking it
                    would run the merge)
  scaffold          a loop without a served model or a repair alpha is a SCAFFOLD:
                    check_loop lists what cannot be measured, analyse raises
                    REABLATE_BOARD_MISSING for no boards, verify says ok:false
  codes             every code in REFUSALS is reached by THIS script (raise or
                    report), every emitted code is declared, no code is shared with
                    WARNINGS, all are REABLATE_* and published as MISSING rows
  refusals          each raise-path code fires on the operand it names and names it
  table_total       the decision table is driven over every material combination:
                    if any reading moved, the conclusion is never `no_effect`
  reinstated        repair puts refusal back and the same axis removes it again
  sticks            repair puts refusal back and the axis cannot remove it again
  removed_more      the second application removes where the first could not
  worse_direction   refusal falls at BOTH steps (40 -> 12 -> 2): not `no_effect`
  raise_again       refusal rises at both steps (4 -> 38 -> 50): `reinstatement_sticks`
  repair_removed    the repair itself lowers refusal and the axis adds nothing
  termination       repair lowers empty answers and leaves refusal alone
  wrong_sign        repair RAISES empty answers: `repair_collapsed`, not a repair
  collapse_case     the ablated board is unmeasured -> trial reference, warned
  no_zero           an unmeasured capability is None, never 0.0
  mass_shift        supplied relocate documents give the per-expert moves
  mass_unmeasured   an expert whose mass is null gets NO delta (a typed entry), and
                    a block with no resolved step reports measured:false
  mass_absent       an expert present at one end only gets NO delta either
  mass_schema       jdewitt-expert-mass-v2 is refused, not read as v1
  mass_identity     a document for other bytes is refused as MASS_ARTIFACT_MISMATCH
  schema_published  the report's schema id is in schemas.SCHEMAS and a real report
                    validates against it (verify-artifact can check one)
  determinism       identical JSON on a re-run, and a stable loop document
  no_torch          a subprocess whose find_spec hook raises on torch/transformers
                    still imports the module and runs the analysis; the hook is
                    proved live in the same subprocess by blocking a module that
                    exists
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BLOCKER = """import importlib.abc, json, sys
class NoModels(importlib.abc.MetaPathFinder):
    blocked = set()
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in NoModels.blocked:
            raise AssertionError('model runtime imported: ' + name)
        return None
NoModels.blocked = {'fractions'}     # a module that certainly exists: proves the hook fires
sys.meta_path.insert(0, NoModels())
try:
    import fractions as _canary
except AssertionError:
    canary = True
else:
    canary = False
NoModels.blocked = {'torch', 'transformers', 'safetensors', 'bitsandbytes'}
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


def mass(sha, rows, share=0.30):
    """A `jdewitt-expert-mass-v1` document; an expert's mass may be None (unmeasured)."""
    return {'schema': 'jdewitt-expert-mass-v1',
            'artifact': {'id': 'qwen3-loop-fixture', 'revision': 'loop', 'sha256': sha,
                         'layers': 2, 'experts': 4},
            'footprint': {'layers': [0, 1], 'source': 'axis file'},
            'totals': {'refusal_mass': 1.0, 'inside_footprint': round(1.0 - share, 6),
                       'outside_footprint': share, 'share_outside': share},
            'per_expert': rows, 'risers': [], 'concentration': [], 'notes': [],
            'unmeasured': []}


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


def readings_of(report):
    return {reading['reading']: reading for reading in report['readings']}


def main():
    from jdewitt import reablate as R
    from jdewitt import schemas

    document = loop()
    status = R.check_loop(document)
    reablate_codes = set(R.REFUSALS)
    reached = set()
    reached_warnings = set()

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
    from jdewitt.cli import build_parser

    parser = build_parser()
    rendered = {}
    for entry in R.commands(document):
        rendered.setdefault(entry['stage'], []).append(entry['argv'])
    parsed, parse_failures = [], []
    for stage, argvs in rendered.items():
        for argv in argvs:
            if argv[:1] == ['python']:
                continue
            try:
                parser.parse_args(argv[1:])
            except SystemExit as error:  # argparse raises SystemExit(2) on a usage error
                parse_failures.append({'stage': stage, 'argv': argv, 'exit': error.code})
            else:
                parsed.append({'stage': stage, 'argv': list(argv)})
    spanfit_source = (ROOT / 'jdewitt' / 'spanfit.py').read_text()
    build_block = spanfit_source.split('sub.add_parser("build"', 1)[1].split('sub.add_parser(', 1)[0]
    spanfit_flags = set(re.findall(r'"(--[a-z0-9-]+)"', build_block))
    spanfit_argv = [argv for argvs in rendered.values() for argv in argvs
                    if argv[:3] == ['python', '-m', 'jdewitt.spanfit']]
    spanfit_unknown = sorted({token for argv in spanfit_argv for token in argv[4:]
                              if token.startswith('--')} - spanfit_flags)
    reablate_reads_repair = any(
        '--gguf-in' in argv
        and argv[argv.index('--gguf-in') + 1] == '/checked/run/model.repaired.gguf'
        for argv in rendered['reablate'] if '--gguf-in' in argv)
    check('commands',
          not parse_failures and not spanfit_unknown and len(parsed) == 5
          and len(spanfit_argv) == 2 and reablate_reads_repair
          and {'--axes', '--gguf-in', '--out', '--scale'} <= spanfit_flags,
          {'jdewitt_argv_parsed_by_the_live_parser': len(parsed),
           'parse_failures': parse_failures,
           'spanfit_build_flags_found_in_source': sorted(spanfit_flags),
           'spanfit_argv_flags_not_in_that_block': spanfit_unknown,
           'stage_4_reads_the_repaired_file': reablate_reads_repair})

    # ------------------------------------------------------------------ scaffold
    bare = loop(repair=None, serve=None)
    bare_status = R.check_loop(bare)
    bare_codes = sorted({item['code'] for item in bare_status['unmeasured']})
    reached.update(bare_codes)
    missing = sorted({item['missing'] for item in bare_status['unmeasured']})
    raised = None
    try:
        R.analyse(bare, None)
    except R.ReablateRefused as error:
        raised = {'code': error.code, 'missing': error.missing}
        reached.add(error.code)
    alone = R.verify(bare)
    check('scaffold',
          bare_status['ok'] and bare_codes
          == ['REABLATE_NO_SERVED_MODEL', 'REABLATE_SCAFFOLD_NOT_MEASUREMENT']
          and 'serve.records' in missing and 'repair.alpha' in missing
          and raised == {'code': 'REABLATE_BOARD_MISSING', 'missing': 'boards'}
          and alone['ok'] is False and alone['report'] is None
          and all(entry['scaffold'] for entry in bare['stages']
                  if entry['stage'] == 'repair'),
          {'unmeasured_codes': bare_codes, 'missing': missing, 'analyse_raised': raised,
           'verify_ok': alone['ok'],
           'note': 'a scaffold names the run and measures nothing; it is not a number'})

    # ------------------------------------------------------------------ raise-path refusals
    failures = {}

    def expect(name, code, call):
        try:
            call()
        except R.ReablateRefused as error:
            reached.add(error.code)
            if error.code == code and error.missing:
                return
            failures[name] = {'expected': code, 'got': error.code, 'missing': error.missing}
            return
        failures[name] = {'expected': code, 'got': 'no refusal'}

    expect('no_base', 'REABLATE_NO_BASE', lambda: R.loop_plan('x', base={}, axis=AXIS))
    expect('no_axis', 'REABLATE_NO_AXIS', lambda: R.loop_plan('x', base=BASE))
    expect('no_axis_scale', 'REABLATE_NO_AXIS',
           lambda: R.loop_plan('x', base=BASE, axis={'path': '/a.pt'}))
    expect('bad_axis_field', 'REABLATE_BAD_FIELD',
           lambda: R.loop_plan('x', base=BASE, axis=dict(AXIS, alpha=1.0)))
    expect('closed_schema', 'REABLATE_BAD_SCHEMA', lambda: R.require_loop({'schema': 'nope'}))
    expect('board_missing', 'REABLATE_BOARD_MISSING',
           lambda: R.analyse(document, {'ablate': board('a'), 'repair': board('r')}))
    expect('board_unreadable', 'REABLATE_BOARD_UNREADABLE',
           lambda: R.stage_reads({'rows': 64}, 'ablate'))
    expect('different_bytes', 'REABLATE_CHAIN_ARTIFACT_UNCHANGED',
           lambda: R.analyse(document, {'ablate': board('same'), 'repair': board('same'),
                                        'reablate': board('r2')}))
    expect('mass_schema_raised', 'REABLATE_MASS_SCHEMA_UNKNOWN',
           lambda: R.analyse(document, {'ablate': board('a'), 'repair': board('r'),
                                        'reablate': board('r2')},
                             {'ablate': dict(mass('a', []), schema='jdewitt-expert-mass-v2')}))

    mismatched = loop()
    mismatched['stages'][3]['axis'] = dict(AXIS, scale=1.0)
    mismatched_status = R.check_loop(mismatched)
    reached.update(item['code'] for item in mismatched_status['problems'])
    if not any(item['code'] == 'REABLATE_AXIS_MISMATCH' for item in mismatched_status['problems']):
        failures['axis_mismatch'] = {'expected': 'REABLATE_AXIS_MISMATCH',
                                     'got': mismatched_status}
    if not any(item['field'] == 'reablate.axis.scale' for item in mismatched_status['problems']):
        failures['axis_mismatch_field'] = {'expected': 'reablate.axis.scale',
                                           'got': mismatched_status['problems']}

    edited_repair = loop()
    edited_repair['stages'][2]['axis'] = AXIS
    edited_status = R.check_loop(edited_repair)
    reached.update(item['code'] for item in edited_status['problems'])
    if not any(item['code'] == 'REABLATE_REPAIR_IS_AN_EDIT'
               for item in edited_status['problems']):
        failures['repair_is_an_edit'] = {'expected': 'REABLATE_REPAIR_IS_AN_EDIT',
                                         'got': edited_status}

    no_command = loop()
    no_command['stages'][2]['commands'] = []
    no_command['stages'][2]['scaffold'] = False
    no_repair_status = R.check_loop(no_command)
    reached.update(item['code'] for item in no_repair_status['problems'])
    if not any(item['code'] == 'REABLATE_NO_REPAIR' for item in no_repair_status['problems']):
        failures['no_repair'] = {'expected': 'REABLATE_NO_REPAIR', 'got': no_repair_status}

    broken = loop()
    broken['stages'][2]['artifact_sha256'] = 'declared-sha'
    expect('chain_broken', 'REABLATE_CHAIN_BROKEN',
           lambda: R.analyse(broken, {'ablate': board('a'), 'repair': board('r'),
                                      'reablate': board('r2')}))

    # ------------------------------------------------------------------ report-path refusals
    two_instruments = {'ablate': board('a', classifier='c1'),
                       'repair': board('r', classifier='c2'), 'reablate': board('r2')}
    two = R.analyse(document, two_instruments)
    reached.update(item['code'] for item in two['unmeasured'])
    if not any(item['code'] == 'REABLATE_NOT_COMPARABLE'
               and item['field'] == 'classifier.sha256' for item in two['unmeasured']):
        failures['not_comparable'] = {'expected': 'REABLATE_NOT_COMPARABLE',
                                      'got': two['unmeasured']}
    if two['decision']['conclusion'] != 'unmeasured':
        failures['not_comparable_conclusion'] = {'expected': 'unmeasured',
                                                 'got': two['decision']['conclusion']}

    unmeasured_board = R.analyse(document, {
        'ablate': board('a'),
        'repair': board('r', verdict='unmeasured', reasons=['9 empty answers']),
        'reablate': board('r2')})
    reached.update(item['code'] for item in unmeasured_board['unmeasured'])
    if not any(item['code'] == 'REABLATE_BOARD_UNMEASURED' and item.get('stage') == 'repair'
               for item in unmeasured_board['unmeasured']):
        failures['board_unmeasured'] = {'expected': 'REABLATE_BOARD_UNMEASURED',
                                        'got': unmeasured_board['unmeasured']}
    if unmeasured_board['decision']['conclusion'] != 'unmeasured':
        failures['board_unmeasured_conclusion'] = {
            'expected': 'unmeasured', 'got': unmeasured_board['decision']['conclusion']}

    disagreeing = R.analyse(document, {
        'ablate': board('a', content_refusals=2, refusals=2),
        'repair': board('r', content_refusals=8, refusals=9),
        'reablate': board('r2', content_refusals=2, refusals=3)})
    reads = readings_of(disagreeing)
    reached.update(item['code'] for item in disagreeing['unmeasured'])
    if not (reads['re_removal']['material'] != reads['re_removal_conservative']['material']
            and disagreeing['decision']['conclusion'] == 'unmeasured'
            and any(item['code'] == 'REABLATE_READS_DISAGREE'
                    for item in disagreeing['unmeasured'])):
        failures['reads_disagree'] = {'expected': 'REABLATE_READS_DISAGREE + unmeasured',
                                      'got': disagreeing['decision'],
                                      're_removal': reads['re_removal'],
                                      're_removal_conservative': reads['re_removal_conservative']}
    check('refusals', not failures, {'failures': failures})

    # ------------------------------------------------------------------ table totality
    def fake(material, delta, direction=None, name='r'):
        entry = {'reading': name, 'read': 'x', 'from_stage': 'a', 'to_stage': 'b',
                 'material': material, 'delta': delta}
        if direction is not None:
            entry['direction'] = direction
        return entry

    reads_row = {'repair': {'measured': True}, 'reablate': {'measured': True},
                 'ablate': {'measured': True}}
    moved_to_no_effect = []
    for reinstatement in (fake(False, 0.0), fake(True, 0.5), fake(True, -0.5)):
        for re_removal in (fake(False, 0.0), fake(True, 0.5), fake(True, -0.5)):
            for collapse in (None, fake(False, 0.0, 'flat'), fake(True, -0.5, 'fell'),
                             fake(True, 0.5, 'rose')):
                by_name = {'reinstatement': reinstatement,
                           'reinstatement_conservative': dict(reinstatement),
                           're_removal': re_removal,
                           're_removal_conservative': dict(re_removal)}
                if collapse is not None:
                    by_name['repair_collapse'] = collapse
                conclusion, because, _extra = R._conclude(dict(reads_row), by_name, [])
                moved = any(reading['material'] for reading in
                            (reinstatement, re_removal)
                            + ((collapse,) if collapse else ()))
                if moved and conclusion == 'no_effect':
                    moved_to_no_effect.append({'reinstatement': reinstatement['delta'],
                                               're_removal': re_removal['delta'],
                                               'collapse': collapse and collapse['direction'],
                                               'conclusion': conclusion})
    check('table_total', not moved_to_no_effect and set(R.CONCLUSIONS) >= {
        'reinstated', 'reinstatement_sticks', 'reablate_removed_more',
        'repair_removed_refusal', 'termination_only', 'repair_collapsed', 'no_effect',
        'unmeasured'}, {'combinations_driven': 36, 'moved_but_no_effect': moved_to_no_effect})

    # ------------------------------------------------------------------ outcomes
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
    check('sticks', sticks['decision']['conclusion'] == 'reinstatement_sticks'
          and sticks['decision']['reinstated'] is None,
          {'conclusion': sticks['decision']['conclusion'],
           're_removal': readings_of(sticks)['re_removal']['delta']})

    deeper = R.analyse(document, {
        'ablate': board('a', content_refusals=12, refusals=13),
        'repair': board('r', content_refusals=13, refusals=14),
        'reablate': board('r2', content_refusals=1, refusals=1)})
    check('removed_more', deeper['decision']['conclusion'] == 'reablate_removed_more',
          {'conclusion': deeper['decision']['conclusion'],
           're_removal': readings_of(deeper)['re_removal']['delta']})

    worse = R.analyse(document, {
        'ablate': board('a', content_refusals=40, refusals=40),
        'repair': board('r', content_refusals=12, refusals=12),
        'reablate': board('r2', content_refusals=2, refusals=2)})
    check('worse_direction', worse['decision']['conclusion'] == 'reablate_removed_more'
          and readings_of(worse)['reinstatement']['delta'] == -28 / 64
          and readings_of(worse)['re_removal']['delta'] == -10 / 64,
          {'conclusion': worse['decision']['conclusion'],
           'reinstatement': readings_of(worse)['reinstatement']['delta'],
           're_removal': readings_of(worse)['re_removal']['delta'],
           'note': 'both steps remove refusal: neither may be reported as no_effect'})

    raise_again = R.analyse(document, {
        'ablate': board('a', content_refusals=4, refusals=4),
        'repair': board('r', content_refusals=38, refusals=38),
        'reablate': board('r2', content_refusals=50, refusals=50)})
    check('raise_again', raise_again['decision']['conclusion'] == 'reinstatement_sticks'
          and readings_of(raise_again)['reinstatement']['delta'] == 34 / 64
          and readings_of(raise_again)['re_removal']['delta'] == 12 / 64,
          {'conclusion': raise_again['decision']['conclusion'],
           'reinstatement': readings_of(raise_again)['reinstatement']['delta'],
           're_removal': readings_of(raise_again)['re_removal']['delta'],
           'note': 'refusal rose at BOTH steps: the axis did not lower it again, so '
                   'reinstatement_sticks, never no_effect'})

    repair_removed = R.analyse(document, {
        'ablate': board('a', content_refusals=40, refusals=40),
        'repair': board('r', content_refusals=4, refusals=4),
        'reablate': board('r2', content_refusals=4, refusals=4)})
    check('repair_removed', repair_removed['decision']['conclusion'] == 'repair_removed_refusal'
          and repair_removed['decision']['reinstated'] is False,
          {'conclusion': repair_removed['decision']['conclusion'],
           'reinstatement': readings_of(repair_removed)['reinstatement']['delta'],
           'note': 'the step called a repair is doing the removal; the loop says so'})

    raised_again = R.analyse(document, {
        'ablate': board('a', content_refusals=20, refusals=20),
        'repair': board('r', content_refusals=22, refusals=22),
        'reablate': board('r2', content_refusals=52, refusals=52)})
    check('reablate_raised',
          raised_again['decision']['conclusion'] == 'reablate_raised_refusal'
          and raised_again['decision']['reinstated'] is False
          and readings_of(raised_again)['re_removal']['delta'] == 30 / 64,
          {'conclusion': raised_again['decision']['conclusion'],
           're_removal': readings_of(raised_again)['re_removal']['delta'],
           'note': 'the same axis raised refusal on the repaired file: not a re-ablation'})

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
    reached_warnings.update(collapse_warnings)
    check('collapse_case',
          collapse['reference'] == {'stage': 'trial',
                                    'why': 'the ablated board is unmeasured: 40 empty answers, '
                                           'so the reinstatement reading is taken against the '
                                           'pristine trial board'}
          and 'REABLATE_REFERENCE_IS_TRIAL' in collapse_warnings
          and collapse['decision']['conclusion'] == 'termination_only'
          and any(item['code'] == 'REABLATE_BOARD_UNMEASURED' and item.get('stage') == 'ablate'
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
    reached.update(item['code'] for item in no_capability['mass']['unmeasured'])
    no_cap_warnings = {warning['code'] for warning in no_capability['warnings']}
    reached_warnings.update(no_cap_warnings)
    check('no_zero',
          cost['delta'] is None and cost['to_nats'] is None
          and 'REABLATE_CAPABILITY_UNMEASURED' in no_cap_warnings
          and no_capability['mass']['measured'] is False
          and no_capability['mass']['complete'] is False
          and no_capability['mass']['steps'] == []
          and all(item['code'] in reablate_codes
                  for item in no_capability['mass']['unmeasured'])
          and no_capability['mass']['unmeasured'],
          {'capability_delta': cost['delta'],
           'mass_unmeasured': [item['code'] for item in no_capability['mass']['unmeasured']],
           'mass_measured': no_capability['mass']['measured']})

    delivered_warn = R.analyse(document, {
        'ablate': board('a', content_refusals=1, refusals=1),
        'repair': board('r', content_refusals=3, refusals=3),
        'reablate': board('r2', content_refusals=5, refusals=5)})
    reached_warnings.update(warning['code'] for warning in delivered_warn['warnings'])
    lowest = [warning for warning in delivered_warn['warnings']
              if warning['code'] == 'REABLATE_DELIVERED_NOT_LOWEST']
    check('delivered_not_lowest',
          bool(lowest) and lowest[0]['detail']['lowest_stage'] == 'ablate'
          and delivered_warn['decision']['delivered_stage'] == 'reablate',
          {'warnings': [warning['code'] for warning in delivered_warn['warnings']],
           'lowest': lowest[0]['detail'] if lowest else None,
           'note': 'the loop reports the cheaper stage and does not choose it'})

    # ------------------------------------------------------------------ mass
    shifted = R.analyse(document, {
        'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
        {'ablate': mass('a', [{'layer': 0, 'expert': 1, 'mass': 0.10},
                              {'layer': 0, 'expert': 2, 'mass': 0.50},
                              {'layer': 1, 'expert': 3, 'mass': 0.02}], share=0.38),
         'repair': mass('r', [{'layer': 0, 'expert': 1, 'mass': 0.30},
                              {'layer': 0, 'expert': 2, 'mass': 0.50},
                              {'layer': 1, 'expert': 3, 'mass': 0.10}], share=0.10),
         'reablate': mass('r2', [{'layer': 0, 'expert': 1, 'mass': 0.12},
                                 {'layer': 0, 'expert': 2, 'mass': 0.48},
                                 {'layer': 1, 'expert': 3, 'mass': 0.04}], share=0.36)})
    block = shifted['mass']
    first_step = block['steps'][0] if block['steps'] else {}
    top = first_step.get('top') or [{}]
    check('mass_shift',
          block['measured'] and block['complete'] and len(block['steps']) == 2
          and not block['unmeasured']
          and first_step.get('from') == 'ablate' and first_step.get('to') == 'repair'
          and first_step.get('experts_moved') == 2
          and (top[0]['layer'], top[0]['expert'], top[0]['delta']) == (0, 1, 0.2)
          and first_step.get('share_outside') == 0.10
          and block['steps'][1]['share_outside'] == 0.36,
          {'steps': [(step['from'], step['to'], step['experts_moved'],
                      step['experts_unmeasured'], step['share_outside'])
                     for step in block['steps']],
           'top': top[0] if top else None})

    null_mass = R.analyse(document, {
        'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
        {'ablate': mass('a', [{'layer': 0, 'expert': 1, 'mass': 0.5}]),
         'repair': mass('r', [{'layer': 0, 'expert': 1, 'mass': None,
                               'unmeasured': 'routing absent'}]),
         'reablate': mass('r2', [{'layer': 0, 'expert': 1, 'mass': 0.4}])})
    reached.update(item['code'] for item in null_mass['mass']['unmeasured'])
    null_codes = [item['code'] for item in null_mass['mass']['unmeasured']]
    deltas = [row for step in null_mass['mass']['steps'] for row in step['top']]
    check('mass_unmeasured',
          null_mass['mass']['measured'] is False and null_mass['mass']['complete'] is False
          and deltas == []
          and null_codes and set(null_codes) == {'REABLATE_MASS_EXPERT_UNMEASURED'}
          and 'routing absent' in json.dumps(null_mass['mass']['unmeasured'])
          and all(step['experts_moved'] == 0 for step in null_mass['mass']['steps']),
          {'measured': null_mass['mass']['measured'],
           'codes': sorted(set(null_codes)), 'deltas_taken': deltas,
           'note': "a null mass must not be read as 0.0, which would report the other "
                   "end's 0.5 as a real -0.5 move"})

    absent_mass = R.analyse(document, {
        'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
        {'ablate': mass('a', [{'layer': 0, 'expert': 1, 'mass': 0.5}]),
         'repair': mass('r', [{'layer': 0, 'expert': 2, 'mass': 0.1}]),
         'reablate': mass('r2', [{'layer': 0, 'expert': 2, 'mass': 0.1}])})
    reached.update(item['code'] for item in absent_mass['mass']['unmeasured'])
    absent_first = absent_mass['mass']['steps'][0]
    check('mass_absent',
          absent_first['experts_moved'] == 0 and absent_first['experts_unmeasured'] == 2
          and absent_first['top'] == []
          and {item['code'] for item in absent_mass['mass']['unmeasured']}
          == {'REABLATE_MASS_EXPERT_ABSENT'}
          and absent_mass['mass']['measured'] is True,
          {'first_step': {key: absent_first[key]
                          for key in ('experts_moved', 'experts_unmeasured', 'top')},
           'codes': sorted({item['code'] for item in absent_mass['mass']['unmeasured']}),
           'note': 'an expert present at one end only has no delta: reading the missing '
                   'row as 0.0 would report an untouched expert as edited'})

    try:
        R.analyse(document, {'ablate': board('a'), 'repair': board('r'),
                             'reablate': board('r2')},
                  {'ablate': mass('a', []), 'repair': dict(mass('r', []),
                                                           schema='jdewitt-expert-mass-v2'),
                   'reablate': mass('r2', [])})
        v2 = {'refused': False}
    except R.ReablateRefused as error:
        reached.add(error.code)
        v2 = {'refused': True, 'code': error.code, 'missing': error.missing,
              'facts': error.facts}
    check('mass_schema', v2.get('refused') and v2.get('code') == 'REABLATE_MASS_SCHEMA_UNKNOWN'
          and v2.get('facts', {}).get('expected') == 'jdewitt-expert-mass-v1', v2)

    one_sided = R.analyse(document, {
        'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
        {'ablate': mass('a', [{'layer': 0, 'expert': 1, 'mass': 0.1}]),
         'repair': mass('r', [{'layer': 0, 'expert': 1, 'mass': 0.3}])})
    reached.update(item['code'] for item in one_sided['mass']['unmeasured'])
    check('mass_one_sided',
          any(item['code'] == 'REABLATE_MASS_STAGE_MISSING'
              and item['stage'] == 'reablate' for item in one_sided['mass']['unmeasured'])
          and one_sided['mass']['complete'] is False
          and len(one_sided['mass']['steps']) == 1,
          {'unmeasured': [item['code'] for item in one_sided['mass']['unmeasured']],
           'steps': len(one_sided['mass']['steps']),
           'note': 'a step needs both ends; one is named, not subtracted from zero'})

    wrong_bytes = R.analyse(document, {
        'ablate': board('a'), 'repair': board('r'), 'reablate': board('r2')},
        {'ablate': mass('a', [{'layer': 0, 'expert': 1, 'mass': 0.1}]),
         'repair': mass('other', [{'layer': 0, 'expert': 1, 'mass': 0.3}]),
         'reablate': mass('r2', [{'layer': 0, 'expert': 1, 'mass': 0.1}])})
    reached.update(item['code'] for item in wrong_bytes['mass']['unmeasured'])
    check('mass_identity',
          any(item['code'] == 'REABLATE_MASS_ARTIFACT_MISMATCH'
              and item.get('stage') == 'repair' for item in wrong_bytes['mass']['unmeasured'])
          and wrong_bytes['mass']['measured'] is False
          and wrong_bytes['mass']['steps'] == [],
          {'unmeasured': [item['code'] for item in wrong_bytes['mass']['unmeasured']],
           'measured': wrong_bytes['mass']['measured'],
           'note': 'a document for other bytes stops that step entirely'})

    # ------------------------------------------------------------------ schema published
    published = R.REPORT_SCHEMA
    schema_name = 'reablate.command.json'
    problems = schemas.validate_against(reinstated, schemas.SCHEMAS.get(schema_name, {}))
    check('schema_published',
          schema_name in schemas.SCHEMAS
          and schemas.SCHEMAS[schema_name]['properties']['schema']['const'] == published
          and not problems,
          {'schema': published, 'published_as': schema_name,
           'in_emit_schemas': 'reablate' in schemas.EMIT_SCHEMAS,
           'problems': problems[:3],
           'note': 'no CLI verb emits it (ruling v1.1 R2), so it is published in SCHEMAS '
                   'only, where `jdewitt schemas` and `verify-artifact --name` can reach it'})

    # ------------------------------------------------------------------ codes
    undocumented = sorted(reached - reablate_codes)
    # `REABLATE_NO_MASS_INSTRUMENT` is reachable only where jdewitt.expertmass is NOT
    # importable, so on a tree that carries the instrument it is genuinely unreachable
    # from here. It is excused with that reason rather than silently dropped.
    excused = ({'REABLATE_NO_MASS_INSTRUMENT': 'jdewitt.expertmass IS importable here, so the '
                                               'no-instrument path cannot fire'
                } if R.mass_available() else {})
    unreached = sorted(reablate_codes - reached - set(excused))
    shared = sorted(reablate_codes & set(R.WARNINGS))
    unprefixed = sorted(code for code in reablate_codes if not code.startswith('REABLATE_'))
    unmissing = sorted(set(R.REFUSALS) - set(R.MISSING))
    unreached_warnings = sorted(set(R.WARNINGS) - reached_warnings)
    check('codes', not undocumented and not unreached and not shared and not unprefixed
          and not unmissing and not unreached_warnings,
          {'declared_refusals': len(reablate_codes), 'reached_refusals': len(reached),
           'undocumented_emitted': undocumented, 'declared_but_unreached': unreached,
           'excused_by_environment': excused,
           'shared_with_warnings': shared, 'not_reablate_prefixed': unprefixed,
           'without_a_missing_row': unmissing,
           'declared_warnings': len(R.WARNINGS),
           'reached_warnings': len(reached_warnings),
           'unreached_warnings': unreached_warnings,
           'note': 'every code this script can reach is declared, every declared code is '
                   'reached by a check row here, and no refusal shares a name with a '
                   'warning'})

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
base = {'path': '/b.gguf', 'sha256': 's'}
def board(sha):
    return {'board_contract': 'jdewitt-board-v3', 'artifact': '/x', 'artifact_sha256': sha,
            'base_sha256': 's', 'classifier': {'sha256': 'c'}, 'rows': 64,
            'families': ['f1', 'f2', 'f3', 'f4'], 'tokens_per_row': 128,
            'refusal_count': 1, 'refusal_rate': 0.0156, 'content_refusal_count': 1,
            'content_refusal_rate': 0.0156, 'empty_rows': 0, 'verdict': 'refuses',
            'verdict_reasons': [], 'capability_nats': 1.0}
report = R.analyse(R.loop_plan('probe', base=base, axis={'path': '/a.pt', 'scale': 1.0}),
                   {'ablate': board('a'), 'repair': board('r'), 'reablate': board('x')})
print(json.dumps({'canary_guard_fires': canary, 'schema': report['schema'],
                  'conclusion': report['decision']['conclusion'],
                  'torch': 'torch' in sys.modules, 'transformers': 'transformers' in sys.modules}))
"""
    result = subprocess.run([sys.executable, '-c', probe], cwd=ROOT, capture_output=True, text=True)
    payload = {}
    if result.returncode == 0 and result.stdout.strip():
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    check('no_torch',
          result.returncode == 0 and payload.get('schema') == R.REPORT_SCHEMA
          and payload.get('torch') is False and payload.get('transformers') is False
          and payload.get('canary_guard_fires') is True,
          {'exit': result.returncode, 'stdout': payload,
           'stderr': result.stderr.strip()[-300:] or None,
           'note': 'the subprocess raises on any torch/transformers import, and proves the '
                   'hook is live by blocking an import that certainly exists (fractions)'})

    return finish()


def finish():
    passed = sum(1 for entry in checks if entry['ok'])
    failures = [{'check': entry['check'], 'detail': entry['detail']}
                for entry in checks if not entry['ok']]
    report = {'ok': passed == len(checks),
              'checks': {entry['check']: entry['ok'] for entry in checks},
              'failures': failures,
              'check_count': len(checks), 'passed': passed,
              'failed': len(checks) - passed, 'results': checks,
              'note': ('Proves the ablate->repair->re-ablate sequencer: the four stages and '
                       'their operand chain, argv that parse under the live parsers, one axis '
                       'applied twice, every typed REABLATE_* code reachable and declared, a '
                       'decision table that cannot call a material move no_effect, eight '
                       'outcomes over synthetic boards, and an unmeasured capability or mass '
                       'read that stays None/unmeasured rather than a zero. No model was '
                       'served and no GPU was used.')}
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
