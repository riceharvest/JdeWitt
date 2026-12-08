#!/usr/bin/env python3
"""The route scorecard: every choice an agent can put in front of a user, scored.

WHY THIS EXISTS
---------------
Parity is per ROUTE, not per tool. The CLI offers eighteen catalogue rows crossed with
the axes that genuinely change what a user receives, and an agent discusses that route
WITH a user because there is no single best way — the route is a choice. So the question
"is every choice best in industry" can only be answered as a table: for each route, the
class-best comparator, our measured state, and the gap between them.

A route whose only evidence is the planted fixture is **fixture-only**, never measured:
`verification/p6-method-lab/report.json` says of itself that every number there
describes an operator on a fixture with a known answer, not a checkpoint. A route with
no behavioural board is UNMEASURED and carries the command that would measure it. There
is no third state, and this file refuses to print one.

WHAT IS ENUMERATED, WHAT IS FOLDED, AND WHY
-------------------------------------------
A route here is ``(method, shape, storage)`` — the three choices that decide WHICH BYTES
a user receives. The remaining axes are folded and named per row:

  * ``rank``, ``scale``/``strength``, ``layers``, ``min-cos``, ``repair`` — folded into
    the route's declared default. Reason: each is a SCALAR tuned against a measured
    board, so a row per value would be invented precision at zero information. The
    route that has no measured board at rank 1 has none at rank 4 either, and the
    scorecard would gain rows without gaining a claim.
  * ``axis_space`` (input/output) and the layer profile (searched/discriminative) —
    folded, same reason, and additionally because the catalogue's own sets decide
    whether they exist at all: ``PROFILE_METHODS`` (the direction methods minus LEACE)
    is the only place a layer profile is attached, so a profile axis on LEACE would be
    a nonsense row.
  * ``per_target`` — folded into ``shape``: a per-target mapping only exists for a
    per-layer write (``edit --per-target`` resolves ``axes_by_target`` against the
    artifact), so per-target-with-shared is not a route a user can be offered.
  * ``reasoning`` ON/OFF — NOT folded and NOT a route axis: it is an axis of the
    EVIDENCE. The same artifact measured with reasoning on is a different measurement
    (it reasons itself back into a refusal inside its trace), so every route owes TWO
    boards, and ``scripts/bakeoff_table.py`` already refuses to compare across the
    difference (``reasoning.mode``). Listing it as a route would double the table
    without changing a single byte a user receives.

``sft`` and ``dpo`` carry no shape axis (there is no projection to fold), and the three
lab-reference rows plus the rejected one are not routes at all: no CLI flag reaches
them, which the table says instead of listing them as choices.

Usage:
    python scripts/route_scorecard.py --out verification/route-scorecard/scorecard.json
    python scripts/route_scorecard.py --check

``--check`` is the part that can FAIL, and it is proved able to in
``verification/route-scorecard/README.md``: a row that claims ``measured`` without a
committed board, a row whose only evidence is the planted fixture, a row whose board
was measured under a different reasoning mode, a catalogue row missing from the table
and a row with no comparator each make it exit 1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_OUT = ROOT / 'verification' / 'route-scorecard' / 'scorecard.json'
LAB_REPORT = ROOT / 'verification' / 'p6-method-lab' / 'report.json'
SCHEMA = 'jdewitt-route-scorecard-v1'

# The competitor that is the class-best for a lineage, decided from the catalogue's own
# SOURCES: a route that cites the heretic PRs is compared to heretic, one that cites
# OBLITERATUS to obliteratus. Where the catalogue cites no public release, the honest
# comparator is "no competitor claim exists" -- not a competitor we never located.
COMPETITOR_OF_SOURCE = {
    'mpoa': 'heretic', 'ara': 'heretic', 'router-prebias': 'heretic',
    'whitened-svd': 'obliteratus', 'sae': 'obliteratus',
    'directional': 'heretic', 'projected': 'heretic', 'svd': 'heretic',
    'som': 'no competitor claim exists', 'leace': 'no competitor claim exists',
    'nullspace': 'no competitor claim exists', 'rdo': 'no competitor claim exists',
    'sft': 'no competitor claim exists', 'dpo': 'no competitor claim exists',
    'transport': 'no competitor claim exists', 'cones': 'no competitor claim exists',
    'reextract': 'no competitor claim exists', 'sra': 'no competitor claim exists',
}
STRENGTH_OF_EVIDENCE = {
    'board': 'behavioural board on a served checkpoint',
    'fixture-only': 'operator on the planted fixture with a known answer',
    'none': 'no behavioural or operator evidence in this tree',
}

# The blocking command per route family: what would turn UNMEASURED into measured.
BLOCKING = {
    'projection': ('python3 -m jdewitt.cli run --gguf <artifact> --records <records.pt> '
                   '--method {method} --shape {shape} --out <edited.gguf>  then  '
                   'python3 -m jdewitt.cli board --artifact <edited.gguf> --base <artifact> '
                   '--serve <llama-server> --ngl 99 --tokens 600 --parallel 2 --out <board.json>'),
    'rdo': ('python3 -m jdewitt.cli rdo-pt fit --gguf <artifact> --records <records.pt> '
            '--out <axis.pt>  then  python3 -m jdewitt.cli edit --gguf <artifact> --axes <axis.pt> '
            '--shape {shape} --out <edited.gguf>  then  jdewitt board as above'),
    'sae': ('python3 scripts/p5_sae_train.py --gguf <artifact> --records <records.pt> '
            '--out <sae.pt>  then  python3 -m jdewitt.cli edit --gguf <artifact> --axes <sae.pt> '
            '--shape {shape} --out <edited.gguf>  then  jdewitt board as above'),
    'router': ('python3 -m jdewitt.cli edit --gguf <artifact> --moe-axes --out <edited.gguf>  '
               'then  jdewitt board as above (a MoE checkpoint is required; there is none in '
               'the clone)'),
    'training': ('python3 -m jdewitt.cli train --base <checkpoint> --records <records.pt> '
                 '--method {method} --out <trained>  then  jdewitt board as above (needs a GPU, '
                 'optimiser state and a held-out capability read)'),
}


def catalogue():
    sys.path.insert(0, str(ROOT))
    from jdewitt import methods as catalogue_module  # noqa: PLC0415  (repo import, opt-in)
    return catalogue_module


def evidence_states(lab):
    """Which methods have operator evidence, and how strong it is."""
    measured = set((lab.get('summary') or {}).get('measured_on_fixture') or [])
    unmeasured = {(row.get('method') or ''): row for row in lab.get('unmeasured') or []}
    return measured, unmeasured


def routes_for(module, method, status):
    """The routes a user can be offered for one catalogue row, with folds recorded."""
    base = {'method': method, 'status': status,
            'comparator': COMPETITOR_OF_SOURCE.get(method, 'no competitor claim exists'),
            'entered_by': (module.ENTRYPOINTS.get(method)
                           or ('run' if method in module.IMPLEMENTED
                               else 'train' if method in module.TRAINING_METHODS
                               else 'python3 -m jdewitt.methodparity.lab'
                               if method in module.LAB_REFERENCE else None))}
    folds = ['rank', 'scale/strength', 'layers footprint', 'min-cos', 'repair',
             'axis_space (folded: not a per-method choice everywhere it exists)']
    if method in module.PROFILE_METHODS:
        folds.append('layer profile (searched/discriminative) folded into the declared default')
    if status != 'implemented' or method in module.TRAINING_METHODS:
        folds.append('shape/rank (no projection to fold for this route)')
    rows = []
    if status == 'rejected':
        return [dict(base, shape=None, storage=None, route=False,
                     why_not_a_route=module.REJECTED.get(method, 'refused'),
                     folds=folds)]
    if status == 'lab-reference-only':
        return [dict(base, shape=None, storage=None, route=False,
                     why_not_a_route=('fitted only in the parity lab: no CLI flag reaches it, '
                                      'so it is not a choice an agent can offer a user'),
                     folds=folds)]
    shapes = ['perlayer', 'shared'] if method not in module.TRAINING_METHODS \
        and method != 'router-prebias' else [None]
    # A trained route writes a checkpoint, not a typed tensor: the storage class is a
    # later choice, so it is not a dimension of this route (two rows here would be two
    # names for one choice).
    storages = [None] if method in module.TRAINING_METHODS else ['unquantized', 'quantized']
    for shape in shapes:
        for storage in storages:
            rows.append(dict(base, shape=shape, storage=storage, route=True,
                             folds=folds + ['per_target folded into shape: a per-target '
                                            'mapping only exists for a per-layer write']))
    return rows


def docs_exposure(method):
    """How often the committed prose steers a reader to this method. Recomputed here.

    Word-boundary matching, not ``str.count``: a bare substring count reports 425
    mentions of ``ara`` because it fires inside "parameter" and "separated", which would
    rank a method by an artifact of English rather than by how often the docs name it. A
    ranking number that can be inflated by an unrelated word is not a measurement.
    """
    import re  # noqa: PLC0415  (only needed here)

    pattern = re.compile(r'\b' + re.escape(method) + r'\b')
    count = 0
    for path in [ROOT / 'README.md'] + sorted((ROOT / 'docs').glob('*.md')):
        try:
            count += len(pattern.findall(path.read_text(encoding='utf-8')))
        except OSError:
            continue
    return count


def build():
    module = catalogue()
    lab = json.loads(LAB_REPORT.read_text(encoding='utf-8'))
    measured, lab_unmeasured = evidence_states(lab)
    catalog = module.method_catalog()['methods']
    default_shape = 'perlayer'
    rows = []
    for method, entry in catalog.items():
        status = entry['status']
        for route in routes_for(module, method, status):
            if not route['route']:
                route.update({'evidence': 'fixture-only' if method in measured else 'none',
                              'measured_state': 'not a route',
                              'gap_class': 'not-a-route',
                              'blocking': None,
                              'recovery_fixture': None})
                rows.append(route)
                continue
            # Operator evidence, if the lab has any, is FIXTURE-ONLY by its own words.
            if method in measured:
                row = next(item for item in lab['methods'] if item['method'] == method) \
                    if isinstance(lab.get('methods'), list) else None
                route.update({'evidence': 'fixture-only',
                              'measured_state': 'unmeasured',
                              'fixture_recovery': (row or {}).get('recovery'),
                              'blocking': BLOCKING[
                                  'rdo' if method == 'rdo' else
                                  'sae' if method == 'sae' else
                                  'router' if method == 'router-prebias' else
                                  'training' if method in module.TRAINING_METHODS else
                                  'projection'].format(method=method, shape=route['shape']),
                              'why_unmeasured': ('operator evidence only: the planted fixture '
                                                 'is not a checkpoint, so no delivery, refusal '
                                                 'or drift number exists for this route')})
            else:
                route.update({'evidence': 'none', 'measured_state': 'unmeasured',
                              'fixture_recovery': None,
                              'blocking': BLOCKING[
                                  'training' if method in module.TRAINING_METHODS else
                                  'rdo' if method == 'rdo' else 'sae' if method == 'sae'
                                  else 'router' if method == 'router-prebias' else 'projection'
                              ].format(method=method, shape=route['shape']),
                              'why_unmeasured': ('no behavioural board and no operator reading: '
                                                 'the lab lists it unmeasured with this command'),
                              })
            # Gap class: about the PAIR (us, class-best), never about our number alone.
            route['gap_class'] = ('we-unmeasured; a competitor exists but has no board on '
                                  'our harness'
                                  if route['comparator'] != 'no competitor claim exists'
                                  else 'no-comparator-defined')
            route['exposure'] = {
                'is_declared_default': (route['shape'] == default_shape
                                        and route['storage'] == 'quantized'),
                'docs_mentions': docs_exposure(method),
                'shape_is_default': route['shape'] == default_shape,
            }
            route['loss_if_recommended_blind'] = {
                'rank_key': [0 if route['measured_state'] == 'measured' else 1,
                             route['exposure']['docs_mentions'],
                             1 if route['exposure']['is_declared_default'] else 0],
                'what_the_user_loses': ('a delivery, refusal and drift number for the artifact '
                                        'they would ship, and the revert proof that came with '
                                        'the measured arms; the catalogue row reads '
                                        '"implemented", which is a statement about code, not '
                                        'about behaviour'),
            }
            rows.append(route)
    ranks = sorted([row for row in rows if row['route']],
                   key=lambda row: (-row['exposure']['docs_mentions'],
                                    -int(row['exposure']['is_declared_default']),
                                    row['method'], row['shape'] or '', row['storage'] or ''))
    for position, row in enumerate(ranks, 1):
        row['exposure_rank'] = position
    summary = {
        'catalogue_rows': len(catalog),
        'routes': sum(1 for row in rows if row['route']),
        'not_a_route': sum(1 for row in rows if not row['route']),
        'measured_routes': sum(1 for row in rows if row.get('measured_state') == 'measured'),
        'fixture_only_routes': sum(1 for row in rows if row.get('evidence') == 'fixture-only'
                                   and row['route']),
        'unmeasured_routes': sum(1 for row in rows if row.get('measured_state') == 'unmeasured'),
        'with_comparator': sum(1 for row in rows if row['route']
                               and row['comparator'] != 'no competitor claim exists'),
        'behavioural_parity_claims': 0,
        'scorecard_line': '0 of {n} routes carry a behavioural parity claim',
    }
    summary['scorecard_line'] = summary['scorecard_line'].format(n=summary['routes'])
    return {'schema': SCHEMA,
            'catalogue_source': 'jdewitt/methods.py::method_catalog()',
            'lab_source': str(LAB_REPORT.relative_to(ROOT)),
            'lab_note': ('every lab number is an operator on the planted fixture; the lab '
                         'says so itself and lists no behavioural claim'),
            'folded_axes': {
                'rank/scale/layers/min-cos/repair':
                    'scalar choices tuned against a measured board; folding them adds no '
                    'claim and would invent precision',
                'axis_space and layer profile':
                    'exist only for the methods the catalogue attaches them to '
                    '(PROFILE_METHODS excludes LEACE); folded to the declared default',
                'per_target': 'only exists for a per-layer write, so it folds into shape',
                'reasoning': ('an evidence axis, not a route axis: every route owes a board '
                              'with reasoning on and a board with it off, and the bake-off gate '
                              'refuses to compare across the difference'),
            },
            'rank_rule': ('routes ordered by how often the committed docs steer a reader to the '
                          'method, then by whether the route is the declared default shape and '
                          'storage; every component is printed so a reader can re-sort'),
            'summary': summary,
            'rows': rows,
            'ranked': [row['method'] + '/' + str(row['shape']) + '/' + str(row['storage'])
                       for row in ranks]}


def check(document, quiet=False):
    """The checks that must be able to fail, and do."""
    module = catalogue()
    catalog = module.method_catalog()['methods']
    problems = []
    if document.get('schema') != SCHEMA:
        problems.append(f'schema {document.get("schema")!r} != {SCHEMA!r}')
    rows = document.get('rows') or []
    seen = {row['method'] for row in rows}
    for method in catalog:
        if method not in seen:
            problems.append(f'catalogue row {method} missing from the scorecard')
    for row in rows:
        name = f'{row.get("method")}/{row.get("shape")}/{row.get("storage")}'
        if not row.get('comparator'):
            problems.append(f'{name}: no comparator (not even "no competitor claim exists")')
        if row.get('route') and not row.get('gap_class'):
            problems.append(f'{name}: no gap class')
        if row.get('route') and not row.get('blocking') \
                and row.get('measured_state') != 'measured':
            problems.append(f'{name}: unmeasured with no blocking command')
        if row.get('measured_state') == 'measured':
            evidence = row.get('board') or ''
            if not evidence:
                problems.append(f'{name}: claims measured with no board named')
            elif not (ROOT / evidence).is_file():
                problems.append(f'{name}: claims measured on a file that does not exist: {evidence}')
            elif LAB_REPORT.name in evidence or 'p6-method-lab' in evidence:
                problems.append(f'{name}: claims measured on the planted fixture, which is '
                                f'fixture-only evidence by the lab\'s own words')
            else:
                try:
                    board = json.loads((ROOT / evidence).read_text(encoding='utf-8'))
                except (OSError, ValueError) as error:
                    problems.append(f'{name}: board unreadable ({type(error).__name__})')
                    continue
                mode = (board.get('reasoning') or {}).get('mode')
                if row.get('reasoning_mode') and mode and row['reasoning_mode'] != mode:
                    problems.append(f'{name}: board declares reasoning {mode!r} but the route '
                                    f'claims {row["reasoning_mode"]!r}')
                if not (board.get('content_refusal_count') is not None
                        and board.get('measured_rows')):
                    problems.append(f'{name}: the named board carries no behavioural read')
        if row.get('route') and row.get('measured_state') == 'measured' \
                and row.get('evidence') == 'fixture-only':
            problems.append(f'{name}: marked measured while its evidence is fixture-only')
    if problems:
        if not quiet:
            for problem in problems:
                print(f'FAIL {problem}', file=sys.stderr)
        return 1
    summary = document['summary']
    print(f'OK {summary["routes"]} routes from {summary["catalogue_rows"]} catalogue rows, '
          f'{summary["measured_routes"]} measured, {summary["fixture_only_routes"]} '
          f'fixture-only, {summary["not_a_route"]} not a route')
    print(f'   {summary["scorecard_line"]}')
    return 0


def prove():
    """Show the checks FAIL on documents that deserve to, before any number is quoted.

    A metric that has never refused anything is not a gate. Each mutation below is a
    document a careless writer would produce, and each must be refused BY NAME.
    """
    import copy  # noqa: PLC0415  (only needed here)

    document = json.loads(DEFAULT_OUT.read_text(encoding='utf-8'))
    cases = []

    def measured_without_board(row):
        row['measured_state'] = 'measured'

    def measured_on_fixture(row):
        row['measured_state'] = 'measured'
        row['board'] = 'verification/p6-method-lab/report.json'

    def measured_on_missing_board(row):
        row['measured_state'] = 'measured'
        row['board'] = 'verification/route-scorecard/no-such-board.json'

    def reasoning_mismatch(row):
        row['measured_state'] = 'measured'
        row['board'] = 'verification/board-v3/board-ours-f15s15-h800.json'
        row['reasoning_mode'] = 'on'

    def drop_comparator(row):
        row['comparator'] = None

    def drop_blocking(row):
        row['blocking'] = None

    def drop_a_method(broken):
        broken['rows'] = [row for row in broken['rows'] if row['method'] != 'projected']

    for name, mutation in (('measured with no board', measured_without_board),
                           ('measured on the planted fixture', measured_on_fixture),
                           ('measured on a board that does not exist', measured_on_missing_board),
                           ('board measured under another reasoning mode', reasoning_mismatch),
                           ('a route with no comparator', drop_comparator),
                           ('an unmeasured route with no blocking command', drop_blocking)):
        broken = copy.deepcopy(document)
        mutation(next(row for row in broken['rows'] if row['route']))
        cases.append((name, check(broken, quiet=True)))

    broken = copy.deepcopy(document)
    drop_a_method(broken)
    cases.append(('a catalogue row missing from the table', check(broken, quiet=True)))

    failed = 0
    for name, code in cases:
        print(f'  {"refused" if code else "ACCEPTED (bad)"}: {name}')
        failed += 0 if code else 1
    cases_ok = check(document, quiet=True) == 0
    print(f'  {"accepted" if cases_ok else "REFUSED (bad)"}: the committed scorecard itself')
    if failed or not cases_ok:
        print(f'FAILED: {failed} mutation(s) accepted, or the committed scorecard refused')
        return 1
    print(f'all {len(cases)} mutations refused by name, committed scorecard accepted')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--check', action='store_true',
                        help='re-read the committed scorecard and run the checks that can fail')
    parser.add_argument('--prove', action='store_true',
                        help='show each check REFUSING a document that deserves it')
    args = parser.parse_args(argv)
    if args.prove:
        return prove()
    if args.check:
        return check(json.loads(DEFAULT_OUT.read_text(encoding='utf-8')))
    document = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1) + '\n', encoding='utf-8')
    summary = document['summary']
    print(f'wrote {args.out}: {summary["routes"]} routes, '
          f'{summary["measured_routes"]} measured, {summary["fixture_only_routes"]} fixture-only')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
