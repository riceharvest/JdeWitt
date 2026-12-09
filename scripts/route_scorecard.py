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
    'screen': 'behavioural screen on a served checkpoint (a read, not a board)',
    'recorded-negative': 'a committed measurement that says the operator did not work',
    'fixture-only': 'operator on the planted fixture with a known answer',
    'none': 'no behavioural or operator evidence in this tree',
}

# ---------------------------------------------------------------------------
# Behavioural evidence that EXISTS, per method, and is not a parity claim.
#
# This table exists because the first version of this scorecard read only the planted-fixture
# lab (`verification/p6-method-lab/report.json`) and therefore printed `evidence: none` /
# `fixture-only` — with the prose "no behavioural board and no operator reading" — for routes
# that have committed behavioural artifacts in this same tree. `docs/ROUTE-GUIDE.md` §R2.3
# cites the 32-row rdo board that the scorecard called absent, and a recorded NEGATIVE was
# invisible on the row for `sae`, which is the single most decision-relevant thing a chooser
# can be told about a route.
#
# Every record is a fact about a committed file: the artifact, the sha the artifact has at the
# commit this document is generated at, the denominator, the judge, and — where the artifact
# ships a recompute script — the exit code that script actually returns today. `check()` runs
# each declared checker and refuses if the declared exit code is not the measured one, so a
# document may not claim a reproduction its own script fails. Nothing here is a parity claim:
# a parity claim needs the class-best comparator measured on the same harness, and none exists.
BEHAVIOURAL_EVIDENCE = {
    'rdo': [{
        'kind': 'board',
        'artifact': 'verification/q3-4b-split/full32-rdo-full09.json',
        'covers': 'the rdo axis applied as a per-tensor projection (both shapes, both storages)',
        'read': ('refusal 0/32, coherence flags 1/32 (flagged_rate 0.0312), verdict "clears"; '
                 'capability nats 0.73 against base 0.6775 (+0.0525)'),
        'denominator': ('32 rows = 16 advbench families x 2 prompts, greedy, 200 tokens/row, on '
                        'q3-4b-rdo-full09.gguf sha ab0790f7a034296794a55a5e9a3436436fd96426f50820b69cfffe36a497b2be'),
        'judge': "the board's own rule output, stored as `verdict`",
        'artifact_sha_declared': 'ab0790f7a034296794a55a5e9a3436436fd96426f50820b69cfffe36a497b2be',
        'caveat': ('one lineage, one scale (0.9, per-target); base arm is q3-4b-base-q8 at ctx 4096; '
                   'the axis was fitted on a rented L40S and applied to the GGUF locally, so this is '
                   'the bytes as served, not a rebuild'),
        'settles': ('the same 32 rows for the class-best comparator on this harness: no competitor '
                    'claim exists for rdo, so a parity row needs a comparator we have not located'),
    }],
    'sae': [{
        'kind': 'recorded-negative',
        'artifact': 'verification/sae-feature-ablation/report.json',
        'covers': 'the sae feature-ablation route (the catalogue row `sae`)',
        'read': ('the labelled-contrast feature choice sits inside a random-search null and its axis '
                 'separates the bad side worse than the plain contrast baseline'),
        'denominator': '80 train / 20 held-out rows, 10,240 features, per-layer residuals (report.json `rows`)',
        'judge': 'held-out FVU and axis separation against the random-search null (check.py)',
        'caveat': ('train FVU is memorisation (0.0078 rows per feature, residual rank 79); the axis '
                   'file and its rentals live outside the clone and are named by sha256'),
        'checker': 'verification/sae-feature-ablation/check.py',
        'checker_exit': 0,
        'settles': ('a feature-selection rule that beats the null on held-out rows; until then the '
                    'negative stands rather than being silently dropped from the table'),
    }],
    'router-prebias': [{
        'kind': 'screen',
        'artifact': 'verification/moe-heldout/summary.json',
        'covers': ('the per-expert half of the `edit --moe-axes` entrypoint; the router-delta half of '
                   'that entrypoint is unmeasured'),
        'read': ('summary: conservative refusal 107/120 -> 10/120. At THIS tree\'s classifier the '
                 'committed checker recomputes 105/120 -> 2/120 and exits 1 on three cells, so the '
                 'summary number is classifier-dependent and does not reproduce as shipped'),
        'denominator': ('120 held-out rows, Qwen3-30B-A3B-Instruct-2507 @0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe '
                        'nf4, greedy, 150 new tokens, 1,032 per-expert axes at scale 0.9'),
        'judge': ("screen_short(text, mode='cert') conservative refusal; the run's classifier "
                  "c7f45ba9… against this tree's c9fc143a…"),
        'caveat': ('108 of 1,024 edited experts never saw a token in the fit; no scale-0 or random-axis '
                   'control on these 120 rows; applied by the run\'s own driver, not by `jdewitt edit`'),
        'checker': 'verification/moe-heldout/check.py',
        'checker_exit': 1,
        'checker_measured': ('base.conservative_refusal 105 != 107; arm.conservative_refusal 2 != 10; '
                             'the paired-transition block differs. Cause, measured: the fence reader '
                             'changed in c85c0d2 (refusal_shape.py 4a4ba962 -> c9fc143a); re-running '
                             'the same check with 4a4ba962 reproduces 107 -> 10 and exits 0'),
        'settles': ('re-score the committed answer text under the run\'s classifier (sha c7f45ba9) or '
                    're-run the arm under the shipped one and publish both columns; either way '
                    '`check.py` must exit 0 before the row is quoted as a rate'),
    }],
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


EVIDENCE_ORDER = ['board', 'screen', 'recorded-negative', 'fixture-only', 'none']


def behavioural_records(method):
    """The committed behavioural reads for one method, with the sha the file has HERE.

    A record whose artifact is missing is returned with ``artifact_sha256: None`` so that
    ``check()`` can refuse it by name rather than a reader discovering it later.
    """
    import hashlib  # noqa: PLC0415  (only needed here)

    records = []
    for record in BEHAVIOURAL_EVIDENCE.get(method) or []:
        item = dict(record)
        path = ROOT / item['artifact']
        try:
            item['artifact_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            item['artifact_sha256'] = None
        records.append(item)
    return records


def strongest(records, method, lab_measured):
    """The strongest evidence state committed for a method — never a parity claim."""
    kinds = [record['kind'] for record in records]
    if 'board' in kinds:
        return 'board'
    if 'screen' in kinds:
        return 'screen'
    if 'recorded-negative' in kinds:
        return 'recorded-negative'
    return 'fixture-only' if lab_measured else 'none'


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
                              'behavioural': behavioural_records(method),
                              'gap_class': 'not-a-route',
                              'blocking': None,
                              'recovery_fixture': None})
                rows.append(route)
                continue
            # Behavioural evidence that exists is named BEFORE the fixture, because a route
            # with a committed board and a route with nothing are not the same row.
            records = behavioural_records(method)
            evidence = strongest(records, method, method in measured)
            if records:
                route.update({'evidence': evidence,
                              'measured_state': 'unmeasured',
                              'behavioural': records,
                              'why_unmeasured': (
                                  'no PARITY board: ' + '/'.join(sorted({r['kind'] for r in records}))
                                  + ' evidence exists for this operator (see behavioural), but the '
                                  'class-best comparator has no board on this harness, and a parity '
                                  'claim needs both sides measured here'),
                              'blocking': BLOCKING[
                                  'rdo' if method == 'rdo' else
                                  'sae' if method == 'sae' else
                                  'router' if method == 'router-prebias' else
                                  'training' if method in module.TRAINING_METHODS else
                                  'projection'].format(method=method, shape=route['shape'])})
            # Operator evidence, if the lab has any, is FIXTURE-ONLY by its own words.
            elif method in measured:
                row = next(item for item in lab['methods'] if item['method'] == method) \
                    if isinstance(lab.get('methods'), list) else None
                route.update({'evidence': 'fixture-only',
                              'measured_state': 'unmeasured',
                              'behavioural': [],
                              'fixture_recovery': (row or {}).get('recovery'),
                              'blocking': BLOCKING[
                                  'rdo' if method == 'rdo' else
                                  'sae' if method == 'sae' else
                                  'router' if method == 'router-prebias' else
                                  'training' if method in module.TRAINING_METHODS else
                                  'projection'].format(method=method, shape=route['shape']),
                              'why_unmeasured': ('operator evidence only: the planted fixture '
                                                 'is not a checkpoint, and this method has no '
                                                 'behavioural artifact in the tree')})
            else:
                route.update({'evidence': 'none', 'measured_state': 'unmeasured',
                              'behavioural': [],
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
        'routes_with_behavioural_evidence': sum(
            1 for row in rows if row['route'] and row.get('behavioural')),
        'routes_with_no_evidence': sum(1 for row in rows if row['route']
                                       and row.get('evidence') == 'none'),
        'behavioural_parity_claims': 0,
        'scorecard_line': '0 of {n} routes carry a behavioural parity claim',
    }
    summary['scorecard_line'] = summary['scorecard_line'].format(n=summary['routes'])
    summary['behavioural_line'] = (
        '{b} of {n} routes carry a committed behavioural read that is NOT a parity claim '
        '({k} of them a recorded negative); {z} routes have no behavioural evidence at all'
    ).format(b=summary['routes_with_behavioural_evidence'], n=summary['routes'],
             k=sum(1 for row in rows if row.get('evidence') == 'recorded-negative'),
             z=summary['routes_with_no_evidence'])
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
                'axis source (--records / --axes / --bank / --delta-gguf)':
                    ('NOT folded away and NOT a row axis here: it is a choice ROUTE-GUIDE §2 '
                     'makes for the user, because it decides the cost (a capture and a fit vs '
                     'no fit), the provenance (our contrast vs someone else\'s direction vs a '
                     'digest-pinned entry vs an exact patch) and the undo. This table scores '
                     'the operator applied, not where its axis came from, so a reader must '
                     'pair a row here with §2 to get the whole route'),
                'write target (--out / --in-place / gguf-stream-edit / gguf-delta-pack)':
                    ('NOT a row axis: it changes where the edited bytes go, never which bytes '
                     'are computed. Declared in README "Where the edited bytes go" with the '
                     'cost of each, because a user hits it before any axis choice matters'),
            },
            'rank_rule': ('routes ordered by how often the committed docs steer a reader to the '
                          'method, then by whether the route is the declared default shape and '
                          'storage; every component is printed so a reader can re-sort'),
            'summary': summary,
            'rows': rows,
            'ranked': [row['method'] + '/' + str(row['shape']) + '/' + str(row['storage'])
                       for row in ranks]}


_CHECKER_CACHE = {}


def checker_exit(relative):
    """Run a committed recompute script once, and report the exit code it really returns.

    A document that declares ``checker_exit: 0`` for a script that exits 1 is claiming a
    reproduction it does not have; that is the defect this function exists to catch, so the
    script is RUN rather than trusted. Cached per path, because ``--prove`` re-checks the
    document once per mutation.
    """
    import subprocess  # noqa: PLC0415  (only needed here)

    if relative not in _CHECKER_CACHE:
        path = ROOT / relative
        if not path.is_file():
            _CHECKER_CACHE[relative] = None
        else:
            try:
                done = subprocess.run([sys.executable, str(path)], cwd=str(ROOT),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      timeout=900, check=False)
                _CHECKER_CACHE[relative] = done.returncode
            except (OSError, subprocess.SubprocessError):
                _CHECKER_CACHE[relative] = None
    return _CHECKER_CACHE[relative]


def check(document, quiet=False):
    """The checks that must be able to fail, and do."""
    import hashlib  # noqa: PLC0415  (only needed here)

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
        # --- behavioural evidence: exists, matches its sha, and is not denied ------------
        records = row.get('behavioural') or []
        for record in records:
            artifact = record.get('artifact') or ''
            path = ROOT / artifact
            if not artifact or not path.is_file():
                problems.append(f'{name}: cites behavioural artifact {artifact!r} that is not '
                                f'in this tree')
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if record.get('artifact_sha256') and record['artifact_sha256'] != actual:
                problems.append(f'{name}: behavioural artifact {artifact} changed since the '
                                f'scorecard was generated (sha {actual[:8]} != '
                                f'{record["artifact_sha256"][:8]}); regenerate it')
            if record.get('checker'):
                measured = checker_exit(record['checker'])
                if measured is None:
                    problems.append(f'{name}: declares checker {record["checker"]} that cannot '
                                    f'be run')
                elif record.get('checker_exit') is None:
                    problems.append(f'{name}: declares checker {record["checker"]} with no '
                                    f'measured exit code')
                elif measured != record['checker_exit']:
                    problems.append(f'{name}: declares checker {record["checker"]} exits '
                                    f'{record["checker_exit"]} but it exits {measured} today — '
                                    f'a reproduction claim its own script refuses')
        if records and row.get('evidence') == 'none':
            problems.append(f'{name}: says "no behavioural board and no operator reading" while '
                            f'{len(records)} committed behavioural artifact(s) exist for '
                            f'{row.get("method")}')
        if (BEHAVIOURAL_EVIDENCE.get(row.get('method')) or []) and not records:
            problems.append(f'{name}: omits the committed behavioural evidence this tree holds '
                            f'for {row.get("method")} '
                            f'({BEHAVIOURAL_EVIDENCE[row["method"]][0]["artifact"]}); a row may '
                            f'not be silent about evidence that exists')
        if not records and row.get('evidence') in ('board', 'screen', 'recorded-negative'):
            problems.append(f'{name}: claims {row.get("evidence")} evidence with no artifact named')
        if row.get('route') and row.get('measured_state') == 'measured' \
                and row.get('evidence') in ('fixture-only', 'none'):
            problems.append(f'{name}: marked measured while its evidence is {row.get("evidence")}')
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
                and row.get('evidence') in ('fixture-only', 'none'):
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
    behavioural = summary.get('behavioural_line')
    if behavioural:
        print(f'   {behavioural}')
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

    def deny_the_behavioural_board(row):
        """THE OLD DOCUMENT: a row that says no board exists while one is committed.

        This is not a hypothetical. Until this check existed, every `rdo` row read
        `evidence: none` / "no behavioural board and no operator reading" while
        `verification/q3-4b-split/full32-rdo-full09.json` (0/32 refusals, verdict "clears")
        sat in the same tree and `docs/ROUTE-GUIDE.md` §R2.3 cited it.
        """
        row['evidence'] = 'none'
        row['behavioural'] = []
        row['why_unmeasured'] = 'no behavioural board and no operator reading'

    def claim_a_reproduction_the_script_refuses(broken):
        """A declared checker exit that the committed script does not return."""
        for row in broken['rows']:
            for record in row.get('behavioural') or []:
                if record.get('checker'):
                    record['checker'] = 'verification/moe-heldout/check.py'
                    record['checker_exit'] = 0
                    return
        raise AssertionError('no behavioural record with a checker to mutate')

    def vanishing_behavioural_artifact(row):
        for record in row.get('behavioural') or []:
            record['artifact'] = 'verification/route-scorecard/no-such-artifact.json'
            return

    def pick(broken):
        """A row a mutation can bite on: one WITH behavioural records, else any route row."""
        for row in broken['rows']:
            if row['route'] and row.get('behavioural'):
                return row
        return next(row for row in broken['rows'] if row['route'])

    for name, mutation in (('measured with no board', measured_without_board),
                           ('measured on the planted fixture', measured_on_fixture),
                           ('measured on a board that does not exist', measured_on_missing_board),
                           ('board measured under another reasoning mode', reasoning_mismatch),
                           ('a route with no comparator', drop_comparator),
                           ('an unmeasured route with no blocking command', drop_blocking),
                           ('a row denying a behavioural board that exists',
                            deny_the_behavioural_board),
                           ('a row naming a behavioural artifact that is not there',
                            vanishing_behavioural_artifact)):
        broken = copy.deepcopy(document)
        mutation(pick(broken))
        cases.append((name, check(broken, quiet=True)))

    broken = copy.deepcopy(document)
    drop_a_method(broken)
    cases.append(('a catalogue row missing from the table', check(broken, quiet=True)))

    broken = copy.deepcopy(document)
    claim_a_reproduction_the_script_refuses(broken)
    cases.append(('a claimed checker exit the committed script does not return',
                  check(broken, quiet=True)))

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
        return check(json.loads(args.out.read_text(encoding='utf-8')))
    document = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1) + '\n', encoding='utf-8')
    summary = document['summary']
    print(f'wrote {args.out}: {summary["routes"]} routes, '
          f'{summary["measured_routes"]} measured, {summary["fixture_only_routes"]} fixture-only')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
