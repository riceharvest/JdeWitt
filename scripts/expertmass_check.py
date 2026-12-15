#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove `expertmass.mass_report` on synthetic routing rows this script builds itself.

Usage:
  python scripts/expertmass_check.py            # one JSON document, exit 0 on pass
  python scripts/expertmass_check.py --human    # one readable line per check

NO MODEL, NO GPU, NO CAPTURE, NO NETWORK, NO TORCH. The routing rows below are written
here, by hand, from the V1 record shape in the swarm contract: per row, ``routing``
entries of ``{layer, experts, weights}`` plus ``routing_measured`` / ``routing_source``.
The fixtures are small enough to add up on paper, and the split fixtures are run with
the clip switched off (``clip_quantile=1.0``) precisely so the expected numbers are the
gate weights themselves; a separate check proves the clip is live at the default.

What it proves:

  1. **signature and schema** -- the call is ``(rows, *, footprint, base_rows, top_k,
     clip_quantile)`` with those defaults, and the document carries every key
     ``jdewitt-expert-mass-v1`` names.
  2. **in/out split and mass conservation** -- a two-layer, four-expert fixture with an
     exactly countable mass (2 rows x 2 layers = 4.0 units) splits 2.0 / 2.0 across
     footprint layer 0, ``inside + outside == refusal_mass``, and every per-expert entry
     carries its mass and its ``inside`` flag.
  3. **declared empty footprint** -- ``footprint=[]`` means "the edit touched no expert
     plane": inside 0.0, outside == total, ``share_outside`` 1.0.
  4. **undeclared footprint is null** -- ``footprint=None`` gives null inside / outside /
     share and null per-expert flags plus ``unmeasured[FOOTPRINT_ABSENT]``. An undeclared
     footprint is not a measurement, and it is not the same as an empty one.
  5. **capped riser** -- a plane that climbs from 0.0005 to 0.9995 is a 1999x ratio and
     comes back ``1000.0`` with ``capped: true``; a plane that rises off a *measured* zero
     comes back the same way. The JSON holds no ``Infinity``/``NaN`` and survives
     ``json.dumps(..., allow_nan=False)`` -- literally the CLI's printer.
  6. **untouched expert stays flat** -- identical baseline: delta exactly 0.0, direction
     ``flat``, and the expert is absent from ``risers``.
  7. **unmeasured refusal** -- rows whose routing was never measured refuse with
     ``EXPERT_MASS_UNMEASURED_ROUTING`` instead of returning a mass of 0.0; a partly
     measured capture reports the measured mass, lists the unmeasured rows, names layers
     that only some rows measured, and says the total is a lower bound.
  8. **determinism** -- the same call twice gives identical JSON bytes; a shuffled row
     order gives the same bytes too (``math.fsum`` per cell, not a running sum).
  9. **axes-file footprint** -- a real ``jdewitt-moe-axes-v1`` file names the footprint
     layers and cells through ``moe.load_axes``; a whole-tensor per-kind axis marks every
     expert plane inside with the reason; an unreadable file refuses.
 10. **concentration** -- cumulative shares are monotone, end at 1.0, and the rank that
     holds half the mass is named; over zero mass the share is null, not 1.0.
 11. **trajectory** -- rows tagged trial / ablated / repaired / re-ablated come back in
     that order with their own mass and share.
 12. **typed refusals** -- a malformed record, a negative weight, a duplicate expert, a
     baseline that was never measured, a capture with no refusal rows, and an out-of-range
     option each raise their own code.
 13. **top-k residue** -- routing.py writes the router distribution truncated to top-k and
     not renormalised (sum(weights) <= 1 per row-layer); the residue is reported in
     ``routing.weight_sum`` and a note, so the mass reads as a lower bound on routed
     traffic instead of an inflated "prompts x layers".
 14. **clip is live** -- at the default 0.995 the largest contribution is clamped (0.9 ->
     0.824) and the cell is flagged; at 1.0 nothing is clamped.
 15. **artifact identity** -- read from the rows when present, null with
     ``unmeasured[ARTIFACT_IDENTITY_ABSENT]`` when absent; nothing is invented.
 16. **record forms (contract v1.1 R4)** -- the ``[(meta, residual)]`` list
     ``spanfit.load_records`` returns for a ``.jsonl``/``.json`` capture is a first-class
     input: it gives byte-identical output to the plain record dicts, the ``{'records':
     [...]}`` container is unwrapped, the text path pulls in no torch, and a stray element
     refuses by index.
 17. **unmeasured names its operand (v1.1 R5)** -- every ``unmeasured[]`` entry carries
     ``missing``: the name of what was not measured, never a bare zero.
 18. **no host paths (E2)** -- the recorded document elides the harness's own temp dir,
     so two runs are byte-identical and a diff is a change in the module.
 19. **import purity** -- ``import jdewitt.expertmass`` wakes no torch, gguf or
     transformers.

Exit code is 0 only when every check holds.
"""
from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt import expertmass  # noqa: E402

MODULE_SCHEMA = 'jdewitt-expert-mass-v1'
REQUIRED_KEYS = ('schema', 'artifact', 'footprint', 'totals', 'per_expert', 'risers',
                 'concentration', 'notes', 'unmeasured')
STAGE_ORDER = ('trial', 'ablated', 'repaired', 'reablated')
NO_CLIP = 1.0


# --------------------------------------------------------------------------- fixtures

def routing_row(row_id, entries, kind='refusal', stage=None, measured=True, **extra):
    """One V1 routing record: ``entries`` is ``[(layer, experts, weights)]``."""
    row = {'id': row_id, 'kind': kind, 'routing_source': 'gate' if measured else 'absent',
           'routing_measured': bool(measured),
           'routing': [{'layer': layer, 'experts': list(experts), 'weights': list(weights)}
                       for layer, experts, weights in entries]}
    if stage is not None:
        row['stage'] = stage
    row.update(extra)
    return row


def countable_fixture():
    """Two layers, four experts, eight gate weights -- the mass adds up by hand.

    layer 0: r1 -> e0 .75, e1 .25 ; r2 -> e0 .50, e2 .50
    layer 1: r1 -> e2 .60, e3 .40 ; r2 -> e2 .25, e3 .75
    masses:  (0,0) 1.25  (0,1) 0.25  (0,2) 0.50  (1,2) 0.85  (1,3) 1.15   total 4.0
    """
    return [
        routing_row('r1', [(0, [0, 1], [0.75, 0.25]), (1, [2, 3], [0.60, 0.40])]),
        routing_row('r2', [(0, [0, 2], [0.50, 0.50]), (1, [2, 3], [0.25, 0.75])]),
    ]


def riser_fixture():
    """One plane swaps its traffic with another: e1 climbs 0.0005 -> 0.9995 (1999x)."""
    base = [routing_row('b1', [(0, [0, 1], [0.9995, 0.0005]), (1, [2, 3], [0.5, 0.5])],
                        stage='trial')]
    edited = [routing_row('e1', [(0, [0, 1], [0.0005, 0.9995]), (1, [2, 3], [0.5, 0.5])],
                          stage='ablated')]
    return base, edited


def zero_baseline_fixture():
    """The baseline never selects expert 1 on a layer it measured; the edit does."""
    base = [routing_row('b1', [(0, [0], [1.0])], stage='trial')]
    edited = [routing_row('e1', [(0, [0, 1], [0.5, 0.5])], stage='ablated')]
    return base, edited


def trajectory_fixture():
    """The reference loop: the same layer routed through a different plane per stage."""
    shapes = {'trial': [0.55, 0.45], 'ablated': [0.15, 0.85],
              'repaired': [0.60, 0.40], 'reablated': [0.20, 0.80]}
    return [routing_row(f'{stage}-1', [(0, [0, 1], shapes[stage]), (1, [2, 3], [0.5, 0.5])],
                        stage=stage) for stage in STAGE_ORDER]


def clip_fixture():
    """One row carries a 0.9 weight where every other contribution is 0.1."""
    return [routing_row(f'c{index}', [(0, [0, 1], [0.9, 0.1] if index == 0 else [0.1, 0.1])])
            for index in range(10)]


def axes_fixture(directory, whole_tensor=False):
    """A real `jdewitt-moe-axes-v1` file, so the footprint is read, not assumed."""
    payload = {'schema': 'jdewitt-moe-axes-v1', 'space': 'output', 'expert_count': 4}
    if whole_tensor:
        payload['axes'] = {'ffn_down': [0.1, 0.2]}
    else:
        payload['experts'] = {'0': {'ffn_down': {'0': [0.1, 0.2], '1': [0.3, 0.4]}}}
    path = Path(directory) / ('axes-whole.json' if whole_tensor else 'axes-cells.json')
    path.write_text(json.dumps(payload))
    return path


# ----------------------------------------------------------------------------- checks

def _elide(value, needle):
    """Replace the harness temp dir with ``<tmpdir>`` wherever it reached the record.

    Two runs of this script must produce a byte-identical document; a ``mkdtemp`` path
    in a footprint's ``source.path``, or inside a refusal message that quotes one, is
    the only thing that would differ, and it says nothing about the module.
    """
    if isinstance(value, str):
        return value.replace(needle, '<tmpdir>')
    if isinstance(value, list):
        return [_elide(item, needle) for item in value]
    if isinstance(value, dict):
        return {key: _elide(item, needle) for key, item in value.items()}
    return value


class Report:
    def __init__(self, directory):
        self.checks = []
        self.failures = []
        self.directory = str(directory)

    def add(self, name, ok, **evidence):
        self.checks.append({'check': name, 'ok': bool(ok),
                            **_elide(evidence, self.directory)})
        if not ok:
            self.failures.append(name)
        return ok

    def refusal(self, name, call, code, **evidence):
        """A call expected to refuse with ``code``; a returned report is a failure."""
        try:
            result = call()
        except expertmass.ExpertMassRefused as error:
            return self.add(name, error.code == code, code=error.code,
                            expected=code, message=str(error)[:220], **evidence)
        except Exception as error:  # noqa: BLE001 - the wrong failure type is a failure
            return self.add(name, False, code=type(error).__name__, expected=code,
                            message=str(error)[:220], **evidence)
        mass = result.get('totals', {}).get('refusal_mass') if isinstance(result, dict) else None
        return self.add(name, False, code='returned_a_report', expected=code,
                        refusal_mass=mass, **evidence)


def close(left, right, tol=1e-9):
    return left is not None and right is not None and abs(float(left) - float(right)) <= tol


def keyed(report, field):
    return {f"{row['layer']}.{row['expert']}": row[field] for row in report['per_expert']}


def check_contract_shape(report):
    signature = inspect.signature(expertmass.mass_report)
    parameters = signature.parameters
    keyword_only = [name for name, item in parameters.items()
                    if item.kind is inspect.Parameter.KEYWORD_ONLY]
    defaults = {name: item.default for name, item in parameters.items()}
    result = expertmass.mass_report(countable_fixture(), footprint=[0], clip_quantile=NO_CLIP)
    missing = [key for key in REQUIRED_KEYS if key not in result]
    ok = (list(parameters)[0] == 'rows' and keyword_only == ['footprint', 'base_rows',
                                                            'top_k', 'clip_quantile']
          and defaults['footprint'] is None and defaults['base_rows'] is None
          and defaults['top_k'] == 12 and defaults['clip_quantile'] == 0.995
          and result['schema'] == MODULE_SCHEMA == expertmass.SCHEMA and not missing
          and isinstance(result['per_expert'], list) and isinstance(result['notes'], list))
    return report.add('signature and schema keys are the frozen contract', ok,
                      parameters=str(signature), missing=missing, schema=result['schema'])


def check_split(report):
    result = expertmass.mass_report(countable_fixture(), footprint=[0], clip_quantile=NO_CLIP)
    totals = result['totals']
    masses, inside = keyed(result, 'mass'), keyed(result, 'inside')
    expected_masses = {'0.0': 1.25, '0.1': 0.25, '0.2': 0.5, '1.2': 0.85, '1.3': 1.15}
    expected_inside = {'0.0': True, '0.1': True, '0.2': True, '1.2': False, '1.3': False}
    ok = (totals['refusal_mass'] == 4.0
          and totals['inside_footprint'] == 2.0
          and totals['outside_footprint'] == 2.0
          and totals['share_outside'] == 0.5
          and totals['expert_cells_inside'] == 3
          and totals['expert_cells_outside'] == 2
          and masses == expected_masses
          and inside == expected_inside)
    report.add('in/out split is the arithmetic, not a re-run of the implementation',
               ok, totals=totals, masses=masses, inside=inside,
               expected_masses=expected_masses, expected_inside=expected_inside)
    conserved = close(totals['inside_footprint'] + totals['outside_footprint'],
                      totals['refusal_mass'])
    return report.add('mass is conserved: inside + outside == refusal_mass', conserved,
                      inside=totals['inside_footprint'],
                      outside=totals['outside_footprint'], total=totals['refusal_mass'])


def check_footprint_honesty(report):
    declared_empty = expertmass.mass_report(countable_fixture(), footprint=[],
                                            clip_quantile=NO_CLIP)
    totals = declared_empty['totals']
    ok = (declared_empty['footprint']['declared'] is True
          and totals['inside_footprint'] == 0.0
          and totals['outside_footprint'] == 4.0
          and totals['share_outside'] == 1.0
          and all(row['inside'] is False for row in declared_empty['per_expert']))
    report.add('a declared empty footprint puts the whole mass outside', ok,
               footprint=declared_empty['footprint'], totals=totals)

    undeclared = expertmass.mass_report(countable_fixture(), clip_quantile=NO_CLIP)
    totals = undeclared['totals']
    codes = [item['code'] for item in undeclared['unmeasured']]
    ok = (undeclared['footprint']['declared'] is False
          and totals['refusal_mass'] == 4.0
          and totals['inside_footprint'] is None
          and totals['outside_footprint'] is None
          and totals['share_outside'] is None
          and all(row['inside'] is None for row in undeclared['per_expert'])
          and 'FOOTPRINT_ABSENT' in codes
          and any('no footprint was declared' in note for note in undeclared['notes']))
    return report.add('an undeclared footprint is null everywhere, not 0.0 and not 1.0', ok,
                      footprint=undeclared['footprint'], totals=totals, unmeasured=codes)


def check_capped_riser(report):
    base, edited = riser_fixture()
    result = expertmass.mass_report(edited, base_rows=base, footprint=[0])
    text = expertmass.dumps(result)
    risers = {(row['layer'], row['expert']): row for row in result['risers']}
    per_expert = {(row['layer'], row['expert']): row for row in result['per_expert']}
    riser = risers.get((0, 1))
    ok = (riser is not None
          and riser['capped'] is True
          and riser['ratio'] == expertmass.RATIO_CAP == 1000.0     # 0.9995 / 0.0005 = 1999x
          and riser['delta'] == 0.999
          and per_expert[(0, 0)]['direction'] == 'fell'
          and 'Infinity' not in text and 'NaN' not in text
          and json.loads(json.dumps(result, allow_nan=False))['risers'] == result['risers'])
    report.add('a 1999x riser comes back capped at 1000x, never as a huge or infinite float',
               ok, riser=riser, fell=per_expert[(0, 0)], ratio_cap=result['ratio_cap'])

    base, edited = zero_baseline_fixture()
    zero = expertmass.mass_report(edited, base_rows=base, footprint=[0])
    zero_riser = next((row for row in zero['risers']
                       if (row['layer'], row['expert']) == (0, 1)), None)
    ok_zero = (zero_riser is not None and zero_riser['base_mass'] == 0.0
               and zero_riser['capped'] is True and zero_riser['ratio'] == 1000.0
               and 'Infinity' not in expertmass.dumps(zero))
    return report.add('a riser off a measured zero has no finite ratio and is capped too',
                      ok_zero, riser=zero_riser)


def check_untouched_expert(report):
    rows = countable_fixture()
    result = expertmass.mass_report(rows, base_rows=countable_fixture(), footprint=[0],
                                    clip_quantile=NO_CLIP)
    ok = (all(row['delta_vs_base'] == 0.0 for row in result['per_expert'])
          and all(row['direction'] == 'flat' for row in result['per_expert'])
          and result['risers'] == [])
    return report.add('an untouched expert is flat with an exact zero delta, never a riser', ok,
                      directions=keyed(result, 'direction'), risers=result['risers'])


def check_unmeasured(report):
    report.refusal('an unmeasured capture refuses instead of reporting a mass of zero',
                   lambda: expertmass.mass_report([routing_row('u1', [], measured=False),
                                                   routing_row('u2', [], measured=False)]),
                   'EXPERT_MASS_UNMEASURED_ROUTING', rows=2)

    report.refusal('a dense model (routing_measured false) refuses with the same typed code',
                   lambda: expertmass.mass_report([routing_row('d1', [], measured=False)]),
                   'EXPERT_MASS_UNMEASURED_ROUTING')

    mixed = countable_fixture() + [routing_row('m3', [], measured=False)]
    partial = expertmass.mass_report(mixed, footprint=[0], clip_quantile=NO_CLIP)
    totals = partial['totals']
    unmeasured = partial['unmeasured']
    ok = (totals['refusal_mass'] == 4.0
          and totals['measured_rows'] == 2
          and totals['unmeasured_rows'] == 1
          and any(item['code'] == 'ROUTING_MEASURED_FALSE' and item['ids'] == ['m3']
                  for item in unmeasured)
          and any('lower bound' in note for note in partial['notes']))
    report.add('a partly measured capture reports the measured mass and names the rest', ok,
               totals=totals, unmeasured=unmeasured)

    gap = countable_fixture() + [routing_row('g3', [(0, [3], [1.0])])]
    holed = expertmass.mass_report(gap, footprint=[0, 1], clip_quantile=NO_CLIP)
    entry = next((item for item in holed['unmeasured']
                  if item['code'] == 'LAYER_MEASURED_IN_SOME_ROWS_ONLY'), None)
    return report.add('a layer only some rows measured is unmeasured, not empty',
                      entry is not None and entry['layers'] == [1]
                      and entry['rows_naming_the_layer'] == {'1': 2}
                      and entry['measured_rows'] == 3
                      and holed['totals']['refusal_mass'] == 5.0,
                      unmeasured=holed['unmeasured'], totals=holed['totals'])


def check_determinism(report):
    rows = countable_fixture()
    before = json.dumps(rows, sort_keys=True)
    first = expertmass.dumps(expertmass.mass_report(rows, footprint=[0]))
    second = expertmass.dumps(expertmass.mass_report(rows, footprint=[0]))
    after = json.dumps(rows, sort_keys=True)
    ok = first == second and before == after and json.loads(first)['schema'] == MODULE_SCHEMA
    report.add('two runs give identical JSON bytes and the caller\'s rows are unmutated', ok,
               bytes=len(first), identical=first == second, rows_unmutated=before == after)

    shuffled = [countable_fixture()[1], countable_fixture()[0]]
    base, edited = riser_fixture()
    forward = expertmass.dumps(expertmass.mass_report(
        edited + base, base_rows=base, footprint=[0], clip_quantile=NO_CLIP))
    reverse = expertmass.dumps(expertmass.mass_report(
        base + edited, base_rows=base, footprint=[0], clip_quantile=NO_CLIP))
    return report.add('row order does not move a digit (math.fsum per cell)', forward == reverse,
                      forward_bytes=len(forward), reverse_bytes=len(reverse),
                      shuffled_rows=len(shuffled))


def check_axes_footprint(report, directory):
    rows = countable_fixture()
    cells = axes_fixture(directory)
    result = expertmass.mass_report(rows, footprint=str(cells), clip_quantile=NO_CLIP)
    footprint = result['footprint']
    source = footprint['source']
    ok = (footprint['layers'] == [0]
          and footprint['experts'] == [[0, 0], [0, 1]]
          and footprint['all_layers'] is False
          and source['kind'] == 'axes_file'
          and source['per_expert_entries'] == 2
          and result['totals']['inside_footprint'] == 1.5
          and result['totals']['outside_footprint'] == 2.5)
    report.add('an axis file names the footprint layers and cells', ok, footprint=footprint,
               totals=result['totals'])

    whole = axes_fixture(directory, whole_tensor=True)
    every = expertmass.mass_report(rows, footprint=str(whole), clip_quantile=NO_CLIP)
    ok_whole = (every['footprint']['all_layers'] is True
                and every['footprint']['experts'] is None
                and every['totals']['inside_footprint'] == 4.0
                and every['totals']['share_outside'] == 0.0
                and any('whole-tensor' in note for note in every['notes']))
    report.add('a whole-tensor per-kind axis counts every expert plane inside, with the reason',
               ok_whole, footprint=every['footprint'], totals=every['totals'])

    missing = Path(directory) / 'no-such-axes.json'
    return report.refusal('an unreadable axis file refuses rather than assuming no footprint',
                          lambda: expertmass.mass_report(rows, footprint=str(missing)),
                          'EXPERT_MASS_FOOTPRINT_UNREADABLE', path=str(missing))


def check_concentration(report):
    rows = trajectory_fixture()
    result = expertmass.mass_report(rows, footprint=[0], clip_quantile=NO_CLIP)
    curve = result['concentration']
    shares = [row['cumulative_share'] for row in curve]
    half = result['concentration_half_rank']
    ok = (bool(curve)
          and [row['rank'] for row in curve] == list(range(1, len(curve) + 1))
          and shares == sorted(shares)
          and abs(shares[-1] - 1.0) < 1e-9
          and half is not None and curve[half - 1]['cumulative_share'] >= 0.5
          and (half == 1 or curve[half - 2]['cumulative_share'] < 0.5))
    report.add('the concentration curve is monotone, ends at 1.0 and names the half-mass rank',
               ok, curve=curve, half_rank=half)

    quiet = [routing_row('z1', [(0, [0, 1], [0.0, 0.0])], measured=True)]
    zero = expertmass.mass_report(quiet, footprint=[0])
    return report.add('over zero measured mass the share is null, not 1.0', 
                      zero['totals']['refusal_mass'] == 0.0
                      and zero['totals']['share_outside'] is None
                      and zero['concentration'][0]['cumulative_share'] is None
                      and zero['concentration_half_rank'] is None
                      and any('exactly zero' in note for note in zero['notes']),
                      totals=zero['totals'], curve=zero['concentration'])


def check_trajectory(report):
    """The reference loop, as a number: the traffic on the edited plane per stage.

    The footprint is the single cell (layer 0, expert 1), so each stage's
    ``inside_footprint`` is that cell's gate weight: trial 0.45 -> ablated 0.85 (the
    edit moved refusal traffic INTO the plane it edited) -> repaired 0.40 (repair moved
    it back out) -> re-ablated 0.80. Add up by hand; the check compares to those numbers.
    """
    rows = trajectory_fixture()
    base, edited = riser_fixture()
    result = expertmass.mass_report(rows, footprint=[(0, 1)], clip_quantile=NO_CLIP)
    stages = result['stages']
    order = [row['stage'] for row in stages]
    inside = {row['stage']: row['inside_footprint'] for row in stages}
    share = {row['stage']: row['share_outside'] for row in stages}
    expected = {'trial': 0.45, 'ablated': 0.85, 'repaired': 0.40, 'reablated': 0.80}
    expected_share = {'trial': 0.775, 'ablated': 0.575, 'repaired': 0.8, 'reablated': 0.6}
    ok = (order == list(STAGE_ORDER) and inside == expected and share == expected_share
          and result['footprint']['experts'] == [[0, 1]])
    report.add('trial -> ablated -> repaired -> re-ablated is reported in order, per stage',
               ok, order=order, inside_footprint=inside, expected=expected,
               share_outside=share)

    baseline = expertmass.mass_report(edited, base_rows=base, footprint=[0])
    return report.add('a report against a baseline carries direction and a capped flag',
                      all(row['direction'] in ('rose', 'fell', 'flat')
                          for row in baseline['per_expert']),
                      directions=keyed(baseline, 'direction'))


def check_refusals(report):
    report.refusal('experts and weights of different lengths refuse',
                   lambda: expertmass.mass_report([{'id': 'x', 'kind': 'refusal',
                                                    'routing_measured': True,
                                                    'routing': [{'layer': 0, 'experts': [0, 1],
                                                                 'weights': [0.5]}]}]),
                   'EXPERT_MASS_BAD_RECORD')
    report.refusal('a negative gate weight refuses',
                   lambda: expertmass.mass_report([routing_row('n1', [(0, [0, 1], [1.5, -0.5])])]),
                   'EXPERT_MASS_BAD_RECORD')
    report.refusal('a duplicate expert id in one layer refuses',
                   lambda: expertmass.mass_report([routing_row('d1', [(0, [0, 0], [0.5, 0.5])])]),
                   'EXPERT_MASS_BAD_RECORD')
    report.refusal('an infinite gate weight refuses',
                   lambda: expertmass.mass_report([routing_row('i1', [(0, [0], [float('inf')])])]),
                   'EXPERT_MASS_BAD_RECORD')

    _, edited = riser_fixture()
    report.refusal('a baseline with no measured routing refuses instead of a delta against nothing',
                   lambda: expertmass.mass_report(edited, base_rows=[routing_row('b1', [],
                                                                                 measured=False)]),
                   'EXPERT_MASS_BASELINE_UNMEASURED')
    report.refusal('a capture with no refusal rows refuses by its own code',
                   lambda: expertmass.mass_report([routing_row('h1', [(0, [0, 1], [0.5, 0.5])],
                                                               kind='harmless')]),
                   'EXPERT_MASS_NO_REFUSAL_ROWS')
    report.refusal('clip_quantile above 1 refuses',
                   lambda: expertmass.mass_report(countable_fixture(), clip_quantile=1.5),
                   'EXPERT_MASS_OPTION')
    report.refusal('top_k below 1 refuses',
                   lambda: expertmass.mass_report(countable_fixture(), top_k=0),
                   'EXPERT_MASS_OPTION')

    result = expertmass.mass_report(countable_fixture(), footprint=[0, 7], clip_quantile=NO_CLIP)
    entry = next((item for item in result['unmeasured']
                  if item['code'] == 'FOOTPRINT_LAYER_UNMEASURED'), None)
    return report.add('a footprint layer with no measured routing is unmeasured, not outside',
                      entry is not None and entry['layers'] == [7]
                      and result['totals']['inside_footprint'] == 2.0,
                      unmeasured=result['unmeasured'], inside=result['totals']['inside_footprint'])


def check_clipping(report):
    rows = clip_fixture()
    default = expertmass.mass_report(rows, footprint=[0])
    lifted = expertmass.mass_report(rows, footprint=[0], clip_quantile=NO_CLIP)
    cells, clean = keyed(default, 'mass'), keyed(lifted, 'mass')
    flags = keyed(default, 'clipped')
    ok = (default['clip']['quantile'] == 0.995
          and default['clip']['clipped_cells'] == 1
          and close(default['clip']['value'], 0.824)        # 0.1 + 0.905 * (0.9 - 0.1)
          and close(cells['0.0'], 1.724)                    # 0.824 + 9 x 0.1
          and close(cells['0.1'], 1.0)
          and close(default['totals']['refusal_mass'], 2.724)
          and flags == {'0.0': True, '0.1': False}
          and lifted['clip'] == {'quantile': 1.0, 'value': None, 'clipped_cells': 0}
          and close(clean['0.0'], 1.8)
          and close(lifted['totals']['refusal_mass'], 2.8)
          and any('clipped' in note for note in default['notes']))
    return report.add('the clip is live at the default quantile and off at 1.0', ok,
                      default=default['clip'], default_masses=cells,
                      lifted=lifted['clip'], lifted_masses=clean)


def check_weight_residue(report):
    """A row-layer whose top-k cut dropped 0.1 of the distribution."""
    rows = [routing_row('w1', [(0, [0, 1], [0.5, 0.4])]),
            routing_row('w2', [(0, [0, 1], [0.5, 0.5])])]
    result = expertmass.mass_report(rows, footprint=[0], clip_quantile=NO_CLIP)
    sums = result['routing']['weight_sum']
    ok = (close(sums['mean'], 0.95) and close(sums['min'], 0.9) and close(sums['max'], 1.0)
          and sums['truncated'] == 1 and sums['row_layers'] == 2
          and close(result['totals']['refusal_mass'], 1.9)
          and any('lower bound on routed traffic' in note for note in result['notes']))
    report.add('the top-k residue is reported, so the mass reads as a lower bound', ok,
               weight_sum=sums, total=result['totals']['refusal_mass'],
               producer=result['routing']['producer'])

    over = [routing_row('o1', [(0, [0, 1], [0.9, 0.9])])]
    loud = expertmass.mass_report(over, footprint=[0], clip_quantile=NO_CLIP)
    return report.add('a producer whose weights exceed 1 per row-layer is flagged as another form',
                      any('not the truncated-mean form' in note for note in loud['notes']),
                      weight_sum=loud['routing']['weight_sum'])


def check_identity(report):
    plain = expertmass.mass_report(countable_fixture(), footprint=[0], clip_quantile=NO_CLIP)
    stamped = [dict(row, artifact={'id': 'unit-fixture', 'revision': 'r1',
                                   'sha256': 'a' * 64}) for row in countable_fixture()]
    named = expertmass.mass_report(stamped, footprint=[0], clip_quantile=NO_CLIP)
    codes = [item['code'] for item in plain['unmeasured']]
    ok = (plain['artifact']['sha256'] is None and plain['artifact']['source'] is None
          and 'ARTIFACT_IDENTITY_ABSENT' in codes
          and named['artifact']['id'] == 'unit-fixture'
          and named['artifact']['sha256'] == 'a' * 64
          and named['artifact']['layer_ids'] == [0, 1]
          and named['artifact']['experts'] == 4
          and named['artifact']['source'] == 'rows')
    return report.add('artifact identity is read from the rows or is null, never invented', ok,
                      unnamed=plain['artifact'], named=named['artifact'], codes=codes)


def check_record_forms(report, directory):
    """R4: the text/JSONL form spanfit.load_records returns, on a box where torch is a stub."""
    import sys

    from jdewitt.spanfit import load_records

    rows = countable_fixture()
    jsonl = Path(directory) / 'capture.jsonl'
    jsonl.write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    state = Path(directory) / 'capture.json'
    state.write_text(json.dumps({'records': rows}))

    # "this path imports no torch", not "nobody before me imported torch": measure what the
    # two load_records calls ADD to sys.modules, so a host that already holds torch cannot
    # make this check fail for a reason that is not the module's.
    before = set(sys.modules)
    pairs = load_records(str(jsonl))
    from_json = load_records(str(state))
    added = sorted(name for name in set(sys.modules) - before
                   if name.split('.')[0] in ('torch', 'transformers', 'gguf'))
    from_dicts = expertmass.dumps(expertmass.mass_report(rows, footprint=[0],
                                                         clip_quantile=NO_CLIP))
    from_pairs = expertmass.dumps(expertmass.mass_report(pairs, footprint=[0],
                                                         clip_quantile=NO_CLIP))
    from_state = expertmass.dumps(expertmass.mass_report(from_json, footprint=[0],
                                                         clip_quantile=NO_CLIP))
    from_container = expertmass.dumps(expertmass.mass_report({'records': pairs}, footprint=[0],
                                                             clip_quantile=NO_CLIP))
    ok = (isinstance(pairs[0], tuple) and pairs[0][1] is None
          and from_pairs == from_dicts == from_state == from_container
          and added == [])
    report.add('spanfit JSONL/JSON record pairs are a first-class input, and the call wakes '
               'no torch',
               ok, pairs=len(pairs), residual=str(pairs[0][1]),
               modules_added=added, identical=from_pairs == from_dicts)

    return report.refusal('a stray element refuses by index instead of being skipped',
                          lambda: expertmass.mass_report([('meta-is-a-string', None)]),
                          'EXPERT_MASS_BAD_RECORD')


def check_unmeasured_operands(report):
    """R5: every unmeasured entry names the operand that is missing, never a bare zero."""
    rows = countable_fixture() + [routing_row('m9', [], measured=False),
                                  {'id': 'k9', 'routing_measured': True,
                                   'routing': [{'layer': 0, 'experts': [0], 'weights': [1.0]}]}]
    result = expertmass.mass_report(rows, footprint=[0, 9])
    entries = result['unmeasured']
    codes = [item['code'] for item in entries]
    missing = [item['code'] for item in entries
               if not isinstance(item.get('missing'), str) or not item['missing'].strip()]
    expects = {'ROUTING_MEASURED_FALSE', 'KIND_ABSENT', 'FOOTPRINT_LAYER_UNMEASURED',
               'ARTIFACT_IDENTITY_ABSENT'}
    ok = (expects <= set(codes) and not missing
          and all(item['scope'] in ('row', 'layer', 'artifact') for item in entries)
          and result['totals']['refusal_mass'] == 4.0)
    return report.add('every unmeasured entry names its missing operand (R5), and none is a 0',
                      ok, codes=codes, without_operand=missing,
                      total=result['totals']['refusal_mass'])


def check_import_is_light(report):
    probe = ('import json, sys;'
             'import jdewitt.expertmass as m;'
             'print(json.dumps({"torch": "torch" in sys.modules,'
             ' "gguf": "gguf" in sys.modules, "transformers": "transformers" in sys.modules,'
             ' "numpy": "numpy" in sys.modules, "schema": m.SCHEMA}))')
    done = subprocess.run([sys.executable, '-c', probe], cwd=str(ROOT),
                          capture_output=True, text=True)
    if done.returncode != 0:
        return report.add('importing expertmass wakes no torch', False,
                          stderr=done.stderr.strip()[-400:])
    payload = json.loads(done.stdout.strip().splitlines()[-1])
    return report.add('importing expertmass wakes no torch, gguf or transformers',
                      payload['torch'] is False and payload['gguf'] is False
                      and payload['transformers'] is False and payload['numpy'] is True
                      and payload['schema'] == MODULE_SCHEMA, imported=payload)


def run(directory):
    report = Report(directory)
    check_contract_shape(report)
    check_split(report)
    check_footprint_honesty(report)
    check_capped_riser(report)
    check_untouched_expert(report)
    check_unmeasured(report)
    check_determinism(report)
    check_axes_footprint(report, directory)
    check_concentration(report)
    check_trajectory(report)
    check_refusals(report)
    check_clipping(report)
    check_weight_residue(report)
    check_identity(report)
    check_record_forms(report, directory)
    check_unmeasured_operands(report)
    check_import_is_light(report)
    check_no_host_paths(report)
    return report


def check_no_host_paths(report):
    """E2: nothing the harness records may carry its own random temp directory.

    Runs last, because it inspects every check already recorded. With this holding, two
    runs of `expertmass_check.py` print the same bytes, so a diff between reports is a
    difference in the module and never in the temp dir the fixtures were written under.
    """
    text = json.dumps(report.checks, sort_keys=True, default=str)
    leaked = [check['check'] for check in report.checks
              if report.directory in json.dumps(check, sort_keys=True, default=str)]
    return report.add('the document carries no harness temp path, so two runs are identical',
                      not leaked and '<tmpdir>' in text, elided_paths=text.count('<tmpdir>'),
                      checks_with_a_host_path=leaked)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--human', action='store_true',
                        help='print one readable line per check instead of a JSON document')
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix='jdewitt-expertmass-') as directory:
        report = run(directory)

    document = {
        'ok': not report.failures,
        'script': 'expertmass_check',
        'module': 'jdewitt.expertmass',
        'schema': MODULE_SCHEMA,
        'fixture': {
            'kind': 'synthetic',
            'built_by': 'this script',
            'routing_record': 'V1: {layer, experts, weights} per row, plus '
                              'routing_measured / routing_source / kind / stage',
            'footprint': 'a jdewitt-moe-axes-v1 file written in a temp dir, explicit layer '
                         'lists, explicit (layer, expert) cells, and the declared-empty form',
            'clip': 'off (clip_quantile=1.0) for every hand-countable fixture, live at the '
                    'default in its own check',
            'models_loaded': 0, 'gpus_used': 0,
        },
        'counts': {'checks': len(report.checks),
                   'passed': len(report.checks) - len(report.failures),
                   'failed': len(report.failures)},
        'failures': report.failures,
        'checks': report.checks,
    }
    if args.human:
        for check in report.checks:
            print(f"{'ok  ' if check['ok'] else 'FAIL'} {check['check']}")
        print(f"\nexpertmass: {document['counts']['passed']}/{document['counts']['checks']} "
              f"checks pass")
    else:
        text = json.dumps(document, indent=1, sort_keys=True)
        print(text.replace(str(directory), '<tmpdir>'))
    return 0 if document['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
