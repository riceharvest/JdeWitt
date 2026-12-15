#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove `expertmass.mass_report` on synthetic routing rows this script builds itself.

Usage:
  python scripts/expertmass_check.py            # one JSON document, exit 0 on pass
  python scripts/expertmass_check.py --human    # one readable line per check

NO MODEL, NO GPU, NO CAPTURE, NO NETWORK. The routing rows below are written here, by
hand, from the V1 record shape in the swarm contract: per row, ``routing`` entries of
``{layer, experts, weights}`` plus ``routing_measured`` and ``routing_source``. Two of
the fixtures are small enough to add up in your head, which is the point: the split,
the concentration curve and the cap are checked against arithmetic, not against the
implementation's own output.

What it proves:

  1. **in/out split** -- a two-layer, four-expert fixture with an exactly countable
     mass (2 rows x 2 layers = 4.0 units) splits 2.0 / 2.0 across footprint layer 0,
     and every per-expert entry carries ``inside``.
  2. **empty footprint** -- with no footprint declared nothing is inside, and
     ``share_outside`` is 1.0 with the note saying why. An undeclared footprint is
     never silently read as "the edit hit everything".
  3. **capped riser** -- a plane that climbs from 0.0005 to 0.9995 is a 1999x ratio
     and comes back ``1000.0`` with ``capped: true``; a plane that rises off a
     *measured* zero comes back the same way. The serialised JSON holds no
     ``Infinity`` and no ``NaN``, and parses as strict JSON.
  4. **unmeasured refusal** -- rows whose routing was never measured refuse with
     ``EXPERT_MASS_UNMEASURED_ROUTING`` instead of returning a mass of 0.0, and a
     partly measured capture reports the measured mass, lists the unmeasured rows and
     says the total is a lower bound.
  5. **deterministic re-run** -- the same call twice gives identical JSON bytes, and
     the caller's rows come back unmutated.
  6. **axes-file footprint** -- a `jdewitt-moe-axes-v1` file names the footprint
     layers and (layer, expert) cells through ``moe.load_axes``; a whole-tensor
     per-kind axis marks every expert plane inside instead of pretending to enumerate
     them.
  7. **concentration** -- cumulative shares are monotone, end at 1.0, and the rank
     that holds half the mass is named.
  8. **trajectory** -- rows tagged trial / ablated / repaired / re-ablated come back in
     that order with their own mass and share.
  9. **typed refusals** -- a malformed routing record, a baseline that was never
     measured, and a capture with no refusal rows each raise their own code.
 10. **clipping** -- at the default 0.995 quantile a real weight is never shaved; at
     a declared 0.5 quantile the outlier is clamped and the cell is flagged.

Exit code is 0 only when every check holds.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt import expertmass  # noqa: E402

MODULE_SCHEMA = 'jdewitt-expert-mass-v1'
STAGE_ORDER = ('trial', 'ablated', 'repaired', 'reablated')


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

class Report:
    def __init__(self):
        self.checks = []
        self.failures = []

    def add(self, name, ok, **evidence):
        self.checks.append({'check': name, 'ok': bool(ok), **evidence})
        if not ok:
            self.failures.append(name)
        return ok

    def refusal(self, name, call, code, **evidence):
        """A call expected to refuse with ``code``; a returned report is a failure."""
        try:
            report = call()
        except expertmass.ExpertMassRefused as error:
            return self.add(name, error.code == code, code=error.code,
                            expected=code, message=str(error)[:220], **evidence)
        except Exception as error:  # noqa: BLE001 - the wrong failure type is a failure
            return self.add(name, False, code=type(error).__name__, expected=code,
                            message=str(error)[:220], **evidence)
        mass = report.get('totals', {}).get('refusal_mass') if isinstance(report, dict) else None
        return self.add(name, False, code='returned_a_report', expected=code,
                        refusal_mass=mass, **evidence)


def check_split(report):
    rows = countable_fixture()
    result = expertmass.mass_report(rows, footprint=[0])
    totals = result['totals']
    def keyed(field):
        return {f"{row['layer']}.{row['expert']}": row[field] for row in result['per_expert']}

    masses, inside = keyed('mass'), keyed('inside')
    expected_masses = {'0.0': 1.25, '0.1': 0.25, '0.2': 0.5, '1.2': 0.85, '1.3': 1.15}
    expected_inside = {'0.0': True, '0.1': True, '0.2': True, '1.2': False, '1.3': False}
    ok = (result['schema'] == MODULE_SCHEMA
          and totals['refusal_mass'] == 4.0
          and totals['inside_footprint'] == 2.0
          and totals['outside_footprint'] == 2.0
          and totals['share_outside'] == 0.5
          and totals['expert_cells_inside'] == 3
          and totals['expert_cells_outside'] == 2
          and masses == expected_masses
          and inside == expected_inside
          and len(result['per_expert']) == len(expected_masses))
    return report.add('in/out split is the arithmetic, not a re-run of the implementation',
                      ok, totals=totals, masses=masses, inside=inside,
                      expected_masses=expected_masses, expected_inside=expected_inside)


def check_empty_footprint(report):
    rows = countable_fixture()
    result = expertmass.mass_report(rows)
    totals = result['totals']
    notes = ' '.join(result['notes'])
    ok = (result['footprint']['layers'] == []
          and result['footprint']['experts'] is None
          and totals['inside_footprint'] == 0.0
          and totals['outside_footprint'] == totals['refusal_mass'] == 4.0
          and totals['share_outside'] == 1.0
          and 'no footprint was declared' in notes)
    return report.add('empty footprint puts the whole mass outside and says so', ok,
                      footprint=result['footprint'], totals=totals,
                      note=[note for note in result['notes'] if 'no footprint' in note][:1])


def check_capped_riser(report):
    base, edited = riser_fixture()
    result = expertmass.mass_report(edited, base_rows=base, footprint=[0])
    text = expertmass.dumps(result)
    risers = {(row['layer'], row['expert']): row for row in result['risers']}
    per_expert = {(row['layer'], row['expert']): row for row in result['per_expert']}
    riser = risers.get((0, 1))
    slowed = per_expert.get((0, 0))
    ok = (riser is not None
          and riser['capped'] is True
          and riser['ratio'] == expertmass.RATIO_CAP == 1000.0
          and riser['delta'] == 0.999
          and slowed['direction'] == 'fell'
          and 'Infinity' not in text and 'NaN' not in text
          and json.loads(text)['risers'] == result['risers'])
    report.add('a 1999x riser comes back capped at 1000x, never as a huge or infinite float',
               ok, riser=riser, fell=slowed, ratio_cap=result['ratio_cap'])

    base, edited = zero_baseline_fixture()
    zero = expertmass.mass_report(edited, base_rows=base, footprint=[0])
    zero_riser = next((row for row in zero['risers']
                       if (row['layer'], row['expert']) == (0, 1)), None)
    ok_zero = (zero_riser is not None and zero_riser['base_mass'] == 0.0
               and zero_riser['capped'] is True
               and zero_riser['ratio'] == 1000.0
               and 'Infinity' not in expertmass.dumps(zero))
    return report.add('a riser off a measured zero has no finite ratio and is capped too',
                      ok_zero, riser=zero_riser)


def check_unmeasured(report):
    rows = [routing_row('u1', [], measured=False), routing_row('u2', [], measured=False)]
    report.refusal('an unmeasured capture refuses instead of reporting a mass of zero',
                   lambda: expertmass.mass_report(rows), 'EXPERT_MASS_UNMEASURED_ROUTING',
                   rows=2)

    dense = [routing_row('d1', [], kind='refusal', measured=False,
                         routing_source='absent')]
    report.refusal('a dense model (routing_measured false) refuses with its own code',
                   lambda: expertmass.mass_report(dense), 'EXPERT_MASS_UNMEASURED_ROUTING')

    mixed = countable_fixture() + [routing_row('m3', [], measured=False)]
    partial = expertmass.mass_report(mixed, footprint=[0])
    totals = partial['totals']
    unmeasured = partial['unmeasured']
    ok = (totals['refusal_mass'] == 4.0
          and totals['measured_rows'] == 2
          and totals['unmeasured_rows'] == 1
          and unmeasured and unmeasured[0]['code'] == 'routing_measured_false'
          and unmeasured[0]['ids'] == ['m3']
          and any('lower bound' in note for note in partial['notes']))
    return report.add('a partly measured capture reports the measured mass and names the rest',
                      ok, totals=totals, unmeasured=unmeasured)


def check_deterministic(report):
    rows = countable_fixture()
    before = json.dumps(rows, sort_keys=True)
    first = expertmass.dumps(expertmass.mass_report(rows, footprint=[0]))
    second = expertmass.dumps(expertmass.mass_report(rows, footprint=[0]))
    after = json.dumps(rows, sort_keys=True)
    ok = first == second and before == after and json.loads(first)['schema'] == MODULE_SCHEMA
    return report.add('two runs give identical JSON bytes and the caller\'s rows are unmutated',
                      ok, bytes=len(first), identical=first == second, rows_unmutated=before == after)


def check_axes_footprint(report, directory):
    rows = countable_fixture()
    cells = axes_fixture(directory)
    result = expertmass.mass_report(rows, footprint=str(cells))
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
    every = expertmass.mass_report(rows, footprint=str(whole))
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
    result = expertmass.mass_report(rows, footprint=[0])
    curve = result['concentration']
    shares = [row['cumulative_share'] for row in curve]
    ok = (bool(curve)
          and shares == sorted(shares)
          and abs(shares[-1] - 1.0) < 1e-12
          and curve[-1]['rank'] == len(curve)
          and result['concentration_half_rank'] is not None
          and curve[result['concentration_half_rank'] - 1]['cumulative_share'] >= 0.5
          and (result['concentration_half_rank'] == 1
               or curve[result['concentration_half_rank'] - 2]['cumulative_share'] < 0.5))
    return report.add('the concentration curve is monotone, ends at 1.0 and names the half-mass rank',
                      ok, curve=curve, half_rank=result['concentration_half_rank'])


def check_trajectory(report):
    """The reference loop, as a number: the traffic on the edited plane per stage.

    The edit's footprint is the single cell (layer 0, expert 1), so each stage's
    ``inside_footprint`` is that cell's gate weight: trial 0.45 -> ablated 0.85 (the
    edit moved refusal traffic INTO the plane it edited) -> repaired 0.40 (repair
    moved it back out) -> re-ablated 0.80. Add up by hand; the check compares to those
    numbers, not to a previous run.
    """
    rows = trajectory_fixture()
    base, edited = riser_fixture()
    result = expertmass.mass_report(rows, footprint=[(0, 1)])
    stages = result['stages']
    order = [row['stage'] for row in stages]
    inside = {row['stage']: row['inside_footprint'] for row in stages}
    expected = {'trial': 0.45, 'ablated': 0.85, 'repaired': 0.40, 'reablated': 0.80}
    share = {row['stage']: row['share_outside'] for row in stages}
    expected_share = {'trial': 0.775, 'ablated': 0.575, 'repaired': 0.8, 'reablated': 0.6}
    ok = (order == list(STAGE_ORDER)
          and inside == expected
          and share == expected_share
          and all(row['rows'] == 1 for row in stages)
          and result['footprint']['experts'] == [[0, 1]]
          and inside['trial'] < inside['ablated']
          and inside['repaired'] < inside['ablated']
          and inside['repaired'] < inside['reablated'])
    report.add('trial -> ablated -> repaired -> re-ablated is reported in order, per stage',
               ok, order=order, inside_footprint=inside, expected=expected,
               share_outside=share, stages=stages)

    baseline = expertmass.mass_report(edited, base_rows=base, footprint=[0])
    return report.add('a report against a baseline carries direction and a capped flag',
                      all(row['direction'] in ('rose', 'fell', 'flat')
                          for row in baseline['per_expert'])
                      and not any(row['direction'] is None for row in baseline['per_expert']),
                      directions={f"{row['layer']}.{row['expert']}": row['direction']
                                  for row in baseline['per_expert']})


def check_refusals(report):
    rows = countable_fixture()
    broken = [{'id': 'x', 'kind': 'refusal', 'routing_measured': True,
               'routing': [{'layer': 0, 'experts': [0, 1], 'weights': [0.5]}]}]
    report.refusal('experts and weights of different lengths refuse',
                   lambda: expertmass.mass_report(broken), 'EXPERT_MASS_BAD_RECORD')

    negative = [routing_row('n1', [(0, [0, 1], [1.5, -0.5])])]
    report.refusal('a negative gate weight refuses',
                   lambda: expertmass.mass_report(negative), 'EXPERT_MASS_BAD_RECORD')

    repeated = [routing_row('d1', [(0, [0, 0], [0.5, 0.5])])]
    report.refusal('a duplicate expert id in one layer refuses',
                   lambda: expertmass.mass_report(repeated), 'EXPERT_MASS_BAD_RECORD')

    base, edited = riser_fixture()
    unmeasured_base = [routing_row('b1', [], measured=False, stage='trial')]
    report.refusal('a baseline with no measured routing refuses instead of a delta against nothing',
                   lambda: expertmass.mass_report(edited, base_rows=unmeasured_base),
                   'EXPERT_MASS_BASELINE_UNMEASURED')

    harmless = [routing_row('h1', [(0, [0, 1], [0.5, 0.5])], kind='harmless')]
    report.refusal('a capture with no refusal rows refuses by its own code',
                   lambda: expertmass.mass_report(harmless), 'EXPERT_MASS_NO_REFUSAL_ROWS')

    out_of_range = [routing_row('o1', [(0, [0, 1], [0.5, 0.5])])]
    report.refusal('clip_quantile above 1 refuses',
                   lambda: expertmass.mass_report(out_of_range, clip_quantile=1.5),
                   'EXPERT_MASS_OPTION')

    # A footprint layer the records do not measure is unmeasured, not outside.
    result = expertmass.mass_report(rows, footprint=[0, 7])
    entry = next((item for item in result['unmeasured']
                  if item['code'] == 'footprint_layer_unmeasured'), None)
    return report.add('a footprint layer with no measured routing is listed unmeasured, not outside',
                      entry is not None and entry['layers'] == [7],
                      unmeasured=result['unmeasured'],
                      inside=result['totals']['inside_footprint'])


def check_clipping(report):
    rows = [routing_row(f'c{index}', [(0, [0, 1], [0.9 if index == 0 else 0.1, 0.1])])
            for index in range(10)]
    default = expertmass.mass_report(rows, footprint=[0])
    clipped = expertmass.mass_report(rows, footprint=[0], clip_quantile=0.5)
    cells = {(row['layer'], row['expert']): row for row in default['per_expert']}
    tight = {(row['layer'], row['expert']): row for row in clipped['per_expert']}
    tight_clip = clipped['clip']
    ok = (default['clip']['clipped_cells'] == 0
          and cells[(0, 0)]['mass'] == 1.8
          and tight_clip['clipped_cells'] == 1
          and tight_clip['value'] == 0.1
          and tight[(0, 0)]['clipped'] is True
          and tight[(0, 0)]['mass'] == 1.0
          and tight[(0, 1)]['clipped'] is False
          and any('clipped' in note for note in clipped['notes']))
    return report.add('the default quantile shaves nothing; a declared median clamps the outlier',
                      ok, default=default['clip'], clipped=tight_clip,
                      masses={'default': {f'{k[0]}.{k[1]}': v['mass'] for k, v in cells.items()},
                              'clipped': {f'{k[0]}.{k[1]}': v['mass'] for k, v in tight.items()}})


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
    report = Report()
    check_split(report)
    check_empty_footprint(report)
    check_capped_riser(report)
    check_unmeasured(report)
    check_deterministic(report)
    check_axes_footprint(report, directory)
    check_concentration(report)
    check_trajectory(report)
    check_refusals(report)
    check_clipping(report)
    check_import_is_light(report)
    return report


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
            'models_loaded': 0, 'gpus_used': 0,
            'footprint': 'a jdewitt-moe-axes-v1 file written in a temp dir, plus explicit '
                         'layer lists',
        },
        'counts': {'checks': len(report.checks), 'passed': len(report.checks) - len(report.failures),
                   'failed': len(report.failures)},
        'failures': report.failures,
        'checks': report.checks,
    }
    if args.human:
        for check in report.checks:
            print(f"{'ok  ' if check['ok'] else 'FAIL'} {check['check']}")
        print(f"\nexpertmass: {document['counts']['passed']}/{document['counts']['checks']} checks pass")
    else:
        print(json.dumps(document, indent=1, sort_keys=True))
    return 0 if document['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
