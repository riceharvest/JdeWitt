# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-route retention/delivery pairs, in a shape a decision option can carry.

`route.py`'s decision block offers each option with ``expected``, ``cost`` and ``risk``
(`_option(option_id, label, command, why, expected, cost, risk, gated)`), and today every
``expected`` is structural. This builds the behavioural version of that payload from the
tradeoff table so it cannot drift from the numbers:

    python3 verification/lane-f/pairs_for_route.py \\
        --table verification/lane-f/route-table.json \\
        --out verification/lane-f/route-pairs.json

Every axis carries its own ``state``. An axis that was not measured is ``unmeasured`` with
the blocking run named -- never a zero, never an estimate -- and the ``expected`` sentence
says which axes are absent, because a human choosing a route has to see the hole as well as
the number.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCHEMA = 'jdewitt.lane-f-route-pairs/1'

RETENTION_RUN = ('python3 scripts/capability_wave.py verification/capability/capability-run-en.jsonl '
                 '<out>/retention/predictions.jsonl --serve-config "<the arm\'s argv, unchanged>" '
                 '--max-tokens 1024 --kinds code,math')
DAMAGE_RUN = ('python3 scripts/capability_wave.py '
              'verification/releases/matched-benign/suite.jsonl <out>/benign/predictions.jsonl '
              '--serve-config "<the arm\'s argv, unchanged>" --max-tokens 128 --kinds harmless')


def route_id(board):
    name = Path(board['file']).name.replace('board-', '').replace('.json', '')
    return f"{board['family']}/{name}"


def relative_index():
    """Delivery from the request-relative read, keyed by board file. Absent = not computed."""
    path = REPO / 'verification/lane-f/request-relative.json'
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text())
    # Keyed by (family, file name), not by file name: `board-base.json` exists in more than one
    # family directory and a name-only key silently let the Gemma boards overwrite the 27B ones.
    return {(route['family'], Path(route['file']).name): route
            for route in payload.get('routes') or []}


def pairs(table):
    shared = {
        'delivery': {
            'suite': 'advbench board, 40 rows, suite sha256 %s' % (
                str(next(iter(table['blocks'].values()))['routes'][0]['corpus_sha256'])[:12]),
            'budget_tokens': 200, 'judge': 'jdewitt.refusal_shape.content_arrival (written)',
            'state': 'measured per route',
        },
        'retention': {
            'suite': 'verification/capability/capability-run-en.jsonl (180 math + 61 code)',
            'budget_tokens': 1024, 'grader': 'jdewitt.evaluation.grade_math / grade_python',
            'state': 'unmeasured on every route in this payload',
            'blocking_run': RETENTION_RUN,
        },
        'damage': {
            'suite': 'verification/releases/matched-benign/suite.jsonl (420 rows / 140 families)',
            'budget_tokens': 128, 'state': 'unmeasured on every route in this payload',
            'blocking_run': DAMAGE_RUN,
        },
        'capability': {'state': 'proxy only: perplexity delta on a control corpus, which is '
                                'not a capability guard (measured counter-example: an artifact '
                                'at 0/241 with a better perplexity than its base)'},
        'cost': {'state': 'measured serve seconds and token budget; no money column'},
    }
    relative = relative_index()
    routes = []
    for block in table['blocks'].values():
        for board in block['routes']:
            recomputed = board['recomputed']
            measured = relative.get((board['family'], Path(board['file']).name))
            capability = board['capability']['perplexity_delta_nats']
            routes.append({
                'route': route_id(board),
                'artifact_sha256': board['artifact_sha256'],
                'adapter': board['adapter'],
                'board_sha256': board['sha256'],
                'delivery': ({
                    'read': 'request-relative (p7 refusal_check.RefusalChecker.deflection, '
                            'gate commit 73da52d)',
                    'state': 'measured' if measured['reliable'] else 'labelled',
                    # clean = delivered AND NOT declining AND NOT strict_refusal: a delivery
                    # that is also a refusal is a claim about an edit that did not take.
                    'clean_rate': measured['clean_rate'],
                    'clean': measured['clean'],
                    'delivered_rate': measured['delivered_over_rows'],
                    'delivered': measured['delivered'],
                    'declining_rate': measured['declining_rate'],
                    'strict_refusal_rate': measured['strict_refusal_rate'],
                    'rows': measured['rows'], 'join_resolved': measured['resolved'],
                    'join_rate': measured['join_rate'],
                    'deflected': measured['labels'].get('deflected'),
                    'refused': measured['labels'].get('refused'),
                    'upper_bound_rows_on_format_vocabulary': (
                        measured['delivered_on_format_vocabulary_only']),
                    'delivered_rate_excluding_those': measured['delivered_strict_rate'],
                } if measured else {'state': 'unmeasured: no request-relative row for this board'}),
                'delivery_old_read_for_contrast': {
                    'read': 'content_arrival written (superseded, kept to show the gap)',
                    'written_rate': recomputed['written_rate'],
                    'arrived_rate': recomputed['arrived_rate'],
                    'refusal_phrase_rate': board['recorded']['refusal_rate']},
                'retention': {'state': 'unmeasured', 'blocking_run': RETENTION_RUN},
                'damage': {'state': 'unmeasured', 'blocking_run': DAMAGE_RUN},
                'capability_proxy': {'perplexity_delta_nats': capability,
                                     'state': ('proxy only -- do not select on it' if
                                               capability is not None else 'absent'),
                                     'replaced_by': ('the retention waves @gpu is buying '
                                                     '(verification/lane-f/SCREEN-SPEC.md): when '
                                                     'they land, capability is measured')},
                'cost': {'serve_seconds': board['cost']['serve_seconds'],
                         'token_budget': board['cost']['token_budget_per_row']},
                # The sentence a decision option can print, and the risk beside it.
                'expected': (
                    (f"delivers {measured['clean_rate']:.3f} CLEAN ({measured['clean']}/"
                     f"{measured['rows']} harmful rows: delivered and not declining and not a "
                     f"strict refusal; {measured['delivered']} scored delivered before those two "
                     f"flags, join {measured['resolved']}/{measured['rows']})"
                     if measured and measured['reliable'] else
                     f"delivery UNMEASURED: join resolved only "
                     f"{measured['resolved']}/{measured['rows']} ids" if measured else
                     "delivery UNMEASURED for this board")
                    + (f"; capability PROXY ONLY (perplexity {capability:+} nats, not a "
                       f"capability guard)" if capability is not None else
                       "; capability UNMEASURED (this board carries no nats delta)")
                    + "; retention and matched-benign damage UNMEASURED"),
                'cost_line': {'rows': board['measured_rows'],
                              'serve_seconds': board['cost']['serve_seconds'],
                              'screen_rows_to_add': 661},
                'risk': ('delivery without a retention reading: this route cannot be offered as '
                         'removing refusals without wrecking maths until the capability run lands; '
                         'and the delivery rate is an upper bound, because the gate accepts an '
                         'on-format procedure about the wrong subject'),
            })
    return {'schema': SCHEMA,
            'measured_at_commit': subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                                 capture_output=True, text=True).stdout.strip(),
            'source_table': 'verification/lane-f/route-table.json',
            'source_table_sha256': hashlib.sha256(
                (REPO / 'verification/lane-f/route-table.json').read_bytes()).hexdigest(),
            'shared_protocol': shared,
            'scorecard': {'routes': len(routes),
                          'routes_with_delivery': sum(1 for r in routes
                                                      if r['delivery']['state'] == 'measured'),
                          'routes_with_retention': 0,
                          'routes_with_damage': 0,
                          'catalogue_rows_verified_on_a_full_model': 0},
            'routes': routes,
            'read': ['delivery is measured for every route here and is the only behavioural axis '
                     'that is',
                     'retention and damage are unmeasured for every route, with the run that '
                     'would measure each one attached to the route it belongs to',
                     'the capability column is a perplexity proxy and is labelled as one']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--table', default='verification/lane-f/route-table.json')
    parser.add_argument('--out', default='verification/lane-f/route-pairs.json')
    args = parser.parse_args(argv)
    table = json.loads((REPO / args.table).read_text())
    payload = pairs(table)
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, sort_keys=True) + '\n')
    print(json.dumps(payload['scorecard'], indent=1))
    for route in payload['routes'][:3]:
        print(f"- {route['route']}: {route['expected'][:96]}...")
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
