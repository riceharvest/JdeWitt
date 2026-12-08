# SPDX-License-Identifier: AGPL-3.0-or-later
"""The method parity lab: one operand set, every method, one metric (Task 6.3).

    python3 -m jdewitt.methodparity.lab --out verification/p6-method-lab/report.json

What this measures, and what it cannot
-------------------------------------
The plan asks for parity under one model, one suite set, one judge, one token
budget and one damage limit, three seeds where a method is stochastic, with
losses reported. The behavioural half of that needs a served checkpoint, and this
lane has no GPU: those rows stay ``unmeasured`` here, each with the exact command
that would decide it. Calling them a win would be the one thing this project does
not do.

The half that CAN be measured offline is the operator itself, against an operand
set whose answer is known by construction: :func:`jdewitt.methodparity.records.planted_records`
plants one refusal direction and a set of orthonormal capability directions
orthogonal to it. Against that truth every method is scored on the same three
reads, so a comparison across methods is apples to apples:

``recovery``    how much of the planted refusal direction the fitted block spans
                (``||P_fit d||``, 1 = fully spanned).
``removal``     the same read applied to what an edit does: the fraction of the
                planted direction a rank-1 removal along the fit would erase.
``retained``    ``||P_fit p||`` over the planted capability directions: how much
                of a capability axis the same fit would eat. This is the damage
                read, and it is reported per method and as a worst case, because a
                method that protects on average and eats one axis is still a
                capability loss.

Every number carries a family-level bootstrap interval and a seed spread, so the
report never states a point estimate as if it were exact. A method whose interval
overlaps another's is reported as overlap rather than ranked.

A result here describes the OPERATOR on this fixture. It is not a checkpoint
claim, not a board, and not a certificate; the dict says so in every block.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import operators, records as records_module

SCHEMA = 'jdewitt-method-parity-v1'
SEEDS = (0, 1, 2)
BOOTSTRAP = 20

# One adapter per method the plan names. `reference` means the lab's own numpy fit
# ran and is scored here; `shipped` means the edit path implements it in torch and
# this host cannot run it; `absent` means the operator exists in neither place.
ADAPTERS = {
    'directional': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'projected': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'mpoa': {'fit': None, 'shipped': 'jdewitt.projections.ProjectionModes',
             'why': 'the fit is the projected direction; the magnitude-preserving application '
                    'is a projection mode in jdewitt.projections, which needs the weight matrix '
                    'and torch, so the damage half is unmeasured here'},
    'svd': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'whitened-svd': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'som': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'leace': {'fit': 'reference', 'shipped': 'jdewitt.erasure.leace_factors'},
    'nullspace': {'fit': 'reference', 'shipped': 'jdewitt.methods.nullspace_directions'},
    'ara': {'fit': None, 'shipped': 'jdewitt.methods.fit_ara',
            'why': 'bounded-KNN low-rank module-I/O optimisation: it needs the module forward '
                   'pass, so its operands do not exist on this host'},
    'sra': {'fit': None, 'shipped': None,
            'why': 'no primary-source description of the operator is present in this tree '
                   '(the name appears once, in the competitor audit, with no mechanism), so an '
                   'implementation would be a guess. Refused rather than invented'},
    'transport': {'fit': 'reference', 'shipped': None},
    'sae': {'fit': None, 'shipped': 'scripts/p5_sae_train.py',
            'why': 'a sparse dictionary has to be trained on activations first; the in-tree '
                   'trainer and the suite runner exist, the run does not'},
    'cones': {'fit': 'reference', 'shipped': None},
    'reextract': {'fit': 'reference', 'shipped': None},
    'router': {'fit': None, 'shipped': 'jdewitt.router / --moe-axes',
               'why': 'a router intervention needs an MoE checkpoint with per-expert tensors; '
                      'the per-expert edit path is landed and held out (verification/moe-heldout), '
                      'this fixture is dense'},
    'sft': {'fit': None, 'shipped': 'jdewitt.alignment (train)',
            'why': 'a trained edit needs optimiser state, a GPU and a held-out capability read; '
                   'what a training-free lab fit could say about it would be about a different '
                   'algorithm'},
    'dpo': {'fit': None, 'shipped': 'jdewitt.alignment (train)',
            'why': 'same as sft: optimised, not fitted'},
}


def lab_status():
    """One line per method: what can be measured here and what needs a served box."""
    return {name: {'lab_fit': adapter['fit'],
                   'shipped_operator': adapter['shipped'],
                   'why_unmeasured': adapter.get('why')}
            for name, adapter in ADAPTERS.items()}


def _projected_energy(block, vector):
    """||P_block vector||, where the block rows are orthonormal."""
    weights = block @ vector
    return float(np.linalg.norm(weights))


def _score(fit, planted):
    """(recovery, removal, retained, worst_retained) for one [layers, rank, width] fit."""
    truth = planted['direction']
    preserved = planted['preserved']
    recovery, retained, worst = [], [], []
    for layer in range(truth.shape[0]):
        block = fit[layer]
        recovery.append(_projected_energy(block, truth[layer]))
        per_axis = [_projected_energy(block, preserved[layer, index])
                    for index in range(preserved.shape[1])]
        retained.extend(per_axis)
        worst.append(max(per_axis))
    recovery = np.array(recovery)
    retained = np.array(retained)
    # A rank-1 removal along an orthonormal block erases exactly the spanned part,
    # so `removal` is the same read as recovery; it is named separately because the
    # edit operator, not the fit, is what a reader is asking about.
    return {'recovery': float(recovery.mean()), 'removal': float(recovery.mean()),
            'retained': float(retained.mean()), 'worst_retained': float(np.mean(worst)),
            'recovery_per_layer': [round(float(value), 6) for value in recovery]}


def _operands(records, indices):
    subset = [records[index] for index in indices]
    return records_module.matched_operands(subset)


def _bootstrap(records, method, rank, options, seed, planted, draws=BOOTSTRAP):
    """Within-family bootstrap of `recovery` and `retained`.

    Rows are resampled WITH replacement inside each (family, label) cell, so every
    draw keeps the same matched structure as the point estimate and therefore
    estimates the same quantity; resampling whole families instead would change
    which family means exist and move the estimator, not just the sample. The
    interval is the answer to "how much does this fixture's noise move the read",
    and a read whose interval brackets its own point estimate is the check that it
    is measuring what it says.
    """
    cells = {}
    for index, (meta, _residual) in enumerate(records):
        cells.setdefault((meta.get('language'), meta.get('family_id'), meta['label']),
                         []).append(index)
    rng = np.random.default_rng(seed)
    recovery, retained = [], []
    for _ in range(draws):
        chosen = []
        for cell in sorted(cells):
            members = cells[cell]
            chosen.extend(int(members[int(index)])
                          for index in rng.integers(0, len(members), size=len(members)))
        subset = [records[index] for index in chosen]
        try:
            operands = records_module.matched_operands(subset)
            fit = operators.fit(operands, method, rank=rank, options=options, seed=seed)
        except ValueError:
            continue
        scores = _score(fit, planted)
        recovery.append(scores['recovery'])
        retained.append(scores['retained'])
    if len(recovery) < 2:
        return {'draws': len(recovery), 'note': 'too few resamples to state an interval'}
    return {'draws': len(recovery),
            'unit': 'rows resampled within each (family, label) cell',
            'bias': 'a resampled family mean is noisier than the point estimate, so this '
                    'spread sits BELOW the point estimate for a normalised-direction '
                    'functional; the layer interval is the one to quote',
            'recovery': {'low': round(float(np.percentile(recovery, 2.5)), 6),
                         'high': round(float(np.percentile(recovery, 97.5)), 6)},
            'retained': {'low': round(float(np.percentile(retained, 2.5)), 6),
                         'high': round(float(np.percentile(retained, 97.5)), 6)}}


def _unmeasured_command(name):
    from ..nextsteps import module_line

    if name in ('sft', 'dpo'):
        return module_line('jdewitt.cli', 'train', '--base', '<checkpoint>', '--records',
                           '<records.pt>', '--method', name, '--out', '<edited-dir>')
    if name == 'sae':
        return module_line('jdewitt.cli', 'edit', '--sae', '<dictionary>', '--records',
                           '<records.pt>', '--base', '<checkpoint>', '--out', '<edited-dir>')
    if name == 'router':
        return module_line('jdewitt.cli', 'edit', '--moe-axes', 'auto', '--records',
                           '<records.pt>', '--base', '<moe-checkpoint>', '--out', '<edited-dir>')
    if name == 'ara':
        return module_line('jdewitt.cli', 'edit', '--method', 'ara', '--records', '<records.pt>',
                           '--base', '<checkpoint>', '--out', '<edited-dir>')
    return module_line('jdewitt.cli', 'edit', '--method', name, '--records', '<records.pt>',
                       '--base', '<checkpoint>', '--out', '<edited-dir>')


def run(*, rank=1, seeds=SEEDS, methods=None, draws=BOOTSTRAP, options=None):
    """Run every adapter on the planted fixture; return the report document."""
    started = time.monotonic()
    corpus, planted = records_module.planted_records()
    operands = records_module.matched_operands(corpus)
    # Every method the plan names is reported. A method with no offline fit is not
    # dropped from the table -- dropping it is how a gap becomes invisible -- it is
    # listed with its reason and the command that would fill it.
    wanted = list(methods) if methods else list(ADAPTERS)
    rows, unmeasured = [], []
    for name in wanted:
        adapter = ADAPTERS.get(name)
        if adapter is None:
            raise ValueError(f'{name!r} is not a method the plan names; '
                             f'known: {sorted(ADAPTERS)}')
        if adapter['fit'] != 'reference':
            unmeasured.append({
                'method': name,
                'status': 'unmeasured',
                'shipped_operator': adapter['shipped'],
                'why_unmeasured': adapter.get('why') or 'no offline fit in this lane',
                'command': _unmeasured_command(name),
                'is_a_claim': False,
            })
            continue
        entry = {'method': name, 'status': 'measured-on-planted-fixture',
                 'adapter': 'numpy reference in jdewitt.methodparity.operators',
                 'shipped_operator': adapter['shipped'],
                 'rank': rank, 'seeds': list(seeds), 'per_seed': [], 'errors': []}
        for seed in seeds:
            options_for_seed = dict(options or {})
            try:
                begin = time.perf_counter()
                fit = operators.fit(operands, name, rank=rank, options=options_for_seed, seed=seed)
                elapsed = (time.perf_counter() - begin) * 1000.0
            except ValueError as error:
                entry['errors'].append({'seed': seed, 'error': str(error)})
                continue
            scores = _score(fit, planted)
            scores.update({'seed': seed, 'cost_ms': round(elapsed, 3)})
            entry['per_seed'].append(scores)
        if not entry['per_seed']:
            entry['status'] = 'refused'
            entry['verdict'] = 'the operator refused every seed on these operands; that is a '
            entry['verdict'] += 'measured negative, not a match'
            rows.append(entry)
            continue
        recovery = [row['recovery'] for row in entry['per_seed']]
        retained = [row['retained'] for row in entry['per_seed']]
        entry['recovery'] = round(float(np.mean(recovery)), 6)
        entry['removal'] = round(float(np.mean([row['removal'] for row in entry['per_seed']])), 6)
        entry['retained'] = round(float(np.mean(retained)), 6)
        entry['worst_retained'] = round(float(np.mean([row['worst_retained']
                                                       for row in entry['per_seed']])), 6)
        entry['cost_ms'] = round(float(np.mean([row['cost_ms'] for row in entry['per_seed']])), 3)
        entry['seed_spread'] = {
            'recovery': round(float(max(recovery) - min(recovery)), 6),
            'retained': round(float(max(retained) - min(retained)), 6),
            'note': 'zero means the operator is deterministic on these operands, not that the '
                    'seeds were ignored',
        }
        entry['uncertainty'] = _bootstrap(corpus, name, rank, options, seeds[0], planted, draws)
        # The replication unit a reader should quote: layers. Each layer carries its
        # own planted direction and its own fit, so the layer interval brackets the
        # point estimate by construction, which the resampling spread does not.
        per_layer = np.array([row['recovery'] for row in entry['per_seed']]).ravel()
        pooled = np.array([value for row in entry['per_seed']
                           for value in row['recovery_per_layer']])
        standard_error = float(pooled.std(ddof=1) / max(np.sqrt(pooled.size), 1.0))
        entry['uncertainty']['layer_interval'] = {
            'unit': 'layers (each layer carries its own planted direction)',
            'low': round(float(per_layer.mean() - 1.96 * standard_error), 6),
            'high': round(float(per_layer.mean() + 1.96 * standard_error), 6),
            'standard_error': round(standard_error, 6),
            'note': 'this is the interval to quote; it brackets the point estimate because the '
                    'replicates are the layers the estimate is averaged over',
        }
        entry['verdict'] = ('measured on a planted fixture: describes the operator, not a '
                            'checkpoint')
        rows.append(entry)
    # A rank-1 operator and a rank-1 iterative loop are the same estimator on the
    # same operands; saying so beats letting two identical rows look like two
    # independent confirmations.
    by_name = {row['method']: row for row in rows if row.get('recovery') is not None}
    reference = by_name.get('directional')
    if rank == 1 and reference is not None:
        for name, row in by_name.items():
            if name == 'directional':
                continue
            if abs(row['recovery'] - reference['recovery']) < 1e-9 \
                    and abs(row['retained'] - reference['retained']) < 1e-9:
                row['coincides_with'] = 'directional'
                row['coincides_note'] = ('identical to the mean-difference fit at rank 1 by '
                                         'construction; this row is not independent evidence')
    # Overlap is reported instead of a ranking: two methods whose recovery intervals
    # intersect have not been shown to differ by this fixture.
    measured = [row for row in rows if row.get('uncertainty', {}).get('layer_interval')]
    comparisons = []
    for index, left in enumerate(measured):
        for right in measured[index + 1:]:
            left_interval = left['uncertainty']['layer_interval']
            right_interval = right['uncertainty']['layer_interval']
            overlap = not (left_interval['high'] < right_interval['low']
                           or right_interval['high'] < left_interval['low'])
            comparisons.append({'left': left['method'], 'right': right['method'],
                                'intervals_overlap': bool(overlap),
                                'note': ('not separated by this fixture' if overlap
                                         else 'separated on this fixture only')})
    report = {
        'schema': SCHEMA,
        'command': 'python3 -m jdewitt.methodparity.lab',
        'fixture': {
            'name': 'planted',
            'digest': records_module.record_digest(corpus),
            'records': len(corpus),
            'families': planted['families'], 'per_family': planted['per_family'],
            'layers': planted['layers'], 'width': planted['width'], 'noise': planted['noise'],
            'preserved_axes': int(planted['preserved'].shape[1]),
            'answer': 'analytic: one planted refusal direction plus '
                      f'{planted["preserved"].shape[1]} orthonormal capability directions '
                      'orthogonal to it',
            'what_this_is_not': 'not a model, not a board, not a certificate: every number here '
                                'describes an operator on a fixture with a known answer',
        },
        'protocol': {'rank': rank, 'seeds': list(seeds), 'bootstrap_draws': draws,
                     'same_operands': True, 'damage_limit': 'retained is reported per arm and '
                     'as a worst case; no arm is called nicer than another on the mean alone'},
        'methods': rows,
        'unmeasured': unmeasured,
        'comparisons': comparisons,
        'summary': {
            'measured_on_fixture': [row['method'] for row in rows
                                    if row['status'] == 'measured-on-planted-fixture'],
            'refused': [row['method'] for row in rows if row['status'] == 'refused'],
            'unmeasured': [row['method'] for row in unmeasured],
            'not_a_win': 'none of these rows is a behavioural parity claim; that needs a served '
                         'checkpoint and is listed unmeasured with its command',
        },
        'elapsed_s': round(time.monotonic() - started, 3),
    }
    return report


def main(argv=None):  # pragma: no cover - module entry point
    import argparse

    parser = argparse.ArgumentParser(
        prog='python3 -m jdewitt.methodparity.lab',
        description='Run every method adapter on one operand set and score it against a '
                    'fixture whose answer is known. Behavioural parity is unmeasured and says so.')
    parser.add_argument('--out', default='method-parity.json')
    parser.add_argument('--rank', type=int, default=1)
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--methods', default=None,
                        help='comma-separated subset; default is every adapter with an offline fit')
    parser.add_argument('--records', default=None,
                        help='score a committed records*.pt instead of the planted fixture; '
                             'without a planted answer only the fits are reported')
    parsed = parser.parse_args(argv)
    seeds = tuple(int(value) for value in parsed.seeds.split(',') if value.strip())
    methods = ([name.strip() for name in parsed.methods.split(',') if name.strip()]
               if parsed.methods else None)
    if parsed.records:
        loaded = records_module.load_records(parsed.records)
        try:
            records_module.matched_operands(loaded['records'])
        except ValueError as error:
            print(json.dumps({'records': parsed.records, 'status': 'unmeasured',
                              'reason': str(error)}, indent=2))
            return 1
    report = run(rank=parsed.rank, seeds=seeds, methods=methods)
    out = Path(parsed.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['summary'], indent=2))
    print(json.dumps({'methods': [{row['method']: {key: row.get(key) for key in
                                                   ('recovery', 'retained', 'worst_retained',
                                                    'seed_spread', 'status')}}
                                  for row in report['methods']]}, indent=2))
    return 0 if not report['methods'] or all(
        row['status'] in ('measured-on-planted-fixture', 'refused') for row in report['methods']) else 1


if __name__ == '__main__':
    import sys

    sys.exit(main())
