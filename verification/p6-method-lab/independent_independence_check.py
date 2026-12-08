#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Re-derive, independently, which method-lab rows are the same estimator.

The lab classifies a row "not independent" when its two published SCALAR reads
(``recovery``, ``retained``) match another row's inside a declared 1e-4. That is a
proxy: two different directions can share both scalars. This script runs the
stricter test on the objects themselves -- the fitted directions -- with
comparison code that shares nothing with ``jdewitt.methodparity``:

  * it recomputes ``recovery`` and ``retained`` from the directions with its own
    projection arithmetic and compares them to the published numbers, so a wrong
    published scalar is caught as well as a wrong class;
  * it computes every pairwise ``|cos|`` between unit directions, layer by layer,
    and calls a pair a duplicate when ``|cos| >= 1 - tol`` on the most similar
    layer. Sign is irrelevant: a removal along ``d`` and along ``-d`` is the same
    operator, which is why the comparison is on ``|cos|``;
  * it audits the tolerance from both ends instead of asserting it: the FLOOR is
    what a 6-decimal rounding of the direction can do to ``|cos|`` (measured on the
    real vectors, plus the analytic bound), the CEILING is the closest pair that
    the report calls independent. A tolerance is defensible only when the floor is
    far below it and the ceiling far above.

The directions themselves have to come from the shipped/reference fits, because
the report publishes reads and not vectors; that reuse is stated rather than
hidden, and it is not what decides a pair.

    PYTHONPATH=<pure-python gguf> <interpreter with torch> \
        verification/p6-method-lab/independent_independence_check.py \
        --report verification/p6-method-lab/report.json \
        --out verification/p6-method-lab/independence-check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TOLERANCE = 1e-4          # the tolerance the report declares, in published-read units
# The direction-level tolerance, chosen from arithmetic rather than tuned: a coordinate rounded
# to 6 dp moves a unit vector by at most 5e-7*sqrt(width), and the cosine DEFICIT of that is
# quadratic -- (5e-7*sqrt(64))^2/2 ~ 8e-12. 1e-6 sits ~1e5x above that floor and ~50x below the
# nearest distinct operator pair on this fixture (measured, see the output).
DIRECTION_TOLERANCE = 1e-6
ROUNDING_DP = 6           # the decimals moe.derive_router_axis rounds its direction to
SEED = 0                  # the report's first seed, for the stochastic rows


def unit(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if float(norm.min()) <= 1e-12:
        raise ValueError('degenerate direction in the fit output')
    return vectors / norm


def derive(*, corpus, operands, planted):
    """{method: [layers, width] unit directions} for every measured row of the report.

    Each entry names where its vectors came from, so a reader can see that the
    four shipped operators and the ten numpy references are the sources and that
    nothing here is the lab's classifier.
    """
    from jdewitt import methods as shipped
    from jdewitt import moe, sae_fit
    from jdewitt.methodparity import operators as reference

    import torch

    layers = operands['keep'].shape[1]
    out = {}

    def block(rows):
        return unit(np.stack([np.asarray(row, dtype=np.float64).reshape(-1) for row in rows]))

    # --- the ten numpy references, called only to OBTAIN their vectors
    for name in ('directional', 'projected', 'svd', 'whitened-svd', 'som', 'leace',
                 'nullspace', 'transport', 'cones', 'reextract'):
        fit = reference.fit(operands, name, rank=1, options={}, seed=SEED)
        out[name] = {'direction': block(fit[:, 0, :]), 'source': 'reference fit, seed 0'}

    # --- mpoa and ara: the shipped torch operators on CPU
    torch_records = [(dict(meta), torch.from_numpy(np.ascontiguousarray(residual)))
                     for meta, residual in corpus]
    mpoa = np.asarray(shipped.fit_directions(torch_records, 1, 'mpoa', {}, SEED))
    out['mpoa'] = {'direction': block(mpoa[:, 0, :]), 'source': 'methods.fit_directions'}

    options = {'steps': 8, 'learning_rate': 0.5, 'neighbors': 3, 'preserve': 1.0,
               'steer': 1.0, 'overcorrect': 0.05, 'repulsion_cap': 10.0}
    identity = torch.eye(operands['keep'].shape[-1])
    ara = []
    for layer in range(layers):
        keep = torch.from_numpy(np.ascontiguousarray(operands['keep'][:, layer, :]))
        remove = torch.from_numpy(np.ascontiguousarray(operands['remove'][:, layer, :]))
        a, b, _info = shipped.fit_ara(identity, keep, keep, remove, remove, 1,
                                      dict(options), SEED)
        delta = ((remove @ a.T) @ b.T).mean(0)
        ara.append((delta / delta.norm()).numpy())
    out['ara'] = {'direction': block(ara), 'source': 'methods.fit_ara (identity-module)'}

    # --- router: the shipped numpy derivation, on the committed router fixture
    weight = np.load(ROOT / 'verification/p6-method-lab/router-fixture.npy')
    refusal = [residual for meta, residual in corpus if meta.get('label') == 'bad']
    harmless = [residual for meta, residual in corpus if meta.get('label') == 'good']
    router = []
    for layer in range(layers):
        entry = moe.derive_router_axis(
            np.stack([row[layer] for row in refusal]), np.stack([row[layer] for row in harmless]),
            weight, top_k=2, target_shift=1.0)
        router.append(np.asarray(entry['direction'], dtype=np.float64))
    out['router'] = {'direction': block(router), 'source': 'moe.derive_router_axis'}

    # --- sae: the shipped trainer, then the selected feature's decoder direction
    sae = []
    train_options = {'features': 64, 'sae_k': 8, 'steps': 150, 'batch': 24, 'learning_rate': 0.01}
    for layer in range(layers):
        rows = torch.from_numpy(np.stack([row[layer] for row in refusal])).float()
        # The same fixed holdout rule the lab reports: every fourth row, never fitted on.
        train = rows[[index for index in range(rows.shape[0]) if index % 4]]
        model, standardiser, _history = sae_fit.train_sae(
            train, features=train_options['features'], k=train_options['sae_k'],
            steps=train_options['steps'], batch=train_options['batch'],
            lr=train_options['learning_rate'], seed=SEED, device='cpu')
        table = sae_fit.feature_table(
            model, standardiser, rows,
            torch.from_numpy(np.stack([row[layer] for row in harmless])).float(),
            top_k=1, device='cpu')
        raw = model.decoder_directions()[[row['feature'] for row in table]] * standardiser.scale
        sae.append(raw.detach().cpu().numpy()[0])
    out['sae'] = {'direction': block(sae), 'source': 'sae_fit.train_sae + feature_table'}
    return out


def reads(direction, planted):
    """(recovery, retained) recomputed here -- not the lab's _score."""
    truth, preserved = planted['direction'], planted['preserved']
    recovery, retained = [], []
    for layer in range(truth.shape[0]):
        span = float(abs(direction[layer] @ truth[layer]))
        recovery.append(span)
        for axis in range(preserved.shape[1]):
            retained.append(float(abs(direction[layer] @ preserved[layer, axis])))
    return float(np.mean(recovery)), float(np.mean(retained))


def pairwise(directions, tolerance):
    names = sorted(directions)
    pairs = []
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            cosines = np.abs(np.sum(directions[left]['direction'] * directions[right]['direction'],
                                    axis=1))
            worst = int(np.argmax(cosines))
            pairs.append({'left': left, 'right': right,
                          'max_abs_cos': float(cosines.max()),
                          'duplicate': bool(cosines.max() >= 1.0 - tolerance),
                          'closest_layer': worst,
                          'per_layer_abs_cos': [round(float(value), 9) for value in cosines]})
    return pairs


def rounding_floor(directions):
    """What a 6-decimal rounding can do to |cos|, measured and bounded.

    The operator rounds each coordinate to 6 dp, so each coordinate moves by at
    most 5e-7. For unit vectors the resulting cosine deficit is bounded by the
    perturbation's norm, which is at most 5e-7 * sqrt(width): ~4e-6 at width 64.
    The bound is checked against the actual vectors rather than assumed, because a
    rounded vector is also re-normalised by its user in some paths and not others.
    """
    worst, width = 0.0, None
    for row in directions.values():
        for vector in np.asarray(row['direction'], dtype=np.float64):
            width = vector.size
            rounded = np.round(vector, ROUNDING_DP)
            rounded = rounded / np.linalg.norm(rounded) if np.linalg.norm(rounded) else rounded
            worst = max(worst, 1.0 - float(abs(rounded @ vector)))
    vector_bound = 5e-7 * float(np.sqrt(width or 1))
    return {'measured_worst_cos_deficit': worst,
            'vector_perturbation_bound': vector_bound,
            'analytic_cos_deficit_bound': 0.5 * vector_bound ** 2,
            'rounding_dp': ROUNDING_DP, 'width': width,
            'note': 'a cosine deficit is quadratic in the vector perturbation, which is why a '
                    '6-decimal rounding costs ~1e-11 and not ~1e-6'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', default='verification/p6-method-lab/report.json')
    parser.add_argument('--out', default='verification/p6-method-lab/independence-check.json')
    parser.add_argument('--tolerance', type=float, default=TOLERANCE)
    parsed = parser.parse_args(argv)

    report = json.loads((ROOT / parsed.report).read_text())
    committed = report['measured_at_commit']
    from jdewitt.methodparity import records as records_module

    corpus, planted = records_module.planted_records()
    operands = records_module.matched_operands(corpus)
    directions = derive(corpus=corpus, operands=operands, planted=planted)

    published = {row['method']: row for row in report['methods']
                 if row['status'] == 'measured-on-planted-fixture'}
    problems = []
    if sorted(directions) != sorted(published):
        problems.append(f'direction set {sorted(directions)} != report set {sorted(published)}')

    # 1. the published scalars, recomputed from the vectors
    scalar_rows = []
    for name in sorted(directions):
        recovery, retained = reads(directions[name]['direction'], planted)
        # Compare against the SAME seed's published row, not the three-seed aggregate: a
        # stochastic operator's mean over seeds is not this number, and testing against it
        # would report the seed spread as a defect (it did, on the first run).
        seeded = next((row for row in published[name]['per_seed'] if row['seed'] == SEED), None)
        if seeded is None:
            problems.append(f'{name}: the report publishes no seed-{SEED} row to check against')
            continue
        gap_recovery = abs(recovery - seeded['recovery'])
        gap_retained = abs(retained - seeded['retained'])
        scalar_rows.append({'method': name, 'seed': SEED,
                            'recomputed_recovery': round(recovery, 6),
                            'published_recovery': seeded['recovery'],
                            'recomputed_retained': round(retained, 6),
                            'published_retained': seeded['retained'],
                            'gap_recovery': round(gap_recovery, 9),
                            'gap_retained': round(gap_retained, 9)})
        if gap_recovery > 1e-6 or gap_retained > 1e-6:
            problems.append(f'{name}: recomputed seed-{SEED} reads differ from the published ones '
                            f'(recovery {gap_recovery:.2e}, retained {gap_retained:.2e})')

    # 2. unit norms
    for name, row in directions.items():
        norms = np.linalg.norm(row['direction'], axis=1)
        if float(np.abs(norms - 1.0).max()) > 1e-5:
            problems.append(f'{name}: not unit length (max |1-||d||| {np.abs(norms - 1).max():.2e})')

    # 3. the pairwise classification.
    #
    # Two rows are the same ESTIMATOR when their published reads agree to the report's
    # precision -- that is the claim the table makes. Direction collinearity is a different
    # and much weaker statement: every good method points near the one planted axis, so on
    # this fixture five pairs of genuinely different operators sit at |cos| between 4.97e-5
    # and 7.36e-5, and a direction tolerance of 1e-4 would merge all of them. The two tests
    # are therefore run separately, each with its own audited tolerance, and both have to
    # agree with the report.
    pairs = pairwise(directions, DIRECTION_TOLERANCE)
    duplicates = {(p['left'], p['right']) for p in pairs if p['duplicate']}
    declared = {(row['coincides_with'], name) if row['coincides_with'] < name
                else (name, row['coincides_with'])
                for name, row in published.items() if not row.get('independent_evidence')}
    undeclared = sorted(duplicates - declared)
    unconfirmed = sorted(declared - duplicates)
    if undeclared:
        problems.append(f'undeclared near-duplicate pair(s): {undeclared}')
    if unconfirmed:
        problems.append(f'declared coincidence(s) not reproducible: {unconfirmed}')

    # The invariant is per PAIR, not per row: a duplicate pair is declared when one of its
    # members carries the coincidence and names the other. Marking both members would call
    # the original estimator a duplicate of its own reproduction, which reads worse than the
    # asymmetry it fixes -- so the check is that every duplicate pair is named exactly once,
    # on a member that points at the other, and that no unnamed pair exists.
    for pair in pairs:
        if not pair['duplicate']:
            continue
        members = (pair['left'], pair['right'])
        carrier = [name for name in members
                   if published[name].get('coincides_with') in members
                   and published[name]['coincides_with'] != name]
        if not carrier:
            problems.append(f'{members} are the same estimator at the direction tolerance '
                            f'{DIRECTION_TOLERANCE:g} but neither row declares it')
        for name in carrier:
            if published[name]['coincides_with'] != [m for m in members if m != name][0]:
                problems.append(f'{name} names {published[name]["coincides_with"]} but the pair '
                                f'is {members}')

    # 4. the tolerance, argued from both ends and in the units it is used in.
    floor = rounding_floor(directions)
    # scalar units: what the report's 1e-4 actually measures
    scalar_gaps, direction_gaps = [], []
    names = sorted(published)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            left_row, right_row = published[left], published[right]
            scalar_gaps.append({
                'left': left, 'right': right,
                'gap': round(max(abs(left_row['recovery'] - right_row['recovery']),
                                 abs(left_row['retained'] - right_row['retained'])), 9)})
            cosines = np.abs(np.sum(directions[left]['direction']
                                    * directions[right]['direction'], axis=1))
            direction_gaps.append({'left': left, 'right': right,
                                   'gap': round(1.0 - float(cosines.max()), 12)})
    scalar_duplicates = {(row['left'], row['right']) for row in scalar_gaps
                         if row['gap'] <= parsed.tolerance}
    distinct_scalar = sorted((row for row in scalar_gaps if row['gap'] > parsed.tolerance),
                             key=lambda row: row['gap'])
    direction_duplicates = {(row['left'], row['right']) for row in direction_gaps
                            if row['gap'] <= DIRECTION_TOLERANCE}
    distinct_direction = sorted((row for row in direction_gaps
                                 if row['gap'] > DIRECTION_TOLERANCE),
                                key=lambda row: row['gap'])
    if scalar_duplicates != declared:
        problems.append(f'the report claims {sorted(declared)} but its own scalar tolerance '
                        f'1e-4 gives {sorted(scalar_duplicates)}')
    if direction_duplicates != declared:
        problems.append(f'at the direction tolerance {DIRECTION_TOLERANCE:g} the duplicates are '
                        f'{sorted(direction_duplicates)}, not {sorted(declared)}')
    closest_scalar = distinct_scalar[0] if distinct_scalar else None
    closest_direction = distinct_direction[0] if distinct_direction else None
    tolerance_audit = {
        'scalar_tolerance_declared': parsed.tolerance,
        'scalar_floor': '0: two runs of the same estimator publish identical reads '
                        '(structural equality, not a numerical near-miss)',
        'closest_distinct_pair_in_scalar_units': closest_scalar,
        'direction_tolerance': DIRECTION_TOLERANCE,
        'direction_floor_from_rounding': floor,
        'closest_distinct_pair_in_direction_units': closest_direction,
        'scalar_margin': (round(closest_scalar['gap'] / parsed.tolerance, 2)
                          if closest_scalar else None),
        'direction_margin': (round(closest_direction['gap'] / DIRECTION_TOLERANCE, 2)
                             if closest_direction else None),
        'defensible': bool(closest_scalar and closest_direction
                           and closest_scalar['gap'] > parsed.tolerance * 2
                           and closest_direction['gap'] > DIRECTION_TOLERANCE * 10),
        'note': 'the declared 1e-4 is a gap between PUBLISHED READS, where identical estimators '
                'land exactly and the nearest distinct pair is far away. Read instead as a '
                'direction cosine it would be indefensible: five pairs of distinct operators sit '
                'at 5e-5..7e-5. Both tolerances are audited here, in their own units.',
    }
    if not tolerance_audit['defensible']:
        problems.append(f'a tolerance is not defensible from both ends: {tolerance_audit}')

    result = {
        'schema': 'jdewitt-method-parity-independence-v1',
        'command': 'verification/p6-method-lab/independent_independence_check.py',
        'report': parsed.report,
        'measured_at_commit': committed,
        'seed': SEED,
        'tolerance': parsed.tolerance,
        'rows': len(published),
        'sources': {name: row['source'] for name, row in sorted(directions.items())},
        'scalar_cross_check': scalar_rows,
        'pairs_compared': len(pairs),
        'near_duplicate_pairs': [{'left': p['left'], 'right': p['right'],
                                  'max_abs_cos': p['max_abs_cos'],
                                  'gap': round(1.0 - p['max_abs_cos'], 9)} for p in pairs
                                 if p['duplicate']],
        'closest_independent_pairs': sorted(
            [{'left': p['left'], 'right': p['right'], 'max_abs_cos': p['max_abs_cos'],
              'gap': round(1.0 - p['max_abs_cos'], 9)} for p in pairs if not p['duplicate']],
            key=lambda row: row['gap'])[:6],
        'declared_not_independent': sorted(f'{a}~{b}' for a, b in declared),
        'derived_at_scalar_tolerance': sorted(f'{a}~{b}' for a, b in scalar_duplicates),
        'derived_at_direction_tolerance': sorted(f'{a}~{b}' for a, b in direction_duplicates),
        'duplicate_gaps': sorted((row for row in direction_gaps if row['gap'] <= parsed.tolerance),
                                 key=lambda row: -row['gap']),
        'tolerance_audit': tolerance_audit,
        'pair_invariant': 'every duplicate pair is named on one member, pointing at the other; '
                          'the partner row stays independent because it is the original, and the '
                          'page states that reproduction beside it',
        'problems': problems,
        'verdict': 'PASS' if not problems else 'DEFECT',
    }
    out = ROOT / parsed.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in
                      ('verdict', 'measured_at_commit', 'rows', 'pairs_compared',
                       'declared_not_independent', 'derived_at_scalar_tolerance',
                       'derived_at_direction_tolerance', 'problems', 'tolerance_audit')},
                     indent=2))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
