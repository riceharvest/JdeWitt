#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute every number LAYERPROBE.md quotes from the committed layerprobe tables.

    python verification/layerprobe-q25-15b/check.py            # print the summary
    python verification/layerprobe-q25-15b/check.py --check    # exit 1 if any stated fact fails

Needs only the standard library: each table is a `jdewitt-layerprobe-v1` document written by
`jdewitt layerprobe` on a rented RTX 4090 (Qwen/Qwen2.5-1.5B-Instruct @ 989aa798...).
"""
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = {'A': 'A-cross2-s1.0', 'B': 'B-insample-s1.0', 'C': 'C-cross2-s0.9',
          'N1': 'N1-null1', 'N2': 'N2-null2'}
REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
# verification/rdo-variants/rdo-15b.pt (sha d12877530763...): 56 targets, hidden 1536, layer_range [0, 27].
RDO_LAYER_RANGE = (0, 27)


def load(key):
    return json.loads((HERE / f'{TABLES[key]}.json').read_text())


def spearman(left, right):
    keys = sorted(left)
    n = len(keys)
    pos_l = {k: i for i, k in enumerate(sorted(keys, key=lambda k: (-left[k], k)))}
    pos_r = {k: i for i, k in enumerate(sorted(keys, key=lambda k: (-right[k], k)))}
    return 1 - 6 * sum((pos_l[k] - pos_r[k]) ** 2 for k in keys) / (n * (n * n - 1))


def layer_scores(table):
    return {row['layer']: row['score'] for row in table['ranking']}


def recompute_ranking(table):
    """Rebuild the ranking and warm vector from the candidate rows alone."""
    guard = table['max_dnats']
    by_layer = {}
    for cand in table['candidates']:
        by_layer.setdefault(cand['layer'], []).append(cand)
    raw = {}
    for layer, group in by_layer.items():
        usable = [c['score'] for c in group if c['score'] is not None and c['dnats'] <= guard]
        raw[layer] = max(max(usable), 0.0) if usable else 0.0
    top = max(raw.values())
    warm = [0.0] * table['depth']
    for layer, value in raw.items():
        warm[layer] = round(value / top, 6) if top > 0 else 0.0
    return warm


def main(argv=None):
    check = '--check' in (argv if argv is not None else sys.argv[1:])
    tables = {key: load(key) for key in TABLES}
    a = tables['A']
    facts = {}

    facts['all five tables: weights digest unchanged, no hook left, 0 tokens generated'] = all(
        t['weights']['unchanged'] and t['weights']['sha256_before'] == t['weights']['sha256_after']
        and t['hook']['hooks_left_registered'] == [] and t['tokens_generated'] == 0
        for t in tables.values())
    facts['all five ran on the pinned revision, 28 layers, 56 candidates'] = all(
        t['revision'] == REVISION and t['depth'] == 28 and t['candidates_scored'] == 56 and len(t['ranking']) == 28
        for t in tables.values())
    facts['all five tables carry one parameter digest (same weights, five separate loads)'] = len(
        {t['weights']['sha256_before'] for t in tables.values()}) == 1
    facts['warm_start.scores recomputes from the candidate rows (all tables)'] = all(
        recompute_ranking(t) == t['warm_start']['scores'] for t in tables.values())

    ranking = a['ranking']
    top, bottom = ranking[0], ranking[-1]
    in_range = RDO_LAYER_RANGE[0] <= top['layer'] <= RDO_LAYER_RANGE[1]
    facts['top layer lies inside the committed RDO layer range 0-27 (which is every layer)'] = in_range
    facts['committed RDO range covers all 28 layers, so "inside" cannot discriminate'] = (
        RDO_LAYER_RANGE == (0, a['depth'] - 1))

    rho_ab = spearman(layer_scores(a), layer_scores(tables['B']))
    rho_ac = spearman(layer_scores(a), layer_scores(tables['C']))
    rho_n1 = spearman(layer_scores(a), layer_scores(tables['N1']))
    rho_n2 = spearman(layer_scores(a), layer_scores(tables['N2']))
    facts['cross-fit vs in-sample vs s=0.9 agree (Spearman > 0.9)'] = rho_ab > 0.9 and rho_ac > 0.9
    facts['label-permuted nulls do not reproduce the ranking (|Spearman| < 0.3)'] = abs(rho_n1) < 0.3 and abs(rho_n2) < 0.3

    best_null = max(c['score'] for key in ('N1', 'N2') for c in tables[key]['candidates'])
    best_real = max(c['score'] for c in a['candidates'])
    facts['best real candidate score is > 10x the best null candidate score'] = best_real > 10 * best_null
    max_dnats = max(c['dnats'] for t in tables.values() for c in t['candidates'])
    facts['no candidate in any table crosses the 0.35-nat retention guard'] = max_dnats < a['max_dnats']

    cosines = [c['rdo_abs_cos'] for c in a['candidates']]
    scores = [c['score'] for c in a['candidates']]
    mean_c, mean_s = statistics.fmean(cosines), statistics.fmean(scores)
    pearson = (sum((x - mean_c) * (y - mean_s) for x, y in zip(cosines, scores))
               / math.sqrt(sum((x - mean_c) ** 2 for x in cosines) * sum((y - mean_s) ** 2 for y in scores)))
    facts['probe direction vs committed RDO direction: |cos| is no predictor of score (|r| < 0.2)'] = abs(pearson) < 0.2

    summary = {
        'top5': [(r['layer'], r['best_kind'], r['score'], r['dnats']) for r in ranking[:5]],
        'bottom5': [(r['layer'], r['best_kind'], r['score']) for r in ranking[-5:]],
        'top_layer': top['layer'], 'top_kind': top['best_kind'], 'bottom_layer': bottom['layer'],
        'top_layer_depth_fraction': round(top['layer'] / (a['depth'] - 1), 3),
        'spearman_cross2_vs_insample': round(rho_ab, 3), 'spearman_cross2_vs_s0.9': round(rho_ac, 3),
        'spearman_cross2_vs_null1': round(rho_n1, 3), 'spearman_cross2_vs_null2': round(rho_n2, 3),
        'best_candidate_score_real': round(best_real, 3), 'best_candidate_score_null': round(best_null, 3),
        'max_dnats_any_candidate': round(max_dnats, 4),
        'rdo_abs_cos_mean': round(mean_c, 3), 'rdo_abs_cos_chance_1_over_sqrt_hidden': round(1 / math.sqrt(a['hidden']), 4),
        'pearson_rdo_cos_vs_score': round(pearson, 3),
        'rdo_abs_cos_of_top5_candidates': [
            (c['layer'], c['kind'], c['rdo_abs_cos'])
            for c in sorted(a['candidates'], key=lambda c: -c['score'])[:5]],
        'layers_in_top7_ranking': sorted(r['layer'] for r in ranking[:7]),
        'rental_cost_usd': round(sum(float(line.split('\t')[5]) for line in
                                     (HERE / 'rental-ledger.tsv').read_text().splitlines() if line.strip()), 2),
        'facts': facts,
    }
    print(json.dumps(summary, indent=2))
    failed = [name for name, ok in facts.items() if not ok]
    if failed:
        print('FAILED:', *failed, sep='\n  ', file=sys.stderr)
    if check and failed:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
