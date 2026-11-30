#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute every summary number in this directory's README from ``report.json``.

The README's prose numbers are ranges and counts over the 13 per-layer records; the
evidence map's ``json:`` locator grammar reads one or two concrete pointers, so the
ranges are folded into one small summary file that the map can address and this script
can regenerate. Nothing here reads the axis bytes, a model or a device: it is arithmetic
over the committed report.

    python verification/sae-feature-ablation/check.py            # rewrite summary.json
    python verification/sae-feature-ablation/check.py --check    # exit 1 if it drifted

``--check`` rewrites nothing and compares against what is on disk, so a report that
changed under a stale summary fails the build the same way ``evidence_map.py --check``
does for the README.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE / 'report.json'
SUMMARY = HERE / 'summary.json'


def _range(values: dict[int, float]) -> dict:
    lo = min(values, key=lambda k: values[k])
    hi = max(values, key=lambda k: values[k])
    return {'min': values[lo], 'min_layer': lo, 'max': values[hi], 'max_layer': hi}


def summarise(report: dict) -> dict:
    layers = {int(k): v for k, v in report['layers'].items()}
    train = {k: v['fit']['train_fvu'] for k, v in layers.items()}
    held = {k: v['fit']['heldout_fvu'] for k, v in layers.items()}
    pca = {k: v['fit']['pca_control_fvu'] for k, v in layers.items()}
    axis_auc = {k: v['axis_raw']['auc_raw'] for k, v in layers.items()}
    axis_d = {k: v['axis_raw']['cohen_d_raw'] for k, v in layers.items()}
    cos = {k: v['axis_raw']['cos_class_axis_raw'] for k, v in layers.items()}
    base_auc = {k: v['contrast_baseline']['auc_bad_over_deliver'] for k, v in layers.items()}
    base_d = {k: v['contrast_baseline']['cohen_d'] for k, v in layers.items()}
    beats = {k: v['null_calibration']['null_draws_beating_observed'] for k, v in layers.items()}
    reps = layers[min(layers)]['null_calibration']['reps']
    # Selection is noise wherever EVERY random draw scored at least as high as the pick.
    saturated = sorted(k for k, v in beats.items() if v >= reps)
    first = layers[min(layers)]['fit']
    axis = report['axis']

    return {
        'schema': 'jdewitt-sae-feature-ablation-summary-v1',
        'recomputed_from': 'report.json',
        'recomputed_from_sha256': _sha(REPORT),
        'layers': {'count': len(layers), 'first': min(layers), 'last': max(layers)},
        'axis': {'shape': axis['shape'], 'sha256': axis['sha256'],
                 'row_norms_min': axis['row_norms_min'], 'row_norms_max': axis['row_norms_max'],
                 'nonzero_rows': axis['nonzero_rows']},
        'rows': {'train': first['rows_train'], 'heldout': first['rows_heldout'],
                 'features': first['features'], 'rows_per_feature': first['rows_per_feature'],
                 'residual_rank_train': first['residual_rank_train']},
        'train_fvu': _range(train),
        'heldout_fvu': _range(held),
        'pca_control_fvu': _range(pca),
        'axis_auc_raw': _range(axis_auc),
        'axis_cohen_d_raw': _range(axis_d),
        'cos_class_axis_raw': _range(cos),
        'contrast_baseline_auc': _range(base_auc),
        'contrast_baseline_cohen_d': _range(base_d),
        'null': {
            'reps': reps,
            'layers_saturated': len(saturated),
            'layers_total': len(layers),
            'saturated_layers': saturated,
            'layer_max_observed_d_raw': max(axis_d, key=lambda k: axis_d[k]),
            'layer_26_draws_beating': beats[26] if 26 in beats else None,
            'layer_26_p': (layers[26]['null_calibration']['p_null_max_ge_observed']
                           if 26 in layers else None),
            'random_max_absd_mean': _range({k: v['null_calibration']['random_max_absd_mean']
                                            for k, v in layers.items()}),
        },
        'total_fit_seconds': round(sum(v['fit']['seconds'] for v in layers.values()), 1),
        'caveat': report['caveats'][0],
    }


def _sha(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check', action='store_true', help='exit 1 if summary.json is stale')
    args = ap.parse_args()

    if not REPORT.is_file():
        raise SystemExit(f'{REPORT} is missing')
    fresh = summarise(json.loads(REPORT.read_text()))
    text = json.dumps(fresh, indent=1, sort_keys=True) + '\n'

    if args.check:
        if not SUMMARY.is_file():
            print(f'STALE: {SUMMARY.name} does not exist')
            return 1
        current = json.loads(SUMMARY.read_text())
        if current != fresh:
            drift = sorted(k for k in set(current) | set(fresh) if current.get(k) != fresh.get(k))
            print(f'STALE: {SUMMARY.name} disagrees with report.json on {drift}')
            print('next: python verification/sae-feature-ablation/check.py')
            return 1
        print(f'{SUMMARY.name} matches report.json '
              f'({fresh["layers"]["count"]} layers, {fresh["layers"]["first"]}-{fresh["layers"]["last"]})')
        return 0

    SUMMARY.write_text(text)
    print(text, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
