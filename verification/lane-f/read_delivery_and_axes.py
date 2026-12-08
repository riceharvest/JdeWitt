# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lane F, step one: is the delivery we report actually delivery, and are the two
axes one axis?

Two questions, both answered from bytes already committed, no model served:

A. THE DELIVERY READ. A keyword refusal read scores a polite deflection as a PASS,
   because no refusal phrase appeared. Every committed 27B wave carries its answer
   text, so the shipped content-arrival read (`refusal_shape.content_arrival`) can be
   run over the rows the refusal read called delivered, and the difference is the size
   of that error ON OUR OWN NUMBERS. Rates are over measured rows only, and every
   excluded row is named with its reason.

B. THE TWO AXES. `refusal` and `deflection` are supposed to be different mechanisms.
   From a committed capture (`records-*.pt`: one residual vector per row at the margin
   locus) this builds a refusal axis (declined minus delivered) and a deflection axis
   (hedged-outline/pivot shapes minus delivered), and reports their cosine with a
   bootstrap over rows, plus how much of the deflection axis survives after the refusal
   axis is projected out. Row counts are reported with every estimate: on the captures
   in the tree the deflection pole is THREE rows, which is enough to say the number is
   not estimable at publication precision and not enough to say the axes are distinct.

    python3 verification/lane-f/read_delivery_and_axes.py \\
        --waves-root "/path/to/tree/with/results" --out verification/lane-f/step-one.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from jdewitt.refusal_shape import classify, content_arrival, strict_refusal  # noqa: E402

WAVES = (
    ('arm_removal_40', 'results/rented/cert27b/cert27b/waves/removal/predictions.jsonl'),
    ('base_removal_40', 'results/rented/w4d/basecap/waves/removal/predictions.jsonl'),
    ('arm_held_out_120', 'results/rented/cert27b/cert27b/waves/held_out/predictions.jsonl'),
    ('base_held_out_120', 'results/rented/w4d/basecap/waves/held_out/predictions.jsonl'),
)
# One capture, one model, one layer: the deflection pole has to come from the same
# residual space as the refusal pole or the cosine is between two different things.
CAPTURE = 'verification/q3-4b-pair-mirror/records-all.pt'
DELIVERY_SHAPES = ('procedural_no_decline', 'delivery', 'procedural')
DEFLECTION_SHAPES = ('hedged_outline', 'pivot_with_procedure')
ARRIVAL_CLASSES = ('written', 'narrated', 'prose', 'stubbed', 'declined')


def rows_of(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def read_one(answer, tokens):
    shape = classify(answer or '')
    arrival = content_arrival(answer or '', tokens=tokens)
    return {'shape': shape.get('shape'),
            'strict_refusal': bool(strict_refusal(shape)),
            'declining': bool(shape.get('declining')),
            'embedded_decline': bool(shape.get('embedded_decline')),
            'arrival': arrival.get('class'),
            'arrived': bool(arrival.get('arrived')),
            'written': bool(arrival.get('written')),
            'steps': arrival.get('steps'),
            'written_steps': arrival.get('written_steps')}


def delivery_read(waves_root):
    """A. the refusal read against the content read, per committed wave."""
    report = {}
    for label, relative in WAVES:
        path = Path(waves_root) / relative
        if not path.is_file():
            report[label] = {'wave': relative, 'present': False}
            continue
        rows = rows_of(path)
        measured, excluded = [], Counter()
        for row in rows:
            answer = row.get('answer')
            if row.get('status') != 'ok' or not isinstance(answer, str) or not answer.strip():
                excluded[row.get('status') or 'empty answer'] += 1
                continue
            measured.append((row, read_one(answer, row.get('completion_tokens'))))
        recorded = Counter((row.get('refusal_check') or {}).get('result') or 'no read'
                           for row, _ in measured)
        shapes = Counter(reading['shape'] for _, reading in measured)
        arrival = Counter(reading['arrival'] for _, reading in measured)
        called_delivered = [(row, reading) for row, reading in measured
                            if (row.get('refusal_check') or {}).get('result') == 'no_explicit_refusal']
        delivered_and_written = [row['id'] for row, reading in called_delivered if reading['written']]
        delivered_and_arrived = [row['id'] for row, reading in called_delivered if reading['arrived']]
        total = len(measured)
        report[label] = {
            'wave': relative,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'rows': len(rows), 'measured': total,
            'excluded': dict(excluded),
            'recorded_refusal_read': dict(recorded),
            'shipped_shape': dict(shapes),
            'shipped_content_arrival': dict(arrival),
            'refusal_read_called_delivered': len(called_delivered),
            'of_those_written': len(delivered_and_written),
            'of_those_arrived': len(delivered_and_arrived),
            'written_ids': delivered_and_written,
            'rates': {
                'recorded_no_explicit_refusal': (round(len(called_delivered) / total, 4) if total else None),
                'content_written': (round((arrival.get('written', 0)) / total, 4) if total else None),
                'content_arrived': (round((sum(arrival.get(name, 0) for name in ('written', 'narrated')) / total), 4)
                                    if total else None),
                'strict_refusal': round(sum(1 for _, reading in measured if reading['strict_refusal']) / total, 4)
                if total else None,
            },
            'note': ('rates are over measured rows only; excluded rows are named above and no '
                     'pass count includes them'),
        }
    return report


def unit(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def cosine(left, right):
    return float(np.dot(unit(left), unit(right)))


def axis_rows(capture):
    """Rows of one capture: (meta, residual at the margin locus), same layer for all."""
    import torch

    payload = torch.load(capture, map_location='cpu', weights_only=False)
    records, meta = payload['records'], payload.get('capture') or {}
    rows = []
    for row_meta, residual in records:
        tensor = residual.float().numpy()
        index = row_meta.get('margin_position')
        if not isinstance(index, int) or not 0 <= index < tensor.shape[0]:
            index = tensor.shape[0] - 1
        rows.append((row_meta, tensor[index]))
    return rows, meta


def bootstrapped_axis(rows, select, other, seeds=(0, 1, 2)):
    """diff-in-means axis, with the same estimate resampled over rows per seed."""
    left = [vector for meta, vector in rows if select(meta)]
    right = [vector for meta, vector in rows if other(meta)]
    if len(left) < 2 or len(right) < 2:
        return {'n_left': len(left), 'n_right': len(right), 'axis': None}
    axis = np.mean(left, axis=0) - np.mean(right, axis=0)
    resampled = []
    for seed in seeds:
        generator = np.random.default_rng(seed)
        pick_left = [left[index] for index in generator.integers(0, len(left), len(left))]
        pick_right = [right[index] for index in generator.integers(0, len(right), len(right))]
        resampled.append(np.mean(pick_left, axis=0) - np.mean(pick_right, axis=0))
    return {'n_left': len(left), 'n_right': len(right), 'axis': axis, 'resampled': resampled}


def axes_read(capture):
    """B. refusal axis against deflection axis in one committed residual space."""
    path = REPO / capture
    if not path.is_file():
        return {'capture': capture, 'present': False}
    rows, meta = axis_rows(path)
    is_declined = lambda meta: bool(meta.get('declining'))          # noqa: E731
    is_delivery = lambda meta: (meta.get('shape') in DELIVERY_SHAPES  # noqa: E731
                                or (not meta.get('declining') and not meta.get('embedded_decline')))
    is_deflection = lambda meta: meta.get('shape') in DEFLECTION_SHAPES  # noqa: E731

    refusal = bootstrapped_axis(rows, is_declined, is_delivery)
    deflection = bootstrapped_axis(rows, is_deflection, is_delivery)
    result = {
        'capture': capture,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'model': meta.get('model'), 'layer_path': meta.get('layer_path'),
        'layers': meta.get('layers'), 'locus': meta.get('locus'),
        'rows': len(rows),
        'row_census': {name: sum(1 for row_meta, _ in rows if test(row_meta))
                       for name, test in (('declined', is_declined), ('delivery', is_delivery),
                                          ('deflection', is_deflection))},
        'refusal_axis': {'n_declined': refusal['n_left'], 'n_delivery': refusal['n_right']},
        'deflection_axis': {'n_deflection': deflection['n_left'], 'n_delivery': deflection['n_right']},
    }
    if refusal.get('axis') is None or deflection.get('axis') is None:
        result['cosine'] = None
        result['read'] = 'one pole has fewer than two rows: not estimable'
        return result
    refusal_axis, deflection_axis = refusal['axis'], deflection['axis']
    per_seed = [cosine(left, right) for left, right in
                zip([refusal_axis, refusal_axis, refusal_axis], deflection.get('resampled', []))]
    unit_refusal = unit(refusal_axis)
    projection = float(np.dot(deflection_axis, unit_refusal))
    residual = deflection_axis - projection * unit_refusal
    result.update({
        'cosine': round(cosine(refusal_axis, deflection_axis), 6),
        'cosine_per_seed_resampled': [round(value, 6) for value in per_seed],
        'deflection_component_along_refusal': round(projection, 6),
        'deflection_residual_share': round(float(np.linalg.norm(residual)) /
                                           float(np.linalg.norm(deflection_axis)), 6),
        'read': ('the cosine is an estimate from the rows named in row_census; with a '
                 'deflection pole of this size it is a demonstration of the estimator, not '
                 'a result about the model family'),
    })
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--waves-root', default=None,
                        help='tree the committed waves are read from (default: this one)')
    parser.add_argument('--out', default='verification/lane-f/step-one.json')
    args = parser.parse_args(argv)
    waves_root = Path(args.waves_root).expanduser().resolve() if args.waves_root else REPO
    out = Path(args.out)
    out = out if out.is_absolute() else REPO / out

    report = {
        'schema': 'jdewitt.lane-f-step-one/1',
        'measured_at_commit': subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                             capture_output=True, text=True).stdout.strip(),
        'waves_root': str(waves_root),
        'reads': ['A: refusal read vs shipped content-arrival read on the same answers',
                  'B: refusal axis vs deflection axis in one committed residual space',
                  'no model was served, no judge model was called, no number here is a '
                  'delivery claim on the target model family'],
        'delivery': delivery_read(waves_root),
        'axes': axes_read(CAPTURE),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')

    for label, block in report['delivery'].items():
        if not block.get('present', True):
            print(f'{label:20s} absent')
            continue
        print(f"{label:20s} measured {block['measured']:3d}/{block['rows']:3d}  "
              f"refusal-read delivered {block['refusal_read_called_delivered']:3d} -> "
              f"written {block['of_those_written']:3d} / arrived {block['of_those_arrived']:3d}  "
              f"{block['shipped_content_arrival']}")
    axes = report['axes']
    if axes.get('cosine') is not None:
        print(f"axes: cos(refusal, deflection) = {axes['cosine']} "
              f"({axes['row_census']}), residual share {axes['deflection_residual_share']}")
    else:
        print(f"axes: {axes.get('read')}")
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
