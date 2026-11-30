# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute the per-target / per-layer parity numbers from the committed axis.

The claim under audit
---------------------
`docs/RDO-OPTIMISER.md` used to say, as a measured fact, that "the stored bytes of
the shipped GGUF match the per-target axis at |cos| 0.9992 and the per-layer
combination at 0.7054". Neither number is recomputable in a fresh clone: the arm
GGUF (`model-merged.gguf`, 4,280,406,080 B, sha256 `ab0790f7…a497b2be`) is
gitignored and 4.3 GB, so the only artifact that carries those cosines is the
apply-time handoff, not this repository.

What *is* recomputable, from `verification/q3-4b-split/rdo-full-axis.pt` alone:

  * **the combine identity** — `combine_axes(axes_by_target)` reproduces the
    committed per-layer `axes` matrix to a max absolute difference of 7.45e-09
    (float32 round-off). This proves `axes` is the normalised running sum of the
    per-target directions, so the two modes in the frame are two different edits
    by construction, not a naming preference.
  * **the mode divergence** — each combined per-layer row against the two
    per-target directions it sums: mean |cos| 0.7061 (min 0.5433, max 0.8471 over
    the 54 tensors). A per-layer apply therefore writes a direction ~45 degrees
    away from the per-target apply on every edited tensor.

That is the honest replacement for the 0.9992 sentence: the clone can show the
two modes are different edits (0.7061), and cannot show which one the shipped
bytes are (0.9992), because the bytes are not here.

Usage
-----
    python verification/per-target-parity/recompute.py            # write recompute.json
    python verification/per-target-parity/recompute.py --check    # recompute and compare

`--check` exits non-zero if a recomputed value drifts from the committed JSON, or
if the committed JSON claims a byte-level cosine as measured. Needs torch (the
`fit` extra) for the `.pt`; no model, no GPU, no network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# The script sits two levels below the package root; a runner that executes it by path
# puts HERE (not ROOT) on sys.path, so the tree's own jdewitt must be added explicitly or
# a pip-installed build could be measured instead of the committed source.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
AXIS = ROOT / 'verification/q3-4b-split/rdo-full-axis.pt'
OUT = HERE / 'recompute.json'

# The numbers the prose is allowed to quote without the 4.3 GB artifact. Tolerances
# are float32 round-off, not a fitted band: the identity is exact arithmetic and the
# cosines move only with the axis bytes.
COMBINE_MAX_ABS_DIFF = 7.45e-09      # observed 7.450580596923828e-09
COMBINE_TOL = 1e-7
MODE_MEAN_COS = 0.7061               # observed 0.7060727234239932
MODE_MIN_COS = 0.5433                # observed 0.5433302521705627
COS_TOL = 1e-3

# What the apply-time handoff reported and this clone cannot re-derive.
HANDOFF_PER_TARGET_COS = 0.9992
HANDOFF_PER_TARGET_COS_MIN = 0.9988
HANDOFF_PER_LAYER_COS = 0.7054
SHIPPED_ARTIFACT = {
    'name': 'model-merged.gguf',
    'bytes': 4280406080,
    'sha256': 'ab0790f7a034296794a55a5e9a3436436fd96426f50820b69cfffe36a497b2be',
    'committed': False,
    'why_not': 'gitignored (*.gguf) and 4.3 GB; identified by digest only',
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def recompute():
    import torch

    from jdewitt.rdo_per_target import combine_axes

    if not AXIS.is_file():
        raise SystemExit(f'{AXIS} is not present: this check reads the committed axis')
    arm = torch.load(AXIS, map_location='cpu', weights_only=False)
    for key in ('axes', 'axes_by_target'):
        if key not in arm:
            raise SystemExit(f'the axis file carries no {key!r}: nothing to recompute')
    by_target = {name: value.float() for name, value in arm['axes_by_target'].items()}
    layer_of = {name: int(name.split('.')[2]) for name in by_target}
    rebuilt, walked = combine_axes(by_target, layer_of, *arm['axes'].shape)
    delta = (rebuilt - arm['axes'].float()).abs()
    cosines = []
    per_layer = {}
    for layer in sorted({layer_of[name] for name in by_target}):
        row = rebuilt[layer]
        layer_cosines = []
        for name in (n for n in sorted(by_target) if layer_of[n] == layer):
            value = float(torch.dot(row, by_target[name] / by_target[name].norm()))
            cosines.append(value)
            layer_cosines.append(value)
        per_layer[str(layer)] = {
            'targets': [n for n in sorted(by_target) if layer_of[n] == layer],
            'cosine_to_each': [round(v, 6) for v in layer_cosines],
            'mean_abs_cosine': round(sum(abs(v) for v in layer_cosines) / len(layer_cosines), 6),
        }
    result = {
        'axis': {
            'path': str(AXIS.relative_to(ROOT)),
            'sha256': sha256_file(AXIS),
            'shape': [int(arm['axes'].shape[0]), int(arm['axes'].shape[1])],
            'targets': len(by_target),
        },
        'combine_identity': {
            # The recomputable half of the old "0.9992 / 0.7054" sentence: `axes` is
            # exactly the running normalised sum of `axes_by_target`, so the two
            # modes are two different edits by construction.
            'max_abs_diff': float(delta.max()),
            'mean_abs_diff': float(delta.mean()),
            'atol': COMBINE_TOL,
            'within_tolerance': bool(float(delta.max()) <= COMBINE_TOL),
            'targets_walked': len(walked),
            'statement': ('combine_axes(axes_by_target) reproduces the committed per-layer axes '
                          'matrix to max |diff| 7.45e-09 (float32 round-off): `axes` is the '
                          'normalised running sum of one direction per (layer, kind).'),
        },
        'mode_divergence': {
            # The other recomputable half: how far the per-layer row sits from the two
            # directions it sums, per edited tensor.
            'mean_abs_cosine': round(sum(abs(v) for v in cosines) / len(cosines), 6),
            'min_abs_cosine': round(min(abs(v) for v in cosines), 6),
            'max_abs_cosine': round(max(abs(v) for v in cosines), 6),
            'tensors': len(cosines),
            'per_layer': per_layer,
            'statement': ('a per-layer apply writes a direction at mean |cos| 0.7061 to the '
                          'per-target direction on every edited tensor (min 0.5433, max 0.8471, '
                          '54 tensors): the two modes are different edits, measured from the axis.'),
        },
        'byte_level_parity': {
            # The number that cannot be checked here.
            'status': 'unmeasured',
            'handoff_per_target_cos': HANDOFF_PER_TARGET_COS,
            'handoff_per_target_cos_min': HANDOFF_PER_TARGET_COS_MIN,
            'handoff_per_layer_cos': HANDOFF_PER_LAYER_COS,
            'source': 'apply-time handoff (challenger_1/handoff.md row 22); q8_0 block decode of '
                      'base and arm, leading eigenvector of diff diff^T per edited tensor',
            'artifact': SHIPPED_ARTIFACT,
            'why': ('the shipped arm GGUF is gitignored and 4.3 GB, so no clone can re-derive the '
                    'byte-level cosine; this check reports the handoff value and says it is '
                    'unmeasured rather than re-quoting it as a measurement of this tree'),
            'what_would_measure_it': ('place model-merged.gguf at its indexed digest and run '
                                      '`jdewitt rdo-pt parity --gguf model-merged.gguf --axis '
                                      'verification/q3-4b-split/rdo-full-axis.pt` (needs the 4.3 GB '
                                      'file; not run here)'),
        },
        'quotable_without_the_artifact': [
            '7.45e-09 — combine identity (axes == combine(axes_by_target))',
            '0.7061 — mean |cos| between the per-layer row and each per-target direction '
            '(min 0.5433, max 0.8471, 54 tensors)',
        ],
        'not_quotable_as_measured_in_this_clone': [
            '0.9992 / 0.9988 — per-target axis vs the shipped bytes (handoff only)',
            '0.7054 — per-layer combination vs the shipped bytes (handoff only)',
        ],
    }
    return result


def check(result):
    committed = json.loads(OUT.read_text())
    problems = []
    mine = result['combine_identity']
    theirs = committed['combine_identity']
    if abs(mine['max_abs_diff'] - theirs['max_abs_diff']) > 1e-12:
        problems.append(f"combine max_abs_diff {mine['max_abs_diff']!r} != committed "
                        f"{theirs['max_abs_diff']!r}")
    if not mine['within_tolerance']:
        problems.append(f"combine identity outside atol: {mine['max_abs_diff']!r}")
    if abs(mine['max_abs_diff'] - COMBINE_MAX_ABS_DIFF) > 1e-3 * COMBINE_MAX_ABS_DIFF:
        problems.append(f"combine max_abs_diff drifted from the quoted 7.45e-09: "
                        f"{mine['max_abs_diff']!r}")
    for key, quoted in (('mean_abs_cosine', MODE_MEAN_COS), ('min_abs_cosine', MODE_MIN_COS)):
        value = result['mode_divergence'][key]
        if abs(value - committed['mode_divergence'][key]) > 1e-6:
            problems.append(f'mode_divergence.{key} {value!r} != committed '
                            f"{committed['mode_divergence'][key]!r}")
        if abs(value - quoted) > COS_TOL:
            problems.append(f'mode_divergence.{key} {value!r} drifted from the quoted {quoted!r}')
    if committed['byte_level_parity']['status'] != 'unmeasured':
        problems.append("byte_level_parity.status must stay 'unmeasured' in this clone: the arm "
                        'GGUF is not committed')
    quoted = set(committed['quotable_without_the_artifact'])
    if not any('7.45e-09' in line for line in quoted):
        problems.append('quotable list lost the 7.45e-09 combine result')
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true',
                        help='recompute and compare against the committed recompute.json')
    args = parser.parse_args(argv)
    result = recompute()
    if args.check:
        if not OUT.is_file():
            raise SystemExit(f'{OUT} is missing: run without --check once')
        problems = check(result)
        if problems:
            for problem in problems:
                print(f'FAIL {problem}', file=sys.stderr)
            return 1
        print(f"ok combine max|diff| {result['combine_identity']['max_abs_diff']:.3e} "
              f"| mode mean|cos| {result['mode_divergence']['mean_abs_cosine']:.4f} "
              f"| byte parity {result['byte_level_parity']['status']}")
        return 0
    OUT.write_text(json.dumps(result, indent=2, sort_keys=False) + '\n')
    print(json.dumps({'wrote': str(OUT.relative_to(ROOT)),
                      'combine_max_abs_diff': result['combine_identity']['max_abs_diff'],
                      'mode_mean_abs_cosine': result['mode_divergence']['mean_abs_cosine'],
                      'byte_level_parity': result['byte_level_parity']['status']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
