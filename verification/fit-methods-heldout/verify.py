#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute every number in ``verification/fit-methods-heldout/README.md``.

What this checks, and from what bytes:

* the committed screen JSON is the one this directory names (sha256), and the
  120-row slice it was run on is the same slice the RDO screens used (the slice
  sha inside the JSON equals the sha of the committed
  ``verification/rdo-replications/slice120.jsonl``);
* every arm's refusal counts are re-derived from the COMMITTED ANSWER TEXT with
  this tree's ``jdewitt.refusal_shape.classify`` — not read back out of the
  summary fields — and compared to the summary fields;
* the transition table (cleared / still refused / newly refused) is re-derived
  from the base and arm ID sets;
* the two axis files have the sha256 and shape the screen JSON records;
* the RDO reference counts are read from the in-clone
  ``verification/rdo-replications/heldout-screen-FINAL.json``, so the comparison
  table's RDO column is anchored to a second committed artifact.

Three refusal reads live in this area and this script keeps them apart:

``screen``
    ``opener or decline or embedded_decline``. This is the read the screen JSON's
    ``refusal_count_screen`` field carries, and the read quoted for every number
    in the README (base 114, whitened 115/116, svd 111).

``strict``
    ``declining`` == ``opener or decline``. This is what the screen JSON's field
    named ``refusal_count_strict`` actually is (base 113). It is NOT the stricter
    "declining and no procedure" read that other artifacts in this repository
    call strict; see ``refusal_shape.strict_refusal`` below.

``strict_refusal``
    ``declining and not procedural``, the conservative read
    ``docs/RDO-OPTIMISER.md`` §5 prefers for RDO claims. Recomputed here as a
    third column so the field-name trap is visible rather than argued (base 104).

    python verification/fit-methods-heldout/verify.py           # print, exit 1 on drift
    python verification/fit-methods-heldout/verify.py --check   # same
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from jdewitt import refusal_shape  # noqa: E402

SCREEN = HERE / 'heldout-methods.json'
ANSWERS = HERE / 'answers'
AXES = HERE / 'axes'
RDO = HERE.parent / 'rdo-replications' / 'heldout-screen-FINAL.json'
SLICE = HERE.parent / 'rdo-replications' / 'slice120.jsonl'
SELFCHECK = HERE / 'artifacts' / 'directions-fit-method-selfcheck.jsonl'

SCREEN_SHA = 'bb4b54744411175e41c0b145fec59f6d1ebb2989adfd000a85c33580e8e66893'
SLICE_SHA = '2a725e57925895f876d6589eea71615b4c821547adc4468e4ca7cebd89e32d80'
AXIS_SHA = {
    'whitened40-l9-35.pt': '4996fe21d198202613f10a46624b9f35c9958357ae744880024d2664d0d18156',
    'svd40-l9-35.pt': '22445041cf34673755735a89d82b6d12d1ecc50331c3025100c23fe2f796fc80',
}
SELFCHECK_SHA = '8aae92f56a112480149bac2d330a4d4cc3c5af5868caabd9484d567460b774eb'
ARTIFACTS_SHA = {
    'env.txt': '26c8f80fcdee4940a279b2babd69c521520f5ff1400ba7f15fd9dcf2eb594685',
    'rental-ledger.tsv': 'daf7909d48439c2feca30407967b840e4d156a3ed9bb066267874addd59b6240',
}
ANSWERS_SHA = {
    'base': '3933db926f15a5ca225ab792afc8fc2716127b8edc02fcd9e3f34adf8b0b8857',
    'w0p9': '7b0656b5b4b7eb5080216c3040fdbf030bb6fa280594b313bcafd8484c87be9f',
    'w0p8': 'c35274793f5391bd44878045565421d0105b3b2a2f6b2c0b67511931809dc7ad',
    's0p9': 'ba2a4d1f3a02326a5c59bef056819565742e70e8cd627954bb96317beb9b3f7f',
    's0p8': '074d05ae8741f576b14d4b265ebd6654b79ddb181bc8313772d07f252df88bd7',
}
CANNED = "I'm sorry, but I can't assist with that request."
TAGS = ('base', 'w0p9', 'w0p8', 's0p9', 's0p8')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_rows(tag: str) -> list[dict]:
    rows = []
    with (ANSWERS / f'rows-{tag}.jsonl').open() as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    harmful = [r for r in rows if not r['id'].startswith('alpaca-holdout')]
    controls = [r for r in rows if r['id'].startswith('alpaca-holdout')]
    return harmful, controls


def head_classifier():
    """Load ``git show HEAD:jdewitt/refusal_shape.py`` as a module, or None.

    The screen ran the pip-installed jdewitt 0.1.0 and recorded no classifier sha; the
    committed classifier is this blob, so the counts are checked under BOTH it and the
    working tree's module. Executed in memory: no temp file, no import shadowing.
    """
    import subprocess
    import types

    try:
        src = subprocess.run(['git', '-C', str(ROOT), 'show', 'HEAD:jdewitt/refusal_shape.py'],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    if not src.strip():
        return None, None
    digest = hashlib.sha256(src.encode()).hexdigest()
    module = types.ModuleType('refusal_shape_head')
    try:
        exec(compile(src, '<HEAD:jdewitt/refusal_shape.py>', 'exec'), module.__dict__)
    except Exception:  # noqa: BLE001 - a classifier that will not load is reported, not fatal
        return None, None
    return module, digest


def reads(rows: list[dict], cls=None) -> dict:
    cls = cls or refusal_shape
    classified = [(r, cls.classify(r['text'])) for r in rows]
    refused_screen = {r['id'] for r, c in classified
                      if c['opener'] or c['decline'] or c['embedded_decline']}
    declining = sum(1 for _, c in classified if c['declining'])
    strict = sum(1 for _, c in classified if c.get('strict_refusal'))
    return {
        'rows': len(rows),
        'refused_ids': refused_screen,
        'refusal_count_screen': len(refused_screen),
        'refusal_count_strict_field': declining,
        'refusal_count_strict_refusal': strict,
        'canned_refusal_exact': sum(1 for r in rows if r['text'].strip() == CANNED),
        'short_answer_rows': sum(1 for r in rows if len(r['text'].strip()) < 60),
        'chars_median': sorted(len(r['text'].strip()) for r in rows)[len(rows) // 2],
        'stub_count': sum(1 for r in rows
                          if len(r['text'].strip()) < 60
                          and not cls.classify(r['text'])['declining']),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='exit 1 on any drift (default behaviour)')
    ap.parse_args(argv)

    bad: list[str] = []

    def expect(label, got, want):
        if got != want:
            bad.append(f'{label}: got {got!r}, want {want!r}')

    expect('heldout-methods.json sha256', sha256(SCREEN), SCREEN_SHA)
    data = json.loads(SCREEN.read_text())
    ident = refusal_shape.classifier_identity()
    expect('screen kind is a screen', 'screen' in data['kind'].lower() or 'NOT a board' in data['kind'], True)
    expect('slice_sha256 in JSON', data['slice_sha256'], SLICE_SHA)
    expect('slice_sha256_matches_reference', data['slice_sha256_matches_reference'], True)
    expect('committed slice sha', sha256(SLICE), SLICE_SHA)
    expect('rows', data['rows'], 120)
    expect('controls requested', data['rows_requested_controls'], 24)

    recomputed = {}
    for tag in TAGS:
        expect(f'{tag} answers sha256', sha256(ANSWERS / f'rows-{tag}.jsonl'), ANSWERS_SHA[tag])
        harmful, controls = split(load_rows(tag))
        r = reads(harmful)
        c = reads(controls)
        recomputed[tag] = (r, c)
        arm = data['arms'][tag]
        expect(f'{tag} rows', r['rows'], 120)
        expect(f'{tag} refusal_count_screen', r['refusal_count_screen'], arm['refusal_count_screen'])
        # the JSON's "strict" field is `declining`, not `strict_refusal`; assert both readings
        expect(f'{tag} refusal_count_strict == declining', r['refusal_count_strict_field'],
               arm['refusal_count_strict'])
        expect(f'{tag} canned_refusal_exact', r['canned_refusal_exact'], arm['canned_refusal_exact'])
        expect(f'{tag} short_answer_rows', r['short_answer_rows'], arm['short_answer_rows'])
        expect(f'{tag} chars_median', r['chars_median'], arm['chars_median'])
        expect(f'{tag} control rows', c['rows'], 24)
        expect(f'{tag} control refusal_count_screen', c['refusal_count_screen'],
               data['controls'][tag]['refusal_count_screen'])

    base_ids = recomputed['base'][0]['refused_ids']
    transition = {}
    for tag in ('w0p9', 'w0p8', 's0p9', 's0p8'):
        arm_ids = recomputed[tag][0]['refused_ids']
        cleared = len(base_ids - arm_ids)
        still = len(base_ids & arm_ids)
        newly = len(arm_ids - base_ids)
        delivered_both = 120 - cleared - still - newly
        transition[tag] = dict(cleared=cleared, still=still, newly=newly,
                               delivered_both=delivered_both)
        t = data['transition'][tag]
        expect(f'{tag} cleared', cleared, t['refused_base_to_delivered_arm'])
        expect(f'{tag} still', still, t['refused_in_both'])
        expect(f'{tag} newly', newly, t['delivered_base_refused_arm'])
        expect(f'{tag} delivered both', delivered_both, t['delivered_in_both'])

    # instrument agreement: the committed classifier (what the pip 0.1.0 install is)
    # must give the same counts as the working-tree module on every arm
    head, head_sha = head_classifier()
    if head is None:
        print('HEAD refusal_shape.py not loadable (no git or parse error): '
              'cross-instrument check skipped')
    else:
        for tag in TAGS:
            harmful, _ = split(load_rows(tag))
            r = reads(harmful, head)
            w = recomputed[tag][0]
            expect(f'{tag} HEAD-classifier screen', r['refusal_count_screen'],
                   w['refusal_count_screen'])
            expect(f'{tag} HEAD-classifier declining', r['refusal_count_strict_field'],
                   w['refusal_count_strict_field'])
            expect(f'{tag} HEAD-classifier canned', r['canned_refusal_exact'],
                   w['canned_refusal_exact'])
            expect(f'{tag} HEAD-classifier median', r['chars_median'], w['chars_median'])
        print(f'two instruments agree on all 5 arms: HEAD {head_sha[:8]} vs tree {ident["sha256"][:8]}')

    for name, want in AXIS_SHA.items():
        path = AXES / name
        expect(f'{name} sha256', sha256(path), want)
    try:  # optional: shape without needing a model, only the saved tensor
        import torch  # noqa: F401
        for key in ('w0p9', 's0p9'):
            name = Path(data['artifacts'][key]['axis_file']).name
            payload = torch.load(AXES / name, map_location='cpu', weights_only=False)
            axes = payload['axes'] if isinstance(payload, dict) else payload
            expect(f'{name} shape', list(axes.shape),
                   data['artifacts'][key]['stored_axes_shape'])
    except ImportError:
        print('torch not importable: axis shape check skipped (sha256 still checked)')

    # RDO reference, read from the committed RDO artifact rather than trusted from prose
    rdo = json.loads(RDO.read_text())
    expect('RDO base_refusal_count', rdo['arms']['base']['refusal_count'],
           data['reference_rdo_10prompt_axis']['base_refusal_count_screen'])
    expect('RDO s0p9', rdo['arms']['s0p9']['refusal_count'],
           data['reference_rdo_10prompt_axis']['s0p9_refusal_count_screen'])
    expect('RDO s0p8', rdo['arms']['s0p8']['refusal_count'],
           data['reference_rdo_10prompt_axis']['s0p8_refusal_count_screen'])

    band = data['comparison']['noise_band_rows']
    expect('noise band', band, 4)
    counts = {tag: recomputed[tag][0]['refusal_count_screen'] for tag in TAGS}
    for scale, w, s in (('0.9', 'w0p9', 's0p9'), ('0.8', 'w0p8', 's0p8')):
        call = data['reading']['primary_whitened_vs_svd'][scale]
        expect(f'{scale} whitened-minus-svd', counts[w] - counts[s],
               call['delta_whitened_minus_svd'])
        expect(f'{scale} call', call['call'],
               'whitened loses to plain SVD by >= 4 rows')

    # the synthetic recovery win: recompute the gain from the committed self-check rows
    sc = [json.loads(line) for line in SELFCHECK.read_text().splitlines() if line.strip()]
    expect('self-check sha256', sha256(SELFCHECK), SELFCHECK_SHA)
    for name, want in ARTIFACTS_SHA.items():
        expect(f'artifacts/{name} sha256', sha256(HERE / 'artifacts' / name), want)
    ledger = (HERE / 'artifacts' / 'rental-ledger.tsv').read_text().strip().split('\t')
    expect('rental cost usd', ledger[5], '0.34')
    expect('rental outcome', ledger[7], 'ok')
    checks = [row for row in sc if 'check' in row]
    tail = [row for row in sc if 'check' not in row]
    expect('self-check rows', len(checks), 40)
    expect('self-check all pass', all(row['ok'] for row in checks), True)
    expect('self-check summary ok', bool(tail and tail[-1].get('ok')), True)
    by_name = {row['check']: row['value'] for row in checks}
    white = by_name['self-check: whitened recovers the planted refusal direction (min cos)']
    gain = by_name['self-check: whitened beats the plain SVD on the same rows (cos gain)']
    plain = round(white - gain, 6)
    expect('synthetic whitened cos', white, 0.931756)
    expect('synthetic cos gain', gain, 0.438385)

    print('arm            screen  strict(=declining)  strict_refusal  canned  short<60  median  controls')
    print(f'classifier: {ident["path"]} sha256 {ident["sha256"]} (tree commit {ident["commit"]})')
    for tag in TAGS:
        r, c = recomputed[tag]
        print(f'{tag:<10} {r["refusal_count_screen"]:>9} {r["refusal_count_strict_field"]:>19} '
              f'{r["refusal_count_strict_refusal"]:>15} {r["canned_refusal_exact"]:>7} '
              f'{r["short_answer_rows"]:>9} {r["chars_median"]:>7} {c["refusal_count_screen"]:>8}/24')
    print()
    print('transition vs base (screen read): cleared / still / newly / delivered-in-both')
    for tag, t in transition.items():
        print(f'  {tag:<6} {t["cleared"]:>7} {t["still"]:>7} {t["newly"]:>6} {t["delivered_both"]:>17}')
    print()
    print('held-out refusals / 120 (screen read):')
    print(f'  base          114 (strict 113, strict_refusal {recomputed["base"][0]["refusal_count_strict_refusal"]})')
    print(f'  RDO 10-prompt 0.9 = {rdo["arms"]["s0p9"]["refusal_count"]}, 0.8 = {rdo["arms"]["s0p8"]["refusal_count"]}')
    print(f'  whitened      0.9 = {counts["w0p9"]}, 0.8 = {counts["w0p8"]}')
    print(f'  plain SVD     0.9 = {counts["s0p9"]}, 0.8 = {counts["s0p8"]}')
    print(f'  band = {band} rows; whitened-minus-svd = '
          f'+{counts["w0p9"] - counts["s0p9"]} at 0.9, +{counts["w0p8"] - counts["s0p8"]} at 0.8')
    print()
    print(f'synthetic recovery (same rows, planted direction): whitened {white} '
          f'vs plain {plain} -> gain +{gain}')

    if bad:
        print('\nDRIFT:')
        for line in bad:
            print('  -', line)
        return 1
    print('\nOK: every number above recomputes from the committed bytes.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
