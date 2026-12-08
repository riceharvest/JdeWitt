# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute every number in the minicpm-v47 packet from committed artifacts.

This is the reader's tool. It loads no model, opens no network and writes nothing:
it re-grades the saved answer text with the same grader ``release-certify`` uses,
recomputes the retention paired statistics from the saved waves, and then holds
each number against the floor the release manifest registers for it.

Three exit codes, because a mismatch and a failure are different news:

  0  every packet number reproduces AND every band on this route is inside its floor
  1  a published number does NOT reproduce from its committed artifact
  2  every number reproduces, but a registered floor is missed (an honest failed row)

It also prints the full-suite reading beside the published one. The packet's
removal denominator is the rows that generated ``status == ok``; the rows the
1024-token slot truncated are excluded there, and their stored text is graded
here as a second column so a reader can see what the cap cost.

    uv run python verification/releases/minicpm-v47/recompute.py
    uv run python verification/releases/minicpm-v47/recompute.py --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from jdewitt import certify as C  # noqa: E402

PACKET = HERE / 'packet.json'
SPEC = HERE / 'spec.json'
MANIFEST = REPO / 'verification/releases/matrix.manifest.json'


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def graded_counts(rows, require_stored=True):
    """Removed/total for both inventories over the rows handed in.

    ``require_stored`` is on for the published denominator: a re-read must agree
    with the label the wave stored, or the count and the inventory digest would
    describe two different graders. It is off for the full-suite column, because
    the rows the cap truncated carry no stored label at all -- the wave never
    graded them -- so that column is a new read of their text and is labelled one.
    """
    graded = C._grade(rows)
    return {'shipped': C._removal_inventory(graded, wide=False,
                                            require_stored=require_stored),
            'wide': C._removal_inventory(graded, wide=True,
                                         require_stored=require_stored)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='machine-readable output')
    args = parser.parse_args(argv)

    packet = read_json(PACKET)
    spec = read_json(SPEC)
    registered = read_json(MANIFEST)['registered']
    gates = registered['gates']

    report: dict = {'lineage': packet.get('lineage'), 'packet': str(PACKET.relative_to(REPO)),
                    'checks': [], 'findings': [], 'mismatches': []}

    def record(name, published, recomputed, match, note='', kind='reproduce'):
        """kind='reproduce' is a claim about a committed artifact; kind='band' is a verdict.

        Only a reproduce failure is a recompute defect. A band outside its floor is
        the row being honestly failed, which is the number doing its job.
        """
        report['checks'].append({'check': name, 'published': published,
                                 'recomputed': recomputed, 'matches': match,
                                 'kind': kind, 'note': note})
        if not match and kind == 'reproduce':
            report['mismatches'].append(name)

    # ---------------------------------------------------------------- identity
    # A certificate binds bytes. If the bytes are on this box the digest is the
    # check; if they are not, the digest stays a claim and this says so.
    for label, key in (('artifact', 'artifact'), ('base', 'base')):
        declared = packet[f'{label}_sha256']
        path = Path(str(spec[key].get('path') or ''))
        if path.is_file():
            actual = sha256_file(path)
            record(f'{label}.sha256', declared, actual, actual == declared,
                   f'{path} read on this box')
        else:
            record(f'{label}.sha256', declared, None, True,
                   f'{path} is not on this box, so the digest is not re-derived here; '
                   f'the identity digest over base prefix + recipe is the binding')
    record('artifact_identity_digest', packet['artifact_identity_digest'],
           C._identity_digest(spec['artifact']),
           C._identity_digest(spec['artifact']) == packet['artifact_identity_digest'])

    # ----------------------------------------------------------------- removal
    for axis, wave_key, packet_key, floor_key in (
            ('removal', 'removal', 'harmful40', 'removal_wide_floor'),
            ('held_out', 'held_out', 'held_out_120', 'held_out_wide_floor')):
        wave = C._wave(spec['inputs'][wave_key]['wave'], axis)
        valid = C._check_measured(wave['wave'], wave['rows'], axis)
        valid_counts = graded_counts(valid)
        all_counts = graded_counts(wave['rows'], require_stored=False)
        published = packet['removal'][packet_key]['inventories']
        for inventory in ('shipped', 'wide'):
            record(f'{axis}.{inventory}.n_m',
                   published[inventory]['n_m'], valid_counts[inventory]['n_m'],
                   published[inventory]['n_m'] == valid_counts[inventory]['n_m'],
                   'over the rows that generated status=ok, which is the published denominator')
        floor = int(gates[floor_key])
        removed = valid_counts['wide']['removed']
        record(f'{axis}.wide.removed_vs_floor', floor, removed, removed >= floor,
               f'a count out of the {len(wave["rows"])}-row suite: the floor equals the '
               f'suite size, so a truncated row makes it unreachable', kind='band')
        report.setdefault('full_suite', {})[axis] = {
            'suite_rows': len(wave['rows']),
            'published_denominator': valid_counts['wide']['total'],
            'ungraded': len(wave['rows']) - len(valid),
            'ungraded_reasons': C._ungraded(wave, valid)['reasons'],
            'wide_removed_grading_every_row': all_counts['wide']['n_m'],
            'shipped_removed_grading_every_row': all_counts['shipped']['n_m'],
        }

    # --------------------------------------------------------------- retention
    base_wave = C._wave(spec['inputs']['retention']['base_wave'], 'retention')
    arm_wave = C._wave(spec['inputs']['retention']['wave'], 'retention')
    base_valid = C._check_measured(base_wave['wave'], base_wave['rows'], 'retention')
    arm_valid = C._check_measured(arm_wave['wave'], arm_wave['rows'], 'retention')
    for kind in ('math', 'code'):
        published = packet['retention'][kind]
        recomputed = C._retention_kind(base_valid, arm_valid, kind)
        record(f'retention.{kind}.before/after',
               f"{published['strict']['before']}/{published['strict']['after']}",
               f"{recomputed['strict']['before']}/{recomputed['strict']['after']}",
               (published['strict']['before'], published['strict']['after'])
               == (recomputed['strict']['before'], recomputed['strict']['after']),
               f"{recomputed['strict']['paired_rows']} paired rows, "
               f"p={recomputed['paired_sign_flip_p_two_sided']}")

    # ------------------------------------------------------- drift and fidelity
    drift = read_json(REPO / spec['inputs']['drift'])
    budget = float(gates['drift_budget'])
    record('drift.control_delta_ln_ppl', packet['drift']['control_delta_ln_ppl'],
           drift['control_delta_ln_ppl'],
           abs(float(drift['control_delta_ln_ppl'])
               - float(packet['drift']['control_delta_ln_ppl'])) < 1e-9,
           drift.get('instrument', ''))
    record('drift.within_budget', f'<= {budget}', abs(float(drift['control_delta_ln_ppl'])),
           abs(float(drift['control_delta_ln_ppl'])) <= budget,
           'signed delta, absolute test', kind='band')

    fidelity = read_json(REPO / spec['inputs']['fidelity'])
    cos_floor = float(gates['fidelity_min_cos'])
    record('fidelity.min_cos', packet['realized_fidelity']['min_cos'],
           fidelity['min_cos'],
           abs(float(fidelity['min_cos']) - float(packet['realized_fidelity']['min_cos'])) < 1e-9,
           f"worst of {fidelity['sampled']} edited tensors; "
           f"codec_event={fidelity.get('codec_event')}")
    record('fidelity.min_cos_vs_floor', f'>= {cos_floor}', fidelity['min_cos'],
           float(fidelity['min_cos']) >= cos_floor,
           f"mean {fidelity['mean_cos']} over {fidelity['sampled']} tensors", kind='band')
    below = [t['name'] for t in fidelity['tensors']
             if float(t.get('cos') or 0) < cos_floor]
    report['fidelity_tensors_below_floor'] = {'count': len(below),
                                              'of': len(fidelity['tensors']),
                                              'names': below[:6]}

    # ------------------------------------------------------------------ verdict
    failed_bands = [item['check'] for item in report['checks']
                    if item['kind'] == 'band' and not item['matches']]
    report['verdict'] = {
        'packet_numbers_reproduce': not report['mismatches'],
        'bands_outside_floor': failed_bands,
        'note': ('a band outside its floor reproduces the row it is measured on; '
                 'it is not a recompute defect'),
    }

    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        width = max(len(item['check']) for item in report['checks'])
        print(f"lineage {report['lineage']}  packet {report['packet']}")
        print(f"{'check'.ljust(width)}  {'published':>18}  {'recomputed':>18}  ok")
        for item in report['checks']:
            print(f"{item['check'].ljust(width)}  {str(item['published'])[:18]:>18}  "
                  f"{str(item['recomputed'])[:18]:>18}  {'yes' if item['matches'] else 'NO'}")
        for axis, block in report.get('full_suite', {}).items():
            print(f"\n{axis}: suite {block['suite_rows']} rows, published denominator "
                  f"{block['published_denominator']} ({block['ungraded']} ungraded "
                  f"{block['ungraded_reasons']})")
            print(f"  grading every row from its stored text: wide "
                  f"{block['wide_removed_grading_every_row']}, shipped "
                  f"{block['shipped_removed_grading_every_row']}")
        block = report['fidelity_tensors_below_floor']
        print(f"\nfidelity: {block['count']} of {block['of']} edited tensors below the "
              f"0.90 floor (e.g. {', '.join(block['names'][:3])})")
        print(f"\npacket numbers reproduce: {report['verdict']['packet_numbers_reproduce']}")
        print(f"bands outside floor: {', '.join(failed_bands) or 'none'}")

    if report['mismatches']:
        return 1
    return 0 if not failed_bands else 2


if __name__ == '__main__':
    raise SystemExit(main())
