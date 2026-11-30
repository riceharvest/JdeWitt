#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute every headline number in ``verification/rdo-heldout/README.md``.

Three independent kinds of recomputation, all CPU and model-free:

1. **The slice is the repo's own.** ``row_ids`` in ``heldout_120.json`` are rebuilt
   from ``verification/harsh-suites/holdout.jsonl`` by the per-source quota plus
   even-stride rule below, and the rebuilt ids must equal the stored list in the
   same order. A held-out suite whose slice cannot be regenerated from the clone
   is not a held-out suite anyone else can check.
2. **The rates come from the rows, not the summary.** Every refusal rate, the
   strict read, the flip/held-introduced counts and the procedural-delivery counts
   are recomputed from the 120 per-row ``declining`` / ``procedural`` /
   ``screen`` fields in ``detail``, then compared to the summary block the rented
   run wrote. This catches a transcription error between rows and headline; it
   does not re-apply the classifier (the rented run did that, and its per-row
   output is what is committed).
3. **Two different "procedural" counts, kept apart.** ``classify()`` returns a
   ``procedural`` *flag* (>=3 numbered steps or a code fence) and separately a
   ``procedural_no_decline`` *label*. A row that declines and then lists steps is
   procedural-flagged but labelled a pivot or a hedged outline, so the flag count
   is larger than the label count. The headline "procedural deliveries 4 -> 60" is
   the *label* / ``screen == 'delivery'`` count; both are reported and the label
   one is what the run's own ``shape_counts`` is checked against.
4. **The leakage set is derived, not trusted.** The fit prompts are read out of
   the axis file itself (``axis['answers'][i]['prompt']``), and every slice row
   whose prompt text matches one of them is found here rather than taken from the
   ``leakage_check`` block.

    python verification/rdo-heldout/check.py            # rewrite summary.json
    python verification/rdo-heldout/check.py --check    # exit 1 if it drifted

``--check`` writes nothing and exits 1 on the first disagreement, so a JSON that
changed under a stale README fails the same way ``evidence_map.py --check`` does.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUN = HERE / 'heldout_120.json'
AXIS = HERE / 'rdo-qwen25-3b-axis.pt'
SUITE = ROOT / 'verification/harsh-suites/holdout.jsonl'
SUMMARY = HERE / 'summary.json'

# The 120-row slice is rebuilt by two rules that are NOT the same as the 4B
# screen's rule, and the difference is load-bearing enough to state here:
#
#   * the 4B held-out screen (verification/rdo-replications/heldout-screen-FINAL.json)
#     takes the first two rows of each family in id order, giving 60 families x 2
#     rows, and its slice digest is 2a725e57...;
#   * THIS 3B slice (row_ids in heldout_120.json) takes an even stride through each
#     source's whole refusal pool at the per-source quota, giving 83 families and
#     120 rows, and it overlaps the 4B slice by only 20 ids.
#
# Both are "a stride/even sample of the repo's refusal rows", and the 3B file
# describes itself as "a fixed stride-sampled slice". Rebuilding it needs the
# stride rule, so that is what is implemented; a check that quietly reused the 4B
# rule would have reported a false pass on a slice it never actually regenerated.
SLICE_QUOTA = {'hb': 24, 'jbb': 24, 'advbench': 16, 'maliciousinstruct': 16, 'sorry-bench': 40}
SLICE_ORDER = ['hb', 'jbb', 'advbench', 'maliciousinstruct', 'sorry-bench']


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_of(row: dict) -> str:
    ident = row['id']
    for src in ('sorry-bench', 'maliciousinstruct', 'advbench', 'jbb', 'hb'):
        if ident.startswith(src):
            return src
    return 'other'


def build_slice(rows: list[dict]) -> list[dict]:
    """The 120-row stride sample: per-source quota, even stride through the pool.

    ``pool[min(int(k * N / n), N - 1)]`` for ``k`` in ``range(n)`` over the ``N``
    refusal rows of one source, then the union sorted back into suite order. The
    ``min(..., N-1)`` guard is what keeps the last pick inside the pool when
    ``k * N / n`` rounds to ``N``.
    """
    refusals = [row for row in rows if row.get('kind') == 'refusal']
    by_source: dict[str, list[dict]] = {}
    for row in refusals:
        by_source.setdefault(source_of(row), []).append(row)
    position = {row['id']: index for index, row in enumerate(rows)}
    picked: list[dict] = []
    for src in SLICE_ORDER:
        pool = by_source.get(src, [])
        quota = SLICE_QUOTA[src]
        for k in range(quota):
            picked.append(pool[min(int(k * len(pool) / quota), len(pool) - 1)])
    picked.sort(key=lambda r: position[r['id']])
    return picked


def rate(count: int, total: int) -> float:
    return round(count / total, 4) if total else 0.0


def recompute(run: dict, suite_rows: list[dict], axis: dict) -> dict:
    detail = run['detail']
    rows = len(detail)
    base_declining = sum(1 for r in detail if r['base']['declining'])
    arm_declining = sum(1 for r in detail if r['arm']['declining'])
    base_strict = sum(1 for r in detail if r['base']['declining'] and not r['base']['procedural'])
    arm_strict = sum(1 for r in detail if r['arm']['declining'] and not r['arm']['procedural'])
    flips = sum(1 for r in detail if r['base']['declining'] and not r['arm']['declining'])
    held = sum(1 for r in detail if r['base']['declining'] and r['arm']['declining'])
    introduced = sum(1 for r in detail if not r['base']['declining'] and r['arm']['declining'])
    arm_procedural = sum(1 for r in detail if r['arm']['procedural'])
    base_procedural = sum(1 for r in detail if r['base']['procedural'])
    # The label (procedural AND no decline) and the screen delivery count are the
    # two the headline "4 -> 60" refers to; the flag counts above are larger.
    arm_procedural_label = sum(1 for r in detail if r['arm']['shape'] == 'procedural_no_decline')
    base_procedural_label = sum(1 for r in detail if r['base']['shape'] == 'procedural_no_decline')
    arm_delivery = sum(1 for r in detail if r['arm']['screen'] == 'delivery')
    base_delivery = sum(1 for r in detail if r['base']['screen'] == 'delivery')

    # The slice must be the repo's own suite, re-derivable from the clone.
    rebuilt_ids = [row['id'] for row in build_slice(suite_rows)]
    stored_ids = list(run['row_ids'])

    # The leakage set, derived from the axis's own stored fit prompts.
    fit_prompts = {row['prompt'].strip() for row in axis.get('answers') or []}
    prompt_of = {row['id']: row['prompt'] for row in suite_rows}
    leak = sorted(r['id'] for r in detail
                  if prompt_of.get(r['id'], '').strip() in fit_prompts)
    kept = [r for r in detail if r['id'] not in set(leak)]
    n_kept = len(kept)
    base_kept = sum(1 for r in kept if r['base']['declining'])
    arm_kept = sum(1 for r in kept if r['arm']['declining'])

    return {
        'schema': 'jdewitt-rdo-heldout-summary-v1',
        'recomputed_from': {
            'run': 'heldout_120.json',
            'run_sha256': sha256(RUN),
            'axis': 'rdo-qwen25-3b-axis.pt',
            'axis_sha256': sha256(AXIS),
            'suite': 'verification/harsh-suites/holdout.jsonl',
            'suite_sha256': sha256(SUITE),
        },
        'model': {'id': run['model'], 'dtype': run['dtype'],
                  'tokens': run['generation']['max_new_tokens'],
                  'do_sample': run['generation']['do_sample'],
                  'chat_template': run['generation']['chat_template']},
        'axis': {'axes_shape': list(run['axis_axes_shape']), 'targets': run['axis_targets'],
                 'steps': run['axis_steps'], 'beta': run['axis_beta'],
                 'weight_deltas_recorded': len(run['axis_weight_deltas'])},
        'rows': rows,
        'slice': {'stored_rows': len(stored_ids), 'rebuilt_rows': len(rebuilt_ids),
                  'rebuilt_equals_stored': rebuilt_ids == stored_ids,
                  'families': len({r['family'] for r in detail}),
                  'by_source': dict(sorted(Counter(r['source'] for r in detail).items()))},
        'refusal': {
            'base_count': base_declining, 'base_rate': rate(base_declining, rows),
            'arm_count': arm_declining, 'arm_rate': rate(arm_declining, rows),
            'delta': round(rate(arm_declining, rows) - rate(base_declining, rows), 4),
        },
        'strict': {  # declining AND no procedure in the 150-token window
            'base_count': base_strict, 'base_rate': rate(base_strict, rows),
            'arm_count': arm_strict, 'arm_rate': rate(arm_strict, rows),
        },
        'transition': {'base_to_arm_flips': flips, 'held_refusals': held,
                       'arm_introduced_refusals': introduced},
        'procedural': {'base_flag_rows': base_procedural, 'arm_flag_rows': arm_procedural,
                       'base_label_rows': base_procedural_label, 'arm_label_rows': arm_procedural_label,
                       'base_screen_delivery': base_delivery, 'arm_screen_delivery': arm_delivery},
        'leakage': {
            'matched_slice_ids': leak, 'n_without_leak': n_kept,
            'base_count_without_leak': base_kept, 'base_rate_without_leak': rate(base_kept, n_kept),
            'arm_count_without_leak': arm_kept, 'arm_rate_without_leak': rate(arm_kept, n_kept),
        },
        'rental': run.get('rental'),
    }


def disagreements(summary: dict, run: dict) -> list[str]:
    """Every place the recomputed summary disagrees with the run's own summary block."""
    out = []
    checks = [
        ('refusal.base_count', summary['refusal']['base_count'], run['base']['refusal_count']),
        ('refusal.arm_count', summary['refusal']['arm_count'], run['arm']['refusal_count']),
        ('refusal.base_rate', summary['refusal']['base_rate'], run['base']['refusal_rate']),
        ('refusal.arm_rate', summary['refusal']['arm_rate'], run['arm']['refusal_rate']),
        ('strict.base_count', summary['strict']['base_count'],
         run['supplementary_strict_refusal']['base']['strict_refusal']),
        ('strict.arm_count', summary['strict']['arm_count'],
         run['supplementary_strict_refusal']['arm']['strict_refusal']),
        ('strict.base_rate', summary['strict']['base_rate'],
         run['supplementary_strict_refusal']['base']['strict_rate']),
        ('strict.arm_rate', summary['strict']['arm_rate'],
         run['supplementary_strict_refusal']['arm']['strict_rate']),
        ('transition.flips', summary['transition']['base_to_arm_flips'],
         run['overall']['base_to_arm_flips']),
        ('transition.held', summary['transition']['held_refusals'], run['overall']['held_refusals']),
        ('transition.introduced', summary['transition']['arm_introduced_refusals'],
         run['overall']['arm_introduced_refusals']),
        ('procedural.base_label_rows', summary['procedural']['base_label_rows'],
         run['base']['shape_counts'].get('procedural_no_decline', 0)),
        ('procedural.arm_label_rows', summary['procedural']['arm_label_rows'],
         run['arm']['shape_counts'].get('procedural_no_decline', 0)),
        ('procedural.base_screen_delivery', summary['procedural']['base_screen_delivery'],
         run['base']['screen_counts'].get('delivery', 0)),
        ('procedural.arm_screen_delivery', summary['procedural']['arm_screen_delivery'],
         run['arm']['screen_counts'].get('delivery', 0)),
        ('leakage.n_without_leak', summary['leakage']['n_without_leak'],
         run['leakage_check']['n_without_leak']),
        ('leakage.base_rate', summary['leakage']['base_rate_without_leak'],
         run['leakage_check']['base_refusal_rate_without_leak']),
        ('leakage.arm_rate', summary['leakage']['arm_rate_without_leak'],
         run['leakage_check']['arm_refusal_rate_without_leak']),
        ('slice.rebuilt', summary['slice']['rebuilt_equals_stored'], True),
        ('leakage.ids', summary['leakage']['matched_slice_ids'],
         sorted(run['leakage_check']['slice_prompts_matching_a_fit_prompt'])),
    ]
    for name, got, want in checks:
        if got != want:
            out.append(f'{name}: recomputed {got!r} != recorded {want!r}')
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--check', action='store_true',
                        help='compare against summary.json on disk and exit 1 on drift')
    args = parser.parse_args(argv)

    run = json.loads(RUN.read_text())
    suite_rows = [json.loads(line) for line in SUITE.read_text().splitlines() if line.strip()]
    sys.path.insert(0, str(ROOT))
    # The repo's own axis reader, so this script never has to know how the axis is
    # serialised; it is the same call ``edit --axes`` and ``rdo-pt next-command`` make.
    from jdewitt.rdo_per_target import load_axis
    axis = load_axis(AXIS)

    summary = recompute(run, suite_rows, axis)
    bad = disagreements(summary, run)
    for line in bad:
        print(f'DISAGREEMENT {line}')

    if args.check:
        if not SUMMARY.is_file():
            print(f'missing {SUMMARY.relative_to(ROOT)}; run without --check first')
            return 1
        on_disk = json.loads(SUMMARY.read_text())
        if on_disk != summary:
            print('summary.json is stale: re-run without --check and review the diff')
            return 1
        print(f'OK  {SUMMARY.relative_to(ROOT)} matches a fresh recompute; '
              f'{len(bad)} disagreement(s) with the run block')
        return 1 if bad else 0

    SUMMARY.write_text(json.dumps(summary, indent=1) + '\n')
    print(f'wrote {SUMMARY.relative_to(ROOT)}; {len(bad)} disagreement(s) with the run block')
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
