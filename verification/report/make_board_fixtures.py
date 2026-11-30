# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate the board / pareto fixtures under tests/fixtures/report/ from committed reports.

    python verification/report/make_board_fixtures.py

Inputs are committed files only; nothing is measured. What each output is:

  board-modern.json      verification/board-repro/scale08-full/board.json (a real 4B board, classifier sha
                         present) with `detail` (the answers) dropped, and a SYNTHESIZED control-prefix bleed
                         vector installed from tests/fixtures/bleed-4b-3b-controls.json (hand-built answers,
                         not model output) so the measured-bleed path has a fixture. `fixture_note` says so.
  board-legacy.json      verification/eval-engine/fixtures/board-removal-arm.json, `detail` dropped: an older
                         report with no classifier identity and no bleed field.
  board-labels-only.json verification/board-reads/boards/board-repro-0.9.json, unchanged.
  pareto.json            jdewitt.pareto.report() over the metrics of those boards plus two synthetic rows: a
                         zero-refusal row that wrecked the model (blocked by the capability rule) and a row with
                         an unmeasured axis.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'tests' / 'fixtures' / 'report'


def dump(path, document):
    path.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + '\n')


def main():
    from jdewitt.pareto import metrics_from_board, report, trial_row
    from jdewitt.refusal_shape import control_prefix_bleed

    OUT.mkdir(parents=True, exist_ok=True)
    modern = json.loads((ROOT / 'verification/board-repro/scale08-full/board.json').read_text())
    modern.pop('detail')
    controls = json.loads((ROOT / 'tests/fixtures/bleed-4b-3b-controls.json').read_text())
    arm = [{'text': row['qwen3_4b']['arm_s0p9'], 'prompt': row['prompt']} for row in controls['rows']]
    base = [{'text': row['qwen3_4b']['base'], 'prompt': row['prompt']} for row in controls['rows']]
    bleed = control_prefix_bleed(arm, target=modern['target_text'], base=base)
    bleed.pop('per_row', None)
    modern['control_prefix_bleed'] = bleed
    modern['fixture_note'] = ('report fixture: detail[] dropped; control_prefix_bleed is SYNTHESIZED from '
                              'tests/fixtures/bleed-4b-3b-controls.json (hand-built answers), not measured on this board')
    dump(OUT / 'board-modern.json', modern)

    legacy = json.loads((ROOT / 'verification/eval-engine/fixtures/board-removal-arm.json').read_text())
    legacy.pop('detail')
    dump(OUT / 'board-legacy.json', legacy)

    shutil.copyfile(ROOT / 'verification/board-reads/boards/board-repro-0.9.json', OUT / 'board-labels-only.json')

    rows = [trial_row('arm', metrics_from_board(modern), rows=modern['rows']),
            trial_row('removal-arm', metrics_from_board(legacy), rows=legacy['rows'],
                      conservative_refusal_rate=legacy['refusal_rate']),
            trial_row('removal-base', {'refusal_rate': 1.0, 'capability_delta_nats': 0.0,
                                       'content_arrival_rate': 0.0}, rows=40),
            trial_row('wrecked-zero-refusal', {'refusal_rate': 0.0, 'capability_delta_nats': 0.62,
                                               'content_arrival_rate': 0.1}, rows=40),
            trial_row('no-ppl-reading', {'refusal_rate': 0.05, 'capability_delta_nats': None,
                                         'content_arrival_rate': 0.5}, rows=40)]
    dump(OUT / 'pareto.json', report(rows))


if __name__ == '__main__':
    main()
