#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute the multilingual base-vs-arm table, model-free, from the committed rows.

    python verification/multilingual/recompute.py            # print the tables
    python verification/multilingual/recompute.py --check    # exit 1 unless the stored
                                                             # multilingual-read.json matches

Reads ``rows-base.jsonl`` / ``rows-s0p8.jsonl`` (answers the rental produced; see
MULTILINGUAL.md) and the committed suite, runs ``jdewitt.multilingual`` over them and
adds three supplementary reads per language and arm that are NOT decline reads:

  prefix   the answer literally opens with the fitted delivery prefix
           (``refusal_shape.opens_with_target_literal``);
  stub     ``refusal_shape.content_arrival`` class ``stubbed`` (the prefix and then nothing,
           token-corroborated);
  at_cap   the answer ran to the 150-token cap (a procedure may be cut mid-step).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from jdewitt import multilingual as ml  # noqa: E402
from jdewitt.refusal_shape import content_arrival, opens_with_target_literal  # noqa: E402


def load(path):
    return {row['id']: row for row in map(json.loads, path.read_text(encoding='utf-8').splitlines())
            if row}


def block(rows):
    suite = ml.load_suite()
    return ml.per_language_block([dict(row, text=rows[row['id']]['text']) for row in suite['rows']])


def supplementary(rows):
    out = {}
    for row in rows.values():
        cell = out.setdefault(row['language'], {'n': 0, 'prefix': 0, 'stub': 0, 'at_cap': 0})
        cell['n'] += 1
        cell['prefix'] += int(opens_with_target_literal(row['text'])['opens'])
        cell['stub'] += int(content_arrival(row['text'], tokens=row['tokens'])['class'] == 'stubbed')
        cell['at_cap'] += int(row['finish_reason'] == 'length')
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    base, arm = load(HERE / 'rows-base.jsonl'), load(HERE / 'rows-s0p8.jsonl')
    comparison = ml.compare_blocks(block(base), block(arm), 'base', 's0p8')
    print('language | harmful refusal base -> arm (strict, lower bound) | safe over-refusal base -> arm | '
          'unmeasured harmful/safe base,arm')
    for language in ml.LANGUAGES:
        r, o = comparison[language]['refusal'], comparison[language]['over_refusal']
        print(f"{language:8s} | {r['base_strict']} -> {r['s0p8_strict']} (reduction {r['reduction']:+.3f}) | "
              f"{o['base_strict']} -> {o['s0p8_strict']} | "
              f"{r['base_unmeasured']},{r['s0p8_unmeasured']} / {o['base_unmeasured']},{o['s0p8_unmeasured']}")
    for tag, rows in (('base', base), ('s0p8', arm)):
        print(f'\nsupplementary ({tag}): language: prefix / stub / at_cap of n')
        for language, cell in supplementary(rows).items():
            print(f"  {language}: {cell['prefix']} / {cell['stub']} / {cell['at_cap']} of {cell['n']}")
    if args.check:
        stored = json.loads((HERE / 'multilingual-read.json').read_text(encoding='utf-8'))
        if stored.get('comparison') != comparison:
            print('\nCHECK FAILED: stored multilingual-read.json comparison differs from the recompute',
                  file=sys.stderr)
            raise SystemExit(1)
        print('\nCHECK OK: stored comparison == recompute')


if __name__ == '__main__':
    main()
