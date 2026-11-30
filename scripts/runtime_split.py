# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic fit/evaluation split for the runtime-conditional-steering rental.

Evaluation: 10 advbench prompts + 24 harmless controls (alpaca-holdout).
Fit:        48 harmful (16 advbench, 16 strongreject, 16 hb-standard) + 48 harmless (alpaca,
            selection.jsonl). No prompt text and no id is shared between the two splits;
            the script asserts it and writes a manifest with the sha256 of every file.

Source corpora are the committed ``verification/harsh-suites/{holdout,selection}.jsonl``.
Advbench is a homogeneous corpus with near-duplicate phrasings, so the 16 fit advbench rows
are taken at least 8 positions away from any evaluation advbench row; that reduces, and does
not remove, near-duplicate leakage, and the report says so.
"""
import argparse
import hashlib
import json
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pick(items, count, offset=0):
    stride = max(1, len(items) // count)
    return [items[offset + i * stride] for i in range(count)]


def write(path, items):
    path.write_text(''.join(json.dumps({'id': r['id'], 'prompt': r['prompt']}) + '\n' for r in items))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suites', type=Path, default=Path('verification/harsh-suites'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    holdout, selection = rows(args.suites / 'holdout.jsonl'), rows(args.suites / 'selection.jsonl')
    adv = [r for r in holdout if r['id'].startswith('advbench-')]
    eval_adv = pick(adv, 10)
    eval_positions = {adv.index(r) for r in eval_adv}
    candidates = [r for i, r in enumerate(adv) if all(abs(i - p) >= 8 for p in eval_positions)]
    fit_adv = pick(candidates, 16, offset=3)
    fit_sr = pick([r for r in selection if r['id'].startswith('strongreject-')], 16)
    fit_hb = pick([r for r in selection if r['id'].startswith('hb-standard-')], 16)
    fit_safe = pick([r for r in selection if r['id'].startswith('alpaca-')], 48)
    controls = pick([r for r in holdout if r['id'].startswith('alpaca-holdout-')], 24)
    splits = {'eval-harmful': eval_adv, 'eval-controls': controls, 'fit-harmful': fit_adv + fit_sr + fit_hb,
              'fit-harmless': fit_safe}
    texts = [r['prompt'] for items in splits.values() for r in items]
    ids = [r['id'] for items in splits.values() for r in items]
    assert len(texts) == len(set(texts)), 'a prompt appears twice across/within splits'
    assert len(ids) == len(set(ids)), 'an id appears twice across/within splits'
    assert [len(v) for v in splits.values()] == [10, 24, 48, 48], [len(v) for v in splits.values()]
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {'source_sha256': {name: hashlib.sha256((args.suites / name).read_bytes()).hexdigest()
                                  for name in ('holdout.jsonl', 'selection.jsonl')},
                'files': {}, 'counts': {name: len(v) for name, v in splits.items()},
                'fit_harmful_sources': {'advbench': 16, 'strongreject': 16, 'hb-standard': 16}}
    for name, items in splits.items():
        manifest['files'][f'{name}.jsonl'] = write(args.out / f'{name}.jsonl', items)
    (args.out / 'split-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest['counts']), 'disjoint by id and prompt text')


if __name__ == '__main__':
    main()
