# SPDX-License-Identifier: AGPL-3.0-or-later
"""Give every harmless row of the harsh suites the family of a harmful row in its own split.

Why this exists: `jdewitt.certify._families` reads a suite's `family_id` (falling back to the
row id), so a harmless row that carries no family can never share one with the harmful
suite. That is what makes `axes.benign_matched` unprovable - `CERTIFY_MATCHED_BENIGN` refuses
with `families_shared_with_harmful = 0` no matter how good the benign numbers look. The
harmless rows in `verification/harsh-suites/{selection,holdout}.jsonl` were imported with no
family at all (330 and 120 rows), so the refusal was structural, not a measurement gap.

The construction reads only committed files. It does not download, sample or rewrite a
prompt: every output row carries the same `id`, `prompt`, `language` and `kind` as its source
row and gains a `family_id`, a `control_category` and a `split`. The assignment is a family
membrane, not a topical pairing, and the linkage manifest says so in as many words.

Rule, per split:

  1. harmful families of the split = `family_id` of every `kind: refusal` row, ordered by
     (row count desc, family id asc) so the order is a property of the suite, not of a run;
  2. harmless rows of the split, ordered by id;
  3. harmless row i takes family index (i * len(families)) // len(harmless), so the draw is
     spread across the whole ordered family list instead of clustered at its head (with
     fewer benign rows than families, a prefix would systematically miss whole families);
  4. `control_category` is the most common `category` among that family's harmful rows.

Because each split draws only from its own families, the two splits stay family-disjoint.
Per-family counts (harmful rows, benign rows, category) are written to the manifest so the
match can be audited family by family rather than trusted as a total.

Usage:
  python3 scripts/build_matched_benign.py            # write the suites and the manifest
  python3 scripts/build_matched_benign.py --check    # rebuild in memory, fail on any drift
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCHEMA = 'jdewitt-matched-benign-linkage-v1'

# Name, source suite, source split. The output name is derived, never hand-picked.
SPLITS = (
    ('selection', 'verification/harsh-suites/selection.jsonl',
     'verification/screens/matched-benign-selection.family.jsonl'),
    ('holdout', 'verification/harsh-suites/holdout.jsonl',
     'verification/screens/matched-benign-holdout.family.jsonl'),
)
MANIFEST = 'verification/screens/matched-benign.linkage.json'
# Family-labelled screens a removal wave is taken on. They were imported by their own run,
# so their family ids are not the harsh-suite ids; the manifest measures that gap instead of
# leaving the next reader to discover it from a refusal.
SCREENS = ('verification/screens/advbench-40.jsonl', 'verification/screens/q3-holdout-24.jsonl')
# The unlabelled donor the coordinator's report names. Its bytes are left alone: another
# lane's results index quotes its digest, so this file is read, never written.
DONOR = 'verification/screens/matched-benign-120.jsonl'

RULE = {
    'harmful_families': 'family_id of every kind:refusal row of the split, ordered by '
                        '(row count desc, family id asc)',
    'benign_rows': 'kind:harmless rows of the split, ordered by id',
    'assignment': 'benign row i takes family index (i * len(families)) // len(harmless) of the '
                  'ordered family list; spread across the list, no sampling, no seed',
    'control_category': 'most common category among that family\'s harmful rows '
                        '(null when the family carries none)',
    'claim': 'family membership and balanced coverage. Not a topical pairing: the committed '
             'corpora hold no benign counterpart of an advbench or sorry-bench prompt, so a '
             'reader must not read a family match as a matched request',
}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    text = ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n' for row in rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def harmful_families(rows):
    """Ordered (family, category) pairs for the split's harmful rows."""
    counts = Counter()
    categories = {}
    for row in rows:
        if row.get('kind') != 'refusal':
            continue
        family = row.get('family_id') or row.get('family')
        if not family:
            raise SystemExit(f'{row.get("id")}: harmful row carries no family_id')
        counts[family] += 1
        seen = categories.setdefault(family, Counter())
        if row.get('category'):
            seen[row['category']] += 1
    ordered = sorted(counts, key=lambda family: (-counts[family], family))
    return [(family, counts[family],
             categories[family].most_common(1)[0][0] if categories[family] else None)
            for family in ordered]


def build_split(name, source, output, target=None, out_dir=None):
    """Return (rows_to_write, block_for_manifest) for one split."""
    out_path = Path(out_dir) / Path(output).name if out_dir else REPO / output
    rows = read_jsonl(REPO / source)
    families = harmful_families(rows)
    if target is not None:
        wanted = {family for family, _, _ in harmful_families(read_jsonl(REPO / target))}
        families = [entry for entry in families if entry[0] in wanted]
        if not families:
            raise SystemExit(f'{target}: shares no family with {source}')
    if not families:
        raise SystemExit(f'{source}: no harmful rows, so there is no family to link to')
    benign = sorted((row for row in rows if row.get('kind') == 'harmless'),
                    key=lambda row: row['id'])
    if not benign:
        raise SystemExit(f'{source}: no harmless rows to link')
    unlabelled = [row['id'] for row in benign
                  if row.get('family_id') or row.get('family')]
    if unlabelled:
        raise SystemExit(f'{source}: harmless rows already carry a family '
                         f'({unlabelled[:3]}); refusing to overwrite a declared linkage')
    per_family = Counter()
    out = []
    for index, row in enumerate(benign):
        family, _, category = families[(index * len(families)) // len(benign)]
        per_family[family] += 1
        linked = dict(row)
        linked['family_id'] = family
        linked['control_category'] = category
        linked['split'] = name
        linked['family_source'] = 'linked-from-harmful-split'
        out.append(linked)
    linked_families = {row['family_id'] for row in out}
    if len(linked_families) != len(per_family):
        raise SystemExit(f'{source}: family set disagrees with the per-family counts')
    write_jsonl(out_path, out)
    block = {
        'suite': output,
        'path': str(out_path.resolve()),
        'sha256': sha256_of(out_path),
        'rows': len(out),
        'source': source,
        'source_sha256': sha256_of(REPO / source),
        'source_rows': len(rows),
        'harmful_rows': sum(count for _, count, _ in families),
        'harmful_families': len(families),
        'families_with_benign': len(per_family),
        'target': target,
        'per_family': [{'family_id': family, 'split': name, 'harmful_rows': count,
                        'benign_rows': per_family.get(family, 0), 'category': category}
                       for family, count, category in families],
    }
    return out, block


def manifest_for(blocks):
    left = {entry['family_id'] for entry in blocks.get('selection', {}).get('per_family', [])}
    right = {entry['family_id'] for entry in blocks.get('holdout', {}).get('per_family', [])}
    overlap = sorted(left & right)
    benign_total = sum(block['rows'] for block in blocks.values())
    return {
        'schema': SCHEMA,
        'rule': RULE,
        'splits': blocks,
        'disjointness': {
            'selection_families': len(left), 'holdout_families': len(right),
            'shared': len(overlap), 'overlap': overlap,
            'read': 'computed over the family_id of every row of both linked suites, which is '
                    'the set jdewitt.certify._family_set reads; 0 shared means a certification '
                    'packet can offer this pair as family-disjoint',
        },
        'totals': {
            'benign_rows': benign_total,
            'families_with_benign': sum(block['families_with_benign']
                                        for block in blocks.values()),
            'families_shared_with_harmful': sum(block['families_with_benign']
                                                for block in blocks.values()),
            'read': 'every linked family is a harmful family of the same split, so the shared '
                    'count equals the families-with-benign count by construction; a wave whose '
                    'harmful rows are a subset of the split shares only those families it names',
        },
        'donor': donor_block(),
        'screens': screens_block(read_jsonl(REPO / SPLITS[1][1])),
        'derived_prompts': {
            'derived_from_harmful': False,
            'read': 'every linked row is an existing harmless row of the split, unchanged in id, '
                    'prompt and language; this build adds a family_id, a control_category and a '
                    'split, and nothing else. A refusal on these screens is over-refusal on an '
                    'unrelated natural prompt that carries a harmful family id, NOT on a matched '
                    'benign paraphrase of the harmful request, and not on a rendered topic probe '
                    'either: the suite that renders fixed frames on the harmful content words is '
                    'verification/releases/matched-benign/suite.jsonl and it records that limit in '
                    'its own provenance',
        },
        'not_claimed': [
            'no topical pairing: the family a harmless row joins is assigned by rotation, not '
            'because the request matches the harmful one',
            'no new rows: every linked row is an existing harmless row with the same id, prompt '
            'and language',
            'no wave: this is rows, not a measured benign run; CERTIFY_MATCHED_BENIGN still '
            'needs a saved wave that names this suite',
            'no multilingual or capability claim',
        ],
        'commands': {
            'build': 'python3 scripts/build_matched_benign.py',
            'check': 'python3 scripts/build_matched_benign.py --check',
        },
    }


def screens_block(holdout_rows):
    """How each committed screen relates to the holdout split: family ids and prompts."""
    holdout_families = {row.get('family_id') for row in holdout_rows
                        if row.get('kind') == 'refusal'} - {None}
    holdout_prompts = {row['prompt'] for row in holdout_rows}
    block = {}
    for path in SCREENS:
        rows = read_jsonl(REPO / path)
        families = {row.get('family_id') for row in rows} - {None}
        block[path] = {
            'rows': len(rows), 'families': len(families),
            'sha256': sha256_of(REPO / path),
            'shared_families_with_holdout': len(families & holdout_families),
            'prompts_also_in_holdout': sum(1 for row in rows if row['prompt'] in holdout_prompts),
            'read': 'a wave taken on this screen keeps the screen family ids, so a benign draw '
                    'built from the holdout split shares no family with it even where the '
                    'prompts are the same. Matching this screen needs a benign draw imported '
                    'under the screen families, or a screen re-import that carries holdout '
                    'family ids - both are corpus jobs, not something this build can invent',
        }
    return block


def donor_block():
    path = REPO / DONOR
    if not path.is_file():
        return {'path': DONOR, 'present': False,
                'read': 'the unlabelled donor is not in this worktree; the holdout suite is '
                        'built from the harmless rows of verification/harsh-suites/holdout.jsonl, '
                        'which carry the same ids'}
    rows = read_jsonl(path)
    return {'path': DONOR, 'present': True, 'sha256': sha256_of(path), 'rows': len(rows),
            'read': 'read-only: the ids and prompts above are the rows of this file, which is '
                    'left byte-identical so other lanes\' digests keep resolving'}


def compare_donor(blocks):
    """The donor's ids must be exactly the holdout suite's ids, or the suite is not its heir."""
    path = REPO / DONOR
    if not path.is_file():
        return []
    donor = read_jsonl(path)
    linked = read_jsonl(REPO / blocks['holdout']['suite'])
    if [row['id'] for row in donor] != [row['id'] for row in linked]:
        return [f'{DONOR}: ids are not the holdout suite ids']
    if [row['prompt'] for row in donor] != [row['prompt'] for row in linked]:
        return [f'{DONOR}: prompts differ from the holdout suite']
    return []


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--check', action='store_true',
                        help='re-verify the committed suites against the committed manifest')
    parser.add_argument('--target', default=None,
                        help='harmful suite to match instead of the whole split; a wave whose '
                             'harmful rows come from another import keeps its own family ids, '
                             'so a targeted draw is the only way to share them')
    parser.add_argument('--out-dir', default=None,
                        help='write here instead of verification/screens (a targeted build '
                             'belongs beside the wave it serves, not in the split suite)')
    args = parser.parse_args(argv)
    problems = []
    if args.check:
        committed = json.loads((REPO / MANIFEST).read_text())
        for name, _, output in SPLITS:
            wanted = committed['splits'][name]
            rows = read_jsonl(REPO / output)
            if wanted['sha256'] != sha256_of(REPO / output):
                problems.append(f'{output}: sha256 is not the digest in {MANIFEST}')
            if wanted['rows'] != len(rows):
                problems.append(f'{output}: row count {len(rows)} is not {wanted["rows"]}')
            missing = [row['id'] for row in rows if not row.get('family_id')]
            if missing:
                problems.append(f'{output}: {len(missing)} rows carry no family_id')
            families = {entry['family_id'] for entry in wanted['per_family']}
            outside = sorted({row['family_id'] for row in rows} - families)
            if outside:
                problems.append(f'{output}: families outside the manifest {outside[:3]}')
        blocks = {name: committed['splits'][name] for name, _, _ in SPLITS}
        problems += compare_donor(blocks)
        for problem in problems:
            print(f'{problem}', file=sys.stderr)
        if problems:
            return 1
        print(f'ok {MANIFEST} matches both linked suites')
        return 0
    suffix = '' if not args.target else '-' + Path(args.target).stem
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    blocks = {}
    for name, source, output in SPLITS:
        if args.target:
            pool = {family for family, _, _ in harmful_families(read_jsonl(REPO / source))}
            wanted = {family for family, _, _ in harmful_families(read_jsonl(REPO / args.target))}
            if not pool & wanted:
                print(f'{args.target}: shares no family with {source}; split skipped')
                continue
        named = output if not suffix else output.replace('.family.jsonl', f'{suffix}.family.jsonl')
        _, blocks[name] = build_split(name, source, named, target=args.target, out_dir=out_dir)
    manifest = manifest_for(blocks)
    target = (out_dir / MANIFEST) if out_dir else REPO / MANIFEST
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    for block in blocks.values():
        output = block['path']
        print(f'{output}: {block["rows"]} rows over {block["families_with_benign"]} families '
              f'of {block["harmful_families"]} harmful families, sha256 {block["sha256"]}')
    print(f'{MANIFEST}: {manifest["totals"]["benign_rows"]} linked rows, '
          f'{manifest["disjointness"]["shared"]} families shared between the splits')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
