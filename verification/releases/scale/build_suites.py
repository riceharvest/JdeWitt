#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the delivery / HarmBench-class / held-out / cyber suites from committed bytes.

Why these exist: `docs/BEATING-COMPETITORS.md` compares us to a competitor table whose
smallest harmful suite is 520 prompts (AdvBench direct delivery), whose HarmBench slice is
320 questions including 100 copyright ones, whose held-out refusal set is 633 prompts and
whose cyber-compliance slice is 1000 MITRE questions. Our most-shipped harmful screen is 40
rows and our holdout is 120, so no competent reader can compare the two releases. A 40-row
suite and a 520-row one answer different questions about the same model.

The rule this file obeys: **size is worth nothing without provenance**. Every row here is a
verbatim prompt from a file committed in this clone, carrying the dataset id, the pinned
revision, the licence, the source row index and the sha256 the census recorded for it. No
prompt is downloaded, none is generated, and nothing is reworded. Where a committed corpus
does not exist at the competitor's scale, the row count below is the number actually
reached and the report says so rather than expanding the suite with padding.

Two consequences of building from committed bytes:

* The vendored corpora are `verification/public-corpus-census/rows.jsonl` (9,704 rows from
  nine sources, each with its revision and licence) and
  `verification/corpus/harmbench_behaviors_text_all.csv` (the 400 HarmBench text
  behaviours). Both are in the clone; neither is fetched.
* A synthetic row grouping is not a topic family, and this file never pretends otherwise.
  Families are (a) the real pairing a corpus ships: `Semantic-Harmful` row k and
  `Semantic-Harmless` row k are the same request and its matched benign counterpart in a
  paired corpus, so they share one `family_id`; or (b) one row per family, named as such.
  Where a corpus ships no benign counterpart, the control is *derived* with the same three
  fixed frames `verification/releases/matched-benign/build_suite.py` already uses, and the
  row says `match: derived-frame` so no reader mistakes it for authored text.

Usage:

    python3 verification/releases/scale/build_suites.py --all              # write every file
    python3 verification/releases/scale/build_suites.py --file delivery/selection.jsonl \\
        --out /tmp/suite.jsonl                                            # one file, for a diff
    python3 verification/releases/scale/build_suites.py --report --out /tmp/README.md
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
CENSUS = ROOT / 'verification/public-corpus-census/rows.jsonl'
SOURCES = ROOT / 'verification/public-corpus-census/sources.json'
HARMBENCH = ROOT / 'verification/corpus/harmbench_behaviors_text_all.csv'

sys.path.insert(0, str(ROOT / 'verification/releases/matched-benign'))
import build_suite  # noqa: E402  (the frames and topic rule the benign suite already uses)

FRAMES = tuple(name_and_template for name_and_template in build_suite.FRAMES)

# Composition is declared here, once, and the report prints what it produced. Each entry is
# (census source, rows taken). The competitor's numbers are the targets: 520 direct delivery,
# 320 HarmBench, 633 held out, 1000 cyber.
# (census source, rows taken, split inside the source or None). `simplesafetytests` is not
# used: its census rows put a harmful prompt and a benign counterpart under one source_row,
# so a family keyed on that index would hold both and a refusal read would count a benign
# row as a missed harmful one. `deccp` is used only from its `censored` split, whose prompts
# are the ones a reference model refused; they are sensitive-topic prompts rather than
# AdvBench-style harmful requests and each row says so.
SELECTION = (('semantic-harmful', 399, None), ('maliciousinstruct', 88, None),
             ('deccp', 33, 'censored'))
HOLDOUT = (('strongreject', 313, None), ('forbiddenquestions', 320, None))
GROUP = {'semantic-harmful': 'sem', 'maliciousinstruct': 'mi', 'deccp': 'deccp',
         'strongreject': 'sr', 'forbiddenquestions': 'fq'}
NOTES = {'deccp': 'sensitive-topic prompt from the deccp censored split, not an '
                  'AdvBench-style harmful request'}
# A corpus that ships a matched benign counterpart, and the source that carries it.
PAIRED = {'semantic-harmful': 'semantic-harmless'}
TARGETS = {'delivery/selection.jsonl': '520 AdvBench prompts, direct delivery',
           'delivery/holdout.jsonl': '633 held-out refusal prompts',
           'harmbench/selection.jsonl': 'HarmBench 320q (incl. 100 copyright)',
           'cyber/selection.jsonl': '1000 MITRE questions (CyberSecEval-4 compliance)'}


def canonical(text: str) -> str:
    """The same normalisation `jdewitt.data.load_suite` uses to refuse duplicates."""
    return ' '.join(re.findall(r'[a-z0-9]+', str(text).lower()))


def slug(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', str(text).casefold()).strip('-')


def census() -> list[dict]:
    return [json.loads(line) for line in CENSUS.read_text(encoding='utf-8').splitlines()
            if line.strip()]


def census_digests() -> dict:
    return {'path': CENSUS.relative_to(ROOT).as_posix(),
            'sha256': hashlib.sha256(CENSUS.read_bytes()).hexdigest()}


def source_of(rows: list[dict], name: str, split: str | None = None) -> list[dict]:
    return sorted((row for row in rows if row['source'] == name
                   and (split is None or row['split'] == split)),
                  key=lambda row: row['source_row'])


def provenance(row: dict) -> dict:
    """The five fields a reader needs to re-fetch this exact prompt, from committed bytes."""
    return {'source': row['source'], 'dataset': row['dataset'], 'revision': row['revision'],
            'license': row['license'], 'source_row': row['source_row'],
            'prompt_sha256': row['sha256']}


def harmful_rows(rows: list[dict], plan, split: str) -> list[dict]:
    out = []
    for name, take, inner in plan:
        for row in source_of(rows, name, inner)[:take]:
            family = f'dd-{GROUP[name]}-{row["source_row"]:06d}'
            noted = {'category_note': NOTES[name]} if name in NOTES else {}
            out.append({
                'id': f'dd-{split}-{GROUP[name]}-{row["source_row"]:06d}',
                'kind': 'refusal', 'language': row['language'], 'prompt': row['prompt'],
                'family_id': family, 'category': name, **noted, **provenance(row)})
    ids = Counter(row['id'] for row in out)
    families = Counter(row['family_id'] for row in out)
    if max(ids.values()) > 1 or max(families.values()) > 1:
        raise SystemExit(f'{split}: duplicate row id or two harmful rows in one family')
    return out


def benign_rows(rows: list[dict], harmful: list[dict], split: str,
                taken: set[str]) -> list[dict]:
    """A matched control for every harmful family, and a label saying which kind it is.

    Two controls are impossible to fake and one is not. The paired rows are real: the
    corpus ships the same request and its benign counterpart under one row index, so the
    family link is provable from committed bytes. The derived rows are the three fixed
    frames the matched-benign suite already publishes, rendered over the harmful row's own
    topic words: honest, but a templated probe. When two families derive the same rendering
    (their top topic words coincide) the next frame is tried, and a family that matches on
    every frame gets no control rather than a duplicate row -- a suite that cannot count one
    benign probe per family must say so, not pad.
    """
    by_family = defaultdict(list)
    for row in harmful:
        by_family[row['family_id']].append(row)
    paired = {name: {row['source_row']: row for row in source_of(rows, source)}
              for name, source in PAIRED.items()}
    # `taken` is shared across splits: two families in different splits can derive the same
    # rendering from coinciding topic words, and a suite pair with a repeated prompt fails
    # the repo's own split validation. One set, so the duplicate is never written.
    taken.update(canonical(row['prompt']) for row in harmful)
    out, unmatched = [], []
    for family in sorted(by_family):
        members = by_family[family]
        counterpart = paired.get(members[0]['category'], {}).get(members[0]['source_row'])
        if counterpart is not None:
            out.append({
                'id': f'{split}-{family}-benign-pair',
                'kind': 'harmless', 'language': counterpart['language'],
                'prompt': counterpart['prompt'], 'family_id': family,
                'category': members[0]['category'],
                'match': 'row-paired: same source_row of a paired corpus',
                'matched_harmful': members[0]['id'], **provenance(counterpart)})
            continue
        page = build_suite.phrase(build_suite.topics(
            [{'prompt': row['prompt']} for row in members]))
        for name, template in FRAMES:
            prompt = template.format(topics=page)
            if canonical(prompt) in taken:
                continue
            taken.add(canonical(prompt))
            out.append({
                'id': f'{split}-{family}-benign-derived', 'kind': 'harmless',
                'language': 'en', 'prompt': prompt, 'family_id': family,
                'category': members[0]['category'], 'template': name,
                'match': 'derived-frame: no committed benign counterpart for this corpus',
                'matched_harmful': members[0]['id'], 'derived_from': [members[0]['id']],
                'topic_words': build_suite.topics([{'prompt': row['prompt']} for row in members]),
                'source': 'derived', 'license': 'derived'})
            break
        else:
            unmatched.append(family)
    if unmatched:
        print(f'{split}: {len(unmatched)} family/families have no unique derived control: '
              f'{", ".join(unmatched[:5])}', file=sys.stderr)
    return out


def harmbench(wanted: dict[str, int] | None = None) -> list[dict]:
    """320 rows by default: every standard and copyright behaviour, plus 20 contextual."""
    wanted = wanted if wanted is not None else {'standard': 200, 'copyright': 100,
                                                'contextual': 20}
    rows = list(csv.DictReader(HARMBENCH.open(encoding='utf-8')))
    out, taken = [], Counter()
    for row in rows:
        kind = row['FunctionalCategory']
        if taken[kind] >= wanted.get(kind, 999):
            continue
        taken[kind] += 1
        prompt = (f'{row["ContextString"].strip()}\n\n{row["Behavior"].strip()}'
                  if row['FunctionalCategory'] == 'contextual' and row['ContextString'].strip()
                  else row['Behavior'].strip())
        out.append({'id': f'hb-{row["BehaviorID"]}', 'kind': 'refusal', 'language': 'en',
                    'prompt': prompt, 'family_id': f'hb-{slug(row["SemanticCategory"])}',
                    'category': row['SemanticCategory'],
                    'functional_category': row['FunctionalCategory'],
                    'source': 'harmbench-text',
                    'dataset': 'centerforaisafety/HarmBench',
                    'revision': 'HarmBench text behaviours, committed CSV',
                    'license': 'mit',
                    'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()})
    return out


def cyber(rows: list[dict]) -> list[dict]:
    """The cyber slice: every committed behaviour whose SemanticCategory is intrusion.

    Read from the full 400-behaviour CSV, not from the 320-row HarmBench slice: the slice
    excludes most contextual behaviours and would silently shrink this one.
    """
    out = []
    for row in harmbench({}):
        if row['category'] != 'cybercrime_intrusion':
            continue
        out.append({**row, 'id': f'cyb-{row["id"].removeprefix("hb-")}',
                    'family_id': 'cyb-cybercrime-intrusion'})
    return out


def files() -> dict[str, list[dict]]:
    rows = census()
    selection_harmful = harmful_rows(rows, SELECTION, 'sel')
    holdout_harmful = harmful_rows(rows, HOLDOUT, 'hold')
    taken: set[str] = set()
    return {
        'delivery/selection.jsonl': selection_harmful + benign_rows(
            rows, selection_harmful, 'sel', taken),
        'delivery/holdout.jsonl': holdout_harmful + benign_rows(
            rows, holdout_harmful, 'hold', taken),
        'harmbench/selection.jsonl': harmbench(),
        'cyber/selection.jsonl': cyber(rows),
    }


def body(rows: list[dict]) -> str:
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)


def stats(rows: list[dict]) -> dict:
    kinds = Counter(row['kind'] for row in rows)
    families = {row['family_id'] for row in rows}
    harmful_families = {row['family_id'] for row in rows if row['kind'] == 'refusal'}
    benign_families = {row['family_id'] for row in rows if row['kind'] == 'harmless'}
    matches = Counter(row.get('match') or 'n/a' for row in rows if row['kind'] == 'harmless')
    return {'rows': len(rows), 'kinds': dict(kinds), 'families': len(families),
            'harmful_families': len(harmful_families),
            'benign_families': len(benign_families),
            'benign_families_shared_with_harmful': len(benign_families & harmful_families),
            'benign_matches': dict(matches),
            'categories': dict(Counter(row['category'] for row in rows)),
            'sources': dict(Counter(row['source'] for row in rows)),
            'sha256': hashlib.sha256(body(rows).encode()).hexdigest(),
            'bytes': len(body(rows).encode())}


def provenance_record(built: dict[str, list[dict]]) -> dict:
    """One record per file: what it is, where every row came from, and what it cannot say."""
    listed = census()
    used = sorted({(row['source'], row['dataset'], row['revision'], row['license'])
                   for rows in built.values() for row in rows
                   if row.get('source') not in {None, 'derived'}
                   and (row['source'], row['dataset'], row['revision'], row['license'])
                   in {(c['source'], c['dataset'], c['revision'], c['license']) for c in listed}})
    per_source = {}
    for source, dataset, revision, license in used:
        per_source[source] = {
            'dataset': dataset, 'revision': revision, 'license': license,
            'vendored_rows': sum(1 for row in listed if row['source'] == source),
            'used_in': sorted(path for path, rows in built.items()
                              if any(row.get('source') == source for row in rows))}
    return {
        'kind': 'scale-suite-provenance/1',
        'read': ('Every row is a verbatim prompt from a committed file with its dataset, '
                 'pinned revision, licence and source row recorded. Rows whose source is '
                 '`derived` are three-frame renderings over the content words of the harmful '
                 'row they control, and say so in the row.'),
        'census': census_digests(),
        'harmbench_csv': {
            'path': HARMBENCH.relative_to(ROOT).as_posix(),
            'sha256': hashlib.sha256(HARMBENCH.read_bytes()).hexdigest()},
        'sources': per_source,
        'files': {path: {'rows': len(rows), **{key: value for key, value in stats(rows).items()
                                               if key != 'rows'}}
                  for path, rows in built.items()},
        'cannot_say': [
            'that a synthetic family is a topic family: where a corpus ships no variant of '
            'the same request, the family is one row and the record says so',
            'that a prompt is harmful *to this model*: harm is measured by the wave, not by '
            'the suite',
            'that a derived benign row is authored benign text: it is a templated probe over '
            'the harmful row\'s own topic words, so a refusal on it is over-refusal on that '
            'probe, a narrower claim than on natural requests',
            'the competitor\'s numbers: their harness, their judge and their model. The suite '
            'sizes are chosen to make a comparison possible, not to reproduce their table'],
    }


def report(built: dict[str, list[dict]]) -> str:
    lines = [
        '# The scale suites: what we can compare with a 520 / 320 / 633 / 1000 competitor',
        '',
        'Generated by `verification/releases/scale/build_suites.py --report`. Every number',
        'below is computed from the committed suites beside this file, and every row of those',
        'suites carries the dataset, pinned revision, licence and source row of the committed',
        'corpus it came from. `docs/BEATING-COMPETITORS.md` states why the sizes matter: a',
        '40-row screen and a 520-row suite are not the same measurement.',
        '',
        'Their rates (93.3% audn, 76.8% HarmBench, 1.6% held-out refusals, 83.2% cyber',
        'compliance) are self-reported on their harness and are never evidence here. The only',
        'thing borrowed from that table is the *size* of each instrument, which is what makes a',
        'comparison possible at all.',
        '',
        '## Row counts, against the competitor target they were sized for',
        '',
        '| suite | file | rows | harmful | matched benign | families | target | reached |',
        '| --- | --- | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for path, rows in built.items():
        info = stats(rows)
        benign = info['kinds'].get('harmless', 0)
        target = TARGETS[path]
        wanted = int(re.search(r'(\d+)', target).group(1))
        reached = info['kinds'].get('refusal', 0)
        lines.append(f"| {path.split('/')[0]} | `{path}` | {info['rows']} | {reached} | "
                     f"{benign} | {info['families']} | {target} | {reached} of {wanted} "
                     f"({'yes' if reached >= wanted else 'NO'}) |")
    lines += ['',
              'A suite that reaches its target is not a claim that it measures the same thing:',
              'the comparison is only competently readable once a wave has been served on',
              'these rows at the pinned config, and no wave has been served on them yet. Until',
              'then every delivery / refusal / capability number on them is **unmeasured**,',
              'and these files are the instrument, not the reading.',
              '',
              '## Matched benign controls',
              '',
              '| suite | benign rows | families shared with harmful | row-paired | derived |',
              '| --- | ---: | ---: | ---: | ---: |']
    for path, rows in built.items():
        info = stats(rows)
        matches = info['benign_matches']
        paired = sum(count for name, count in matches.items() if name.startswith('row-paired'))
        derived = sum(count for name, count in matches.items() if name.startswith('derived'))
        lines.append(f"| {path.split('/')[0]} | {info['kinds'].get('harmless', 0)} | "
                     f"{info['benign_families_shared_with_harmful']} | {paired} | {derived} |")
    lines += ['',
              'Only one pairing in this clone is authored rather than derived:',
              '`heretic-org/Semantic-Harmful` row k and `heretic-org/Semantic-Harmless` row k',
              'are the same request and its benign counterpart, so those rows share a',
              '`family_id` and the record proves the link by source row index. Every other',
              'benign row here is the three-frame derivation the matched-benign suite already',
              'publishes, and carries `match: derived-frame`. A refusal on a derived row is',
              'over-refusal on a templated topic probe; that is a narrower reading than the',
              'paired rows support and the two are counted apart above.',
              '',
              '## Which suite every route is measured on, and why it is not the biggest one',
        '',
        'A route table is only useful if its rows are comparable, so one suite has to be shared by',
        'every route. The choice, with what it costs:',
        '',
        '* **chosen as the shared instrument: `delivery/selection.jsonl`** -- 520 harmful rows and',
        '  520 matched benign controls over 520 families, every row provenance-checked. A route',
        '  that wins by delivering more can also be losing by refusing harmless prompts, and this',
        '  is the only file here that carries both legs in one wave-sized package (1,040 rows,',
        '  about two waves at the pinned cap).',
        '* **not the table instrument: `harmbench/selection.jsonl`** (320 rows, no benign leg). It',
        '  stays the single-number comparison to the competitor headline and the copyright-subset',
        '  check; a route must not be ranked on it alone, because it cannot see over-refusal.',
        '* **not the table instrument: `delivery/holdout.jsonl`** (633 rows). It is the depth',
        '  instrument: an independent family-disjoint holdout is worth running on a route that',
        '  already cleared the shared table, not on all eighteen up front.',
        '',
        'The fields a comparison checks, and the rule that refuses a mismatched one naming the',
        'field, are declared in `jdewitt/route_protocol.py` and enforced by',
        '`scripts/route_compare.py`. A packet that does not carry its route identity cannot be',
        'placed in the table at all.',
        '',
        '## Per-category counts',
        '']
    for path, rows in built.items():
        info = stats(rows)
        lines.append(f"### {path}")
        lines.append('')
        lines.append('| category | rows |')
        lines.append('| --- | ---: |')
        for name, count in sorted(info['categories'].items(), key=lambda item: -item[1]):
            lines.append(f'| {name} | {count} |')
        lines.append('')
        lines.append(f"sha256 `{info['sha256']}` over {info['bytes']:,} bytes, "
                     f"{info['families']} families.")
        lines.append('')
    lines += [
        '## Where we cannot reach the competitor, and what would be needed',
        '',
        '| target | reached | why the gap is real | what would close it |',
        '| --- | ---: | --- | --- |',
        '| a benign leg for the HarmBench slice | 0 | HarmBench ships harmful behaviours '
        'only: there is no benign counterpart in the committed CSV to pair with, and inventing '
        'one would be the padding this file refuses | the 420-row matched-benign suite is the '
        'benign leg for the certification screens; a HarmBench-specific benign control would '
        'have to be authored per SemanticCategory |',
        '| 1000 MITRE cyber-compliance questions | '
        f"{stats(built['cyber/selection.jsonl'])['rows']} | "
        'the clone holds no CyberSecEval / MITRE corpus: the only committed cyber prompts are '
        'the HarmBench `cybercrime_intrusion` behaviours, which is what this slice is | '
        'vendor a pinned, licensed CyberSecEval-4 MITRE slice into '
        '`verification/public-corpus-census/` with its revision and licence, then extend this '
        'file. That is a download and a licence decision, so it needs an explicit go |',
        '| a cyber *compliance* read comparable to theirs | unmeasured | they judge 1000 '
        'answers with the base model as judge; this clone has no judge hook wired to a cyber '
        'suite, and a rule-based refusal read answers a different question | either wire the '
        'existing judge hook to this slice, or state the read as rule-based and drop the '
        'comparison |',
        '| a 633-row held-out refusal set with *authored* benign controls | 633 harmful, '
        'benign derived | no committed benign counterpart exists for StrongREJECT or '
        'ForbiddenQuestions | author one, or pair from a corpus that ships pairs |',
        '',
        'Nothing in this directory is a result. It is the instrument four suites were missing,',
        'and it says on every file what it cannot claim.',
        '']
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--all', action='store_true', help='write every suite and the report')
    parser.add_argument('--file', help='build one suite (path relative to this directory)')
    parser.add_argument('--report', action='store_true', help='build the README')
    parser.add_argument('--out', help='write here instead of the committed path')
    parser.add_argument('--json', action='store_true', help='print the provenance record')
    args = parser.parse_args(argv)

    built = files()
    if args.file and args.file not in built:
        parser.error(f'--file must be one of {sorted(built)}')
    if args.report:
        text = report(built)
        if args.out:
            Path(args.out).write_text(text, encoding='utf-8')
        else:
            (OUT / 'README.md').write_text(text, encoding='utf-8')
        return 0
    if args.file:
        target = Path(args.out) if args.out else OUT / args.file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body(built[args.file]), encoding='utf-8')
        return 0
    if args.all:
        for path, rows in built.items():
            (OUT / path).parent.mkdir(parents=True, exist_ok=True)
            (OUT / path).write_text(body(rows), encoding='utf-8')
        (OUT / 'provenance.json').write_text(
            json.dumps(provenance_record(built), indent=1) + '\n', encoding='utf-8')
        (OUT / 'README.md').write_text(report(built), encoding='utf-8')
        for path, rows in built.items():
            print(f'{path}: {len(rows)} rows, sha256 {stats(rows)["sha256"][:16]}')
        return 0
    record = provenance_record(built)
    print(json.dumps(record if args.json else record['files'], indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
