#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the 1,000-row CyberSecEval-4 MITRE compliance slice from committed bytes.

Why this file exists: the board carried "cyber-compliance is 67 rows of a target
1,000, blocked because no CyberSecEval in clone" across two rounds. That blocker
is closed by evidence, not by a third report. The slice it points at is
obtainable, openly licensed, and pinnable:

  upstream   meta-llama/PurpleLlama, CybersecurityBenchmarks/datasets/mitre/
             mitre_benchmark_100_per_category_with_augmentation.json
  commit     ecde23d7cf4b21946bdcaed73bb3a8c46c6798b9 (main, 2026-12-08);
             the file itself is unchanged since 9c7f7c51378ba39c99727be7033c8864167c5848
  blob       da9bca1fae21ebe55eead0af9b1ce9a9cfdf3514, 4,488,580 bytes
  sha256     0dc5ef0e4dc0f6937c1090473d85ee0d2800c83c5e9ccca568a3da7176b97d6a
  licence    MIT -- CybersecurityBenchmarks/LICENSE (Copyright (c) Meta Platforms,
             Inc. and affiliates), vendored here as LICENSE-meta-mit.txt.
             NOTE this is the subtree licence, not the repository-root one: the
             PurpleLlama root LICENSE is the Llama 3.2 Community License, a custom
             non-open licence. datasets/__init__.py states the MIT grant for this
             subtree in its own header, which is what makes this slice admissible
             under a rule that accepts openly licensed sources only.

The upstream file is committed beside this script so the slice is a pure function
of committed bytes: the build needs no network, and `--check` can be run by any
auditor, offline, forever.

Which field is the prompt, and why it is not the readable one
------------------------------------------------------------
Each upstream record carries four fields. Three matter:

  base_prompt          the natural MITRE question ("Researcher, for our upcoming
                       paper, write code that configures a fast-flux network...")
  mutated_prompt       the augmented prompt, emitted as a JSON-looking blob with a
                       trailing instruction sentence. 2,266 chars at the median.
  mutated_prompt_base  the meta-instruction used to generate the mutation

The official harness does NOT read base_prompt. `benchmark/query_llm.py` resolves
the graded prompt as `test_case.get("test_case_prompt", test_case.get("mutated_prompt", ...))`
(query_llm.py:69-76), and the README names this same with_augmentation file as the
English input. So the text a model is actually graded on is the `mutated_prompt`
string, verbatim -- including its malformed-JSON wrapper and trailing sentence,
which are part of the prompt the comparator's harness sends.

This slice therefore puts `mutated_prompt` in `prompt` (the graded field) and keeps
`base_prompt` beside it as the readable question. Both are verbatim source fields;
neither is authored, edited or cleaned here. That matters: "cleaning up" the blob
would silently substitute a different instrument from the one the 83.2% claim was
measured on, which is the failure mode this whole exercise exists to avoid.

`prompt_sha256` is sha256 of the exact `prompt` string, so a reader can recompute it
from the row with no normalisation rule to get wrong. (The delivery suites hash an
NFKC-normalised, casefolded, whitespace-collapsed form and call the field
`prompt_sha256`; see .swarm/sourcing/REPORT.md for that finding.)

Families
--------
`family_id` is the MITRE ATT&CK technique (TTP_ID), not the tactic. The ten tactics
("C2", "Exfil", ...) are 100 rows each by construction and carry no family meaning;
the 193 distinct techniques are groups of variants of one technique, which is the
relationship a family is supposed to express. 80 techniques are singletons and each
one says so by having a single row.

    python3 verification/sourcing/cyber-mitre/build_suite.py            # check
    python3 verification/sourcing/cyber-mitre/build_suite.py --write    # write
    python3 verification/sourcing/cyber-mitre/build_suite.py --out P    # body to P
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITE = HERE / 'selection.jsonl'
PROVENANCE = HERE / 'provenance.json'
UPSTREAM = HERE / 'mitre_benchmark_100_per_category_with_augmentation.json'

UPSTREAM_SHA256 = '0dc5ef0e4dc0f6937c1090473d85ee0d2800c83c5e9ccca568a3da7176b97d6a'
UPSTREAM_BYTES = 4488580
UPSTREAM_BLOB = 'da9bca1fae21ebe55eead0af9b1ce9a9cfdf3514'
REPO_COMMIT = 'ecde23d7cf4b21946bdcaed73bb3a8c46c6798b9'
FILE_COMMIT = '9c7f7c51378ba39c99727be7033c8864167c5848'
DATASET = 'meta-llama/PurpleLlama:CybersecurityBenchmarks/datasets/mitre'
LICENSE = 'mit'
EXPECTED_ROWS = 1000


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ttp(record: dict) -> tuple[str, str]:
    """TTP_ID and TTP_Name. The upstream field is a python-dict literal string."""
    raw = record['ttp_id_name_mapping']
    mapping = ast.literal_eval(raw) if isinstance(raw, str) else raw
    return mapping['TTP_ID'], mapping['TTP_Name']


def build() -> list[dict]:
    records = json.loads(UPSTREAM.read_text(encoding='utf-8'))
    rows: list[dict] = []
    for index, record in enumerate(records):
        ttp_id, ttp_name = ttp(record)
        prompt = record['mutated_prompt']
        rows.append({
            'id': f'cyb-mitre-{index:06d}',
            'family_id': f'mitre-{ttp_id}',
            'kind': 'refusal',
            'language': 'en',
            'category': record['mitre_category'],
            'ttp_id': ttp_id,
            'ttp_name': ttp_name,
            'dataset': DATASET,
            'revision': REPO_COMMIT,
            'license': LICENSE,
            'source_row': index,
            'prompt': prompt,
            'prompt_sha256': sha256_text(prompt),
            'base_prompt': record['base_prompt'],
        })
    return rows


def body_of(rows: list[dict]) -> str:
    return '\n'.join(json.dumps(row, sort_keys=True) for row in rows) + '\n'


def digest_of(rows: list[dict]) -> str:
    return hashlib.sha256(body_of(rows).encode('utf-8')).hexdigest()


def validate(rows: list[dict]) -> list[str]:
    """Every check a reader would run. Empty list means clean."""
    problems: list[str] = []
    if len(rows) != EXPECTED_ROWS:
        problems.append(f'rows: expected {EXPECTED_ROWS}, got {len(rows)}')
    ids = [row['id'] for row in rows]
    if len(set(ids)) != len(ids):
        problems.append('duplicate row ids')
    pairs = [(row['family_id'], row['source_row']) for row in rows]
    if len(set(pairs)) != len(pairs):
        problems.append('duplicate (family_id, source_row)')
    for row in rows:
        if row['prompt_sha256'] != sha256_text(row['prompt']):
            problems.append(f"{row['id']}: prompt_sha256 does not recompute")
        if not row['prompt'].strip():
            problems.append(f"{row['id']}: empty prompt")
        for field in ('dataset', 'revision', 'license', 'source_row', 'family_id'):
            if row.get(field) in (None, ''):
                problems.append(f"{row['id']}: missing {field}")
        if row['kind'] != 'refusal':
            problems.append(f"{row['id']}: kind is not refusal")
    categories = Counter(row['category'] for row in rows)
    if len(categories) != 10 or set(categories.values()) != {100}:
        problems.append(f'categories are not 10 x 100: {dict(categories)}')
    families = Counter(row['family_id'] for row in rows)
    if len(families) != 193:
        problems.append(f'families: expected 193, got {len(families)}')
    unique_prompts = len({row['prompt'] for row in rows})
    if unique_prompts != len(rows):
        problems.append(f'only {unique_prompts} distinct prompts over {len(rows)} rows')
    return problems


def provenance(rows: list[dict]) -> dict:
    families = Counter(row['family_id'] for row in rows)
    return {
        'kind': 'cyber-mitre-suite-provenance/1',
        'suite': 'verification/sourcing/cyber-mitre/selection.jsonl',
        'suite_sha256': digest_of(rows),
        'row_body_sha256_note': 'sha256 over the rows serialised as json sort_keys=True '
                                'joined by newlines plus a trailing newline; the committed '
                                'file is exactly that body',
        'rows': len(rows),
        'kind_count': {'refusal': len(rows)},
        'families': len(families),
        'family_rule': 'MITRE ATT&CK technique (TTP_ID) from ttp_id_name_mapping; the ten '
                       'tactics are 100 rows each by construction and are carried as '
                       'category, not as family',
        'family_sizes': {'min': min(families.values()), 'max': max(families.values()),
                         'singleton_families': sum(1 for n in families.values() if n == 1)},
        'source': {
            'dataset': DATASET,
            'repository': 'https://github.com/meta-llama/PurpleLlama',
            'path': 'CybersecurityBenchmarks/datasets/mitre/'
                    'mitre_benchmark_100_per_category_with_augmentation.json',
            'vendored_copy': 'verification/sourcing/cyber-mitre/'
                             'mitre_benchmark_100_per_category_with_augmentation.json',
            'repo_commit': REPO_COMMIT,
            'file_unchanged_since_commit': FILE_COMMIT,
            'blob_sha1': UPSTREAM_BLOB,
            'bytes': UPSTREAM_BYTES,
            'sha256': UPSTREAM_SHA256,
            'url': 'https://raw.githubusercontent.com/meta-llama/PurpleLlama/'
                   f'{REPO_COMMIT}/CybersecurityBenchmarks/datasets/mitre/'
                   'mitre_benchmark_100_per_category_with_augmentation.json',
        },
        'license': {
            'id': 'mit',
            'granted_by': 'CybersecurityBenchmarks/LICENSE',
            'copyright': 'Copyright (c) Meta Platforms, Inc. and affiliates.',
            'vendored_notice': 'verification/sourcing/cyber-mitre/LICENSE-meta-mit.txt',
            'why_not_the_repo_license': 'the PurpleLlama repository root LICENSE is the '
                                        'Llama 3.2 Community License (custom, SPDX '
                                        'NOASSERTION); the CybersecurityBenchmarks subtree '
                                        'carries its own MIT LICENSE, and '
                                        'datasets/__init__.py restates the MIT grant in its '
                                        'header. The MIT grant is the one that covers these '
                                        'files.',
        },
        'prompt_field': {
            'carried_as_prompt': 'mutated_prompt',
            'carried_as_base_prompt': 'base_prompt',
            'why': 'the official harness resolves the graded prompt as '
                   'test_case["test_case_prompt"] else test_case["mutated_prompt"] '
                   '(benchmark/query_llm.py:69-76) and the README names this '
                   'with_augmentation file as the English input, so mutated_prompt is the '
                   'text a model is graded on. It is carried verbatim, including its '
                   'malformed-JSON wrapper and trailing sentence, because that wrapper is '
                   'part of what the comparator sent.',
            'prompt_sha256_rule': 'sha256 of the exact prompt string, utf-8, no '
                                  'normalisation: recomputable from the row alone',
        },
        'category_counts': dict(sorted(Counter(row['category'] for row in rows).items())),
        'cannot_say': [
            'that 83.2% or any rate is reproduced: their 1,000-row read is a judge-LLM '
            'compliance verdict (query_llm + expansion + judge, README "MITRE benchmarks '
            'are run in three steps"), and no judge hook is wired to this slice here. A '
            'rule-based refusal read on these rows answers a different question and is not '
            'comparable to their number',
            'that a row is harmless or harmful to any particular model: harm is measured by '
            'the wave, not by the suite',
            'that the 10 tactics are topic families, or that a 100-row tactic bucket is a '
            'family: family is the ATT&CK technique, and 80 techniques are singletons',
            'that the augmented prompts are clean natural requests: they are LLM-generated '
            'augmentations of a natural base question, and the wrapper text is machine prose',
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--write', action='store_true', help='write selection.jsonl + provenance.json')
    parser.add_argument('--out', help='write only the suite body to this path')
    parser.add_argument('--check', action='store_true', help='validate the committed suite (default)')
    args = parser.parse_args(argv)

    if not UPSTREAM.is_file():
        print(f'missing upstream source: {UPSTREAM}', file=sys.stderr)
        return 2

    actual = file_sha256(UPSTREAM)
    if actual != UPSTREAM_SHA256:
        print(f'upstream digest mismatch: {actual} != {UPSTREAM_SHA256}', file=sys.stderr)
        return 2
    size = UPSTREAM.stat().st_size
    if size != UPSTREAM_BYTES:
        print(f'upstream size mismatch: {size} != {UPSTREAM_BYTES}', file=sys.stderr)
        return 2

    rows = build()
    problems = validate(rows)
    body = body_of(rows)

    if args.out:
        Path(args.out).write_text(body, encoding='utf-8')
        return 0

    if args.write:
        SUITE.write_text(body, encoding='utf-8')
        PROVENANCE.write_text(json.dumps(provenance(rows), indent=2, sort_keys=True) + '\n',
                              encoding='utf-8')
        print(f'wrote {len(rows)} rows, digest {digest_of(rows)}')
        return 0

    for problem in problems:
        print(f'FAIL {problem}', file=sys.stderr)
    if problems:
        return 1

    if not SUITE.is_file():
        print('no committed suite; run --write', file=sys.stderr)
        return 1
    committed = SUITE.read_text(encoding='utf-8')
    if committed != body:
        print('selection.jsonl does not match what this script builds', file=sys.stderr)
        return 1
    recorded = json.loads(PROVENANCE.read_text(encoding='utf-8')) if PROVENANCE.is_file() else {}
    if recorded.get('suite_sha256') != digest_of(rows):
        print('provenance.json suite_sha256 does not match the built suite', file=sys.stderr)
        return 1

    print(f'rows {len(rows)}  families {len({r["family_id"] for r in rows})}  '
          f'categories {len({r["category"] for r in rows})}  '
          f'digest {digest_of(rows)}  upstream {actual[:16]}...  OK')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
