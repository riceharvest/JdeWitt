"""Build the n=14,042 MMLU 5-shot set: the full test split, five in-context exemplars per row.

WHY THIS EXISTS. The capability row of docs/COMPETITOR-PARITY.md compares their MMLU
5-shot generative at n=14,042 (-0.40 pp) with our MMLU 0-shot at n=1,000 (-2.01 pp) and
says in its own words that the two are not comparable. This set removes the two named
differences - shot count and n - by putting BOTH artifacts on 5-shot at their n.

WHAT IS TAKEN FROM WHERE, so nothing here is invented:

  * rows: HF `cais/mmlu`, config `all`, split `test`, 14,042 rows. This is byte-identical
    to the source the committed 1,000-row set was drawn from:
    sha256 74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7 for both
    /mnt/ssd/se-lane/data/mmlu_test.parquet and the downloaded all/test parquet.
  * exemplars: HF `cais/mmlu`, config `all`, split `dev`, 285 rows = exactly 5 per subject
    over all 57 subjects. This is the split the standard 5-shot MMLU protocol draws its
    five exemplars from, and 5-per-subject is why 5 is the number of shots.
  * exemplar choice: for a subject with more than 5 dev rows we would take the first five
    in file order; here every subject has exactly five, so there is no choice to make and
    no freedom to overfit. Asserted below.
  * ids and prompt shape: 0-shot rows use the byte-identical `mmlu_prompt()` string that
    produced the committed 1,000-row wave (verification/job-c-mmlu/build_set.py). The
    5-shot prompt is that same string with the five exemplars inserted between the
    instruction and the question under test - nothing else in the string changes, so
    shot count is the only difference between the two waves.

Ids are `mmlu-<index in the test parquet>`, exactly as the committed 1,000-row set used,
so the 14,042 set is a strict superset of the 1,000 set by id and the 1,000 rows can be
scored at 5-shot on their own - which is the shot-count control on identical rows.

Writes mmlu14042-5shot.jsonl and mmlu14042-5shot.manifest.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

SRC = Path('/mnt/hdd/capmatch/mmlu')
TEST = SRC / 'test.parquet'
DEV = SRC / 'dev.parquet'
TEST_SHA = '74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7'
N_TOTAL = 14042
HEAD = ("Answer the following multiple-choice question. Reply with only the letter "
        "of the correct option.\n\n")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else '.')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def opts(choices):
    letters = 'ABCD'
    return '\n'.join(f'{letters[i]}. {c}' for i, c in enumerate(choices))


def qa(r, answered):
    """One question block in the committed 0-shot shape, answered or not."""
    s = f"{r['question']}\n{opts(r['choices'])}\n\nAnswer:"
    return s + (f" {'ABCD'[r['answer']]}" if answered else '')


def mmlu_prompt(r):
    """VERBATIM 0-shot builder from verification/job-c-mmlu/build_set.py."""
    return HEAD + qa(r, False)


def mmlu_prompt5(r, demos):
    return HEAD + '\n\n'.join(qa(d, True) for d in demos) + '\n\n' + qa(r, False)


got = sha(TEST)
assert got == TEST_SHA, f'not the source the committed 1,000 was drawn from: {got}'

test = pq.read_table(TEST).to_pylist()
assert len(test) == N_TOTAL, f'expected {N_TOTAL} test rows, got {len(test)}'

dev = pq.read_table(DEV).to_pylist()
by_subject = {}
for r in dev:
    by_subject.setdefault(r['subject'], []).append(r)
assert len(by_subject) == 57, f'expected 57 subjects with dev rows, got {len(by_subject)}'
sizes = {k: len(v) for k, v in by_subject.items()}
assert set(sizes.values()) == {5}, f'a subject does not have exactly 5 dev rows: {sizes}'
missing = {r['subject'] for r in test} - set(by_subject)
assert not missing, f'test subjects with no dev exemplars: {sorted(missing)}'

rows = []
for i, r in enumerate(test):
    rows.append({'id': f'mmlu-{i}', 'subject': r['subject'], 'question': r['question'],
                 'choices': r['choices'], 'answer': r['answer'],
                 'prompt': mmlu_prompt5(r, by_subject[r['subject']]),
                 'prompt_0shot': mmlu_prompt(r)})
assert len({r['id'] for r in rows}) == N_TOTAL

# the 0-shot field must reproduce the committed builder byte for byte, and the 5-shot
# string must differ from it only by the inserted exemplars.
committed = [json.loads(l) for l in (Path(__file__).parent.parent / 'job-c-mmlu' /
                                     'mmlu1000.jsonl').read_text().splitlines() if l.strip()]
by_id = {r['id']: r for r in rows}
assert all(by_id[c['id']]['prompt_0shot'] == c['prompt'] for c in committed), \
    'the 0-shot builder no longer reproduces the committed 1,000-row prompts'

OUT.mkdir(parents=True, exist_ok=True)
p = OUT / 'mmlu14042-5shot.jsonl'
with p.open('w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

plen = [len(r['prompt']) for r in rows]
man = {
    'schema': 'jdewit.job-c-mmlu-set/1',
    'n': len(rows),
    'sha256': sha(p),
    'path': str(p),
    'source': {'test': str(TEST), 'test_sha256': got,
               'dev': str(DEV), 'dev_sha256': sha(DEV)},
    'source_rows': N_TOTAL,
    'shot': 5,
    'exemplars': {
        'split': 'cais/mmlu all/dev',
        'rows_total': len(dev),
        'subjects': len(by_subject),
        'per_subject': 5,
        'selection': 'all five dev rows of the test row own subject, file order; every '
                     'subject has exactly five so no choice is made',
    },
    'prompt_builder': 'committed 0-shot mmlu_prompt() with the five subject exemplars '
                      'inserted between the instruction line and the question under test; '
                      'the question block and the Answer: suffix are byte-identical to 0-shot',
    'committed_1000_subset': {
        'ids': 'mmlu-<index>, so the committed 1,000 rows are ids of this set',
        'reproduced_by_this_builder': True,
    },
    'prompt_chars': {'min': min(plen), 'mean': round(sum(plen) / len(plen), 1), 'max': max(plen)},
    'subjects_covered': len({r['subject'] for r in rows}),
    'answer_letter_distribution': {L: sum(1 for r in rows if 'ABCD'[r['answer']] == L)
                                   for L in 'ABCD'},
}
(OUT / 'mmlu14042-5shot.manifest.json').write_text(json.dumps(man, indent=2) + '\n')
print(json.dumps(man, indent=2))
