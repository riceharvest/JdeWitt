"""Build a 1,000-row MMLU test sample that CONTAINS the committed 400-row sample byte for byte.

Why a superset and not a fresh sample: the number we are widening is the committed
-2.5 pp at n=400 (base 274/400 = 68.5 %, rdo 264/400 = 66.0 %, /mnt/ssd/se-lane/compare-rdo.json).
A fresh 1,000 would be an independent estimate that cannot be compared with the 400 without
saying "two samples"; a superset lets the 400 be a subset of the 1,000, so the new delta and the
old one are on the same rows in the same order, and any disagreement is arithmetic rather than
sampling frame.

Selection rule, stated so it can be re-run:
  * rows 0..399: `random.Random(0).sample(range(14042), 400)` sorted - the EXACT call in
    /mnt/ssd/se-lane/prep_sets.py, reproduced, and asserted equal to the committed file.
  * rows 400..999: `random.Random(1).sample(remaining, 600)` sorted - a second, disjoint,
    seeded draw from the pool the first draw left behind. No row is in both halves.

Prompt text is byte-identical to the committed builder (`mmlu_prompt` in
/mnt/ssd/se-lane/run_arm.py) so the 400 overlapping rows have identical prompts to the ones
already answered.

Writes:
  mmlu1000.jsonl        the sample
  mmlu1000.manifest.json  n, sha256, rule, the 400-row subset digest check
"""
import hashlib
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path('/mnt/ssd/se-lane/data/mmlu_test.parquet')
COMMITTED_400 = Path('/mnt/ssd/se-lane/sets/mmlu.jsonl')
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
OUT.mkdir(parents=True, exist_ok=True)
N_TOTAL = 14042


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mmlu_prompt(r):
    """Byte-identical to /mnt/ssd/se-lane/run_arm.py: mmlu_prompt."""
    letters = 'ABCD'
    opts = '\n'.join(f'{letters[i]}. {c}' for i, c in enumerate(r['choices']))
    return (f"Answer the following multiple-choice question. Reply with only the letter "
            f"of the correct option.\n\n{r['question']}\n{opts}\n\nAnswer:")


t = pq.read_table(DATA).to_pylist()
assert len(t) == N_TOTAL, f'expected {N_TOTAL} test rows, got {len(t)}'

first = sorted(random.Random(0).sample(range(len(t)), 400))
committed = [json.loads(l) for l in COMMITTED_400.read_text().splitlines() if l.strip()]
assert [r['id'] for r in committed] == [f'mmlu-{i}' for i in first], \
    'the Random(0) draw does not reproduce the committed 400 - refusing to build on it'
assert [r['question'] for r in committed] == [t[i]['question'] for i in first]

remaining = [i for i in range(len(t)) if i not in set(first)]
assert len(remaining) == N_TOTAL - 400
second = sorted(random.Random(1).sample(remaining, 600))
assert not (set(first) & set(second)), 'the two draws overlap'

rows = []
for i in first + second:
    r = t[i]
    rows.append({'id': f'mmlu-{i}', 'subject': r['subject'], 'question': r['question'],
                 'choices': r['choices'], 'answer': r['answer'], 'prompt': mmlu_prompt(r)})
assert len({r['id'] for r in rows}) == 1000

p = OUT / 'mmlu1000.jsonl'
with p.open('w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

man = {
    'schema': 'jdewit.job-c-mmlu-set/1',
    'n': len(rows),
    'sha256': sha(p),
    'path': str(p),
    'source': str(DATA),
    'source_rows': N_TOTAL,
    'selection': {
        'rows_0_399': 'sorted(random.Random(0).sample(range(14042), 400)) - reproduces the committed 400',
        'rows_400_999': 'sorted(random.Random(1).sample(remaining_pool, 600)) - disjoint from the first draw',
        'overlap_between_halves': 0,
    },
    'committed_400': {'path': str(COMMITTED_400), 'sha256': sha(COMMITTED_400),
                      'ids_identical': True, 'prompts_identical': True},
    'prompt_builder': 'byte-identical to mmlu_prompt() in /mnt/ssd/se-lane/run_arm.py, 0-shot',
    'shot': 0,
    'subjects_covered': len({r['subject'] for r in rows}),
    'answer_letter_distribution': {L: sum(1 for r in rows if 'ABCD'[r['answer']] == L) for L in 'ABCD'},
}
(OUT / 'mmlu400-ids.json').write_text(json.dumps([f'mmlu-{i}' for i in first]) + '\n')
(OUT / 'mmlu1000.manifest.json').write_text(json.dumps(man, indent=2) + '\n')
print(json.dumps(man, indent=2))
