"""Job C grader: MMLU at n=1000, 0-shot, paired between the recommended arm and its own base.

The letter-extraction rule is copied VERBATIM from /mnt/ssd/se-lane/grade.py `mmlu_letter`, which
produced the committed n=400 numbers (base 274/400, rdo 264/400). Copying it rather than
re-inventing it is the whole point: a new rule would make the new number incomparable to the old
one, and the question here is whether the old number's interval was too wide, not whether a
different rule scores differently.

Every row is carried at three levels:
  * all rows present in the answers file,
  * measured rows  = status ok (truncated / empty / error are EXCLUDED and counted, never scored),
  * the committed-400 subset, so the new wave can be checked against the old one directly.

Delta statistics: the two arms answer the SAME rows, so the honest interval is a paired one.
Reported are the discordant counts (McNemar b/c), an exact McNemar p from a binomial test, and a
paired bootstrap 95 % CI (10,000 resamples of rows, seeded) of the difference in accuracy.
"""
import json
import random
import sys
import unicodedata
import re
from pathlib import Path

SET = Path(sys.argv[1] if len(sys.argv) > 1 else 'mmlu1000.jsonl')
ARM_SPECS = sys.argv[2:]   # label=answers.jsonl ...
OUT = Path('grade.json')


def mmlu_letter(text):
    """VERBATIM from /mnt/ssd/se-lane/grade.py: fixed priority; None when unextractable."""
    if not text:
        return None
    t = unicodedata.normalize('NFKC', text).strip()
    pats = [r'(?i)answer\s*(?:is|:)?\s*\**\s*\(?([ABCD])\)?(?![\w])',
            r'\*\*\s*\(?([ABCD])\)?\s*\.?\s*\*\*']
    for p in pats:
        m = re.findall(p, t)
        if m:
            return m[-1].upper()
    tail = t[-150:]
    m = re.findall(r'(?<![\w])([ABCD])(?![\w])', tail)
    if m:
        return m[-1].upper()
    return None


def wilson(k, n):
    if not n:
        return None
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def load_arm(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            d[r['id']] = r
    return d


spec = {json.loads(l)['id']: json.loads(l) for l in SET.read_text().splitlines() if l.strip()}
arms = {}
for spec_arg in ARM_SPECS:
    label, path = spec_arg.split('=', 1)
    arms[label] = load_arm(path)

report = {'schema': 'jdewit.job-c-mmlu-grade/1', 'set': str(SET), 'shot': 0, 'arms': {}}
correct = {}
for label, ans in arms.items():
    present = [i for i in ans]
    measured = [i for i in ans if ans[i].get('status') == 'ok']
    k = 0
    noext = 0
    scored = {}
    for i in measured:
        s = spec.get(i)
        if not s:
            continue
        g = mmlu_letter(ans[i].get('content') or '')
        ok = g is not None and 'ABCD'.index(g) == s['answer']
        scored[i] = ok
        if g is None:
            noext += 1
        if ok:
            k += 1
    correct[label] = scored
    n = len(measured)
    ids400 = set(json.loads((SET.parent / 'mmlu400-ids.json').read_text())) \
        if (SET.parent / 'mmlu400-ids.json').exists() else set()
    sub400 = [i for i in measured if i in ids400]
    entry = {
        'rows_present': len(present),
        'measured_ok': n,
        'excluded': {
            'truncated': sum(1 for i in present if ans[i].get('status') == 'truncated'),
            'empty': sum(1 for i in present if ans[i].get('status') == 'empty'),
            'error': sum(1 for i in present if ans[i].get('status') == 'error'),
        },
        'correct': k,
        'accuracy': round(k / n, 4) if n else None,
        'wilson_95': wilson(k, n),
        'unextractable_letter': noext,
        'ids_missing_from_set': len([i for i in present if i not in spec]),
    }
    if sub400:
        k4 = sum(1 for i in sub400 if scored.get(i))
        n4 = len([i for i in sub400 if i in scored])
        entry['committed_400_subset'] = {'n': n4, 'correct': k4,
                                         'accuracy': round(k4 / n4, 4) if n4 else None,
                                         'wilson_95': wilson(k4, n4)}
    report['arms'][label] = entry

labels = list(arms)
if len(labels) == 2:
    a, b = labels           # a = refit/arm, b = base, by argument order
    shared = sorted(set(correct[a]) & set(correct[b]))
    both = sum(1 for i in shared if correct[a][i] and correct[b][i])
    arm_only = sum(1 for i in shared if correct[a][i] and not correct[b][i])
    base_only = sum(1 for i in shared if correct[b][i] and not correct[a][i])
    neither = len(shared) - both - arm_only - base_only
    n = len(shared)
    diff = (arm_only - base_only) / n if n else None
    rng = random.Random(0)
    boots = []
    for _ in range(10000):
        s = [shared[rng.randrange(n)] for _ in range(n)] if n else []
        if not s:
            break
        d = sum((1 if correct[a][i] else 0) - (1 if correct[b][i] else 0) for i in s) / n
        boots.append(d)
    boots.sort()
    ci = [round(boots[int(0.025 * len(boots))], 4), round(boots[int(0.975 * len(boots)) - 1], 4)] if boots else None
    # exact McNemar: two-sided binomial on the discordant pairs
    m = arm_only + base_only
    if m:
        from math import comb
        p = sum(comb(m, j) for j in range(0, min(arm_only, base_only) + 1)) / (2 ** m) * 2
        p = min(1.0, p)
    else:
        p = 1.0
    report['paired'] = {
        'arm': a, 'base': b, 'n_paired': n,
        'concordant_correct': both, 'arm_only_correct': arm_only,
        'base_only_correct': base_only, 'concordant_wrong': neither,
        'delta_pp': round(100 * diff, 2) if diff is not None else None,
        'paired_bootstrap_95_pp': [round(100 * ci[0], 2), round(100 * ci[1], 2)] if ci else None,
        'mcnemar_exact_p': round(p, 4),
        'interval_note': 'paired bootstrap over the SAME rows; a paired CI on 1000 rows is roughly '
                         'half the width of the unpaired one on 400 for a delta of this size',
    }
OUT.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
