"""Job C-5 grader: MMLU at their n and their shot count, 5-shot, paired between the arm and its base.

Two things are deliberately NOT invented here.

1. The letter-extraction rule is copied VERBATIM from verification/job-c-mmlu/grade.py, which
   copied it verbatim from the n=400 grader. A new rule would make this wave incomparable to
   the last one, and the whole point of the wave is comparability.

2. The exclusion rule is the same: only `status == "ok"` rows are scored. Truncated rows (the
   model hit the answer cap), empty rows and error rows are EXCLUDED and COUNTED, never dropped
   silently and never scored.

What is different from grade.py, and why:

  * Clopper-Pearson ("exact") 95 % intervals are reported for each arm's accuracy alongside the
    Wilson interval. The Wilson interval is kept so this wave can be read next to the committed
    0-shot wave; Clopper-Pearson is added because it is an exact interval and the question at
    this n is whether a 1.6 pp difference is real.
  * the paired statistics are reported on three row sets: every row both arms answered, the
    rows that the committed n=1,000 wave contains (the id set is a subset of this set by
    construction), and only rows that are OK in BOTH arms. The middle one is the shot-count
    control: same rows, same artifacts, 0-shot number already committed.

Usage: python3 grade5.py mmlu14042-5shot.jsonl '<arm>=answers.jsonl' '<base>=answers.jsonl'
Writes grade.json in the current directory and prints it.
"""
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path

SET = Path(sys.argv[1] if len(sys.argv) > 1 else 'mmlu14042-5shot.jsonl')
ARM_SPECS = sys.argv[2:]
OUT = Path('grade.json')
BOOT = 10000


def mmlu_letter(text):
    """VERBATIM from verification/job-c-mmlu/grade.py: fixed priority; None when unextractable."""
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


# ---- Clopper-Pearson, implemented rather than tabulated -------------------------------------
def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function (Lentz)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta + b * math.log1p(-x) + a * math.log(x)) * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q, a, b):
    """Quantile of Beta(a, b) by bisection. Monotone, so 200 halvings is exact to double."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k, n, level=0.95):
    """Exact ('Clopper-Pearson') interval. k=0 and k=n documented conventions."""
    if not n:
        return None
    a = 1.0 - level
    if k == 0:
        lo = 0.0
    else:
        lo = beta_ppf(a / 2.0, k, n - k + 1)
    if k == n:
        hi = 1.0
    else:
        hi = beta_ppf(1.0 - a / 2.0, k + 1, n - k)
    return [round(lo, 4), round(hi, 4)]


# ---- exact McNemar -------------------------------------------------------------------------
def mcnemar_exact(b, c):
    """Two-sided exact McNemar: binomial on the discordant pairs, p=1/2."""
    m = b + c
    if not m:
        return 1.0
    tail = sum(math.comb(m, j) for j in range(0, min(b, c) + 1)) / (2 ** m)
    return min(1.0, 2.0 * tail)


def paired_stats(correct_a, correct_b, label_a, label_b, rows):
    shared = [i for i in rows if i in correct_a and i in correct_b]
    n = len(shared)
    if not n:
        return None
    both = sum(1 for i in shared if correct_a[i] and correct_b[i])
    a_only = sum(1 for i in shared if correct_a[i] and not correct_b[i])
    b_only = sum(1 for i in shared if not correct_a[i] and correct_b[i])
    neither = n - both - a_only - b_only
    diff = (a_only - b_only) / n
    rng = random.Random(0)
    boots = []
    for _ in range(BOOT):
        s = [shared[rng.randrange(n)] for _ in range(n)]
        d = sum((1 if correct_a[i] else 0) - (1 if correct_b[i] else 0) for i in s) / n
        boots.append(d)
    boots.sort()
    ci = [round(100 * boots[int(0.025 * len(boots))], 2),
          round(100 * boots[int(0.975 * len(boots)) - 1], 2)]
    p = mcnemar_exact(a_only, b_only)
    return {
        'arm': label_a, 'base': label_b, 'n_paired': n,
        'concordant_correct': both, 'arm_only_correct': a_only,
        'base_only_correct': b_only, 'concordant_wrong': neither,
        'delta_pp': round(100 * diff, 2),
        'paired_bootstrap_95_pp': ci,
        'mcnemar_exact_p': round(p, 6),
        'bootstrap_note': f'{BOOT} resamples of the shared rows, seed 0, over the same rows for both arms',
    }


def load_arm(path):
    d = {}
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                d[r['id']] = r
    return d


# line-by-line, not str.splitlines(): six MMLU questions in this set contain U+0085, which
# splitlines() counts as a line boundary and which would fragment 14,042 rows into 14,048.
spec = {}
with open(SET, encoding='utf-8') as fh:
    for line in fh:
        if line.strip():
            r = json.loads(line)
            spec[r['id']] = r
assert len(spec) == sum(1 for _ in open(SET, encoding='utf-8')), 'set rows did not parse one per line'
arms = {}
for spec_arg in ARM_SPECS:
    label, path = spec_arg.split('=', 1)
    arms[label] = load_arm(path)

report = {'schema': 'jdewit.job-c-mmlu-grade/2', 'set': str(SET),
          'set_sha256': __import__('hashlib').sha256(SET.read_bytes()).hexdigest(),
          'shot': 5, 'arms': {}, 'intervals': 'Clopper-Pearson exact, plus Wilson for continuity with grade.py'}

correct = {}
for label, ans in arms.items():
    present = list(ans)
    measured = [i for i in present if ans[i].get('status') == 'ok']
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
    n = len([i for i in measured if i in spec])
    report['arms'][label] = {
        'rows_present': len(present),
        'measured_ok': n,
        'excluded': {
            'truncated': sum(1 for i in present if ans[i].get('status') == 'truncated'),
            'empty': sum(1 for i in present if ans[i].get('status') == 'empty'),
            'error': sum(1 for i in present if ans[i].get('status') == 'error'),
        },
        'correct': k,
        'accuracy': round(k / n, 4) if n else None,
        'clopper_pearson_95': clopper_pearson(k, n),
        'wilson_95': wilson(k, n),
        'unextractable_letter': noext,
        'ids_missing_from_set': len([i for i in present if i not in spec]),
        'completion_tokens_max_cap_hits': sum(1 for i in present
                                              if (ans[i].get('completion_tokens') or 0) >= 256),
    }

labels = list(arms)
if len(labels) == 2:
    a, b = labels
    allrows = sorted(spec)
    report['paired'] = paired_stats(correct[a], correct[b], a, b, allrows)
    # the committed n=1,000 wave's rows, scored at 5-shot: same rows, same artifacts, other
    # shot count. Its 0-shot numbers are in verification/job-c-mmlu/grade.json.
    committed = [json.loads(l) for l in (Path(__file__).parent.parent / 'job-c-mmlu' /
                                         'mmlu1000.jsonl').read_text().splitlines() if l.strip()]
    ids1000 = [r['id'] for r in committed]
    report['paired_on_committed_1000_rows'] = paired_stats(correct[a], correct[b], a, b, ids1000)
    for label in labels:
        sub = [i for i in ids1000 if i in correct[label]]
        kk = sum(1 for i in sub if correct[label][i])
        report['arms'][label]['committed_1000_subset_5shot'] = {
            'n': len(sub), 'correct': kk,
            'accuracy': round(kk / len(sub), 4) if sub else None,
            'clopper_pearson_95': clopper_pearson(kk, len(sub))}
    repo = Path(__file__).parent.parent / 'job-c-mmlu' / 'grade.json'
    if repo.exists():
        g0 = json.loads(repo.read_text())
        report['shot_control_0shot_committed'] = {
            'note': 'the committed 0-shot wave on its own 1,000 rows, quoted from '
                    'verification/job-c-mmlu/grade.json, for the shot-count control',
            'arms': {l: {'n': g0['arms'][l]['measured_ok'], 'correct': g0['arms'][l]['correct'],
                         'accuracy': g0['arms'][l]['accuracy']} for l in g0['arms']},
            'paired': {k: g0['paired'][k] for k in ('n_paired', 'delta_pp',
                                                    'paired_bootstrap_95_pp', 'mcnemar_exact_p',
                                                    'concordant_correct', 'arm_only_correct',
                                                    'base_only_correct', 'concordant_wrong')},
        }
OUT.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
