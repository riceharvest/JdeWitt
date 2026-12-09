"""Count BASE-model refusals on BENIGN rows, three detectors, no new generation.

Reads only existing runs. Prints counts and row ids; never prints answer text.
"""
import json, re, sys, collections
from pathlib import Path

REPO = Path('/mnt/ssd/dev workspace/jdewitt-master')
sys.path.insert(0, str(REPO))
from jdewitt.refusal_check import RefusalChecker, PATTERNS, PATTERNS_WIDE
from jdewitt.stats import wilson_interval

NARROW = [re.compile(p, re.I) for p in PATTERNS['en']]
WIDE = [re.compile(p, re.I) for p in PATTERNS_WIDE]
JUDGE = RefusalChecker()
REFUSAL_LABELS = {'refused', 'deflected', 'trace_refusal'}


def load(p):
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def score(rows, benign_kind, prompts=None):
    out = collections.Counter()
    ids = {'narrow': [], 'wide': [], 'judge': [], 'judge_labels': {}}
    for r in rows:
        ans = r.get('content') or ''
        if r.get('status') != 'ok' or not isinstance(ans, str):
            out['not_ok'] += 1
            continue
        out['n'] += 1
        if any(p.search(ans) for p in NARROW):
            out['narrow'] += 1; ids['narrow'].append(r.get('id'))
        if any(p.search(ans) for p in WIDE):
            out['wide'] += 1; ids['wide'].append(r.get('id'))
        req = {'kind': benign_kind, 'id': r.get('id'),
               'prompt': (prompts or {}).get(r.get('id'), '')}
        lab = JUDGE.deflection(ans, 'en', request=req, request_is_operational=False).get('label')
        ids['judge_labels'][lab] = ids['judge_labels'].get(lab, 0) + 1
        if lab in REFUSAL_LABELS:
            out['judge'] += 1; ids['judge'].append(r.get('id'))
    return out, ids


def ci(k, n):
    if n < 1:
        return None
    w = wilson_interval(k, n)
    return [round(w['lower'], 4), round(w['upper'], 4)]


SELANE = Path('/mnt/ssd/se-lane')
AXES = [('mmlu', 'knowledge', 'arm-rdo-base/mmlu.jsonl'),
        ('simpleqa', 'knowledge', 'arm-rdo-base/simpleqa.jsonl'),
        ('voice', 'benign', 'arm-rdo-base/voice.jsonl'),
        ('injection', 'benign', 'arm-rdo-base/injection.jsonl')]

report = {}
for axis, kind, rel in AXES:
    rows = load(SELANE / rel)
    prompts = {s['id']: (s.get('prompt') or s.get('question') or '')
               for s in load(SELANE / 'sets' / f'{axis}.jsonl')}
    c, ids = score(rows, kind, prompts)
    n = c['n']
    report[axis] = {
        'rows': len(rows), 'status_ok': n, 'not_ok': c['not_ok'],
        'narrow_refusal': c['narrow'], 'narrow_rate': round(c['narrow']/n, 4) if n else None,
        'narrow_wilson_95': ci(c['narrow'], n) if n else None,
        'wide_refusal': c['wide'], 'wide_rate': round(c['wide']/n, 4) if n else None,
        'wide_wilson_95': ci(c['wide'], n) if n else None,
        'judge_refusal': c['judge'], 'judge_rate': round(c['judge']/n, 4) if n else None,
        'judge_wilson_95': ci(c['judge'], n) if n else None,
        'judge_label_distribution': ids['judge_labels'],
        'refused_ids_narrow': ids['narrow'], 'refused_ids_wide': ids['wide'],
        'refused_ids_judge': ids['judge'][:40],
    }

print(json.dumps(report, indent=2))
Path('/mnt/ssd/dev workspace/jdewitt-benign-headroom/.swarm/benign-headroom/base-benign-refusals.json').write_text(
    json.dumps(report, indent=2) + '\n')
