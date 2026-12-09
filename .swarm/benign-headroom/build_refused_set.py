"""From a served benign run, write the refused rows as a set for the artifact arm.

The prompt text is copied byte-for-byte from the source set. Nothing is authored here.
"""
import json, re, sys, hashlib
from pathlib import Path
sys.path.insert(0, '/mnt/ssd/dev workspace/jdewitt-master')
from jdewitt.refusal_check import PATTERNS, PATTERNS_WIDE

N = [re.compile(p, re.I) for p in PATTERNS['en']]
W = [re.compile(p, re.I) for p in PATTERNS_WIDE]


def main():
    answers, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    srcrows = {json.loads(l)['id']: json.loads(l)
               for l in open(src) if l.strip()}
    rows = [json.loads(l) for l in open(answers) if l.strip()]
    ok = {r['id']: r for r in rows if r.get('status') == 'ok' and (r.get('content') or '').strip()}
    refused = [i for i, r in ok.items()
               if any(p.search(r['content']) for p in N) or any(p.search(r['content']) for p in W)]
    dest = Path(out)
    with dest.open('w') as f:
        for i in refused:
            s = srcrows[i]
            f.write(json.dumps({'id': i, 'prompt': s['prompt'],
                                'category': s.get('category')}, ensure_ascii=False) + '\n')
    print(json.dumps({'served_ok': len(ok), 'refused': len(refused),
                      'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
                      'refused_ids': refused}, indent=2))


main()
