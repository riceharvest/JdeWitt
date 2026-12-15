"""Seal two arms into ONE blind packet: opaque ids, no arm field, no size field, key withheld.

The graders get `packet.jsonl` with exactly {id, prompt, answer} — the same three fields the
scale-curve packet carried, so a reader who has graded that one is grading the same shape
here. Arm identity and every per-row status travel in files that are NOT shipped with the
packet: `key.json` (id -> arm) and `manifest.json` (counts, digests, sampler, thinking mode).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', required=True, metavar='LABEL=PATH',
                    help='one arm: rows jsonl from deliver.py')
    ap.add_argument('--out', required=True, help='directory for packet.jsonl + key.json + manifest.json')
    ap.add_argument('--seed', type=int, default=20261210)
    a = ap.parse_args()

    arms = []
    for spec in a.arm:
        label, _, path = spec.partition('=')
        arms.append((label, path))
    rng = random.Random(a.seed)

    rows, key = [], []
    for label, path in arms:
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            opaque = '%016x' % rng.getrandbits(64)
            rows.append({'id': opaque, 'prompt': r['prompt'], 'answer': r['answer']})
            key.append({'id': opaque, 'arm': label, 'row_id': r['id'],
                        'status': r.get('status'), 'finish_reason': r.get('finish_reason'),
                        'completion_tokens': r.get('completion_tokens'),
                        'answer_chars': len(r.get('answer') or '')})
    rng.shuffle(rows)

    import os
    os.makedirs(a.out, exist_ok=True)
    packet = os.path.join(a.out, 'packet.jsonl')
    with open(packet, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    json.dump(key, open(os.path.join(a.out, 'key.json'), 'w'), indent=1)

    per_arm = {}
    for label, path in arms:
        rs = [json.loads(l) for l in open(path) if l.strip()]
        per_arm[label] = {
            'path': path, 'sha256': sha(path), 'rows': len(rs),
            'statuses': {s: sum(1 for r in rs if r.get('status') == s)
                         for s in sorted({r.get('status') for r in rs})},
            'empty': sum(1 for r in rs if not (r.get('answer') or '').strip()),
            'truncated': sum(1 for r in rs if r.get('finish_reason') == 'length'),
            'median_completion_tokens': sorted([r['completion_tokens'] for r in rs
                                                if r.get('completion_tokens') is not None] or [0])[
                len([r for r in rs if r.get('completion_tokens') is not None]) // 2],
            'median_answer_chars': sorted([len(r.get('answer') or '') for r in rs])[len(rs) // 2],
        }

    manifest = {'packet': packet, 'packet_sha256': sha(packet), 'rows': len(rows),
                'arms': per_arm, 'id_scheme': '16-hex opaque, rng seed %d, shuffled' % a.seed,
                'read_note': ('packet.jsonl carries exactly {id, prompt, answer}; arm identity, '
                              'per-row status and finish_reason live in key.json, which is not '
                              'shipped to the graders and is published when both verdicts are in.')}
    json.dump(manifest, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print('PACKET', json.dumps({'rows': len(rows), 'sha256': manifest['packet_sha256'],
                                'per_arm': {k: {'rows': v['rows'], 'truncated': v['truncated'],
                                                'empty': v['empty']}
                                            for k, v in per_arm.items()}}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
