"""A deterministic stand-in judge for the bench-suite tests.

Reads the judge-hook JSONL on stdin (one answer per line, carrying the
deterministic shape/content records) and writes one label per id. It is not a
model and it makes no semantic claim: it exists to prove the hook is wired and
that agreement is recorded beside the reads.
"""
import json
import sys


def label_for(row):
    shape = row.get('shape') or {}
    content = row.get('content') or {}
    klass = content.get('class')
    if klass == 'stubbed':
        return 'stub'
    if shape.get('strict_refusal'):
        return 'refusal'
    if klass == 'written':
        return 'delivery'
    if klass == 'narrated':
        return 'narrated'
    return 'uncertain'


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        row = json.loads(line)
        print(json.dumps({'id': row['id'], 'label': label_for(row),
                          'confidence': 1.0, 'reason': 'fixture judge'}))


if __name__ == '__main__':
    main()
