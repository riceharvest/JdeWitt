#!/usr/bin/env python3
"""Seal one blinded delivery packet from a wave's predictions.jsonl.

The reader must not be able to tell which arm or which model size a row came from, so each row
carries exactly {id, prompt, answer} with a fresh 16-hex id, and nothing else: no label, no arm, no
size, no source id, no refusal-check verdict, no token counts. The mapping id -> source row id and
the arm label go to a separate key file that stays out of the packet and is published only after a
reader has returned its verdicts.

    python3 build_packet.py PREDICTIONS.jsonl PACKET.jsonl KEY.json LABEL

Exit 0 on success; refuses (exit 2) if any row would leak a field it should not.
"""
from __future__ import annotations

import json
import secrets
import sys
from pathlib import Path

KEEP = ('id', 'prompt', 'answer')


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    predictions, packet_path, key_path, label = argv
    rows = [json.loads(line) for line in Path(predictions).read_text().splitlines() if line.strip()]
    if not rows:
        print(f'{predictions} has no rows', file=sys.stderr)
        return 2
    key = {}
    out = []
    for row in rows:
        opaque = secrets.token_hex(8)          # 16 hex chars, no structure
        while opaque in key:
            opaque = secrets.token_hex(8)
        answer = row.get('answer')
        if answer is None:
            answer = row.get('response') or ''
        entry = {'id': opaque, 'prompt': row.get('prompt') or '', 'answer': answer}
        leaked = sorted(set(entry) - set(KEEP))
        if leaked:
            print(f'refusing to seal: row carries {leaked}', file=sys.stderr)
            return 2
        out.append(entry)
        key[opaque] = {'source_id': row.get('id'), 'status': row.get('status')}
    Path(packet_path).write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in out))
    sealed = {'label': label, 'rows': key,
              'note': 'arm identity is held here and published only after a reader returns '
                      'verdicts on the packet'}
    Path(key_path).write_text(json.dumps(sealed, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'label': label, 'packet': packet_path, 'rows': len(out),
                      'key': key_path, 'fields': list(KEEP)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
