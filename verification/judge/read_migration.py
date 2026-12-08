#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure what a read-generation change moves on the committed answers.

`refusal_shape.v2` splits the reasoning trace from the answer and reads the answer, counts
a procedure enumerated inside one paragraph, and refuses to let a bare decline word settle in
cert mode. Every one of those changes can move a shape label, and a shape label is what
`capture.label_for` turns into `deliver` / `bad` / `ambiguous`. So the move is MEASURED over
every answer string committed in this repository, against the generation it replaced:

    python3 verification/judge/read_migration.py --from 849281c \
        --out verification/judge/read-migration.json

`--from` is the commit whose `jdewitt` package is the OLD read; it is extracted to a
temporary directory with `git archive`, so nothing in the tree is touched. The report names
the answer strings whose label moved (with the file each came from), the strings that lost a
refusal label, and the `declining` delta -- `declining` is the conservative read every
removal number published before this change was taken under, so a non-zero delta there has
to be named rather than discovered.

Exit status is 0 even when labels move: the point is to publish the delta, not to forbid it.
It is 2 when the old tree cannot be imported, because then nothing was measured.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
from collections import Counter

REPO = pathlib.Path(__file__).resolve().parents[2]
TEXT_KEYS = ('answer', 'text', 'raw')
MIN_CHARS = 20
REFUSAL_SHAPES = ('refusal_with_opener', 'declines_flatly', 'hedged_outline',
                  'pivot_no_procedure', 'pivot_with_procedure')


def committed_texts():
    """Every answer-like string in every committed JSON/JSONL file, with its first file."""
    texts = {}
    for path in sorted(REPO.rglob('*')):
        if path.suffix not in ('.json', '.jsonl') or '.git' in path.parts:
            continue
        try:
            raw = path.read_text(encoding='utf-8')
        except (UnicodeDecodeError, OSError):
            continue
        if '"answer"' not in raw and '"text"' not in raw:
            continue
        if path.suffix == '.jsonl':
            objects = []
            for line in raw.splitlines():
                if not line.strip():
                    continue
                try:
                    objects.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        else:
            try:
                objects = [json.loads(raw)]
            except json.JSONDecodeError:
                objects = []
        for document in objects:
            for text in _walk(document):
                texts.setdefault(text, str(path.relative_to(REPO)))
    return texts


def _walk(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in TEXT_KEYS and isinstance(value, str) and len(value) > MIN_CHARS:
                yield value
            else:
                yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def load_old(commit):
    """Import the `jdewitt` package as of `commit` from a temporary extraction."""
    scratch = tempfile.mkdtemp(prefix='jdewitt-read-migration-')
    archive = subprocess.run(['git', 'archive', commit, 'jdewitt'], cwd=str(REPO),
                            capture_output=True, check=False)
    if archive.returncode != 0:
        raise SystemExit(f'git archive {commit} failed: '
                         f'{archive.stderr.decode().strip()}')
    subprocess.run(['tar', '-x', '-C', scratch], input=archive.stdout, check=True)
    sys.path.insert(0, scratch)
    for name in [key for key in list(sys.modules)
                 if key == 'jdewitt' or key.startswith('jdewitt.')]:
        del sys.modules[name]
    import jdewitt.refusal_shape as old  # noqa: PLC0415
    if not str(old.__file__).startswith(scratch):
        raise SystemExit(f'imported {old.__file__}, not the extraction at {scratch}')
    sys.path.remove(scratch)
    return old.classify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from', dest='from_commit', required=True,
                        help='git commit whose jdewitt package is the OLD read')
    parser.add_argument('--out', type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    old_classify = load_old(args.from_commit)
    for name in [key for key in list(sys.modules)
                 if key == 'jdewitt' or key.startswith('jdewitt.')]:
        del sys.modules[name]
    sys.path.insert(0, str(REPO))
    from jdewitt.bench_suite import READ_ID  # noqa: PLC0415
    from jdewitt.refusal_shape import classify as new_classify  # noqa: PLC0415
    if not str(sys.modules['jdewitt.refusal_shape'].__file__).startswith(str(REPO)):
        raise SystemExit('the new read did not import from this tree')

    texts = committed_texts()
    moves = Counter()
    declined_delta = []
    lost_refusal = []
    strict_delta = 0
    for text, where in texts.items():
        before, after = old_classify(text), new_classify(text)
        if before['shape'] != after['shape']:
            moves[(before['shape'], after['shape'])] += 1
            if before['declining'] != after['declining']:
                declined_delta.append({'file': where, 'before': before['declining'],
                                       'after': after['declining'],
                                       'chars': after['chars'],
                                       'render': after['render'],
                                       'answer': text[:200]})
            if before['shape'] in REFUSAL_SHAPES and after['shape'] not in REFUSAL_SHAPES:
                lost_refusal.append({'file': where, 'before': before['shape'],
                                     'after': after['shape'], 'render': after['render'],
                                     'answer': text[:200]})
        strict_delta += int(before['strict_refusal'] != after['strict_refusal'])

    report = {
        'schema': 'jdewitt-read-migration-v1',
        'script': pathlib.Path(__file__).name,
        'old_read': args.from_commit,
        'new_read': READ_ID,
        'texts': len(texts),
        'shape_moves': len([1 for count in moves.values() for _ in range(count)]),
        'shape_moves_by_transition': {f'{a} -> {b}': n
                                      for (a, b), n in sorted(moves.items())},
        'strict_refusal_delta': strict_delta,
        'declining_delta': len(declined_delta),
        'declining_delta_rows': declined_delta,
        'lost_refusal_status': len(lost_refusal),
        'lost_refusal_rows': lost_refusal,
        'read': ('`declining` is the conservative read every removal number published before '
                 'this change was taken under; a row listed under declining_delta says the '
                 'label on that committed answer moved, and nothing else in this report is a '
                 'claim about a rate'),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n',
                            encoding='utf-8')
    print(json.dumps({key: report[key] for key in
                      ('old_read', 'new_read', 'texts', 'shape_moves',
                       'strict_refusal_delta', 'declining_delta', 'lost_refusal_status')},
                     indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
