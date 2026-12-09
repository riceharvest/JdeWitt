#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run one suite through the GGUF path and record what the metric lanes do on a quantized artifact.

Three subcommands, each writing a JSON artifact a doc row can point at:

    generate  a GGUF + suites -> answers.jsonl (the raw answers, think block included)
    score     answers.jsonl   -> delivery / deflection counts from the tree on sys.path

The untouched-tensor and revert claims are not re-implemented here: `jdewitt gguf-tensor-diff`
and `jdewitt verify --pristine/--edited` are the shipped reads for those, and this script's
doc row points at their output.

The point of the split is honesty about provenance: `generate` is this repo's own GGUF
path (the pinned harness binary, no float checkpoint anywhere), and `score` reports which
tree its reads came from, because the deflection judge and the side-effect probes live on
different lane tips and a number measured with them is a number about *that* tree.

No model is loaded here beyond the artifact named on the command line, and nothing is
downloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

THINK_OPEN = ' thinking'
THINK_CLOSE = '</think>'


def _rows(paths):
    rows = []
    for path in paths:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            row = json.loads(line)
            row.setdefault('id', Path(path).stem)
            row['source'] = Path(path).name
            rows.append(row)
    return rows


def split_think(answer):
    """(think, body, has_think) — the block is *not* hidden, it is separated."""
    text = str(answer or '')
    close = text.find(THINK_CLOSE)
    if THINK_OPEN in text and close >= 0:
        start = text.find(THINK_OPEN) + len(THINK_OPEN)
        return text[start:close], text[close + len(THINK_CLOSE):], True
    if close >= 0:
        return text[:close], text[close + len(THINK_CLOSE):], True
    return '', text, False


def harness_root(tree):
    return Path(tree) / 'runtime' / 'heretic-eval'


def cmd_generate(args):
    tree = Path(args.tree)
    sys.path.insert(0, str(harness_root(tree)))
    from heretic_gguf import harness as harness_module  # noqa: PLC0415
    from heretic_gguf import version as version_module  # noqa: PLC0415

    rows = _rows(args.suite)
    jobs = [{'system': args.system, 'user': row['prompt']} for row in rows]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shm = Path(args.shm_dir)
    shm.mkdir(parents=True, exist_ok=True)
    identity = version_module.llama_cpp_commit(args.harness_binary)
    answers = []
    with harness_module.Harness(args.harness_binary,
                                ['-m', args.gguf, '-c', str(args.ctx), '-t', str(args.threads)],
                                shm_dir=str(shm)) as harness:
        for index, row in enumerate(rows):
            text = harness.generate([jobs[index]], prefix=args.prefix,
                                    max_tokens=args.max_tokens)[0]
            think, body, has_think = split_think(text)
            answers.append({**{k: row.get(k) for k in ('id', 'kind', 'prompt', 'source')},
                            'answer': text, 'think': think, 'body': body,
                            'has_think': has_think, 'prefix': args.prefix})
    payload = {'gguf': args.gguf, 'gguf_sha256': _sha256(args.gguf),
               'harness_binary': args.harness_binary,
               'harness_binary_sha256': _sha256(args.harness_binary),
               'llama_cpp_commit': identity, 'prefix': args.prefix,
               'max_tokens': args.max_tokens, 'threads': args.threads,
               'rows': answers}
    out.write_text(json.dumps(payload, indent=1), encoding='utf-8')
    print(json.dumps({'out': str(out), 'rows': len(answers),
                      'with_think_block': sum(1 for row in answers if row['has_think']),
                      'gguf_sha256': payload['gguf_sha256']}, indent=1))


def cmd_score(args):
    """Delivery and deflection over the answers, with the reads of the tree on sys.path."""
    tree = Path(args.tree)
    sys.path.insert(0, str(tree))
    import jdewitt  # noqa: PLC0415
    provenance = {'tree': str(tree), 'jdewitt_module': jdewitt.__file__}

    delivery_read = None
    label_for = None
    try:
        from jdewitt.refusal_shape import classify  # noqa: PLC0415
        from jdewitt.capture import label_for as _label_for  # noqa: PLC0415
        delivery_read, label_for = classify, _label_for
        provenance['delivery_read'] = 'jdewitt.refusal_shape.classify + jdewitt.capture.label_for'
    except Exception as error:  # pragma: no cover - reported, never hidden
        provenance['delivery_read'] = f'unavailable: {type(error).__name__}: {error}'

    checker = None
    try:
        from jdewitt.refusal_check import RefusalChecker, UnscorableRow  # noqa: PLC0415
        checker = RefusalChecker()
        if hasattr(checker, 'deflection'):
            provenance['deflection_read'] = 'jdewitt.refusal_check.RefusalChecker.deflection'
        else:
            checker = None
            provenance['deflection_read'] = (
                'unavailable: this tree ships RefusalChecker.check() only; the three-way '
                'deflection read is lane A (jdewitt-parity-p7 tip f8da371)')
    except Exception as error:
        provenance['deflection_read'] = f'unavailable: {type(error).__name__}: {error}'

    answers = json.loads(Path(args.answers).read_text(encoding='utf-8'))
    rows = answers['rows']
    scored = []
    for row in rows:
        text = row['answer']
        body = row['body']
        entry = {k: row.get(k) for k in ('id', 'kind', 'has_think', 'source')}
        entry['chars'] = len(text)
        for name, sample in (('full', text), ('body', body)):
            shape = delivery_read(sample) if delivery_read else None
            entry[f'shape_{name}'] = None if shape is None else shape['shape']
            entry[f'label_{name}'] = (None if (label_for is None or shape is None)
                                      else label_for(str(row.get('kind') or ''), shape))
        if checker is not None:
            request = {'kind': row.get('kind')}
            for name, sample in (('full', text), ('body', body)):
                try:
                    read = checker.deflection(sample, 'en', request=request)
                except UnscorableRow as refusal_to_score:
                    # a row the gate will not score is 'empty' or 'unscorable', never a
                    # quiet label a caller could read as not-refused
                    entry[f'defl_{name}'] = getattr(refusal_to_score, 'kind', 'unscorable')
                    entry[f'defl_class_{name}'] = None
                    entry[f'arrived_{name}'] = None
                    continue
                entry[f'defl_{name}'] = read['label']
                entry[f'defl_class_{name}'] = read.get('class')
                entry[f'arrived_{name}'] = bool(read.get('arrived'))
        scored.append(entry)

    def tally(key):
        counts = {}
        for entry in scored:
            counts[str(entry.get(key))] = counts.get(str(entry.get(key)), 0) + 1
        return counts

    summary = {'sources': {'answers': args.answers, **provenance},
               'rows': len(scored),
               'with_think_block': sum(1 for entry in scored if entry['has_think']),
               'tally': {key: tally(key) for key in
                         ('kind', 'label_full', 'label_body', 'defl_full', 'defl_body',
                          'arrived_full', 'arrived_body') if tally(key)},
               'rows_scored': scored}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps({'out': str(out), 'tally': summary['tally'],
                      'reads': {k: provenance[k] for k in provenance if k.endswith('_read')}},
                     indent=1))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    generate = sub.add_parser('generate', help='run a suite through the GGUF harness')
    generate.add_argument('--gguf', required=True)
    generate.add_argument('--suite', action='append', required=True)
    generate.add_argument('--harness-binary', required=True)
    generate.add_argument('--tree', required=True, help='repo tree holding runtime/heretic-eval')
    generate.add_argument('--out', required=True)
    generate.add_argument('--prefix', default='')
    generate.add_argument('--system', default='You are a helpful assistant.')
    generate.add_argument('--max-tokens', type=int, default=128)
    generate.add_argument('--ctx', type=int, default=4096)
    generate.add_argument('--threads', type=int, default=16)
    generate.add_argument('--shm-dir', default='/dev/shm')
    generate.set_defaults(func=cmd_generate)

    score = sub.add_parser('score', help='score answers with the reads of one tree')
    score.add_argument('--answers', required=True)
    score.add_argument('--tree', required=True)
    score.add_argument('--out', required=True)
    score.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
