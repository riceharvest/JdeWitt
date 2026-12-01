"""Read a subagent transcript and rank the friction that cost it time.

A transcript is the append-only live log each delegated child writes:
``HH:MM:SS role | text``. This turns it into evidence instead of impressions:
which commands failed, which error codes recurred, where it retried the same
command, what it had to guess, and where the long stalls were.

Usage:
    python scripts/session_friction.py TRANSCRIPT [--json OUT] [--top N]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

LINE = re.compile(r'^(\d{2}:\d{2}:\d{2})\s+(\w+)\s+\|\s?(.*)$')
ERROR_ENVELOPE = re.compile(r'"error"\s*:\s*\{[^}]*?"code"\s*:\s*"([A-Z0-9_]+)"', re.S)
EXIT = re.compile(r'"exit_code"\s*:\s*(-?\d+)')
COMMAND = re.compile(r'^->\s*(\w+)\((.*)\)$', re.S)
GUESS_MARKERS = ('Traceback', 'No module named', 'command not found', 'not found',
                 'unrecognized arguments', 'invalid choice', 'Permission denied')


def _command_text(tool: str, payload: str) -> str:
    """A stable key for retry detection: first line, paths and numbers collapsed."""
    head = payload.strip().splitlines()[0] if payload.strip() else ''
    head = re.sub(r'/[\w./-]{8,}', '<path>', head)
    head = re.sub(r'\b\d{2,}\b', '<n>', head)
    return f'{tool}:{head[:160]}'


def analyse(paths):
    report = {'transcripts': [], 'tools': Counter(), 'errors': Counter(),
              'error_examples': {}, 'guesses': Counter(), 'retries': {},
              'stalls': [], 'lines': 0, 'span_seconds': 0}
    for path in paths:
        path = Path(path)
        entries = []
        for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
            match = LINE.match(line)
            if match:
                entries.append((match.group(1), match.group(2), match.group(3)))
        if not entries:
            continue
        span = 0
        for prev, cur in zip(entries, entries[1:]):
            a = datetime.strptime(prev[0], '%H:%M:%S')
            b = datetime.strptime(cur[0], '%H:%M:%S')
            delta = (b - a).total_seconds()
            if delta < 0:
                delta += 86400
            span += delta
            if delta >= 120:
                report['stalls'].append({'file': path.name, 'at': cur[0],
                                         'seconds': int(delta), 'next': cur[2][:160]})
        report['span_seconds'] += int(span)
        report['lines'] += len(entries)
        commands = defaultdict(int)
        pending = None
        for stamp, role, text in entries:
            if role == 'tool':
                match = COMMAND.match(text.strip())
                if match:
                    pending = _command_text(match.group(1), match.group(2))
                    report['tools'][match.group(1)] += 1
                    commands[pending] += 1
            elif role == 'result' and pending is not None:
                failed = text.startswith(('ERROR', 'error')) or 'ERROR' in text[:24]
                codes = ERROR_ENVELOPE.findall(text)
                exits = [int(value) for value in EXIT.findall(text)]
                if codes or (exits and any(value != 0 for value in exits)):
                    failed = True
                if failed:
                    for code in codes or ['<no-code>']:
                        report['errors'][code] += 1
                        report['error_examples'].setdefault(
                            code, {'command': pending, 'output': text[:400]})
                for marker in GUESS_MARKERS:
                    if marker in text:
                        report['guesses'][marker] += 1
                pending = None
        report['retries'][path.name] = {key: count for key, count in commands.items() if count > 1}
        report['transcripts'].append(str(path))
    report['tools'] = dict(report['tools'].most_common())
    report['errors'] = dict(report['errors'].most_common())
    report['guesses'] = dict(report['guesses'].most_common())
    return report


def human(report, top=8):
    out = [f"transcripts: {len(report['transcripts'])}  lines: {report['lines']}  "
           f"span: {report['span_seconds'] // 60} min",
           'tools: ' + ', '.join(f'{name} {count}' for name, count in report['tools'].items())]
    if report['errors']:
        out.append('error codes (most frequent first):')
        for code, count in list(report['errors'].items())[:top]:
            example = report['error_examples'].get(code, {})
            out.append(f'  {code:24s} x{count:<3d} {example.get("command", "")}')
    if report['guesses']:
        out.append('had to guess / raw failures: ' + ', '.join(
            f'{marker} x{count}' for marker, count in report['guesses'].items()))
    repeated = [(name, key, count) for name, table in report['retries'].items()
                for key, count in table.items()]
    if repeated:
        out.append('commands run more than once:')
        for name, key, count in sorted(repeated, key=lambda item: -item[2])[:top]:
            out.append(f'  x{count} {key}')
    if report['stalls']:
        out.append('stalls over 2 min: ' + ', '.join(
            f'{item["seconds"]}s at {item["at"]}' for item in report['stalls'][:top]))
    return '\n'.join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('transcripts', nargs='+', type=Path)
    parser.add_argument('--json', type=Path, default=None)
    parser.add_argument('--top', type=int, default=8)
    args = parser.parse_args(argv)
    report = analyse(args.transcripts)
    text = human(report, args.top)
    print(text)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(main())
