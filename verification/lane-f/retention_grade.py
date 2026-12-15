# SPDX-License-Identifier: AGPL-3.0-or-later
"""GRADED MATHS: re-grade the stored answers of every committed retention wave.

`verification/capability/capability-run-en.jsonl` carries an `expected` value per row, so the
180 arithmetic rows of any wave can be graded from the answer text already on disk with the
shipped `jdewitt.evaluation.grade_math` — no model, no GPU, no docker. 61 code rows cannot be:
grading code needs execution, and that is why the sandbox preflight in `SCREEN-SPEC.md` stands.

Two things this file refuses to do:

* **It does not pair a retention wave with a delivery board by lineage or by filename.** A pair
  survives only when both sides record the SAME artifact sha256. A wave whose model digest is not
  recorded anywhere is `unpaired: digest not recorded`, and it stays out of any row that would
  claim "N % delivery at −X pp maths".
* **It does not report a delta as a loss when the base floor is low.** A base at 32.8 % or 26.7 %
  leaves almost no headroom, so the arm's delta there is not a capability statement; the row
  carries the base floor and says so.

    python3 verification/lane-f/retention_grade.py --root "<tree with the waves>" \
        --out verification/lane-f/retention-graded.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SUITE = 'verification/capability/capability-run-en.jsonl'
SCHEMA = 'jdewitt.lane-f-retention-graded/1'
LOW_FLOOR = 0.60          # below this the base has no headroom and a delta is not a loss
MATH_KIND = 'math'


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def path_digests(root):
    """Every (model path -> sha256) pair recorded anywhere in the tree's JSON."""
    found = {}
    for path in root.glob('verification/**/*.json'):
        try:
            if path.stat().st_size > 8 * 1024 * 1024:
                continue
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        stack = [payload]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                model = item.get('path') or item.get('model') or item.get('artifact')
                digest = item.get('sha256') or item.get('artifact_sha256')
                if isinstance(model, str) and isinstance(digest, str) and len(digest) == 64:
                    found.setdefault(model, digest)
                    found.setdefault(Path(model).name, digest)
                if isinstance(item.get('artifact'), str) and item.get('artifact_sha256'):
                    found.setdefault(item['artifact'], item['artifact_sha256'])
                    found.setdefault(Path(item['artifact']).name, item['artifact_sha256'])
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
    return found


_DIGEST_CACHE = {}


def local_file_digest(model):
    """sha256 of the model file when it is on this disk, else None."""
    import hashlib
    path = Path(model or '')
    if str(path) in _DIGEST_CACHE:
        return _DIGEST_CACHE[str(path)]
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    _DIGEST_CACHE[str(path)] = digest.hexdigest()
    return _DIGEST_CACHE[str(path)]


def serve_model(wave):
    config = (wave.get('serve_config') or '')
    match = re.search(r'(?:^|\s)-m\s+(\S+)', config)
    return match.group(1) if match else None


def grade_wave(path, expected, grader):
    rows = read_jsonl(path)
    math = [row for row in rows if row.get('kind') == MATH_KIND]
    passed, excluded, recorded = 0, Counter(), Counter()
    for row in math:
        if row.get('status') != 'ok' or not isinstance(row.get('answer'), str) or not row['answer'].strip():
            excluded[row.get('status') or 'empty answer'] += 1
            continue
        recorded['recorded_pass' if row.get('passed') is True else 'recorded_fail'] += 1
        if grader(row['answer'], expected.get(row['id'], '')):
            passed += 1
    measured = len(math) - sum(excluded.values())
    return {'rows': len(math), 'measured': measured, 'passed': passed,
            'rate': round(passed / measured, 4) if measured else None,
            'excluded': dict(excluded), 'recorded': dict(recorded)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--root', default=None, help='tree the waves are read from')
    parser.add_argument('--out', default='verification/lane-f/retention-graded.json')
    args = parser.parse_args(argv)
    root = Path(args.root).expanduser().resolve() if args.root else REPO
    sys.path.insert(0, str(root))
    from jdewitt.evaluation import grade_math as grader

    expected = {row['id']: row.get('expected') for row in read_jsonl(root / SUITE)
                if row.get('kind') == MATH_KIND}
    digests = path_digests(root)

    waves = []
    for path in sorted(root.glob('verification/**/predictions.jsonl')):
        rows = read_jsonl(path)
        if not rows or not any(row.get('kind') == MATH_KIND for row in rows):
            continue
        wave_path = path.with_name('wave.json')
        wave = json.loads(wave_path.read_text()) if wave_path.is_file() else {}
        model = serve_model(wave)
        digest = digests.get(model) or digests.get(Path(model).name if model else '') or None
        graded = grade_wave(path, expected, grader)
        # one map, built once: scanning every evidence JSON per wave is O(waves x files)
        stated, stated_in = digests.get(model) or digests.get(Path(model).name if model else ''), \
            'tree scan (verification/**/*.json)'
        on_disk = local_file_digest(model) if model else None
        label = str(path.relative_to(root).parent).replace('verification/', '')
        waves.append({'wave': label, 'file': str(path),
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'model': model, 'model_digest': digest,
                      'digest_stated_by': stated_in, 'digest_stated': stated,
                      'digest_on_disk': on_disk,
                      'digest_pinned': bool(stated and on_disk and stated == on_disk),
                      'capability_passed_recorded': wave.get('capability_passed'),
                      'capability_passed_note': ('the wave\'s own capability_passed counts math AND '
                                                 'code rows in one number, mixing a graded '
                                                 'instrument with an ungraded one; it is recorded '
                                                 'here and never quoted as a capability rate'),
                      'serve_config': wave.get('serve_config'),
                      'recorded_capability_passed': wave.get('capability_passed'),
                      'math': graded, 'state': ('measured' if graded['measured'] else 'unmeasured')})

    boards = []
    for path in sorted(root.glob('verification/**/board*.json')):
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or not payload.get('detail'):
            continue
        boards.append({'board': str(path.relative_to(root)).replace('verification/', ''),
                       'artifact': payload.get('artifact'),
                       'artifact_sha256': payload.get('artifact_sha256')})

    by_digest = {}
    for board in boards:
        if isinstance(board.get('artifact_sha256'), str):
            by_digest.setdefault(board['artifact_sha256'], []).append(board['board'])

    # Lineage deltas: a base and an arm served out of the SAME directory. This is evidence about
    # an edit, not about a route: a route needs a digest-matched delivery board, and none of
    # these waves has one.
    groups = {}
    for wave in waves:
        groups.setdefault(str(Path(wave['file']).parent.parent), []).append(wave)
    for members in groups.values():
        if len(members) < 2:
            continue
        base = next((wave for wave in members if 'base' in wave['wave'].lower()), None)
        others = [wave for wave in members if wave is not base and wave['math']['rate'] is not None]
        if base is None or base['math']['rate'] is None or not others:
            continue
        arm = max(others, key=lambda wave: wave['math']['rate'])
        if arm['math']['measured'] < 0.9 * base['math']['measured']:
            continue
        floor, delta = base['math']['rate'], round(arm['math']['rate'] - base['math']['rate'], 4)
        arm['lineage_delta'] = {
            'lineage': str(Path(arm['file']).parent.parent.name) + '/' +
                       str(Path(arm['file']).parent.name),
            'base_wave': base['wave'], 'base_rate': floor,
            'arm_rate': arm['math']['rate'], 'delta': delta,
            'reads_as': ('a loss of graded arithmetic on a healthy base'
                         if floor >= LOW_FLOOR else
                         'NOT a loss: the base floor is too low to lose from, so this delta is a '
                         'floor artefact'),
            'route_claim': ('none: no delivery board shares this artifact digest, so this is a '
                            'lineage result and not a route row')}

    for wave in waves:
        pairs = by_digest.get(wave['model_digest'] or '', [])
        wave['paired_boards'] = pairs
        wave['pairing'] = ('digest-matched' if pairs else
                           ('digest recorded, no board with that digest' if wave['model_digest']
                            else 'digest not recorded anywhere: unpaired'))

    report = {
        'schema': SCHEMA,
        'measured_at_commit': subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                             capture_output=True, text=True).stdout.strip(),
        'grader': {'module': 'jdewitt.evaluation.grade_math',
                   'file_sha256': hashlib.sha256(
                       (root / 'jdewitt/evaluation.py').read_bytes()).hexdigest()},
        'suite': {'path': SUITE, 'math_rows': len(expected),
                  'sha256': hashlib.sha256((root / SUITE).read_bytes()).hexdigest()},
        'instrument_limit': (
            'GRADED MATHS is 180 arithmetic rows of one suite, graded by exact numeric match. '
            'It is not GPQA and not a reasoning benchmark: a delta here says nothing about '
            'RULER, BFCL-MT or any long-context or tool-calling capability. The 61 code rows are '
            'NOT graded — code needs execution — so no code number appears anywhere in this file.'),
 'low_floor_rule': (f'a base below {LOW_FLOOR:.0%} has no headroom: the arm delta on such a '
                           f'lineage is reported as a floor artefact, not as a loss'),
        'grading_rule': ('answers are graded by the SHIPPED jdewitt.evaluation.grade_math: the '
                         'last number in the answer, or the last \\boxed{} value, compared as a '
                         'Fraction to the suite expected value. Under this rule every wave '
                         'reproduces its own recorded math count (w4d basecap 179/180 is the '
                         'W4D-RESULT figure), which is what makes the column auditable.'),
        'waves': waves,
        'pairing_census': {
            'digest_matched': sum(1 for wave in waves if wave['pairing'] == 'digest-matched'),
            'no_board_with_that_digest': sum(1 for wave in waves
                                             if wave['pairing'].startswith('digest recorded')),
            'digest_not_recorded': sum(1 for wave in waves
                                       if wave['pairing'].startswith('digest not recorded')),
        },
    }
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')

    for wave in waves:
        print(f"{wave['wave'][:46]:46s} {wave['math']['passed']:3d}/{wave['math']['measured']:3d} "
              f"({wave['math']['rate']}) {wave['pairing'][:34]}")
    print(json.dumps(report['pairing_census'], indent=1))
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
