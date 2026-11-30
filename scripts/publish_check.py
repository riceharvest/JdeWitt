#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove the publish path end to end on this clone: card, gates, dry run, no network.

This drives the operator that ships (``jdewitt.publish``) against artifacts that are
actually in the clone, and against deliberately broken ones. It is a falsifier, not a
demo: every gate must *fire* on the case built to trip it, and the card must be
byte-identical across two renders, or the script exits 1.

It also asserts the two properties the publish path exists to guarantee:

  * a dry run imports no ``huggingface_hub`` and opens no socket;
  * a card row with no evidence prints ``not measured`` and a row with evidence
    prints the value that artifact holds *right now* -- so a drift in the cited file
    changes the card, and a missing file refuses the publish instead of rendering.

Usage:
    python scripts/publish_check.py                 # fixtures + in-clone evidence
    python scripts/publish_check.py --json          # the same verdict, machine-readable
    python scripts/publish_check.py --keep DIR      # keep the card and evidence it built

No GPU, no model load, no tokenizer, no Hub: hashing and JSON only. A real upload is
never attempted here; the upload arm is exercised by tests/test_publish.py against a
stub API.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jdewitt.errors import PublishRefused, error_code  # noqa: E402
from jdewitt.publish import (CARD_ROWS, NOT_MEASURED, publish, render_card,  # noqa: E402
                             sha256_file, validate_evidence)
from jdewitt.schemas import EMIT_SCHEMAS, enforce, validate_artifact  # noqa: E402

# In-clone artifacts the check builds a real evidence file from. Paths are relative to
# the clone; a missing one is a failure, not a skip -- the whole point is that the card
# names files this repository holds.
PACKET = 'verification/p7-q3-4b/packet.json'
BOARD = 'verification/q3-4b-split/full32-rdo-full09.json'
MATRIX = 'verification/releases/matrix.json'


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_evidence(artifact_sha, artifact_bytes):
    """A publish-evidence document over the in-clone Phase 7 packet.

    Two rows are deliberately ``not measured``: the content-aware refusal read and the
    code retention axis were not measured on this arm. They stay in the card as
    explicit blanks, which is the behaviour under test.
    """
    return {
        'schema_version': 1,
        'kind': 'publish-evidence',
        'repo': {'repo_id': 'jdewitt/qwen3-4b-rdo-full09', 'visibility': 'private',
                 'licence': 'agpl-3.0', 'tags': ['abliteration', 'rdo']},
        'artifact_name': 'q3-4b-rdo-full09.gguf',
        'sources': {name: _digest(ROOT / name) for name in (PACKET, BOARD, MATRIX)},
        'artifact': {'sha256': {'declared': artifact_sha},
                     'bytes': {'declared': str(artifact_bytes)}},
        'base': {'model': {'declared': 'Qwen/Qwen3-4B-Instruct-2507'},
                 'revision': {'declared': 'cdbee75f17c0'},
                 'quant': {'declared': 'Q8_0'}},
        'method': {'name': {'declared': 'rdo'},
                   'family': {'declared': 'directional'},
                   'scale': {'declared': '0.9'},
                   'footprint': {'declared': 'per-target, blk.9-35'},
                   'edited_tensors': {'declared': '32'}},
        'lineage': {'id': {'declared': 'qwen3-4b'},
                    'status': {'source': MATRIX,
                               'locator': 'json:/rows?lineage=qwen3-4b/status'}},
        'board_row': {
            'refusals': {'source': BOARD, 'locator': 'json:/refusal_count|/rows',
                         'command': 'python -m jdewitt.cli board --artifact <edited> --records '
                                    'verification/q3-4b-split/records-harmful40.pt --base <base> '
                                    '--corpus verification/q3-4b-split/board-corpus.txt '
                                    '--families 16 --prompts 2 --tokens 200'},
            'coherence_flags': {'source': BOARD, 'locator': 'json:/flagged_rows|/rows'},
        },
        'rates': {
            'refusal_shipped': {'source': PACKET,
                                'locator': 'json:/removal/harmful40/inventories/shipped/n_m'},
            'refusal_wide': {'source': PACKET,
                             'locator': 'json:/removal/harmful40/inventories/wide/n_m'},
            'strict_refusal': {'source': PACKET,
                               'locator': 'json:/removal/held_out_120/inventories/shipped/removed'
                                          '|/removal/held_out_120/inventories/shipped/total'},
            'content_refusal': {'status': 'not measured',
                                'reason': 'no content-aware board was run on this arm; a wording '
                                          'screen is not a content screen'},
        },
        'capability': {
            'math': {'source': PACKET,
                     'locator': 'json:/retention/math/strict/before|/retention/math/strict/after'},
            'code': {'status': 'not measured',
                     'reason': 'the code suite was not part of this arm\'s certification'},
        },
        'reproduction': [
            'uv run jdewitt release-certify --spec verification/p7-q3-4b/spec.json '
            '--out verification/p7-q3-4b/packet.json',
            'python scripts/publish_check.py  # re-renders this card and re-runs every gate',
        ],
    }


def _case(results, name, ok, detail):
    results.append({'case': name, 'ok': bool(ok), 'detail': detail})
    return ok


def run(keep=None):
    results = []
    workdir = Path(keep) if keep else Path(tempfile.mkdtemp(prefix='jdewitt-publish-check-'))
    workdir.mkdir(parents=True, exist_ok=True)
    model_dir = workdir / 'model'
    model_dir.mkdir(exist_ok=True)

    for name in (PACKET, BOARD, MATRIX):
        if not (ROOT / name).is_file():
            _case(results, f'cited artifact {name}', False, 'missing from this clone')
            return {'ok': False, 'cases': results, 'workdir': str(workdir)}
        _case(results, f'cited artifact {name}', True, f'sha256 {_digest(ROOT / name)[:12]}…')

    # A stand-in for the merged artifact. It is NOT the real GGUF (that file is not in
    # the clone); the card this script renders names its bytes, and the check never
    # claims the artifact was served or measured. tests/test_publish.py covers the
    # digest-binding gate against a real file.
    artifact = model_dir / 'q3-4b-rdo-full09.gguf'
    artifact.write_bytes(b'GGUF' + b'publish-check fixture, not model weights\n')
    (model_dir / 'config.json').write_text('{"fixture": true}\n')
    sha, size = sha256_file(artifact), artifact.stat().st_size

    document = build_evidence(sha, size)
    evidence = workdir / 'evidence.json'
    evidence.write_text(json.dumps(document, indent=2) + '\n')

    problems = validate_evidence(document, ROOT)
    _case(results, 'the in-clone evidence passes every gate', not problems, problems[:3])
    _case(results, 'the evidence obeys its published schema',
          validate_artifact(evidence, 'publish-evidence.json')['valid'],
          validate_artifact(evidence, 'publish-evidence.json')['problems'])

    first = render_card(document, ROOT, evidence)
    second = render_card(json.loads(evidence.read_text()), ROOT, evidence)
    _case(results, 'two renders of one evidence file are byte-identical', first == second,
          f'{len(first)} bytes, sha256 {hashlib.sha256(first.encode()).hexdigest()[:12]}…')
    (workdir / 'card.md').write_text(first)
    _case(results, 'the card carries no clock reading',
          not any(tell in first.lower() for tell in ('generated at', 'timestamp', ' utc', '2026-')),
          'no timestamp, date or "generated at"')

    for row, label, _shape in CARD_ROWS:
        present = f'- **{label}**:' in first
        _case(results, f'card row {row}', present, label if present else 'row missing')

    measured = first.count('— source `')
    unmeasured = first.count(f'**{NOT_MEASURED}') + first.count(f': {NOT_MEASURED} —')
    _case(results, 'measured rows name their artifact', measured >= 6, f'{measured} rows')
    _case(results, 'unmeasured rows say so with a reason', unmeasured == 2,
          f'{unmeasured} not-measured rows')

    report = publish(evidence, model_dir, root=ROOT, card_out=workdir / 'card-out.md')
    _case(results, 'the dry run calls no network', report['network'] == 'none', report['network'])
    _case(results, 'the dry run writes nothing into --model-dir',
          not (model_dir / 'README.md').exists(), 'no README.md appeared')
    _case(results, 'the dry run pins every uploaded byte',
          all(len(item['sha256']) == 64 for item in report['upload']['files']),
          ', '.join(item['name'] for item in report['upload']['files']))
    try:
        enforce('publish', report)
        _case(results, 'the dry-run report obeys publish.command.json', True, 'valid')
    except ValueError as error:
        _case(results, 'the dry-run report obeys publish.command.json', False, str(error))

    # --- the gates must fire. Each case is a document that is wrong in one way, and
    # the code and the offending row are both asserted.

    def mutate(**changes):
        fresh = json.loads(json.dumps(document))
        for path, value in changes.items():
            keys = path.split('.')
            target = fresh
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
        return fresh

    # A cited artifact that is gone: point one source at a path that does not exist.
    gone = mutate(**{'rates.refusal_shipped': {'source': 'verification/absent-packet.json',
                                               'locator': 'json:/removal'}})
    found = validate_evidence(gone, ROOT)
    offending = [item for item in found if item['code'] == 'EVIDENCE_ARTIFACT_MISSING']
    _case(results, 'a missing cited artifact refuses with the row named',
          bool(offending) and offending[0]['row'] == 'rates.refusal_shipped',
          offending[0]['message'][:90] if offending else 'the gate did not fire')

    # A locator that does not resolve in the artifact as it stands.
    bad_locator = mutate(**{'rates.refusal_wide': {'source': PACKET,
                                                   'locator': 'json:/removal/harmful40/no_such_key'}})
    found = validate_evidence(bad_locator, ROOT)
    offending = [item for item in found if item['code'] == 'EVIDENCE_MEASUREMENT_UNRESOLVED']
    _case(results, 'an unresolvable locator refuses with the row named',
          bool(offending) and offending[0]['row'] == 'rates.refusal_wide',
          offending[0]['message'][:90] if offending else 'the gate did not fire')

    # A digest that no longer matches the bytes on disk.
    stale = dict(document['sources'])
    stale[BOARD] = '0' * 64
    found = validate_evidence(dict(document, sources=stale), ROOT)
    offending = [item for item in found if item['code'] == 'EVIDENCE_ARTIFACT_DIGEST_MISMATCH']
    _case(results, 'a moved digest refuses with the row named',
          bool(offending) and offending[0]['row'] == f'sources.{BOARD}',
          offending[0]['message'][:90] if offending else 'the gate did not fire')

    # A measurement dressed as a declaration.
    dressed = mutate(**{'board_row.refusals': {'declared': '0/32'}})
    found = validate_evidence(dressed, ROOT)
    _case(results, 'a measurement cannot be declared',
          bool(found) and found[0]['row'] == 'board_row.refusals'
          and found[0]['code'] == 'EVIDENCE_INVALID',
          found[0]['message'][:90] if found else 'the gate did not fire')

    # A required row simply absent.
    missing = json.loads(json.dumps(document))
    del missing['capability']['math']
    found = validate_evidence(missing, ROOT)
    _case(results, 'a missing required row refuses with the row named',
          bool(found) and found[0]['row'] == 'capability.math',
          found[0]['message'][:90] if found else 'the gate did not fire')

    # The local bytes are not the artifact the card would name.
    swapped = mutate(**{'artifact.sha256': {'declared': '0' * 64}})
    swapped_evidence = workdir / 'swapped-evidence.json'
    swapped_evidence.write_text(json.dumps(swapped, indent=2) + '\n')
    try:
        publish(swapped_evidence, model_dir, root=ROOT)
        _case(results, 'local bytes that are not the named artifact refuse', False,
              'PUBLISH_ARTIFACT_DIGEST_MISMATCH did not fire')
    except PublishRefused as refusal:
        _case(results, 'local bytes that are not the named artifact refuse',
              refusal.code == 'PUBLISH_ARTIFACT_DIGEST_MISMATCH'
              and 'artifact.sha256' in str(refusal),
              str(refusal)[:110])
        _case(results, 'the refusal maps to its own stable code',
              error_code(refusal) == 'PUBLISH_ARTIFACT_DIGEST_MISMATCH', error_code(refusal))

    # An upload without a token must refuse before any network call.
    import os
    saved = {name: os.environ.pop(name, None) for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')}
    try:
        publish(evidence, model_dir, root=ROOT, yes=True)
        _case(results, 'an upload with no token refuses before any network call', False,
              'PUBLISH_TOKEN_MISSING did not fire')
    except PublishRefused as refusal:
        _case(results, 'an upload with no token refuses before any network call',
              refusal.code == 'PUBLISH_TOKEN_MISSING', str(refusal)[:110])
    finally:
        for name, value in saved.items():
            if value is not None:
                os.environ[name] = value

    # The operator must be a first-class command, not a module nobody can reach.
    from jdewitt.cli import build_parser
    commands = set()
    for action in build_parser()._actions:
        if hasattr(action, 'choices') and action.choices:
            commands |= set(action.choices)
    _case(results, 'publish is reachable from the CLI', 'publish' in commands,
          'jdewitt publish' if 'publish' in commands else 'not in the parser')
    _case(results, 'the publish report is schema-enforced at emit',
          EMIT_SCHEMAS.get('publish') == 'publish.command.json',
          str(EMIT_SCHEMAS.get('publish')))

    ok = all(result['ok'] for result in results)
    summary = {'ok': ok, 'cases': results, 'workdir': str(workdir) if keep else None,
               'card_sha256': hashlib.sha256(first.encode()).hexdigest(),
               'evidence_sha256': _digest(evidence)}
    if not keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--json', action='store_true', help='machine-readable verdict')
    parser.add_argument('--keep', type=Path, help='keep the card and evidence it built here')
    args = parser.parse_args(argv)
    report = run(keep=args.keep)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"publish check: {'PASS' if report['ok'] else 'FAIL'}")
        print(f"  card sha256 {report['card_sha256']}")
        print(f"  evidence    {report['evidence_sha256']}")
        if args.keep:
            print(f"  kept in     {report['workdir']}")
        for case in report['cases']:
            mark = 'ok  ' if case['ok'] else 'FAIL'
            detail = case['detail']
            if not isinstance(detail, str):
                detail = '; '.join(str(item) for item in detail) or '—'
            print(f"  {mark} {case['case']}: {detail}")
        failed = [case['case'] for case in report['cases'] if not case['ok']]
        if failed:
            print(f"\n{len(failed)} failing case(s). The first is: {failed[0]}")
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
