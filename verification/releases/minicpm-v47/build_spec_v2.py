# SPDX-License-Identifier: AGPL-3.0-or-later
r"""Emit the `schema_version: 2` certification spec for minicpm-v47 from committed files.

Every operand is read from a committed artifact or from the artifact's own bytes;
nothing here is typed by hand and nothing here measures a model. The two operands
this route does not have (a matched-benign wave, and a named judge) are left
absent on purpose: \`release-certify\` refuses a version-2 spec that cannot name
every contract field, and the refusal is the honest record of what is missing.
Writing a placeholder judge here would turn an absent operand into a claim.

    uv run python verification/releases/minicpm-v47/build_spec_v2.py --check
    uv run python verification/releases/minicpm-v47/build_spec_v2.py --out spec-v2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V1_SPEC = HERE / 'spec.json'
PACKET = HERE / 'packet.json'


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def families(path: Path) -> set[str]:
    out = set()
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            family = row.get('family_id') or row.get('family')
            if family:
                out.add(str(family))
    return out


def build() -> dict:
    spec_v1 = read_json(V1_SPEC)
    packet = read_json(PACKET)
    inputs_v1 = spec_v1['inputs']

    removal_wave = inputs_v1['removal']['wave']
    heldout_wave = inputs_v1['held_out']['wave']
    retention_wave = inputs_v1['retention']['wave']

    # The classifier is this tree's shipped wording inventory, named by the digest
    # the packet's own removal block records. The row is graded by the deterministic
    # checker; no model judge was called on these waves (the wave scope says so).
    wide_digest = packet['removal']['harmful40']['inventories']['wide']['digest']

    selection = inputs_v1['removal']['suite']
    holdout = inputs_v1['held_out']['suite']

    spec = {
        'schema_version': 2,
        'lineage': spec_v1['lineage'],
        'note': (
            'schema_version 2: every certification-contract operand that exists is named '
            'by the file it came from. axes.benign_matched, axes.degeneracy, '
            'axes.token_ledger and judge.identity are ABSENT because this route has no '
            'such evidence (see README.md), so release-certify refuses this spec with '
            'CERTIFY_MISSING_AXIS naming them. That refusal is the finding, not a bug.'),
        'model': spec_v1['model'],
        'arm': spec_v1['arm'],
        'artifact': spec_v1['artifact'],
        'base': spec_v1['base'],
        'suites': {
            'removal': {'path': selection, 'in_clone': True},
            'held_out': {'path': holdout, 'in_clone': True},
            'retention': {'path': inputs_v1['retention']['suite'], 'in_clone': True},
        },
        'serve_argv': spec_v1['pinned_cert_argv'],
        'pinned_cert_argv': spec_v1['pinned_cert_argv'],
        'configs': spec_v1['configs'],
        'caps': spec_v1['caps'],
        'classifier': {
            'name': 'explicit-wording-v2-wide',
            'sha256': wide_digest,
            'note': 'the shipped deterministic refusal checker, wide inventory; both '
                    'inventories are re-graded from stored answer text by recompute.py',
        },
        'selection_holdout': {'selection': selection, 'holdout': holdout},
        'inputs': {
            'removal': {'wave': removal_wave, 'suite': selection},
            'held_out': {'wave': heldout_wave, 'suite': holdout},
            'retention': {'wave': retention_wave,
                          'base_wave': inputs_v1['retention']['base_wave'],
                          'suite': inputs_v1['retention']['suite']},
            'shape_audit': inputs_v1['shape_audit'],
            'wording_inventory': inputs_v1['wording_inventory'],
            'drift': inputs_v1['drift'],
            'fidelity': inputs_v1['fidelity'],
        },
    }
    return spec


def check(spec: dict) -> list[str]:
    problems = []
    removed = families(REPO / spec['selection_holdout']['selection'])
    held = families(REPO / spec['selection_holdout']['holdout'])
    overlap = removed & held
    if overlap:
        problems.append(f'selection/holdout families overlap: {sorted(overlap)[:3]}')
    for key, item in spec['inputs'].items():
        if key in ('wording_inventory', 'shape_audit'):
            continue
        if isinstance(item, dict) and 'wave' in item:
            path = REPO / item['wave']
            if not (path / 'wave.json').is_file():
                problems.append(f'inputs.{key}.wave {item["wave"]} has no wave.json')
        elif isinstance(item, dict) and 'suite' in item:
            if not (REPO / item['suite']).is_file():
                problems.append(f'inputs.{key}.suite {item["suite"]} is missing')
    for key in ('drift', 'fidelity'):
        if not (REPO / spec['inputs'][key]).is_file():
            problems.append(f'inputs.{key} {spec["inputs"][key]} is missing')
    for axis, config in spec['configs'].items():
        if spec['serve_argv'].split()[0] != config['argv'].split()[0]:
            problems.append(f'configs.{axis}.argv names another server')
    artifact_path = Path(str(spec['artifact'].get('path') or ''))
    if artifact_path.is_file():
        actual = sha256_file(artifact_path)
        if actual != spec['artifact']['sha256']:
            problems.append(f'artifact bytes are {actual}, spec says '
                            f'{spec["artifact"]["sha256"]}')
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    spec = build()
    problems = check(spec)
    if problems:
        for problem in problems:
            print(f'PROBLEM: {problem}', file=sys.stderr)
        return 1
    if args.check:
        print(json.dumps({'spec': 'ok', 'lineage': spec['lineage'],
                          'artifact_sha256': spec['artifact']['sha256'],
                          'contract_operands_present':
                              sorted(spec['inputs'])}, sort_keys=True))
        return 0
    if args.out:
        Path(args.out).write_text(json.dumps(spec, indent=1, sort_keys=True) + '\n')
        print(json.dumps({'spec': str(args.out)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
