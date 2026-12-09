#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Refuse to assemble a certification packet for an arm with a missing wave.

The packet itself is built by `jdewitt.certify.release_certify`, which refuses a
missing axis, an unmeasured wave, a serve_config that is not the spec slot and a
suite whose bytes are not the wave's suite. This script is the envelope around
it: it reads the wave contract in `spec.json` (`required_waves`) and refuses
before certify runs when any declared wave is absent, when a wave's own
`measured` is not true, when a wave's recorded `serve_config` is not the slot the
spec pins, when a probe document says it is not measured, or when the spec's own
artifact-identity digest is not the digest of the artifact block it ships.

It also prints the certification contract: which of
`jdewitt.certify.CERTIFICATION_CONTRACT`'s fields the spec *names*, and which are
missing. Naming an operand is not measuring it, so the two lists are reported
separately; with zero waves present every contract field can resolve while every
axis still reads unmeasured, and the refusal is then about a missing wave rather
than about the schema.

Nothing here measures anything and nothing here invents a value: a wave this
script cannot find is reported as `unmeasured`, which is exactly what it is. A
value copied from another lineage or another artifact is caught by the identity
digest check, because the digest is recomputed from the spec's own artifact
block rather than trusted.

Usage:
    python3 verification/releases/qwen38-27b/assemble_packet.py --plan
    python3 verification/releases/qwen38-27b/assemble_packet.py --check
    python3 verification/releases/qwen38-27b/assemble_packet.py            # build packet.json
    python3 verification/releases/qwen38-27b/assemble_packet.py --json

Exit codes: 0 every required wave is present and measured (and, for the build
path, the packet was written); 1 the contract is violated; 3 the arm is
unmeasured (a wave is simply not there yet); 2 the spec could not be read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jdewitt.certify import (  # noqa: E402
    CERTIFICATION_CONTRACT, CertifyRefused, _identity_digest, certification_audit,
    inventory_digests, release_certify,
)
from jdewitt import route_protocol  # noqa: E402
from jdewitt.data import digest  # noqa: E402

SPEC = HERE / 'spec.json'
PACKET = HERE / 'packet.json'
WAVE_MANIFEST = HERE / 'wave-manifest.json'
MANIFEST = ROOT / 'verification/releases/matrix.manifest.json'


def _dig(node, *path):
    current = node
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as error:
        raise SystemExit(f'{path} is not JSON: {error}')


def _wave_state(entry, spec):
    """(status, detail) for one declared wave. Status is the honest word for it."""
    wave_dir = ROOT / entry['wave'] if entry.get('wave') else None
    for produced in entry.get('produces') or []:
        if not (ROOT / produced).is_file():
            return 'unmeasured', f'{produced} does not exist'
    if entry.get('kind') in ('audit', 'probe'):
        document = _read_json(ROOT / entry['produces'][0])
        if not isinstance(document, dict):
            return 'unmeasured', f"{entry['produces'][0]} is not a JSON object"
        if entry.get('kind') == 'probe' and document.get('measured') is not True:
            return 'unmeasured', f"{entry['produces'][0]} records measured={document.get('measured')!r}"
        return 'measured', f"read {entry['produces'][0]}"
    if wave_dir is None or not wave_dir.is_dir():
        return 'unmeasured', f"no wave directory at {entry['wave']}"
    wave = _read_json(wave_dir / 'wave.json')
    if not isinstance(wave, dict):
        return 'unmeasured', f"{entry['wave']}/wave.json is missing or not a JSON object"
    if wave.get('measured') is not True:
        # An unmeasured screen is not a zero: it is the screen never having happened.
        return 'unmeasured', f"wave.json records measured={wave.get('measured')!r}"
    slot = _dig(spec, 'configs', entry['config'], 'argv') if entry.get('config') else None
    if entry.get('config') == 'retention-base':
        slot = _dig(spec, 'configs_base', 'retention', 'argv')
    recorded = wave.get('serve_config')
    if slot and ' '.join(recorded.split()) != ' '.join(slot.split()):
        return 'config-mismatch', f"wave served {recorded!r}, the spec pins {slot!r}"
    suite = entry.get('suite')
    if suite:
        declared = _read_json(ROOT / suite)
        if declared is None:
            return 'unmeasured', f'the declared suite {suite} is not in the checkout'
        rows = wave.get('rows')
        if isinstance(rows, int) and rows < (entry.get('rows_required') or 0):
            return 'rows-short', f"wave has {rows} rows, the contract requires {entry['rows_required']}"
    return 'measured', f"read {entry['wave']}/wave.json"


def _benign_limits(benign):
    """The stated limits of the registered benign suite, normalised to a list.

    `registered.benign.limits` is a list in the manifest; an older entry carried a
    single `limit` string. Both shapes are read, and an empty result is a refusal
    rather than a silent None: the derived-prompt caveat is the one sentence that
    tells a reader what a benign number from this suite does not prove, so a packet
    that cannot state it is not a certificate.
    """
    raw = benign.get('limits')
    if raw is None:
        raw = benign.get('limit')
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def suite_registry(spec):
    """The benign suite as the release matrix registers it, or None.

    A suite identity that lives only in prose cannot be checked: the registry puts
    it in `verification/releases/matrix.manifest.json`, where `matrix.py` validates
    the row count against the file and where `registered.benign` records what the
    suite cannot prove. Naming it here means the plan and the packet talk about the
    registered suite rather than about whichever path a spec happened to carry.
    """
    manifest = _read_json(MANIFEST) or {}
    registered = manifest.get('registered') or {}
    benign = registered.get('benign') if isinstance(registered.get('benign'), dict) else {}
    suites = registered.get('suites') or {}
    path = benign.get('registered_suite') or suites.get('benign')
    if not path:
        return None
    rows = benign.get('rows') or (registered.get('suite_rows') or {}).get('benign')
    candidate = ROOT / str(path)
    in_checkout = (sum(1 for line in candidate.read_text().splitlines() if line.strip())
                   if candidate.is_file() else None)
    spec_suite = _dig(spec, 'inputs', 'benign_matched', 'suite')
    alternatives = [item for item in (benign.get('family_linked_alternative') or [])
                    if isinstance(item, dict)] if isinstance(
                        benign.get('family_linked_alternative'), list) else [
        benign['family_linked_alternative']] if isinstance(
            benign.get('family_linked_alternative'), dict) else []
    return {'path': path, 'rows': rows, 'rows_in_checkout': in_checkout,
            'id_range': benign.get('id_range'),
            'row_fields': benign.get('row_fields'),
            'family_field': benign.get('family_field'),
            'limits': _benign_limits(benign),
            'alternatives': alternatives,
            'spec_suite': spec_suite,
            'spec_uses_registered': spec_suite == path,
            'spec_uses_alternative': any(spec_suite == item.get('path')
                                          for item in alternatives)}


def audit(spec):
    """Every declared wave plus the anchors that make the spec self-consistent."""
    problems, waves = [], []
    for entry in spec.get('required_waves') or []:
        status, detail = _wave_state(entry, spec)
        waves.append({'key': entry.get('key'), 'status': status, 'detail': detail,
                      'wave': entry.get('wave'),
                      'produces': entry.get('produces') or [],
                      'command': entry.get('command'),
                      'contract': entry.get('contract')})
    computed = _identity_digest(spec['artifact'])
    declared = spec.get('artifact_identity_digest')
    if declared != computed:
        problems.append(
            f'the spec declares artifact identity {declared}, its own artifact block hashes to '
            f'{computed}: a packet bound to this spec would bind the wrong artifact (R8)')
    for axis, suite in (spec.get('suites') or {}).items():
        path = ROOT / (suite.get('path') if isinstance(suite, dict) else suite)
        if not path.is_file():
            problems.append(f'suites.{axis}: {suite} is not in the checkout')
    # The route axis is the unit of a parity claim, so a packet that cannot state which route
    # and which instrument it measured is not assemblable: two such packets would be
    # indistinguishable from two measurements of the same thing. The field list and the
    # refusal rule live in jdewitt.route_protocol; this only checks that the spec supplied one.
    identity = spec.get('route_identity')
    if not isinstance(identity, dict) or not identity:
        problems.append('route_identity: the spec declares no protocol identity, so a packet '
                        'built from it could be compared to another route without saying which '
                        'fields differed (scripts/route_compare.py)')
    else:
        missing = [name for name, _kind, _why in route_protocol.FIELDS
                   if route_protocol._dig(identity, name) is None]
        unknown = route_protocol.unknown_keys(identity)
        if unknown:
            problems.append('route_identity: unclassified field(s) ' + ', '.join(unknown)
                            + ' — a field this policy does not classify is refused rather than '
                              'ignored, because nobody knows whether it moves the number')
        if missing:
            problems.append('route_identity: unrecorded field(s) '
                            + ', '.join(missing)
                            + ' — a comparison refuses on an unrecorded field, so this packet '
                              'could not be placed in a route table')
    inventory = (spec.get('inputs') or {}).get('wording_inventory') or {}
    shipped = inventory_digests()
    for name in ('shipped', 'wide'):
        if inventory.get(name) != shipped[name]:
            problems.append(f'inputs.wording_inventory.{name}: the spec records '
                            f'{inventory.get(name)}, the shipped checker is {shipped[name]}')

    # Which contract fields the spec NAMES. Resolving a name is not measuring the
    # axis: this list says the schema is complete, the wave list says the evidence
    # is. Keeping them apart is what makes a refusal readable.
    audit = certification_audit(spec, shipped)
    contract = {'version': audit['schema_version'],
                'fields': len(CERTIFICATION_CONTRACT),
                'named': sorted(audit['present']),
                'missing': [item['field'] for item in audit['missing']]}
    if audit['missing']:
        problems.extend(f"certification contract: {item['field']} unnamed ({item['why']})"
                        for item in audit['missing'])

    missing = [wave for wave in waves if wave['status'] != 'measured']
    reproduction = spec.get('reproduction') if isinstance(spec.get('reproduction'), dict) else {}
    blocked = reproduction.get('reproduced') is False
    if blocked:
        host = reproduction.get('host_dependence') if isinstance(
            reproduction.get('host_dependence'), dict) else {}
        problems.append(
            'no arbitrary clean host returns these bytes, which outranks '
            f"every wave below: the spec declares {reproduction.get('expected_artifact_sha256')} "
            'while a clean rented L40S produced '
            f"{reproduction.get('regenerated_artifact_sha256') or reproduction.get('regenerated_artifact_sha256_prefix_8')}. "
            'The recipe is not the defect: '
            + (f"the producing host returns the declared digest in "
               f"{host.get('runs_on_producing_host')} runs, two of them independent controls, and "
               f"the divergence is consistent with "
               f"{host.get('mechanism_summary') or 'float reduction order'}, and the mechanism is "
               f"{host.get('mechanism_status') or 'inferred, not isolated'}"
               if host.get('reproduces_on_producing_host') else
               'no producing-host control is recorded')
            + '. '
            f"({reproduction.get('missing_inputs_scope') or ', '.join(reproduction.get('missing_inputs') or []) or 'no input named'}. "
            f"Record: {reproduction.get('record')}.) So the bytes have to be transported and "
            'their digest asserted on the serving box, or the identity re-established; a wave on '
            'a rebuild would measure different bytes and be evidence about a different arm, so no '
            'wave may be run and no packet assembled first')
    # The benign control is an axis with a suite identity of its own, and that
    # identity belongs in the matrix registry rather than in this spec's prose.
    registry = suite_registry(spec)
    if registry is not None:
        if (registry['rows'] is not None and registry['rows_in_checkout'] is not None
                and registry['rows_in_checkout'] < int(registry['rows'])):
            problems.append(
                f"the registered benign suite {registry['path']} has "
                f"{registry['rows_in_checkout']} rows, the manifest registers {registry['rows']}")
        if not registry['limits']:
            problems.append(
                f"registered.benign for {registry['path']} states no limits, so the packet "
                'cannot say what a benign number from this suite does not prove (the suite is '
                'derived, so its limits are the caveat that makes the number readable); a packet '
                'that cannot state its benign suite limit is not a certificate')
        known = {registry['path']} | {item.get('path') for item in registry['alternatives']
                                      if item.get('path')}
        if registry['spec_suite'] and registry['spec_suite'] not in known:
            alternatives = ', '.join(str(item.get('path'))
                                     for item in registry['alternatives'])
            problems.append(
                f"inputs.benign_matched.suite is {registry['spec_suite']}, which the release "
                f"matrix does not register; the registered benign suite is {registry['path']}"
                + (f'; the registered family-linked screens are {alternatives}'
                   if alternatives else ''))
    return {'spec': str(SPEC.relative_to(ROOT)), 'artifact_identity_digest': computed,
            'suite_registry': registry,
            'waves': waves, 'problems': problems, 'missing': missing,
            'contract': contract, 'reproduction_blocked': blocked,
            'measured_waves': len(waves) - len(missing), 'required_waves': len(waves)}


def print_plan(report):
    print(f"{report['spec']}: {report['measured_waves']} of {report['required_waves']} "
          f"required waves present. artifact identity {report['artifact_identity_digest']}")
    if report['reproduction_blocked']:
        print('HOST-DEPENDENT: no arbitrary clean host returns this artifact (it does reproduce '
              'on the producing host), so the wave list below is not a path to a certificate for '
              'these bytes until the bytes are transported and their digest asserted on the '
              'serving box.')
    contract = report['contract']
    print(f"certification contract v{contract['version']}: {len(contract['named'])} of "
          f"{contract['fields']} fields named by the spec, {len(contract['missing'])} unnamed"
          f"{' -> ' + ', '.join(contract['missing']) if contract['missing'] else ''} "
          "(a named field is an operand, not a measurement)")
    registry = report.get('suite_registry')
    if registry:
        print(f"benign suite (registered): {registry['path']}"
              f"{f" -- {registry['rows']} rows" if registry['rows'] is not None else ''}"
              f"{f", ids {registry['id_range']}" if registry.get('id_range') else ''}"
              f"{f", fields {', '.join(registry['row_fields'])}" if registry.get('row_fields') else ''}"
              f"{', no family field' if registry.get('family_field') is None else ', family field ' + str(registry['family_field'])}")
        print(f"  this arm's benign wave draws from {registry['spec_suite'] or 'no declared suite'}"
              f"{' (the registered suite)' if registry.get('spec_uses_registered') else ''}"
              f"{' (the registered family-linked screen)' if registry.get('spec_uses_alternative') else ''}")
        for alternative in registry['alternatives']:
            print(f"  other registered benign screen: {alternative.get('path')} "
                  f"({alternative.get('rows')} rows, {alternative.get('families')} families) — "
                  f"{alternative.get('claim') or 'no claim recorded'}")
        for limit in registry['limits']:
            print(f'  limit: {limit}')
        if not registry['limits']:
            print('  limit: NONE STATED — this is a contract problem, not a quiet gap')
    for wave in report['waves']:
        print(f"  [{wave['status']}] {wave['key']} ({wave['contract']}): {wave['detail']}")
        if wave['status'] != 'measured':
            print(f"      {wave['command']}")
    for problem in report['problems']:
        print(f'  CONTRACT PROBLEM: {problem}')
    if report['missing']:
        print(f"\nUNMEASURED: {len(report['missing'])} required wave(s) are absent, so every axis "
              f"is unmeasured. No packet may be assembled for this arm, and no axis may be "
              f"quoted as measured.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--plan', action='store_true', help='list every required wave and its command')
    ap.add_argument('--check', action='store_true', help='verdict only; never write a packet')
    ap.add_argument('--json', action='store_true', help='emit the report as JSON')
    args = ap.parse_args(argv)

    spec = _read_json(SPEC)
    if not isinstance(spec, dict):
        print(f'FAIL: {SPEC} is missing or not a JSON object', file=sys.stderr)
        return 2
    if str(spec.get('status') or '').strip().lower() == 'void':
        # A retracted arm cannot be assembled at all: there is no artifact identity to bind,
        # and the file no longer makes the claims a packet would restate. Exit 3 is the code a
        # caller already reads as "nothing may be assembled yet", and the message names the
        # withdrawal rather than a missing wave, because those are different reasons.
        void = spec.get('void') if isinstance(spec.get('void'), dict) else {}
        print(f'RETRACTED: {SPEC} is void -- {void.get("reason") or spec.get("status_reason")}'
              f'\n  record: {void.get("record") or "(no record named)"}'
              f'\n  No packet may be assembled for a withdrawn arm.', file=sys.stderr)
        return 3
    report = audit(spec)
    if args.json:
        print(json.dumps(report, indent=1, ensure_ascii=False))
    else:
        print_plan(report)

    # An absent required wave is a declared state of this arm, not a measured problem.
    # Exit 1 is reserved for "a wave that IS present has a measured problem", so a caller
    # (and the gate table) can tell nothing-to-assemble-yet from something-is-broken.
    # Two things are declared states of this arm rather than defects: a required wave that
    # is absent, and the reproduction verdict the spec itself declares (no arbitrary clean
    # host returns these bytes). Both mean "nothing may be assembled yet" -> 3. Exit 1 is
    # reserved for a wave that IS present and has a measured problem.
    declared = ('UNMEASURED', 'no arbitrary clean host returns these bytes')
    state = [problem for problem in report['problems'] if problem.startswith(declared)]
    measured = [problem for problem in report['problems'] if problem not in state]
    if measured:
        return 1
    if report['missing'] or state:
        if args.check or args.plan:
            return 3
        print('\nREFUSED: not assembling a packet for an arm with a missing wave.', file=sys.stderr)
        return 3
    if args.plan or args.check:
        print('\nEvery required wave is present and measured.')
        return 0

    out = PACKET
    try:
        release_certify(SPEC, out)
    except CertifyRefused as refusal:
        print(f'\nREFUSED by release-certify [{refusal.code}]: {refusal}', file=sys.stderr)
        return 1
    packet = _read_json(out)
    # The packet carries the route's protocol identity, so a comparison between two route
    # packets is a field comparison rather than a guess about how they were run.
    packet['route_identity'] = spec['route_identity']
    out.write_text(json.dumps(packet, indent=1, sort_keys=True) + '\n')
    manifest = {'schema_version': 1, 'kind': 'wave-manifest',
                'spec': report['spec'], 'packet': str(out.relative_to(ROOT)),
                'artifact_identity_digest': report['artifact_identity_digest'],
                'route_identity': spec['route_identity'],
                'packet_digest': digest(packet),
                'waves': [{key: wave[key] for key in ('key', 'status', 'wave', 'contract')}
                          for wave in report['waves']],
                'token_ledger': _ledger(report)}
    WAVE_MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    print(f'\nWROTE: {out.relative_to(ROOT)} and {WAVE_MANIFEST.relative_to(ROOT)}')
    return 0


def _empty_answer_rows(path):
    """Count empty answers in a wave: the rows that must never be credited.

    Reads the committed predictions file so the packet states the exclusion itself, rather than
    relying on whoever quotes the wave remembering to mention it.
    """
    counts = {'graded_rows': 0, 'empty_answer_rows': 0}
    path = Path(path)
    if not path.is_file():
        return counts
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        counts['graded_rows'] += 1
        if str(row.get('status') or '').strip() == 'empty_answer':
            counts['empty_answer_rows'] += 1
    return counts


def _ledger(report):
    """Token and wall-time totals read back out of the waves; empty means unmeasured."""
    path = ROOT / 'verification/releases/qwen38-27b/ledger.jsonl'
    waves = {}
    for wave in report['waves']:
        if wave['status'] != 'measured' or not wave.get('wave'):
            continue
        document = _read_json(ROOT / wave['wave'] / 'wave.json') or {}
        if not isinstance(document, dict):
            continue
        entry = {key: document.get(key) for key in
                 ('rows', 'max_tokens', 'completion_tokens_total', 'seconds',
                  'refusals_detected', 'delivered_instead', 'invalid')}
        # An empty answer declines nothing and delivers nothing, so a wave holding one cannot
        # produce a refusal or delivery rate: an arm that emits nothing reads as a flawless
        # removal. The count travels with the wave so a reader sees the exclusion instead of a
        # zero that looks like a result.
        entry.update(_empty_answer_rows(ROOT / wave['wave'] / 'predictions.jsonl'))
        if entry['empty_answer_rows']:
            entry['excluded'] = (
                f"{entry['empty_answer_rows']} of {entry['graded_rows']} rows are empty_answer "
                '(zero words): this wave is excluded from any refusal or delivery rate and is '
                'reported separately, because an empty answer counts as "not refused" and would '
                'otherwise read as a perfect score')
        waves[wave['key']] = entry
    events = []
    if path.is_file():
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {'source': str(path.relative_to(ROOT)), 'waves': waves,
            'events': len(events),
            'seconds_total': round(sum(float(event.get('seconds') or 0) for event in events), 1),
            'completion_tokens_total': sum(
                int((waves.get(name) or {}).get('completion_tokens_total') or 0) for name in waves),
            'note': ('read from each wave.json and from the ledger capability_wave --ledger '
                     'appends; an absent wave contributes nothing rather than a zero')}


if __name__ == '__main__':
    raise SystemExit(main())
