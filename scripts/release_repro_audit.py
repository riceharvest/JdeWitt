#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit a release spec/packet as a reproduction contract.

A clean checkout plus the listed external artifacts has to reproduce the
declared artifact hash; anything the audit cannot reproduce is reported as
`incomplete` and exits non-zero, and a listed artifact that is absent or hashes
differently is blocking. There is no third passing state.

Usage:
    python scripts/release_repro_audit.py verification/releases/spark-1.7b/spec.json
    python scripts/release_repro_audit.py verification/releases/minicpm-v47/spec.json \\
        --artifact /path/to/arm.gguf --base /path/to/base.gguf
    python scripts/release_repro_audit.py --all
    python scripts/release_repro_audit.py --all --json
    python scripts/release_repro_audit.py verification/releases/qwen38-27b/spec.json --force-rehash

Re-hashing a 16.8 GB artifact on every run is the largest wall-clock cost in the
tree, so a computed digest is cached under the gitignored `runs/digest-cache.json`
(keyed by resolved path, with the file's size, mtime and ctime in nanoseconds) and
reused only while all three still match. The cache cannot weaken the audit: the cached value is
still compared with the digest the contract declares, so an entry holding other
bytes fails, and a same-size edit changes the mtime and is re-hashed. --force-rehash
ignores the cache and refreshes it, for a file rewritten in place with its mtime
restored. Each artifact line says which happened.

Exit codes: 0 pass or void-only, 1 fail closed, 2 the audit could not run, 3
incomplete (some declared hash was not reproduced here, so the contract is not
verified).

`void` is a retracted contract: an arm that must not be certified, whose file has
stopped making claims and which ships a committed record saying why. It is not a
pass and never prints one -- the audit verifies the retraction instead of the claims
it withdrew, so a void label sitting on a published digest, a realized cosine, a
serve argv or an input declaration is a blocking error, not a way to go green. A run
in which nothing passes is `incomplete`, because verifying seven retractions is not
verifying a release set.

The rules live in jdewitt/release.py (`audit_reproduction`), so a library caller
and this command cannot drift apart.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jdewitt.release import AUDIT_SEVERITY, audit_reproduction  # noqa: E402

CONTRACT_GLOBS = ('*/spec.json', '*/packet.json')


def contracts() -> list[Path]:
    releases = ROOT / 'verification' / 'releases'
    found = [path for pattern in CONTRACT_GLOBS for path in releases.glob(pattern)]
    return sorted({path.resolve() for path in found})


def print_report(report: dict) -> None:
    identity = report['identity']
    print(f"release repro audit: {report['verdict'].upper()}")
    print(f"spec: {report['spec']} ({report['spec_kind']})")
    print(f"lineage: {identity.get('lineage')}   arm: {identity.get('arm_label')}")
    print(f"artifact_sha256: {identity.get('artifact_sha256')}")
    print(f"base_sha256: {identity.get('base_sha256')}")
    if report.get('void'):
        void = report['void']
        print('retraction:')
        print(f"  reason: {void.get('reason')}")
        print(f"  record: {void.get('record')}")
        print(f"  retracted: {', '.join(void.get('retracted_fields') or []) or 'nothing named'}")
    print('input set:')
    for check in report['inputs']:
        print(f"  [{check['status']}] {check['label']}: {check['path']} ({check['detail']})")
    print('artifact reproduction:')
    for check in report['artifacts']:
        source = check.get('digest_source')
        print(f"  [{check['status']}] {check['name']}: {check['detail']}"
              f"{f' ({source})' if source else ''}")
        if check.get('resolved_path'):
            print(f"    resolved: {check['resolved_path']}")
        if check.get('actual_sha256'):
            print(f"    actual_sha256: {check['actual_sha256']}")
        if check.get('actual_bytes') is not None:
            print(f"    actual_bytes: {check['actual_bytes']}"
                  f" (declared {check['declared_bytes']})")
    for block, heading in (('incomplete_reasons', 'NOT REPRODUCED (incomplete)'),
                           ('permitted_differences', 'permitted differences'),
                           ('blocking_errors', 'blocking errors')):
        if report[block]:
            print(f'{heading}:')
            for line in report[block]:
                print(f'  - {line}')
    cache = report.get('digest_cache') or {}
    if cache.get('reused') or cache.get('rehashed'):
        print(f"digest cache: reused {cache.get('reused') or 'none'}, "
              f"rehashed {cache.get('rehashed') or 'none'} ({cache.get('path')})")
    print(f"verdict: {report['verdict'].upper()} (exit {report['exit_code']})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('spec', nargs='?', help='release spec.json or packet.json to audit')
    ap.add_argument('--artifact', help='path to the external edited artifact to hash')
    ap.add_argument('--base', help='path to the external base artifact to hash')
    ap.add_argument('--all', action='store_true',
                    help='audit every spec/packet under verification/releases/')
    ap.add_argument('--json', action='store_true', help='emit JSON')
    ap.add_argument('--force-rehash', action='store_true',
                    help='ignore the digest cache and re-hash every artifact (refreshes it)')
    args = ap.parse_args(argv)

    targets = contracts() if args.all else ([Path(args.spec)] if args.spec else [])
    if not targets:
        print('FAIL: name a spec/packet, or pass --all', file=sys.stderr)
        return 2

    reports, worst, worst_verdict = [], 0, 'pass'
    for target in targets:
        if not target.is_file():
            print(f'FAIL: no such contract: {target}', file=sys.stderr)
            return 2
        try:
            report = audit_reproduction(target, artifact_path=args.artifact,
                                        base_path=args.base, root=ROOT,
                                        force_rehash=args.force_rehash)
        except (json.JSONDecodeError, ValueError, OSError) as error:
            print(f'FAIL: {target}: {type(error).__name__}: {error}', file=sys.stderr)
            return 2
        reports.append(report)
        # Aggregate by severity, not by exit code: max() over the codes ranks
        # incomplete(3) above fail(1), so a failing record could ride inside an
        # incomplete one. The code reported is the worst record's own code.
        if AUDIT_SEVERITY[report['verdict']] > AUDIT_SEVERITY[worst_verdict]:
            worst_verdict, worst = report['verdict'], report['exit_code']

    if args.json:
        payload = reports[0] if len(reports) == 1 else reports
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return worst

    if len(reports) == 1:
        print_report(reports[0])
        return worst

    for report in reports:
        # The hash and the input set are two different claims: say which one holds,
        # so a reproduced artifact never reads as a failed reproduction. A retracted
        # contract has no hash claim left, so it says that instead.
        if report['verdict'] == 'void':
            hash_state = 'retracted, no claim'
        else:
            hash_state = 'hash reproduced' if report['artifact_reproduced'] else 'hash not reproduced'
        print(f"{report['spec']:46s} {report['verdict']:11s} {hash_state:20s} "
              f"blocking:{len(report['blocking_errors'])} "
              f"permitted:{len(report['permitted_differences'])}")
    counts = {verdict: sum(1 for report in reports if report['verdict'] == verdict)
              for verdict in ('pass', 'incomplete', 'void', 'fail')}
    if counts['pass'] == 0:
        # Every contract is short of evidence or retracted. That is a covered set, not a
        # verified one: seven retractions and three absent artifacts prove nothing about
        # any release, so it exits incomplete rather than green.
        worst = worst or 3
    print(f"\n{len(reports)} contracts: {counts['pass']} pass, {counts['incomplete']} "
          f"incomplete, {counts['void']} void, {counts['fail']} fail.  (exit {worst})")
    return worst


if __name__ == '__main__':
    raise SystemExit(main())
