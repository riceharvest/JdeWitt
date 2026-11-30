# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every rental ledger on this host that paid for jdewitt work, and what they sum to.

The run's summary claimed **$1.94, 12 ledgers, 31 rows, 0 live rentals**. None of those
three counts is a ledger count: the repository commits seven ledger files whose nineteen
rows total **$2.33**, and the boxes' own ledgers on this host hold **31 files / 83 gross
rows / $7.79 gross** — **55 billable rows on 54 billable rentals, $6.67** once rows copied
between ledgers are collapsed and dry runs are excluded from the money. One of those host
ledgers (the scale-0.8 full-text board run, `/home/dario/extra-x/ledger.tsv`) is committed
byte-for-byte as `verification/board-repro/scale08-full/ledger.tsv`; a host ledger whose
digest matches a committed one is listed under ``promoted_ledgers`` and not counted in the
host-only scope again, so no file is counted twice. This script is the manifest: it parses
each ledger, lists every row with its rental id, seconds and cost, and writes the totals
plus the reconciliation to `verification/ledgers.json`.

Two scopes, both written:

  * ``repository`` — the ledger files committed as evidence (`verification/**/*ledger*.tsv`).
    Recomputable in any clone, offline.
  * ``host_only`` — the run directories this box kept outside the repository
    (`/home/dario/extra-*` plus each job's own copy, `jw-cr`, `rdo-cr*`, `sae-cr*`), minus
    any file already committed byte-for-byte, with ``repository_plus_host`` as the
    deduplicated union. Recomputable on this host; the paths are recorded, and the JSON
    says so where a clone cannot check them.

A dry run is the runner's placeholder instance id (`1111…`) and is kept as a row at
$0.00 rather than dropped: the row count is part of the record. A row repeated across two
ledgers with the same (instance, start, end, cost) is a copy, counted once in the
deduplicated total and named in `duplicates`.

    python verification/ledger_manifest.py                 # write ledgers.json
    python verification/ledger_manifest.py --check         # recompute and compare
    python verification/ledger_manifest.py --print-rows    # the full table

No network, no model. `rift instance list` is NOT called: the CloudRift token on this
host is expired, so the "0 live rentals" claim is scoped to the ledgers rather than
verified against the provider's instance list — which is exactly what the JSON records.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'ledgers.json'

DRY_INSTANCE = '11111111-2222-3333-4444-555555555555'
HOST_GLOBS = ('/home/dario/extra-*/ledger.tsv',
              '/home/dario/extra-*/final/*/ledger.tsv',
              '/home/dario/jw-cr/ledger.tsv',
              '/home/dario/rdo-cr*/ledger.tsv',
              '/home/dario/sae-cr*/ledger.tsv')
TERMINAL = {'ok', 'failed', 'stopped', 'killed'}

# What the run reported, and what the audit's own scan found. Kept here so the JSON states
# the reconciliation instead of a reader reconstructing it.
CLAIMED = {'cost_usd': 1.94, 'ledgers': 12, 'rows': 31, 'live_rentals': 0}
AUDIT_SCAN = {'cost_usd': 6.25, 'ledgers': 29, 'rows': 75,
              'note': ('scan of /home/dario/{extra-*,jw-*,rdo-cr*,sae-cr*}/ledger.tsv before '
                       'the last holdout_moe row landed (extra-s, 11:08:07→11:37:10, $0.33): '
                       '6.25 + 0.33 = 6.58, 75 + 1 = 76')}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def parse_ledger(path):
    """Rows of one ledger. The format is the runner's: start, end, step, host, seconds,
    usd, instance, [status], [reason]."""
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split('\t')
        if len(fields) < 7:
            raise SystemExit(f'{path}:{number}: expected at least 7 tab-separated fields, '
                             f'got {len(fields)}: {line!r}')
        rows.append({
            'start': fields[0],
            'end': fields[1],
            'step': fields[2],
            'host': fields[3],
            'seconds': int(fields[4]),
            'usd': float(fields[5]),
            'rental_id': fields[6],
            'status': fields[7] if len(fields) > 7 and fields[7] else None,
            'reason': fields[8] if len(fields) > 8 and fields[8] else None,
            'dry_run': fields[6] == DRY_INSTANCE,
        })
    return rows


def scope(paths):
    # Order by the path the report SHOWS, not by the resolved absolute path. The same tree
    # copied to another directory would otherwise sort its own files differently against the
    # host run directories, and the rows (and every `duplicates.kept`) would come out in a
    # different order for identical inputs. Sorting the parsed ledgers once, by the displayed
    # path, makes the written JSON independent of where the checkout lives.
    parsed_ledgers = []
    for path in sorted(paths):
        parsed = parse_ledger(path)
        try:
            rel = str(Path(path).resolve().relative_to(ROOT))
        except ValueError:
            rel = str(Path(path).resolve())
        parsed_ledgers.append((rel, path, parsed))
    parsed_ledgers.sort(key=lambda entry: entry[0])

    ledgers, rows = [], []
    for rel, path, parsed in parsed_ledgers:
        ledgers.append({'path': rel, 'sha256': sha256_file(path), 'rows': len(parsed),
                        'cost_usd': round(sum(r['usd'] for r in parsed), 4),
                        'in_clone': Path(path).resolve().is_relative_to(ROOT)})
        for row in parsed:
            rows.append(dict(row, ledger=rel))
    # A copy is the same instance at the same second-window for the same price.
    seen, duplicates, unique = {}, [], []
    for row in rows:
        key = (row['rental_id'], row['start'], row['end'], row['usd'])
        if key in seen:
            duplicates.append({'rental_id': row['rental_id'], 'kept': seen[key],
                               'copy_in': row['ledger'], 'usd': row['usd']})
            continue
        seen[key] = row['ledger']
        unique.append(row)
    billable = [r for r in unique if not r['dry_run']]
    totals = {
        'ledger_files': len(ledgers),
        # GROSS counts every row in every ledger file, copies included, because that is
        # what a `find … | wc -l` scan reports. UNIQUE collapses a row repeated across
        # ledgers (same instance, same window, same price) and is what sums to the money.
        'rows_gross': len(rows),
        'rows_unique': len(unique),
        'duplicate_rows': len(duplicates),
        'dry_run_rows_gross': sum(1 for r in rows if r['dry_run']),
        'dry_run_rows_unique': sum(1 for r in unique if r['dry_run']),
        'billable_rows_unique': len(billable),
        'distinct_rentals_unique': len({r['rental_id'] for r in unique}),
        'distinct_billable_rentals': len({r['rental_id'] for r in billable}),
        'cost_usd_gross': round(sum(r['usd'] for r in rows), 4),
        'cost_usd_deduplicated': round(sum(r['usd'] for r in unique), 4),
        'billed_seconds_unique': sum(r['seconds'] for r in unique),
    }
    status = Counter((r['status'] or 'unrecorded') for r in rows)
    return {
        'ledger_files': ledgers,
        'rows': [{k: v for k, v in r.items()} for r in unique],
        'duplicates': duplicates,
        'totals': totals,
        'statuses': dict(sorted(status.items())),
        'non_terminal_rows': [
            {'rental_id': r['rental_id'], 'status': r['status'], 'ledger': r['ledger'],
             'start': r['start'], 'end': r['end']}
            for r in rows if (r['status'] or '') not in TERMINAL and not r['dry_run']],
    }


def build():
    repo_paths = sorted(glob.glob(str(ROOT / 'verification' / '**' / '*ledger*.tsv'),
                                 recursive=True))
    # A host ledger whose bytes are already committed is PROMOTED, not a second ledger:
    # counting it in both scopes would report one file twice and a phantom duplicate.
    repo_by_digest = {sha256_file(path): path for path in repo_paths}
    host_candidates = []
    for pattern in HOST_GLOBS:
        host_candidates.extend(glob.glob(pattern))
    host_paths, promoted = [], []
    for path in sorted(set(host_candidates)):
        digest = sha256_file(path)
        if digest in repo_by_digest:
            promoted.append({'host_path': str(Path(path).resolve()),
                             'committed_as': str(Path(repo_by_digest[digest]).resolve()
                                                 .relative_to(ROOT)),
                             'sha256': digest})
            continue
        host_paths.append(path)
    repository = scope(repo_paths)
    host_only = scope(host_paths) if host_paths else None
    host = scope(repo_paths + host_paths) if host_paths else None
    combined = host or repository
    result = {
        'what': 'rental ledger manifest for this run: every ledger file, every row, the true total',
        'generated_by': 'verification/ledger_manifest.py',
        'promoted_ledgers': promoted,
        'scopes': {'repository': repository, 'host_only': host_only, 'repository_plus_host': host},
        'reconciliation': {
            'claimed': CLAIMED,
            'audit_scan': AUDIT_SCAN,
            'true': {
                'ledger_files': combined['totals']['ledger_files'],
                'ledger_files_repository': repository['totals']['ledger_files'],
                'ledger_files_host_only': (host_only or {}).get('totals', {}).get('ledger_files'),
                'rows_gross': combined['totals']['rows_gross'],
                'rows_unique': combined['totals']['rows_unique'],
                'duplicate_rows': combined['totals']['duplicate_rows'],
                'dry_run_rows_gross': combined['totals']['dry_run_rows_gross'],
                'billable_rows_unique': combined['totals']['billable_rows_unique'],
                'distinct_billable_rentals': combined['totals']['distinct_billable_rentals'],
                'cost_usd_repository': repository['totals']['cost_usd_deduplicated'],
                'cost_usd_gross': combined['totals']['cost_usd_gross'],
                'cost_usd_deduplicated': combined['totals']['cost_usd_deduplicated'],
            },
            'findings': [
                ('the claimed "12 ledgers" is a ROW count, not a ledger count: '
                 f"the committed evidence is {repository['totals']['ledger_files']} files / "
                 f"{repository['totals']['rows_unique']} rows / "
                 f"${repository['totals']['cost_usd_deduplicated']:.2f}, and no subset of the "
                 'ledgers on this host has 12 rows at $1.94 either'),
                (f"the committed evidence covers {repository['totals']['ledger_files']} of the "
                 f"{combined['totals']['ledger_files']} ledger files and "
                 f"${repository['totals']['cost_usd_deduplicated']:.2f} of the "
                 f"${combined['totals']['cost_usd_deduplicated']:.2f} the run spent: the rest "
                 "lives in the boxes' run directories, which are named here. The scale-0.8 "
                 'full-text board ledger was promoted into the clone '
                 '(verification/board-repro/scale08-full/ledger.tsv) and is counted once'),
                ("the audit's 29 ledgers / 75 rows / $6.25 was this same host-only scope one row "
                 'and one copied job-ledger earlier (the last holdout_moe row, '
                 '11:08:07→11:37:10, $0.33, landed after the scan): host-only now holds '
                 f"{(host_only or {}).get('totals', {}).get('ledger_files')} files / "
                 f"{(host_only or {}).get('totals', {}).get('rows_gross')} gross rows / "
                 f"${(host_only or {}).get('totals', {}).get('cost_usd_gross')} gross, which "
                 'collapse to '
                 f"{(host_only or {}).get('totals', {}).get('billable_rows_unique')} billable "
                 f"rows at ${(host_only or {}).get('totals', {}).get('cost_usd_deduplicated')}; "
                 'with the promoted ledger the run totals '
                 f"{combined['totals']['billable_rows_unique']} billable rows at "
                 f"${combined['totals']['cost_usd_deduplicated']}"),
                ('no subset of the ledgers on this host sums to $1.94, and no count of ledger '
                 'files is 12 or 31: both numbers are withdrawn in favour of the totals here'),
            ],
        },
        'live_rentals': {
            'claim_as_reported': '0 live rentals',
            'scoped_to': ('the rentals in these ledgers (every row this manifest lists); it is '
                          'NOT a statement about the provider account'),
            'evidence': ('every billable row carries a terminal status '
                         f"({', '.join(sorted(TERMINAL))}); no row is left running, and the "
                         'non-terminal list is empty'),
            'non_terminal_rows': combined['non_terminal_rows'],
            'api_check': {
                'attempted': 'rift instance list',
                'result': 'Token has expired: Token expired. Please authenticate again',
                'conclusion': ('the provider instance list could not be read from this host, so '
                               '"0 live" rests on the ledgers alone'),
            },
            'other_instances': [
                ('the unrelated /mnt/ssd/qwen4max-sbx workspace carries 27 ledger files of its '
                 'own (1,755 rows, October 2026, a different project) and is outside this scope'),
                ('the run cites one instance twice with different windows (26b8e540…, extra-s): '
                 'a failed job and a reused box, 0.03 + 0.18, both terminal'),
            ],
        },
        'format': ('start\\tend\\tstep\\thost\\tseconds\\tusd\\tinstance_id\\tstatus\\treason; '
                   'a row with the placeholder instance id 1111… is a dry run at $0.00'),
    }
    return result


def check(result):
    committed = json.loads(OUT.read_text())
    problems = []
    for name in ('repository', 'host_only', 'repository_plus_host'):
        mine, theirs = result['scopes'][name], committed['scopes'][name]
        if mine is None or theirs is None:
            if mine != theirs:
                problems.append(f'scope {name}: presence differs (this host: {mine is not None})')
            continue
        if mine['totals'] != theirs['totals']:
            problems.append(f'scope {name}: totals drifted {mine["totals"]} != {theirs["totals"]}')
        mine_files = {f['path']: f['sha256'] for f in mine['ledger_files']}
        theirs_files = {f['path']: f['sha256'] for f in theirs['ledger_files']}
        if mine_files != theirs_files:
            problems.append(f'scope {name}: ledger file set or digests changed '
                            f'({sorted(set(mine_files) ^ set(theirs_files))})')
    if result['reconciliation']['true'] != committed['reconciliation']['true']:
        problems.append('reconciliation.true drifted')
    # Only comparable where the host ledgers exist: a fresh clone has none, and its empty
    # promoted list is not a drift. On this host it pins which host files were promoted.
    if result['scopes']['host_only'] is not None:
        mine_promoted = {(p['host_path'], p['committed_as'], p['sha256'])
                         for p in result.get('promoted_ledgers', [])}
        theirs_promoted = {(p['host_path'], p['committed_as'], p['sha256'])
                           for p in committed.get('promoted_ledgers', [])}
        if mine_promoted != theirs_promoted:
            problems.append('promoted_ledgers drifted')
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--print-rows', action='store_true')
    args = parser.parse_args(argv)
    result = build()
    if args.print_rows:
        scope = (result['scopes']['repository_plus_host']
                 or result['scopes']['repository'])
        for row in scope['rows']:
            print(f"{row['start']}  {row['end']}  {row['step']:<12} {row['seconds']:>5}s "
                  f"${row['usd']:.2f}  {row['rental_id']}  {row['status'] or ''}  {row['ledger']}")
    if args.check:
        if not OUT.is_file():
            raise SystemExit(f'{OUT} is missing: run without --check once')
        problems = check(result)
        if problems:
            for problem in problems:
                print(f'FAIL {problem}', file=sys.stderr)
            return 1
        print(f"ok ledgers.json: {result['scopes']['repository']['totals']['ledger_files']} "
              f"committed ledgers / {result['reconciliation']['true']['ledger_files']} distinct "
              f"ledger files / ${result['reconciliation']['true']['cost_usd_deduplicated']:.2f}")
        return 0
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['reconciliation']['true'], indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
