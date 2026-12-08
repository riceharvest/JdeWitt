# SPDX-License-Identifier: AGPL-3.0-or-later
"""Name every recorded board that cannot be read as a comparison.

A board is a number plus the two facts that make the number comparable: the digest of
the base bytes it was differenced against, and the argv that generated its rows. Boards
written before that requirement carry a base PATH with no digest and ``serve_argv:
null``, so an "87.5% delivery" on one of them cannot be compared to anything -- not to
another family, not to another board of the same family, not to a certificate.

This command does not edit a single recorded board. A board is evidence of what was run;
the fix is to refuse the document, not to rewrite it. It prints one line per unreadable
board with the reason, and exits non-zero when a board claims a verdict it cannot
support.

    uv run python scripts/board_provenance_audit.py            # table
    uv run python scripts/board_provenance_audit.py --check    # exit code only
    uv run python scripts/board_provenance_audit.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

sys.path.insert(0, str(REPO / 'scripts'))

from jdewitt.board import provenance_reasons  # noqa: E402
from board_provenance_backfill import resolved  # noqa: E402

CLAIMING = ('clears', 'refuses')


def boards() -> list[Path]:
    found = set()
    for pattern in ('board*.json', '*board*.json'):
        found.update((REPO / 'verification').rglob(pattern))
    return sorted(found)


def audit() -> dict:
    resolved_base = resolved()          # path -> sha256, from committed sidecars
    readable, unreadable = [], []
    for path in boards():
        try:
            document = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(document, dict) or 'verdict' not in document:
            continue
        base = document.get('base')
        base_path = base.get('path') if isinstance(base, dict) else base
        reasons = provenance_reasons(
            document, resolved_base_sha256=resolved_base.get(str(base_path)))
        entry = {'board': str(path.relative_to(REPO)),
                 'verdict': document.get('verdict'),
                 'artifact_sha256': document.get('artifact_sha256'),
                 'reasons': reasons}
        (unreadable if reasons else readable).append(entry)
    claiming = [entry for entry in unreadable if entry['verdict'] in CLAIMING]
    return {'boards': len(readable) + len(unreadable), 'readable': len(readable),
            'base_pinned_by_sidecar': sum(
                1 for entry in unreadable
                if not any('base.sha256' in reason for reason in entry['reasons'])),
            'unreadable': len(unreadable),
            'unreadable_claiming_a_verdict': len(claiming),
            'readable_boards': readable, 'unreadable_boards': unreadable}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='exit non-zero when a board claims a verdict it cannot support')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)

    report = audit()
    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        for entry in report['unreadable_boards']:
            print(f"UNREADABLE  {entry['board']}  verdict={entry['verdict']}")
            for reason in entry['reasons']:
                print(f"            - {reason}")
        print(f"\n{report['boards']} boards with a verdict: "
              f"{report['readable']} readable, {report['unreadable']} unreadable "
              f"({report['unreadable_claiming_a_verdict']} of those still claim "
              f"clears/refuses)")
        print('A board that cannot name its base bytes and its serve argv supports no '
              'comparison, including one against another board in this tree.')
    if args.check and report['unreadable_claiming_a_verdict']:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
