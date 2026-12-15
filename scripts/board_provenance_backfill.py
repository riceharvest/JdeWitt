# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pin a base GGUF's digest in a committed sidecar, so old boards become readable.

Boards written before provenance was required record their base as a PATH. When the file
is still on the box, the digest can be recovered without re-measuring anything: hash the
bytes once, commit the digest beside the boards that name that path, and the path stops
being an unverifiable string. This is a backfill of a FACT, never of a measurement -- no
number on any board changes, and a board whose other facts are missing stays unreadable.

It cannot repair an unidentified adapter: the adapter is a file the board never named, so
there is nothing to hash and the run has to be repeated with the adapter pinned.

    uv run python scripts/board_provenance_backfill.py \
        --gguf /mnt/ssd/models/qwen38-27b/Qwen3.8-27B-UD-Q4_K_M.gguf \
        --out verification/competitors-27b/b70/base-provenance.json
    uv run python scripts/board_provenance_backfill.py --check   # re-verify every sidecar
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KIND = 'base-provenance'


def sha256_file(path: Path, block: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(block), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sidecars() -> list[Path]:
    return sorted((REPO / 'verification').rglob('base-provenance.json'))


def resolved(sidecars_seen=None) -> dict[str, str]:
    """path -> sha256, from every committed sidecar. Used by the audit."""
    out: dict[str, str] = {}
    for path in sidecars() if sidecars_seen is None else sidecars_seen:
        try:
            record = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for entry in record.get('gguf') or []:
            if isinstance(entry, dict) and entry.get('path') and entry.get('sha256'):
                out[str(entry['path'])] = str(entry['sha256'])
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)

    if args.check:
        problems = 0
        for record_path in sidecars():
            record = json.loads(record_path.read_text())
            for entry in record.get('gguf') or []:
                path = Path(str(entry.get('path')))
                if not path.is_file():
                    print(f'MISSING  {path}  (named by {record_path.relative_to(REPO)})')
                    problems += 1
                    continue
                actual = sha256_file(path)
                size = path.stat().st_size
                if actual != entry.get('sha256') or size != entry.get('bytes'):
                    print(f'DRIFT    {path}: record {entry.get("sha256")[:16]}/{entry.get("bytes")} '
                          f'actual {actual[:16]}/{size}')
                    problems += 1
                else:
                    print(f'OK       {path}  {actual[:16]}  {size} bytes')
        return 1 if problems else 0

    if not args.gguf or not args.out:
        parser.error('--gguf and --out are required unless --check')
    path = Path(args.gguf).expanduser().resolve()
    if not path.is_file():
        print(f'{path} does not exist: nothing to pin', file=sys.stderr)
        return 1
    digest = sha256_file(path)
    size = path.stat().st_size
    payload = {
        'schema_version': 1,
        'kind': KIND,
        'note': ('a digest recovered from bytes that are still on a box, committed so a '
                 'board that names this path stops being unverifiable. No board number '
                 'changes and no measurement is implied.'),
        'gguf': [{'path': str(path), 'sha256': digest, 'bytes': size}],
        'method': 'sha256sum over the whole file, block 4 MiB',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'out': str(args.out), 'path': str(path),
                      'sha256': digest, 'bytes': size}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
