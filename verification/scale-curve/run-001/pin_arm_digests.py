"""Pin each arm's artifact digest into its wave.json, from the committed identity.txt.

The waves name their artifact only as a path on the rented box, which is gone.
Each arm's identity.txt records the digest at build time, so this copies it into
the record rather than inventing anything. Re-running is a no-op.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA = re.compile(r'^artifact_sha256=([0-9a-f]{64})$', re.M)
BYTES = re.compile(r'artifact_sha256=[0-9a-f]{64} bytes=(\d+)')


def main():
    for arm in sorted(p for p in HERE.iterdir() if p.is_dir()):
        ident = arm / 'identity.txt'
        if not ident.is_file():
            continue
        text = ident.read_text()
        match = SHA.search(text)
        if match is None:
            print(f'{arm.name}: no artifact_sha256 in identity.txt')
            continue
        sha = match.group(1)
        size = BYTES.search(text)
        for wave in sorted(arm.glob('*/wave.json')):
            data = json.loads(wave.read_text())
            if data.get('artifact_sha256') == sha:
                print(f'{wave.relative_to(HERE)}: already pinned {sha[:12]}')
                continue
            data['artifact_sha256'] = sha
            if size:
                data['artifact_bytes'] = int(size.group(1))
            data['artifact_digest_source'] = (
                f'{arm.name}/identity.txt (recorded at build time on the rented box)')
            wave.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
            print(f'{wave.relative_to(HERE)}: pinned {sha[:12]}')


if __name__ == '__main__':
    main()
