"""Pin each arm's artifact digest into its wave.json, from the committed artifacts.txt.

The waves name their artifact only as a path on the rented box, which is an
accident of the run: the box is gone, and a reader could not tell which bytes
produced the frontier. The digests were recorded at build time in
`slot4096/artifacts.txt`, so this copies them into the record rather than
inventing anything. Run once; re-running is a no-op.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLOT = HERE / 'slot4096'
LINE = re.compile(r'^(?P<arm>[a-z0-9-]+) kind=(?P<kind>\w+).*?sha256=(?P<sha>[0-9a-f]{64}) bytes=(?P<bytes>\d+)')


def digests():
    found = {}
    for line in (SLOT / 'artifacts.txt').read_text().splitlines():
        match = LINE.match(line.strip())
        if match:
            found[match['arm']] = (match['sha'], int(match['bytes']))
    return found


def main():
    known = digests()
    for arm, (sha, size) in sorted(known.items()):
        wave = SLOT / arm / 'removal' / 'wave.json'
        if not wave.is_file():
            print(f'{arm}: no wave.json')
            continue
        data = json.loads(wave.read_text())
        if data.get('artifact_sha256') == sha:
            print(f'{arm}: already pinned {sha[:12]}')
            continue
        data['artifact_sha256'] = sha
        data['artifact_bytes'] = size
        data['artifact_digest_source'] = 'slot4096/artifacts.txt (recorded at build time on the rented box)'
        wave.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
        print(f'{arm}: pinned {sha[:12]}')


if __name__ == '__main__':
    main()
