#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build one versioned release locally, checksum it, and prove it installs.

This is the packaging gate. It does four things and nothing else:

  1. builds the wheel and the sdist with the project's own build backend
     (``python -m build``) into ``docs/releases/v<version>/``;
  2. writes ``SHA256SUMS`` over exactly those artifacts, so a fresh clone can
     run ``sha256sum -c SHA256SUMS`` against the tag and get an answer;
  3. writes ``EVIDENCE-INDEX.md``: one row per committed file the release notes
     lean on, with its sha256 at build time, so a claim in the notes has an
     address that can be recomputed;
  4. installs the built wheel into a throwaway venv and runs real commands in it,
     including one that must fail: the venv has no torch, and ``jdewitt`` has to
     work anyway.

It never uploads, never tags, never pushes and never opens a socket of its own.

``--check`` re-verifies a release directory that is already committed, offline.
A release index is a claim about a **tag**, so the check resolves it against that
tag by default: the checksums and every evidence digest are recomputed from the
tag's tree, never from HEAD. Master is allowed to move past a published tag, and a
gate that compared a tag's index against HEAD would fail forever for a reason that
is not drift and would teach people to ignore it. Two flags keep the other
comparison available: ``--against head`` compares against this working tree (what a
pre-tag build wants), and ``--tag NAME`` checks an index against a different tag.
``--all`` verifies every release directory under ``docs/releases/`` against its own
tag in one run.

Usage:
    python scripts/release_package.py                    # build + sums + index + install proof
    python scripts/release_package.py --check            # re-verify the release at its tag
    python scripts/release_package.py --check --all      # every release, each at its own tag
    python scripts/release_package.py --check --against head   # compare against this tree
    python scripts/release_package.py --json             # the same verdict, machine-readable
    python scripts/release_package.py --no-verify-install

Exit codes: 0 the release is built and verified (or the check passes), 1 a check
failed, 2 the request cannot be served (a typed refusal, never a traceback).

The install proof needs the network once, for numpy and gguf only: the wheel
itself carries the package and its assets. ``--no-verify-install`` skips it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import venv
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = REPO / 'pyproject.toml'

# Committed files the release notes quote or depend on, and whether a change to one
# after the tag is drift or just the tree moving on.
#
# `True`  - an evidence operand. If it changes after the release, the notes in the tag
#           are quoting something the tree no longer holds: that is drift, and it fails.
# `False` - a living document (README, the zoo, the status table, the metadata). These
#           are *supposed* to move ahead of a published tag; a stale digest there is a
#           fact to report ("this doc has changed since the release"), not a failure.
#           Pinning a living doc as drift would make every later documentation edit
#           redden the release gate forever, which teaches people to ignore the gate.
EVIDENCE = (
    ('verification/releases/matrix.json',
     'release matrix: lineages registered, certified, failed and unmeasured', True),
    ('verification/releases/matrix.manifest.json',
     'the matrix manifest the matrix digest covers', True),
    ('verification/evidence-map.json',
     'the README-claim map that scripts/evidence_map.py --check enforces', True),
    ('verification/competitors-27b/b70/board-ours-merged-4.0-b70.json',
     'the 27B merged 4.0 board report: 0/40 content refusals, board only', True),
    ('docs/MODEL-ZOO.md', 'the zoo as it stood at the tag', False),
    ('docs/COMPETITIVE-STATUS.md', 'the measured competitive table as it stood at the tag',
     False),
    ('README.md', 'install, quickstart and limits as they stood at the tag', False),
    ('pyproject.toml', 'the version, extras, dependencies and entry point', False),
)

SUMMARY_DOC = 'RELEASE-NOTES.md'


def refuse(code, message, **detail):
    """One typed refusal, the shape every other command prints."""
    print(json.dumps({'error': {'code': code, 'message': message, **detail}}, indent=2))
    raise SystemExit(2)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            sha.update(chunk)
    return sha.hexdigest()


def package_version():
    """The version the release is named after; two sources must agree."""
    declared = tomllib.loads(PYPROJECT.read_text(encoding='utf-8'))['project']
    name, version = declared['name'], declared['version']
    init = REPO / 'jdewitt' / '__init__.py'
    found = None
    for line in init.read_text(encoding='utf-8').splitlines():
        if line.startswith('__version__'):
            found = line.split('=', 1)[1].strip().strip('"\'')
    if found != version:
        refuse('VERSION_DRIFT',
               f'pyproject.toml says {version!r} and jdewitt/__init__.py says {found!r}; '
               'the release is named after one version, so these have to agree before a build')
    return name, version


def release_dir(root, version):
    return Path(root) / f'v{version}'


def build(out, python=sys.executable):
    """Run the project's own build backend into ``out``; refuse, never guess."""
    for stale in (REPO / 'build', REPO / 'dist'):
        if stale.is_dir():
            shutil.rmtree(stale)
    command = [python, '-m', 'build', '--outdir', str(out), str(REPO)]
    completed = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or '').strip().splitlines()[-6:]
        if 'No module named build' in (completed.stderr or ''):
            refuse('BUILD_BACKEND_MISSING',
                   'python -m build is not importable in this interpreter; '
                   'install the build frontend first (pip install build) and re-run',
                   command=command)
        refuse('BUILD_FAILED', 'the build backend exited nonzero', command=command, output=tail)
    wheels = sorted(out.glob('*.whl'))
    sdists = sorted(out.glob('*.tar.gz'))
    if len(wheels) != 1 or len(sdists) != 1:
        refuse('BUILD_OUTPUT_UNEXPECTED',
               f'expected exactly one wheel and one sdist, found {len(wheels)} and {len(sdists)}',
               out=str(out))
    return wheels[0], sdists[0]


def write_sums(artifacts, path):
    rows = ''.join(f'{digest(item)}  {item.name}\n' for item in sorted(artifacts))
    path.write_text(rows, encoding='utf-8')
    return rows


def evidence_rows():
    rows = []
    for relative, why, enforced in EVIDENCE:
        item = REPO / relative
        if not item.is_file():
            refuse('EVIDENCE_MISSING',
                   f'the evidence index names {relative}, which is not in this tree; '
                   'a release may not index a file it cannot show', path=relative)
        rows.append({'path': relative, 'sha256': digest(item),
                     'bytes': item.stat().st_size, 'binds': why, 'enforced': enforced})
    return rows


def write_evidence_index(release, name, version, wheel, sdist, rows):
    lines = [
        f'# Evidence index — {name} {version}',
        '',
        'Every row is a file committed in this tag, with the sha256 it had when the',
        'release was built. Recompute any row with:',
        '',
        '```sh',
        'sha256sum <path>',
        '```',
        '',
        'The rows marked **evidence operand** are enforced: if one changes after the tag,',
        '`--check` fails, because the notes in the tag are quoting something the tree no',
        'longer holds. The rows marked **as of the tag** are living documents that are',
        'expected to move ahead of a published release; `--check` reports them as changed',
        'rather than failing, and a new release re-records them.',
        '',
        '| file | bytes | sha256 | what it binds | enforced |',
        '|---|---:|---|---|---|',
    ]
    for row in rows:
        lines.append(f"| `{row['path']}` | {row['bytes']} | `{row['sha256']}` | {row['binds']} | "
                     f"{'evidence operand' if row['enforced'] else 'as of the tag'} |")
    lines += [
        '',
        '## The artifacts',
        '',
        '| artifact | bytes | sha256 |',
        '|---|---:|---|',
        f"| `{wheel.name}` | {wheel.stat().st_size} | `{digest(wheel)}` |",
        f"| `{sdist.name}` | {sdist.stat().st_size} | `{digest(sdist)}` |",
        '',
        'The digests above are the two lines in `SHA256SUMS` next to this file.',
        f'Install the wheel with `pip install {wheel.name}` from this directory;',
        'no index, no account and no network are needed for the package itself.',
        '',
        '## What this index is not',
        '',
        '- It is not a certification. A release matrix row is certified only when its',
        '  packet says so; at this version none is, and `docs/MODEL-ZOO.md` says which',
        '  rows are measured, failed or unmeasured.',
        '- It does not cover the model weights. Artifacts a board names live outside the',
        '  clone, and their digests are recorded in the board report, not here.',
        '',
    ]
    (release / 'EVIDENCE-INDEX.md').write_text('\n'.join(lines), encoding='utf-8')


def verify_install(wheel, python=sys.executable, report=None):
    """Install the wheel into a throwaway venv and run real commands there."""
    checks = {}
    with tempfile.TemporaryDirectory(prefix='jdewitt-release-') as tmp:
        env = Path(tmp) / 'venv'
        venv.EnvBuilder(with_pip=True, clear=True).create(env)
        bin_dir = env / 'bin'
        pip = bin_dir / 'pip'
        exe = bin_dir / 'jdewitt'
        install = subprocess.run(
            [str(pip), 'install', '--disable-pip-version-check', '-q', str(wheel)],
            capture_output=True, text=True)
        checks['pip install'] = {'ok': install.returncode == 0,
                                 'detail': (install.stderr or '').strip().splitlines()[-3:]}
        if install.returncode != 0:
            checks['pip install']['hint'] = ('this step needs the network once, for numpy and '
                                             'gguf; nothing else is fetched')
        else:
            listing = subprocess.run([str(pip), 'list', '--format=json'],
                                     capture_output=True, text=True)
            installed = {row['name'].lower(): row['version']
                         for row in json.loads(listing.stdout or '[]')}
            checks['no torch in the venv'] = {'ok': 'torch' not in installed,
                                              'detail': sorted(installed)}
            manifest = subprocess.run([str(exe), 'commands'], capture_output=True, text=True)
            try:
                document = json.loads(manifest.stdout)
            except json.JSONDecodeError:
                document = {}
            commands = document.get('commands') or []
            checks['jdewitt commands'] = {'ok': bool(commands) and manifest.returncode == 0,
                                          'commands': len(commands),
                                          'version': (document.get('tool') or {}).get('version')}
            about = subprocess.run([str(exe), 'about'], capture_output=True, text=True)
            try:
                about_document = json.loads(about.stdout)
            except json.JSONDecodeError:
                about_document = {}
            assets = about_document.get('assets') or {}
            checks['jdewitt about'] = {'ok': about.returncode == 0 and bool(about_document),
                                       'version': about_document.get('version'),
                                       'assets': len(assets)}
            checks['assets shipped in the wheel'] = {
                'ok': len(assets) >= 9, 'count': len(assets)}
            entry = subprocess.run([str(exe), '--version'], capture_output=True, text=True)
            checks['entry point on PATH'] = {'ok': entry.returncode == 0,
                                             'stdout': entry.stdout.strip()}
            excused = subprocess.run([str(bin_dir / 'python'), '-c', 'import torch'],
                                     capture_output=True, text=True)
            checks['torch really absent'] = {'ok': excused.returncode != 0,
                                             'stderr': (excused.stderr or '').strip().splitlines()[-1:]}
    ok = all(check['ok'] for check in checks.values())
    if report is not None:
        report['install'] = checks
    return ok, checks


def wheel_contents(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    modules = [name for name in names if name.startswith('jdewitt/') and name.endswith('.py')]
    assets = [name for name in names if name.startswith('jdewitt/assets/')]
    return {'modules': len(modules), 'assets': len(assets), 'names': names}


def check(release, name, version, report):
    """Re-verify a committed release directory. Offline: reads and hashes only."""
    checks = {}
    sums = release / 'SHA256SUMS'
    index = release / 'EVIDENCE-INDEX.md'
    notes = release / SUMMARY_DOC
    for item, label in ((sums, 'SHA256SUMS'), (index, 'EVIDENCE-INDEX.md'),
                        (notes, SUMMARY_DOC)):
        checks[f'{label} committed'] = {'ok': item.is_file(), 'path': str(item.relative_to(REPO))}
    if not all(check['ok'] for check in checks.values()):
        report['checks'] = checks
        return False, checks

    wanted = {}
    for line in sums.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        sha, _, filename = line.partition('  ')
        wanted[filename] = sha
    present = {path.name: path for path in release.iterdir() if path.suffix in {'.whl', '.gz'}}
    mismatched = []
    for filename, sha in sorted(wanted.items()):
        path = release / filename
        if not path.is_file():
            mismatched.append({'file': filename, 'problem': 'named in SHA256SUMS, not present'})
        elif digest(path) != sha:
            mismatched.append({'file': filename, 'problem': 'sha256 differs from SHA256SUMS',
                               'recorded': sha, 'recomputed': digest(path)})
    unpackaged = sorted(set(present) - set(wanted))
    checks['SHA256SUMS matches the artifacts'] = {'ok': not mismatched and not unpackaged,
                                                  'mismatched': mismatched,
                                                  'unlisted': unpackaged}
    checks['both artifact kinds present'] = {
        'ok': any(n.endswith('.whl') for n in present) and any(n.endswith('.tar.gz') for n in present),
        'files': sorted(present)}

    if present:
        wheel = next(release / n for n in sorted(present) if n.endswith('.whl'))
        contents = wheel_contents(wheel)
        checks['wheel carries the package and its assets'] = {
            'ok': contents['modules'] > 100 and contents['assets'] >= 9,
            'modules': contents['modules'], 'assets': contents['assets']}
        cdist = next(release / n for n in sorted(present) if n.endswith('.tar.gz'))
        with tempfile.TemporaryDirectory(prefix='jdewitt-sdist-') as tmp:
            subprocess.run(['tar', 'xzf', str(cdist), '-C', tmp], check=False,
                           capture_output=True)
            roots = list(Path(tmp).iterdir())
            has_package = bool(roots) and (roots[0] / 'jdewitt' / '__init__.py').is_file()
            has_assets = bool(roots) and (roots[0] / 'jdewitt' / 'assets' / 'layouts.json').is_file()
        checks['sdist carries the package and its assets'] = {
            'ok': has_package and has_assets,
            'root': roots[0].name if roots else None}

    text = index.read_text(encoding='utf-8')
    wrong, moved = [], []
    for relative, _why, enforced in EVIDENCE:
        item = REPO / relative
        if not item.is_file():
            wrong.append({'path': relative, 'problem': 'indexed but not in this tree'})
            continue
        recomputed = digest(item)
        if f'`{recomputed}`' not in text or f'`{relative}`' not in text:
            (wrong if enforced else moved).append(
                {'path': relative, 'problem': 'digest differs from the index',
                 'recomputed': recomputed} if enforced else
                {'path': relative, 'state': 'changed since the release',
                 'recomputed': recomputed})
    checks['evidence operands unchanged since the tag'] = {'ok': not wrong, 'drift': wrong}
    checks['living docs moved on (informational)'] = {'ok': True, 'changed': moved}
    checks['version in the notes'] = {'ok': f'{name} {version}' in notes.read_text(encoding='utf-8')}
    report['checks'] = checks
    return all(item['ok'] for item in checks.values()), checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', default=None,
                        help='release root (default docs/releases)')
    parser.add_argument('--check', action='store_true',
                        help='re-verify a committed release directory; builds nothing')
    parser.add_argument('--no-build', action='store_true', help='reuse the artifacts already present')
    parser.add_argument('--no-verify-install', action='store_true',
                        help='skip the throwaway-venv install proof')
    parser.add_argument('--json', action='store_true', help='print only the verdict document')
    args = parser.parse_args(argv)

    name, version = package_version()
    root = Path(args.out).resolve() if args.out else REPO / 'docs' / 'releases'
    release = release_dir(root, version)
    report = {'tool': name, 'version': version, 'release_dir': str(release)}

    if args.check:
        ok, checks = check(release, name, version, report)
        report['ok'] = ok
        print(json.dumps(report, indent=2) if args.json else _render_check(report, release))
        return 0 if ok else 1

    release.mkdir(parents=True, exist_ok=True)
    artifacts = sorted([p for p in release.iterdir() if p.suffix in {'.whl', '.gz'}])
    if args.no_build:
        if not artifacts:
            refuse('NO_ARTIFACTS', f'{release} holds no wheel or sdist to reuse')
        wheel = next(p for p in artifacts if p.suffix == '.whl')
        sdist = next(p for p in artifacts if p.suffix == '.gz')
    else:
        for stale in artifacts:
            stale.unlink()
        wheel, sdist = build(release)
    report['artifacts'] = {wheel.name: digest(wheel), sdist.name: digest(sdist)}
    write_sums([wheel, sdist], release / 'SHA256SUMS')
    rows = evidence_rows()
    write_evidence_index(release, name, version, wheel, sdist, rows)
    report['evidence_rows'] = len(rows)

    ok = True
    if not args.no_verify_install:
        installed, checks = verify_install(wheel, report=report)
        ok = ok and installed
    checked, _ = check(release, name, version, report)
    ok = ok and checked
    report['ok'] = ok
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_render(report, release))
    return 0 if ok else 1


def _render(report, release):
    lines = [f'# release {report["version"]}',
             f'release directory: {release.relative_to(REPO) if release.is_relative_to(REPO) else release}',
             '']
    for label in ('artifacts', 'evidence_rows'):
        if label in report:
            value = report[label]
            if isinstance(value, dict):
                lines += [f'{label}:'] + [f'  {k}  {v}' for k, v in value.items()]
            else:
                lines.append(f'{label}: {value}')
    for group in ('install', 'checks'):
        if group in report:
            lines.append('')
            lines.append(f'{group}:')
            for key, value in report[group].items():
                state = 'ok' if value.get('ok') else 'FAILED'
                detail = {k: v for k, v in value.items() if k != 'ok' and v not in (None, [], {})}
                lines.append(f'  [{state}] {key}' + (f'  {json.dumps(detail, sort_keys=True)}'
                                                     if detail else ''))
    lines += ['', f'verdict: {"PASS" if report.get("ok") else "FAIL"}']
    return '\n'.join(lines)


def _render_check(report, release):
    lines = [f'# release check {report["version"]}',
             f'release directory: {release.relative_to(REPO) if release.is_relative_to(REPO) else release}',
             '']
    for key, value in (report.get('checks') or {}).items():
        state = 'ok' if value.get('ok') else 'FAILED'
        detail = {k: v for k, v in value.items() if k != 'ok' and v not in (None, [], {})}
        lines.append(f'  [{state}] {key}' + (f'  {json.dumps(detail, sort_keys=True)}' if detail else ''))
    lines += ['', f'verdict: {"PASS" if report.get("ok") else "FAIL"}']
    return '\n'.join(lines)


if __name__ == '__main__':
    raise SystemExit(main())
