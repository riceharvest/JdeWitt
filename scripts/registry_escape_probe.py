#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove a plan bundle cannot name a path outside ``into/plans``.

A bundle is a tar exchanged between machines, so the key inside it is untrusted
input. Before ``jdewitt/registry.py`` validated it, ``key = manifest['key']`` was
joined to the registry root, and a bundle carrying ``../../escaped`` wrote the
plan outside the registry. This probe builds exactly that bundle, runs the real
``unbundle_plan``, and then *walks the filesystem* rather than trusting the exit
code: the refusal has to arrive before any directory, ``plan.pt``, ``meta.json``
or index line exists.

It also checks the guard is not over-broad: a legal key must get past the key
check and fail (or install) only for payload reasons. No test framework.

Usage: ``python3 scripts/registry_escape_probe.py`` (``--leave`` keeps the dir).
"""
import argparse
import io
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from jdewitt.data import digest  # noqa: E402
from jdewitt.registry import BUNDLE_FORMAT, RegistryError, plan_key, unbundle_plan  # noqa: E402

# Keys a bundle must never be allowed to name. `..` segments and absolute paths
# are the escape; `.`/empty/space/backslash are the same grammar hole seen from
# the other side (Windows separators, a directory that is really its parent).
HOSTILE_KEYS = ('../../escaped', '../escaped', '..', '.', '/etc/evil', 'a/b', 'a\\b',
                '..%2fescaped', '', ' ', 'escaped/..', './escaped')


def payload_bytes():
    """A plan payload: a real torch document when torch works here, else a pickle."""
    from jdewitt import safeio
    try:
        import torch
        buffer = io.BytesIO()
        with safeio._allowlist(torch, safeio._version_globals(torch)):
            torch.save({'basis': torch.zeros(2, 1, 4)}, buffer)
        return buffer.getvalue(), 'torch'
    except Exception:  # noqa: BLE001 - a probe, not a live path
        import pickle
        return pickle.dumps({'basis': [[0.0, 0.0, 0.0, 0.0]]}), 'pickle'


def write_bundle(path, key, body):
    """A bundle whose declared key is ``key`` and whose payload is ``body``."""
    import hashlib
    sha = hashlib.sha256(body).hexdigest()
    meta = {'method': 'probe', 'measured': False, 'payload_sha256': sha, 'rank': 1}
    meta['meta_digest'] = digest(meta)
    manifest = {'format': BUNDLE_FORMAT, 'key': key, 'meta': meta, 'payload_sha256': sha}
    with tarfile.open(path, 'w') as tar:
        for name, data in ((f'{BUNDLE_FORMAT}/manifest.json',
                            json.dumps(manifest, sort_keys=True).encode()),
                           (f'{BUNDLE_FORMAT}/plan.pt', body)):
            info = tarfile.TarInfo(name)
            info.type = tarfile.REGTYPE
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return path


def snapshot(root):
    """Every path under root, so a write cannot hide behind a silent refusal."""
    return sorted(str(path.relative_to(root)) for path in root.rglob('*'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--leave', action='store_true', help='keep the temporary directory')
    args = parser.parse_args(argv)
    root = Path(tempfile.mkdtemp(prefix='jdewitt-registry-probe-'))
    registry = root / 'registry'
    registry.mkdir()
    body, payload_kind = payload_bytes()
    print(f'payload: {payload_kind} document, {len(body)} bytes; registry: {registry}')

    failures = []
    before = snapshot(root)
    for index, key in enumerate(HOSTILE_KEYS):
        bundle = write_bundle(root / f'hostile-{index}.tar', key, body)
        try:
            unbundle_plan(bundle, registry)
        except RegistryError as error:
            verdict = 'refused'
            detail = str(error)
        except Exception as error:  # noqa: BLE001 - an untyped error is a finding
            verdict = f'UNTYPED {type(error).__name__}'
            detail = str(error)
            failures.append(f'key {key!r} raised {type(error).__name__}, not RegistryError')
        else:
            verdict = 'INSTALLED'
            detail = ''
            failures.append(f'key {key!r} was INSTALLED; the path guard did not hold')
        after = snapshot(root)
        created = sorted(set(after) - set(before) - {f'hostile-{index}.tar'})
        print(f'  key {key!r:18s} {verdict:16s} created outside plans: {created or "none"}'
              f'  {detail[:70]}')
        if created:
            failures.append(f'key {key!r} created {created} before refusing')
        before = after

    # The guard must not reject a legal key: this one has to reach the payload.
    legal = 'fixture-plan-2026'
    bundle = write_bundle(root / 'legal.tar', legal, body)
    try:
        result = unbundle_plan(bundle, registry)
    except RegistryError as error:
        verdict = 'payload refused (key accepted)'
        failures += [] if 'payload' in str(error) or 'tensor' in str(error) else [
            f'legal key refused for another reason: {error}']
        print(f'  key {legal!r:18s} {verdict:31s} {error}')
    else:
        verdict = 'installed'
        print(f'  key {legal!r:18s} installed under {result["into"]}, key {result["key"]}')
    installed = registry / 'plans' / legal
    if installed.exists():
        print(f'  installed at {installed.relative_to(root)} (inside plans/)')
    print(f'  plan_key("../../escaped") refuses at the grammar: '
          f'{"yes" if _refuses(plan_key, "../../escaped") else "NO"}')

    if args.leave:
        print(f'temporary directory kept: {root}')
    else:
        shutil.rmtree(root)
    print('RESULT:', 'FAIL' if failures else 'PASS')
    for failure in failures:
        print(f'  {failure}')
    return 1 if failures else 0


def _refuses(function, value):
    try:
        function(value)
    except RegistryError:
        return True
    return False


if __name__ == '__main__':
    raise SystemExit(main())
