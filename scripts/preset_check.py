#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Falsifiable check for the behaviour presets: validate, then prove the gate fails.

Prints one JSON object and exits 0 only when BOTH hold:

  * every committed preset validates (``presets.check()`` with ``ok: true``);
  * the validator REFUSES a deliberately malformed preset with the expected typed
    code — a gate that cannot fail is not a gate, so the malformed document is
    written to a scratch directory, loaded through the same code path, and the
    refusal code is compared against the expected one.

No model, no GPU, no network. Run from anywhere: ``python scripts/preset_check.py``.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt import behavior_presets as presets  # noqa: E402
from jdewitt.errors import error_code  # noqa: E402

#: Malformed documents and the code each must be refused with. Every one is the
#: valid shipped preset with exactly ONE thing broken, so a pass proves the
#: specific rule fires rather than that the file happened to be unreadable.
MUTATIONS = {
    'missing-effect': ('PRESET_SCHEMA', lambda text: _drop_effect(text)),
    'unknown-scorer': ('PRESET_UNKNOWN_SCORER',
                       lambda text: text.replace('  - name: sycophancy', '  - name: charisma')),
    'bad-direction': ('PRESET_SCHEMA',
                      lambda text: text.replace('direction: decrease', 'direction: sideways')),
    'typoed-key': ('PRESET_SCHEMA', lambda text: text.replace('scorers:', 'scorer:')),
    'empty-scope': ('PRESET_SCHEMA', lambda text: _empty_scope(text)),
}


def _drop_effect(text):
    lines, out, inside = text.splitlines(), [], False
    for line in lines:
        if line.startswith('effect:'):
            inside = True
            continue
        if inside and line[:1] not in (' ', '\t') and line.strip():
            inside = False
        if not inside:
            out.append(line)
    return '\n'.join(out) + '\n'


def _empty_scope(text):
    lines, out, inside = text.splitlines(), [], False
    for line in lines:
        if line.strip() == 'measured_on:':
            inside = True
            out.append(line)
            continue
        if inside and line.strip().startswith('- '):
            continue
        inside = False
        out.append(line)
    return '\n'.join(out) + '\n'


def falsify():
    """Load each malformed document through the real loader; report the code seen."""
    results = []
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        source = (ROOT / 'presets' / 'sycophancy.yaml').read_text()
        # the fixtures stay the committed ones; only the document is broken
        (scratch / 'fixtures').symlink_to(ROOT / 'presets' / 'fixtures', target_is_directory=True)
        original_root = presets.preset_root
        for name, (expected, mutate) in MUTATIONS.items():
            target = scratch / f'{name}.yaml'
            target.write_text(mutate(source.replace('\nname: sycophancy\n', f'\nname: {name}\n')))
            presets.preset_root = lambda: scratch
            try:
                presets.load_document(name)
            except Exception as error:  # noqa: BLE001 - the code is the assertion
                seen = error_code(error)
            else:
                seen = 'LOADED'
            finally:
                presets.preset_root = original_root
            results.append({'mutation': name, 'expected': expected, 'seen': seen,
                            'refused': seen == expected})
    return results


def main():
    report = presets.check()
    mutations = falsify()
    ok = bool(report['ok']) and all(row['refused'] for row in mutations)
    print(json.dumps({
        'ok': ok,
        'schema': presets.SCHEMA_ID,
        'presets': [{'name': row['name'], 'ok': row['ok'],
                     'code': row.get('code'),
                     'capture': row.get('capture', {}).get('rows'),
                     'contrast': row.get('contrast', {}).get('rows')}
                    for row in report['presets']],
        'falsification': mutations,
        'scorers': presets.scorer_names(),
        'note': ('the second half is the real check: a validator that cannot refuse a '
                 'malformed preset proves nothing about the shipped ones'),
    }, indent=1))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
