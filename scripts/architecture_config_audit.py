"""Audit the package for architecture-name branches.

The tool claims to be model-agnostic: target discovery, fitting and editing must
be driven by the graph and the artifact, not by a vendor name. A branch like
``if model_type in {'qwen4_exp'}`` is a hardcoded architecture decision hiding in
code, where a new model family cannot reach it without a patch.

This check keeps the claim honest in two directions:

* a new name-branch fails the check until it is either generalised or recorded
  with a reason in ``ALLOW``;
* an allow entry whose line no longer matches is reported stale and fails too,
  so the ledger cannot quietly outlive the code it exempted.

Declarative files (``registry/``, presets, docs, tests) are not scanned: naming a
family in data is the supported way to add one.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

FAMILIES = ('qwen', 'llama', 'mistral', 'gemma', 'phi', 'deepseek', 'mixtral', 'command',
            'gpt', 'olmo', 'granite', 'cohere', 'falcon', 'bloom', 'mpt', 'internlm',
            'minicpm', 'starcoder', 'yi', 'glm')

PATTERN = re.compile(
    r'(model_name|model_id|model_type|architecture)'
    r'[^\n#]*?(==| in |startswith|endswith)[^\n#]*?'
    r'[\'"](?:' + '|'.join(FAMILIES) + r')',
    re.IGNORECASE)

# (relative path, line) -> why this one is still a branch instead of a general rule.
# Every entry is debt: the fix is to move the fact into the declarative registry.
ALLOW = {
    ('jdewitt/hf.py', 450):
        'qwen4 hybrid head-count read; belongs in the declarative layout registry',
    ('jdewitt/tree_hf.py', 71):
        'qwen3_5 tree-search layout; belongs in the declarative layout registry',
}


def audit(root, allow=None):
    """Scan ``root/jdewitt`` for family-name branches; return a JSON-able report."""
    allow = dict(ALLOW if allow is None else allow)
    root = Path(root)
    findings, allowed, stale = [], [], []
    seen = set()
    for path in sorted((root / 'jdewitt').rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        relative = path.relative_to(root).as_posix()
        for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            if PATTERN.search(line):
                record = {'file': relative, 'line': number, 'text': line.strip()[:200]}
                key = (relative, number)
                if key in allow:
                    seen.add(key)
                    allowed.append({**record, 'reason': allow[key]})
                else:
                    findings.append(record)
    for (relative, number), reason in _allow_items(allow):
        if (relative, number) not in seen:
            stale.append({'file': relative, 'line': number, 'reason': reason,
                          'detail': 'allow entry no longer matches a branch; remove or update it'})
    return {'ok': not findings and not stale, 'scanned': 'jdewitt/**/*.py',
            'families': list(FAMILIES), 'findings': findings,
            'allowed': allowed, 'stale_allow': stale}


def _allow_items(allow):
    return sorted(allow.items())


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0]) if argv else Path(__file__).resolve().parent.parent
    report = audit(root)
    print(json.dumps(report, indent=1))
    return 0 if report['ok'] else 1


if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(main())
