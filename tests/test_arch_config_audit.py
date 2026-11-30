"""The architecture-config audit must be able to fail, and to notice drift."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

import architecture_config_audit as audit  # noqa: E402


def _tree(tmp_path, body):
    package = tmp_path / 'jdewitt'
    package.mkdir()
    (package / 'sample.py').write_text(body, encoding='utf-8')
    return tmp_path


def test_a_family_branch_is_reported(tmp_path):
    root = _tree(tmp_path, "if model_type in {'qwen4_exp'}:\n    pass\n")
    report = audit.audit(root, allow={})
    assert report['ok'] is False
    assert report['findings'][0]['line'] == 1
    assert report['findings'][0]['file'] == 'jdewitt/sample.py'


def test_a_recorded_branch_is_allowed_with_its_reason(tmp_path):
    root = _tree(tmp_path, "if model_type in {'qwen4_exp'}:\n    pass\n")
    report = audit.audit(root, allow={('jdewitt/sample.py', 1): 'known debt'})
    assert report['ok'] is True
    assert report['allowed'][0]['reason'] == 'known debt'


def test_a_stale_allow_entry_fails_the_audit(tmp_path):
    root = _tree(tmp_path, "x = 1\n")
    report = audit.audit(root, allow={('jdewitt/sample.py', 9): 'gone'})
    assert report['ok'] is False
    assert report['stale_allow'][0]['line'] == 9


def test_an_unrelated_name_is_not_a_branch(tmp_path):
    root = _tree(tmp_path, "name = 'qwen'\nmodel_type = table[name]\n")
    report = audit.audit(root, allow={})
    assert report['ok'] is True
