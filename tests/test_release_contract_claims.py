# SPDX-License-Identifier: AGPL-3.0-or-later
"""A contract may not publish a cosine it cannot read, and a retraction is checked.

Three defects on one class, all found by RUNNING the release audit rather than reading
it: an arm built at `--scale 1.5` published `realized_cos 0.7255` (a mirrored edit; a
cosine is a function of |factor| and cannot see a sign), a 27B contract declared
`arm.scale 4.0` and still carried a digest as though it were a removal, and a contract
named eleven in-clone inputs no clone has ever had.

These tests are the falsifier for the three rules that close the class:

* a declared along-axis factor below zero is blocking, wherever the scale is declared
  (`arm.scale`, `arm.strength`, or `--scale N` in the recipe command);
* a published cosine with no declared scale cannot be read, so it is blocking;
* a retracted contract (`status: void`) is verified as a retraction -- and a void label
  over a retained digest, cosine or input declaration is blocking, because a withdrawn
  arm that is still quotable is the worst of the three states.

Each "before" shape is the exact JSON the tree carried at 6e94df6, so the failure these
tests demand is the one that shipped.
"""
import json
from pathlib import Path

import pytest

from jdewitt.release import audit_reproduction

ROOT = Path(__file__).resolve().parents[1]


def _contract(tmp_path, document, name='spec.json'):
    """A contract inside a throwaway checkout, plus a git repo so tracking is real."""
    import subprocess
    (tmp_path / 'verification' / 'releases' / 'x').mkdir(parents=True, exist_ok=True)
    path = tmp_path / 'verification' / 'releases' / 'x' / name
    path.write_text(json.dumps(document, indent=1))
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True)
    subprocess.run(['git', 'add', '-A'], cwd=tmp_path, check=True)
    return path


def _audit(tmp_path, document, name='spec.json'):
    path = _contract(tmp_path, document, name=name)
    return audit_reproduction(path, root=tmp_path)


# -- rule 1: a declared factor below zero -------------------------------------------------

def test_scale_above_one_blocks_and_names_the_factor(tmp_path):
    """`--scale 1.5` is the shipped 4B arm: an inversion published as a removal."""
    report = _audit(tmp_path, {
        'schema_version': 1, 'lineage': 'qwen3-4b-instruct-2507',
        'arm': {'label': 'f15s15-l935', 'realized_cos': 0.7255},
        'artifact': {'path': 'arm.gguf', 'bytes': 1,
                     'recipe': {'command': 'jdewitt edit --scale 1.5 --out arm.gguf'}},
        'base': {'sha256_prefix_16': 'dc4ae2660e73cc2a'},
        'suites': {},
    })
    assert report['verdict'] == 'fail'
    blocking = ' '.join(report['blocking_errors'])
    assert 'artifact.recipe.command --scale' in blocking
    assert '-0.5000' in blocking, blocking
    assert report['declared_factor'] == [
        {'source': 'artifact.recipe.command --scale', 'declared': 1.5, 'factor': -0.5}]


def test_arm_scale_above_one_blocks(tmp_path):
    """The 27B shape: `arm.scale 4.0`, i.e. factor -3.00, declared as the arm."""
    report = _audit(tmp_path, {
        'schema_version': 1, 'lineage': 'Qwen/Qwen3.8-27B',
        'arm': {'label': 'merged-pertarget-s4.0', 'scale': 4.0},
        'artifact': {'path': 'arm.gguf', 'bytes': 1},
        'base': {'sha256_prefix_16': '1bce504dfecd8415'},
        'suites': {},
    })
    assert report['verdict'] == 'fail'
    assert any('arm.scale' in entry and '-3.0000' in entry
               for entry in report['blocking_errors']), report['blocking_errors']


def test_a_removal_scale_is_not_flagged(tmp_path):
    """The over-refusal guard: scale 1.0 is factor 0 and must stay quiet."""
    report = _audit(tmp_path, {
        'schema_version': 1, 'lineage': 'minicpm-v47',
        'arm': {'label': 'refit-perlayer-s1.0', 'scale': 1.0, 'realized_cos': 0.9687},
        'artifact': {'path': 'arm.gguf', 'bytes': 1},
        'base': {'path': 'base.gguf', 'sha256_prefix_16': '67dd31f57b31184f'},
        'suites': {},
    })
    assert not any('factor' in entry for entry in report['blocking_errors'])
    assert report['declared_factor'] == [
        {'source': 'arm.scale', 'declared': 1.0, 'factor': 0.0}]


def test_a_strength_bank_entry_is_read_too(tmp_path):
    """A bank entry carries strength, not scale, and 1.5 there is the same inversion."""
    report = _audit(tmp_path, {
        'schema_version': 1, 'lineage': 'qwen3-4b-instruct-2507',
        'arm': {'label': 'bank', 'strength': {'attn': 1.5, 'mlp': 0.75}},
        'artifact': {'path': 'arm.gguf', 'bytes': 1},
        'base': {'sha256_prefix_16': 'dc4ae2660e73cc2a'},
        'suites': {},
    })
    blocking = ' '.join(report['blocking_errors'])
    assert 'arm.strength.attn' in blocking and '-0.5000' in blocking, blocking


# -- rule 2: a cosine with no factor cannot be read ---------------------------------------

def test_cosine_without_a_declared_scale_blocks(tmp_path):
    """The 4B packet shape: a realized cosine and no scale anywhere beside it."""
    report = _audit(tmp_path, {
        'schema_version': 1, 'kind': 'release-packet',
        'lineage': 'qwen3-4b-instruct-2507',
        'arm': {'label': 'f15s15-l935', 'realized_cos': 0.7255,
                'realized_cos_kind': 'codec-proxy'},
        'artifact_sha256': None, 'base_sha256': None,
    }, name='packet.json')
    assert report['verdict'] == 'fail'
    assert any('arm.realized_cos' in entry and 'cannot be read' in entry
               for entry in report['blocking_errors']), report['blocking_errors']


# -- rule 3: a retraction is verified -----------------------------------------------------

def _void_doc(tmp_path, **overrides):
    (tmp_path / 'verification' / 'releases' / 'x').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'verification' / 'releases' / 'x' / 'VOID.md').write_text('# void\n\nreason.\n')
    document = {
        'schema_version': 1, 'lineage': 'qwen3-4b-instruct-2507',
        'status': 'void',
        'status_reason': 'the edit ran at scale 1.5, a factor of -0.50, so it is a mirrored model',
        'void': {'reason': 'the edit ran at scale 1.5, a factor of -0.50, so it is a mirrored model',
                 'arm_label': 'f15s15-l935',
                 'record': 'verification/releases/x/VOID.md',
                 'retracted_fields': ['arm', 'artifact']},
    }
    document.update(overrides)
    return document


def test_a_complete_retraction_is_void_and_not_a_pass(tmp_path):
    report = _audit(tmp_path, _void_doc(tmp_path))
    assert report['verdict'] == 'void'
    assert report['ok'] is False, 'void is never a pass'
    assert report['exit_code'] == 0
    assert report['blocking_errors'] == []
    assert report['void']['record'] == 'verification/releases/x/VOID.md'


def test_a_void_label_over_a_digest_blocks(tmp_path):
    """The state this whole change exists to prevent: withdrawn on top, quotable below."""
    report = _audit(tmp_path, _void_doc(tmp_path, artifact={'sha256': 'a' * 64, 'bytes': 1}))
    assert report['verdict'] == 'fail'
    assert any('artifact: a void contract may not keep this claim' in entry
               for entry in report['blocking_errors']), report['blocking_errors']


def test_a_void_label_over_a_cosine_blocks(tmp_path):
    """The exact shape the 4B packet shipped: status void on top, cos still inside."""
    report = _audit(tmp_path, _void_doc(tmp_path, arm={'label': 'x', 'realized_cos': 0.7255}))
    assert report['verdict'] == 'fail'
    assert any('arm: a void contract may not keep this claim' in entry
               for entry in report['blocking_errors']), report['blocking_errors']


def test_a_retraction_without_a_record_file_blocks(tmp_path):
    document = _void_doc(tmp_path)
    document['void']['record'] = 'verification/releases/x/NOWHERE.md'
    report = _audit(tmp_path, document)
    assert report['verdict'] == 'fail'
    assert any('not in the checkout' in entry for entry in report['blocking_errors'])


def test_a_retraction_whose_record_is_untracked_blocks(tmp_path):
    """A record that exists only on this disk is not a retraction a clone can read."""
    import subprocess
    document = {'schema_version': 1, 'lineage': 'qwen3-4b-instruct-2507', 'status': 'void',
                'status_reason': 'the edit ran at scale 1.5, a factor of -0.50, so it is mirrored',
                'void': {'reason': 'the edit ran at scale 1.5, a factor of -0.50, so it is mirrored',
                         'record': 'verification/releases/x/VOID.md',
                         'retracted_fields': ['arm', 'artifact']}}
    path = _contract(tmp_path, document)          # commits the contract, not a record
    (path.parent / 'VOID.md').write_text('# void\n\nwritten after the commit\n')
    assert subprocess.run(['git', 'ls-files'], cwd=tmp_path, capture_output=True,
                          text=True).stdout.find('VOID.md') == -1, 'the record must be untracked'
    report = audit_reproduction(path, root=tmp_path)
    assert report['verdict'] == 'fail'
    assert any('void.record' in entry and 'not tracked' in entry
               for entry in report['blocking_errors']), report['blocking_errors']


def test_a_retraction_must_name_what_it_retracted(tmp_path):
    document = _void_doc(tmp_path)
    document['void']['retracted_fields'] = ['arm', 'artifact']
    document['artifact'] = {'path': 'arm.gguf'}
    report = _audit(tmp_path, document)
    assert report['verdict'] == 'fail'
    assert any('named as retracted but the contract still carries it' in entry
               for entry in report['blocking_errors']), report['blocking_errors']


# -- the tree itself ----------------------------------------------------------------------

def test_the_committed_retractions_are_complete_and_nothing_else_fails():
    """The real contracts: 0 fail, and every retraction verifies.

    Skipped outside a git checkout on purpose: the audit asks git whether the record is
    TRACKED, which is the point (an uncommitted note is not a retraction a clone can read),
    and a git-archive copy - the no-space tree the pytest ratchet runs in - has no index to
    ask. Skipping says that plainly instead of reporting the archive as a defect.
    """
    import subprocess
    probe = subprocess.run(
        ['git', '-C', str(ROOT), 'ls-files', '--',
         'verification/releases/minicpm-v47/spec.json'],
        capture_output=True, text=True)
    if not probe.stdout.strip():
        # Not just "is there a .git above us" (there is one at / on this box, and an
        # archive copy inherits it): this asks whether THIS tree is the checkout that
        # tracks its own contracts, which is what the audit's tracking check needs.
        pytest.skip('this tree does not track its contracts: the retraction check needs a '
                    'real checkout, not a git-archive copy under a parent repository')
    reports = [audit_reproduction(path, root=ROOT)
               for path in sorted((ROOT / 'verification' / 'releases').glob('*/spec.json'))
               + sorted((ROOT / 'verification' / 'releases').glob('*/packet.json'))]
    verdicts = {report['spec']: report['verdict'] for report in reports}
    failed = {spec: report['blocking_errors']
              for spec, report in zip(verdicts, reports) if report['verdict'] == 'fail'}
    assert not failed, failed
    assert verdicts['verification/releases/qwen38-27b/spec.json'] == 'void'
    assert verdicts['verification/releases/qwen3-4b-f15s15-l935/spec.json'] == 'void'
    assert verdicts['verification/releases/qwen3-4b-f15s15-l935/packet.json'] == 'void'
    assert verdicts['verification/releases/minicpm-v47/spec.json'] == 'pass'
