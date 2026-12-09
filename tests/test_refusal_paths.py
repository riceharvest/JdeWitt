# SPDX-License-Identifier: AGPL-3.0-or-later
"""Falsifiers for four refusal paths the fresh dogfood pass (board #425) found broken.

Each test here names ONE defect, and each one FAILS on the build before the fix rather
than describing the fix's shape:

1. `route survey --records nope.pt` used to throw the whole document away and blame its
   own schema (`INPUT_ERROR: route output violates published schema
   route.command.json: $.risks[2].detail: expected string`) - a typo in an operand
   reported as an internal bug, with an empty stdout. The writer appended
   `SMALL_OR_FLAT_CAPTURE` with `detail: None` because `layers` is `{}` when the records
   read fails early, and `detail` is a required string in the published contract.
2. An in-place streamed apply wrote its journal BEFORE the revert log, so the journal
   claimed `revert_base: 42` with no log behind it; a SIGKILL in that window wedged the
   artifact behind a refusal that said "the pre-edit bytes ... are gone" when nothing had
   been written, and neither a plain re-run nor `--no-resume` could get past it.
3. `route status` answered `ok: true, risks: []` after a failed verify, because the
   verdict lived only in verify.json: the state forgot a red it had measured.
4. `BUNDLE_BAD_DIGEST`, `SIDECAR_MISSING` and `STREAM_JOURNAL_MISMATCH` handed back no
   next command - on exactly the paths where the reader is stuck.

Nothing here needs a model, a GPU or a network: the GGUF fixtures ship in the repo.
"""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jdewitt import route, stream
from jdewitt.errors import BankRefused, SidecarRefused, StreamRefused

gguf = pytest.importorskip('gguf')

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'verification' / 'space' / 'fixtures'
GGUF = FIXTURES / 'fixture-2layer-f16.gguf'
BANK = FIXTURES / 'bank'
TENSOR = 'blk.0.attn_q.weight'


def _delta(shape=(256, 256)):
    return np.full(shape, 0.01, dtype=np.float32)


# --------------------------------------------------------------------- (1) records

def test_the_reported_command_emits_a_typed_records_refusal_instead_of_a_schema_error(tmp_path):
    """The reported repro, run as the user runs it: a typo must not look like a bug.

    Old behaviour, verbatim: rc 1, EMPTY stdout, and
    `INPUT_ERROR: route output violates published schema route.command.json:
    $.risks[2].detail: expected string`. A missing operand is checked before any torch
    import, so this runs on a torch-free interpreter too.
    """
    import subprocess
    import sys

    artifact = tmp_path / 'm.gguf'
    shutil.copy(GGUF, artifact)
    done = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'route', 'survey',
                           '--workdir', str(tmp_path / 'w.route'), '--gguf', str(artifact),
                           '--records', 'nope.pt'],
                          cwd=ROOT, capture_output=True, text=True)

    assert done.returncode == 1, (done.returncode, done.stdout[-400:])
    assert 'violates published schema' not in done.stderr, done.stderr
    document = json.loads(done.stdout)          # was EMPTY on the old build
    assert document['ok'] is False
    assert document['unreadable_operands'] == ['records']
    codes = [row['code'] for row in document['risks']]
    assert 'RECORDS_UNREADABLE' in codes and 'SMALL_OR_FLAT_CAPTURE' not in codes
    row = next(row for row in document['risks'] if row['code'] == 'RECORDS_UNREADABLE')
    assert 'nope.pt' in row['detail']
    assert '--records' in row['next']
    assert row.get('next_is_template') is True and row.get('next_requires') == ['RECORDS.pt']
    # The artifact was only read: a survey writes its own workdir and never the artifact.
    assert stream._sha256(artifact) == stream._sha256(GGUF)


def test_an_unreadable_records_operand_is_a_typed_risk_with_a_fix_and_no_null_detail():
    """The survey's OWN risks pass the published contract, and name the bad path.

    The old writer produced three rows for this state, the last one
    `{'code': 'SMALL_OR_FLAT_CAPTURE', 'severity': 'medium', 'detail': None}`, and the
    emit gate then refused the whole document: `$.risks[2].detail: expected string`.
    """
    from jdewitt.schemas import SCHEMAS, validate_against

    evidence = {'records': {'path': 'nope.pt', 'ready': False, 'reason': 'RECORDS_UNREADABLE',
                            'detail': 'nope.pt: this file does not exist; nothing was read'}}
    view = {'hidden': 256, 'path': str(GGUF), 'unmapped_writeback_width': []}
    risks = route._risks_from_inputs(view, {'F16': {'tensors': 1}}, evidence,
                                     workdir=Path('/tmp/w.route'), artifact=Path('m.gguf'))

    # The contract the emit gate applies to these rows.
    problems = validate_against(risks, SCHEMAS['route.command.json']['properties']['risks'])
    assert problems == [], problems

    # No row may claim a finding with nothing to say.
    assert all(isinstance(row['detail'], str) and row['detail'].strip() for row in risks)

    # The finding is about the PATH, and it carries the command that fixes the argument.
    unreadable = [row for row in risks if row['code'] == 'RECORDS_UNREADABLE']
    assert len(unreadable) == 1, risks
    assert 'nope.pt' in unreadable[0]['detail']
    assert unreadable[0].get('next'), 'a typed refusal with no move leaves the user stuck'
    assert '--records' in unreadable[0]['next']
    # And the separability row is NOT emitted for a capture that was never read: it used
    # to be, with `detail: None`, which is the row that took the document down.
    assert not [row for row in risks if row['code'] == 'SMALL_OR_FLAT_CAPTURE']


def test_a_readable_but_unusable_capture_still_reports_separability():
    """The guard above must not silence a REAL small/flat finding."""
    evidence = {'records': {'path': 'r.pt', 'ready': False, 'reason': 'NO_VERIFIED_ADAPTER',
                            'detail': 'records need at least one bad and one good row',
                            'layers': {'available': False,
                                       'reason': 'the capture has 3 rows; separability needs 2 per label'}}}
    risks = route._risks_from_inputs({'hidden': 256, 'unmapped_writeback_width': []}, {},
                                     evidence)
    small = [row for row in risks if row['code'] == 'SMALL_OR_FLAT_CAPTURE']
    assert small and 'separability' in small[0]['detail']


# ------------------------------------------------------------- (2) journal ordering

def test_the_revert_base_is_on_disk_before_the_journal_claims_it(tmp_path):
    """The journal states `revert_base`, so the log has to exist when it is written.

    Before the fix the order was the other way round and a SIGKILL in between left a
    journal claiming base 42 with no log: the state the dogfood pass measured at 7.6 s.
    """
    artifact = tmp_path / 'm.gguf'
    shutil.copy(GGUF, artifact)
    revert = Path(str(artifact) + stream.REVERT_SUFFIX)
    seen = {}
    original = stream.Journal.start

    def probe(self, header):
        seen['revert_bytes_at_journal_start'] = revert.stat().st_size if revert.is_file() else None
        seen['revert_carries_pristine_digest'] = (
            revert.is_file()
            and revert.read_bytes()[:len(stream.REVERT_LOG_MAGIC)] == stream.REVERT_LOG_MAGIC
            and revert.read_bytes()[len(stream.REVERT_LOG_MAGIC):].hex() == header['artifact_sha256'])
        seen['revert_base'] = header.get('revert_base')
        return original(self, header)

    stream.Journal.start = probe
    try:
        stream.stream_apply(artifact, {TENSOR: _delta()}, budget_bytes=1 << 28)
    finally:
        stream.Journal.start = original

    assert seen['revert_bytes_at_journal_start'] == len(stream.REVERT_LOG_MAGIC) + 32
    assert seen['revert_carries_pristine_digest'] is True
    # the base the journal states is exactly the header it found there
    assert seen['revert_base'] == seen['revert_bytes_at_journal_start']


def test_a_journal_that_never_captured_a_revert_base_does_not_wedge_the_artifact(tmp_path):
    """The measured state: journal present, no revert log, artifact byte-identical.

    It has to be recoverable WITHOUT hand-deleting the journal, and the run must say
    what it cleared. The old path refused with "the pre-edit bytes ... are gone ...
    restore the artifact from its own source copy", which was false, and gave no next.
    """
    artifact = tmp_path / 'm.gguf'
    shutil.copy(GGUF, artifact)
    revert = Path(str(artifact) + stream.REVERT_SUFFIX)
    journal = Path(str(artifact) + stream.JOURNAL_SUFFIX)
    pristine = stream._sha256(artifact)

    # Exactly what the old writer left behind: a journal header claiming revert_base,
    # no revert log, no finished tensor - and the artifact untouched.
    reader = gguf.GGUFReader(str(artifact))
    entries = stream.plan_stream(reader, {TENSOR: _delta()}, 1 << 28)
    journal.write_text(json.dumps(
        {'artifact': str(artifact), 'artifact_bytes': artifact.stat().st_size,
         'artifact_sha256': pristine, 'budget_bytes': 1 << 28, 'kind': 'header',
         'plan_digest': stream.plan_digest(entries, artifact.stat().st_size),
         'revert_base': len(stream.REVERT_LOG_MAGIC) + 32,
         'schema': stream.STREAM_SCHEMA, 'version': stream.STREAM_VERSION},
        sort_keys=True, separators=(',', ':')) + '\n')
    assert not revert.exists()

    report = stream.stream_apply(artifact, {TENSOR: _delta()}, budget_bytes=1 << 28)

    assert report['stale_journal_discarded']['state'] == 'journal-before-revert-base'
    assert report['stale_journal_discarded']['artifact_sha256'] == pristine
    assert report['resumed'] is False
    # Byte-safe the whole way: the edit that lands is the edit an uninterrupted run makes.
    control = tmp_path / 'control.gguf'
    shutil.copy(GGUF, control)
    expected = stream.stream_apply(control, {TENSOR: _delta()}, budget_bytes=1 << 28)
    assert report['patched_sha256'] == expected['patched_sha256']


# -------------------------------------------------------------- (3) status keeps reds

def test_status_reports_the_failed_verify_and_names_the_repair(tmp_path):
    """`status` is the command an agent asks "where am I"; it used to answer ok:true."""
    artifact = tmp_path / 'm.gguf'
    shutil.copy(GGUF, artifact)
    workdir = tmp_path / 'w.route'
    workdir.mkdir()
    output = str(tmp_path / 'm-edited.gguf')
    state = {'artifact': str(artifact), 'artifact_sha256': stream._sha256(artifact),
             'artifact_bytes': artifact.stat().st_size, 'inputs': {}, 'settings': {},
             'workdir': str(workdir),
             'history': [{'step': 'survey', 'at': 'x', 'ok': True, 'elapsed_s': 0.0, 'options': []},
                         {'step': 'verify', 'at': 'x', 'ok': False, 'elapsed_s': 0.0,
                          'options': ['certify']}],
             'apply': {'output': output, 'in_place': False},
             'verify': {'at': '2026-01-01T00:00:00+0000', 'report': 'verify.json', 'ok': False,
                        'summary': {'checks': {'fingerprint_recomputes': False,
                                               'untouched_bytes_identical': False}}}}

    report = route._status(workdir, artifact, {}, SimpleNamespace(), state, 0.0)

    carried = [row['code'] for row in report['risks']]
    assert carried == ['VERIFY_FAILED'], report['risks']
    assert report['ok'] is False, 'a status standing on a red is not ok'
    assert 'fingerprint_recomputes' in report['risks'][0]['detail']
    # The state block every step prints carries the verdict too.
    assert report['state']['verify']['ok'] is False
    assert report['state']['verify']['failed_checks'] == ['fingerprint_recomputes',
                                                          'untouched_bytes_identical']
    # And the next command REPAIRS the check instead of naming the step that refuses.
    assert 'apply' in report['next'] and output in report['next']
    assert 'certify' not in report['next']


# ------------------------------------------------------------ (4) every stuck refusal

def _parses(command):
    """The line must be a real jdewitt invocation: shape, subcommand, parse_args."""
    import shlex

    from jdewitt.cli import build_parser

    argv = shlex.split(command)
    assert argv[0].endswith('python') or argv[0].endswith('python3.14')
    parsed = build_parser().parse_args(argv[3:])  # -m jdewitt.cli <cmd> ...
    return parsed.command


def test_bundle_bad_digest_hands_back_the_command_that_confirms_the_repair(tmp_path):
    bank_dir = tmp_path / 'bank'
    shutil.copytree(BANK, bank_dir)
    (bank_dir / 'fixture-bank.tar').unlink()

    with pytest.raises(BankRefused) as caught:
        from jdewitt.bank import bank_check
        bank_check(bank_dir, GGUF)

    assert caught.value.code == 'BUNDLE_BAD_DIGEST'
    assert caught.value.next, 'the refusal that leaves a file to restore had no next'
    assert _parses(caught.value.next) == 'bank-check'
    # The line it hands back is the one that re-hashes the restored bundle.
    assert str(bank_dir) in caught.value.next


def test_sidecar_missing_hands_back_the_sibling_sidecar_that_exists(tmp_path):
    artifact = tmp_path / 'm.gguf'
    shutil.copy(GGUF, artifact)
    stream.stream_apply(artifact, {TENSOR: _delta()}, budget_bytes=1 << 28)
    real = Path(str(artifact) + stream.REVERT_SUFFIX)
    assert real.is_file()

    from jdewitt import integrity
    with pytest.raises(SidecarRefused) as caught:
        integrity.scan_sidecar(Path(str(artifact) + '.revert.npz'), artifact=artifact,
                               command='gguf-stream-revert')

    assert caught.value.code == 'SIDECAR_MISSING'
    assert caught.value.next, 'a missing sidecar with no next is a dead end'
    assert str(real) in caught.value.next
    assert _parses(caught.value.next) == 'gguf-stream-revert'


def test_stream_journal_mismatch_hands_back_a_journal_of_its_own(tmp_path):
    """A journal for another edit cannot be resumed; the line says what can be run."""
    artifact = tmp_path / 'm.gguf'
    shutil.copy(GGUF, artifact)
    applied = stream.stream_apply(artifact, {TENSOR: _delta()}, budget_bytes=1 << 28)
    other = 'blk.0.ffn_down.weight'

    with pytest.raises(StreamRefused) as caught:
        stream.stream_apply(artifact, {other: _delta((256, 512))}, budget_bytes=1 << 28,
                            journal_path=applied['journal'],
                            revert_path=applied['revert_sidecar'])

    assert caught.value.code == 'STREAM_JOURNAL_MISMATCH'
    assert caught.value.next, 'STREAM_JOURNAL_MISMATCH carried no next at all'
    assert _parses(caught.value.next) == 'gguf-stream-edit'
    assert str(artifact) in caught.value.next
