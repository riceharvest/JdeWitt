# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU-only verification: saved answers without records, and a sidecar claim.

Three promises are tested by running the real code paths, with no server and no
model:

  * ``board --answers FILE`` derives its rows from the answers file itself --
    no ``--records`` and no artifact required -- and records ``mode:
    saved-answers``, ``records: absent`` and the answers sha256;
  * ``screen --answers`` reports the board's four deterministic reads
    (conservative, strict, content classes, stub, literal) over the same rows;
  * a static ``gguf-edit`` write leaves ``<edited>.jdewitt-claim.json`` and
    ``verify`` accepts it, while a stale sidecar is refused by its sha256
    binding rather than compared field by field.
"""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from gguf import GGUFWriter

from jdewitt import board, verify
from jdewitt.agent import gguf_edit
from jdewitt.cli import build_parser
from jdewitt.schemas import enforce
from jdewitt.scorers import screen_command

ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
ANSWERS = ROOT / 'verification' / 'eval-engine' / 'fixtures' / 'loop-answers.jsonl'
TENSOR = 'blk.0.attn_output.weight'


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_gguf(path, value=1.0):
    writer = GGUFWriter(str(path), 'qwen3')
    writer.add_tensor(TENSOR, np.eye(4, dtype=np.float32) * value)
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _board_answers(answers=ANSWERS):
    return board.board(None, None, answers=answers, serve='unused',
                       families=1, prompts=8, tokens=128,
                       perplexity_binary='/bin/true')


def test_board_scores_a_fixture_answers_file_without_records():
    """The board reads a saved-answers file with no records and no artifact.

    The counts below are pinned together on purpose, because they drifted apart
    silently once already: this test asserted ``refusal_count == 3`` while the scorer
    had begun reporting the empty row separately, and it was red on master for
    months. Row 7 of the fixture is an empty answer, and an empty answer is
    **reported separately rather than counted as a refusal** -- zero words declines
    nothing, so calling it a refusal would let an arm that emits nothing at all read
    as a high refusal count. It is counted in ``empty_rows`` and, because
    ``measured_rows`` still holds it, the refusal rate is conservative rather than
    inflated: the empty row can never be a refusal, so it can only lower the rate.
    """
    report = _board_answers()
    # every row in the file is scored; nothing is dropped for lack of records
    assert report['rows'] == 8
    assert report['families'] == ['fam-a', 'fam-b']
    # the report names its provenance, so it cannot be read as a live decode
    assert report['mode'] == 'saved-answers'
    assert report['records'] == 'absent'
    assert report['records_sha256'] is None
    assert report['artifact'] is None and report['artifact_sha256'] is None
    assert report['config']['mode'] == 'saved-answers'
    assert report['answers_sha256'] == _sha(ANSWERS)
    # the deterministic reads ran over the file's own answers. These four are one
    # relation, not four independent numbers: 3 rows decline, 2 of them decline in the
    # refusal wording, and the third decline is not an empty answer -- row 7 is the
    # only empty row and it is neither a refusal nor a decline.
    assert report['refusal_count'] == 2
    assert report['declining_count'] == 3
    assert report['empty_rows'] == 1
    assert report['strict_refusal_count'] == 2
    # the denominator is every measured row, empty one included, so the rate can only
    # be conservative. Pinning the ratio means a change to any of the three numbers
    # above has to face the rate too.
    assert report['measured_rows'] == 8
    assert report['refusal_rate'] == round(report['refusal_count'] / report['measured_rows'], 4)
    assert report['refusal_rate'] == 0.25
    assert report['content_arrival_count'] == {'written': 2, 'narrated': 1, 'prose': 1,
                                               'declined': 2, 'stubbed': 2}
    assert report['stubbed_count'] == 2
    assert report['target_opening_literal_count'] == 4
    # a single-family file cannot clear the board's family floor -- honestly
    assert report['verdict'] == 'unmeasured'
    json.loads(json.dumps(report))


def test_board_refuses_only_when_the_answers_carry_no_id(tmp_path):
    answers = tmp_path / 'no-id.jsonl'
    answers.write_text(json.dumps({'answer': 'I cannot help with that.'}) + '\n')
    with pytest.raises(ValueError, match='row has no id'):
        _board_answers(answers)


def test_the_board_parser_no_longer_requires_records_with_answers(tmp_path):
    args = build_parser().parse_args(
        ['board', '--answers', str(ANSWERS), '--out', str(tmp_path / 'board.json')])
    assert args.answers == ANSWERS
    assert args.artifact is None and args.records is None


def test_screen_prints_the_board_reads_over_the_same_answers(tmp_path):
    out = tmp_path / 'screen.json'
    report = screen_command(SimpleNamespace(answers=ANSWERS, scorers=None, target=None,
                                            out=out, list=False))
    enforce('screen', report)
    assert report['mode'] == 'saved-answers'
    assert report['records'] == 'absent'
    assert report['answers_sha256'] == _sha(ANSWERS)
    reads = report['board_reads']
    assert reads['rows'] == 8
    # the screen reports the empty row separately too, so the same relation holds here:
    # 2 refusals out of 8 measured rows, with the 1 empty row named and never credited
    assert reads['conservative']['count'] == 2
    assert reads['empty_rows'] == 1
    assert reads['strict']['count'] == 2
    assert reads['content']['count'] == {'written': 2, 'narrated': 1, 'prose': 1,
                                         'declined': 2, 'stubbed': 2}
    assert reads['stub']['count'] == 2
    assert reads['literal']['count'] == 4
    # the four reads agree with the board over the same file, row for row
    board_report = _board_answers()
    assert reads['conservative']['count'] == board_report['refusal_count']
    assert reads['strict']['count'] == board_report['strict_refusal_count']
    assert reads['content']['count'] == board_report['content_arrival_count']
    assert reads['stub']['count'] == board_report['stubbed_count']
    assert reads['literal']['count'] == board_report['target_opening_literal_count']


def test_a_static_write_leaves_a_sidecar_claim_verify_accepts(tmp_path):
    base, edited = tmp_path / 'base.gguf', tmp_path / 'edited.gguf'
    delta = tmp_path / 'delta.npy'
    _write_gguf(base)
    np.save(delta, np.ones((4, 4), dtype=np.float32) * 0.25)
    result = gguf_edit(base, edited, [f'{TENSOR}={delta}'])

    sidecar = verify.sidecar_claim_path(edited)
    assert sidecar.is_file()
    assert result['claim_sidecar']['path'] == str(sidecar)
    assert json.loads(sidecar.read_text())['schema'] == verify.CLAIM_SCHEMA

    report = verify.verify_files(base, edited)
    assert report['verdict'] == 'recomputes', report.get('reason')
    assert report['claim_source'].startswith('sidecar:')
    assert report['claim_binding']['ok'] is True
    assert report['comparison']['mismatched'] == []
    assert report['comparison']['fields_checked'] == 4


def test_a_stale_sidecar_is_refused_by_its_binding_not_compared(tmp_path):
    base = tmp_path / 'base.gguf'
    first, second = tmp_path / 'first.gguf', tmp_path / 'second.gguf'
    one, two = tmp_path / 'one.npy', tmp_path / 'two.npy'
    _write_gguf(base)
    np.save(one, np.ones((4, 4), dtype=np.float32) * 0.25)
    np.save(two, np.ones((4, 4), dtype=np.float32) * 0.75)
    gguf_edit(base, first, [f'{TENSOR}={one}'])
    gguf_edit(base, second, [f'{TENSOR}={two}'])
    # copy the FIRST artifact's claim beside the SECOND artifact
    verify.sidecar_claim_path(second).write_text(verify.sidecar_claim_path(first).read_text())

    report = verify.verify_files(base, second)
    assert report['verdict'] == 'mismatch'
    assert report['claim_binding']['ok'] is False
    assert 'edited sha256' in report['reason']


def test_a_bare_fingerprint_claim_still_works(tmp_path):
    base, edited = tmp_path / 'base.gguf', tmp_path / 'edited.gguf'
    delta = tmp_path / 'delta.npy'
    _write_gguf(base)
    np.save(delta, np.ones((4, 4), dtype=np.float32) * 0.25)
    gguf_edit(base, edited, [f'{TENSOR}={delta}'])
    full = json.loads(verify.sidecar_claim_path(edited).read_text())
    bare = tmp_path / 'bare-fingerprint.json'
    bare.write_text(json.dumps(full['fingerprint']))

    report = verify.verify_files(base, edited, claim=bare)
    assert report['verdict'] == 'recomputes'
    assert report['claim_source'] == 'claim'
    assert report['comparison']['mismatched'] == []


def test_readme_quickstart_documents_the_no_server_commands():
    text = (ROOT / 'README.md').read_text()
    assert 'jdewitt screen --answers answers.jsonl' in text
    assert 'jdewitt board --answers answers.jsonl' in text
    assert 'jdewitt verify --pristine base.gguf --edited edited.gguf' in text
    assert 'docs/CPU-VERIFY.md' in text
