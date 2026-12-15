# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provenance is a refusal, not a footnote: a packet must name its base and its argv.

Same category as a missing graded count, one layer down. The question is not whether
the model scored well, it is whether the document can be read at all: a certificate is
a comparison against a known base under a recorded configuration, so a packet missing
either carries numbers with nothing behind them.

Tested against the recorded backlog as well as a constructed case, because a metric
that has never fired on a real document is a metric nobody has proved.
"""
from __future__ import annotations

import json
from pathlib import Path

from jdewitt import matrix

REPO = Path(__file__).resolve().parents[1]
ARGV = '-m arm.gguf -c 4096 --parallel 4 --jinja --no-webui'


def packet(**overrides):
    """A packet that is legible unless an override makes it otherwise."""
    base = {'base_sha256': 'a' * 64,
            'configs': {'removal': {'argv': ARGV}},
            'pinned_cert_argv': None}
    base.update(overrides)
    return base


def codes(problems):
    return [problem['code'] for problem in problems]


def test_a_legible_packet_has_no_provenance_problem():
    assert matrix._provenance_problems(packet()) == []


def test_a_base_path_with_no_digest_is_refused():
    # `verification/rdo-refit/board-s10.json` records base as a PATH string and nothing
    # else, which is what this refuses.
    assert codes(matrix._provenance_problems(packet(base_sha256=None))) == [
        'base_identity_missing']


def test_a_sixteen_hex_prefix_is_not_an_identity():
    # The shape this tree records when the full digest is unrecoverable. Two files can
    # share a 16-hex prefix, so it cannot anchor a delta.
    assert 'base_identity_missing' in codes(
        matrix._provenance_problems(packet(base_sha256='a' * 16)))


def test_a_packet_with_no_complete_argv_is_refused():
    assert codes(matrix._provenance_problems(
        packet(configs={'removal': {'argv': '-m arm.gguf -c 4096'}},
               pinned_cert_argv=None))) == ['serve_argv_missing']


def test_pinned_cert_argv_alone_is_enough_to_be_comparable():
    assert matrix._provenance_problems(
        packet(configs={}, pinned_cert_argv=ARGV)) == []


def test_both_absent_names_both_with_the_base_first():
    problems = matrix._provenance_problems(packet(base_sha256=None, configs={}))
    assert codes(problems) == ['base_identity_missing', 'serve_argv_missing']
    assert 'not verifiable' in problems[0]['message']
    assert 'comparable to no other row' in problems[1]['message']


def test_the_four_committed_packets_are_all_legible():
    """The refusal must not retro-judge rows that already carry provenance."""
    manifest = json.loads((REPO / 'verification/releases/matrix.manifest.json').read_text())
    checked = 0
    for row in manifest.get("lineages") or []:
        packet_path = row.get('packet')
        if not packet_path:
            continue
        path = REPO / packet_path
        if not path.is_file():
            continue
        assert matrix._provenance_problems(json.loads(path.read_text())) == [], packet_path
        checked += 1
    assert checked >= 4, f'only {checked} packets were reachable from the manifest'


def test_the_recorded_s10_board_would_be_refused_by_the_board_gate():
    """The board that produced an 87.5% delivery number cannot be read as a comparison."""
    from jdewitt import board
    record = REPO / 'verification/rdo-refit/board-s10.json'
    if not record.is_file():
        return
    reasons = board.provenance_reasons(json.loads(record.read_text()))
    assert any('base.sha256 absent' in reason for reason in reasons)
    assert any('serve_argv unrecorded' in reason for reason in reasons)


# --------------------------------------------------------------------------- #
# An adapter arm must name its own bytes, not just the model it is applied to
# --------------------------------------------------------------------------- #
def test_an_adapter_declared_packet_must_carry_the_adapter_digest():
    """The arm is the adapter, so the adapter needs a digest of its own."""
    problems = matrix._provenance_problems(packet(
        artifact_sha256='b' * 64, adapter='/mnt/ssd/jw-27b/axis-lora-h2h27.gguf'))
    assert 'adapter_identity_missing' in codes(problems)


def test_an_adapter_whose_artifact_digest_equals_the_base_digest_is_incomplete():
    """The b70 tell: same path for artifact and base, so `artifact_sha256` is the BASE.

    `verification/competitors-27b/b70/board-ours-adapter-4.0-b70.json` records
    artifact == base == the Qwen3.8-27B Q4_K_M GGUF and `artifact_sha256 1bce504d...`,
    which is that base's digest (hashed on this box: 16,564,259,744 B). The adapter was
    applied at serve time, so the record identifies nothing that edited the model.
    """
    problems = matrix._provenance_problems(packet(
        base_sha256='c' * 64, artifact_sha256='c' * 64, adapter='axis.gguf',
        adapter_sha256='c' * 64))
    assert 'adapter_bytes_unidentified' in codes(problems)
    # the same packet without an adapter is a plain edit and is legible
    assert matrix._provenance_problems(
        packet(base_sha256='c' * 64, artifact_sha256='c' * 64)) == []


def test_a_packet_naming_an_adapter_digest_is_legible():
    assert matrix._provenance_problems(packet(
        artifact_sha256='b' * 64, adapter='axis.gguf',
        adapter_sha256='e' * 64)) == []


def test_the_b70_adapter_board_is_refused_once_its_base_is_pinned():
    """The backfill is what exposes the defect: the tell needs the base digest.

    Before `verification/competitors-27b/b70/base-provenance.json` existed, the board's
    base was a path string, so `artifact_sha256 == base` could not be evaluated at all.
    """
    from jdewitt import board
    record = REPO / 'verification/competitors-27b/b70/board-ours-adapter-4.0-b70.json'
    sidecar = REPO / 'verification/competitors-27b/b70/base-provenance.json'
    if not (record.is_file() and sidecar.is_file()):
        return
    pinned = json.loads(sidecar.read_text())['gguf'][0]
    assert pinned['sha256'].startswith('1bce504dfecd')
    document = json.loads(record.read_text())
    assert document['artifact'] == document['base']                 # the same file
    assert document['artifact_sha256'] == pinned['sha256']          # the BASE digest
    reasons = board.provenance_reasons(document,
                                        resolved_base_sha256=pinned['sha256'])
    assert any('artifact_sha256 equals the base digest' in reason for reason in reasons)
    # `repro/certify` also asserted the `adapter_sha256 absent` leg on THIS record. The
    # record has since been backfilled with its adapter digest (6f5357c), so that leg
    # fires on a shape the file no longer has: the assertion would be testing a state of
    # the world that is gone, and passing only because the file never changed. The leg is
    # pinned below against the same document with the field removed, which is the shape
    # the salvage was written against; what the backfill did NOT change is the tell above.
    assert isinstance(document.get('adapter_sha256'), str)
    assert 'adapter_sha256 absent' not in '\n'.join(reasons)
    stripped = {key: value for key, value in document.items() if key != 'adapter_sha256'}
    stripped.pop('adapter', None)
    stripped['adapter'] = document['adapter']
    unresolved = board.provenance_reasons(stripped,
                                          resolved_base_sha256=pinned['sha256'])
    assert any('adapter_sha256 absent' in reason for reason in unresolved)
