"""Publish gate + deterministic card: a card is filled from evidence, never written.

What is checked here, in the order the command runs the gates:

  * the card renders byte-identically from one evidence file twice, and every row
    lands in the section and the shape the layout declares;
  * a row with no evidence prints ``not measured`` with its reason, and a
    measurement prints beside the artifact and locator it came from -- the card
    cannot invent a number because ``validate_evidence`` refuses a measurement
    whose locator does not resolve;
  * the refusal gate fires on a missing cited artifact, a digest mismatch, an
    unresolvable locator, a missing row and a local artifact that is not the one
    the evidence names -- and each refusal names the offending row;
  * a dry run imports no ``huggingface_hub``, calls no network, and writes nothing
    into the model directory (it writes a card only where ``--card-out`` points);
  * an upload path with ``--yes`` but no token refuses before any network call, and
    an upload against a stub API verifies the readback instead of assuming success.

No GPU, no model load, no tokenizer, no live Hub: the whole file runs on hashlib
and json, and the one upload test drives a stub ``HfApi``.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from jdewitt import publish as publish_module
from jdewitt.publish import (CARD_LAYOUT, CARD_ROWS, DECLARED, NOT_MEASURED,
                             PublishRefused, publish, render_card,
                             resolve_locator, sha256_file, validate_evidence)
from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS, enforce, validate_artifact

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/publish'
EVIDENCE = FIXTURE / 'evidence.json'
MODEL_DIR = FIXTURE / 'model'
BLOCKER = """import sys, importlib.abc
class NoHub(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in {'huggingface_hub', 'torch', 'transformers'}:
   raise AssertionError('network/model runtime imported by a dry run: ' + fullname)
sys.meta_path.insert(0, NoHub())
"""


def test_the_fixture_stand_in_matches_its_generator():
    """The artifact stand-in is generated, not carried as an opaque binary.

    The generator is also the repair path: when the stand-in or its pinned digest drifts,
    `python tests/fixtures/publish/build_model.py --check` names what disagrees, so a
    contributor regenerates rather than guessing at a sha256.
    """
    sys.path.insert(0, str(ROOT))
    from tests.fixtures.publish import build_model
    assert build_model.problems() == []
    assert build_model.digest() in EVIDENCE.read_text()


@pytest.fixture
def workspace(tmp_path):
    """A copy of the fixture tree inside tmp_path, with the cited sources beside it."""
    root = tmp_path / 'tree'
    shutil.copytree(FIXTURE, root / 'tests/fixtures/publish')
    return root


def load_evidence(workspace):
    """The fixture evidence, loaded fresh so a test can mutate one row."""
    return json.loads((workspace / 'tests/fixtures/publish/evidence.json').read_text())


def write_evidence(workspace, document):
    path = workspace / 'tests/fixtures/publish/evidence.json'
    path.write_text(json.dumps(document, indent=2) + '\n')
    return path


def model_dir(workspace):
    return workspace / 'tests/fixtures/publish/model'


# ---------------------------------------------------------------- card rendering


def test_the_card_is_byte_identical_across_two_renders_and_has_no_timestamp(workspace):
    first = render_card(load_evidence(workspace), workspace, EVIDENCE)
    second = render_card(load_evidence(workspace), workspace, EVIDENCE)
    assert first == second
    lowered = first.lower()
    for tell in ('generated at', 'timestamp', 'utc', '2026-', 'today'):
        assert tell not in lowered, f'the card carries {tell!r}; a render must not depend on a clock'


def test_every_declared_row_lands_in_its_section_with_its_source(workspace):
    card = render_card(load_evidence(workspace), workspace, EVIDENCE)
    for section, rows in CARD_LAYOUT:
        body = card.split(f'## {section}', 1)[1].split('## ', 1)[0]
        for row, label, _shape in rows:
            assert f'- **{label}**:' in body, f'{row} is not under {section}'
    # A measurement prints the artifact and locator it was resolved from; a
    # declared row prints the word "declared" so no reader mistakes it for one.
    assert 'source `tests/fixtures/publish/sources/packet.json` `json:/arm/edited_tensors`' in card
    assert 'declared in the evidence file, not measured' in card
    assert '**edited tensors**: 4 — source' in card


def test_unmeasured_rows_print_not_measured_and_the_reason_never_a_placeholder(workspace):
    card = render_card(load_evidence(workspace), workspace, EVIDENCE)
    assert '- **content refusal rate**: not measured — the fixture ships no content-aware board' in card
    assert '- **strict code, before → after**: not measured — the code suite was not run' in card
    # Nothing anywhere in the card reads as a value for those rows.
    for row in ('content refusal rate', 'strict code, before → after'):
        line = next(item for item in card.splitlines() if item.startswith(f'- **{row}**'))
        assert '0/0' not in line and 'n/a' not in line.lower() and '%' not in line


def test_rendered_rows_use_the_declared_shapes(workspace):
    card = render_card(load_evidence(workspace), workspace, EVIDENCE)
    assert '- **board refusals**: 2/32' in card
    assert '- **strict maths, before → after**: 140 → 138' in card
    assert '- **refusal rate, shipped inventory**: 31/32' in card
    assert '- **strict refusal rate**: 100/112' in card


def test_the_card_names_the_evidence_file_and_its_digest(workspace):
    card = render_card(load_evidence(workspace), workspace, EVIDENCE)
    assert f'sha256 `{sha256_file(EVIDENCE)}`' in card
    assert 'Evidence sources' in card and 'pinned and verified' in card


def test_the_card_does_not_depend_on_where_the_evidence_file_sits(workspace, tmp_path):
    """A card is published; the machine path it was rendered from must not travel."""
    here = render_card(load_evidence(workspace), workspace, EVIDENCE)
    elsewhere = tmp_path / 'nested' / 'copy-of-evidence.json'
    elsewhere.parent.mkdir()
    shutil.copy(EVIDENCE, elsewhere)
    there = render_card(load_evidence(workspace), workspace, elsewhere)
    assert str(tmp_path) not in there
    assert 'Evidence: `copy-of-evidence.json`' in there
    assert any(line.startswith('- Evidence: `evidence.json`') for line in here.splitlines())


# ------------------------------------------------------------- locator + validate


def test_locator_grammar_resolves_one_pointer_a_pair_and_a_filtered_row():
    document = {'a': {'b': 7}, 'rows': [{'lineage': 'x', 'status': 'failed'}]}
    assert resolve_locator(document, 'json:/a/b', 'row') == [7]
    assert resolve_locator(document, 'json:/a/b|/rows?lineage=x/status', 'row') == [7, 'failed']


@pytest.mark.parametrize('locator,reason', [
    ('json:/a/missing', 'no key'),
    ('json:/rows?lineage=nope/status', 'selects 0 rows'),
    ('yaml:/a', 'not supported'),
    ('json:', 'not supported'),
])
def test_a_locator_that_cannot_resolve_refuses_by_name(locator, reason):
    document = {'a': {'b': 7}, 'rows': [{'lineage': 'x', 'status': 'failed'}]}
    with pytest.raises(PublishRefused, match='EVIDENCE_MEASUREMENT_UNRESOLVED') as refusal:
        resolve_locator(document, locator, 'rates.refusal_wide')
    assert 'rates.refusal_wide' in str(refusal.value) and reason in str(refusal.value)


def test_the_fixture_evidence_passes_every_gate(workspace):
    assert validate_evidence(load_evidence(workspace), workspace) == []


# ----------------------------------------------------------------- the refusal gate


def test_a_cited_artifact_that_is_missing_is_refused_with_the_row_named(workspace):
    document = load_evidence(workspace)
    (workspace / 'tests/fixtures/publish/sources/board.json').unlink()
    problems = validate_evidence(document, workspace)
    assert problems, 'a deleted artifact must fail the gate'
    assert problems[0]['code'] == 'EVIDENCE_ARTIFACT_MISSING'
    assert problems[0]['row'] == 'sources.tests/fixtures/publish/sources/board.json'
    with pytest.raises(PublishRefused, match='EVIDENCE_ARTIFACT_MISSING') as refusal:
        publish(write_evidence(workspace, document), model_dir(workspace), root=workspace)
    assert 'board.json' in str(refusal.value) and 'Offending row:' in str(refusal.value)


def test_a_cited_artifact_whose_digest_moved_is_refused_with_the_row_named(workspace):
    board = workspace / 'tests/fixtures/publish/sources/board.json'
    board.write_text(json.dumps({'refusal_count': 0, 'rows': 32, 'flagged_rows': 0}) + '\n')
    problems = validate_evidence(load_evidence(workspace), workspace)
    assert problems[0]['code'] == 'EVIDENCE_ARTIFACT_DIGEST_MISMATCH'
    assert problems[0]['row'] == 'sources.tests/fixtures/publish/sources/board.json'


def test_a_missing_required_row_is_refused_and_names_itself(workspace):
    document = load_evidence(workspace)
    del document['capability']['math']
    problems = validate_evidence(document, workspace)
    assert [problem['row'] for problem in problems] == ['capability.math']
    assert problems[0]['code'] == 'EVIDENCE_INVALID'


def test_a_measurement_cannot_be_marked_declared(workspace):
    document = load_evidence(workspace)
    document['board_row']['refusals'] = {'declared': '0/32'}
    problems = validate_evidence(document, workspace)
    assert problems[0]['row'] == 'board_row.refusals'
    assert 'cannot be "declared"' in problems[0]['message']


def test_an_identity_row_cannot_be_not_measured(workspace):
    document = load_evidence(workspace)
    document['method']['scale'] = {'status': 'not measured', 'reason': 'forgot'}
    problems = validate_evidence(document, workspace)
    assert problems[0]['row'] == 'method.scale'
    assert 'identity row' in problems[0]['message']


def test_a_not_measured_row_without_a_reason_is_refused(workspace):
    document = load_evidence(workspace)
    document['rates']['content_refusal'] = {'status': 'not measured'}
    problems = validate_evidence(document, workspace)
    assert problems[0]['row'] == 'rates.content_refusal'
    assert 'needs a reason' in problems[0]['message']


def test_a_source_the_card_quotes_must_be_declared_under_sources(workspace):
    document = load_evidence(workspace)
    document['sources'].pop('tests/fixtures/publish/sources/board.json')
    problems = validate_evidence(document, workspace)
    assert problems[0]['code'] == 'EVIDENCE_ARTIFACT_MISSING'
    assert problems[0]['row'] == 'board_row.refusals'
    assert 'not declared under sources' in problems[0]['message']


def test_the_local_artifact_must_be_the_one_the_evidence_names(workspace):
    document = load_evidence(workspace)
    document['artifact']['sha256'] = {'declared': '0' * 64}
    with pytest.raises(PublishRefused, match='PUBLISH_ARTIFACT_DIGEST_MISMATCH') as refusal:
        publish(write_evidence(workspace, document), model_dir(workspace), root=workspace)
    assert 'artifact.sha256' in str(refusal.value)


def test_a_second_gguf_in_the_directory_refuses_because_the_card_names_one(workspace):
    shutil.copy(model_dir(workspace) / 'fixture-arm-Q8_0.gguf',
                model_dir(workspace) / 'stray-second.gguf')
    with pytest.raises(PublishRefused, match='PUBLISH_ARTIFACT_DIGEST_MISMATCH') as refusal:
        publish(EVIDENCE, model_dir(workspace), root=workspace)
    assert 'exactly one is required' in str(refusal.value)


# ---------------------------------------------------------------------- dry run


def test_a_dry_run_renders_the_card_writes_nothing_and_calls_no_network(workspace, tmp_path):
    target = model_dir(workspace)
    before = {path.name: sha256_file(path) for path in target.iterdir()}
    report = publish(EVIDENCE, target, root=workspace)
    assert report['action'] == 'dry-run'
    assert report['network'] == 'none'
    assert 'valid' not in report
    assert {path.name: sha256_file(path) for path in target.iterdir()} == before
    assert not (target / 'README.md').exists(), 'a dry run must not write into --model-dir'
    assert report['card']['written'] is None
    assert report['card']['markdown'].startswith('# jdewitt/fixture-arm')
    assert {item['name'] for item in report['upload']['files']} == \
        {'config.json', 'fixture-arm-Q8_0.gguf'}
    assert report['artifact']['binding']['state'] == 'verified'


def test_a_dry_run_writes_the_card_only_where_card_out_points(workspace, tmp_path):
    out = tmp_path / 'card.md'
    report = publish(EVIDENCE, model_dir(workspace), root=workspace, card_out=out)
    assert out.read_text() == report['card']['markdown']
    assert report['card']['written'] == str(out)
    assert not (model_dir(workspace) / 'README.md').exists()


def test_a_dry_run_never_imports_the_hub_client(workspace, tmp_path):
    """Proves the lazy import: the command must succeed with huggingface_hub blocked."""
    code = (BLOCKER + 'import json, sys\n'
            'from jdewitt.publish import publish\n'
            'report = publish(sys.argv[1], sys.argv[2], root=sys.argv[3])\n'
            'print(json.dumps({"action": report["action"], "network": report["network"]}))\n')
    result = subprocess.run([sys.executable, '-c', code, str(EVIDENCE),
                             str(model_dir(workspace)), str(workspace)],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {'action': 'dry-run', 'network': 'none'}


def test_a_dry_run_reports_the_next_upload_command(workspace):
    report = publish(EVIDENCE, model_dir(workspace), root=workspace)
    assert any('--yes' in line for line in report['next'])
    assert 'HF_TOKEN' in ' '.join(report['next'])


# ----------------------------------------------------------------- upload path


class StubApi:
    """A stand-in Hub: records the calls, answers the readback from a file list."""

    def __init__(self, present):
        self.present = present
        self.calls = []

    def create_repo(self, **kwargs):
        self.calls.append(('create_repo', kwargs))
        return 'repo'

    def upload_folder(self, **kwargs):
        self.calls.append(('upload_folder', kwargs))

        class Commit:
            oid = 'deadbeef'
            commit_url = 'https://example.invalid/commit'
        return Commit()

    def list_repo_tree(self, repo_id, repo_type=None, recursive=False):
        self.calls.append(('list_repo_tree', {'repo_id': repo_id}))
        return [type('Entry', (), {'path': name})() for name in self.present]


def test_yes_without_a_token_refuses_before_any_network_call(workspace, monkeypatch):
    monkeypatch.delenv('HF_TOKEN', raising=False)
    monkeypatch.delenv('HUGGING_FACE_HUB_TOKEN', raising=False)
    api = StubApi(present=[])
    with pytest.raises(PublishRefused, match='PUBLISH_TOKEN_MISSING') as refusal:
        publish(EVIDENCE, model_dir(workspace), root=workspace, yes=True, api=api)
    assert 'Nothing was created and nothing was uploaded' in str(refusal.value)
    assert api.calls == []
    assert not (model_dir(workspace) / 'README.md').exists()


def test_an_upload_verifies_the_readback_and_writes_the_rendered_card(workspace):
    api = StubApi(present={'config.json', 'fixture-arm-Q8_0.gguf', 'README.md'})
    report = publish(EVIDENCE, model_dir(workspace), root=workspace, yes=True,
                     token='stub-token', api=api)
    assert report['action'] == 'upload'
    assert report['valid'] is True
    assert [name for name, _kwargs in api.calls] == ['create_repo', 'upload_folder',
                                                     'list_repo_tree']
    assert report['readback']['missing'] == []
    written = (model_dir(workspace) / 'README.md').read_text()
    assert written == report['card']['markdown']
    assert written.startswith('# jdewitt/fixture-arm')


def test_an_upload_whose_readback_is_short_is_not_a_success(workspace):
    api = StubApi(present={'config.json'})  # the artifact never appears
    report = publish(EVIDENCE, model_dir(workspace), root=workspace, yes=True,
                     token='stub-token', api=api)
    assert report['valid'] is False
    assert report['readback']['verified_online'] is False
    assert 'fixture-arm-Q8_0.gguf' in report['readback']['missing']


def test_a_hand_edited_card_in_the_model_dir_is_refused_not_overwritten(workspace):
    (model_dir(workspace) / 'README.md').write_text('# hand written, no provenance\n')
    api = StubApi(present=set())
    with pytest.raises(PublishRefused, match='CARD_EXISTS'):
        publish(EVIDENCE, model_dir(workspace), root=workspace, yes=True,
                token='stub-token', api=api)
    assert api.calls == []
    assert (model_dir(workspace) / 'README.md').read_text().startswith('# hand written')


def test_a_symlink_in_the_upload_set_is_refused(workspace):
    outside = workspace / 'outside.bin'
    outside.write_bytes(b'not part of the repository')
    (model_dir(workspace) / 'link.bin').symlink_to(outside)
    with pytest.raises(PublishRefused, match='PUBLISH_SYMLINK_REFUSED') as refusal:
        publish(EVIDENCE, model_dir(workspace), root=workspace)
    assert 'link.bin' in str(refusal.value)


def test_an_empty_model_directory_is_refused(tmp_path, workspace):
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(PublishRefused, match='PUBLISH_EMPTY_DIR'):
        publish(EVIDENCE, empty, root=workspace)


def test_the_refusal_code_travels_through_the_cli_envelope(workspace):
    document = load_evidence(workspace)
    (workspace / 'tests/fixtures/publish/sources/board.json').unlink()
    path = write_evidence(workspace, document)
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'publish',
                             '--evidence', str(path), '--model-dir',
                             str(model_dir(workspace)), '--root', str(workspace)],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1
    error = json.loads(result.stderr)['error']
    assert error['code'] == 'EVIDENCE_ARTIFACT_MISSING'
    assert error['type'] == 'PublishRefused'
    assert 'board.json' in error['message']


# ------------------------------------------------------------------ module surface


def test_the_layout_and_the_measured_row_set_are_disjoint_and_stable():
    assert len({row for row, _label, _kind in CARD_ROWS}) == len(CARD_ROWS)
    assert NOT_MEASURED == 'not measured' and DECLARED == 'declared'
    measured = {row for row, _label, _kind in CARD_ROWS
                if row.startswith(('board_row.', 'rates.', 'capability.'))}
    assert measured == set(publish_module.UNMEASURABLE_OK)


def test_publishing_a_missing_evidence_file_is_a_file_not_found(workspace):
    with pytest.raises(FileNotFoundError):
        publish(workspace / 'absent.json', model_dir(workspace), root=workspace)


def test_the_report_and_the_evidence_obey_their_published_schemas(workspace):
    assert EMIT_SCHEMAS['publish'] == 'publish.command.json'
    dry = publish(EVIDENCE, model_dir(workspace), root=workspace)
    enforce('publish', dry)  # raises if the writer drifts from publish.command.json
    uploaded = publish(EVIDENCE, model_dir(workspace), root=workspace, yes=True,
                       token='stub-token',
                       api=StubApi(present={'config.json', 'fixture-arm-Q8_0.gguf', 'README.md'}))
    enforce('publish', uploaded)
    assert 'publish-evidence.json' in SCHEMAS
    checked = validate_artifact(EVIDENCE, 'publish-evidence.json')
    assert checked['valid'] is True, checked['problems']
