# SPDX-License-Identifier: AGPL-3.0-or-later
"""The catalogue must say how to run every row, and the gate must hold it to that.

Usability defect P12 (`verification/usability/newcomer-cpu-gguf.md`) is the subject: a
catalogue that advertised entry points which did not open, a documented chain whose steps
were not verbs, and both drifting for two releases because nothing compared the description
to the tree. So these tests do three jobs, and the third is the one that stops the first two
rotting again:

1. every row of `jdewitt methods` carries a reachable command or an explicit reason, a
   `needs` list and a `refuses_when`;
2. `jdewitt method NAME` dispatches, refuses and reports in the same shape every command
   uses, with a `next` on success AND on refusal;
3. the gate BITES — a fake catalogue row with no door and no reason fails it, and a row that
   claims a command the parser does not accept fails it too.

Nothing here imports torch at module scope, and none of it needs a model: the box this runs
on has a hollow `torch` namespace that imports and answers no attributes, which is exactly
the host the `--runnable` filter exists for.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# A guard that turns any model import into a hard failure, so a catalogue path that grew one
# fails the test instead of quietly loading 2 GB.
NO_MODELS = """
import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args, **kwargs):
        if fullname.split('.')[0] in {'torch', 'transformers', 'bitsandbytes'}:
            raise AssertionError('model runtime imported by a catalogue path: ' + fullname)
        return None
sys.meta_path.insert(0, NoModels())
from jdewitt.cli import main
main()
"""


def invoke(*args, guard=True):
    """Run the CLI in a fresh interpreter, optionally under the no-model guard."""
    argv = [sys.executable]
    argv += ['-c', NO_MODELS] if guard else ['-m', 'jdewitt.cli']
    return subprocess.run(argv + [str(arg) for arg in args], cwd=ROOT,
                          capture_output=True, text=True)


def parser():
    from jdewitt.cli import build_parser
    return build_parser()


def _module_line(*args):
    """A command in the module form this installation runs, for synthetic claims."""
    from jdewitt.nextsteps import cli_line
    return cli_line(*args)


def torch_is_real():
    """What this interpreter's torch is: `True` only for an installation.

    Not `find_spec`: the stub on this box is a namespace with no `__init__.py`, so presence
    and usability are different questions and the whole `--runnable` filter exists because
    they were conflated.
    """
    from jdewitt.dispatch import _probe_extra
    return _probe_extra('torch')[0] is True


# ------------------------------------------------------------------ the catalogue surface


def test_every_catalogue_row_says_how_to_run_or_why_it_cannot():
    from jdewitt.dispatch import annotate_catalog
    from jdewitt.methods import method_catalog
    catalog, reach = annotate_catalog(method_catalog(), parser())
    assert reach, 'the catalogue is empty'
    for name, row in catalog['methods'].items():
        assert 'reachable_by' in row and 'needs' in row and 'refuses_when' in row, name
        assert isinstance(row['needs'], list) and isinstance(row['refuses_when'], list), name
        if row['reachable_by'] is None:
            assert row['reason'], f'{name} names no command and no reason'
            assert row['reason_code'], f'{name} has a reason with no code'
        else:
            assert row['dispatch_kind'] in {'verb', 'internal', 'script', 'module'}, name
            assert row['reaches'], f'{name} reaches nothing, so its door proves nothing'


def test_the_catalogue_reachability_derives_from_methods_and_never_edits_it():
    """The rows are `jdewitt.methods`'s; this surface adds keys and owns none of them."""
    from jdewitt.dispatch import DOORS
    from jdewitt.methods import method_catalog
    rows = method_catalog()['methods']
    # A door this module knows nothing about is not an error: it is resolved from whatever
    # the row publishes, which is how a row added in another lane is picked up unchanged.
    assert set(DOORS) <= set(rows), 'a door names a method that is not a catalogue row'


def test_runnable_is_a_subset_whose_probed_needs_are_met():
    from jdewitt.dispatch import annotate_catalog
    from jdewitt.methods import method_catalog
    _catalog, reach = annotate_catalog(method_catalog(), parser())
    for name, info in reach.items():
        if not info['runnable_now']:
            continue
        for item in info['needs']:
            if item['probed']:
                assert item['met'] is True, f'{name} is runnable with an unmet probe'
            else:
                assert item['met'] is None, f'{name} claims an unprobed need was met'
    # and the filter is not vacuous: every row whose needs include a failed probe is out
    for name, info in reach.items():
        if any(item['probed'] and item['met'] is not True for item in info['needs']):
            assert not info['runnable_now'], name
            assert info['not_runnable_because'], name


def test_a_torch_row_is_documented_but_not_runnable_on_a_hollow_torch():
    """The saga this filter exists for: `import torch` succeeds, torch is not there."""
    if torch_is_real():
        pytest.skip('this interpreter has a real torch, so the extra is not missing')
    from jdewitt.dispatch import annotate_catalog
    from jdewitt.methods import method_catalog
    _catalog, reach = annotate_catalog(method_catalog(), parser())
    directional = reach['directional']
    assert directional['reachable_by'], 'the fit row must still say how it would run'
    assert directional['status'] == 'implemented'
    assert directional['runnable_now'] is False
    assert any('torch' in why for why in directional['not_runnable_because']), \
        directional['not_runnable_because']
    # the model-free edit door is the one an agent can use on this box
    assert reach['router-prebias']['runnable_now'] is True


def test_methods_report_is_a_superset_and_runnable_filters_it():
    plain = invoke('methods')
    assert plain.returncode == 0, plain.stderr
    body = json.loads(plain.stdout)
    assert body['schema'] == 'jdewitt-methods-v1' and body['command'] == 'methods'
    assert 'edit_surface' in body and body['scope']
    narrowed = invoke('methods', '--runnable')
    assert narrowed.returncode == 0, narrowed.stderr
    filtered = json.loads(narrowed.stdout)
    assert filtered['runnable_only'] is True
    assert set(filtered['methods']) <= set(body['methods'])
    assert set(filtered['methods']) == set(filtered['runnable_here'])
    assert filtered['runnable_only'] is True and 'runnable_only' not in body
    assert set(body) <= set(filtered), 'the filtered report keeps the whole shape'
    assert len(filtered['not_runnable_here']) == len(body['methods']) - len(filtered['methods'])


# ------------------------------------------------------------------------------ the gate


def test_the_parity_gate_passes_on_this_tree():
    from jdewitt.dispatch import parity_report
    report = parity_report(parser())
    assert report['ok'] is True, json.dumps(report['failures'], indent=1)
    assert report['rows'] == len(report['reachable']) + len(report['not_reachable'])
    assert report['chain']['ok'] is True, report['chain']['failures']
    # every step of the documented chain is a verb this build ships
    from jdewitt.dispatch import command_names
    names = command_names(parser())
    for step in report['chain']['steps']:
        subcommand = step['command'].split('-m jdewitt.cli', 1)[1].split()[0]
        assert subcommand in names, (step['name'], subcommand)


def test_the_parity_document_says_whether_the_page_or_a_row_failed(capsys):
    """`ok: false` is actionable only beside WHICH half failed: a row or the documented chain."""
    from jdewitt import cli
    argv = sys.argv
    sys.argv = ['jdewitt', 'methods', '--parity']
    try:
        code = cli.main()
    finally:
        sys.argv = argv
    # `main()` returns None on success and raises SystemExit on a non-zero verdict.
    assert code in (None, 0), code
    document = json.loads(capsys.readouterr().out)
    assert document['parity']['ok'] is True, document['parity']['failures']
    assert document['parity']['chain_ok'] is True, 'the documented chain was not verified'


def test_the_gate_bites_on_a_row_with_no_door_and_no_reason():
    from jdewitt.dispatch import parity_report
    catalog = {'methods': {'fake-method': {'status': 'implemented', 'sources': ['x'],
                                           'full_model_b70_verified': False,
                                           'entrypoint': None, 'notes': ''}}}
    report = parity_report(parser(), catalog=catalog)
    assert report['ok'] is False
    codes = {failure['code'] for failure in report['failures']}
    assert 'NO_ENTRYPOINT' in codes, report['failures']
    failure = [item for item in report['failures'] if item['method'] == 'fake-method'][0]
    assert 'no entrypoint' in failure['why'], failure['why']
    assert failure['reachable_by'] is None


def test_the_gate_bites_on_a_claimed_reachable_by_that_does_not_resolve():
    from jdewitt.dispatch import parity_report
    catalog = {'methods': {'fake-method': {'status': 'implemented', 'sources': [],
                                           'full_model_b70_verified': False,
                                           'entrypoint': 'run', 'notes': '',
                                           'reachable_by': _module_line('edit',
                                                                        '--no-such-flag')}}}
    report = parity_report(parser(), catalog=catalog)
    assert report['ok'] is False
    failure = [item for item in report['failures'] if item['method'] == 'fake-method'][0]
    assert failure['code'] == 'REACHABLE_BY_DOES_NOT_RESOLVE', failure
    assert 'parser refused it' in failure['why'], failure['why']
    # the claim it could not honour is quoted in the finding, so a reader can see it
    assert failure['reachable_by'].endswith('edit --no-such-flag')


def test_the_gate_bites_on_a_claim_that_is_not_a_command_at_all():
    from jdewitt.dispatch import parity_report
    catalog = {'methods': {'fake-method': {'status': 'implemented', 'sources': [],
                                           'full_model_b70_verified': False,
                                           'entrypoint': 'run', 'notes': '',
                                           'reachable_by': 'no-such-prog --whatever'}}}
    report = parity_report(parser(), catalog=catalog)
    assert report['ok'] is False
    failure = [item for item in report['failures'] if item['method'] == 'fake-method'][0]
    assert failure['code'] == 'CLAIMED_DOOR_UNRESOLVED', failure


def test_a_family_row_is_held_to_every_door_it_publishes():
    """A mapping is not decoration: one broken verb fails the row, named by its sub-verb."""
    from jdewitt.dispatch import parity_report
    catalog = {'methods': {'family': {'status': 'implemented', 'sources': [],
                                      'full_model_b70_verified': False,
                                      'entrypoint': 'glp emit|apply|bake', 'notes': '',
                                      'reachable_by': {'emit': _module_line('glp', 'emit'),
                                                       'bake': _module_line('glp', 'bake',
                                                                            '--no-such-flag')},
                                      'needs': {'emit': 'a fitted axis', 'bake': 'a GGUF'}}}}
    report = parity_report(parser(), catalog=catalog)
    assert report['ok'] is False, 'a door the parser refuses must fail the gate'
    failure = [item for item in report['failures'] if item['method'] == 'family'][0]
    assert failure['code'] == 'REACHABLE_BY_DOES_NOT_RESOLVE', failure
    # the door that broke is named, so a reader is not left to bisect three verbs
    assert "door 'bake'" in failure['why'], failure['why']
    assert "door 'emit'" not in failure['why'], failure['why']


def test_a_family_row_whose_doors_all_resolve_stands_like_any_other_row():
    """`glp` publishes three verbs; each one parses, and the row is reachable, not special."""
    from jdewitt.dispatch import annotate_catalog, reachability
    from jdewitt.methods import method_catalog
    rows = method_catalog()['methods']
    if 'glp' not in rows:  # the row belongs to another lane; absent is not a failure here
        import pytest
        pytest.skip('this tree carries no glp row')
    reach = reachability('glp', rows['glp'], parser())
    doors = {door['name']: door for door in reach['doors']}
    assert set(doors) == {'emit', 'apply', 'bake'}, doors
    assert all(door['resolves'] for door in doors.values()), doors
    assert reach['reachable_by'] and reach['unexplained'] is False, reach['reason']
    # the row's own prose about each door survives beside the structured probe
    assert set(reach['needs_by_door']) == {'emit', 'apply', 'bake'}, reach['needs_by_door']
    catalog, _reach = annotate_catalog({'methods': {'glp': rows['glp']}}, parser())
    row = catalog['methods']['glp']
    assert {door['name'] for door in row['doors']} == {'emit', 'apply', 'bake'}, row['doors']
    assert row['needs_by_door']['bake'], 'the published need for bake was dropped'


def test_reach_selects_one_door_and_refuses_a_name_the_row_does_not_publish():
    from jdewitt.dispatch import method_report
    from jdewitt.errors import MethodDispatchRefused
    from jdewitt.methods import method_catalog
    rows = method_catalog()['methods']
    if 'glp' not in rows:
        import pytest
        pytest.skip('this tree carries no glp row')
    document, code = method_report('glp', {'methods': rows}, parser(), door='bake',
                                   dry_run=True)
    assert document['door'] == 'bake', document['door']
    assert document['reachable_by'].endswith('glp bake'), document['reachable_by']
    assert code in (0, 1), code
    # An unpublished name is refused as a DOCUMENT, like every other refusal of this verb --
    # exit 1, the same keys, and the row's real doors carried in the refusal so the remedy
    # needs no second call. It must not fall through and run a different verb of the family.
    document, code = method_report('glp', {'methods': rows}, parser(), door='no-such-verb',
                                   dry_run=True)
    refused = document['refused']
    assert code == 1, (code, refused)
    assert refused['code'] == 'METHOD_DOOR_UNKNOWN', refused
    assert document['executed'] is False and document['dispatch']['command'] is None, document
    assert {door['name'] for door in refused['doors']} == {'emit', 'apply', 'bake'}, refused
    assert refused['next'], 'a refusal still has to name a move'
    assert MethodDispatchRefused  # the class is the same envelope; imported above deliberately


def test_the_gate_bites_on_a_row_whose_entry_point_selects_nothing():
    """`entrypoint: run` is the P12 drift itself: the verb takes no method name."""
    from jdewitt.dispatch import parity_report
    catalog = {'methods': {'fake-method': {'status': 'implemented', 'sources': [],
                                           'full_model_b70_verified': False,
                                           'entrypoint': 'run', 'notes': ''}}}
    report = parity_report(parser(), catalog=catalog)
    assert report['ok'] is False
    failure = [item for item in report['failures'] if item['method'] == 'fake-method'][0]
    assert failure['code'] == 'ENTRYPOINT_NOT_METHOD_SPECIFIC', failure
    # the finding says what to do about it, so the row is fixable without reading this file
    assert 'reachable_by' in failure['why'] and 'verb' in failure['why'], failure['why']


def test_a_row_that_admits_it_is_unreachable_is_a_warning_not_a_failure():
    """`sra` is the model: an explicit refusal is not the defect, silence is."""
    from jdewitt.dispatch import parity_report
    catalog = {'methods': {'fake-refusal': {'status': 'rejected', 'sources': [],
                                            'full_model_b70_verified': False,
                                            'entrypoint': None,
                                            'notes': 'no primary source for the operator'}}}
    report = parity_report(parser(), catalog=catalog)
    assert report['ok'] is True, report['failures']
    warning = [item for item in report['warnings'] if item['method'] == 'fake-refusal'][0]
    assert warning['code'] == 'METHOD_NOT_REACHABLE'
    assert 'no primary source' in warning['why']


def test_methods_parity_mode_exits_non_zero_when_the_gate_fails(monkeypatch, capsys):
    """The gate is not advisory: a broken row in the catalogue makes the command exit 1."""
    from jdewitt import cli, methods
    broken = {'scope': 'a broken catalogue', 'edit_surface': {},
              'methods': {'fake-method': {'status': 'implemented', 'sources': [],
                                          'full_model_b70_verified': False,
                                          'entrypoint': None, 'notes': ''}}}
    monkeypatch.setattr(methods, 'method_catalog', lambda: broken)
    argv = sys.argv
    sys.argv = ['jdewitt', 'methods', '--parity']
    try:
        with pytest.raises(SystemExit) as exit_:
            cli.main()
    finally:
        sys.argv = argv
    assert exit_.value.code == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed['parity']['ok'] is False
    assert printed['parity']['failures']


# ------------------------------------------------------------------------ the dispatch verb


def run_method(*args):
    result = invoke('method', *args, guard=False)
    try:
        body = json.loads(result.stdout)
    except ValueError:  # a refusal may print its envelope on stderr instead
        body = json.loads(result.stderr) if result.stderr.strip() else None
    return result, body


def test_the_dispatch_verb_is_registered_with_a_published_contract():
    from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS
    manifest = json.loads(invoke('commands').stdout)
    row = {entry['command']: entry for entry in manifest['commands']}['method']
    assert row['schema_enforced'] is True
    assert row['schema'] == EMIT_SCHEMAS['method'] == 'method.command.json'
    assert row['schema_required'], 'the contract must name its required fields'
    assert 'method.command.json' in SCHEMAS
    flags = {flag for argument in row['arguments'] for flag in argument['flags']}
    assert {'--gguf', '--records', '--out', '--dry-run', '--require-capability'} <= flags


def test_a_row_that_names_no_command_refuses_with_a_code_and_a_next():
    result, body = run_method('sra')
    assert result.returncode == 1, result.stderr
    assert body['schema'] == 'jdewitt-method-v1' and body['command'] == 'method'
    assert body['reachable_by'] is None
    assert body['refused']['code'] == 'METHOD_NOT_REACHABLE'
    assert body['next'], 'a refusal must still hand back a move'
    assert body['refuses_when'], 'the catalogue reason must travel with the refusal'
    assert body['executed'] is False


def test_an_unknown_row_refuses_on_stderr_with_the_catalogue_as_the_fix():
    result, body = run_method('no-such-method')
    assert result.returncode == 1
    error = json.loads(result.stderr)['error']
    assert error['code'] == 'METHOD_UNKNOWN'
    assert error['command'] == 'method'


def test_a_row_that_needs_an_extra_names_it_instead_of_half_running():
    if torch_is_real():
        pytest.skip('this interpreter has a real torch, so the extra is not missing')
    result, body = run_method('directional', '--records', 'r.pt', '--out', 'a.pt')
    assert result.returncode == 1
    refused = body['refused']
    assert refused['code'] == 'METHOD_NEEDS_UNMET', refused
    assert 'torch' in refused['message']
    # the fix is an EXTERNAL step, labelled as one: an install is not a jdewitt command
    assert body['next_is_external'] is True, body
    assert 'pip install' in body['next']
    assert body['executed'] is False
    # and the door it WOULD have used is still named, so nothing is lost
    assert body['dispatch']['command'].endswith('fit --records r.pt --method mean --out a.pt')


def test_an_operand_the_door_needs_is_named_with_its_flag():
    result, body = run_method('router-prebias')
    assert result.returncode == 1
    refused = body['refused']
    assert refused['code'] == 'METHOD_OPERAND_MISSING', refused
    flags = {item['flag'] for item in body['dispatch']['unfilled']}
    assert {'--gguf', '--moe-axes', '--out'} <= flags
    assert body['next_is_template'] is True
    assert 'ART' in body['next_requires']


def test_dry_run_fills_the_door_in_and_touches_nothing(tmp_path):
    out = tmp_path / 'axis.pt'
    result, body = run_method('router-prebias', '--gguf', 'a.gguf', '--moe-axes', 'b.npz',
                              '--out', 'c.gguf', '--dry-run')
    assert result.returncode == 0, result.stderr
    assert body['dry_run'] is True and body['executed'] is False
    assert body['next'].endswith('edit --gguf a.gguf --moe-axes b.npz --out c.gguf')
    assert body['cost']['executed'] is False
    assert not out.exists()
    assert not Path('c.gguf').exists() and not (ROOT / 'c.gguf').exists()


def test_a_lab_row_runs_and_embeds_a_measured_row_not_a_promise():
    """`som` is numpy-only, so it runs here and the numbers are real."""
    result, body = run_method('som')
    if result.returncode != 0:
        pytest.skip('the parity lab is not runnable here: ' + str(body.get('refused')))
    assert body['executed'] is True
    document = body['dispatch']['document']
    assert document['fixture']['digest'], 'a number with no fixture digest floats free'
    assert document['measured_at_commit']
    row = document['methods'][0]
    assert row['method'] == 'som'
    assert isinstance(row['recovery'], (int, float))
    assert document['is_a_claim'] is False
    assert 'not a removal claim' in document['claim_limit']
    assert body['cost']['wall_seconds'] is not None
    assert body['next'].endswith('--methods som --out LAB.json')


def test_a_dry_run_on_a_blocked_row_still_shows_the_door():
    if torch_is_real():
        pytest.skip('this interpreter has a real torch')
    result, body = run_method('directional', '--records', 'r.pt', '--out', 'a.pt', '--dry-run')
    assert result.returncode == 1  # honest: the door cannot open here
    assert body['dry_run'] is True
    assert body['dispatch']['command'].endswith('fit --records r.pt --method mean --out a.pt')
    assert body['dispatch']['missing']


def test_the_capability_matrix_absence_is_a_typed_refusal_not_a_crash():
    from jdewitt.dispatch import MATRIX_RELATIVE, repo_root
    if (repo_root() / MATRIX_RELATIVE).is_file():
        pytest.skip('the capability matrix is in this tree')
    result, body = run_method('som', '--require-capability')
    assert result.returncode == 1
    error = json.loads(result.stderr)['error']
    assert error['code'] == 'CAPABILITY_MATRIX_MISSING', error
    # the same absence is reported, not hidden, when nothing was required
    plain = json.loads(invoke('method', 'som', '--dry-run').stdout)
    assert plain['capability']['present'] is False
    assert plain['capability']['code'] == 'CAPABILITY_MATRIX_MISSING'


def test_a_present_capability_matrix_is_read_and_can_gate_the_run(tmp_path):
    matrix = tmp_path / 'capability-matrix.json'
    matrix.write_text(json.dumps({'rows': [{'method': 'som', 'verified': True,
                                            'artifact': 'qwen3-4b-Q4_K_M'}]}))
    result, body = run_method('som', '--dry-run', '--require-capability', '--matrix', matrix)
    assert result.returncode == 0, (result.stderr, body)
    assert body['capability']['present'] is True
    assert body['capability']['rows_for_method'] == 1
    assert body['capability']['verified'] == [True]
    other, other_body = run_method('directional', '--dry-run', '--require-capability',
                                   '--matrix', matrix)
    assert other.returncode == 1
    assert json.loads(other.stderr)['error']['code'] == 'METHOD_UNMEASURED'


def test_the_method_contract_is_enforced_at_emit_time():
    from jdewitt.schemas import SCHEMAS, validate_against
    body = json.loads(invoke('method', 'sra').stdout)
    assert validate_against(body, SCHEMAS['method.command.json']) == []
    broken = dict(body)
    broken.pop('needs')
    assert validate_against(broken, SCHEMAS['method.command.json']), \
        'a report without the needs list must fail its own contract'


def test_every_code_this_verb_can_emit_is_explained():
    from jdewitt.errors import EXPLAINER
    for code in ('METHOD_UNKNOWN', 'METHOD_NOT_REACHABLE', 'METHOD_NEEDS_UNMET',
                 'METHOD_OPERAND_MISSING', 'METHOD_DISPATCH_FAILED', 'METHOD_UNMEASURED',
                 'METHOD_NO_DISPATCH', 'METHOD_CHAIN_DOC_UNSPLICEABLE',
                 'CAPABILITY_MATRIX_MISSING'):
        assert code in EXPLAINER, code
        assert EXPLAINER[code]['agent_action'], code


# -------------------------------------------------------------------------- the doc chain


def test_the_documented_chain_is_generated_not_typed():
    from jdewitt.dispatch import CHAIN_BEGIN, CHAIN_END, render_chain_markdown
    page = (ROOT / 'docs' / 'AGENT-FIRST.md').read_text(encoding='utf-8')
    assert CHAIN_BEGIN in page and CHAIN_END in page
    head, _, rest = page.partition(CHAIN_BEGIN)
    _block, _, tail = rest.partition(CHAIN_END)
    rendered = CHAIN_BEGIN + '\n' + render_chain_markdown() + CHAIN_END
    assert head + rendered + tail == page, (
        'docs/AGENT-FIRST.md has drifted from the manifest: re-render it with\n'
        '  python3 -m jdewitt.cli methods --chain --write-doc docs/AGENT-FIRST.md')


def test_every_step_in_the_page_resolves_against_live_parser():
    from jdewitt.dispatch import chain_report
    report = chain_report(parser())
    assert report['ok'] is True, report['failures']
    assert len(report['steps']) == 6
    for step in report['steps']:
        assert step['problems'] == [], step
        assert step['placeholders'], f'step {step["name"]} names no operand, so it fits nothing'


def test_write_doc_refuses_a_page_without_markers(tmp_path):
    page = tmp_path / 'page.md'
    page.write_text('# no markers here\n')
    from jdewitt.dispatch import write_chain_doc
    from jdewitt.errors import MethodDispatchRefused
    with pytest.raises(MethodDispatchRefused) as refused:
        write_chain_doc(page, parser())
    assert refused.value.code == 'METHOD_CHAIN_DOC_UNSPLICEABLE'
    assert page.read_text() == '# no markers here\n', 'a refusal writes nothing'


def test_both_splice_failures_share_one_registered_code(tmp_path):
    """A missing page and a marker-less page are ONE subject, and not `INPUT_ERROR`.

    `INPUT_ERROR` is published with its own remedy ("fix the operand") and eight families
    already raise it; borrowing it here would make `explain-error INPUT_ERROR` answer
    wrongly for all of them (scripts/code_registry_check.py `one_name_one_meaning`).
    """
    from jdewitt.dispatch import write_chain_doc
    from jdewitt.errors import EXPLAINER, MethodDispatchRefused
    codes = set()
    for target in (tmp_path / 'absent.md', tmp_path / 'page.md'):
        if target.name == 'page.md':
            target.write_text('# no markers here\n')
        with pytest.raises(MethodDispatchRefused) as refused:
            write_chain_doc(target, parser())
        codes.add(refused.value.code)
    assert codes == {'METHOD_CHAIN_DOC_UNSPLICEABLE'}, codes
    assert 'INPUT_ERROR' not in codes
    # registered, explained, and its remedy names what to add rather than restating the error
    row = EXPLAINER['METHOD_CHAIN_DOC_UNSPLICEABLE']
    assert row['agent_action'] and 'marker' in row['agent_action']
    from jdewitt.errors import explain_error, error_code
    assert error_code(MethodDispatchRefused('METHOD_CHAIN_DOC_UNSPLICEABLE', 'x')) \
        == 'METHOD_CHAIN_DOC_UNSPLICEABLE'
    assert explain_error('METHOD_CHAIN_DOC_UNSPLICEABLE')['agent_action'] == row['agent_action']


def test_the_chain_report_publishes_the_markers_the_refusal_names():
    """The remedy is copyable: `methods --chain` prints the two markers it splices between."""
    from jdewitt.dispatch import CHAIN_BEGIN, CHAIN_END, chain_report
    markers = chain_report(parser())['markers']
    assert markers == {'begin': CHAIN_BEGIN, 'end': CHAIN_END}
    assert 'CHAIN' in markers['begin'] and 'CHAIN' in markers['end']


def test_write_doc_is_idempotent_on_the_real_page():
    from jdewitt.dispatch import write_chain_doc
    first = write_chain_doc(ROOT / 'docs' / 'AGENT-FIRST.md', parser())
    assert first['changed'] is False, 'the committed page must already match the manifest'
    assert first['steps'] == 6


# ------------------------------------------------------------------- model-free guarantee


@pytest.mark.parametrize('argv', [
    ('methods',),
    ('methods', '--runnable'),
    ('methods', '--parity'),
    ('methods', '--chain'),
    ('method', 'sra'),
    ('method', '--help'),
    ('architectures',),
])
def test_catalogue_paths_never_import_a_model_runtime(argv):
    result = invoke(*argv)
    assert 'model runtime imported' not in (result.stderr + result.stdout), result.stderr
    assert result.returncode in (0, 1), result.stderr
