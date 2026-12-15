# SPDX-License-Identifier: AGPL-3.0-or-later
"""The capability matrix: shape, determinism, and the freshness gate that bites.

Three properties, and one of them is the reason this file exists at all. A generated
artifact is only worth more than a hand-written page if it CANNOT rot, so the tests
that matter are the ones that make the gate fail on purpose: a changed help string, a
verb added to the parser, a stale page, a host whose extra is missing. Each of those
mutates the tree in memory and asserts the verdict turns red.

The other two are what a reader is told to trust: every row carries the fields the
matrix promises (`id`, `summary`, `command`, `operates_on`, `artifact_in`,
`artifact_out`, `needs`, `usable_now`, `limitation`, `evidence`), and two builds of the
same tree are byte-identical. Nothing here imports a model, opens a device or starts a
server: the matrix describes the surface, not a run.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / 'jdewitt' / 'assets' / 'capability-matrix.json'
DOC = ROOT / 'docs' / 'CAPABILITIES.md'


def load_module():
    """`scripts/capability_matrix_check.py` as a module, imported once."""
    if 'capability_matrix_check' in sys.modules:
        return sys.modules['capability_matrix_check']
    spec = importlib.util.spec_from_file_location(
        'capability_matrix_check', ROOT / 'scripts' / 'capability_matrix_check.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['capability_matrix_check'] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def matrix_module():
    return load_module()


@pytest.fixture(scope='module')
def committed(matrix_module):
    return json.loads(MATRIX.read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def environment(committed):
    """The environment the committed file records, so a build in a test is host-independent."""
    return committed['environment']


@pytest.fixture(scope='module')
def rebuilt(matrix_module, environment):
    return matrix_module.build(environment)


ROW_FIELDS = {
    'id': str, 'surface': str, 'intent': str, 'summary': str, 'command': str,
    'operates_on': list, 'artifact_in': list, 'artifact_out': list, 'needs': list,
    'usable_now': bool, 'uses_missing': list, 'limitation': str, 'evidence': list,
    'documented_in': list,
}
SURFACES = {'cli', 'method', 'script', 'architecture'}
NEED_PREFIXES = ('extra:', 'module:', 'script:', 'device:', 'external:')
# `uses_missing` may also carry a status: a method the catalog rejects is unusable by
# construction, not by install, and the entry it carries says so.
MISSING_PREFIXES = NEED_PREFIXES + ('status:',)


# ---------------------------------------------------------------- shape
def test_every_row_carries_the_promised_fields(committed):
    assert committed['schema'] == 'capability-matrix/1'
    for row in committed['rows']:
        for field, kind in ROW_FIELDS.items():
            assert field in row, f'{row.get("id")} has no {field}'
            assert isinstance(row[field], kind), f'{row["id"]}.{field} is {type(row[field])}'
        assert row['surface'] in SURFACES
        assert row['operates_on'], f'{row["id"]} operates on nothing'
        assert row['evidence'], f'{row["id"]} names no evidence'
        assert row['limitation'], f'{row["id"]} names no limitation'


def test_ids_are_unique_and_sorted_by_reading_order(committed, matrix_module):
    ids = [row['id'] for row in committed['rows']]
    assert len(ids) == len(set(ids))
    order = [(matrix_module.INTENT_ORDER.get(row['intent'], 99),
              matrix_module.SURFACE_ORDER[row['surface']], row['id'])
             for row in committed['rows']]
    assert order == sorted(order), 'rows are not in the order the page renders them'


def test_needs_use_the_declared_vocabulary(committed, matrix_module):
    declared = set(matrix_module.declared_extras())
    for row in committed['rows']:
        for need in row['needs']:
            assert need.startswith(NEED_PREFIXES), f'{row["id"]}: {need}'
            if need.startswith('extra:'):
                assert need.split(':', 1)[1] in declared, f'{row["id"]}: {need}'
        for need in row.get('needs_when_path_taken') or []:
            assert need.startswith('module:'), f'{row["id"]}: {need}'
            assert need not in row['needs'], f'{row["id"]}: {need} is a need, not a may'


def test_usable_now_and_uses_missing_agree(committed):
    for row in committed['rows']:
        assert bool(row['uses_missing']) is not row['usable_now'], (
            f'{row["id"]}: usable_now={row["usable_now"]} with missing={row["uses_missing"]}'
        )
        for need in row['uses_missing']:
            assert need.startswith(MISSING_PREFIXES), f'{row["id"]}: {need}'
            if not need.startswith('status:'):
                assert need in row['needs'], (
                    f'{row["id"]}: {need} is missing but not needed')


def test_no_capability_is_silently_omitted(committed):
    """A row whose extra is absent is unusable and NAMES the extra. It is never dropped."""
    state = committed['environment']['extras']
    for row in committed['rows']:
        extras = [need for need in row['needs'] if need.startswith('extra:')]
        if not any(state.get(extra.split(':', 1)[1]) != 'present' for extra in extras):
            continue
        assert not row['usable_now'], f'{row["id"]} claims usable with a missing extra'
        assert any(need.startswith('extra:') for need in row['uses_missing']), (
            f'{row["id"]} is unusable but does not name the extra')


def test_a_row_needing_an_absent_script_or_binary_says_so(committed):
    """The same rule for the other three kinds of need: script, device, binary."""
    binaries = committed['environment']['binaries']
    for row in committed['rows']:
        for need in row['needs']:
            if need.startswith('external:'):
                present = binaries.get(need.split(':', 1)[1], False)
                assert row['usable_now'] is present, (
                    f'{row["id"]}: {need} present={present} but usable_now='
                    f'{row["usable_now"]}')
            if need.startswith('script:'):
                assert (ROOT / need.split(':', 1)[1]).is_file()
                assert row['usable_now'] is True


def test_every_parsed_verb_has_a_row(matrix_module, committed):
    manifest = matrix_module.commands_manifest()
    verbs = {row['command'] for row in manifest['commands']}
    rows = {row['command'].replace('python -m jdewitt.cli ', '')
            for row in committed['rows'] if row['surface'] == 'cli'}
    assert verbs == rows
    for row in committed['rows']:
        if row['surface'] != 'cli':
            continue
        assert row['intent'] in matrix_module.INTENT_ORDER
        assert row['dispatch'] in ('branch', 'implicit')
        if row['dispatch'] == 'branch':
            assert row['handler_modules'], f'{row["id"]} dispatches to no module'


def test_the_evaluate_lane_is_reported_as_implicit(committed):
    """The verb the parser declares and no branch names is the one the gate must catch."""
    implicit = (committed['surfaces'] or {}).get('implicit_dispatch')
    for name in implicit:
        row = next(row for row in committed['rows']
                   if row['id'] == f'cmd:{name}')
        assert row['dispatch'] == 'implicit'
        assert 'no branch' in row['limitation']


def test_summary_counts_match_the_rows(committed):
    summary, rows = committed['summary'], committed['rows']
    assert summary['rows'] == len(rows)
    assert summary['usable_now'] == sum(1 for row in rows if row['usable_now'])
    assert summary['not_usable_now'] == sum(1 for row in rows if not row['usable_now'])
    assert summary['by_surface'] == {surface: sum(1 for row in rows
                                                 if row['surface'] == surface)
                                     for surface in {row['surface'] for row in rows}}
    assert summary['by_intent'] == {intent: sum(1 for row in rows if row['intent'] == intent)
                                    for intent in {row['intent'] for row in rows}}
    assert sum(summary['by_intent'].values()) == len(rows)


# ---------------------------------------------------------------- determinism
def test_two_builds_of_one_tree_are_identical(matrix_module, environment, rebuilt):
    again = matrix_module.build(environment)
    assert matrix_module.dumps(rebuilt) == matrix_module.dumps(again)


def test_output_is_sorted_and_ends_with_one_newline(matrix_module, rebuilt):
    dumped = matrix_module.dumps(rebuilt)
    assert dumped.endswith('}\n') and not dumped.endswith('\n\n')
    assert json.loads(dumped) == rebuilt
    keys = list(json.loads(dumped))
    assert keys == sorted(keys), 'top-level keys are not sorted'


def test_usable_now_follows_the_recorded_environment(matrix_module, rebuilt):
    """Flip one module to absent and every row that needs it turns unusable."""
    for row in rebuilt['rows']:
        modules = [need.split(':', 1)[1] for need in row['needs']
                   if need.startswith('module:')]
        if not modules:
            continue
        broken = json.loads(json.dumps(rebuilt['environment']))
        broken['modules'][modules[0]] = False
        flipped = matrix_module.build(broken)
        rows = {row['id']: row for row in flipped['rows']}
        assert not rows[row['id']]['usable_now'], (
            f'{row["id"]} stays usable with {modules[0]} absent')
        assert f'module:{modules[0]}' in rows[row['id']]['uses_missing']
        break


def test_subverb_intents_name_real_subverbs(matrix_module, committed):
    """A table entry that outlives its sub-verb is a capability the parser does not have."""
    parser = None
    for (command, sub), intent in matrix_module.INTENT_BY_SUBCOMMAND.items():
        assert intent in matrix_module.INTENT_ORDER
        if parser is None:
            from jdewitt.cli import build_parser
            parser = build_parser()
        assert sub in matrix_module.leaf_subcommands(parser, command), (
            f'{command} {sub} is not a sub-verb of {command}')
        row = next(row for row in committed['rows'] if row['id'] == f'cmd:{command}')
        recorded = {entry['intent'] for entry in row['subcommand_intents']}
        assert row['intent'] in recorded, (
            f'{command} is filed under {row["intent"]}, which no sub-verb carries')
        assert recorded == {entry for (name, _sub), entry in
                            matrix_module.INTENT_BY_SUBCOMMAND.items() if name == command}


def test_a_family_whose_subverbs_share_one_intent_is_not_recorded(matrix_module, committed):
    """`plan write|check|show|stack` is one capability statement; only a split file is."""
    recorded = {row['id'] for row in committed['rows'] if row.get('subcommand_intents')}
    for command in recorded:
        intents = {entry['intent'] for entry in
                   next(row for row in committed['rows'] if row['id'] == command)
                   ['subcommand_intents']}
        assert len(intents) > 1, f'{command} records one intent for every sub-verb'


def test_the_gate_bites_on_a_subverb_that_does_not_exist(matrix_module, committed,
                                                        monkeypatch):
    """Delete a sub-verb from the parser and the classification must fail, not drift."""
    table = dict(matrix_module.INTENT_BY_SUBCOMMAND)
    table[('glp', 'no-such-verb')] = 'measure'
    monkeypatch.setattr(matrix_module, 'INTENT_BY_SUBCOMMAND', table)
    verdict = matrix_module.check(environment=committed['environment'])
    assert not verdict['ok']
    assert any(failure.startswith('subcommand_intent_coverage')
               for failure in verdict['failures'])


# ---------------------------------------------------------------- the gate
def test_the_committed_artifacts_are_fresh(matrix_module, committed):
    verdict = matrix_module.check(environment=committed['environment'])
    assert verdict['ok'], verdict['failures']
    failing = [check for check in verdict['checks'] if not check['ok']]
    assert failing == []
    names = {check['check'] for check in verdict['checks']}
    for required in ('matrix_present', 'matrix_fresh', 'matrix_self_consistent',
                     'doc_fresh', 'command_coverage', 'intent_coverage',
                     'subcommand_intent_coverage', 'path_argument_coverage',
                     'row_evidence', 'dispatch_coverage'):
        assert required in names


def test_the_gate_bites_on_a_changed_help_string(matrix_module, committed, monkeypatch):
    """The failure this whole file exists for: the tree moves, the artifact does not."""
    manifest = matrix_module.commands_manifest()
    target = next(row for row in manifest['commands'] if row['command'] == 'edit')
    # the summary is the help, cut at a word boundary: a change after the cut is
    # invisible, so this rewrites the part an agent actually reads
    target['help'] = 'Regenerated: ' + target['help']
    monkeypatch.setattr(matrix_module, 'commands_manifest', lambda: manifest)
    verdict = matrix_module.check(environment=committed['environment'])
    assert not verdict['ok']
    assert any(failure.startswith('matrix_fresh') for failure in verdict['failures'])


def test_a_deferred_import_in_a_called_module_is_not_invisible(matrix_module, committed):
    """`capture` pays for jinja2 in `chat.render_chat`, and the row has to say so.

    `capture.py` does `from .chat import render_chat` at module scope and calls it, so no
    jinja2 import lives in any function body in `capture.py`; `chat.render_chat` imports
    `jinja2.exceptions` itself. Reading only the dispatching module's own bodies reported
    the dependency NOWHERE -- not as a need, not as a may -- which is the worst possible
    answer here, because an agent that trusts it installs torch/transformers and hits
    ModuleNotFoundError at the one command that renders a refusal.
    """
    modules = matrix_module.repo_modules()
    reached = matrix_module.lazy_imports('capture', modules)
    assert 'jinja2' in matrix_module.lazy_imports('chat', modules)
    assert 'jinja2' in reached
    row = next(row for row in committed['rows'] if row['id'] == 'cmd:capture')
    assert 'module:jinja2' in row['needs_when_path_taken']
    # deferred, not import-time: the module imports cleanly without jinja2 installed
    assert 'module:jinja2' not in row['needs']


def test_the_gate_bites_when_a_called_module_is_not_followed(matrix_module, committed,
                                                             monkeypatch):
    """The pre-fix scan -- own function bodies only -- must make the freshness gate red.

    Blanking the import bindings removes call resolution and nothing else, which is exactly
    the shape of the defect: `cmd:capture` silently loses a dependency while every other
    check stays green. The caches are process-wide, so they are cleared on both sides of
    the patch or the assertion would read the fixed answer from the cache.
    """
    caches = (matrix_module.LAZY_CACHE, matrix_module.FUNCTION_CACHE,
              matrix_module.DEFINED_CACHE)

    def clear():
        for cache in caches:
            cache.clear()

    clear()
    monkeypatch.setattr(matrix_module, '_bindings', lambda node_or_body, modules: {})
    try:
        verdict = matrix_module.check(environment=committed['environment'])
        broken = matrix_module.build(committed['environment'])
    finally:
        clear()
    assert not verdict['ok']
    fresh = [failure for failure in verdict['failures']
             if failure.startswith('matrix_fresh')]
    assert fresh, verdict['failures']
    assert 'needs_when_path_taken' in fresh[0]
    row = next(row for row in broken['rows'] if row['id'] == 'cmd:capture')
    assert 'module:jinja2' not in row['needs_when_path_taken']


def test_the_gate_bites_on_a_verb_the_matrix_has_never_seen(matrix_module, committed,
                                                           monkeypatch):
    """A new verb without a row is a capability nobody can enumerate: it must fail."""
    manifest = matrix_module.commands_manifest()
    manifest['commands'].append({
        'command': 'brand-new-verb', 'help': 'A verb the matrix has never seen',
        'arguments': [], 'schema_enforced': False, 'schema': None})
    monkeypatch.setattr(matrix_module, 'commands_manifest', lambda: manifest)
    verdict = matrix_module.check(environment=committed['environment'])
    assert not verdict['ok']
    assert any(failure.startswith('matrix_fresh') for failure in verdict['failures'])


def test_the_gate_bites_on_a_stale_page(matrix_module, committed, tmp_path):
    matrix = tmp_path / 'capability-matrix.json'
    matrix.write_text(matrix_module.dumps(committed), encoding='utf-8')
    doc = tmp_path / 'CAPABILITIES.md'
    doc.write_text(DOC.read_text(encoding='utf-8') + '\na line nobody regenerated\n',
                   encoding='utf-8')
    verdict = matrix_module.check(matrix, doc, environment=committed['environment'])
    assert not verdict['ok']
    assert any(failure.startswith('doc_fresh') for failure in verdict['failures'])


def test_the_gate_bites_on_a_stale_matrix(matrix_module, committed, tmp_path):
    matrix = tmp_path / 'capability-matrix.json'
    stale = json.loads(json.dumps(committed))
    stale['rows'][0]['limitation'] = 'a limitation nobody regenerated'
    matrix.write_text(matrix_module.dumps(stale), encoding='utf-8')
    doc = tmp_path / 'CAPABILITIES.md'
    doc.write_text(matrix_module.render_doc(stale), encoding='utf-8')
    verdict = matrix_module.check(matrix, doc, environment=committed['environment'])
    assert not verdict['ok']
    assert any(failure.startswith('matrix_fresh') for failure in verdict['failures'])


def test_the_gate_reports_a_drifting_environment_without_failing(matrix_module, committed):
    """A host with different extras must not turn the gate red -- it must say so.

    This pins the regression the merged tree found: `limitation` and `summary.usable_now`
    were part of the compared document, so a `--check` on any interpreter other than the
    one that ran `--write` reported a stale matrix. The tree did not move; the host did.
    Every module absent and every extra absent is the widest form of that difference.
    """
    other = json.loads(json.dumps(committed['environment']))
    other['python'] = '0.0.0'
    other['modules'] = {name: False for name in other['modules']}
    other['extras'] = {name: 'absent' for name in other['extras']}
    other['binaries'] = {name: False for name in other['binaries']}
    verdict = matrix_module.check(environment=other)
    assert verdict['ok'], verdict['failures']
    drift = next(check for check in verdict['checks']
                 if check['check'] == 'environment_drift')
    assert '0.0.0' in drift['detail']


def test_a_host_with_nothing_installed_still_reads_the_same_matrix(matrix_module,
                                                                 committed):
    """The tree-derived document is identical on an empty host; only the verdicts move."""
    empty = json.loads(json.dumps(committed['environment']))
    empty['modules'] = {name: False for name in empty['modules']}
    empty['extras'] = {name: 'absent' for name in empty['extras']}
    empty['binaries'] = {name: False for name in empty['binaries']}
    stripped_written = matrix_module.strip_environment(committed)
    stripped_empty = matrix_module.strip_environment(matrix_module.build(empty))
    assert matrix_module.first_difference(stripped_empty, stripped_written) is None


# ---------------------------------------------------------------- the page
def test_the_page_is_rendered_from_the_json(matrix_module, committed):
    assert DOC.read_text(encoding='utf-8') == matrix_module.render_doc(committed)


def test_the_page_names_every_row_and_no_hand_typed_total(matrix_module, committed):
    text = DOC.read_text(encoding='utf-8')
    for row in committed['rows']:
        label = (row['command'].replace('python -m jdewitt.cli ', '')
                 if row['surface'] == 'cli' else row['id'].split(':', 1)[1])
        assert f'`{label}`' in text, f'{row["id"]} is not on the page'
    summary = committed['summary']
    assert f'{summary["rows"]} capabilities' in text
    assert f'{summary["usable_now"]} of them run on this interpreter' in text
    for intent, count in summary['by_intent'].items():
        assert f'{count} row' in text


def test_the_page_states_the_buried_groups_rather_than_omitting_them(matrix_module,
                                                                     committed):
    text = DOC.read_text(encoding='utf-8')
    assert 'the buried half' in text
    for status in (committed['surfaces']['method_status']):
        assert status in text
    for script in committed['surfaces']['scripts_only']:
        assert script in text
    for name in committed['surfaces']['implicit_dispatch']:
        assert f'`{name}`' in text
