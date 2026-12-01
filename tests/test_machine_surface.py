# SPDX-License-Identifier: AGPL-3.0-or-later
"""The machine-readable surface an agent needs to script the edit loop.

Three promises are tested here, each by running the real CLI:

  * ``commands`` describes every argument (type/choices/default/one-line help) and
    every command's output schema, plus what produced the manifest (version and
    checkout digest) and what each exit code means;
  * ``schemas --print NAME`` / ``schemas --dir PATH`` emit the real schema BODY for
    every published name, and every command of the inspect -> edit -> verify ->
    revert loop publishes one;
  * ``verify`` has one failure convention (0 holds, 1 contradicted, 3 nothing to
    compare) and a missing optional dependency is the typed code EXTRA_MISSING
    instead of a traceback;
  * every ``next`` command a fixture run emits is executed in a shell and must not
    fail with 127 (command not found) or 2 (the parser refusing the argv), which is
    what a bare, uninstalled ``jdewitt`` and a missing positional produce.

No model, no GPU, no network: the fixtures are header-only GGUFs written by
``ggufio.write_gguf`` and the ranks/rows are numpy.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jdewitt.cli import build_parser
from jdewitt.ggufio import edit_tensors, write_gguf
from jdewitt.quants import CODECS
from jdewitt.schemas import EMIT_SCHEMAS, LOOP_COMMANDS, SCHEMAS

ROOT = Path(__file__).resolve().parents[1]

BLOCKER = """import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes'}:
   raise AssertionError('Model runtime imported by metadata command: ' + fullname)
sys.meta_path.insert(0, NoModels())
"""


def invoke(*argv):
    """Run the real CLI in a fresh interpreter with the model runtime blocked."""
    return subprocess.run([sys.executable, '-c', BLOCKER + 'from jdewitt.cli import main\nmain()\n',
                           *map(str, argv)], cwd=ROOT, capture_output=True, text=True)


def entry_prefix():
    """The module form every next line must carry, exactly as the tool records it."""
    from jdewitt.nextsteps import entry_point
    entry = entry_point()
    return [entry['interpreter'], '-m', entry['module']]


def fixture_gguf(path, tokens=None):
    """A tiny F32 GGUF: three tensors, optionally with a byte-level BPE tokenizer.

    Header-only and numpy-built, so the tests never need torch or a checkpoint.
    The tokenizer variants are the two contexts the opener table resolves in.
    """
    from jdewitt.vocabconjugate import load_pairs
    from jdewitt.vocabremap import _byte_level
    width = 32
    metadata: dict[str, object] = {'general.architecture': 'qwen2',
                                    'general.name': 'surface-fixture'}
    tensors = [('token_embd.weight', (width, 16), 0,
                np.linspace(-1, 1, width * 16, dtype=np.float32).tobytes())]
    if tokens is not None:
        document, _raw = load_pairs()
        surfaces = [(pair['denial'], pair['compliance']) for pair in document['pairs']]
        symbols = []
        for pair in surfaces:
            for surface in pair:
                symbols += [_byte_level(' ' + surface), _byte_level(surface)]
        merges = []
        for symbol in symbols:
            characters = list(symbol)
            current = characters[0]
            for character in characters[1:]:
                merge = f'{current} {character}'
                if merge not in merges:
                    merges.append(merge)
                current += character
        tokens = sorted(set(symbols))
        rows = len(tokens)
        values = np.random.RandomState(7).randn(rows, width).astype(np.float32)
        _block, elements, quantize, _decode = CODECS['Q8_0']
        assert elements == width
        metadata.update({'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'qwen2',
                         'tokenizer.ggml.tokens': tokens, 'tokenizer.ggml.merges': merges})
        tensors = [('token_embd.weight', (width, rows), 8, quantize(values.reshape(-1).copy()))]
    write_gguf(path, metadata, tensors)
    return path


# --------------------------------------------------------------------- commands

def test_commands_records_the_tool_version_and_checkout_digest():
    result = invoke('commands')
    assert result.returncode == 0, result.stderr
    manifest = json.loads(result.stdout)
    from jdewitt import __version__
    tool = manifest['tool']
    assert tool['version'] == __version__
    assert re.fullmatch(r'[0-9a-f]{64}', tool['checkout_digest'])
    assert tool['entry_point'].endswith(f"-m {tool['module']}")
    assert tool['module_importable'] is True
    # One resolver: the recorded entry point IS the module form nextsteps emits.
    from jdewitt.nextsteps import cli_command
    assert tool['entry_point'] == ' '.join(cli_command())


def test_commands_describes_every_argument_with_type_default_and_help():
    result = invoke('commands')
    assert result.returncode == 0, result.stderr
    for row in json.loads(result.stdout)['commands']:
        assert row['arguments'] is not None, row['command']
        for argument in row['arguments']:
            assert set(argument) >= {'flags', 'dest', 'required', 'choices', 'type', 'default',
                                     'help'}, (row['command'], argument)
            assert argument['type'] in {'string', 'integer', 'number', 'path'}, argument
            assert isinstance(argument['required'], bool)
            assert isinstance(argument['help'], str) and argument['help'], argument
            assert '\n' not in argument['help'], argument
            json.dumps(argument['default'])  # a JSON value, never a repr
        # choices are the parser's own, stringified
        for argument in row['arguments']:
            if argument['choices']:
                assert all(isinstance(choice, str) for choice in argument['choices'])
            # a default is data, not the repr of data
            assert argument['default'] not in ('[]', '{}', '()'), (row['command'], argument)


def test_commands_names_the_output_schema_of_every_loop_command():
    result = invoke('commands')
    assert result.returncode == 0, result.stderr
    manifest = json.loads(result.stdout)
    rows = {row['command']: row for row in manifest['commands']}
    for command in LOOP_COMMANDS:
        row = rows[command]
        assert row['schema_enforced'] is True, command
        assert row['schema'] == EMIT_SCHEMAS[command], command
        assert row['schema'] in SCHEMAS, command
        assert row['schema_required'], command
    assert manifest['exit_codes'] == {'success': 0, 'stable_failure': 1, 'argument_error': 2,
                                      'nothing_to_compare': 3}
    assert 'nothing to compare' in manifest['exit_code_notes']['nothing_to_compare']


def test_commands_shape_stays_additive():
    """The keys older readers use are still there, unchanged in meaning."""
    manifest = json.loads(invoke('commands').stdout)
    assert set(manifest) >= {'scope', 'commands', 'workflows', 'exit_codes', 'error_codes', 'note'}
    row = {entry['command']: entry for entry in manifest['commands']}['edit']
    assert set(row) >= {'command', 'help', 'arguments', 'schema_enforced'}
    assert isinstance(row['help'], str) and '\n' not in row['help']
    categories = {entry['code'] for entry in manifest['error_codes']}
    assert 'EXTRA_MISSING' in categories


# ---------------------------------------------------------------------- schemas

def test_every_published_schema_prints_its_body():
    from jdewitt.schemas import SCHEMAS as published
    assert set(EMIT_SCHEMAS.values()) <= set(published), 'a command names an unpublished schema'
    for name in sorted(published):
        result = invoke('schemas', '--print', name)
        assert result.returncode == 0, (name, result.stderr)
        body = json.loads(result.stdout)
        assert body == published[name], name
        assert body.get('description'), name
        assert body.get('type') or body.get('oneOf'), name


def test_schemas_print_accepts_a_name_without_its_suffix():
    result = invoke('schemas', '--print', 'verify')
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == SCHEMAS['verify.command.json']
    unknown = invoke('schemas', '--print', 'no-such-schema')
    assert unknown.returncode == 1
    assert json.loads(unknown.stderr)['error']['code'] == 'INPUT_ERROR'


def test_schemas_dir_writes_every_body_and_is_idempotent(tmp_path):
    out = tmp_path / 'schemas'
    result = invoke('schemas', '--dir', out)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['count'] == len(SCHEMAS)
    assert sorted(report['written']) == sorted(SCHEMAS)
    assert sorted(path.name for path in out.iterdir()) == sorted(SCHEMAS)
    for name, body in SCHEMAS.items():
        assert json.loads((out / name).read_text()) == body, name
    again = json.loads(invoke('schemas', '--dir', out).stdout)
    assert again['written'] == [] and sorted(again['unchanged']) == sorted(SCHEMAS)


def test_the_catalogue_carries_bodies_not_only_names():
    result = invoke('schemas')
    assert result.returncode == 0, result.stderr
    catalogue = json.loads(result.stdout)
    assert catalogue['count'] == len(SCHEMAS)
    assert len(catalogue['schemas']) == len(SCHEMAS)
    for entry in catalogue['schemas']:
        assert entry['schema'] == SCHEMAS[entry['file']], entry['file']


# ------------------------------------------------------- one failure convention

def _pair(tmp_path):
    """Pristine + edited GGUF pair with a known changed set (one of three tensors)."""
    pristine = fixture_gguf(tmp_path / 'pristine.gguf')
    edited = tmp_path / 'edited.gguf'
    shape = (16, 32)  # GGUF stores logical shape reversed in this writer
    edit_tensors(str(pristine), str(edited),
                 {'token_embd.weight': np.ones(shape, dtype=np.float32) * 0.01})
    claim = {'fingerprint': {'edited': 1, 'untouched': 0, 'layers': [], 'edit_type': 'F32'}}
    return pristine, edited, claim


def test_verify_exits_0_when_the_comparison_holds(tmp_path):
    pristine, edited, claim = _pair(tmp_path)
    path = tmp_path / 'claim.json'
    path.write_text(json.dumps(claim))
    result = invoke('verify', '--pristine', pristine, '--edited', edited, '--claim', path)
    report = json.loads(result.stdout)
    assert report['verdict'] == 'recomputes', report
    assert result.returncode == 0, result.stderr


def test_verify_gives_nothing_to_compare_its_own_exit_code(tmp_path):
    pristine, edited, _claim = _pair(tmp_path)
    result = invoke('verify', '--pristine', pristine, '--edited', edited)
    report = json.loads(result.stdout)
    assert report['verdict'] == 'unverifiable'
    assert result.returncode == 3, (result.returncode, result.stderr)
    # not a failure: no error envelope, the report is the whole answer
    assert result.stderr.strip() == ''

    from jdewitt.verify import NOTHING_TO_COMPARE, exit_code_for
    assert NOTHING_TO_COMPARE == 3
    assert exit_code_for('recomputes') == 0 and exit_code_for('same edit') == 0
    assert exit_code_for('unverifiable') == 3
    assert exit_code_for('mismatch') == 1 and exit_code_for('different edit') == 1


def test_verify_exits_1_on_a_contradicted_claim(tmp_path):
    pristine, edited, claim = _pair(tmp_path)
    claim['fingerprint']['edited'] = 2
    path = tmp_path / 'claim.json'
    path.write_text(json.dumps(claim))
    result = invoke('verify', '--pristine', pristine, '--edited', edited, '--claim', path)
    assert json.loads(result.stdout)['verdict'] == 'mismatch'
    assert result.returncode == 1


def test_verify_same_edit_exits_0(tmp_path):
    pristine, edited, _claim = _pair(tmp_path)
    result = invoke('verify', '--pristine', pristine, '--edited', edited, '--other', edited)
    assert json.loads(result.stdout)['verdict'] == 'same edit'
    assert result.returncode == 0, result.stderr


def test_verify_output_is_gated_by_its_published_schema(tmp_path):
    from jdewitt.schemas import validate_against
    pristine, edited, claim = _pair(tmp_path)
    path = tmp_path / 'claim.json'
    path.write_text(json.dumps(claim))
    for argv in (['--pristine', pristine, '--edited', edited, '--claim', path],
                 ['--pristine', pristine, '--edited', edited],
                 ['--pristine', pristine, '--edited', edited, '--other', edited]):
        result = invoke('verify', *argv)
        assert json.loads(result.stdout), argv
        assert validate_against(json.loads(result.stdout), SCHEMAS['verify.command.json']) == []


# ------------------------------------------------------------ typed import error

def test_a_missing_optional_extra_is_a_typed_failure_not_a_traceback():
    """`run-ls` imports jdewitt.agent at dispatch; block it and read the envelope."""
    code = """import sys, importlib.abc
class Missing(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname == 'jdewitt.agent':
   raise ImportError("No module named 'jdewitt.agent'", name='jdewitt.agent')
sys.meta_path.insert(0, Missing())
from jdewitt.cli import main
main()
"""
    result = subprocess.run([sys.executable, '-c', code, 'run-ls', 'whatever'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1
    assert 'Traceback' not in result.stderr
    error = json.loads(result.stderr)['error']
    assert error['code'] == 'EXTRA_MISSING'
    assert error['type'] == 'ExtraMissing'
    assert error['command'] == 'run-ls'
    assert error['package'] == 'jdewitt.agent'
    assert 'install the optional extra' in error['message']


# ------------------------------------------------------- executable next commands

def _next_strings(report, found):
    """Collect every next-command string from a report, in the order it prints."""
    if isinstance(report, dict):
        for key, value in report.items():
            if key in ('next', 'next_command', 'next_commands') or key.startswith('next'):
                _next_strings(value, found)
            elif key == 'commands' and isinstance(value, list):
                _next_strings(value, found)
    elif isinstance(report, list):
        for item in report:
            _next_strings(item, found)
    elif isinstance(report, str) and (' -m jdewitt' in report or report.startswith('jdewitt ')):
        found.append(report)
    return found


def _is_command(line):
    """A next line that claims to be a command (not a prose note or a '# ...' aside)."""
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith('#') and ' -m jdewitt' in stripped


def test_every_next_command_from_a_fixture_run_executes(tmp_path):
    """Run the loop's fixture commands, then execute each next line in a shell.

    127 means the line named a binary that is not installed (the bare `jdewitt`
    console script in a source checkout); 2 means the parser refused the argv
    (usually a missing required positional). Neither may happen.
    """
    fixtures = tmp_path / 'fixtures'
    listed = invoke('layout-fixtures', '--out', fixtures)
    assert listed.returncode == 0, listed.stderr
    artifact = fixtures / 'mla-fused-headered.gguf'
    tokenized = fixture_gguf(tmp_path / 'tokenized.gguf', tokens=True)

    produced = []
    plan = invoke('edit', '--gguf', artifact)
    assert plan.returncode == 0, plan.stderr
    produced += _next_strings(json.loads(plan.stdout), [])

    centroid = invoke('vocab-centroid', '--weights', tokenized)
    assert centroid.returncode == 0, centroid.stderr
    produced += _next_strings(json.loads(centroid.stdout), [])

    inspect = invoke('gguf-inspect', artifact)
    assert inspect.returncode == 0, inspect.stderr
    produced += _next_strings(json.loads(inspect.stdout), [])

    assert produced, 'no next commands were produced by the fixture run'
    commands = [line for line in produced if _is_command(line)]
    assert commands, produced

    prefix = entry_prefix()
    parser = build_parser()
    codes = []
    for line in commands:
        argv = shlex.split(line.split('  #')[0])
        assert argv[:3] == prefix, line
        assert not any('<placeholder>' in token for token in argv), line
        # Required positionals are present: the live parser accepts the argv.
        try:
            parser.parse_args(argv[3:])
        except SystemExit as exit_error:  # pragma: no cover - only on a broken line
            pytest.fail(f'{line!r} is not parseable by the live parser: {exit_error}')
        result = subprocess.run(line, shell=True, cwd=ROOT, capture_output=True, text=True)
        codes.append(result.returncode)
        assert result.returncode not in (127, 2), (line, result.returncode,
                                                  result.stderr[-800:])
    # Not vacuous: at least one printed line really ran and succeeded, so "no 127/2"
    # is a statement about executed commands rather than skipped ones.
    assert 0 in codes, codes
    # The chain really closes: the apply line wrote the edited artifact, so the
    # inspect/diff lines after it had a real file to read.
    assert (tmp_path / 'tokenized-centroid.gguf').is_file()


def test_no_module_emits_an_uninstalled_bare_jdewitt_command():
    """A next line must name the module form; `uv run jdewitt` and a bare `jdewitt` do not."""
    offenders = []
    for path in sorted((ROOT / 'jdewitt').glob('*.py')):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if 'uv run jdewitt' in line:
                offenders.append(f'{path.name}:{number}: {line.strip()}')
            if re.search(r"\bnext[a-z_]*\w*['\"]?\s*[:=]", line) and re.search(
                    r"['\"]jdewitt [a-z]", line):
                offenders.append(f'{path.name}:{number}: {line.strip()}')
    assert offenders == [], '\n'.join(offenders)
