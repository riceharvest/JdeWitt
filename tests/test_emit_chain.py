# SPDX-License-Identifier: AGPL-3.0-or-later
"""A destructive undo may not be advertised as the next step.

The defect this pins passed every shape check in the tree. `edit --conditional-spec
--apply` wrote a correct artifact, then exited 1 over its own record (`next` was a LIST),
and the same assignment had the gguf-revert command sitting in the forward chain beside
gguf-inspect. The list was caught by the schema; the revert was caught by nothing,
because "this string is a destructive undo" is not a shape. It is a rule about what the
chain MEANS, so it lives in schemas.enforce, where every command's document passes.

The document used here is a REAL one: the conditional apply is run once against the
committed fixture, and the negatives are that record with the revert moved into the
chain. A hand-built record would have drifted out of the schema within a round (it
already had when this test was first written: eight required fields were missing).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from jdewitt.schemas import _chain_problems, enforce

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'verification' / 'conditional-gate' / 'fixture-2layer-f16.gguf'


@pytest.fixture(scope='module')
def record(tmp_path_factory):
    """One real conditional apply, and the document it printed."""
    if not FIXTURE.is_file():
        pytest.skip(f'{FIXTURE} is not in this clone')
    work = tmp_path_factory.mktemp('chain')
    artifact = work / 'm.gguf'
    shutil.copy(FIXTURE, artifact)
    sys.path.insert(0, str(ROOT / 'verification' / 'conditional-gate'))
    import run_flow  # noqa: PLC0415 - the fixture's own spec builder
    spec = work / 'spec.json'
    spec.write_text(json.dumps(run_flow.derived_spec(str(artifact), 0, 0).to_dict()))
    done = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'edit', '--gguf', str(artifact),
                           '--conditional-spec', str(spec), '--apply',
                           '--out', str(work / 'out.gguf')],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-800:]
    return json.loads(done.stdout)


def test_the_real_conditional_record_passes_the_chain_rule(record):
    """Control: the shape the CLI emits must not be refused by the rule."""
    enforce('edit', record)
    assert isinstance(record['next'], str)
    assert isinstance(record['next_steps'], list)
    assert record['next_revert']['destructive'] is True
    assert record['next_revert']['command'] not in record['next_steps']


def test_a_revert_in_next_steps_is_refused(record):
    moved = json.loads(json.dumps(record))
    moved['next_steps'] = list(moved['next_steps']) + [moved['next_revert']['command']]
    with pytest.raises(ValueError) as caught:
        enforce('edit', moved)
    message = str(caught.value)
    assert 'destructive undo' in message, message
    assert f'next_steps[{len(moved["next_steps"]) - 1}]' in message, message


def test_a_revert_in_next_is_refused(record):
    moved = json.loads(json.dumps(record))
    moved['next'] = moved['next_revert']['command']
    with pytest.raises(ValueError) as caught:
        enforce('edit', moved)
    assert 'destructive undo' in str(caught.value)


def test_a_destructive_revert_with_no_command_is_refused(record):
    broken = json.loads(json.dumps(record))
    broken['next_revert'] = {'destructive': True, 'effect': 'x'}
    assert any('next_revert.command is empty' in problem
               for problem in _chain_problems('edit', broken))


def test_a_non_destructive_record_is_untouched(record):
    """The rule fires only on a declared destructive undo."""
    plain = json.loads(json.dumps(record))
    plain['next_revert'] = None
    assert _chain_problems('edit', plain) == []
