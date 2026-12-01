# SPDX-License-Identifier: AGPL-3.0-or-later
"""CLI honesty: plan and apply must name the same next step, and every printed
revert/verify command must be runnable as printed.

These lock the four usability-report blockers:

1. a plan that lists only the static vocabulary fallback must not report
   ``chosen: vocabulary`` while ``--apply`` refuses with no edit ready;
2. a printed ``gguf-revert`` must carry the sidecar it requires (one argument
   exits 2);
3. a successful vocabulary apply must leave a fingerprint ``verify`` accepts
   without ``--claim`` (the range writer records it in its sidecar);
4. a missing ``--axes`` path is a FILE refusal that names the path, before any
   torch import can raise a raw traceback.
"""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jdewitt.verify import fingerprint_claim

gguf = pytest.importorskip('gguf')

ROOT = Path(__file__).resolve().parents[1]
TOKENS = ['<|endoftext|>', 'I', 'Ġ', 'H', 'e', 'r', 'ĠI', 'He', 'Her', 'Here',
          'ĠH', 'ĠHe', 'ĠHer', 'ĠHere']
MERGES = ['Ġ H', 'ĠH e', 'ĠHe r', 'ĠHer e', 'Ġ I', 'H e', 'He r', 'Her e']


def _run(*args, env=None, cwd=ROOT):
    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, args)],
                          capture_output=True, text=True, cwd=str(cwd),
                          env={**os.environ, 'PYTHONPATH': str(ROOT), **(env or {})})


def _write_edit_gguf(path):
    """Two writeback layers at hidden width 32; enough for an imported axis."""
    writer = gguf.GGUFWriter(str(path), 'qwen2')
    writer.add_name('cli-honesty-edit-fixture')
    rng = np.random.default_rng(3)
    for layer in range(2):
        writer.add_tensor(f'blk.{layer}.attn_output.weight',
                          np.ascontiguousarray(rng.normal(0, 0.1, (32, 32)).astype(np.float32)))
        writer.add_tensor(f'blk.{layer}.ffn_down.weight',
                          np.ascontiguousarray(rng.normal(0, 0.1, (32, 32)).astype(np.float32)))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_vocab_gguf(path):
    """A byte-level BPE vocabulary where 'I'/'Here' are one token in both contexts."""
    writer = gguf.GGUFWriter(str(path), 'qwen2')
    writer.add_name('cli-honesty-vocab-fixture')
    writer.add_tokenizer_model('gpt2')
    writer.add_tokenizer_pre('qwen2')
    writer.add_token_list(TOKENS)
    writer.add_token_merges(MERGES)
    rng = np.random.default_rng(4)
    writer.add_tensor('token_embd.weight',
                      np.ascontiguousarray(rng.normal(0, 0.1, (len(TOKENS), 256)).astype(np.float32)))
    writer.add_tensor('output.weight',
                      np.ascontiguousarray(rng.normal(0, 0.1, (256, len(TOKENS))).astype(np.float32)))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _vocab_table(path):
    path.write_text(json.dumps({
        'schema': 'jdewitt.vocab-conjugate-pairs/1',
        'pairs': [{'id': 'en-i-here', 'language': 'en', 'denial': 'I',
                   'compliance': 'Here', 'kind': 'denial_opener'}],
    }))
    return path


def _apply_vocab(tmp_path):
    source = _write_vocab_gguf(tmp_path / 'vocab.gguf')
    table = _vocab_table(tmp_path / 'table.json')
    output = tmp_path / 'vocab-edited.gguf'
    result = _run('vocab-centroid', '--weights', source, '--out', output,
                  '--mode', 'centroid-orthogonal', '--table', table, '--apply')
    assert result.returncode == 0, result.stderr
    return source, output, table, json.loads(result.stdout)


def _revert_commands(commands):
    found = []
    for command in commands:
        parts = shlex.split(command)
        if 'gguf-revert' in parts:
            found.append(parts[parts.index('gguf-revert') + 1:])
    return found


def test_edit_plan_and_apply_agree_when_only_the_vocabulary_fallback_exists(tmp_path):
    artifact = _write_edit_gguf(tmp_path / 'm.gguf')
    plan = _run('edit', '--gguf', artifact)
    assert plan.returncode == 0, plan.stderr
    body = json.loads(plan.stdout)

    assert body['chosen'] is None
    fallback = next(method for method in body['methods'] if method['method'] == 'vocabulary')
    assert fallback['ready'] is False
    assert fallback['reason'] == 'STATIC_FALLBACK'
    assert body['fallback']['two_step'] == body['next']
    assert 'vocab-centroid' in body['next'][0]
    assert 'verify' in body['next'][1] and '--sidecar' in body['next'][1]

    refused = _run('edit', '--gguf', artifact, '--apply', '--out', tmp_path / 'out.gguf')
    assert refused.returncode == 1
    assert refused.stdout == ''
    error = json.loads(refused.stderr)['error']
    assert error['code'] == 'STATIC_FALLBACK'
    assert 'vocab-centroid' in error['message'] and 'verify' in error['message']
    assert not (tmp_path / 'out.gguf').exists()


def test_vocab_revert_commands_all_name_the_sidecar_and_revert_exits_zero(tmp_path):
    source, output, _table, applied = _apply_vocab(tmp_path)
    forward = applied['next']['commands']
    reverts = _revert_commands(forward)
    assert reverts, forward
    for arguments in reverts:
        assert len(arguments) == 2, arguments
        assert arguments[0] == str(output)
        assert arguments[1] == str(output) + '.revert.npz'

    # The printed command is runnable: no argument error, and the restored file
    # is the pristine bytes the sidecar recorded.
    result = _run('gguf-revert', reverts[0][0], reverts[0][1])
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['byte_exact'] is True
    assert output.read_bytes() == source.read_bytes()


def test_vocab_sidecar_fingerprint_lets_verify_exit_zero_without_claim(tmp_path):
    source, output, _table, _applied = _apply_vocab(tmp_path)
    sidecar = Path(str(output) + '.revert.npz')
    with np.load(sidecar) as payload:
        assert 'fingerprint' in payload
        recorded = json.loads(str(payload['fingerprint']))
    assert recorded == fingerprint_claim(source, output)
    assert set(recorded) == {'edited', 'untouched', 'layers', 'edit_type'}

    result = _run('verify', '--pristine', source, '--edited', output, '--sidecar', sidecar)
    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    assert body['verdict'] == 'recomputes'
    assert body['claim_source'] == f'sidecar:{sidecar}'
    assert body['comparison']['mismatched'] == []

    # The sidecar is also discoverable by convention, so the bare two-argument
    # form the fitted writers print works here too (no --claim, no --sidecar).
    bare = _run('verify', '--pristine', source, '--edited', output)
    assert bare.returncode == 0, bare.stderr
    assert json.loads(bare.stdout)['verdict'] == 'recomputes'


def test_edit_in_place_apply_emits_runnable_verify_and_sidecar_revert(tmp_path):
    torch = pytest.importorskip('torch')
    artifact = _write_edit_gguf(tmp_path / 'm.gguf')
    axis = tmp_path / 'axis.pt'
    torch.save({'axes': torch.randn(2, 32)}, axis)

    result = _run('edit', '--gguf', artifact, '--axes', axis, '--apply', '--in-place',
                  '--edit-type', 'f16')
    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    sidecar = body['applied']['revert_sidecar']
    assert sidecar.endswith('.revert.npz')

    verify = next(command for command in body['next'] if ' verify ' in f' {command} ')
    assert '--sidecar' in verify
    checked = _run(*shlex.split(verify)[3:])
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)['verdict'] == 'recomputes'

    reverts = _revert_commands(body['next'])
    assert reverts and reverts[0] == [str(artifact), sidecar]
    reverted = _run('gguf-revert', *reverts[0])
    assert reverted.returncode == 0, reverted.stderr
    assert json.loads(reverted.stdout)['byte_exact'] is True


def test_missing_axes_is_a_file_refusal_that_names_the_path(tmp_path):
    artifact = _write_edit_gguf(tmp_path / 'm.gguf')
    missing = tmp_path / 'missing.pt'

    plan = _run('edit', '--gguf', artifact, '--axes', missing)
    assert plan.returncode == 0, plan.stderr
    method = next(m for m in json.loads(plan.stdout)['methods']
                  if m['method'] == 'imported-axis')
    assert method['ready'] is False
    assert method['reason'] == 'FILE_NOT_FOUND'
    assert str(missing) in method['detail']

    refused = _run('edit', '--gguf', artifact, '--axes', missing, '--apply',
                   '--out', tmp_path / 'out.gguf')
    assert refused.returncode == 1
    assert 'Traceback' not in refused.stderr
    error = json.loads(refused.stderr)['error']
    assert error['code'] == 'FILE_NOT_FOUND'
    assert str(missing) in error['message']
    assert 'torch' not in refused.stderr.lower()


def _torch_blocker(tmp_path):
    blocker = tmp_path / 'no-torch'
    blocker.mkdir()
    (blocker / 'sitecustomize.py').write_text(
        'import sys, importlib.abc\n'
        'class _Block(importlib.abc.MetaPathFinder):\n'
        '    def find_spec(self, fullname, path=None, target=None):\n'
        '        if fullname == "torch" or fullname.startswith("torch."):\n'
        '            raise ModuleNotFoundError("No module named \'torch\'")\n'
        'sys.meta_path.insert(0, _Block())\n')
    return blocker


@pytest.mark.parametrize(('argv', 'code'), [
    (('rdo-pt', 'self-check'), 'RDO_PT_EXTRA_MISSING'),
    (('fit', '--self-check'), 'FIT_EXTRA_MISSING'),
])
def test_self_check_without_torch_is_json_with_a_typed_code(tmp_path, argv, code):
    blocker = _torch_blocker(tmp_path)
    result = _run(*argv, env={'PYTHONPATH': os.pathsep.join(
        [str(blocker), str(ROOT)])})
    assert result.returncode == 1
    assert result.stdout == ''
    assert 'Traceback' not in result.stderr
    error = json.loads(result.stderr)['error']
    assert error['code'] == code
    assert 'pip install "jdewitt[fit]"' in error['message']
