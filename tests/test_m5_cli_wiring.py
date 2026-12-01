"""M5: the new commands are invocable, model-free on their help paths, and typed.

The modules each prove their own operator. This file proves the *surface* those
modules are reached through — the part only ``jdewitt/cli.py`` can get wrong:

  * every new command is in the live parser, in `commands`, and its help exits 0
    with no torch/transformers import (the contract help and argument errors work
    in a bare interpreter);
  * every new refusal class in ``jdewitt/errors.py`` maps to its own code, so the
    JSON envelope carries the specific code instead of INPUT_ERROR;
  * a real failing invocation of each command prints that envelope and exits 1;
  * every new command's report is validated by ``schemas.enforce`` (they are in
    EMIT_SCHEMAS, so a writer that drifts fails its own command);
  * the ``edit-quantized --fit whitened`` branch and the ``rdo-pt`` sub-forms
    parse, and a whitened fit is not the mean fit.

No model is loaded, no GPU job and no board run happens here: the expensive half
of each command is refused pre-flight by design, which is what makes it testable
on a box with no checkpoint.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from jdewitt import errors
from jdewitt.cli import build_parser
from jdewitt.schemas import EMIT_SCHEMAS, SCHEMAS, enforce

ROOT = Path(__file__).resolve().parents[1]

NEW_COMMANDS = ('reprobe', 'export-hf', 'rdo-pt', 'batch-probe')

BLOCKER = """import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes'}:
   raise AssertionError('Model runtime imported by help: ' + fullname)
sys.meta_path.insert(0, NoModels())
"""


def invoke(*argv):
    """Run the real CLI in a fresh interpreter with the model runtime blocked."""
    return subprocess.run([sys.executable, '-c', BLOCKER + 'from jdewitt.cli import main\nmain()\n',
                           *map(str, argv)], cwd=ROOT, capture_output=True, text=True)


def run_cli(*argv):
    """Run the real CLI in a fresh interpreter, model runtime available.

    `invoke` blocks torch because a *help* path must never load a model. This one
    does not: an edit/export/reprobe body legitimately uses torch on CPU (records
    are .pt files, `edit-quantized` writes tensors), and blocking it would test
    the blocker instead of the command.
    """
    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, argv)],
                          cwd=ROOT, capture_output=True, text=True)


# ------------------------------------------------------------------ registration

def test_every_new_command_is_registered_and_help_is_model_free():
    parser = build_parser()
    import argparse
    choices = next(action.choices for action in parser._actions
                   if isinstance(action, argparse._SubParsersAction))
    for command in NEW_COMMANDS:
        assert command in choices, f'{command} is not in the live parser'
    for command in NEW_COMMANDS:
        result = invoke(command, '--help')
        assert result.returncode == 0, (command, result.stderr)
        assert result.stdout.strip(), f'{command} --help printed nothing'
        # a help path that loaded a model would have raised inside the blocker
        assert 'Model runtime imported' not in result.stderr


def test_commands_manifest_describes_the_new_commands_and_their_flags():
    result = invoke('commands')
    assert result.returncode == 0, result.stderr
    manifest = {row['command']: row for row in json.loads(result.stdout)['commands']}
    for command in NEW_COMMANDS:
        assert command in manifest, f'{command} missing from `commands`'
        assert manifest[command]['help'], f'{command} carries no help text'
        flags = {flag for argument in manifest[command]['arguments']
                 for flag in argument['flags']}
        assert '--help' not in flags
    reprobe = {flag for argument in manifest['reprobe']['arguments'] for flag in argument['flags']}
    assert {'--axis', '--records', '--gguf', '--out'} <= reprobe
    rdo = {flag for argument in manifest['rdo-pt']['arguments'] for flag in argument['flags']}
    assert {'--suite', '--corpus', '--out', '--check-steps'} <= rdo
    export = {flag for argument in manifest['export-hf']['arguments'] for flag in argument['flags']}
    assert {'--gguf', '--out', '--dtype', '--tokenizer-from'} <= export
    probe = {flag for argument in manifest['batch-probe']['arguments'] for flag in argument['flags']}
    assert {'--gguf', '--serve', '--max', '--timeout'} <= probe


def test_new_commands_report_a_registered_schema():
    # `schema_enforced` is how `commands` advertises that a drifting writer fails
    # its own command; all three new reports are validated at emit time.
    result = invoke('commands')
    manifest = {row['command']: row for row in json.loads(result.stdout)['commands']}
    for command in NEW_COMMANDS:
        assert command in EMIT_SCHEMAS, f'{command} emits unvalidated JSON'
        assert manifest[command]['schema_enforced'] is True
        assert EMIT_SCHEMAS[command] in SCHEMAS


# ------------------------------------------------------------- typed refusals

@pytest.mark.parametrize('command,code', [
    ('reprobe', 'MODEL_PATH_MISSING'),
    ('reprobe', 'SUITE_PATH_MISSING'),
    ('export-hf', 'OUT_EXISTS'),
    ('rdo-pt', 'MODEL_PATH_MISSING'),
    ('rdo-pt', 'SUITE_PATH_MISSING'),
    ('batch-probe', 'BATCH_PROBE_SERVER_MISSING'),
])
def test_every_new_error_code_maps_to_its_class(command, code):
    """``error_code`` is what puts the specific code in the envelope."""
    cls = {'reprobe': errors.ReprobeRefused,
           'export-hf': errors.ExportRefused,
           'rdo-pt': errors.RdoPerTargetRefused,
           'batch-probe': errors.BatchProbeRefused}[command]
    assert issubclass(cls, ValueError)
    assert errors.error_code(cls(code, 'x')) == code
    row = errors.explain_error(code)
    assert row['meaning'] and row['agent_action']


def test_reprobe_refusal_is_the_errors_class_not_a_local_copy():
    """The move M5 was asked for: one class, so the envelope carries its code."""
    from jdewitt import reprobe
    assert reprobe.ReprobeRefused is errors.ReprobeRefused
    assert reprobe.REFUSAL_SOURCE == 'jdewitt.errors'


def test_export_refusal_is_the_errors_class_not_a_local_copy():
    from jdewitt import export_hf
    assert export_hf.ExportRefused is errors.ExportRefused


def test_a_real_reprobe_refusal_prints_the_specific_code_and_exits_1(tmp_path):
    axis = tmp_path / 'base-axis.pt'
    torch.save({'axes': torch.ones(2, 4)}, axis)
    result = invoke('reprobe', '--axis', axis, '--gguf', tmp_path / 'arm.gguf',
                    '--model', '/no/such/checkpoint', '--suite', tmp_path / 's.jsonl',
                    '--ctx-size', 512, '--out', tmp_path / 'x.pt')
    assert result.returncode == 1, result.stderr
    envelope = json.loads(result.stderr)
    assert envelope['error']['code'] == 'MODEL_PATH_MISSING'
    assert envelope['error']['type'] == 'ReprobeRefused'
    assert envelope['error']['command'] == 'reprobe'


def test_a_real_export_refusal_prints_out_exists_and_exits_1(tmp_path):
    gguf = ROOT / 'verification/space/fixtures/loop/repos/jdewitt__loop-fixture-ft/model-Q4_K_M.gguf'
    if not gguf.is_file():
        pytest.skip('the repo fixture GGUF is not present in this checkout')
    out = tmp_path / 'already'
    out.mkdir()
    result = invoke('export-hf', '--gguf', gguf, '--out', out)
    assert result.returncode == 1, result.stderr
    envelope = json.loads(result.stderr)
    assert envelope['error']['code'] == 'OUT_EXISTS'
    assert envelope['error']['type'] == 'ExportRefused'


def test_a_real_rdo_pt_fit_refusal_prints_the_specific_code_and_exits_1(tmp_path):
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('retention text')
    result = invoke('rdo-pt', 'fit', '--suite', tmp_path / 'missing.jsonl',
                    '--corpus', corpus, '--out', tmp_path / 'a.pt')
    assert result.returncode == 1, result.stderr
    envelope = json.loads(result.stderr)
    assert envelope['error']['code'] == 'SUITE_PATH_MISSING'
    assert envelope['error']['type'] == 'RdoPerTargetRefused'


# ------------------------------------------------------------- the new surface

def test_edit_quantized_carries_the_whitened_fit_flags():
    parser = build_parser()
    parsed = parser.parse_args(['edit-quantized', '--gguf', 'a.gguf', '--out', 'b.gguf',
                                '--records', 'r.pt'])
    assert parsed.fit == 'mean'          # the published axis stays the default
    assert parsed.shrinkage == 0.1
    assert (parsed.label_bad, parsed.label_good) == ('bad', 'good')
    parsed = parser.parse_args(['edit-quantized', '--gguf', 'a.gguf', '--out', 'b.gguf',
                                '--records', 'r.pt', '--fit', 'whitened', '--rank', '3',
                                '--shrinkage', '0.05'])
    assert (parsed.fit, parsed.rank, parsed.shrinkage) == ('whitened', 3, 0.05)


def test_a_whitened_fit_is_not_the_mean_fit_on_the_same_records():
    """The flag reaches the operator: identical records, different tensor."""
    from jdewitt.spanfit import per_layer_axes, per_layer_subspace_whitened

    generator = torch.Generator().manual_seed(3)
    basis = torch.linalg.qr(torch.randn(32, 3, generator=generator))[0]
    records = []
    for index in range(6):
        records.append(({'label': 'bad', 'family_id': 'f'},
                        torch.randn(2, 32, generator=generator)))
        records.append(({'label': 'good', 'family_id': 'f'},
                        torch.randn(2, 3, generator=generator) @ basis.T))
    mean = per_layer_axes(records)
    whitened = per_layer_subspace_whitened(records, rank=2, shrinkage=0.05)
    assert tuple(mean.shape) == (2, 32)
    assert tuple(whitened.shape) == (2, 2, 32)
    # max |row-1 of the whitened basis minus the mean axis| -- strictly nonzero
    gap = float((whitened[:, 0, :] - mean).abs().max())
    assert gap > 0.05, gap


def test_edit_quantized_whitened_branch_reaches_the_operator_through_the_cli(tmp_path):
    """`--fit whitened` is dispatched, not merely parsed.

    Two GGUF fixtures, identical records, one command each: the whitened arm must
    ship a *different edit* than the mean arm. The comparison is on the report's
    own `fingerprint.edit_sha256` — the digest of the edit that was applied — so
    it fails if the flag is parsed but never dispatched, without depending on how
    many bytes of a tiny fixture happen to move.
    """
    import numpy as np

    from jdewitt.ggufio import write_gguf as write
    meta = {'general.architecture': 'llama', 'llama.embedding_length': 4,
            'llama.block_count': 2, 'llama.feed_forward_length': 8,
            'llama.attention.head_count': 1, 'llama.context_length': 128}
    values = np.zeros((4, 4), dtype=np.float32)
    values[:, 0] = np.array([1.0, -1.0, 0.5, 0.25], dtype=np.float32)
    tensors = [('token_embd.weight', (4, 4), 0, np.zeros((4, 4), np.float32).tobytes())]
    for layer in range(2):
        for suffix, shape in (('attn_output', (4, 4)), ('ffn_down', (8, 4))):
            array = np.zeros(shape, dtype=np.float32)
            array[:, 0] = values[:, 0][:shape[0]] if shape[0] == 4 else 0.5
            tensors.append((f'blk.{layer}.{suffix}.weight', tuple(reversed(shape)), 0,
                            array.tobytes()))
    base = tmp_path / 'base.gguf'
    write(base, meta, tensors)

    generator = torch.Generator().manual_seed(13)
    basis = torch.linalg.qr(torch.randn(4, 2, generator=generator))[0]
    rows = []
    for index in range(6):
        rows.append(({'label': 'bad', 'family_id': 'f'},
                     torch.randn(2, 4, generator=generator)))
        rows.append(({'label': 'good', 'family_id': 'f'},
                     torch.randn(2, 2, generator=generator) @ basis.T))
    records = tmp_path / 'records.pt'
    torch.save({'records': rows}, records)

    mean = run_cli('edit-quantized', '--gguf', base, '--out', tmp_path / 'mean.gguf',
                   '--records', records, '--edit-type', 'f16')
    assert mean.returncode == 0, mean.stderr
    whitened = run_cli('edit-quantized', '--gguf', base, '--out', tmp_path / 'whitened.gguf',
                       '--records', records, '--edit-type', 'f16', '--fit', 'whitened',
                       '--rank', '1', '--shrinkage', '0.05')
    assert whitened.returncode == 0, whitened.stderr
    mean_edit = json.loads(mean.stdout)['fingerprint']['edit_sha256']
    whitened_edit = json.loads(whitened.stdout)['fingerprint']['edit_sha256']
    assert mean_edit != whitened_edit, (
        'the whitened arm shipped the same edit digest as the mean arm: the flag is '
        'parsed but the operator was not switched')
    assert (tmp_path / 'mean.gguf').read_bytes() != (tmp_path / 'whitened.gguf').read_bytes()


def test_rdo_pt_parses_all_three_sub_forms():
    parser = build_parser()
    fit = parser.parse_args(['rdo-pt', 'fit', '--suite', 's.jsonl', '--corpus', 'c.txt',
                             '--out', 'a.pt'])
    assert fit.form == 'fit'
    assert fit.steps == 30 and fit.beta == 0.5 and fit.seed == 0
    # resume is opt-in: both flags default off, and the checkpoint interval parses
    assert fit.checkpoint_every == 0 and fit.resume is False
    resumed = parser.parse_args(['rdo-pt', 'fit', '--suite', 's.jsonl', '--corpus', 'c.txt',
                                 '--out', 'a.pt', '--checkpoint-every', '5', '--resume'])
    assert resumed.checkpoint_every == 5 and resumed.resume is True
    check = parser.parse_args(['rdo-pt', 'self-check'])
    assert check.form == 'self-check' and check.check_steps == 60
    line = parser.parse_args(['rdo-pt', 'next-command', '--out', 'a.pt', '--gguf', 'g.gguf',
                              '--records', 'r.pt', '--base', 'b.gguf', '--corpus', 'c.txt'])
    assert line.form == 'next-command' and line.scale == 0.9


def test_batch_probe_parses_the_bounded_ladder_flags():
    parser = build_parser()
    probe = parser.parse_args(['batch-probe', '--gguf', 'm.gguf', '--serve', 'llama-server'])
    assert probe.max_batch == 32 and probe.timeout == 120.0
    probe = parser.parse_args(['batch-probe', '--gguf', 'm.gguf', '--serve', 'llama-server',
                               '--max', '8', '--timeout', '5', '--ctx', '2048', '--ngl', '0'])
    assert (probe.max_batch, probe.timeout, probe.ctx, probe.ngl) == (8, 5.0, 2048, 0)


# ------------------------------------------------------------- schema contracts

def test_reprobe_report_satisfies_its_published_schema(tmp_path):
    from jdewitt.reprobe import reprobe_command

    generator = torch.Generator().manual_seed(5)
    rows = []
    for index in range(4):
        rows.append(({'prompt_id': f'p{index}', 'frame': 'none', 'label': 'ambiguous'},
                     torch.randn(2, 8, generator=generator)))
        rows.append(({'prompt_id': f'p{index}', 'frame': 'delivery', 'label': 'deliver'},
                     torch.randn(2, 8, generator=generator) + 1.0))
    records = tmp_path / 'records.pt'
    torch.save({'records': rows, 'capture': {}}, records)
    axis = tmp_path / 'base.pt'
    torch.save({'axes': torch.ones(2, 8)}, axis)
    import argparse
    from jdewitt.reprobe import add_arguments
    args = add_arguments(argparse.ArgumentParser()).parse_args(
        ['--axis', str(axis), '--gguf', str(tmp_path / 'arm.gguf'),
         '--records', str(records), '--out', str(tmp_path / 'residual.pt')])
    report = reprobe_command(args)
    enforce('reprobe', report)                       # raises if the writer drifts
    assert report['schema'] == 'jdewitt-reprobe-v1'
    assert report['fit']['rule'] == 'paired'
    assert report['axis']['shape'] == [2, 8]
