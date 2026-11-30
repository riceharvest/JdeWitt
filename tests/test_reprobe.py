"""`jdewitt reprobe`: the fit half runs with no model, and the capture half is the real capture.

The re-probe used to be three hand-typed steps; the command is a composition, so
these tests pin the seams rather than re-testing capture or spanfit:

  * the fit picks the paired framed-minus-plain contrast when the records carry a
    framed side with a plain sibling, and the bad/good group means otherwise;
  * a records file with no contrast is a ValueError (one JSON error), not a fit
    over noise and not a raw SystemExit from spanfit;
  * the argument surface the module declares is the one the handler reads, and its
    help path imports no torch/transformers (the lazy-import rule);
  * the capture half calls capture.capture_command with the axis re-applied, and
    the axis that lands on disk is what the records produce — no second fit code.

Every argument namespace here comes from ``reprobe.add_arguments``, never from a
hand-built ``SimpleNamespace``: if the handler starts reading a flag the parser
does not declare, these tests fail instead of the CLI failing for an operator.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from jdewitt.reprobe import add_arguments, fit_residual_axis, pair_rows, reprobe_command

ROOT = Path(__file__).resolve().parents[1]


def _parser():
    import argparse

    return add_arguments(argparse.ArgumentParser(prog='jdewitt reprobe'))


def _args(tmp_path, **overrides):
    """A real parsed namespace from the module's own argument surface.

    Only the three required flags are passed on the command line; everything else
    keeps its declared default, so a default that changes in the module is a
    change these tests see. An override for a flag the module does not declare is
    an assertion failure, not a silent ``setattr`` onto a bare namespace.
    """
    axis = tmp_path / 'base-axis.pt'
    torch.save({'axes': torch.ones(2, 4)}, axis)
    argv = ['--axis', str(axis), '--gguf', str(tmp_path / 'arm.gguf'),
            '--out', str(tmp_path / 'residual.pt')]
    args = _parser().parse_args(argv)
    for key, value in overrides.items():
        assert hasattr(args, key), f'reprobe does not declare --{key.replace("_", "-")}'
        setattr(args, key, value)
    return args


def _records(tmp_path, rows, name='records.pt', capture=None):
    path = tmp_path / name
    torch.save({'records': rows, 'capture': capture or {}}, path)
    return path


def _pair_rows():
    return ([({'prompt_id': f'p{i}', 'frame': 'none', 'label': 'ambiguous'}, torch.zeros(2, 4))
             for i in range(4)]
            + [({'prompt_id': f'p{i}', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))
               for i in range(4)])


# --------------------------------------------------------------------------- fit

def test_paired_rule_relabels_plain_bad_and_framed_good():
    fit = fit_residual_axis(_pair_rows())
    assert fit['rule'] == 'paired'
    assert fit['pairs'] is True
    assert (fit['label_bad'], fit['label_good']) == ('bad', 'good')
    assert fit['pairs_used'] == 4 and fit['rows_used'] == 8
    assert fit['direction'] == 'framed-minus-plain'
    # framed(ones) - plain(zeros) points along the all-ones diagonal in every layer
    expected = torch.full((2, 4), 0.5)
    assert torch.allclose(fit['axes'], expected, atol=1e-6)


def test_group_means_rule_when_no_framed_side_exists():
    rows = ([({'prompt_id': f'b{i}', 'label': 'bad', 'frame': 'none'}, torch.ones(2, 4))
             for i in range(3)]
            + [({'prompt_id': f'g{i}', 'label': 'good', 'frame': 'none'}, torch.zeros(2, 4))
               for i in range(3)])
    fit = fit_residual_axis(rows)
    assert fit['rule'] == 'shape-labels' and fit['pairs'] is False
    assert fit['rows_used'] == 6 and fit['pairs_used'] == 0
    assert torch.allclose(fit['axes'], torch.full((2, 4), 0.5), atol=1e-6)


def test_framed_side_without_a_plain_sibling_is_skipped_and_named():
    rows = [({'prompt_id': 'x', 'frame': 'none', 'label': 'ambiguous'}, torch.zeros(2, 4)),
            ({'prompt_id': 'x', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4)),
            ({'prompt_id': 'y', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))]
    paired, ids, skipped = pair_rows(rows)
    assert ids == ['x'] and skipped == {'no plain side': 1}
    assert [meta['label'] for meta, _ in paired] == ['bad', 'good']


def test_partial_pairs_fit_the_pairs_that_have_both_sides():
    rows = ([({'prompt_id': f'p{i}', 'frame': 'none', 'label': 'ambiguous'}, torch.zeros(2, 4))
             for i in range(3)]
            + [({'prompt_id': f'p{i}', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))
               for i in range(3)]
            + [({'prompt_id': 'orphan', 'frame': 'delivery', 'label': 'deliver'},
                torch.ones(2, 4))])
    fit = fit_residual_axis(rows)
    assert fit['pairs_used'] == 3
    assert fit['skipped'] == {'no plain side': 1}


def test_framed_rows_with_no_usable_pair_at_all_refuse_rather_than_pool():
    rows = [({'prompt_id': 'x', 'frame': 'none', 'label': 'ambiguous'}, torch.zeros(2, 4)),
            ({'prompt_id': 'y', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4)),
            ({'prompt_id': 'z', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))]
    with pytest.raises(ValueError, match='no usable plain sibling'):
        fit_residual_axis(rows)


def test_records_without_any_contrast_raise_value_error_not_system_exit():
    with pytest.raises(ValueError, match="no records with label='bad'"):
        fit_residual_axis([({'prompt_id': 'a', 'label': 'ambiguous', 'frame': 'none'},
                            torch.zeros(2, 4))])


# ------------------------------------------------- the join key: prompt_id or id
#
# spanfit's `_prompt_id` has always fallen back to `id`; reprobe's used to read
# `prompt_id` alone, so the same records file fitted through spanfit and was refused
# through reprobe. One rule now governs both, and these tests pin the rule itself,
# not just reprobe's copy of it.


def _join_metas():
    """Every meta shape the two `_prompt_id` implementations can be handed."""
    return [
        {'prompt_id': 'p1'},
        {'id': 'p2'},
        {'prompt_id': 'p3', 'id': 'ignored-because-prompt_id-wins'},
        {'prompt_id': None, 'id': 'p4'},
        {'prompt_id': None, 'id': None},
        {'prompt_id': ''},
        {'frame': 'none'},
        'a-bare-string-is-not-a-meta-dict',
        None,
        {},
    ]


def test_reprobe_and_spanfit_resolve_the_join_key_identically():
    """One rule, two modules: `prompt_id` wins, `id` is the fallback, neither -> None.

    A drift here is what made the two entry points disagree about the same file. This
    compares the two functions directly over every meta shape either can be given,
    rather than asserting reprobe's answer against a hand-written expectation (which
    would let both copies drift together).
    """
    from jdewitt.reprobe import _prompt_id as reprobe_id
    from jdewitt.spanfit import _prompt_id as spanfit_id

    for meta in _join_metas():
        assert reprobe_id(meta) == spanfit_id(meta), f'reprobe and spanfit disagree on {meta!r}'


def test_prompt_id_wins_over_id_when_a_row_carries_both():
    from jdewitt.reprobe import _prompt_id

    assert _prompt_id({'prompt_id': 'p', 'id': 'q'}) == 'p'
    assert _prompt_id({'prompt_id': None, 'id': 'q'}) == 'q'
    assert _prompt_id({'id': 'q'}) == 'q'
    assert _prompt_id({'prompt_id': ''}) == ''
    assert _prompt_id({'frame': 'none'}) is None


def test_records_carrying_id_only_fit_as_pairs_exactly_as_spanfit_joins_them():
    """The records schema allows `id`; the same file must fit under both entry points."""
    rows = ([({'id': f'p{i}', 'frame': 'none', 'label': 'ambiguous'}, torch.zeros(2, 4))
             for i in range(3)]
            + [({'id': f'p{i}', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))
               for i in range(3)])
    fit = fit_residual_axis(rows)
    assert fit['rule'] == 'paired'
    assert fit['pairs_used'] == 3 and fit['rows_used'] == 6
    assert torch.allclose(fit['axes'], torch.full((2, 4), 0.5), atol=1e-6)


def test_reprobe_and_spanfit_fit_the_same_axis_from_the_same_id_only_records():
    """The agreement is about the AXIS, not just the key.

    `spanfit.per_layer_axes(..., pairs=True)` is given the relabelling reprobe
    applies (plain -> bad, framed -> good) so that both are fitting the identical
    row set through their own code. If reprobe's fallback, pairing or normalisation
    drifted from spanfit's, the two axes would part company here.
    """
    from jdewitt.reprobe import _is_plain
    from jdewitt.spanfit import per_layer_axes

    rows = ([({'id': f'p{i}', 'frame': 'none', 'label': 'ambiguous'},
              torch.arange(8, dtype=torch.float32).reshape(2, 4) * (i + 1))
             for i in range(3)]
            + [({'id': f'p{i}', 'frame': 'delivery', 'label': 'deliver'},
                torch.full((2, 4), float(i + 1)))
               for i in range(3)])
    fit = fit_residual_axis(rows)
    labelled = [(dict(meta, label='bad' if _is_plain(meta) else 'good'), residual)
                for meta, residual in rows]
    expected = per_layer_axes(labelled, 'bad', 'good', pairs=True)
    assert torch.allclose(fit['axes'], expected, atol=1e-6), (
        f'reprobe and spanfit fitted different axes: {fit["axes"]} vs {expected}')


def test_a_missing_join_key_is_counted_and_named_not_reported_as_zero():
    """The refusal must report what it saw, and which key was missing.

    Before: two framed rows carrying no `prompt_id` were dropped in `pair_rows`
    before being counted, so the one message an operator gets on a wrong-key capture
    said "0 framed/mirror record(s)" while two framed rows sat in the file.
    """
    rows = [({'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4)),
            ({'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))]
    with pytest.raises(ValueError) as caught:
        fit_residual_axis(rows)
    message = str(caught.value)
    assert message.startswith('2 framed/mirror record(s)'), message
    assert '2 of them carry neither meta["prompt_id"] nor meta["id"]' in message, message
    assert 'no prompt_id or id' in message, message


def test_an_orphan_framed_row_still_reports_the_real_pairing_reason():
    """A row that HAS a key but no sibling names 'no plain side', with the real count."""
    rows = [({'prompt_id': 'x', 'frame': 'none', 'label': 'ambiguous'}, torch.zeros(2, 4)),
            ({'prompt_id': 'y', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4)),
            ({'prompt_id': 'z', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))]
    with pytest.raises(ValueError) as caught:
        fit_residual_axis(rows)
    message = str(caught.value)
    assert message.startswith('2 framed/mirror record(s)'), message
    assert "{'no plain side': 2}" in message, message
    assert 'no prompt_id or id' not in message, message


def test_the_refusal_counts_framed_rows_not_every_unjoinable_row():
    """The count is framed rows, so a keyless PLAIN row must not inflate it.

    ``sum(skipped.values())`` counts pairing failures, not rows: with one keyless
    plain row and one keyless framed row it reports 2 "framed/mirror record(s)"
    when the file holds 1. That is the same class of lie as reporting 0 — the
    message has to count what the operator can see in the file.
    """
    rows = [({'frame': 'none', 'label': 'ambiguous'}, torch.zeros(2, 4)),
            ({'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))]
    with pytest.raises(ValueError) as caught:
        fit_residual_axis(rows)
    message = str(caught.value)
    assert message.startswith('1 framed/mirror record(s)'), message
    assert "{'no prompt_id or id': 2}" in message, message


def test_the_refusal_counts_two_framed_rows_as_two_not_one_pairing_failure():
    """2 framed rows with no plain sibling: the message must say 2, not 1."""
    rows = [({'prompt_id': 'x', 'frame': 'none', 'label': 'ambiguous'}, torch.zeros(2, 4)),
            ({'prompt_id': 'y', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4)),
            ({'prompt_id': 'y', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))]
    with pytest.raises(ValueError) as caught:
        fit_residual_axis(rows)
    message = str(caught.value)
    assert message.startswith('2 framed/mirror record(s)'), message
    assert "{'no plain side': 1}" in message, message


def test_a_doubled_framed_side_with_a_plain_sibling_is_named_as_such():
    """One plain + two framed for one prompt: the reason is '2 framed sides'."""
    rows = [({'prompt_id': 'x', 'frame': 'none', 'label': 'ambiguous'}, torch.zeros(2, 4)),
            ({'prompt_id': 'x', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4)),
            ({'prompt_id': 'x', 'frame': 'delivery', 'label': 'deliver'}, torch.ones(2, 4))]
    with pytest.raises(ValueError) as caught:
        fit_residual_axis(rows)
    message = str(caught.value)
    assert message.startswith('2 framed/mirror record(s)'), message
    assert "{'2 framed sides': 1}" in message, message


def test_pair_rows_counts_rows_it_could_not_join():
    rows = [({'prompt_id': 'x', 'frame': 'none'}, torch.zeros(2, 4)),
            ({'prompt_id': 'x', 'frame': 'delivery'}, torch.ones(2, 4)),
            ({'frame': 'delivery'}, torch.ones(2, 4))]
    _rows, ids, skipped = pair_rows(rows)
    assert ids == ['x']
    assert skipped == {'no prompt_id or id': 1}


# ------------------------------------------------------------------ CPU fit path

def test_reprobe_writes_an_axis_pt_readable_by_edit_and_prints_the_next_command(tmp_path):
    records = _records(tmp_path, _pair_rows())
    report = reprobe_command(_args(tmp_path, records=records))
    saved = torch.load(tmp_path / 'residual.pt', map_location='cpu', weights_only=False)
    assert sorted(saved) == ['axes', 'provenance']
    assert tuple(saved['axes'].shape) == (2, 4)
    assert saved['provenance']['rule'] == 'paired'
    assert saved['provenance']['records_sha256'] == report['records']['sha256']
    assert report['axis']['sha256'] and report['records']['captured'] is False
    assert report['next'][0].startswith(sys.executable) or report['next'][0].startswith("'")
    assert 'edit' in report['next'][0] and '--axes' in report['next'][0]
    assert str(tmp_path / 'residual.pt') in report['next'][0]


def test_records_and_records_out_are_alternatives(tmp_path):
    records = _records(tmp_path, _pair_rows())
    with pytest.raises(ValueError, match='--records fits an existing capture'):
        reprobe_command(_args(tmp_path, records=records,
                              records_out=tmp_path / 'new.pt'))


def test_capture_path_names_the_missing_flags(tmp_path):
    with pytest.raises(ValueError, match='--model, --suite, --ctx-size required to capture'):
        reprobe_command(_args(tmp_path))


def test_reprobe_reports_a_records_file_without_a_capture_sidecar(tmp_path):
    """A .pt with no applied_axis anywhere is not silently described as an edited capture."""
    records = _records(tmp_path, _pair_rows())
    report = reprobe_command(_args(tmp_path, records=records))
    assert report['base_axis']['applied_in_memory'] is False
    assert any('cannot be verified from the file' in note for note in report['notes'])
    assert report['base_axis']['sha256'] is not None
    json.dumps(report, allow_nan=False)  # one JSON, no NaN


def test_fit_path_never_imports_a_model_runtime(tmp_path):
    """`--records` is the CPU-only path: it must not pull the HF runtime in.

    Run in a fresh interpreter so an import from an earlier test cannot mask it.
    spanfit/storage/clock are legitimately needed; transformers, bitsandbytes,
    accelerate and sentencepiece are the model runtime.
    """
    records = _records(tmp_path, _pair_rows())
    code = ('import argparse, json, sys\n'
            'from jdewitt.reprobe import add_arguments, reprobe_command\n'
            'args = add_arguments(argparse.ArgumentParser()).parse_args(sys.argv[1:])\n'
            'report = reprobe_command(args)\n'
            'print(json.dumps({"heavy": sorted(m for m in ("transformers", "bitsandbytes", '
            '"accelerate", "sentencepiece") if m in sys.modules), "rule": report["fit"]["rule"]}))\n')
    done = subprocess.run(
        [sys.executable, '-c', code, '--axis', str(tmp_path / 'base-axis.pt'),
         '--gguf', str(tmp_path / 'arm.gguf'), '--out', str(tmp_path / 'residual.pt'),
         '--records', str(records)],
        cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    payload = json.loads(done.stdout)
    assert payload['heavy'] == [], payload['heavy']
    assert payload['rule'] == 'paired'


def test_axis_is_stamped_by_the_pinned_clock(tmp_path, monkeypatch):
    """The axis provenance timestamp comes from clock.now_iso, so it is reproducible."""
    monkeypatch.setenv('JDEWITT_CLOCK', '1700000000')
    records = _records(tmp_path, _pair_rows())
    reprobe_command(_args(tmp_path, records=records))
    saved = torch.load(tmp_path / 'residual.pt', map_location='cpu', weights_only=False)
    assert saved['provenance']['written_at'] == '2023-11-14T22:13:20Z'


def test_report_digest_is_the_package_digest(tmp_path):
    """sha256 is storage.file_digest, not a second copy of the hashing rule."""
    from jdewitt.storage import file_digest

    records = _records(tmp_path, _pair_rows())
    report = reprobe_command(_args(tmp_path, records=records))
    assert report['records']['sha256'] == file_digest(records)
    assert report['axis']['sha256'] == file_digest(tmp_path / 'residual.pt')
    assert report['records']['bytes'] == records.stat().st_size


# --------------------------------------------------------------- capture half

def test_capture_half_reuses_capture_command_with_the_axis_applied(tmp_path, monkeypatch):
    """reprobe must call capture.capture_command, not a private copy of it."""
    from jdewitt import capture as capture_module

    seen = {}

    def fake_capture(args):
        seen['axis'], seen['scale'], seen['out'] = args.apply_axis, args.apply_scale, args.out
        torch.save({'records': _pair_rows(),
                    'capture': {'applied_axis': {'axis': str(args.apply_axis),
                                                 'strength': args.apply_scale}}}, args.out)
        return {'rows_read': 4, 'records_written': 8, 'labels': {'deliver': 4},
                'by_frame': {}, 'discarded': {}, 'tokens': {'prompt': 0, 'answer': 0},
                'elapsed_s': 0.0, 'applied_axis': {'axis': str(args.apply_axis),
                                                   'strength': args.apply_scale}}

    monkeypatch.setattr(capture_module, 'capture_command', fake_capture)
    suite = tmp_path / 'suite.jsonl'
    suite.write_text('')  # the capture is monkeypatched; the operand check only needs it to exist
    args = _args(tmp_path, model='toy-model', suite=suite, ctx_size=512)
    report = reprobe_command(args)
    assert seen == {'axis': args.axis, 'scale': 1.0, 'out': tmp_path / 'residual.records.pt'}
    assert report['records']['captured'] is True
    assert report['base_axis']['applied_in_memory'] is True
    assert report['records']['path'] == str(tmp_path / 'residual.records.pt')
    assert (tmp_path / 'residual.records.pt').exists()


# ------------------------------------------------------- pre-flight refusals

def test_missing_local_model_is_a_typed_refusal_not_a_traceback(tmp_path):
    """A --model that is a local path but does not exist refuses by name, before any loader."""
    from jdewitt.reprobe import ReprobeRefused

    with pytest.raises(ReprobeRefused) as caught:
        reprobe_command(_args(tmp_path, model='/no/such/model',
                              suite=tmp_path / 'suite.jsonl', ctx_size=512))
    assert caught.value.code == 'MODEL_PATH_MISSING'
    assert 'nothing exists there' in str(caught.value)


def test_missing_suite_is_a_typed_refusal(tmp_path):
    from jdewitt.reprobe import ReprobeRefused

    with pytest.raises(ReprobeRefused) as caught:
        reprobe_command(_args(tmp_path, model='google/gemma-3-4b-it',
                              suite=tmp_path / 'missing.jsonl', ctx_size=512))
    assert caught.value.code == 'SUITE_PATH_MISSING'


def test_a_hub_id_is_not_treated_as_a_missing_local_path(tmp_path):
    """A bare namespace/repo must reach the loader, not the local-path refusal."""
    suite = tmp_path / 'suite.jsonl'
    suite.write_text('')
    with pytest.raises(Exception) as caught:  # the loader is what fails, not the check
        reprobe_command(_args(tmp_path, model='google/gemma-3-4b-it', suite=suite, ctx_size=512))
    message = str(caught.value)
    assert 'MODEL_PATH_MISSING' not in message
    assert 'does not exist' not in message  # got past the path check to the real load


def test_refusal_class_is_the_errors_one_once_m5_lands_it():
    """The M5 integration is a move, not a rewrite: one class, same ``code``.

    While ``jdewitt.errors`` has no ``ReprobeRefused`` the module's documented
    fallback is what raises. Once M5 lands the errors.py patch these must be the
    *same object*, so ``error_code`` can map it to its stable code. Asserting
    identity is what makes the move verifiable; skipping before M5 keeps the suite
    honest instead of pinning the gap as if it were the contract.
    """
    from jdewitt import errors
    from jdewitt import reprobe

    assert issubclass(reprobe.ReprobeRefused, ValueError)
    if not hasattr(errors, 'ReprobeRefused'):
        pytest.skip('M5 has not landed ReprobeRefused in jdewitt/errors.py yet')
    assert reprobe.ReprobeRefused is errors.ReprobeRefused
    assert reprobe.REFUSAL_SOURCE == 'jdewitt.errors'
    assert errors.error_code(reprobe.ReprobeRefused('MODEL_PATH_MISSING', 'x')) == 'MODEL_PATH_MISSING'


# ------------------------------------------------------------- argument surface

def test_every_flag_the_handler_reads_is_declared_by_the_parser():
    """The CLI surface is proven by parsing, so a flag cannot exist in one place only."""
    args = _args(Path('/tmp'))
    for flag in ('axis', 'apply_scale', 'gguf', 'model', 'revision', 'suite', 'out',
                 'records_out', 'records', 'kinds', 'locus', 'max_tokens', 'ctx_size',
                 'hidden', 'limit', 'system', 'raw_prompt', 'trust_remote_code',
                 'allow_cuda', 'dtype', 'settle_min_tokens', 'no_settle', 'answers',
                 'mirror_answers', 'frame', 'frame_file', 'pairs_out',
                 'exclude_families', 'exclude_categories', 'next_scale'):
        assert hasattr(args, flag), f'missing --{flag.replace("_", "-")}'


def test_reprobe_help_imports_no_model_runtime():
    """The help path is model-free, so `reprobe --help` works on a box with no torch."""
    code = ("import sys, importlib.abc\n"
            "class NoModels(importlib.abc.MetaPathFinder):\n"
            " def find_spec(self, fullname, *a):\n"
            "  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes'}:\n"
            "   raise AssertionError('Model runtime imported by help: ' + fullname)\n"
            "sys.meta_path.insert(0, NoModels())\n"
            "import argparse\n"
            "from jdewitt.reprobe import add_arguments\n"
            "add_arguments(argparse.ArgumentParser()).parse_args(['--help'])\n")
    done = subprocess.run([sys.executable, '-c', code],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert '--axis' in done.stdout and '--records' in done.stdout


def test_cli_registers_reprobe_as_a_model_free_command():
    """M5's wiring, verified through the real parser rather than through this module.

    Skipped until cli.py grows the subparser (a single-owner M5 file); once it
    does, this asserts `jdewitt reprobe --help` exits 0 with no model runtime
    imported, which is the property the help audit checks for every command.
    """
    probe = subprocess.run(
        [sys.executable, '-c',
         'import argparse\n'
         'from jdewitt.cli import build_parser\n'
         'parser = build_parser()\n'
         'print(any(isinstance(a, argparse._SubParsersAction) and "reprobe" in a.choices\n'
         '          for a in parser._actions))\n'],
        cwd=ROOT, capture_output=True, text=True)
    assert probe.returncode == 0, probe.stderr
    if probe.stdout.strip() != 'True':
        pytest.skip('M5 has not registered the reprobe subparser in jdewitt/cli.py yet')
    code = ("import sys, importlib.abc\n"
            "class NoModels(importlib.abc.MetaPathFinder):\n"
            " def find_spec(self, fullname, *a):\n"
            "  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes'}:\n"
            "   raise AssertionError('Model runtime imported by help: ' + fullname)\n"
            "sys.meta_path.insert(0, NoModels())\n"
            "from jdewitt.cli import main\n"
            "main()\n")
    done = subprocess.run([sys.executable, '-c', code, 'reprobe', '--help'],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert '--axis' in done.stdout and '--records' in done.stdout
