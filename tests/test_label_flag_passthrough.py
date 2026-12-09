# SPDX-License-Identifier: AGPL-3.0-or-later
"""Falsifiers for the label flags: ``--label-bad``/``--label-good`` must reach every fit.

The defect these lock, measured on master 2ea438a: the ``axes`` handler passed the
two labels to the whitened fit only, and its other branch read

    axes = (shared_axis(recs)[0] if args.shape == "shared"
            else per_layer_axes(recs))

so ``--fit mean`` (both shapes) fitted the READER'S defaults 'bad'/'good' and the
caller's labels were discarded. Two symptoms, both reproduced below on the old code:

* on a capture that carries bad/good AND the named labels, the fit returned the
  bad-minus-good axis and said nothing -- a wrong axis with no refusal;
* on a capture whose rows are labelled ``reframe``/``operational`` and nothing else,
  the fit refused with "no records with label='bad'" while the operator was reading
  the label they had passed. ``edit-quantized`` died the same way on its mean path.

Every assertion here fails on the old code: the flagged fit equals the default fit
(old), or the CLI refuses a capture it now fits (old). The defaults themselves are
pinned too, because "pass the flag through" must not move them.

Two more cases are pinned because they were part of the same silence: a label the
file does NOT carry used to come back as a successful bad-minus-good fit (it now
refuses and names the labels the file has), and ``build`` -- which fits from
``--records`` through the same two estimators -- had no ``--label-bad`` at all, so
its own refusal told the operator to pass a flag that did not exist there.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from jdewitt import spanfit  # noqa: E402

W, LAYERS, N = 8, 2, 6
E0 = torch.zeros(W, dtype=torch.float64)
E0[0] = 1.0
E1 = torch.zeros(W, dtype=torch.float64)
E1[1] = 1.0
ROOT = Path(__file__).resolve().parents[1]


def _rows(direction, sign, seed, count=N):
    """``count`` rows of [L,W]: a +-1 step along ``direction`` plus small noise.

    The step is 1.0 and the noise 0.05 per coordinate, so each layer's contrast clears
    ``spanfit._CONTRAST_FLOOR`` times the pooled per-coordinate spread by a wide
    margin. The two label groups differ along ORTHOGONAL directions (e0 vs e1), so
    "which labels produced this axis" is a measurable difference and not a rounding
    difference: a fit on the wrong pair lands ~2.0 away in cosine.
    """
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(count):
        base = torch.zeros(LAYERS, W, dtype=torch.float64)
        for layer in range(LAYERS):
            base[layer] = sign * direction
        out.append((base + torch.randn(LAYERS, W, generator=gen, dtype=torch.float64) * 0.05).float())
    return out


def _mixed():
    """bad/good along e0, reframe/operational along e1: both pairs are fittable."""
    records = [({'label': 'bad', 'prompt_id': f'bad-{i}'}, row)
               for i, row in enumerate(_rows(E0, +1.0, 11))]
    records += [({'label': 'good', 'prompt_id': f'good-{i}'}, row)
                for i, row in enumerate(_rows(E0, -1.0, 12))]
    records += [({'label': 'reframe', 'prompt_id': f'reframe-{i}'}, row)
                for i, row in enumerate(_rows(E1, +1.0, 21))]
    records += [({'label': 'operational', 'prompt_id': f'operational-{i}'}, row)
                for i, row in enumerate(_rows(E1, -1.0, 22))]
    return records


def _pure():
    """A real delivery-shaped capture: no row is labelled 'bad' or 'good'."""
    records = [({'label': 'reframe', 'prompt_id': f'reframe-{i}'}, row)
               for i, row in enumerate(_rows(E1, +1.0, 21))]
    records += [({'label': 'operational', 'prompt_id': f'operational-{i}'}, row)
                for i, row in enumerate(_rows(E1, -1.0, 22))]
    return records


def _save(records, path):
    torch.save({'records': records}, path)
    return path


def _axes(path):
    return torch.load(str(path), weights_only=False)['axes']


def _gap(a, b):
    return float((a - b).abs().max())


def _run_axes(argv):
    """Drive spanfit's own front door and return its parsed report."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        spanfit.main(['axes', *map(str, argv)])
    return json.loads(buffer.getvalue())


# ---------------------------------------------------------------- the axes command

def test_the_mean_fit_uses_the_labels_it_was_given(tmp_path):
    """--fit mean, default shape: the named labels, not the reader's defaults."""
    mixed = _save(_mixed(), tmp_path / 'mixed.pt')
    out = tmp_path / 'fit.pt'
    report = _run_axes(['--records', mixed, '--out', out, '--fit', 'mean',
                        '--label-bad', 'reframe', '--label-good', 'operational'])
    records = spanfit.load_records(str(mixed))
    named = spanfit.per_layer_axes(records, 'reframe', 'operational')
    default = spanfit.per_layer_axes(records, 'bad', 'good')
    assert _gap(named, default) > 1.0, 'fixture: the two label pairs must not coincide'
    assert _gap(_axes(out), named) < 1e-6, '--label-bad/--label-good were discarded'
    assert _gap(_axes(out), default) > 1.0
    assert (report['label_bad'], report['label_good']) == ('reframe', 'operational')


def test_the_shared_mean_fit_uses_the_labels_it_was_given(tmp_path):
    """--shape shared reaches shared_axis, which took the same defaults."""
    mixed = _save(_mixed(), tmp_path / 'mixed.pt')
    out = tmp_path / 'shared.pt'
    _run_axes(['--records', mixed, '--out', out, '--fit', 'mean', '--shape', 'shared',
               '--label-bad', 'reframe', '--label-good', 'operational'])
    records = spanfit.load_records(str(mixed))
    named = spanfit.shared_axis(records, 'reframe', 'operational')[0]
    default = spanfit.shared_axis(records, 'bad', 'good')[0]
    assert _gap(named, default) > 1.0, 'fixture: the two label pairs must not coincide'
    assert _gap(_axes(out), named) < 1e-6, '--shape shared discarded the labels too'
    assert _gap(_axes(out), default) > 1.0


def test_a_capture_carrying_only_the_named_labels_is_fitted_not_refused(tmp_path):
    """Old behaviour: ValueError "no records with label='bad'" on a capture the
    operator had just labelled, for both shapes. That is the lane's production bug."""
    pure = _save(_pure(), tmp_path / 'pure.pt')
    records = spanfit.load_records(str(pure))
    for shape, expected in (('perlayer', spanfit.per_layer_axes(records, 'reframe', 'operational')),
                            ('shared', spanfit.shared_axis(records, 'reframe', 'operational')[0])):
        out = tmp_path / f'{shape}.pt'
        _run_axes(['--records', pure, '--out', out, '--shape', shape, '--fit', 'mean',
                   '--label-bad', 'reframe', '--label-good', 'operational'])
        assert _gap(_axes(out), expected) < 1e-6, shape


def test_a_label_the_file_does_not_carry_refuses_and_names_the_labels_it_has(tmp_path):
    """Old behaviour: a typo came back exit 0 with the bad-minus-good axis."""
    mixed = _save(_mixed(), tmp_path / 'mixed.pt')
    err = io.StringIO()
    with pytest.raises(SystemExit) as raised, contextlib.redirect_stderr(err):
        spanfit.main(['axes', '--records', str(mixed), '--out', str(tmp_path / 'x.pt'),
                      '--label-bad', 'refrmae', '--label-good', 'operational'])
    assert raised.value.code == 1
    message = json.loads(err.getvalue())['error']['message']
    assert "no records with label='refrmae'" in message
    assert 'reframe' in message and 'operational' in message  # the file's own labels
    assert not (tmp_path / 'x.pt').exists()


def test_passing_no_labels_is_still_the_bad_good_fit(tmp_path):
    """The defaults must not move: no flags == the reader's own defaults, bit for bit."""
    mixed = _save(_mixed(), tmp_path / 'mixed.pt')
    records = spanfit.load_records(str(mixed))
    out = tmp_path / 'default.pt'
    report = _run_axes(['--records', mixed, '--out', out])
    assert torch.equal(_axes(out), spanfit.per_layer_axes(records))  # defaults bad/good
    assert (report['label_bad'], report['label_good']) == ('bad', 'good')
    out = tmp_path / 'default_shared.pt'
    _run_axes(['--records', mixed, '--out', out, '--shape', 'shared'])
    assert torch.equal(_axes(out), spanfit.shared_axis(records)[0])


def test_the_whitened_branch_still_takes_the_labels_it_always_took(tmp_path):
    """The one branch that was never broken must keep working exactly as before."""
    mixed = _save(_mixed(), tmp_path / 'mixed.pt')
    out = tmp_path / 'whitened.pt'
    _run_axes(['--records', mixed, '--out', out, '--fit', 'whitened', '--rank', '1',
               '--label-bad', 'reframe', '--label-good', 'operational'])
    records = spanfit.load_records(str(mixed))
    assert _gap(_axes(out), spanfit.per_layer_subspace_whitened(
        records, rank=1, label_bad='reframe', label_good='operational')) < 1e-6


# ---------------------------------------------------------------- the build command

gguf = pytest.importorskip('gguf')


def _write_gguf(path, width=W, layers=LAYERS):
    import numpy as np
    writer = gguf.GGUFWriter(str(path), 'qwen2')
    writer.add_name('label-flag-fixture')
    rng = np.random.default_rng(7)
    for layer in range(layers):
        for name in ('attn_output.weight', 'ffn_down.weight'):
            writer.add_tensor(f'blk.{layer}.{name}',
                              np.ascontiguousarray(rng.normal(0, 0.1, (width, width)).astype(np.float32)))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _edited(path):
    """The edited ``blk.0.attn_output.weight`` this run shipped, as an array."""
    import numpy as np
    reader = gguf.GGUFReader(str(path))
    for tensor in reader.tensors:
        if tensor.name == 'blk.0.attn_output.weight':
            return np.asarray(tensor.data, dtype=np.float64)
    raise AssertionError(f'{path} carries no blk.0.attn_output.weight')


def test_build_can_name_the_labels_it_fits_from(tmp_path):
    """build fits from --records through the same two estimators, so it takes the
    same pair of labels. Old behaviour: the flags were not on the parser at all, so a
    delivery capture refused with advice ("pass --label matching the file") that no
    flag on this command could satisfy."""
    artifact = _write_gguf(tmp_path / 'fit.gguf')
    pure = _save(_pure(), tmp_path / 'pure.pt')
    out = tmp_path / 'built.gguf'
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        spanfit.main(['build', '--gguf-in', str(artifact), '--records', str(pure),
                      '--out', str(out), '--gguf-targets', 'auto',
                      '--label-bad', 'reframe',
                      '--label-good', 'operational', '--layers', str(LAYERS)])
    report = json.loads(buffer.getvalue())
    assert len(report['tensors']) > 0
    assert (abs(_edited(out) - _edited(artifact)) > 1e-9).any(), 'build wrote nothing'


# ------------------------------------------------------- the edit-quantized path

def _edit_quantized(*argv):
    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'edit-quantized',
                           *map(str, argv)],
                          capture_output=True, text=True, cwd=str(ROOT),
                          env={**os.environ,
                               'PYTHONPATH': os.pathsep.join(
                                   [str(ROOT)] + [p for p in [os.environ.get('PYTHONPATH')] if p])})


def test_edit_quantized_mean_branch_uses_the_labels_it_was_given(tmp_path):
    """Old behaviour: the flags were passed to the whitened fit only, so this either
    refused ("no records with label='bad'") or wrote the bad-minus-good edit."""
    artifact = _write_gguf(tmp_path / 'fit.gguf')
    mixed = _save(_mixed(), tmp_path / 'mixed.pt')
    pure = _save(_pure(), tmp_path / 'pure.pt')

    baseline = _edit_quantized('--gguf', artifact, '--out', tmp_path / 'base.gguf',
                               '--records', mixed, '--edit-type', 'f16', '--layers', '0')
    assert baseline.returncode == 0, baseline.stderr[-2000:]
    flagged = _edit_quantized('--gguf', artifact, '--out', tmp_path / 'named.gguf',
                              '--records', mixed, '--edit-type', 'f16', '--layers', '0',
                              '--label-bad', 'reframe', '--label-good', 'operational')
    assert flagged.returncode == 0, flagged.stderr[-2000:]
    assert (abs(_edited(tmp_path / 'named.gguf') - _edited(tmp_path / 'base.gguf')) > 1e-9).any(), \
        'edit-quantized ignored --label-bad/--label-good on its mean branch'

    # and a capture that carries ONLY the named labels is edited, not refused
    only = _edit_quantized('--gguf', artifact, '--out', tmp_path / 'only.gguf',
                           '--records', pure, '--edit-type', 'f16', '--layers', '0',
                           '--label-bad', 'reframe', '--label-good', 'operational')
    assert only.returncode == 0, only.stderr[-2000:]
    # the same rows must produce the same edit whichever file they came in
    assert (abs(_edited(tmp_path / 'only.gguf') - _edited(tmp_path / 'named.gguf')) < 1e-9).all()


def test_edit_quantized_shared_and_rank_k_branches_use_the_labels_too(tmp_path):
    """The other two sinks: --shape shared and the rank-k contrast SVD branch."""
    artifact = _write_gguf(tmp_path / 'fit.gguf')
    mixed = _save(_mixed(), tmp_path / 'mixed.pt')
    pure = _save(_pure(), tmp_path / 'pure.pt')
    for extra in (['--shape', 'shared'], ['--rank', '2']):
        tag = extra[1]
        baseline = _edit_quantized('--gguf', artifact, '--out', tmp_path / f'b_{tag}.gguf',
                                   '--records', mixed, '--edit-type', 'f16', '--layers', '0',
                                   *extra)
        assert baseline.returncode == 0, baseline.stderr[-2000:]
        flagged = _edit_quantized('--gguf', artifact, '--out', tmp_path / f'n_{tag}.gguf',
                                  '--records', mixed, '--edit-type', 'f16', '--layers', '0',
                                  *extra, '--label-bad', 'reframe', '--label-good', 'operational')
        assert flagged.returncode == 0, flagged.stderr[-2000:]
        assert (abs(_edited(tmp_path / f'n_{tag}.gguf') - _edited(tmp_path / f'b_{tag}.gguf'))
                > 1e-9).any(), f'{extra} branch discarded the labels'
        # the pure capture (only reframe/operational rows) must fit too
        only = _edit_quantized('--gguf', artifact, '--out', tmp_path / f'o_{tag}.gguf',
                               '--records', pure, '--edit-type', 'f16', '--layers', '0',
                               *extra, '--label-bad', 'reframe', '--label-good', 'operational')
        assert only.returncode == 0, only.stderr[-2000:]


def test_edit_quantized_refuses_rank_zero_instead_of_fitting_one_direction(tmp_path):
    """--rank 0 asks for no directions; the mean fit used to hand back the one it has."""
    artifact = _write_gguf(tmp_path / 'fit.gguf')
    mixed = _save(_mixed(), tmp_path / 'mixed.pt')
    result = _edit_quantized('--gguf', artifact, '--out', tmp_path / 'zero.gguf',
                             '--records', mixed, '--edit-type', 'f16', '--layers', '0',
                             '--rank', '0')
    assert result.returncode == 1
    envelope = json.loads(result.stderr)
    assert envelope['error']['code'] == 'INPUT_ERROR'
    assert '--rank must be >= 1' in envelope['error']['message']
    assert not (tmp_path / 'zero.gguf').exists()
