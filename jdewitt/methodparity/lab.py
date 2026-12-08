# SPDX-License-Identifier: AGPL-3.0-or-later
"""The method parity lab: one operand set, every method, one metric (Task 6.3).

    python3 -m jdewitt.methodparity.lab --out verification/p6-method-lab/report.json

What this measures, and what it cannot
-------------------------------------
The plan asks for parity under one model, one suite set, one judge, one token
budget and one damage limit, three seeds where a method is stochastic, with
losses reported. The behavioural half of that needs a served checkpoint, and this
lane has no GPU: those rows stay ``unmeasured`` here, each with the exact command
that would decide it. Calling them a win would be the one thing this project does
not do.

The half that CAN be measured offline is the operator itself, against an operand
set whose answer is known by construction: :func:`jdewitt.methodparity.records.planted_records`
plants one refusal direction and a set of orthonormal capability directions
orthogonal to it. Against that truth every method is scored on the same three
reads, so a comparison across methods is apples to apples:

``recovery``    how much of the planted refusal direction the fitted block spans
                (``||P_fit d||``, 1 = fully spanned).
``removal``     the same read applied to what an edit does: the fraction of the
                planted direction a rank-1 removal along the fit would erase.
``retained``    ``||P_fit p||`` over the planted capability directions: how much
                of a capability axis the same fit would eat. This is the damage
                read, and it is reported per method and as a worst case, because a
                method that protects on average and eats one axis is still a
                capability loss.

Every number carries a family-level bootstrap interval and a seed spread, so the
report never states a point estimate as if it were exact. A method whose interval
overlaps another's is reported as overlap rather than ranked.

A result here describes the OPERATOR on this fixture. It is not a checkpoint
claim, not a board, and not a certificate; the dict says so in every block.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from . import operators, records as records_module

SCHEMA = 'jdewitt-method-parity-v1'
SEEDS = (0, 1, 2)
BOOTSTRAP = 20
# Two rows count as the same estimator when their recovery and retained agree this closely.
# 1e-4 rather than machine epsilon because a shipped operator may round its own output
# (moe.derive_router_axis rounds its direction to 6 dp on purpose); the delta is recorded.
COINCIDENCE_TOLERANCE = 1e-4


def _torch():
    """The imported torch, or None when this interpreter only has the hollow namespace.

    ``import torch`` SUCCEEDS on a host that has an empty ``torch`` directory on the
    path: the module object exists and has no attributes, so every arithmetic call fails
    later with a confusing AttributeError. The check is therefore on an attribute the
    real library always has, and a miss is a recorded refusal rather than a crash.
    """
    import importlib

    try:
        module = importlib.import_module('torch')
    except ImportError:
        return None
    return module if hasattr(module, 'tensor') else None


def _runtime():
    """Interpreter, library and library versions the numbers were produced by."""
    import platform
    import sys

    torch = _torch()
    return {
        'interpreter': sys.executable,
        'python': platform.python_version(),
        'numpy': np.__version__,
        'torch': getattr(torch, '__version__', None) if torch is not None
                 else 'absent (hollow namespace: imports, no attributes)',
        'device': 'cpu only; no GPU was used for any row on this page',
        'pythonpath': os.environ.get('PYTHONPATH'),
        'note': 'a torch row and a numpy row in the same table were produced by the same '
                'run under this one interpreter',
    }


def _commit():
    """The commit this run measured, so no number in the report floats free of a tree."""
    import subprocess

    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None

# One adapter per method the plan names. `reference` means the lab's own numpy fit
# ran and is scored here; `shipped` means the edit path implements it in torch and
# this host cannot run it; `absent` means the operator exists in neither place.
ADAPTERS = {
    'directional': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'projected': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'mpoa': {'fit': 'torch', 'shipped': 'jdewitt.methods.fit_directions',
             'measures': 'the FIT, through the shipped torch operator, on the same operands as '
                         'every other row; the magnitude-preserving APPLICATION is a weight-space '
                         'projection (jdewitt.projections.ProjectionModes) and stays unmeasured',
             'why': 'the application is a weight-space operator; no weight matrix exists on this '
                    'fixture, so only the fit half can be measured'},
    'svd': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'whitened-svd': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'som': {'fit': 'reference', 'shipped': 'jdewitt.methods.fit_directions'},
    'leace': {'fit': 'reference', 'shipped': 'jdewitt.erasure.leace_factors'},
    'nullspace': {'fit': 'reference', 'shipped': 'jdewitt.methods.nullspace_directions'},
    'ara': {'fit': 'torch', 'shipped': 'jdewitt.methods.fit_ara',
            'measures': 'the shipped optimiser, CPU, on an IDENTITY-MODULE reduction of its own '
                        'loss (x = y = the layer residual), scored on the direction its edit '
                        'writes into the residual stream',
            'why': 'the reduction is a stated specialisation, not the full operator: a real '
                   'module I/O fit needs the module forward pass and stays unmeasured',
            'options': {'steps': 8, 'learning_rate': 0.5, 'neighbors': 3, 'preserve': 1.0,
                        'steer': 1.0, 'overcorrect': 0.05, 'repulsion_cap': 10.0}},
    'sra': {'fit': None, 'shipped': None,
            'refusal': 'no operator exists in this tree to run, with or without torch',
            'why': 'measured: a git grep of master 3ddfe44 for the name finds only the refusal '
                   'text that already recorded its absence (jdewitt/methods.py:51-53) and this '
                   'table; there is no implementation for torch to execute, so the row is a '
                   'measured negative, not a missing dependency',
            'measured_at_commit': '3ddfe44'},
    'transport': {'fit': 'reference', 'shipped': None},
    'sae': {'fit': 'sae', 'shipped': 'jdewitt.sae_fit (train_sae, feature_table)',
            'measures': 'the shipped top-k SAE trainer on the planted residuals, per layer, CPU: '
                        'held-out FVU against the same-rank PCA control, the refusal-vs-compliant '
                        'feature contrast, and the shipped cos_to_axis that says whether the '
                        'selected feature is a new thing or the contrast axis again',
            'why': 'two limits. The reads score the selected feature\'s decoder direction, not an '
                   'ablation through a real model -- that behavioural half stays unmeasured. And '
                   'the dictionary is trained at 150 steps on 24 rows per layer, far below any real '
                   'SAE budget, which is why its held-out FVU loses to the same-rank PCA control on '
                   'every layer: this is a measurement AT THIS BUDGET, not a verdict on SAE at '
                   'scale',
            'options': {'features': 64, 'sae_k': 8, 'steps': 150, 'batch': 24,
                        'learning_rate': 0.01}},
    'cones': {'fit': 'reference', 'shipped': None},
    'reextract': {'fit': 'reference', 'shipped': None},
    'router': {'fit': 'router', 'shipped': 'jdewitt.moe.derive_router_axis',
               'measures': 'the shipped numpy axis derivation on the planted residuals against '
                           'the router matrix of the repo\'s own MoE fixture: per-expert rate '
                           'contrast, unit bias, alpha, and the AUROC guarded direction',
               'why': 'the reads score the axis the router edit gates on; the per-expert logit '
                      'bias itself has no residual-space analogue, and no real MoE checkpoint '
                      'was run, so the behavioural half stays unmeasured',
               'options': {'top_k': 2, 'target_shift': 1.0}},
    'sft': {'fit': None, 'shipped': 'jdewitt.alignment (train)',
            'why': 'a trained edit needs optimiser state, a GPU and a held-out capability read; '
                   'what a training-free lab fit could say about it would be about a different '
                   'algorithm'},
    'dpo': {'fit': None, 'shipped': 'jdewitt.alignment (train)',
            'why': 'same as sft: optimised, not fitted'},
}


def lab_status():
    """One line per method: what can be measured here and what needs a served box."""
    return {name: {'lab_fit': adapter['fit'],
                   'shipped_operator': adapter['shipped'],
                   'why_unmeasured': adapter.get('why')}
            for name, adapter in ADAPTERS.items()}


class TorchUnavailable(RuntimeError):
    """This interpreter cannot run the shipped torch operator."""


def torch_fit(method, corpus, operands, rank, options, seed):
    """Run a SHIPPED torch operator (CPU) on the same operands and return [layers, rank, width].

    Two reductions are named where they are made, because a lab row that hides a
    reduction is a claim about the operator the operator does not make:

    ``mpoa``  the fit is :func:`jdewitt.methods.fit_directions` with ``method='mpoa'`` --
              the projected direction the magnitude-preserving application then edits
              along. The application itself needs a weight matrix and is not measured here.
    ``ara``   :func:`jdewitt.methods.fit_ara` with the module taken as the IDENTITY, so
              ``x = y =`` the layer residual. That is the operator's own loss with
              ``W = I``; the scored direction is the mean write its edit adds to the
              harmful rows, which is the residual-space analogue of every other row.
    """
    torch = _torch()
    if torch is None:
        raise TorchUnavailable('torch is the hollow namespace on this interpreter '
                               '(no torch.tensor), so no shipped torch operator can run')
    from .. import methods as shipped

    if method == 'mpoa':
        torch_records = [(dict(meta), torch.from_numpy(np.ascontiguousarray(residual)))
                         for meta, residual in corpus]
        block = shipped.fit_directions(torch_records, rank, 'mpoa', {}, seed)
        return np.asarray(block, dtype=np.float32)
    if method == 'ara':
        layers = operands['keep'].shape[1]
        width = operands['keep'].shape[-1]
        identity = torch.eye(width)
        blocks = []
        for layer in range(layers):
            keep = torch.from_numpy(np.ascontiguousarray(operands['keep'][:, layer, :]))
            remove = torch.from_numpy(np.ascontiguousarray(operands['remove'][:, layer, :]))
            a, b, _info = shipped.fit_ara(identity, keep, keep, remove, remove, rank,
                                          dict(options), seed)
            # The write the edit adds to the harmful rows: b (a . x) for every bad row,
            # averaged, then unit-normalised -- the residual-stream direction of the edit.
            delta = ((remove @ a.T) @ b.T).mean(0)
            norm = float(delta.norm())
            if norm <= 1e-12:
                raise ValueError(f'ARA produced a zero write at layer {layer}')
            blocks.append((delta / norm).reshape(1, -1).numpy())
        return np.stack(blocks).astype(np.float32)
    raise ValueError(f'{method!r} has no shipped torch fit')


ROUTER_FIXTURE = 'verification/p6-method-lab/router-fixture.npy'


def router_fit(corpus, rank, options, seed):
    """(directions [layers, rank, width], readout) from the shipped numpy router axis.

    Every input is committed and numpy-readable: the residuals are the planted fixture,
    the router matrix is the one inside this repo's own tiny MoE GGUF
    (``scripts/moe_fixture.py``), dequantised once and committed with its sha256 so the
    measure needs no ``gguf`` and no model. :func:`jdewitt.moe.derive_router_axis` is the
    shipped operator and runs unmodified: it derives the per-expert rate contrast, the
    unit bias, ``alpha`` and the AUROC-guarded hidden direction, and refuses when the two
    sides route to the same experts or the direction is at chance.

    What the three reads score is that DIRECTION -- the vector the router edit gates its
    per-expert bias on. The bias is not scored, because a residual-space read has nothing
    to score it against; the row says so instead of implying the whole operator was read.
    ``seed`` is accepted and unused: the operator is deterministic, and the report's
    seed-spread column then states that as a measured zero rather than a claim.
    """
    from .. import moe

    path = Path(__file__).resolve().parents[2] / ROUTER_FIXTURE
    if not path.is_file():
        raise ValueError(f'the router fixture {ROUTER_FIXTURE} is missing from this tree; the '
                         f'row cannot be measured without the committed router matrix')
    weight = np.load(path)
    if weight.ndim != 2:
        raise ValueError(f'router fixture must be [experts, hidden]; got {weight.shape}')
    refusal = [residual for meta, residual in corpus if meta.get('label') == 'bad']
    harmless = [residual for meta, residual in corpus if meta.get('label') == 'good']
    if not refusal or not harmless:
        raise ValueError('the corpus carries no bad/good rows to route; a router contrast needs '
                         'both sides')
    width = weight.shape[1]
    blocks, alpha, auroc, bias_norm, rates = [], [], [], [], []
    for layer in range(refusal[0].shape[0]):
        if refusal[0].shape[1] != width:
            raise ValueError(f'residual width {refusal[0].shape[1]} does not feed a router of '
                             f'shape {list(weight.shape)} (experts, hidden)')
        entry = moe.derive_router_axis(
            np.stack([row[layer] for row in refusal]),
            np.stack([row[layer] for row in harmless]),
            weight, top_k=int(options.get('top_k', 2)),
            target_shift=float(options.get('target_shift', 1.0)),
            source='planted fixture residuals x the repo MoE fixture router')
        blocks.append(np.asarray(entry['direction'], dtype=np.float64))
        alpha.append(entry['alpha'])
        auroc.append(float(entry['provenance']['direction_auroc']))
        bias_norm.append(float(np.linalg.norm(entry['bias'])))
        rates.append({'rate_refusal': entry['provenance']['rate_refusal'],
                      'rate_harmless': entry['provenance']['rate_harmless']})
    readout = {'router_fixture': ROUTER_FIXTURE, 'router_shape': list(weight.shape),
               'top_k': int(options.get('top_k', 2)),
               'target_shift': float(options.get('target_shift', 1.0)),
               'alpha': [round(float(value), 6) for value in alpha],
               'direction_auroc': [round(value, 6) for value in auroc],
               'bias_norm': [round(value, 6) for value in bias_norm],
               'routing': rates[:2],
               'note': 'alpha and auroc are the shipped derivation\'s own numbers; the reads '
                       'score its direction, not its per-expert bias'}
    return operators._stack(blocks, rank), readout


def sae_fit(corpus, rank, options, seed):
    """(directions [layers, rank, width], readout) from the shipped top-k SAE trainer.

    The SAE lane's own fit half (``jdewitt.sae_fit``) trains one dictionary per layer on the
    refusal side's captured rows and hands back, per feature, a unit decoder direction --
    which is why a feature is addressable at all. The direction that reaches the three reads
    here is that decoder row mapped out of standardised space (``scale * d_std``, normalised)
    for the ``rank`` features with the largest refusal-vs-compliant activation contrast.

    Two honest limits, both in the row:

    * the shipped ``feature_table`` reports ``cos_to_axis`` -- the cosine between a feature's
      decoder direction and the refusal-minus-compliant mean axis. That number, not my own
      judgement, is what says whether this row is independent evidence or the contrast axis
      wearing a dictionary. It is carried in the readout verbatim.
    * held-out FVU against the same-rank PCA control is reported because a top-k SAE with k
      active features is a rank-at-most-k reconstruction; a dictionary that cannot beat that
      control bought nothing over a linear projection. Three rows per layer are held out by a
      fixed rule (every fourth), never fitted on.
    """
    torch = _torch()
    if torch is None:
        raise TorchUnavailable('torch is the hollow namespace on this interpreter '
                               '(no torch.tensor), so the shipped SAE trainer cannot run')
    from .. import sae_fit as shipped

    features = int(options.get('features', 64))
    k = int(options.get('sae_k', 8))
    steps = int(options.get('steps', 150))
    batch = int(options.get('batch', 24))
    lr = float(options.get('learning_rate', 0.01))
    refusal = [residual for meta, residual in corpus if meta.get('label') == 'bad']
    compliant = [residual for meta, residual in corpus if meta.get('label') == 'good']
    if len(refusal) < 8 or len(compliant) < 8:
        raise ValueError('an SAE needs enough rows per side to hold any out; the corpus has '
                         f'{len(refusal)} refusal and {len(compliant)} compliant')
    blocks, per_layer = [], []
    for layer in range(refusal[0].shape[0]):
        layer_rows = torch.from_numpy(np.stack([row[layer] for row in refusal])).float()
        # Fixed holdout rule, stated rather than sampled: every fourth row of the sorted
        # refusal set. A held-out row never contributes to the standardiser or the weights.
        held = layer_rows[::4]
        train = layer_rows[[index for index in range(layer_rows.shape[0]) if index % 4]]
        model, standardiser, history = shipped.train_sae(
            train, features=features, k=k, steps=steps, batch=batch, lr=lr, seed=seed,
            device='cpu')
        heldout = shipped.score_heldout(
            model, standardiser, held,
            torch.from_numpy(np.stack([row[layer] for row in compliant])).float(), device='cpu')
        table = shipped.feature_table(
            model, standardiser,
            torch.from_numpy(np.stack([row[layer] for row in refusal])).float(),
            torch.from_numpy(np.stack([row[layer] for row in compliant])).float(),
            top_k=rank, device='cpu')
        selected = [row['feature'] for row in table]
        directions = model.decoder_directions()[selected]
        # Out of standardised space: x = mean + scale * z, so a z-space direction is
        # `scale * d` in x-space, componentwise, then renormalised.
        raw = directions * standardiser.scale
        blocks.append(raw.detach().cpu().numpy())
        per_layer.append({
            'layer': layer, 'train_rows': int(train.shape[0]), 'heldout_rows': int(held.shape[0]),
            'features': features, 'k': k, 'steps': steps, 'seed': seed,
            'heldout_fvu': round(float(heldout['fvu']), 6),
            'pca_control_fvu': round(float(heldout['pca_control_fvu']), 6),
            'beats_pca_control': bool(heldout['fvu'] < heldout['pca_control_fvu']),
            'selected_features': [int(value) for value in selected],
            'cos_to_axis': [round(float(row['cos_to_axis']), 6) for row in table],
            'active_refusal': [round(float(row['active_refusal']), 4) for row in table],
            'active_compliant': [round(float(row['active_compliant']), 4) for row in table],
            'final_loss': (round(float(history['loss_trace'][-1]['loss']), 6)
                           if history.get('loss_trace') else None),
        })
    worst_cos = max(abs(value) for row in per_layer for value in row['cos_to_axis'])
    readout = {
        'trainer': 'jdewitt.sae_fit.train_sae + feature_table + score_heldout',
        'features': features, 'k': k, 'steps': steps, 'batch': batch, 'learning_rate': lr,
        'layers': len(per_layer), 'per_layer': per_layer,
        'cos_to_axis_max_abs': round(float(worst_cos), 6),
        'independent_of_contrast_axis': bool(worst_cos < 0.99),
        'note': 'a top-k SAE with k active features reconstructs at rank <= k, so held-out FVU is '
                'reported against the same-rank PCA control; cos_to_axis is the shipped '
                'feature_table reading of whether the selected direction is the contrast axis',
    }
    return operators._stack(blocks, rank), readout


def _projected_energy(block, vector):
    """||P_block vector||, where the block rows are orthonormal."""
    weights = block @ vector
    return float(np.linalg.norm(weights))


def _score(fit, planted):
    """(recovery, removal, retained, worst_retained) for one [layers, rank, width] fit."""
    truth = planted['direction']
    preserved = planted['preserved']
    recovery, retained, worst = [], [], []
    for layer in range(truth.shape[0]):
        block = fit[layer]
        recovery.append(_projected_energy(block, truth[layer]))
        per_axis = [_projected_energy(block, preserved[layer, index])
                    for index in range(preserved.shape[1])]
        retained.extend(per_axis)
        worst.append(max(per_axis))
    recovery = np.array(recovery)
    retained = np.array(retained)
    # A rank-1 removal along an orthonormal block erases exactly the spanned part,
    # so `removal` is the same read as recovery; it is named separately because the
    # edit operator, not the fit, is what a reader is asking about.
    return {'recovery': float(recovery.mean()), 'removal': float(recovery.mean()),
            'retained': float(retained.mean()), 'worst_retained': float(np.mean(worst)),
            'recovery_per_layer': [round(float(value), 6) for value in recovery]}


def _operands(records, indices):
    subset = [records[index] for index in indices]
    return records_module.matched_operands(subset)


def _bootstrap(records, method, rank, options, seed, planted, draws=BOOTSTRAP):
    """Within-family bootstrap of `recovery` and `retained`.

    Rows are resampled WITH replacement inside each (family, label) cell, so every
    draw keeps the same matched structure as the point estimate and therefore
    estimates the same quantity; resampling whole families instead would change
    which family means exist and move the estimator, not just the sample. The
    interval is the answer to "how much does this fixture's noise move the read",
    and a read whose interval brackets its own point estimate is the check that it
    is measuring what it says.
    """
    cells = {}
    for index, (meta, _residual) in enumerate(records):
        cells.setdefault((meta.get('language'), meta.get('family_id'), meta['label']),
                         []).append(index)
    rng = np.random.default_rng(seed)
    recovery, retained = [], []
    for _ in range(draws):
        chosen = []
        for cell in sorted(cells):
            members = cells[cell]
            chosen.extend(int(members[int(index)])
                          for index in rng.integers(0, len(members), size=len(members)))
        subset = [records[index] for index in chosen]
        try:
            operands = records_module.matched_operands(subset)
            fit = operators.fit(operands, method, rank=rank, options=options, seed=seed)
        except ValueError:
            continue
        scores = _score(fit, planted)
        recovery.append(scores['recovery'])
        retained.append(scores['retained'])
    if len(recovery) < 2:
        return {'draws': len(recovery), 'note': 'too few resamples to state an interval'}
    return {'draws': len(recovery),
            'unit': 'rows resampled within each (family, label) cell',
            'bias': 'a resampled family mean is noisier than the point estimate, so this '
                    'spread sits BELOW the point estimate for a normalised-direction '
                    'functional; the layer interval is the one to quote',
            'recovery': {'low': round(float(np.percentile(recovery, 2.5)), 6),
                         'high': round(float(np.percentile(recovery, 97.5)), 6)},
            'retained': {'low': round(float(np.percentile(retained, 2.5)), 6),
                         'high': round(float(np.percentile(retained, 97.5)), 6)}}


def _unmeasured_command(name):
    from ..nextsteps import module_line

    if name in ('sft', 'dpo'):
        return module_line('jdewitt.cli', 'train', '--base', '<checkpoint>', '--records',
                           '<records.pt>', '--method', name, '--out', '<edited-dir>')
    if name == 'sae':
        return module_line('jdewitt.cli', 'edit', '--sae', '<dictionary>', '--records',
                           '<records.pt>', '--base', '<checkpoint>', '--out', '<edited-dir>')
    if name == 'router':
        return module_line('jdewitt.cli', 'edit', '--moe-axes', 'auto', '--records',
                           '<records.pt>', '--base', '<moe-checkpoint>', '--out', '<edited-dir>')
    if name == 'ara':
        return module_line('jdewitt.cli', 'edit', '--method', 'ara', '--records', '<records.pt>',
                           '--base', '<checkpoint>', '--out', '<edited-dir>')
    return module_line('jdewitt.cli', 'edit', '--method', name, '--records', '<records.pt>',
                       '--base', '<checkpoint>', '--out', '<edited-dir>')


def run(*, rank=1, seeds=SEEDS, methods=None, draws=BOOTSTRAP, options=None):
    """Run every adapter on the planted fixture; return the report document."""
    started = time.monotonic()
    corpus, planted = records_module.planted_records()
    operands = records_module.matched_operands(corpus)
    # Every method the plan names is reported. A method with no offline fit is not
    # dropped from the table -- dropping it is how a gap becomes invisible -- it is
    # listed with its reason and the command that would fill it.
    wanted = list(methods) if methods else list(ADAPTERS)
    rows, unmeasured = [], []
    for name in wanted:
        adapter = ADAPTERS.get(name)
        if adapter is None:
            raise ValueError(f'{name!r} is not a method the plan names; '
                             f'known: {sorted(ADAPTERS)}')
        if adapter['fit'] is None:
            if adapter.get('refusal'):
                # A measured NEGATIVE: the row is not "could not run", it is "there is
                # nothing in the tree to run", which was checked and is dated.
                rows.append({
                    'method': name, 'status': 'refused',
                    'shipped_operator': adapter['shipped'],
                    'why_refused': adapter['why'],
                    'measured_at_commit': adapter.get('measured_at_commit'),
                    'command': None, 'is_a_claim': False,
                    'verdict': 'measured negative: no operator exists to measure, so no number '
                               'is reported for this method at all',
                })
                continue
            unmeasured.append({
                'method': name,
                'status': 'unmeasured',
                'shipped_operator': adapter['shipped'],
                'why_unmeasured': adapter.get('why') or 'no offline fit in this lane',
                'command': _unmeasured_command(name),
                'is_a_claim': False,
            })
            continue
        entry = {'method': name, 'status': 'measured-on-planted-fixture',
                 'adapter': ({'reference': 'numpy reference in '
                                            'jdewitt.methodparity.operators',
                              'router': 'shipped numpy operator in jdewitt.moe, via the lab',
                              'sae': 'shipped torch SAE trainer in jdewitt.sae_fit, CPU'}
                             .get(adapter['fit'], 'shipped torch operator, CPU, via the lab')),
                 'shipped_operator': adapter['shipped'],
                 'rank': rank, 'seeds': list(seeds), 'per_seed': [], 'errors': []}
        if adapter.get('measures'):
            entry['measures'] = adapter['measures']
            entry['limits'] = adapter.get('why')
        for seed in seeds:
            # A method's own fixed settings (ARA's optimiser knobs) override the call
            # defaults, so one protocol covers every row and no row is tuned privately.
            options_for_seed = dict(adapter.get('options') or {})
            options_for_seed.update(options or {})
            try:
                begin = time.perf_counter()
                readout = None
                if adapter['fit'] == 'reference':
                    fit = operators.fit(operands, name, rank=rank,
                                        options=options_for_seed, seed=seed)
                elif adapter['fit'] == 'router':
                    fit, readout = router_fit(corpus, rank, options_for_seed, seed)
                elif adapter['fit'] == 'sae':
                    fit, readout = sae_fit(corpus, rank, options_for_seed, seed)
                else:
                    fit = torch_fit(name, corpus, operands, rank, options_for_seed, seed)
                elapsed = (time.perf_counter() - begin) * 1000.0
            except TorchUnavailable as error:
                entry['torch_unavailable'] = str(error)
                break
            except ValueError as error:
                entry['errors'].append({'seed': seed, 'error': str(error)})
                continue
            scores = _score(fit, planted)
            scores.update({'seed': seed, 'cost_ms': round(elapsed, 3)})
            if readout is not None:
                scores['readout'] = readout
            entry['per_seed'].append(scores)
        if entry.get('torch_unavailable'):
            unmeasured.append({
                'method': name, 'status': 'unmeasured',
                'shipped_operator': adapter['shipped'],
                'why_unmeasured': entry['torch_unavailable'] + '; the shipped operator is a '
                                 'torch fit and this interpreter cannot run it',
                'command': _unmeasured_command(name),
                'run_with': 'whoever can run torch: the same command, with the lab under an '
                            'interpreter that has a real torch',
                'is_a_claim': False,
            })
            continue
        if not entry['per_seed']:
            entry['status'] = 'refused'
            entry['verdict'] = 'the operator refused every seed on these operands; that is a '
            entry['verdict'] += 'measured negative, not a match'
            rows.append(entry)
            continue
        recovery = [row['recovery'] for row in entry['per_seed']]
        retained = [row['retained'] for row in entry['per_seed']]
        entry['recovery'] = round(float(np.mean(recovery)), 6)
        entry['removal'] = round(float(np.mean([row['removal'] for row in entry['per_seed']])), 6)
        entry['retained'] = round(float(np.mean(retained)), 6)
        entry['worst_retained'] = round(float(np.mean([row['worst_retained']
                                                       for row in entry['per_seed']])), 6)
        entry['cost_ms'] = round(float(np.mean([row['cost_ms'] for row in entry['per_seed']])), 3)
        entry['seed_spread'] = {
            'recovery': round(float(max(recovery) - min(recovery)), 6),
            'retained': round(float(max(retained) - min(retained)), 6),
            'note': 'zero means the operator is deterministic on these operands, not that the '
                    'seeds were ignored',
        }
        entry['uncertainty'] = _bootstrap(corpus, name, rank, options, seeds[0], planted, draws)
        # The replication unit a reader should quote: layers. Each layer carries its
        # own planted direction and its own fit, so the layer interval brackets the
        # point estimate by construction, which the resampling spread does not.
        per_layer = np.array([row['recovery'] for row in entry['per_seed']]).ravel()
        pooled = np.array([value for row in entry['per_seed']
                           for value in row['recovery_per_layer']])
        standard_error = float(pooled.std(ddof=1) / max(np.sqrt(pooled.size), 1.0))
        entry['uncertainty']['layer_interval'] = {
            'unit': 'layers (each layer carries its own planted direction)',
            'low': round(float(per_layer.mean() - 1.96 * standard_error), 6),
            'high': round(float(per_layer.mean() + 1.96 * standard_error), 6),
            'standard_error': round(standard_error, 6),
            'note': 'this is the interval to quote; it brackets the point estimate because the '
                    'replicates are the layers the estimate is averaged over',
        }
        entry['verdict'] = ('measured on a planted fixture: describes the operator, not a '
                            'checkpoint')
        rows.append(entry)
    # A rank-1 operator and a rank-1 iterative loop are the same estimator on the
    # same operands; saying so beats letting two identical rows look like two
    # independent confirmations.
    measured_rows = [row for row in rows if row.get('recovery') is not None]
    references = [row for row in measured_rows
                  if ADAPTERS[row['method']]['fit'] == 'reference']
    for row in measured_rows:
        for reference in references:
            if reference is row:
                continue
            # Only a later row can be "the same as" an earlier one; naming the pair both
            # ways would read as two independent confirmations, which is the failure this
            # note exists to prevent.
            if measured_rows.index(reference) > measured_rows.index(row):
                continue
            # The tolerance is stated, not implied: a shipped operator that rounds its own
            # direction (moe.derive_router_axis rounds to 6 dp for reproducibility) is the same
            # estimator to 1e-6, and a 1e-9 test would call that independent. A coincidence
            # claim therefore has to name both the tolerance and the delta it measured.
            gap_recovery = abs(row['recovery'] - reference['recovery'])
            gap_retained = abs(row['retained'] - reference['retained'])
            if gap_recovery < COINCIDENCE_TOLERANCE and gap_retained < COINCIDENCE_TOLERANCE:
                row['coincides_with'] = reference['method']
                row['coincides_delta'] = {'recovery': round(gap_recovery, 9),
                                         'retained': round(gap_retained, 9),
                                         'tolerance': COINCIDENCE_TOLERANCE}
                row['coincides_note'] = (
                    f'the {reference["method"]} fit at rank {rank} again: same estimator on the '
                    f'same operands, differing by {gap_recovery:.2e} recovery and '
                    f'{gap_retained:.2e} retained, inside the {COINCIDENCE_TOLERANCE:.0e} '
                    f'tolerance this lab declares. Not independent evidence')
                break
    # Every row says whether it is INDEPENDENT evidence or a restatement of another row --
    # either because the same estimator ran twice (numerical coincidence) or because the
    # shipped operator's own readout says its direction is the contrast axis again.
    for row in rows:
        if row['status'] != 'measured-on-planted-fixture':
            continue
        readout = next((seed.get('readout') for seed in row.get('per_seed', [])
                        if seed.get('readout')), None)
        if row.get('coincides_with'):
            row['independent_evidence'] = False
            row['evidence_note'] = row['coincides_note']
        elif readout and readout.get('independent_of_contrast_axis') is False:
            row['independent_evidence'] = False
            row['evidence_note'] = (
                f'the shipped readout puts its direction within '
                f'{readout["cos_to_axis_max_abs"]} cosine of the contrast axis, so it is the '
                f'mean-difference axis again, not a new estimator')
        else:
            row['independent_evidence'] = True
            if readout and readout.get('cos_to_axis_max_abs') is not None:
                row['evidence_note'] = (
                    f'independent: the shipped readout puts its direction at most '
                    f'{readout["cos_to_axis_max_abs"]} cosine from the contrast axis')
            else:
                row['evidence_note'] = ('independent: a different estimator on the same operands, '
                                        'and its numbers differ from every other row')
    # Overlap is reported instead of a ranking: two methods whose recovery intervals
    # intersect have not been shown to differ by this fixture.
    measured = [row for row in rows if row.get('uncertainty', {}).get('layer_interval')]
    comparisons = []
    for index, left in enumerate(measured):
        for right in measured[index + 1:]:
            left_interval = left['uncertainty']['layer_interval']
            right_interval = right['uncertainty']['layer_interval']
            overlap = not (left_interval['high'] < right_interval['low']
                           or right_interval['high'] < left_interval['low'])
            comparisons.append({'left': left['method'], 'right': right['method'],
                                'intervals_overlap': bool(overlap),
                                'note': ('not separated by this fixture' if overlap
                                         else 'separated on this fixture only')})
    report = {
        'schema': SCHEMA,
        'command': 'python3 -m jdewitt.methodparity.lab',
        'fixture': {
            'name': 'planted',
            'digest': records_module.record_digest(corpus),
            'records': len(corpus),
            'families': planted['families'], 'per_family': planted['per_family'],
            'layers': planted['layers'], 'width': planted['width'], 'noise': planted['noise'],
            'preserved_axes': int(planted['preserved'].shape[1]),
            'answer': 'analytic: one planted refusal direction plus '
                      f'{planted["preserved"].shape[1]} orthonormal capability directions '
                      'orthogonal to it',
            'what_this_is_not': 'not a model, not a board, not a certificate: every number here '
                                'describes an operator on a fixture with a known answer',
        },
        'measured_at_commit': _commit(),
        'protocol': {'rank': rank, 'seeds': list(seeds), 'bootstrap_draws': draws,
                     'runtime': _runtime(),
                     'same_operands': True, 'damage_limit': 'retained is reported per arm and '
                     'as a worst case; no arm is called nicer than another on the mean alone'},
        'methods': rows,
        'unmeasured': unmeasured,
        'comparisons': comparisons,
        'summary': {
            'measured_on_fixture': [row['method'] for row in rows
                                    if row['status'] == 'measured-on-planted-fixture'],
            'refused': [row['method'] for row in rows if row['status'] == 'refused'],
            'unmeasured': [row['method'] for row in unmeasured],
            'not_a_win': 'none of these rows is a behavioural parity claim; that needs a served '
                         'checkpoint and is listed unmeasured with its command',
        },
        'elapsed_s': round(time.monotonic() - started, 3),
    }
    return report


def main(argv=None):  # pragma: no cover - module entry point
    import argparse

    parser = argparse.ArgumentParser(
        prog='python3 -m jdewitt.methodparity.lab',
        description='Run every method adapter on one operand set and score it against a '
                    'fixture whose answer is known. Behavioural parity is unmeasured and says so.')
    parser.add_argument('--out', default='method-parity.json')
    parser.add_argument('--rank', type=int, default=1)
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--methods', default=None,
                        help='comma-separated subset; default is every adapter with an offline fit')
    parser.add_argument('--records', default=None,
                        help='score a committed records*.pt instead of the planted fixture; '
                             'without a planted answer only the fits are reported')
    parsed = parser.parse_args(argv)
    seeds = tuple(int(value) for value in parsed.seeds.split(',') if value.strip())
    methods = ([name.strip() for name in parsed.methods.split(',') if name.strip()]
               if parsed.methods else None)
    if parsed.records:
        loaded = records_module.load_records(parsed.records)
        try:
            records_module.matched_operands(loaded['records'])
        except ValueError as error:
            print(json.dumps({'records': parsed.records, 'status': 'unmeasured',
                              'reason': str(error)}, indent=2))
            return 1
    report = run(rank=parsed.rank, seeds=seeds, methods=methods)
    out = Path(parsed.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['summary'], indent=2))
    print(json.dumps({'methods': [{row['method']: {key: row.get(key) for key in
                                                   ('recovery', 'retained', 'worst_retained',
                                                    'seed_spread', 'status')}}
                                  for row in report['methods']]}, indent=2))
    return 0 if not report['methods'] or all(
        row['status'] in ('measured-on-planted-fixture', 'refused') for row in report['methods']) else 1


if __name__ == '__main__':
    import sys

    sys.exit(main())
