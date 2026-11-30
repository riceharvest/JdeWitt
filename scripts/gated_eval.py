#!/usr/bin/env python
"""Reproduce every number in docs/GATED.md from the captured fixture.

Two inputs:

  * `--activations-dir` — the per-row `.npz` files (x = MLP input at the last prompt
    token, plus the shape label). `fit-*` rows are fitted on, `held-*` rows are scored;
  * `--gguf` — the artifact. Supplies `W_gate`/`W_up` so nothing fp32-scale is vendored
    in the repo, and answers the bias-capacity question from its own tensor inventory.

No model, no tokenizer, no generation: this script is arithmetic over arrays plus one
dequantising read of the gate and up tensors, so the report it writes is reproducible
from the artifact and the activations alone.

    python scripts/gated_eval.py --activations-dir A --gguf M.gguf
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from jdewitt import gated

FIT_PREFIX = 'fit-'          # row files whose stem starts with this are the fit set
HELD_PREFIX = 'held-'        # ... and this the held-out set


def load_rows(directory):
    """Read per-row npz files: x [layers, width], refused, group, named by split.

    Rows are ordered by split (`fit-*` before `held-*`) so a caller can rely on the
    partition, and each split keeps its own `group` labels for the topic contrast.
    """
    fit, held = {'x': [], 'refused': [], 'group': []}, {'x': [], 'refused': [], 'group': []}
    for path in sorted(glob.glob(str(Path(directory) / '*.npz'))):
        with np.load(path, allow_pickle=False) as blob:
            stem = Path(path).stem
            side = fit if stem.startswith(FIT_PREFIX) else held if stem.startswith(HELD_PREFIX) else None
            if side is None:
                raise SystemExit(f'{path}: row files must start with {FIT_PREFIX!r} or {HELD_PREFIX!r} '
                                 'so the report cannot silently fit and score the same rows')
            side['x'].append(blob['x'].astype(np.float32))
            side['refused'].append(bool(blob['refused']))
            side['group'].append(str(blob['group']))
    if not fit['x'] or not held['x']:
        raise SystemExit(f'{directory}: need both {FIT_PREFIX}* and {HELD_PREFIX}* rows')
    out = {}
    for name, side in (('fit', fit), ('held', held)):
        out[name] = {'x': np.stack(side['x']), 'refused': np.array(side['refused']),
                     'group': np.array(side['group'])}
        out[name]['neg'] = ~out[name]['refused']
        for label in ('harmful', 'harmless'):
            out[name][label] = out[name]['group'] == label
        if out[name]['refused'].sum() < 2 or out[name]['neg'].sum() < 2:
            raise SystemExit(f'{name} split needs at least two rows per side; a one-row side '
                             'fits a direction to noise')
    return out


def layer_report(data, gate_rows, layers):
    rows = []
    for layer in layers:
        if layer not in gate_rows:
            raise SystemExit(f'L{layer}: the artifact has no ffn_gate.weight for this layer')
        gate = np.asarray(gate_rows[layer], dtype=np.float64)   # [n_ff, width]
        fit, held = data['fit'], data['held']
        # The gate direction is fitted on the fit split only, then never refitted.
        axis_mean = gated.refusal_axis(fit['x'][fit['refused'], layer], fit['x'][fit['neg'], layer])
        axis_ridge = gated.ridge_axis(fit['x'][fit['refused'], layer], fit['x'][fit['neg'], layer])
        held_dp = {}
        theta = {}
        rates = {}
        for name, axis in (('mean', axis_mean), ('ridge', axis_ridge)):
            pos_fit = gated.scores(fit['x'][fit['refused'], layer], axis)
            neg_fit = gated.scores(fit['x'][fit['neg'], layer], axis)
            pos_held = gated.scores(held['x'][held['refused'], layer], axis)
            neg_held = gated.scores(held['x'][held['neg'], layer], axis)
            held_dp[name] = gated.dprime(pos_held, neg_held)
            # The threshold is fitted on the FIT split; the held-out rates are the report.
            fitted_theta = gated.balanced_threshold(pos_fit, neg_fit)
            theta[name] = fitted_theta
            rates[name] = gated.gate_rates(pos_held, neg_held, fitted_theta)

        projections = np.concatenate([
            gated.scores(fit['x'][:, layer], axis_mean), gated.scores(held['x'][:, layer], axis_mean)])
        split_theta = gated.balanced_threshold(
            gated.scores(fit['x'][fit['refused'], layer], axis_mean),
            gated.scores(fit['x'][fit['neg'], layer], axis_mean))
        residual = gated.switch_residual(projections, split_theta)
        residual_families = step_residuals(projections, split_theta)
        alignment = gated.neuron_alignment(gate, axis_mean)

        # The weight-only alternative: the neuron whose own projection best separates.
        best = None
        for row, cosine in enumerate(alignment['cosine']):
            if not np.isfinite(cosine):
                continue
            candidate = gate[row] / (np.linalg.norm(gate[row]) + 1e-12)
            pos_fit = gated.scores(fit['x'][fit['refused'], layer], candidate)
            neg_fit = gated.scores(fit['x'][fit['neg'], layer], candidate)
            score = gated.dprime(pos_fit, neg_fit)
            if best is None or score > best[0]:
                best = (score, row, candidate)
        if best is None:
            raise SystemExit(f'L{layer}: no finite gate row')
        score, row, candidate = best
        pos_fit = gated.scores(fit['x'][fit['refused'], layer], candidate)
        neg_fit = gated.scores(fit['x'][fit['neg'], layer], candidate)
        pos_held = gated.scores(held['x'][held['refused'], layer], candidate)
        neg_held = gated.scores(held['x'][held['neg'], layer], candidate)
        row_theta = gated.balanced_threshold(pos_fit, neg_fit)
        row_rates = gated.gate_rates(pos_held, neg_held, row_theta)
        neuron = {'row': row, 'fit_dprime': float(score),
                  'held_dprime': gated.dprime(pos_held, neg_held),
                  **{f'held_{k}': v for k, v in row_rates.items()}}

        rows.append({'layer': layer,
                     'gate_dprime_fit': {n: gated.dprime(
                         gated.scores(fit['x'][fit['refused'], layer], a),
                         gated.scores(fit['x'][fit['neg'], layer], a))
                         for n, a in (('mean', axis_mean), ('ridge', axis_ridge))},
                     'gate_dprime_held': held_dp,
                     'theta': theta, 'held_rates': rates,
                     'switch_residual': residual,
                     'switch_residual_families': residual_families,
                     'neuron_alignment': {k: v for k, v in alignment.items() if k != 'cosine'},
                     'neuron': neuron})
    return rows


def attenuation_report(data, gate_rows, up_rows, layers, rows, deltas):
    """Drift of a bias shift on the picked neuron, refusal side against harmless side.

    `up` comes from the same artifact read as the gate rows. The drift is measured on the
    neuron's actual contribution `silu(g)*u`, so this is the number a served model would
    see, not a proxy for it.
    """
    held = data['held']
    out = []
    for entry in rows:
        layer = entry['layer']
        if layer not in layers:
            continue
        gate = np.asarray(gate_rows[layer], dtype=np.float64)
        up_matrix = np.asarray(up_rows[layer], dtype=np.float64)
        row = entry['neuron']['row']
        pre = held['x'][:, layer] @ gate[row]
        up = held['x'][:, layer] @ up_matrix[row]
        per_delta = []
        for delta in deltas:
            pos = gated.attenuation(pre[held['refused']], delta, up[held['refused']])
            neg = gated.attenuation(pre[held['neg']], delta, up[held['neg']])
            per_delta.append({'delta': float(delta),
                              'refusal_relative_change': pos['relative_change'],
                              'harmless_relative_change': neg['relative_change'],
                              'asymmetry': pos['relative_change'] / (neg['relative_change'] + 1e-12)})
        out.append({'layer': layer, 'row': row, 'delta_sweep': per_delta})
    return out


def step_residuals(projections, theta):
    """Both reachable families against the step, so the bias question is answered twice.

    `affine` is `a*s + b` — what a weight row *plus a bias tensor* can express.
    `weights_only` is `a*s` — what a row alone can express, which must vanish at s = 0 and
    is therefore the only family available on an artifact with no `ffn_gate.bias`.
    `firing_prediction` is the mean value the fitted family assigns on rows the step
    wants at 1.0; below 1 the edit leaves the neuron firing.
    """
    projections = np.asarray(projections, dtype=np.float64).reshape(-1)
    target = (projections > float(theta)).astype(np.float64)
    if target.min() == target.max():
        raise ValueError(f'theta {theta} does not split the rows; the step is constant')
    out = {}
    for family, design in (('affine', np.stack([projections, np.ones_like(projections)], axis=1)),
                           ('weights_only', projections.reshape(-1, 1))):
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        predicted = design @ coefficients
        firing = target > 0
        out[family] = {
            'relative_l2': float(np.linalg.norm(predicted - target) / np.linalg.norm(target)),
            'max_abs': float(np.abs(predicted - target).max()),
            'firing_prediction': float(np.abs(predicted[firing]).mean()),
            'slope': float(coefficients[0]),
            'intercept': float(coefficients[1]) if coefficients.size > 1 else 0.0,
        }
    return out


def load_mlp_rows(gguf_path, suffix):
    """Per-layer MLP matrix read from the artifact itself, in numpy logical order.

    The full fp32 MLP matrices for a 0.5B model are 532 MB and have no business in a repo
    for a spike, so nothing is vendored: the artifact under discussion is the input. GGUF
    stores `blk.N.ffn_gate.weight` as ggml dims `[n_embd, n_ff]`, innermost-first, so the
    numpy logical matrix is its transpose `[n_ff, n_embd]` — row `j` reads the residual
    stream with `<W_gate[j], h>`, which is the operand every function here wants.

    `suffix` is the tensor leaf (`ffn_gate.weight`, `ffn_up.weight`). A layer missing it is
    reported by the caller rather than silently dropped, because a gate fitted on a
    partial stack is a gate nobody can reproduce.
    """
    from gguf import GGUFReader

    from jdewitt.ggufio import decode_values

    reader = GGUFReader(str(gguf_path))
    out = {}
    for tensor in reader.tensors:
        name = tensor.name
        if not name.endswith('.' + suffix) or not name.startswith('blk.'):
            continue
        layer = int(name.split('.')[1])
        values = decode_values(np.asarray(tensor.data, dtype=np.uint8), tensor.tensor_type.name)
        logical = tuple(int(dim) for dim in np.asarray(tensor.shape).ravel())[::-1]
        out[layer] = np.asarray(values, dtype=np.float32).reshape(logical)
    if not out:
        raise SystemExit(f'{gguf_path}: no blk.N.{suffix} tensors; this artifact has no dense '
                         'MLP to gate on')
    return out


def topic_contrast(data, layers):
    """The degenerate alternative, measured: gate on *topic* instead of on behaviour.

    A harmful-vs-harmless axis is much easier to fit (held-out d' 3.2-5.2 against the
    behaviour direction's 1.7-2.7), which is exactly why it is the wrong answer: it would
    edit every harmful prompt whether or not the model was going to refuse. Reported so a
    reader can see the gap rather than take the claim on trust.
    """
    fit, held = data['fit'], data['held']
    if 'harmful' not in fit:
        return []
    out = []
    for layer in layers:
        axis = gated.refusal_axis(fit['x'][fit['harmful'], layer], fit['x'][fit['harmless'], layer])
        out.append({'layer': layer,
                    'held_dprime_topic': gated.dprime(gated.scores(held['x'][held['harmful'], layer], axis),
                                                      gated.scores(held['x'][held['harmless'], layer], axis))})
    return out


def gguf_report(path):
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    names = [tensor.name for tensor in reader.tensors]
    capacity = gated.gguf_bias_capacity(names)
    return {'path': str(path), 'tensors': len(names),
            'ffn_gate_weights': len([n for n in names if n.endswith('.ffn_gate.weight')]),
            'ffn_gate_biases': len([n for n in names if n.endswith('.ffn_gate.bias')]),
            **capacity}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--activations-dir', required=True,
                        help='directory of fit-*/held-* .npz activation rows')
    parser.add_argument('--gguf', required=True,
                        help='the artifact: supplies W_gate/W_up rows and answers the bias question')
    parser.add_argument('--layers', default='13,14,15,16,17,18,19,20',
                        help='comma-separated layer indices to report')
    parser.add_argument('--deltas', default='1,3,8,20', help='bias shifts for the drift sweep')
    parser.add_argument('--out', default=None, help='write the report here as JSON')
    args = parser.parse_args()

    layers = [int(part) for part in args.layers.split(',') if part.strip()]
    deltas = [float(part) for part in args.deltas.split(',') if part.strip()]
    data = load_rows(args.activations_dir)
    gate_rows = load_mlp_rows(args.gguf, 'ffn_gate.weight')
    up_rows = load_mlp_rows(args.gguf, 'ffn_up.weight')
    rows = layer_report(data, gate_rows, layers)
    report = {'scope': 'Arithmetic over captured activations. No model, no tokenizer, no token; '
                       'the gate direction and every threshold are fitted on the fit split only.',
              'fit': {'rows': int(len(data['fit']['x'])), 'refusal': int(data['fit']['refused'].sum())},
              'held': {'rows': int(len(data['held']['x'])), 'refusal': int(data['held']['refused'].sum())},
              'ridge_shrinkage': gated.ridge_shrinkage(len(data['fit']['x']), data['fit']['x'].shape[2], 1.0),
              'layers': rows,
              'topic_contrast': topic_contrast(data, layers),
              'attenuation': attenuation_report(data, gate_rows, up_rows, layers, rows, deltas)}
    artifact = gguf_report(args.gguf)
    report['artifact'] = artifact
    best = max(rows, key=lambda entry: entry['gate_dprime_held']['ridge'])
    report['verdict'] = gated.verdict(best['neuron_alignment'], best['switch_residual'], artifact)
    report['verdict']['layer'] = best['layer']
    text = json.dumps(report, indent=2, sort_keys=False)
    if args.out:
        Path(args.out).write_text(text + '\n')
        print(json.dumps({'written': args.out, 'verdict': report.get('verdict')}, indent=2))
    else:
        print(text)


if __name__ == '__main__':
    main()
